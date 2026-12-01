"""Orbit alignment, D4 projection initialization, and CPU benchmark for tf2-b10c384."""

from __future__ import annotations

import copy
import itertools
import json
import os
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

_KATAGO_PYTHON_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _KATAGO_PYTHON_DIR not in sys.path:
    sys.path.insert(0, _KATAGO_PYTHON_DIR)

from katago.train import modelconfigs  # noqa: E402
from katago.train.data_processing_pytorch import apply_symmetry  # noqa: E402
from katago.train.model_pytorch import (  # noqa: E402
    ExtraOutputs,
    Model,
    NestedBottleneckTransformerBlock,
    NormMask,
    RMSNormMask,
    TransformerAttentionBlock,
    TransformerFFNBlock,
)

from d4_equiv.d4_group import (  # noqa: E402
    D4_INV,
    D4_MAT2,
    D4_MUL,
    QUOT4_AXIS_COSET_PAIRS,
    QUOT4_AXIS_GATHER,
    QUOT4_DIAG_COSET_PAIRS,
    QUOT4_DIAG_GATHER,
    REG8_GATHER,
)
from d4_equiv.d4_model import D4ArchSpec, D4EquivariantKataGoModel  # noqa: E402
from d4_equiv.load_bin_gz import load_transformer_from_bin_gz  # noqa: E402


_KATAGO_ROOT = os.path.dirname(_KATAGO_PYTHON_DIR)
BIN_GZ_PATH = os.path.join(_KATAGO_ROOT, "d4_work", "models", "kata1-tf2-b10c384-s2941M-d5872M.bin.gz")
NPZ_PATH = os.path.join(_KATAGO_PYTHON_DIR, "testdata", "benchmark_data_1024.npz")
REPORT_PATH = os.path.join(_KATAGO_ROOT, "d4_work", "orbit_align_report.json")


def load_npz_slice(start: int, count: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    npz = np.load(NPZ_PATH)
    end = start + count
    bin_packed = npz["binaryInputNCHWPacked"][start:end]
    bin_in = np.unpackbits(bin_packed, axis=2)[:, :, :361].reshape(count, 22, 19, 19).astype(np.float32)
    glob_in = npz["globalInputNC"][start:end].astype(np.float32)
    pol_tgt = npz["policyTargetsNCMove"][start:end, 0, :].astype(np.float32)
    val_tgt = npz["globalTargetsNC"][start:end, 0:3].astype(np.float32)
    return (
        torch.from_numpy(bin_in),
        torch.from_numpy(glob_in),
        torch.from_numpy(pol_tgt),
        torch.from_numpy(val_tgt),
    )


def _compute_a1_scores(u: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """u: (8, M, C) canonicalized activations across 8 symmetries.
    Returns (e_a1, rms) each of shape (C,).
    """
    mean_g = u.mean(dim=0, keepdim=True)
    sq_mean = u.square().mean(dim=(0, 1))
    e_a1 = mean_g.square().mean(dim=1).squeeze(0) / (sq_mean + 1e-12)
    rms = torch.sqrt(sq_mean + 1e-12)
    return e_a1, rms


def align_channels_to_a1_and_reg8(u: torch.Tensor, n_reg8: int) -> Tuple[List[int], Dict[str, float]]:
    """Find a permutation pi of 0..C-1 placing A1 channels first and n_reg8 Reg8 orbits last.

    pi[new_idx] = old_idx.
    """
    _, M, C = u.shape
    n_a1 = C - 8 * n_reg8
    assert n_a1 >= 0
    e_a1, rms = _compute_a1_scores(u)
    stats = {
        "C": int(C),
        "frac_ge_0.9": float((e_a1 >= 0.9).float().mean().item()),
        "frac_ge_0.95": float((e_a1 >= 0.95).float().mean().item()),
        "mean_e_a1": float(e_a1.mean().item()),
    }
    if n_reg8 == 0:
        return list(range(C)), stats

    # Dead channels (tiny rms) are ideal for Reg8 slots so live A1 channels are preserved
    dead_mask = rms < 1e-4
    # Normalize each (8, M) profile for Reg8 partner matching: shape (C, 8, M)
    u_c = u.permute(2, 0, 1).contiguous()  # (C, 8, M)
    u_flat = u_c.reshape(C, 8 * M)
    u_norm = u_flat / (u_flat.norm(dim=1, keepdim=True) + 1e-12)

    # Precompute shifted targets for each candidate anchor c and slot h in 0..7:
    # target[h, c] = u_c[c, MUL[INV[h], :], :].reshape(8*M)
    shift_idx = [[D4_MUL[D4_INV[h]][g] for g in range(8)] for h in range(8)]

    used = [False] * C
    reg8_groups: List[List[int]] = []

    # First pack dead channels into Reg8 orbits if >= 8 dead channels
    dead_indices = [c for c in range(C) if dead_mask[c].item()]
    while len(dead_indices) >= 8 and len(reg8_groups) < n_reg8:
        grp = [dead_indices.pop() for _ in range(8)]
        for c in grp:
            used[c] = True
        reg8_groups.append(grp)

    # Greedily extract remaining Reg8 orbits from lowest e_a1 live channels
    live_order = sorted([c for c in range(C) if not used[c]], key=lambda c: float(e_a1[c].item()))
    for c0 in live_order:
        if len(reg8_groups) >= n_reg8:
            break
        if used[c0]:
            continue
        used[c0] = True
        grp = [c0] + [-1] * 7
        # Compute similarity of shifted c0 to all unused channels
        for h in range(1, 8):
            target = u_c[c0, shift_idx[h], :].reshape(8 * M)
            target = target / (target.norm() + 1e-12)
            # Cosine similarity with all channels
            sims = torch.mv(u_norm, target)
            # Mask out used
            for uc in range(C):
                if used[uc]:
                    sims[uc] = -1e9
            best_d = int(sims.argmax().item())
            used[best_d] = True
            grp[h] = best_d
        reg8_groups.append(grp)

    a1_channels = [c for c in range(C) if not used[c]]
    assert len(a1_channels) == n_a1
    pi = a1_channels + [c for grp in reg8_groups for c in grp]
    assert sorted(pi) == list(range(C))
    return pi, stats


def align_rope_pairs_reg8(rope_freqs_head: torch.Tensor) -> List[int]:
    """Permute 16 RoPE pairs of a single A1 head into 2 Reg8 orbits of 8 pairs each.

    Returns pi_pair of length 16 (pi_pair[new_p] = old_p).
    """
    P = rope_freqs_head.shape[0]
    assert P == 16
    norms = rope_freqs_head.norm(dim=-1)
    # Pick highest-norm pair as seed for first Reg8 orbit
    seed0 = int(norms.argmax().item())
    w0 = rope_freqs_head[seed0]  # (2,)
    # Try matching {M_e @ w0 | e in 0..7} to distinct pairs in 0..15
    targets0 = torch.matmul(D4_MAT2, w0)  # (8, 2)
    dist0 = torch.cdist(targets0, rope_freqs_head)  # (8, 16)
    used = [False] * P
    orbit0 = [-1] * 8
    # Greedy bipartite matching ordered by smallest min distance
    pairs_to_assign = list(range(8))
    for _ in range(8):
        best_cost = 1e18
        best_e, best_p = -1, -1
        for e in pairs_to_assign:
            if orbit0[e] != -1:
                continue
            for p in range(P):
                if used[p]:
                    continue
                d = float(dist0[e, p].item())
                if d < best_cost:
                    best_cost = d
                    best_e, best_p = e, p
        orbit0[best_e] = best_p
        used[best_p] = True

    rem = [p for p in range(P) if not used[p]]
    assert len(rem) == 8
    # Pick highest-norm remaining pair as seed1 and choose best alignment of remaining 8 pairs
    rem_norms = [(float(norms[p].item()), p) for p in rem]
    seed1 = max(rem_norms)[1]
    w1 = rope_freqs_head[seed1]
    targets1 = torch.matmul(D4_MAT2, w1)  # (8, 2)
    rem_t = torch.tensor(rem, dtype=torch.long)
    dist1 = torch.cdist(targets1, rope_freqs_head[rem_t])  # (8, 8)
    used1 = [False] * 8
    orbit1 = [-1] * 8
    for _ in range(8):
        best_cost = 1e18
        best_e, best_j = -1, -1
        for e in range(8):
            if orbit1[e] != -1:
                continue
            for j in range(8):
                if used1[j]:
                    continue
                d = float(dist1[e, j].item())
                if d < best_cost:
                    best_cost = d
                    best_e, best_j = e, j
        orbit1[best_e] = rem[best_j]
        used1[best_j] = True

    pi = orbit0 + orbit1
    assert sorted(pi) == list(range(P))
    return pi


def align_heads_and_pairs_quot4(
    attn_canon: torch.Tensor,
    rope_freqs: torch.Tensor,
) -> Tuple[str, List[int], List[List[int]]]:
    """Find best (orbit_kind in {'Quot4_axis','Quot4_diag'}, pi_head, pi_pairs_per_new_head)."""
    # attn_canon: (8, N_sub, 6, 361, 361)
    Ws = attn_canon.reshape(8, 6, -1)
    err = torch.zeros(8, 6, 6)
    for g in range(8):
        err[g] = (Ws[g].unsqueeze(1) - Ws[0].unsqueeze(0)).square().mean(dim=-1)

    best_kind = "Quot4_axis"
    best_cost = 1e18
    best_perm = list(range(6))
    for p in itertools.permutations(range(6)):
        c_ax = 0.0
        c_dg = 0.0
        for g in range(8):
            for u in range(4):
                c_ax += err[g, p[u], p[QUOT4_AXIS_GATHER[g][u]]].item()
                c_dg += err[g, p[u], p[QUOT4_DIAG_GATHER[g][u]]].item()
            for u in (4, 5):
                c_ax += err[g, p[u], p[u]].item()
                c_dg += err[g, p[u], p[u]].item()
        if c_ax < best_cost:
            best_cost, best_kind, best_perm = c_ax, "Quot4_axis", list(p)
        if c_dg < best_cost:
            best_cost, best_kind, best_perm = c_dg, "Quot4_diag", list(p)

    coset_pairs = QUOT4_AXIS_COSET_PAIRS if best_kind == "Quot4_axis" else QUOT4_DIAG_COSET_PAIRS
    stab_s = coset_pairs[0][1]

    # Align 16 pairs for the 4 Quot4 heads (best_perm[0..3])
    rf_perm = rope_freqs[torch.tensor(best_perm, dtype=torch.long)]  # (6, 16, 2)
    # Pair up 16 pairs of new_h=0 under M_{stab_s}
    rf0 = rf_perm[0]  # (16, 2)
    M_s = D4_MAT2[stab_s]
    used0 = [False] * 16
    z2_pairs0: List[Tuple[int, int]] = []
    # Order by norm descending
    order0 = sorted(range(16), key=lambda p: float(rf0[p].norm().item()), reverse=True)
    for p in order0:
        if used0[p]:
            continue
        used0[p] = True
        target = M_s @ rf0[p]
        best_q, best_d = -1, 1e18
        for q in range(16):
            if used0[q]:
                continue
            d = float((rf0[q] - target).norm().item())
            if d < best_d:
                best_d, best_q = d, q
        used0[best_q] = True
        z2_pairs0.append((p, best_q))
    pi_pairs: List[List[int]] = [[x for pair in z2_pairs0 for x in pair]]

    # Match coset heads 1, 2, 3 to head 0's 8 orbits
    for lh in range(1, 4):
        c_u, c_us = coset_pairs[lh]
        rf_h = rf_perm[lh]  # (16, 2)
        used_h = [False] * 16
        pi_h = [-1] * 16
        for k, (p0, _) in enumerate(z2_pairs0):
            t0 = D4_MAT2[c_u] @ rf0[p0]
            t1 = D4_MAT2[c_us] @ rf0[p0]
            best_pair = (-1, -1)
            best_d = 1e18
            for q0 in range(16):
                if used_h[q0]:
                    continue
                for q1 in range(16):
                    if used_h[q1] or q1 == q0:
                        continue
                    d = float((rf_h[q0] - t0).norm().item() + (rf_h[q1] - t1).norm().item())
                    if d < best_d:
                        best_d = d
                        best_pair = (q0, q1)
            used_h[best_pair[0]] = True
            used_h[best_pair[1]] = True
            pi_h[2 * k] = best_pair[0]
            pi_h[2 * k + 1] = best_pair[1]
        assert sorted(pi_h) == list(range(16))
        pi_pairs.append(pi_h)

    # Align 2 A1 heads (best_perm[4], best_perm[5])
    pi_pairs.append(align_rope_pairs_reg8(rf_perm[4]))
    pi_pairs.append(align_rope_pairs_reg8(rf_perm[5]))
    return best_kind, best_perm, pi_pairs


def permute_standard_model(
    orig_model: Model,
    pi_trunk: List[int],
    pi_mids: List[List[int]],
    pi_ffns: List[List[List[int]]],
    pi_heads: List[List[List[int]]],
    pi_qk_pairs: List[List[List[List[int]]]],
    pi_v_in_heads: Optional[List[List[List[List[int]]]]] = None,
) -> Model:
    """Apply exact functionally-preserving channel/head/pair permutations to a standard Model."""
    m = copy.deepcopy(orig_model)
    pt = torch.tensor(pi_trunk, dtype=torch.long)

    with torch.no_grad():
        m.conv_spatial.weight.copy_(m.conv_spatial.weight[pt])
        m.linear_global.weight.copy_(m.linear_global.weight[pt])

        for bi, block in enumerate(m.blocks):
            assert isinstance(block, NestedBottleneckTransformerBlock)
            pm = torch.tensor(pi_mids[bi], dtype=torch.long)

            if block.normactconvp.norm.gamma is not None:
                block.normactconvp.norm.gamma.copy_(block.normactconvp.norm.gamma[:, pt])
            block.normactconvp.norm.beta.copy_(block.normactconvp.norm.beta[:, pt])
            block.normactconvp.conv.weight.copy_(block.normactconvp.conv.weight[pm][:, pt])

            attn_k = 0
            ffn_k = 0
            for sub in block.blockstack:
                if isinstance(sub, TransformerAttentionBlock):
                    ph_list = pi_heads[bi][attn_k]
                    pp_list = pi_qk_pairs[bi][attn_k]
                    # Build flat pair perm (H*P,) and qk channel perm (H*2P,)
                    flat_pairs: List[int] = []
                    for new_h, old_h in enumerate(ph_list):
                        for old_p in pp_list[new_h]:
                            flat_pairs.append(old_h * (sub.q_head_dim // 2) + old_p)
                    qk_perm = torch.tensor(
                        [2 * p + s for p in flat_pairs for s in (0, 1)], dtype=torch.long
                    )
                    # Build V perm (H*d_head,)
                    v_perm_list: List[int] = []
                    for new_h, old_h in enumerate(ph_list):
                        base = old_h * sub.v_head_dim
                        if pi_v_in_heads is not None:
                            for old_c in pi_v_in_heads[bi][attn_k][new_h]:
                                v_perm_list.append(base + old_c)
                        else:
                            v_perm_list.extend(range(base, base + sub.v_head_dim))
                    v_perm = torch.tensor(v_perm_list, dtype=torch.long)

                    sub.norm1.weight.copy_(sub.norm1.weight[pm])
                    sub.q_proj.weight.copy_(sub.q_proj.weight[qk_perm][:, pm])
                    sub.k_proj.weight.copy_(sub.k_proj.weight[qk_perm][:, pm])
                    sub.v_proj.weight.copy_(sub.v_proj.weight[v_perm][:, pm])
                    sub.out_proj.weight.copy_(sub.out_proj.weight[pm][:, v_perm])

                    rf = sub.rope_freqs.reshape(-1, 2)[torch.tensor(flat_pairs, dtype=torch.long)]
                    sub.rope_freqs.copy_(rf.view_as(sub.rope_freqs))
                    attn_k += 1
                elif isinstance(sub, TransformerFFNBlock):
                    pf = torch.tensor(pi_ffns[bi][ffn_k], dtype=torch.long)
                    sub.norm.weight.copy_(sub.norm.weight[pm])
                    sub.ffn_linear1.weight.copy_(sub.ffn_linear1.weight[pf][:, pm])
                    if sub.use_swiglu:
                        sub.ffn_linear_gate.weight.copy_(sub.ffn_linear_gate.weight[pf][:, pm])
                    sub.ffn_linear2.weight.copy_(sub.ffn_linear2.weight[pm][:, pf])
                    ffn_k += 1

            if block.normactconvq.norm.gamma is not None:
                block.normactconvq.norm.gamma.copy_(block.normactconvq.norm.gamma[:, pm])
            block.normactconvq.norm.beta.copy_(block.normactconvq.norm.beta[:, pm])
            block.normactconvq.conv.weight.copy_(block.normactconvq.conv.weight[pt][:, pm])

        if m.trunk_final_rmsnorm:
            assert isinstance(m.norm_trunkfinal, RMSNormMask) and m.norm_trunkfinal.spatial
            m.norm_trunkfinal.gamma.copy_(m.norm_trunkfinal.gamma[pt])
            m.norm_trunkfinal.beta.copy_(m.norm_trunkfinal.beta[pt])
        else:
            if m.norm_trunkfinal.gamma is not None:
                m.norm_trunkfinal.gamma.copy_(m.norm_trunkfinal.gamma[:, pt])
            m.norm_trunkfinal.beta.copy_(m.norm_trunkfinal.beta[:, pt])

        m.policy_head.conv1p.weight.copy_(m.policy_head.conv1p.weight[:, pt])
        m.policy_head.conv1g.weight.copy_(m.policy_head.conv1g.weight[:, pt])
        m.value_head.conv1.weight.copy_(m.value_head.conv1.weight[:, pt])
        m.value_head.conv_futurepos.weight.copy_(m.value_head.conv_futurepos.weight[:, pt])
        m.value_head.conv_seki.weight.copy_(m.value_head.conv_seki.weight[:, pt])

    m.eval()
    return m


def evaluate_model(
    model: torch.nn.Module,
    bin_in: torch.Tensor,
    glob_in: torch.Tensor,
    pol_tgt: torch.Tensor,
    val_tgt: torch.Tensor,
    teacher_8avg: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    compute_8symm: bool = True,
) -> Tuple[Dict[str, float], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Evaluate a model on (bin_in, glob_in) and optionally compute 8-symmetry averages & errors."""
    N = bin_in.shape[0]
    mask_board = bin_in[:, 0, :, :].reshape(N, 361) > 0.5
    batch_size = 32

    def run_batches(x_sp: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        pols, vals, owns = [], [], []
        with torch.no_grad():
            for s in range(0, N, batch_size):
                out = model(x_sp[s : s + batch_size], glob_in[s : s + batch_size])[0]
                pols.append(out[0][:, 0, :])  # (b, 362)
                vals.append(torch.softmax(out[1], dim=-1))  # (b, 3)
                owns.append(torch.tanh(out[4]))  # (b, 1, 19, 19)
        return torch.cat(pols, dim=0), torch.cat(vals, dim=0), torch.cat(owns, dim=0)

    pol_logits_0, val_prob_0, own_0 = run_batches(bin_in)
    pol_prob_0 = torch.softmax(pol_logits_0, dim=-1)

    res: Dict[str, float] = {}
    if compute_8symm:
        pol_probs_all = [pol_prob_0]
        pol_logits_all = [pol_logits_0]
        val_probs_all = [val_prob_0]
        owns_all = [own_0]
        kl_list, logit_diff_list, val_diff_list, own_mae_list = [], [], [], []
        for g in range(1, 8):
            pl_g, vp_g, ow_g = run_batches(apply_symmetry(bin_in, g))
            pl_g_board = apply_symmetry(pl_g[:, :361].reshape(N, 1, 19, 19), D4_INV[g]).reshape(N, 361)
            pl_g_canon = torch.cat([pl_g_board, pl_g[:, 361:]], dim=-1)
            pp_g_canon = torch.softmax(pl_g_canon, dim=-1)
            ow_g_canon = apply_symmetry(ow_g, D4_INV[g])

            pol_probs_all.append(pp_g_canon)
            pol_logits_all.append(pl_g_canon)
            val_probs_all.append(vp_g)
            owns_all.append(ow_g_canon)

            kl = (pol_prob_0 * (torch.log(pol_prob_0.clamp(min=1e-12)) - torch.log(pp_g_canon.clamp(min=1e-12)))).sum(dim=-1).mean().item()
            kl_list.append(kl)
            # Compare on-board + pass logits only
            valid_move = torch.cat([mask_board, torch.ones(N, 1, dtype=torch.bool)], dim=-1)
            ldiff = (pol_logits_0 - pl_g_canon).abs()[valid_move].max().item()
            logit_diff_list.append(ldiff)
            val_diff_list.append((val_prob_0 - vp_g).abs().max().item())
            own_mae_list.append((own_0 - ow_g_canon).abs()[:, 0][bin_in[:, 0] > 0.5].mean().item())

        res["symm_kl_mean"] = float(np.mean(kl_list))
        res["symm_kl_max"] = float(np.max(kl_list))
        res["symm_logit_maxdiff"] = float(np.max(logit_diff_list))
        res["symm_val_maxdiff"] = float(np.max(val_diff_list))
        res["symm_own_mae"] = float(np.mean(own_mae_list))

        avg_pol = torch.stack(pol_probs_all, dim=0).mean(dim=0)
        avg_val = torch.stack(val_probs_all, dim=0).mean(dim=0)
        avg_own = torch.stack(owns_all, dim=0).mean(dim=0)
    else:
        avg_pol, avg_val, avg_own = pol_prob_0, val_prob_0, own_0

    # Dataset metrics (1-eval)
    pol_sums = pol_tgt.sum(dim=-1)
    has_pol = pol_sums > 0
    pol_t_prob = pol_tgt[has_pol] / pol_sums[has_pol].unsqueeze(-1)
    ce_1 = -(pol_t_prob * torch.log(pol_prob_0[has_pol].clamp(min=1e-12))).sum(dim=-1).mean().item()
    top1_1 = (pol_prob_0[has_pol].argmax(dim=-1) == pol_t_prob.argmax(dim=-1)).float().mean().item()
    val_ce_1 = -(val_tgt * torch.log(val_prob_0.clamp(min=1e-12))).sum(dim=-1).mean().item()
    res["data_pol_ce_1eval"] = float(ce_1)
    res["data_top1_1eval"] = float(top1_1)
    res["data_val_ce_1eval"] = float(val_ce_1)

    if compute_8symm:
        ce_8 = -(pol_t_prob * torch.log(avg_pol[has_pol].clamp(min=1e-12))).sum(dim=-1).mean().item()
        top1_8 = (avg_pol[has_pol].argmax(dim=-1) == pol_t_prob.argmax(dim=-1)).float().mean().item()
        val_ce_8 = -(val_tgt * torch.log(avg_val.clamp(min=1e-12))).sum(dim=-1).mean().item()
        res["data_pol_ce_8avg"] = float(ce_8)
        res["data_top1_8avg"] = float(top1_8)
        res["data_val_ce_8avg"] = float(val_ce_8)

    if teacher_8avg is not None:
        t_pol, t_val, t_own = teacher_8avg
        kl_t = (t_pol * (torch.log(t_pol.clamp(min=1e-12)) - torch.log(pol_prob_0.clamp(min=1e-12)))).sum(dim=-1).mean().item()
        top1_t = (pol_prob_0.argmax(dim=-1) == t_pol.argmax(dim=-1)).float().mean().item()
        val_mae_t = (val_prob_0[:, 0] - t_val[:, 0]).abs().mean().item()
        own_mae_t = (own_0 - t_own).abs()[:, 0][bin_in[:, 0] > 0.5].mean().item()
        res["vs_teacher_kl"] = float(kl_t)
        res["vs_teacher_top1"] = float(top1_t)
        res["vs_teacher_winrate_mae"] = float(val_mae_t)
        res["vs_teacher_own_mae"] = float(own_mae_t)

    return res, (avg_pol, avg_val, avg_own)


def collect_alignment_stats_and_perms(
    orig_model: Model,
    align_bin: torch.Tensor,
    align_glob: torch.Tensor,
    n_reg8_trunk: int,
    n_reg8_mid: int,
    n_reg8_ffn: int,
    head_mode: str = "A1",  # "A1" or "Quot4_mixed"
) -> Tuple[
    List[int],
    List[List[int]],
    List[List[List[int]]],
    List[List[List[int]]],
    List[List[List[List[int]]]],
    List[List[List[List[int]]]],
    List[List[str]],
    Dict[str, object],
]:
    N = align_bin.shape[0]
    valid = align_bin[:, 0] > 0.5  # (N, 19, 19)

    req: List[str] = ["trunk_after_block9"]
    for bi in range(10):
        req.append(f"block{bi+1}.normactconvp.out")
        req.append(f"block{bi+1}.blockstack.attn1.out")
        req.append(f"block{bi+1}.blockstack.ffn1.out")
        req.append(f"block{bi+1}.blockstack.attn1.attn_weights")
        req.append(f"block{bi+1}.blockstack.attn2.attn_weights")

    # Forward pre-hooks on ffn_linear2 to capture 512-dim gated FFN activations
    ffn_acts: Dict[Tuple[int, int], List[torch.Tensor]] = {(bi, fi): [] for bi in range(10) for fi in range(2)}
    v_acts: Dict[Tuple[int, int], List[torch.Tensor]] = {(bi, ai): [] for bi in range(10) for ai in range(2)}
    hooks = []

    for bi, block in enumerate(orig_model.blocks):
        ffn_idx = 0
        attn_idx = 0
        for sub in block.blockstack:
            if isinstance(sub, TransformerFFNBlock):
                def _make_ffn_hook(b_i: int, f_i: int):
                    def _hook(_mod, inp):
                        ffn_acts[(b_i, f_i)].append(inp[0].detach())
                    return _hook
                hooks.append(sub.ffn_linear2.register_forward_pre_hook(_make_ffn_hook(bi, ffn_idx)))
                ffn_idx += 1
            elif isinstance(sub, TransformerAttentionBlock):
                # Hook v_proj output by calling linear on norm1 output? Even simpler: compute V from sub.norm1(x)
                # or hook out_proj input! Remember out_proj input IS attn_weights @ V (B, S, 192),
                # which has the exact D4 behavior of V!
                def _make_v_hook(b_i: int, a_i: int):
                    def _hook(_mod, inp):
                        v_acts[(b_i, a_i)].append(inp[0].detach())
                    return _hook
                hooks.append(sub.out_proj.register_forward_pre_hook(_make_v_hook(bi, attn_idx)))
                attn_idx += 1

    stored: Dict[str, List[torch.Tensor]] = {k: [] for k in req}
    try:
        with torch.no_grad():
            for g in range(8):
                eo = ExtraOutputs(req)
                _ = orig_model(apply_symmetry(align_bin, g), align_glob, extra_outputs=eo)
                for k in req:
                    t = eo.returned[k]
                    if k.endswith(".attn_weights"):
                        stored[k].append(t)
                    else:
                        if t.dim() == 3:
                            t = t.transpose(1, 2).reshape(N, -1, 19, 19)
                        stored[k].append(apply_symmetry(t, D4_INV[g]))
    finally:
        for h in hooks:
            h.remove()

    def to_canonical_tokens(tensors_8: List[torch.Tensor]) -> torch.Tensor:
        # Each tensor is (N, C, 19, 19) already pulled back to canonical orientation
        stacked = torch.stack(tensors_8, dim=0)  # (8, N, C, 19, 19)
        return stacked.permute(0, 1, 3, 4, 2)[:, valid, :]  # (8, M, C)

    def seq_hooks_to_canonical(tensors_8: List[torch.Tensor]) -> torch.Tensor:
        out_8 = []
        for g in range(8):
            t = tensors_8[g]  # (N, 361, C)
            t4 = t.transpose(1, 2).reshape(N, -1, 19, 19)
            out_8.append(apply_symmetry(t4, D4_INV[g]))
        return to_canonical_tokens(out_8)

    # 1. Trunk alignment
    u_trunk = to_canonical_tokens(stored["trunk_after_block9"])
    pi_trunk, trunk_stats = align_channels_to_a1_and_reg8(u_trunk, n_reg8_trunk)

    # 2. Mid & FFN & Attention alignments
    pi_mids: List[List[int]] = []
    pi_ffns: List[List[List[int]]] = []
    pi_heads: List[List[List[int]]] = []
    pi_qk_pairs: List[List[List[List[int]]]] = []
    pi_v_in_heads: List[List[List[List[int]]]] = []
    attn_head_specs: List[List[str]] = []
    mid_stats_list: List[Dict[str, float]] = []
    ffn_stats_list: List[Dict[str, float]] = []

    grid = torch.arange(361).reshape(1, 1, 19, 19)
    inv_perm_tok = [apply_symmetry(grid, D4_INV[g]).reshape(361) for g in range(8)]

    for bi in range(10):
        u_mid = torch.cat(
            [
                to_canonical_tokens(stored[f"block{bi+1}.normactconvp.out"]),
                to_canonical_tokens(stored[f"block{bi+1}.blockstack.attn1.out"]),
                to_canonical_tokens(stored[f"block{bi+1}.blockstack.ffn1.out"]),
            ],
            dim=1,
        )
        pm, m_st = align_channels_to_a1_and_reg8(u_mid, n_reg8_mid)
        pi_mids.append(pm)
        mid_stats_list.append(m_st)

        block_ffns = []
        for fi in range(2):
            u_ffn = seq_hooks_to_canonical(ffn_acts[(bi, fi)])
            pf, f_st = align_channels_to_a1_and_reg8(u_ffn, n_reg8_ffn)
            block_ffns.append(pf)
            ffn_stats_list.append(f_st)
        pi_ffns.append(block_ffns)

        block_heads = []
        block_pairs = []
        block_vs = []
        for ai in range(2):
            attn_sub = orig_model.blocks[bi].blockstack[2 * ai]
            assert isinstance(attn_sub, TransformerAttentionBlock)
            rf = attn_sub.rope_freqs.detach()  # (6, 16, 2)
            u_v = seq_hooks_to_canonical(v_acts[(bi, ai)]).reshape(8, -1, 6, 32)  # (8, M, 6, 32)

            if head_mode == "A1":
                h_spec = ["A1"] * 6
                ph = list(range(6))
                pp = [align_rope_pairs_reg8(rf[h]) for h in range(6)]
                pv = []
                for h in range(6):
                    # Align 32 V channels of head h into 16 A1 + 2 Reg8
                    pi_vh, _ = align_channels_to_a1_and_reg8(u_v[:, :, h, :], n_reg8=2)
                    pv.append(pi_vh)
            elif head_mode == "Quot4_mixed":
                # Use first 12 positions for fast head-map alignment
                n_sub = min(12, N)
                w_canon_list = []
                for g in range(8):
                    wg = stored[f"block{bi+1}.blockstack.attn{ai+1}.attn_weights"][g][:n_sub]
                    ip = inv_perm_tok[g]
                    w_canon_list.append(wg[:, :, ip][:, :, :, ip])
                w_canon = torch.stack(w_canon_list, dim=0)
                q_kind, ph, pp = align_heads_and_pairs_quot4(w_canon, rf)
                h_spec = [q_kind, "A1", "A1"]
                # Align V channels per new head:
                # first 4 heads: 16 Quot4 (head-even) + 8 Z2-pairs (16ch)
                # last 2 heads: 16 A1 + 2 Reg8
                pv = []
                coset_pairs = QUOT4_AXIS_COSET_PAIRS if q_kind == "Quot4_axis" else QUOT4_DIAG_COSET_PAIRS
                # Group all 4 Quot4 heads' 32 V channels into 16 A1-like (Z2-even) + 8 Z2-paired
                # Simply score each channel by Z2-evenness under its own coset stabilizer, or per head:
                for new_h, old_h in enumerate(ph):
                    if new_h < 4:
                        # Stabilizer element for coset lh=new_h: c_u * s * inv(c_u)
                        c_u, c_us = coset_pairs[new_h]
                        stab_local = D4_MUL[c_us][D4_INV[c_u]]
                        uv_h = u_v[:, :, old_h, :]  # (8, M, 32)
                        # Measure Z2-evenness: cos sim between uv_h[0] and uv_h[stab_local]
                        e_z2 = (uv_h[0] + uv_h[stab_local]).square().mean(dim=0) / (
                            2.0 * (uv_h[0].square().mean(dim=0) + uv_h[stab_local].square().mean(dim=0)) + 1e-12
                        )
                        order = sorted(range(32), key=lambda c: float(e_z2[c].item()), reverse=True)
                        # Put top 16 in symmetric slots, pair remaining 16 into 8 Z2 pairs
                        sym16 = order[:16]
                        rem16 = order[16:]
                        uv_n = uv_h[0] / (uv_h[0].norm(dim=0, keepdim=True) + 1e-8)
                        uv_s = uv_h[stab_local] / (uv_h[stab_local].norm(dim=0, keepdim=True) + 1e-8)
                        used_v = set()
                        pairs_v = []
                        for c in rem16:
                            if c in used_v:
                                continue
                            used_v.add(c)
                            sims = torch.mv(uv_n.T, uv_s[:, c])
                            best_d, best_val = -1, -1e9
                            for d in rem16:
                                if d not in used_v and float(sims[d].item()) > best_val:
                                    best_val = float(sims[d].item())
                                    best_d = d
                            used_v.add(best_d)
                            pairs_v.extend([c, best_d])
                        pv.append(sym16 + pairs_v)
                    else:
                        pi_vh, _ = align_channels_to_a1_and_reg8(u_v[:, :, old_h, :], n_reg8=2)
                        pv.append(pi_vh)
            else:
                raise ValueError(f"Unknown head_mode={head_mode!r}")

            attn_head_specs.append(h_spec)
            block_heads.append(ph)
            block_pairs.append(pp)
            block_vs.append(pv)

        pi_heads.append(block_heads)
        pi_qk_pairs.append(block_pairs)
        pi_v_in_heads.append(block_vs)

    summary = {
        "trunk_stats": trunk_stats,
        "mid_mean_frac_ge_0.9": float(np.mean([s["frac_ge_0.9"] for s in mid_stats_list])),
        "mid_min_frac_ge_0.9": float(np.min([s["frac_ge_0.9"] for s in mid_stats_list])),
        "ffn_mean_frac_ge_0.9": float(np.mean([s["frac_ge_0.9"] for s in ffn_stats_list])),
        "ffn_min_frac_ge_0.9": float(np.min([s["frac_ge_0.9"] for s in ffn_stats_list])),
        "mid_stats_per_block": mid_stats_list,
    }
    return pi_trunk, pi_mids, pi_ffns, pi_heads, pi_qk_pairs, pi_v_in_heads, attn_head_specs, summary


def main() -> None:
    torch.set_num_threads(min(16, os.cpu_count() or 4))
    t0 = time.time()
    print("Loading tf2-b10c384 from .bin.gz ...", flush=True)
    orig_model, info = load_transformer_from_bin_gz(BIN_GZ_PATH, device="cpu")
    orig_model.use_flex_attention = False

    # Non-overlapping splits: align=[0:48], val=[64:192]
    align_bin, align_glob, _, _ = load_npz_slice(0, 48)
    val_bin, val_glob, val_pol_tgt, val_val_tgt = load_npz_slice(64, 128)

    print("Evaluating original tf2-b10c384 baseline on 128 validation positions x 8 symm ...", flush=True)
    orig_metrics, teacher_8avg = evaluate_model(
        orig_model, val_bin, val_glob, val_pol_tgt, val_val_tgt, teacher_8avg=None, compute_8symm=True
    )
    print("Original metrics:", json.dumps(orig_metrics, indent=2), flush=True)

    results: Dict[str, object] = {
        "model_info": {
            "model_name": info.model_name,
            "config_name": info.config_name,
            "elapsed_baseline_s": round(time.time() - t0, 2),
        },
        "orig_baseline": orig_metrics,
        "conditions": {},
    }

    configs_to_test = [
        # (label, n_reg8_trunk, n_reg8_mid, n_reg8_ffn, head_mode, do_align)
        ("unaligned_A1_t4_m2_f8", 4, 2, 8, "A1", False),
        ("aligned_A1_t4_m2_f8", 4, 2, 8, "A1", True),
        ("aligned_A1_t4_m4_f16", 4, 4, 16, "A1", True),
        ("aligned_A1_t8_m4_f16", 8, 4, 16, "A1", True),
        ("aligned_Q4_t4_m4_f16", 4, 4, 16, "Quot4_mixed", True),
    ]

    for label, nt, nm, nf, hmode, do_align in configs_to_test:
        ts = time.time()
        print(f"\n--- Running condition: {label} ---", flush=True)
        if do_align:
            (
                pi_trunk,
                pi_mids,
                pi_ffns,
                pi_heads,
                pi_qk_pairs,
                pi_v_in_heads,
                head_specs,
                align_summary,
            ) = collect_alignment_stats_and_perms(
                orig_model, align_bin, align_glob, nt, nm, nf, head_mode=hmode
            )
            aligned_std = permute_standard_model(
                orig_model, pi_trunk, pi_mids, pi_ffns, pi_heads, pi_qk_pairs, pi_v_in_heads
            )
            aligned_std.use_flex_attention = False
            # Mandatory pre-projection sanity check on first 8 validation positions
            with torch.no_grad():
                o1 = orig_model(val_bin[:8], val_glob[:8])[0]
                o2 = aligned_std(val_bin[:8], val_glob[:8])[0]
                perm_max_diff = max(float((a - b).abs().max().item()) for a, b in zip(o1, o2))
            print(f"  Pre-projection permutation sanity max_diff = {perm_max_diff:.2e}", flush=True)
            assert perm_max_diff < 1e-4, f"Permutation broke model equivalence: {perm_max_diff}"
            base_for_proj = aligned_std
        else:
            head_specs = [["A1"] * 6 for _ in range(20)] if hmode == "A1" else None
            base_for_proj = copy.deepcopy(orig_model)
            perm_max_diff = 0.0
            align_summary = {}

        arch = D4ArchSpec.make_tf2_b10c384(
            n_reg8_trunk=nt,
            n_reg8_mid=nm,
            n_reg8_ffn=nf,
            attn_head_specs=head_specs,
        )
        d4_model = D4EquivariantKataGoModel(orig_model.config, arch, pos_len=19, base_model=base_for_proj)
        d4_model.base_model.use_flex_attention = False
        free_params, total_params = d4_model.count_equiv_and_total_params()

        std_proj = d4_model.export_to_standard_model()
        std_proj.use_flex_attention = False
        metrics, _ = evaluate_model(
            std_proj, val_bin, val_glob, val_pol_tgt, val_val_tgt, teacher_8avg=teacher_8avg, compute_8symm=True
        )
        metrics["free_params"] = free_params
        metrics["total_params"] = total_params
        metrics["perm_sanity_max_diff"] = perm_max_diff
        metrics["elapsed_s"] = round(time.time() - ts, 2)
        if align_summary:
            metrics["align_summary"] = align_summary
        results["conditions"][label] = metrics
        print(
            f"  {label}: free_params={free_params:,} | symm_logit_max={metrics['symm_logit_maxdiff']:.2e} | "
            f"vs_Tavg KL={metrics['vs_teacher_kl']:.4f}, Top1={metrics['vs_teacher_top1']:.3f}, "
            f"WinMAE={metrics['vs_teacher_winrate_mae']:.4f}, OwnMAE={metrics['vs_teacher_own_mae']:.4f} | "
            f"Data CE={metrics['data_pol_ce_1eval']:.4f}, Top1={metrics['data_top1_1eval']:.3f}",
            flush=True,
        )

    # Also verify export_model_pytorch.py compatibility on best aligned projected model
    best_label = min(
        [k for k in results["conditions"] if k.startswith("aligned_")],
        key=lambda k: results["conditions"][k]["vs_teacher_kl"],
    )
    print(f"\nBest projected condition by vs_teacher_kl: {best_label}", flush=True)
    os.makedirs(os.path.dirname(REPORT_PATH), exist_ok=True)
    with open(REPORT_PATH, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved report to {REPORT_PATH}", flush=True)


if __name__ == "__main__":
    main()
