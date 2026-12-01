"""CPU mini-distillation comparison and v17 .bin export check for tf2-b10c384 D4 models."""

from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
import time
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

_KATAGO_PYTHON_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _KATAGO_PYTHON_DIR not in sys.path:
    sys.path.insert(0, _KATAGO_PYTHON_DIR)

from katago.train.data_processing_pytorch import apply_symmetry  # noqa: E402
from katago.train.model_pytorch import Model, TransformerAttentionBlock  # noqa: E402

from d4_equiv.d4_group import D4_INV, D4_MAT2, QUOT4_AXIS_REPS, QUOT4_DIAG_REPS  # noqa: E402
from d4_equiv.d4_model import D4ArchSpec, D4EquivariantKataGoModel  # noqa: E402
from d4_equiv.load_bin_gz import load_transformer_from_bin_gz  # noqa: E402
from d4_equiv.orbit_align import (  # noqa: E402
    BIN_GZ_PATH,
    align_rope_pairs_reg8,
    collect_alignment_stats_and_perms,
    evaluate_model,
    load_npz_slice,
    permute_standard_model,
)

_KATAGO_ROOT = os.path.dirname(_KATAGO_PYTHON_DIR)
REPORT_PATH = os.path.join(_KATAGO_ROOT, "d4_work", "mini_distill_report.json")
EXPORT_DIR = os.path.join(_KATAGO_ROOT, "d4_work")


def align_rope_pairs_q4r8(rope_freqs_head: torch.Tensor) -> List[int]:
    """Permute 16 RoPE pairs of a head into Quot4_axis(4) + Quot4_diag(4) + Reg8(8).

    Minimizes the total 16-pair squared D4-projection reconstruction error.
    """
    rf = rope_freqs_head.detach().cpu().to(torch.float32)
    P = rf.shape[0]
    assert P == 16

    m_ax = D4_MAT2[torch.tensor(QUOT4_AXIS_REPS, dtype=torch.long)]  # (4, 2, 2)
    m_dg = D4_MAT2[torch.tensor(QUOT4_DIAG_REPS, dtype=torch.long)]  # (4, 2, 2)
    inv_sqrt2 = 1.0 / (2.0 ** 0.5)

    def _greedy_match_4(targets: torch.Tensor, pool: List[int]) -> List[int]:
        dist = torch.cdist(targets, rf[pool])  # (4, len(pool))
        used = [False] * len(pool)
        assigned = [-1] * 4
        for _ in range(4):
            best_d = 1e18
            best_u, best_j = -1, -1
            for u in range(4):
                if assigned[u] != -1:
                    continue
                for j in range(len(pool)):
                    if not used[j] and float(dist[u, j].item()) < best_d:
                        best_d = float(dist[u, j].item())
                        best_u, best_j = u, j
            assigned[best_u] = pool[best_j]
            used[best_j] = True
        return assigned

    def _sse_axis(slots4: List[int]) -> float:
        vecs = rf[slots4]  # (4, 2)
        pulled = torch.bmm(m_ax.transpose(-2, -1), vecs.unsqueeze(-1)).squeeze(-1)  # (4, 2)
        fx = pulled[:, 0].mean()
        v = torch.stack([fx, torch.zeros_like(fx)])
        rec = torch.matmul(m_ax, v)
        return float((vecs - rec).square().sum().item())

    def _sse_diag(slots4: List[int]) -> float:
        vecs = rf[slots4]  # (4, 2)
        pulled = torch.bmm(m_dg.transpose(-2, -1), vecs.unsqueeze(-1)).squeeze(-1)  # (4, 2)
        fd = pulled.mean()
        v = torch.stack([fd, fd])
        rec = torch.matmul(m_dg, v)
        return float((vecs - rec).square().sum().item())

    def _best_reg8(pool8: List[int]) -> Tuple[List[int], float]:
        norms = [float(rf[p].norm().item()) for p in pool8]
        seed = pool8[max(range(8), key=lambda i: norms[i])]
        best_assign = pool8[:]
        best_sse = 1e18
        # Try placing seed at each of the 8 D4 orientations
        for e0 in range(8):
            w0 = torch.matmul(D4_MAT2[e0].T, rf[seed])
            targets = torch.matmul(D4_MAT2, w0)  # (8, 2)
            dist = torch.cdist(targets, rf[pool8])  # (8, 8)
            used = [False] * 8
            assigned = [-1] * 8
            for _ in range(8):
                bd = 1e18
                be, bj = -1, -1
                for e in range(8):
                    if assigned[e] != -1:
                        continue
                    for j in range(8):
                        if not used[j] and float(dist[e, j].item()) < bd:
                            bd = float(dist[e, j].item())
                            be, bj = e, j
                assigned[be] = pool8[bj]
                used[bj] = True
            vecs = rf[assigned]  # (8, 2)
            w_mean = torch.bmm(D4_MAT2.transpose(-2, -1), vecs.unsqueeze(-1)).squeeze(-1).mean(dim=0)
            rec = torch.matmul(D4_MAT2, w_mean)
            sse = float((vecs - rec).square().sum().item())
            if sse < best_sse:
                best_sse = sse
                best_assign = assigned
        return best_assign, best_sse

    all16 = list(range(16))
    ax_candidates: List[Tuple[float, List[int]]] = []
    seen_ax = set()
    for p in range(16):
        r = float(rf[p].norm().item())
        for sgn in (1.0, -1.0):
            targets = torch.matmul(m_ax, torch.tensor([sgn * r, 0.0], dtype=torch.float32))
            s4 = _greedy_match_4(targets, all16)
            key = tuple(s4)
            if key in seen_ax:
                continue
            seen_ax.add(key)
            ax_candidates.append((_sse_axis(s4), s4))
    ax_candidates.sort(key=lambda x: x[0])

    best_total_sse = 1e18
    best_pi = list(range(16))
    for sse_ax, s4_ax in ax_candidates[:8]:
        rem12 = [p for p in all16 if p not in s4_ax]
        dg_candidates: List[Tuple[float, List[int]]] = []
        seen_dg = set()
        for p in rem12:
            fd = float(rf[p].norm().item()) * inv_sqrt2
            for sgn in (1.0, -1.0):
                targets = torch.matmul(m_dg, torch.tensor([sgn * fd, sgn * fd], dtype=torch.float32))
                s4 = _greedy_match_4(targets, rem12)
                key = tuple(s4)
                if key in seen_dg:
                    continue
                seen_dg.add(key)
                dg_candidates.append((_sse_diag(s4), s4))
        dg_candidates.sort(key=lambda x: x[0])
        for sse_dg, s4_dg in dg_candidates[:6]:
            rem8 = [p for p in rem12 if p not in s4_dg]
            s8_reg, sse_reg = _best_reg8(rem8)
            tot = sse_ax + sse_dg + sse_reg
            if tot < best_total_sse:
                best_total_sse = tot
                best_pi = s4_ax + s4_dg + s8_reg

    assert sorted(best_pi) == all16
    return best_pi


def precompute_teacher_8avg(
    model: Model,
    bin_in: torch.Tensor,
    glob_in: torch.Tensor,
    batch_size: int = 32,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute 8-symmetry-averaged (pol_prob, val_prob, own_tanh) targets on canonical board."""
    N = bin_in.shape[0]
    pol_acc = torch.zeros(N, 362, dtype=torch.float32)
    val_acc = torch.zeros(N, 3, dtype=torch.float32)
    own_acc = torch.zeros(N, 1, 19, 19, dtype=torch.float32)

    model.eval()
    with torch.no_grad():
        for g in range(8):
            x_g = apply_symmetry(bin_in, g)
            p_chunks, v_chunks, o_chunks = [], [], []
            for s in range(0, N, batch_size):
                out = model(x_g[s : s + batch_size], glob_in[s : s + batch_size])[0]
                p_chunks.append(out[0][:, 0, :])
                v_chunks.append(torch.softmax(out[1], dim=-1))
                o_chunks.append(torch.tanh(out[4]))
            pl = torch.cat(p_chunks, dim=0)
            vp = torch.cat(v_chunks, dim=0)
            ow = torch.cat(o_chunks, dim=0)
            pl_board = apply_symmetry(pl[:, :361].reshape(N, 1, 19, 19), D4_INV[g]).reshape(N, 361)
            pl_canon = torch.cat([pl_board, pl[:, 361:]], dim=-1)
            pol_acc += torch.softmax(pl_canon, dim=-1) / 8.0
            val_acc += vp / 8.0
            own_acc += apply_symmetry(ow, D4_INV[g]) / 8.0

    return pol_acc, val_acc, own_acc


def distill_loss(
    out: Tuple[torch.Tensor, ...],
    t_pol: torch.Tensor,
    t_val: torch.Tensor,
    t_own: torch.Tensor,
    board_mask: torch.Tensor,
) -> Tuple[torch.Tensor, float, float, float]:
    s_pol_logp = F.log_softmax(out[0][:, 0, :], dim=-1)
    t_pol_logp = torch.log(t_pol.clamp(min=1e-12))
    kl_pol = (t_pol * (t_pol_logp - s_pol_logp)).sum(dim=-1).mean()

    s_val_logp = F.log_softmax(out[1], dim=-1)
    t_val_logp = torch.log(t_val.clamp(min=1e-12))
    kl_val = (t_val * (t_val_logp - s_val_logp)).sum(dim=-1).mean()

    s_own = torch.tanh(out[4])
    mask4 = board_mask.unsqueeze(1)
    mse_own = ((s_own - t_own).square() * mask4).sum() / mask4.sum().clamp(min=1.0)

    total = kl_pol + 1.0 * kl_val + 2.0 * mse_own
    return total, float(kl_pol.item()), float(kl_val.item()), float(mse_own.item())


def build_condition_model(
    cond_name: str,
    orig_model: Model,
    align_bin: torch.Tensor,
    align_glob: torch.Tensor,
    val_bin_probe: torch.Tensor,
    val_glob_probe: torch.Tensor,
) -> Tuple[D4EquivariantKataGoModel, Dict[str, object]]:
    info: Dict[str, object] = {}
    if cond_name == "random_PureA1_q4r8":
        arch = D4ArchSpec.make_tf2_b10c384(
            n_reg8_trunk=0,
            n_reg8_mid=0,
            n_reg8_ffn=0,
            attn_head_specs=[["A1_q4r8"] * 6 for _ in range(20)],
            a1_head_v_a1_channels=32,
        )
        d4 = D4EquivariantKataGoModel(orig_model.config, arch, pos_len=19, base_model=None)
        d4.base_model.use_flex_attention = False
        return d4, info

    if cond_name in ("inherit_PureA1_reg8", "inherit_PureA1_q4r8"):
        use_q4r8 = cond_name.endswith("q4r8")
        pi_trunk = list(range(384))
        pi_mids = [list(range(192)) for _ in range(10)]
        pi_ffns = [[list(range(512)), list(range(512))] for _ in range(10)]
        pi_heads = [[list(range(6)), list(range(6))] for _ in range(10)]
        pi_qk_pairs = []
        pi_v_in_heads = [[[list(range(32)) for _ in range(6)] for _ in range(2)] for _ in range(10)]
        for bi in range(10):
            b_pairs = []
            for ai in range(2):
                sub = orig_model.blocks[bi].blockstack[2 * ai]
                assert isinstance(sub, TransformerAttentionBlock)
                rf = sub.rope_freqs.detach()
                fn = align_rope_pairs_q4r8 if use_q4r8 else align_rope_pairs_reg8
                b_pairs.append([fn(rf[h]) for h in range(6)])
            pi_qk_pairs.append(b_pairs)

        aligned_std = permute_standard_model(
            orig_model, pi_trunk, pi_mids, pi_ffns, pi_heads, pi_qk_pairs, pi_v_in_heads
        )
        aligned_std.use_flex_attention = False
        with torch.no_grad():
            o1 = orig_model(val_bin_probe, val_glob_probe)[0]
            o2 = aligned_std(val_bin_probe, val_glob_probe)[0]
            perm_diff = max(float((a - b).abs().max().item()) for a, b in zip(o1, o2))
        assert perm_diff < 1e-4, f"perm_diff too large: {perm_diff}"
        info["perm_sanity_maxdiff"] = perm_diff

        h_kind = "A1_q4r8" if use_q4r8 else "A1"
        arch = D4ArchSpec.make_tf2_b10c384(
            n_reg8_trunk=0,
            n_reg8_mid=0,
            n_reg8_ffn=0,
            attn_head_specs=[[h_kind] * 6 for _ in range(20)],
            a1_head_v_a1_channels=32,
        )
        d4 = D4EquivariantKataGoModel(orig_model.config, arch, pos_len=19, base_model=aligned_std)
        d4.base_model.use_flex_attention = False
        return d4, info

    if cond_name == "inherit_Hybrid_t4m2f8_q4r8":
        (
            pi_trunk,
            pi_mids,
            pi_ffns,
            pi_heads,
            _pi_qk_reg8,
            pi_v_in_heads,
            _head_specs_reg8,
            align_summary,
        ) = collect_alignment_stats_and_perms(
            orig_model, align_bin, align_glob, n_reg8_trunk=4, n_reg8_mid=2, n_reg8_ffn=8, head_mode="A1"
        )
        # Swap per-head RoPE pair permutations to Quot4_axis(4) + Quot4_diag(4) + Reg8(8)
        pi_qk_pairs = []
        for bi in range(10):
            b_pairs = []
            for ai in range(2):
                sub = orig_model.blocks[bi].blockstack[2 * ai]
                assert isinstance(sub, TransformerAttentionBlock)
                rf = sub.rope_freqs.detach()
                b_pairs.append([align_rope_pairs_q4r8(rf[h]) for h in range(6)])
            pi_qk_pairs.append(b_pairs)

        aligned_std = permute_standard_model(
            orig_model, pi_trunk, pi_mids, pi_ffns, pi_heads, pi_qk_pairs, pi_v_in_heads
        )
        aligned_std.use_flex_attention = False
        with torch.no_grad():
            o1 = orig_model(val_bin_probe, val_glob_probe)[0]
            o2 = aligned_std(val_bin_probe, val_glob_probe)[0]
            perm_diff = max(float((a - b).abs().max().item()) for a, b in zip(o1, o2))
        assert perm_diff < 1e-4, f"perm_diff too large: {perm_diff}"
        info["perm_sanity_maxdiff"] = perm_diff
        info["align_summary"] = align_summary

        arch = D4ArchSpec.make_tf2_b10c384(
            n_reg8_trunk=4,
            n_reg8_mid=2,
            n_reg8_ffn=8,
            attn_head_specs=[["A1_q4r8"] * 6 for _ in range(20)],
            a1_head_v_a1_channels=16,
        )
        d4 = D4EquivariantKataGoModel(orig_model.config, arch, pos_len=19, base_model=aligned_std)
        d4.base_model.use_flex_attention = False
        return d4, info

    if cond_name == "inherit_Q4mixed_t8m4f16_q4r8":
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
            orig_model, align_bin, align_glob, n_reg8_trunk=8, n_reg8_mid=4, n_reg8_ffn=16, head_mode="Quot4_mixed"
        )
        # Upgrade the two A1 heads (indices 4 and 5) per layer from A1 to A1_q4r8
        for bi in range(10):
            for ai in range(2):
                sub = orig_model.blocks[bi].blockstack[2 * ai]
                assert isinstance(sub, TransformerAttentionBlock)
                rf = sub.rope_freqs.detach()
                ph = pi_heads[bi][ai]
                pi_qk_pairs[bi][ai][4] = align_rope_pairs_q4r8(rf[ph[4]])
                pi_qk_pairs[bi][ai][5] = align_rope_pairs_q4r8(rf[ph[5]])
                idx_a = 2 * bi + ai
                head_specs[idx_a] = [head_specs[idx_a][0], "A1_q4r8", "A1_q4r8"]

        aligned_std = permute_standard_model(
            orig_model, pi_trunk, pi_mids, pi_ffns, pi_heads, pi_qk_pairs, pi_v_in_heads
        )
        aligned_std.use_flex_attention = False
        with torch.no_grad():
            o1 = orig_model(val_bin_probe, val_glob_probe)[0]
            o2 = aligned_std(val_bin_probe, val_glob_probe)[0]
            perm_diff = max(float((a - b).abs().max().item()) for a, b in zip(o1, o2))
        assert perm_diff < 1e-4, f"perm_diff too large: {perm_diff}"
        info["perm_sanity_maxdiff"] = perm_diff
        info["attn_head_specs"] = head_specs
        info["align_summary"] = align_summary

        arch = D4ArchSpec.make_tf2_b10c384(
            n_reg8_trunk=8,
            n_reg8_mid=4,
            n_reg8_ffn=16,
            attn_head_specs=head_specs,
            quot4_v_a1_channels=16,
            a1_head_v_a1_channels=16,
        )
        d4 = D4EquivariantKataGoModel(orig_model.config, arch, pos_len=19, base_model=aligned_std)
        d4.base_model.use_flex_attention = False
        return d4, info

    raise ValueError(f"Unknown condition {cond_name!r}")


def run_distill_condition(
    cond_name: str,
    d4_model: D4EquivariantKataGoModel,
    train_bin: torch.Tensor,
    train_glob: torch.Tensor,
    train_teacher: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    val_bin: torch.Tensor,
    val_glob: torch.Tensor,
    val_pol_tgt: torch.Tensor,
    val_val_tgt: torch.Tensor,
    val_teacher: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    steps_a: int,
    steps_b: int,
    batch_size: int = 16,
    time_first_step_only_adjust: bool = False,
) -> Tuple[Dict[str, object], int, int]:
    t_pol, t_val, t_own = train_teacher
    N_train = train_bin.shape[0]
    free_params, total_params = d4_model.count_equiv_and_total_params()

    # Step 0 eval (1-eval is exact up to fp32 tolerance for D4EquivariantKataGoModel)
    d4_model.eval()
    m0, _ = evaluate_model(
        d4_model, val_bin, val_glob, val_pol_tgt, val_val_tgt, teacher_8avg=val_teacher, compute_8symm=False
    )
    print(f"  [{cond_name}] step=0: {m0}", flush=True)

    # Identify unconstrained base_model params that were originally trainable
    unconstrained_names = [
        pname
        for pname, p in d4_model.base_model.named_parameters()
        if pname not in d4_model._constrained_param_names and p.requires_grad
    ]

    # Deterministic batch order across conditions
    gen = torch.Generator().manual_seed(2026)
    all_batches: List[torch.Tensor] = []
    while len(all_batches) < steps_a + steps_b:
        perm = torch.randperm(N_train, generator=gen)
        for s in range(0, N_train, batch_size):
            all_batches.append(perm[s : s + batch_size])

    # Phase A: freeze unconstrained base head parameters, train only equiv_modules at lr=3e-3
    base_param_dict = dict(d4_model.base_model.named_parameters())
    for pname in unconstrained_names:
        base_param_dict[pname].requires_grad_(False)

    opt_a = torch.optim.AdamW(list(d4_model.equiv_modules.parameters()), lr=3e-3, weight_decay=1e-4)
    d4_model.train()
    phase_a_logs = []
    t_a0 = time.time()
    step = 0
    while step < steps_a:
        idx = all_batches[step]
        ts = time.time()
        opt_a.zero_grad()
        out = d4_model(train_bin[idx], train_glob[idx])[0]
        loss, lp, lv, lo = distill_loss(out, t_pol[idx], t_val[idx], t_own[idx], train_bin[idx, 0])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(d4_model.equiv_modules.parameters()), 1.0)
        opt_a.step()
        dt_step = time.time() - ts

        if step == 0 and time_first_step_only_adjust:
            print(f"  [Timing probe] 1 training step (bs={batch_size}) took {dt_step:.2f}s", flush=True)
            # Target ~5.5 min max across 4 conditions (~80s/cond => ~45s training + eval)
            if dt_step > 2.2:
                est_steps_each = max(12, int(240.0 / (4.0 * 2.0 * dt_step)))
                if est_steps_each < steps_a:
                    print(
                        f"  [Timing probe] Adjusting steps from {steps_a}+{steps_b} to "
                        f"{est_steps_each}+{est_steps_each} to fit CPU time budget",
                        flush=True,
                    )
                    steps_a = est_steps_each
                    steps_b = est_steps_each

        if step == 0 or (step + 1) % max(1, steps_a // 3) == 0 or step == steps_a - 1:
            msg = f"  [{cond_name}] PhaseA step {step+1}/{steps_a}: loss={loss.item():.4f} (pol={lp:.4f}, val={lv:.4f}, own={lo:.4f}) dt={dt_step:.2f}s"
            print(msg, flush=True)
            phase_a_logs.append({"step": step + 1, "loss": float(loss.item()), "kl_pol": lp, "kl_val": lv, "mse_own": lo})
        step += 1
    phase_a_s = time.time() - t_a0

    d4_model.eval()
    ma, _ = evaluate_model(
        d4_model, val_bin, val_glob, val_pol_tgt, val_val_tgt, teacher_8avg=val_teacher, compute_8symm=False
    )
    print(f"  [{cond_name}] after PhaseA ({phase_a_s:.1f}s): {ma}", flush=True)

    # Phase B: restore unconstrained head parameters' requires_grad=True (never touching _constrained_param_names),
    # train all trainable_parameters() at lr=3e-4.
    for pname in unconstrained_names:
        base_param_dict[pname].requires_grad_(True)
    for pname in d4_model._constrained_param_names:
        assert not base_param_dict[pname].requires_grad

    trainable_b = d4_model.trainable_parameters()
    opt_b = torch.optim.AdamW(trainable_b, lr=3e-4, weight_decay=1e-4)
    d4_model.train()
    phase_b_logs = []
    t_b0 = time.time()
    for sb in range(steps_b):
        idx = all_batches[steps_a + sb]
        opt_b.zero_grad()
        out = d4_model(train_bin[idx], train_glob[idx])[0]
        loss, lp, lv, lo = distill_loss(out, t_pol[idx], t_val[idx], t_own[idx], train_bin[idx, 0])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable_b, 1.0)
        opt_b.step()
        if sb == 0 or (sb + 1) % max(1, steps_b // 3) == 0 or sb == steps_b - 1:
            print(
                f"  [{cond_name}] PhaseB step {sb+1}/{steps_b}: loss={loss.item():.4f} (pol={lp:.4f}, val={lv:.4f}, own={lo:.4f})",
                flush=True,
            )
            phase_b_logs.append({"step": sb + 1, "loss": float(loss.item()), "kl_pol": lp, "kl_val": lv, "mse_own": lo})
    phase_b_s = time.time() - t_b0

    std_after_b = d4_model.export_to_standard_model()
    std_after_b.use_flex_attention = False
    mb, _ = evaluate_model(
        std_after_b, val_bin, val_glob, val_pol_tgt, val_val_tgt, teacher_8avg=val_teacher, compute_8symm=True
    )
    print(f"  [{cond_name}] after PhaseB ({phase_b_s:.1f}s) 8symm: {mb}", flush=True)

    result = {
        "free_params": free_params,
        "total_params": total_params,
        "free_ratio": free_params / total_params,
        "steps_a": steps_a,
        "steps_b": steps_b,
        "phase_a_elapsed_s": round(phase_a_s, 2),
        "phase_b_elapsed_s": round(phase_b_s, 2),
        "step_0": m0,
        "after_phase_a": ma,
        "after_phase_b": mb,
        "phase_a_logs": phase_a_logs,
        "phase_b_logs": phase_b_logs,
    }
    return result, steps_a, steps_b


def verify_bin_export_roundtrip(std_model: Model, val_bin: torch.Tensor, val_glob: torch.Tensor) -> Dict[str, float]:
    """Export std_model to v17 .bin via export_model_pytorch.py and verify load_bin_gz round-trip."""
    ckpt_path = os.path.join(EXPORT_DIR, "tf2_d4_proto_tmp.ckpt")
    bin_path = os.path.join(EXPORT_DIR, "tf2_d4_proto.bin")
    torch.save({"model": std_model.state_dict(), "config": std_model.config}, ckpt_path)

    export_script = os.path.join(_KATAGO_PYTHON_DIR, "export_model_pytorch.py")
    subprocess.run(
        [
            sys.executable,
            export_script,
            "-checkpoint",
            ckpt_path,
            "-export-dir",
            EXPORT_DIR,
            "-model-name",
            "tf2-b10c384-d4-proto",
            "-filename-prefix",
            "tf2_d4_proto",
        ],
        check=True,
    )

    reloaded, info = load_transformer_from_bin_gz(bin_path, config_name="b10c384h6nbttflrs-fson-silu-rsnh", device="cpu")
    reloaded.use_flex_attention = False
    reloaded.eval()
    std_model.eval()

    x_sp = val_bin[:16]
    x_gl = val_glob[:16]
    pol_idx = [0, 5] if info.num_policy_exported == 2 else [0, 5, 6, 7]
    with torch.no_grad():
        o_std = std_model(x_sp, x_gl)[0]
        o_rel = reloaded(x_sp, x_gl)[0]
        exported_diffs = [
            float((o_std[0][:, pol_idx] - o_rel[0][:, pol_idx]).abs().max().item()),
            float((o_std[1] - o_rel[1]).abs().max().item()),
            float((o_std[2][:, :4] - o_rel[2][:, :4]).abs().max().item()),
            float((o_std[3][:, :2] - o_rel[3][:, :2]).abs().max().item()),
            float((o_std[4] - o_rel[4]).abs().max().item()),
        ]
        reload_max_diff = max(exported_diffs)

        # 8-symmetry check on reloaded .bin model
        pol0 = o_rel[0][:, 0, :]
        mask_board = x_sp[:, 0].reshape(16, 361) > 0.5
        valid_move = torch.cat([mask_board, torch.ones(16, 1, dtype=torch.bool)], dim=-1)
        symm_logit_max = 0.0
        for g in range(1, 8):
            og = reloaded(apply_symmetry(x_sp, g), x_gl)[0][0][:, 0, :]
            og_board = apply_symmetry(og[:, :361].reshape(16, 1, 19, 19), D4_INV[g]).reshape(16, 361)
            og_canon = torch.cat([og_board, og[:, 361:]], dim=-1)
            diff = float((pol0 - og_canon).abs()[valid_move].max().item())
            symm_logit_max = max(symm_logit_max, diff)

    if os.path.exists(ckpt_path):
        os.remove(ckpt_path)

    assert reload_max_diff < 1e-5, f"Reload mismatch: {reload_max_diff}"
    assert symm_logit_max < 1e-4, f"Reloaded .bin 8-symm mismatch: {symm_logit_max}"
    return {
        "bin_path": bin_path,
        "bin_bytes": os.path.getsize(bin_path),
        "version": info.version,
        "reload_max_diff": reload_max_diff,
        "reload_symm_logit_maxdiff": symm_logit_max,
    }


def main() -> None:
    torch.set_num_threads(min(16, os.cpu_count() or 4))
    t0 = time.time()

    print("Loading original tf2-b10c384 from .bin.gz ...", flush=True)
    orig_model, _ = load_transformer_from_bin_gz(BIN_GZ_PATH, device="cpu")
    orig_model.use_flex_attention = False

    # Disjoint splits from benchmark_data_1024.npz
    train_bin, train_glob, _, _ = load_npz_slice(0, 128)
    val_bin, val_glob, val_pol_tgt, val_val_tgt = load_npz_slice(128, 64)
    align_bin, align_glob, _, _ = load_npz_slice(192, 48)

    print("Precomputing 8-symmetry teacher averages on train (128) and val (64) ...", flush=True)
    t_pre = time.time()
    train_teacher = precompute_teacher_8avg(orig_model, train_bin, train_glob, batch_size=32)
    orig_val_metrics, val_teacher = evaluate_model(
        orig_model, val_bin, val_glob, val_pol_tgt, val_val_tgt, teacher_8avg=None, compute_8symm=True
    )
    print(f"Teacher precompute done in {time.time() - t_pre:.1f}s", flush=True)
    print("Original baseline on val(128:192):", json.dumps(orig_val_metrics, indent=2), flush=True)

    conditions = [
        "random_PureA1_q4r8",
        "inherit_PureA1_reg8",
        "inherit_PureA1_q4r8",
        "inherit_Hybrid_t4m2f8_q4r8",
    ]
    steps_a = 24
    steps_b = 24
    cond_results: Dict[str, object] = {}
    best_name: Optional[str] = None
    best_kl = 1e18
    best_d4_model: Optional[D4EquivariantKataGoModel] = None

    for idx, cname in enumerate(conditions):
        print(f"\n=== Condition {idx+1}/{len(conditions)}: {cname} ===", flush=True)
        tc = time.time()
        d4_model, c_info = build_condition_model(
            cname, orig_model, align_bin, align_glob, val_bin[:8], val_glob[:8]
        )
        res, steps_a, steps_b = run_distill_condition(
            cname,
            d4_model,
            train_bin,
            train_glob,
            train_teacher,
            val_bin,
            val_glob,
            val_pol_tgt,
            val_val_tgt,
            val_teacher,
            steps_a=steps_a,
            steps_b=steps_b,
            batch_size=16,
            time_first_step_only_adjust=(idx == 0),
        )
        res["build_info"] = c_info
        res["cond_total_elapsed_s"] = round(time.time() - tc, 2)
        cond_results[cname] = res

        kl_final = float(res["after_phase_b"]["vs_teacher_kl"])
        if kl_final < best_kl:
            best_kl = kl_final
            best_name = cname
            best_d4_model = d4_model

    assert best_d4_model is not None and best_name is not None
    print(f"\n=== Verifying v17 .bin export round-trip for best condition: {best_name} ===", flush=True)
    best_std = best_d4_model.export_to_standard_model()
    best_std.use_flex_attention = False
    export_check = verify_bin_export_roundtrip(best_std, val_bin, val_glob)
    print("Export round-trip check:", json.dumps(export_check, indent=2), flush=True)

    report = {
        "total_elapsed_s": round(time.time() - t0, 2),
        "splits": {"train": "0:128", "val": "128:192", "align": "192:240"},
        "orig_baseline_val": orig_val_metrics,
        "conditions": cond_results,
        "best_condition": best_name,
        "bin_export_roundtrip": export_check,
    }
    with open(REPORT_PATH, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved report to {REPORT_PATH} (total elapsed {report['total_elapsed_s']:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
