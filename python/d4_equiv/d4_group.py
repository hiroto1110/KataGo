"""Dihedral group D4 utilities matching KataGo's apply_symmetry(tensor, symm) convention."""

from __future__ import annotations

import os
import sys
from typing import Dict, List, Sequence, Tuple

import torch

_KATAGO_PYTHON_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _KATAGO_PYTHON_DIR not in sys.path:
    sys.path.insert(0, _KATAGO_PYTHON_DIR)

from katago.train.data_processing_pytorch import apply_symmetry  # noqa: E402


def _build_d4_tables() -> Tuple[List[List[int]], List[int], torch.Tensor, List[Tuple[int, ...]]]:
    """Derive D4 multiplication table, inverses, 2x2 coordinate matrices, and 3x3 patch perms
    directly from KataGo's apply_symmetry so there is zero convention ambiguity."""
    n = 5
    grid = torch.arange(n * n, dtype=torch.int64).reshape(1, 1, n, n)
    transformed = [apply_symmetry(grid, g) for g in range(8)]

    # MUL[a][b]: applying b then a equals applying MUL[a][b].
    mul: List[List[int]] = [[0] * 8 for _ in range(8)]
    for a in range(8):
        for b in range(8):
            ab = apply_symmetry(transformed[b], a)
            found = [c for c in range(8) if torch.equal(ab, transformed[c])]
            assert len(found) == 1
            mul[a][b] = found[0]

    inv: List[int] = [0] * 8
    for g in range(8):
        found = [h for h in range(8) if mul[g][h] == 0]
        assert len(found) == 1 and mul[found[0]][g] == 0
        inv[g] = found[0]

    # 2x2 orthogonal matrices M_g acting on (dx, dy)^T relative to board center:
    # If point at (dx, dy) moves to (dx', dy') under apply_symmetry(..., g), then
    # (dx', dy')^T = M_g @ (dx, dy)^T.
    # Equivalently, in tensor coordinates (y, x):
    # transformed[g][0, 0, y', x'] == grid[0, 0, y, x].
    cx = (n - 1) / 2.0
    cy = (n - 1) / 2.0
    mat2 = torch.zeros(8, 2, 2, dtype=torch.float32)
    # Use unit basis vectors around center: (+1, 0) -> (cx+1, cy), (0, +1) -> (cx, cy+1)
    vx_id = int(grid[0, 0, int(cy), int(cx) + 1].item())
    vy_id = int(grid[0, 0, int(cy) + 1, int(cx)].item())
    for g in range(8):
        tg = transformed[g][0, 0]
        pos_x = torch.nonzero(tg == vx_id, as_tuple=False)[0]
        pos_y = torch.nonzero(tg == vy_id, as_tuple=False)[0]
        # pos is (y', x')
        mat2[g, 0, 0] = float(pos_x[1].item()) - cx
        mat2[g, 1, 0] = float(pos_x[0].item()) - cy
        mat2[g, 0, 1] = float(pos_y[1].item()) - cx
        mat2[g, 1, 1] = float(pos_y[0].item()) - cy

    # Verify M_{ab} == M_a @ M_b and M_g^T M_g == I
    eye2 = torch.eye(2)
    for a in range(8):
        assert torch.allclose(mat2[a].T @ mat2[a], eye2)
        for b in range(8):
            assert torch.allclose(mat2[mul[a][b]], mat2[a] @ mat2[b])

    # 3x3 patch gather indices: (apply_symmetry(k, g)).flatten()[idx] == k.flatten()[patch_gather[g][idx]]
    k0 = torch.arange(9, dtype=torch.int64).reshape(1, 1, 3, 3)
    patch_gather: List[Tuple[int, ...]] = []
    for g in range(8):
        kg = apply_symmetry(k0, g).reshape(9).tolist()
        patch_gather.append(tuple(kg))

    return mul, inv, mat2, patch_gather


D4_MUL, D4_INV, D4_MAT2, D4_PATCH3X3_GATHER = _build_d4_tables()

# Check stabilizers of canonical vectors:
# Axis vector (1, 0): find g such that M_g @ (1, 0)^T == (1, 0)^T
_AXIS_STAB = [
    g for g in range(8)
    if torch.allclose(D4_MAT2[g] @ torch.tensor([1.0, 0.0]), torch.tensor([1.0, 0.0]))
]
assert len(_AXIS_STAB) == 2 and 0 in _AXIS_STAB
D4_STAB_AXIS_S = [g for g in _AXIS_STAB if g != 0][0]  # flip_y (7)

# Diagonal vector (1, 1): find g such that M_g @ (1, 1)^T == (1, 1)^T
_DIAG_STAB = [
    g for g in range(8)
    if torch.allclose(D4_MAT2[g] @ torch.tensor([1.0, 1.0]), torch.tensor([1.0, 1.0]))
]
assert len(_DIAG_STAB) == 2 and 0 in _DIAG_STAB
D4_STAB_DIAG_S = [g for g in _DIAG_STAB if g != 0][0]  # transpose (4)


def _build_quot4_tables(base_vec: torch.Tensor) -> Tuple[List[List[int]], List[int], List[Tuple[int, int]]]:
    """Build 4-element orbit action table, left-coset representatives c[0..3],
    and 8-element coset-factorization (c[h], s^k) mapping into D4."""
    orbit_vecs: List[torch.Tensor] = []
    coset_reps: List[int] = []
    for g in range(8):
        v = D4_MAT2[g] @ base_vec
        if not any(torch.allclose(v, ov) for ov in orbit_vecs):
            orbit_vecs.append(v)
            coset_reps.append(g)
    assert len(orbit_vecs) == 4

    # Left action: act[g][u] = index of M_g @ orbit_vecs[u]
    act: List[List[int]] = [[0] * 4 for _ in range(8)]
    for g in range(8):
        for u in range(4):
            v = D4_MAT2[g] @ orbit_vecs[u]
            found = [idx for idx, ov in enumerate(orbit_vecs) if torch.allclose(v, ov)]
            assert len(found) == 1
            act[g][u] = found[0]

    # Left representation gather[g][u] = act[inv(g)][u]
    gather: List[List[int]] = [[act[D4_INV[g]][u] for u in range(4)] for g in range(8)]

    # Also find the stabilizer element s != 0 fixing base_vec
    stab_s = [g for g in range(1, 8) if torch.allclose(D4_MAT2[g] @ base_vec, base_vec)]
    assert len(stab_s) == 1
    s = stab_s[0]
    # Pairs of D4 elements in each coset: (c_u, c_u * s)
    coset_pairs = [(c_u, D4_MUL[c_u][s]) for c_u in coset_reps]
    flat_check = sorted(x for pair in coset_pairs for x in pair)
    assert flat_check == list(range(8))
    return gather, coset_reps, coset_pairs


QUOT4_AXIS_GATHER, QUOT4_AXIS_REPS, QUOT4_AXIS_COSET_PAIRS = _build_quot4_tables(torch.tensor([1.0, 0.0]))
QUOT4_DIAG_GATHER, QUOT4_DIAG_REPS, QUOT4_DIAG_COSET_PAIRS = _build_quot4_tables(torch.tensor([1.0, 1.0]))
REG8_GATHER: List[List[int]] = [[D4_MUL[D4_INV[g]][h] for h in range(8)] for g in range(8)]


def build_channel_gather(spec: Sequence[Tuple[str, int]]) -> torch.Tensor:
    """Build (8, C) long gather index tensor for a direct sum of permutation orbits.

    spec: sequence of (kind, count), where kind in {"A1", "Quot4_axis", "Quot4_diag", "Reg8"}.
    For a channel tensor v of shape (..., C), (L_g v)[..., c] = v[..., gather[g, c]].
    """
    blocks: List[torch.Tensor] = []
    offset = 0
    for kind, count in spec:
        if count == 0:
            continue
        assert count > 0
        if kind == "A1":
            idx = torch.arange(offset, offset + count, dtype=torch.long).unsqueeze(0).expand(8, -1)
            blocks.append(idx)
            offset += count
        elif kind == "Reg8":
            base = torch.tensor(REG8_GATHER, dtype=torch.long)  # (8, 8)
            for _ in range(count):
                blocks.append(base + offset)
                offset += 8
        elif kind == "Quot4_axis":
            base = torch.tensor(QUOT4_AXIS_GATHER, dtype=torch.long)  # (8, 4)
            for _ in range(count):
                blocks.append(base + offset)
                offset += 4
        elif kind == "Quot4_diag":
            base = torch.tensor(QUOT4_DIAG_GATHER, dtype=torch.long)  # (8, 4)
            for _ in range(count):
                blocks.append(base + offset)
                offset += 4
        else:
            raise ValueError(f"Unknown orbit kind: {kind!r}")
    if not blocks:
        return torch.zeros((8, 0), dtype=torch.long)
    gather = torch.cat(blocks, dim=1).contiguous()
    # Verify homomorphism: gather[mul[a][b]] == gather[b][gather[a]]
    for a in range(8):
        for b in range(8):
            assert torch.equal(gather[D4_MUL[a][b]], gather[b][gather[a]])
    return gather


def build_head_qk_and_rope_tables(
    head_spec: Sequence[str],
    num_pairs_per_head: int = 16,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int, List[str]]:
    """Build equivariant permutation and RoPE frequency tables for an attention layer.

    head_spec: list of head-group kinds, each in:
      {"Reg8", "Quot4_axis", "Quot4_diag", "A1", "A1_q4r8", "A1_4q4"}.
      - "Reg8": occupies 8 heads, uses num_pairs_per_head independent 2D RoPE freqs (16).
      - "Quot4_axis": occupies 4 heads, uses num_pairs_per_head // 2 independent 2D RoPE freqs (8).
      - "Quot4_diag": occupies 4 heads, uses num_pairs_per_head // 2 independent 2D RoPE freqs (8).
      - "A1": occupies 1 head, uses num_pairs_per_head // 8 Reg8 RoPE freqs (2 general).
      - "A1_q4r8": occupies 1 head, splits 16 pairs into Quot4_axis(4) + Quot4_diag(4) + Reg8(8) (3 free freqs: axis, diag, gen).
      - "A1_4q4": occupies 1 head, splits 16 pairs into 2xQuot4_axis(4) + 2xQuot4_diag(4) (4 free freqs: axis, axis, diag, diag).

    Returns:
      head_gather: (8, H) head permutation gather indices
      qk_gather: (8, H * 2 * num_pairs_per_head) channel permutation gather indices for Q/K
      rope_orbit_idx: (H * num_pairs_per_head,) index into free_freqs (num_free, 2)
      rope_orbit_mat: (H * num_pairs_per_head, 2, 2) D4 matrix M_g to transform free_freqs[orbit_idx]
      num_free_freqs: total independent 2D RoPE frequencies
      free_freq_kinds: list of length num_free_freqs with entries in {"gen", "axis", "diag"}
    """
    head_blocks: List[torch.Tensor] = []
    # Map each (h, p) slot (flat index h * P + p) to its (orbit_id, group_element_g)
    slot_orbit: List[int] = []
    slot_group: List[int] = []
    free_freq_kinds: List[str] = []
    # Also track (h, p) -> linear slot index to compute qk_pair_gather (8, H*P)
    pair_gather_rows: List[List[int]] = [[] for _ in range(8)]

    h_offset = 0
    free_offset = 0
    P = num_pairs_per_head

    for kind in head_spec:
        if kind == "Reg8":
            base_h = torch.tensor(REG8_GATHER, dtype=torch.long)  # (8, 8)
            head_blocks.append(base_h + h_offset)
            # Each p in 0..P-1 is an independent Reg8 orbit across the 8 heads
            # Slot index for (local_h, p) is (h_offset + local_h) * P + p
            for local_h in range(8):
                for p in range(P):
                    slot_orbit.append(free_offset + p)
                    slot_group.append(local_h)
            for g in range(8):
                for local_h in range(8):
                    src_h = REG8_GATHER[g][local_h]
                    for p in range(P):
                        pair_gather_rows[g].append((h_offset + src_h) * P + p)
            free_freq_kinds.extend(["gen"] * P)
            h_offset += 8
            free_offset += P
        elif kind in ("Quot4_axis", "Quot4_diag"):
            assert P % 2 == 0
            q_gather = QUOT4_AXIS_GATHER if kind == "Quot4_axis" else QUOT4_DIAG_GATHER
            coset_pairs = QUOT4_AXIS_COSET_PAIRS if kind == "Quot4_axis" else QUOT4_DIAG_COSET_PAIRS
            base_h = torch.tensor(q_gather, dtype=torch.long)  # (8, 4)
            head_blocks.append(base_h + h_offset)
            n_k = P // 2
            # Map group element e in 0..7 -> (local_h in 0..3, s_bit in 0..1)
            elem_to_hs: Dict[int, Tuple[int, int]] = {}
            hs_to_elem: Dict[Tuple[int, int], int] = {}
            for local_h in range(4):
                for s_bit in range(2):
                    e = coset_pairs[local_h][s_bit]
                    elem_to_hs[e] = (local_h, s_bit)
                    hs_to_elem[(local_h, s_bit)] = e
            for local_h in range(4):
                for k in range(n_k):
                    for s_bit in range(2):
                        slot_orbit.append(free_offset + k)
                        slot_group.append(hs_to_elem[(local_h, s_bit)])
            for g in range(8):
                for local_h in range(4):
                    for k in range(n_k):
                        for s_bit in range(2):
                            e = hs_to_elem[(local_h, s_bit)]
                            src_e = REG8_GATHER[g][e]
                            src_h, src_s = elem_to_hs[src_e]
                            pair_gather_rows[g].append((h_offset + src_h) * P + (2 * k + src_s))
            free_freq_kinds.extend(["gen"] * n_k)
            h_offset += 4
            free_offset += n_k
        elif kind == "A1":
            assert P % 8 == 0
            head_blocks.append(torch.full((8, 1), h_offset, dtype=torch.long))
            n_k = P // 8
            for k in range(n_k):
                for e in range(8):
                    slot_orbit.append(free_offset + k)
                    slot_group.append(e)
            for g in range(8):
                for k in range(n_k):
                    for e in range(8):
                        src_e = REG8_GATHER[g][e]
                        pair_gather_rows[g].append(h_offset * P + (8 * k + src_e))
            free_freq_kinds.extend(["gen"] * n_k)
            h_offset += 1
            free_offset += n_k
        elif kind == "A1_q4r8":
            assert P % 16 == 0
            head_blocks.append(torch.full((8, 1), h_offset, dtype=torch.long))
            n_blk = P // 16
            for b in range(n_blk):
                orb_axis = free_offset
                orb_diag = free_offset + 1
                orb_gen = free_offset + 2
                free_freq_kinds.extend(["axis", "diag", "gen"])
                free_offset += 3
                for u in range(4):
                    slot_orbit.append(orb_axis)
                    slot_group.append(QUOT4_AXIS_REPS[u])
                for u in range(4):
                    slot_orbit.append(orb_diag)
                    slot_group.append(QUOT4_DIAG_REPS[u])
                for e in range(8):
                    slot_orbit.append(orb_gen)
                    slot_group.append(e)
            for g in range(8):
                for b in range(n_blk):
                    base = h_offset * P + 16 * b
                    for u in range(4):
                        pair_gather_rows[g].append(base + QUOT4_AXIS_GATHER[g][u])
                    for u in range(4):
                        pair_gather_rows[g].append(base + 4 + QUOT4_DIAG_GATHER[g][u])
                    for e in range(8):
                        pair_gather_rows[g].append(base + 8 + REG8_GATHER[g][e])
            h_offset += 1
        elif kind == "A1_4q4":
            assert P % 16 == 0
            head_blocks.append(torch.full((8, 1), h_offset, dtype=torch.long))
            n_blk = P // 16
            for b in range(n_blk):
                orb_ax0 = free_offset
                orb_ax1 = free_offset + 1
                orb_dg0 = free_offset + 2
                orb_dg1 = free_offset + 3
                free_freq_kinds.extend(["axis", "axis", "diag", "diag"])
                free_offset += 4
                for orb in (orb_ax0, orb_ax1):
                    for u in range(4):
                        slot_orbit.append(orb)
                        slot_group.append(QUOT4_AXIS_REPS[u])
                for orb in (orb_dg0, orb_dg1):
                    for u in range(4):
                        slot_orbit.append(orb)
                        slot_group.append(QUOT4_DIAG_REPS[u])
            for g in range(8):
                for b in range(n_blk):
                    base = h_offset * P + 16 * b
                    for u in range(4):
                        pair_gather_rows[g].append(base + QUOT4_AXIS_GATHER[g][u])
                    for u in range(4):
                        pair_gather_rows[g].append(base + 4 + QUOT4_AXIS_GATHER[g][u])
                    for u in range(4):
                        pair_gather_rows[g].append(base + 8 + QUOT4_DIAG_GATHER[g][u])
                    for u in range(4):
                        pair_gather_rows[g].append(base + 12 + QUOT4_DIAG_GATHER[g][u])
            h_offset += 1
        else:
            raise ValueError(f"Unknown head orbit kind: {kind!r}")

    head_gather = torch.cat(head_blocks, dim=1)  # (8, H)
    pair_gather = torch.tensor(pair_gather_rows, dtype=torch.long)  # (8, H*P)
    # Expand pair_gather to channel gather (8, H*P*2) keeping (2p, 2p+1) together
    qk_gather = torch.stack([pair_gather * 2, pair_gather * 2 + 1], dim=-1).reshape(8, -1)

    rope_orbit_idx = torch.tensor(slot_orbit, dtype=torch.long)
    rope_orbit_mat = D4_MAT2[torch.tensor(slot_group, dtype=torch.long)]  # (H*P, 2, 2)

    # Verify homomorphism of head_gather and qk_gather
    for a in range(8):
        for b in range(8):
            assert torch.equal(head_gather[D4_MUL[a][b]], head_gather[b][head_gather[a]])
            assert torch.equal(qk_gather[D4_MUL[a][b]], qk_gather[b][qk_gather[a]])

    # Verify RoPE equivariance for each slot's orbit kind:
    # M_g @ M_{slot_group[pair_gather[g, s]]} @ v_kind == M_{slot_group[s]} @ v_kind
    kind_vec_map = {
        "axis": torch.tensor([1.0, 0.0], dtype=torch.float32),
        "diag": torch.tensor([1.0, 1.0], dtype=torch.float32),
        "gen": torch.tensor([1.3, 0.7], dtype=torch.float32),
    }
    slot_vecs = torch.stack([kind_vec_map[free_freq_kinds[o]] for o in slot_orbit], dim=0)  # (H*P, 2)
    base_freqs = torch.bmm(rope_orbit_mat, slot_vecs.unsqueeze(-1)).squeeze(-1)  # (H*P, 2)
    for g in range(8):
        lhs = (D4_MAT2[g].unsqueeze(0) @ base_freqs[pair_gather[g]].unsqueeze(-1)).squeeze(-1)
        assert torch.allclose(lhs, base_freqs)

    return head_gather, qk_gather, rope_orbit_idx, rope_orbit_mat, free_offset, free_freq_kinds
