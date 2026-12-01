"""D4-equivariant parameterization wrapper for KataGo Transformer models."""

from __future__ import annotations

import math
import os
import sys
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import torch

_KATAGO_PYTHON_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _KATAGO_PYTHON_DIR not in sys.path:
    sys.path.insert(0, _KATAGO_PYTHON_DIR)

from katago.train import modelconfigs  # noqa: E402
from katago.train.model_pytorch import (  # noqa: E402
    Model,
    NestedBottleneckTransformerBlock,
    NormMask,
    RMSNormMask,
    TransformerAttentionBlock,
    TransformerFFNBlock,
)

from .d4_group import (  # noqa: E402
    D4_MAT2,
    D4_PATCH3X3_GATHER,
    QUOT4_AXIS_COSET_PAIRS,
    QUOT4_AXIS_GATHER,
    QUOT4_DIAG_COSET_PAIRS,
    QUOT4_DIAG_GATHER,
    REG8_GATHER,
    build_channel_gather,
    build_head_qk_and_rope_tables,
)


def _compute_1d_orbits(gather: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """Partition 0..C-1 into D4 orbits under gather (8, C).

    Returns:
      orbit_id: (C,) long tensor mapping each channel to 0..num_orbits-1
      inv_sqrt_mult: (num_orbits,) float tensor 1/sqrt(orbit_size)
      num_orbits: int
    """
    c = gather.shape[1]
    g_np = gather.tolist()
    orbit_id = [-1] * c
    sizes: List[int] = []
    oid = 0
    for idx in range(c):
        if orbit_id[idx] != -1:
            continue
        members = {g_np[g][idx] for g in range(8)}
        for m in members:
            orbit_id[m] = oid
        sizes.append(len(members))
        oid += 1
    inv_sqrt = torch.tensor([1.0 / math.sqrt(s) for s in sizes], dtype=torch.float32)
    return torch.tensor(orbit_id, dtype=torch.long), inv_sqrt, oid


def _compute_2d_orbits(
    gather_out: torch.Tensor, gather_in: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """Partition (C_out, C_in) matrix entries into D4 orbits.

    Returns:
      orbit_id: (C_out, C_in) long tensor
      inv_sqrt_mult: (num_orbits,) float tensor 1/sqrt(orbit_size)
      num_orbits: int
    """
    co = gather_out.shape[1]
    ci = gather_in.shape[1]
    # Vectorized orbit labeling via canonical min flat index across the 8 group elements
    # flat_idx(g) = gather_out[g][:, None] * ci + gather_in[g][None, :]
    canon = torch.full((co, ci), co * ci, dtype=torch.long)
    for g in range(8):
        flat_g = gather_out[g].unsqueeze(1) * ci + gather_in[g].unsqueeze(0)
        canon = torch.minimum(canon, flat_g)
    unique_canon, inverse = torch.unique(canon.reshape(-1), sorted=True, return_inverse=True)
    num_orbits = int(unique_canon.numel())
    counts = torch.bincount(inverse, minlength=num_orbits).float()
    inv_sqrt = torch.rsqrt(counts)
    return inverse.view(co, ci), inv_sqrt, num_orbits


def _compute_conv3x3_orbits(
    gather_out: torch.Tensor, gather_in: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """Partition (C_out, C_in, 3, 3) conv weights into D4 orbits."""
    co = gather_out.shape[1]
    ci = gather_in.shape[1]
    canon = torch.full((co, ci, 9), co * ci * 9, dtype=torch.long)
    for g in range(8):
        pg = torch.tensor(D4_PATCH3X3_GATHER[g], dtype=torch.long)
        flat_g = (
            (gather_out[g].view(co, 1, 1) * ci + gather_in[g].view(1, ci, 1)) * 9
            + pg.view(1, 1, 9)
        )
        canon = torch.minimum(canon, flat_g)
    unique_canon, inverse = torch.unique(canon.reshape(-1), sorted=True, return_inverse=True)
    num_orbits = int(unique_canon.numel())
    counts = torch.bincount(inverse, minlength=num_orbits).float()
    inv_sqrt = torch.rsqrt(counts)
    return inverse.view(co, ci, 3, 3), inv_sqrt, num_orbits


def build_v_head_gather(
    head_spec: Sequence[str],
    d_head: int = 32,
    quot4_a1_channels: int = 16,
    a1_head_a1_channels: int = 16,
) -> torch.Tensor:
    """Build (8, H * d_head) permutation gather for V/out_proj.

    Inside each head-group:
      - Reg8 (8h): 32 Reg8 orbits across the 8 heads (each channel c in 0..31 moves across heads).
      - Quot4_axis / Quot4_diag (4h):
          * first `quot4_a1_channels` channels per head transform as Quot4 across the 4 heads
          * remaining `(d_head - quot4_a1_channels)` channels (must be even) form Z2 pairs
            that combine with the 4 cosets into Reg8 orbits.
      - A1 (1h):
          * first `a1_head_a1_channels` channels are A1 invariants
          * remaining `(d_head - a1_head_a1_channels)` channels (must be div by 8) form Reg8 orbits.
    """
    n_q4_z2 = d_head - quot4_a1_channels
    assert n_q4_z2 >= 0 and n_q4_z2 % 2 == 0
    n_a1_reg8 = d_head - a1_head_a1_channels
    assert n_a1_reg8 >= 0 and n_a1_reg8 % 8 == 0

    h_offset = 0
    rows: List[List[int]] = [[] for _ in range(8)]
    for kind in head_spec:
        if kind == "Reg8":
            for g in range(8):
                for local_h in range(8):
                    src_h = REG8_GATHER[g][local_h]
                    base = (h_offset + src_h) * d_head
                    rows[g].extend(range(base, base + d_head))
            h_offset += 8
        elif kind in ("Quot4_axis", "Quot4_diag"):
            q_gather = QUOT4_AXIS_GATHER if kind == "Quot4_axis" else QUOT4_DIAG_GATHER
            coset_pairs = QUOT4_AXIS_COSET_PAIRS if kind == "Quot4_axis" else QUOT4_DIAG_COSET_PAIRS
            elem_to_hs: Dict[int, Tuple[int, int]] = {}
            hs_to_elem: Dict[Tuple[int, int], int] = {}
            for lh in range(4):
                for sb in range(2):
                    e = coset_pairs[lh][sb]
                    elem_to_hs[e] = (lh, sb)
                    hs_to_elem[(lh, sb)] = e
            n_pairs = n_q4_z2 // 2
            for g in range(8):
                for lh in range(4):
                    src_lh_inv = q_gather[g][lh]
                    base_inv = (h_offset + src_lh_inv) * d_head
                    # first quot4_a1_channels move strictly by head
                    rows[g].extend(range(base_inv, base_inv + quot4_a1_channels))
                    # remaining Z2 pairs
                    for k in range(n_pairs):
                        for sb in range(2):
                            e = hs_to_elem[(lh, sb)]
                            src_e = REG8_GATHER[g][e]
                            src_h, src_s = elem_to_hs[src_e]
                            rows[g].append(
                                (h_offset + src_h) * d_head + quot4_a1_channels + 2 * k + src_s
                            )
            h_offset += 4
        elif kind in ("A1", "A1_q4r8", "A1_4q4"):
            n_reg8 = n_a1_reg8 // 8
            for g in range(8):
                base = h_offset * d_head
                rows[g].extend(range(base, base + a1_head_a1_channels))
                for k in range(n_reg8):
                    for e in range(8):
                        src_e = REG8_GATHER[g][e]
                        rows[g].append(base + a1_head_a1_channels + 8 * k + src_e)
            h_offset += 1
        else:
            raise ValueError(f"Unknown head kind: {kind!r}")

    gather = torch.tensor(rows, dtype=torch.long)
    return gather


@torch.no_grad()
def _accumulate_orbit_grad(
    param: torch.nn.Parameter,
    orbit_id: torch.Tensor,
    inv_sqrt_mult: torch.Tensor,
    num_orbits: int,
    grad: torch.Tensor,
) -> None:
    """Adjoint of EquivParam forward(): scatter-sum gradients back to orbit_weights."""
    flat = grad.detach().reshape(-1).to(dtype=torch.float32, device=orbit_id.device)
    sums = torch.zeros(num_orbits, dtype=torch.float32, device=flat.device)
    sums.index_add_(0, orbit_id, flat)
    g_orb = sums * inv_sqrt_mult
    if param.grad is None:
        param.grad = g_orb.clone()
    else:
        param.grad.add_(g_orb)


class EquivParam1D(torch.nn.Module):
    """D4-equivariant 1D tensor parameterized by orbit representatives."""

    def __init__(self, gather: torch.Tensor, init_tensor: Optional[torch.Tensor] = None):
        super().__init__()
        orbit_id, inv_sqrt_mult, num_orbits = _compute_1d_orbits(gather)
        self.register_buffer("orbit_id", orbit_id)
        self.register_buffer("inv_sqrt_mult", inv_sqrt_mult)
        self.num_orbits = num_orbits
        self.out_shape = tuple(gather.shape[1:])
        self.orbit_weights = torch.nn.Parameter(torch.zeros(num_orbits, dtype=torch.float32))
        if init_tensor is not None:
            self.project_from_(init_tensor)

    @torch.no_grad()
    def project_from_(self, tensor: torch.Tensor) -> None:
        flat = tensor.detach().reshape(-1).to(dtype=torch.float32, device=self.orbit_id.device)
        sums = torch.zeros(self.num_orbits, dtype=torch.float32, device=flat.device)
        sums.index_add_(0, self.orbit_id, flat)
        # w_mean = sums / m_o, and orbit_weights = sqrt(m_o) * w_mean = sums * inv_sqrt_mult
        self.orbit_weights.copy_(sums * self.inv_sqrt_mult)

    def pull_grad_from_(self, grad: torch.Tensor) -> None:
        """Accumulate expanded-tensor gradient into orbit_weights.grad."""
        _accumulate_orbit_grad(self.orbit_weights, self.orbit_id, self.inv_sqrt_mult, self.num_orbits, grad)

    def forward(self) -> torch.Tensor:
        vals = self.orbit_weights * self.inv_sqrt_mult
        return vals[self.orbit_id]


class EquivParamTensor(torch.nn.Module):
    """D4-equivariant 2D matrix or 3x3 conv weight parameterized by orbit representatives."""

    def __init__(
        self,
        gather_out: torch.Tensor,
        gather_in: torch.Tensor,
        kernel_size: int = 1,
        init_tensor: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        if kernel_size == 1:
            orbit_id, inv_sqrt_mult, num_orbits = _compute_2d_orbits(gather_out, gather_in)
            self.out_shape = (gather_out.shape[1], gather_in.shape[1])
        elif kernel_size == 3:
            orbit_id, inv_sqrt_mult, num_orbits = _compute_conv3x3_orbits(gather_out, gather_in)
            self.out_shape = (gather_out.shape[1], gather_in.shape[1], 3, 3)
        else:
            raise ValueError(f"Unsupported kernel_size={kernel_size}")
        self.register_buffer("orbit_id", orbit_id.reshape(-1))
        self.register_buffer("inv_sqrt_mult", inv_sqrt_mult)
        self.num_orbits = num_orbits
        self.orbit_weights = torch.nn.Parameter(torch.zeros(num_orbits, dtype=torch.float32))
        if init_tensor is not None:
            self.project_from_(init_tensor)

    @torch.no_grad()
    def project_from_(self, tensor: torch.Tensor) -> None:
        flat = tensor.detach().reshape(-1).to(dtype=torch.float32, device=self.orbit_id.device)
        sums = torch.zeros(self.num_orbits, dtype=torch.float32, device=flat.device)
        sums.index_add_(0, self.orbit_id, flat)
        self.orbit_weights.copy_(sums * self.inv_sqrt_mult)

    def pull_grad_from_(self, grad: torch.Tensor) -> None:
        """Accumulate expanded-tensor gradient into orbit_weights.grad."""
        _accumulate_orbit_grad(self.orbit_weights, self.orbit_id, self.inv_sqrt_mult, self.num_orbits, grad)

    def forward(self) -> torch.Tensor:
        vals = self.orbit_weights * self.inv_sqrt_mult
        return vals[self.orbit_id].view(self.out_shape)


class EquivRoPEFreqs(torch.nn.Module):
    """D4-equivariant learnable 2D RoPE frequencies (H, P, 2)."""

    def __init__(
        self,
        head_spec: Sequence[str],
        num_pairs_per_head: int = 16,
        init_freqs: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        head_gather, _, rope_orbit_idx, rope_orbit_mat, num_free, free_freq_kinds = build_head_qk_and_rope_tables(
            head_spec, num_pairs_per_head=num_pairs_per_head
        )
        self.num_heads = head_gather.shape[1]
        self.num_pairs = num_pairs_per_head
        self.num_free = num_free
        self.free_freq_kinds = free_freq_kinds
        self.register_buffer("rope_orbit_idx", rope_orbit_idx)  # (H*P,)
        self.register_buffer("rope_orbit_mat", rope_orbit_mat)  # (H*P, 2, 2)

        proj_mats = []
        for kind in free_freq_kinds:
            if kind == "gen":
                proj_mats.append([[1.0, 0.0], [0.0, 1.0]])
            elif kind == "axis":
                proj_mats.append([[1.0, 0.0], [0.0, 0.0]])
            elif kind == "diag":
                proj_mats.append([[0.5, 0.5], [0.5, 0.5]])
            else:
                raise ValueError(f"Unknown free_freq kind: {kind!r}")
        self.register_buffer("freq_proj_mat", torch.tensor(proj_mats, dtype=torch.float32))  # (num_free, 2, 2)

        self.free_freqs = torch.nn.Parameter(torch.zeros(num_free, 2, dtype=torch.float32))
        if init_freqs is not None:
            self.project_from_(init_freqs)
        else:
            log_lo = math.log(1.0 / 50.0)
            log_hi = math.log(1.0)
            with torch.no_grad():
                f = (
                    torch.exp(torch.empty(num_free, 2).uniform_(log_lo, log_hi))
                    * (torch.randint(0, 2, (num_free, 2)) * 2 - 1).float()
                )
                f = torch.bmm(self.freq_proj_mat, f.unsqueeze(-1)).squeeze(-1)
                self.free_freqs.copy_(f)

    @torch.no_grad()
    def project_from_(self, freqs: torch.Tensor) -> None:
        """Reynolds projection: free_freqs[o] = P_stab[o] @ mean_{s in orbit o} M_s^T @ freqs[s]."""
        flat = freqs.detach().reshape(self.num_heads * self.num_pairs, 2).to(
            dtype=torch.float32, device=self.rope_orbit_idx.device
        )
        # M_s^T @ flat[s]
        pulled = torch.bmm(self.rope_orbit_mat.transpose(-2, -1), flat.unsqueeze(-1)).squeeze(-1)
        sums = torch.zeros(self.num_free, 2, dtype=torch.float32, device=flat.device)
        counts = torch.zeros(self.num_free, 1, dtype=torch.float32, device=flat.device)
        sums.index_add_(0, self.rope_orbit_idx, pulled)
        counts.index_add_(0, self.rope_orbit_idx, torch.ones(flat.shape[0], 1, device=flat.device))
        raw_mean = sums / counts.clamp(min=1.0)
        projected = torch.bmm(self.freq_proj_mat, raw_mean.unsqueeze(-1)).squeeze(-1)
        self.free_freqs.copy_(projected)

    @torch.no_grad()
    def pull_grad_from_(self, grad: torch.Tensor) -> None:
        """Adjoint of EquivRoPEFreqs forward(): accumulate expanded grad into free_freqs.grad."""
        flat = grad.detach().reshape(self.num_heads * self.num_pairs, 2).to(
            dtype=torch.float32, device=self.rope_orbit_idx.device
        )
        g_sel = torch.bmm(self.rope_orbit_mat.transpose(-2, -1), flat.unsqueeze(-1)).squeeze(-1)
        g_eff = torch.zeros(self.num_free, 2, dtype=torch.float32, device=flat.device)
        g_eff.index_add_(0, self.rope_orbit_idx, g_sel)
        g_free = torch.bmm(self.freq_proj_mat.transpose(-2, -1), g_eff.unsqueeze(-1)).squeeze(-1)
        if self.free_freqs.grad is None:
            self.free_freqs.grad = g_free.clone()
        else:
            self.free_freqs.grad.add_(g_free)

    def forward(self) -> torch.Tensor:
        eff_free = torch.bmm(self.freq_proj_mat, self.free_freqs.unsqueeze(-1)).squeeze(-1)
        selected = eff_free[self.rope_orbit_idx]  # (H*P, 2)
        expanded = torch.bmm(self.rope_orbit_mat, selected.unsqueeze(-1)).squeeze(-1)
        return expanded.view(self.num_heads, self.num_pairs, 2)


@dataclass
class D4ArchSpec:
    """Representation specification for all layers of a D4-equivariant KataGo Transformer."""

    trunk_spec: List[Tuple[str, int]]
    mid_spec: List[Tuple[str, int]]
    ffn_spec: List[Tuple[str, int]]
    # List of head_spec per Attention subblock (length = sum(internal_length) = 20 for tf2-b10c384)
    attn_head_specs: List[List[str]]
    quot4_v_a1_channels: int = 16
    a1_head_v_a1_channels: int = 16

    @staticmethod
    def make_tf2_b10c384(
        n_reg8_trunk: int = 4,
        n_reg8_mid: int = 2,
        n_reg8_ffn: int = 8,
        attn_head_specs: Optional[List[List[str]]] = None,
        quot4_v_a1_channels: int = 16,
        a1_head_v_a1_channels: int = 16,
    ) -> "D4ArchSpec":
        assert 0 <= n_reg8_trunk * 8 <= 384
        assert 0 <= n_reg8_mid * 8 <= 192
        assert 0 <= n_reg8_ffn * 8 <= 512
        trunk_spec = [("A1", 384 - 8 * n_reg8_trunk), ("Reg8", n_reg8_trunk)]
        mid_spec = [("A1", 192 - 8 * n_reg8_mid), ("Reg8", n_reg8_mid)]
        ffn_spec = [("A1", 512 - 8 * n_reg8_ffn), ("Reg8", n_reg8_ffn)]
        if attn_head_specs is None:
            # Default: alternate Quot4_axis + 2xA1 and Quot4_diag + 2xA1 across the 20 attn subblocks
            attn_head_specs = [
                (["Quot4_axis", "A1", "A1"] if idx % 2 == 0 else ["Quot4_diag", "A1", "A1"])
                for idx in range(20)
            ]
        assert len(attn_head_specs) == 20
        return D4ArchSpec(
            trunk_spec=trunk_spec,
            mid_spec=mid_spec,
            ffn_spec=ffn_spec,
            attn_head_specs=attn_head_specs,
            quot4_v_a1_channels=quot4_v_a1_channels,
            a1_head_v_a1_channels=a1_head_v_a1_channels,
        )


class D4EquivariantKataGoModel(torch.nn.Module):
    """Wraps a KataGo Model with strict D4-equivariant orbit parameterizations.

    All equivariant parameters live in `equiv_params` (EquivParam1D / EquivParamTensor / EquivRoPEFreqs),
    and unconstrained head parameters live in `base_model`'s head modules (after the 1x1 head entry
    convs, which are themselves D4-constrained to output A1 channels).
    """

    def __init__(
        self,
        config: modelconfigs.ModelConfig,
        arch_spec: D4ArchSpec,
        pos_len: int = 19,
        base_model: Optional[Model] = None,
    ):
        super().__init__()
        self.config = dict(config)
        self.arch_spec = arch_spec
        self.pos_len = pos_len

        if base_model is None:
            base_model = Model(self.config, pos_len=pos_len)
            base_model.initialize()
        # Keep base_model structure, disable flex attention by default on CPU if needed (caller controls)
        self.base_model = base_model

        # Build D4 permutation gathers
        g_in_spatial = build_channel_gather([("A1", 22)])
        g_in_global = build_channel_gather([("A1", 19)])
        g_trunk = build_channel_gather(arch_spec.trunk_spec)
        g_mid = build_channel_gather(arch_spec.mid_spec)
        g_ffn = build_channel_gather(arch_spec.ffn_spec)
        assert g_trunk.shape[1] == base_model.c_trunk
        assert g_mid.shape[1] == base_model.c_mid
        assert g_ffn.shape[1] == config["transformer_ffn_channels"]

        self.equiv_modules = torch.nn.ModuleDict()
        # Map: param_name in base_model -> equiv module key in equiv_modules, plus optional shape wrapper
        self._param_binding: Dict[str, Tuple[str, Tuple[int, ...]]] = {}
        self._constrained_param_names = set()

        def bind_1d(param_name: str, gather: torch.Tensor, init_t: torch.Tensor, view_shape: Tuple[int, ...]):
            key = param_name.replace(".", "__")
            self.equiv_modules[key] = EquivParam1D(gather, init_tensor=init_t)
            self._param_binding[param_name] = (key, view_shape)
            self._constrained_param_names.add(param_name)

        def bind_2d(
            param_name: str,
            g_out: torch.Tensor,
            g_in: torch.Tensor,
            init_t: torch.Tensor,
            view_shape: Tuple[int, ...],
            kernel_size: int = 1,
        ):
            key = param_name.replace(".", "__")
            self.equiv_modules[key] = EquivParamTensor(
                g_out, g_in, kernel_size=kernel_size, init_tensor=init_t
            )
            self._param_binding[param_name] = (key, view_shape)
            self._constrained_param_names.add(param_name)

        # 1. Input stem
        bind_2d(
            "conv_spatial.weight",
            g_trunk,
            g_in_spatial,
            base_model.conv_spatial.weight.data,
            tuple(base_model.conv_spatial.weight.shape),
            kernel_size=3,
        )
        bind_2d(
            "linear_global.weight",
            g_trunk,
            g_in_global,
            base_model.linear_global.weight.data,
            tuple(base_model.linear_global.weight.shape),
            kernel_size=1,
        )

        # 2. Trunk blocks
        attn_idx = 0
        for b_idx, block in enumerate(base_model.blocks):
            assert isinstance(block, NestedBottleneckTransformerBlock)
            p_prefix = f"blocks.{b_idx}.normactconvp"
            if block.normactconvp.norm.gamma is not None:
                bind_1d(p_prefix + ".norm.gamma", g_trunk, block.normactconvp.norm.gamma.data, (1, base_model.c_trunk, 1, 1))
            bind_1d(p_prefix + ".norm.beta", g_trunk, block.normactconvp.norm.beta.data, (1, base_model.c_trunk, 1, 1))
            bind_2d(
                p_prefix + ".conv.weight",
                g_mid,
                g_trunk,
                block.normactconvp.conv.weight.data.squeeze(-1).squeeze(-1),
                tuple(block.normactconvp.conv.weight.shape),
            )

            for s_idx, sub in enumerate(block.blockstack):
                s_prefix = f"blocks.{b_idx}.blockstack.{s_idx}"
                if isinstance(sub, TransformerAttentionBlock):
                    h_spec = arch_spec.attn_head_specs[attn_idx]
                    attn_idx += 1
                    d_head = sub.q_head_dim
                    assert d_head == sub.v_head_dim and sub.num_heads == sub.num_kv_heads
                    _, g_qk, _, _, _, _ = build_head_qk_and_rope_tables(h_spec, num_pairs_per_head=d_head // 2)
                    g_v = build_v_head_gather(
                        h_spec,
                        d_head=d_head,
                        quot4_a1_channels=arch_spec.quot4_v_a1_channels,
                        a1_head_a1_channels=arch_spec.a1_head_v_a1_channels,
                    )
                    bind_1d(s_prefix + ".norm1.weight", g_mid, sub.norm1.weight.data, (base_model.c_mid,))
                    bind_2d(s_prefix + ".q_proj.weight", g_qk, g_mid, sub.q_proj.weight.data, tuple(sub.q_proj.weight.shape))
                    bind_2d(s_prefix + ".k_proj.weight", g_qk, g_mid, sub.k_proj.weight.data, tuple(sub.k_proj.weight.shape))
                    bind_2d(s_prefix + ".v_proj.weight", g_v, g_mid, sub.v_proj.weight.data, tuple(sub.v_proj.weight.shape))
                    bind_2d(s_prefix + ".out_proj.weight", g_mid, g_v, sub.out_proj.weight.data, tuple(sub.out_proj.weight.shape))

                    rope_key = (s_prefix + ".rope_freqs").replace(".", "__")
                    self.equiv_modules[rope_key] = EquivRoPEFreqs(
                        h_spec, num_pairs_per_head=d_head // 2, init_freqs=sub.rope_freqs.data
                    )
                    self._param_binding[s_prefix + ".rope_freqs"] = (rope_key, tuple(sub.rope_freqs.shape))
                    self._constrained_param_names.add(s_prefix + ".rope_freqs")
                elif isinstance(sub, TransformerFFNBlock):
                    bind_1d(s_prefix + ".norm.weight", g_mid, sub.norm.weight.data, (base_model.c_mid,))
                    bind_2d(s_prefix + ".ffn_linear1.weight", g_ffn, g_mid, sub.ffn_linear1.weight.data, tuple(sub.ffn_linear1.weight.shape))
                    if sub.use_swiglu:
                        bind_2d(
                            s_prefix + ".ffn_linear_gate.weight",
                            g_ffn,
                            g_mid,
                            sub.ffn_linear_gate.weight.data,
                            tuple(sub.ffn_linear_gate.weight.shape),
                        )
                    bind_2d(s_prefix + ".ffn_linear2.weight", g_mid, g_ffn, sub.ffn_linear2.weight.data, tuple(sub.ffn_linear2.weight.shape))
                else:
                    raise TypeError(f"Unsupported subblock {type(sub)}")

            q_prefix = f"blocks.{b_idx}.normactconvq"
            if block.normactconvq.norm.gamma is not None:
                bind_1d(q_prefix + ".norm.gamma", g_mid, block.normactconvq.norm.gamma.data, (1, base_model.c_mid, 1, 1))
            bind_1d(q_prefix + ".norm.beta", g_mid, block.normactconvq.norm.beta.data, (1, base_model.c_mid, 1, 1))
            bind_2d(
                q_prefix + ".conv.weight",
                g_trunk,
                g_mid,
                block.normactconvq.conv.weight.data.squeeze(-1).squeeze(-1),
                tuple(block.normactconvq.conv.weight.shape),
            )

        assert attn_idx == len(arch_spec.attn_head_specs)

        # 3. Trunk final norm
        if base_model.trunk_final_rmsnorm:
            ntf = base_model.norm_trunkfinal
            assert isinstance(ntf, RMSNormMask) and ntf.spatial
            bind_1d("norm_trunkfinal.gamma", g_trunk, ntf.gamma.data, (base_model.c_trunk,))
            bind_1d("norm_trunkfinal.beta", g_trunk, ntf.beta.data, (base_model.c_trunk,))
        else:
            ntf = base_model.norm_trunkfinal
            assert isinstance(ntf, NormMask)
            if ntf.gamma is not None:
                bind_1d("norm_trunkfinal.gamma", g_trunk, ntf.gamma.data, (1, base_model.c_trunk, 1, 1))
            bind_1d("norm_trunkfinal.beta", g_trunk, ntf.beta.data, (1, base_model.c_trunk, 1, 1))

        # 4. Head entry 1x1 convs -> map trunk_spec to A1!
        g_p1 = build_channel_gather([("A1", base_model.c_p1)])
        g_g1 = build_channel_gather([("A1", base_model.c_g1)])
        g_v1 = build_channel_gather([("A1", base_model.c_v1)])
        g_2 = build_channel_gather([("A1", 2)])
        g_4 = build_channel_gather([("A1", 4)])

        ph = base_model.policy_head
        bind_2d("policy_head.conv1p.weight", g_p1, g_trunk, ph.conv1p.weight.data.squeeze(-1).squeeze(-1), tuple(ph.conv1p.weight.shape))
        bind_2d("policy_head.conv1g.weight", g_g1, g_trunk, ph.conv1g.weight.data.squeeze(-1).squeeze(-1), tuple(ph.conv1g.weight.shape))

        vh = base_model.value_head
        bind_2d("value_head.conv1.weight", g_v1, g_trunk, vh.conv1.weight.data.squeeze(-1).squeeze(-1), tuple(vh.conv1.weight.shape))
        bind_2d("value_head.conv_futurepos.weight", g_2, g_trunk, vh.conv_futurepos.weight.data.squeeze(-1).squeeze(-1), tuple(vh.conv_futurepos.weight.shape))
        bind_2d("value_head.conv_seki.weight", g_4, g_trunk, vh.conv_seki.weight.data.squeeze(-1).squeeze(-1), tuple(vh.conv_seki.weight.shape))

        # Freeze original Parameters that are now driven by equiv_modules so optimizers don't update them directly
        base_param_map = dict(base_model.named_parameters())
        self._unconstrained_param_names: List[str] = [
            pname
            for pname, param in base_model.named_parameters()
            if pname not in self._constrained_param_names and param.requires_grad
        ]
        self._binding_list: List[Tuple[torch.nn.Parameter, torch.nn.Module, Tuple[int, ...]]] = [
            (base_param_map[pname], self.equiv_modules[key], view_shape)
            for pname, (key, view_shape) in self._param_binding.items()
        ]
        for pname, param in base_model.named_parameters():
            if pname in self._constrained_param_names:
                param.requires_grad_(False)

    def trainable_parameters(self) -> List[torch.nn.Parameter]:
        """All unconstrained base head parameters + all D4 orbit parameters."""
        params: List[torch.nn.Parameter] = list(self.equiv_modules.parameters())
        for pname, p in self.base_model.named_parameters():
            if pname not in self._constrained_param_names and p.requires_grad:
                params.append(p)
        return params

    def all_trainable_parameters(self) -> List[torch.nn.Parameter]:
        """All D4 orbit parameters plus all originally-unconstrained head parameters."""
        base_param_map = dict(self.base_model.named_parameters())
        params: List[torch.nn.Parameter] = list(self.equiv_modules.parameters())
        for pname in self._unconstrained_param_names:
            params.append(base_param_map[pname])
        return params

    def set_native_grad_flags(self, train_constrained: bool, train_unconstrained: bool) -> None:
        """Toggle requires_grad on base_model and equiv_modules for direct compiled base_model execution."""
        base_param_map = dict(self.base_model.named_parameters())
        for base_param, _, _ in self._binding_list:
            base_param.requires_grad_(train_constrained)
        for pname in self._unconstrained_param_names:
            base_param_map[pname].requires_grad_(train_unconstrained)
        for p in self.equiv_modules.parameters():
            p.requires_grad_(train_constrained)

    def _build_functional_params(self) -> Dict[str, torch.Tensor]:
        params: Dict[str, torch.Tensor] = {}
        for pname, p in self.base_model.named_parameters():
            if pname in self._param_binding:
                key, view_shape = self._param_binding[pname]
                params[pname] = self.equiv_modules[key]().view(view_shape)
            else:
                params[pname] = p
        for bname, buf in self.base_model.named_buffers():
            params[bname] = buf
        return params

    def forward(self, input_spatial: torch.Tensor, input_global: torch.Tensor):
        params = self._build_functional_params()
        return torch.func.functional_call(self.base_model, params, (input_spatial, input_global))

    @torch.no_grad()
    def sync_into_base_model(self) -> None:
        """Materialize all equivariant weights into base_model's Parameters."""
        for base_param, equiv_mod, view_shape in self._binding_list:
            base_param.data.copy_(equiv_mod().view(view_shape))

    @torch.no_grad()
    def pull_grads_from_base_model(self, zero_base_grads: bool = True) -> None:
        """Pull expanded Parameter gradients from base_model back into equiv_modules."""
        for base_param, equiv_mod, _ in self._binding_list:
            if base_param.grad is not None:
                equiv_mod.pull_grad_from_(base_param.grad)
                if zero_base_grads:
                    base_param.grad = None

    @torch.no_grad()
    def export_to_standard_model(self) -> Model:
        """Return a fresh standard KataGo Model with expanded equivariant weights."""
        self.sync_into_base_model()
        std_model = Model(self.config, pos_len=self.pos_len)
        std_model.initialize()
        std_model.load_state_dict(self.base_model.state_dict())
        std_model.eval()
        return std_model

    def count_equiv_and_total_params(self) -> Tuple[int, int]:
        equiv_free = sum(p.numel() for p in self.equiv_modules.parameters())
        head_free = sum(
            p.numel() for n, p in self.base_model.named_parameters() if n not in self._constrained_param_names
        )
        return equiv_free + head_free, sum(p.numel() for p in self.base_model.parameters())
