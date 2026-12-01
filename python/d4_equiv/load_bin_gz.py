"""Reverse loader from KataGo exported .bin.gz (v17) models into PyTorch Model."""

from __future__ import annotations

import gzip
import os
import struct
import sys
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

_KATAGO_PYTHON_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _KATAGO_PYTHON_DIR not in sys.path:
    sys.path.insert(0, _KATAGO_PYTHON_DIR)

from katago.train import modelconfigs  # noqa: E402
from katago.train.model_pytorch import (  # noqa: E402
    BiasMask,
    Model,
    NestedBottleneckTransformerBlock,
    NormMask,
    RMSNormMask,
    TransformerAttentionBlock,
    TransformerFFNBlock,
)


class _BinModelReader:
    """Sequential reader for KataGo's mixed ASCII/binary .bin/.bin.gz format."""

    def __init__(self, data: bytes):
        self.data = data
        self.pos = 0
        self.n = len(data)

    def _skip_ws(self) -> None:
        while self.pos < self.n and self.data[self.pos] in (9, 10, 13, 32):
            self.pos += 1

    def read_token(self) -> str:
        self._skip_ws()
        start = self.pos
        while self.pos < self.n and self.data[self.pos] not in (9, 10, 13, 32):
            self.pos += 1
        if start == self.pos:
            raise EOFError(f"Unexpected EOF at byte {self.pos}")
        return self.data[start : self.pos].decode("ascii")

    def read_int(self) -> int:
        return int(self.read_token())

    def read_float(self) -> float:
        return float(self.read_token())

    def read_floats(self, num_floats: int, name: str = "") -> torch.Tensor:
        self._skip_ws()
        if self.data[self.pos : self.pos + 5] == b"@BIN@":
            self.pos += 5
            nbytes = num_floats * 4
            if self.pos + nbytes > self.n:
                raise EOFError(f"Truncated @BIN@ block for {name}")
            arr = np.frombuffer(self.data, dtype="<f4", count=num_floats, offset=self.pos).copy()
            self.pos += nbytes
            return torch.from_numpy(arr)
        vals = [self.read_float() for _ in range(num_floats)]
        return torch.tensor(vals, dtype=torch.float32)

    def expect_token(self, expected: str) -> None:
        got = self.read_token()
        if got != expected:
            raise ValueError(f"Expected token {expected!r}, got {got!r} near byte {self.pos}")


@dataclass
class LoadedBinInfo:
    model_name: str
    version: int
    config_name: str
    original_ffn_dims: List[int]
    trunk_norm_kind: int
    num_policy_exported: int


def _read_conv_into(reader: _BinModelReader, expected_name: str, conv: torch.nn.Conv2d) -> None:
    name = reader.read_token()
    assert name == expected_name, f"Expected {expected_name}, got {name}"
    diam_y = reader.read_int()
    diam_x = reader.read_int()
    ic = reader.read_int()
    oc = reader.read_int()
    dil_y = reader.read_int()
    dil_x = reader.read_int()
    assert dil_y == 1 and dil_x == 1
    assert tuple(conv.weight.shape) == (oc, ic, diam_y, diam_x), (
        f"{name}: shape mismatch file={(oc, ic, diam_y, diam_x)} model={tuple(conv.weight.shape)}"
    )
    w = reader.read_floats(diam_y * diam_x * ic * oc, name=name)
    w = w.view(diam_y, diam_x, ic, oc).permute(3, 2, 0, 1).contiguous()
    with torch.no_grad():
        conv.weight.copy_(w)


def _read_matmul_tensor(reader: _BinModelReader, expected_name: str) -> torch.Tensor:
    name = reader.read_token()
    assert name == expected_name, f"Expected {expected_name}, got {name}"
    ic = reader.read_int()
    oc = reader.read_int()
    w = reader.read_floats(ic * oc, name=name)
    return w.view(ic, oc).permute(1, 0).contiguous()


def _read_matmul_into(reader: _BinModelReader, expected_name: str, linear: torch.nn.Linear) -> None:
    w = _read_matmul_tensor(reader, expected_name)
    assert tuple(linear.weight.shape) == tuple(w.shape), (
        f"{expected_name}: shape mismatch file={tuple(w.shape)} model={tuple(linear.weight.shape)}"
    )
    with torch.no_grad():
        linear.weight.copy_(w)


def _read_matbias_tensor(reader: _BinModelReader, expected_name: str) -> torch.Tensor:
    name = reader.read_token()
    assert name == expected_name, f"Expected {expected_name}, got {name}"
    oc = reader.read_int()
    return reader.read_floats(oc, name=name)


def _read_matbias_into(reader: _BinModelReader, expected_name: str, linear: torch.nn.Linear) -> None:
    b = _read_matbias_tensor(reader, expected_name)
    assert linear.bias is not None and tuple(linear.bias.shape) == tuple(b.shape)
    with torch.no_grad():
        linear.bias.copy_(b)


def _read_activation(reader: _BinModelReader, expected_name: str, module: torch.nn.Module) -> None:
    name = reader.read_token()
    assert name == expected_name, f"Expected {expected_name}, got {name}"
    act_str = reader.read_token()
    expected_map = {
        torch.nn.ReLU: "ACTIVATION_RELU",
        torch.nn.Mish: "ACTIVATION_MISH",
        torch.nn.SiLU: "ACTIVATION_SILU",
        torch.nn.Identity: "ACTIVATION_IDENTITY",
    }
    for cls, tag in expected_map.items():
        if isinstance(module, cls):
            assert act_str == tag, f"{name}: expected {tag}, got {act_str}"
            return
    raise ValueError(f"Unsupported activation module {type(module)} at {name}")


def _read_bn_or_bias_into(reader: _BinModelReader, expected_name: str, norm_mod: torch.nn.Module) -> None:
    name = reader.read_token()
    assert name == expected_name, f"Expected {expected_name}, got {name}"
    c_in = reader.read_int()
    eps = reader.read_float()
    has_gamma_or_scale = reader.read_int() != 0
    has_beta = reader.read_int() != 0
    assert c_in == norm_mod.c_in
    mean = reader.read_floats(c_in, name=name + ".mean")
    var = reader.read_floats(c_in, name=name + ".var")
    gamma_exp = reader.read_floats(c_in, name=name + ".gamma") if has_gamma_or_scale else None
    beta = reader.read_floats(c_in, name=name + ".beta") if has_beta else torch.zeros(c_in)

    with torch.no_grad():
        if isinstance(norm_mod, NormMask):
            if norm_mod.is_using_batchnorm:
                norm_mod.running_mean.copy_(mean)
                norm_mod.running_std.copy_(torch.sqrt(var + eps))
            if norm_mod.gamma is not None:
                assert gamma_exp is not None
                scale = 1.0 if norm_mod.scale is None else float(norm_mod.scale)
                val = gamma_exp / scale
                if norm_mod.gamma_weight_decay_center_1:
                    val = val - 1.0
                norm_mod.gamma.copy_(val.view(1, c_in, 1, 1))
            elif has_gamma_or_scale:
                assert norm_mod.scale is not None
                max_diff = float((gamma_exp - float(norm_mod.scale)).abs().max().item())
                assert max_diff < 1e-4, f"{name}: scale mismatch {max_diff}"
            norm_mod.beta.copy_(beta.view(1, c_in, 1, 1))
        elif isinstance(norm_mod, BiasMask):
            if has_gamma_or_scale:
                norm_mod.set_scale(float(gamma_exp[0].item()))
            norm_mod.beta.copy_(beta.view(1, c_in, 1, 1))
        else:
            raise TypeError(f"Unexpected norm module {type(norm_mod)}")


def _read_rmsnorm_mask_into(reader: _BinModelReader, expected_name: str, rms: RMSNormMask) -> None:
    name = reader.read_token()
    assert name == expected_name, f"Expected {expected_name}, got {name}"
    c_in = reader.read_int()
    eps = reader.read_float()
    spatial = reader.read_int() != 0
    cgroup_size = reader.read_int()
    assert c_in == rms.c_in
    assert abs(eps - rms.eps) < 1e-9
    assert spatial == rms.spatial
    assert (cgroup_size == 0 and rms.cgroup_size is None) or (cgroup_size == rms.cgroup_size)
    gamma = reader.read_floats(c_in, name=name + ".gamma")
    beta = reader.read_floats(c_in, name=name + ".beta")
    with torch.no_grad():
        if not spatial:
            rms.norm.weight.copy_(gamma)
        else:
            rms.gamma.copy_(gamma)
        rms.beta.copy_(beta)


def _read_transformer_norm_into(reader: _BinModelReader, expected_name: str, rms: torch.nn.RMSNorm) -> None:
    name = reader.read_token()
    assert name == expected_name, f"Expected {expected_name}, got {name}"
    c_in = reader.read_int()
    eps = reader.read_float()
    assert tuple(rms.weight.shape) == (c_in,)
    assert abs(eps - rms.eps) < 1e-9
    w = reader.read_floats(c_in, name=name)
    with torch.no_grad():
        rms.weight.copy_(w)


def _read_normactconv_into(reader: _BinModelReader, prefix: str, nac) -> None:
    assert nac.c_gpool is None and nac.convpool is None and nac.conv1x1 is None
    _read_bn_or_bias_into(reader, prefix + ".norm", nac.norm)
    _read_activation(reader, prefix + ".act", nac.act)
    _read_conv_into(reader, prefix + ".conv", nac.conv)


def _read_transformer_attention_into(
    reader: _BinModelReader, prefix: str, block: TransformerAttentionBlock
) -> None:
    reader.expect_token("transformer_attention_block")
    name = reader.read_token()
    assert name == prefix, f"Expected {prefix}, got {name}"
    num_heads = reader.read_int()
    num_kv_heads = reader.read_int()
    q_head_dim = reader.read_int()
    v_head_dim = reader.read_int()
    use_rope = reader.read_int() != 0
    learnable_rope = reader.read_int() != 0
    assert (num_heads, num_kv_heads, q_head_dim, v_head_dim, use_rope, learnable_rope) == (
        block.num_heads,
        block.num_kv_heads,
        block.q_head_dim,
        block.v_head_dim,
        block.use_rope,
        block.learnable_rope,
    )
    _read_transformer_norm_into(reader, prefix + ".norm1", block.norm1)
    _read_matmul_into(reader, prefix + ".q_proj", block.q_proj)
    _read_matmul_into(reader, prefix + ".k_proj", block.k_proj)
    _read_matmul_into(reader, prefix + ".v_proj", block.v_proj)
    _read_matmul_into(reader, prefix + ".out_proj", block.out_proj)

    if use_rope:
        if learnable_rope:
            reader.expect_token(prefix + ".rope_freqs")
            r_h = reader.read_int()
            r_p = reader.read_int()
            r_2 = reader.read_int()
            assert (r_h, r_p, r_2) == tuple(block.rope_freqs.shape)
            freqs = reader.read_floats(r_h * r_p * 2, name=prefix + ".rope_freqs")
            with torch.no_grad():
                block.rope_freqs.copy_(freqs.view(r_h, r_p, 2))
        else:
            reader.expect_token(prefix + ".rope_theta")
            theta = reader.read_float()
            assert abs(theta - block.rope_theta) < 1e-5


def _read_transformer_ffn_into(
    reader: _BinModelReader, prefix: str, block: TransformerFFNBlock, original_ffn_dims: List[int]
) -> None:
    reader.expect_token("transformer_ffn_block")
    name = reader.read_token()
    assert name == prefix, f"Expected {prefix}, got {name}"
    c_main = reader.read_int()
    ffn_dim_file = reader.read_int()
    use_swiglu = reader.read_int() != 0
    assert c_main == block.c_main
    assert use_swiglu == block.use_swiglu
    assert ffn_dim_file <= block.ffn_dim, (
        f"{prefix}: file ffn_dim={ffn_dim_file} > model ffn_dim={block.ffn_dim}"
    )
    original_ffn_dims.append(ffn_dim_file)

    _read_transformer_norm_into(reader, prefix + ".norm", block.norm)
    w1 = _read_matmul_tensor(reader, prefix + ".ffn_linear1")
    wg = _read_matmul_tensor(reader, prefix + ".ffn_linear_gate") if use_swiglu else None
    w2 = _read_matmul_tensor(reader, prefix + ".ffn_linear2")
    assert w1.shape == (ffn_dim_file, c_main)
    assert w2.shape == (c_main, ffn_dim_file)

    with torch.no_grad():
        block.ffn_linear1.weight.zero_()
        block.ffn_linear1.weight[:ffn_dim_file, :].copy_(w1)
        if use_swiglu:
            assert wg.shape == (ffn_dim_file, c_main)
            block.ffn_linear_gate.weight.zero_()
            block.ffn_linear_gate.weight[:ffn_dim_file, :].copy_(wg)
        block.ffn_linear2.weight.zero_()
        block.ffn_linear2.weight[:, :ffn_dim_file].copy_(w2)


def _infer_config_name(
    model_name: str,
    trunk_norm_kind: int,
    num_blocks: int = 0,
    c_trunk: int = 0,
    c_mid: int = 0,
) -> str:
    # e.g. "b10c384h6nbttflrs" + "-fson-silu-rsnh" (or "-fson-silu")
    if model_name in modelconfigs.config_of_name:
        suffix = "-fson-silu-rsnh" if trunk_norm_kind >= 1 else "-fson-silu"
        cand = model_name + suffix
        if cand in modelconfigs.config_of_name:
            return cand
        return model_name
    if (num_blocks, c_trunk, c_mid) == (10, 384, 192):
        return "b10c384h6nbttflrs-fson-silu-rsnh" if trunk_norm_kind >= 1 else "b10c384h6nbttflrs-fson-silu"
    raise ValueError(f"Unknown exported model_name {model_name!r}")


def load_transformer_from_bin_gz(
    bin_gz_path: str,
    config_name: Optional[str] = None,
    pos_len: int = 19,
    device: str = "cpu",
) -> Tuple[Model, LoadedBinInfo]:
    """Load a KataGo v17 transformer .bin.gz file into a PyTorch Model."""
    if bin_gz_path.endswith(".gz"):
        with gzip.open(bin_gz_path, "rb") as f:
            raw = f.read()
    else:
        with open(bin_gz_path, "rb") as f:
            raw = f.read()

    reader = _BinModelReader(raw)
    model_name = reader.read_token()
    version = reader.read_int()
    num_bin_features = reader.read_int()
    num_global_features = reader.read_int()
    assert version == 17, f"Expected model version 17, got {version}"
    assert num_bin_features == 22 and num_global_features == 19

    # 7 score multipliers
    multipliers = [reader.read_float() for _ in range(7)]
    meta_encoder_version = reader.read_int()
    assert meta_encoder_version == 0, "Metadata encoder not supported in reverse loader"
    prefer_pass_alive_suicide = reader.read_int()
    prefer_exclude_adj_atari = reader.read_int()
    for _ in range(5):
        _ = reader.read_int()

    reader.expect_token("trunk")
    num_blocks = reader.read_int()
    c_trunk = reader.read_int()
    c_mid = reader.read_int()
    _c_mid_minus_gpool = reader.read_int()
    _c_gpool1 = reader.read_int()
    _c_gpool2 = reader.read_int()
    trunk_norm_kind = reader.read_int()
    for _ in range(5):
        _ = reader.read_int()

    if config_name is None:
        config_name = _infer_config_name(
            model_name, trunk_norm_kind, num_blocks=num_blocks, c_trunk=c_trunk, c_mid=c_mid
        )

    config = dict(modelconfigs.config_of_name[config_name])
    if prefer_pass_alive_suicide:
        config["always_compute_pass_alive_under_suicide_rules"] = True
    if prefer_exclude_adj_atari:
        config["exclude_territory_adjacent_to_atari"] = True

    model = Model(config, pos_len=pos_len)
    model.initialize()
    model.to(device)

    assert len(model.blocks) == num_blocks
    assert model.c_trunk == c_trunk and model.c_mid == c_mid
    assert abs(model.td_score_multiplier - multipliers[0]) < 1e-5
    assert abs(model.shortterm_score_error_multiplier - multipliers[6]) < 1e-5

    _read_conv_into(reader, "model.conv_spatial", model.conv_spatial)
    _read_matmul_into(reader, "model.linear_global", model.linear_global)

    original_ffn_dims: List[int] = []
    for i, block in enumerate(model.blocks):
        prefix = f"model.blocks.{i}"
        assert isinstance(block, NestedBottleneckTransformerBlock)
        reader.expect_token("nested_bottleneck_block")
        bname = reader.read_token()
        assert bname == prefix, f"Expected {prefix}, got {bname}"
        num_sub = reader.read_int()
        assert num_sub == 2 * block.internal_length == len(block.blockstack)
        _read_normactconv_into(reader, prefix + ".normactconvp", block.normactconvp)
        for j, sub in enumerate(block.blockstack):
            sub_prefix = f"{prefix}.blockstack.{j}"
            if isinstance(sub, TransformerAttentionBlock):
                _read_transformer_attention_into(reader, sub_prefix, sub)
            elif isinstance(sub, TransformerFFNBlock):
                _read_transformer_ffn_into(reader, sub_prefix, sub, original_ffn_dims)
            else:
                raise TypeError(f"Unsupported subblock {type(sub)}")
        _read_normactconv_into(reader, prefix + ".normactconvq", block.normactconvq)

    if model.trunk_final_rmsnorm:
        _read_rmsnorm_mask_into(reader, "model.norm_trunkfinal", model.norm_trunkfinal)
    else:
        _read_bn_or_bias_into(reader, "model.norm_trunkfinal", model.norm_trunkfinal)
    _read_activation(reader, "model.act_trunkfinal", model.act_trunkfinal)

    # Policy head
    reader.expect_token("model.policy_head")
    num_policy_exported = reader.read_int()
    assert num_policy_exported in (2, 4)
    for _ in range(3):
        _ = reader.read_int()

    ph = model.policy_head
    _read_conv_into(reader, "model.policy_head.conv1p", ph.conv1p)
    _read_conv_into(reader, "model.policy_head.conv1g", ph.conv1g)
    _read_bn_or_bias_into(reader, "model.policy_head.biasg", ph.biasg)
    _read_activation(reader, "model.policy_head.actg", ph.actg)
    _read_matmul_into(reader, "model.policy_head.linear_g", ph.linear_g)
    _read_bn_or_bias_into(reader, "model.policy_head.bias2", ph.bias2)
    _read_activation(reader, "model.policy_head.act2", ph.act2)

    conv2p_exp = reader.read_token()
    assert conv2p_exp == "model.policy_head.conv2p"
    dy = reader.read_int()
    dx = reader.read_int()
    ic = reader.read_int()
    oc = reader.read_int()
    assert (dy, dx, ic, oc) == (1, 1, ph.conv2p.weight.shape[1], num_policy_exported)
    assert reader.read_int() == 1 and reader.read_int() == 1
    w_c2p = reader.read_floats(ic * oc, name=conv2p_exp).view(1, 1, ic, oc).permute(3, 2, 0, 1)

    _read_matmul_into(reader, "model.policy_head.linear_pass", ph.linear_pass)
    _read_matbias_into(reader, "model.policy_head.linear_pass_bias", ph.linear_pass)
    _read_activation(reader, "model.policy_head.act_pass", ph.act_pass)
    w_lpass2 = _read_matmul_tensor(reader, "model.policy_head.linear_pass2")
    assert w_lpass2.shape[0] == num_policy_exported

    export_indices = [0, 5] if num_policy_exported == 2 else [0, 5, 6, 7]
    with torch.no_grad():
        ph.conv2p.weight.zero_()
        ph.linear_pass2.weight.zero_()
        for src_idx, dst_idx in enumerate(export_indices):
            ph.conv2p.weight[dst_idx].copy_(w_c2p[src_idx])
            ph.linear_pass2.weight[dst_idx].copy_(w_lpass2[src_idx])

    # Value head
    reader.expect_token("model.value_head")
    for _ in range(3):
        _ = reader.read_int()

    vh = model.value_head
    _read_conv_into(reader, "model.value_head.conv1", vh.conv1)
    _read_bn_or_bias_into(reader, "model.value_head.bias1", vh.bias1)
    _read_activation(reader, "model.value_head.act1", vh.act1)
    _read_matmul_into(reader, "model.value_head.linear2", vh.linear2)
    _read_matbias_into(reader, "model.value_head.bias2", vh.linear2)
    _read_activation(reader, "model.value_head.act2", vh.act2)
    _read_matmul_into(reader, "model.value_head.linear_valuehead", vh.linear_valuehead)
    _read_matbias_into(reader, "model.value_head.bias_valuehead", vh.linear_valuehead)

    w_misc = _read_matmul_tensor(reader, "model.value_head.linear_miscvaluehead")
    b_misc = _read_matbias_tensor(reader, "model.value_head.bias_miscvaluehead")
    assert w_misc.shape[0] == 6 and b_misc.shape[0] == 6
    with torch.no_grad():
        vh.linear_miscvaluehead.weight[0:4].copy_(w_misc[0:4])
        vh.linear_miscvaluehead.bias[0:4].copy_(b_misc[0:4])
        vh.linear_moremiscvaluehead.weight[0:2].copy_(w_misc[4:6])
        vh.linear_moremiscvaluehead.bias[0:2].copy_(b_misc[4:6])

    _read_conv_into(reader, "model.value_head.conv_ownership", vh.conv_ownership)

    reader._skip_ws()
    assert reader.pos == reader.n, f"Trailing {reader.n - reader.pos} unread bytes"

    model.eval()
    info = LoadedBinInfo(
        model_name=model_name,
        version=version,
        config_name=config_name,
        original_ffn_dims=original_ffn_dims,
        trunk_norm_kind=trunk_norm_kind,
        num_policy_exported=num_policy_exported,
    )
    return model, info
