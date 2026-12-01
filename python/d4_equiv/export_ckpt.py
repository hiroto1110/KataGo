"""Standalone v17 .bin exporter and round-trip verifier for saved D4 training checkpoints."""

from __future__ import annotations

import argparse
import json
import os
import sys

import torch

_KATAGO_PYTHON_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _KATAGO_PYTHON_DIR not in sys.path:
    sys.path.insert(0, _KATAGO_PYTHON_DIR)

from katago.train import modelconfigs  # noqa: E402

from d4_equiv.d4_model import D4ArchSpec, D4EquivariantKataGoModel  # noqa: E402
from d4_equiv.eval_model import load_npz_all_or_slice  # noqa: E402
from d4_equiv.gpu_distill import arch_spec_from_dict, export_v17_bin  # noqa: E402


def _make_arch_for_cond(cond: str) -> D4ArchSpec:
    if cond == "inherit_Hybrid_t4m2f8_q4r8":
        return D4ArchSpec.make_tf2_b10c384(
            n_reg8_trunk=4,
            n_reg8_mid=2,
            n_reg8_ffn=8,
            attn_head_specs=[["A1_q4r8"] * 6 for _ in range(20)],
            a1_head_v_a1_channels=16,
        )
    if cond in ("inherit_PureA1_q4r8", "random_PureA1_q4r8"):
        return D4ArchSpec.make_tf2_b10c384(
            n_reg8_trunk=0,
            n_reg8_mid=0,
            n_reg8_ffn=0,
            attn_head_specs=[["A1_q4r8"] * 6 for _ in range(20)],
            a1_head_v_a1_channels=32,
        )
    if cond == "inherit_PureA1_reg8":
        return D4ArchSpec.make_tf2_b10c384(
            n_reg8_trunk=0,
            n_reg8_mid=0,
            n_reg8_ffn=0,
            attn_head_specs=[["A1"] * 6 for _ in range(20)],
            a1_head_v_a1_channels=32,
        )
    raise ValueError(f"Unsupported checkpoint cond: {cond!r}")


def main() -> None:
    default_val = os.path.join(_KATAGO_PYTHON_DIR, "testdata", "benchmark_data_1024.npz")
    parser = argparse.ArgumentParser(description="Export a saved D4 checkpoint (.pt) to KataGo v17 .bin")
    parser.add_argument("--ckpt", required=True, help="Path to ckpt_best.pt or ckpt_final.pt")
    parser.add_argument("--out-dir", required=True, help="Output directory for exported .bin")
    parser.add_argument("--prefix", required=True, help="Output filename prefix (creates <prefix>.bin)")
    parser.add_argument("--val-npz", default=default_val, help="Validation .npz used for round-trip verification")
    parser.add_argument("--model-name", default=None, help="Optional model name recorded inside .bin header")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cond = ckpt["args"]["cond"]
    cfg = dict(modelconfigs.config_of_name["b10c384h6nbttflrs-fson-silu-rsnh"])
    arch = arch_spec_from_dict(ckpt["arch_spec"]) if "arch_spec" in ckpt else _make_arch_for_cond(cond)

    d4_model = D4EquivariantKataGoModel(cfg, arch, pos_len=19, base_model=None)
    d4_model.base_model.use_flex_attention = False
    d4_model.equiv_modules.load_state_dict(ckpt["equiv_state_dict"])
    d4_model.base_model.load_state_dict(ckpt["base_state_dict"])

    val_bin, val_glob, _, _ = load_npz_all_or_slice(args.val_npz, max_positions=16, offset=0)
    model_name = args.model_name or f"tf2-b10c384-{cond}"
    res = export_v17_bin(d4_model, args.out_dir, args.prefix, model_name, val_bin, val_glob)
    print(json.dumps({"ckpt": args.ckpt, "cond": cond, "step": ckpt.get("global_step"), **res}, indent=2), flush=True)


if __name__ == "__main__":
    main()
