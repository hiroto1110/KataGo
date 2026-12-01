"""Evaluate a KataGo .bin/.bin.gz/.pt model on .npz data (1-eval and 8-symmetry metrics)."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

_KATAGO_PYTHON_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _KATAGO_PYTHON_DIR not in sys.path:
    sys.path.insert(0, _KATAGO_PYTHON_DIR)

from katago.train import modelconfigs  # noqa: E402
from katago.train.data_processing_pytorch import apply_symmetry  # noqa: E402
from katago.train.load_model import load_model  # noqa: E402

from d4_equiv.d4_group import D4_INV  # noqa: E402
from d4_equiv.load_bin_gz import load_transformer_from_bin_gz  # noqa: E402


def load_npz_all_or_slice(
    npz_path: str, max_positions: Optional[int] = None, offset: int = 0
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    with np.load(npz_path) as npz:
        total = int(npz["globalInputNC"].shape[0])
        start = min(offset, total)
        end = total if max_positions is None else min(total, start + max_positions)
        count = end - start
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


def load_any_model(model_path: str, config_name: Optional[str], device: str) -> torch.nn.Module:
    if model_path.endswith(".bin") or model_path.endswith(".bin.gz"):
        m, _ = load_transformer_from_bin_gz(model_path, config_name=config_name, device=device)
        m.use_flex_attention = False
        m.eval()
        return m
    m, swa, _ = load_model(model_path, use_swa=False, device=device, verbose=False)
    model = swa if swa is not None else m
    model.use_flex_attention = False
    model.eval()
    return model


@torch.no_grad()
def eval_model_on_tensors(
    model: torch.nn.Module,
    bin_in: torch.Tensor,
    glob_in: torch.Tensor,
    pol_tgt: torch.Tensor,
    val_tgt: torch.Tensor,
    device: str,
    batch_size: int = 64,
    symm_limit: Optional[int] = None,
    use_bf16: bool = False,
    teacher_8avg: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
) -> Tuple[Dict[str, float], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    if device.startswith("cuda") and not use_bf16:
        prev_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
        prev_cudnn_tf32 = torch.backends.cudnn.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        try:
            return _eval_model_on_tensors_impl(
                model, bin_in, glob_in, pol_tgt, val_tgt, device, batch_size, symm_limit, use_bf16, teacher_8avg
            )
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32
            torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32
    return _eval_model_on_tensors_impl(
        model, bin_in, glob_in, pol_tgt, val_tgt, device, batch_size, symm_limit, use_bf16, teacher_8avg
    )


def _eval_model_on_tensors_impl(
    model: torch.nn.Module,
    bin_in: torch.Tensor,
    glob_in: torch.Tensor,
    pol_tgt: torch.Tensor,
    val_tgt: torch.Tensor,
    device: str,
    batch_size: int = 64,
    symm_limit: Optional[int] = None,
    use_bf16: bool = False,
    teacher_8avg: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
) -> Tuple[Dict[str, float], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    N = bin_in.shape[0]
    amp_ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if (use_bf16 and device.startswith("cuda")) else None

    def run_pass(x_sp_cpu: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        pols, vals, owns = [], [], []
        for s in range(0, x_sp_cpu.shape[0], batch_size):
            xb = x_sp_cpu[s : s + batch_size].to(device, non_blocking=True)
            xg = glob_in[s : s + batch_size].to(device, non_blocking=True)
            if amp_ctx is not None:
                with amp_ctx:
                    out = model(xb, xg)[0]
            else:
                out = model(xb, xg)[0]
            pols.append(out[0][:, 0, :].float().cpu())
            vals.append(torch.softmax(out[1].float(), dim=-1).cpu())
            owns.append(torch.tanh(out[4].float()).cpu())
        return torch.cat(pols, dim=0), torch.cat(vals, dim=0), torch.cat(owns, dim=0)

    pol_logits_0, val_prob_0, own_0 = run_pass(bin_in)
    pol_prob_0 = torch.softmax(pol_logits_0, dim=-1)

    pol_sums = pol_tgt.sum(dim=-1)
    has_pol = pol_sums > 0
    pol_t_prob = pol_tgt[has_pol] / pol_sums[has_pol].unsqueeze(-1)

    res: Dict[str, float] = {
        "num_positions": int(N),
        "data_pol_ce_1eval": float(
            -(pol_t_prob * torch.log(pol_prob_0[has_pol].clamp(min=1e-12))).sum(dim=-1).mean().item()
        ),
        "data_top1_1eval": float(
            (pol_prob_0[has_pol].argmax(dim=-1) == pol_t_prob.argmax(dim=-1)).float().mean().item()
        ),
        "data_val_ce_1eval": float(
            -(val_tgt * torch.log(val_prob_0.clamp(min=1e-12))).sum(dim=-1).mean().item()
        ),
    }

    avg_pol, avg_val, avg_own = pol_prob_0, val_prob_0, own_0
    n_symm_pos = N if symm_limit is None else min(N, symm_limit)
    if n_symm_pos > 0:
        sub_bin = bin_in[:n_symm_pos]
        sub_glob = glob_in[:n_symm_pos]
        sub_pol_tgt = pol_tgt[:n_symm_pos]
        sub_val_tgt = val_tgt[:n_symm_pos]
        mask_board = sub_bin[:, 0, :, :].reshape(n_symm_pos, 361) > 0.5
        valid_move = torch.cat([mask_board, torch.ones(n_symm_pos, 1, dtype=torch.bool)], dim=-1)

        pol_logits_s0 = pol_logits_0[:n_symm_pos]
        pol_prob_s0 = pol_prob_0[:n_symm_pos]
        val_prob_s0 = val_prob_0[:n_symm_pos]
        own_s0 = own_0[:n_symm_pos]

        pol_probs_all = [pol_prob_s0]
        val_probs_all = [val_prob_s0]
        owns_all = [own_s0]
        kl_list, logit_diff_list, val_diff_list, own_mae_list = [], [], [], []
        for g in range(1, 8):
            xg_sp = apply_symmetry(sub_bin, g)
            pols, vals, owns = [], [], []
            for s in range(0, n_symm_pos, batch_size):
                xb = xg_sp[s : s + batch_size].to(device, non_blocking=True)
                xgb = sub_glob[s : s + batch_size].to(device, non_blocking=True)
                if amp_ctx is not None:
                    with amp_ctx:
                        out = model(xb, xgb)[0]
                else:
                    out = model(xb, xgb)[0]
                pols.append(out[0][:, 0, :].float().cpu())
                vals.append(torch.softmax(out[1].float(), dim=-1).cpu())
                owns.append(torch.tanh(out[4].float()).cpu())
            pl_g = torch.cat(pols, dim=0)
            vp_g = torch.cat(vals, dim=0)
            ow_g = torch.cat(owns, dim=0)

            pl_g_board = apply_symmetry(pl_g[:, :361].reshape(n_symm_pos, 1, 19, 19), D4_INV[g]).reshape(n_symm_pos, 361)
            pl_g_canon = torch.cat([pl_g_board, pl_g[:, 361:]], dim=-1)
            pp_g_canon = torch.softmax(pl_g_canon, dim=-1)
            ow_g_canon = apply_symmetry(ow_g, D4_INV[g])

            pol_probs_all.append(pp_g_canon)
            val_probs_all.append(vp_g)
            owns_all.append(ow_g_canon)

            kl = (
                pol_prob_s0 * (torch.log(pol_prob_s0.clamp(min=1e-12)) - torch.log(pp_g_canon.clamp(min=1e-12)))
            ).sum(dim=-1).mean().item()
            kl_list.append(kl)
            logit_diff_list.append((pol_logits_s0 - pl_g_canon).abs()[valid_move].max().item())
            val_diff_list.append((val_prob_s0 - vp_g).abs().max().item())
            own_mae_list.append((own_s0 - ow_g_canon).abs()[:, 0][sub_bin[:, 0] > 0.5].mean().item())

        avg_pol = torch.stack(pol_probs_all, dim=0).mean(dim=0)
        avg_val = torch.stack(val_probs_all, dim=0).mean(dim=0)
        avg_own = torch.stack(owns_all, dim=0).mean(dim=0)

        s_pol_sums = sub_pol_tgt.sum(dim=-1)
        s_has_pol = s_pol_sums > 0
        s_pol_t_prob = sub_pol_tgt[s_has_pol] / s_pol_sums[s_has_pol].unsqueeze(-1)
        res["symm_num_positions"] = int(n_symm_pos)
        res["symm_kl_mean"] = float(np.mean(kl_list))
        res["symm_kl_max"] = float(np.max(kl_list))
        res["symm_logit_maxdiff"] = float(np.max(logit_diff_list))
        res["symm_val_maxdiff"] = float(np.max(val_diff_list))
        res["symm_own_mae"] = float(np.mean(own_mae_list))
        res["data_pol_ce_8avg"] = float(
            -(s_pol_t_prob * torch.log(avg_pol[s_has_pol].clamp(min=1e-12))).sum(dim=-1).mean().item()
        )
        res["data_top1_8avg"] = float(
            (avg_pol[s_has_pol].argmax(dim=-1) == s_pol_t_prob.argmax(dim=-1)).float().mean().item()
        )
        res["data_val_ce_8avg"] = float(
            -(sub_val_tgt * torch.log(avg_val.clamp(min=1e-12))).sum(dim=-1).mean().item()
        )

    if teacher_8avg is not None:
        t_pol, t_val, t_own = teacher_8avg
        M = t_pol.shape[0]
        res["vs_teacher_kl"] = float(
            (t_pol * (torch.log(t_pol.clamp(min=1e-12)) - torch.log(pol_prob_0[:M].clamp(min=1e-12))))
            .sum(dim=-1)
            .mean()
            .item()
        )
        res["vs_teacher_top1"] = float((pol_prob_0[:M].argmax(dim=-1) == t_pol.argmax(dim=-1)).float().mean().item())
        res["vs_teacher_winrate_mae"] = float((val_prob_0[:M, 0] - t_val[:, 0]).abs().mean().item())
        res["vs_teacher_own_mae"] = float((own_0[:M] - t_own).abs()[:, 0][bin_in[:M, 0] > 0.5].mean().item())

    return res, (avg_pol, avg_val, avg_own)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate KataGo model on .npz positions")
    parser.add_argument("--model", required=True, help="Path to .bin, .bin.gz, or .ckpt/.pt")
    parser.add_argument("--config-name", default=None, help="Config name override (e.g. b10c384h6nbttflrs-fson-silu-rsnh)")
    parser.add_argument("--npz", required=True, help="Path to .npz dataset")
    parser.add_argument("--max-pos", type=int, default=None, help="Max positions to evaluate (default all)")
    parser.add_argument("--symm-pos", type=int, default=None, help="Number of positions for 8-symm check (default all)")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--teacher", default=None, help="Optional teacher .bin/.bin.gz for KL comparison")
    parser.add_argument("--out-json", default=None)
    args = parser.parse_args()

    if args.device == "cpu":
        torch.set_num_threads(min(16, os.cpu_count() or 4))

    t0 = time.time()
    bin_in, glob_in, pol_tgt, val_tgt = load_npz_all_or_slice(args.npz, max_positions=args.max_pos)
    teacher_8avg = None
    if args.teacher is not None:
        t_model = load_any_model(args.teacher, args.config_name, args.device)
        n_sym = args.symm_pos if args.symm_pos is not None else bin_in.shape[0]
        _, teacher_8avg = eval_model_on_tensors(
            t_model,
            bin_in[:n_sym],
            glob_in[:n_sym],
            pol_tgt[:n_sym],
            val_tgt[:n_sym],
            device=args.device,
            batch_size=args.batch_size,
            symm_limit=n_sym,
            use_bf16=args.bf16,
        )
        del t_model

    model = load_any_model(args.model, args.config_name, args.device)
    metrics, _ = eval_model_on_tensors(
        model,
        bin_in,
        glob_in,
        pol_tgt,
        val_tgt,
        device=args.device,
        batch_size=args.batch_size,
        symm_limit=args.symm_pos,
        use_bf16=args.bf16,
        teacher_8avg=teacher_8avg,
    )
    metrics["elapsed_s"] = round(time.time() - t0, 2)
    print(json.dumps(metrics, indent=2), flush=True)
    if args.out_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
        with open(args.out_json, "w") as f:
            json.dump(metrics, f, indent=2)


if __name__ == "__main__":
    main()
