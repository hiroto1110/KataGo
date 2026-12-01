"""GPU distillation trainer and v17 .bin exporter for D4-equivariant KataGo tf2-b10c384."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import glob
import json
import math
import os
import queue
import subprocess
import sys
import threading
import time
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

_KATAGO_PYTHON_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _KATAGO_PYTHON_DIR not in sys.path:
    sys.path.insert(0, _KATAGO_PYTHON_DIR)

from katago.train.data_processing_pytorch import (  # noqa: E402
    apply_history_matrices,
    apply_symmetry,
    build_history_matrices,
    pad_global_targets_nc,
)
from katago.train.model_pytorch import Model  # noqa: E402
from katago.train.trainloop_helpers import configure_model_for_compile  # noqa: E402

from d4_equiv.d4_group import D4_INV  # noqa: E402
from d4_equiv.d4_model import D4ArchSpec, D4EquivariantKataGoModel  # noqa: E402
from d4_equiv.eval_model import eval_model_on_tensors, load_npz_all_or_slice  # noqa: E402
from d4_equiv.load_bin_gz import load_transformer_from_bin_gz  # noqa: E402
from d4_equiv.mini_distill_check import build_condition_model  # noqa: E402


def discover_npz_files(train_data_arg: str) -> List[str]:
    if os.path.isfile(train_data_arg):
        return [train_data_arg]
    if os.path.isdir(train_data_arg):
        files = sorted(glob.glob(os.path.join(train_data_arg, "**", "*.npz"), recursive=True))
    else:
        files = sorted(glob.glob(train_data_arg, recursive=True))
    files = [f for f in files if os.path.isfile(f)]
    if not files:
        raise FileNotFoundError(f"No .npz files found for --train-data {train_data_arg!r}")
    return files


class PackedNpzShuffleStream:
    """Streams packed KataGo .npz shards through an async multi-threaded rolling row shuffle pool."""

    def __init__(
        self,
        npz_files: List[str],
        batch_size: int,
        pool_rows: int = 250_000,
        include_pol_tgt: bool = True,
        row_slice: Optional[Tuple[int, int]] = None,
        seed: int = 2026,
        num_load_workers: int = 4,
        pin_memory: bool = False,
    ) -> None:
        self.npz_files = list(npz_files)
        self.batch_size = batch_size
        self.pool_rows = max(batch_size, pool_rows)
        self.include_pol_tgt = include_pol_tgt
        self.row_slice = row_slice
        self.rng = np.random.default_rng(seed)
        self.num_load_workers = max(1, num_load_workers)
        self.pin_memory = pin_memory

    def _load_packed_shard(self, path: str) -> Dict[str, Optional[np.ndarray]]:
        with np.load(path) as npz:
            n = int(npz["globalInputNC"].shape[0])
            start, end = (0, n) if self.row_slice is None else (self.row_slice[0], min(n, self.row_slice[1]))
            return {
                "bin_packed": npz["binaryInputNCHWPacked"][start:end].copy(),
                "glob": npz["globalInputNC"][start:end].astype(np.float32, copy=True),
                "pol_tgt": (
                    npz["policyTargetsNCMove"][start:end, 0, :].astype(np.float32, copy=True)
                    if self.include_pol_tgt
                    else None
                ),
                "glob_tgt": pad_global_targets_nc(npz["globalTargetsNC"][start:end]).astype(np.float32, copy=True),
            }

    def _assemble_pool(
        self, loaded: List[Dict[str, Optional[np.ndarray]]], rng: np.random.Generator
    ) -> Optional[Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], np.ndarray, np.ndarray]]:
        if not loaded:
            return None
        bin_packed = np.concatenate([d["bin_packed"] for d in loaded], axis=0)  # type: ignore[arg-type]
        glob_in = np.concatenate([d["glob"] for d in loaded], axis=0)  # type: ignore[arg-type]
        glob_tgt = np.concatenate([d["glob_tgt"] for d in loaded], axis=0)  # type: ignore[arg-type]
        pol_tgt = (
            np.concatenate([d["pol_tgt"] for d in loaded], axis=0)  # type: ignore[arg-type]
            if self.include_pol_tgt
            else None
        )
        total = glob_in.shape[0]
        if total < self.batch_size:
            return None
        perm = rng.permutation(total)
        return bin_packed, glob_in, pol_tgt, glob_tgt, perm

    def __iter__(self) -> Iterator[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
        empty_pol = torch.empty((0,), dtype=torch.float32)
        out_q: queue.Queue[object] = queue.Queue(maxsize=1)
        stop_event = threading.Event()
        prod_seed = int(self.rng.integers(0, 2**31 - 1))

        def _producer() -> None:
            prod_rng = np.random.default_rng(prod_seed)
            try:
                with ThreadPoolExecutor(max_workers=self.num_load_workers) as executor:
                    while not stop_event.is_set():
                        file_order = list(self.npz_files)
                        prod_rng.shuffle(file_order)
                        loaded: List[Dict[str, Optional[np.ndarray]]] = []
                        loaded_rows = 0
                        chunk_span = max(1, min(len(file_order), self.num_load_workers * 2))
                        for s in range(0, len(file_order), chunk_span):
                            if stop_event.is_set():
                                return
                            sub_paths = file_order[s : s + chunk_span]
                            shards = list(executor.map(self._load_packed_shard, sub_paths))
                            for shard in shards:
                                n_shard = int(shard["glob"].shape[0])  # type: ignore[union-attr]
                                if n_shard == 0:
                                    continue
                                loaded.append(shard)
                                loaded_rows += n_shard
                                if loaded_rows >= self.pool_rows:
                                    pool = self._assemble_pool(loaded, prod_rng)
                                    loaded.clear()
                                    loaded_rows = 0
                                    if pool is not None:
                                        while not stop_event.is_set():
                                            try:
                                                out_q.put(pool, timeout=0.2)
                                                break
                                            except queue.Full:
                                                continue
                        if loaded and not stop_event.is_set():
                            pool = self._assemble_pool(loaded, prod_rng)
                            loaded.clear()
                            if pool is not None:
                                while not stop_event.is_set():
                                    try:
                                        out_q.put(pool, timeout=0.2)
                                        break
                                    except queue.Full:
                                        continue
            except BaseException as exc:
                while not stop_event.is_set():
                    try:
                        out_q.put(exc, timeout=0.2)
                        break
                    except queue.Full:
                        continue

        thread = threading.Thread(target=_producer, daemon=True)
        thread.start()
        try:
            while True:
                item = out_q.get()
                if isinstance(item, BaseException):
                    raise item
                bin_packed, glob_in, pol_tgt, glob_tgt, perm = item  # type: ignore[misc]
                total = glob_in.shape[0]
                usable = (total // self.batch_size) * self.batch_size
                for off in range(0, usable, self.batch_size):
                    idx = perm[off : off + self.batch_size]
                    unpacked = np.unpackbits(bin_packed[idx], axis=2)[:, :, :361].reshape(
                        self.batch_size, 22, 19, 19
                    ).astype(np.float32)
                    t_bin = torch.from_numpy(unpacked)
                    t_glob = torch.from_numpy(glob_in[idx])
                    t_pol = torch.from_numpy(pol_tgt[idx]) if pol_tgt is not None else empty_pol
                    t_gtgt = torch.from_numpy(glob_tgt[idx])
                    if self.pin_memory:
                        t_bin = t_bin.pin_memory()
                        t_glob = t_glob.pin_memory()
                        if t_pol.numel() > 0:
                            t_pol = t_pol.pin_memory()
                        t_gtgt = t_gtgt.pin_memory()
                    yield t_bin, t_glob, t_pol, t_gtgt
        finally:
            stop_event.set()


@torch.no_grad()
def compute_teacher_targets(
    teacher: Callable[[torch.Tensor, torch.Tensor], Tuple[Tuple[torch.Tensor, ...], ...]],
    bin_in: torch.Tensor,
    glob_in: torch.Tensor,
    num_symms: int,
    use_bf16: bool,
    symm_chunk: int = 4,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute teacher targets averaged over `num_symms` D4 symmetries in canonical orientation."""
    B = bin_in.shape[0]
    if num_symms == 8:
        symm_list = list(range(8))
    elif num_symms == 4:
        symm_list = [0, 1, 2, 3]
    elif num_symms == 1:
        g_rand = int(rng.integers(0, 8)) if rng is not None else 0
        symm_list = [g_rand]
    else:
        raise ValueError(f"--teacher-symms must be 1, 4, or 8, got {num_symms}")

    chunk_sz = max(1, min(symm_chunk, len(symm_list)))
    inv_k = 1.0 / float(len(symm_list))
    pol0_acc = torch.zeros((B, 362), dtype=torch.float32, device=bin_in.device)
    pol5_acc = torch.zeros((B, 362), dtype=torch.float32, device=bin_in.device)
    val_acc = torch.zeros((B, 3), dtype=torch.float32, device=bin_in.device)
    own_acc = torch.zeros((B, 1, 19, 19), dtype=torch.float32, device=bin_in.device)
    misc_acc = torch.zeros((B, 4), dtype=torch.float32, device=bin_in.device)
    moremisc_acc = torch.zeros((B, 2), dtype=torch.float32, device=bin_in.device)

    amp_enabled = use_bf16 and bin_in.device.type == "cuda"
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
        for off in range(0, len(symm_list), chunk_sz):
            chunk = symm_list[off : off + chunk_sz]
            k = len(chunk)
            if k == 1:
                g0 = chunk[0]
                x_cat = apply_symmetry(bin_in, g0)
                g_cat = glob_in
            else:
                x_cat = torch.cat([apply_symmetry(bin_in, g) for g in chunk], dim=0)
                g_cat = glob_in.repeat(k, 1)
            out = teacher(x_cat, g_cat)[0]

            pl0_all = out[0][:, 0, :].float().view(k, B, 362)
            pl5_all = out[0][:, 5, :].float().view(k, B, 362)
            val_all = torch.softmax(out[1].float(), dim=-1).view(k, B, 3)
            own_all = torch.tanh(out[4].float()).view(k, B, 1, 19, 19)
            misc_all = out[2][:, :4].float().view(k, B, 4)
            more_all = out[3][:, :2].float().view(k, B, 2)

            for i_s, g in enumerate(chunk):
                pl0 = pl0_all[i_s]
                pl5 = pl5_all[i_s]
                ow_g = own_all[i_s]
                if g != 0:
                    ig = D4_INV[g]
                    p0_b = apply_symmetry(pl0[:, :361].reshape(B, 1, 19, 19), ig).reshape(B, 361)
                    p5_b = apply_symmetry(pl5[:, :361].reshape(B, 1, 19, 19), ig).reshape(B, 361)
                    pl0 = torch.cat([p0_b, pl0[:, 361:]], dim=-1)
                    pl5 = torch.cat([p5_b, pl5[:, 361:]], dim=-1)
                    ow_g = apply_symmetry(ow_g, ig)
                pol0_acc.add_(torch.softmax(pl0, dim=-1), alpha=inv_k)
                pol5_acc.add_(torch.softmax(pl5, dim=-1), alpha=inv_k)
                val_acc.add_(val_all[i_s], alpha=inv_k)
                own_acc.add_(ow_g, alpha=inv_k)
                misc_acc.add_(misc_all[i_s], alpha=inv_k)
                moremisc_acc.add_(more_all[i_s], alpha=inv_k)

    return pol0_acc, pol5_acc, val_acc, own_acc, misc_acc, moremisc_acc


def compute_distill_loss(
    out: Tuple[torch.Tensor, ...],
    teacher_targets: Tuple[torch.Tensor, ...],
    board_mask: torch.Tensor,
    pol_tgt_data: Optional[torch.Tensor] = None,
    val_tgt_data: Optional[torch.Tensor] = None,
    data_loss_weight: float = 0.0,
    compute_metrics: bool = True,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    t_pol0, t_pol5, t_val, t_own, t_misc4, t_more2 = teacher_targets

    s_pol0_logp = F.log_softmax(out[0][:, 0, :].float(), dim=-1)
    kl_pol0 = (t_pol0 * (torch.log(t_pol0.clamp(min=1e-12)) - s_pol0_logp)).sum(dim=-1).mean()

    s_pol5_logp = F.log_softmax(out[0][:, 5, :].float(), dim=-1)
    kl_pol5 = (t_pol5 * (torch.log(t_pol5.clamp(min=1e-12)) - s_pol5_logp)).sum(dim=-1).mean()

    s_val_logp = F.log_softmax(out[1].float(), dim=-1)
    kl_val = (t_val * (torch.log(t_val.clamp(min=1e-12)) - s_val_logp)).sum(dim=-1).mean()

    s_own = torch.tanh(out[4].float())
    mask4 = board_mask.unsqueeze(1)
    mse_own = ((s_own - t_own).square() * mask4).sum() / mask4.sum().clamp(min=1.0)

    loss_misc = F.smooth_l1_loss(out[2][:, :4].float(), t_misc4) + F.smooth_l1_loss(out[3][:, :2].float(), t_more2)

    total = 1.0 * kl_pol0 + 0.25 * kl_pol5 + 1.5 * kl_val + 2.0 * mse_own + 0.2 * loss_misc

    ce_pol_d: Optional[torch.Tensor] = None
    if data_loss_weight > 0.0 and pol_tgt_data is not None and val_tgt_data is not None:
        pol_sum = pol_tgt_data.sum(dim=-1)
        has_pol = pol_sum > 0
        if has_pol.any():
            pol_p = pol_tgt_data[has_pol] / pol_sum[has_pol].unsqueeze(-1)
            ce_pol_d = -(pol_p * s_pol0_logp[has_pol]).sum(dim=-1).mean()
        else:
            ce_pol_d = kl_pol0.new_zeros(())
        ce_val_d = -(val_tgt_data * s_val_logp).sum(dim=-1).mean()
        total = total + data_loss_weight * (ce_pol_d + 1.5 * ce_val_d)

    if not compute_metrics:
        return total, {}

    metrics = {
        "kl_pol0": float(kl_pol0.item()),
        "kl_pol5": float(kl_pol5.item()),
        "kl_val": float(kl_val.item()),
        "mse_own": float(mse_own.item()),
        "loss_misc": float(loss_misc.item()),
        "loss": float(total.item()),
    }
    if ce_pol_d is not None:
        metrics["data_ce_pol"] = float(ce_pol_d.item())
    return total, metrics


def run_sanity_check(
    d4_model: D4EquivariantKataGoModel,
    bin_in: torch.Tensor,
    glob_in: torch.Tensor,
    use_bf16: bool,
) -> None:
    """Quick eager 1-step native forward/backward grad check and 8-symmetry equivariance check."""
    x_sp = bin_in[:4]
    x_gl = glob_in[:4]
    if x_sp.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(x_sp.device)
        dev_idx = x_sp.device.index or 0
        print(
            f"[Env] torch={torch.__version__} cuda={torch.version.cuda} "
            f"device={torch.cuda.get_device_name(dev_idx)} cap={torch.cuda.get_device_capability(dev_idx)} "
            f"bf16_supported={torch.cuda.is_bf16_supported()}",
            flush=True,
        )
    else:
        print(f"[Env] torch={torch.__version__} device={x_sp.device}", flush=True)

    d4_model.eval()
    d4_model.sync_into_base_model()
    amp_enabled = use_bf16 and x_sp.device.type == "cuda"
    mask_b = x_sp[:, 0].reshape(4, 361) > 0.5
    valid_m = torch.cat([mask_b, torch.ones(4, 1, dtype=torch.bool, device=x_sp.device)], dim=-1)

    @torch.no_grad()
    def _measure_symm_diff(amp_bf16: bool) -> Tuple[float, float]:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_bf16):
            out0 = d4_model.base_model(x_sp, x_gl)[0]
        p0 = out0[0][:, 0, :].float()
        v0 = out0[1].float()
        max_pdiff = 0.0
        max_vdiff = 0.0
        for g in range(1, 8):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_bf16):
                og = d4_model.base_model(apply_symmetry(x_sp, g), x_gl)[0]
            pg = og[0][:, 0, :].float()
            pg_b = apply_symmetry(pg[:, :361].reshape(4, 1, 19, 19), D4_INV[g]).reshape(4, 361)
            pg_c = torch.cat([pg_b, pg[:, 361:]], dim=-1)
            max_pdiff = max(max_pdiff, float((p0 - pg_c).abs()[valid_m].max().item()))
            max_vdiff = max(max_vdiff, float((v0 - og[1].float()).abs().max().item()))
        return max_pdiff, max_vdiff

    if x_sp.device.type == "cuda":
        prev_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
        prev_cudnn_tf32 = torch.backends.cudnn.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        try:
            max_pdiff_fp32, max_vdiff_fp32 = _measure_symm_diff(amp_bf16=False)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32
            torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32
    else:
        max_pdiff_fp32, max_vdiff_fp32 = _measure_symm_diff(amp_bf16=False)

    print(
        f"[SanityCheck-FP32] symm_pol_logit_maxdiff={max_pdiff_fp32:.3e}, "
        f"val_maxdiff={max_vdiff_fp32:.3e} (tol=1e-4)",
        flush=True,
    )
    assert max_pdiff_fp32 < 1e-4, f"D4 FP32 symmetry failed: {max_pdiff_fp32}"

    if amp_enabled:
        max_pdiff_bf16, max_vdiff_bf16 = _measure_symm_diff(amp_bf16=True)
        print(
            f"[SanityCheck-BF16] symm_pol_logit_maxdiff={max_pdiff_bf16:.3e}, "
            f"val_maxdiff={max_vdiff_bf16:.3e} (info; tol=1.0)",
            flush=True,
        )
        assert math.isfinite(max_pdiff_bf16) and max_pdiff_bf16 < 1.0, (
            f"D4 BF16 symmetry exceeded sanity bound: {max_pdiff_bf16}"
        )

    # Check native sync -> forward -> backward -> adjoint pull_grads path
    d4_model.train()
    d4_model.set_native_grad_flags(train_constrained=True, train_unconstrained=True)
    params = d4_model.all_trainable_parameters()
    for p in params:
        p.grad = None
    d4_model.sync_into_base_model()
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
        out = d4_model.base_model(x_sp, x_gl)[0]
        loss = sum(t.float().square().mean() for t in out)
    loss.backward()
    d4_model.pull_grads_from_base_model(zero_base_grads=True)
    for p in params:
        assert p.grad is not None and torch.isfinite(p.grad).all(), "Missing or non-finite grad in sanity check"
        p.grad = None
    if x_sp.device.type == "cuda":
        peak_mib = torch.cuda.max_memory_allocated(x_sp.device) / (1024.0 * 1024.0)
        print(f"[SanityCheck] Native adjoint gradient check passed on {len(params)} parameter tensors (peak_vram={peak_mib:.1f} MiB).", flush=True)
    else:
        print(f"[SanityCheck] Native adjoint gradient check passed on {len(params)} parameter tensors.", flush=True)


def lr_with_warmup_cosine(step: int, total_steps: int, base_lr: float, min_lr: float, warmup: int) -> float:
    if total_steps <= 0:
        return min_lr
    if warmup > 0 and step < warmup:
        return base_lr * float(step + 1) / float(warmup)
    progress = float(step - warmup) / float(max(1, total_steps - warmup))
    progress = min(max(progress, 0.0), 1.0)
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def set_optimizer_lr(opt: torch.optim.Optimizer, lr: float) -> None:
    for pg in opt.param_groups:
        pg["lr"] = lr


def arch_spec_from_dict(s: Dict[str, Any]) -> D4ArchSpec:
    """Reconstruct a D4ArchSpec from a serialized JSON/checkpoint dict."""
    return D4ArchSpec(
        trunk_spec=[(str(k), int(c)) for k, c in s["trunk_spec"]],
        mid_spec=[(str(k), int(c)) for k, c in s["mid_spec"]],
        ffn_spec=[(str(k), int(c)) for k, c in s["ffn_spec"]],
        attn_head_specs=[[str(x) for x in layer] for layer in s["attn_head_specs"]],
        quot4_v_a1_channels=int(s["quot4_v_a1_channels"]),
        a1_head_v_a1_channels=int(s["a1_head_v_a1_channels"]),
    )


def save_checkpoint(
    path: str,
    d4_model: D4EquivariantKataGoModel,
    phase: str,
    global_step: int,
    best_val_kl: float,
    args: argparse.Namespace,
) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    d4_model.sync_into_base_model()
    payload = {
        "phase": phase,
        "global_step": global_step,
        "best_val_kl": best_val_kl,
        "arch_spec": asdict(d4_model.arch_spec),
        "equiv_state_dict": d4_model.equiv_modules.state_dict(),
        "base_state_dict": d4_model.base_model.state_dict(),
        "args": vars(args),
    }
    tmp = path + ".tmp"
    torch.save(payload, tmp)
    os.replace(tmp, path)


def export_v17_bin(
    d4_model: D4EquivariantKataGoModel,
    out_dir: str,
    prefix: str,
    model_name: str,
    val_bin: torch.Tensor,
    val_glob: torch.Tensor,
) -> Dict[str, float]:
    std_model = d4_model.export_to_standard_model().cpu()
    std_model.use_flex_attention = False
    ckpt_path = os.path.join(out_dir, f"{prefix}_tmp.ckpt")
    bin_path = os.path.join(out_dir, f"{prefix}.bin")
    torch.save({"model": std_model.state_dict(), "config": std_model.config}, ckpt_path)
    export_script = os.path.join(_KATAGO_PYTHON_DIR, "export_model_pytorch.py")
    subprocess.run(
        [
            sys.executable,
            export_script,
            "-checkpoint",
            ckpt_path,
            "-export-dir",
            out_dir,
            "-model-name",
            model_name,
            "-filename-prefix",
            prefix,
        ],
        check=True,
    )
    if os.path.exists(ckpt_path):
        os.remove(ckpt_path)

    # Verify reloaded .bin on CPU in FP32
    reloaded, info = load_transformer_from_bin_gz(bin_path, config_name="b10c384h6nbttflrs-fson-silu-rsnh", device="cpu")
    reloaded.use_flex_attention = False
    reloaded.eval()
    std_model.eval()
    n_chk = min(16, val_bin.shape[0])
    x_sp = val_bin[:n_chk].cpu()
    x_gl = val_glob[:n_chk].cpu()
    pol_idx = [0, 5] if info.num_policy_exported == 2 else [0, 5, 6, 7]
    with torch.no_grad():
        o_std = std_model(x_sp, x_gl)[0]
        o_rel = reloaded(x_sp, x_gl)[0]
        reload_diff = max(
            float((o_std[0][:, pol_idx] - o_rel[0][:, pol_idx]).abs().max().item()),
            float((o_std[1] - o_rel[1]).abs().max().item()),
            float((o_std[2][:, :4] - o_rel[2][:, :4]).abs().max().item()),
            float((o_std[3][:, :2] - o_rel[3][:, :2]).abs().max().item()),
            float((o_std[4] - o_rel[4]).abs().max().item()),
        )
        p0 = o_rel[0][:, 0, :]
        mask_b = x_sp[:, 0].reshape(n_chk, 361) > 0.5
        valid_m = torch.cat([mask_b, torch.ones(n_chk, 1, dtype=torch.bool)], dim=-1)
        symm_diff = 0.0
        for g in range(1, 8):
            og = reloaded(apply_symmetry(x_sp, g), x_gl)[0][0][:, 0, :]
            og_b = apply_symmetry(og[:, :361].reshape(n_chk, 1, 19, 19), D4_INV[g]).reshape(n_chk, 361)
            og_c = torch.cat([og_b, og[:, 361:]], dim=-1)
            symm_diff = max(symm_diff, float((p0 - og_c).abs()[valid_m].max().item()))
    assert reload_diff < 1e-4, f"Reload diff too large: {reload_diff}"
    assert symm_diff < 1e-4, f"Reloaded symm diff too large: {symm_diff}"
    return {
        "bin_path": bin_path,
        "bin_bytes": os.path.getsize(bin_path),
        "reload_max_diff": reload_diff,
        "reload_symm_logit_maxdiff": symm_diff,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="GPU distillation for D4-equivariant KataGo tf2-b10c384")
    parser.add_argument(
        "--cond",
        required=True,
        choices=[
            "random_PureA1_q4r8",
            "inherit_PureA1_reg8",
            "inherit_PureA1_q4r8",
            "inherit_Hybrid_t4m2f8_q4r8",
            "inherit_Q4mixed_t8m4f16_q4r8",
        ],
    )
    default_teacher = os.path.join(
        os.path.dirname(_KATAGO_PYTHON_DIR), "d4_work", "models", "kata1-tf2-b10c384-s2941M-d5872M.bin.gz"
    )
    parser.add_argument("--teacher-bin", default=default_teacher)
    parser.add_argument("--train-data", required=True, help="Path to training .npz file, directory, or glob")
    parser.add_argument("--val-npz", default=None, help="Validation .npz file (defaults to last shard or tail split)")
    parser.add_argument("--max-val", type=int, default=256, help="Validation positions count")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--bf16", action="store_true", help="Use CUDA bfloat16 autocast")
    parser.add_argument("--no-flex-attention", action="store_true", help="Disable FlexAttention on CUDA")
    parser.add_argument("--no-compile", action="store_true", help="Disable torch.compile on CUDA")
    parser.add_argument("--apply-history-dropout", action="store_true", help="Apply KataGo random history masking")
    parser.add_argument("--teacher-symms", type=int, default=8, choices=[1, 4, 8])
    parser.add_argument("--teacher-symm-chunk", type=int, default=4, choices=[1, 2, 4, 8])
    parser.add_argument("--pool-rows", type=int, default=250_000, help="Target row count per shuffle buffer pool")
    parser.add_argument("--num-load-workers", type=int, default=4, help="Parallel .npz loader threads")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--steps-a", type=int, default=2000)
    parser.add_argument("--steps-b", type=int, default=30000)
    parser.add_argument("--lr-a", type=float, default=3e-3)
    parser.add_argument("--lr-b", type=float, default=5e-4)
    parser.add_argument("--min-lr", type=float, default=1e-5)
    parser.add_argument("--warmup-b", type=int, default=500)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--data-loss-weight", type=float, default=0.0)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--eval-every", type=int, default=1000)
    parser.add_argument("--save-every", type=int, default=2000)
    parser.add_argument("--resume", default=None)
    parser.add_argument("--sanity-only", action="store_true")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    torch.manual_seed(args.seed)
    is_cuda = args.device.startswith("cuda")
    if not is_cuda:
        torch.set_num_threads(min(16, os.cpu_count() or 4))

    t0 = time.time()
    print(f"Loading teacher model {args.teacher_bin} on CPU for init/alignment ...", flush=True)
    orig_model, _ = load_transformer_from_bin_gz(args.teacher_bin, device="cpu")
    orig_model.use_flex_attention = False

    npz_files = discover_npz_files(args.train_data)
    train_slice: Optional[Tuple[int, int]] = None
    if args.val_npz is not None:
        val_npz_path = args.val_npz
        val_offset = 0
        train_files = npz_files
    elif len(npz_files) >= 2:
        val_npz_path = npz_files[-1]
        val_offset = 0
        train_files = npz_files[:-1]
    else:
        val_npz_path = npz_files[0]
        with np.load(val_npz_path) as npz:
            total_n = int(npz["globalInputNC"].shape[0])
        val_n = min(args.max_val, max(8, total_n // 5))
        val_offset = total_n - val_n
        train_files = [val_npz_path]
        train_slice = (0, val_offset)

    print(f"Train shards: {len(train_files)} files (slice={train_slice}); Val: {val_npz_path}[{val_offset}:+{args.max_val}]", flush=True)
    val_bin, val_glob, val_pol_tgt, val_val_tgt = load_npz_all_or_slice(
        val_npz_path, max_positions=args.max_val, offset=val_offset
    )

    resume_ckpt: Optional[Dict[str, Any]] = None
    if args.resume:
        resume_ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)

    if resume_ckpt is not None and "arch_spec" in resume_ckpt:
        print(f"Reconstructing student model from checkpoint arch_spec ({args.resume}) ...", flush=True)
        arch = arch_spec_from_dict(resume_ckpt["arch_spec"])
        d4_model = D4EquivariantKataGoModel(orig_model.config, arch, pos_len=19, base_model=None)
        d4_model.base_model.use_flex_attention = False
        build_info: Dict[str, Any] = {"resumed_from": args.resume}
    else:
        # Align on CPU using up to 48 val positions
        n_align = min(48, val_bin.shape[0])
        print(f"Building student model ({args.cond}) on CPU ...", flush=True)
        d4_model, build_info = build_condition_model(
            args.cond,
            orig_model,
            val_bin[:n_align],
            val_glob[:n_align],
            val_bin[: min(8, n_align)],
            val_glob[: min(8, n_align)],
        )
    free_params, total_params = d4_model.count_equiv_and_total_params()
    print(f"Student params: free={free_params:,} / total={total_params:,} ({100.0*free_params/total_params:.1f}%)", flush=True)

    d4_model.base_model.use_flex_attention = False
    d4_model.to(args.device)
    orig_model.to(args.device)
    orig_model.eval()
    for p in orig_model.parameters():
        p.requires_grad_(False)

    if resume_ckpt is not None:
        d4_model.equiv_modules.load_state_dict(resume_ckpt["equiv_state_dict"])
        d4_model.base_model.load_state_dict(resume_ckpt["base_state_dict"])
        print(
            f"Resumed weights from {args.resume} (phase={resume_ckpt['phase']}, step={resume_ckpt['global_step']})",
            flush=True,
        )

    run_sanity_check(
        d4_model,
        val_bin[: min(4, val_bin.shape[0])].to(args.device),
        val_glob[: min(4, val_glob.shape[0])].to(args.device),
        args.bf16,
    )
    if args.sanity_only:
        print("Sanity-only check finished cleanly.", flush=True)
        return

    print("Evaluating teacher 8-symmetry baseline on validation split (FP32) ...", flush=True)
    if is_cuda:
        prev_m_tf32 = torch.backends.cuda.matmul.allow_tf32
        prev_c_tf32 = torch.backends.cudnn.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        try:
            teacher_val_metrics, teacher_val_8avg = eval_model_on_tensors(
                orig_model,
                val_bin,
                val_glob,
                val_pol_tgt,
                val_val_tgt,
                device=args.device,
                batch_size=min(128, val_bin.shape[0]),
                symm_limit=val_bin.shape[0],
                use_bf16=False,
            )
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev_m_tf32
            torch.backends.cudnn.allow_tf32 = prev_c_tf32
    else:
        teacher_val_metrics, teacher_val_8avg = eval_model_on_tensors(
            orig_model,
            val_bin,
            val_glob,
            val_pol_tgt,
            val_val_tgt,
            device=args.device,
            batch_size=min(128, val_bin.shape[0]),
            symm_limit=val_bin.shape[0],
            use_bf16=False,
        )
    print("Teacher val baseline:", json.dumps(teacher_val_metrics, indent=2), flush=True)

    # Enable CUDA training optimizations (TF32 + FlexAttention + per-block torch.compile)
    use_flex = is_cuda and (not args.no_flex_attention)
    use_compile = is_cuda and (not args.no_compile)
    if is_cuda:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    orig_model.use_flex_attention = use_flex
    d4_model.base_model.use_flex_attention = use_flex

    teacher_fn: Callable = orig_model
    student_fn: Callable = d4_model.base_model
    if use_compile:
        print(f"Compiling teacher and student models (flex_attention={use_flex}) ...", flush=True)
        configure_model_for_compile(orig_model)
        teacher_fn = torch.compile(orig_model, dynamic=False)
        configure_model_for_compile(d4_model.base_model)
        student_fn = torch.compile(d4_model.base_model, dynamic=False)
    else:
        print(f"Running eager mode (flex_attention={use_flex}, compile=False)", flush=True)

    stream = PackedNpzShuffleStream(
        train_files,
        batch_size=args.batch_size,
        pool_rows=args.pool_rows,
        include_pol_tgt=(args.data_loss_weight > 0.0),
        row_slice=train_slice,
        seed=args.seed,
        num_load_workers=args.num_load_workers,
        pin_memory=is_cuda,
    )
    data_iter = iter(stream)
    h_base, h_builder = build_history_matrices(orig_model.config, torch.device(args.device))
    teacher_rng = np.random.default_rng(args.seed + 17)

    metrics_path = os.path.join(args.out_dir, "metrics.jsonl")
    best_val_kl = 1e18

    def eval_and_log(tag: str, step_num: int) -> float:
        nonlocal best_val_kl
        d4_model.eval()
        d4_model.sync_into_base_model()
        saved_flex = d4_model.base_model.use_flex_attention
        d4_model.base_model.use_flex_attention = False
        if is_cuda:
            pm = torch.backends.cuda.matmul.allow_tf32
            pc = torch.backends.cudnn.allow_tf32
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
        try:
            m, _ = eval_model_on_tensors(
                d4_model.base_model,
                val_bin,
                val_glob,
                val_pol_tgt,
                val_val_tgt,
                device=args.device,
                batch_size=min(128, val_bin.shape[0]),
                symm_limit=min(64, val_bin.shape[0]),
                use_bf16=False,
                teacher_8avg=(
                    teacher_val_8avg[0][: min(64, val_bin.shape[0])],
                    teacher_val_8avg[1][: min(64, val_bin.shape[0])],
                    teacher_val_8avg[2][: min(64, val_bin.shape[0])],
                ),
            )
        finally:
            d4_model.base_model.use_flex_attention = saved_flex
            if is_cuda:
                torch.backends.cuda.matmul.allow_tf32 = pm
                torch.backends.cudnn.allow_tf32 = pc
        d4_model.train()
        rec = {"tag": tag, "step": step_num, "elapsed_s": round(time.time() - t0, 1), **m}
        with open(metrics_path, "a") as mf:
            mf.write(json.dumps(rec) + "\n")
        print(f"  [Eval {tag} step={step_num}] {json.dumps(m)}", flush=True)
        val_kl = float(m.get("vs_teacher_kl", 1e18))
        if val_kl < best_val_kl:
            best_val_kl = val_kl
            save_checkpoint(os.path.join(args.out_dir, "ckpt_best.pt"), d4_model, tag, step_num, best_val_kl, args)
        return val_kl

    eval_and_log("step_0", 0)

    def run_phase(phase_name: str, num_steps: int, train_heads: bool, base_lr: float, warmup: int) -> None:
        if num_steps <= 0:
            return
        d4_model.set_native_grad_flags(train_constrained=True, train_unconstrained=train_heads)
        params = d4_model.all_trainable_parameters() if train_heads else list(d4_model.equiv_modules.parameters())
        opt = torch.optim.AdamW(params, lr=base_lr, weight_decay=args.weight_decay, fused=is_cuda)
        d4_model.train()
        tp0 = time.time()
        pos_count = 0
        amp_enabled = args.bf16 and is_cuda

        for step in range(num_steps):
            lr_now = lr_with_warmup_cosine(step, num_steps, base_lr, args.min_lr, warmup)
            set_optimizer_lr(opt, lr_now)
            opt.zero_grad(set_to_none=True)
            d4_model.sync_into_base_model()

            is_log_step = step == 0 or (step + 1) % args.log_every == 0 or step == num_steps - 1
            agg_metrics: Dict[str, float] = {}
            for _ in range(args.grad_accum):
                xb_cpu, xg_cpu, p_tgt_cpu, g_tgt_cpu = next(data_iter)
                xb = xb_cpu.to(args.device, non_blocking=True)
                xg = xg_cpu.to(args.device, non_blocking=True)
                g_tgt = g_tgt_cpu.to(args.device, non_blocking=True)
                if args.apply_history_dropout:
                    xb, xg = apply_history_matrices(orig_model.config, xb, xg, g_tgt, h_base, h_builder)
                p_tgt = p_tgt_cpu.to(args.device, non_blocking=True) if args.data_loss_weight > 0 else None
                v_tgt = g_tgt[:, 0:3] if args.data_loss_weight > 0 else None

                t_tgts = compute_teacher_targets(
                    teacher_fn,
                    xb,
                    xg,
                    args.teacher_symms,
                    args.bf16,
                    symm_chunk=args.teacher_symm_chunk,
                    rng=teacher_rng,
                )
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                    out = student_fn(xb, xg)[0]
                loss, m = compute_distill_loss(
                    out,
                    t_tgts,
                    xb[:, 0],
                    pol_tgt_data=p_tgt,
                    val_tgt_data=v_tgt,
                    data_loss_weight=args.data_loss_weight,
                    compute_metrics=is_log_step,
                )
                (loss / float(args.grad_accum)).backward()
                if is_log_step:
                    for k, v in m.items():
                        agg_metrics[k] = agg_metrics.get(k, 0.0) + v / float(args.grad_accum)
                pos_count += xb.shape[0]

            d4_model.pull_grads_from_base_model(zero_base_grads=True)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()

            if is_log_step:
                dt = max(1e-6, time.time() - tp0)
                rate = pos_count / dt
                eta_s = (num_steps - step - 1) * (dt / float(step + 1))
                print(
                    f"[{phase_name} {step+1}/{num_steps} | pos={pos_count:,} | {rate:.0f} pos/s | "
                    f"elapsed={dt:.1f}s | eta={eta_s/60.0:.1f}m | lr={lr_now:.2e}] "
                    f"loss={agg_metrics['loss']:.4f} pol_kl={agg_metrics['kl_pol0']:.4f} "
                    f"val_kl={agg_metrics['kl_val']:.4f} own_mse={agg_metrics['mse_own']:.4f}",
                    flush=True,
                )

            if (step + 1) % args.eval_every == 0:
                eval_and_log(phase_name, step + 1)
            if (step + 1) % args.save_every == 0:
                save_checkpoint(os.path.join(args.out_dir, "ckpt_latest.pt"), d4_model, phase_name, step + 1, best_val_kl, args)

    # Phase A: train constrained equiv_modules only
    run_phase("PhaseA", args.steps_a, train_heads=False, base_lr=args.lr_a, warmup=min(100, args.steps_a // 5))
    eval_and_log("after_PhaseA", args.steps_a)

    # Phase B: train constrained equiv_modules + unconstrained heads
    run_phase("PhaseB", args.steps_b, train_heads=True, base_lr=args.lr_b, warmup=args.warmup_b)
    eval_and_log("after_PhaseB", args.steps_b)
    save_checkpoint(os.path.join(args.out_dir, "ckpt_final.pt"), d4_model, "done", args.steps_b, best_val_kl, args)

    print("Exporting final and best v17 .bin models ...", flush=True)
    final_export = export_v17_bin(d4_model, args.out_dir, "model_d4_final", f"tf2-b10c384-{args.cond}-final", val_bin, val_glob)
    best_ckpt = torch.load(os.path.join(args.out_dir, "ckpt_best.pt"), map_location="cpu")
    d4_model.cpu()
    d4_model.equiv_modules.load_state_dict(best_ckpt["equiv_state_dict"])
    d4_model.base_model.load_state_dict(best_ckpt["base_state_dict"])
    best_export = export_v17_bin(d4_model, args.out_dir, "model_d4_best", f"tf2-b10c384-{args.cond}-best", val_bin, val_glob)

    summary = {
        "total_elapsed_s": round(time.time() - t0, 2),
        "args": vars(args),
        "build_info": {k: v for k, v in build_info.items() if k != "align_summary"},
        "attn_head_specs": d4_model.arch_spec.attn_head_specs,
        "free_params": free_params,
        "total_params": total_params,
        "teacher_val_baseline": teacher_val_metrics,
        "best_val_kl": best_val_kl,
        "final_export": final_export,
        "best_export": best_export,
    }
    with open(os.path.join(args.out_dir, "run_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Done! Summary written to {os.path.join(args.out_dir, 'run_summary.json')}", flush=True)


if __name__ == "__main__":
    main()
