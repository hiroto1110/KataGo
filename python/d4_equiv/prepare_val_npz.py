"""Inspect KataGo .npz shards and sample a fixed compressed validation .npz subset."""

from __future__ import annotations

import argparse
import os
import sys
from typing import Dict, List

import numpy as np

_KATAGO_PYTHON_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _KATAGO_PYTHON_DIR not in sys.path:
    sys.path.insert(0, _KATAGO_PYTHON_DIR)

from katago.train.data_processing_pytorch import pad_global_targets_nc  # noqa: E402

from d4_equiv.gpu_distill import discover_npz_files  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Sample a fixed validation .npz from KataGo .npz shards")
    parser.add_argument("--src-dir", required=True, help="Path to source .npz file, directory, or glob")
    parser.add_argument("--out-npz", required=True, help="Output path for sampled validation .npz")
    parser.add_argument("--num-rows", type=int, default=4096, help="Number of rows to sample (default 4096)")
    parser.add_argument("--only-19x19", action="store_true", help="Sample only full 19x19 board positions")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    files = discover_npz_files(args.src_dir)
    print(f"Scanning {len(files)} .npz files in {args.src_dir} ...", flush=True)

    # Pass 1: count total and 19x19 rows per file
    file_metas: List[Dict[str, object]] = []
    total_rows = 0
    total_19x19 = 0
    eligible_total = 0

    for idx, path in enumerate(files):
        with np.load(path) as npz:
            bin_packed = npz["binaryInputNCHWPacked"]
            n_rows = int(bin_packed.shape[0])
            mask_sum = np.unpackbits(bin_packed[:, 0:1, :], axis=2)[:, 0, :361].sum(axis=1)
            is_19 = mask_sum == 361
            n_19 = int(is_19.sum())
        total_rows += n_rows
        total_19x19 += n_19
        eligible_indices = np.flatnonzero(is_19) if args.only_19x19 else np.arange(n_rows, dtype=np.int64)
        n_elig = int(eligible_indices.shape[0])
        if n_elig > 0:
            file_metas.append(
                {
                    "path": path,
                    "offset": eligible_total,
                    "count": n_elig,
                    "eligible_indices": eligible_indices,
                }
            )
            eligible_total += n_elig
        if (idx + 1) % 200 == 0 or idx + 1 == len(files):
            print(
                f"  Scanned {idx + 1}/{len(files)} files: total_rows={total_rows:,}, "
                f"19x19_rows={total_19x19:,} ({100.0 * total_19x19 / max(1, total_rows):.1f}%)",
                flush=True,
            )

    if eligible_total == 0:
        raise RuntimeError("No eligible rows found.")

    n_sample = min(args.num_rows, eligible_total)
    rng = np.random.default_rng(args.seed)
    chosen_global = np.sort(rng.choice(eligible_total, size=n_sample, replace=False))
    print(f"Sampling {n_sample:,} rows out of {eligible_total:,} eligible rows ...", flush=True)

    # Pass 2: extract sampled rows from touched files only
    bin_list = []
    glob_list = []
    pol_list = []
    gtgt_list = []

    cursor = 0
    for meta in file_metas:
        if cursor >= n_sample:
            break
        start_off = int(meta["offset"])  # type: ignore[arg-type]
        end_off = start_off + int(meta["count"])  # type: ignore[arg-type]
        if chosen_global[cursor] >= end_off:
            continue
        hi = cursor
        while hi < n_sample and chosen_global[hi] < end_off:
            hi += 1
        local_elig = chosen_global[cursor:hi] - start_off
        row_idx = meta["eligible_indices"][local_elig]  # type: ignore[index]
        with np.load(str(meta["path"])) as npz:
            bin_list.append(npz["binaryInputNCHWPacked"][row_idx].copy())
            glob_list.append(npz["globalInputNC"][row_idx].copy())
            pol_list.append(npz["policyTargetsNCMove"][row_idx].copy())
            gtgt_list.append(pad_global_targets_nc(npz["globalTargetsNC"][row_idx]).copy())
        cursor = hi

    bin_arr = np.concatenate(bin_list, axis=0)
    glob_arr = np.concatenate(glob_list, axis=0)
    pol_arr = np.concatenate(pol_list, axis=0)
    gtgt_arr = np.concatenate(gtgt_list, axis=0)

    # Shuffle sampled rows
    perm = rng.permutation(n_sample)
    bin_arr = bin_arr[perm]
    glob_arr = glob_arr[perm]
    pol_arr = pol_arr[perm]
    gtgt_arr = gtgt_arr[perm]

    saved_19 = int((np.unpackbits(bin_arr[:, 0:1, :], axis=2)[:, 0, :361].sum(axis=1) == 361).sum())
    os.makedirs(os.path.dirname(os.path.abspath(args.out_npz)), exist_ok=True)
    np.savez_compressed(
        args.out_npz,
        binaryInputNCHWPacked=bin_arr,
        globalInputNC=glob_arr,
        policyTargetsNCMove=pol_arr,
        globalTargetsNC=gtgt_arr,
    )
    size_mb = os.path.getsize(args.out_npz) / (1024.0 * 1024.0)
    print(
        f"Saved {n_sample:,} rows (19x19={saved_19:,}, {100.0 * saved_19 / n_sample:.1f}%) "
        f"to {args.out_npz} ({size_mb:.2f} MiB)",
        flush=True,
    )


if __name__ == "__main__":
    main()
