"""Check remote flareon runs and pull lightweight metrics or model binaries."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys


_KATAGO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def _resolve_host_repo(host: str, repo: str) -> tuple[str, str]:
    resolved_host = host or os.environ.get("KATAGO_REMOTE_HOST", "flareon")
    resolved_repo = (repo or os.environ.get("KATAGO_REMOTE_REPO", "/home/kuramitsu/KataGo")).rstrip("/")
    return resolved_host, resolved_repo


def cmd_status(host: str, repo: str, run_name: str | None) -> None:
    if run_name:
        remote_cmd = (
            f"ls -lh {repo}/d4_work/runs/{run_name}/ && "
            f"echo '--- metrics.jsonl tail ---' && "
            f"tail -n 5 {repo}/d4_work/runs/{run_name}/metrics.jsonl 2>/dev/null || true"
        )
    else:
        remote_cmd = (
            f"ls -lh {repo}/d4_work/runs/ 2>/dev/null || true && "
            f"echo '--- orig baselines ---' && "
            f"ls -lh {repo}/d4_work/orig_*baseline*.json 2>/dev/null || true"
        )
    subprocess.run(["ssh", host, remote_cmd], check=True)


def cmd_pull(host: str, repo: str, run_name: str, with_bin: bool, with_ckpt: bool) -> None:
    local_work = os.path.join(_KATAGO_ROOT, "d4_work")
    local_run = os.path.join(local_work, "runs", run_name)
    os.makedirs(local_run, exist_ok=True)

    # Pull top-level baseline/eval JSONs if present on remote
    subprocess.run(
        [
            "rsync",
            "-avh",
            "--include=orig_*baseline*.json",
            "--exclude=*",
            f"{host}:{repo}/d4_work/",
            local_work + "/",
        ],
        check=True,
    )

    # Pull run artifacts
    rsync_cmd = [
        "rsync",
        "-avh",
        "--progress",
        "--include=*.jsonl",
        "--include=*.json",
        "--include=log.txt",
    ]
    if with_bin:
        rsync_cmd.append("--include=*.bin")
    if with_ckpt:
        rsync_cmd.append("--include=*.pt")
    rsync_cmd.extend([
        "--exclude=*",
        f"{host}:{repo}/d4_work/runs/{run_name}/",
        local_run + "/",
    ])
    subprocess.run(rsync_cmd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect and sync KataGo D4 runs from flareon")
    parser.add_argument("--host", default="", help="SSH host alias (default KATAGO_REMOTE_HOST or flareon)")
    parser.add_argument("--remote-repo", default="", help="Remote KataGo path (default /home/kuramitsu/KataGo)")
    sub = parser.add_subparsers(dest="subcmd", required=True)

    p_st = sub.add_parser("status", help="List remote runs or show tail of one run")
    p_st.add_argument("run_name", nargs="?", default=None)

    p_pl = sub.add_parser("pull", help="Pull logs/metrics (and optionally .bin/.pt) for a run")
    p_pl.add_argument("run_name")
    p_pl.add_argument("--with-bin", action="store_true", help="Also pull exported .bin models")
    p_pl.add_argument("--with-ckpt", action="store_true", help="Also pull .pt checkpoints")

    args = parser.parse_args()
    host, repo = _resolve_host_repo(args.host, args.remote_repo)
    if args.subcmd == "status":
        cmd_status(host, repo, args.run_name)
    elif args.subcmd == "pull":
        cmd_pull(host, repo, args.run_name, with_bin=args.with_bin, with_ckpt=args.with_ckpt)
    else:
        sys.exit(2)


if __name__ == "__main__":
    main()
