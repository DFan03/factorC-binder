#!/usr/bin/env python3
"""One-call mechanical ops for factorC-binder (Two-Plane compliant, no client sync).

    python3 scripts/ops.py checkpoint -m "msg"           # git add + commit (+ --push)
    python3 scripts/ops.py sync-git                      # binary-guarded fast-forward push
    python3 scripts/ops.py deliver <paths> --subdir html # rsync -> work deliverables/<subdir>/
    python3 scripts/ops.py sync-server                   # rsync control-plane repo -> work
    python3 scripts/ops.py fetch <run_name> --summaries  # work run dir -> local results/
    python3 scripts/ops.py status                        # git + work GPU + recent runs
"""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
PATHS_JSON = REPO / "project_paths.json"
SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10"]
ALLOWED_SUBDIRS = ("html", "pymol", "reports", "orders", "briefs")


def _load_paths() -> dict:
    try:
        data = json.loads(PATHS_JSON.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


PATHS = _load_paths()
WORK_HOST = str(PATHS.get("work_host") or "work")
WORK_REPO = str(PATHS.get("work_data_root") or "<DATA_ROOT>/protein-design/factorC-binder")
WORK_DELIVERABLES = str(PATHS.get("work_deliverables_for_pi") or f"{WORK_REPO}/deliverables")
SERVER_RUNS = str(PATHS.get("work_compute_runs") or "<DATA_ROOT>/pd/runs")


def run(cmd: list[str], dry: bool, check: bool = True, capture: bool = False) -> subprocess.CompletedProcess:
    print(f"  $ {' '.join(shlex.quote(c) for c in cmd)}", flush=True)
    if dry:
        return subprocess.CompletedProcess(cmd, 0, "", "")
    r = subprocess.run(cmd, cwd=REPO, text=True, capture_output=capture, check=False)
    if capture and r.stdout:
        print(r.stdout.rstrip())
    if check and r.returncode != 0:
        if capture and r.stderr:
            print(r.stderr.rstrip(), file=sys.stderr)
        raise SystemExit(f"FAILED ({r.returncode}): {' '.join(cmd)}")
    return r


def cmd_checkpoint(a) -> int:
    """git add -A + commit (optional --push)."""
    if not a.message:
        raise SystemExit("checkpoint needs -m/--message")
    st = run(["git", "status", "--porcelain"], a.dry_run, capture=True)
    if not a.dry_run and not (st.stdout or "").strip():
        print("nothing to commit")
        return 0
    run(["git", "add", "-A"], a.dry_run)
    run(["git", "commit", "-m", a.message], a.dry_run)
    if a.push:
        br = run(["git", "rev-parse", "--abbrev-ref", "HEAD"], a.dry_run, capture=True)
        run(["git", "push", "origin", (br.stdout or "main").strip() or "main"], a.dry_run)
    else:
        print("  (not pushed; pass --push only when explicitly requested)")
    return 0


def cmd_deliver(a) -> int:
    """rsync human-facing deliverables to canonical work deliverables/<subdir>/."""
    if a.subdir not in ALLOWED_SUBDIRS:
        raise SystemExit(f"--subdir must be one of {ALLOWED_SUBDIRS}, got {a.subdir!r}")
    missing = [p for p in a.paths if not (REPO / p).exists()]
    if missing:
        raise SystemExit(f"not found: {missing}")
    remote_dir = f"{WORK_DELIVERABLES}/{a.subdir}"
    run(SSH + [WORK_HOST, f"mkdir -p {shlex.quote(remote_dir)}"], a.dry_run)
    run(["rsync", "-a", "--stats", *a.paths, f"{WORK_HOST}:{remote_dir}/"], a.dry_run)
    return 0


def cmd_sync_server(a) -> int:
    """Sync tracked/control-plane files to work data root (never deletes work heavy data)."""
    cmd = [
        "rsync", "-a",
        "--exclude=.git",
        "--exclude=__pycache__",
        "--exclude=*.pyc",
        "--exclude=runs/",
        "--exclude=deliverables/",
        "--exclude=results/",
        "--exclude=cache/",
        f"{REPO}/",
        f"{WORK_HOST}:{WORK_REPO}/",
    ]
    run(cmd, a.dry_run)
    return 0


def cmd_sync_git(a) -> int:
    """Run binary-guarded fast-forward git push via scripts/git_sync.sh."""
    script = REPO / "scripts/git_sync.sh"
    if not script.exists():
        raise SystemExit("scripts/git_sync.sh missing")
    cmd = ["bash", str(script)]
    if a.dry_run:
        cmd.append("--dry-run")
    run(cmd, False)
    return 0


def cmd_fetch(a) -> int:
    """Pull small run summaries back from work into results/<name>/."""
    local = REPO / "results" / a.run
    run(["mkdir", "-p", str(local)], a.dry_run)
    src = f"{WORK_HOST}:{SERVER_RUNS}/{a.run}/"
    args = ["rsync", "-a", "--info=stats1"]
    if a.summaries:
        args += ["--include=*/", "--include=*.tsv", "--include=*.json", "--include=*.md",
                 "--include=*.log", "--exclude=*"]
    args += [src, f"{local}/"]
    run(args, a.dry_run)
    return 0


def cmd_status(a) -> int:
    run(["git", "status", "--short", "--branch"], a.dry_run, capture=True, check=False)
    run(["git", "log", "--oneline", "-3"], a.dry_run, capture=True, check=False)
    run(SSH + [WORK_HOST, f"nvidia-smi --query-gpu=utilization.gpu,memory.used "
                          f"--format=csv,noheader; ls -1 {shlex.quote(SERVER_RUNS)} | tail -5"],
        a.dry_run, capture=True, check=False)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", help="print the plan, change nothing")
    sub = ap.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("checkpoint", help="git add -A + commit (+ --push)")
    c.add_argument("-m", "--message")
    c.add_argument("--push", action="store_true")
    c.set_defaults(fn=cmd_checkpoint)

    d = sub.add_parser("deliver", help="rsync deliverables to work deliverables/<subdir>/")
    d.add_argument("paths", nargs="+")
    d.add_argument("--subdir", default="reports", choices=ALLOWED_SUBDIRS)
    d.set_defaults(fn=cmd_deliver)

    s = sub.add_parser("sync-server", help="rsync control-plane repo to work")
    s.set_defaults(fn=cmd_sync_server)

    sg = sub.add_parser("sync-git", aliases=["push"], help="binary-guarded fast-forward push to origin")
    sg.set_defaults(fn=cmd_sync_git)

    f = sub.add_parser("fetch", help="pull run summaries from work into results/")
    f.add_argument("run")
    f.add_argument("--summaries", action="store_true", help="only tsv/json/md/log")
    f.set_defaults(fn=cmd_fetch)

    t = sub.add_parser("status", help="git + work GPU + recent runs in one call")
    t.set_defaults(fn=cmd_status)

    a = ap.parse_args()
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
