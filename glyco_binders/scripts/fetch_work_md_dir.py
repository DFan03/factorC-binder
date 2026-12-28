#!/usr/bin/env python3
"""Deterministic rsync pull of specific relative paths from `work:<DATA_ROOT>/protein-design/`."""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
REMOTE_ROOT = "work:<DATA_ROOT>/protein-design"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rel-path", action="append", required=True, help="Relative file or dir path under repo root")
    args = ap.parse_args(argv)

    for rel in args.rel_path:
        rel_clean = rel.rstrip("/")
        local_path = REPO_ROOT / rel_clean
        is_dir_hint = rel.endswith("/")
        if is_dir_hint:
            local_path.mkdir(parents=True, exist_ok=True)
            src = f"{REMOTE_ROOT}/{rel_clean}/"
            dst = f"{local_path}/"
        else:
            local_path.parent.mkdir(parents=True, exist_ok=True)
            src = f"{REMOTE_ROOT}/{rel_clean}"
            dst = str(local_path)
        cmd = ["rsync", "-av", src, dst]
        res = subprocess.run(cmd, check=False)
        if res.returncode != 0:
            return res.returncode
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
