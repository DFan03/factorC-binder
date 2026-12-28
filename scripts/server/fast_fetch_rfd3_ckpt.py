#!/usr/bin/env python3
"""Resumable multi-stream HTTP Range fetcher for RFD3 checkpoint (`rfd3_latest.ckpt`)."""
from __future__ import annotations

import argparse
import os
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

URL = "https://files.ipd.uw.edu/pub/rfd3/rfd3_foundry_2025_12_01_remapped.ckpt"


def _head_size(url: str) -> int:
    req = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(req, timeout=20) as resp:
        return int(resp.headers["Content-Length"])


def _fetch_part(url: str, start: int, end: int, part_path: Path) -> int:
    expected = end - start + 1
    for attempt in range(1, 6):
        cur = part_path.stat().st_size if part_path.exists() else 0
        if cur == expected:
            return expected
        if cur > expected:
            part_path.unlink()
            cur = 0
        req = urllib.request.Request(url, headers={"Range": f"bytes={start + cur}-{end}"})
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                mode = "ab" if cur > 0 else "wb"
                with part_path.open(mode) as fh:
                    while True:
                        buf = resp.read(262144)
                        if not buf:
                            break
                        fh.write(buf)
            if part_path.stat().st_size == expected:
                return expected
        except Exception as exc:
            print(f"[warn] part {part_path.name} attempt {attempt} err={exc}", flush=True)
            time.sleep(2 * attempt)
    raise RuntimeError(f"Failed part {part_path.name}: got {part_path.stat().st_size if part_path.exists() else 0}/{expected}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="<DATA_ROOT>/pd/weights/rfd3/rfd3_latest.ckpt")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--chunks", type=int, default=32)
    args = ap.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    total = _head_size(URL)
    if out_path.exists() and out_path.stat().st_size == total:
        print(f"ALREADY COMPLETE: {out_path} ({total} bytes)", flush=True)
        return 0

    parts_dir = Path("<DATA_ROOT>/tmp/rfd3_ckpt_parts")
    parts_dir.mkdir(parents=True, exist_ok=True)
    chunk_sz = (total + args.chunks - 1) // args.chunks
    tasks = []
    for i in range(args.chunks):
        s = i * chunk_sz
        e = min(total - 1, (i + 1) * chunk_sz - 1)
        if s <= e:
            tasks.append((i, s, e, parts_dir / f"part_{i:03d}.bin"))

    t0 = time.time()
    print(f"Fetching {total / 1e9:.3f} GB in {len(tasks)} chunks ({args.workers} workers)...", flush=True)
    done_bytes = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(_fetch_part, URL, s, e, p): (i, p) for i, s, e, p in tasks}
        for fut in as_completed(futs):
            i, p = futs[fut]
            n = fut.result()
            done_bytes += n
            dt = max(1e-3, time.time() - t0)
            print(
                f"  done part {i:02d}/{len(tasks)}  total={done_bytes/1e6:.1f}/{total/1e6:.1f} MB  "
                f"avg={done_bytes/dt/1e6:.2f} MB/s",
                flush=True,
            )

    tmp_out = out_path.with_suffix(".ckpt.tmp")
    with tmp_out.open("wb") as fout:
        for _, _, _, p in tasks:
            with p.open("rb") as fin:
                while True:
                    buf = fin.read(4 * 1024 * 1024)
                    if not buf:
                        break
                    fout.write(buf)
    assert tmp_out.stat().st_size == total, f"Size mismatch {tmp_out.stat().st_size} != {total}"
    os.replace(tmp_out, out_path)
    for _, _, _, p in tasks:
        p.unlink(missing_ok=True)
    print(f"DONE_RFD3_CKPT: {out_path} ({total} bytes in {time.time() - t0:.1f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
