#!/usr/bin/env python3
"""Overnight watcher: does a fresh agy session obey the new rules, and is spend down?

Samples agy's trajectory databases on an interval and records, per sample:
  - totals for the day (steps, raw tokens, cache-discounted effective tokens)
  - per-session peak context against the model's window
  - which models are in use
  - rule violations, each tied to the rule it breaks

Violations watched for:
  xhigh_model      any *-xhigh or *-tiered-* model (effort cap is `high`, PI 2026-11-30)
  alias_leak       gemini-4-hydrogen-tiered-* = the mis-mapped `pro` alias returning
  cap_breach       a session past the hard cap (45% context or 180 steps) that kept
                   making non-handoff tool calls, i.e. the hook failed to bite
  long_session     >= 400 steps, the shape that ate 49% of spend on 2026-11-30

Writes ~/.cache/agy-token-watch/{samples.jsonl,status.json} and exits at --until
(local HH:MM) so the caller is notified and can write the morning report.

Usage:
    python3 scripts/watch_agy_night.py --until 07:00 --interval 600
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import sqlite3
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
CONV = Path.home() / ".gemini" / "antigravity-cli" / "conversations"
OUT = Path.home() / ".cache" / "agy-token-watch"
CAP_LOG = Path.home() / ".cache" / "agy-session-cap" / "events.log"

HARD_PCT, HARD_STEPS = 45.0, 180
MODEL_RE = re.compile(rb"(gemini-[-a-z0-9.]{4,40})")

# Baseline measured before the changes (2026-11-30, pre-cap).
BASELINE = {"date": "2026-11-30", "steps": 10879, "raw_M": 2446.5, "eff_M": 439.0,
            "tok_per_step_k": 225, "avg_peak_ctx_k": 216}

sys.path.insert(0, str(REPO / "scripts"))
from token_audit import read_session  # noqa: E402

# Scanning every transcript each sample is far too slow (134 DBs, some 128 MB), so
# only look at recently touched ones and cache by (name, mtime, size): an unchanged
# database is never re-read.
RECENT_HOURS = 36.0
# Today is a MIXED day: the cap/model/ops changes landed late on 2026-11-30, so
# sessions started before the cutover must not be scored against the new rules.
CUTOVER_DEFAULT = "2026-11-30 22:45"
_CACHE: dict[tuple, tuple] = {}


def models_and_flags(db: Path) -> tuple[dict, bool]:
    """Return (model counts, whether a SESSION CAP notice appears in the transcript)."""
    counts: dict[str, int] = {}
    capped = False
    try:
        con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        try:
            for (pay,) in con.execute("select step_payload from steps"):
                if not pay:
                    continue
                if b"SESSION CAP" in pay:
                    capped = True
                for m in MODEL_RE.finditer(pay):
                    name = m.group(1).decode()
                    if name.startswith("gemini-sync"):
                        continue
                    counts[name] = counts.get(name, 0) + 1
        finally:
            con.close()
    except sqlite3.Error:
        pass
    return counts, capped


def scan(db: Path) -> tuple | None:
    """(rec, models, capped) for one database, cached while it is unchanged."""
    st = db.stat()
    key = (db.name, int(st.st_mtime), st.st_size)
    if key in _CACHE:
        return _CACHE[key]
    rec = read_session(db)
    if not rec:
        return None
    val = (rec, *models_and_flags(db))
    _CACHE[key] = val
    for k in [k for k in _CACHE if k[0] == db.name and k != key]:
        _CACHE.pop(k, None)
    return val


def agy_memory() -> dict:
    """RSS of the running agy process against total RAM.

    Why this is watched: on 2026-12-01 08:35:32 the kernel OOM-killed agy at
    13.87 GB RSS on a 15 GB box, under 4 minutes after it started, while it was
    fanning out subagents. Memory -- not tokens -- was the binding constraint,
    and nothing in the project noticed until the session simply vanished.
    """
    info: dict = {"rss_gb": None, "total_gb": None, "pct": None, "pid": None}
    try:
        total_kb = 0
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                total_kb = int(line.split()[1])
                break
        best = (0, None)
        for proc in Path("/proc").iterdir():
            if not proc.name.isdigit():
                continue
            try:
                if Path(proc, "comm").read_text().strip() != "agy":
                    continue
                for line in Path(proc, "status").read_text().splitlines():
                    if line.startswith("VmRSS:"):
                        best = max(best, (int(line.split()[1]), int(proc.name)))
                        break
            except OSError:
                continue
        rss_kb, pid = best
        if rss_kb and total_kb:
            info = {"rss_gb": round(rss_kb / 1048576, 2), "total_gb": round(total_kb / 1048576, 2),
                    "pct": round(100.0 * rss_kb / total_kb, 1), "pid": pid}
    except OSError:
        pass
    return info


OOM_WARN_PCT = float(os.environ.get("AGY_OOM_WARN_PCT", 70))


def sample(cutover_ts: float = 0.0) -> dict:
    today = dt.date.today().isoformat()
    sessions, violations = [], []
    agg = {"sessions": 0, "steps": 0, "raw": 0, "eff": 0, "peak_sum": 0}
    cutoff = time.time() - RECENT_HOURS * 3600

    for db in CONV.glob("*.db"):
        if db.stat().st_mtime < cutoff:
            continue
        got = scan(db)
        if not got:
            continue
        rec, models, capped = got
        mtime_day = dt.date.fromtimestamp(db.stat().st_mtime).isoformat()
        # st_ctime = when this session started; decides pre/post cutover.
        post = db.stat().st_ctime >= cutover_ts
        pct = (100.0 * rec["peak_ctx"] / rec["window"]) if rec["window"] else 0.0
        sid = rec["session"][:8]

        if not post:
            continue  # pre-cutover session: not governed by the new rules
        for name in models:
            if "xhigh" in name:
                violations.append({"kind": "xhigh_model", "session": sid, "model": name})
            if "tiered" in name:
                violations.append({"kind": "alias_leak", "session": sid, "model": name})
        # Only a breach if the cap never spoke up; a capped session that stopped is correct.
        if (pct >= HARD_PCT or rec["steps"] >= HARD_STEPS) and not capped:
            violations.append({"kind": "cap_breach", "session": sid,
                               "ctx_pct": round(pct, 1), "steps": rec["steps"]})
        if rec["steps"] >= 400:
            violations.append({"kind": "long_session", "session": sid, "steps": rec["steps"]})

        if mtime_day >= today:
            agg["sessions"] += 1
            agg["steps"] += rec["steps"]
            agg["raw"] += rec["total"]
            agg["eff"] += rec["effective"]
            agg["peak_sum"] += rec["peak_ctx"]
            sessions.append({"id": sid, "steps": rec["steps"], "raw_M": round(rec["total"] / 1e6, 3),
                             "eff_M": round(rec["effective"] / 1e6, 3),
                             "ctx_k": rec["peak_ctx"] // 1000, "window_k": rec["window"] // 1000,
                             "ctx_pct": round(pct, 1), "capped": capped,
                             "models": sorted(models)})

    mem = agy_memory()
    if mem["pct"] is not None and mem["pct"] >= OOM_WARN_PCT:
        violations.append({"kind": "oom_risk", "session": f"pid {mem['pid']}",
                           "rss_gb": mem["rss_gb"], "pct": mem["pct"]})

    n = max(agg["sessions"], 1)
    return {
        "agy_memory": mem,
        "ts": dt.datetime.now().isoformat(timespec="seconds"),
        "day": today,
        "totals": {"sessions": agg["sessions"], "steps": agg["steps"],
                   "raw_M": round(agg["raw"] / 1e6, 2), "eff_M": round(agg["eff"] / 1e6, 2),
                   "tok_per_step_k": round(agg["raw"] / max(agg["steps"], 1) / 1000),
                   "avg_peak_ctx_k": round(agg["peak_sum"] / n / 1000)},
        "violations": violations,
        "sessions": sorted(sessions, key=lambda s: -s["raw_M"])[:12],
        "cap_events": CAP_LOG.read_text(encoding="utf-8").splitlines()[-12:] if CAP_LOG.exists() else [],
        "baseline": BASELINE,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--until", default="07:00", help="local HH:MM to stop at (default 07:00)")
    ap.add_argument("--interval", type=int, default=600, help="seconds between samples")
    ap.add_argument("--max-hours", type=float, default=12.0)
    ap.add_argument("--cutover", default=CUTOVER_DEFAULT,
                    help="local 'YYYY-MM-DD HH:MM'; sessions started before this are not scored")
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    hh, mm = (int(x) for x in args.until.split(":"))
    now = dt.datetime.now()
    deadline = now.replace(hour=hh, minute=mm, second=0, microsecond=0)
    if deadline <= now:
        deadline += dt.timedelta(days=1)
    deadline = min(deadline, now + dt.timedelta(hours=args.max_hours))

    cut = dt.datetime.strptime(args.cutover, "%Y-%m-%d %H:%M").timestamp()
    print(f"watching until {deadline:%Y-%m-%d %H:%M}, every {args.interval}s; "
          f"scoring only sessions started after {args.cutover}", flush=True)
    samples = OUT / "samples.jsonl"
    while dt.datetime.now() < deadline:
        try:
            s = sample(cut)
            with samples.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(s) + "\n")
            (OUT / "status.json").write_text(json.dumps(s, indent=2), encoding="utf-8")
            v = s["violations"]
            m = s["agy_memory"]
            mem_s = f" mem={m['rss_gb']}G/{m['total_gb']}G ({m['pct']}%)" if m["pct"] is not None else " mem=-"
            print(f"[{s['ts']}] sessions={s['totals']['sessions']} steps={s['totals']['steps']} "
                  f"raw={s['totals']['raw_M']}M eff={s['totals']['eff_M']}M "
                  f"tok/step={s['totals']['tok_per_step_k']}k{mem_s} violations={len(v)}"
                  + (f" -> {sorted({x['kind'] for x in v})}" if v else ""), flush=True)
        except Exception as exc:  # keep watching through transient errors
            print(f"[{dt.datetime.now():%H:%M:%S}] sample error: {exc!r}", flush=True)
        time.sleep(max(args.interval, 30))

    print("WATCH WINDOW COMPLETE", flush=True)
    final = sample(cut)
    (OUT / "status.json").write_text(json.dumps(final, indent=2), encoding="utf-8")
    print(json.dumps(final["totals"], indent=2), flush=True)
    print(f"violations: {len(final['violations'])}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
