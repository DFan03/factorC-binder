#!/usr/bin/env python3
"""Zero-token, zero-SSH local event waiter for protein-design milestones and errors.

Polls local state files (`status.json`, `pool_queue/{done,failed}`, `colab_pool_status.json`,
and `systemctl --user is-active`) every `--poll-sec` seconds until a new milestone or
error occurs, updates `milestone_cursor.json` atomically, prints a crisp 1-5 line summary
(`NEW_VM`, `SWEET_SPOT`, `MD_DONE`, `MD_EARLY_STOP`, `ALL_DONE`, `AF3_DONE`, or `ERROR`), and exits 0.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BISECT_STATUS = REPO_ROOT / "glyco_binders" / "runs" / "linker_bisect" / "status.json"
DEFAULT_QUEUE_DIR = REPO_ROOT / "glyco_binders" / "runs" / "wave15_multivalent_s4lock" / "pool_queue"
DEFAULT_POOL_STATUS = REPO_ROOT / "glyco_binders" / "logs" / "colab_pool_status.json"
DEFAULT_CURSOR_PATH = REPO_ROOT / "glyco_binders" / "logs" / "milestone_cursor.json"
DEFAULT_SERVICES = ("linker-bisect.service", "wave15-colab-pool.service")
DEFAULT_POLL_SEC = 10.0
DEFAULT_IDLE_THRESHOLD_SEC = 900.0
AF3_GPU_TIERS = frozenset({"A100", "L4", "G4"})
DEFAULT_CLUSTER_EVENT_TYPES = frozenset(
    {"JOB_DONE", "JOB_MIGRATED", "JOB_FAILED", "QUEUE_DRAINED", "HOST_NVML_MISMATCH"}
)

_INACTIVE_SLOT_STATES = frozenset({"", "EMPTY", "NONE", "OFFLINE", "DEAD", "STOPPED", "TERMINATED"})

_TAG_PRIORITY = {
    "ERROR": 0,
    "ALL_DONE": 1,
    "JOB_MIGRATED": 2,
    "NEW_VM": 2,
    "MD_EARLY_STOP": 3,
    "SWEET_SPOT": 4,
    "MD_DONE": 5,
    "AF3_DONE": 6,
}


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _read_json_safe(path: Path) -> dict[str, Any] | None:
    try:
        if not path.exists():
            return None
        raw = json.loads(path.read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(dict(payload), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def check_services_systemd(services: Sequence[str]) -> dict[str, str]:
    """Query `systemctl --user is-active` for each unit without raising on inactive/missing."""
    svc_list = [str(s) for s in services if str(s).strip()]
    if not svc_list:
        return {}
    try:
        res = subprocess.run(
            ["systemctl", "--user", "is-active", *svc_list],
            check=False,
            capture_output=True,
            text=True,
            timeout=5,
        )
        lines = [ln.strip() for ln in res.stdout.splitlines()]
    except (OSError, subprocess.SubprocessError):
        return {svc: "unknown" for svc in svc_list}
    return {svc: (lines[i] if i < len(lines) and lines[i] else "unknown") for i, svc in enumerate(svc_list)}


def _scan_queue_dir(subdir: Path) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    if not subdir.is_dir():
        return records
    try:
        files = sorted(subdir.glob("*.json"))
    except OSError:
        return records
    for path in files:
        data = _read_json_safe(path)
        if data is None:
            continue
        job_id = str(data.get("job_id") or path.stem)
        es_obj = data.get("early_stop")
        early_stop = str(data.get("status") or "") == "done_early_stop" or (
            isinstance(es_obj, Mapping) and bool(es_obj.get("early_stopped"))
        )
        reason = str(es_obj.get("reason") or "") if isinstance(es_obj, Mapping) else ""
        records[job_id] = {
            "job_type": str(data.get("job_type") or ""),
            "status": str(data.get("status") or ""),
            "early_stop": early_stop,
            "reason": reason,
            "last_error": str(data.get("last_error") or ""),
        }
    return records


def _count_json_files(subdir: Path) -> int | None:
    if not subdir.is_dir():
        return None
    try:
        return sum(1 for _ in subdir.glob("*.json"))
    except OSError:
        return None


def _collect_pse_files(run_dir: Path, binders_done: Mapping[str, Mapping[str, Any]]) -> list[str]:
    found: set[str] = set()
    for d in (run_dir / "renders", run_dir):
        if d.is_dir():
            try:
                for p in d.glob("*.pse"):
                    found.add(str(p))
            except OSError:
                pass
    for info in binders_done.values():
        pse = str(info.get("pse_path") or "").strip()
        if pse:
            found.add(pse)
    return sorted(found)


def _extract_slot_list(pool_status: Mapping[str, Any] | None, queue_dir: Path) -> list[Mapping[str, Any]]:
    if pool_status and isinstance(pool_status.get("active_slots"), list):
        return [s for s in pool_status["active_slots"] if isinstance(s, Mapping)]
    pool_state = _read_json_safe(queue_dir / "pool_state.json")
    if pool_state and isinstance(pool_state.get("slots"), Mapping):
        return [s for s in pool_state["slots"].values() if isinstance(s, Mapping)]
    return []


def _collect_active_vms(
    *,
    pool_status: Mapping[str, Any] | None,
    queue_dir: Path,
) -> dict[str, dict[str, str]]:
    """Return active VM metadata keyed by slot (`slot -> {session_id, alloc_ts, gpu_type, state}`)."""
    active: dict[str, dict[str, str]] = {}
    for sl in _extract_slot_list(pool_status, queue_dir):
        state = str(sl.get("state") or "").upper()
        gpu_type = str(sl.get("gpu_type") or sl.get("gpu_tier") or "").strip()
        session_id = str(sl.get("session_id") or sl.get("session_name") or sl.get("session") or "").strip()
        if state == "EMPTY" or (state in _INACTIVE_SLOT_STATES and not gpu_type and not session_id):
            continue
        slot = str(sl.get("slot_name") or sl.get("slot_id") or sl.get("slot") or session_id or "unknown")
        alloc_raw = sl.get("alloc_ts")
        if alloc_raw is None:
            alloc_raw = sl.get("created_at_ts")
        if alloc_raw is None:
            alloc_raw = sl.get("created_utc")
        alloc_ts = "" if alloc_raw is None else str(alloc_raw)
        active[slot] = {
            "session_id": session_id,
            "alloc_ts": alloc_ts,
            "gpu_type": gpu_type or "unknown",
            "state": state or "UNKNOWN",
        }
    return active


def _collect_idle_af3_vms(
    *,
    pool_status: Mapping[str, Any] | None,
    queue_dir: Path,
    pending_count: int,
    linker_bisect_active: bool,
    idle_threshold_sec: float,
    now_ts: float,
) -> dict[str, dict[str, Any]]:
    if not (pending_count > 0 or linker_bisect_active):
        return {}

    slots = _extract_slot_list(pool_status, queue_dir)

    over: dict[str, dict[str, Any]] = {}
    for sl in slots:
        state = str(sl.get("state") or "").upper()
        tier = str(sl.get("gpu_tier") or "").upper()
        if state != "IDLE" or tier not in AF3_GPU_TIERS:
            continue
        if sl.get("idle_seconds") is not None:
            try:
                idle_s = float(sl["idle_seconds"])
            except (TypeError, ValueError):
                idle_s = 0.0
        elif sl.get("idle_since_ts") is not None:
            try:
                idle_s = max(0.0, now_ts - float(sl["idle_since_ts"]))
            except (TypeError, ValueError):
                idle_s = 0.0
        else:
            idle_s = 0.0
        if idle_s > float(idle_threshold_sec):
            slot_name = str(sl.get("slot_name") or sl.get("session_name") or "unknown")
            over[slot_name] = {
                "gpu_tier": tier,
                "session_name": str(sl.get("session_name") or ""),
                "idle_seconds": round(idle_s, 1),
            }
    return over


def _read_new_cluster_events(
    events_path: Path | None,
    start_offset: int,
) -> tuple[list[dict[str, Any]], int]:
    if events_path is None or not events_path.exists():
        return [], 0
    try:
        size = events_path.stat().st_size
        offset = 0 if size < start_offset else max(0, int(start_offset))
        with events_path.open("rb") as fh:
            fh.seek(offset)
            raw = fh.read()
        new_offset = offset + len(raw)
    except OSError:
        return [], max(0, int(start_offset))
    events: list[dict[str, Any]] = []
    for ln in raw.decode("utf-8", errors="replace").splitlines():
        s = ln.strip()
        if not s:
            continue
        try:
            obj = json.loads(s)
            if isinstance(obj, dict):
                events.append(obj)
        except json.JSONDecodeError:
            continue
    return events, new_offset


def collect_snapshot(
    *,
    bisect_status_path: Path = DEFAULT_BISECT_STATUS,
    queue_dir: Path = DEFAULT_QUEUE_DIR,
    pool_status_path: Path = DEFAULT_POOL_STATUS,
    cluster_events_path: Path | None = None,
    cluster_events_offset: int = 0,
    services: Sequence[str] = DEFAULT_SERVICES,
    idle_threshold_sec: float = DEFAULT_IDLE_THRESHOLD_SEC,
    check_services_fn: Callable[[Sequence[str]], dict[str, str]] = check_services_systemd,
    now_fn: Callable[[], float] = time.time,
) -> dict[str, Any]:
    """Collect a lightweight local snapshot of bisect, pool queue, service health, and idle VMs."""
    bisect_data = _read_json_safe(bisect_status_path) or {}
    binders_raw = bisect_data.get("binders") if isinstance(bisect_data.get("binders"), Mapping) else {}
    binders_done: dict[str, dict[str, Any]] = {}
    for bkey, bval in sorted(binders_raw.items()):
        if isinstance(bval, Mapping) and bool(bval.get("done")):
            binders_done[str(bkey)] = {
                "outcome": str(bval.get("outcome") or ""),
                "best_pass": bval.get("best_pass"),
                "pse_path": str(bval.get("pse_path") or ""),
            }

    n_total = int(bisect_data.get("n_binders_total") or len(binders_raw) or 0)
    n_done = int(bisect_data.get("n_binders_done") or len(binders_done))
    pse_files = _collect_pse_files(bisect_status_path.parent, binders_done)

    done_jobs = _scan_queue_dir(queue_dir / "done")
    failed_jobs = _scan_queue_dir(queue_dir / "failed")

    pool_status = _read_json_safe(pool_status_path)
    qcounts = pool_status.get("queue_counts") if isinstance((pool_status or {}).get("queue_counts"), Mapping) else {}
    pend_dir_cnt = _count_json_files(queue_dir / "pending")
    run_dir_cnt = _count_json_files(queue_dir / "running")
    pending_count = pend_dir_cnt if pend_dir_cnt is not None else int(qcounts.get("pending") or 0)
    running_count = run_dir_cnt if run_dir_cnt is not None else int(qcounts.get("running") or 0)

    svc_states = check_services_fn(services)
    linker_bisect_active = svc_states.get("linker-bisect.service") == "active"

    active_vms = _collect_active_vms(pool_status=pool_status, queue_dir=queue_dir)
    idle_over = _collect_idle_af3_vms(
        pool_status=pool_status,
        queue_dir=queue_dir,
        pending_count=pending_count,
        linker_bisect_active=linker_bisect_active,
        idle_threshold_sec=idle_threshold_sec,
        now_ts=float(now_fn()),
    )

    new_cluster_events, next_cluster_offset = _read_new_cluster_events(
        cluster_events_path,
        cluster_events_offset,
    )

    return {
        "captured_utc": _utc_now(),
        "n_binders_total": n_total,
        "n_binders_done": n_done,
        "binders_done": binders_done,
        "pse_files": pse_files,
        "done_jobs": done_jobs,
        "failed_jobs": failed_jobs,
        "pending_count": pending_count,
        "running_count": running_count,
        "services": svc_states,
        "active_vms": active_vms,
        "idle_threshold_sec": float(idle_threshold_sec),
        "idle_af3_vms_over_threshold": idle_over,
        "new_cluster_events": new_cluster_events,
        "cluster_events_offset": next_cluster_offset,
    }


def snapshot_to_cursor(snap: Mapping[str, Any]) -> dict[str, Any]:
    """Build a baseline cursor from an initial state snapshot."""
    n_total = int(snap.get("n_binders_total") or 0)
    n_done = int(snap.get("n_binders_done") or 0)
    return {
        "updated_utc": _utc_now(),
        "all_binders_done": bool(n_total > 0 and n_done >= n_total),
        "binders_done": dict(snap.get("binders_done") or {}),
        "pse_files": list(snap.get("pse_files") or []),
        "done_jobs": dict(snap.get("done_jobs") or {}),
        "failed_jobs": dict(snap.get("failed_jobs") or {}),
        "services": dict(snap.get("services") or {}),
        "active_vms": dict(snap.get("active_vms") or {}),
        "idle_alerted_slots": sorted((snap.get("idle_af3_vms_over_threshold") or {}).keys()),
        "cluster_events_offset": int(snap.get("cluster_events_offset") or 0),
    }


def detect_events(
    cursor: Mapping[str, Any],
    snap: Mapping[str, Any],
    *,
    include_bisect_probes: bool = False,
    cluster_event_types: Sequence[str] = tuple(DEFAULT_CLUSTER_EVENT_TYPES),
) -> tuple[list[tuple[str, str]], dict[str, Any]]:
    """Compare `snap` against `cursor`, returning `(events, next_cursor)`."""
    events: list[tuple[str, str]] = []

    prev_done = cursor.get("binders_done") or {}
    cur_done = snap.get("binders_done") or {}
    newly_done = [k for k in sorted(cur_done) if k not in prev_done]

    prev_pse = set(cursor.get("pse_files") or [])
    cur_pse = set(snap.get("pse_files") or [])
    newly_pse = sorted(cur_pse - prev_pse)

    n_total = int(snap.get("n_binders_total") or 0)
    n_done = int(snap.get("n_binders_done") or 0)
    all_binders_done_now = bool(n_total > 0 and n_done >= n_total)
    was_all_binders_done = bool(cursor.get("all_binders_done", False))

    if newly_done or newly_pse:
        if all_binders_done_now and not was_all_binders_done:
            n_sweet = sum(1 for v in cur_done.values() if v.get("outcome") != "ALL_FAILED")
            detail = ", ".join(newly_done) if newly_done else Path(newly_pse[0]).name
            events.append(
                (
                    "ALL_DONE",
                    f"ALL_DONE: {n_done}/{n_total} linker-bisect binders finished ({n_sweet} sweet-spot; latest: {detail})",
                )
            )
        else:
            reported_pse: set[str] = set()
            for bkey in newly_done:
                info = cur_done[bkey]
                pse_path = str(info.get("pse_path") or "")
                if pse_path:
                    reported_pse.add(pse_path)
                if info.get("outcome") == "ALL_FAILED":
                    events.append(
                        (
                            "ERROR",
                            f"ERROR: binder {bkey} finished ALL_FAILED ({n_done}/{n_total} done)",
                        )
                    )
                else:
                    l_star = info.get("best_pass")
                    pse_note = Path(pse_path).name if pse_path else "no-pse"
                    events.append(
                        (
                            "SWEET_SPOT",
                            f"SWEET_SPOT: {bkey} L*={l_star}aa ({pse_note}, {n_done}/{n_total} done)",
                        )
                    )
            for pse in newly_pse:
                if pse not in reported_pse:
                    events.append(("SWEET_SPOT", f"SWEET_SPOT: delivered {Path(pse).name} ({pse})"))

    prev_done_jobs = cursor.get("done_jobs") or {}
    cur_done_jobs = snap.get("done_jobs") or {}
    for jid in sorted(k for k in cur_done_jobs if k not in prev_done_jobs):
        info = cur_done_jobs[jid]
        jtype = str(info.get("job_type") or "")
        if jtype == "md":
            if info.get("early_stop"):
                reason = info.get("reason") or "early_stop"
                events.append(("MD_EARLY_STOP", f"MD_EARLY_STOP: {jid} ({reason})"))
            else:
                events.append(("MD_DONE", f"MD_DONE: {jid} completed"))
        else:
            if jid.startswith("lb_") and not include_bisect_probes:
                continue
            queue_drained = int(snap.get("pending_count") or 0) == 0 and int(snap.get("running_count") or 0) == 0
            bisect_active = (snap.get("services") or {}).get("linker-bisect.service") == "active"
            if queue_drained and not bisect_active:
                events.append(("ALL_DONE", f"ALL_DONE: {jid} ({jtype or 'af3'}) completed, queue empty"))
            else:
                events.append(("AF3_DONE", f"AF3_DONE: {jid} ({jtype or 'af3'}) completed"))

    prev_failed_jobs = cursor.get("failed_jobs") or {}
    cur_failed_jobs = snap.get("failed_jobs") or {}
    for jid in sorted(k for k in cur_failed_jobs if k not in prev_failed_jobs):
        info = cur_failed_jobs[jid]
        err = info.get("last_error") or "failed"
        events.append(("ERROR", f"ERROR: job {jid} ({info.get('job_type') or 'unknown'}) failed: {err}"))

    prev_svc = cursor.get("services") or {}
    cur_svc = snap.get("services") or {}
    for svc, cur_state in sorted(cur_svc.items()):
        prev_state = prev_svc.get(svc)
        if prev_state == "active" and cur_state != "active":
            if svc == "linker-bisect.service" and all_binders_done_now and cur_state == "inactive":
                continue
            events.append(("ERROR", f"ERROR: service {svc} died ({prev_state} -> {cur_state})"))
        elif prev_state != "failed" and cur_state == "failed":
            events.append(("ERROR", f"ERROR: service {svc} entered failed state"))

    prev_vms = cursor.get("active_vms") or {}
    cur_vms = snap.get("active_vms") or {}
    for slot in sorted(cur_vms):
        info = cur_vms[slot]
        if not isinstance(info, Mapping):
            continue
        prev_info = prev_vms.get(slot)
        is_new_vm = False
        if not isinstance(prev_info, Mapping):
            is_new_vm = True
        else:
            cur_sid = str(info.get("session_id") or "")
            prev_sid = str(prev_info.get("session_id") or "")
            cur_ats = str(info.get("alloc_ts") or "")
            prev_ats = str(prev_info.get("alloc_ts") or "")
            if (cur_sid and cur_sid != prev_sid) or (cur_ats and cur_ats != prev_ats):
                is_new_vm = True
        if is_new_vm:
            gpu_type = str(info.get("gpu_type") or "unknown")
            state = str(info.get("state") or "UNKNOWN")
            events.append(("NEW_VM", f"NEW_VM: {slot} ({gpu_type}, state={state})"))

    prev_idle_alerted = set(cursor.get("idle_alerted_slots") or [])
    cur_idle_over = snap.get("idle_af3_vms_over_threshold") or {}
    thr = int(snap.get("idle_threshold_sec") or DEFAULT_IDLE_THRESHOLD_SEC)
    for slot_name in sorted(cur_idle_over):
        if slot_name not in prev_idle_alerted:
            info = cur_idle_over[slot_name]
            events.append(
                (
                    "ERROR",
                    f"ERROR: AF3 VM {slot_name} ({info.get('gpu_tier')}) idle {info.get('idle_seconds')}s > {thr}s while work active",
                )
            )

    allowed_ce = set(cluster_event_types)
    for ev in snap.get("new_cluster_events") or []:
        if not isinstance(ev, Mapping):
            continue
        etype = str(ev.get("event") or "")
        if etype not in allowed_ce:
            continue
        jid = str(ev.get("job_id") or "")
        jtype = str(ev.get("job_type") or "")
        slot = str(ev.get("slot") or ev.get("host") or "")
        if etype == "JOB_DONE":
            if jtype == "md" and str(ev.get("status") or "") == "done_early_stop":
                events.append(("MD_EARLY_STOP", f"MD_EARLY_STOP: {jid} on {slot}"))
            elif jtype == "md":
                events.append(("MD_DONE", f"MD_DONE: {jid} completed on {slot}"))
            else:
                events.append(("AF3_DONE", f"AF3_DONE: {jid} ({jtype or 'af3'}) completed on {slot}"))
        elif etype == "JOB_MIGRATED":
            events.append(
                (
                    "JOB_MIGRATED",
                    f"JOB_MIGRATED: {jid} {ev.get('from_slot')} -> {ev.get('to_slot')} (pid={ev.get('to_pid')})",
                )
            )
        elif etype == "JOB_FAILED":
            err = ev.get("error") or f"exit_code={ev.get('exit_code')}"
            events.append(("ERROR", f"ERROR: cluster job {jid} failed on {slot}: {err}"))
        elif etype == "QUEUE_DRAINED":
            events.append(
                (
                    "ALL_DONE",
                    f"ALL_DONE: cluster queue drained (done={ev.get('done')}, failed={ev.get('failed')})",
                )
            )
        elif etype == "HOST_NVML_MISMATCH":
            events.append(
                (
                    "ERROR",
                    f"ERROR: host {ev.get('host')} NVML mismatch ({ev.get('reason')})",
                )
            )
        elif etype == "JOB_STARTED":
            events.append(("AF3_DONE", f"JOB_STARTED: {jid} ({jtype}) on {slot}"))

    next_cursor = snapshot_to_cursor(snap)
    return events, next_cursor


def format_event_summary(events: Sequence[tuple[str, str]], max_lines: int = 5) -> str:
    """Format up to `max_lines` prioritized plain-text event lines."""
    ordered = sorted(events, key=lambda item: _TAG_PRIORITY.get(item[0], 99))
    lines = [msg for _, msg in ordered]
    if len(lines) <= max_lines:
        return "\n".join(lines)
    kept = lines[: max_lines - 1]
    kept.append(f"... (+{len(lines) - (max_lines - 1)} more events)")
    return "\n".join(kept)


def wait_for_milestone(
    *,
    bisect_status_path: Path = DEFAULT_BISECT_STATUS,
    queue_dir: Path = DEFAULT_QUEUE_DIR,
    pool_status_path: Path = DEFAULT_POOL_STATUS,
    cluster_events_path: Path | None = None,
    cluster_event_types: Sequence[str] = tuple(DEFAULT_CLUSTER_EVENT_TYPES),
    cursor_path: Path = DEFAULT_CURSOR_PATH,
    services: Sequence[str] = DEFAULT_SERVICES,
    poll_sec: float = DEFAULT_POLL_SEC,
    idle_threshold_sec: float = DEFAULT_IDLE_THRESHOLD_SEC,
    reset: bool = False,
    include_bisect_probes: bool = False,
    timeout_sec: float | None = None,
    check_services_fn: Callable[[Sequence[str]], dict[str, str]] = check_services_systemd,
    sleep_fn: Callable[[float], None] = time.sleep,
    now_fn: Callable[[], float] = time.time,
) -> tuple[int, str]:
    """Block locally until a new milestone/error occurs, update cursor, and return `(exit_code, text)`."""
    ce_path = Path(cluster_events_path) if cluster_events_path is not None else None
    snap_kwargs: dict[str, Any] = {
        "bisect_status_path": Path(bisect_status_path),
        "queue_dir": Path(queue_dir),
        "pool_status_path": Path(pool_status_path),
        "cluster_events_path": ce_path,
        "services": tuple(services),
        "idle_threshold_sec": float(idle_threshold_sec),
        "check_services_fn": check_services_fn,
        "now_fn": now_fn,
    }
    cursor_p = Path(cursor_path)

    cursor = None if reset else _read_json_safe(cursor_p)
    if cursor is None:
        init_offset = ce_path.stat().st_size if (ce_path is not None and ce_path.exists()) else 0
        baseline_snap = collect_snapshot(**snap_kwargs, cluster_events_offset=init_offset)
        cursor = snapshot_to_cursor(baseline_snap)
        _atomic_write_json(cursor_p, cursor)
        if timeout_sec is not None and timeout_sec <= 0:
            return 0, ""
        sleep_fn(float(poll_sec))

    deadline = (time.monotonic() + float(timeout_sec)) if timeout_sec is not None else None
    while True:
        snap = collect_snapshot(
            **snap_kwargs,
            cluster_events_offset=int(cursor.get("cluster_events_offset") or 0),
        )
        events, next_cursor = detect_events(
            cursor,
            snap,
            include_bisect_probes=include_bisect_probes,
            cluster_event_types=cluster_event_types,
        )
        if events:
            _atomic_write_json(cursor_p, next_cursor)
            return 0, format_event_summary(events)
        # Refresh cursor idle_alerted_slots / services / active_vms if state changed silently (e.g., VM released).
        if (
            next_cursor.get("idle_alerted_slots") != cursor.get("idle_alerted_slots")
            or next_cursor.get("services") != cursor.get("services")
            or next_cursor.get("active_vms") != cursor.get("active_vms")
            or next_cursor.get("cluster_events_offset") != cursor.get("cluster_events_offset")
        ):
            cursor = next_cursor
            _atomic_write_json(cursor_p, cursor)
        if deadline is not None and time.monotonic() >= deadline:
            return 124, "TIMEOUT: no milestone observed before deadline"
        sleep_fn(float(poll_sec))


def _build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Wait locally for protein-design milestones or errors.")
    ap.add_argument("--bisect-status", type=Path, default=DEFAULT_BISECT_STATUS)
    ap.add_argument("--queue-dir", type=Path, default=DEFAULT_QUEUE_DIR)
    ap.add_argument("--pool-status", type=Path, default=DEFAULT_POOL_STATUS)
    ap.add_argument("--cluster-events", type=Path, default=None, help="Optional cluster_events.jsonl path to watch.")
    ap.add_argument("--cluster-event-types", nargs="+", default=list(DEFAULT_CLUSTER_EVENT_TYPES))
    ap.add_argument("--cursor", type=Path, default=DEFAULT_CURSOR_PATH)
    ap.add_argument("--services", nargs="+", default=list(DEFAULT_SERVICES))
    ap.add_argument("--poll-sec", type=float, default=DEFAULT_POLL_SEC)
    ap.add_argument("--idle-threshold-sec", type=float, default=DEFAULT_IDLE_THRESHOLD_SEC)
    ap.add_argument("--reset", action="store_true", help="Reset baseline cursor to current state on startup.")
    ap.add_argument("--include-bisect-probes", action="store_true", help="Also wake on intermediate lb_* AF3 jobs.")
    ap.add_argument("--timeout-sec", type=float, default=None, help="Optional max wait seconds (exits 124 on timeout).")
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    signal.signal(signal.SIGINT, lambda *_: sys.exit(130))
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    args = _build_arg_parser().parse_args(argv)
    code, msg = wait_for_milestone(
        bisect_status_path=args.bisect_status,
        queue_dir=args.queue_dir,
        pool_status_path=args.pool_status,
        cluster_events_path=args.cluster_events,
        cluster_event_types=args.cluster_event_types,
        cursor_path=args.cursor,
        services=args.services,
        poll_sec=args.poll_sec,
        idle_threshold_sec=args.idle_threshold_sec,
        reset=args.reset,
        include_bisect_probes=args.include_bisect_probes,
        timeout_sec=args.timeout_sec,
    )
    if msg:
        print(msg, flush=True)
    return int(code)


if __name__ == "__main__":
    raise SystemExit(main())
