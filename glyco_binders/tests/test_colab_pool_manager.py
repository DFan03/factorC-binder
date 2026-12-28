#!/usr/bin/env python3
"""Unit tests for Persistent Keep-Warm Colab GPU Pool Manager (`colab_pool_manager.py`)."""
from __future__ import annotations

import base64
import hashlib
import io
import json
import re
import subprocess
import sys
import tarfile
import threading
import types
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "glyco_binders" / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import colab_pool_manager as pool  # noqa: E402


@pytest.fixture(autouse=True)
def _sandbox_no_real_colab_or_subprocesses(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Hard safety firewall: forbid ANY unmocked subprocess/colab/rclone execution or live home config reads during pytest."""
    def _forbid(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError(f"FORBIDDEN unmocked subprocess call during unit tests: args={args!r}")

    monkeypatch.setattr(subprocess, "run", _forbid)
    monkeypatch.setattr(subprocess, "Popen", _forbid)
    monkeypatch.setattr(pool.subprocess, "run", _forbid)
    monkeypatch.setattr(pool, "DEFAULT_COLAB_BIN", tmp_path / "sandbox_fake_colab")
    monkeypatch.setattr(pool, "DEFAULT_COLAB_CONFIG", tmp_path / "sandbox_colab_sessions.json")
    monkeypatch.setattr(pool, "DEFAULT_CU_LEDGER_JSON", tmp_path / "sandbox_cu_ledger.json")
    monkeypatch.setattr(pool.af3h, "DEFAULT_LOCAL_RCLONE_BIN", tmp_path / "missing_rclone")
    monkeypatch.setattr(pool.af3h, "DEFAULT_LOCAL_RCLONE_CONF", tmp_path / "missing_rclone.conf")
    monkeypatch.setattr(pool.af3h, "DEFAULT_AF3_LOCAL_CACHE", tmp_path / "sandbox_af3.bin")
    monkeypatch.setattr(pool.af3h, "DEFAULT_COLAB_BIN", tmp_path / "sandbox_fake_colab")

    def _fake_ensure_af3(local_cache: Path = tmp_path / "sandbox_af3.bin", work_src: str = "") -> Path:
        local_cache.parent.mkdir(parents=True, exist_ok=True)
        if not local_cache.exists():
            local_cache.write_bytes(b"MOCK_AF3_BIN_DATA")
        return local_cache

    monkeypatch.setattr(pool.af3h, "ensure_local_af3_bin_cached", _fake_ensure_af3)
    monkeypatch.setattr(pool.af3w, "rclone_remote_file_exists", lambda *a, **kw: False)


# ---------------------------------------------------------------------------
# Deterministic Synthetic Colab Cluster Simulator
# ---------------------------------------------------------------------------
class FakeColabCluster:
    """In-memory mock of Colab CLI backend (`new`, `sessions`, `status`, `usage`, `exec`, `upload`, `download`, `stop`)."""

    def __init__(self, tmp_root: Path) -> None:
        self.tmp_root = Path(tmp_root)
        self._lock = threading.Lock()
        self.live_vms: dict[str, dict[str, Any]] = {}
        self.calls: list[list[str]] = []
        self.new_requests: list[tuple[str, str]] = []
        self.stop_requests: list[str] = []
        self.warm_launches: list[tuple[str, str]] = []
        self.job_launches: list[tuple[str, str]] = []
        self.uploaded_files: list[tuple[str, str, int]] = []
        self.fail_new_tiers: set[str] = set()
        self.fail_new_412_tiers: set[str] = set()
        self.fail_new_429_tiers: set[str] = set()
        self.fail_new_429_once_tiers: set[str] = set()
        self.fail_slot_new: dict[str, str] = {}
        self.tier_override_seq: list[str] = []
        self.balance_cu: float = 2534.18
        self.rate_cu_hr: float = 0.0
        self.fail_exec_slots: set[str] = set()
        self.unreachable_status_slots: set[str] = set()

    def add_vm(self, slot_name: str, gpu_tier: str, *, warm_af3: bool = False, warm_md: bool = False) -> None:
        vram = pool.GPU_VRAM_GB_BY_TIER.get(gpu_tier, 24.0)
        self.live_vms[slot_name] = {
            "gpu_tier": gpu_tier,
            "vram_gb": vram,
            "endpoint": f"ep-{slot_name}",
            "warm_af3": warm_af3,
            "warm_md": warm_md,
            "files": {},
            "detached": {},
        }

    def finish_detached(self, slot_name: str, remote_dir: str, rc: int = 0) -> None:
        vm = self.live_vms[slot_name]
        st = vm["detached"].setdefault(remote_dir, {"alive": True, "exit_code": None, "logs": []})
        st["alive"] = False
        st["exit_code"] = int(rc)
        st["logs"].append(f"finished rc={rc}")
        if remote_dir == "/content/pool_warm_af3" and rc == 0:
            vm["warm_af3"] = True
        elif remote_dir == "/content/pool_warm_md" and rc == 0:
            vm["warm_md"] = True
        elif remote_dir.startswith(f"{pool.REMOTE_POOL_JOBS_DIR}/") and rc == 0:
            # Synthesize valid results tarball in memory
            buf = io.BytesIO()
            jid = Path(remote_dir).name
            with tarfile.open(fileobj=buf, mode="w:gz") as tf:
                payload = json.dumps({"job_id": jid, "ok": True}).encode("utf-8")
                ti = tarfile.TarInfo(name=f"{jid}_summary.json")
                ti.size = len(payload)
                tf.addfile(ti, io.BytesIO(payload))
            vm["files"][f"{remote_dir}/results.tar.gz"] = buf.getvalue()

    def _ok(self, stdout: str = "", stderr: str = "") -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(["colab"], 0, stdout=stdout, stderr=stderr)

    def _err(self, rc: int = 1, stdout: str = "", stderr: str = "") -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(["colab"], rc, stdout=stdout, stderr=stderr)

    def __call__(self, cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        with self._lock:
            return self._handle_call(cmd, **kwargs)

    def _handle_call(self, cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        self.calls.append(list(cmd))
        # Find colab subcommand after global options (--auth=..., --config <path>)
        sub_idx = 1
        while sub_idx < len(cmd):
            tok = cmd[sub_idx]
            if tok == "--config":
                sub_idx += 2
            elif tok.startswith("-"):
                sub_idx += 1
            else:
                break
        sub = cmd[sub_idx] if sub_idx < len(cmd) else ""
        rest = cmd[sub_idx + 1 :]

        def _opt(flag: str) -> str | None:
            for i, a in enumerate(rest):
                if a == flag and i + 1 < len(rest):
                    return rest[i + 1]
            return None

        if sub == "sessions":
            if not self.live_vms:
                return self._ok("[colab] No active sessions found on server.\n")
            lines = [
                f"[{nm}] {vm['endpoint']} | Hardware: {vm['gpu_tier']} | Shape: Standard | Variant: GPU"
                for nm, vm in sorted(self.live_vms.items())
            ]
            return self._ok("\n".join(lines) + "\n")

        if sub == "usage":
            n_act = len(self.live_vms)
            return self._ok(
                f"Current balance: {self.balance_cu:.2f} compute units\n"
                f"Usage rate: {self.rate_cu_hr:.2f}/hr\n"
                f"Active assignments: {n_act}\n"
            )

        if sub == "status":
            sname = _opt("-s") or _opt("--session") or ""
            if sname in self.unreachable_status_slots or sname not in self.live_vms:
                return self._ok(f"[colab] Session '{sname}' not found.\n")
            vm = self.live_vms[sname]
            return self._ok(
                f"[{sname}] {vm['endpoint']} | Hardware: {vm['gpu_tier']} | Shape: Standard | Variant: GPU | Status: IDLE\n"
            )

        if sub == "new":
            sname = _opt("-s") or ""
            gpu = (_opt("--gpu") or "T4").upper()
            self.new_requests.append((sname, gpu))
            if sname in self.fail_slot_new:
                return self._err(1, stderr=self.fail_slot_new[sname])
            if gpu in self.fail_new_429_once_tiers:
                self.fail_new_429_once_tiers.discard(gpu)
                return self._err(1, stderr="[colab] HTTP 429 Too Many Requests: rate limit exceeded")
            if gpu in self.fail_new_429_tiers:
                return self._err(1, stderr="[colab] HTTP 429 Too Many Requests: rate limit exceeded")
            if gpu in self.fail_new_412_tiers:
                return self._err(1, stderr="[colab] Allocation refused (precondition failed): HTTP 412 too many assignments")
            if gpu in self.fail_new_tiers:
                return self._err(1, stderr=f"[colab] {gpu} capacity unavailable")
            actual_gpu = self.tier_override_seq.pop(0) if self.tier_override_seq else gpu
            self.add_vm(sname, actual_gpu)
            return self._ok("[colab] Session READY.\n")

        if sub == "stop":
            sname = _opt("-s") or ""
            self.stop_requests.append(sname)
            self.live_vms.pop(sname, None)
            return self._ok("[colab] Session terminated.\n")

        if sub == "upload":
            sname = _opt("-s") or ""
            pos = [a for i, a in enumerate(rest) if a not in ("-s", "--session") and (i == 0 or rest[i - 1] not in ("-s", "--session"))]
            local_p, remote_p = Path(pos[0]), pos[1]
            if sname not in self.live_vms:
                return self._err(1, stderr=f"[colab] Session '{sname}' not found.")
            raw = local_p.read_bytes()
            self.live_vms[sname]["files"][remote_p] = raw
            self.uploaded_files.append((sname, remote_p, len(raw)))
            return self._ok(f"[colab] Uploaded '{local_p}' to '{remote_p}'\n")

        if sub == "download":
            sname = _opt("-s") or ""
            pos = [a for i, a in enumerate(rest) if a not in ("-s", "--session") and (i == 0 or rest[i - 1] not in ("-s", "--session"))]
            remote_p, local_p = pos[0], Path(pos[1])
            if sname not in self.live_vms:
                return self._err(1, stderr=f"[colab] Session '{sname}' not found.")
            data = self.live_vms[sname]["files"].get(remote_p)
            if data is None:
                return self._err(1, stderr=f"Remote file not found: {remote_p}")
            local_p.parent.mkdir(parents=True, exist_ok=True)
            local_p.write_bytes(data)
            return self._ok(f"[colab] Downloaded '{remote_p}' to '{local_p}'\n")

        if sub == "exec":
            sname = _opt("-s") or ""
            code = kwargs.get("input") or ""
            if sname not in self.live_vms:
                return self._err(1, stderr=f"[colab] Session '{sname}' not found.")
            if sname in self.fail_exec_slots:
                return self._err(1, stderr="Connection error (503)")
            vm = self.live_vms[sname]

            if "__PROBE_JSON__=" in code:
                info = {
                    "gpu_name": f"NVIDIA {vm['gpu_tier']}",
                    "vram_gb": vm["vram_gb"],
                    "warm_af3": vm["warm_af3"],
                    "warm_md": vm["warm_md"],
                }
                return self._ok(f"__PROBE_JSON__={json.dumps(info)}\n")

            if "RCLONE_PRESENT" in code:
                has_b = int("/usr/local/bin/rclone" in vm["files"])
                has_c = int(pool.REMOTE_RCLONE_CONF in vm["files"])
                return self._ok(f"RCLONE_PRESENT bin={has_b} conf={has_c}\n")

            if "AF3_REASSEMBLE_SHA256_OK" in code:
                m_dir = re.search(r"chunks = (\[.*?\])", code)
                m_dest = re.search(r"dest = pathlib\.Path\('([^']+)'\)", code)
                if m_dir and m_dest:
                    import ast
                    import hashlib
                    chunk_list = ast.literal_eval(m_dir.group(1))
                    dest_p = m_dest.group(1)
                    joined = b"".join(vm["files"].pop(cp) for cp in chunk_list)
                    vm["files"][dest_p] = joined
                    sha = hashlib.sha256(joined).hexdigest()
                    return self._ok(f"AF3_SHA256={sha}\nAF3_REASSEMBLE_SHA256_OK\n")
                return self._ok("AF3_REASSEMBLE_SHA256_OK\n")

            if "__LAUNCHED_PID__=" in code:
                m_w = re.search(r"w = pathlib\.Path\('([^']+)'\)", code)
                rdir = m_w.group(1) if m_w else "/content/unknown"
                vm["detached"][rdir] = {"alive": True, "exit_code": None, "logs": [f"started {rdir}"]}
                if rdir == "/content/pool_warm_af3":
                    self.warm_launches.append((sname, "af3"))
                elif rdir == "/content/pool_warm_md":
                    self.warm_launches.append((sname, "md"))
                elif rdir.startswith(f"{pool.REMOTE_POOL_JOBS_DIR}/"):
                    self.job_launches.append((sname, Path(rdir).name))
                return self._ok("__LAUNCHED_PID__=4242\n")

            if "__EXIT_CODE__=" in code:
                m_w = re.search(r"w = pathlib\.Path\('([^']+)'\)", code)
                rdir = m_w.group(1) if m_w else ""
                st = vm["detached"].get(rdir, {"alive": False, "exit_code": None, "logs": []})
                out_lines: list[str] = []
                if st["exit_code"] is not None:
                    out_lines.append(f"__EXIT_CODE__={st['exit_code']}")
                out_lines.append(f"__ALIVE__={1 if st['alive'] else 0}")
                out_lines.append(f"__LOG_LINES__={len(st['logs'])}")
                out_lines.extend(st["logs"])
                return self._ok("\n".join(out_lines) + "\n")

            if "WIPED_POOL_VM_OK" in code:
                vm["warm_af3"] = False
                vm["warm_md"] = False
                vm["files"].clear()
                return self._ok("WIPED_POOL_VM_OK\n")

            if "CLEAN_JOB_OK" in code:
                return self._ok("CLEAN_JOB_OK\n")

            return self._ok("OK\n")

        raise AssertionError(f"Unexpected colab subcommand: {cmd}")


def _write_dummy_af3_json(folder: Path, name: str, prot_len: int) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    p = folder / f"{name}.json"
    payload = {
        "name": name,
        "dialect": "alphafold3",
        "version": 1,
        "modelSeeds": [1],
        "sequences": [
            {"protein": {"id": "A", "sequence": "A" * prot_len, "unpairedMsa": "", "pairedMsa": "", "templates": []}}
        ],
    }
    p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return p


def _make_manager(tmp_path: Path, cluster: FakeColabCluster, clock_box: list[float], **kw: Any) -> pool.ColabPoolManager:
    tmp_path.mkdir(parents=True, exist_ok=True)
    qdir = tmp_path / "queue"
    colab_bin = tmp_path / "fake_colab"
    colab_bin.write_text("#!/bin/sh\n", encoding="utf-8")
    cfg_p = tmp_path / "colab_sessions.json"
    defaults = dict(
        queue_dir=qdir,
        cu_ledger_json=tmp_path / "cu_ledger.json",
        colab_bin=colab_bin,
        colab_config=cfg_p,
        no_gdrive_cache=True,
        af3_bin_cache=tmp_path / "af3.bin",
        runner=cluster,
        clock_fn=lambda: clock_box[0],
        sleep_fn=lambda _s: None,
    )
    defaults.update(kw)
    if not Path(defaults["af3_bin_cache"]).exists():
        Path(defaults["af3_bin_cache"]).write_bytes(b"AF3_WEIGHTS_MOCK")
    return pool.ColabPoolManager(**defaults)


# ---------------------------------------------------------------------------
# Unit Tests
# ---------------------------------------------------------------------------
def test_strict_no_empty_allocation_guard(tmp_path: Path) -> None:
    """NEVER call `colab new` when `pending/` is empty across repeated ticks."""
    cluster = FakeColabCluster(tmp_path)
    clock = [1000.0]
    mgr = _make_manager(tmp_path, cluster, clock, max_slots=2)
    assert mgr.auto_stop_on_idle is False
    assert mgr.stop_vms_on_exit is False

    for dt in (0.0, 20.0, 200.0, 500.0):
        clock[0] = 1000.0 + dt
        st = mgr.step_once()
        assert st["queue_counts"]["pending"] == 0
        assert st["active_slots"] == []
        assert st["idle_needs_work"] is False
    assert cluster.new_requests == []
    assert cluster.stop_requests == []


def test_allocation_waterfall_and_md_strict_high_end(tmp_path: Path) -> None:
    """Sequential fallback (--no-parallel-alloc): Default allocates A100 only (no L4/T4); MAX SPEED falls back A100->L4 (no T4); MD locks to G4."""
    cluster = FakeColabCluster(tmp_path)
    clock = [2000.0]
    mgr = _make_manager(
        tmp_path,
        cluster,
        clock,
        max_slots=1,
        parallel_alloc=False,
        alloc_gpu_tiers="G4,A100,L4,T4",
        max_speed=True,
    )

    # 1) AF3 validate job in MAX SPEED with A100 unavailable -> lands on L4 (NEVER requests G4, T4, or H100!)
    in_dir = tmp_path / "val_small"
    _write_dummy_af3_json(in_dir, "small_complex", 300)
    spec_af3 = pool.build_job_spec(job_id="af3_small", job_type="af3_validate", input_dir=in_dir, output_dir=tmp_path / "out_af3")
    pool.enqueue_job(mgr.queue_dir, spec_af3)

    cluster.fail_new_412_tiers = {"G4", "A100"}
    mgr.step_once()
    assert cluster.new_requests == [("w15-slot1", "A100"), ("w15-slot1", "L4")]
    assert mgr.slots["w15-slot1"].gpu_tier == "L4"

    # 1b) Default mode (max_speed=False): AF3 with A100 unavailable does NOT fall back to L4, T4, or H100!
    cluster_def = FakeColabCluster(tmp_path / "def_seq")
    cluster_def.fail_new_412_tiers = {"G4", "A100"}
    mgr_def = _make_manager(
        tmp_path / "def_seq",
        cluster_def,
        [2500.0],
        max_slots=1,
        parallel_alloc=False,
    )
    pool.enqueue_job(mgr_def.queue_dir, pool.build_job_spec(job_id="af3_def", job_type="af3_validate", input_dir=in_dir, output_dir=tmp_path / "out_def"))
    mgr_def.step_once()
    assert cluster_def.new_requests == [("w15-slot1", "A100")]
    assert mgr_def.slots["w15-slot1"].state == "EMPTY"

    # 2) Separate manager for MD job: locks strictly to G4 ONLY (NEVER A100, L4, T4, or H100!)
    cluster_md = FakeColabCluster(tmp_path / "md")
    cluster_md.fail_new_412_tiers = {"G4"}
    mgr_md = _make_manager(tmp_path / "md", cluster_md, clock, max_slots=1, parallel_alloc=False)
    cif = tmp_path / "mock.cif"
    cif.write_text("data_mock\n#\n", encoding="utf-8")
    md_af3 = _write_dummy_af3_json(tmp_path / "md_af3", "md_100ns_1", 300)
    spec_md = pool.build_job_spec(job_id="md_100ns_1", job_type="md_100ns", input_struct=cif, af3_json=md_af3, output_dir=tmp_path / "out_md")
    assert spec_md["gpu_waterfall"] == ["G4"]
    pool.enqueue_job(mgr_md.queue_dir, spec_md)

    mgr_md.step_once()
    assert cluster_md.new_requests == [("w15-slot1", "G4")]
    assert "A100" not in {g for _s, g in cluster_md.new_requests}
    assert "L4" not in {g for _s, g in cluster_md.new_requests}
    assert "T4" not in {g for _s, g in cluster_md.new_requests}
    assert "H100" not in {g for _s, g in cluster_md.new_requests}
    assert mgr_md.slots["w15-slot1"].state == "EMPTY"
    assert mgr_md.slots["w15-slot1"].alloc_failures == 1
    assert mgr_md.slots["w15-slot1"].next_alloc_retry_ts == pytest.approx(clock[0] + mgr_md.alloc_base_backoff_s)

    # Bounded backoff prevents retry before timer, then retries once G4 clears
    clock[0] += 5.0
    mgr_md.step_once()
    assert len(cluster_md.new_requests) == 1
    clock[0] += 20.0
    cluster_md.fail_new_412_tiers.clear()
    mgr_md.step_once()
    assert cluster_md.new_requests[-1] == ("w15-slot1", "G4")
    assert mgr_md.slots["w15-slot1"].gpu_tier == "G4"


def test_vram_routing_and_priority_high_normal_backfill(tmp_path: Path) -> None:
    """Verify >1024-token AF3 blocked from T4, MD locked strictly to G4 only, and high > normal > backfill order."""
    in_small = tmp_path / "s_small"
    in_big = tmp_path / "s_big"
    _write_dummy_af3_json(in_small, "c_small", 400)
    _write_dummy_af3_json(in_big, "c_big", 1200)
    cif = tmp_path / "lead.cif"
    cif.write_text("data_mock\n#\n", encoding="utf-8")
    md_af3 = _write_dummy_af3_json(tmp_path / "md_af3_vram", "lead", 400)

    j_backfill = pool.build_job_spec(job_id="j_bf", job_type="af3_validate", priority="backfill", input_dir=in_small, output_dir=tmp_path / "o1")
    j_backfill["created_utc"] = "2026-11-30T00:00:01Z"
    j_normal = pool.build_job_spec(job_id="j_norm", job_type="af3_validate", priority="normal", input_dir=in_big, output_dir=tmp_path / "o2")
    j_normal["created_utc"] = "2026-11-30T00:00:05Z"
    j_high = pool.build_job_spec(job_id="j_hi", job_type="af3_validate", priority="high", input_dir=in_small, output_dir=tmp_path / "o3")
    j_high["created_utc"] = "2026-11-30T00:00:10Z"
    j_md = pool.build_job_spec(job_id="j_md", job_type="md", priority="normal", input_struct=cif, af3_json=md_af3, output_dir=tmp_path / "o4")

    # >1024-token AF3 excludes T4, G4 & H100
    assert j_normal["max_tokens"] == 1200
    assert j_normal["gpu_waterfall"] == ["A100", "L4"]
    assert pool.is_job_compatible_with_gpu(j_normal, "T4") is False
    assert pool.is_job_compatible_with_gpu(j_normal, "L4") is True
    assert pool.is_job_compatible_with_gpu(j_normal, "A100") is True
    assert pool.is_job_compatible_with_gpu(j_normal, "G4") is False

    # MD defaults to G4 ONLY (blocks L4, T4, H100), while explicit ["G4", "A100"] allows A100 fallback
    assert j_md["gpu_waterfall"] == ["G4"]
    assert pool.is_job_compatible_with_gpu(j_md, "T4") is False
    assert pool.is_job_compatible_with_gpu(j_md, "H100") is False
    assert pool.is_job_compatible_with_gpu(j_md, "L4") is False
    assert pool.is_job_compatible_with_gpu(j_md, "A100") is False
    assert pool.is_job_compatible_with_gpu(j_md, "G4") is True
    j_md_g4_a100 = pool.build_job_spec(job_id="j_md_g4_a100", job_type="md", priority="high", gpu_waterfall="G4,A100", input_struct=cif, af3_json=md_af3, output_dir=tmp_path / "o4b", skip_precheck=True)
    assert j_md_g4_a100["gpu_waterfall"] == ["G4", "A100"]
    assert pool.is_job_compatible_with_gpu(j_md_g4_a100, "A100") is True
    assert pool.is_job_compatible_with_gpu(j_md_g4_a100, "L4") is False
    with pytest.raises(ValueError, match="G4/A100 only"):
        pool.build_job_spec(job_id="bad_md", job_type="md", gpu_waterfall="T4", input_struct=cif, af3_json=md_af3, output_dir=tmp_path / "o5", skip_precheck=True)
    with pytest.raises(ValueError, match="G4/A100 only"):
        pool.build_job_spec(job_id="bad_md_l4", job_type="md", gpu_waterfall="L4", input_struct=cif, af3_json=md_af3, output_dir=tmp_path / "o6", skip_precheck=True)

    # Priority order strictly high -> normal -> backfill regardless of timestamps
    ordered = pool.sort_pending_jobs([j_backfill, j_normal, j_high])
    assert [x["job_id"] for x in ordered] == ["j_hi", "j_norm", "j_bf"]
    # On T4, j_norm (>1024 tok) is skipped cleanly in favor of j_bf
    assert pool.select_next_job_for_slot([j_backfill, j_normal], "T4")["job_id"] == "j_bf"


def test_one_time_warm_marker_skip_across_consecutive_jobs_no_stop(tmp_path: Path) -> None:
    """Same VM warms AF3 ONCE, runs >= 2 consecutive jobs back-to-back without `colab stop`, skips warmup on job 2."""
    cluster = FakeColabCluster(tmp_path)
    clock = [3000.0]
    mgr = _make_manager(
        tmp_path,
        cluster,
        clock,
        max_slots=1,
        parallel_alloc=False,
        alloc_gpu_tiers="G4,A100,L4,T4",
    )

    in1 = tmp_path / "shard1"
    in2 = tmp_path / "shard2"
    _write_dummy_af3_json(in1, "s1", 500)
    _write_dummy_af3_json(in2, "s2", 520)
    pool.enqueue_job(mgr.queue_dir, pool.build_job_spec(job_id="job1", job_type="af3_validate", priority="high", input_dir=in1, output_dir=tmp_path / "out1"))
    pool.enqueue_job(mgr.queue_dir, pool.build_job_spec(job_id="job2", job_type="af3_validate", priority="normal", input_dir=in2, output_dir=tmp_path / "out2"))

    # Tick 1: allocate w15-slot1 (H100) + start one-time AF3 warmup
    mgr.step_once()
    slot = mgr.slots["w15-slot1"]
    assert slot.state == "WARMING"
    assert cluster.warm_launches == [("w15-slot1", "af3")]
    assert cluster.job_launches == []

    # Tick 2: warmup finishes -> stamps warm_af3=True -> immediately launches job1!
    cluster.finish_detached("w15-slot1", "/content/pool_warm_af3", rc=0)
    clock[0] += 20.0
    mgr.step_once()
    assert slot.warm_af3 is True
    assert slot.state == "RUNNING"
    assert slot.current_job_id == "job1"
    assert cluster.job_launches == [("w15-slot1", "job1")]

    # Tick 3: job1 finishes -> downloads results -> finalizes done/job1.json -> IMMEDIATELY starts job2 on SAME VM with ZERO warmup!
    cluster.finish_detached("w15-slot1", f"{pool.REMOTE_POOL_JOBS_DIR}/job1", rc=0)
    clock[0] += 20.0
    mgr.step_once()
    assert (mgr.dirs["done"] / "job1.json").exists()
    assert (tmp_path / "out1" / "job1_summary.json").exists()
    assert slot.completed_count == 1
    assert slot.state == "RUNNING"
    assert slot.current_job_id == "job2"
    assert cluster.warm_launches == [("w15-slot1", "af3")]  # STILL 1 warmup!
    assert cluster.job_launches == [("w15-slot1", "job1"), ("w15-slot1", "job2")]
    assert cluster.stop_requests == []  # ZERO colab stop!

    # Tick 4: job2 finishes cleanly; VM stays warm IDLE
    cluster.finish_detached("w15-slot1", f"{pool.REMOTE_POOL_JOBS_DIR}/job2", rc=0)
    clock[0] += 20.0
    st = mgr.step_once()
    assert (mgr.dirs["done"] / "job2.json").exists()
    assert slot.completed_count == 2
    assert slot.state == "IDLE"
    assert slot.warm_af3 is True
    assert cluster.stop_requests == []
    assert st["queue_counts"]["done"] == 2


def test_dual_warm_af3_then_md_on_same_h100_vm(tmp_path: Path) -> None:
    """A G4 VM running MD warms MD once, and an A100 VM stays AF3-dedicated (NEVER claims MD)."""
    cluster = FakeColabCluster(tmp_path)
    cluster.add_vm("w15-slot1", "G4", warm_af3=False, warm_md=False)
    cluster.add_vm("w15-slot2", "A100", warm_af3=True, warm_md=False)
    clock = [4000.0]
    mgr = _make_manager(tmp_path, cluster, clock, max_slots=2)

    cif = tmp_path / "c.cif"
    cif.write_text("data_mock\n#\n", encoding="utf-8")
    in1 = tmp_path / "shard1"
    s1_json = _write_dummy_af3_json(in1, "s1", 400)

    pool.enqueue_job(mgr.queue_dir, pool.build_job_spec(job_id="md_job1", job_type="md", input_struct=cif, af3_json=s1_json, output_dir=tmp_path / "out_md1"))
    # Tick 1: G4 warms MD once; A100 stays IDLE (NEVER claims MD!)
    mgr.step_once()
    slot = mgr.slots["w15-slot1"]
    a100_slot = mgr.slots["w15-slot2"]
    assert slot.state == "WARMING"
    assert slot.warm_md is False
    assert a100_slot.state == "IDLE"
    assert a100_slot.current_job_id is None
    assert cluster.warm_launches == [("w15-slot1", "md")]

    # Tick 2: MD warmup finishes -> warm_md is True -> md_job1 launches on G4
    cluster.finish_detached("w15-slot1", "/content/pool_warm_md", rc=0)
    clock[0] += 20.0
    mgr.step_once()
    assert slot.warm_md is True
    assert slot.current_job_id == "md_job1"

    # Tick 3: md_job1 finishes -> enqueue AF3 job (runs on A100) + another MD job (runs on G4 with zero extra warmup!)
    cluster.finish_detached("w15-slot1", f"{pool.REMOTE_POOL_JOBS_DIR}/md_job1", rc=0)
    pool.enqueue_job(mgr.queue_dir, pool.build_job_spec(job_id="af3_followup", job_type="af3_validate", priority="high", input_dir=in1, output_dir=tmp_path / "out_af3f"))
    pool.enqueue_job(mgr.queue_dir, pool.build_job_spec(job_id="md_job2", job_type="md", priority="normal", input_struct=cif, af3_json=s1_json, output_dir=tmp_path / "out_md2"))
    clock[0] += 20.0
    mgr.step_once()
    assert a100_slot.current_job_id == "af3_followup"
    assert slot.current_job_id == "md_job2"
    assert cluster.warm_launches == [("w15-slot1", "md")]
    assert cluster.stop_requests == []


def test_keep_alive_default_no_auto_stop_and_idle_needs_work_flag(tmp_path: Path) -> None:
    """Default keep-alive keeps VMs alive >3 min / >30 min with ZERO `colab stop` and sets `idle_needs_work=True` after 120s."""
    cluster = FakeColabCluster(tmp_path)
    cluster.add_vm("w15-slot1", "A100", warm_af3=True)
    clock = [5000.0]
    mgr = _make_manager(tmp_path, cluster, clock, max_slots=1)

    # Tick 1: adopts idle A100 at t=5000 (idle=0s)
    st0 = mgr.step_once()
    assert st0["keep_alive"] is True
    assert st0["auto_stop_on_idle"] is False
    assert st0["idle_needs_work"] is False
    assert st0["active_slots"][0]["idle_seconds"] == 0.0

    # Tick 2: +90s (<=120s) -> still idle, idle_needs_work=False
    clock[0] = 5090.0
    st1 = mgr.step_once()
    assert st1["idle_needs_work"] is False
    assert st1["active_slots"][0]["idle_seconds"] == 90.0
    assert cluster.stop_requests == []

    # Tick 3: +150s (>120s) -> idle_needs_work=True, STILL ZERO colab stop
    clock[0] = 5150.0
    st2 = mgr.step_once()
    assert st2["idle_needs_work"] is True
    assert len(st2["needs_work_slots"]) == 1
    assert st2["needs_work_slots"][0]["slot_name"] == "w15-slot1"
    assert st2["active_slots"][0]["idle_needs_work"] is True
    assert cluster.stop_requests == []

    # Tick 4: +1800s (30 minutes > 3.0 min old grace window) -> STILL alive with ZERO colab stop!
    clock[0] = 6800.0
    st3 = mgr.step_once()
    assert len(st3["active_slots"]) == 1
    assert st3["idle_needs_work"] is True
    assert cluster.stop_requests == []

    # Now feed backfill work -> immediately picked up, idle_needs_work clears to False!
    in_bf = tmp_path / "bf_in"
    _write_dummy_af3_json(in_bf, "bf", 350)
    pool.enqueue_job(mgr.queue_dir, pool.build_job_spec(job_id="bf_1", job_type="af3_validate", priority="backfill", input_dir=in_bf, output_dir=tmp_path / "out_bf"))
    clock[0] = 6820.0
    st4 = mgr.step_once()
    assert st4["idle_needs_work"] is False
    assert st4["active_slots"][0]["state"] == "RUNNING"
    assert st4["active_slots"][0]["idle_seconds"] == 0.0
    assert st4["active_slots"][0]["current_job_id"] == "bf_1"

    # Separate check: explicit opt-in `--auto-stop-on-idle` DOES tear down past idle_grace_min=3.0
    cluster_opt = FakeColabCluster(tmp_path / "opt")
    cluster_opt.add_vm("w15-slot1", "L4", warm_af3=True)
    c_opt = [7000.0]
    mgr_opt = _make_manager(tmp_path / "opt", cluster_opt, c_opt, max_slots=1, auto_stop_on_idle=True, idle_grace_min=3.0)
    mgr_opt.step_once()
    c_opt[0] = 7170.0  # 170s < 180s -> retained
    mgr_opt.step_once()
    assert cluster_opt.stop_requests == []
    c_opt[0] = 7185.0  # 185s >= 180s -> stopped!
    mgr_opt.step_once()
    assert cluster_opt.stop_requests == ["w15-slot1"]
    assert mgr_opt.slots["w15-slot1"].state == "EMPTY"


def test_dead_vm_detection_requeue_and_replacement(tmp_path: Path) -> None:
    """Dead/24h-timed-out VM safely requeues running job to `pending/` and allocates replacement VM."""
    cluster = FakeColabCluster(tmp_path)
    cluster.add_vm("w15-slot1", "A100", warm_af3=True)
    clock = [8000.0]
    mgr = _make_manager(tmp_path, cluster, clock, max_slots=1, max_consec_health_errors=2, parallel_alloc=False)

    in_dir = tmp_path / "val_in"
    _write_dummy_af3_json(in_dir, "c1", 400)
    pool.enqueue_job(mgr.queue_dir, pool.build_job_spec(job_id="job_crash", job_type="af3_validate", input_dir=in_dir, output_dir=tmp_path / "out_c", max_retries=2))

    # Tick 1: starts job_crash on w15-slot1
    mgr.step_once()
    assert mgr.slots["w15-slot1"].current_job_id == "job_crash"
    assert (mgr.dirs["running"] / "job_crash.json").exists()

    # Simulate Colab dropping VM (disappears from `colab sessions`, e.g., 24h timeout)
    cluster.live_vms.pop("w15-slot1")
    clock[0] += 20.0
    mgr.step_once()

    # Job was safely requeued AND fresh replacement w15-slot1 was allocated in the same recovery cycle!
    assert "w15-slot1" in cluster.live_vms
    assert mgr.slots["w15-slot1"].state == "WARMING"
    assert (mgr.dirs["pending"] / "job_crash.json").exists()
    p_data = json.loads((mgr.dirs["pending"] / "job_crash.json").read_text(encoding="utf-8"))
    assert p_data["attempts"] == 0
    assert p_data["infra_attempts"] == 1

    # Complete warmup & job on replacement VM
    cluster.finish_detached("w15-slot1", "/content/pool_warm_af3", rc=0)
    clock[0] += 20.0
    mgr.step_once()
    assert mgr.slots["w15-slot1"].current_job_id == "job_crash"
    cluster.finish_detached("w15-slot1", f"{pool.REMOTE_POOL_JOBS_DIR}/job_crash", rc=0)
    clock[0] += 20.0
    mgr.step_once()
    assert (mgr.dirs["done"] / "job_crash.json").exists()

    # Verify max_retries exhaustion moves job to failed/
    pool.enqueue_job(mgr.queue_dir, pool.build_job_spec(job_id="job_fail", job_type="af3_validate", input_dir=in_dir, output_dir=tmp_path / "out_f", max_retries=1))
    pool.claim_job(mgr.queue_dir, "job_fail", slot_name="w15-slot1", gpu_tier="A100")
    outcome, dst = pool.requeue_job(mgr.queue_dir, "job_fail", reason="fatal_error")
    assert outcome == "failed"
    assert dst == mgr.dirs["failed"] / "job_fail.json"


def test_probe_extra_slots_and_412_backoff_without_disturbing_live_vms(tmp_path: Path) -> None:
    """`--probe-extra-slots` scales to slot3 when allowed, and cleanly backs off on 412 quota cap."""
    cluster = FakeColabCluster(tmp_path)
    cluster.add_vm("w15-slot1", "A100", warm_af3=True)
    cluster.add_vm("w15-slot2", "L4", warm_af3=True)
    clock = [9000.0]
    mgr = _make_manager(
        tmp_path, cluster, clock,
        max_slots=2, probe_extra_slots=True, probe_cap_slots=3, probe_backoff_s=300.0, parallel_alloc=False,
        max_speed=True,
    )

    in_dir = tmp_path / "val_in"
    _write_dummy_af3_json(in_dir, "c1", 400)
    for idx in (1, 2, 3):
        pool.enqueue_job(mgr.queue_dir, pool.build_job_spec(job_id=f"j{idx}", job_type="af3_validate", input_dir=in_dir, output_dir=tmp_path / f"o{idx}"))

    # Block w15-slot3 with 412 quota cap first
    cluster.fail_slot_new["w15-slot3"] = "[colab] HTTP 412 too many assignments"
    mgr.step_once()
    assert mgr.slots["w15-slot1"].state == "RUNNING"
    assert mgr.slots["w15-slot2"].state == "RUNNING"
    assert mgr.slots["w15-slot3"].state == "EMPTY"
    assert mgr.extra_probe_blocked_until_ts == pytest.approx(9300.0)
    assert cluster.stop_requests == []  # Live VMs untouched!

    # During backoff window, w15-slot3 is NOT retried
    clock[0] = 9100.0
    prev_reqs = len(cluster.new_requests)
    mgr.step_once()
    assert len(cluster.new_requests) == prev_reqs

    # After cooldown expires and Colab allows 3rd slot -> w15-slot3 scales up!
    cluster.fail_slot_new.pop("w15-slot3")
    clock[0] = 9301.0
    mgr.step_once()
    assert "w15-slot3" in cluster.live_vms
    assert mgr.slots["w15-slot3"].state == "WARMING"


def test_chunked_upload_and_cli_subcommands(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """Verify <= chunk_bytes splitting + SHA256 reassembly and CLI `enqueue`, `status`, `daemon --once`, `stop-slot`."""
    cluster = FakeColabCluster(tmp_path)
    cluster.add_vm("w15-slot1", "A100", warm_af3=True)
    cfg_p = tmp_path / "colab_cfg.json"
    fake_colab = tmp_path / "fake_colab"
    fake_colab.write_text("#!/bin/sh\n", encoding="utf-8")

    # 1) Chunked upload of > chunk_bytes payload
    big_file = tmp_path / "big_payload.bin"
    raw_bytes = b"COLAB_POOL_CHUNK_DATA_" * 5000  # ~110 KB
    big_file.write_bytes(raw_bytes)
    up_meta = pool.upload_file_chunked_safe(
        fake_colab, cfg_p, "w15-slot1", big_file, "/content/test_big.bin",
        chunk_bytes=32 * 1024, scratch_dir=tmp_path, runner=cluster, sleep_fn=lambda _s: None,
    )
    assert up_meta["chunked"] is True
    assert up_meta["n_chunks"] == 4
    assert cluster.live_vms["w15-slot1"]["files"]["/content/test_big.bin"] == raw_bytes

    # 2) CLI `enqueue`, `status --json`, `daemon --once`, `stop-slot -s`
    qdir = tmp_path / "cli_q"
    in_dir = tmp_path / "cli_val"
    _write_dummy_af3_json(in_dir, "cli_c", 450)
    monkeypatch.setattr(subprocess, "run", cluster)
    monkeypatch.setattr(pool.subprocess, "run", cluster)

    rc_enq = pool.main([
        "enqueue", "--queue-dir", str(qdir), "--job-id", "cli_j1",
        "--job-type", "af3_validate", "--priority", "high",
        "--input-dir", str(in_dir), "--output-dir", str(tmp_path / "cli_out"),
    ])
    assert rc_enq == 0
    enq_out = json.loads(capsys.readouterr().out)
    assert enq_out["job"]["priority"] == "high"
    assert (qdir / "pending" / "cli_j1.json").exists()

    rc_d = pool.main([
        "daemon", "--queue-dir", str(qdir), "--colab-bin", str(fake_colab),
        "--colab-config", str(cfg_p), "--no-gdrive-cache", "--once", "--max-slots", "1",
    ])
    assert rc_d == 0
    d_out = json.loads(capsys.readouterr().out)
    assert d_out["active_slots"][0]["slot_name"] == "w15-slot1"
    assert d_out["active_slots"][0]["current_job_id"] == "cli_j1"
    assert (qdir / "pool_status.json").exists()

    rc_st = pool.main(["status", "--queue-dir", str(qdir), "--json"])
    assert rc_st == 0
    st_out = json.loads(capsys.readouterr().out)
    assert st_out["queue_counts"]["running"] == 1
    assert st_out["keep_alive"] is True

    # Ensure zero `colab ssh` commands were ever issued across the entire test
    for c in cluster.calls:
        assert "ssh" not in c

    rc_stop = pool.main([
        "stop-slot", "-s", "w15-slot1", "--queue-dir", str(qdir),
        "--colab-bin", str(fake_colab), "--colab-config", str(cfg_p),
    ])
    assert rc_stop == 0
    stop_out = json.loads(capsys.readouterr().out)
    assert stop_out["stopped_slots"] == ["w15-slot1"]
    assert "w15-slot1" not in cluster.live_vms


def test_constrained_slot_matching_and_exit_keep_vs_stop_vms(tmp_path: Path) -> None:
    """T4 takes small AF3 leaving G4 free for MD; run_forever preserves VMs by default and stops only with stop_vms_on_exit=True."""
    cluster = FakeColabCluster(tmp_path)
    cluster.add_vm("w15-slot1", "T4", warm_af3=True)
    cluster.add_vm("w15-slot2", "G4", warm_af3=False, warm_md=True)
    clock = [10000.0]
    mgr = _make_manager(tmp_path, cluster, clock, max_slots=2)

    in_dir = tmp_path / "s_in"
    md_af3 = _write_dummy_af3_json(in_dir, "small", 400)
    cif = tmp_path / "md.cif"
    cif.write_text("data_mock\n#\n", encoding="utf-8")
    pool.enqueue_job(mgr.queue_dir, pool.build_job_spec(job_id="af3_j", job_type="af3_validate", priority="normal", input_dir=in_dir, output_dir=tmp_path / "oa"))
    pool.enqueue_job(mgr.queue_dir, pool.build_job_spec(job_id="md_j", job_type="md", priority="normal", input_struct=cif, af3_json=md_af3, output_dir=tmp_path / "om"))

    # Default run_forever(max_ticks=1) keeps live VMs alive on exit!
    mgr.run_forever(max_ticks=1)
    assert mgr.slots["w15-slot1"].current_job_id == "af3_j"
    assert mgr.slots["w15-slot2"].current_job_id == "md_j"
    assert cluster.stop_requests == []
    assert "w15-slot1" in cluster.live_vms and "w15-slot2" in cluster.live_vms

    # Remote command builders preserve /tmp/.rclone_ephemeral.conf
    af3_body = pool.build_remote_job_body({"job_id": "x1", "job_type": "af3_validate", "buckets": [256, 384]}, gdrive_cache_remote="gdrive:af3_colab_cache")
    assert pool.REMOTE_RCLONE_NOOP_CONF in af3_body
    md_body = pool.build_remote_job_body({"job_id": "m1", "job_type": "md"}, gdrive_cache_remote="gdrive:af3_colab_cache")
    assert "/tmp/.rclone_md_job_m1.conf" in md_body

    # Explicit stop_vms_on_exit=True stops VMs cleanly on exit
    mgr_stop = _make_manager(tmp_path / "exit_stop", cluster, clock, max_slots=2, stop_vms_on_exit=True)
    mgr_stop.run_forever(max_ticks=1)
    assert set(cluster.stop_requests) == {"w15-slot1", "w15-slot2"}
    assert cluster.live_vms == {}


def test_cu_burned_today_ledger_and_gpu_priority(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """Verify `cu_burned_today` ledger anchoring (`YYYY-MM-DD`), `usage_rate_cu_hr`, and aggressive `H100,A100` priority."""
    cluster = FakeColabCluster(tmp_path)
    cluster.balance_cu = 2534.18
    cluster.rate_cu_hr = 13.50
    clock = [1796000000.0]  # fixed deterministic timestamp
    monkeypatch.setattr(pool.time, "time", lambda: clock[0])
    ledger_p = tmp_path / "logs" / "colab_cu_ledger.json"
    mgr = _make_manager(tmp_path, cluster, clock, cu_ledger_json=ledger_p, max_slots=1)

    st0 = mgr.write_status_snapshot()
    assert st0["cu_burned_today"] == 0.0
    assert st0["usage_rate_cu_hr"] == pytest.approx(13.50)
    assert st0["colab_usage"]["starting_balance_cu"] == pytest.approx(2534.18)
    assert ledger_p.exists()

    # Simulate CU consumption across ticks on the same local day
    cluster.balance_cu = 2520.68
    clock[0] += 3600.0
    st1 = mgr.write_status_snapshot()
    assert st1["cu_burned_today"] == pytest.approx(13.50)
    assert st1["colab_usage"]["starting_balance_cu"] == pytest.approx(2534.18)

    # CLI `status` picks up live mocked `colab usage` and formats `cu_burned_today`
    monkeypatch.setattr(subprocess, "run", cluster)
    monkeypatch.setattr(pool.subprocess, "run", cluster)
    cluster.balance_cu = 2510.18
    rc = pool.main([
        "status", "--queue-dir", str(mgr.queue_dir),
        "--cu-ledger-json", str(ledger_p),
        "--colab-bin", str(tmp_path / "fake_colab"),
        "--colab-config", str(tmp_path / "colab_sessions.json"),
        "--json",
    ])
    assert rc == 0
    cli_st = json.loads(capsys.readouterr().out)
    assert cli_st["cu_burned_today"] == pytest.approx(24.00)
    assert cli_st["usage_rate_cu_hr"] == pytest.approx(13.50)
    assert "cu_burned_today=24.0 CU" in pool.format_status_human(cli_st)

    # Verify `A100,L4,T4` AF3 default & `--md-gpu-priority G4,A100` enforcement (H100/L4 stripped for MD)
    assert mgr.gpu_priority == ["A100", "L4", "T4"]
    assert mgr.md_gpu_priority == ["G4"]
    assert pool.parse_gpu_priority_list("H100,G4,A100,L4", high_end_only=True) == ["G4", "A100"]
    with pytest.raises(ValueError, match="T4 excluded"):
        pool.parse_gpu_priority_list("G4,A100,L4,T4", high_end_only=True)


def test_blocker1_wave15_complex_requires_existing_nonempty_af3_json(tmp_path: Path) -> None:
    """BLOCKER-1: md wave15_complex strictly requires existing non-empty af3_json in build_job_spec & prepare_job_bundle."""
    cif = tmp_path / "complex.cif"
    cif.write_text("data_mock\n#\n", encoding="utf-8")

    # 1) Missing af3_json -> ValueError
    with pytest.raises(ValueError, match="af3-json"):
        pool.build_job_spec(
            job_id="m_missing",
            job_type="md",
            input_struct=cif,
            af3_json=None,
            output_dir=tmp_path / "out1",
        )

    # 2) Nonexistent af3_json -> FileNotFoundError
    with pytest.raises(FileNotFoundError, match="af3_json"):
        pool.build_job_spec(
            job_id="m_nonexistent",
            job_type="md",
            input_struct=cif,
            af3_json=tmp_path / "nope.json",
            output_dir=tmp_path / "out2",
        )

    # 3) Empty (0-byte) af3_json -> FileNotFoundError
    empty_j = tmp_path / "empty.json"
    empty_j.write_text("", encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="af3_json"):
        pool.build_job_spec(
            job_id="m_empty",
            job_type="md",
            input_struct=cif,
            af3_json=empty_j,
            output_dir=tmp_path / "out3",
        )

    # 4) prepare_job_bundle also guards manually crafted/stale specs without valid af3_json
    crafted_spec = {
        "job_id": "m_crafted",
        "job_type": "md",
        "input_struct": str(cif),
        "af3_json": None,
        "output_dir": str(tmp_path / "out4"),
        "md_params": {"md_mode": "wave15_complex"},
    }
    with pytest.raises(FileNotFoundError, match="af3_json"):
        pool.prepare_job_bundle(crafted_spec, tmp_path / "stage")


def test_blocker2_wave12_filter_stages_and_cli_flags(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """BLOCKER-2: wave12_filter defaults to ['apo_glycan'], supports --stages & --apo-target-glycan-only, never passes 'wave15_complex'."""
    assert pool.resolve_wave12_md_stages(None) == ["apo_glycan"]
    assert pool.resolve_wave12_md_stages("apo,holo,bare") == ["apo", "holo", "bare"]
    assert pool.resolve_wave12_md_stages("apo,holo", apo_target_glycan_only=True) == ["apo_glycan"]
    with pytest.raises(ValueError, match="wave15_complex"):
        pool.resolve_wave12_md_stages("wave15_complex")

    cif = tmp_path / "target_apo.cif"
    cif.write_text("data_mock\n#\n", encoding="utf-8")
    spec = pool.build_job_spec(
        job_id="w12_default",
        job_type="md",
        input_struct=cif,
        af3_json=None,
        output_dir=tmp_path / "out_w12",
        md_params={"md_mode": "wave12_filter"},
    )
    assert spec["md_params"]["stages"] == ["apo_glycan"]
    assert spec["md_params"]["stage_prefix"] == "apo_glycan"

    bundle = pool.prepare_job_bundle(spec, tmp_path / "stage_w12")
    with tarfile.open(bundle, "r:gz") as tf:
        cfg_data = json.loads(tf.extractfile("inputs/md_job_config.json").read().decode("utf-8"))
    assert cfg_data["md_mode"] == "wave12_filter"
    assert cfg_data["stages"] == ["apo_glycan"]
    assert "wave15_complex" not in cfg_data["stages"]

    # CLI `enqueue` with --stages and --apo-target-glycan-only
    qdir = tmp_path / "q_cli"
    monkeypatch.setattr(pool, "DEFAULT_QUEUE_DIR", qdir)
    rc1 = pool.main([
        "enqueue",
        "--queue-dir", str(qdir),
        "--job-id", "w12_multi",
        "--job-type", "md",
        "--md-mode", "wave12_filter",
        "--stages", "apo,holo,bare",
        "--input-struct", str(cif),
        "--output-dir", str(tmp_path / "out_multi"),
    ])
    assert rc1 == 0
    saved1 = json.loads((qdir / "pending" / "w12_multi.json").read_text(encoding="utf-8"))
    assert saved1["md_params"]["stages"] == ["apo", "holo", "bare"]
    assert saved1["md_params"]["stage_prefix"] == "apo"

    rc2 = pool.main([
        "enqueue",
        "--queue-dir", str(qdir),
        "--job-id", "w12_apo_only",
        "--job-type", "md",
        "--md-mode", "wave12_filter",
        "--stages", "apo,holo",
        "--apo-target-glycan-only",
        "--input-struct", str(cif),
        "--output-dir", str(tmp_path / "out_apo_only"),
    ])
    assert rc2 == 0
    saved2 = json.loads((qdir / "pending" / "w12_apo_only.json").read_text(encoding="utf-8"))
    assert saved2["md_params"]["stages"] == ["apo_glycan"]
    assert saved2["md_params"]["apo_target_glycan_only"] is True


def test_blocker3_chunked_results_download_and_sha256_verify(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """BLOCKER-3: remote packager chunks >chunk_bytes tarballs, download_file_chunked_safe reassembles + verifies SHA256."""
    # 1) Create a real >300 byte results.tar.gz locally and execute _build_remote_results_packager_cmd on it
    remote_sim = tmp_path / "remote_sim"
    remote_sim.mkdir(parents=True, exist_ok=True)
    res_tar = remote_sim / "results.tar.gz"
    manifest_p = remote_sim / "results_manifest.json"
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        payload = json.dumps({"summary": "chunked_ok"}).encode("utf-8")
        ti = tarfile.TarInfo(name="chunked_summary.json")
        ti.size = len(payload)
        tf.addfile(ti, io.BytesIO(payload))
        blob = b"".join(hashlib.sha256(f"chunk_blk_{i}".encode("utf-8")).digest() for i in range(40))
        ti_b = tarfile.TarInfo(name="traj_mock.bin")
        ti_b.size = len(blob)
        tf.addfile(ti_b, io.BytesIO(blob))
    tar_bytes = buf.getvalue()
    assert len(tar_bytes) > 250
    res_tar.write_bytes(tar_bytes)

    pkg_cmd = pool._build_remote_results_packager_cmd(
        job_id="chunk_j1",
        res_remote=str(res_tar),
        manifest_remote=str(manifest_p),
        chunk_bytes=96,
    )
    m_b64 = re.search(r"b64decode\('([A-Za-z0-9+/=]+)'\)", pkg_cmd)
    assert m_b64 is not None
    exec(base64.b64decode(m_b64.group(1)).decode("utf-8"), {})

    assert manifest_p.exists()
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    assert manifest["chunked"] is True
    assert manifest["size_bytes"] == len(tar_bytes)
    assert manifest["sha256"] == hashlib.sha256(tar_bytes).hexdigest()
    assert len(manifest["chunks"]) >= 3
    for cinfo in manifest["chunks"]:
        assert cinfo["bytes"] <= 96

    # Verify build_remote_job_body embeds packager with custom download_chunk_bytes
    body = pool.build_remote_job_body(
        {"job_id": "chunk_j1", "job_type": "af3_validate", "buckets": [256]},
        gdrive_cache_remote=None,
        download_chunk_bytes=96,
    )
    assert "RESULTS_MANIFEST_OK" in body or "base64.b64decode(" in body

    # 2) Mock chunked download via FakeColabCluster WITHOUT unchunked results.tar.gz on remote
    cluster = FakeColabCluster(tmp_path)
    cluster.add_vm("w15-slot1", "A100", warm_af3=True)
    rdir = f"{pool.REMOTE_POOL_JOBS_DIR}/chunk_j1"
    vm_files = cluster.live_vms["w15-slot1"]["files"]
    remote_manifest = dict(manifest)
    remote_manifest["remote_tar"] = f"{rdir}/results.tar.gz"
    remote_manifest["chunks"] = [
        {**cinfo, "remote_path": f"{rdir}/{cinfo['name']}"} for cinfo in manifest["chunks"]
    ]
    remote_manifest_bytes = (json.dumps(remote_manifest, indent=2) + "\n").encode("utf-8")
    vm_files[f"{rdir}/results_manifest.json"] = remote_manifest_bytes
    for cinfo in manifest["chunks"]:
        part_bytes = Path(cinfo["remote_path"]).read_bytes()
        vm_files[f"{rdir}/{cinfo['name']}"] = part_bytes

    dl_dest = tmp_path / "dl" / "chunk_j1_results.tar.gz"
    dl_meta = pool.download_file_chunked_safe(
        tmp_path / "fake_colab",
        tmp_path / "cfg.json",
        "w15-slot1",
        rdir,
        dl_dest,
        runner=cluster,
        sleep_fn=lambda _s: None,
    )
    assert dl_meta["chunked"] is True
    assert dl_meta["manifest_used"] is True
    assert dl_meta["n_chunks"] == len(manifest["chunks"])
    assert dl_dest.read_bytes() == tar_bytes

    # 3) Corrupt chunk 0 on remote -> SHA256 check raises BEFORE overwriting destination
    bad_dest = tmp_path / "dl" / "corrupt.tar.gz"
    c0_name = manifest["chunks"][0]["name"]
    orig_c0 = vm_files[f"{rdir}/{c0_name}"]
    vm_files[f"{rdir}/{c0_name}"] = b"!" * len(orig_c0)
    with pytest.raises(RuntimeError, match="SHA256 mismatch"):
        pool.download_file_chunked_safe(
            tmp_path / "fake_colab",
            tmp_path / "cfg.json",
            "w15-slot1",
            rdir,
            bad_dest,
            runner=cluster,
            sleep_fn=lambda _s: None,
        )
    assert not bad_dest.exists()
    vm_files[f"{rdir}/{c0_name}"] = orig_c0

    # 4) Full _finalize_completed_job integration with multi-chunk manifest via step_once()
    clock = [5000.0]
    mgr = _make_manager(tmp_path / "mgr", cluster, clock, max_slots=1)
    in_dir = tmp_path / "in_chunk"
    _write_dummy_af3_json(in_dir, "c1", 256)
    out_dir = tmp_path / "out_chunk"
    pool.enqueue_job(mgr.queue_dir, pool.build_job_spec(job_id="chunk_j1", job_type="af3_validate", input_dir=in_dir, output_dir=out_dir))
    mgr.step_once()  # dispatches chunk_j1
    assert mgr.slots["w15-slot1"].current_job_id == "chunk_j1"
    cluster.live_vms["w15-slot1"]["detached"][rdir] = {"alive": False, "exit_code": 0, "logs": ["done"]}
    # Ensure remote holds ONLY manifest + .part_NNN chunks (no unchunked results.tar.gz)
    vm_files[f"{rdir}/results_manifest.json"] = remote_manifest_bytes
    for cinfo in manifest["chunks"]:
        vm_files[f"{rdir}/{cinfo['name']}"] = Path(cinfo["remote_path"]).read_bytes()
    clock[0] += 20.0
    mgr.step_once()
    assert (mgr.queue_dir / "done" / "chunk_j1.json").exists()
    assert json.loads((out_dir / "chunked_summary.json").read_text(encoding="utf-8"))["summary"] == "chunked_ok"
    done_meta = json.loads((mgr.queue_dir / "done" / "chunk_j1.json").read_text(encoding="utf-8"))
    assert done_meta["result"]["download"]["chunked"] is True
    assert done_meta["result"]["download"]["n_chunks"] == len(manifest["chunks"])


def test_blocker4_daemon_and_warmup_resilience(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """BLOCKER-4: transient _start_warmup errors and transient step_once exceptions do not crash the daemon."""
    cluster = FakeColabCluster(tmp_path)
    cluster.add_vm("w15-slot1", "L4", warm_af3=False)
    clock = [6000.0]
    mgr = _make_manager(tmp_path, cluster, clock, max_slots=1)
    in_dir = tmp_path / "in_res"
    _write_dummy_af3_json(in_dir, "r1", 300)
    pool.enqueue_job(mgr.queue_dir, pool.build_job_spec(job_id="res_j1", job_type="af3_validate", input_dir=in_dir, output_dir=tmp_path / "out_res"))

    # 1) _start_warmup throws once -> step_once recovers cleanly without crashing, job stays pending, VM stays IDLE
    orig_start_warm = mgr._start_warmup
    warm_calls = [0]

    def _flaky_warm(slot: pool.SlotState, kind: str, now_ts: float) -> None:
        warm_calls[0] += 1
        if warm_calls[0] == 1:
            raise RuntimeError("transient warmup failure")
        orig_start_warm(slot, kind, now_ts)

    monkeypatch.setattr(mgr, "_start_warmup", _flaky_warm)
    mgr.step_once()
    assert mgr.slots["w15-slot1"].state == "IDLE"
    assert (mgr.queue_dir / "pending" / "res_j1.json").exists()

    # Next tick succeeds cleanly
    clock[0] += 10.0
    mgr.step_once()
    assert mgr.slots["w15-slot1"].state == "WARMING"

    # 2) step_once raises transiently inside run_forever -> caught & logged; tick 2 succeeds
    orig_step = mgr.step_once
    step_calls = [0]

    def _flaky_step() -> dict[str, Any]:
        step_calls[0] += 1
        if step_calls[0] == 1:
            raise RuntimeError("transient tick boom")
        return orig_step()

    monkeypatch.setattr(mgr, "step_once", _flaky_step)
    clock[0] += 10.0
    last_st = mgr.run_forever(max_ticks=2)
    assert step_calls[0] == 2
    assert isinstance(last_st, dict) and "active_slots" in last_st


def test_advisories_1_to_5_hardening(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify Advisories 1-5: stale job dir wipe, ledger interop, UNKNOWN probe fallback, dangling symlink, None sentinels."""
    # Advisory 1 & 4: stale job dir wipe + dangling symlink cleanup before symlink_to
    warm_body = pool.build_remote_af3_warmup_body(gdrive_cache_remote="gdrive:af3_colab_cache")
    m_warm_b64 = re.search(r"b64decode\('([A-Za-z0-9+/=]+)'\)", warm_body)
    assert m_warm_b64 is not None
    warm_decoded = base64.b64decode(m_warm_b64.group(1)).decode("utf-8")
    assert "is_symlink()" in warm_decoded
    job_body = pool.build_remote_job_body(
        {"job_id": "adv1", "job_type": "af3_validate", "buckets": [256]},
        gdrive_cache_remote="gdrive:af3_colab_cache",
    )
    assert "rm -rf /content/pool_jobs/adv1" in job_body
    assert "is_symlink()" in job_body

    # Advisory 2: CU ledger reads legacy `starting_balance_cu` & writes `start_balance_cu` + `last_balance_cu`
    ledger_p = tmp_path / "cu_interop.json"
    ledger_p.write_text(
        json.dumps({"2026-11-30": {"starting_balance_cu": 2500.0, "latest_balance_cu": 2495.0}}) + "\n",
        encoding="utf-8",
    )
    res_cu = pool.update_cu_ledger(ledger_p, 2488.25, local_date="2026-11-30")
    assert res_cu["start_balance_cu"] == pytest.approx(2500.0)
    assert res_cu["starting_balance_cu"] == pytest.approx(2500.0)
    assert res_cu["last_balance_cu"] == pytest.approx(2488.25)
    assert res_cu["latest_balance_cu"] == pytest.approx(2488.25)
    assert res_cu["cu_burned_today"] == pytest.approx(11.75)

    # Advisory 3: _reconcile_sessions falls back to info["gpu_tier"] when probe gpu_name is UNKNOWN
    cluster = FakeColabCluster(tmp_path)
    cluster.add_vm("w15-slot1", "A100", warm_af3=True)
    clock = [7000.0]
    mgr = _make_manager(tmp_path, cluster, clock, max_slots=1)
    monkeypatch.setattr(
        mgr,
        "_probe_remote_slot",
        lambda _slot: {"gpu_name": "Unknown Accelerator", "vram_gb": 0.0, "warm_af3": True, "warm_md": False},
    )
    mgr.step_once()
    assert mgr.slots["w15-slot1"].gpu_tier == "A100"
    assert mgr.slots["w15-slot1"].vram_gb == pytest.approx(40.0)

    # Advisory 5: None sentinels resolve dynamically against monkeypatched module defaults
    ap_defaults = vars(pool.build_arg_parser().parse_args(["status"]))
    assert ap_defaults["cu_ledger_json"] is None
    assert ap_defaults["colab_bin"] is None
    assert ap_defaults["colab_config"] is None
    dyn_ledger = tmp_path / "dyn_ledger.json"
    dyn_af3 = tmp_path / "dyn_af3.bin"
    dyn_af3.write_bytes(b"MOCK")
    monkeypatch.setattr(pool, "DEFAULT_CU_LEDGER_JSON", dyn_ledger)
    monkeypatch.setattr(pool.af3h, "DEFAULT_AF3_LOCAL_CACHE", dyn_af3)
    mgr_dyn = pool.ColabPoolManager(queue_dir=tmp_path / "q_dyn", no_gdrive_cache=True, runner=cluster)
    assert mgr_dyn.cu_ledger_json == dyn_ledger
    assert mgr_dyn.colab_bin == pool.DEFAULT_COLAB_BIN
    assert mgr_dyn.colab_config == pool.DEFAULT_COLAB_CONFIG
    assert mgr_dyn.af3_bin_cache == dyn_af3


def test_parallel_multitier_race_priority_and_surplus_cleanup(tmp_path: Path) -> None:
    """Parallel allocator races eligible tiers concurrently, adopts highest priority, and cleans ONLY surplus burst probes."""
    # Verify daemon CLI and class default is parallel_alloc=True
    d_args = vars(pool.build_arg_parser().parse_args(["daemon"]))
    assert d_args["parallel_alloc"] is True
    assert vars(pool.build_arg_parser().parse_args(["daemon", "--no-parallel-alloc"]))["parallel_alloc"] is False

    # 1) Single open slot for AF3 in MAX SPEED races A100 & L4 (NEVER G4, T4, or H100!) with 0.5s stagger;
    #    A100 & L4 win -> picks A100 and stops ONLY L4 surplus probe!
    cluster = FakeColabCluster(tmp_path / "c1")
    cluster.add_vm("w15-slot1-l4", "L4", warm_af3=True)  # pre-existing working VM on slot1 MUST stay untouched!
    sleep_delays: list[float] = []
    clock = [11000.0]
    mgr = _make_manager(
        tmp_path / "m1",
        cluster,
        clock,
        max_slots=2,
        gpu_priority="H100,A100,G4,L4,T4",
        alloc_gpu_tiers="H100,A100,G4,L4,T4",
        max_speed=True,
        sleep_fn=lambda s: sleep_delays.append(round(float(s), 3)),
    )
    assert mgr.parallel_alloc is True

    in_small = tmp_path / "in_small"
    _write_dummy_af3_json(in_small, "c_small", 400)
    pool.enqueue_job(mgr.queue_dir, pool.build_job_spec(job_id="j_preexisting", job_type="af3_validate", priority="high", input_dir=in_small, output_dir=tmp_path / "o1"))
    pool.enqueue_job(mgr.queue_dir, pool.build_job_spec(job_id="j_race", job_type="af3_validate", priority="normal", input_dir=in_small, output_dir=tmp_path / "o2"))

    mgr.step_once()

    # Pre-existing slot1 stayed alive & took j_preexisting without interruption
    assert mgr.slots["w15-slot1"].effective_session_name == "w15-slot1-l4"
    assert mgr.slots["w15-slot1"].current_job_id == "j_preexisting"
    assert "w15-slot1-l4" in cluster.live_vms
    assert "w15-slot1-l4" not in cluster.stop_requests

    # Slot2 raced ONLY A100 & L4 (ZERO G4, ZERO T4, ZERO H100!) with 0.5s stagger and picked highest winner A100
    assert sleep_delays == pytest.approx([0.5])
    requested_names = {nm for nm, _g in cluster.new_requests}
    assert requested_names == {"w15-slot2-a100", "w15-slot2-l4"}
    assert "H100" not in {g for _nm, g in cluster.new_requests}
    assert "G4" not in {g for _nm, g in cluster.new_requests}
    assert "T4" not in {g for _nm, g in cluster.new_requests}
    assert mgr.slots["w15-slot2"].gpu_tier == "A100"
    assert mgr.slots["w15-slot2"].effective_session_name == "w15-slot2-a100"
    assert "w15-slot2-a100" in cluster.live_vms
    # ONLY excess simultaneous probe from slot2's burst was stopped
    assert set(cluster.stop_requests) == {"w15-slot2-l4"}

    # 2) Two open slots with MD + AF3: G4 capped at 1 (MD-only), second slot gets AF3 L4/A100 (NEVER 2nd G4!)
    cluster2 = FakeColabCluster(tmp_path / "c2")
    mgr2 = _make_manager(
        tmp_path / "m2",
        cluster2,
        [12000.0],
        max_slots=2,
        gpu_priority="L4,A100",
        alloc_gpu_tiers="G4,L4,A100",
        max_speed=True,
    )
    cif2 = tmp_path / "md2.cif"
    cif2.write_text("data_mock\n#\n", encoding="utf-8")
    md_af3_2 = _write_dummy_af3_json(tmp_path / "md_in_2", "c_md2", 350)
    pool.enqueue_job(mgr2.queue_dir, pool.build_job_spec(job_id="j_a", job_type="md", input_struct=cif2, af3_json=md_af3_2, output_dir=tmp_path / "oa"))
    pool.enqueue_job(mgr2.queue_dir, pool.build_job_spec(job_id="j_b", job_type="af3_validate", input_dir=tmp_path / "md_in_2", output_dir=tmp_path / "ob"))
    mgr2.step_once()
    assert mgr2.slots["w15-slot1"].gpu_tier == "G4"
    assert mgr2.slots["w15-slot2"].gpu_tier in ("L4", "A100")
    assert mgr2.slots["w15-slot2"].gpu_tier != "G4"

    # 3) Parallel burst locks MD strictly to G4 ONLY (NEVER A100/L4/T4/H100!) and >1024-token AF3 no-T4/no-G4!
    cluster_md = FakeColabCluster(tmp_path / "c_md")
    mgr_md = _make_manager(tmp_path / "m_md", cluster_md, [13000.0], max_slots=1, gpu_priority="G4,A100,L4,T4")
    cif = tmp_path / "md.cif"
    cif.write_text("data_mock\n#\n", encoding="utf-8")
    md_af3 = _write_dummy_af3_json(tmp_path / "md_in", "c_md", 350)
    pool.enqueue_job(mgr_md.queue_dir, pool.build_job_spec(job_id="md_strict", job_type="md", input_struct=cif, af3_json=md_af3, output_dir=tmp_path / "omd"))
    mgr_md.step_once()
    assert {g for _s, g in cluster_md.new_requests} == {"G4"}
    assert "A100" not in {g for _s, g in cluster_md.new_requests}
    assert "L4" not in {g for _s, g in cluster_md.new_requests}
    assert "T4" not in {g for _s, g in cluster_md.new_requests}
    assert "H100" not in {g for _s, g in cluster_md.new_requests}
    assert mgr_md.slots["w15-slot1"].gpu_tier == "G4"
    assert cluster_md.stop_requests == []

    cluster_big = FakeColabCluster(tmp_path / "c_big")
    mgr_big = _make_manager(
        tmp_path / "m_big",
        cluster_big,
        [14000.0],
        max_slots=1,
        gpu_priority="G4,A100,L4,T4",
        alloc_gpu_tiers="G4,A100,L4,T4",
        max_speed=True,
    )
    in_big = tmp_path / "in_big"
    _write_dummy_af3_json(in_big, "c_big", 1400)
    pool.enqueue_job(mgr_big.queue_dir, pool.build_job_spec(job_id="af3_big", job_type="af3_validate", input_dir=in_big, output_dir=tmp_path / "obig"))
    mgr_big.step_once()
    assert {g for _s, g in cluster_big.new_requests} == {"A100", "L4"}
    assert "G4" not in {g for _s, g in cluster_big.new_requests}
    assert "T4" not in {g for _s, g in cluster_big.new_requests}
    assert "H100" not in {g for _s, g in cluster_big.new_requests}


def test_parallel_alloc_429_throttle_fallback(tmp_path: Path) -> None:
    """HTTP 429 during parallel burst automatically falls back to bounded max_workers=2 and 2s stagger."""
    cluster = FakeColabCluster(tmp_path)
    cluster.fail_new_412_tiers = {"G4"}
    cluster.fail_new_429_once_tiers = {"A100", "L4"}
    sleep_delays: list[float] = []
    clock = [15000.0]
    mgr = _make_manager(
        tmp_path,
        cluster,
        clock,
        max_slots=1,
        alloc_gpu_tiers="G4,A100,L4,T4",
        max_speed=True,
        sleep_fn=lambda s: sleep_delays.append(round(float(s), 3)),
    )
    in_dir = tmp_path / "in_429"
    _write_dummy_af3_json(in_dir, "c1", 300)
    pool.enqueue_job(mgr.queue_dir, pool.build_job_spec(job_id="j_429", job_type="af3_validate", input_dir=in_dir, output_dir=tmp_path / "o_429"))

    mgr.step_once()

    assert mgr.last_alloc_meta["saw_429"] is True
    assert mgr.last_alloc_meta["retried_429"] is True
    assert mgr.last_alloc_meta["effective_max_workers"] == 2
    assert mgr.last_alloc_meta["effective_stagger_s"] == pytest.approx(2.0)
    assert mgr.alloc_throttled_until_ts == pytest.approx(15000.0 + mgr.throttle_cooldown_s)
    # Wave 1 delays: 0.5; Wave 2 fallback delays (2s stagger): 2.0
    assert 2.0 in sleep_delays
    assert mgr.slots["w15-slot1"].gpu_tier == "A100"
    assert mgr.slots["w15-slot1"].state == "WARMING"
    assert set(cluster.stop_requests) == {"w15-slot1-l4-2"}
    assert "T4" not in {g for _s, g in cluster.new_requests}


def test_pool_events_jsonl_and_seamless_restart_adoption(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify pool_events.jsonl schema & daemon restart seamlessly adopts live VMs without re-allocating or killing."""
    cluster = FakeColabCluster(tmp_path)
    clock = [16000.0]
    status_p = tmp_path / "telemetry" / "pool_status.json"
    mgr = _make_manager(tmp_path, cluster, clock, status_json=status_p, max_slots=1, idle_alert_s=120.0)
    events_p = status_p.parent / "pool_events.jsonl"
    assert mgr.events_jsonl == events_p

    in_dir = tmp_path / "in_ev"
    _write_dummy_af3_json(in_dir, "ev1", 300)
    out_dir = tmp_path / "out_ev"
    pool.enqueue_job(mgr.queue_dir, pool.build_job_spec(job_id="ev_j1", job_type="af3_validate", input_dir=in_dir, output_dir=out_dir))

    # 1) Parallel allocate -> vm_allocated emitted with slot_id, session, gpu_tier
    cluster.fail_new_412_tiers = {"G4", "L4", "T4"}
    mgr.step_once()
    win_sess = mgr.slots["w15-slot1"].effective_session_name
    assert win_sess == "w15-slot1-a100"

    # 2) Finish warmup -> job_started emitted
    cluster.finish_detached(win_sess, "/content/pool_warm_af3", rc=0)
    clock[0] += 20.0
    mgr.step_once()
    assert mgr.slots["w15-slot1"].current_job_id == "ev_j1"

    # 3) Finish job -> job_completed emitted
    cluster.finish_detached(win_sess, f"{pool.REMOTE_POOL_JOBS_DIR}/ev_j1", rc=0)
    clock[0] += 20.0
    mgr.step_once()
    assert mgr.slots["w15-slot1"].state == "IDLE"

    # 4) Advance > 120s idle -> idle_needs_work emitted ONCE (not duplicated on second idle tick)
    clock[0] += 130.0
    mgr.step_once()
    clock[0] += 30.0
    mgr.step_once()

    # 5) Simulate clean daemon restart with stop_vms_on_exit=False -> seamlessly adopts w15-slot1-a100
    #    with ZERO colab stop and ZERO colab new! Also test brand-new queue_dir with pre-existing w15-slot* VMs.
    reqs_before = len(cluster.new_requests)
    stops_before = list(cluster.stop_requests)
    mgr_restarted = _make_manager(tmp_path, cluster, clock, status_json=status_p, max_slots=1, stop_vms_on_exit=False)
    mgr_restarted.step_once()
    assert len(cluster.new_requests) == reqs_before
    assert cluster.stop_requests == stops_before
    assert mgr_restarted.slots["w15-slot1"].effective_session_name == "w15-slot1-a100"
    assert mgr_restarted.slots["w15-slot1"].warm_af3 is True
    assert mgr_restarted.slots["w15-slot1"].state == "IDLE"

    # Fresh manager (zero pool_state.json) sees live w15-slot1-a100 + w15-slot2 -> adopts BOTH seamlessly!
    cluster.add_vm("w15-slot2", "L4", warm_af3=False)
    fresh_ev = tmp_path / "fresh" / "custom_events.jsonl"
    mgr_fresh = _make_manager(tmp_path / "fresh", cluster, clock, events_jsonl=fresh_ev, max_slots=2)
    reqs_before_fresh = len(cluster.new_requests)
    mgr_fresh.step_once()
    assert len(cluster.new_requests) == reqs_before_fresh
    assert cluster.stop_requests == stops_before
    assert mgr_fresh.slots["w15-slot1"].effective_session_name == "w15-slot1-a100"
    assert mgr_fresh.slots["w15-slot1"].warm_af3 is True
    assert mgr_fresh.slots["w15-slot2"].effective_session_name == "w15-slot2"
    assert mgr_fresh.slots["w15-slot2"].gpu_tier == "L4"

    # 6) Drop live VM -> slot_lost emitted!
    cluster.live_vms.pop("w15-slot1-a100")
    clock[0] += 20.0
    mgr_restarted.step_once()

    ev_lines = [json.loads(ln) for ln in events_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    ev_types = [r["event"] for r in ev_lines]
    assert "vm_allocated" in ev_types
    assert "job_started" in ev_types
    assert "job_completed" in ev_types
    assert ev_types.count("idle_needs_work") == 1
    assert "slot_lost" in ev_types

    alloc_ev = next(r for r in ev_lines if r["event"] == "vm_allocated")
    assert alloc_ev["slot_id"] == "w15-slot1"
    assert alloc_ev["session"] == "w15-slot1-a100"
    assert alloc_ev["gpu_tier"] == "A100"
    lost_ev = next(r for r in ev_lines if r["event"] == "slot_lost")
    assert lost_ev["slot_id"] == "w15-slot1"
    assert lost_ev["session"] == "w15-slot1-a100"


def test_expand_first_defaults_max_vms_8_and_zero_empty_allocation_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify max_vms=8, daily_cu_target=400 (16.67 CU/hr), Expand-First 3rd VM allocation, and 0 alloc when pending==0."""
    assert pool.DEFAULT_MAX_VMS == 8
    assert pool.DEFAULT_DAILY_CU_TARGET == pytest.approx(400.0)
    assert pool.DEFAULT_ALLOC_GPU_TIERS == ("G4", "A100")
    assert pool.MAX_SPEED_ALLOC_GPU_TIERS == ("G4", "A100", "L4")
    assert pool.GPU_VRAM_GB_BY_TIER["G4"] == pytest.approx(96.0)
    assert pool.normalize_gpu_tier("NVIDIA RTX PRO 6000 Blackwell Server Edition") == "G4"
    assert pool.higher_tiers_than("T4") == ["G4", "A100", "L4"]
    assert pool.higher_tiers_than("L4") == ["G4", "A100"]
    assert pool.higher_tiers_than("A100") == ["G4"]

    d_args = vars(pool.build_arg_parser().parse_args(["daemon"]))
    assert d_args["max_vms"] == 8
    assert d_args["daily_cu_target"] == pytest.approx(400.0)
    assert d_args["alloc_gpu_tiers"] is None
    assert d_args["max_speed"] is None
    assert d_args["upgrade_at_cap"] is False
    assert d_args["account_cap_reprobe_sec"] == pytest.approx(1800.0)

    # 1) Keep BOTH live VMs (w15-slot1 T4 + w15-slot2 L4 running mb_01_pos_n624_a3g3f) adopted across restart!
    cluster = FakeColabCluster(tmp_path / "c_exp")
    cluster.add_vm("w15-slot1", "T4", warm_af3=True)
    cluster.add_vm("w15-slot2", "L4", warm_af3=True)
    rdir_t4 = f"{pool.REMOTE_POOL_JOBS_DIR}/w15_t4_job"
    rdir_l4 = f"{pool.REMOTE_POOL_JOBS_DIR}/mb_01_pos_n624_a3g3f"
    cluster.live_vms["w15-slot1"]["detached"][rdir_t4] = {"alive": True, "exit_code": None, "logs": ["running t4"]}
    cluster.live_vms["w15-slot2"]["detached"][rdir_l4] = {"alive": True, "exit_code": None, "logs": ["running l4"]}
    cluster.rate_cu_hr = 3.57

    clock = [1796000000.0]
    monkeypatch.setattr(pool.time, "time", lambda: clock[0])
    qdir = tmp_path / "q_exp"
    in_dir = tmp_path / "in_exp"
    _write_dummy_af3_json(in_dir, "s1", 400)
    pool.enqueue_job(qdir, pool.build_job_spec(job_id="w15_t4_job", job_type="af3_validate", input_dir=in_dir, output_dir=tmp_path / "o1"))
    pool.claim_job(qdir, "w15_t4_job", slot_name="w15-slot1", gpu_tier="T4")
    pool.enqueue_job(qdir, pool.build_job_spec(job_id="mb_01_pos_n624_a3g3f", job_type="af3_validate", priority="high", input_dir=in_dir, output_dir=tmp_path / "o2"))
    pool.claim_job(qdir, "mb_01_pos_n624_a3g3f", slot_name="w15-slot2", gpu_tier="L4")

    # pending == 0 -> adopts both live VMs and allocates ZERO extra VMs!
    mgr = _make_manager(tmp_path / "m_exp", cluster, clock, queue_dir=qdir, upgrade_at_cap=True)
    assert mgr.max_vms == 8
    assert len(mgr.slots) == 8
    st_empty_q = mgr.step_once()
    assert mgr.slots["w15-slot1"].state == "RUNNING"
    assert mgr.slots["w15-slot2"].state == "RUNNING"
    assert mgr.slots["w15-slot2"].current_job_id == "mb_01_pos_n624_a3g3f"
    assert cluster.new_requests == []
    assert cluster.stop_requests == []
    assert st_empty_q["max_vms"] == 8
    assert st_empty_q["daily_cu_target"] == pytest.approx(400.0)
    assert st_empty_q["target_hourly_cu"] == pytest.approx(16.67)

    # 2) pending > 0 (and not at cap): Default Mode allocates 3rd VM (w15-slot3) requesting ONLY A100 for AF3 (NEVER G4/L4/T4/H100!) while T4 & L4 stay running!
    pool.enqueue_job(qdir, pool.build_job_spec(job_id="exp_j3", job_type="af3_validate", input_dir=in_dir, output_dir=tmp_path / "o3"))
    clock[0] += 20.0
    mgr.step_once()
    assert len(cluster.live_vms) == 3
    assert "H100" not in {g for _s, g in cluster.new_requests}
    assert "G4" not in {g for _s, g in cluster.new_requests}
    assert "L4" not in {g for _s, g in cluster.new_requests}
    assert "T4" not in {g for _s, g in cluster.new_requests}
    assert "w15-slot1" in cluster.live_vms and "w15-slot2" in cluster.live_vms
    assert mgr.slots["w15-slot1"].current_job_id == "w15_t4_job"
    assert mgr.slots["w15-slot2"].current_job_id == "mb_01_pos_n624_a3g3f"
    assert mgr.slots["w15-slot3"].gpu_tier == "A100"
    assert mgr.slots["w15-slot3"].state == "WARMING"
    assert {g for _s, g in cluster.new_requests} == {"A100"}
    assert "w15-slot1" not in cluster.stop_requests and "w15-slot2" not in cluster.stop_requests


def test_account_cap_classification_vs_503_and_429(tmp_path: Path) -> None:
    """Verify exact colab CLI error classification (`account_cap` vs `pool_shortage` 503 vs `rate_limit` 429 vs `no_entitlement` 400) & 30m reprobe."""
    assert pool.classify_colab_new_error(
        "[colab] Allocation refused (precondition failed). This can mean too many active sessions, or a temporary usage or capacity limit."
    ) == "account_cap"
    assert pool.classify_colab_new_error("[colab] HTTP 412 too many assignments") == "account_cap"
    assert pool.classify_colab_new_error("Failed to issue request POST /tun/m/assign: Service Unavailable (503)\ntoo_many_assignments") == "pool_shortage"
    assert pool.classify_colab_new_error("[colab] H100 capacity unavailable") == "pool_shortage"
    assert pool.classify_colab_new_error("[colab] HTTP 429 Too Many Requests: rate limit exceeded") == "rate_limit"
    assert pool.classify_colab_new_error("[colab] Backend rejected accelerator 'H100'. You may not have quota or entitlement.") == "no_entitlement"

    in_dir = tmp_path / "in_cap"
    _write_dummy_af3_json(in_dir, "c1", 400)

    # 1) 503 Pool Shortage across all tiers -> NOT at_account_cap!
    cluster_503 = FakeColabCluster(tmp_path / "c503")
    cluster_503.add_vm("w15-slot1", "T4", warm_af3=True)
    cluster_503.add_vm("w15-slot2", "L4", warm_af3=True)
    cluster_503.rate_cu_hr = 3.57
    for t in pool.EXPAND_WATERFALL:
        cluster_503.fail_slot_new["w15-slot3-" + t.lower()] = "Service Unavailable (503)"
    clock = [20000.0]
    status_503 = tmp_path / "m503" / "pool_status.json"
    mgr_503 = _make_manager(tmp_path / "m503", cluster_503, clock, status_json=status_503, max_vms=8, upgrade_at_cap=True)
    for idx in (1, 2, 3):
        pool.enqueue_job(mgr_503.queue_dir, pool.build_job_spec(job_id=f"j503_{idx}", job_type="af3_validate", input_dir=in_dir, output_dir=tmp_path / f"o503_{idx}"))
    st_503 = mgr_503.step_once()
    assert st_503["at_account_cap"] is False
    assert st_503["detected_account_cap"] is None
    assert st_503["last_alloc_error_kind"] == "pool_shortage"
    assert mgr_503.slots["w15-slot1"].drain_for_upgrade is False

    # 2) 429 Burst Throttle -> NOT at_account_cap!
    cluster_429 = FakeColabCluster(tmp_path / "c429")
    cluster_429.add_vm("w15-slot1", "T4", warm_af3=True)
    cluster_429.add_vm("w15-slot2", "L4", warm_af3=True)
    cluster_429.fail_new_429_tiers = set(pool.EXPAND_WATERFALL)
    mgr_429 = _make_manager(tmp_path / "m429", cluster_429, [21000.0], max_vms=8, upgrade_at_cap=True)
    for idx in (1, 2, 3):
        pool.enqueue_job(mgr_429.queue_dir, pool.build_job_spec(job_id=f"j429_{idx}", job_type="af3_validate", input_dir=in_dir, output_dir=tmp_path / f"o429_{idx}"))
    st_429 = mgr_429.step_once()
    assert st_429["at_account_cap"] is False
    assert st_429["last_alloc_error_kind"] == "rate_limit"
    assert mgr_429.slots["w15-slot1"].drain_for_upgrade is False

    # 3) 412 Account Cap on expansion -> sets at_account_cap=True, detected_account_cap=2, logs event, obeys 30m reprobe cooldown
    cluster_cap = FakeColabCluster(tmp_path / "ccap")
    cluster_cap.add_vm("w15-slot1", "T4", warm_af3=True)
    cluster_cap.add_vm("w15-slot2", "L4", warm_af3=True)
    cluster_cap.rate_cu_hr = 3.57
    cluster_cap.fail_new_412_tiers = set(pool.EXPAND_WATERFALL)
    clock_c = [22000.0]
    status_cap = tmp_path / "mcap" / "pool_status.json"
    mgr_cap = _make_manager(
        tmp_path / "mcap",
        cluster_cap,
        clock_c,
        status_json=status_cap,
        max_vms=8,
        account_cap_reprobe_s=1800.0,
        upgrade_at_cap=False,
    )
    for idx in (1, 2, 3):
        pool.enqueue_job(mgr_cap.queue_dir, pool.build_job_spec(job_id=f"jcap_{idx}", job_type="af3_validate", input_dir=in_dir, output_dir=tmp_path / f"ocap_{idx}"))
    st_cap = mgr_cap.step_once()
    assert st_cap["at_account_cap"] is True
    assert st_cap["account_cap_reached"] is True
    assert st_cap["detected_account_cap"] == 2
    assert st_cap["last_alloc_error_kind"] == "account_cap"
    ev_cap = [json.loads(ln)["event"] for ln in (status_cap.parent / "pool_events.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert "account_cap_detected" in ev_cap

    # During 30m cooldown (t + 600s): ZERO colab new spam on slots 3..8!
    reqs_at_cap = len(cluster_cap.new_requests)
    clock_c[0] += 600.0
    mgr_cap.step_once()
    assert len(cluster_cap.new_requests) == reqs_at_cap

    # After 30m cooldown (t + 1805s) and cap lifts -> 3rd VM allocates A100 for AF3 & clears at_account_cap (NEVER G4/H100)!
    cluster_cap.fail_new_412_tiers.clear()
    clock_c[0] += 1205.0
    st_lifted = mgr_cap.step_once()
    assert len(cluster_cap.new_requests) > reqs_at_cap
    assert st_lifted["at_account_cap"] is False
    assert st_lifted["detected_account_cap"] is None
    assert mgr_cap.slots["w15-slot3"].gpu_tier == "A100"
    ev_lifted = [json.loads(ln)["event"] for ln in (status_cap.parent / "pool_events.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert "account_cap_lifted" in ev_lifted


def test_upgrade_only_at_cap_t4_first_upgrade_window_and_fallback(tmp_path: Path) -> None:
    """Upgrade-Only-At-Cap drains ONLY 1 lowest-tier VM at a time (T4 first) after job finish, races higher tiers, and falls back safely."""
    in_dir = tmp_path / "in_uac"
    _write_dummy_af3_json(in_dir, "u1", 400)

    # 1) NOT at cap (at_account_cap=False) -> NEVER drains T4 or L4 even when upgrade_at_cap=True & rate < 16.67!
    cluster_no_cap = FakeColabCluster(tmp_path / "cnocap")
    cluster_no_cap.add_vm("w15-slot1", "T4", warm_af3=True)
    cluster_no_cap.add_vm("w15-slot2", "L4", warm_af3=True)
    cluster_no_cap.rate_cu_hr = 3.57
    cluster_no_cap.fail_new_tiers = set(pool.EXPAND_WATERFALL)  # 503 capacity unavailable -> not account_cap!
    clock_n = [30000.0]
    mgr_n = _make_manager(tmp_path / "mnocap", cluster_no_cap, clock_n, max_vms=8, upgrade_at_cap=True)
    for idx in (1, 2, 3):
        pool.enqueue_job(mgr_n.queue_dir, pool.build_job_spec(job_id=f"jn_{idx}", job_type="af3_validate", input_dir=in_dir, output_dir=tmp_path / f"on_{idx}"))
    mgr_n.step_once()
    assert mgr_n.at_account_cap is False
    assert mgr_n.slots["w15-slot1"].drain_for_upgrade is False
    cluster_no_cap.finish_detached("w15-slot1", f"{pool.REMOTE_POOL_JOBS_DIR}/jn_1", rc=0)
    clock_n[0] += 20.0
    mgr_n.step_once()
    assert cluster_no_cap.stop_requests == []
    assert mgr_n.slots["w15-slot1"].current_job_id == "jn_3"

    # 2) At cap & usage_rate_cu_hr >= 16.67 CU/hr -> STILL unconditionally marks T4 (NEVER A100)!
    cluster_fast = FakeColabCluster(tmp_path / "cfast")
    cluster_fast.add_vm("w15-slot1", "A100", warm_af3=True)
    cluster_fast.add_vm("w15-slot2", "T4", warm_af3=True)
    cluster_fast.rate_cu_hr = 19.25
    cluster_fast.fail_new_412_tiers = set(pool.EXPAND_WATERFALL)
    clock_f = [31000.0]
    mgr_f = _make_manager(tmp_path / "mfast", cluster_fast, clock_f, max_vms=8, upgrade_at_cap=True, max_speed=True)
    for idx in (1, 2, 3):
        pool.enqueue_job(mgr_f.queue_dir, pool.build_job_spec(job_id=f"jf_{idx}", job_type="af3_validate", input_dir=in_dir, output_dir=tmp_path / f"of_{idx}"))
    mgr_f.step_once()  # hits cap on slot3
    assert mgr_f.at_account_cap is True
    clock_f[0] += 20.0
    mgr_f.step_once()
    assert mgr_f.slots["w15-slot2"].drain_for_upgrade is True
    assert mgr_f.slots["w15-slot1"].drain_for_upgrade is False

    # 3) At cap & rate=3.57 < 16.67 -> marks ONLY T4 (not L4!), lets T4 finish current job, releases T4, races strictly G4,A100,L4!
    cluster_u = FakeColabCluster(tmp_path / "cu")
    cluster_u.add_vm("w15-slot1", "T4", warm_af3=True)
    cluster_u.add_vm("w15-slot2", "L4", warm_af3=True)
    cluster_u.rate_cu_hr = 3.57
    cluster_u.fail_new_412_tiers = set(pool.EXPAND_WATERFALL)
    clock_u = [32000.0]
    status_u = tmp_path / "mu" / "pool_status.json"
    mgr_u = _make_manager(
        tmp_path / "mu",
        cluster_u,
        clock_u,
        status_json=status_u,
        max_vms=8,
        upgrade_at_cap=True,
        upgrade_window_s=60.0,
        max_speed=True,
    )
    pool.enqueue_job(mgr_u.queue_dir, pool.build_job_spec(job_id="u_1_t4", job_type="af3_validate", priority="high", input_dir=in_dir, output_dir=tmp_path / "ou1"))
    pool.enqueue_job(mgr_u.queue_dir, pool.build_job_spec(job_id="u_2_l4", job_type="af3_validate", priority="high", input_dir=in_dir, output_dir=tmp_path / "ou2"))
    pool.enqueue_job(mgr_u.queue_dir, pool.build_job_spec(job_id="u_3_next", job_type="af3_validate", priority="normal", input_dir=in_dir, output_dir=tmp_path / "ou3"))
    pool.enqueue_job(mgr_u.queue_dir, pool.build_job_spec(job_id="u_4_next", job_type="af3_validate", priority="normal", input_dir=in_dir, output_dir=tmp_path / "ou4"))

    # Tick 1: dispatches u_1_t4 on T4 & u_2_l4 on L4, tries slot3 -> detects account_cap=2
    mgr_u.step_once()
    assert mgr_u.at_account_cap is True
    assert mgr_u.detected_account_cap == 2
    assert mgr_u.slots["w15-slot1"].current_job_id == "u_1_t4"
    assert mgr_u.slots["w15-slot2"].current_job_id == "u_2_l4"

    # Tick 2: marks ONLY w15-slot1 (T4, NOT L4!) as drain_for_upgrade=True; NEVER kills T4 mid-job!
    clock_u[0] += 20.0
    st2 = mgr_u.step_once()
    assert mgr_u.slots["w15-slot1"].drain_for_upgrade is True
    assert mgr_u.slots["w15-slot2"].drain_for_upgrade is False
    assert st2["draining_slot"] == "w15-slot1"
    assert mgr_u.slots["w15-slot1"].state == "RUNNING"
    assert cluster_u.stop_requests == []

    # Tick 3: T4 finishes u_1_t4 -> releases ONLY w15-slot1, races strictly A100,L4 for AF3 (NEVER G4/T4/H100!) -> lands L4!
    cluster_u.new_requests.clear()
    cluster_u.fail_new_412_tiers = {"A100"}  # L4 & T4 open, only A100/L4 may be requested!
    cluster_u.finish_detached("w15-slot1", f"{pool.REMOTE_POOL_JOBS_DIR}/u_1_t4", rc=0)
    clock_u[0] += 20.0
    st3 = mgr_u.step_once()
    assert (mgr_u.dirs["done"] / "u_1_t4.json").exists()
    assert cluster_u.stop_requests == ["w15-slot1"]
    assert "w15-slot2" in cluster_u.live_vms
    assert {g for _s, g in cluster_u.new_requests} == {"A100", "L4"}
    assert "G4" not in {g for _s, g in cluster_u.new_requests}
    assert "T4" not in {g for _s, g in cluster_u.new_requests}
    assert "H100" not in {g for _s, g in cluster_u.new_requests}
    assert mgr_u.slots["w15-slot1"].gpu_tier == "L4"
    assert st3["at_account_cap"] is True  # still at cap=2 after 1-for-1 upgrade!

    # Now both slots are L4 (0 T4s remain): NEVER sacrifice or drain L4! Both L4s stay running untouched!
    cluster_u.rate_cu_hr = 4.80
    cluster_u.fail_new_412_tiers.clear()
    cluster_u.stop_requests.clear()
    clock_u[0] += 20.0
    mgr_u.step_once()
    assert [s for s in mgr_u.slots.values() if s.drain_for_upgrade] == []
    cluster_u.new_requests.clear()
    cluster_u.finish_detached("w15-slot2", f"{pool.REMOTE_POOL_JOBS_DIR}/u_2_l4", rc=0)
    clock_u[0] += 20.0
    mgr_u.step_once()
    assert cluster_u.stop_requests == []
    assert mgr_u.slots["w15-slot1"].gpu_tier == "L4"
    assert mgr_u.slots["w15-slot2"].gpu_tier == "L4"

    # 4) Upgrade window expiry fallback: T4 & H100 remain excluded even on fallback; recovers when L4/A100 opens!
    cluster_fb = FakeColabCluster(tmp_path / "cfb")
    cluster_fb.add_vm("w15-slot1", "T4", warm_af3=True)
    cluster_fb.add_vm("w15-slot2", "L4", warm_af3=True)
    cluster_fb.rate_cu_hr = 3.57
    cluster_fb.fail_new_412_tiers = set(pool.EXPAND_WATERFALL)
    clock_fb = [35000.0]
    mgr_fb = _make_manager(
        tmp_path / "mfb",
        cluster_fb,
        clock_fb,
        max_vms=8,
        upgrade_at_cap=True,
        upgrade_window_s=45.0,
        upgrade_retry_cooldown_s=300.0,
        max_speed=True,
    )
    pool.enqueue_job(mgr_fb.queue_dir, pool.build_job_spec(job_id="fb_1_t4", job_type="af3_validate", input_dir=in_dir, output_dir=tmp_path / "ofb1"))
    pool.enqueue_job(mgr_fb.queue_dir, pool.build_job_spec(job_id="fb_2_l4", job_type="af3_validate", input_dir=in_dir, output_dir=tmp_path / "ofb2"))
    pool.enqueue_job(mgr_fb.queue_dir, pool.build_job_spec(job_id="fb_3_pend", job_type="af3_validate", input_dir=in_dir, output_dir=tmp_path / "ofb3"))
    mgr_fb.step_once()  # hits cap=2
    clock_fb[0] += 20.0
    mgr_fb.step_once()  # marks T4 drain_for_upgrade=True

    # Release T4; higher tiers (A100/L4) fail during window -> T4 NOT requested yet!
    cluster_fb.new_requests.clear()
    cluster_fb.fail_new_tiers = {"A100", "L4"}
    cluster_fb.fail_new_412_tiers.clear()
    cluster_fb.finish_detached("w15-slot1", f"{pool.REMOTE_POOL_JOBS_DIR}/fb_1_t4", rc=0)
    clock_fb[0] += 20.0
    mgr_fb.step_once()
    assert cluster_fb.stop_requests == ["w15-slot1"]
    assert {g for _s, g in cluster_fb.new_requests} == {"A100", "L4"}
    assert mgr_fb.slots["w15-slot1"].state == "EMPTY"
    assert mgr_fb.slots["w15-slot1"].upgrade_window_active is True

    # Advance past 45s upgrade window -> L4 opens, T4/H100 STILL NEVER requested, recovers live L4 slot!
    cluster_fb.new_requests.clear()
    cluster_fb.fail_new_tiers.discard("L4")
    clock_fb[0] += 50.0
    mgr_fb.step_once()
    assert "T4" not in {g for _s, g in cluster_fb.new_requests}
    assert "H100" not in {g for _s, g in cluster_fb.new_requests}
    assert {g for _s, g in cluster_fb.new_requests} == {"A100", "L4"}
    assert mgr_fb.slots["w15-slot1"].gpu_tier == "L4"
    assert mgr_fb.slots["w15-slot1"].state == "WARMING"


def test_upgrade_flag_file_and_drain_slot_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify dynamic flag file + `drain-slot` CLI respect job completion & never drop below 1 live VM."""
    cluster = FakeColabCluster(tmp_path)
    cluster.add_vm("w15-slot1", "A100", warm_af3=True)
    cluster.add_vm("w15-slot2", "T4", warm_af3=True)
    cluster.rate_cu_hr = 8.50
    clock = [40000.0]
    mgr = _make_manager(
        tmp_path,
        cluster,
        clock,
        max_vms=2,
        upgrade_at_cap=False,
    )
    in_dir = tmp_path / "in_flag"
    _write_dummy_af3_json(in_dir, "f1", 400)
    cif_flag = tmp_path / "flag.cif"
    cif_flag.write_text("data_mock\n#\n", encoding="utf-8")
    md_af3_flag = _write_dummy_af3_json(tmp_path / "in_flag_md", "fm1", 400)
    pool.enqueue_job(mgr.queue_dir, pool.build_job_spec(job_id="f_1_l4", job_type="af3_validate", priority="high", input_dir=in_dir, output_dir=tmp_path / "of1"))
    pool.enqueue_job(mgr.queue_dir, pool.build_job_spec(job_id="f_2_a100", job_type="af3_validate", priority="high", input_dir=in_dir, output_dir=tmp_path / "of2"))
    pool.enqueue_job(mgr.queue_dir, pool.build_job_spec(job_id="f_3_pend", job_type="md", input_struct=cif_flag, af3_json=md_af3_flag, output_dir=tmp_path / "of3"))
    mgr.step_once()
    assert mgr.slots["w15-slot2"].current_job_id == "f_1_l4"

    # CLI `drain-slot -s w15-slot2` persists drain_for_upgrade=True without stopping running job
    rc_dr = pool.main(["drain-slot", "-s", "w15-slot2", "--queue-dir", str(mgr.queue_dir)])
    assert rc_dr == 0
    dr_out = json.loads(capsys.readouterr().out)
    assert dr_out["drain_for_upgrade"] is True
    assert dr_out["updated"] is True

    # Reload manager -> drain_for_upgrade=True preserved, L4 stays running mid-job
    mgr2 = _make_manager(tmp_path, cluster, clock, max_vms=2, upgrade_at_cap=False)
    assert mgr2.slots["w15-slot2"].drain_for_upgrade is True
    mgr2.step_once()
    assert mgr2.slots["w15-slot2"].state == "RUNNING"
    assert cluster.stop_requests == []

    # Once f_1_l4 finishes -> manual drain-slot CLI drains & upgrades toward G4 (since max_g4=1 and live_g4=0)!
    cluster.finish_detached("w15-slot2", f"{pool.REMOTE_POOL_JOBS_DIR}/f_1_l4", rc=0)
    clock[0] += 20.0
    mgr2.step_once()
    assert "w15-slot2" in cluster.stop_requests
    assert mgr2.slots["w15-slot2"].drain_for_upgrade is False
    assert {g for _s, g in cluster.new_requests} == {"G4"}
    assert mgr2.slots["w15-slot2"].gpu_tier == "G4"

    # Dynamic flag file enables upgrade_at_cap on the fly
    assert mgr2._is_upgrade_at_cap_active() is False
    mgr2.upgrade_flag_file.write_text("1\n", encoding="utf-8")
    assert mgr2._is_upgrade_at_cap_active() is True


def test_first_finished_lowest_tier_slot_preempts_busy_drain_for_upgrade(tmp_path: Path) -> None:
    """When at_account_cap, T4s drain first; once 0 T4s remain & G4 opens, whichever L4 finishes FIRST upgrades to G4."""
    in_dir = tmp_path / "in_ff"
    _write_dummy_af3_json(in_dir, "ff", 400)

    cluster = FakeColabCluster(tmp_path / "cff")
    cluster.add_vm("w15-slot1", "T4", warm_af3=True)
    cluster.add_vm("w15-slot2", "L4", warm_af3=True)
    cluster.add_vm("w15-slot3", "T4", warm_af3=True)
    cluster.add_vm("w15-slot4", "L4", warm_af3=True)
    cluster.add_vm("w15-slot5", "A100", warm_af3=True)
    cluster.rate_cu_hr = 15.30
    cluster.fail_new_412_tiers = set(pool.EXPAND_WATERFALL)

    clock = [50000.0]
    mgr = _make_manager(
        tmp_path / "mff",
        cluster,
        clock,
        max_vms=8,
        upgrade_at_cap=True,
        upgrade_window_s=60.0,
        max_speed=True,
    )
    for idx in range(1, 12):
        pool.enqueue_job(
            mgr.queue_dir,
            pool.build_job_spec(
                job_id=f"ff_{idx:02d}",
                job_type="af3_validate",
                priority="high" if idx <= 5 else "normal",
                input_dir=in_dir,
                output_dir=tmp_path / f"off_{idx:02d}",
            ),
        )

    # Tick 1: dispatches 5 jobs across 5 slots and hits cap=5
    mgr.step_once()
    assert mgr.at_account_cap is True
    assert mgr.detected_account_cap == 5
    slot1_job = mgr.slots["w15-slot1"].current_job_id
    slot2_job = mgr.slots["w15-slot2"].current_job_id
    slot3_job = mgr.slots["w15-slot3"].current_job_id
    slot4_job = mgr.slots["w15-slot4"].current_job_id
    slot5_job = mgr.slots["w15-slot5"].current_job_id
    assert all([slot1_job, slot2_job, slot3_job, slot4_job, slot5_job])

    # Tick 2: marks w15-slot1 (T4) drain_for_upgrade=True while all 5 are running
    clock[0] += 20.0
    mgr.step_once()
    assert mgr.slots["w15-slot1"].drain_for_upgrade is True
    assert mgr.slots["w15-slot3"].drain_for_upgrade is False

    # Tick 3: L4 (w15-slot2) finishes FIRST while T4s still exist -> MUST keep running (T4 first!)
    cluster.finish_detached("w15-slot2", f"{pool.REMOTE_POOL_JOBS_DIR}/{slot2_job}", rc=0)
    clock[0] += 20.0
    mgr.step_once()
    assert cluster.stop_requests == []
    assert mgr.slots["w15-slot2"].state == "RUNNING"
    assert mgr.slots["w15-slot2"].current_job_id != slot2_job
    assert mgr.slots["w15-slot1"].drain_for_upgrade is True

    # Tick 4: peer T4 (w15-slot3) finishes BEFORE busy T4 (w15-slot1)!
    # With backfill MD queued alongside AF3, sweet-spot (>=1 A100 live) races ["G4", "L4", "A100"], sees G4 503 shortage, lands L4!
    cif_ff = tmp_path / "ff.cif"
    cif_ff.write_text("data_mock\n#\n", encoding="utf-8")
    md_af3_ff = _write_dummy_af3_json(tmp_path / "in_ff_md", "ffm", 400)
    for m_idx in range(1, 5):
        pool.enqueue_job(
            mgr.queue_dir,
            pool.build_job_spec(
                job_id=f"ff_md_{m_idx:02d}",
                job_type="md",
                priority="backfill",
                input_struct=cif_ff,
                af3_json=md_af3_ff,
                output_dir=tmp_path / f"off_md_{m_idx:02d}",
            ),
        )
    cluster.new_requests.clear()
    cluster.fail_new_tiers = {"G4"}
    cluster.fail_new_412_tiers.clear()
    cluster.finish_detached("w15-slot3", f"{pool.REMOTE_POOL_JOBS_DIR}/{slot3_job}", rc=0)
    clock[0] += 20.0
    mgr.step_once()
    assert "w15-slot3" in cluster.stop_requests
    assert mgr.slots["w15-slot1"].drain_for_upgrade is False
    assert mgr.slots["w15-slot1"].current_job_id == slot1_job  # uninterrupted!
    assert "w15-slot2" in cluster.live_vms
    assert "w15-slot4" in cluster.live_vms
    assert "w15-slot5" in cluster.live_vms
    assert "T4" not in {g for _s, g in cluster.new_requests}
    assert "H100" not in {g for _s, g in cluster.new_requests}
    assert mgr.slots["w15-slot3"].gpu_tier == "L4"

    # Now upgrade remaining T4 (w15-slot1) -> fleet reaches 4x L4 + 1x A100 (0 T4s, 0 H100s)
    clock[0] += 20.0
    mgr.step_once()  # marks w15-slot1 (sole T4) drain_for_upgrade=True
    assert mgr.slots["w15-slot1"].drain_for_upgrade is True
    cluster.new_requests.clear()
    cluster.finish_detached("w15-slot1", f"{pool.REMOTE_POOL_JOBS_DIR}/{slot1_job}", rc=0)
    clock[0] += 20.0
    mgr.step_once()
    assert mgr.slots["w15-slot1"].gpu_tier == "L4"
    for nm in ("w15-slot1", "w15-slot2", "w15-slot3", "w15-slot4", "w15-slot5"):
        assert mgr.slots[nm].gpu_tier != "T4"

    # Once G4 stock opens: NEVER sacrifice/drain L4! All 4 L4s stay running untouched!
    cluster.fail_new_tiers.clear()
    cluster.fail_new_412_tiers = {"G4", "A100", "L4", "T4"}
    clock[0] += 360.0  # past G4 300s shortage cooldown
    mgr.step_once()
    assert [s for s in mgr.slots.values() if s.drain_for_upgrade and s.gpu_tier == "L4"] == []
    for nm in ("w15-slot1", "w15-slot2", "w15-slot3", "w15-slot4"):
        assert mgr.slots[nm].gpu_tier == "L4"


def test_unconditional_t4_upgrade_even_above_cu_floor_and_sweet_spot_fleet(tmp_path: Path) -> None:
    """Always replace T4 -> [G4, L4, A100] even when rate >= 16.67 CU/hr, converging to 1x A100 + 4x L4 (NEVER H100, NEVER killing A100)."""
    in_dir = tmp_path / "in_uncond"
    _write_dummy_af3_json(in_dir, "uc", 400)

    cluster = FakeColabCluster(tmp_path / "c_uc")
    cluster.add_vm("w15-slot1", "T4", warm_af3=True)
    cluster.add_vm("w15-slot2", "L4", warm_af3=True)
    cluster.add_vm("w15-slot3", "T4", warm_af3=True)
    cluster.add_vm("w15-slot4", "L4", warm_af3=True)
    cluster.add_vm("w15-slot5", "A100", warm_af3=True)
    cluster.rate_cu_hr = 18.20  # ALREADY >= 16.67 CU/hr floor!
    cluster.fail_new_412_tiers = set(pool.EXPAND_WATERFALL)

    clock = [60000.0]
    mgr = _make_manager(
        tmp_path / "m_uc",
        cluster,
        clock,
        max_vms=8,
        upgrade_at_cap=True,
        upgrade_window_s=60.0,
        max_speed=True,
    )
    for idx in range(1, 10):
        pool.enqueue_job(
            mgr.queue_dir,
            pool.build_job_spec(
                job_id=f"uc_{idx:02d}",
                job_type="af3_validate",
                gpu_waterfall=["H100", "G4", "A100", "L4", "T4"],
                input_dir=in_dir,
                output_dir=tmp_path / f"ouc_{idx:02d}",
            ),
        )

    # Tick 1: dispatches 5 jobs, detects cap=5
    mgr.step_once()
    assert mgr.at_account_cap is True
    t4_job = mgr.slots["w15-slot1"].current_job_id
    assert t4_job is not None

    # Tick 2: STILL marks T4 despite rate=18.20 >= 16.67! NEVER touches live A100 (w15-slot5)!
    clock[0] += 20.0
    mgr.step_once()
    assert mgr.slots["w15-slot1"].drain_for_upgrade is True
    assert mgr.slots["w15-slot5"].drain_for_upgrade is False

    # Tick 3: T4 finishes -> AF3-only pending excludes G4; since 1x A100 is already live (max_a100=1), upgrades T4 -> [L4] and lands L4!
    cluster.new_requests.clear()
    cluster.fail_new_412_tiers.clear()
    cluster.finish_detached("w15-slot1", f"{pool.REMOTE_POOL_JOBS_DIR}/{t4_job}", rc=0)
    clock[0] += 20.0
    mgr.step_once()
    assert {g for _s, g in cluster.new_requests} == {"L4"}
    assert "G4" not in {g for _s, g in cluster.new_requests}
    assert "H100" not in {g for _s, g in cluster.new_requests}
    assert mgr.slots["w15-slot1"].gpu_tier == "L4"
    # Stop requests only touched w15-slot1 + excess burst probes, NEVER w15-slot5 (live A100)!
    assert "w15-slot5" not in cluster.stop_requests
    assert mgr.slots["w15-slot5"].gpu_tier == "A100"

    # Remaining T4 (w15-slot3) also upgrades unconditionally -> 1x A100 + 4x L4
    clock[0] += 20.0
    mgr.step_once()
    assert mgr.slots["w15-slot3"].drain_for_upgrade is True
    t4_job2 = mgr.slots["w15-slot3"].current_job_id
    cluster.finish_detached("w15-slot3", f"{pool.REMOTE_POOL_JOBS_DIR}/{t4_job2}", rc=0)
    clock[0] += 20.0
    mgr.step_once()
    tiers_now = {nm: mgr.slots[nm].gpu_tier for nm in ("w15-slot1", "w15-slot2", "w15-slot3", "w15-slot4", "w15-slot5")}
    assert tiers_now == {
        "w15-slot1": "L4",
        "w15-slot2": "L4",
        "w15-slot3": "L4",
        "w15-slot4": "L4",
        "w15-slot5": "A100",
    }
    assert "H100" not in {g for _s, g in cluster.new_requests}


def test_md_g4_a100_l4_unlocked_patch_pending_and_full994_guard(tmp_path: Path) -> None:
    """Verify MD locks strictly to G4 only (NEVER A100/L4/T4/H100), patch_pending_md_waterfalls patches MD->[G4] and strips H100/G4 from AF3, and full994 stays A100."""
    in_full = tmp_path / "full994_inputs"
    _write_dummy_af3_json(in_full, "w15_full994_s1", 1250)
    j_full = pool.build_job_spec(job_id="mb_full994_test", job_type="af3_validate", input_dir=in_full, output_dir=tmp_path / "of")
    assert j_full["gpu_waterfall"] == ["A100"]
    assert pool.is_job_compatible_with_gpu(j_full, "L4") is False
    assert pool.is_job_compatible_with_gpu(j_full, "T4") is False
    assert pool.is_job_compatible_with_gpu(j_full, "H100") is False
    assert pool.is_job_compatible_with_gpu(j_full, "A100") is True
    assert pool.is_job_compatible_with_gpu(j_full, "G4") is False

    # Test legacy pending JSON patching (MD ["H100","A100"] -> ["G4"]; AF3 strips "H100" & "G4")
    qdir = tmp_path / "q_patch"
    pend = qdir / "pending"
    pend.mkdir(parents=True)
    (pend / "old_md.json").write_text(json.dumps({"job_id": "old_md", "job_type": "md", "gpu_waterfall": ["H100", "A100"]}), encoding="utf-8")
    (pend / "old_af3.json").write_text(json.dumps({"job_id": "old_af3", "job_type": "af3_validate", "gpu_waterfall": ["H100", "G4", "A100", "L4"]}), encoding="utf-8")
    patched = pool.patch_pending_md_waterfalls(qdir)
    assert set(patched) == {"old_md.json", "old_af3.json"}
    assert json.loads((pend / "old_md.json").read_text())["gpu_waterfall"] == ["G4"]
    assert json.loads((pend / "old_af3.json").read_text())["gpu_waterfall"] == ["A100", "L4"]

    # Verify MD dispatches ONLY to G4 (NEVER A100, L4, T4, or H100!)
    cif = tmp_path / "md.cif"
    cif.write_text("data_mock\n#\n", encoding="utf-8")
    md_af3 = _write_dummy_af3_json(tmp_path / "md_j", "c1", 400)
    for tier in ("G4", "A100", "L4"):
        cl = FakeColabCluster(tmp_path / f"cl_{tier}")
        cl.add_vm("w15-slot1", tier, warm_md=True)
        mg = _make_manager(tmp_path / f"mg_{tier}", cl, [70000.0], max_slots=1)
        pool.enqueue_job(mg.queue_dir, pool.build_job_spec(job_id=f"md_{tier}", job_type="md", input_struct=cif, af3_json=md_af3, output_dir=tmp_path / f"omd_{tier}"))
        mg.step_once()
        if tier == "G4":
            assert mg.slots["w15-slot1"].current_job_id == f"md_{tier}"
        else:
            assert mg.slots["w15-slot1"].current_job_id is None
    with pytest.raises(ValueError, match="H100"):
        pool.parse_gpu_priority_list("H100")


def test_opportunistic_g4_only_probe_and_l4_then_a100_upgrade_when_g4_opens(tmp_path: Path) -> None:
    """Once 0 T4s remain, NEVER sacrifice L4; probe G4 for A100 when max_g4=1 allows and upgrade ONLY A100 -> G4 (capped at 1 G4)."""
    in_dir = tmp_path / "in_opp"
    md_af3_opp = _write_dummy_af3_json(in_dir, "op", 400)
    cif_opp = tmp_path / "opp.cif"
    cif_opp.write_text("data_mock\n#\n", encoding="utf-8")

    cluster = FakeColabCluster(tmp_path / "c_opp")
    cluster.add_vm("w15-slot1", "L4", warm_af3=True, warm_md=True)
    cluster.add_vm("w15-slot2", "A100", warm_af3=True, warm_md=True)
    cluster.rate_cu_hr = 17.50
    cluster.fail_new_412_tiers = {"L4", "T4"}
    cluster.fail_new_tiers = {"G4", "A100"}  # G4 in 503 pool_shortage!

    clock = [80000.0]
    mgr = _make_manager(
        tmp_path / "m_opp",
        cluster,
        clock,
        max_slots=8,
        max_g4=1,
        upgrade_at_cap=True,
        max_speed=True,
        h100_g4_probe_interval_s=180.0,
        h100_g4_shortage_cooldown_s=300.0,
        h100_g4_proven_ttl_s=120.0,
    )
    # 1) With ONLY af3_validate pending -> ZERO G4 probes & ZERO L4/A100 drains (G4 cannot run AF3!)
    for idx in range(1, 5):
        pool.enqueue_job(mgr.queue_dir, pool.build_job_spec(job_id=f"op_{idx}", job_type="af3_validate", input_dir=in_dir, output_dir=tmp_path / f"oop_{idx}"))

    # Force cap detection
    cluster.fail_new_412_tiers = {"G4", "A100", "L4", "T4"}
    mgr.step_once()
    assert mgr.at_account_cap is True
    cluster.new_requests.clear()
    cluster.fail_new_412_tiers = {"L4", "T4"}
    cluster.fail_new_tiers = {"G4", "A100"}
    clock[0] += 400.0
    mgr.step_once()
    assert cluster.new_requests == []
    assert mgr.slots["w15-slot1"].drain_for_upgrade is False
    assert mgr.slots["w15-slot2"].drain_for_upgrade is False

    # 2) Once MD jobs are pending -> periodic probe hits G4 ONLY (NEVER H100) and keeps A100 & L4 untouched!
    for m_idx in range(1, 5):
        pool.enqueue_job(mgr.queue_dir, pool.build_job_spec(job_id=f"op_md_{m_idx}", job_type="md", input_struct=cif_opp, af3_json=md_af3_opp, output_dir=tmp_path / f"oomd_{m_idx}"))
    cluster.new_requests.clear()
    clock[0] += 200.0
    mgr.step_once()
    assert cluster.new_requests  # probed G4
    assert {g for _s, g in cluster.new_requests} == {"G4"}
    assert "H100" not in {g for _s, g in cluster.new_requests}
    assert mgr.slots["w15-slot1"].drain_for_upgrade is False
    assert mgr.slots["w15-slot2"].drain_for_upgrade is False
    assert cluster.stop_requests == []

    # During 300s shortage cooldown -> ZERO probes & ZERO A100/L4 drains!
    cluster.new_requests.clear()
    clock[0] += 100.0
    mgr.step_once()
    assert cluster.new_requests == []
    assert mgr.slots["w15-slot2"].drain_for_upgrade is False

    # Past 300s shortage cooldown, G4 opens -> proves G4 available; NEVER drains L4 (w15-slot1)! Drains A100 (w15-slot2) -> G4!
    cluster.fail_new_tiers.clear()
    cluster.fail_new_412_tiers = {"G4", "A100", "L4", "T4"}
    clock[0] += 250.0
    mgr.step_once()
    assert mgr._is_h100_g4_proven_available(clock[0]) is True
    assert mgr.slots["w15-slot1"].drain_for_upgrade is False  # L4 NEVER sacrificed!
    assert mgr.slots["w15-slot2"].drain_for_upgrade is True   # A100 upgrades to G4 (up to max_g4=1)

    a100_job = mgr.slots["w15-slot2"].current_job_id
    cluster.new_requests.clear()
    cluster.fail_new_412_tiers.clear()
    cluster.finish_detached("w15-slot2", f"{pool.REMOTE_POOL_JOBS_DIR}/{a100_job}", rc=0)
    clock[0] += 20.0
    mgr.step_once()
    assert {g for _s, g in cluster.new_requests} == {"G4"}
    assert mgr.slots["w15-slot2"].gpu_tier == "G4"
    assert mgr.slots["w15-slot1"].gpu_tier == "L4"

    # Now 1 G4 is live (max_g4=1 reached) -> NEVER probes G4 or sacrifices L4!
    cluster.new_requests.clear()
    cluster.fail_new_412_tiers = {"G4", "A100", "L4", "T4"}
    clock[0] += 400.0
    mgr.step_once()
    assert "G4" not in {g for _s, g in cluster.new_requests}
    assert mgr.slots["w15-slot1"].drain_for_upgrade is False
    assert mgr.slots["w15-slot1"].gpu_tier == "L4"


def test_g4_excluded_from_af3_and_af3h_but_runs_md(tmp_path: Path) -> None:
    """Blackwell G4 (sm_120) must NEVER claim af3_validate/af3h (even with explicit gpu_waterfall), while running md cleanly."""
    in_dir = tmp_path / "in_g4"
    af3_j = _write_dummy_af3_json(in_dir, "g4_test", 500)
    cfg_j = tmp_path / "af3h_cfg.json"
    cfg_j.write_text(json.dumps({"binder_length": 120}), encoding="utf-8")
    cif = tmp_path / "md_g4.cif"
    cif.write_text("data_mock\n#\n", encoding="utf-8")

    # 1) Explicit G4 in AF3/AF3H job specs gets stripped; G4-only raises ValueError
    j_val = pool.build_job_spec(
        job_id="af3_explicit_g4",
        job_type="af3_validate",
        gpu_waterfall=["G4", "A100", "L4"],
        input_dir=in_dir,
        output_dir=tmp_path / "o_val",
    )
    assert j_val["gpu_waterfall"] == ["A100", "L4"]
    assert pool.is_job_compatible_with_gpu(j_val, "G4") is False

    j_hall = pool.build_job_spec(
        job_id="af3h_explicit_g4",
        job_type="af3h",
        gpu_waterfall=["G4", "A100", "L4"],
        config_json=cfg_j,
        output_dir=tmp_path / "o_hall",
    )
    assert j_hall["gpu_waterfall"] == ["A100", "L4"]
    assert pool.is_job_compatible_with_gpu(j_hall, "G4") is False

    with pytest.raises(ValueError, match="No valid GPU tiers"):
        pool.build_job_spec(
            job_id="af3_only_g4",
            job_type="af3_validate",
            gpu_waterfall=["G4"],
            input_dir=in_dir,
            output_dir=tmp_path / "o_bad",
        )

    # Even a pre-existing legacy JSON on disk with explicit_gpu_waterfall=True & ["G4", "A100"] refuses G4
    legacy_job = {**j_val, "gpu_waterfall": ["G4", "A100"], "explicit_gpu_waterfall": True}
    assert pool.effective_gpu_waterfall(legacy_job) == ["A100"]
    assert pool.is_job_compatible_with_gpu(legacy_job, "G4") is False

    # 2) Live G4 slot stays IDLE with ZERO AF3 dispatches when pending has only AF3/AF3H, then immediately claims MD!
    cluster = FakeColabCluster(tmp_path / "c_g4_iso")
    cluster.add_vm("w15-slot6-g4", "G4", warm_af3=True, warm_md=True)
    clock = [90000.0]
    mgr = _make_manager(
        tmp_path / "m_g4_iso",
        cluster,
        clock,
        max_slots=1,
        gpu_priority="G4,L4,A100",
        md_gpu_priority="G4,A100,L4",
        alloc_gpu_tiers="G4,L4,A100",
    )
    pool.enqueue_job(mgr.queue_dir, legacy_job)
    pool.enqueue_job(mgr.queue_dir, j_hall)
    mgr.step_once()
    assert mgr.slots["w15-slot1"].gpu_tier == "G4"
    assert mgr.slots["w15-slot1"].state == "IDLE"
    assert mgr.slots["w15-slot1"].current_job_id is None
    assert cluster.job_launches == []

    j_md = pool.build_job_spec(
        job_id="md_on_g4",
        job_type="md",
        input_struct=cif,
        af3_json=af3_j,
        output_dir=tmp_path / "o_md",
    )
    assert j_md["gpu_waterfall"] == ["G4"]
    pool.enqueue_job(mgr.queue_dir, j_md)
    clock[0] += 20.0
    mgr.step_once()
    assert mgr.slots["w15-slot1"].state == "RUNNING"
    assert mgr.slots["w15-slot1"].current_job_id == "md_on_g4"
    assert cluster.job_launches == [("w15-slot6-g4", "md_on_g4")]


def test_g4_decoupled_infra_attempts_vs_job_error_retries(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify G4 decouples Colab infra disconnects (`infra_attempts`) from genuine script errors (`attempts`)."""
    cluster = FakeColabCluster(tmp_path)
    cluster.add_vm("w15-slot1", "G4", warm_af3=False, warm_md=True)
    cluster.fail_new_tiers = {"A100", "L4"}
    clock = [95000.0]
    mgr = _make_manager(
        tmp_path,
        cluster,
        clock,
        max_slots=1,
        gpu_priority="L4,A100",
        md_gpu_priority="G4",
        alloc_gpu_tiers="G4,L4,A100",
        parallel_alloc=False,
    )
    in_dir = tmp_path / "md_in"
    in_dir.mkdir(parents=True, exist_ok=True)
    cif = in_dir / "complex.cif"
    cif.write_text("data_x\n#\n", encoding="utf-8")
    af3_j = in_dir / "complex.json"
    af3_j.write_text(json.dumps({"bondedAtomPairs": []}), encoding="utf-8")

    spec = pool.build_job_spec(
        job_id="md_g4_resilient",
        job_type="md",
        input_struct=cif,
        af3_json=af3_j,
        output_dir=tmp_path / "md_out",
        max_retries=3,
        max_infra_attempts=10,
        skip_precheck=True,
    )
    assert spec["max_retries"] == 3
    assert spec["max_infra_attempts"] == 10
    pool.enqueue_job(mgr.queue_dir, spec)

    orig_poll = mgr._poll_detached_once
    force_session_lost = [False]

    def _wrapped_poll(slot: pool.SlotState, remote_dir: str, log_offset: int, job_log_path: Path | None = None):
        if force_session_lost[0] and slot.state == "RUNNING":
            return "session_lost", None, log_offset
        return orig_poll(slot, remote_dir, log_offset, job_log_path)

    monkeypatch.setattr(mgr, "_poll_detached_once", _wrapped_poll)

    # Simulate 5 transient `worker_session_lost` disconnects via daemon poll loop:
    # must NOT consume any of the 3 genuine job-error retries!
    for i in range(5):
        mgr.step_once()
        if mgr.slots["w15-slot1"].state == "WARMING":
            cluster.finish_detached(mgr.slots["w15-slot1"].effective_session_name, "/content/pool_warm_md", rc=0)
            clock[0] += 20.0
            mgr.step_once()
        assert mgr.slots["w15-slot1"].current_job_id == "md_g4_resilient"

        force_session_lost[0] = True
        clock[0] += 20.0
        mgr.step_once()
        force_session_lost[0] = False

        p_data = json.loads((mgr.dirs["pending"] / "md_g4_resilient.json").read_text(encoding="utf-8"))
        assert p_data["attempts"] == 0
        assert p_data["infra_attempts"] == i + 1
        assert p_data["last_error"] == "worker_session_lost"
        assert p_data["last_failure_kind"] == "infra"

    # Also verify transport exit code 255 counts as infra, keeping attempts == 0
    mgr.step_once()
    if mgr.slots["w15-slot1"].state == "WARMING":
        cluster.finish_detached(mgr.slots["w15-slot1"].effective_session_name, "/content/pool_warm_md", rc=0)
        clock[0] += 20.0
        mgr.step_once()
    sess = mgr.slots["w15-slot1"].effective_session_name
    cluster.finish_detached(sess, f"{pool.REMOTE_POOL_JOBS_DIR}/md_g4_resilient", rc=255)
    clock[0] += 20.0
    mgr.step_once()
    # Immediately re-dispatched onto the same warm IDLE slot or pending if not yet claimed; check running/pending json
    j_path = mgr.dirs["pending"] / "md_g4_resilient.json"
    if not j_path.exists():
        j_path = mgr.dirs["running"] / "md_g4_resilient.json"
        p_data = json.loads(j_path.read_text(encoding="utf-8"))
        assert p_data["attempts"] == 1  # current active claim
    else:
        p_data = json.loads(j_path.read_text(encoding="utf-8"))
        assert p_data["attempts"] == 0
    assert p_data["infra_attempts"] == 6

    # Ensure we test genuine errors directly against a fresh running state
    pool.requeue_job(mgr.queue_dir, "md_g4_resilient", reason="reset_for_err_test", infra_failure=True) if (mgr.dirs["running"] / "md_g4_resilient.json").exists() else None
    mgr.slots["w15-slot1"].current_job_id = None
    mgr.slots["w15-slot1"].state = "IDLE"

    # Simulate 2 genuine worker script failures (`rc=1` on healthy live VM) -> attempts=2, still pending
    for err_i in range(1, 3):
        claimed = pool.claim_job(mgr.queue_dir, "md_g4_resilient", slot_name="w15-slot1", gpu_tier="L4")
        assert claimed is not None and claimed["attempts"] == err_i
        out_status, dst = pool.requeue_job(mgr.queue_dir, "md_g4_resilient", reason="remote_worker_exit_1", infra_failure=False)
        assert out_status == "pending"
        p_data = json.loads(dst.read_text(encoding="utf-8"))
        assert p_data["attempts"] == err_i
        assert p_data["infra_attempts"] == 7  # 6 from loop + 1 from reset_for_err_test
        assert p_data["last_failure_kind"] == "job_error"

    # 3rd genuine failure exhausts `max_retries=3` and retires to `failed/`
    pool.claim_job(mgr.queue_dir, "md_g4_resilient", slot_name="w15-slot1", gpu_tier="L4")
    out_status, dst = pool.requeue_job(mgr.queue_dir, "md_g4_resilient", reason="remote_worker_exit_1", infra_failure=False)
    assert out_status == "failed"
    f_data = json.loads(dst.read_text(encoding="utf-8"))
    assert f_data["attempts"] == 3
    assert f_data["infra_attempts"] == 7
    assert f_data["status"] == "failed"

    # Separate check: exhausting `max_infra_attempts=2` retires to `failed/`
    spec_cap = pool.build_job_spec(
        job_id="md_infra_cap",
        job_type="md",
        input_struct=cif,
        af3_json=af3_j,
        output_dir=tmp_path / "md_out_cap",
        max_retries=3,
        max_infra_attempts=2,
        skip_precheck=True,
    )
    pool.enqueue_job(mgr.queue_dir, spec_cap)
    pool.claim_job(mgr.queue_dir, "md_infra_cap", slot_name="w15-slot1", gpu_tier="L4")
    out1, _ = pool.requeue_job(mgr.queue_dir, "md_infra_cap", reason="worker_session_lost")
    assert out1 == "pending"
    pool.claim_job(mgr.queue_dir, "md_infra_cap", slot_name="w15-slot1", gpu_tier="L4")
    out2, dst2 = pool.requeue_job(mgr.queue_dir, "md_infra_cap", reason="worker_session_lost")
    assert out2 == "failed"
    assert dst2 == mgr.dirs["failed"] / "md_infra_cap.json"


def test_g3_colab_pool_status_sole_live_authority(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """Verify `colab_pool_status.json` is the sole authoritative live state regardless of `pool_events.jsonl`."""
    import importlib.util

    cluster = FakeColabCluster(tmp_path)
    cluster.add_vm("w15-slot1-l4", "L4", warm_md=True)
    clock = [96000.0]
    auth_status = tmp_path / "logs" / "colab_pool_status.json"
    mgr = _make_manager(tmp_path, cluster, clock, status_json=auth_status, max_slots=2)
    snap = mgr.step_once()

    assert snap["live_state_authority"] == str(auth_status)
    assert snap["events_jsonl_role"] == "deprecated_append_only_debug_log"
    assert len(snap["active_slots"]) == 1
    assert snap["active_slots"][0]["session_name"] == "w15-slot1-l4"

    # Even if `pool_events.jsonl` is deleted or contains stale garbage, status CLI and secretary rely ONLY on colab_pool_status.json
    mgr.events_jsonl.unlink(missing_ok=True)
    mgr.events_jsonl.write_text('{"event": "slot_lost", "slot_id": "w15-slot1"}\n', encoding="utf-8")

    monkeypatch.setattr(pool, "DEFAULT_STATUS_JSON", auth_status)
    rc = pool.main(["status", "--queue-dir", str(mgr.queue_dir), "--status-json", str(auth_status), "--json"])
    assert rc == 0
    cli_out = json.loads(capsys.readouterr().out)
    assert len(cli_out["active_slots"]) == 1
    assert cli_out["active_slots"][0]["session_name"] == "w15-slot1-l4"

    # Also verify `colab_secretary_status.py` reads `colab_pool_status.json` as live authority
    sec_path = Path("<HOME>/.gemini/skills/colab-secretary/scripts/colab_secretary_status.py")
    spec = importlib.util.spec_from_file_location("colab_secretary_status", sec_path)
    assert spec is not None and spec.loader is not None
    sec_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sec_mod)
    loaded = sec_mod.load_pool_status(auth_status)
    assert loaded is not None
    assert loaded["active_slots"][0]["session_name"] == "w15-slot1-l4"


def test_proactive_alloc_empty_queue_g4_a100_l4_and_no_h100_t4(tmp_path: Path) -> None:
    """With proactive_alloc=True: Default allocates G4 -> A100 only (no L4/T4/H100); MAX SPEED allocates G4 -> A100 -> L4."""
    # 0) Default mode (max_speed=False): ONLY G4 and A100 are requested; L4/T4/H100 are NEVER requested!
    cluster_def = FakeColabCluster(tmp_path / "def_proactive")
    cluster_def.fail_new_tiers = {"G4"}
    mgr_def = _make_manager(
        tmp_path / "def_proactive",
        cluster_def,
        [99000.0],
        max_vms=4,
        proactive_alloc=True,
    )
    snap_def = mgr_def.step_once()
    assert snap_def["max_speed"] is False
    assert snap_def["alloc_gpu_tiers"] == ["G4", "A100"]
    assert {tier for _s, tier in cluster_def.new_requests} == {"G4", "A100"}
    assert "L4" not in {tier for _s, tier in cluster_def.new_requests}
    assert "T4" not in {tier for _s, tier in cluster_def.new_requests}
    assert "H100" not in {tier for _s, tier in cluster_def.new_requests}

    # 1) MAX SPEED mode (max_speed=True): allocates G4 -> A100 -> L4 (still excludes T4 & H100)
    cluster = FakeColabCluster(tmp_path)
    cluster.fail_new_tiers = {"G4"}  # G4 capacity shortage on tick 1; A100 & L4 available
    clock = [100000.0]
    alerts: list[dict[str, Any]] = []
    mgr = _make_manager(
        tmp_path,
        cluster,
        clock,
        max_vms=4,
        alloc_gpu_tiers="G4,L4,A100,T4",
        max_speed=True,
        proactive_alloc=True,
        alloc_notify_fn=alerts.append,
    )
    snap1 = mgr.step_once()
    assert snap1["max_speed"] is True
    assert snap1["alloc_gpu_tiers"] == ["G4", "L4", "A100"]
    assert snap1["proactive_alloc"] is True
    assert snap1["queue_counts"]["pending"] == 0
    # Never requests H100 or T4 when proactively allocating
    requested_tiers = {tier for _s, tier in cluster.new_requests}
    assert "H100" not in requested_tiers
    assert "T4" not in requested_tiers
    assert requested_tiers == {"G4", "A100", "L4"}
    # Both A100 and L4 won in the burst and were adopted (slot1=A100 first per G4->A100->L4!)
    assert len(snap1["active_slots"]) == 2
    assert mgr.slots["w15-slot1"].gpu_tier == "A100"
    assert mgr.slots["w15-slot2"].gpu_tier == "L4"
    assert mgr.slots["w15-slot1"].state == "IDLE"
    assert mgr.slots["w15-slot2"].state == "IDLE"
    assert len(alerts) == 2
    assert "A100" in alerts[0]["message"] and "IDLE" in alerts[0]["message"]
    assert "L4" in alerts[1]["message"] and "IDLE" in alerts[1]["message"]

    # Tick 2: account hits HTTP 412 cap at 2 VMs -> detects cap=2, stops hammering until reprobe
    cluster.fail_new_412_tiers = {"G4", "A100", "L4"}
    clock[0] += 20.0
    snap2 = mgr.step_once()
    assert snap2["at_account_cap"] is True
    assert snap2["detected_account_cap"] == 2
    assert len(snap2["active_slots"]) == 2
    n_reqs_at_cap = len(cluster.new_requests)

    # Tick 3 before reprobe cooldown: stays warm & idle, zero extra colab new attempts
    clock[0] += 600.0
    snap3 = mgr.step_once()
    assert len(cluster.new_requests) == n_reqs_at_cap
    assert len(snap3["active_slots"]) == 2


def test_proactive_alloc_g4_probe_and_upgrade_without_md_pending(tmp_path: Path) -> None:
    """With proactive_alloc=True, NEVER sacrifice/release L4 slots even when G4 opens; L4s stay running untouched, while G4 is capped at max_g4=1 and AF3 slots prefer L4,A100."""
    cluster = FakeColabCluster(tmp_path)
    cluster.add_vm("w15-slot1-l4", "L4", warm_af3=True)
    cluster.add_vm("w15-slot2-l4", "L4", warm_af3=True)
    clock = [110000.0]
    alerts: list[dict[str, Any]] = []
    mgr = _make_manager(
        tmp_path,
        cluster,
        clock,
        max_vms=8,
        max_g4=1,
        gpu_priority="L4,A100",
        alloc_gpu_tiers="G4,L4,A100",
        max_speed=True,
        upgrade_at_cap=True,
        proactive_alloc=True,
        h100_g4_probe_interval_s=60.0,
        upgrade_window_s=30.0,
        alloc_notify_fn=alerts.append,
    )
    mgr.at_account_cap = True
    mgr.detected_account_cap = 2
    mgr.account_cap_reprobe_at_ts = clock[0] + 1800.0

    in_dir = tmp_path / "af3_in"
    _write_dummy_af3_json(in_dir, "cand1", 80)
    pool.enqueue_job(
        mgr.queue_dir,
        pool.build_job_spec(job_id="af3_only_1", job_type="af3_validate", input_dir=in_dir, output_dir=tmp_path / "af3_out"),
    )

    cluster.fail_new_412_tiers = {"G4"}
    cluster.fail_new_tiers = {"A100", "L4"}
    mgr.observed_shortage_tiers.add("G4")
    mgr.step_once()
    # NEVER sacrifices L4 to upgrade to G4!
    assert not any(s.drain_for_upgrade or s.upgrade_window_active for s in mgr.slots.values())
    assert cluster.stop_requests == []
    assert mgr.slots["w15-slot1"].gpu_tier == "L4"
    assert mgr.slots["w15-slot2"].gpu_tier == "L4"

    # Also verify max_g4=1 + L4,A100 preference on empty slots when 1 G4 is already live:
    cl2 = FakeColabCluster(tmp_path / "c_cap1")
    cl2.add_vm("w15-slot1-g4", "G4", warm_md=True)
    mgr2 = _make_manager(
        tmp_path / "m_cap1",
        cl2,
        [111000.0],
        max_vms=3,
        max_g4=1,
        gpu_priority="L4,A100",
        md_gpu_priority="G4",
        alloc_gpu_tiers="G4,L4,A100",
        max_speed=True,
        proactive_alloc=True,
    )
    snap2 = mgr2.step_once()
    assert snap2["max_g4"] == 1
    assert snap2["live_g4_count"] == 1
    assert "G4" not in {g for _s, g in cl2.new_requests}
    assert {g for _s, g in cl2.new_requests} == {"L4", "A100"}
    assert mgr2.slots["w15-slot2"].gpu_tier == "L4"
    assert mgr2.slots["w15-slot3"].gpu_tier == "A100"


def test_notify_imessage_on_alloc_and_failure_isolation(tmp_path: Path) -> None:
    """Verify vm_allocated_alert event, ssh mac iMessage command, and exception isolation."""
    cluster = FakeColabCluster(tmp_path)
    cluster.fail_new_tiers = {"G4", "A100"}
    ssh_cmds: list[list[str]] = []

    def _runner(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        if cmd and cmd[0] == "ssh":
            ssh_cmds.append(list(cmd))
            return subprocess.CompletedProcess(cmd, 0, "", "")
        return cluster(cmd, **kwargs)

    clock = [120000.0]
    mgr = _make_manager(
        tmp_path,
        cluster,
        clock,
        max_vms=1,
        alloc_gpu_tiers="G4,A100,L4",
        max_speed=True,
        proactive_alloc=True,
        notify_imessage_on_alloc=True,
        runner=_runner,
    )
    snap = mgr.step_once()
    assert snap["notify_imessage_on_alloc"] is True
    assert len(ssh_cmds) == 1
    assert ssh_cmds[0][0] == "ssh" and "mac" in ssh_cmds[0]
    assert "imessage.py" in ssh_cmds[0][-1]
    assert "L4" in ssh_cmds[0][-1] and "w15-slot1" in ssh_cmds[0][-1]
    assert snap["last_alloc_alert"] is not None
    assert snap["last_alloc_alert"]["gpu_tier"] == "L4"
    ev_lines = [json.loads(ln) for ln in mgr.events_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert any(e["event"] == "vm_allocated_alert" and e["gpu_tier"] == "L4" for e in ev_lines)

    # Exception in alloc_notify_fn must NEVER crash step_once
    def _boom(_rec: dict[str, Any]) -> None:
        raise RuntimeError("imessage transport down")

    cluster2 = FakeColabCluster(tmp_path / "b2")
    cluster2.fail_new_tiers = {"G4", "A100"}
    mgr2 = _make_manager(
        tmp_path / "b2",
        cluster2,
        [120500.0],
        max_vms=1,
        alloc_gpu_tiers="G4,A100,L4",
        max_speed=True,
        proactive_alloc=True,
        alloc_notify_fn=_boom,
    )
    snap2 = mgr2.step_once()
    assert len(snap2["active_slots"]) == 1
    assert snap2["last_alloc_alert"]["slot_id"] == "w15-slot1"


def test_hold_new_vms_idle_and_cli_flags(tmp_path: Path) -> None:
    """With hold_new_vms_idle=True, newly grabbed VMs remain IDLE without auto-claiming pending/."""
    cluster = FakeColabCluster(tmp_path)
    cluster.fail_new_tiers = {"G4", "A100"}
    clock = [130000.0]
    alerts: list[dict[str, Any]] = []
    mgr = _make_manager(
        tmp_path,
        cluster,
        clock,
        max_vms=1,
        alloc_gpu_tiers="G4,A100,L4",
        max_speed=True,
        proactive_alloc=True,
        hold_new_vms_idle=True,
        alloc_notify_fn=alerts.append,
    )
    in_dir = tmp_path / "af3_in"
    _write_dummy_af3_json(in_dir, "cand1", 80)
    spec = pool.build_job_spec(
        job_id="af3_hold_test",
        job_type="af3_validate",
        input_dir=in_dir,
        output_dir=tmp_path / "af3_out",
    )
    pool.enqueue_job(mgr.queue_dir, spec)

    snap1 = mgr.step_once()
    assert snap1["hold_new_vms_idle"] is True
    assert mgr.slots["w15-slot1"].state == "IDLE"
    assert mgr.slots["w15-slot1"].hold_idle is True
    assert snap1["queue_counts"]["pending"] == 1
    assert snap1["queue_counts"]["running"] == 0
    assert len(alerts) == 1
    assert alerts[0]["state"] == "IDLE"
    assert alerts[0]["hold_idle"] is True
    assert "IDLE (held)" in alerts[0]["message"]

    # Subsequent tick still holds it idle instead of claiming pending/
    clock[0] += 20.0
    snap2 = mgr.step_once()
    assert mgr.slots["w15-slot1"].state == "IDLE"
    assert snap2["queue_counts"]["pending"] == 1
    assert len(cluster.job_launches) == 0

    # Verify CLI arg parser wires the new flags cleanly
    parser = pool.build_arg_parser()
    ns = parser.parse_args(["daemon", "--proactive-alloc", "--hold-new-vms-idle", "--notify-imessage-on-alloc"])
    assert ns.proactive_alloc is True
    assert ns.hold_new_vms_idle is True
    assert ns.notify_imessage_on_alloc is True
    ns_default = parser.parse_args(["daemon"])
    assert ns_default.proactive_alloc is False
    assert ns_default.hold_new_vms_idle is False
    assert ns_default.notify_imessage_on_alloc is False
    assert ns_default.notify_desktop_popup is False


def test_notify_desktop_popup_nonblocking_and_headless_safe(tmp_path: Path, monkeypatch) -> None:
    """Verify --notify-desktop-popup, popup_notify_fn, non-blocking Popen zenity launch, and headless safety."""
    # 1. CLI parser flags (--notify-desktop-popup, --max-vms 16, --account-cap-reprobe-sec 300)
    parser = pool.build_arg_parser()
    ns = parser.parse_args(
        [
            "daemon",
            "--proactive-alloc",
            "--notify-desktop-popup",
            "--max-vms",
            "16",
            "--account-cap-reprobe-sec",
            "300",
        ]
    )
    assert ns.notify_desktop_popup is True
    assert ns.notify_imessage_on_alloc is False
    assert ns.max_vms == 16
    assert ns.account_cap_reprobe_sec == pytest.approx(300.0)

    # 2. launch_desktop_popup: headless env returns False cleanly without calling Popen
    popen_calls: list[tuple[list[str], dict[str, Any]]] = []

    def _fake_popen(
        cmd: list[str],
        env: dict[str, str] | None = None,
        stdin: Any = None,
        stdout: Any = None,
        stderr: Any = None,
        start_new_session: bool = False,
        close_fds: bool = False,
    ) -> types.SimpleNamespace:
        popen_calls.append((list(cmd), {"env": dict(env or {}), "start_new_session": start_new_session, "close_fds": close_fds}))
        return types.SimpleNamespace(pid=9999, poll=lambda: 0)

    assert pool.launch_desktop_popup("Colab GPU/TPU Grabbed", "hello", env={}, popen_fn=_fake_popen) is False
    assert len(popen_calls) == 0

    # With DISPLAY=:0 and zenity available, launches non-blocking zenity popup
    ok_pop = pool.launch_desktop_popup(
        "Colab GPU/TPU Grabbed",
        "[Colab] Grabbed L4 (24GB) on w15-slot1",
        env={"DISPLAY": ":0"},
        popen_fn=_fake_popen,
        which_fn=lambda name: "/usr/bin/zenity" if name == "zenity" else None,
    )
    assert ok_pop is True
    assert len(popen_calls) == 1
    cmd0, meta0 = popen_calls[0]
    assert cmd0[0] == "/usr/bin/zenity"
    assert "--info" in cmd0
    assert "--title=Colab GPU/TPU Grabbed" in cmd0
    assert any("Grabbed L4" in a for a in cmd0)
    assert meta0["start_new_session"] is True
    assert meta0["close_fds"] is True
    assert meta0["env"]["DISPLAY"] == ":0"

    # 3. ColabPoolManager invokes popup_notify_fn without firing iMessage
    cluster = FakeColabCluster(tmp_path / "pop1")
    cluster.fail_new_tiers = {"G4", "A100"}
    ssh_cmds: list[list[str]] = []
    popups: list[dict[str, Any]] = []

    def _runner_check(
        cmd: list[str],
        text: bool = True,
        capture_output: bool = True,
        timeout: float | None = None,
        input: str | None = None,
        env: dict[str, str] | None = None,
    ):
        if cmd and cmd[0] == "ssh":
            ssh_cmds.append(list(cmd))
            return subprocess.CompletedProcess(cmd, 0, "", "")
        return cluster(cmd, text=text, capture_output=capture_output, timeout=timeout, input=input, env=env)

    mgr = _make_manager(
        tmp_path / "pop1",
        cluster,
        [130000.0],
        max_vms=1,
        alloc_gpu_tiers="G4,A100,L4",
        max_speed=True,
        proactive_alloc=True,
        notify_desktop_popup=True,
        popup_notify_fn=popups.append,
        runner=_runner_check,
    )
    snap = mgr.step_once()
    assert snap["notify_desktop_popup"] is True
    assert snap["notify_imessage_on_alloc"] is False
    assert len(ssh_cmds) == 0
    assert len(popups) == 1
    assert popups[0]["gpu_tier"] == "L4"
    assert popups[0]["slot_id"] == "w15-slot1"

    # 4. Exception in popup_notify_fn or launch_desktop_popup NEVER crashes daemon tick
    def _boom_popup(_rec: dict[str, Any]) -> None:
        raise RuntimeError("display server disconnected")

    cluster2 = FakeColabCluster(tmp_path / "pop2")
    cluster2.fail_new_tiers = {"G4", "A100"}
    mgr2 = _make_manager(
        tmp_path / "pop2",
        cluster2,
        [130500.0],
        max_vms=1,
        alloc_gpu_tiers="G4,A100,L4",
        max_speed=True,
        proactive_alloc=True,
        notify_desktop_popup=True,
        popup_notify_fn=_boom_popup,
    )
    snap2 = mgr2.step_once()
    assert len(snap2["active_slots"]) == 1

    # 5. Built-in launch_desktop_popup integration via notify_desktop_popup=True (monkeypatched Popen)
    launched_titles: list[list[str]] = []

    def _monkey_launch(title: str, text: str, *, env: Any = None, popen_fn: Any = None, which_fn: Any = None) -> bool:
        launched_titles.append([title, text])
        return True

    monkeypatch.setattr(pool, "launch_desktop_popup", _monkey_launch)
    cluster3 = FakeColabCluster(tmp_path / "pop3")
    cluster3.fail_new_tiers = {"G4", "A100"}
    mgr3 = _make_manager(
        tmp_path / "pop3",
        cluster3,
        [131000.0],
        max_vms=1,
        alloc_gpu_tiers="G4,A100,L4",
        max_speed=True,
        proactive_alloc=True,
        notify_desktop_popup=True,
    )
    mgr3.step_once()
    assert len(launched_titles) == 1
    assert launched_titles[0][0] == "Colab GPU/TPU Grabbed"
    assert "L4" in launched_titles[0][1]


def test_max_a100_and_l4_only_unlimited_reprobe_regardless_of_cap(tmp_path: Path) -> None:
    """Enforce max_g4=1, max_a100=1, and continuous L4-only reprobing regardless of learned_account_cap."""
    parser = pool.build_arg_parser()
    ns_def = parser.parse_args(["daemon"])
    assert ns_def.max_g4 == 1
    assert ns_def.max_a100 == 1
    ns_custom = parser.parse_args(["daemon", "--max-g4", "1", "--max-a100", "1", "--account-cap-reprobe-sec", "120"])
    assert ns_custom.max_a100 == 1
    assert ns_custom.account_cap_reprobe_sec == pytest.approx(120.0)

    cluster = FakeColabCluster(tmp_path)
    cluster.add_vm("w15-slot1-g4", "G4", warm_md=True)
    cluster.add_vm("w15-slot11-a100", "A100", warm_af3=True)
    cluster.add_vm("w15-slot10-l4", "L4", warm_af3=True)
    cluster.add_vm("w15-slot12-l4", "L4", warm_af3=True)

    clock = [140000.0]
    mgr = _make_manager(
        tmp_path,
        cluster,
        clock,
        max_vms=16,
        max_g4=1,
        max_a100=1,
        gpu_priority="L4,A100",
        md_gpu_priority="G4",
        alloc_gpu_tiers="G4,L4,A100",
        max_speed=True,
        proactive_alloc=True,
        upgrade_at_cap=True,
        account_cap_reprobe_s=120.0,
    )
    # 1) Hit HTTP 412 at 4 VMs -> learns detected_account_cap=4, probes ONLY L4 (never G4 or 2nd A100!)
    cluster.fail_new_412_tiers = {"G4", "L4", "A100"}
    snap1 = mgr.step_once()
    assert snap1["max_g4"] == 1
    assert snap1["live_g4_count"] == 1
    assert snap1["max_a100"] == 1
    assert snap1["live_a100_count"] == 1
    assert snap1["at_account_cap"] is True
    assert snap1["detected_account_cap"] == 4
    assert [g for _s, g in cluster.new_requests] == ["L4"]

    # 2) During reprobe cooldown (+60s < 120s): zero spam
    clock[0] += 60.0
    mgr.step_once()
    assert len(cluster.new_requests) == 1

    # 3) At reprobe interval (+125s >= 120s, even though < 300s default backoff): probes L4 again!
    clock[0] += 65.0
    snap3 = mgr.step_once()
    assert len(cluster.new_requests) == 2
    assert cluster.new_requests[-1][1] == "L4"
    assert snap3["at_account_cap"] is True
    assert snap3["detected_account_cap"] == 4

    # 4) Next reprobe (+125s) when L4 cap lifts -> grabs 5th VM as L4 & clears at_account_cap!
    cluster.fail_new_412_tiers.clear()
    clock[0] += 125.0
    snap4 = mgr.step_once()
    assert len(cluster.new_requests) == 3
    assert cluster.new_requests[-1][1] == "L4"
    assert snap4["at_account_cap"] is False
    assert snap4["detected_account_cap"] is None
    assert len(snap4["active_slots"]) == 5
    assert snap4["live_a100_count"] == 1
    assert snap4["live_g4_count"] == 1
    l4_slots = [s for s in snap4["active_slots"] if s["gpu_tier"] == "L4"]
    assert len(l4_slots) == 3


def test_cleanup_timeout_after_download_does_not_requeue(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Timeout during post-extract CLEAN_JOB_OK must log a warning and still mark the job done."""
    cluster = FakeColabCluster(tmp_path)
    cluster.add_vm("w15-slot1", "A100", warm_af3=True, warm_md=True)
    clock = [100000.0]
    mgr = _make_manager(
        tmp_path,
        cluster,
        clock,
        max_slots=1,
        gpu_priority="A100,L4",
        alloc_gpu_tiers="A100",
        parallel_alloc=False,
    )
    in_dir = tmp_path / "af3_in"
    _write_dummy_af3_json(in_dir, "cand1", 80)
    out_dir = tmp_path / "af3_out"
    spec = pool.build_job_spec(
        job_id="cleanup_timeout_job",
        job_type="af3_validate",
        input_dir=in_dir,
        output_dir=out_dir,
        skip_precheck=True,
    )
    pool.enqueue_job(mgr.queue_dir, spec)

    mgr.step_once()
    assert mgr.slots["w15-slot1"].current_job_id == "cleanup_timeout_job"

    cluster.finish_detached("w15-slot1", "/content/pool_jobs/cleanup_timeout_job", rc=0)

    orig_exec_py = mgr._exec_py

    def _timeout_on_cleanup(slot_name: str, py_code: str, *, timeout_s: float = 30.0):
        if "CLEAN_JOB_OK" in py_code:
            raise subprocess.TimeoutExpired(cmd=["colab", "exec"], timeout=timeout_s + 15.0)
        return orig_exec_py(slot_name, py_code, timeout_s=timeout_s)

    monkeypatch.setattr(mgr, "_exec_py", _timeout_on_cleanup)
    clock[0] += 25.0
    snap = mgr.step_once()

    assert snap["queue_counts"]["done"] == 1
    assert snap["queue_counts"]["pending"] == 0
    assert snap["queue_counts"]["running"] == 0
    assert (out_dir / "cleanup_timeout_job_summary.json").is_file()
    assert (mgr.queue_dir / "done" / "cleanup_timeout_job.json").is_file()


def test_drain_mode_finishes_running_downloads_and_releases_without_new_alloc_or_dispatch(
    tmp_path: Path,
) -> None:
    """In --drain mode, running VMs finish & download cleanly, then release immediately; 0 new jobs or VMs start."""
    parsed = pool.build_arg_parser().parse_args(["daemon", "--drain"])
    assert parsed.drain is True
    parsed_default = pool.build_arg_parser().parse_args(["daemon"])
    assert parsed_default.drain is False

    cluster = FakeColabCluster(tmp_path)
    cluster.add_vm("w15-slot1", "A100", warm_af3=True, warm_md=True)
    cluster.add_vm("w15-slot2", "L4", warm_af3=True)
    clock = [200000.0]

    # Phase 1: normal manager (max_slots=2) dispatches 2 running jobs and leaves 1 pending job.
    mgr_pre = _make_manager(
        tmp_path,
        cluster,
        clock,
        max_slots=2,
        gpu_priority="L4,A100",
        alloc_gpu_tiers="A100,L4",
        parallel_alloc=False,
    )
    for idx in range(1, 4):
        in_dir = tmp_path / f"af3_in_{idx}"
        _write_dummy_af3_json(in_dir, f"cand{idx}", 80)
        out_dir = tmp_path / f"af3_out_{idx}"
        spec = pool.build_job_spec(
            job_id=f"drain_job_{idx}",
            job_type="af3_validate",
            input_dir=in_dir,
            output_dir=out_dir,
            priority="high" if idx <= 2 else "normal",
            skip_precheck=True,
        )
        pool.enqueue_job(mgr_pre.queue_dir, spec)

    mgr_pre.step_once()
    assert mgr_pre.slots["w15-slot1"].state == "RUNNING"
    assert mgr_pre.slots["w15-slot2"].state == "RUNNING"
    j_slot1 = mgr_pre.slots["w15-slot1"].current_job_id
    j_slot2 = mgr_pre.slots["w15-slot2"].current_job_id
    assert j_slot1 is not None and j_slot2 is not None
    cluster.new_requests.clear()

    # Phase 2: restart manager with drain=True (even with proactive_alloc=True & upgrade_at_cap=True!).
    mgr = _make_manager(
        tmp_path,
        cluster,
        clock,
        max_slots=4,
        gpu_priority="L4,A100",
        alloc_gpu_tiers="A100,L4",
        parallel_alloc=False,
        proactive_alloc=True,
        upgrade_at_cap=True,
        drain=True,
    )
    clock[0] += 20.0
    snap1 = mgr.step_once()
    assert snap1["drain"] is True
    assert snap1["keep_alive"] is False
    assert snap1["queue_counts"]["running"] == 2
    assert snap1["queue_counts"]["pending"] == 1
    assert len(snap1["active_slots"]) == 2
    assert cluster.new_requests == []
    assert cluster.stop_requests == []

    # Finish slot2's running job -> must download, mark done, immediately stop w15-slot2, and leave pending untouched!
    cluster.finish_detached("w15-slot2", f"/content/pool_jobs/{j_slot2}", rc=0)
    clock[0] += 20.0
    snap2 = mgr.step_once()
    assert snap2["queue_counts"]["done"] == 1
    assert snap2["queue_counts"]["running"] == 1
    assert snap2["queue_counts"]["pending"] == 1
    assert (tmp_path / f"af3_out_{j_slot2.rsplit('_', 1)[-1]}" / f"{j_slot2}.json").exists() or (
        tmp_path / f"af3_out_{j_slot2.rsplit('_', 1)[-1]}" / f"{j_slot2}_results.tar.gz"
    ).exists()
    assert cluster.stop_requests == ["w15-slot2"]
    assert "w15-slot2" not in cluster.live_vms
    assert mgr.slots["w15-slot2"].state == "EMPTY"
    assert mgr.slots["w15-slot1"].state == "RUNNING"
    assert cluster.new_requests == []

    # Finish slot1's running job -> downloads, marks done, immediately stops w15-slot1 -> 0 live VMs remain!
    cluster.finish_detached("w15-slot1", f"/content/pool_jobs/{j_slot1}", rc=0)
    clock[0] += 20.0
    snap3 = mgr.step_once()
    assert snap3["queue_counts"]["done"] == 2
    assert snap3["queue_counts"]["running"] == 0
    assert snap3["queue_counts"]["pending"] == 1
    assert snap3["active_slots"] == []
    assert cluster.stop_requests == ["w15-slot2", "w15-slot1"]
    assert cluster.live_vms == {}
    assert cluster.new_requests == []


def test_default_mode_g4_a100_only_rejects_l4_t4_h100(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Default mode (2026-12-03 directive): ONLY G4 and A100 may be allocated; L4, T4, and H100 are excluded."""
    monkeypatch.delenv(pool.MAX_SPEED_ENV_VAR, raising=False)

    assert pool.parse_alloc_gpu_tiers(None) == ["G4", "A100"]
    assert pool.parse_alloc_gpu_tiers("G4,A100,L4,T4,H100") == ["G4", "A100"]
    for disallowed in ("L4", "T4", "H100", "L4,T4"):
        with pytest.raises(ValueError):
            pool.parse_alloc_gpu_tiers(disallowed)

    # Even if legacy --alloc-gpu-tiers G4,L4,A100 is passed without --max-speed, L4 is stripped!
    cluster = FakeColabCluster(tmp_path / "c_def")
    clock = [300000.0]
    mgr = _make_manager(
        tmp_path / "m_def",
        cluster,
        clock,
        max_vms=4,
        max_g4=1,
        max_a100=1,
        alloc_gpu_tiers="G4,L4,A100",
    )
    assert mgr._is_max_speed_active() is False
    assert mgr.alloc_gpu_tiers == ["G4", "A100"]

    in_dir = tmp_path / "in_def"
    _write_dummy_af3_json(in_dir, "cand1", 400)
    cif = tmp_path / "md.cif"
    cif.write_text("data_mock\n#\n", encoding="utf-8")
    md_af3 = _write_dummy_af3_json(tmp_path / "md_in_def", "md1", 400)

    # Enqueue MD + AF3 (explicit L4,A100) + RFD4 (default L4,A100) -> only G4 & A100 allocated!
    pool.enqueue_job(mgr.queue_dir, pool.build_job_spec(job_id="def_md", job_type="md", priority="high", input_struct=cif, af3_json=md_af3, output_dir=tmp_path / "o_md"))
    pool.enqueue_job(mgr.queue_dir, pool.build_job_spec(job_id="def_af3_1", job_type="af3_validate", priority="high", gpu_waterfall="A100,L4", input_dir=in_dir, output_dir=tmp_path / "o_af3_1"))
    pool.enqueue_job(mgr.queue_dir, pool.build_job_spec(job_id="def_af3_2", job_type="af3_validate", priority="normal", gpu_waterfall="A100,L4", input_dir=in_dir, output_dir=tmp_path / "o_af3_2"))
    pool.enqueue_job(mgr.queue_dir, pool.build_job_spec(job_id="def_rfd4", job_type="rfd4", priority="normal", input_dir=in_dir, output_dir=tmp_path / "o_rfd4"))

    snap = mgr.step_once()
    assert snap["max_speed"] is False
    assert snap["alloc_gpu_tiers"] == ["G4", "A100"]
    assert "max_speed=False" in pool.format_status_human(snap)
    assert {g for _s, g in cluster.new_requests} == {"G4", "A100"}
    assert "L4" not in {g for _s, g in cluster.new_requests}
    assert "T4" not in {g for _s, g in cluster.new_requests}
    assert "H100" not in {g for _s, g in cluster.new_requests}
    assert mgr.live_vms_tiers() if hasattr(mgr, "live_vms_tiers") else True
    assert {s["gpu_tier"] for s in snap["active_slots"]} == {"G4", "A100"}

    # Next tick with max_g4=1 & max_a100=1 reached and af3_2 + rfd4 still pending -> ZERO L4/T4/H100 allocations!
    cluster.new_requests.clear()
    clock[0] += 20.0
    mgr.step_once()
    assert cluster.new_requests == []


def test_max_speed_mode_cli_env_flag_and_state_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """MAX SPEED mode (--max-speed, COLAB_MAX_SPEED=1, max_speed.flag, pool_state.json) enables G4 -> A100 -> L4 (still rejects T4/H100)."""
    monkeypatch.delenv(pool.MAX_SPEED_ENV_VAR, raising=False)

    # 1) parse_alloc_gpu_tiers & parse_max_speed_env
    assert pool.parse_max_speed_env({}) is False
    assert pool.parse_max_speed_env({pool.MAX_SPEED_ENV_VAR: "0"}) is False
    for truthy in ("1", "true", "TRUE", "yes", "on"):
        assert pool.parse_max_speed_env({pool.MAX_SPEED_ENV_VAR: truthy}) is True
    assert pool.parse_alloc_gpu_tiers(None, max_speed=True) == ["G4", "A100", "L4"]
    assert pool.parse_alloc_gpu_tiers("G4,A100,L4,T4,H100", max_speed=True) == ["G4", "A100", "L4"]
    with pytest.raises(ValueError):
        pool.parse_alloc_gpu_tiers("T4,H100", max_speed=True)

    # 2) CLI --max-speed / --no-max-speed + COLAB_MAX_SPEED=1 precedence
    ap = pool.build_arg_parser()
    assert ap.parse_args(["daemon"]).max_speed is None
    assert ap.parse_args(["daemon", "--max-speed"]).max_speed is True
    assert ap.parse_args(["daemon", "--no-max-speed"]).max_speed is False

    # Env var enables MAX SPEED when max_speed=None, while explicit max_speed=False (--no-max-speed) overrides env!
    monkeypatch.setenv(pool.MAX_SPEED_ENV_VAR, "1")
    cluster_env = FakeColabCluster(tmp_path / "c_env")
    mgr_env = _make_manager(tmp_path / "m_env", cluster_env, [310000.0], max_vms=2)
    assert mgr_env._is_max_speed_active() is True
    assert mgr_env.alloc_gpu_tiers == ["G4", "A100", "L4"]

    mgr_no = _make_manager(tmp_path / "m_no", FakeColabCluster(tmp_path / "c_no"), [310000.0], max_speed=False)
    assert mgr_no._is_max_speed_active() is False
    assert mgr_no.alloc_gpu_tiers == ["G4", "A100"]
    monkeypatch.delenv(pool.MAX_SPEED_ENV_VAR, raising=False)

    # 3) MAX SPEED waterfall priority is strictly G4 -> A100 -> L4 (still excludes T4 & H100!)
    cluster_ms = FakeColabCluster(tmp_path / "c_ms")
    cluster_ms.add_vm("w15-slot1", "G4", warm_md=True)
    mgr_ms = _make_manager(
        tmp_path / "m_ms",
        cluster_ms,
        [320000.0],
        max_vms=3,
        max_g4=1,
        max_a100=1,
        max_speed=True,
        proactive_alloc=True,
    )
    snap_ms = mgr_ms.step_once()
    assert snap_ms["max_speed"] is True
    assert snap_ms["alloc_gpu_tiers"] == ["G4", "A100", "L4"]
    assert mgr_ms.slots["w15-slot2"].gpu_tier == "A100"
    assert mgr_ms.slots["w15-slot3"].gpu_tier == "L4"
    assert "T4" not in {g for _s, g in cluster_ms.new_requests}
    assert "H100" not in {g for _s, g in cluster_ms.new_requests}

    # Restarting WITHOUT --max-speed must NOT keep MAX SPEED sticky from pool_state.json
    mgr_restarted = _make_manager(tmp_path / "m_ms", cluster_ms, [320020.0], max_vms=3)
    assert mgr_restarted._is_max_speed_active() is False
    assert mgr_restarted.alloc_gpu_tiers == ["G4", "A100"]

    # 4) Dynamic max_speed.flag file & pool_state.json override toggle L4 dynamically
    mgr_restarted.max_speed_flag_file.write_text("1\n", encoding="utf-8")
    assert mgr_restarted._is_max_speed_active() is True
    assert mgr_restarted.alloc_gpu_tiers == ["G4", "A100", "L4"]
    mgr_restarted.max_speed_flag_file.unlink()
    assert mgr_restarted._is_max_speed_active() is False
    assert mgr_restarted.alloc_gpu_tiers == ["G4", "A100"]

    state_payload = json.loads(mgr_restarted.state_file.read_text(encoding="utf-8"))
    state_payload["max_speed"] = True
    mgr_restarted.state_file.write_text(json.dumps(state_payload), encoding="utf-8")
    assert mgr_restarted._is_max_speed_active() is True
    assert mgr_restarted.alloc_gpu_tiers == ["G4", "A100", "L4"]
    mgr_restarted.step_once()
    assert mgr_restarted._is_max_speed_active() is True

    # 5) CLI `daemon --max-speed --once` end-to-end with mocked subprocess
    cluster_cli = FakeColabCluster(tmp_path / "c_cli")
    cluster_cli.fail_new_tiers = {"G4", "A100"}
    monkeypatch.setattr(subprocess, "run", cluster_cli)
    monkeypatch.setattr(pool.subprocess, "run", cluster_cli)
    q_cli = tmp_path / "q_cli"
    in_cli = tmp_path / "in_cli"
    _write_dummy_af3_json(in_cli, "cli1", 300)
    pool.enqueue_job(q_cli, pool.build_job_spec(job_id="cli_af3", job_type="af3_validate", input_dir=in_cli, output_dir=tmp_path / "o_cli"))
    rc = pool.main([
        "daemon", "--once", "--max-speed",
        "--queue-dir", str(q_cli),
        "--cu-ledger-json", str(tmp_path / "cli_ledger.json"),
        "--colab-bin", str(tmp_path / "fake_colab_cli"),
        "--colab-config", str(tmp_path / "cli_cfg.json"),
        "--no-gdrive-cache",
    ])
    assert rc == 0
    cli_snap = json.loads(capsys.readouterr().out)
    assert cli_snap["max_speed"] is True
    assert cli_snap["alloc_gpu_tiers"] == ["G4", "A100", "L4"]
    assert {g for _s, g in cluster_cli.new_requests} == {"A100", "L4"}
    assert "T4" not in {g for _s, g in cluster_cli.new_requests}
    assert "H100" not in {g for _s, g in cluster_cli.new_requests}









