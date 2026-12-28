"""CPU-only mocked unit tests for automatic OpenMM MD early-fail circuit breaker."""
from __future__ import annotations

import json
import sys
import tarfile
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "glyco_binders" / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import colab_md_worker as mdw  # noqa: E402
import colab_pool_manager as cpm  # noqa: E402
import run_wave12_explicit_md_filter as w12md  # noqa: E402
import run_wave14d_stage3_trimer_md as s3md  # noqa: E402


def _make_fake_trimer_topology(triangle_side_A: float = 10.5) -> tuple[Any, np.ndarray, np.ndarray]:
    """Build a minimal 3-chain binder (B,C,D) + target (A) + 3 Gal (N,O,P) topology & Frame-0 coords (Å)."""
    atoms: list[Any] = []
    coords: list[list[float]] = []

    def _add(cid: str, rid: int, rn: str, an: str, el: str, xyz: list[float]) -> None:
        idx = len(atoms)
        atoms.append(
            types.SimpleNamespace(
                index=idx,
                name=an,
                element=types.SimpleNamespace(symbol=el),
                residue=types.SimpleNamespace(name=rn, id=str(rid), chain=types.SimpleNamespace(id=cid)),
            )
        )
        coords.append(list(xyz))

    # Target chain A (far from binder pockets)
    _add("A", 51, "NLN", "CA", "C", [0.0, 0.0, 0.0])

    # Three binder chains B, C, D arranged in an equilateral triangle (default 10.5 A coiled-coil bundle)
    s = float(triangle_side_A)
    chain_bases = {
        "B": np.array([20.0, 20.0, 0.0]),
        "C": np.array([20.0 + 0.5 * s, 20.0 + 0.5 * np.sqrt(3.0) * s, 0.0]),
        "D": np.array([20.0 + s, 20.0, 0.0]),
    }
    pocket_dirs = {
        "B": np.array([0.5, -0.8660254, 0.0]),
        "C": np.array([0.5, 0.8660254, 0.0]),
        "D": np.array([0.8660254, -0.5, 0.0]),
    }
    gal_map = {"B": "N", "C": "O", "D": "P"}
    for bch, base in chain_bases.items():
        u = pocket_dirs[bch]
        ortho = np.array([-u[1], u[0], 0.0])
        _add(bch, 1, "ALA", "CA", "C", (base + np.array([0.0, 0.0, -10.0])).tolist())
        _add(bch, 2, "ALA", "CA", "C", (base + np.array([0.0, 0.0, -5.0])).tolist())
        _add(bch, 56, "TRP", "CA", "C", base.tolist())
        _add(bch, 56, "TRP", "NE1", "N", (base + 1.5 * u).tolist())
        _add(bch, 56, "TRP", "CZ2", "C", (base + 2.5 * u + 0.5 * ortho).tolist())
        _add(bch, 80, "ASN", "ND2", "N", (base + 3.5 * u + np.array([0.0, 0.0, 1.0])).tolist())
        # Terminal Gal 0LB bound ~3.4 A from TRP56
        gch = gal_map[bch]
        _add(gch, 1, "0LB", "C1", "C", (base + 5.8 * u).tolist())
        _add(gch, 1, "0LB", "O4", "O", (base + 5.9 * u + 0.5 * ortho).tolist())

    topo = types.SimpleNamespace(
        atoms=lambda: list(atoms),
        getNumAtoms=lambda: len(atoms),
    )
    return topo, np.asarray(coords, dtype=np.float64), np.array([160.0, 120.0, 120.0], dtype=np.float64)


def _gal_indices_by_chain(topo: Any) -> dict[str, list[int]]:
    out: dict[str, list[int]] = {}
    for a in topo.atoms():
        if a.residue.chain.id in ("N", "O", "P"):
            out.setdefault(a.residue.chain.id, []).append(a.index)
    return out


def _chain_indices(topo: Any, cid: str) -> list[int]:
    return [a.index for a in topo.atoms() if a.residue.chain.id == cid]


def test_healthy_md_continues_and_tolerates_transient_breathing() -> None:
    topo, pos0, box = _make_fake_trimer_topology()
    mon = w12md.MDEarlyStopMonitor(
        topology=topo,
        target_chain="A",
        binder_chains=("B", "C", "D"),
        glycan_cids=("N", "O", "P"),
    )
    mon.initialize_reference(pos0, box)
    g_idxs = _gal_indices_by_chain(topo)

    # 5 ns: mild breathing (13.0 A on Gal N, still < 15.0 A extreme cutoff, only 1 strike) -> must NOT abort
    pos_5 = pos0.copy()
    pos_5[g_idxs["N"]] += np.array([11.0, 0.0, 0.0])  # ~13.3 A from pocket
    ev5 = mon.evaluate(sim_ns=5.0, step=100, pos_A=pos_5, box_A=box, potential_energy_kj_mol=-1.5e6)
    assert ev5["triggered"] is False
    assert ev5["metrics"]["gal_arms"]["N:0LB1->B"]["consec_fail"] == 1

    # 10, 15, 20 ns: Gal N recovers back into pocket; stalk breathes by +3 A -> continues cleanly
    for ns in (10.0, 15.0, 20.0):
        pos_ok = pos0.copy()
        pos_ok[_chain_indices(topo, "C")] += np.array([0.0, 3.0, 0.0])
        pos_ok[g_idxs["O"]] += np.array([0.0, 3.0, 0.0])
        ev = mon.evaluate(sim_ns=ns, step=int(ns * 100), pos_A=pos_ok, box_A=box, potential_energy_kj_mol=-1.5e6)
        assert ev["triggered"] is False, f"Unexpected early stop at {ns} ns: {ev}"


def test_dissociated_gal_triggers_early_stop_two_strikes_and_extreme() -> None:
    topo, pos0, box = _make_fake_trimer_topology()
    g_idxs = _gal_indices_by_chain(topo)

    # Case 1: > 12 A drift for 2 consecutive checkpoints -> triggers at checkpoint #2 (10 ns)
    mon1 = w12md.MDEarlyStopMonitor(
        topology=topo,
        target_chain="A",
        binder_chains=("B", "C", "D"),
        glycan_cids=("N", "O", "P"),
    )
    mon1.initialize_reference(pos0, box)
    pos_drift13 = pos0.copy()
    pos_drift13[g_idxs["O"]] += np.array([11.5, 0.0, 0.0])  # ~13.8 A from pocket, 0 contacts < 5 A
    ev1 = mon1.evaluate(sim_ns=5.0, step=500, pos_A=pos_drift13, box_A=box, potential_energy_kj_mol=-1.5e6)
    assert ev1["triggered"] is False
    ev2 = mon1.evaluate(sim_ns=10.0, step=1000, pos_A=pos_drift13, box_A=box, potential_energy_kj_mol=-1.5e6)
    assert ev2["triggered"] is True
    assert "gal_persistent_loss:O:0LB1->C" in str(ev2["reason"])

    # Case 2: > 15 A drift at single checkpoint >= 5 ns -> immediate early stop
    mon2 = w12md.MDEarlyStopMonitor(
        topology=topo,
        target_chain="A",
        binder_chains=("B", "C", "D"),
        glycan_cids=("N", "O", "P"),
    )
    mon2.initialize_reference(pos0, box)
    pos_drift18 = pos0.copy()
    pos_drift18[g_idxs["P"]] += np.array([18.0, 0.0, 0.0])
    ev_ext = mon2.evaluate(sim_ns=5.0, step=500, pos_A=pos_drift18, box_A=box, potential_energy_kj_mol=-1.5e6)
    assert ev_ext["triggered"] is True
    assert "gal_extreme_dissociation:P:0LB1->D" in str(ev_ext["reason"])


def test_splayed_stalk_and_nan_instability_trigger_early_stop() -> None:
    topo, pos0, box = _make_fake_trimer_topology()
    g_idxs = _gal_indices_by_chain(topo)

    # Splay chain D (and its bound Gal P so Gal stays bound to D while trimer bundle dissociates > 10 A)
    mon = w12md.MDEarlyStopMonitor(
        topology=topo,
        target_chain="A",
        binder_chains=("B", "C", "D"),
        glycan_cids=("N", "O", "P"),
    )
    mon.initialize_reference(pos0, box)
    pos_splay = pos0.copy()
    shift = np.array([14.0, 0.0, 0.0])
    pos_splay[_chain_indices(topo, "D")] += shift
    pos_splay[g_idxs["P"]] += shift
    ev = mon.evaluate(sim_ns=5.0, step=500, pos_A=pos_splay, box_A=box, potential_energy_kj_mol=-1.5e6)
    assert ev["triggered"] is True
    assert "trimer_stalk_dissociation" in str(ev["reason"])
    assert ev["metrics"]["stalk"]["max_splay_delta_A"] > 10.0

    # NaN instability check
    mon_nan = w12md.MDEarlyStopMonitor(
        topology=topo,
        target_chain="A",
        binder_chains=("B", "C", "D"),
        glycan_cids=("N", "O", "P"),
    )
    mon_nan.initialize_reference(pos0, box)
    pos_nan = pos0.copy()
    pos_nan[0, 0] = float("nan")
    ev_nan = mon_nan.evaluate(sim_ns=5.0, step=500, pos_A=pos_nan, box_A=box)
    assert ev_nan["triggered"] is True
    assert ev_nan["reason"] == "simulation_instability_nan_positions"


def _install_mock_openmm_with_drift(
    monkeypatch: pytest.MonkeyPatch,
    *,
    topo: Any,
    pos0: np.ndarray,
    drift_after_step: int | None = None,
    drift_chain: str = "N",
    drift_vec: np.ndarray | None = None,
) -> dict[str, int]:
    """Install mocked OpenMM modules whose state drifts after `drift_after_step`."""
    stats = {"steps_executed": 0, "step_calls": 0}

    class _FakeUnitVal:
        def __init__(self, v: Any) -> None:
            self._v = v

        def value_in_unit(self, _u: Any) -> Any:
            return self._v

        def __mul__(self, _other: Any) -> _FakeUnitVal:
            return self

        def __rmul__(self, _other: Any) -> _FakeUnitVal:
            return self

        def __truediv__(self, _other: Any) -> _FakeUnitVal:
            return self

        def __rtruediv__(self, _other: Any) -> _FakeUnitVal:
            return self

    fake_unit = types.ModuleType("openmm.unit")
    for nm in ("nanometer", "angstrom", "picosecond", "femtosecond", "kelvin", "atmosphere", "dalton", "amu", "kilojoule_per_mole"):
        setattr(fake_unit, nm, _FakeUnitVal(1.0))

    class _FakeState:
        def __init__(self, step_count: int) -> None:
            self._step = step_count

        def getStepCount(self) -> int:
            return self._step

        def getPositions(self, asNumpy: bool = False) -> _FakeUnitVal:  # noqa: N803
            pts = pos0.copy()
            if drift_after_step is not None and self._step >= drift_after_step and drift_vec is not None:
                idxs = [a.index for a in topo.atoms() if a.residue.chain.id == drift_chain]
                pts[idxs] += drift_vec
            return _FakeUnitVal(pts if asNumpy else pts.tolist())

        def getPeriodicBoxVectors(self, asNumpy: bool = False) -> _FakeUnitVal:  # noqa: N803
            mat = np.diag([160.0, 120.0, 120.0])
            return _FakeUnitVal(mat if asNumpy else mat.tolist())

        def getPeriodicBoxVolume(self) -> _FakeUnitVal:
            return _FakeUnitVal(160.0 * 120.0 * 120.0 * 1e-3)

        def getKineticEnergy(self) -> _FakeUnitVal:
            return _FakeUnitVal(100.0)

        def getPotentialEnergy(self) -> _FakeUnitVal:
            return _FakeUnitVal(-1.5e6)

    class _FakeContext:
        def __init__(self) -> None:
            self.step_count = 0

        def setPositions(self, _p: Any) -> None:
            pass

        def setParameter(self, _k: str, _v: float) -> None:
            pass

        def setVelocitiesToTemperature(self, _t: Any, _s: int) -> None:
            pass

        def getState(self, **_kw: Any) -> _FakeState:
            return _FakeState(self.step_count)

    class _FakeSimulation:
        def __init__(self, topology: Any, system: Any, integrator: Any, platform: Any, props: Any = None) -> None:
            self.topology = topology
            self.system = system
            self.context = _FakeContext()
            self.reporters: list[Any] = []
            self.currentStep = 0

        def minimizeEnergy(self, maxIterations: int = 1000) -> None:  # noqa: N803
            pass

        def step(self, n: int) -> None:
            stats["step_calls"] += 1
            stats["steps_executed"] += int(n)
            self.currentStep += int(n)
            self.context.step_count = self.currentStep

        def saveCheckpoint(self, path: str) -> None:
            Path(path).write_bytes(b"CHK")

        def saveState(self, path: str) -> None:
            Path(path).write_text("<State/>\n", encoding="utf-8")

    class _FakeSystem:
        def addForce(self, *_a: Any) -> None:
            pass

        def getNumParticles(self) -> int:
            return len(pos0)

        def getParticleMass(self, _i: int) -> _FakeUnitVal:
            return _FakeUnitVal(12.0)

        def getNumConstraints(self) -> int:
            return 0

        def getNumForces(self) -> int:
            return 0

    class _DummyReporter:
        def __init__(self, *_a: Any, **_kw: Any) -> None:
            pass

    class _FakePDBFile:
        @staticmethod
        def writeFile(_topo: Any, _pos: Any, fh: Any, keepIds: bool = True) -> None:  # noqa: N803
            fh.write("END\n")

    fake_app = types.ModuleType("openmm.app")
    fake_app.PME = "PME"
    fake_app.HBonds = "HBonds"
    fake_app.Simulation = _FakeSimulation
    fake_app.CheckpointReporter = _DummyReporter
    fake_app.StateDataReporter = _DummyReporter
    fake_app.DCDReporter = _DummyReporter
    fake_app.PDBFile = _FakePDBFile

    class _FakeForce:
        def addGlobalParameter(self, *_a: Any) -> None:
            pass

        def addPerParticleParameter(self, *_a: Any) -> None:
            pass

        def addParticle(self, *_a: Any) -> None:
            pass

        def setRandomNumberSeed(self, *_a: Any) -> None:
            pass

    fake_openmm = types.ModuleType("openmm")
    fake_openmm.app = fake_app
    fake_openmm.unit = fake_unit
    fake_openmm.CustomExternalForce = lambda *_a: _FakeForce()
    fake_openmm.MonteCarloBarostat = lambda *_a: _FakeForce()
    fake_openmm.LangevinMiddleIntegrator = lambda *_a: _FakeForce()
    fake_openmm.Platform = types.SimpleNamespace(
        getNumPlatforms=lambda: 1,
        getPlatform=lambda _i: types.SimpleNamespace(getName=lambda: "CUDA"),
        getPlatformByName=lambda name: types.SimpleNamespace(getName=lambda: name),
    )

    monkeypatch.setitem(sys.modules, "openmm", fake_openmm)
    monkeypatch.setitem(sys.modules, "openmm.app", fake_app)
    monkeypatch.setitem(sys.modules, "openmm.unit", fake_unit)
    monkeypatch.setattr(s3md, "verify_pdb_glycosidic_bonds", lambda *_a, **_kw: {"covalent_ok": True})
    monkeypatch.setattr(
        s3md,
        "pca_align_pdb",
        lambda in_p, out_p, padding_nm=1.0: (
            out_p.write_text(in_p.read_text(encoding="utf-8"), encoding="utf-8"),
            {"box_nm": [16.0, 12.0, 12.0], "box_A": [160.0, 120.0, 120.0]},
        )[1],
    )
    fake_modeller = types.SimpleNamespace(
        topology=topo,
        positions=_FakeUnitVal(pos0 * 0.1),
    )
    fake_ff = types.SimpleNamespace(createSystem=lambda *_a, **_kw: _FakeSystem())
    monkeypatch.setattr(
        s3md,
        "build_trimer_openmm_solvated",
        lambda *_a, **_kw: (fake_modeller, fake_ff, {"total_solvated_atoms": len(pos0), "box_nm": [16.0, 12.0, 12.0]}),
    )
    return stats


def test_run_openmm_trimer_arm_early_stops_at_5ns_out_of_50ns(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    topo, pos0, _box = _make_fake_trimer_topology()
    # 5 ns at 3.0 fs = 1,666,667 steps; 50 ns = 16,666,667 steps
    stats = _install_mock_openmm_with_drift(
        monkeypatch,
        topo=topo,
        pos0=pos0,
        drift_after_step=1_666_667,
        drift_chain="N",
        drift_vec=np.array([20.0, 0.0, 0.0]),
    )
    raw_pdb = tmp_path / "raw.pdb"
    raw_pdb.write_text("ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00           C\nEND\n", encoding="utf-8")
    arm_dir = tmp_path / "arm_early"

    res = s3md.run_openmm_trimer_arm(
        arm_name="pos_n624_a3g3f",
        raw_pdb=raw_pdb,
        prep_meta={},
        arm_dir=arm_dir,
        binder_chains=("B", "C", "D"),
        target_chain="A",
        duration_ns=50.0,
        save_interval_ps=100.0,
        platform_req="CUDA",
        checkpoint_every_ns=2.5,
        early_stop=True,
        early_stop_check_ns=5.0,
    )
    assert res["early_stopped"] is True
    assert res["duration_ns"] == pytest.approx(5.0, abs=0.05)
    assert stats["steps_executed"] < 2_500_000  # Stopped near 5 ns, NOT 50 ns (16.67M)
    es_file = arm_dir / "early_stop.json"
    assert es_file.exists()
    es_data = json.loads(es_file.read_text(encoding="utf-8"))
    assert es_data["early_stopped"] is True
    assert es_data["ns_elapsed"] == pytest.approx(5.0, abs=0.05)
    assert "gal_extreme_dissociation:N:0LB1->B" in es_data["reason"]
    assert Path(res["traj_pdb"]).exists()
    assert Path(res["traj_pdb"]).read_text(encoding="utf-8").count("MODEL ") >= 2


def test_colab_pool_manager_marks_early_stop_done_without_retry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    qdir = tmp_path / "pool_queue"
    cpm.init_queue_dirs(qdir)
    out_dir = tmp_path / "md_out"
    in_cif = tmp_path / "in.cif"
    in_cif.write_text("data_x\n#\n", encoding="utf-8")
    af3_json = tmp_path / "in.json"
    af3_json.write_text('{"name":"test","bondedAtomPairs":[]}\n', encoding="utf-8")

    spec = cpm.build_job_spec(
        job_id="md_early_test",
        job_type="md",
        output_dir=out_dir,
        priority="high",
        input_struct=in_cif,
        af3_json=af3_json,
        md_params={"md_mode": "wave15_complex", "duration_ns": 50.0, "early_stop": True, "early_stop_check_ns": 5.0},
        skip_precheck=True,
    )
    assert spec["md_params"]["early_stop"] is True
    assert spec["md_params"]["early_stop_check_ns"] == 5.0

    # Verify remote job script handles exit code 42 without aborting packaging
    body = cpm.build_remote_job_body(spec, gdrive_cache_remote=None)
    assert f"\"{mdw.EARLY_STOP_EXIT_CODE}\"" in body or str(mdw.EARLY_STOP_EXIT_CODE) in body
    assert "tar -czf" in body

    # Enqueue & claim job on w15-slot12
    cpm.enqueue_job(qdir, spec)
    claimed = cpm.claim_job(qdir, "md_early_test", slot_name="w15-slot12", gpu_tier="G4")
    assert claimed is not None

    # Create tarball containing early_stop.json + partial traj.pdb
    tar_src = tmp_path / "tar_src"
    (tar_src / "pos_n624_a3g3f").mkdir(parents=True)
    es_payload = {
        "early_stopped": True,
        "status": "early_stop",
        "reason": "gal_extreme_dissociation:N:0LB1->B:d_pocket_min=18.20A>15.0A",
        "ns_elapsed": 5.0,
        "step": 1666667,
        "metrics": {"ns": 5.0},
    }
    (tar_src / "early_stop.json").write_text(json.dumps(es_payload), encoding="utf-8")
    (tar_src / "pos_n624_a3g3f" / "early_stop.json").write_text(json.dumps(es_payload), encoding="utf-8")
    (tar_src / "pos_n624_a3g3f" / "pos_n624_a3g3f_traj.pdb").write_text("MODEL     1\nENDMDL\nEND\n", encoding="utf-8")
    fake_tar = tmp_path / "fake_results.tar.gz"
    with tarfile.open(fake_tar, "w:gz") as tf:
        for p in sorted(tar_src.rglob("*")):
            if p.is_file():
                tf.add(p, arcname=p.relative_to(tar_src).as_posix())

    mgr = cpm.ColabPoolManager(
        queue_dir=qdir,
        status_json=tmp_path / "status.json",
        events_jsonl=tmp_path / "events.jsonl",
        cu_ledger_json=tmp_path / "ledger.json",
        colab_bin=tmp_path / "colab",
        colab_config=tmp_path / "cfg.json",
        slot_prefix="w15-slot",
        max_vms=12,
    )
    slot = mgr.slots["w15-slot12"]
    slot.state = "RUNNING"
    slot.gpu_tier = "G4"
    slot.session_name = "w15-slot12-g4"
    slot.current_job_id = "md_early_test"
    slot.current_job_type = "md"
    slot.current_job_priority = "high"
    slot.current_job_remote_dir = "/content/pool_jobs/md_early_test"
    slot.current_job_started_ts = 1000.0

    monkeypatch.setattr(mgr, "_poll_detached_once", lambda *_a, **_kw: ("done", mdw.EARLY_STOP_EXIT_CODE, 42))
    monkeypatch.setattr(
        cpm,
        "download_file_chunked_safe",
        lambda _cb, _cc, _s, _rd, local_tar, **_kw: (
            local_tar.write_bytes(fake_tar.read_bytes()),
            {"chunked": False, "bytes": fake_tar.stat().st_size},
        )[1],
    )
    monkeypatch.setattr(
        mgr,
        "_exec_py",
        lambda *_a, **_kw: types.SimpleNamespace(returncode=0, stdout="CLEAN_JOB_OK", stderr=""),
    )

    mgr._poll_running_slot(slot, now_ts=1200.0)

    # Must NOT retry or fail; must move to done/ with status='done_early_stop' and free G4 slot immediately
    assert not (qdir / "pending" / "md_early_test.json").exists()
    assert not (qdir / "running" / "md_early_test.json").exists()
    assert not (qdir / "failed" / "md_early_test.json").exists()
    done_p = qdir / "done" / "md_early_test.json"
    assert done_p.exists()
    done_data = json.loads(done_p.read_text(encoding="utf-8"))
    assert done_data["status"] == "done_early_stop"
    assert done_data["early_stop"]["ns_elapsed"] == 5.0
    assert done_data["result"]["early_stopped"] is True
    assert slot.state == "IDLE"
    assert slot.current_job_id is None
    assert slot.completed_count == 1
    assert (out_dir / "early_stop.json").exists()
    assert (out_dir / "pos_n624_a3g3f" / "pos_n624_a3g3f_traj.pdb").exists()


def test_healthy_50ns_trimer_arm_completes_and_worker_propagates_rc42(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    topo, pos0, _box = _make_fake_trimer_topology()
    stats = _install_mock_openmm_with_drift(monkeypatch, topo=topo, pos0=pos0, drift_after_step=None)
    raw_pdb = tmp_path / "raw.pdb"
    raw_pdb.write_text("ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00           C\nEND\n", encoding="utf-8")
    arm_dir = tmp_path / "arm_healthy"

    res = s3md.run_openmm_trimer_arm(
        arm_name="pos_n624_a3g3f",
        raw_pdb=raw_pdb,
        prep_meta={},
        arm_dir=arm_dir,
        binder_chains=("B", "C", "D"),
        target_chain="A",
        duration_ns=50.0,
        save_interval_ps=100.0,
        platform_req="CUDA",
        checkpoint_every_ns=2.5,
        early_stop=True,
        early_stop_check_ns=5.0,
    )
    assert res["early_stopped"] is False
    assert res["early_stop"] is None
    assert not (arm_dir / "early_stop.json").exists()
    assert stats["steps_executed"] >= 16_666_667

    # Also verify colab_md_worker propagates rc=42 cleanly on early stop
    wdir = tmp_path / "work"
    odir = tmp_path / "out"
    (wdir / "inputs").mkdir(parents=True)
    odir.mkdir(parents=True)
    (odir / "pos_n624_a3g3f").mkdir(parents=True)
    (odir / "pos_n624_a3g3f" / "early_stop.json").write_text('{"early_stopped": true}\n', encoding="utf-8")
    (wdir / "inputs" / "in.pdb").write_text("END\n", encoding="utf-8")
    cfg_p = wdir / "inputs" / "md_job_config.json"
    cfg_p.write_text(
        json.dumps(
            {
                "md_mode": "wave15_complex",
                "input_struct_name": "in.pdb",
                "early_stop": True,
                "early_stop_check_ns": 5.0,
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(mdw, "setup_colab_openmm_cuda_env", lambda **_kw: Path("/usr/bin/python3"))
    monkeypatch.setattr(
        mdw.af3w,
        "run_step_with_heartbeat",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("Step failed (rc=42): early stop")),
    )
    ns = types.SimpleNamespace(
        gdrive_cache_remote="",
        rclone_bin=None,
        rclone_conf=None,
        out_dir=odir,
        work_dir=wdir,
        job_config=cfg_p,
        openmm_env_dir=tmp_path / "env",
    )
    rc = mdw.run_remote_colab_md_worker(ns)
    assert rc == mdw.EARLY_STOP_EXIT_CODE
    assert (odir / "early_stop.json").exists()


def test_frame0_no_bundle_aborts_at_t0_with_zero_md_steps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Frame-0 Pre-MD Hard Gate (>16.0 A) must abort at t=0 ns with FRAME0_NO_BUNDLE and 0 MD steps."""
    topo, pos0, box = _make_fake_trimer_topology(triangle_side_A=18.5)
    mon = w12md.MDEarlyStopMonitor(
        topology=topo,
        target_chain="A",
        binder_chains=("B", "C", "D"),
        glycan_cids=("N", "O", "P"),
    )
    mon.initialize_reference(pos0, box)
    f0 = mon.evaluate_frame0(pos_A=pos0, box_A=box)
    assert f0["triggered"] is True
    assert f0["ns_elapsed"] == 0.0
    assert "FRAME0_NO_BUNDLE" in str(f0["reason"])
    assert f0["metrics"]["stalk"]["abs_stalk_com_max_A"] == pytest.approx(18.5, abs=0.05)

    # End-to-end through run_openmm_trimer_arm: ZERO equilibration/production steps executed
    stats = _install_mock_openmm_with_drift(monkeypatch, topo=topo, pos0=pos0, drift_after_step=None)
    raw_pdb = tmp_path / "raw_unbundled.pdb"
    raw_pdb.write_text("ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00           C\nEND\n", encoding="utf-8")
    arm_dir = tmp_path / "arm_frame0_fail"

    res = s3md.run_openmm_trimer_arm(
        arm_name="pos_n624_a3g3f",
        raw_pdb=raw_pdb,
        prep_meta={},
        arm_dir=arm_dir,
        binder_chains=("B", "C", "D"),
        target_chain="A",
        duration_ns=50.0,
        save_interval_ps=100.0,
        platform_req="CUDA",
        checkpoint_every_ns=2.5,
        early_stop=True,
        early_stop_check_ns=5.0,
    )
    assert res["early_stopped"] is True
    assert res["duration_ns"] == 0.0
    assert stats["steps_executed"] == 0
    assert stats["step_calls"] == 0
    es_file = arm_dir / "early_stop.json"
    assert es_file.exists()
    es_data = json.loads(es_file.read_text(encoding="utf-8"))
    assert es_data["early_stopped"] is True
    assert es_data["ns_elapsed"] == 0.0
    assert "FRAME0_NO_BUNDLE" in str(es_data["reason"])


def test_stalk_abs_splay_com_and_tip_trigger_even_with_small_delta() -> None:
    """Absolute stalk COM (>20 A) and tip (>22 A) gates must abort at 5 ns even when Frame-0 delta < 10 A."""
    # Case 1: Start at 15.0 A (passes Frame 0 <= 16 A), splay D by +6.0 A -> 21.0 A (>20 A abs, delta=+6.0 < 10 A)
    topo, pos0, box = _make_fake_trimer_topology(triangle_side_A=15.0)
    g_idxs = _gal_indices_by_chain(topo)
    mon = w12md.MDEarlyStopMonitor(
        topology=topo,
        target_chain="A",
        binder_chains=("B", "C", "D"),
        glycan_cids=("N", "O", "P"),
    )
    mon.initialize_reference(pos0, box)
    assert mon.evaluate_frame0(pos_A=pos0, box_A=box)["triggered"] is False

    pos_abs_splay = pos0.copy()
    shift = np.array([6.0, 0.0, 0.0])
    pos_abs_splay[_chain_indices(topo, "D")] += shift
    pos_abs_splay[g_idxs["P"]] += shift
    ev = mon.evaluate(sim_ns=5.0, step=500, pos_A=pos_abs_splay, box_A=box, potential_energy_kj_mol=-1.5e6)
    assert ev["triggered"] is True
    assert "STALK_ABS_SPLAY" in str(ev["reason"])
    assert ev["metrics"]["stalk"]["abs_stalk_com_max_A"] > 20.0
    assert ev["metrics"]["stalk"]["max_splay_delta_A"] < 10.0

    # Case 2: Multi-domain fusion (>25 res/chain, like #104): N-term head at 36 A, C-term stalk at 10.6 A
    atoms: list[Any] = []
    coords: list[list[float]] = []

    def _add(cid: str, rid: int, rn: str, an: str, el: str, xyz: list[float]) -> None:
        idx = len(atoms)
        atoms.append(
            types.SimpleNamespace(
                index=idx,
                name=an,
                element=types.SimpleNamespace(symbol=el),
                residue=types.SimpleNamespace(name=rn, id=str(rid), chain=types.SimpleNamespace(id=cid)),
            )
        )
        coords.append(list(xyz))

    _add("A", 51, "NLN", "CA", "C", [0.0, 0.0, 0.0])
    head_r = 36.0 / np.sqrt(3.0)
    stalk_r = 10.6 / np.sqrt(3.0)
    angles = {"B": 0.0, "C": 2.0 * np.pi / 3.0, "D": 4.0 * np.pi / 3.0}
    tip_idx_d = -1
    for bch, ang in angles.items():
        ux, uy = np.cos(ang), np.sin(ang)
        for r in range(1, 16):  # 15 N-term head residues ~36 A apart
            _add(bch, r, "ALA", "CA", "C", [30.0 + head_r * ux, 30.0 + head_r * uy, float(r)])
        for r in range(16, 41):  # 25 C-term coiled-coil stalk residues ~10.6 A apart
            _add(bch, r, "LEU", "CA", "C", [30.0 + stalk_r * ux, 30.0 + stalk_r * uy, float(r)])
            if bch == "D" and r == 40:
                tip_idx_d = len(atoms) - 1

    topo_f = types.SimpleNamespace(atoms=lambda: list(atoms), getNumAtoms=lambda: len(atoms))
    pos_f = np.asarray(coords, dtype=np.float64)
    box_f = np.array([160.0, 160.0, 160.0], dtype=np.float64)

    mon_f = w12md.MDEarlyStopMonitor(
        topology=topo_f,
        target_chain="A",
        binder_chains=("B", "C", "D"),
        glycan_cids=(),
    )
    mon_f.initialize_reference(pos_f, box_f)
    f0_f = mon_f.evaluate_frame0(pos_A=pos_f, box_A=box_f)
    assert f0_f["triggered"] is False
    assert f0_f["metrics"]["stalk"]["stalk_region"] == "cterm"
    assert f0_f["metrics"]["stalk"]["abs_stalk_com_max_A"] == pytest.approx(10.6, abs=0.1)

    # Splay ONLY the C-term distal tip (res 40) of chain D by +14 A -> COM stays ~11.1 A (<20 A), tip > 22 A!
    pos_tip = pos_f.copy()
    ang_d = angles["D"]
    pos_tip[tip_idx_d] += np.array([14.0 * np.cos(ang_d), 14.0 * np.sin(ang_d), 0.0])
    ev_tip = mon_f.evaluate(sim_ns=5.0, step=500, pos_A=pos_tip, box_A=box_f, potential_energy_kj_mol=-1.5e6)
    assert ev_tip["triggered"] is True
    assert "STALK_ABS_TIP_SPLAY" in str(ev_tip["reason"])
    assert ev_tip["metrics"]["stalk"]["abs_stalk_tip_max_A"] > 22.0
    assert ev_tip["metrics"]["stalk"]["abs_stalk_com_max_A"] < 15.0


def test_full_chain_head_flex_does_not_false_trigger_when_stalk_intact() -> None:
    """Regression for bb08_sol01_cctri7h @ 40 ns: whole-chain `full:` delta > 10 A must be diagnostic-only."""
    atoms: list[Any] = []
    coords: list[list[float]] = []

    def _add(cid: str, rid: int, rn: str, an: str, el: str, xyz: list[float]) -> None:
        idx = len(atoms)
        atoms.append(
            types.SimpleNamespace(
                index=idx,
                name=an,
                element=types.SimpleNamespace(symbol=el),
                residue=types.SimpleNamespace(name=rn, id=str(rid), chain=types.SimpleNamespace(id=cid)),
            )
        )
        coords.append(list(xyz))

    _add("A", 51, "NLN", "CA", "C", [0.0, 0.0, 0.0])
    head_r = 32.0 / np.sqrt(3.0)
    stalk_r = 10.6 / np.sqrt(3.0)
    angles = {"B": 0.0, "C": 2.0 * np.pi / 3.0, "D": 4.0 * np.pi / 3.0}
    head_idxs: dict[str, list[int]] = {b: [] for b in angles}
    cterm_idxs: dict[str, list[int]] = {b: [] for b in angles}
    for bch, ang in angles.items():
        ux, uy = np.cos(ang), np.sin(ang)
        for r in range(1, 36):  # 35 N-term head/elbow residues
            _add(bch, r, "ALA", "CA", "C", [30.0 + head_r * ux, 30.0 + head_r * uy, float(r)])
            head_idxs[bch].append(len(atoms) - 1)
        for r in range(36, 61):  # 25 C-term coiled-coil stalk residues
            _add(bch, r, "LEU", "CA", "C", [30.0 + stalk_r * ux, 30.0 + stalk_r * uy, float(r)])
            cterm_idxs[bch].append(len(atoms) - 1)

    topo = types.SimpleNamespace(atoms=lambda: list(atoms), getNumAtoms=lambda: len(atoms))
    pos0 = np.asarray(coords, dtype=np.float64)
    box = np.array([180.0, 180.0, 180.0], dtype=np.float64)

    mon = w12md.MDEarlyStopMonitor(
        topology=topo,
        target_chain="A",
        binder_chains=("B", "C", "D"),
        glycan_cids=(),
    )
    mon.initialize_reference(pos0, box)

    # Flex N-term heads of B and C outward so whole-chain `full:B-C` delta > +10 A,
    # while `cterm` stalk remains rock-solid (~11 A COM, delta ~ +0.5 A)
    pos_flex = pos0.copy()
    pos_flex[head_idxs["B"]] += np.array([12.0, 0.0, 0.0])
    pos_flex[head_idxs["C"]] += np.array([-8.0, 10.0, 0.0])
    pos_flex[cterm_idxs["C"]] += np.array([-0.4, 0.5, 0.0])

    ev = mon.evaluate(sim_ns=40.0, step=13333336, pos_A=pos_flex, box_A=box, potential_energy_kj_mol=-3.0e6)
    assert ev["triggered"] is False
    assert ev["reason"] is None
    st = ev["metrics"]["stalk"]
    assert st["stalk_region"] == "cterm"
    assert st["deltas_by_region_A"]["full"]["B-C"] > 10.0
    assert st["diag_max_splay_delta_A"] > 10.0
    assert st["diag_worst_pair"].startswith(("full:", "nterm:"))
    assert st["max_splay_delta_A"] < 2.0
    assert st["worst_pair"].startswith("cterm:")
    assert st["abs_stalk_com_max_A"] <= 20.0
    assert st["abs_stalk_tip_max_A"] <= 22.0

    # Conversely, if the actual `cterm` stalk itself splays by +11 A, it MUST trigger on `cterm:` (never `full:`)
    pos_cterm_splay = pos0.copy()
    pos_cterm_splay[cterm_idxs["B"]] += np.array([11.5, 0.0, 0.0])
    ev_bad = mon.evaluate(sim_ns=45.0, step=15000000, pos_A=pos_cterm_splay, box_A=box, potential_energy_kj_mol=-3.0e6)
    assert ev_bad["triggered"] is True
    assert "trimer_stalk_dissociation:cterm:" in str(ev_bad["reason"])
    assert "full:" not in str(ev_bad["reason"])



