from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "glyco_binders" / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import run_mini_gal3_div_75_120 as div  # noqa: E402
import run_mini_gal3_v2 as mg3v2  # noqa: E402


def test_size_bins_cover_75_120_and_prepare(tmp_path: Path) -> None:
    assert sum(int(v["n_designs"]) for v in div.SIZE_BINS.values()) == 48
    for bid, spec in div.SIZE_BINS.items():
        lo, hi = spec["len_range"]
        n_lo, n_hi = spec["n_range"]
        c_lo, c_hi = spec["c_range"]
        assert n_lo + mg3v2.GAL3_V2_LEN + c_lo == lo
        assert n_hi + mg3v2.GAL3_V2_LEN + c_hi == hi

    if not div.DEFAULT_REF_CIF.exists() or not div.DEFAULT_1KJL_PDB.exists():
        pytest.skip("Reference CIF/PDB not present")

    recs = div.prepare_all_bins(out_dir=tmp_path)
    assert set(recs.keys()) == {"bin1_75_88", "bin2_89_104", "bin3_105_120"}
    for bid, rec in recs.items():
        assert all("rfd3" not in str(tok).lower() for tok in rec["rfd4_cmd"])
        assert Path(rec["raw_cif"]).is_file()
        assert Path(rec["author_script"]).is_file()
        assert Path(rec["spec_yaml"]).is_file()


def test_enqueue_bin_stage1a_apo_mocked(tmp_path: Path) -> None:
    bin_id = "bin1_75_88"
    in_dir = tmp_path / "af3_ready" / bin_id
    in_dir.mkdir(parents=True, exist_ok=True)
    for i in range(1, 5):
        (in_dir / f"cand_{i:02d}_apo_1x_s101.json").write_text('{"name":"test"}\n', encoding="utf-8")

    fake_build = MagicMock(
        side_effect=lambda **kw: {
            "job_id": kw["job_id"],
            "n_inputs": len(list(Path(kw["input_dir"]).glob("*.json"))),
            "max_tokens": 88,
            "priority": "normal",
            "priority_score": int(kw["priority"]),
            "gpu_waterfall": list(kw["gpu_waterfall"]),
        }
    )
    fake_enq = MagicMock(side_effect=lambda qd, spec, overwrite=True: Path(qd) / "pending" / f"{spec['job_id']}.json")
    res = div.enqueue_bin_stage1a_apo(
        bin_id,
        out_dir=tmp_path,
        queue_dir=tmp_path / "queue",
        build_spec_fn=fake_build,
        enqueue_fn=fake_enq,
    )
    assert res["job_id"] == "mg3_div_bin1_75_88_apo1x_s01"
    assert res["n_inputs"] == 4
    assert res["priority_score"] == 160
    assert res["gpu_waterfall"] == ["L4", "A100"]
