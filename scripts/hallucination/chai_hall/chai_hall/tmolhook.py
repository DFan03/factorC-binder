"""Optional tmol interaction energy hooks (env rfd4). Run only on accepted/periodic/final structures."""
import csv
import json
import os
from pathlib import Path
import subprocess
import tempfile

SCRIPT = os.path.join(os.path.dirname(__file__), "..", "..", "..", "design", "tmol_n624_energy.py")
PHYSICS_SCRIPT = os.path.join(os.path.dirname(__file__), "..", "..", "..", "design", "n624_glyco_physics.py")
RFD4_PY = "<DATA_ROOT>/miniforge3/envs/rfd4/bin/python"


def _tmp_root():
    root = os.environ.get("TMPDIR", "<DATA_ROOT>/tmp")
    Path(root).mkdir(parents=True, exist_ok=True)
    return root


def n624_energy(pdbs, mode="raw", shell=10.0):
    """Returns {pdb_path: total interaction energy (REU, negative = favourable)}; NaN where tmol failed."""
    if not pdbs:
        return {}
    with tempfile.TemporaryDirectory(dir=_tmp_root()) as td:
        out = os.path.join(td, "e.tsv")
        r = subprocess.run([RFD4_PY, os.path.abspath(SCRIPT), "--mode", mode, "--shell", str(shell), "--out", out, *map(str, pdbs)],
                           capture_output=True, text=True)
        res = {str(p): float("nan") for p in pdbs}
        if r.returncode != 0 or not os.path.exists(out):
            return res
        by_name = {os.path.basename(str(p)).rsplit(".", 1)[0]: str(p) for p in pdbs}
        for row in csv.DictReader(open(out), delimiter="\t"):
            if row["design"] in by_name:
                res[by_name[row["design"]]] = float(row["total"])
        return res


def delta_e_glyco_bare(glyco_struct, bare_struct, n_pos_1based=51, expected_sugars=9, num_repeats=1):
    """Run n624_glyco_physics.py relax_pair and return {'delta_e_tmol': float, ...}; NaN if unavailable."""
    if not glyco_struct or not bare_struct:
        return {"delta_e_tmol": float("nan")}
    with tempfile.TemporaryDirectory(dir=_tmp_root()) as td:
        out_json = os.path.join(td, "tmol_pair.json")
        cmd = [
            RFD4_PY,
            os.path.abspath(PHYSICS_SCRIPT),
            "relax_pair",
            "--glyco-struct", str(glyco_struct),
            "--bare-struct", str(bare_struct),
            "--n-pos", str(int(n_pos_1based)),
            "--expected-sugars", str(int(expected_sugars)),
            "--num-repeats", str(int(num_repeats)),
            "--out-json", out_json,
        ]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0 or not os.path.exists(out_json):
            return {"delta_e_tmol": float("nan"), "error": (r.stderr or "").strip()}
        return json.loads(Path(out_json).read_text(encoding="utf-8"))
