"""Synthetic-fixture unit tests for scripts/design/analyze_terminal_tag.py."""
from __future__ import annotations

import importlib.util
import pathlib
import sys
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
MOD_PATH = REPO_ROOT / "scripts" / "design" / "analyze_terminal_tag.py"


def _load_mod():
    try:
        import numpy  # noqa: F401
    except ImportError:
        return None
    spec = importlib.util.spec_from_file_location("analyze_terminal_tag", MOD_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["analyze_terminal_tag"] = mod
    spec.loader.exec_module(mod)
    return mod


att = _load_mod()


@unittest.skipIf(att is None, "numpy not installed in this Python interpreter")
class TestAnalyzeTerminalTag(unittest.TestCase):
    """Test pure 3D geometry and His-tag construct rules on synthetic complexes."""

    def test_build_his_constructs_m1_rules(self) -> None:
        n_s, c_s = att.build_his_constructs("SILEEL")
        self.assertEqual(n_s, "MHHHHHHGGGSGGGSSILEEL")
        self.assertEqual(c_s, "MSILEELGGGSGGGSHHHHHH")
        n_m, c_m = att.build_his_constructs("MELTEE")
        self.assertEqual(n_m, "MHHHHHHGGGSGGGSMELTEE")
        self.assertEqual(c_m, "MELTEEGGGSGGGSHHHHHH")

    def test_synthetic_c_term_blocked_recommends_n_term(self) -> None:
        import numpy as np

        # Linear 6-residue binder along -Z (res 1 at z=+20 away from enzyme, res 6 at z=+3 right at enzyme z=0)
        seq = "SAAAKL"
        bnd_xyz, bnd_res, bnd_name, bnd_elem = [], [], [], []
        z_vals = [20.0, 16.5, 13.0, 9.5, 6.0, 3.2]
        for r_i, z in enumerate(z_vals, 1):
            for nm, el, dx in (("N", "N", -0.5), ("CA", "C", 0.0), ("C", "C", 0.5), ("O", "O", 0.9)):
                bnd_xyz.append([dx, 0.0, z])
                bnd_res.append(r_i)
                bnd_name.append(nm)
                bnd_elem.append(el)

        # Intact enzyme plane at z=0 with N624 at origin inside Sushi4 (574..636)
        enz_xyz = np.array([[0.0, 0.0, 0.0], [3.5, 0.0, 0.0], [-3.5, 0.0, 0.0]], dtype=np.float64)
        enz_res = np.array([624, 616, 505], dtype=int)
        enz_resn = ["ASN", "THR", "GLU"]
        enz_elem = ["N", "O", "O"]

        res = att.evaluate_complex_geometry(
            name="SYN-1",
            design_id="syn_1",
            backbone_code="SYN",
            sequence=seq,
            enz_xyz=enz_xyz,
            enz_res=enz_res,
            enz_resn=enz_resn,
            enz_elem=enz_elem,
            bnd_xyz=np.asarray(bnd_xyz, dtype=np.float64),
            bnd_res=np.asarray(bnd_res, dtype=int),
            bnd_name=bnd_name,
            bnd_elem=bnd_elem,
            bnd_ss_by_res={i: "H" for i in range(1, 7)},
        )
        self.assertEqual(res["recommended_term"], "N-term")
        self.assertEqual(res["both_termini_safe"], 0)
        self.assertGreater(float(res["N_dist_intact"]), 15.0)
        self.assertLess(float(res["C_dist_intact"]), 5.0)


if __name__ == "__main__":
    unittest.main()
