#!/usr/bin/env python3
"""Convert a 50 ns MD trajectory into a smooth, lightweight multi-state PyMOL `.pse` movie.

Extracts N evenly spaced dry frames from an MD trajectory PDB (stripping water
and ions while retaining all protein chains and all 12 A3G3F glycan residues),
aligns all states onto Factor C Sushi 4-5 via `intra_fit`, superposes intact
994-aa Factor C underneath (`factorC_full994_below`), styles all objects ON by
default with `movie_fps=10` and `mplay` ready, and verifies the saved `.pse`
by reloading it in headless PyMOL.

Usage:
    pymol-python scripts/render_md_traj_pse.py
"""
from __future__ import annotations

import argparse
import math
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TRAJ_PDB = (
    REPO_ROOT
    / "glyco_binders"
    / "runs"
    / "wave15_multivalent_s4lock"
    / "md_out"
    / "w14c_n174a_h9_cctri_pos_n624_50ns"
    / "pos_n624_a3g3f"
    / "pos_n624_a3g3f_traj.pdb"
)
DEFAULT_FULL_BARE_CIF = (
    REPO_ROOT
    / "glyco_binders"
    / "results"
    / "wave12_milestone2_staging"
    / "full_bare_model.cif"
)
DEFAULT_OUT_PSE = (
    REPO_ROOT
    / "results"
    / "md_trajectories_2026-12-01"
    / "full_gal3c_n174a_h9_N624_A3G3F_50ns_50frames.pse"
)

SOLVENT_AND_ION_RESNS: frozenset[str] = frozenset({
    "HOH", "WAT", "TIP3", "TIP3P", "OPC", "SOL",
    "NA", "CL", "K", "NA+", "CL-", "K+", "MG", "ZN", "SOD", "CLA",
})

# Both standard AF3 CCDs and GLYCAM-06j residue names used in OpenMM MD
SUGAR_RESN_SEL = "+".join([
    "NAG", "BMA", "MAN", "GAL", "FUC",
    "UYB", "4YB", "0FA", "VMB", "YMA", "2MA", "0LB",
])

AA3_TO_1: dict[str, str] = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}

# Canonical N624-A3G3F covalent linkage topology (chain A ASN 51 -> E..P)
A3G3F_LINKS: tuple[tuple[str, str, str, str], ...] = (
    ("E", "C1", "A", "ND2"),
    ("F", "C1", "E", "O4"),
    ("G", "C1", "E", "O6"),
    ("H", "C1", "F", "O4"),
    ("I", "C1", "H", "O3"),
    ("J", "C1", "H", "O6"),
    ("K", "C1", "I", "O2"),
    ("L", "C1", "I", "O4"),
    ("M", "C1", "J", "O2"),
    ("N", "C1", "K", "O4"),
    ("O", "C1", "L", "O4"),
    ("P", "C1", "M", "O4"),
)


def compute_even_frame_indices(total_frames: int, n_frames: int) -> list[int]:
    """Return `n_frames` evenly spaced 0-based indices across `0..total_frames-1`."""
    if total_frames <= 0:
        raise ValueError(f"total_frames must be positive, got {total_frames}")
    if n_frames <= 0:
        raise ValueError(f"n_frames must be positive, got {n_frames}")
    if n_frames >= total_frames:
        return list(range(total_frames))
    if n_frames == 1:
        return [0]
    return [round(i * (total_frames - 1) / (n_frames - 1)) for i in range(n_frames)]


def count_pdb_models(traj_pdb: Path) -> int:
    """Count MODEL records in a multi-frame PDB trajectory."""
    count = 0
    with traj_pdb.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("MODEL"):
                count += 1
    return count


def check_no_histag(seqs: dict[str, str]) -> list[str]:
    """Return sorted chain IDs containing a poly-His motif (>=4 consecutive H)."""
    return [ch for ch, s in sorted(seqs.items()) if "HHHH" in s]


def _check_frame_glycan_and_seq(
    lines: list[str],
    asn_resi: int = 51,
) -> tuple[dict[str, str], float, set[str]]:
    """Inspect one dry frame for chain sequences, max A3G3F bond distance, and sugar chains."""
    chain_res: dict[str, dict[int, str]] = {}
    pts: dict[tuple[str, str], tuple[float, float, float]] = {}
    sugar_chains: set[str] = set()
    sugar_chain_ids = set("EFGHIJKLMNOP")

    for line in lines:
        if not line.startswith(("ATOM", "HETATM")):
            continue
        ch = line[21]
        resn = line[17:20].strip().upper()
        atom = line[12:16].strip()
        resi_str = line[22:26].strip()
        if resn in AA3_TO_1 and resi_str.lstrip("-").isdigit():
            chain_res.setdefault(ch, {})[int(resi_str)] = AA3_TO_1[resn]
        if ch in sugar_chain_ids:
            sugar_chains.add(ch)
        if ch == "A" and resi_str == str(asn_resi) and atom == "ND2":
            pts[("A", "ND2")] = (
                float(line[30:38]),
                float(line[38:46]),
                float(line[46:54]),
            )
        elif ch in sugar_chain_ids and atom in {"C1", "O2", "O3", "O4", "O6"}:
            pts[(ch, atom)] = (
                float(line[30:38]),
                float(line[38:46]),
                float(line[46:54]),
            )

    seqs = {
        ch: "".join(res_map[k] for k in sorted(res_map))
        for ch, res_map in chain_res.items()
    }
    missing_pts = [
        (c1, a1, c2, a2)
        for c1, a1, c2, a2 in A3G3F_LINKS
        if (c1, a1) not in pts or (c2, a2) not in pts
    ]
    if missing_pts:
        raise ValueError(f"Missing glycan link atoms in frame: {missing_pts[:3]}")
    max_bond = max(
        math.dist(pts[(c1, a1)], pts[(c2, a2)])
        for c1, a1, c2, a2 in A3G3F_LINKS
    )
    return seqs, max_bond, sugar_chains


def extract_strided_dry_pdb(
    traj_pdb: Path,
    out_dry_pdb: Path,
    n_frames: int = 50,
    asn_resi: int = 51,
) -> dict[str, object]:
    """Stream `traj_pdb` and write `n_frames` evenly spaced solvent-free frames to `out_dry_pdb`."""
    if not traj_pdb.exists():
        raise FileNotFoundError(f"Missing trajectory PDB: {traj_pdb}")

    total_frames = count_pdb_models(traj_pdb)
    if total_frames == 0:
        raise ValueError(f"No MODEL records found in {traj_pdb}")

    keep_indices = compute_even_frame_indices(total_frames, n_frames)
    keep_set = set(keep_indices)

    out_dry_pdb.parent.mkdir(parents=True, exist_ok=True)
    frame_idx = -1
    out_model_num = 0
    capturing = False
    cur_lines: list[str] = []
    worst_bond_A = 0.0
    his_chains: list[str] = []
    observed_sugar_chains: set[str] = set()

    with traj_pdb.open("r", encoding="utf-8", errors="replace") as fin, out_dry_pdb.open(
        "w", encoding="utf-8"
    ) as fout:
        for line in fin:
            if line.startswith("MODEL"):
                frame_idx += 1
                capturing = frame_idx in keep_set
                if capturing:
                    cur_lines = []
                    out_model_num += 1
                    fout.write(f"MODEL     {out_model_num:4d}\n")
            elif line.startswith("ENDMDL"):
                if capturing:
                    seqs, frame_max_bond, sugar_chs = _check_frame_glycan_and_seq(
                        cur_lines, asn_resi=asn_resi
                    )
                    worst_bond_A = max(worst_bond_A, frame_max_bond)
                    observed_sugar_chains.update(sugar_chs)
                    if not his_chains:
                        his_chains = check_no_histag(seqs)
                    fout.write("ENDMDL\n")
                    capturing = False
                    cur_lines = []
            elif capturing:
                if line.startswith(("ATOM", "HETATM")):
                    resn = line[17:20].strip().upper()
                    if resn in SOLVENT_AND_ION_RESNS:
                        continue
                    cur_lines.append(line)
                    fout.write(line)
                elif line.startswith("TER"):
                    fout.write(line)
        fout.write("END\n")

    if his_chains:
        raise ValueError(f"His-tag detected in chains {his_chains}")
    if len(observed_sugar_chains) != 12:
        raise ValueError(
            f"Expected all 12 A3G3F sugar chains E..P, found {sorted(observed_sugar_chains)}"
        )
    if worst_bond_A > 2.2:
        raise ValueError(f"Broken glycan bond in extracted frames: {worst_bond_A:.2f} A > 2.2 A")

    return {
        "total_source_frames": total_frames,
        "extracted_frames": out_model_num,
        "first_frame_idx": keep_indices[0],
        "last_frame_idx": keep_indices[-1],
        "his_chains": len(his_chains),
        "n_sugar_chains": len(observed_sugar_chains),
        "max_glycan_bond_A": round(worst_bond_A, 3),
    }


def verify_md_traj_pse(
    pse_path: Path,
    expected_states: int = 50,
    expected_fps: int = 10,
) -> dict[str, object]:
    """Reload a saved `.pse` in headless PyMOL and verify states, glycans, Factor C, and His=0."""
    from pymol import cmd

    cmd.reinitialize()
    cmd.load(str(pse_path))

    n_states = int(cmd.count_states())
    n_binder_states = int(cmd.count_states("binder_trimer"))
    n_glycan_states = int(cmd.count_states("factorC_sushi45_N624_glycan"))
    enabled_objs = set(cmd.get_names("objects", enabled_only=1))
    sugars_enabled = int(cmd.count_atoms(f"enabled and resn {SUGAR_RESN_SEL}"))
    protein_below_enabled = (
        "factorC_full994_below" in enabled_objs
        and "factorC_sushi45_N624_glycan" in enabled_objs
        and "binder_trimer" in enabled_objs
        and int(cmd.count_atoms("factorC_full994_below and name CA")) == 994
    )
    movie_fps = float(cmd.get("movie_fps"))

    n_his = 0
    for obj in cmd.get_object_list():
        for ch in cmd.get_chains(obj):
            fa = cmd.get_fastastr(f"{obj} and chain {ch}")
            seq = "".join(fa.splitlines()[1:]) if fa else ""
            if "HHHH" in seq:
                n_his += 1

    if n_states != expected_states or n_binder_states != expected_states or n_glycan_states != expected_states:
        raise RuntimeError(
            f"State count mismatch: total={n_states}, binder={n_binder_states}, "
            f"glycan={n_glycan_states}, expected={expected_states}"
        )
    if sugars_enabled <= 0:
        raise RuntimeError(f"Verification failed: {pse_path} has 0 enabled sugar atoms")
    if not protein_below_enabled:
        raise RuntimeError(f"Verification failed: {pse_path} missing enabled Factor C below")
    if n_his != 0:
        raise RuntimeError(f"Verification failed: {pse_path} has {n_his} His-tag chain(s)")
    if abs(movie_fps - float(expected_fps)) > 1e-3:
        raise RuntimeError(f"movie_fps mismatch: got {movie_fps}, expected {expected_fps}")

    size_mb = pse_path.stat().st_size / (1024.0 * 1024.0)
    return {
        "pse_path": str(pse_path),
        "size_mb": round(size_mb, 2),
        "n_states": n_states,
        "n_binder_states": n_binder_states,
        "n_glycan_states": n_glycan_states,
        "sugars_enabled": sugars_enabled,
        "protein_below_enabled": protein_below_enabled,
        "his": n_his,
        "movie_fps": movie_fps,
        "enabled_objects": sorted(enabled_objs),
    }


def render_md_traj_pse(
    traj_pdb: Path = DEFAULT_TRAJ_PDB,
    full_bare_cif: Path = DEFAULT_FULL_BARE_CIF,
    out_pse: Path = DEFAULT_OUT_PSE,
    n_frames: int = 50,
    duration_ns: float = 50.0,
    fps: int = 10,
) -> dict[str, object]:
    """Build, style, save, and verify the multi-state PyMOL `.pse` movie."""
    from pymol import cmd

    if not traj_pdb.exists():
        raise FileNotFoundError(f"Missing trajectory PDB: {traj_pdb}")
    if not full_bare_cif.exists():
        raise FileNotFoundError(f"Missing intact Factor C CIF: {full_bare_cif}")

    with tempfile.TemporaryDirectory(prefix="md_pse_") as tmpdir:
        dry_pdb = Path(tmpdir) / "dry_strided.pdb"
        extract_info = extract_strided_dry_pdb(traj_pdb, dry_pdb, n_frames=n_frames)
        expected_states = int(extract_info["extracted_frames"])

        cmd.reinitialize()
        cmd.bg_color("white")
        cmd.set("antialias", 1)
        cmd.set("depth_cue", 0)
        cmd.set("cartoon_fancy_helices", 1)
        cmd.set("cartoon_smooth_loops", 1)
        cmd.set("stick_radius", 0.18)
        cmd.set("static_singletons", 1)
        cmd.set("label_size", 14)
        cmd.set("label_color", "black")
        cmd.set("label_outline_color", "white")
        cmd.set("label_bg_color", "white")
        cmd.set("label_bg_transparency", 0.20)
        cmd.set("float_labels", 1)

        # 1. Load intact 994-aa Factor C underneath (UniProt P28175: +25)
        cmd.load(str(full_bare_cif), "factorC_full994_below")
        cmd.alter("factorC_full994_below and chain A", "resi=str(int(resi)+25)")
        cmd.sort("factorC_full994_below")

        # 2. Load 50-frame dry MD trajectory (+573 -> UniProt 574-751, N51 -> N624)
        cmd.load(str(dry_pdb), "_raw_traj")
        cmd.alter("_raw_traj and chain A", "resi=str(int(resi)+573)")
        cmd.sort("_raw_traj")
        cmd.dss("_raw_traj")

        # Align all states onto Sushi 4-5 (chain A name CA), then superpose intact Factor C on state 1
        cmd.intra_fit("_raw_traj and chain A and name CA", 1)
        cmd.align(
            "factorC_full994_below and chain A and resi 574-751 and name CA",
            "_raw_traj and chain A and resi 574-751 and name CA",
            target_state=1,
        )

        # Split across ALL states (source_state=0, target_state=0)
        cmd.create(
            "factorC_sushi45_N624_glycan",
            "_raw_traj and (chain A or chain E+F+G+H+I+J+K+L+M+N+O+P)",
            0,
            0,
        )
        cmd.create("binder_trimer", "_raw_traj and chain B+C+D", 0, 0)
        cmd.delete("_raw_traj")

        # Explicit covalent bonds for N624 ND2 -> E C1 and all 11 glycosidic linkages
        for c1, a1, c2, a2 in A3G3F_LINKS:
            r2 = " and resi 624" if c2 == "A" else ""
            sel1 = f"factorC_sushi45_N624_glycan and chain {c1} and name {a1}"
            sel2 = f"factorC_sushi45_N624_glycan and chain {c2}{r2} and name {a2}"
            try:
                cmd.bond(sel1, sel2)
            except Exception:
                pass

        cmd.hide("everything")

        # Style 1: factorC_full994_below (translucent cartoon underneath)
        cmd.show("cartoon", "factorC_full994_below")
        cmd.color("grey88", "factorC_full994_below")
        cmd.color("slate", "factorC_full994_below and resi 435-573")
        cmd.color("palegreen", "factorC_full994_below and resi 574-645")
        cmd.color("lightblue", "factorC_full994_below and resi 646-751")
        cmd.set("cartoon_transparency", 0.65, "factorC_full994_below")

        # Style 2: Sushi 4-5 (chain A) light gray/slate cartoon + N624 Asn stick (orange)
        cmd.show("cartoon", "factorC_sushi45_N624_glycan and chain A")
        cmd.color("slate", "factorC_sushi45_N624_glycan and chain A")
        cmd.show("sticks", "factorC_sushi45_N624_glycan and chain A and resi 624 and not hydrogens")
        cmd.color("tv_orange", "factorC_sushi45_N624_glycan and chain A and resi 624 and elem C")
        cmd.util.cnc("factorC_sushi45_N624_glycan and chain A and resi 624")
        cmd.label("factorC_sushi45_N624_glycan and chain A and resi 624 and name CA", '"N624"')

        # Style 3: A3G3F 12-sugar N-glycan sticks
        gly_sel = "factorC_sushi45_N624_glycan and chain E+F+G+H+I+J+K+L+M+N+O+P"
        cmd.show("sticks", f"{gly_sel} and not hydrogens")
        cmd.util.cnc(gly_sel)
        cmd.color("cyan", "factorC_sushi45_N624_glycan and chain E+F+K+L+M and elem C")
        cmd.color("palegreen", "factorC_sushi45_N624_glycan and chain H+I+J and elem C")
        cmd.color("tv_red", "factorC_sushi45_N624_glycan and chain G and elem C")
        cmd.color("gold", "factorC_sushi45_N624_glycan and chain N+O+P and elem C")
        cmd.set("stick_radius", 0.22, "factorC_sushi45_N624_glycan and chain N+O+P")
        cmd.label("factorC_sushi45_N624_glycan and chain N and name C4", '"Gal-1"')
        cmd.label("factorC_sushi45_N624_glycan and chain O and name C4", '"Gal-2"')
        cmd.label("factorC_sushi45_N624_glycan and chain P and name C4", '"Gal-3"')

        # Style 4: Gal-3C trimer (chains B, C, D) + interface Trp/Tyr sticks
        cmd.show("cartoon", "binder_trimer")
        cmd.color("teal", "binder_trimer and chain B")
        cmd.color("marine", "binder_trimer and chain C")
        cmd.color("purple", "binder_trimer and chain D")

        cmd.select(
            "_iface_aromatics",
            "byres ((binder_trimer and resn TRP+TYR) within 5.5 of (factorC_sushi45_N624_glycan and chain N+O+P))",
        )
        if cmd.count_atoms("_iface_aromatics") > 0:
            cmd.show("sticks", "_iface_aromatics and not hydrogens")
            cmd.color("hotpink", "_iface_aromatics and elem C")
            cmd.util.cnc("_iface_aromatics")
        cmd.delete("_iface_aromatics")

        # Enable all 3 layers explicitly
        for obj in ("factorC_full994_below", "factorC_sushi45_N624_glycan", "binder_trimer"):
            cmd.enable(obj)

        # Movie setup + interface camera zoom
        cmd.mset(f"1 -{expected_states}")
        cmd.set("movie_fps", fps)
        cmd.frame(1)
        cmd.zoom("binder_trimer or factorC_sushi45_N624_glycan", 6.0)
        cmd.turn("y", -20)
        cmd.turn("x", 15)
        cmd.deselect()
        cmd.mplay()

        out_pse.parent.mkdir(parents=True, exist_ok=True)
        cmd.save(str(out_pse))

    verify_info = verify_md_traj_pse(
        out_pse,
        expected_states=expected_states,
        expected_fps=fps,
    )

    step_ns = duration_ns / max(expected_states - 1, 1)
    readme_path = out_pse.parent / "README.txt"
    readme_path.write_text(
        f"{out_pse.name}: {expected_states} evenly spaced dry frames across 0..{duration_ns:.0f} ns "
        f"(~{step_ns:.2f} ns/frame; {fps} fps).\n"
        "Aligned on Factor C Sushi 4-5 (chain A CA) with intact 994-aa Factor C translucent underneath; "
        "all 3 objects ON by default (his=0).\n"
        "Press Spacebar (or click the Play button at bottom-right) in PyMOL to play/pause the 50 ns trajectory movie.\n",
        encoding="utf-8",
    )

    return {
        **extract_info,
        **verify_info,
        "readme_path": str(readme_path),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--traj-pdb", type=Path, default=DEFAULT_TRAJ_PDB)
    parser.add_argument("--full-bare-cif", type=Path, default=DEFAULT_FULL_BARE_CIF)
    parser.add_argument("--out-pse", type=Path, default=DEFAULT_OUT_PSE)
    parser.add_argument("--n-frames", type=int, default=50)
    parser.add_argument("--duration-ns", type=float, default=50.0)
    parser.add_argument("--fps", type=int, default=10)
    args = parser.parse_args(argv)

    import pymol
    pymol.finish_launching(["pymol", "-cq"])

    res = render_md_traj_pse(
        traj_pdb=args.traj_pdb,
        full_bare_cif=args.full_bare_cif,
        out_pse=args.out_pse,
        n_frames=args.n_frames,
        duration_ns=args.duration_ns,
        fps=args.fps,
    )
    print(
        f"OK {res['pse_path']} | size={res['size_mb']} MB | "
        f"n_states={res['n_states']} | sugars_enabled={res['sugars_enabled']} | "
        f"protein_below_enabled={res['protein_below_enabled']} | his={res['his']} | "
        f"max_glycan_bond={res['max_glycan_bond_A']}A"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
