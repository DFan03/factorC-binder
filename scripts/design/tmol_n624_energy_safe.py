"""COPY of tmol_n624_energy.py with one guard (empty 10 A shell -> N624_vs_best_binder_res 0.0 instead of crash; total=0.0 then). Original doc follows.
tmol interaction energy of target residue N624 (chain A, 51st residue = UniProt 624) vs the binder residues (chain B) that have any atom
within SHELL A of N624. Per-term breakdown (negative = favourable), per-residue top contributors. Env rfd4 (tmol 0.2.0, GPU).
Modes: raw (as given) | shell (repack + minimise side chains of residues within SHELL A of N624, backbone fixed; tmol relax_shell) |
       fast (tmol FastRelax of the whole complex, cartesian, 2 repeats). Optionally writes the scored (relaxed) structure.
Usage: tmol_n624_energy.py --mode raw|shell|fast --out out.tsv [--write-dir DIR] complex1.pdb|cif ...
Reuses rfproteina.metrics.physics.tmol_ddg_core (context/score function/relax). Chain A = target (63 res), chain B = binder."""
import argparse
import os
import time

import numpy as np
import torch
from atomworks.io.utils.io_utils import load_any
from biotite.structure import get_residue_starts
from rfproteina.metrics.physics.tmol_ddg_core import (
    build_context_from_atom_array, create_score_function, pose_stack_from_atom_array, prepare_tmol_atom_array,
    relax_pose_stack, relax_shell)
from tmol.io import file_from_pose_stack

SITE_IDX = 624 - 574
GROUPS = {"lj": lambda n: n.startswith("fa_lj"), "lk": lambda n: n.startswith("fa_lk") or n.startswith("lk_"),
          "hbond": lambda n: "hbond" in n, "elec": lambda n: "elec" in n}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["raw", "shell", "fast"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--shell", type=float, default=10.0)
    ap.add_argument("--write-dir")
    ap.add_argument("files", nargs="+")
    a = ap.parse_args()
    dev = torch.device("cuda", 0)
    context = sfxn = None
    rows = []
    for f in a.files:
        t0 = time.time()
        name = os.path.basename(f).rsplit(".", 1)[0]
        aa = load_any(f, model=1)
        aa = aa[~np.isnan(aa.coord).any(1)]
        if context is None:
            context = build_context_from_atom_array(prepare_tmol_atom_array(aa), dev, prepare_ligands=True, strict_ligands=True)
            sfxn = create_score_function(dev, param_db=context.parameter_database)
        pose = pose_stack_from_atom_array(prepare_tmol_atom_array(aa), dev, context=context, no_optH=False)
        # residues in order (heavy atoms of the input) <-> pose blocks in order
        starts = list(get_residue_starts(aa, add_exclusive_stop=True))
        res = [(aa.chain_id[lo], aa.res_name[lo], aa.coord[lo:hi]) for lo, hi in zip(starts[:-1], starts[1:])]
        blocks = (pose.block_type_ind[0] >= 0).nonzero().flatten().tolist()
        assert len(blocks) == len(res), f"{name}: {len(blocks)} blocks vs {len(res)} residues (tmol dropped residues?)"
        ia = [k for k, r in enumerate(res) if r[0] == "A"]; ib = [k for k, r in enumerate(res) if r[0] == "B"]
        assert len(ia) == 63 and res[ia[SITE_IDX]][1] == "ASN", f"{name}: target not 63 res / residue 624 not ASN"
        site = ia[SITE_IDX]
        dmin = np.array([np.sqrt(((r[2][:, None] - res[site][2][None]) ** 2).sum(-1)).min() for r in res])
        shellB = [k for k in ib if dmin[k] <= a.shell]
        if a.mode != "raw":
            if a.mode == "shell":
                m = torch.zeros((1, pose.max_n_blocks), dtype=torch.bool, device=dev)
                for k in range(len(res)):
                    if dmin[k] <= a.shell:
                        m[0, blocks[k]] = True
                with torch.inference_mode(False), torch.enable_grad():
                    pose = relax_shell(pose, sfxn, m)
            else:
                with torch.inference_mode(False), torch.enable_grad():
                    pose = relax_pose_stack(pose, sfxn, cartesian=True, num_repeats=2)
        with torch.no_grad():
            bp = sfxn.render_block_pair_scoring_module(pose)(pose.coords, sum_terms=False)[:, 0]  # [T, B, B]
        names = [st.name for st in sfxn.all_score_types()]
        bp = (bp + bp.transpose(-1, -2)).cpu().numpy()
        bi = [blocks[k] for k in shellB]
        per = bp[:, blocks[site], :][:, bi]  # [T, nshell]
        rec = {"design": name, "mode": a.mode, "n_shell_binder_res": len(shellB), "total": float(per.sum())}
        used = set()
        for g, fn in GROUPS.items():
            idx = [i for i, n in enumerate(names) if fn(n)]; used |= set(idx)
            rec[g] = float(per[idx].sum())
        rec["other"] = float(per[[i for i in range(len(names)) if i not in used]].sum())
        order = np.argsort(per.sum(0))[:5]
        rec["top5_binder_res"] = ";".join(f"{res[shellB[j]][1]}{ib.index(shellB[j]) + 1}:{per.sum(0)[j]:.1f}" for j in order)
        # contact flags (user requirement: N624 side chain itself must be contacted; glycan-clash-relevant distances; no glycan modelling)
        sc = np.array([c for c, n in zip(res[site][2], aa.atom_name[starts[site]:starts[site + 1]]) if n not in ("N", "CA", "C", "O")])
        if len(sc) == 0: sc = res[site][2]
        dsc = np.array([np.sqrt(((res[k][2][:, None] - sc[None]) ** 2).sum(-1)).min() for k in ib])
        rec["min_dist_binder_to_N624_sidechain"] = float(dsc.min())
        rec["n_binder_res_4.5A_N624sc"] = int((dsc <= 4.5).sum())
        rec["n_binder_res_6A_N624sc"] = int((dsc <= 6.0).sum())
        rec["N624_vs_best_binder_res"] = float(per.sum(0).min()) if per.shape[1] else 0.0  # guard: no binder residue within SHELL of N624
        # interface energy (all target x binder block pairs) and the fraction coming from target residues within 6 A of N624 (incl. N624)
        ta = np.array([blocks[k] for k in ia]); tb = np.array([blocks[k] for k in ib])
        E = bp.sum(0)[np.ix_(ta, tb)]  # [63, nbinder]  summed over all score terms
        near = np.array([dmin_t <= 6.0 for dmin_t in [np.sqrt(((res[k][2][:, None] - res[site][2][None]) ** 2).sum(-1)).min() for k in ia]])
        rec["E_interface_total"] = float(E.sum()); rec["E_interface_within6A_N624"] = float(E[near].sum())
        rec["frac_interface_E_within6A_N624"] = float(E[near].sum() / E.sum()) if abs(E.sum()) > 1e-6 else float("nan")
        # binder fold-sanity proxy for generators without pTM/pLDDT: intra-binder fa energy per residue (lj+lk+hbond+elec, off-diagonal pairs),
        # repulsion per residue (clash), and radius of gyration vs 2.2*N^0.38 (compact globular expectation)
        fa_idx = [i for i, n in enumerate(names) if any(fn(n) for fn in GROUPS.values())]
        rep_idx = [i for i, n in enumerate(names) if n == "fa_ljrep"]
        nb = len(tb); off = ~np.eye(nb, dtype=bool)
        sub = lambda idx: bp[idx].sum(0)[np.ix_(tb, tb)]
        rec["binder_intra_fa_per_res"] = float(sub(fa_idx)[off].sum() / 2 / nb)
        rec["binder_intra_rep_per_res"] = float(sub(rep_idx)[off].sum() / 2 / nb)
        xyz = np.concatenate([res[k][2] for k in ib]); rg = float(np.sqrt(((xyz - xyz.mean(0)) ** 2).sum(1).mean()))
        rec["binder_rg_ratio"] = rg / (2.2 * nb ** 0.38)
        rec["seconds"] = round(time.time() - t0, 1)
        rows.append(rec)
        if a.write_dir:
            os.makedirs(a.write_dir, exist_ok=True)
            file_from_pose_stack(pose, f"{a.write_dir}/{name}_{a.mode}.pdb")
        print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in rec.items()}, flush=True)
    keys = list(rows[0])
    with open(a.out, "w") as fh:
        fh.write("\t".join(keys) + "\n")
        fh.writelines("\t".join(str(round(r[k], 3)) if isinstance(r[k], float) else str(r[k]) for k in keys) + "\n" for r in rows)
    print("terms:", names)


if __name__ == "__main__":
    main()
