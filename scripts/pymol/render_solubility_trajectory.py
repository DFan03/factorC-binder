"""Turn an af3_hall trajectory folder into one PyMOL session (.pse) per structure, coloured to show solubility-relevant surface changes.

Run with open-source PyMOL (the licensed Mac app watermarks unlicensed ray images; sessions are fine either way), e.g. on the server:
  TRAJ_DIR=<run>/trajectory STEPS_JSONL=<run>/steps.jsonl OUT_DIR=<run>/trajectory_viz pymol -cq render_solubility_trajectory.py
Output (OUT_DIR): cif/ (copies of the trajectory), step_NNNN_acc_<state>.pse (all with the SAME camera, aligned on step 0), summary.tsv
(metrics per step, read by scripts/pymol/cycle_renders.py: open the folder in PyMOL and type `r`, F1/F2 to step).
Colours (molecular surface, per residue class):  orange = hydrophobic V I L M F W Y (the class the solubility loss penalises when exposed),
blue = polar/charged D E K R N Q H S T,  grey = small/special A G P C and others.  A growing orange surface = rising exposed hydrophobicity.
"""
import glob, json, os, re, shutil
from pymol import cmd

traj = os.environ["TRAJ_DIR"]; out = os.environ["OUT_DIR"]; steps_jsonl = os.environ.get("STEPS_JSONL")
os.makedirs(os.path.join(out, "cif"), exist_ok=True)
files = sorted(glob.glob(os.path.join(traj, "step_*_acc_*.cif")), key=lambda p: int(re.search(r"step_(\d+)_", p).group(1)))
rows = {}
if steps_jsonl and os.path.exists(steps_jsonl):
    for ln in open(steps_jsonl):
        r = json.loads(ln)
        rows[r["step"]] = r

HYD = "VAL+ILE+LEU+MET+PHE+TRP+TYR"
POL = "ASP+GLU+LYS+ARG+ASN+GLN+HIS+SER+THR"
def style(obj):
    cmd.set_color("c_hyd", [1.0, 0.50, 0.05]); cmd.set_color("c_pol", [0.12, 0.47, 0.71]); cmd.set_color("c_oth", [0.78, 0.78, 0.78])  # reinitialize() wipes custom colours
    cmd.hide("everything", obj); cmd.show("surface", obj); cmd.show("cartoon", obj)
    cmd.color("c_oth", obj); cmd.color("c_pol", f"{obj} and resn {POL}"); cmd.color("c_hyd", f"{obj} and resn {HYD}")
    cmd.set("surface_quality", 1); cmd.set("transparency", 0.0, obj); cmd.set("cartoon_transparency", 0.5, obj)
    cmd.bg_color("white"); cmd.set("ray_opaque_background", 1); cmd.set("cartoon_fancy_helices", 1)

# reference frame = step 0 (same orientation for every session so changes are directly visible)
ref_file = files[0]
cmd.reinitialize(); cmd.load(ref_file, "ref"); cmd.orient("ref"); view = cmd.get_view()
tsv = ["design_id\tstep\texposed_hydrophobic_SASA\texposed_charged_SASA\tsol_loss\tpLDDT\tpTM\tmutations_this_step"]
for f in files:
    name = os.path.splitext(os.path.basename(f))[0]; step = int(re.search(r"step_(\d+)_", f).group(1))
    shutil.copyfile(f, os.path.join(out, "cif", os.path.basename(f)))
    cmd.reinitialize(); cmd.load(ref_file, "ref"); cmd.load(f, name)
    cmd.align(f"{name} and name CA", "ref and name CA", cycles=0); cmd.delete("ref")
    style(name); cmd.set_view(view)
    st = next(iter(rows[step]["states"].values())) if step in rows else {}
    hyd, chg, sl = st.get("sol_hyd"), st.get("sol_chg"), st.get("sol_loss")
    mut = rows[step]["mutations"] if step in rows else ""
    title = f"step {step}" + (f" | exposed hydrophobic {hyd:.3f} | exposed charged {chg:.3f} | sol_loss {sl:.4f}" if hyd is not None else "") + (f" | {mut}" if mut and mut != "none" else "")
    cmd.set_title(name, 1, title)
    cmd.save(os.path.join(out, name + ".pse"))
    tsv.append("\t".join(str(x) for x in (name, step, f"{hyd:.4f}" if hyd is not None else "", f"{chg:.4f}" if chg is not None else "", f"{sl:.4f}" if sl is not None else "",
                                          f"{st.get('plddt', 0):.3f}", f"{st.get('ptm', 0):.3f}", mut)))
    print("wrote", name + ".pse", title, flush=True)
open(os.path.join(out, "summary.tsv"), "w").write("\n".join(tsv) + "\n")
print("done", len(files), "sessions ->", out)
