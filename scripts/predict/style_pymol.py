"""Style prediction CIFs and save PyMOL sessions (.pse) so they open already labelled.
Run in env `pymol` (PyMOL 2.5, same major as the Mac app):  python style_pymol.py <run_dir> [--tool chai1]
For every <run_dir>/<tool>/<construct>/seed-*/pred.model_idx_*.cif writes <same name>.styled.pse next to it.
- residue numbers converted to UniProt P28175 numbering using manifest.json (cif numbering is 1..n per chain)
- cartoon coloured by pLDDT (B-factor, AlphaFold colours), key Asn N523/N624/N767 magenta sticks + labels,
  other annotated Asn (534, 740, 912) yellow sticks, glycans/ligands as green sticks, waters hidden
"""
import argparse, glob, json, os, sys
from pymol import cmd

KEY, OTHER = [523, 624, 767], [534, 740, 912]
MANIFEST = "<DATA_ROOT>/pd/inputs/factorC/manifest.json"


def style(cif, entry):
    obj = "pred"
    cmd.reinitialize(); cmd.load(cif, obj)
    for ch in entry["chains"]:   # local 1..n -> UniProt numbering
        cmd.alter(f"{obj} and polymer and chain {ch['id']}", f"resi=str(int(resi)+{ch['start']-1})")
    cmd.sort(); cmd.hide("everything"); cmd.bg_color("white")
    cmd.show("cartoon", f"{obj} and polymer"); cmd.set("cartoon_fancy_helices", 1)
    cmd.set_color("pl_vh", [0.0, 0.325, 0.839]); cmd.set_color("pl_h", [0.396, 0.796, 0.953])
    cmd.set_color("pl_m", [1.0, 0.859, 0.075]); cmd.set_color("pl_l", [1.0, 0.490, 0.271])
    cmd.color("pl_l", f"{obj} and polymer")   # <=50, then override upwards
    for lo, col in ((50, "pl_m"), (70, "pl_h"), (90, "pl_vh")):
        cmd.color(col, f"{obj} and polymer and b > {lo}")
    key = "+".join(map(str, KEY)); oth = "+".join(map(str, OTHER))
    cmd.select("key_Asn", f"{obj} and polymer and resi {key} and resn ASN")
    cmd.select("other_Asn", f"{obj} and polymer and resi {oth} and resn ASN")
    cmd.show("sticks", "key_Asn or other_Asn"); cmd.color("magenta", "key_Asn"); cmd.color("yellow", "other_Asn")
    cmd.util.cnc("key_Asn or other_Asn")
    cmd.label("key_Asn and name CA", '"N"+resi')
    cmd.label("other_Asn and name CA", '"N"+resi')
    cmd.set("label_size", 18); cmd.set("label_color", "black")
    cmd.select("glycans", f"{obj} and not polymer and not resn HOH")
    cmd.show("sticks", "glycans"); cmd.color("green", "glycans"); cmd.util.cnc("glycans")
    cmd.hide("everything", f"{obj} and resn HOH")
    cmd.orient(obj)
    out = cif[:-4] + ".styled.pse"; cmd.save(out); return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("run_dir"); ap.add_argument("--tool", default="chai1")
    a = ap.parse_args()
    man = {e["name"]: e for e in json.load(open(MANIFEST))["entries"]}
    n = 0
    for cif in sorted(glob.glob(f"{a.run_dir}/{a.tool}/*/seed-*/pred.model_idx_*.cif")):
        name = cif.split("/")[-3]
        if name not in man: print("skip (not in manifest)", name); continue
        if os.path.exists(cif[:-4] + ".styled.pse") and os.path.getmtime(cif[:-4] + ".styled.pse") > os.path.getmtime(cif): continue
        print(style(cif, man[name])); n += 1
    print("styled", n)
