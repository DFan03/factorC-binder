"""two PNG views (with colour legend) from the aligned sessions in factorC_all. Run in env pymol:
  QT_QPA_PLATFORM=offscreen python make_figures.py [--out DIR] [--frames 36]
Per group: <group>_aligned (all models, structure only; enzyme keeps glycans), and for subunit groups
<group>_glycostates (one tool, colour = glycan state, zoomed on the glycosylated Asn)."""
import argparse, csv, os, re
from pymol import cmd
from PIL import Image, ImageDraw, ImageFont

SITES = [523, 534, 624, 740, 767, 912]
STATE_COL = {"bare": "marine", "NAG": "orange", "M3G2": "forest"}
W, H = 1000, 800
RAY = int(os.environ.get('RAY', '0'))   # 0 = fast screenshot-style draw (seconds); RAY=1 for ray-traced publication images


def rgb(name):
    return tuple(int(round(255 * x)) for x in cmd.get_color_tuple(name))


def legend(img, entries, title):
    d = ImageDraw.Draw(img); f = ImageFont.load_default()
    y = 10; d.text((10, y), title, fill=(0, 0, 0), font=f); y += 18
    for lab, col in entries:
        d.rectangle([10, y, 26, y + 12], fill=rgb(col), outline=(0, 0, 0)); d.text((34, y), lab, fill=(0, 0, 0), font=f); y += 17
    return img


def render(pse, objs_on, entries, title, out, frames, zoom_sel=None, glycans=True, sticks=True):
    cmd.reinitialize(); cmd.load(pse); cmd.bg_color("white")
    allo = [o for o in cmd.get_names("objects")]
    for o in allo:
        if o == "UniProt_AFDB_control": continue
        cmd.disable(o) if o not in objs_on else cmd.enable(o)
        if not glycans: cmd.hide("sticks", f"{o}"); cmd.hide("lines", o)
    cmd.set("ray_opaque_background", 1); cmd.set("antialias", 2); cmd.set("label_size", 14)
    if zoom_sel:   # zoomed glycan-state views: label only the target Asn, once (control), keeps labels apart
        cmd.label("UniProt_AFDB_control", ""); cmd.label("UniProt_AFDB_control and name CA and resi 523+624+767", '"N"+resi')
    tgt = "UniProt_AFDB_control and name CA and resi " + "+".join(map(str, SITES))
    if cmd.count_atoms(tgt) == 0: tgt = "UniProt_AFDB_control and name CA"
    cmd.orient(tgt)
    # make sure the target residues are on the camera side of the protein (else flip 180 deg)
    R = cmd.get_view()[:9]; zc = lambda sel: sum(R[6] * x + R[7] * y + R[8] * z for x, y, z in [[sum(c) / len(c) for c in zip(*cmd.get_model(sel).get_coord_list())]])
    if zc(tgt) < zc("visible and name CA"): cmd.turn("y", 180)
    for k, ang in ((1, 0), (2, 45)):
        if ang: cmd.turn("y", ang)
        if zoom_sel: cmd.zoom(zoom_sel, 14)
        else: cmd.zoom("visible")
        cmd.png(f"{out}_view{k}.png", W, H, ray=RAY)
        legend(Image.open(f"{out}_view{k}.png").convert("RGB"), entries, title).save(f"{out}_view{k}.png")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="<DATA_ROOT>/pd/runs/factorC_all"); ap.add_argument("--frames", type=int, default=0)
    a = ap.parse_args(); fig = f"{a.out}/figures"; os.makedirs(fig, exist_ok=True)
    rows = list(csv.DictReader(open(f"{a.out}/index.tsv"), delimiter="\t"))
    for g in sorted({r["session"] for r in rows}):
        rs = [r for r in rows if r["session"] == g]; pse = f"{a.out}/factorC_{g}.pse"
        ent = [("UniProt AFDB (control)", "grey70")] + [(f'{r["tool"]} {r["construct"]}', r["colour_in_session"]) for r in rs]
        objs = [f'{r["tool"]}__{r["construct"]}' for r in rs]
        render(pse, objs, ent, f"{g}: aligned models", f"{fig}/{g}_aligned", a.frames, glycans=(g == "enzyme"))
        if g == "enzyme": continue
        # glycan states: one tool at a time, colour by state, zoom on the glycosylated Asn
        for tool in sorted({r["tool"] for r in rs}):
            ts = [r for r in rs if r["tool"] == tool]
            if len({re.sub(r"^.*?_", "", r["construct"]) for r in ts}) < 2: continue
            ent2 = [("UniProt AFDB (control)", "grey70")]; objs2 = []
            cmd.reinitialize(); cmd.load(pse)
            for r in ts:
                st = "bare" if r["construct"].endswith("bare") else ("M3G2" if "M3G2" in r["construct"] else "NAG")
                o = f'{tool}__{r["construct"]}'; cmd.color(STATE_COL[st], o); cmd.util.cnc(o); objs2.append(o)
                ent2.append((f'{r["construct"]}', STATE_COL[st]))
            tmp = f"{a.out}/.tmp_{g}_{tool}.pse"; cmd.save(tmp)
            sel = "(" + " or ".join(f"{o} and resn ASN+NAG+MAN+BMA+FUC+GAL+SIA and resi {'+'.join(map(str, SITES))}" for o in objs2) + ") or (not polymer and (" + " or ".join(objs2) + "))"
            render(tmp, objs2, ent2, f"{g} ({tool}): glycan state", f"{fig}/{g}_{tool}_glycostates", a.frames, zoom_sel=sel)
            os.remove(tmp)
    print("figures in", fig)

main()
