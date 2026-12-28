"""Type `r` in PyMOL: cycles through the current folder with F1 (prev) / F2 (next).
MARKING (one key press each): F4 = mark the shown design, F3 = remove the mark from the shown design. The title bar shows [MARKED] and the running count.
Marks are saved at once, after every key press, to <folder>/marked_designs.tsv (tab-separated: design_id, marked_utc, note, + the summary.tsv columns of that design)
and <folder>/selected_designs.list (names only). Re-opening the folder reloads the marks, so you can stop and continue; nothing is lost.
Commands: cyc <folder>, cyc_goto <name|number>, cyc_good (print marks), cyc_unmark [name] (remove one by name, default the shown design),
cyc_note "text" (free-text note on the shown design, e.g. why), cyc_unmark_all confirm (clear everything, needs the word confirm).
If the folder has .pse sessions (rendered designs, scripts/design/render_complexes.py) they are cycled with their render styling
(target dark green / interface light green, binder dark blue / interface light blue, N624 red, yellow polar contacts) and the
row of summary.tsv is shown. If it has no .pse but has .cif (or .pdb + .cif) files they are cycled with the same styling; a folder with ONLY
.pdb files still runs your own pymol_functions_cycle.py (so `r` works everywhere). Old script: `r0`.
"""
import os, re, csv, glob
from datetime import datetime, timezone
from pymol import cmd

S = {"dir": None, "files": [], "i": -1, "meta": {}, "marks": {}}   # marks: name -> {"marked_utc": ..., "note": ...} (insertion order = marking order)
TSV, LIST = "marked_designs.tsv", "selected_designs.list"


def _nat(p):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", os.path.basename(p))]


def _name(f):
    return os.path.splitext(os.path.basename(f))[0]


def _utc():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _load_marks():
    """Marks from an earlier session of this folder (the TSV; else the old names-only list)."""
    S["marks"] = {}
    t, l = os.path.join(S["dir"], TSV), os.path.join(S["dir"], LIST)
    if os.path.exists(t):
        for r in csv.DictReader(open(t), delimiter="\t"):
            S["marks"][r["design_id"]] = {"marked_utc": r.get("marked_utc", ""), "note": r.get("note", "")}
    elif os.path.exists(l):
        for n in open(l).read().split():
            S["marks"][n] = {"marked_utc": "", "note": ""}


def _save_marks():
    """Rewrite both files from memory (one writer, so a removal really removes)."""
    cols = []
    for n in S["marks"]:
        for k in S["meta"].get(n, {}):
            if k not in cols and k != next(iter(S["meta"][n])): cols.append(k)
    with open(os.path.join(S["dir"], TSV), "w", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n"); w.writerow(["design_id", "marked_utc", "note"] + cols)
        for n, m in S["marks"].items():
            w.writerow([n, m["marked_utc"], m["note"].replace("\t", " ").replace("\n", " ")] + [S["meta"].get(n, {}).get(k, "") for k in cols])
    with open(os.path.join(S["dir"], LIST), "w") as f:
        f.write("".join(n + "\n" for n in S["marks"]))


def _style(name):
    cmd.hide("everything")
    cmd.show("cartoon", "polymer.protein")
    cmd.bg_color("white")
    has_a = cmd.count_atoms("chain A") > 0
    has_b = cmd.count_atoms("chain B") > 0
    if has_a:
        cmd.color("forest", "chain A")
    if has_b:
        cmd.color("marine", "chain B")

    orient_parts = []
    if has_a and has_b:
        cmd.select("tif", "byres (chain A within 5 of chain B)")
        cmd.select("bif", "byres (chain B within 5 of chain A)")
        if cmd.count_atoms("tif") > 0:
            cmd.color("palegreen", "tif")
            orient_parts.append("tif")
        if cmd.count_atoms("bif") > 0:
            cmd.color("lightblue", "bif")
            orient_parts.append("bif")
        if orient_parts:
            cmd.show("sticks", "(tif or bif) and not hydrogens")
            cmd.set("stick_radius", 0.12)
        cmd.distance("polar", "chain A and (elem N+O)", "chain B and (elem N+O)", 3.5, mode=0)
        cmd.hide("labels", "polar")
        cmd.color("yellow", "polar")

    cmd.select("site", "chain A and resi 624 and resn ASN")
    if cmd.count_atoms("site") > 0:
        cmd.show("sticks", "site")
        cmd.set("stick_radius", 0.25, "site")
        cmd.color("red", "site and elem C")
        cmd.label("site and name CA", '"N624 (glycan site)"')
        orient_parts.append("site")

    gly_sel = "not polymer.protein and not solvent and not inorganic"
    has_gly = cmd.count_atoms(gly_sel) > 0
    has_gif = False
    if has_gly:
        cmd.select("glycan", gly_sel)
        orient_parts.append("glycan")
        cmd.show("sticks", "glycan")
        cmd.set("stick_radius", 0.20, "glycan")
        cmd.set("valence", 0)
        cmd.color("orange", "glycan and elem C")
        cmd.color("marine", "glycan and resn NAG and elem C")
        cmd.color("forest", "glycan and resn MAN+BMA and elem C")
        cmd.color("gold", "glycan and resn GAL and elem C")
        cmd.color("firebrick", "glycan and resn FUC and elem C")
        cmd.color("magenta", "glycan and resn SIA+SLB and elem C")
        cmd.color("blue", "glycan and elem N")
        cmd.color("red", "glycan and elem O")

        cmd.select("gif", "byres (polymer.protein within 5 of glycan)")
        has_gif = cmd.count_atoms("gif") > 0
        if has_gif:
            orient_parts.append("gif")
            cmd.color("palecyan", "gif and not chain A and not chain B")
            if has_a:
                cmd.color("palegreen", "gif and chain A")
            if has_b:
                cmd.color("lightblue", "gif and chain B")
            cmd.show("sticks", "gif and (sidechain or name CA) and not hydrogens")
            cmd.set("stick_radius", 0.14, "gif")
            cmd.color("blue", "gif and (sidechain or name CA) and elem N")
            cmd.color("red", "gif and (sidechain or name CA) and elem O")
            cmd.color("yellow", "gif and (sidechain or name CA) and elem S")

        cmd.distance("polar_glycan", "polymer.protein", "glycan", 3.5, mode=2)
        cmd.hide("labels", "polar_glycan")
        cmd.color("tv_green", "polar_glycan")
        cmd.set("dash_width", 2.5, "polar_glycan")

    if has_gly and not has_a:
        focus = "gif or glycan" if has_gif else "glycan"
        cmd.orient(focus)
        cmd.zoom(focus, 8)
    else:
        cmd.orient(" or ".join(orient_parts) if orient_parts else name)
    cmd.deselect()


def cyc(folder=".", pattern="*"):
    folder = os.path.expanduser(folder)
    files = sorted(glob.glob(os.path.join(folder, pattern + ".pse")), key=_nat)
    if not files:
        files = sorted(glob.glob(os.path.join(folder, pattern + ".pdb")) + glob.glob(os.path.join(folder, pattern + ".cif")), key=_nat)
    if not files:
        print("no .pse/.pdb/.cif files in", folder); return
    S.update(dir=folder, files=files, i=-1, meta={})
    t = os.path.join(folder, "summary.tsv")
    if os.path.exists(t):
        S["meta"] = {r[next(iter(r))]: r for r in csv.DictReader(open(t), delimiter="\t")}
    _load_marks()
    print(f"{len(files)} structures, {len(S['marks'])} already marked; F1 prev, F2 next, F4 mark, F3 remove mark")
    _go(1)


def _go(d):
    if not S["files"]: print("run: cyc <folder> first"); return
    S["i"] = (S["i"] + d) % len(S["files"]); _show()


def _show():
    f = S["files"][S["i"]]; name = _name(f)
    if f.endswith(".pse"):
        cmd.load(f)
    else:
        cmd.reinitialize(); cmd.load(f, name); _style(name)
    m = S["meta"].get(name)
    line = " | ".join(f"{k}={v}" for k, v in m.items() if k != next(iter(m))) if m else ""
    flag = "  [MARKED]" if name in S["marks"] else ""
    cmd.wizard("message", f"{S['i']+1}/{len(S['files'])}  {name}{flag}   ({len(S['marks'])} marked; F4 mark, F3 remove)", line)
    print(f"{S['i']+1}/{len(S['files'])} {name}{flag}  {line}")


def cyc_next(): _go(1)
def cyc_prev(): _go(-1)


def cyc_goto(x):
    names = [_name(f) for f in S["files"]]
    S["i"] = (int(x) - 1) if str(x).isdigit() and str(x) not in names else names.index(x); _show()


def cyc_mark():
    """F4: mark the shown design (saved at once; marking twice keeps the first time and note)."""
    if not S["files"]: return
    name = _name(S["files"][S["i"]])
    if name not in S["marks"]: S["marks"][name] = {"marked_utc": _utc(), "note": ""}
    _save_marks(); print("MARKED:", name, f"({len(S['marks'])} total)"); _show()


def cyc_unmark(name=None):
    """F3 (no argument): remove the mark from the shown design. cyc_unmark <name>: remove that one."""
    if not S["files"]: return
    name = name or _name(S["files"][S["i"]])
    if S["marks"].pop(name, None) is None: print("not marked:", name)
    else: print("mark removed:", name, f"({len(S['marks'])} left)")
    _save_marks(); _show()


def cyc_note(text=""):
    """Attach a note to the shown design (marks it if it is not yet marked)."""
    if not S["files"]: return
    name = _name(S["files"][S["i"]])
    S["marks"].setdefault(name, {"marked_utc": _utc(), "note": ""})["note"] = str(text)
    _save_marks(); print("note saved on", name); _show()


def cyc_unmark_all(confirm=""):
    if confirm != "confirm": print("this clears ALL marks; run: cyc_unmark_all confirm"); return
    S["marks"] = {}; _save_marks(); print("all marks removed"); _show()


def cyc_good():
    print(len(S["marks"]), "marked:", ", ".join(S["marks"]))


cmd.extend("cyc", cyc); cmd.extend("cyc_goto", cyc_goto); cmd.extend("cyc_good", cyc_good)
cmd.extend("cyc_unmark", cyc_unmark); cmd.extend("cyc_note", cyc_note); cmd.extend("cyc_unmark_all", cyc_unmark_all)
cmd.set_key("F1", cyc_prev); cmd.set_key("F2", cyc_next); cmd.set_key("F3", cyc_unmark); cmd.set_key("F4", cyc_mark)


def _use_this_viewer():
    """.pse or .cif in the working dir -> this viewer (it cycles .pse, else .pdb + .cif together); .pdb only -> old script"""
    return bool(glob.glob("*.pse") or glob.glob("*.cif"))


def r():
    """what `r` does: .pse or .cif in the working dir -> this viewer, else (pdb only) the old cycle script"""
    if _use_this_viewer():
        cyc(".")
    else:
        cmd.do("run ~/scripts/pymol_functions_cycle.py")


cmd.extend("r", r)
if _use_this_viewer():
    cyc(".")   # `run` of this file starts cycling the working dir straight away, like the old script
else:
    cmd.do("run ~/scripts/pymol_functions_cycle.py")
