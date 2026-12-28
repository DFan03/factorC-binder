"""Generic N-glycan graph builder from Oxford-style names (no project/MS data here).

Returns {"residues": [CCD...], "edges": [[parent, child, parent_atom, child_atom], ...]} in the constructs.json format.
Residue 1 = GlcNAc on Asn. Conventions (defaults for ambiguous notation, to be verified by an expert):
  A1 = GlcNAc on the alpha1-3 arm (GnT-I product); A3 = beta1-2 on both arms + beta1-4 on alpha1-3 arm (GnT-IV);
  A4 = A3 + beta1-6 on alpha1-6 arm; Gal (beta1-4) on antennae in order a(1-3 arm b1-2), b(1-6 arm b1-2), c(b1-4), d(b1-6),
  except G1 on A3 = Gal on the 1-6-arm b1-2 antenna and G2 on A4 = Gal on both b1-2 antennae;
  M4 hybrid keeps the alpha1-3 Man on the alpha1-6 arm; F = core alpha1-6 Fuc; Gn = one GlcNAc only.
"""
import re


def build(name):
    if name == "Gn":
        return {"residues": ["NAG"], "edges": []}
    if name == "M5":
        return {"residues": ["NAG", "NAG", "BMA", "MAN", "MAN", "MAN", "MAN"],
                "edges": [[1, 2, "O4", "C1"], [2, 3, "O4", "C1"], [3, 4, "O3", "C1"], [3, 5, "O6", "C1"],
                          [5, 6, "O3", "C1"], [5, 7, "O6", "C1"]]}
    m = re.fullmatch(r"A(\d)(?:G(\d))?(?:M([45]))?(F?)", name)
    if not m:
        raise ValueError(f"unsupported glycan name {name}")
    a, g, mm, fuc = int(m.group(1)), int(m.group(2) or 0), m.group(3), bool(m.group(4))
    res = ["NAG", "NAG", "BMA", "MAN", "MAN"]
    edges = [[1, 2, "O4", "C1"], [2, 3, "O4", "C1"], [3, 4, "O3", "C1"], [3, 5, "O6", "C1"]]

    def add(code, parent, pa):
        res.append(code)
        edges.append([parent, len(res), pa, "C1"])
        return len(res)
    ant = {}  # antenna label -> residue index of its GlcNAc
    if mm:  # hybrid: 1-3-arm GlcNAc, alpha1-6 arm carries Man (M5: two, M4: one on O3)
        ant["a"] = add("NAG", 4, "O2")
        add("MAN", 5, "O3")
        if mm == "5":
            add("MAN", 5, "O6")
    else:
        order = {1: ["a"], 2: ["a", "b"], 3: ["a", "b", "c"], 4: ["a", "b", "c", "d"]}[a]
        pos = {"a": (4, "O2"), "b": (5, "O2"), "c": (4, "O4"), "d": (5, "O6")}
        for k in order:
            ant[k] = add("NAG", *pos[k])
    gal_order = {0: [], 1: ["b"] if a == 3 else ["a"], 2: ["a", "b"], 3: ["a", "b", "c"], 4: ["a", "b", "c", "d"]}[g]
    if g == 1 and a == 3:
        gal_order = ["b"]
    for k in gal_order:
        add("GAL", ant[k], "O4")
    if fuc:
        add("FUC", 1, "O6")
    return {"residues": res, "edges": edges}


def chai_string(g):
    kids = {}
    for p, c, pa, ca in g["edges"]:
        kids.setdefault(p, []).append((c, int(pa[1:]), int(ca[1:])))

    def rec(i):
        return g["residues"][i - 1] + "".join(f"({s}-{d} {rec(c)})" for c, s, d in kids.get(i, []))
    return rec(1)


if __name__ == "__main__":
    for n in ["Gn", "A1G0F", "A2G0F", "A3G0F", "A4G0F", "A2G2F", "A3G1F", "A3G3F", "A4G2F", "A1G0M5F", "A1G0M4F", "M5"]:
        print(n, chai_string(build(n)))
