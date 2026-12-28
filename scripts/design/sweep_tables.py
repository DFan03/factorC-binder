"""Helpers for the MPNN setting sweeps (temperature etc.): merge per-setting designs tsvs, summarise the dryrun_table.py table per setting.
Usage:  sweep_tables.py merge <out designs.tsv> <setting>=<designs_tsv> ...   (design_id -> <design>_<setting>_s<k>; C/P hard-checked)
        sweep_tables.py summary <table.tsv> <summary.tsv> [summary_by_design.tsv]
Setting label is parsed from design_id (<design>_<setting>_s<k>), e.g. s0_binder_15_T0.1_s3. stdlib only."""
import csv
import re
import statistics as st
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dryrun_table import check_cp  # noqa: E402

ID_RE = re.compile(r"^(?P<design>.+)_(?P<setting>T[0-9.]+)_s(?P<k>\d+)$")
METRICS = ("iptm", "ptm", "plddt_binder", "rmsd_binder_ca", "ipsae")
FLAGS = ("gate_0.7", "gate_0.8", "bind_pass", "both_pass_0.7", "both_pass_0.8")


def parse_id(design_id: str) -> tuple[str, str]:
    """(source design, setting) from '<design>_<setting>_s<k>'; raises ValueError otherwise."""
    m = ID_RE.match(design_id)
    if not m:
        raise ValueError(f"unparsable design_id {design_id}")
    return m["design"], m["setting"]


def merge(out: str, pairs: list[str]) -> int:
    """Concatenate designs tsvs, renaming ids to include the setting. Returns row count."""
    rows = []
    for p in pairs:
        setting, path = p.split("=", 1)
        for r in csv.DictReader(open(path), delimiter="\t"):
            d, k = r["design_id"].rsplit("_s", 1)
            r["design_id"] = f"{d}_{setting}_s{k}"
            rows.append(r)
    check_cp([r["sequence"] for r in rows])
    ids = [r["design_id"] for r in rows]
    assert len(ids) == len(set(ids)), "duplicate design ids"
    w = csv.DictWriter(open(out, "w"), list(rows[0]), delimiter="\t"); w.writeheader(); w.writerows(rows)
    return len(rows)


def composition(seqs: list[str]) -> dict:
    """Pooled residue composition: Ala fraction, most common residue (+fraction), unique-sequence fraction."""
    cnt = Counter("".join(seqs)); n = sum(cnt.values())
    top, c = cnt.most_common(1)[0]
    return {"frac_ala": cnt["A"] / n, "top_residue": top, "frac_top_residue": c / n, "unique_frac": len(set(seqs)) / len(seqs)}


def summarize(rows: list[dict]) -> dict:
    """One summary row for a group of table rows."""
    out = {"n": len(rows)}
    out.update(composition([r["sequence"] for r in rows]))
    out["n_cp"] = sum(int(r["cp_count"]) for r in rows)
    for m in METRICS:
        v = [float(r[m]) for r in rows]
        out[f"{m}_median"], out[f"{m}_max"] = st.median(v), max(v)
    for f in FLAGS:
        out[f"n_{f}"] = sum(int(r[f]) for r in rows)
    return out


def write(path: str, rows: list[dict]) -> None:
    fmt = lambda v: f"{v:.4f}" if isinstance(v, float) else str(v)
    keys = list(rows[0])
    Path(path).write_text("\t".join(keys) + "\n" + "".join("\t".join(fmt(r[k]) for k in keys) + "\n" for r in rows))


def summary(table: str, out: str, out_by_design: str | None = None) -> list[dict]:
    """Per-setting (and optionally per setting x design) summary of a dryrun_table.py table."""
    rows = list(csv.DictReader(open(table), delimiter="\t"))
    groups: dict = {}
    for r in rows:
        d, s = parse_id(r["design_id"])
        groups.setdefault((s, d), []).append(r)
    by_set: dict = {}
    for (s, _), g in groups.items():
        by_set.setdefault(s, []).extend(g)
    res = [{"setting": s, **summarize(g)} for s, g in sorted(by_set.items(), key=lambda kv: float(kv[0][1:]))]
    write(out, res)
    if out_by_design:
        write(out_by_design, [{"setting": s, "design": d, **summarize(g)} for (s, d), g in sorted(groups.items(), key=lambda kv: (float(kv[0][0][1:]), kv[0][1]))])
    return res


if __name__ == "__main__":
    if sys.argv[1] == "merge":
        print("merged rows", merge(sys.argv[2], sys.argv[3:]))
    else:
        for r in summary(*sys.argv[2:5]):
            print(r)
