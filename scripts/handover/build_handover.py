"""build_handover.py: data + xlsx for the testing-company handover, designs and controls in ONE table (no prose, no PDF).

Outputs in out_dir (batch folder), all prefixed with the batch id:
  <batch_id>_sequences_EN.xlsx / _ZH.xlsx  (one sheet named batch id; name + sequence only; each control directly after its parent)
  <batch_id>_metrics.tsv, <batch_id>_metrics.README.txt
Inputs: configs/handover_sets.yaml (picks, controls, master_cols, glycan_score; optional keep_list = design names to ship, force_controls = designs whose control is shipped even if fold_weak). Deterministic (no randomness).
MW/pI: Biopython ProteinAnalysis (average masses; IsoelectricPoint, EMBOSS-like pK set).
Run with a Python that has biopython, openpyxl, pyyaml (Mac: /opt/anaconda3/bin/python3).
"""
import argparse
import csv
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

from Bio.SeqUtils.ProtParam import ProteinAnalysis
from openpyxl import Workbook

from batch import DEFAULT_CONFIG, ROOT, load_config

XLSX_HEADERS = {"en": ("name", "sequence"), "zh": ("名称", "序列")}
METRIC_COLS = ["name", "length_aa", "mw_kda", "pi", "plddt", "iptm", "ipsae", "rmsd_ca", "interface_energy", "glycan_block_score"]
FMT = {"mw_kda": "{:.2f}", "pi": "{:.2f}", "plddt": "{:.2f}", "iptm": "{:.4f}", "ipsae": "{:.4f}",
       "rmsd_ca": "{:.4f}", "interface_energy": "{:.3f}", "glycan_block_score": "{:.2f}"}
NA_COLS = ["plddt", "iptm", "ipsae", "interface_energy", "glycan_block_score"]   # not computed for controls
CONTROL_COLS = ["name", "parent_name", "sequence", "status", "rmsd_to_parent_relaxed"]
SHIPPED = {"ok", "ok_relaxed_omit"}   # fold_weak picks get no control row
README = [
    ("name", "Design BB##-X (BB## = backbone, letter = sequence on that backbone); control '<design>-ctl' is listed directly under its design."),
    ("length_aa", "length of the shipped construct sequence (including its AF3-validated N- or C-terminal His6 + linker tag intact; no additional tag or post-translational modification), amino acids."),
    ("mw_kda", "kDa, average molecular mass of the shipped construct sequence (including its AF3-validated N- or C-terminal His6 + linker tag intact; no additional tag or post-translational modification), Biopython ProteinAnalysis.molecular_weight, 2 decimals."),
    ("pi", "theoretical isoelectric point of the shipped construct sequence (including its AF3-validated N- or C-terminal His6 + linker tag intact; no additional tag or post-translational modification), Biopython ProteinAnalysis.isoelectric_point (EMBOSS-like pK set), 2 decimals."),
    ("plddt", "designs: server master_table.tsv:plddt_binder (copied to master_cols.tsv), mean binder pLDDT of the predicted complex, 0-100. Controls: N/A."),
    ("iptm", "designs: picks.tsv:iptm, predicted complex interface score, 0-1. Controls: N/A."),
    ("ipsae", "designs: picks.tsv:ipsae, interface score, 0-1. Controls: N/A."),
    ("rmsd_ca", "Angstrom, binder CA RMSD. Designs: picks.tsv:rmsd_binder_ca, binder in the predicted complex vs the designed backbone. "
                "Controls: controls.tsv:rmsd_to_parent_relaxed, binder-alone prediction vs its parent design (relaxed parent structure; "
                "this is also the reference used for the control status, make_controls.py)."),
    ("interface_energy", "designs: server master_table.tsv:E_n624_10A. tmol energy (Rosetta-like units, negative = favourable, NOT kcal/mol, NOT a measured affinity) "
                         "between target residue N624 and binder residues within 10 A, on the fast-relaxed refolded complex "
                         "(scripts/design/tmol_n624_energy.py --mode fast). Local to N624. Comparable only between these designs. Controls: N/A."),
    ("glycan_block_score", "designs: server glycan_block_table.tsv:glycan_block_score_v2 (copied as two columns to glycan_block_score.tsv), 2 decimals. "
                           "Mean fraction of glycan heavy atoms (beyond the first sugar) within 1.7 A of the binder, dominant glycoform of the production batch. "
                           "Relative ranking only, not a prediction of true blocking. Controls: N/A."),
    ("N/A", "not computed (all controls: plddt, iptm, ipsae, interface_energy, glycan_block_score)."),
]
log = logging.getLogger("build_handover")


def mw_pi(seq: str) -> tuple[float, float]:
    """Average molecular weight in kDa and theoretical pI of the shipped construct sequence (His6 + linker tag intact)."""
    pa = ProteinAnalysis(seq)
    return pa.molecular_weight() / 1000.0, pa.isoelectric_point()


def read_tsv(path: Path, need: list[str] | None = None) -> list[dict]:
    """Read a TSV; if `need` is given, raise a clear ValueError when columns are missing."""
    with open(path, newline="", encoding="utf-8") as fh:
        rd = csv.DictReader(fh, delimiter="\t")
        missing = [c for c in need or [] if c not in (rd.fieldnames or [])]
        if missing:
            raise ValueError(f"{path}: missing required columns {missing} (found {rd.fieldnames}); wait for the final file")
        return list(rd)


def _row(name, seq, rmsd, **vals) -> dict:
    mw, pi = mw_pi(seq)
    r = {"name": name, "sequence": seq, "length_aa": len(seq), "mw_kda": mw, "pi": pi, "rmsd_ca": rmsd}
    r.update({c: vals.get(c, "N/A") for c in NA_COLS})
    return r


def read_keep_list(path: Path) -> list[str]:
    """Design names, one per line ('#' comments and blank lines ignored)."""
    lines = (l.split("#", 1)[0].strip() for l in path.read_text(encoding="utf-8").splitlines())
    return [l for l in lines if l]


def filter_picks(picks: list[dict], cfg: dict) -> list[dict]:
    """Restrict picks to cfg['keep_list'] (optional; absent/empty = all picks). Unknown names raise."""
    if not cfg.get("keep_list"):
        return picks
    keep = read_keep_list(ROOT / cfg["keep_list"])
    unknown = sorted(set(keep) - {p["name"] for p in picks})
    if unknown or len(set(keep)) != len(keep):
        raise ValueError(f"keep_list problem: unknown {unknown}, duplicates {len(keep) - len(set(keep))}")
    return [p for p in picks if p["name"] in set(keep)]


def load_rows(cfg: dict) -> list[dict]:
    """Designs (each followed by its shipped '-ctl' control). Fails loudly on missing/mismatched inputs."""
    master = {r["design_id"]: r for r in read_tsv(ROOT / cfg["master_cols"])}
    glyc = {r["name"]: float(r["glycan_block_score_v2"])
            for r in read_tsv(ROOT / cfg["glycan_score"], ["name", "glycan_block_score_v2"])}
    all_picks = read_tsv(ROOT / cfg["picks"])
    picks = filter_picks(all_picks, cfg)
    ctl_rows = read_tsv(ROOT / cfg["controls"], CONTROL_COLS)
    ctl = {r["name"]: r for r in ctl_rows}
    names = {p["name"] for p in picks}
    uncovered = [n for n in names if f"{n}-ctl" not in ctl]
    if uncovered:
        raise ValueError(f"{cfg['controls']} has no '-ctl' row for {len(uncovered)} of {len(names)} picks (e.g. {sorted(uncovered)[:3]}); wait for the final file")
    all_names = {p["name"] for p in all_picks}
    stray = [r["name"] for r in ctl_rows if r["name"].endswith("-ctl") and r["parent_name"] not in all_names]
    if stray:
        raise ValueError(f"controls with unknown parent: {stray}")
    rows = []
    for p in picks:
        m, seq = master[p["design_id"]], p["sequence"]
        if m["sequence"] != seq or int(p["binder_len"]) != len(seq):
            raise ValueError(f"sequence/length mismatch for {p['name']}")
        rows.append(_row(p["name"], seq, float(p["rmsd_binder_ca"]), plddt=float(m["plddt_binder"]), iptm=float(p["iptm"]),
                         ipsae=float(p["ipsae"]), interface_energy=float(m["E_n624_10A"]), glycan_block_score=glyc[p["name"]]))
        c = ctl[f"{p['name']}-ctl"]
        if c["parent_name"] != p["name"]:
            raise ValueError(f"{c['name']}: parent_name {c['parent_name']} != {p['name']}")
        if c["status"] in SHIPPED or p["name"] in cfg.get("force_controls", []):
            rows.append(_row(c["name"], c["sequence"], float(c["rmsd_to_parent_relaxed"])))
    return rows


def write_xlsx(rows: list[dict], lang: str, path: Path, batch_id: str) -> None:
    wb = Workbook()
    ws = wb.active
    ws.title = batch_id[:31]
    ws.append(XLSX_HEADERS[lang])
    for r in rows:
        ws.append([r["name"], r["sequence"]])
    ws.column_dimensions["A"].width = 16
    ws.column_dimensions["B"].width = 100
    wb.save(path)


def write_metrics(rows: list[dict], path: Path) -> None:
    def cell(r, c):
        v = r[c]
        return "" if v is None else FMT[c].format(v) if c in FMT and not isinstance(v, str) else v
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, delimiter="\t", lineterminator="\n")
        w.writerow(METRIC_COLS)
        w.writerows([cell(r, c) for c in METRIC_COLS] for r in rows)
    path.with_suffix(".README.txt").write_text("\n".join(f"{c}: {d}" for c, d in README) + "\n", encoding="utf-8")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--all", action="store_true", help="ignore keep_list/force_controls (build every pick)")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    if a.all:
        cfg.pop("keep_list", None), cfg.pop("force_controls", None)
    bid = cfg["batch_id"]
    out = ROOT / cfg["out_dir"]
    out.mkdir(parents=True, exist_ok=True)
    (ROOT / "logs").mkdir(exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)sZ %(levelname)s %(message)s",
                        handlers=[logging.FileHandler(ROOT / "logs" / "build_handover.log"), logging.StreamHandler()])
    logging.Formatter.converter = lambda *_: datetime.now(timezone.utc).timetuple()
    rows = load_rows(cfg)
    n_ctl = sum(r["name"].endswith("-ctl") for r in rows)
    log.info("batch %s: %d rows (%d designs + %d controls)", bid, len(rows), len(rows) - n_ctl, n_ctl)
    for lang in ("en", "zh"):
        write_xlsx(rows, lang, out / f"{bid}_sequences_{lang.upper()}.xlsx", bid)
    write_metrics(rows, out / f"{bid}_metrics.tsv")
    log.info("wrote xlsx + metrics in %s", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
