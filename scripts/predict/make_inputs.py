#!/usr/bin/env python3
"""Generate all Factor C prediction inputs (AF3 json, Chai-1 fasta+restraints, Boltz-2 yaml) + manifest.

Runs on the work server (stdlib only; pandas only for --msa-variants). The target sequence is read from
--fasta and written only into the input files under --out; it is never printed or logged.

Stage A (no MSA yet):   make_inputs.py
Stage B (after the AF3 data pipeline produced <name>_data.json for the full-length chain):
                        make_inputs.py --af3-msa-json <..._data.json> [--msa-variants]
Stage B embeds the full-length MSA, cropped to each construct, into the AF3 json files (templates only kept
for the full-length chain) and, with --msa-variants, also writes a3m (Boltz-2) / aligned.pqt (Chai-1) files
and the extra '<name>__msa' rows.
"""
import argparse
import csv
import hashlib
import json
import string
import sys
from pathlib import Path

import glycan_lib

REPO = Path(__file__).resolve().parents[2]
DEFAULT_CFG = REPO / "configs" / "predict" / "constructs.json"
DEFAULT_FASTA = REPO / "reference" / "p28175.fasta"
DEFAULT_OUT = Path("<DATA_ROOT>/pd/inputs/factorC")
AF3_JSON_VERSION = 2


# ---------------------------------------------------------------- construct logic
def read_fasta(path):
    lines = [ln.strip() for ln in Path(path).read_text().splitlines() if ln.strip()]
    heads = [ln for ln in lines if ln.startswith(">")]
    if len(heads) != 1:
        sys.exit(f"expected exactly one FASTA record in {path}")
    return "".join(ln for ln in lines if not ln.startswith(">")).upper()


def build_constructs(cfg):
    """Return list of dicts: name, chains [{id,start,end}], sites (annotated sites inside), key_sites."""
    lo, hi, flank = cfg["mature_start"], cfg["mature_end"], cfg["flank"]
    out = []
    for name, spec in cfg["constructs"].items():
        f = flank if spec.get("flank", True) else 0
        chains = []
        for i, (s, e) in enumerate(spec["chains"]):
            chains.append({"id": string.ascii_uppercase[i], "start": max(lo, s - f), "end": min(hi, e + f)})
        inside = [n for n in cfg["sites_annotated"] if any(c["start"] <= n <= c["end"] for c in chains)]
        out.append({"name": name, "chains": chains, "sites": inside,
                    "key_sites": [n for n in inside if n in cfg["sites_key"]],
                    "glycans": spec.get("glycans", True), "note": spec.get("note", "")})
    return out


def locate(chains, site):
    """Full-precursor residue number -> (chain id, 1-based index within that chain)."""
    for c in chains:
        if c["start"] <= site <= c["end"]:
            return c["id"], site - c["start"] + 1
    raise ValueError(f"site {site} not in construct")


def check_sequons(seq, cfg):
    assert len(seq) == 1019, f"unexpected sequence length {len(seq)}"
    for n in cfg["sites_annotated"]:
        assert seq[n - 1] == "N" and seq[n + 1] in "ST" and seq[n] != "P", f"N{n} is not an N-X-S/T sequon"


def glycan_variants(con, cfg):
    """[(tag, sites, glycan_key or None)]: bare; each key site; all key sites together (if >=2); x each glycan."""
    out = [("bare", (), None)]
    if not cfg.get("glycan_states", True):
        return out  # stage 1: bare only
    if not con["glycans"] or not con["key_sites"]:
        return out
    groups = [(n,) for n in con["key_sites"]]
    if len(con["key_sites"]) > 1:
        groups.append(tuple(con["key_sites"]))
    for g in cfg["glycans"]:
        for sites in groups:
            out.append(("-".join(f"N{n}" for n in sites) + "_" + g, sites, g))
    return out


def site_glycans(sites, gkey, cfg):
    """{site: glycan dict}. gkey is one library key for all sites, or {site: glycan name} (glycan_lib names)."""
    if isinstance(gkey, dict):
        return {n: glycan_lib.build(gkey[n]) for n in sites}
    return {n: cfg["glycans"][gkey] for n in sites}


def state_variants(con, states):
    """Site-specific states (server-only config {site: [glycan names]}): one glycan at one key site, rest bare."""
    if not con["glycans"]:
        return []
    return [(f"N{n}_{g}", (n,), {n: g}) for n in con["key_sites"] for g in states.get(str(n), [])]


def chai_glycan_string(g):
    """Chai-1 branched glycan string built from residues+edges, e.g. NAG(4-1 NAG(4-1 BMA(3-1 MAN)(6-1 MAN)))."""
    kids = {}
    for p, c, sa, da in g["edges"]:
        kids.setdefault(p, []).append((c, int(sa[1:]), int(da[1:])))

    def rec(i):
        return g["residues"][i - 1] + "".join(f"({s}-{d} {rec(c)})" for c, s, d in kids.get(i, []))
    return rec(1)


# ---------------------------------------------------------------- MSA helpers
def seq_hash(seq):
    return hashlib.sha256(seq.upper().encode()).hexdigest()


def parse_a3m(text):
    recs, head, buf = [], None, []
    for ln in text.splitlines():
        if ln.startswith(">"):
            if head is not None:
                recs.append((head, "".join(buf)))
            head, buf = ln, []
        elif ln.strip():
            buf.append(ln.strip())
    if head is not None:
        recs.append((head, "".join(buf)))
    return recs


def crop_row(row, s, e):
    """Crop one a3m row to query columns [s, e) (0-based); keep insertions (lowercase) between kept columns."""
    out, col = [], 0
    for ch in row:
        if ch.islower():
            if s < col < e:
                out.append(ch)
            continue
        if s <= col < e:
            out.append(ch)
        col += 1
    return "".join(out)


def crop_a3m(text, s, e):
    """Crop a3m text to query columns [s, e); drops hits with no aligned residue in the window."""
    recs = parse_a3m(text)
    kept = []
    for i, (h, r) in enumerate(recs):
        c = crop_row(r, s, e)
        if i == 0 or c.replace("-", "").upper():
            kept.append(f"{h}\n{c}")
    return "\n".join(kept) + "\n"


# ---------------------------------------------------------------- per-tool writers
def af3_json(name, seqs, con, variant, cfg, seeds, msa_src):
    """seqs: {chain id: sequence}. msa_src: None or (msa dict from cached data json, mature_start)."""
    sequences, bonds = [], []
    for c in con["chains"]:
        prot = {"id": c["id"], "sequence": seqs[c["id"]]}
        if msa_src is not None:
            full, m0 = msa_src
            a, b = c["start"] - m0, c["end"] - m0 + 1
            if (c["start"], c["end"]) == (cfg["mature_start"], cfg["mature_end"]):
                prot.update({k: full.get(k) for k in ("unpairedMsa", "pairedMsa", "templates")})
            else:
                prot["unpairedMsa"] = crop_a3m(full["unpairedMsa"], a, b)
                prot["pairedMsa"] = crop_a3m(full["pairedMsa"], a, b) if full.get("pairedMsa") else ""
                prot["templates"] = []
        sequences.append({"protein": prot})
    _tag, sites, gkey = variant
    next_id = len(con["chains"])
    gm = site_glycans(sites, gkey, cfg)
    for site in sites:
        gid = string.ascii_uppercase[next_id]
        next_id += 1
        g = gm[site]
        sequences.append({"ligand": {"id": gid, "ccdCodes": g["residues"]}})
        pid, idx = locate(con["chains"], site)
        bonds.append([[pid, idx, cfg["glycan_link"]["protein_atom"]], [gid, 1, cfg["glycan_link"]["glycan_atom"]]])
        bonds += [[[gid, p, sa], [gid, c, da]] for p, c, sa, da in g["edges"]]
    doc = {"name": name, "modelSeeds": seeds, "sequences": sequences, "dialect": "alphafold3",
           "version": AF3_JSON_VERSION}
    if bonds:
        doc["bondedAtomPairs"] = bonds
    return doc


def chai_files(name, seqs, con, variant, cfg, outdir):
    """Write <name>.fasta (+ .restraints for glycans). Returns restraints path or '-'."""
    _tag, sites, gkey = variant
    fasta = []
    for c in con["chains"]:
        fasta += [f">protein|name={c['id']}", seqs[c["id"]]]
    rows = []
    for k, site in enumerate(sites):
        gid = string.ascii_uppercase[len(con["chains"]) + k]
        fasta += [f">glycan|name=g{site}", chai_glycan_string(site_glycans(sites, gkey, cfg)[site])]
        pid, idx = locate(con["chains"], site)
        rows.append([pid, f"N{idx}@N", gid, f"@{cfg['glycan_link']['glycan_atom']}", "covalent", "1.0", "0.0", "0.0",
                     "protein-glycan", f"bond{k + 1}"])
    (outdir / f"{name}.fasta").write_text("\n".join(fasta) + "\n")
    if not rows:
        return "-"
    path = outdir / f"{name}.restraints"
    with path.open("w", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["chainA", "res_idxA", "chainB", "res_idxB", "connection_type", "confidence",
                    "min_distance_angstrom", "max_distance_angstrom", "comment", "restraint_id"])
        w.writerows(rows)
    return str(path)


def boltz_yaml(seqs, con, msa_paths, bond=None):
    lines = ["version: 1", "sequences:"]
    for c in con["chains"]:
        lines += ["  - protein:", f"      id: {c['id']}", f"      sequence: {seqs[c['id']]}",
                  f"      msa: {msa_paths.get(c['id'], 'empty')}"]
    if bond:
        (ca, ra), (cb, rb) = bond
        lines += ["constraints:", "  - bond:", f"      atom1: [{ca}, {ra}, SG]", f"      atom2: [{cb}, {rb}, SG]"]
    return "\n".join(lines) + "\n"


def write_pqt(a3m_text, seq, path):
    import pandas as pd  # only needed for --msa-variants (run in the chai1 env)
    recs = parse_a3m(a3m_text)
    assert recs[0][1].upper() == seq, "a3m query row != construct chain sequence"
    rows = [(seq, "query", "", "query")] + [(r, "uniref90", "", h[1:60]) for h, r in recs[1:]]
    pd.DataFrame(rows, columns=["sequence", "source_database", "pairing_key", "comment"]).to_parquet(path)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(DEFAULT_CFG))
    ap.add_argument("--fasta", default=str(DEFAULT_FASTA))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--af3-msa-json", help="AF3 <name>_data.json of the full-length chain (data pipeline output)")
    ap.add_argument("--glyco-states", help="server-only JSON {site: [glycan names]}: write ONLY these site-specific states")
    ap.add_argument("--msa-variants", action="store_true", help="also write a3m/pqt + '__msa' rows (needs --af3-msa-json)")
    args = ap.parse_args()
    if args.msa_variants and not args.af3_msa_json:
        sys.exit("--msa-variants needs --af3-msa-json")

    cfg = json.loads(Path(args.config).read_text())
    full = read_fasta(args.fasta)
    check_sequons(full, cfg)
    out = Path(args.out)
    dirs = {k: out / k for k in ("af3", "af3_seed", "af3_dry", "chai1", "boltz2", "msa_boltz", "msa_chai")}
    for k, d in dirs.items():
        if k in ("msa_boltz", "msa_chai") and not args.msa_variants:
            continue
        d.mkdir(parents=True, exist_ok=True)

    msa_src = None
    if args.af3_msa_json:
        data = json.loads(Path(args.af3_msa_json).read_text())
        prot = next(s["protein"] for s in data["sequences"] if "protein" in s)
        assert prot["sequence"] == full[cfg["mature_start"] - 1:cfg["mature_end"]], "MSA json is not for the mature chain"
        msa_src = (prot, cfg["mature_start"])

    states = json.loads(Path(args.glyco_states).read_text()) if args.glyco_states else None
    seeds = cfg["seeds"]
    cons = build_constructs(cfg)
    manifest, af3_list, chai_list, boltz_list = [], [], [], []

    # AF3 data pipeline seed: full-length bare chain, no MSA -> pipeline output is cached and reused
    c0 = next(c for c in cons if c["name"] == "full")
    s0 = {c["id"]: full[c["start"] - 1:c["end"]] for c in c0["chains"]}
    (dirs["af3_seed"] / "msa_full.json").write_text(
        json.dumps(af3_json("msa_full", s0, c0, ("bare", (), None), cfg, seeds[:1], None), indent=1))

    for con in cons:
        seqs = {c["id"]: full[c["start"] - 1:c["end"]] for c in con["chains"]}
        variants = state_variants(con, states) if states else glycan_variants(con, cfg)
        for variant in variants:
            tag, sites, gkey = variant
            name = f"{con['name']}_{tag}"
            for site in sites:  # fail early if a site is missing from the construct
                locate(con["chains"], site)
            (dirs["af3"] / f"{name}.json").write_text(
                json.dumps(af3_json(name, seqs, con, variant, cfg, seeds, msa_src), indent=1))
            af3_list.append([name, str(dirs["af3"] / f"{name}.json")])
            restr = chai_files(name, seqs, con, variant, cfg, dirs["chai1"])
            chai_list.append([name, str(dirs["chai1"] / f"{name}.fasta"), restr, "-"])
            entry = {"name": name, "construct": con["name"], "glycan": (json.dumps(gkey) if isinstance(gkey, dict) else gkey) or "bare", "glycan_sites": list(sites),
                     "chains": con["chains"], "sites_in_construct": con["sites"], "note": con["note"],
                     "tools": ["af3", "chai1"]}
            if gkey is None:  # Boltz-2: no glycan entity -> bare only
                (dirs["boltz2"] / f"{name}.yaml").write_text(boltz_yaml(seqs, con, {}))
                boltz_list.append([name, str(dirs["boltz2"] / f"{name}.yaml")])
                entry["tools"].append("boltz2")
                ss = cfg.get("interchain_disulfide")
                if con["name"] == "activated" and ss:
                    nm = f"{name}_ssbond"
                    bond = ((locate(con["chains"], ss[0])[0], locate(con["chains"], ss[0])[1]),
                            (locate(con["chains"], ss[1])[0], locate(con["chains"], ss[1])[1]))
                    (dirs["boltz2"] / f"{nm}.yaml").write_text(boltz_yaml(seqs, con, {}, bond))
                    boltz_list.append([nm, str(dirs["boltz2"] / f"{nm}.yaml")])
                    manifest.append({**entry, "name": nm, "tools": ["boltz2"]})
            manifest.append(entry)

            if args.msa_variants:
                msa_chai_paths, msa_boltz_paths = {}, {}
                for c in con["chains"]:
                    a, b = c["start"] - cfg["mature_start"], c["end"] - cfg["mature_start"] + 1
                    h = seq_hash(seqs[c["id"]])
                    full_chain = (c["start"], c["end"]) == (cfg["mature_start"], cfg["mature_end"])
                    a3m = msa_src[0]["unpairedMsa"] if full_chain else crop_a3m(msa_src[0]["unpairedMsa"], a, b)
                    p3 = dirs["msa_boltz"] / f"{h[:16]}.a3m"
                    if not p3.exists():
                        p3.write_text(a3m)
                        write_pqt(a3m, seqs[c["id"]], dirs["msa_chai"] / f"{h}.aligned.pqt")
                    msa_boltz_paths[c["id"]] = str(p3)
                mname = f"{name}__msa"
                chai_list.append([mname, str(dirs["chai1"] / f"{name}.fasta"), restr, str(dirs["msa_chai"])])
                manifest.append({**entry, "name": mname, "tools": ["chai1"], "msa": True})
                if gkey is None:
                    (dirs["boltz2"] / f"{mname}.yaml").write_text(boltz_yaml(seqs, con, msa_boltz_paths))
                    boltz_list.append([mname, str(dirs["boltz2"] / f"{mname}.yaml")])
                    manifest.append({**entry, "name": mname, "tools": ["boltz2"], "msa": True})

    # AF3 dry-run input: one small construct, one seed, no MSA (exercises the data pipeline too)
    dc = next(c for c in cons if c["name"] == cfg["dry_construct"])
    sd = {c["id"]: full[c["start"] - 1:c["end"]] for c in dc["chains"]}
    dname = f"{dc['name']}_bare"
    (dirs["af3_dry"] / f"{dname}.json").write_text(
        json.dumps(af3_json(dname, sd, dc, ("bare", (), None), cfg, [seeds[0]], None), indent=1))

    for fname, rows in (("list_af3.tsv", af3_list), ("list_chai1.tsv", chai_list), ("list_boltz2.tsv", boltz_list)):
        (out / fname).write_text("".join("\t".join(r) + "\n" for r in rows))
    (out / "manifest.json").write_text(json.dumps(
        {"mature_start": cfg["mature_start"], "domains": cfg["domains"], "sites_annotated": cfg["sites_annotated"],
         "sites_key": cfg["sites_key"], "seeds": seeds, "entries": manifest}, indent=1))
    print(f"wrote {len(af3_list)} AF3, {len(chai_list)} Chai-1, {len(boltz_list)} Boltz-2 inputs to {out} "
          f"(AF3 MSA embedded: {msa_src is not None})")


if __name__ == "__main__":
    main()
