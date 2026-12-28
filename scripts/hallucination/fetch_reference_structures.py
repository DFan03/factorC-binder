#!/usr/bin/env python3
"""Download a label-free reference set of natural protein monomers from the public RCSB PDB (stdlib only; public data).

Query: X-ray, resolution <= 2.0 A, single protein chain in the entry, 50-150 residues; clustered at 30% sequence identity (one representative per
cluster) so the set is not dominated by lysozyme-like redundancy. Optional --organism "Escherichia coli". Writes <out>/<PDBID>.pdb (first chain only).
Usage: python fetch_reference_structures.py OUT_DIR [--max 600] [--organism "Escherichia coli"]
"""
import argparse, json, os, sys, time, urllib.request

SEARCH = "https://search.rcsb.org/rcsbsearch/v2/query"


def query(organism: str | None, rows: int) -> list[str]:
    nodes = [
        {"type": "terminal", "service": "text", "parameters": {"attribute": "exptl.method", "operator": "exact_match", "value": "X-RAY DIFFRACTION"}},
        {"type": "terminal", "service": "text", "parameters": {"attribute": "rcsb_entry_info.resolution_combined", "operator": "less_or_equal", "value": 2.0}},
        {"type": "terminal", "service": "text", "parameters": {"attribute": "rcsb_entry_info.polymer_entity_count_protein", "operator": "equals", "value": 1}},
        {"type": "terminal", "service": "text", "parameters": {"attribute": "rcsb_entry_info.deposited_polymer_entity_instance_count", "operator": "equals", "value": 1}},
        {"type": "terminal", "service": "text", "parameters": {"attribute": "entity_poly.rcsb_sample_sequence_length", "operator": "range", "value": {"from": 50, "to": 150, "include_lower": True, "include_upper": True}}},
    ]
    if organism:
        nodes.append({"type": "terminal", "service": "text", "parameters": {"attribute": "rcsb_entity_source_organism.ncbi_scientific_name", "operator": "exact_match", "value": organism}})
    body = {"query": {"type": "group", "logical_operator": "and", "nodes": nodes}, "return_type": "polymer_entity",
            "request_options": {"group_by": {"aggregation_method": "sequence_identity", "similarity_cutoff": 30}, "group_by_return_type": "representatives",
                                "paginate": {"start": 0, "rows": rows}, "results_verbosity": "compact"}}
    req = urllib.request.Request(SEARCH, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        data = json.load(r)
    ids = []
    for it in data.get("result_set", []):
        ident = it["identifier"] if isinstance(it, dict) else it
        ids.append(str(ident).split("_")[0].upper())
    return list(dict.fromkeys(ids)), data.get("total_count")


def first_chain_pdb(text: str) -> str:
    keep, chain = [], None
    for ln in text.splitlines():
        if ln.startswith("ENDMDL"):
            break
        if ln.startswith("ATOM"):
            chain = chain or ln[21]
            if ln[21] == chain and ln[16] in " A":
                keep.append(ln)
    return "\n".join(keep) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--max", type=int, default=600); ap.add_argument("--organism", default=None)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    ids, total = query(a.organism, a.max)
    print(f"{len(ids)} cluster representatives (query total {total}); downloading", flush=True)
    ok = 0
    for i, pid in enumerate(ids):
        dst = os.path.join(a.out, f"{pid}.pdb")
        if os.path.exists(dst):
            ok += 1; continue
        try:
            with urllib.request.urlopen(f"https://files.rcsb.org/download/{pid}.pdb", timeout=60) as r:
                txt = r.read().decode("utf-8", "replace")
            open(dst, "w").write(first_chain_pdb(txt)); ok += 1
        except Exception as e:  # skip failures
            print("skip", pid, e, file=sys.stderr)
        if i % 50 == 0:
            print(i, pid, flush=True); time.sleep(0.2)
    print("downloaded", ok)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
