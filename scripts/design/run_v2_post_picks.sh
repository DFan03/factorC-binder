#!/bin/bash
# Turnkey post-picks pipeline for N624 v2 on the work server (controls + ReGlyco scoring).
# Usage: bash scripts/design/run_v2_post_picks.sh <v2_sprint_dir> <picks_tsv> <out_post_dir> <glycans_tsv_path>
# Resumable: skips controls if <out_post_dir>/controls/controls.tsv exists; reglyco_score.py skips finished rows.
set -euo pipefail
export TZ=UTC

if [ "$#" -ne 4 ]; then
  echo "Usage: bash scripts/design/run_v2_post_picks.sh <v2_sprint_dir> <picks_tsv> <out_post_dir> <glycans_tsv_path>" >&2
  exit 2
fi

V2_DIR=$1
PICKS_TSV=$2
OUT_DIR=$3
GLYCANS_TSV=$4

H=<DATA_ROOT>/protein-design
PY=<DATA_ROOT>/miniforge3/envs/torch/bin/python
CACHE=<DATA_ROOT>/pd/runs/2026-11-23_N624_reglyco_full/cache

mkdir -p "$OUT_DIR" <DATA_ROOT>/logs

# (a) Controls (interface-scrambled MPNN + AF3 monomer fold check, forbid N-X-S/T sequons)
if [ -s "$OUT_DIR/controls/controls.tsv" ]; then
  echo "[$(date -u +%FT%TZ)] controls already complete at $OUT_DIR/controls/controls.tsv; skipping"
else
  echo "[$(date -u +%FT%TZ)] starting controls -> $OUT_DIR/controls"
  bash "$H/scripts/design/run_make_controls.sh" full "$OUT_DIR/controls" \
    --picks-tsv "$PICKS_TSV" \
    --relaxed-template "$V2_DIR/relaxed/{design_id}.pdb" \
    --forbid-sequon
fi

# (b) ReGlyco scoring (auto UniProt 624 offset via CTTNGT sequon) + headline v2 score extraction
REG_DIR="$OUT_DIR/reglyco"
mkdir -p "$REG_DIR/work"

COMPLEX_ARGS=()
while IFS=$'\t' read -r cid did; do
  pdb="$V2_DIR/relaxed/${did}.pdb"
  if [ ! -f "$pdb" ]; then
    echo "ERROR: missing relaxed PDB: $pdb" >&2
    exit 1
  fi
  COMPLEX_ARGS+=(--complex "${cid}=${pdb}")
done < <("$PY" -c '
import csv, sys
with open(sys.argv[1], newline="") as fh:
    for r in csv.DictReader(fh, delimiter="\t"):
        print(f"{r[\"name\"]}\t{r[\"design_id\"]}")
' "$PICKS_TSV")

if [ "${#COMPLEX_ARGS[@]}" -eq 0 ]; then
  echo "ERROR: no picks found in $PICKS_TSV" >&2
  exit 1
fi

echo "[$(date -u +%FT%TZ)] starting reglyco_score.py (${#COMPLEX_ARGS[@]} args/2 complexes) -> $REG_DIR/scores.tsv"
"$PY" "$H/scripts/design/reglyco_score.py" \
  "${COMPLEX_ARGS[@]}" \
  --glycans "$GLYCANS_TSV" \
  --site A:624 \
  --auto-uniprot-624 \
  --frames 200 \
  --seeds 1 \
  --cache "$CACHE" \
  --workdir "$REG_DIR/work" \
  --out "$REG_DIR/scores.tsv" \
  --jobs 8 \
  --threads 4 \
  --log "<DATA_ROOT>/logs/reglyco_v2_post_$(basename "$OUT_DIR").log"

"$PY" "$H/scripts/design/reglyco_table.py" \
  --scores "$REG_DIR/scores.tsv" \
  --headline main \
  --out "$REG_DIR/glycan_block_table.tsv"

# Keep ONLY name and glycan_block_score_v2 so no MS glycan names ever enter git
"$PY" -c '
import csv, sys
with open(sys.argv[1], newline="") as fin, open(sys.argv[2], "w", newline="") as fout:
    r = csv.DictReader(fin, delimiter="\t")
    w = csv.DictWriter(fout, fieldnames=["name", "glycan_block_score_v2"], delimiter="\t")
    w.writeheader()
    for row in r:
        w.writerow({"name": row["name"], "glycan_block_score_v2": row["glycan_block_score_v2"]})
' "$REG_DIR/glycan_block_table.tsv" "$OUT_DIR/glycan_block_score_v2.tsv"

echo "[$(date -u +%FT%TZ)] DONE -> $OUT_DIR/glycan_block_score_v2.tsv"
