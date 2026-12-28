#!/bin/bash
# Post-picks controls + ReGlyco + PyMOL PSE builder for the 14 new N624 final winners (v2_soluble, v4_big, v4_rfd4raw).
# Resumable, writes ONLY inside <DATA_ROOT>/pd/runs/2026-11-24_N624_b02_post and <DATA_ROOT>/logs.
set -euo pipefail
export TZ=UTC

H=<DATA_ROOT>/protein-design
OUT=<DATA_ROOT>/pd/runs/2026-11-24_N624_b02_post
PICKS="$H/docs/handover/N624-B02_2026-11-24/b02_new_picks.tsv"
GLYCANS=<DATA_ROOT>/pd/runs/2026-11-23_N624_reglyco_full/glycans.tsv
CACHE=<DATA_ROOT>/pd/runs/2026-11-23_N624_reglyco_full/cache
PYT=<DATA_ROOT>/miniforge3/envs/torch/bin/python
PYM=<DATA_ROOT>/miniforge3/envs/mpnn/bin/python
PYP=<DATA_ROOT>/miniforge3/envs/pymol/bin/python

mkdir -p "$OUT/relaxed" "$OUT/reglyco/work" "$OUT/controls" "$OUT/design_pse" "$OUT/control_pse" <DATA_ROOT>/logs <DATA_ROOT>/tmp

echo "[$(date -u +%FT%TZ)] [b02_post] Stage 1/4: staging 14 relaxed PDBs"
"$PYT" -c '
import csv, shutil, sys
from pathlib import Path
picks, out_rel = Path(sys.argv[1]), Path(sys.argv[2])
roots = {
    "v2_soluble": Path("<DATA_ROOT>/pd/runs/2026-11-23_N624_v2_soluble/relaxed"),
    "v4_big":     Path("<DATA_ROOT>/pd/runs/2026-11-23_N624_v4_big/relaxed"),
    "v4_rfd4raw": Path("<DATA_ROOT>/pd/runs/2026-11-24_N624_v4_rfd4raw/relaxed"),
}
for r in csv.DictReader(open(picks), delimiter="\t"):
    did, nm = r["design_id"], r["name"]
    src = roots[r["batch"]] / (did + ".pdb")
    assert src.exists(), f"missing {src}"
    shutil.copy2(src, out_rel / (did + ".pdb"))
    shutil.copy2(src, out_rel / (nm + ".pdb"))
print("staged 14 relaxed PDBs")
' "$PICKS" "$OUT/relaxed"

echo "[$(date -u +%FT%TZ)] [b02_post] Stage 2/4: ReGlyco v2 on the 4 v2_soluble winners"
if [ ! -s "$OUT/v2sol_glycan_block_score_v2.tsv" ]; then
  COMPLEX_ARGS=()
  while IFS=$'\t' read -r nm did; do
    COMPLEX_ARGS+=(--complex "${nm}=$OUT/relaxed/${did}.pdb")
  done < <("$PYT" -c '
import csv, sys
for r in csv.DictReader(open(sys.argv[1]), delimiter="\t"):
    if r["batch"] == "v2_soluble":
        print(r["name"] + "\t" + r["design_id"])
' "$PICKS")
  "$PYT" "$H/scripts/design/reglyco_score.py" \
    "${COMPLEX_ARGS[@]}" \
    --glycans "$GLYCANS" \
    --site A:624 \
    --auto-uniprot-624 \
    --frames 200 \
    --seeds 1 \
    --cache "$CACHE" \
    --workdir "$OUT/reglyco/work" \
    --out "$OUT/reglyco/scores.tsv" \
    --jobs 8 \
    --threads 4 \
    --log <DATA_ROOT>/logs/reglyco_b02_v2sol.log
  "$PYT" "$H/scripts/design/reglyco_table.py" \
    --scores "$OUT/reglyco/scores.tsv" \
    --headline main \
    --out "$OUT/reglyco/glycan_block_table.tsv"
  "$PYT" -c '
import csv, sys
with open(sys.argv[1], newline="") as fin, open(sys.argv[2], "w", newline="") as fout:
    r = csv.DictReader(fin, delimiter="\t")
    w = csv.DictWriter(fout, fieldnames=["name", "glycan_block_score_v2"], delimiter="\t", lineterminator="\n")
    w.writeheader()
    for row in r:
        w.writerow({"name": row["name"], "glycan_block_score_v2": row["glycan_block_score_v2"]})
' "$OUT/reglyco/glycan_block_table.tsv" "$OUT/v2sol_glycan_block_score_v2.tsv"
fi

echo "[$(date -u +%FT%TZ)] [b02_post] Stage 3/4: interface-scrambled -ctl controls (n=12, AF3_W=6)"
RUN="$OUT/controls"
TPL="$OUT/relaxed/{design_id}.pdb"
COMMON=(--picks-tsv "$PICKS" --relaxed-template "$TPL" --forbid-sequon --allow-parent-pro --n 12 --workers 14)
if [ ! -s "$RUN/controls.tsv" ]; then
  "$PYM" -I "$H/scripts/design/make_controls.py" prep --run "$RUN" "${COMMON[@]}"
  "$PYM" -I "$H/scripts/design/make_controls.py" mpnn --run "$RUN" "${COMMON[@]}"
  "$PYM" -I "$H/scripts/design/make_controls.py" af3in --run "$RUN" "${COMMON[@]}"
  bash "$H/scripts/design/run_af3_parallel.sh" "$RUN/af3_mono_in" "$RUN/af3_mono_out" 6
  "$PYM" -I "$H/scripts/design/make_controls.py" score --run "$RUN" "${COMMON[@]}"
  W=$("$PYM" -I "$H/scripts/design/make_controls.py" weak --run "$RUN" "${COMMON[@]}" | tail -1)
  SEC=""
  if [ -n "$W" ]; then
    echo "[$(date -u +%FT%TZ)] [b02_post] second pass for weak picks: $W"
    SEC="$RUN/p2"
    mkdir -p "$SEC"
    "$PYM" -I "$H/scripts/design/make_controls.py" prep --run "$SEC" "${COMMON[@]}" --picks "$W" --omit_hot "" --pass_name second
    "$PYM" -I "$H/scripts/design/make_controls.py" mpnn --run "$SEC" "${COMMON[@]}" --picks "$W" --omit_hot "" --pass_name second
    "$PYM" -I "$H/scripts/design/make_controls.py" af3in --run "$SEC" "${COMMON[@]}" --picks "$W" --omit_hot "" --pass_name second
    bash "$H/scripts/design/run_af3_parallel.sh" "$SEC/af3_mono_in" "$SEC/af3_mono_out" 6
    "$PYM" -I "$H/scripts/design/make_controls.py" score --run "$SEC" "${COMMON[@]}" --picks "$W" --omit_hot "" --pass_name second
  fi
  "$PYM" -I "$H/scripts/design/make_controls.py" select --run "$RUN" ${SEC:+--second "$SEC"} "${COMMON[@]}"
fi

echo "[$(date -u +%FT%TZ)] [b02_post] Stage 4/4: PyMOL design + control .pse sessions"
export OMP_NUM_THREADS=2 QT_QPA_PLATFORM=offscreen
rm -rf "$OUT/design_pse" "$OUT/control_pse"
mkdir -p "$OUT/design_pse" "$OUT/control_pse"
DESIGN_PDBS=()
CTL_NAMES=()
while IFS=$'\t' read -r nm; do
  DESIGN_PDBS+=("$OUT/relaxed/${nm}.pdb")
  CTL_NAMES+=("${nm}-ctl")
done < <("$PYT" -c 'import csv, sys; [print(r["name"]) for r in csv.DictReader(open(sys.argv[1]), delimiter="\t")]' "$PICKS")

"$PYP" "$H/scripts/design/render_complexes.py" --no-png "$OUT/design_pse" "${DESIGN_PDBS[@]}"
"$PYP" "$H/scripts/pymol/render_controls.py" \
  "--mono-root=$RUN" \
  "--relaxed-template=$OUT/relaxed/{design_id}.pdb" \
  "$OUT/control_pse" "$RUN/controls.tsv" "$PICKS" "$OUT" "${CTL_NAMES[@]}"

cd "$OUT"
tar czf <DATA_ROOT>/tmp/b02_post_sync.tgz v2sol_glycan_block_score_v2.tsv controls/controls.tsv controls/controls_all_candidates.tsv controls/controls.fasta design_pse control_pse
touch "$OUT/.done_all"
echo "[$(date -u +%FT%TZ)] [b02_post] ALL STAGES FINISHED -> <DATA_ROOT>/tmp/b02_post_sync.tgz"
