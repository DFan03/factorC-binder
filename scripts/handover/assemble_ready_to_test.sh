#!/usr/bin/env bash
# Collect the handover into ready_to_test/<batch_id>/ : xlsx x2, pdf x2, metrics tsv at the root; design/, control/, whole_enzyme/ directly (no pse/ subfolder). Copies only; safe to re-run.
# batch_id and the optional keep_list come from configs/handover_sets.yaml; PSEs are copied only for designs/controls listed in the metrics tsv.
set -euo pipefail
cd "$(dirname "$0")/../.."
B=$(awk '/^batch_id:/{print $2; exit}' configs/handover_sets.yaml)
[ -n "$B" ] || { echo "batch_id not found in configs/handover_sets.yaml"; exit 1; }
D=ready_to_test/$B
rm -rf "$D/design/pse" "$D/control/pse" "$D/whole_enzyme/pse"
mkdir -p "$D/design" "$D/control" "$D/whole_enzyme"
SRC=docs/handover/$B
for f in ${B}_sequences_EN.xlsx ${B}_sequences_ZH.xlsx ${B}_handover_EN.pdf ${B}_handover_ZH.pdf ${B}_metrics.tsv; do
  cp "$SRC/$f" "$D/" || echo "missing: $SRC/$f"
done
# $1 = source pse dir, $2 = target dir, $3 = 1 for controls (-ctl names) / 0 for designs
copy_pse() {
  local n=0 name
  while IFS= read -r name; do
    cp "$1/$name.pse" "$2/" && n=$((n+1)) || echo "missing pse: $name"
  done < <(awk -F'\t' -v c="$3" 'NR>1 && (($1 ~ /-ctl$/) == (c==1)){print $1}' "$SRC/${B}_metrics.tsv")
  ls "$2" | sed -n 's/\.pse$//p' | awk -F'\t' 'NR==FNR{k[$1]=1;next} FNR==1||($1 in k)' - "$1/summary.tsv" > "$2/summary.tsv"
  echo "$2: $n pse"
}
rm -f "$D"/design/* "$D"/control/* "$D"/whole_enzyme/*
copy_pse results/N624_big/picks/pse "$D/design" 0
copy_pse results/N624_big/picks/control_pse "$D/control" 1
copy_pse results/N624_big/picks/whole_enzyme_pse "$D/whole_enzyme" 0
find "$D" \( -name '._*' -o -name '.DS_Store' \) -delete
echo "$D:"; find "$D" -maxdepth 2 | sort | sed -n '1,16p'; echo "files: $(find "$D" -type f | wc -l)"
