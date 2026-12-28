#!/usr/bin/env bash
# One-line rerun of the whole handover: metrics + xlsx, PDFs, ready_to_test/<batch>/ . Mac python (biopython, openpyxl, pyyaml, markdown) + Chrome.
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=${PY:-/opt/anaconda3/bin/python3}
$PY scripts/handover/build_handover.py
for l in en zh; do $PY scripts/handover/make_pdf.py --lang $l; done
bash scripts/handover/assemble_ready_to_test.sh
