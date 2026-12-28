#!/bin/bash
# Download the public AlphaFold DB model AF-P28175-F1 (accession only, no sequence sent). Run on the server, once.
set -euo pipefail
D=<DATA_ROOT>/pd/inputs/factorC/reference; mkdir -p $D
URL=$(curl -fsS --max-time 60 https://alphafold.ebi.ac.uk/api/prediction/P28175 | python3 -c \
  'import json,sys; print(json.load(sys.stdin)[0]["cifUrl"])')
curl -fsS --max-time 300 -o $D/AF-P28175-F1.cif "$URL"
echo "saved $D/AF-P28175-F1.cif from $URL"
