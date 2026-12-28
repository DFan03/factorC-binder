#!/bin/bash
# Push this repo's tracked files to the work server (<DATA_ROOT>/protein-design). Run on the Mac.
# Server has no GitHub credentials on purpose; code flows Mac -> server only.
set -euo pipefail
cd "$(dirname "$0")/.."
git ls-files -z | rsync -av --from0 --files-from=- ./ work:<DATA_ROOT>/protein-design/
