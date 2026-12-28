#!/bin/bash
# Install ReGlyco CLI v0.2.3 (prebuilt linux-x86_64 release binary) into <DATA_ROOT>/pd/tools/reglyco/bin. Resumable; UTC.
# GitHub is slow from the server, so the release is downloaded on the MAC and streamed over ssh. Run THIS script on the Mac:
#   bash scripts/server/install_reglyco.sh        (logs to ~/rg_dl/install.log on the Mac; step 3 output shows the server test)
# Equivalent manual commands:
#   gh release download v0.2.3 -R Ojas-Singh/ReGlyco -p 'reglyco-0.2.3-linux-x86_64*' -D ~/rg_dl
#   ssh work 'cat > <DATA_ROOT>/pd/tools/reglyco/bin/<file>' < ~/rg_dl/<file>   (binary and .sha256)
set -euo pipefail
export TZ=UTC
V=0.2.3; F=reglyco-$V-linux-x86_64
DL=$HOME/rg_dl; DST=<DATA_ROOT>/pd/tools/reglyco/bin
S(){ ssh -o BatchMode=yes work "$@"; }
step(){ echo "[$(date -u +%H:%M:%S) UTC] STEP $1 $2"; }
mkdir -p $DL
step 1 "download release + sha256 on the Mac"
[ -s $DL/$F ] && [ -s $DL/$F.sha256 ] || gh release download v$V -R Ojas-Singh/ReGlyco -p "$F*" -D $DL --clobber
(cd $DL && shasum -a 256 -c $F.sha256)
step 2 "copy to server and verify checksum"
if ! S "cd $DST && sha256sum -c $F.sha256" >/dev/null 2>&1; then
  S "mkdir -p $DST <DATA_ROOT>/logs"
  for f in $F $F.sha256; do S "cat > $DST/$f" < $DL/$f; done
  S "cd $DST && sha256sum -c $F.sha256 && chmod +x $F"
fi
step 3 "test (glibc 2.31 server vs 2.35 build: needs only GLIBC<=2.28 symbols, runs fine)"
S "cd $DST && ln -sf $F reglyco && ./reglyco --version && ./reglyco ensemble --help | head -3"
echo "OK"
