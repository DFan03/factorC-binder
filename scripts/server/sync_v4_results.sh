#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p results/N624_v4_rfd4raw
rsync -av work:<DATA_ROOT>/tmp/v4_rfd4raw_sync.tgz /tmp/v4_rfd4raw_sync.tgz
tar -xzf /tmp/v4_rfd4raw_sync.tgz -C results/N624_v4_rfd4raw
rm -f /tmp/v4_rfd4raw_sync.tgz
ssh -o BatchMode=yes -o ConnectTimeout=8 work 'rm -f <DATA_ROOT>/tmp/v4_rfd4raw_sync.tgz <DATA_ROOT>/tmp/v4_big_sync.tgz'
ls -lh results/N624_v4_rfd4raw/
