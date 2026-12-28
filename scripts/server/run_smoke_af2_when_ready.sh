#!/bin/bash
# Waits for install_af2 to finish, then runs the GPU smoke test under the shared GPU lock. Log: <DATA_ROOT>/logs/smoke_af2.log
export TZ=UTC
until grep -qE "DONE install|ERROR|Traceback" <DATA_ROOT>/logs/install_af2.log; do sleep 30; done
grep -q "DONE install" <DATA_ROOT>/logs/install_af2.log || { echo "install failed, smoke skipped"; exit 1; }
echo "[$(date -u +%H:%M:%S) UTC] start smoke"
flock <DATA_ROOT>/tmp/gpu.lock bash <DATA_ROOT>/protein-design/scripts/server/smoke_af2.sh
echo "[$(date -u +%H:%M:%S) UTC] smoke finished rc=$?"
