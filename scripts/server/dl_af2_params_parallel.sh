#!/bin/bash
# AF2 params (public Google bucket, no sequences sent): 64 range chunks, 32 parallel, resumable per chunk.
set -u; export TZ=UTC
U=https://storage.googleapis.com/alphafold/alphafold_params_2022-12-06.tar
D=<DATA_ROOT>/pd/weights/af2/chunks; mkdir -p $D; cd $D
SIZE=$(curl -sI $U | awk 'tolower($1)=="content-length:"{print $2+0}'); N=64; C=$(( (SIZE+N-1)/N ))
echo "[$(date -u +%H:%M:%S) UTC] size $SIZE chunk $C"
one(){ i=$1; s=$((i*C)); e=$((s+C-1)); [ $e -ge $SIZE ] && e=$((SIZE-1)); want=$((e-s+1)); f=part$(printf %02d $i)
  for t in $(seq 1 40); do have=$(stat -c %s $f 2>/dev/null || echo 0); [ $have -ge $want ] && return
    curl -s -r $((s+have))-$e -m 600 -o - $U >> $f; done; }
export -f one; export U C SIZE
seq 0 $((N-1)) | xargs -P 32 -I{} bash -c 'one {}'
cat part* > ../alphafold_params_2022-12-06.tar.new && [ $(stat -c %s ../alphafold_params_2022-12-06.tar.new) -eq $SIZE ] && echo "[$(date -u +%H:%M:%S) UTC] ASSEMBLED OK" || echo "ASSEMBLE FAILED"
