#!/bin/bash
# GPU smoke test for env mpnn (public examples only, no network). Run via:
#   flock -s <DATA_ROOT>/tmp/gpu.lock bash smoke_mpnn.sh
set -eo pipefail
export TZ=UTC OMP_NUM_THREADS=32 MKL_NUM_THREADS=32 CUDA_VISIBLE_DEVICES=0
E=<DATA_ROOT>/miniforge3/envs/mpnn/bin
L=<DATA_ROOT>/pd/tools/LigandMPNN
PM=<DATA_ROOT>/pd/tools/ProteinMPNN
W=<DATA_ROOT>/pd/weights/mpnn/ligandmpnn_model_params
O=<DATA_ROOT>/pd/runs/install_tests/mpnn
mkdir -p $O
echo "[$(date -u +%H:%M:%S) UTC] nvidia-smi before"; nvidia-smi --query-compute-apps=pid,used_memory --format=csv; nvidia-smi --query-gpu=memory.used --format=csv
$E/python -c "import torch,numpy;print('torch',torch.__version__,'numpy',numpy.__version__,'cuda',torch.cuda.is_available())"
cd $L
TS="taskset -c 0-47,96-143"
echo "== ligand_mpnn"; $TS $E/python run.py --model_type ligand_mpnn --seed 111 --pdb_path inputs/1BC8.pdb --out_folder $O/lig --checkpoint_ligand_mpnn $W/ligandmpnn_v_32_010_25.pt --number_of_batches 2 --temperature 0.1
echo "== protein_mpnn via LigandMPNN"; $TS $E/python run.py --model_type protein_mpnn --seed 111 --pdb_path inputs/1BC8.pdb --out_folder $O/prot --checkpoint_protein_mpnn $W/proteinmpnn_v_48_020.pt --number_of_batches 2 --temperature 0.1
echo "== ProteinMPNN native"; cd $PM
$TS $E/python protein_mpnn_run.py --pdb_path inputs/PDB_monomers/pdbs/5L33.pdb --pdb_path_chains A --out_folder $O/native --num_seq_per_target 2 --sampling_temp 0.1 --seed 37 --batch_size 1
echo "== ligand_mpnn with NAG context (1HEW hen lysozyme + 3 GlcNAc, public RCSB entry), atom context on vs off"
cd $L
NAGIN=<DATA_ROOT>/pd/inputs/public/1HEW.pdb
for ctx in 1 0; do
  $TS $E/python run.py --model_type ligand_mpnn --seed 111 --pdb_path $NAGIN --out_folder $O/nag_ctx$ctx --checkpoint_ligand_mpnn $W/ligandmpnn_v_32_010_25.pt --number_of_batches 2 --temperature 0.1 --ligand_mpnn_use_atom_context $ctx
done
cd $PM
echo "[$(date -u +%H:%M:%S) UTC] nvidia-smi after"; nvidia-smi --query-compute-apps=pid --format=csv
echo SMOKE_DONE
