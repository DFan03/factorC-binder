"""AF2 (ColabDesign binder protocol) complex check, target = template, binder = single sequence. PUBLIC test complexes only.
usage: smoke_af2.py <pdb> <target_chain> <binder_chain> <out_prefix> [multimer]"""
import sys, time, subprocess, numpy as np
from Bio.PDB import PDBParser, PPBuilder
from colabdesign import mk_afdesign_model
pdb, tch, bch, out = sys.argv[1:5]
multimer = len(sys.argv) > 5
np.random.seed(0)
ch = {c.id: c for c in PDBParser(QUIET=True).get_structure("x", pdb)[0]}
seq = "".join(str(p.get_sequence()) for p in PPBuilder().build_peptides(ch[bch]))
tlen = sum(len(p) for p in PPBuilder().build_peptides(ch[tch]))
print(f"target {tch} {tlen} aa, binder {bch} {len(seq)} aa, multimer={multimer}", flush=True)
m = mk_afdesign_model(protocol="binder", use_multimer=multimer, num_recycles=3, data_dir="<DATA_ROOT>/pd/weights/af2")
m.prep_inputs(pdb_filename=pdb, chain=tch, binder_len=len(seq), rm_target_seq=False, seed=0)
def gpu_mb():
    return int(subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]).split()[0])
for k in range(3):
    t = time.time(); m.predict(seq=seq, models=[0], num_recycles=3, verbose=False); dt = time.time() - t
    L = m.aux["log"]
    print(f"run{k} {'(incl. JIT)' if k == 0 else ''} wall {dt:.1f}s plddt {L['plddt']:.3f} ptm {L.get('ptm',float('nan')):.3f} "
          f"i_ptm {L.get('i_ptm',float('nan')):.3f} i_pae {L.get('i_pae',float('nan')):.3f} gpu_used_MiB {gpu_mb()}", flush=True)
m.save_pdb(out + ".pdb"); print("saved", out + ".pdb")
