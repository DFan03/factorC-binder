"""Convert a PDB to the CIF flavour RFD4 reads (via atomworks). Usage: pdb_to_cif.py in.pdb out_stem. Env rfd4."""
import sys

from atomworks.io.utils.io_utils import load_any, to_cif_file

aa = load_any(sys.argv[1], model=1)
print(aa.array_length(), "atoms; chains", sorted(set(aa.chain_id)), "res", aa.res_id.min(), aa.res_id.max())
to_cif_file(aa, sys.argv[2], file_type="cif")
