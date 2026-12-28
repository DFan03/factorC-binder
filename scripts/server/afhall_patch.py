#!/usr/bin/env python3
"""Minimal, idempotent local patch of AFhall (dmitropher/af2_multistate_hallucination) for the work server.
Only: (1) UW hard-coded paths -> env vars, (2) PyRosetta/homog imports made optional (PyRosetta is not installable here),
No scientific logic is changed. Usage: afhall_patch.py <clone_dir>"""
import sys, pathlib
d = pathlib.Path(sys.argv[1])
def sub(fn, old, new):
    p = d / fn; t = p.read_text()
    if new in t: return
    assert old in t, f"{fn}: pattern not found: {old[:50]}"
    p.write_text(t.replace(old, new, 1))
sub("modules/af2_net.py", "sys.path.append('/projects/ml/alphafold/alphafold_git/')",
    "import os\nsys.path.append(os.environ.get('AF2_CODE_DIR', '/projects/ml/alphafold/alphafold_git/'))  # patched: env var")
sub("modules/af2_net.py", "data_dir='/projects/ml/alphafold')",
    "data_dir=os.environ.get('AF2_DATA_DIR', '/projects/ml/alphafold'))  # patched: env var (needs <dir>/params/params_model_N_ptm.npz)")
sub("af2_multistate_util.py", 'sys.path.append("/software/pyrosetta3.8/latest/")\nimport pyrosetta',
    'try:\n    import pyrosetta  # patched: optional (only needed for --silent output)\nexcept ImportError:\n    pyrosetta = None')
sub("modules/rosetta_losses.py", 'sys.path.append("/software/pyrosetta3.8/latest/")\nimport pyrosetta',
    'try:\n    import pyrosetta  # patched: optional (Rosetta-based losses unavailable without it)\nexcept ImportError:\n    pyrosetta = None')
sub("modules/rosetta_losses.py", "from transform_decomposition import (\n    helical_axis_data,\n    helical_axis_to_rise_rotation_radius_axis,\n)",
    "try:\n    from transform_decomposition import (\n        helical_axis_data,\n        helical_axis_to_rise_rotation_radius_axis,\n    )\nexcept ImportError:  # patched: needs pyrosetta + numba + homog\n    helical_axis_data = helical_axis_to_rise_rotation_radius_axis = None")

# AFhall was written for AF2 <= v2.2 (make_msa_features(msas, deletion_matrices)); v2.3 takes parsers.Msa objects
sub("modules/af2_net.py", "**pipeline.make_msa_features(msas=[[query_sequence]],\n                                     deletion_matrices=[[[0]*len(query_sequence)]]),",
    "**pipeline.make_msa_features(msas=[parsers.Msa(sequences=[query_sequence], deletion_matrix=[[0]*len(query_sequence)], descriptions=['none'])]),  # patched for AF2 v2.3 API")
sub("modules/af2_net.py", "from alphafold.data import pipeline, templates", "from alphafold.data import pipeline, templates, parsers")
sub("modules/af2_net.py", "model_runner.predict(processed_feature_dict)", "model_runner.predict(processed_feature_dict, random_seed=random_seed)  # patched for AF2 v2.3 API")
print("afhall patch OK")
