#!/usr/bin/env python
"""CLI: python run_chai_hall.py --config config.yaml [key=value ...]   (see config_example.yaml; launch via run_chai_hall.sh on the server)."""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from chai_hall.config import load_config  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config")
    ap.add_argument("overrides", nargs="*", help="key=value (YAML syntax), e.g. steps=10 name=smoke seqs='[\"AAA\"]'")
    a = ap.parse_args()
    cfg = load_config(a.config, a.overrides)
    from chai_hall import mcmc

    print(mcmc.run(cfg))


if __name__ == "__main__":
    main()
