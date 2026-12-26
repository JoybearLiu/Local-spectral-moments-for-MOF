"""Calculate the descriptor of an ordered metal-containing CIF."""

import argparse
from pathlib import Path
import numpy as np

from lsm import OUTPUT
from lsm.structure import extract


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cif", type=Path)
    parser.add_argument("--local-only", action="store_true")
    parser.add_argument("--cutoff", type=int, choices=(8, 10, 12), default=10)
    parser.add_argument("--out", type=Path, default=OUTPUT / "from_cif.npz")
    args = parser.parse_args()
    values = extract(args.cif.read_bytes(), args.cutoff, args.local_only)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(args.out, **values)
    print(args.out, {k: v.shape for k, v in values.items()})


if __name__ == "__main__":
    main()
