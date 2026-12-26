"""Verify the release and aggregate the scores, without accessing any raw data."""

import argparse
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def verify():
    lines = (ROOT / "SHA256SUMS").read_text(encoding="ascii").splitlines()
    for line in lines:
        digest, name = line.split("  ", 1)
        path = ROOT / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Missing or modified file: {name}. Use a fresh copy of the archive.")
    print(f"Verified {len(lines)} files in the release.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true", help="Check package files only")
    args = parser.parse_args()
    verify()
    if not args.verify_only:
        from evaluate import main as summarize_results

        summarize_results()


if __name__ == "__main__":
    main()
