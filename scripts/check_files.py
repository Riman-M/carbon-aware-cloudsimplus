#!/usr/bin/env python3
"""
Verify that the workload files named in a pre-registration criteria file are
the ones on disk, by SHA-256 with line endings normalised (as in
predict_holdout.py). Exits with an error naming the first file that differs or
is missing, so that a hold-out run cannot start on other workloads.

Usage:
    python scripts/check_files.py predictions/holdout-c-azure-criteria.txt
"""
import hashlib
import re
import sys
from pathlib import Path


def main():
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    text = Path(sys.argv[1]).read_text()
    m = re.search(r"workload files sha256: (.+)", text)
    if not m:
        raise SystemExit(f"{sys.argv[1]} records no workload file hashes")
    entries = [e.rsplit("=", 1) for e in m.group(1).split(", ")]
    for path, expected in entries:
        p = Path(path)
        if not p.exists():
            raise SystemExit(f"{p} is missing")
        got = hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        if got != expected:
            raise SystemExit(f"{p} differs from the file the predictions were made with")
    print(f"{len(entries)} workload files match {sys.argv[1]}")


if __name__ == "__main__":
    main()
