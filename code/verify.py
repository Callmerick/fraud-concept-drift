"""Read-only verification of file hashes and simulation data.

By default also check Tables 2-5 against the manuscript and paper_comparison.csv.
Exit 0 on agreement, 1 on integrity/data errors, 2 on manuscript discrepancies.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from driftstudy import config as C
from driftstudy import export
import selfcheck


def main(argv: list[str]) -> int:
    C.ensure_utf8_console()
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--manuscript", type=Path)
    group.add_argument("--no-manuscript", action="store_true")
    args = parser.parse_args(argv[1:])
    ok, problems = export.verify_manifest(require_comparison=not args.no_manuscript)
    if not ok:
        for problem in problems:
            print(f"  FAIL  {problem}")
        return 1
    print("  PASS  package hashes match the manifest")
    flags = ["--read-only"]
    if args.manuscript:
        flags.extend(["--manuscript", str(args.manuscript)])
    if args.no_manuscript:
        flags.append("--no-manuscript")
    return selfcheck.main(["selfcheck.py", *flags])


if __name__ == "__main__":
    sys.exit(main(sys.argv))
