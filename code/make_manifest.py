"""Hash package sources, generated figures and data, excluding caches, the run log and the manifest."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from driftstudy import config as C
from driftstudy import export


def main() -> int:
    C.ensure_utf8_console()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-manuscript", action="store_true",
                        help="allow omission of the manuscript comparison in a standalone rebuild")
    args = parser.parse_args()
    require_comparison = not args.no_manuscript
    missing = [path for path in export.manifest_targets(require_comparison) if not path.is_file()]
    if missing:
        for path in missing:
            print(f"  missing: {path}")
        print("build the data artefacts first: python code/simulate.py")
        return 1

    manifest = export.write_manifest(require_comparison)
    lines = manifest.read_text(encoding="utf-8").splitlines()
    print(f"wrote {manifest.relative_to(C.ROOT)} ({len(lines)} files)")
    for line in lines:
        checksum, _, relative = line.partition("  ")
        print(f"  {checksum[:12]}  {relative}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
