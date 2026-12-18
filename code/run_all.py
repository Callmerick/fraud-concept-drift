"""Rebuild the experiment, compare the paper, run tests, then write the manifest.

Exit 0 on full agreement, 1 on build or validation failure, 2 when all internal
checks pass and the manuscript has discrepancies. See data/run_log.txt.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

from driftstudy import config as C
from driftstudy import export


def run_step(name: str, argv: list[str], log) -> int:
    command = [sys.executable, *argv]
    started = time.perf_counter()
    print(f"\nRunning {name}", flush=True)
    log.write(f"\n### {name}\n")
    environment = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1")
    with subprocess.Popen(command, cwd=C.ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, encoding="utf-8", errors="replace", env=environment) as proc:
        for line in proc.stdout:
            print(line, end="", flush=True)
            log.write(line)
        code = proc.wait()
    msg = f"{name}: exit {code} in {time.perf_counter() - started:.1f}s"
    print(msg)
    log.write(f"{msg}\n")
    log.flush()
    return code


def main() -> int:
    C.ensure_utf8_console()
    parser = argparse.ArgumentParser(description=__doc__)
    paper_mode = parser.add_mutually_exclusive_group()
    paper_mode.add_argument("--no-manuscript", action="store_true",
                            help="build and validate without a Word manuscript or comparison CSV")
    paper_mode.add_argument("--manuscript", type=Path, help="explicit Word manuscript to compare")
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    paper_args = ["--manuscript", str(args.manuscript.resolve())] if args.manuscript else []
    if args.no_manuscript:
        paper_args = ["--no-manuscript"]
    steps = [
        ("simulate", ["code/simulate.py", "--workers", str(args.workers)]),
        ("figures", ["code/make_figs.py"]),
        ("selfcheck", ["code/selfcheck.py", *paper_args]),
        ("tests", ["-m", "unittest", "discover", "-s", "code/tests", "-t", "code"]),
        ("manifest", ["code/make_manifest.py", *(["--no-manuscript"] if args.no_manuscript else [])]),
    ]
    C.DATA_DIR.mkdir(parents=True, exist_ok=True)
    with C.RUN_LOG.open("w", encoding="utf-8") as log:
        log.write(f"run_all.py generator v{C.VERSION}\n")
        paper_mismatch = False
        for name, argv in steps:
            if name == "manifest" and args.no_manuscript:
                # The rebuilt results have no current paper comparison.
                C.PAPER_COMPARISON.unlink(missing_ok=True)
            code = run_step(name, argv, log)
            if name == "selfcheck" and code == 2:
                paper_mismatch = True
            elif code:
                return 1
        ok, problems = export.verify_manifest(require_comparison=not args.no_manuscript)
        if not ok:
            for issue in problems:
                print(issue)
                log.write(f"{issue}\n")
            return 1
        result = ("RESULT: experiment rebuilt and verified; manuscript Tables 2-5 differ "
                  "(see data/paper_comparison.csv)" if paper_mismatch else
                  "RESULT: experiment rebuilt and verified; manuscript Tables 2-5 agree")
        if args.no_manuscript:
            result = "RESULT: experiment rebuilt and verified; manuscript comparison skipped"
        print(result)
        log.write(result + "\n")
    return 2 if paper_mismatch else 0


if __name__ == "__main__":
    sys.exit(main())
