"""Run the controlled synthetic fraud-stream simulation and export the run-level results.

Use ``python code/simulate.py`` for a sequential run, or add ``--workers 4`` to
distribute independent streams across processes. The output directory is data/.
"""
from __future__ import annotations

import argparse
import os
import pickle
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd

from driftstudy import config as C
from driftstudy import export, tables
from driftstudy.panel import run_panel, summarise


def configuration_rows() -> list[dict]:
    """The grid of the study, one row per (dataset, regime, detector)."""
    rows = []
    for dataset in C.DATASET_ORDER:
        for regime in C.REGIMES:
            for detector in C.DETECTOR_ORDER:
                rows.append({
                    "dataset": dataset,
                    "regime": regime,
                    "detector": detector,
                    "family": C.DETECTORS[detector]["family"],
                    "signal": C.DETECTORS[detector]["signal"],
                    "seeds": len(C.SEEDS),
                })
    return rows


def _partial_dir() -> Path:
    path = C.DATA_DIR / "_partial"
    path.mkdir(parents=True, exist_ok=True)
    return path


def run_part(part: int, parts: int) -> int:
    """Run every configuration whose index belongs to this part and pickle its panel."""
    datasets = C.DATASET_ORDER
    tasks = [(dataset, regime, seed)
             for dataset in datasets for regime in C.REGIMES for seed in C.SEEDS]
    mine = [task for index, task in enumerate(tasks) if index % parts == part]

    print(f"[part {part + 1}/{parts}] {len(mine)} configurations", flush=True)
    rows: list[pd.DataFrame] = []
    for dataset, regime, seed in mine:
        panel, _ = run_panel(datasets=(dataset,), regimes=(regime,), seeds=(seed,))
        rows.append(panel)

    merged = pd.concat(rows, ignore_index=True)
    target = _partial_dir() / f"part_{part}.pkl"
    with target.open("wb") as handle:
        pickle.dump(merged, handle)
    print(f"[part {part + 1}/{parts}] wrote {target.name} ({len(merged)} rows)", flush=True)
    return 0


def publish(panel: pd.DataFrame) -> int:
    """Summarise a finished panel and write every data artefact."""
    summary = summarise(panel)
    panel = panel.sort_values(["dataset", "regime", "detector", "seed"]).reset_index(drop=True)

    tables.print_report(summary, panel)

    payload = export.build_payload(panel, summary)
    json_path = export.write_json(payload)
    workbook = export.write_workbook(panel, summary, configuration_rows())
    raw_csv, summary_csv = export.write_csvs(panel, summary)
    environment = export.write_environment()

    print(f"\n  {json_path.relative_to(C.ROOT)}   ({len(panel)} runs, {len(summary)} cells)")
    print(f"  {workbook.relative_to(C.ROOT)}")
    print(f"  {raw_csv.relative_to(C.ROOT)}")
    print(f"  {summary_csv.relative_to(C.ROOT)}")
    print(f"  {environment.relative_to(C.ROOT)}")
    print("\nnext: python code/make_figs.py && python code/selfcheck.py")
    return 0


def main(argv: list[str]) -> int:
    C.ensure_utf8_console()
    parser = argparse.ArgumentParser(description="run the drift-detector simulation grid")
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--parts", type=int, default=1)
    parser.add_argument("--workers", type=int, default=0,
                        help="spread the grid over this many processes")
    args = parser.parse_args(argv[1:])

    n_tasks = len(C.DATASET_ORDER) * len(C.REGIMES) * len(C.SEEDS)
    if not 1 <= args.parts <= n_tasks or not 0 <= args.part < args.parts:
        parser.error(f"parts must be 1..{n_tasks} and part must be in [0, parts)")
    if args.workers < 0:
        parser.error("workers must be non-negative")
    if args.parts > 1:
        return run_part(args.part, args.parts)
    workers = args.workers or int(os.environ.get("DRIFT_WORKERS", 1))
    workers = min(max(1, workers), n_tasks, 61 if os.name == "nt" else n_tasks)

    started = time.perf_counter()
    print(f"stream simulator v{C.VERSION}")
    print(f"  {len(C.DATASET_ORDER)} datasets x {len(C.REGIMES)} regimes x {len(C.SEEDS)} seeds "
          f"x {len(C.DETECTOR_ORDER)} detectors = "
          f"{len(C.DATASET_ORDER) * len(C.REGIMES) * len(C.DETECTORS) * len(C.SEEDS)} runs")
    panel, _ = run_panel(workers=workers, progress=True)
    print(f"grid finished in {(time.perf_counter() - started) / 60:.1f} min")
    return publish(panel)


if __name__ == "__main__":
    sys.exit(main(sys.argv))
