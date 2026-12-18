"""Validate the run grid, statistical summaries and file formats, then compare Tables 2-5.

Exit 0 means the requested checks passed. Exit 1 means an input, data or integrity
error. Exit 2 means the data passed but at least one manuscript result differs.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import docx
import numpy as np
import pandas as pd

from driftstudy import config as C
from driftstudy.panel import summarise
from tools.paper_tables import find_manuscript, table_values

CELL_KEY = ["dataset", "regime", "detector"]
RUN_KEY = CELL_KEY + ["seed"]
BASELINE = "Baseline (no monitoring)"


def require(condition, message: str) -> None:
    if not condition:
        raise ValueError(message)


def compare_frame(actual: pd.DataFrame, expected: pd.DataFrame, name: str,
                  keys: list[str] | None = None) -> None:
    if keys:
        actual = actual.sort_values(keys).reset_index(drop=True)
        expected = expected.sort_values(keys).reset_index(drop=True)
    try:
        pd.testing.assert_frame_equal(actual, expected, check_dtype=False, check_names=False,
                                      check_like=True, check_exact=False, rtol=1e-10, atol=1e-12)
    except AssertionError as exc:
        raise ValueError(f"{name} differs from expected values: {exc}") from exc


def validate_data() -> pd.DataFrame:
    payload = json.loads(C.RESULTS_JSON.read_text(encoding="utf-8"))
    for field, path in (("stream_calibration", C.CALIBRATION_JSON),
                        ("detector_tuning", C.DETECTOR_TUNING_JSON)):
        require(payload[field] == json.loads(path.read_text(encoding="utf-8"))
                and set(payload[field]) == set(C.DATASET_ORDER),
                f"results.json disagrees with {path.name}")
    for dataset, calibration in payload["stream_calibration"].items():
        difference = abs(calibration["stable_auprc_measured"] - calibration["stable_auprc_target"])
        within = difference <= calibration["tolerance"]
        require(within == calibration["within_tolerance"], f"wrong calibration status for {dataset}")
        if not within:
            print(f"  NOTE  {dataset} stable AUPRC differs from target by {difference:.4f} "
                  f"(tolerance {calibration['tolerance']:.4f})")
    runs = pd.DataFrame(payload["runs"])
    summary = pd.DataFrame(payload["summary"])
    grid = set(itertools.product(C.DATASET_ORDER, C.REGIMES, C.DETECTOR_ORDER, C.SEEDS))
    keys = list(runs[RUN_KEY].itertuples(index=False, name=None))
    require(len(keys) == len(grid) and set(keys) == grid, "duplicate, missing or unknown runs")
    require(payload["meta"]["n_runs"] == len(runs) and payload["meta"]["n_cells"] == len(summary),
            "JSON metadata counts disagree with the data")
    compare_frame(summary, summarise(runs), "JSON cell summaries", CELL_KEY)
    print(f"  PASS  {len(runs)} unique runs and {len(summary)} rederived summaries")

    baseline = runs[runs.detector == BASELINE]
    require((baseline.latency.isna() & (baseline.false_alarm_rate == 0)
             & (baseline.retrains == 0)).all(), "unmonitored baseline raised an alarm")
    deployment = ["dataset", "regime", "seed"]
    paired_misses = runs[deployment].merge(
        baseline[deployment + ["missed_frauds"]], how="left", validate="many_to_one")
    require(np.array_equal(runs["baseline_missed"], paired_misses["missed_frauds"]),
            "cost denominators differ from paired baseline misses")
    denominator = runs.baseline_missed * C.COST_WEIGHT_MISS
    expected_cost = (runs.missed_frauds * C.COST_WEIGHT_MISS + runs.retrains * C.COST_WEIGHT_RETRAIN
                     ) / denominator.where(denominator.gt(0))
    require(np.allclose(runs.cost, expected_cost, equal_nan=True), "normalised cost mismatch")
    require(runs.detected.eq(runs.latency.notna()).all(), "detection flag disagrees with latency")
    counters = runs[["alarms", "retrains", "n_alarms_before_onset", "missed_frauds", "baseline_missed"]]
    require((counters.ge(0) & counters.eq(np.floor(counters))).all().all(),
            "alarm, retraining or missed-fraud counts are invalid")
    require(runs.alarms.eq(runs.retrains).all()
            and runs.alarms.ge(runs.n_alarms_before_onset).all()
            and runs.detected.eq(runs.alarms.gt(runs.n_alarms_before_onset)).all(),
            "alarm counts disagree with retraining or post-onset detection")
    first_change = runs.dataset.map(C.onset_index) - (runs.regime == "gradual") * (C.GRADUAL_WINDOW // 2)
    require(runs.first_change.eq(first_change).all(), "first drift event inconsistent with schedule")
    horizon = runs.dataset.map(C.stream_length) - first_change
    stable = first_change - C.MONITOR_START
    require(runs.stable_transactions.eq(stable).all()
            and np.allclose(runs.false_alarm_rate, 1000 * runs.n_alarms_before_onset / stable),
            "stable-window false-alarm rate mismatch")
    require((runs.latency.dropna() >= 0).all() and (runs.latency.dropna() < horizon[runs.latency.notna()]).all(),
            "latency outside observation window")
    require(np.allclose(runs.latency_censored, runs.latency.fillna(horizon)),
            "censored latency disagrees with follow-up length")
    require(runs.false_alarm_rate.between(0, 1000).all()
            and runs.recovery_auprc.dropna().between(0, 1).all(), "invalid metric range")
    print("  PASS  paired costs, baseline behavior, latency censoring and metric ranges")

    compare_frame(pd.read_csv(C.RAW_CSV), runs, "raw_runs.csv", RUN_KEY)
    compare_frame(pd.read_csv(C.SUMMARY_CSV), summary, "summary.csv", CELL_KEY)
    with pd.ExcelFile(C.WORKBOOK) as book:
        required = {"README", "raw_runs", "summary", "table2_latency", "table2_detections",
                    "table3_false_alarm", "table4_recovery", "table5_cost", "figure1_latency",
                    "figure2_panel_data", "figure3_cost", "dataset_specs", "detector_config",
                    "stream_config", "configuration"}
        require(required.issubset(book.sheet_names), f"missing sheets: {required - set(book.sheet_names)}")
        compare_frame(book.parse("raw_runs"), runs, "workbook raw_runs", RUN_KEY)
        compare_frame(book.parse("summary"), summary, "workbook summary", CELL_KEY)
        figure2_names = {
            "detector": "Detector", "regime": "Regime",
            "latency_mean": "Latency mean", "latency_sd": "Latency sd",
            "false_alarm_rate_mean": "False alarm mean (per 1k)", "false_alarm_rate_sd": "False alarm sd",
            "recovery_auprc_mean": "Recovery mean (AUPRC)", "recovery_auprc_sd": "Recovery sd",
            "n_detected": "n_detected", "latency_mean_censored": "latency_mean_censored",
        }
        fig2 = summary.loc[summary.dataset == C.PRIMARY_DATASET, list(figure2_names)].rename(columns=figure2_names)
        compare_frame(book.parse("figure2_panel_data"), fig2, "figure2_panel_data", ["Detector", "Regime"])
        for sheet, metric, fixed, value, pivot, digits in [
            ("table2_latency", "latency_mean", "dataset", C.PRIMARY_DATASET, "regime", 0),
            ("table2_detections", "n_detected", "dataset", C.PRIMARY_DATASET, "regime", 0),
            ("table3_false_alarm", "false_alarm_rate_mean", "dataset", C.PRIMARY_DATASET, "regime", 2),
            ("table4_recovery", "recovery_auprc_mean", "dataset", C.PRIMARY_DATASET, "regime", 2),
            ("table5_cost", "cost_mean", "regime", "abrupt", "dataset", 2),
            ("figure1_latency", "latency_mean", "regime", "gradual", "dataset", 0),
            ("figure3_cost", "cost_mean", "dataset", C.PRIMARY_DATASET, "regime", 2),
        ]:
            view = summary[summary[fixed] == value].pivot(index="detector", columns=pivot, values=metric)
            view = view.map(lambda x: round(float(x), digits) if pd.notna(x) else np.nan)
            actual = book.parse(sheet, index_col=0)
            if pivot == "regime":
                actual.columns = actual.columns.str.lower()
            compare_frame(actual, view, sheet)
    print("  PASS  CSV, workbook and JSON agree on raw rows, summaries and table values")
    return summary


def compare_manuscript(path: Path, summary: pd.DataFrame) -> pd.DataFrame:
    document = docx.Document(str(path))
    cells = {tuple(row[k] for k in CELL_KEY): row
             for row in summary.astype(object).where(summary.notna(), None).to_dict("records")}
    desired = table_values(cells)
    rows = []
    for table_id, metric in enumerate(("latency", "false_alarm_rate", "recovery_auprc", "cost"), 2):
        require(len(document.tables) >= table_id, f"missing manuscript Table {table_id}")
        table = document.tables[table_id - 1]
        axes = C.DATASET_ORDER if metric == "cost" else C.REGIMES
        header = [c.text.strip().casefold() for c in table.rows[0].cells]
        require(header == ["detector"] + [a.casefold() for a in axes]
                and len(table.rows) == len(C.DETECTOR_ORDER) + 1,
                f"unexpected schema in manuscript Table {table_id}")
        for r, expected in enumerate(desired[f"Table {table_id}"], 1):
            detector = expected[0]
            actual = [c.text.strip() for c in table.rows[r].cells]
            require(actual[0] == detector and len(actual) == len(expected),
                    f"unexpected detector or row width in Table {table_id} row {r}")
            for axis, original, simulated in zip(axes, actual[1:], expected[1:]):
                normal = lambda s: s.replace(",", "").replace("\u2212", "-").strip()
                rows.append({"dataset": axis if metric == "cost" else C.PRIMARY_DATASET,
                             "regime": "abrupt" if metric == "cost" else axis,
                             "detector": detector, "metric": metric, "manuscript": original,
                             "simulated": simulated, "match": normal(original) == normal(simulated)})
    return pd.DataFrame(rows)


def main(argv: list[str]) -> int:
    C.ensure_utf8_console()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", nargs="?", type=Path, help="manuscript Word file")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--manuscript", type=Path)
    group.add_argument("--no-manuscript", action="store_true", help="check the simulation data alone")
    parser.add_argument("--read-only", action="store_true",
                        help="verify the existing paper_comparison.csv instead of writing it")
    args = parser.parse_args(argv[1:])
    if args.path and (args.manuscript or args.no_manuscript):
        parser.error("pass the manuscript once")
    try:
        summary = validate_data()
        if args.no_manuscript:
            print("RESULT: simulation data verified")
            return 0
        path = find_manuscript(args.manuscript or args.path)
        comparison = compare_manuscript(path, summary)
        if args.read_only:
            previous = pd.read_csv(C.PAPER_COMPARISON, dtype={"manuscript": str, "simulated": str})
            compare_frame(previous, comparison, "paper_comparison.csv")
        else:
            comparison.to_csv(C.PAPER_COMPARISON, index=False, encoding="utf-8", lineterminator="\n")
        matches = int(comparison.match.sum())
        print(f"  {path.name}: {matches}/{len(comparison)} cells agree in Tables 2-5")
        if matches != len(comparison):
            print("RESULT: simulation data verified; manuscript discrepancies in data/paper_comparison.csv")
            return 2
        print("RESULT: simulation data verified and manuscript Tables 2-5 agree")
        return 0
    except (ValueError, OSError, KeyError) as exc:
        print(f"RESULT: validation failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
