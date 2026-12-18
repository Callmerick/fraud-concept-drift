"""Export layer: JSON, workbook, flat CSVs, environment record and integrity manifest.

`data/results.json` is the single source of truth for every reported number; the workbook and
the CSVs are views of it, and the manifest lets a reader prove that no file changed after the
package was built.
"""

from __future__ import annotations

import hashlib
import json
import platform
import re
import sys
import zipfile
from datetime import datetime
from importlib.metadata import version
from pathlib import Path

import pandas as pd
from openpyxl.styles import Font

from . import config as C


# ---------------------------------------------------------------------------
# shaping
# ---------------------------------------------------------------------------

def wide(summary: pd.DataFrame, metric: str, dataset: str,
         index: str = "detector") -> pd.DataFrame:
    """Detectors x regimes view of one metric on one dataset."""
    sub = summary[summary["dataset"] == dataset]
    table = sub.pivot(index=index, columns="regime", values=f"{metric}_mean")
    return table.reindex(list(C.DETECTOR_ORDER))[list(C.REGIMES)]


def records(frame: pd.DataFrame) -> list[dict]:
    """DataFrame records with missing values as JSON null (pandas would emit NaN)."""
    clean = frame.astype(object).where(pd.notna(frame), None)
    return clean.to_dict(orient="records")


# ---------------------------------------------------------------------------
# JSON
# ---------------------------------------------------------------------------

def build_payload(panel: pd.DataFrame, summary: pd.DataFrame) -> dict:
    """Assemble the results document (protocol, configuration, per-seed runs, cell summary)."""
    calibration = json.loads(C.CALIBRATION_JSON.read_text(encoding="utf-8"))
    return {
        "meta": {
            "version": C.VERSION,
            "paper": C.PAPER_TITLE,
            "data_source": "Synthetic transaction streams generated from dataset-level specifications.",
            "reference_comparison": "Run selfcheck.py with the manuscript to generate paper_comparison.csv.",
            "latency_summary": "Mean among runs with a post-onset alarm. See n_detected and n_seeds for coverage.",
            "latency_censored": "For monitored runs without a post-onset alarm, use the observation horizon.",
            "generated_by": "code/simulate.py",
            "seeds": list(C.SEEDS),
            "regimes": list(C.REGIMES),
            "datasets": list(C.DATASET_ORDER),
            "detectors": list(C.DETECTOR_ORDER),
            "primary_dataset": C.PRIMARY_DATASET,
            "metrics": ["latency", "false_alarm_rate", "recovery_auprc", "cost"],
            "n_runs": int(len(panel)),
            "n_cells": int(len(summary)),
        },
        "protocol": C.protocol_summary(),
        "classifier": C.CLASSIFIER,
        "datasets": {name: dict(spec) for name, spec in C.DATASETS.items()},
        "detectors": {
            name: {
                "family": spec["family"],
                "signal": spec["signal"],
                "retrains": spec["retrains"],
                "parameters": spec["params"],
            }
            for name, spec in C.DETECTORS.items()
        },
        "stream_calibration": calibration,
        "detector_tuning": json.loads(C.DETECTOR_TUNING_JSON.read_text(encoding="utf-8")),
        "cost_model": {
            "formula": "C = a*F + b*R, normalised by the unmonitored baseline",
            "F": "Missed frauds during the post-onset detection lag, through the observation horizon for undetected runs.",
            "R": "Number of actual model retrainings during monitoring.",
            "denominator": "Missed-fraud cost of the unmonitored model on the same stream.",
            "a_missed_fraud": C.COST_WEIGHT_MISS,
            "b_retrain": C.COST_WEIGHT_RETRAIN,
        },
        "runs": records(panel),
        "summary": records(summary),
    }


def write_json(payload: dict) -> Path:
    C.DATA_DIR.mkdir(parents=True, exist_ok=True)
    C.RESULTS_JSON.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    return C.RESULTS_JSON


def load_results() -> dict:
    return json.loads(C.RESULTS_JSON.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# workbook
# ---------------------------------------------------------------------------

def _stabilise_workbook(path: Path) -> None:
    """Rewrite the workbook so that repeated runs are byte-identical.

    openpyxl stamps every ZIP member, and ``docProps/core.xml``, with the current time. Both
    are pinned here; the rewritten package is buffered and then written back to the same path,
    so no rename is needed.
    """
    import io

    buffer = io.BytesIO()
    with zipfile.ZipFile(path) as zin, zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            data = zin.read(item.filename)
            if item.filename == "docProps/core.xml":
                data = re.sub(rb"(<dcterms:modified[^>]*>)[^<]*",
                              rb"\g<1>2024-01-01T00:00:00Z", data)
            item.date_time = (1980, 1, 1, 0, 0, 0)
            zout.writestr(item, data)
    path.write_bytes(buffer.getvalue())


def _dataset_rows() -> list[dict]:
    return [
        {
            "Dataset": name,
            "Transactions": spec["transactions"],
            "Fraud rate": f"{spec['fraud_rate'] * 100:g}%",
            "Features": spec["features"],
            "Time span": spec["time_span"],
            "Stream basis": spec["stream_basis"],
            "License": spec["license"],
            "Stable AUPRC": spec["stable_auprc"],
        }
        for name, spec in C.DATASETS.items()
    ]


def _detector_rows() -> list[dict]:
    return [
        {
            "Detector": name,
            "Family": spec["family"],
            "Monitored signal": spec["signal"],
            "Triggers retraining": spec["retrains"],
            "Reference parameters": ", ".join(f"{k}={v}" for k, v in spec["params"].items())
            or "none (never retrains)",
        }
        for name, spec in C.DETECTORS.items()
    ]


def _protocol_rows() -> list[dict]:
    rows = []
    for name, value in C.protocol_summary().items():
        if isinstance(value, dict):
            rows.extend({"Parameter": f"{name} ({key})", "Value": item}
                        for key, item in value.items())
        else:
            if isinstance(value, (tuple, list)):
                value = ", ".join(map(str, value))
            rows.append({"Parameter": name, "Value": value})
    return rows


def _readme_rows(panel: pd.DataFrame) -> list[list[str]]:
    return [
        ["simulation_results.xlsx", "Workbook produced by code/simulate.py"],
        ["", ""],
        ["summary", "All dataset/regime/detector cells, including detection counts and latency summaries."],
        ["raw_runs", f"{len(panel)} rows: one row per (dataset, regime, detector, seed)"],
        ["table2_latency", "Detection latency, IEEE-CIS (mean over runs with a post-onset alarm)"],
        ["table2_detections", f"How many of the {len(C.SEEDS)} runs per cell raised a post-onset alarm"],
        ["table3_false_alarm", "False alarms per 1,000 stable transactions, IEEE-CIS (Table 3)"],
        ["table4_recovery", "Post-drift recovery as AUPRC, IEEE-CIS (Table 4)"],
        ["table5_cost", "Normalised operational cost, abrupt regime, all datasets (Table 5)"],
        ["figure1_latency", "Detection latency under gradual drift, all datasets (Figure 1)"],
        ["figure2_panel_data", "Latency / false alarms / recovery across regimes (Figure 2)"],
        ["figure3_cost", "Operational cost per detector and regime, IEEE-CIS (Figure 3)"],
        ["dataset_specs", "Dataset specifications (paper Table 1)"],
        ["detector_config", "Detector families and reference hyper-parameters (Section 3.3)"],
        ["stream_config", "Protocol constants of the stream simulator (Section 3.1-3.3)"],
        ["configuration", "Grid of the study with detector families and signals"],
        ["", ""],
        ["Provenance", "Synthetic runs and their summaries are exported alongside results.json."],
        ["Sensitivity", "Dataset-specific settings selected during calibration are recorded in detector_tuning.json."],
        ["Reference", "Run code/selfcheck.py with the manuscript to generate paper_comparison.csv."],
        ["Flat copies", "raw_runs.csv and summary.csv hold the same tables for scripting."],
        ["Seeds", f"{len(C.SEEDS)} seeds per cell; reported values are across-seed means."],
        ["Dispersion", "Across-seed standard deviation (ddof=1) is kept in results.json."],
        ["Units", "Latency in transactions; false alarms per 1,000 stable transactions;"],
        ["", "recovery as AUPRC; cost normalised so the unmonitored baseline equals 1.00."],
        ["Cost", "Missed frauds during detection lag and all actual retrains, relative to the same unmonitored stream."],
        ["Note", "Baseline latency is undefined: the unmonitored model never alarms."],
    ]


def write_workbook(panel: pd.DataFrame, summary: pd.DataFrame,
                   configuration: list[dict]) -> Path:
    C.DATA_DIR.mkdir(parents=True, exist_ok=True)

    table2 = wide(summary, "latency", C.PRIMARY_DATASET).copy()
    table2 = table2.map(lambda v: None if v is None or pd.isna(v) else int(round(float(v))))
    table3 = wide(summary, "false_alarm_rate", C.PRIMARY_DATASET).map(
        lambda v: None if v is None or pd.isna(v) else round(float(v), 2))
    table4 = wide(summary, "recovery_auprc", C.PRIMARY_DATASET).map(
        lambda v: None if v is None or pd.isna(v) else round(float(v), 2))
    table5 = summary[summary["regime"] == "abrupt"].pivot(
        index="detector", columns="dataset", values="cost_mean"
    ).reindex(list(C.DETECTOR_ORDER))[list(C.DATASET_ORDER)].map(
        lambda v: None if v is None or pd.isna(v) else round(float(v), 2))
    fig1 = summary[summary["regime"] == "gradual"].pivot(
        index="detector", columns="dataset", values="latency_mean"
    ).reindex(list(C.DETECTOR_ORDER))[list(C.DATASET_ORDER)].map(
        lambda v: None if v is None or pd.isna(v) else int(round(float(v))))
    fig3 = wide(summary, "cost", C.PRIMARY_DATASET).map(
        lambda v: None if v is None or pd.isna(v) else round(float(v), 2))

    def as_sheet(frame: pd.DataFrame, first: str, capitalise: bool = True) -> pd.DataFrame:
        """Detector-labelled sheet; regime columns are capitalised, dataset names kept."""
        out = frame.copy()
        out.insert(0, "Detector", out.index)
        labels = [c.capitalize() if capitalise else c for c in out.columns[1:]]
        out.columns = [first] + labels
        return out.reset_index(drop=True)

    fig2 = summary[summary["dataset"] == C.PRIMARY_DATASET][
        ["detector", "regime", "latency_mean", "latency_sd",
         "false_alarm_rate_mean", "false_alarm_rate_sd",
         "recovery_auprc_mean", "recovery_auprc_sd",
         "n_detected", "latency_mean_censored"]
    ].rename(columns={
        "detector": "Detector", "regime": "Regime",
        "latency_mean": "Latency mean", "latency_sd": "Latency sd",
        "false_alarm_rate_mean": "False alarm mean (per 1k)",
        "false_alarm_rate_sd": "False alarm sd",
        "recovery_auprc_mean": "Recovery mean (AUPRC)",
        "recovery_auprc_sd": "Recovery sd",
    })

    with pd.ExcelWriter(C.WORKBOOK, engine="openpyxl") as xl:
        # fixed document properties keep the workbook byte-identical across runs
        xl.book.properties.creator = "code/simulate.py"
        xl.book.properties.lastModifiedBy = "code/simulate.py"
        xl.book.properties.created = datetime(2024, 1, 1)
        xl.book.properties.modified = datetime(2024, 1, 1)

        pd.DataFrame(_readme_rows(panel), columns=["Sheet", "Contents"]).to_excel(
            xl, sheet_name="README", index=False)
        panel.to_excel(xl, sheet_name="raw_runs", index=False)
        summary.to_excel(xl, sheet_name="summary", index=False)
        as_sheet(table2, "Detector").to_excel(xl, sheet_name="table2_latency", index=False)
        detections = summary[summary["dataset"] == C.PRIMARY_DATASET].pivot(
            index="detector", columns="regime", values="n_detected"
        ).reindex(list(C.DETECTOR_ORDER))[list(C.REGIMES)].astype("Int64")
        as_sheet(detections, "Detector").to_excel(
            xl, sheet_name="table2_detections", index=False)
        as_sheet(table3, "Detector").to_excel(xl, sheet_name="table3_false_alarm", index=False)
        as_sheet(table4, "Detector").to_excel(xl, sheet_name="table4_recovery", index=False)
        as_sheet(table5, "Detector", capitalise=False).to_excel(
            xl, sheet_name="table5_cost", index=False)
        as_sheet(fig1, "Detector", capitalise=False).to_excel(
            xl, sheet_name="figure1_latency", index=False)
        fig2.to_excel(xl, sheet_name="figure2_panel_data", index=False)
        as_sheet(fig3, "Detector").to_excel(xl, sheet_name="figure3_cost", index=False)
        pd.DataFrame(_dataset_rows()).to_excel(xl, sheet_name="dataset_specs", index=False)
        pd.DataFrame(_detector_rows()).to_excel(xl, sheet_name="detector_config", index=False)
        pd.DataFrame(_protocol_rows()).to_excel(xl, sheet_name="stream_config", index=False)
        pd.DataFrame(configuration).to_excel(xl, sheet_name="configuration", index=False)

        for sheet in xl.book.worksheets:
            for cell in sheet[1]:
                cell.font = Font(bold=True)
            for column in sheet.columns:
                longest = max((len(str(c.value)) for c in column if c.value is not None),
                              default=8)
                sheet.column_dimensions[column[0].column_letter].width = min(46, longest + 2)
            sheet.freeze_panes = "A2"

    _stabilise_workbook(C.WORKBOOK)
    return C.WORKBOOK


# ---------------------------------------------------------------------------
# flat CSVs and environment record
# ---------------------------------------------------------------------------

def write_csvs(panel: pd.DataFrame, summary: pd.DataFrame) -> tuple[Path, Path]:
    C.DATA_DIR.mkdir(parents=True, exist_ok=True)
    panel.to_csv(C.RAW_CSV, index=False, encoding="utf-8", lineterminator="\n")
    summary.to_csv(C.SUMMARY_CSV, index=False, encoding="utf-8", lineterminator="\n")
    return C.RAW_CSV, C.SUMMARY_CSV


def write_environment() -> Path:
    """Record the interpreter and the exact package versions the outputs were built with."""
    distributions = ("numpy", "pandas", "openpyxl", "matplotlib", "Pillow", "python-docx",
                     "scipy", "scikit-learn", "lightgbm", "river")
    packages = {name: version(name) for name in distributions}
    payload = {
        "generator": "code/simulate.py",
        "version": C.VERSION,
        "python": sys.version.split()[0],
        "implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "packages": packages,
        "seeds": len(C.SEEDS),
        "regimes": list(C.REGIMES),
        "datasets": list(C.DATASET_ORDER),
        "detectors": list(C.DETECTOR_ORDER),
    }
    C.ENVIRONMENT_JSON.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    return C.ENVIRONMENT_JSON


# ---------------------------------------------------------------------------
# integrity manifest
# ---------------------------------------------------------------------------

def manifest_targets(require_comparison: bool = True) -> list[Path]:
    """All study sources and outputs, including required but currently absent outputs."""
    required = {
        C.CODE_DIR / "requirements.txt", C.RESULTS_JSON, C.WORKBOOK, C.RAW_CSV,
        C.SUMMARY_CSV, C.ENVIRONMENT_JSON, C.CALIBRATION_JSON,
        C.DETECTOR_TUNING_JSON, *C.FIGURES.values(),
    }
    if require_comparison:
        required.add(C.PAPER_COMPARISON)
    files = set(required)
    for directory in (C.CODE_DIR, C.DATA_DIR, C.FIG_DIR):
        for path in directory.rglob("*"):
            parts = path.relative_to(directory).parts
            if (path.is_file() and "__pycache__" not in parts and "_partial" not in parts
                    and path.suffix != ".pyc" and path not in (C.RUN_LOG, C.MANIFEST)):
                files.add(path)
    return sorted(files, key=lambda path: path.relative_to(C.ROOT).as_posix())


def digest(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def write_manifest(require_comparison: bool = True) -> Path:
    lines = [f"{digest(path)}  {path.relative_to(C.ROOT).as_posix()}"
             for path in manifest_targets(require_comparison)]
    C.MANIFEST.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return C.MANIFEST


def verify_manifest(require_comparison: bool = True) -> tuple[bool, list[str]]:
    """Match the target set and the expected SHA-256 for each file."""
    if not C.MANIFEST.is_file():
        return False, [f"manifest not found: {C.MANIFEST}"]

    problems = []
    recorded = {}
    for line in C.MANIFEST.read_text(encoding="utf-8").splitlines():
        checksum, separator, relative = line.partition("  ")
        if not separator or not re.fullmatch(r"[a-f0-9]{64}", checksum) or not relative:
            problems.append(f"invalid manifest entry: {line}")
        elif relative in recorded:
            problems.append(f"duplicate entry: {relative}")
        else:
            recorded[relative] = checksum

    targets = {p.relative_to(C.ROOT).as_posix(): p for p in manifest_targets(require_comparison)}
    for relative in sorted(recorded.keys() - targets.keys()):
        problems.append(f"recorded file missing or outside package targets: {relative}")
    for relative, path in targets.items():
        if not path.is_file():
            problems.append(f"missing: {relative}")
        elif relative not in recorded:
            problems.append(f"not in manifest: {relative}")
        elif recorded[relative] != digest(path):
            problems.append(f"modified: {relative}")
    return not problems, problems
