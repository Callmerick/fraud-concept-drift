"""Console report of the current simulation results."""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C
from .export import wide

DASH = "\u2014"


def fmt(value, dp: int) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return DASH
    if dp == 0:
        return f"{int(round(value)):,}"
    return f"{value:.{dp}f}"


def print_table(title: str, table: pd.DataFrame, dp: int, labels: list[str]) -> None:
    print(f"\n=== {title} ===")
    width = max(len(str(name)) for name in table.index) + 2
    print(f"{'Detector':{width}s}" + "".join(f"{label:>12s}" for label in labels))
    for detector, row in table.iterrows():
        cells = "".join(f"{fmt(value, dp):>12s}" for value in row.to_numpy())
        print(f"{detector:{width}s}{cells}")


def print_report(summary: pd.DataFrame, panel: pd.DataFrame) -> None:
    """Print Tables 2-5, the Figure 1 and Figure 3 views, and the dispersion audit."""
    print(f"seeds={len(C.SEEDS)} regimes={len(C.REGIMES)} "
          f"datasets={len(C.DATASET_ORDER)} detectors={len(C.DETECTOR_ORDER)} "
          f"runs={len(panel)}")
    sizes = ", ".join(f"{name} {size:,}" for name, size in C.STREAM_SIZE.items())
    print(f"stream length by dataset: {sizes}")
    print(f"label delay={C.LABEL_DELAY} retrain window={C.RETRAIN_WINDOW:,} "
          f"monitoring from={C.MONITOR_START:,}")

    latency_ieee = wide(summary, "latency", C.PRIMARY_DATASET)
    far_ieee = wide(summary, "false_alarm_rate", C.PRIMARY_DATASET)
    rec_ieee = wide(summary, "recovery_auprc", C.PRIMARY_DATASET)
    cost_ieee = wide(summary, "cost", C.PRIMARY_DATASET)

    cost_abrupt = summary[summary["regime"] == "abrupt"].pivot(
        index="detector", columns="dataset", values="cost_mean"
    ).reindex(list(C.DETECTOR_ORDER))[list(C.DATASET_ORDER)]
    latency_gradual = summary[summary["regime"] == "gradual"].pivot(
        index="detector", columns="dataset", values="latency_mean"
    ).reindex(list(C.DETECTOR_ORDER))[list(C.DATASET_ORDER)]

    print_table("Table 2  Detection latency on IEEE-CIS (transactions to alarm)",
                latency_ieee, 0, list(C.REGIMES))
    counts = summary[summary["dataset"] == C.PRIMARY_DATASET].pivot(
        index="detector", columns="regime", values="n_detected"
    ).reindex(list(C.DETECTOR_ORDER))[list(C.REGIMES)]
    print_table(f"Post-onset detections contributing to Table 2 (out of {len(C.SEEDS)})",
                counts, 0, list(C.REGIMES))
    print_table("Table 3  False-alarm rate on IEEE-CIS (per 1,000 stable transactions)",
                far_ieee, 2, list(C.REGIMES))
    print_table("Table 4  Post-drift recovery on IEEE-CIS (AUPRC)",
                rec_ieee, 2, list(C.REGIMES))
    print_table("Table 5  Operational cost, abrupt regime (baseline = 1.00)",
                cost_abrupt, 2, list(C.DATASET_ORDER))
    print_table("Figure 1  Detection latency under gradual drift (all datasets)",
                latency_gradual, 0, list(C.DATASET_ORDER))
    print_table("Figure 3  Operational cost on IEEE-CIS across regimes",
                cost_ieee, 2, list(C.REGIMES))

    spread = summary[summary["dataset"] == C.PRIMARY_DATASET].pivot(
        index="detector", columns="regime", values="cost_sd"
    ).reindex(list(C.DETECTOR_ORDER))[list(C.REGIMES)]
    print("\n=== across-seed dispersion (cost sd, IEEE-CIS) ===")
    for detector, row in spread.iterrows():
        cells = "  ".join(f"{regime}:{value:.4f}" for regime, value in row.items())
        print(f"  {detector:24s} {cells}")
