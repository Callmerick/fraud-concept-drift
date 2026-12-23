"""Inspect one synthetic stream under fixed or calibrated detector settings."""
import argparse
import json

import pandas as pd

from driftstudy import config as C, detectors, pipeline, streams


def probe(dataset, regime, seed, mode):
    if mode not in ("fixed", "tuned"):
        raise ValueError("Choose fixed or tuned")
    overrides = detectors.tune_sensitivity(dataset) if mode == "tuned" else {}
    settings = {name: {**C.DETECTORS[name]["params"], **overrides.get(name, {})}
                for name in C.DETECTOR_ORDER}
    hybrid = settings["Hybrid (ADWIN+DDM)"]
    hybrid.setdefault("drift_z", C.DETECTORS["DDM"]["params"]["drift_z"])
    rows = pipeline.run_configuration(dataset, regime, seed, parameters=overrides)
    return {
        "mode": mode, "version": C.VERSION, "dataset": dataset, "regime": regime,
        "seed": seed, "label_delay": C.LABEL_DELAY,
        "signal": float(streams.calibrate_signal(dataset)),
        "detector_settings": settings,
        "results": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["fixed", "tuned"], default="fixed")
    parser.add_argument("--dataset", choices=C.DATASET_ORDER, default="IEEE-CIS")
    parser.add_argument("--regime", choices=C.REGIMES, default="abrupt")
    parser.add_argument("--seed", type=int, choices=C.SEEDS, default=1)
    args = parser.parse_args()
    report = probe(**vars(args))
    calibration = json.loads(C.CALIBRATION_JSON.read_text(encoding="utf-8"))[args.dataset]
    report["stream_calibration"] = calibration
    if not calibration["within_tolerance"]:
        print("Warning: stable AUPRC is outside the target tolerance. See stream_calibration.")
    folder = C.DATA_DIR / "probes" / args.mode / args.dataset.replace(" ", "_")
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{args.regime}-{args.seed}.json"
    # Convert NumPy scalars and undefined metrics to portable JSON.
    report["results"] = json.loads(pd.DataFrame(report["results"]).to_json(
        orient="records", double_precision=15))
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"{args.mode}: {args.dataset}, {args.regime}, seed {args.seed}")
    for row in report["results"]:
        lag = row["latency"]
        status = "unmonitored" if row["family"] == "none" else (
            "no detection" if lag is None else f"delay {int(lag)}")
        print(f"{row['detector']:25s} {status}")
        if row["family"] == "hybrid":
            for field in ("adwin_triggers", "ddm_alarms", "hybrid_confirmations"):
                print(f"  {field}: {int(row[field])}")
    print(path)


if __name__ == "__main__":
    main()
