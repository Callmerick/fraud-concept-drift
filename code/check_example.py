"""Check the README example without importing ML libraries or retraining."""
import json
import math
from pathlib import Path

EXAMPLE = Path(__file__).resolve().parents[1] / "data/probes/fixed/Bank_Account_Fraud/abrupt-1.json"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check(report):
    for key, expected in dict(dataset="Bank Account Fraud", seed=1, mode="fixed",
                              regime="abrupt", label_delay=200).items():
        require(report[key] == expected, f"Unexpected {key}")
    params = report["detector_settings"]
    require(params["KS-WIN"]["alpha"] == 0.005, "Unexpected KS-WIN alpha")
    require(params["ADWIN"]["delta"] == 0.002, "Unexpected ADWIN delta")
    rows = report["results"]
    expected = {"Baseline (no monitoring)", "DDM", "EDDM", "Page-Hinkley",
                "ADWIN", "KS-WIN", "Hybrid (ADWIN+DDM)"}
    require(len(rows) == 7 and {r["detector"] for r in rows} == expected,
            "Expected one row per policy")
    base = next(r for r in rows if r["detector"] == "Baseline (no monitoring)")
    require(base["alarms"] == 0 and base["cost"] == 1, "Invalid baseline")
    for r in rows:
        name = r["detector"]
        require(r["first_change"] == 24000, f"{name}: unexpected onset")
        lag = r["latency"]
        require(r["detected"] == (lag is not None), f"{name}: invalid detection flag")
        require(lag is None or 0 <= lag < 24000, f"{name}: invalid delay")
        require(r["latency_censored"] == (24000 if lag is None else lag),
                f"{name}: incorrect censoring")
        require(r["retrains"] == r["alarms"], f"{name}: alarm count mismatch")
        cost = (r["missed_frauds"] + 5 * r["retrains"]) / base["missed_frauds"]
        require(math.isclose(cost, r["cost"]), f"{name}: inconsistent cost")
        if name == "Hybrid (ADWIN+DDM)":
            require(r["alarms"] == r["hybrid_confirmations"] <= min(
                r["adwin_triggers"], r["ddm_alarms"]), "Invalid hybrid count")


if __name__ == "__main__":
    if not EXAMPLE.is_file():
        raise SystemExit("Run the fixed Bank Account Fraud example in the README first.")
    report = json.loads(EXAMPLE.read_text(encoding="utf-8"))
    check(report)
    print("PASS: 7 policies, fixed thresholds, latency, hybrid counts and cost.")
    if not report["stream_calibration"]["within_tolerance"]:
        print("Warning: stable AUPRC outside calibration tolerance.")
