# Comparing Concept-Drift Detection Strategies for Financial Fraud Detection

![Python](https://img.shields.io/badge/Python-3.12-336791) ![LightGBM](https://img.shields.io/badge/Classifier-LightGBM-00796B) ![Synthetic streams](https://img.shields.io/badge/Data-Synthetic-455A64)

**A Controlled Simulation Study of Detection Latency, False Alarms, and Recovery Across Drift Regimes**

Yinzhe Lu and Ruming Tang · *Academia Nexus Journal*, 5(3), 2026

[Paper on Google Scholar](https://scholar.google.com/citations?view_op=view_citation&hl=zh-CN&user=KvbWpxAAAAAJ&citation_for_view=KvbWpxAAAAAJ:u-x6o8ySG0sC) · [Quick start](#quick-start) · [Study design](#study-design) · [How to run](#how-to-run) · [Simulation settings](code/driftstudy/config.py)

When fraud patterns change, a fast alarm may help a model recover sooner. False alarms also consume retraining resources. This study asks how monitoring policies balance those costs when the underlying classifier and retraining rule are held fixed.

## Study design

We generate synthetic transaction streams with known change points. IEEE-CIS, Credit Card and Bank Account Fraud supply the reference profiles. The simulator does not require customer records or original benchmark downloads.

| Change pattern | What the simulator changes |
|---|---|
| Abrupt | Switches from the original distribution to the new one at a known onset |
| Gradual | Blends the two distributions over 2,000 transactions |
| Recurring | Runs four 5,000-transaction cycles (2,500 changed, 2,500 original), then stays in the original regime |

Each profile and change pattern uses ten seeds. All seven policies see the same stream within each seed. This gives 90 streams and 630 policy evaluations, including 90 baseline evaluations.

| Monitoring policy | Signal |
|---|---|
| No monitoring | Keeps the initial model fixed |
| DDM, EDDM and Page-Hinkley | Changes in prediction performance after labels arrive |
| ADWIN and KS-WIN | Changes in the distribution of model scores |
| ADWIN + DDM | Requires a DDM alarm within 200 transactions of the ADWIN trigger |

The simulation delays labels by 200 transactions. An accepted alarm triggers retraining on the latest 10,000 confirmed examples. The classifier family and retraining window stay fixed across policies.

```mermaid
flowchart TD
    A["Synthetic transactions"] --> B["LightGBM scores"]
    B --> C["Immediate score changes"]
    B --> D["Prediction errors after 200 transactions"]
    C --> E["ADWIN trigger"]
    D --> F["DDM alarm"]
    E --> G{"DDM confirms within 200 transactions?"}
    F --> G
    G -->|Yes| H["Retrain on 10,000 confirmed examples"]
    G -->|No| I["Keep monitoring"]
```

The diagram follows the hybrid policy. Each ADWIN trigger refreshes the deadline. DDM observes every delayed error. A DDM alarm from the trigger through transaction +200 can confirm once, including at the deadline.

## Interpreting the measurements

Read the detection share alongside latency. A low mean delay among detected changes can hide a large number of missed changes.

- **Detection latency** counts transactions from onset to the first qualifying alarm. The summary also reports delay with undetected cases censored at the observation horizon.
- **False alarms** count spurious alerts per 1,000 stable transactions.
- **Recovery** measures precision–recall performance after the distribution changes.
- **Operational cost** compares the policy with the unmonitored baseline on the same stream.

## Implementation scope

The version 3.0.0 simulator calibrates detector sensitivity on a separate stable stream. For example, the original calibration selected KS-WIN alpha 0.0005, while the article specifies 0.005. These settings and the treatment of missed changes affect comparisons. The fixed probe applies the detector thresholds described in the article to the current simulator. Neither mode has been verified to reproduce the published tables. No simulation results are bundled.

## Quick start

From the repository root, create a Python 3.12 virtual environment.

```bash
python -m venv .venv
```

Activate it with `.venv\Scripts\Activate.ps1` in Windows PowerShell or `source .venv/bin/activate` on macOS and Linux. Install the dependencies and inspect the available options.

```bash
python -m pip install -r code/requirements.txt
python code/run_all.py --help
```

### Inspect one stream

Compare the same synthetic IEEE-CIS abrupt change with seed 1. The first call also calibrates the synthetic signal, which can take several minutes. Both modes use this signal.

```bash
python code/probe.py --mode fixed
python code/probe.py --mode tuned
```

- **Fixed** bypasses detector tuning. KS-WIN uses 0.005 and ADWIN uses 0.002.
- **Tuned** uses the same detector selection routine as the full simulation.
- Use `--dataset "Credit Card" --regime gradual --seed 2` to change the scenario. Run `python code/probe.py --help` for all choices.

Each call saves a JSON report under `data/probes/<mode>/<dataset>/<regime>-<seed>.json`. Repeating the same command replaces that report. Inspect the effective thresholds and the stable AUPRC calibration flag before comparing policies. The probe shares calibration caches with the full simulation and leaves the main result tables untouched.

Hybrid counts cover the entire monitored stream. Compare ADWIN triggers and DDM alarms with confirmations to distinguish missing signals from timing mismatches. Only alarms at or after onset count toward detection. A missing latency means no post-onset alarm. The censored value records the observation limit in that case.

### Tests

Run five quick parameter and boundary tests without training. The broader suite includes a single simulation configuration and skips artifact checks when full results are absent.

```bash
python -m unittest discover -s code/tests -t code -p test_probe.py -v
python -m unittest discover -s code/tests -t code -v
```

## How to run the full tuned simulation

To generate the streams, evaluate policies, create figures, check outputs and run tests, use the standalone mode below. It skips the optional Word manuscript comparison. Use one worker on memory-constrained machines.

```bash
python code/run_all.py --no-manuscript --workers 1
```

To check existing local outputs without starting the full pipeline, use the following command after the simulation finishes.

```bash
python code/selfcheck.py --no-manuscript
```

| Local output | Contents |
|---|---|
| `data/raw_runs.csv` | One row per profile, regime, seed and monitoring policy |
| `data/summary.csv` | Aggregated metrics for 63 combinations |
| `data/results.json` | Structured experiment results |
| `data/run_log.txt` and `data/manifest.sha256` | Execution log and file checksums |
| `figures/` | Latency, recovery and cost figures |

## Code guide

[Stream generation](code/driftstudy/streams.py) · [Detector logic](code/driftstudy/detectors.py) · [Training and monitoring](code/driftstudy/pipeline.py) · [Metrics](code/driftstudy/metrics.py) · [Tests](code/tests/test_pipeline.py)
