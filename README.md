# Comparing Concept-Drift Detection Strategies for Financial Fraud Detection

![Python](https://img.shields.io/badge/Python-3.12-336791) ![LightGBM](https://img.shields.io/badge/Classifier-LightGBM-00796B) ![Synthetic streams](https://img.shields.io/badge/Data-Synthetic-455A64)

**A Controlled Simulation Study of Detection Latency, False Alarms, and Recovery Across Drift Regimes**

Yinzhe Lu and Ruming Tang · *Academia Nexus Journal*, 5(3), 2026

[Paper on Google Scholar](https://scholar.google.com/citations?view_op=view_citation&hl=zh-CN&user=KvbWpxAAAAAJ&citation_for_view=KvbWpxAAAAAJ:u-x6o8ySG0sC) · [Quick start](#quick-start) · [Example results](#example-results) · [Study design](#study-design) · [Full simulation](#full-simulation)

When transaction patterns shift, how quickly should a fraud model retrain? An early alarm can reduce missed fraud, but frequent false alarms make retraining expensive.

**Partial replication.** Run all seven policies on one synthetic stream with a known change point. The example implements the paper’s detector thresholds, delayed labels and retraining rule. It produces a new single-seed simulation. The published multi-seed tables have not been independently reproduced.

## Quick start

Use **Python 3.12** from the repository root. The example runs on CPU with no external dataset, API key or GPU. It uses a synthetic profile based on Bank Account Fraud statistics. The first run calibrates the stream locally.

**1. Create and activate an environment.** Choose one block.

Windows PowerShell

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

macOS or Linux

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

**2. Install the six direct dependencies, run the example and check the output.**

```bash
python -m pip install -r code/requirements-probe.txt
python code/probe.py --dataset "Bank Account Fraud" --mode fixed --regime abrupt --seed 1
python code/check_example.py
```

The checker reads `data/probes/fixed/Bank_Account_Fraud/abrupt-1.json`. It verifies the seven policies, selected thresholds, delay accounting, hybrid counts and normalized costs. A successful check prints:

```text
PASS: 7 policies, fixed thresholds, latency, hybrid counts and cost.
```

A pass checks internal consistency only. Inspect any calibration warning separately. Running the same command again replaces its local JSON file.

## Example results

One local CPU run on Linux with Python 3.12 took about 37 seconds after installation. Runtime and metrics can vary. The synthetic stream contains 48,000 transactions with an abrupt change at index 24,000. These are single-run observations, not journal averages.

| Policy | Delay in transactions | Retrains | Relative cost |
|---|---:|---:|---:|
| Baseline | Unmonitored | 0 | 1.000 |
| DDM | No detection | 9 | 1.177 |
| EDDM | 5,183 | 15 | 0.575 |
| Page-Hinkley | No detection | 0 | 1.000 |
| ADWIN | 2,191 | 1 | 0.115 |
| KS-WIN | 1,008 | 56 | 1.279 |
| Hybrid | No detection | 0 | 1.000 |

KS-WIN raised the first post-change alarm, but it retrained 56 times. ADWIN retrained once and had the lowest cost in this run. Cost counts missed frauds from onset until the first post-change alarm or stream end, plus five units per retrain across the monitored stream, divided by baseline misses.

“No detection” means no alarm at or after the change. DDM’s nine retrains all occurred before it. The hybrid saw one ADWIN trigger and one DDM alarm, but they did not meet the confirmation rule.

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

## Other scenarios

Use `--dataset` with `"IEEE-CIS"`, `"Credit Card"` or `"Bank Account Fraud"`. Select `--regime abrupt`, `gradual` or `recurring` and a seed from 1 to 10. The checker above targets only the quick-start example.

To isolate detector tuning, keep the same dataset, regime and seed and change the mode:

```bash
python code/probe.py --dataset "Bank Account Fraud" --mode tuned --regime abrupt --seed 1
```

**Fixed** uses the configured detector thresholds, including KS-WIN alpha 0.005. **Tuned** selects sensitivity on a separate stable sample and can choose a different alpha. Both modes calibrate the synthetic signal and save their settings under `data/probes/<mode>/`. Check `stream_calibration.within_tolerance` before interpreting results. The Credit Card profile has fallen outside the target tolerance in local testing.

For five fast tests without training, run:

```bash
python -m unittest discover -s code/tests -t code -p test_probe.py -v
```

## Full simulation

The original v3.0.0 workflow tunes detectors and reports both detected-only and horizon-censored latency. These choices can affect comparisons with the journal article. For all 630 policy evaluations and figure generation, use a **separate environment** with the full dependency list. This optional workflow is outside the quick-start check.

```bash
python -m pip install -r code/requirements.txt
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
