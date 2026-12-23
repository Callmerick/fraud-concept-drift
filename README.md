# Concept drift in financial fraud detection

![Python](https://img.shields.io/badge/Python-3.12-336791) ![LightGBM](https://img.shields.io/badge/Classifier-LightGBM-00796B) ![Synthetic streams](https://img.shields.io/badge/Data-Synthetic-455A64)

**When fraud patterns change, how soon should a model retrain?** Compare seven monitoring policies on the same synthetic transactions. Measure how quickly each policy detects change, how often it raises false alarms and what retraining costs.

[Paper on Google Scholar](https://scholar.google.com/citations?view_op=view_citation&hl=zh-CN&user=KvbWpxAAAAAJ&citation_for_view=KvbWpxAAAAAJ:u-x6o8ySG0sC) · [Quick start](#quick-start) · [Example results](#example-results) · [Experiment flow](#experiment-flow) · [Hybrid rule](#hybrid-rule) · [Full simulation](#full-simulation)

**Partial replication.** The example implements the paper’s fixed detector thresholds, delayed labels and retraining rule. It runs one scenario with one seed. The journal’s multi-seed tables remain unverified.

## Quick start

Run from the repository root with **Python 3.12** and a CPU. No dataset download or API key is required. The first run calibrates the synthetic stream locally.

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

**3. Check for this message.**

```text
PASS: 7 policies, fixed thresholds, latency, hybrid counts and cost.
```

The [checker](code/check_example.py) reads `data/probes/fixed/Bank_Account_Fraud/abrupt-1.json`. It checks the report’s internal consistency. Review any calibration warning separately. Repeating the command overwrites that report.

## Example results

**KS-WIN detected the change first. ADWIN had the lowest cost.** In this example, KS-WIN retrained 56 times and ADWIN retrained once. The faster alarm came with a higher cost.

| Example setting | Value |
|---|---|
| Synthetic profile | Bank Account Fraud |
| Change | Abrupt, at index 24,000 of 48,000 transactions |
| Detector settings | Fixed, seed 1 |
| Observed runtime | About 37 seconds on one Linux CPU setup after installation |

| Policy | Delay in transactions | Retrains | Relative cost |
|---|---:|---:|---:|
| Baseline | Unmonitored | 0 | 1.000 |
| DDM | No detection | 9 | 1.177 |
| EDDM | 5,183 | 15 | 0.575 |
| Page-Hinkley | No detection | 0 | 1.000 |
| ADWIN | 2,191 | 1 | **0.115** |
| KS-WIN | **1,008** | 56 | 1.279 |
| Hybrid | No detection | 0 | 1.000 |

**Why does DDM show nine retrains and no detection?** All nine alarms occurred before the change. Only an alarm at or after the change counts as a detection.

## Experiment flow

Each policy starts with the same LightGBM model and receives the same transactions in the same order. After a policy retrains, its predictions can diverge from those of other policies.

```mermaid
flowchart TD
    A["Generate one stream with a known change"] --> B["Replay the stream for each policy"]
    B --> C["Baseline"]
    B --> D["DDM, EDDM, Page-Hinkley"]
    B --> E["ADWIN, KS-WIN"]
    B --> F["Hybrid"]
    C --> G["Keep the original model"]
    D --> H["Monitor delayed errors"]
    E --> I["Monitor live scores"]
    F --> J["Combine both signals"]
    H --> K["Retrain on each accepted alarm"]
    I --> K
    J --> K
    G --> L["Compare delay, false alarms, recovery and cost"]
    K --> L
```

Every accepted alarm triggers a fit on the latest **10,000 confirmed examples**. The updated model starts scoring on the next transaction.

## Hybrid rule

The hybrid uses two clocks. A label arrives **200 transactions after scoring**. Separately, an ADWIN trigger opens a **200-transaction window** for DDM to confirm a change.

```mermaid
flowchart TD
    A["Score transaction t"] --> B["ADWIN checks the current score"]
    B --> C{"ADWIN trigger?"}
    C -->|Yes| D["Set or refresh deadline to t + 200"]
    C -->|No| E["Keep the current deadline"]
    D --> F["DDM checks the error from t - 200"]
    E --> F
    F --> G{"DDM alarm inside an open window?"}
    G -->|Yes| H["Close the window and retrain"]
    G -->|No| I["Continue with the current model"]
```

For example, if ADWIN triggers at transaction 1,000, DDM can confirm through 1,200 inclusive. An alarm at 1,201 is too late unless ADWIN has refreshed the deadline. In the example run, ADWIN and DDM each fired once within the hybrid policy, but the timing did not qualify.

## Reading the metrics

| Metric | Interpretation |
|---|---|
| Detection delay | Transactions from onset to the first qualifying alarm. A missing value means no detection. |
| False alarm rate | Alarms per 1,000 monitored transactions before onset. |
| Recovery | Average precision on the post-change evaluation window. Higher is better. |
| Relative cost | Missed frauds during the detection delay plus five units per retrain, divided by baseline misses. The baseline costs 1.000 in this example. |

If a policy misses the change, the missed-fraud count runs to the end of the stream. Retraining costs include **all** alarms, even those before onset. Across seeds, read mean delay alongside detection share. A policy may appear fast if it detects only a few changes.

## Other scenarios

| Change pattern | What the simulator changes |
|---|---|
| Abrupt | Switches from the original distribution to the new one at a known onset |
| Gradual | Blends the two distributions over 2,000 transactions |
| Recurring | Runs four 5,000-transaction cycles (2,500 changed, 2,500 original), then stays in the original regime |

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

Three synthetic profiles × three change patterns × ten seeds give **90 streams**. Seven policies per stream give **630 evaluations**, including 90 baselines.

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

## Citation

Yinzhe Lu and Ruming Tang (2026). [Comparing Concept-Drift Detection Strategies for Financial Fraud Detection: A Controlled Simulation Study of Detection Latency, False Alarms, and Recovery Across Drift Regimes](https://scholar.google.com/citations?view_op=view_citation&hl=zh-CN&user=KvbWpxAAAAAJ&citation_for_view=KvbWpxAAAAAJ:u-x6o8ySG0sC). *Academia Nexus Journal, 5*(3). [Citation metadata](CITATION.cff)
