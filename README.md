<p align="center">
  <img src="docs/assets/readme/banner.svg" width="100%" alt="SynthGuard-Ops: quality-gated synthetic data, served live. Hold-out ROC-AUC 0.8844, champion TVAE, MIA AUC 0.491, Deliverable 2 live.">
</p>

<p align="center">
  <a href="https://synthguard-ui.onrender.com"><b>LIVE UI</b></a> &nbsp;·&nbsp;
  <a href="https://synthguard-ops.onrender.com/docs"><b>API DOCS</b></a> &nbsp;·&nbsp;
  <a href="#closed-loop-evidence"><b>EVIDENCE</b></a> &nbsp;·&nbsp;
  <a href="#reproduce-in-one-command"><b>REPRODUCE</b></a> &nbsp;·&nbsp;
  <a href="#team-contributions"><b>TEAM</b></a>
</p>

**SynthGuard-Ops** generates synthetic versions of the UCI **Adult Income** dataset, scores every
candidate generator for **fidelity**, **downstream utility** and **privacy risk**, and registers the
best one in MLflow. An income classifier trained **only on that synthetic data** is served live with
SHAP explanations, monitored for drift, and retrained, promoted or rolled back through gated pull requests.

MLOps course project, FAST National University (BSCS 2023).
Deliverable 1 (pipeline) and Deliverable 2 (production and monitoring) are complete.

| Each candidate is scored for | Measured by |
|---|---|
| **Fidelity** | statistical match with the real data (SDMetrics quality, column shapes, correlations) |
| **Utility** | train on synthetic, test on real (TSTR) against train on real, test on real (TRTR) |
| **Privacy** | membership-inference AUC, exact-match rate, distance to closest record (DCR) |

---

## <img src="docs/assets/readme/icon-live.svg" width="22" height="22" alt=""> Live deployment

| Service | URL |
|---|---|
| **UI** (Streamlit) | https://synthguard-ui.onrender.com |
| **API** (FastAPI) | https://synthguard-ops.onrender.com · docs at [`/docs`](https://synthguard-ops.onrender.com/docs) |

> **Warm up first.** Both services run on Render's free tier and sleep after about 15 minutes without
> traffic; the first request after a sleep takes about a minute. Before a demo, wake both:
> ```bash
> python scripts/smoke_test_api.py --url https://synthguard-ops.onrender.com --wait 180   # API: /health, /predict, /metrics
> curl -s -m 180 https://synthguard-ui.onrender.com/_stcore/health                        # UI: prints "ok"
> ```
> The UI also waits for a sleeping API on its own (up to 3 minutes).

<p align="center">
  <img src="docs/assets/ui-predict.png" width="100%" alt="The SynthGuard-Ops UI: status bar with model version, commit and API status; input form; prediction >50K at 95.2% confidence; SHAP contribution chart">
</p>

The UI shows the live model version, the deployed commit and the API status in its top bar. Its form
is built from the API's `/openapi.json`, so it always matches the deployed schema. A prediction
returns the label, P(income > 50K), a confidence ring and a SHAP chart of which features pushed the
prediction up or down.

| Endpoint | What it does |
|---|---|
| `GET /health` | Service status, model version, deployed commit |
| `POST /predict` | Income prediction (`>50K` / `<=50K`), probability, confidence and TreeSHAP explanation (top features) |
| `GET /metrics` | Prometheus metrics: requests, latency, errors, predictions, drift |
| `GET /generate?n=` | Synthetic rows from the champion generator; **off on Render** (needs torch/SDV), on locally with `make serve` |

```bash
curl -s https://synthguard-ops.onrender.com/health
curl -s -X POST https://synthguard-ops.onrender.com/predict -H 'Content-Type: application/json' -d '{
  "age": 45, "workclass": "Private", "fnlwgt": 190000, "education": "Masters", "education_num": 14,
  "marital_status": "Married-civ-spouse", "occupation": "Exec-managerial", "relationship": "Husband",
  "race": "White", "sex": "Male", "capital_gain": 0, "capital_loss": 0, "hours_per_week": 50,
  "native_country": "United-States"}'
```

- **Hosting.** Two Render free Docker web services (Oregon):
  - the API is built from `Dockerfile.serve` (no torch/SDV, fits in 512 MB);
  - the UI is built from `Dockerfile.ui`, with `SYNTHGUARD_API_URL` set to the live API.
- **Deploys only through the gate.** On every merge to `main`, `deploy.yml` runs, in order:
  - lint, tests, data validation, the evaluation gate and a 512 MB image smoke test;
  - only if all pass, it calls Render's deploy hook (Render auto-deploy is off);
  - it waits until the live `/health` reports the new commit (or a later one on `main`);
  - it smoke-tests the live URL.
- **PR gate.** `pr-gate.yml` runs the same evaluation gate on every pull request and marks a worse
  model **BLOCKED** (example: [PR #35](https://github.com/turab1020/SynthGuard-Ops/pull/35)).
  - It is not a required branch-protection check.
  - The deploy gate above is what guarantees that a worse model never reaches the live URL, even after a merge.

Run the UI locally:

```bash
pip install -r ui/requirements.txt
streamlit run ui/app.py                                           # against the live API
SYNTHGUARD_API_URL=http://localhost:8000 streamlit run ui/app.py  # against a local API (adds the Generate tab)
```

---

## <img src="docs/assets/readme/icon-arch.svg" width="22" height="22" alt=""> Deliverable 2: requirements and evidence

<p align="center">
  <img src="docs/assets/readme/architecture.svg" width="100%" alt="Architecture: the Streamlit UI calls the FastAPI service on Render, which loads deploy/model. Prometheus and Grafana scrape /metrics. The Evidently drift check reads recent requests; an alert starts retrain.yml, which trains a challenger; champion and challenger are compared on the fixed hold-out; a promotion or a rollback goes through a PR checked by pr-gate.yml; merging runs deploy.yml, which calls the Render deploy hook.">
</p>

The classifier users query is trained **only on synthetic data** from the registered generator
(`synthguard-generator@champion`, TVAE) and scored on the fixed real hold-out. Render has no MLflow
server, so the `@champion` classifier is exported to `deploy/model/` and changed only through a PR.

### How each requirement is met

| Requirement | How it is met | Where to check |
|---|---|---|
| **Serving API and UI with explanations** | <ul><li>Containerized FastAPI service (`Dockerfile.serve`, 512 MB, no torch/SDV) on Render.</li><li>`/predict` validates the 14 inputs against the pandera-derived schema (422 on bad input).</li><li>It returns the label, probability, confidence and exact TreeSHAP contributions.</li><li>The Streamlit UI builds its form from the API's `/openapi.json` and draws the SHAP chart.</li></ul> | [`app.py`](src/synthguard/serving/app.py), [`explain.py`](src/synthguard/serving/explain.py), [`ui/app.py`](ui/app.py), live URLs above |
| **Eval-gated CI/CD** | <ul><li>Every PR runs lint + unit tests (`ci.yml`), and pandera data validation + the evaluation gate on the fixed hold-out (`pr-gate.yml`).</li><li>The benchmark is always `main`'s `metrics/classifier.json`, so a PR cannot lower its own bar.</li><li>A ROC-AUC drop of more than `gate.max_drop` (0.01), or a failed privacy gate, marks the PR **BLOCKED**.</li><li>On merge, `deploy.yml` re-runs tests, data validation and the gate before calling Render's deploy hook.</li></ul> | [`pr-gate.yml`](.github/workflows/pr-gate.yml), [`deploy.yml`](.github/workflows/deploy.yml), [`gate.py`](src/synthguard/serving/gate.py), [`eval_gate.py`](scripts/eval_gate.py) |
| **Live observability** | <ul><li>`/metrics` exports request count, latency histogram, 5xx errors, predictions by label, a predicted-probability histogram and drift gauges.</li><li>Prometheus scrapes the live service; Grafana shows latency percentiles, error rate and drift.</li><li>Evidently compares the latest 1,000 live requests with a real-train sample.</li><li>It alerts when 25% or more of the 14 input columns drift, or the predicted probabilities drift.</li></ul> | [`monitoring/`](monitoring/), [`docker-compose.monitoring.yml`](docker-compose.monitoring.yml), [`drift.py`](src/synthguard/monitoring/drift.py), [`drift-check.yml`](.github/workflows/drift-check.yml) |
| **Closed-loop retraining and rollback** | <ul><li>A drift alert sends `repository_dispatch drift-alert`, which starts `retrain.yml`. It appends a validated, labelled new batch (UCI `adult.test`, never seen in training), retrains the generators, re-runs evaluation and the privacy gate, registers a **challenger**, trains the challenger classifier, and compares it with the champion on the fixed hold-out.</li><li>Promote if challenger ROC-AUC ≥ champion − 0.01 and privacy passes. The old champion is kept as `previous`; otherwise the champion stays.</li><li>A promotion is pushed as a `promote/*` branch whose PR deploys through the gate.</li><li>`rollback.yml` / `make rollback` restores the previously served model the same way.</li></ul> | [`retrain.yml`](.github/workflows/retrain.yml), [`compare_promote.py`](scripts/compare_promote.py), [`promotion.py`](src/synthguard/tracking/promotion.py), [`rollback.py`](scripts/rollback.py), [`promotion.md`](reports/promotion.md) |

### Closed-loop evidence

<p align="center">
  <img src="docs/assets/readme/loop.svg" width="100%" alt="Closed loop on the live service: normal traffic, drift share 0.000, no alert; drifted traffic, drift share 0.286, alert; retrain, challenger 0.8783 vs champion 0.8844, promoted; gated deploy, v2 live; rollback, v1 live again.">
</p>

Real runs on GitHub Actions against the live service, 28 Nov 2026:

| Step | Run / PR | Result |
|---|---|---|
| Worse model blocked by the PR gate | [PR #35](https://github.com/turab1020/SynthGuard-Ops/pull/35) · [gate run](https://github.com/turab1020/SynthGuard-Ops/actions/runs/45941315580) | deliberately degraded model, gate **BLOCKED** (kept open as evidence) |
| Normal live traffic (1,000 requests) → drift check | [run 46129329057](https://github.com/turab1020/SynthGuard-Ops/actions/runs/46129329057) | 0 of 14 columns drifted, no alert |
| Drifted live traffic (1,000 requests) → drift check | [run 46129952748](https://github.com/turab1020/SynthGuard-Ops/actions/runs/46129952748) | 4 of 14 columns drifted (0.286 ≥ 0.25): **ALERT**, retraining dispatched |
| Retraining started by the alert (`repository_dispatch`) | [run 46130112751](https://github.com/turab1020/SynthGuard-Ops/actions/runs/46130112751) | challenger ROC-AUC 0.8783 vs champion 0.8844 (Δ −0.0061): **PROMOTED** |
| Retraining, quick smoke run (1 epoch) | [run 46128061262](https://github.com/turab1020/SynthGuard-Ops/actions/runs/46128061262) | challenger 0.6022 vs 0.8844: **champion kept** |
| Promotion PR (gate vs `main`'s benchmark) | [PR #48](https://github.com/turab1020/SynthGuard-Ops/pull/48) | gate PASSED |
| Gated deploy of the promotion | [run 46131143915](https://github.com/turab1020/SynthGuard-Ops/actions/runs/46131143915) | live `/health`: `model_version` **2** |
| Rollback → rollback PR → gated deploy | [run 46131556503](https://github.com/turab1020/SynthGuard-Ops/actions/runs/46131556503) · [PR #49](https://github.com/turab1020/SynthGuard-Ops/pull/49) · [deploy 46131970455](https://github.com/turab1020/SynthGuard-Ops/actions/runs/46131970455) | live `/health`: `model_version` **1** again |

Run the loop yourself (Actions tab or `gh`):

```bash
python scripts/simulate_traffic.py send --url https://synthguard-ops.onrender.com --mode drifted --n 1000
gh workflow run drift-check.yml -f dispatch=true     # alert -> starts "Retrain" automatically
gh workflow run retrain.yml -f mode=drifted          # or start a retrain by hand (-f smoke=true: quick run)
gh workflow run rollback.yml                         # restore the previously served model (opens a branch to PR)
```

The live request buffer is kept in memory, so a deploy or a sleep of the free instance empties it.
Send the traffic and run the drift check in one go.

---

## <img src="docs/assets/readme/icon-chart.svg" width="22" height="22" alt=""> Observability (local stack)

```bash
docker compose -f docker-compose.monitoring.yml up --build
```

| Service | URL | What it shows |
|---|---|---|
| API (same image as Render) | http://localhost:8000/docs | live predictions; requests logged to `monitoring/logs/requests.jsonl` for drift checks |
| Prometheus | http://localhost:9090 | scrapes the local API **and the live Render service** (`/metrics`) |
| Grafana | http://localhost:3000 | dashboard "SynthGuard serving": request rate, p50/p95/p99 latency, 5xx error rate, predictions by label, prediction drift, input drift share |

The API exports these metrics:
- `synthguard_requests_total`
- `synthguard_request_latency_seconds`
- `synthguard_errors_total`
- `synthguard_predictions_total`
- `synthguard_prediction_probability`
- `synthguard_drift_share`

```bash
# 400 normal vs 400 drifted requests built from unseen UCI adult.test rows
python scripts/simulate_traffic.py send --url http://localhost:8000 --mode normal --n 400
python scripts/simulate_traffic.py send --url http://localhost:8000 --mode drifted --n 400
```

The drifted batch shifts `age` +15, `hours_per_week` ×1.4 and `education_num` +2, all capped to the
valid pandera ranges, and moves 60% of rows to white-collar occupations.

---

## <img src="docs/assets/readme/icon-flow.svg" width="22" height="22" alt=""> Deliverable 1: pipeline and results

<p align="center">
  <img src="docs/assets/readme/pipeline.svg" width="100%" alt="DVC pipeline: download, validate, prepare, baselines, generate, evaluate, register, classifier. Baselines also feed evaluate.">
</p>

### How each requirement is met

| Requirement | How it is met | Where to check |
|---|---|---|
| Versioned data | <ul><li>DVC stages download, prepare and generate the data.</li><li>`dvc.lock` pins every hash, and the raw file has a pinned SHA-256.</li></ul> | [`dvc.yaml`](dvc.yaml), [`dvc.lock`](dvc.lock), [`.dvc/config`](.dvc/config), [`params.yaml`](params.yaml) |
| Schema and quality checks before training | <ul><li>pandera checks columns, dtypes, ranges, categories, nulls and row count.</li><li>The pipeline stops on bad input.</li></ul> | [`schema.py`](src/synthguard/data/schema.py), [`test_validation.py`](tests/test_validation.py) |
| Leakage-free split | <ul><li>Exact duplicates are removed **before** a stratified 70/30 split (seed 42).</li><li>Generators see train only, and a test asserts zero shared rows.</li></ul> | [`prepare.py`](src/synthguard/data/prepare.py), [`test_split.py`](tests/test_split.py) |
| Baseline before the primary model | The `baselines` stage (independent marginal, Gaussian Copula, real-data TRTR reference) must finish before `generate` (CTGAN, TVAE). | [`baselines.py`](src/synthguard/stages/baselines.py), [`dvc.yaml`](dvc.yaml) |
| Experiment tracking | One MLflow run per candidate, with hyperparameters, git commit, data hashes and all metrics. | [`mlflow_runs.csv`](submission/mlflow_runs.csv), [`mlflow_utils.py`](src/synthguard/tracking/mlflow_utils.py) |
| Registered top model | <ul><li>Privacy gate first, then the selection score and the tie rule.</li><li>The winner is registered as `synthguard-generator@champion`.</li></ul> | [`registered_models.json`](submission/registered_models.json), [`registered.json`](metrics/registered.json), [`register.py`](src/synthguard/stages/register.py) |
| One-command reproduction | `docker compose run --rm pipeline` rebuilds everything from a fresh clone. | [Reproduce in one command](#reproduce-in-one-command), [`docker-compose.yml`](docker-compose.yml), [`reproducibility.md`](reports/reproducibility.md) |

### Data

**Source.** UCI `adult.data`, downloaded with a pinned SHA-256: **32,561** rows, about 24% `>50K`.
Exploration is in [`01_eda.ipynb`](notebooks/01_eda.ipynb).

**Cleaning.** `?` becomes the category `"Unknown"`, all whitespace is stripped, and the 24 exact
duplicates are dropped **before** splitting, leaving **32,537** rows.

**Split (stratified, seed 42):**

| Set | Rows | Share `>50K` |
|---|---|---|
| Train (the only data generators see) | 22,775 | 24.09% |
| Hold-out (TSTR testing; membership-inference non-members) | 9,762 | 24.09% |

**Schema checks.**
- Value ranges, e.g. `age` 17–90 and `hours_per_week` 1–99.
- Known categories only.
- At least 30,000 rows, and at most 10% nulls.

### Results

**Registered generator:** **TVAE**, `synthguard-generator` version 1, alias `champion`.
**Real-data reference:** Random Forest trained and tested on real data (TRTR), ROC-AUC 0.9091.
**Serving classifier:** trained only on TVAE's synthetic data, hold-out ROC-AUC **0.8844**. This is
the production benchmark, in `metrics/classifier.json`.

| Generator | Selection score | Quality | Utility ratio | MIA AUC | DCR ratio | Exact match | Fit time (s) |
|---|---|---|---|---|---|---|---|
| **TVAE (registered)** | 0.9058 | 0.8434 | 0.9682 | 0.4914 | 0.6297 | 0.0000 | 61.17 |
| CTGAN | 0.8984 | 0.8380 | 0.9587 | 0.4967 | 12.9558 | 0.0000 | 210.52 |
| Gaussian Copula (baseline) | 0.8827 | 0.8420 | 0.9234 | 0.4992 | 13.0881 | 0.0000 | 4.14 |
| Independent marginal (baseline) | 0.6841 | 0.8787 | 0.4896 | 0.5024 | 13.1747 | 0.0000 | 0.01 |

- **Privacy gate.** All four candidates pass: MIA AUC ≤ 0.60 and exact-match rate ≤ 0.01.
- **Selection.** `selection_score = 0.5 × quality + 0.5 × utility_ratio`.
  - Scores within 0.02 of the best count as a tie, and the faster to train wins.
  - TVAE and CTGAN are tied; TVAE is both higher here and faster.
- **TVAE's DCR ratio is 0.6297 (below 1).** Its rows sit closer to training rows than real hold-out
  rows do, a mild memorisation signal.
  - Its exact-match rate is 0.0000 and its MIA AUC is 0.4914 (about chance), so neither test shows a leak.
  - DCR is reported but is not part of the gate.
  - These are empirical risk estimates, not formal privacy guarantees.
- **Which run.** These are the Deliverable 2 reference numbers. The Deliverable 1 evidence in
  `submission/` comes from the D1 reference run (TVAE 0.9080); both select TVAE.

Formal metric definitions are in [`docs/metrics.md`](docs/metrics.md); the full comparison is in [`reports/results.md`](reports/results.md).

---

<a id="reproduce-in-one-command"></a>

## <img src="docs/assets/readme/icon-box.svg" width="22" height="22" alt=""> Reproduce in one command

Requirements: Docker (Desktop on macOS or Windows, Engine on Linux) and internet access for the UCI
download. No Python setup, DVC remote or credentials needed.

```bash
git clone https://github.com/turab1020/SynthGuard-Ops.git
cd SynthGuard-Ops
docker compose run --rm pipeline
```

This builds the CPU-only image (first time only), mounts the clone at `/app` and runs
`make reproduce` (`dvc repro` + `dvc metrics show`) inside it. Every output lands in the clone:
`data/`, `models/`, `metrics/*.json`, `reports/`, `dvc.lock` and the MLflow store `mlflow.db`.

```bash
docker compose up mlflow        # MLflow UI on http://localhost:5001  (Ctrl+C to stop)
```

- **What re-runs.** DVC only re-runs a stage when its code, data or parameters changed.
  - The raw-data validation report is committed. When the download produces the same SHA-256,
    `validate` is reported as unchanged and its recorded result (`reports/validation/raw.json`) is reused.
  - To force every stage, run `docker compose run --rm pipeline dvc repro --force`.
- **Linux file ownership.** If your user id is not 1000, run
  `HOST_UID=$(id -u) HOST_GID=$(id -g) docker compose run --rm pipeline`, so files written into the clone are owned by you.
- **Without Docker:** `make setup && make reproduce`.

### What "reproduces" means here

**The one command reproduces the registered model choice (TVAE), with selection scores within ±0.02
across CPU types.** Repeated runs on one machine are identical. Different CPUs use different
low-level numeric routines, so CTGAN and TVAE train to slightly different networks.

The committed reference is a Docker fresh-clone run on GitHub Actions (x86_64 Linux): TVAE
**0.905794**, CTGAN **0.898364**. An independent fresh-clone run reproduced all four selection
scores of this reference to 6 decimals.

| Environment | CTGAN score (Δ vs reference) | TVAE score (Δ vs reference) | Selected by the tie rule |
|---|---|---|---|
| **Reference** (Docker fresh clone, x86_64 Linux; reproduced exactly by an independent run) | 0.898364 | 0.905794 | TVAE |
| Docker fresh clone, two other runners | 0.893697 (−0.0047) | 0.905247 (−0.0005) | TVAE |
| D1 reference run (AMD EPYC 7763) | 0.900101 (+0.0017) | 0.908011 (+0.0022) | TVAE |
| AMD EPYC 9V45 / 9V74 ¹ | 0.897160 (−0.0012) | 0.905247 (−0.0005) | TVAE |
| Intel Xeon Platinum 8573C ¹ | 0.900956 (+0.0026) | 0.905794 (−0.0000) | TVAE |
| macOS arm64 (native, no Docker) | 0.905879 (+0.0075) | 0.904732 (−0.0011) | TVAE |
| Intel Xeon 8573C, AVX2 forced (diagnostic) ¹ | 0.903353 (+0.0050) | 0.895534 (−0.0103) | TVAE |

¹ These rows retrain and score CTGAN and TVAE only, and apply the rule to those two scores. The other rows are full pipeline runs.

- **Largest difference from the reference:** **0.0103**, inside the ±0.02 tolerance.
- **Largest native Mac vs Linux gap:** **0.0087** (CTGAN, 0.905879 on macOS arm64 vs 0.897160 on AMD EPYC).
- **Why a tie rule.** CTGAN and TVAE are closer than this CPU-to-CPU variation, so
  `selection.tie_tolerance: 0.02` in `params.yaml` treats them as tied and picks the faster to train
  (TVAE, 4–5× faster on every CPU measured).
- **Known limit.** Gaussian Copula (0.8827) is 0.0231 below the reference top score.
  - If a machine's top score fell below about 0.9027, the copula would join the tie and win as the fastest.
  - The closest case measured was 0.9034, 0.0207 above the copula.

---

## <img src="docs/assets/readme/icon-term.svg" width="22" height="22" alt=""> Run and verify locally

```bash
make setup        # venv + editable install with dev dependencies + pre-commit hooks
make lint         # ruff check + ruff format --check
make test         # pytest across all test modules
make reproduce    # dvc repro && dvc metrics show
make smoke        # SYNTHGUARD_SMOKE=1: 1,000 rows, 1 epoch, fast end-to-end run
make ui           # MLflow UI on http://localhost:5001 (macOS AirPlay uses port 5000)
make serve        # local API with /generate enabled
make rollback     # restore the previously served model (git); make rollback-registry for MLflow
dvc dag           # view the pipeline graph
```

---

## <img src="docs/assets/readme/icon-folder.svg" width="22" height="22" alt=""> Repository structure

```
SynthGuard-Ops/
├── .github/workflows/                # CI, PR eval gate, gated CD, drift check, retrain, rollback
├── Dockerfile                        # Multi-stage CPU pipeline container
├── Dockerfile.serve                  # 512 MB FastAPI serving image (no torch/SDV)
├── Dockerfile.ui                     # 512 MB Streamlit UI image
├── docker-compose.yml                # One-command pipeline reproduction
├── docker-compose.monitoring.yml     # Local API + Prometheus + Grafana stack
├── deploy/model/                     # Exported @champion classifier + metadata, served on Render
├── data/                             # DVC-managed data: raw/, processed/, synthetic/
├── docs/
│   ├── metrics.md                    # Formal metric specifications
│   └── assets/                       # README diagrams and UI screenshots
├── metrics/                          # Stage outputs: split, timings, evaluation, registry, classifier benchmark
├── models/                           # Serialized generators (DVC-managed)
├── monitoring/                       # Prometheus config, Grafana dashboards, request logs
├── notebooks/01_eda.ipynb            # Exploratory data analysis
├── reports/                          # Validation, evaluation, results, reproducibility, promotion, rollback
├── scripts/
│   ├── append_batch.py               # Validated, leakage-free batch append for retraining
│   ├── check_drift.py                # Evidently drift check against the live API
│   ├── compare_promote.py            # Champion vs challenger: promote or keep
│   ├── eval_gate.py                  # Evaluation gate CLI
│   ├── export_models.py              # Export the @champion classifier to deploy/model/
│   ├── rollback.py                   # Restore the previously served model (git or registry)
│   ├── simulate_traffic.py           # Normal or drifted traffic, or labelled batches
│   └── smoke_test_api.py             # /health, /predict and /metrics smoke test
├── src/synthguard/
│   ├── config.py                     # Parameter loader, seeds, register alias
│   ├── data/                         # download, schema (pandera), validate, prepare
│   ├── generators/                   # base interface, marginal sampler, runner, SDV wrappers
│   ├── evaluation/                   # fidelity, utility (TSTR/TRTR), privacy, selection score
│   ├── monitoring/                   # Evidently drift, traffic simulation
│   ├── serving/                      # FastAPI app, classifier, TreeSHAP, evaluation gate
│   ├── stages/                       # Thin DVC entry points: download ... train_classifier
│   └── tracking/                     # MLflow utilities, registry, export, promotion
├── tests/                            # pytest suite (one module per component)
├── ui/
│   ├── app.py                        # Streamlit UI: status bar, form, prediction, SHAP chart, Generate tab
│   ├── client.py                     # Schema-driven API client with wake retries
│   ├── style.css                     # UI styling (dark card layout)
│   ├── .streamlit/config.toml        # UI theme
│   └── requirements.txt              # UI-only dependencies
├── dvc.yaml / dvc.lock               # Pipeline stages and pinned hashes
├── params.yaml                       # All hyperparameters, thresholds and weights
├── Makefile                          # setup, lint, test, reproduce, smoke, serve, rollback
├── pyproject.toml                    # Package metadata and tool settings
└── requirements.lock                 # Pinned dependencies
```

---

<a id="team-contributions"></a>

## <img src="docs/assets/readme/icon-team.svg" width="22" height="22" alt=""> Team contributions

| Team member | Role | Deliverable 1 | Deliverable 2 |
|---|---|---|---|
| **Turab Haider** | MLOps & Platform | Project scaffolding, DVC pipeline, MLflow tracking + Model Registry, Docker one-command reproduction, CI, submission | FastAPI service + `Dockerfile.serve`, Render hosting (API + UI), gated deploy (`deploy.yml`), PR eval gate (`pr-gate.yml`), Prometheus + Grafana stack, model export + rollback (`rollback.py`, `rollback.yml`), README |
| **Muhammad Faizan** | Evaluation & Selection | Metrics specification, fidelity (SDMetrics), utility (TSTR/TRTR), privacy (MIA, DCR, exact match), selection score + privacy gate, results report | TreeSHAP explanations (`explain.py`), evaluation gate (`gate.py`, `eval_gate.py`), Evidently drift detection (`drift.py`, `check_drift.py`, `drift-check.yml`), champion-vs-challenger promotion (`promotion.py`, `compare_promote.py`) |
| **Muhammad Nufil Anwer** | Data & Generation | Data download + integrity checks, pandera validation, leakage-free split, generators (Marginal, Gaussian Copula, CTGAN, TVAE), fresh-clone reproduction audit | Income classifier on synthetic data (`train_classifier`), Streamlit UI (`ui/`), traffic simulator (`simulate.py`, `simulate_traffic.py`), drift-triggered retraining workflow (`retrain.yml`, `append_batch.py`) |

---

## <img src="docs/assets/readme/icon-flag.svg" width="22" height="22" alt=""> Roadmap and status

### Deliverable 2: serving, monitoring and the closed loop

| Task | Owner | Description | Status |
|---|---|---|---|
| D2-02 | Nufil | XGBoost income classifier on the champion's synthetic data (`train_classifier`), `synthguard-classifier@champion`, benchmark in `metrics/classifier.json` | **Done** (PR #28) |
| Explain and gate | Faizan | TreeSHAP explanations (`serving/explain.py`) and the evaluation gate (`serving/gate.py`) | **Done** (PR #29) |
| Serving API and CD | Turab | FastAPI service (`serving/app.py`), `Dockerfile.serve`, PR eval gate (`pr-gate.yml`), gated Render CD (`deploy.yml`) | **Done** (PR #30, #31, #33) |
| Observability and drift | Turab, Faizan | Prometheus + Grafana stack, Evidently drift check (`monitoring/drift.py`), `drift-check.yml` | **Done** (PR #34, #37–#39) |
| D2-10 | Nufil | Normal and drifted traffic, labelled retraining batches from unseen UCI `adult.test` | **Done** (PR #40) |
| D2-07 | Nufil | Streamlit UI built from `/openapi.json`, live on Render | **Done** (PR #41, #42) |
| Rollback and promotion | Turab, Faizan | `scripts/rollback.py` + `rollback.yml`; champion-vs-challenger promotion (`tracking/promotion.py`, `compare_promote.py`) | **Done** (PR #43, #44) |
| D2-12 | Nufil | Drift-triggered retraining (`retrain.yml`), challenger alias, validated batch append | **Done** (PR #45) |
| Closed loop on the live URL | Team | Drift alert → retraining → promotion → gated deploy → rollback ([evidence](#closed-loop-evidence)) | **Done** (PR #46–#49) |
| Tests, README, team section | Turab | Deploy-script tests, requirement-to-evidence README | **Done** (PR #50) |
| Demo and submission | Team | 5-minute demo video and Deliverable 2 submission | In progress |

### Deliverable 1: pipeline (completed)

| Task | Owner | Description | Status |
|---|---|---|---|
| T01–T03, T12 | Turab | Python 3.11 project, pinned lock file, ruff + pre-commit, DVC (autostage off), MLflow tracking, CPU Dockerfile | **Done** |
| T04–T06 | Nufil | Download with SHA-256, EDA notebook, pandera raw/processed schemas, leakage-free stratified split | **Done** (PR #3) |
| T07, T10, T11, T13 | Faizan | Metric specification; fidelity, utility (RF + XGBoost, TSTR vs TRTR) and privacy (DCR, exact match, MIA) modules | **Done** |
| T08, T09 | Nufil | Generator interface with telemetry; marginal and Gaussian Copula baselines; CTGAN and TVAE | **Done** (PR #13) |
| T14 | Faizan | `evaluate` stage: composite selection score and privacy gate | **Done** (PR #15, #21) |
| T15, T20 | Nufil | Parameter wiring checks (every `dvc.yaml` param exists and reaches the model) and generator runner tests | **Done** (PR #19) |
| T16 | Turab | MLflow Model Registry stage: champion generator under alias `champion` | **Done** (PR #11, #14) |
| T17 | All | End-to-end run from raw download to registered champion | **Done** (PR #22) |
| T18 | Turab | `docker-compose.yml` one-command reproduction | **Done** (PR #10) |
| T19 | Turab | GitHub Actions CI: lint, tests, determinism and reproducibility checks | **Done** (PR #9, #17) |
| T21 | Faizan | Known-answer tests for the score and gate logic | **Done** (PR #16) |
| T22 | Nufil | Fresh-clone reproduction audit within ±0.02 | **Done** (PR #26) |
| T23 | Faizan | Model comparison and selection evidence (`reports/results.md`) | **Done** (PR #25) |
| T24 | Turab | MLflow run exports (`submission/mlflow_runs.csv`) and screenshots | **Done** (PR #12, #27) |
| T25–T26 | All, Turab | Final review, packaging and submission | **Done** |
