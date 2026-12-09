VENV ?= .venv
PY ?= $(VENV)/bin/python
BIN ?= $(VENV)/bin

# macOS: torch bundles its own OpenMP (libomp). Make XGBoost load that same copy so only one
# OpenMP runtime is in the process; two copies crash when torch and XGBoost run together.
ifeq ($(shell uname),Darwin)
OMP_ENV := DYLD_LIBRARY_PATH=$(CURDIR)/$(VENV)/lib/python3.11/site-packages/torch/lib
endif

.PHONY: setup lint format test reproduce smoke ui lock export serve serve-docker rollback \
	rollback-registry lab-setup test-lab demo demo-reset demo-down

setup:
	python3.11 -m venv $(VENV)
	$(PY) -m pip install -U pip
	$(PY) -m pip install -e ".[dev]"
	$(BIN)/pre-commit install

lint:
	$(BIN)/ruff check .
	$(BIN)/ruff format --check .

format:
	$(BIN)/ruff check --fix .
	$(BIN)/ruff format .

test:
	$(OMP_ENV) $(BIN)/pytest

# DVC runs each stage as `python -m ...`: put the project's interpreter first on PATH.
reproduce:
	PATH="$(abspath $(BIN)):$$PATH" $(OMP_ENV) $(BIN)/dvc repro
	$(BIN)/dvc metrics show

smoke:
	PATH="$(abspath $(BIN)):$$PATH" $(OMP_ENV) SYNTHGUARD_SMOKE=1 $(BIN)/dvc repro

ui:
	$(BIN)/mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001

lock:
	$(PY) -m pip freeze --exclude-editable > requirements.lock

# MLflow evidence for submission: submission/mlflow_runs.csv + registered_models.json
export:
	$(PY) -m synthguard.tracking.export

# Local API with /generate on (needs torch + SDV, i.e. the dev venv): http://localhost:8000/docs
serve:
	SYNTHGUARD_ENABLE_GENERATE=1 $(OMP_ENV) $(BIN)/uvicorn synthguard.serving.app:app --port 8000

# The Render image, locally, with Render's memory limit
serve-docker:
	docker build -f Dockerfile.serve -t synthguard-serve .
	docker run --rm --memory=512m -e PORT=8000 -p 8000:8000 synthguard-serve

# Roll back the served model to the one before the last promotion (TO=<git ref> to pick one).
# Restores deploy/model + metrics/classifier.json; commit on a rollback/* branch and merge the PR:
# deploy.yml re-runs the gate and redeploys. In GitHub: Actions -> Rollback -> Run workflow.
rollback:
	$(PY) scripts/rollback.py $(if $(TO),--to $(TO))

# Same in the local MLflow registry: champion -> previous; then re-export deploy/model.
rollback-registry:
	$(OMP_ENV) $(PY) scripts/rollback.py --registry
	$(OMP_ENV) $(PY) scripts/export_models.py

# ---------------------------------------------------------------- local lab / live demo
# Lab tests need the UI libraries too (streamlit/altair); CI skips those tests.
lab-setup:
	$(PY) -m pip install -q -r ui/requirements.txt
	$(PY) -m pip install -q reportlab==5.1.3

# Dataset Lab + UI tests, including the ones CI skips (-rs lists anything still skipped).
test-lab: lab-setup
	$(OMP_ENV) $(BIN)/pytest -rs tests/test_lab.py tests/test_lab_routes.py tests/test_lab_generate.py \
		tests/test_lab_report.py tests/test_ui_predict.py tests/test_predict_tools.py \
		tests/test_ui_components.py tests/test_ui_client.py tests/test_studio.py

DEMO_COMPOSE = docker compose -f docker-compose.demo.yml
# The lab API records this commit in provenance.json.
export GIT_COMMIT ?= $(shell git rev-parse HEAD 2>/dev/null)

# Lab API (:8000) + UI (:8501); waits until both health checks pass.
# The model-freshness chip uses the commit date of the exported model.
export SYNTHGUARD_MODEL_DATE ?= $(shell git log -1 --format=%cI -- deploy/model 2>/dev/null)
demo:
	$(DEMO_COMPOSE) up -d --build --wait
	@echo "UI  http://localhost:8501   API  http://localhost:8000/docs"

# Clear all demo state, re-seed the demo CSVs (demo_state/datasets) and start fresh.
demo-reset:
	$(DEMO_COMPOSE) down -v --remove-orphans
	rm -rf demo_state
	$(PY) scripts/make_demo_data.py --out demo_state/datasets
	$(DEMO_COMPOSE) up -d --build --wait
	@echo "UI  http://localhost:8501   API  http://localhost:8000/docs"

demo-down:
	$(DEMO_COMPOSE) down --remove-orphans
