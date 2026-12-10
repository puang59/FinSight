PY ?= python
STRATEGY ?= recursive_512
export PYTHONPATH := src

.PHONY: setup download parse chunk index ingest chunk-all index-all eval-retrieval eval-e2e ablation ablation-resume ragas docs serve ui ui-inprocess qdrant lint format test fixtures

setup:
	pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements-dev.txt && pre-commit install

download:
	$(PY) -m finsight.ingest.download

parse:
	$(PY) -m finsight.ingest.pipeline --stage parse

chunk:
	$(PY) -m finsight.ingest.pipeline --stage chunk --strategy $(STRATEGY)

index:
	$(PY) -m finsight.index.build --strategy $(STRATEGY)

ingest: parse chunk index

chunk-all:
	$(PY) -m finsight.ingest.pipeline --stage chunk --strategy all

index-all:
	$(PY) -m finsight.index.build --strategy all

eval-retrieval:
	$(PY) -m finsight.eval.run_eval --mode retrieval

eval-e2e:
	$(PY) -m finsight.eval.run_eval --mode e2e

ablation:
	$(PY) -m finsight.eval.ablation

ablation-resume:
	$(PY) -m finsight.eval.ablation --split dev --configs A,B,C,D --wait-quota-hours 6

ragas:
	$(PY) -m finsight.eval.ablation --split dev --configs A,B,C,D --ragas A,D --report-only

docs:
	$(PY) scripts/update_readme_metrics.py && $(PY) scripts/build_notebooks.py

serve:
	uvicorn finsight.api.main:app --reload --port 8080

ui:
	API_URL=$${API_URL:-http://localhost:8080} streamlit run app/streamlit_app.py

ui-inprocess:
	FINSIGHT_PROFILE=lite streamlit run app/streamlit_app.py

qdrant:
	docker run -p 6333:6333 -v $(PWD)/data/qdrant:/qdrant/storage qdrant/qdrant:v1.20.3

lint:
	ruff check . && black --check .

format:
	ruff check --fix . && black .

test:
	pytest -q --cov=src/finsight --cov-report=term-missing
