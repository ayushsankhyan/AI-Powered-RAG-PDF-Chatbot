.PHONY: install dev lint format typecheck test eval eval-live api ui adk-web samples docker

install:
	pip install -e ".[api,ui,gcp]"

dev:
	pip install -e ".[api,ui,dev,local,adk]"

lint:
	ruff check src tests app.py scripts adk_apps
	ruff format --check src tests app.py scripts adk_apps

format:
	ruff format src tests app.py scripts adk_apps
	ruff check --fix src tests app.py scripts adk_apps

typecheck:
	mypy

test:
	DOCMIND_LLM_PROVIDER=fake DOCMIND_EMBEDDING_PROVIDER=hash pytest

# Offline retrieval eval with the CI gate (no keys needed).
eval:
	DOCMIND_LLM_PROVIDER=fake DOCMIND_EMBEDDING_PROVIDER=hash docmind eval --thresholds evals/thresholds.json

# Full eval with your configured providers (.env): retrieval, answers, judge and agent.
eval-live:
	docmind eval --answers --judge --agent

api:
	uvicorn docmind.api.main:app --reload --port 8080

ui:
	streamlit run app.py

adk-web:
	adk web adk_apps

samples:
	python scripts/make_sample_docs.py

docker:
	docker build -t docmind:local .
	docker run --rm -p 8080:8080 --env-file .env docmind:local
