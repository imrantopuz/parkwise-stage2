PROVIDERS ?= ollama openai
JUDGE ?= openai:gpt-4.1-mini

.PHONY: setup seed weaviate mailpit ingest api ui test lint eval eval-e2e images container-check deploy destroy smoke

PY ?= python3.11
VENV = .venv
BIN = $(VENV)/bin
TAG ?= dev

setup:            ## create the virtualenv and install everything
	$(PY) -m venv $(VENV)
	$(BIN)/pip install -U pip
	$(BIN)/pip install -e ".[dev]"
	$(BIN)/python -m spacy download en_core_web_sm

seed:             ## generate the synthetic SQLite database
	$(BIN)/python -m parkwise.db.seed --now 2026-11-16T12:00

weaviate:         ## run Weaviate alone (for local development without Terraform)
	docker run -d --name parkwise-weaviate-dev -p 8080:8080 -p 50051:50051 \
	  -e AUTHENTICATION_ANONYMOUS_ACCESS_ENABLED=true -e DEFAULT_VECTORIZER_MODULE=none \
	  -e PERSISTENCE_DATA_PATH=/var/lib/weaviate -e CLUSTER_HOSTNAME=node1 \
	  cr.weaviate.io/semitechnologies/weaviate:1.32.0

mailpit:          ## run Mailpit alone (admin mailbox for local development: SMTP 1025, web UI 8025)
	docker run -d --name parkwise-mailpit-dev -p 127.0.0.1:1025:1025 -p 127.0.0.1:8025:8025 axllent/mailpit:v1.31.6

ingest:           ## (re)build the vector index from data/static
	$(BIN)/python -m parkwise.knowledge.ingest

api:              ## run the API with auto-reload
	$(BIN)/uvicorn parkwise.api.main:app --reload --port 8000

ui:               ## run the Streamlit UI
	$(BIN)/streamlit run ui/app.py --client.toolbarMode=minimal

test:
	$(BIN)/pytest

lint:
	$(BIN)/ruff check src tests ui

eval:             ## offline evaluation with the real embedding model
	$(BIN)/python -m parkwise.evaluation.run --backend weaviate --embeddings ollama --out reports/eval

eval-e2e:         ## + end-to-end answers and latency with real LLMs (make eval-e2e PROVIDERS="ollama gemini openai")
	$(BIN)/python -m parkwise.evaluation.run --backend weaviate --embeddings ollama --providers $(PROVIDERS) $(if $(JUDGE),--judge $(JUDGE)) --out reports/eval-e2e

images:
	docker build -f docker/api.Dockerfile -t parkwise-api:$(TAG) .
	docker build -f docker/ui.Dockerfile -t parkwise-ui:$(TAG) .

container-check: images   ## start the new API image with a throwaway Weaviate and smoke-test it
	scripts/container_check.sh $(TAG)

deploy: images    ## build and deploy with Terraform
	terraform -chdir=infra/terraform init -backend-config="path=$(HOME)/.parkwise/terraform.tfstate"
	terraform -chdir=infra/terraform apply -var image_tag=$(TAG)

destroy:
	terraform -chdir=infra/terraform destroy -var image_tag=$(TAG)

smoke:
	scripts/smoke_test.sh http://localhost:8000
