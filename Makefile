# Common tasks. Run `make help` to list them.
PYTHON ?= python

.PHONY: help install test sample-data part1 part2-sample part2-movielens serve

help:
	@grep -E '^[a-z0-9-]+:.*## ' Makefile | sed 's/:.*## /\t/'

install: ## Install pinned dependencies and the package
	$(PYTHON) -m pip install -r requirements-dev.txt && $(PYTHON) -m pip install --no-deps -e .

test: ## Run unit, integration and smoke tests (no downloads needed)
	$(PYTHON) -m pytest

sample-data: ## Rebuild the bundled sample data (seed taxonomy needs network)
	$(PYTHON) scripts/build_seed_taxonomy.py
	$(PYTHON) scripts/generate_sample_products.py
	$(PYTHON) scripts/generate_sample_interactions.py

part1: ## Classify the sample with the configured LLM, evaluate, and propose taxonomy changes
	catalog-ml taxonomy-init && catalog-ml classify && catalog-ml evaluate && catalog-ml improve

part2-sample: ## Train and evaluate the recommender on the synthetic sample
	catalog-ml recommender-train && catalog-ml recommender-evaluate

part2-movielens: ## Download MovieLens, then train and evaluate on it
	$(PYTHON) scripts/download_movielens.py
	set -a; . configs/movielens.env; set +a; catalog-ml recommender-train && catalog-ml recommender-evaluate

serve: ## Start the API on port 8000
	uvicorn catalog_ml.api.app:create_app --factory --host 0.0.0.0 --port 8000
