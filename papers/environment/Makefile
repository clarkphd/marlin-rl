.PHONY: install test test-fast test-slow lint format typecheck docs docs-build \
	paper-steps paper-status paper-figures clean docker docker-gpu docker-run docker-run-gpu

install:
	pip install -e ".[rl,docs,dev]"

test:
	pytest tests/ -x -q --tb=short

test-fast:
	pytest tests/ -x -q --tb=short -m "not slow and not cmems and not gpu"

test-slow:
	pytest tests/ -x -q --tb=short -m slow

lint:
	ruff check src/ tests/ examples/ experiments/
	ruff format --check src/ tests/ examples/ experiments/

format:
	ruff format src/ tests/ examples/ experiments/
	ruff check --fix src/ tests/ examples/ experiments/

typecheck:
	mypy src

docs:
	mkdocs serve

docs-build:
	mkdocs build

# The paper's experiments (experiments/paper_a/README.md). `paper-steps` lists
# every step; `paper-figures` runs the ones that need no trained policy and
# take minutes, stopping at the first failure.
paper-steps:
	python -m experiments.paper_a list

paper-status:
	python -m experiments.paper_a status

paper-figures:
	python -m experiments.paper_a run-all --light

clean:
	rm -rf build/ dist/ *.egg-info .pytest_cache .mypy_cache .ruff_cache
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true

# --- Docker ---
docker:
	docker build -t marlin3:latest .

docker-gpu:
	docker build -t marlin3:gpu --build-arg BASE_IMAGE=nvidia/cuda:12.4.1-runtime-ubuntu22.04 .

docker-run:
	docker compose up train

docker-run-gpu:
	docker compose up train-gpu
