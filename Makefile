.PHONY: check lint types test prepare evaluate
export MLFLOW_DISABLE_TELEMETRY = true
export PYTHONHASHSEED = 0
check: lint types test
lint:
	uv run ruff format --check .
	uv run ruff check .
types:
	uv run mypy
test:
	uv run pytest
prepare:
	uv run python scripts/prepare_data.py
evaluate:
	uv run python scripts/evaluate.py --dataset DEV120
	uv run python scripts/evaluate.py --dataset TEST40
