.PHONY: run flowshop variable-flowshop batch lint

run:
	uv run python -m src.optimization.main

flowshop:
	uv run python -m src.optimization.main flowshop

variable-flowshop:
	uv run python -m src.optimization.main variable-flowshop

batch:
	uv run python -m src.optimization.main batch

lint:
	uv run ruff check src/
