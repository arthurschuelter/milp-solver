.PHONY: run flowshop variable-flowshop variable-flowshop-m3 batch lint

run:
	uv run python -m src.optimization.main

flowshop:
	uv run python -m src.optimization.main flowshop

variable-flowshop:
	uv run python -m src.optimization.main variable-flowshop

variable-flowshop-m3:
	uv run python -m src.optimization.main variable-flowshop-m3

batch:
	uv run python -m src.optimization.main batch

lint:
	uv run ruff check src/
