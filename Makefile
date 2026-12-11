.PHONY: run flowshop batch

run:
	uv run python -m src.optimization.main

flowshop:
	uv run python -m src.optimization.main flowshop

batch:
	uv run python -m src.optimization.main batch
