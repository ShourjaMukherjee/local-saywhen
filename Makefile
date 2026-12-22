.PHONY: test lint data repro-baseline ablate-silence ablate-all figures demo

test:
	uv run pytest -q -m "not slow"

lint:
	uv run ruff check src tests scripts

data:
	uv run python scripts/download_data.py

repro-baseline:
	uv run python scripts/repro_baseline.py

ablate-silence:
	@echo "Phase 2: not built yet"

ablate-all:
	@echo "Phase 3: not built yet"

figures:
	@echo "Phase 3: not built yet"

demo:
	@echo "Phase 4: not built yet"
