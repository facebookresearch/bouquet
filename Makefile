.PHONY: help install install-all lint lint-check format test test-slow clean

help:
	@echo "Install:"
	@echo "  make install      - Install core + dev deps (lightweight, no GPU)"
	@echo "  make install-all  - Install all extras + dev deps (requires GPU for vllm)"
	@echo ""
	@echo "Quality:"
	@echo "  make lint         - Format and lint (ruff)"
	@echo "  make lint-check   - Check lint without modifying files (CI)"
	@echo "  make format       - Format only (ruff)"
	@echo ""
	@echo "Tests:"
	@echo "  make test         - Run unit tests"
	@echo "  make test-slow    - Run slow tests (downloads models)"
	@echo ""
	@echo "Misc:"
	@echo "  make clean        - Remove caches and build artifacts"

install:
	uv sync --extra dev

install-all:
	uv sync --extra vllm --extra dev

format:
	uv run --no-sync ruff format src/ tests/
	uv run --no-sync ruff check --fix src/ tests/

lint: format
	uv run --no-sync ruff check src/ tests/

lint-check:
	uv run --no-sync ruff format --check src/ tests/
	uv run --no-sync ruff check src/ tests/

test:
	uv run --no-sync pytest tests/ -v -m "not gpu and not slow"

test-slow:
	uv run --no-sync pytest tests/ -v -m slow

clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name .pytest_cache -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name "*.egg-info" -exec rm -rf {} + 2>/dev/null || true
	rm -rf build/ dist/ htmlcov/ .coverage
