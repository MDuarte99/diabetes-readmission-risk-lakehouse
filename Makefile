.PHONY: help test lint format install clean

help:
	@echo "readmission-risk-lakehouse Makefile"
	@echo "  make install      Install dev dependencies"
	@echo "  make test         Run pytest on tests/"
	@echo "  make lint         Lint with ruff"
	@echo "  make format       Format with black and ruff"
	@echo "  make clean        Remove __pycache__, .pyc, .pytest_cache"

install:
	pip install -e ".[dev]"

test:
	pytest tests/

lint:
	ruff check src/ tests/ notebooks/
	black --check src/ tests/ notebooks/

format:
	ruff check --fix src/ tests/ notebooks/
	black src/ tests/ notebooks/

clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name '*.pyc' -delete
	find . -type d -name .pytest_cache -exec rm -rf {} + 2>/dev/null || true
