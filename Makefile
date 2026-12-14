# Project entry points.
#
# Every target clears PYTHONPATH. A shell profile that sources another Python
# environment (ROS, for example) can put its site-packages on sys.path ahead of
# this project's virtualenv, shadowing the pinned dependencies and breaking
# pytest plugin loading. Runs must not depend on which shell started them.
export PYTHONPATH :=

VENV := .venv
PY   := $(VENV)/bin/python

.PHONY: install lint format typecheck test test-llm check clean

install:  ## create the venv, install the project, dev tools and the UI
	uv sync --extra ui

lint:
	$(VENV)/bin/ruff check .
	$(VENV)/bin/ruff format --check .

format:
	$(VENV)/bin/ruff check --fix .
	$(VENV)/bin/ruff format .

typecheck:
	$(VENV)/bin/mypy

test:  ## default suite — must pass with Ollama stopped
	$(VENV)/bin/pytest

test-llm:  ## opt-in tests that need a live Ollama server
	$(VENV)/bin/pytest -m llm --override-ini="addopts="

check: lint typecheck test

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
