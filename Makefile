# Project entry points.
#
# Every target scrubs PYTHONPATH. The dev machine sources ROS 2 Humble from the
# shell profile, which prepends /opt/ros/humble/lib/python3.10/site-packages to
# sys.path *ahead of* this project's 3.12 virtualenv. That shadows pinned
# dependencies with ROS-shipped ones and breaks pytest plugin autoloading.
# Reproducible runs must not depend on which shell started them.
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
