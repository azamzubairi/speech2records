"""Smoke tests for the project skeleton and the local model backend.

The unmarked tests must pass with Ollama stopped. The ``llm`` test is the
mechanism check for that opt-in marker.
"""

from __future__ import annotations

import importlib
from pathlib import Path

import pytest

from s2r.config import load_settings
from s2r.schema import load_domain

CORE_SUBPACKAGES = [
    "asr",
    "routing",
    "extraction",
    "clarification",
    "state",
    "persistence",
    "schema",
]


@pytest.mark.parametrize("subpackage", CORE_SUBPACKAGES)
def test_core_subpackages_import(subpackage: str) -> None:
    importlib.import_module(f"s2r.{subpackage}")


def test_core_contains_no_schema_vocabulary() -> None:
    """The one-way dependency is the whole portability claim.

    The core must not know a single record-type id or field name from the
    schema. This is checked on content rather than on imports because the
    schema is data, not a module: nothing could be imported from it anyway.
    """
    domain = load_domain(load_settings().paths.schema_file)
    words = {rt.id for rt in domain.record_types} | {
        f.name for rt in domain.record_types for f in rt.all_fields
    }
    # Generic column names are legitimately used by the core.
    words -= {"datum", "bemerkung"}

    core = Path(__file__).resolve().parents[1] / "src" / "s2r"
    offenders = [
        f"{path.relative_to(core).as_posix()}: {word}"
        for path in sorted(core.rglob("*.py"))
        for word in sorted(words)
        if f'"{word}"' in path.read_text(encoding="utf-8")
    ]
    assert not offenders, f"schema vocabulary leaked into the core: {offenders}"


def test_third_party_stack_importable() -> None:
    importlib.import_module("faster_whisper")
    importlib.import_module("pydantic_ai")


@pytest.mark.llm
def test_ollama_serves_the_configured_model() -> None:
    import httpx

    settings = load_settings()
    response = httpx.get(
        f"{settings.llm.base_url}/api/tags", timeout=settings.llm.health_timeout_s
    )
    response.raise_for_status()
    tags = {model["name"] for model in response.json()["models"]}
    assert settings.llm.model in tags, (
        f"{settings.llm.model} not pulled; have: {sorted(tags)}"
    )
