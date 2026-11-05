"""Prompts and messages are data; the core must work in any language.

The language test is the one that matters: it takes the German schema, flips
`language` to `en`, and asserts that nothing German reaches a turn or the
extraction schema. Before prompts and messages were externalised this would
have failed in four modules.
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any

import pytest
import yaml

from s2r.config import Settings
from s2r.extraction import ExtractionResult
from s2r.prompts import PromptError, Prompts, load_prompts
from s2r.routing import RoutingResult
from s2r.schema import Domain, RecordTypeDecl, extraction_model, load_domain
from s2r.state import Session

PROMPTS_DIR = Path("prompts")
UMLAUTS = set("äöüßÄÖÜ")


@pytest.fixture(scope="module")
def domain() -> Domain:
    return load_domain("tests/fixtures/schema.yaml")


def _keys(language: str) -> set[str]:
    raw = yaml.safe_load((PROMPTS_DIR / "messages" / f"{language}.yaml").read_text())
    flat: set[str] = set()

    def walk(mapping: dict[str, Any], prefix: str = "") -> None:
        for key, value in mapping.items():
            if isinstance(value, dict):
                walk(value, f"{prefix}{key}.")
            else:
                flat.add(f"{prefix}{key}")

    walk(raw)
    return flat


def test_every_language_has_the_same_message_keys() -> None:
    """A missing translation must fail here, not in front of a user."""
    languages = sorted(p.stem for p in (PROMPTS_DIR / "messages").glob("*.yaml"))
    assert len(languages) >= 2
    reference = _keys(languages[0])
    for language in languages[1:]:
        assert _keys(language) == reference, f"{language} differs from {languages[0]}"


def test_prompts_load_and_declare_their_placeholders(domain: Domain) -> None:
    prompts = load_prompts(Settings(), domain)
    assert set(prompts.template_names) >= {
        "routing",
        "extraction",
        "extraction_repeat",
        "clarification",
    }
    with pytest.raises(PromptError, match="placeholder"):
        prompts.render("routing", catalogue="x")  # abstain missing


def test_mismatched_placeholder_header_fails_at_load(tmp_path: Path) -> None:
    (tmp_path / "messages").mkdir()
    (tmp_path / "messages" / "de.yaml").write_text("session:\n  x: y\n")
    (tmp_path / "broken.md").write_text("<!-- placeholders: a -->\nUses {a} and {b}.\n")
    with pytest.raises(PromptError, match="declares placeholders"):
        Prompts(tmp_path, "de", {})


def test_schema_can_override_a_message(domain: Domain) -> None:
    custom = domain.model_copy(
        update={"messages": {"session.no_speech": "Nichts gehört."}}
    )
    prompts = load_prompts(Settings(), custom)
    assert prompts.message("session.no_speech") == "Nichts gehört."


def test_overriding_an_unknown_message_key_is_rejected(domain: Domain) -> None:
    custom = domain.model_copy(update={"messages": {"session.typo": "x"}})
    with pytest.raises(PromptError, match="unknown keys"):
        load_prompts(Settings(), custom)


def test_missing_language_is_a_clear_error(domain: Domain) -> None:
    with pytest.raises(PromptError, match="no messages for language"):
        load_prompts(Settings(), domain.model_copy(update={"language": "xx"}))


class _Abstain:
    async def route(self, utterance: str) -> RoutingResult:
        return RoutingResult(None, 0.0, "stub", "abstained")


class _Nothing:
    async def extract(
        self,
        utterance: str,
        record_type: RecordTypeDecl,
        *,
        today: dt.date | None = None,
    ) -> ExtractionResult:
        return ExtractionResult(record_type, {}, [])


@pytest.mark.anyio
async def test_switching_the_schema_language_switches_everything(
    domain: Domain,
) -> None:
    """The German schema, declared as English: no German may leak through."""
    english = domain.model_copy(update={"language": "en"})
    settings = Settings()
    prompts = load_prompts(settings, english)

    # 1. Turn messages come out in English.
    session = Session(
        settings,
        english,
        prompts,
        router=_Abstain(),  # type: ignore[arg-type]
        extractor=_Nothing(),  # type: ignore[arg-type]
    )
    turn = await session.submit("anything")
    assert turn.kind == "choose"
    assert turn.message == prompts.message("session.which_record_type")
    assert not UMLAUTS & set(turn.message)

    # 2. The type hints inside the extraction schema come out in English.
    record_type = english.record_type("pflanzenschutz")
    schema = json.dumps(
        extraction_model(record_type, prompts.schema_hints()).model_json_schema(),
        ensure_ascii=False,
    )
    assert "Unit: l/ha." in schema
    assert "Einheit:" not in schema
    assert "Only the parts of the date that were said" in schema

    # 3. The ASR prefix comes out in English.
    assert prompts.message("asr.expected_prefix") == "Expected values"
