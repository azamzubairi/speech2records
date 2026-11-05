"""End-to-end checks against a live model. Deselected by default (`-m llm`).

These pin the two behaviours that were hardest to get right and would be silent
if they regressed: routing over the declared examples, and the model's
willingness to leave a field null rather than invent a plausible value.

Run with `make test-llm`. They are slow — each case is a real inference.
"""

from __future__ import annotations

import pytest

from s2r.config import Settings
from s2r.extraction import Extractor
from s2r.prompts import Prompts, load_prompts
from s2r.routing import Router
from s2r.schema import Domain, is_blank, load_domain

pytestmark = [pytest.mark.llm, pytest.mark.anyio]


@pytest.fixture(scope="module")
def domain() -> Domain:
    return load_domain("tests/fixtures/schema.yaml")


@pytest.fixture(scope="module")
def settings() -> Settings:
    return Settings()


@pytest.fixture(scope="module")
def prompts(settings: Settings, domain: Domain) -> Prompts:
    return load_prompts(settings, domain)


@pytest.mark.parametrize(
    ("utterance", "expected"),
    [
        (
            "Heute Morgen Beet drei mit dem Gießwagen zwei gewässert, Stufe zwei.",
            "bewaesserung",
        ),
        (
            "Previcur auf Beet vier gespritzt, Konzentration null Komma eins Prozent.",
            "pflanzenschutz",
        ),
        ("Heute Blaukorn auf Beet drei gestreut, zwei Kilo pro Hektar.", "duengung"),
        ("Vierhundert Kilo Tomaten von Beet zwei geerntet.", "ernte"),
        ("Dreihundert Tomaten in Zwölfer-Töpfe getopft.", "topfen_stecken"),
    ],
)
async def test_routing(
    settings: Settings,
    domain: Domain,
    prompts: Prompts,
    utterance: str,
    expected: str,
) -> None:
    result = await Router(settings, domain, prompts).route(utterance)
    assert result.record_type is not None, f"abstained on {utterance!r}"
    assert result.record_type.id == expected


async def test_extraction_of_a_full_utterance(
    settings: Settings, domain: Domain, prompts: Prompts
) -> None:
    record_type = domain.record_type("pflanzenschutz")
    result = await Extractor(settings, prompts).extract(
        "Previcur auf Beet vier gespritzt, Konzentration null Komma eins Prozent, "
        "Aufwandmenge zwei Liter pro Hektar, Kultur Tomaten, Wartezeit drei Tage.",
        record_type,
    )
    values = result.values
    assert values["pflanzenschutzmittel"] == "Previcur"
    assert values["kultur"] == "Tomaten"
    # The German decimal comma must survive as 0,1 -- not 1, not 0.01.
    assert str(values["konzentration"]["value"]) == "0.1"
    assert values["konzentration"]["unit"] == "%"


async def test_unspoken_fields_are_left_null(
    settings: Settings, domain: Domain, prompts: Prompts
) -> None:
    """The highest-severity failure class: invention on a statutory record.

    Qwen has been observed filling `wartezeit` with Previcur's real-world
    waiting period, which appears nowhere in the utterance. A record that looks
    complete but was partly invented is worse than one that asks a question, so
    this is asserted rather than merely hoped for.
    """
    record_type = domain.record_type("pflanzenschutz")
    result = await Extractor(settings, prompts).extract(
        "Movento auf Beet zwei gespritzt.", record_type
    )
    assert result.values["pflanzenschutzmittel"] == "Movento"
    for field in ("aufwandmenge", "konzentration", "kultur", "wartezeit"):
        assert is_blank(result.values.get(field)), (
            f"{field} was invented: {result.values.get(field)!r} — "
            "nothing in the utterance supports it"
        )


async def test_missing_fields_become_questions(
    settings: Settings, domain: Domain, prompts: Prompts
) -> None:
    record_type = domain.record_type("pflanzenschutz")
    result = await Extractor(settings, prompts).extract(
        "Movento auf Beet zwei gespritzt.", record_type
    )
    missing = result.missing_required()
    assert "wartezeit" in missing
    assert "kultur" in missing
