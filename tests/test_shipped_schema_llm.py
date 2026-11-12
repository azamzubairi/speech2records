"""The shipped schema against a live model. Deselected by default (`-m llm`).

The six utterances are the domain source's own example sentences, one per
record type. They are also the schema's routing examples, so the routing half
of this module is a regression check, not a measurement: the router has seen
these sentences. The extraction half is not circular — the extraction prompt
contains no examples — and pins that each spoken value lands in its field.

Run with `make test-llm`. They are slow — each case is a real inference.
"""

from __future__ import annotations

import datetime as dt
from decimal import Decimal
from typing import Any

import pytest

from s2r.clarification import Clarifier
from s2r.config import Settings, load_settings
from s2r.extraction import Extractor
from s2r.prompts import Prompts, load_prompts
from s2r.routing import Router
from s2r.schema import Domain, is_blank, load_domain

pytestmark = [pytest.mark.llm, pytest.mark.anyio]

CROP_PROTECTION = "Wagen 2, Previcur 0,15 Prozent gegen Pythium, Stufe 1."
FERTILISATION = "Wagen 1 mit Stammlösung A gedüngt, EC 1,8, zweimal drüber."
IRRIGATION = "Wagen 4 gegossen, 40 Prozent."
SCOUTING = "Bei Wagen 3 Blattläuse, eher wenig."
PLANTING = "Basilikum Genovese ausgesät, 40 Platten, unter Wagen 5."
HARVEST = "Wagen 2 abgeräumt, 300 Töpfe an den Großmarkt."

# A Wednesday, so that "this week" and "last week" both have days before it.
SPOKEN_ON = dt.date(2026, 10, 28)


@pytest.fixture(scope="module")
def settings() -> Settings:
    return load_settings()


@pytest.fixture(scope="module")
def domain(settings: Settings) -> Domain:
    return load_domain(settings.paths.schema_file)


@pytest.fixture(scope="module")
def prompts(settings: Settings, domain: Domain) -> Prompts:
    return load_prompts(settings, domain)


@pytest.fixture(scope="module")
def extractor(settings: Settings, domain: Domain, prompts: Prompts) -> Extractor:
    return Extractor(settings, prompts)


@pytest.fixture(scope="module")
def clarifier(settings: Settings, prompts: Prompts) -> Clarifier:
    return Clarifier(settings, prompts)


def _quantity(value: Any) -> tuple[Decimal, str | None]:
    return Decimal(str(value["value"])), value["unit"]


@pytest.mark.parametrize(
    ("utterance", "expected"),
    [
        (CROP_PROTECTION, "pflanzenschutz"),
        (FERTILISATION, "duengung"),
        (IRRIGATION, "bewaesserung"),
        (SCOUTING, "bonitur"),
        (PLANTING, "pflanzung"),
        (HARVEST, "ernte_verkauf"),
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


async def test_crop_protection(extractor: Extractor, domain: Domain) -> None:
    result = await extractor.extract(
        CROP_PROTECTION, domain.record_type("pflanzenschutz")
    )
    assert result.values["giesswagen"] == "Wagen 2"
    assert result.values["schaderreger"] == "Pythium"
    assert Decimal(str(result.values["geschwindigkeit"])) == 1
    (item,) = result.items
    assert item["pflanzenschutzmittel"] == "Previcur"
    # The German decimal comma must survive as 0,15 -- not 15, not 0.015.
    assert _quantity(item["menge"]) == (Decimal("0.15"), "%")
    assert "menge" not in result.missing_required()


async def test_fertilisation(extractor: Extractor, domain: Domain) -> None:
    result = await extractor.extract(FERTILISATION, domain.record_type("duengung"))
    assert result.values["giesswagen"] == "Wagen 1"
    assert result.values["duengemittel"] == "Stammlösung A"
    assert _quantity(result.values["ec"])[0] == Decimal("1.8")
    assert result.values["durchgaenge"] == 2
    assert is_blank(result.values.get("konzentration"))


async def test_irrigation(extractor: Extractor, domain: Domain) -> None:
    result = await extractor.extract(IRRIGATION, domain.record_type("bewaesserung"))
    assert result.values["giesswagen"] == "Wagen 4"
    assert Decimal(str(result.values["geschwindigkeit"])) == 40
    assert is_blank(result.values.get("wassermenge"))


async def test_scouting(extractor: Extractor, domain: Domain) -> None:
    result = await extractor.extract(SCOUTING, domain.record_type("bonitur"))
    assert result.values["giesswagen"] == "Wagen 3"
    assert result.values["befund"] == "Blattläuse"
    assert result.values["schweregrad"] == "gering"


async def test_planting(extractor: Extractor, domain: Domain) -> None:
    result = await extractor.extract(PLANTING, domain.record_type("pflanzung"))
    assert result.values["giesswagen"] == "Wagen 5"
    assert result.values["sorte"] == "Basilikum Genovese"
    assert result.values["verfahren"] == "Aussaat"
    assert _quantity(result.values["menge"]) == (Decimal("40"), "Platten")


async def test_harvest_and_sale(extractor: Extractor, domain: Domain) -> None:
    result = await extractor.extract(HARVEST, domain.record_type("ernte_verkauf"))
    assert result.values["giesswagen"] == "Wagen 2"
    assert _quantity(result.values["menge"]) == (Decimal("300"), "Töpfe")
    assert result.values["kunde"] == "Großmarkt"
    assert result.values["abgeraeumt"] is True


async def test_an_unspoken_amount_is_asked_for_not_invented(
    extractor: Extractor, domain: Domain
) -> None:
    """Invention on the plant protection record is the highest-severity failure.

    The sentence names a product and no amount. The amount must stay empty and
    become a question; a plausible dose supplied from the model's own knowledge
    of the product would look complete and be wrong.
    """
    result = await extractor.extract(
        "Wagen 2, Previcur gegen Pythium.", domain.record_type("pflanzenschutz")
    )
    (item,) = result.items
    assert item["pflanzenschutzmittel"] == "Previcur"
    assert is_blank(item.get("menge")), f"amount was invented: {item.get('menge')!r}"
    assert "menge" in result.missing_required()
    assert is_blank(result.values.get("geschwindigkeit"))


# --- what is asked when something is missing -------------------------------


async def test_irrigation_without_a_speed_takes_either_answer(
    extractor: Extractor, clarifier: Clarifier, domain: Domain
) -> None:
    record_type = domain.record_type("bewaesserung")
    result = await extractor.extract("Wagen 4 gegossen.", record_type)
    missing = result.missing_required()
    assert {"geschwindigkeit", "wassermenge"} <= set(missing)

    by_step = await clarifier.fill("Stufe 2", record_type, missing)
    assert Decimal(str(by_step["geschwindigkeit"])) == 2
    assert "wassermenge" not in by_step

    by_rate = await clarifier.fill("Zwei Liter pro Quadratmeter", record_type, missing)
    assert _quantity(by_rate["wassermenge"])[0] == 2
    assert "geschwindigkeit" not in by_rate


async def test_fertilisation_without_a_strength_takes_either_answer(
    extractor: Extractor, clarifier: Clarifier, domain: Domain
) -> None:
    record_type = domain.record_type("duengung")
    result = await extractor.extract("Wagen 1 mit Stammlösung A gedüngt.", record_type)
    missing = result.missing_required()
    assert {"ec", "konzentration"} <= set(missing)

    answered = await clarifier.fill("EC 1,8", record_type, missing)
    assert _quantity(answered["ec"])[0] == Decimal("1.8")
    assert "konzentration" not in answered


async def test_a_count_without_a_unit_gets_none_and_is_asked_for_it(
    extractor: Extractor, clarifier: Clarifier, domain: Domain
) -> None:
    """Forty of what? The model must not answer that for the speaker."""
    record_type = domain.record_type("pflanzung")
    result = await extractor.extract(
        "Basilikum Genovese ausgesät, 40, unter Wagen 5.", record_type
    )
    assert _quantity(result.values["menge"]) == (Decimal("40"), None)
    assert result.awaiting_unit() == ["menge"]

    answered = await clarifier.fill("Platten", record_type, ["menge"], ["menge"])
    assert answered == {"menge": "Platten"}


async def test_a_unit_said_in_words_becomes_the_declared_one(
    clarifier: Clarifier, domain: Domain
) -> None:
    record_type = domain.record_type("pflanzenschutz")
    answered = await clarifier.fill("Prozent", record_type, ["menge"], ["menge"])
    assert answered == {"menge": "%"}

    corrected = await clarifier.fill("0,2 Prozent", record_type, ["menge"], ["menge"])
    assert _quantity(corrected["menge"]) == (Decimal("0.2"), "%")


async def test_a_unit_that_is_not_permitted_is_kept_as_said(
    extractor: Extractor, clarifier: Clarifier, domain: Domain
) -> None:
    """ "Kisten" is not a permitted unit. It must be reported and asked about,
    never turned into the nearest permitted one."""
    record_type = domain.record_type("ernte_verkauf")
    result = await extractor.extract("Wagen 2, 20 Kisten geerntet.", record_type)
    assert _quantity(result.values["menge"]) == (Decimal("20"), "Kisten")
    assert result.awaiting_unit() == ["menge"]
    assert is_blank(result.values.get("abgeraeumt"))  # nothing was said about it

    answered = await clarifier.fill("Kisten", record_type, ["menge"], ["menge"])
    assert answered == {}


@pytest.mark.parametrize(
    ("said", "expected"),
    [
        ("Heute", "2026-10-28"),
        ("Gestern", "2026-10-27"),
        ("Vorgestern", "2026-10-26"),
        ("Am Montag", "2026-10-26"),
        ("Am Freitag", "2026-10-23"),
        ("Letzte Woche Dienstag", "2026-10-20"),
        ("Am zwölften Oktober", "2026-10-12"),
        ("Am 15. September", "2026-09-15"),
    ],
)
async def test_a_spoken_date_is_counted_from_the_day_it_was_spoken(
    extractor: Extractor, domain: Domain, said: str, expected: str
) -> None:
    result = await extractor.extract(
        f"{said} Wagen 4 gegossen, 40 Prozent.",
        domain.record_type("bewaesserung"),
        today=SPOKEN_ON,
    )
    got = result.values["datum"]
    if said == "Heute":
        # Left empty, "heute" is filled with the same day by the default, so
        # the stored record is the same either way.
        assert got is None or str(got) == expected
    else:
        assert str(got) == expected
    assert result.unclear == ()


@pytest.mark.parametrize("said", ["Letzte Woche", "Neulich"])
async def test_a_span_without_a_day_is_reported_as_unclear(
    extractor: Extractor, domain: Domain, said: str
) -> None:
    """A span names no day: it must be asked about, not guessed or defaulted."""
    result = await extractor.extract(
        f"{said} Wagen 4 gegossen, 40 Prozent.",
        domain.record_type("bewaesserung"),
        today=SPOKEN_ON,
    )
    assert "datum" in result.unclear
    assert is_blank(result.values["datum"])


async def test_no_date_is_neither_a_value_nor_unclear(
    extractor: Extractor, domain: Domain
) -> None:
    """Silence about the date is left to the declared default."""
    result = await extractor.extract(
        IRRIGATION, domain.record_type("bewaesserung"), today=SPOKEN_ON
    )
    assert is_blank(result.values["datum"])
    assert result.unclear == ()


async def test_a_date_given_as_an_answer_resolves_against_the_same_day(
    clarifier: Clarifier, domain: Domain
) -> None:
    answered = await clarifier.fill(
        "Am Dienstag.", domain.record_type("bewaesserung"), ["datum"], today=SPOKEN_ON
    )
    assert str(answered["datum"]) == "2026-10-27"


# --- answers taken with their question --------------------------------------


@pytest.mark.parametrize(
    "reply", ["Haus zwei.", "Haus siebzehn.", "Schiff elf.", "Haus 4"]
)
async def test_a_place_answers_the_cart_question(
    clarifier: Clarifier, domain: Domain, reply: str
) -> None:
    """A bare place is the answer to "Welcher Gießwagen?"; it was once dropped."""
    answered = await clarifier.fill(
        reply, domain.record_type("bonitur"), ["giesswagen"]
    )
    assert not is_blank(answered.get("giesswagen"))


async def test_a_count_answer_replaces_a_refused_one_in_the_declared_spelling(
    clarifier: Clarifier, domain: Domain
) -> None:
    """After "zwanzig Kisten", "Zweihundert Töpfe." is the whole new amount."""
    answered = await clarifier.fill(
        "Zweihundert Töpfe.", domain.record_type("pflanzung"), ["menge"], ["menge"]
    )
    assert _quantity(answered["menge"]) == (Decimal("200"), "Töpfe")


async def test_a_place_in_a_planting_utterance_is_the_cart(
    extractor: Extractor, domain: Domain
) -> None:
    """Planting once dropped a named Haus, or filed it as the container."""
    result = await extractor.extract(
        "In Haus drei Lavendel getopft, achtzig Töpfe.",
        domain.record_type("pflanzung"),
        today=SPOKEN_ON,
    )
    assert str(result.values["giesswagen"]) == "Haus drei"
    assert is_blank(result.values.get("gefaess"))


async def test_a_weekday_survives_in_an_irrigation_utterance(
    extractor: Extractor, domain: Domain
) -> None:
    """A weekday written as a number was refused, and the retry lost the date."""
    result = await extractor.extract(
        "Am Samstag Haus vier gegossen, Stufe zwei.",
        domain.record_type("bewaesserung"),
        today=SPOKEN_ON,
    )
    assert dt.date.fromisoformat(str(result.values["datum"])).weekday() == 5
    assert str(result.values["giesswagen"]) == "Haus vier"


# --- only what was said -------------------------------------------------------


async def test_an_unmentioned_yes_no_field_stays_empty(
    extractor: Extractor, domain: Domain
) -> None:
    result = await extractor.extract(
        "Gestern aus Schiff zwölf, sechzig Bund an den Hofladen verkauft.",
        domain.record_type("ernte_verkauf"),
        today=SPOKEN_ON,
    )
    assert is_blank(result.values.get("abgeraeumt"))


async def test_a_category_is_not_derived_from_the_finding(
    extractor: Extractor, domain: Domain
) -> None:
    result = await extractor.extract(
        "Haus drei kontrolliert, Schildläuse, wenig.",
        domain.record_type("bonitur"),
        today=SPOKEN_ON,
    )
    assert not is_blank(result.values.get("befund"))
    assert is_blank(result.values.get("kategorie"))


async def test_a_missing_dose_is_not_taken_from_the_speed(
    extractor: Extractor, domain: Domain
) -> None:
    """The model puts the percentage in the dose; its size makes it the speed."""
    result = await extractor.extract(
        "Haus zwei mit Serenade gegen Mehltau gespritzt, fünfzig Prozent.",
        domain.record_type("pflanzenschutz"),
        today=SPOKEN_ON,
    )
    assert all(is_blank(item.get("menge")) for item in result.items)
    assert is_blank(result.values.get("wassermenge"))
    assert Decimal(str(result.values["geschwindigkeit"])) == 50
    assert "menge" in result.missing_required()


async def test_a_percentage_that_could_be_either_is_asked_about(
    extractor: Extractor, clarifier: Clarifier, domain: Domain, prompts: Prompts
) -> None:
    """Seven percent fits a dose and a speed; the answer says which."""
    record_type = domain.record_type("pflanzenschutz")
    result = await extractor.extract(
        "Schiff neun mit Cuprozin gespritzt, sieben Prozent.",
        record_type,
        today=SPOKEN_ON,
    )
    (ambiguity,) = result.ambiguous
    assert ambiguity.labels == ("Menge", "Geschwindigkeit")
    assert all(is_blank(item.get("menge")) for item in result.items)
    note = prompts.message(
        "session.which_field",
        value=ambiguity.said,
        labels=prompts.message("session.or").join(ambiguity.labels),
    )
    answered = await clarifier.fill(
        "Das war die Menge.", record_type, ["menge"], notes={"menge": note}
    )
    assert _quantity(answered["menge"]) == (Decimal("7"), "%")


async def test_a_whole_percentage_answer_is_read(
    clarifier: Clarifier, domain: Domain
) -> None:
    """The model writes the unit twice for these: {"value": "3%", "unit": "%"}."""
    answered = await clarifier.fill(
        "Drei Prozent.", domain.record_type("pflanzenschutz"), ["menge"]
    )
    assert _quantity(answered["menge"]) == (Decimal("3"), "%")


@pytest.mark.xfail(
    reason="known limitation of the model: the dose is sometimes kept in the name; "
    "it then matches no product and is asked about (dev, 2026-11-11)",
    strict=False,
)
async def test_a_product_name_carries_no_amount(
    extractor: Extractor, domain: Domain
) -> None:
    result = await extractor.extract(
        "Schiff zehn, NeemAzal zwei Milliliter pro Liter gegen Thripse.",
        domain.record_type("pflanzenschutz"),
        today=SPOKEN_ON,
    )
    names = [str(item.get("pflanzenschutzmittel")) for item in result.items]
    assert names and all("Liter" not in name and "zwei" not in name for name in names)


@pytest.mark.xfail(
    reason="known limitation of the model: a size said in words stays in words; "
    "instructions did not change it (dev, 2026-11-11)",
    strict=False,
)
async def test_a_container_size_is_written_in_digits(
    extractor: Extractor, domain: Domain
) -> None:
    result = await extractor.extract(
        "In Haus vier Salbei getopft, hundert Töpfe, Elfer Topf.",
        domain.record_type("pflanzung"),
        today=SPOKEN_ON,
    )
    assert str(result.values.get("gefaess")) == "11er Topf"
