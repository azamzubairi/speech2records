"""Domain loading, model generation, and German value parsing.

The decimal-comma cases are the important ones. "null Komma eins Prozent" is
how a grower says a dosage, and getting `0.1` where `0,1` was meant — or `1`
where `0,1` was meant — is the failure mode the ASR literature flags as the
costly one in agriculture.
"""

from __future__ import annotations

import datetime as dt
from decimal import Decimal
from typing import Any

import pytest
from pydantic import ValidationError

from s2r.extraction import ExtractionResult, place_by_range, split_payload
from s2r.schema import (
    UNCLEAR_FIELD,
    Quantity,
    extraction_model,
    is_blank,
    load_domain,
    parse_decimal,
    record_model,
    resolve_dates,
)
from s2r.schema.build import resolve_default, subset_extraction_model
from s2r.schema.domain import Domain, DomainError, FieldDecl, RecordTypeDecl
from s2r.schema.values import resolve_spoken_date

DOMAIN_PATH = "tests/fixtures/schema.yaml"


@pytest.fixture(scope="module")
def domain() -> Domain:
    return load_domain(DOMAIN_PATH)


# --- German numbers ------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("0,1", Decimal("0.1")),
        ("0,05", Decimal("0.05")),
        ("2", Decimal("2")),
        ("1.234,5", Decimal("1234.5")),  # German thousands separator
        ("12", Decimal("12")),
        (2, Decimal("2")),
    ],
)
def test_parse_decimal_german(raw: object, expected: Decimal) -> None:
    assert parse_decimal(raw) == expected  # type: ignore[arg-type]


def test_parse_decimal_rejects_nonsense() -> None:
    # Must raise, not return a sentinel: an unparseable dosage has to stop the
    # write rather than quietly become zero.
    with pytest.raises(ValueError):
        parse_decimal("keine Zahl")


@pytest.mark.parametrize(
    ("raw", "value", "unit"),
    [
        ("0,1%", Decimal("0.1"), "%"),
        ("0,05 %", Decimal("0.05"), "%"),
        ("2 l/ha", Decimal("2"), "l/ha"),
        ("12 Liter pro Minute", Decimal("12"), "Liter pro Minute"),
        ("3 Tage", Decimal("3"), "Tage"),
        ("400 kg", Decimal("400"), "kg"),
        ("5", Decimal("5"), None),
    ],
)
def test_quantity_from_spoken_string(
    raw: str, value: Decimal, unit: str | None
) -> None:
    quantity = Quantity.model_validate(raw)
    assert quantity.value == value
    assert quantity.unit == unit


def test_quantity_from_structured_forms() -> None:
    assert Quantity.model_validate({"value": "0,1", "unit": "%"}).value == Decimal(
        "0.1"
    )
    # A dict whose value still carries the unit — models emit this shape too.
    fused = Quantity.model_validate({"value": "2 l/ha"})
    assert (fused.value, fused.unit) == (Decimal("2"), "l/ha")


def test_a_unit_written_twice_is_one_unit() -> None:
    """For "sieben Prozent" the model writes {"value": "7%", "unit": "%"}."""
    twice = Quantity.model_validate({"value": "7%", "unit": "%"})
    assert (twice.value, twice.unit) == (Decimal("7"), "%")
    cased = Quantity.model_validate({"value": "2 L/ha", "unit": "l/ha"})
    assert (cased.value, cased.unit) == (Decimal("2"), "l/ha")


def test_two_different_units_for_one_number_are_refused() -> None:
    with pytest.raises(ValidationError, match="two units"):
        Quantity.model_validate({"value": "7%", "unit": "L/ha"})


# --- domain declarations -------------------------------------------------


def test_horticulture_domain_loads(domain: Domain) -> None:
    assert domain.name == "horticulture"
    assert domain.language == "de"
    assert set(domain.record_type_ids) == {
        "bewaesserung",
        "pflanzenschutz",
        "topfen_stecken",
        "duengung",
        "ernte",
    }


def test_statutory_fields_are_required(domain: Domain) -> None:
    """EU Reg. (EC) 1107/2009 retention fields must not be optional."""
    required = set(domain.record_type("pflanzenschutz").required_field_names())
    for field in ("datum", "pflanzenschutzmittel", "aufwandmenge", "beete", "kultur"):
        assert field in required, f"{field} must be required for Pflanzenschutz"


def test_provisional_declarations_are_flagged(domain: Domain) -> None:
    """Values inferred rather than confirmed must stay visible."""
    flagged = dict.fromkeys(name for _, name in domain.provisional_fields())
    assert "ausbringungsart" in flagged
    assert "qualitaetsklasse" in flagged


def test_missing_domain_directory_is_reported() -> None:
    with pytest.raises(DomainError):
        load_domain("config/does-not-exist.yaml")


def test_enum_without_values_is_rejected() -> None:
    with pytest.raises(ValidationError):
        FieldDecl(name="x", label="X", type="enum")


def test_unit_on_non_quantity_is_rejected() -> None:
    with pytest.raises(ValidationError):
        FieldDecl(name="x", label="X", type="string", unit="kg")


# --- generated models ----------------------------------------------------


def test_extraction_model_allows_everything_missing(domain: Domain) -> None:
    """A silent utterance is a fact about the utterance, not an error."""
    model = extraction_model(domain.record_type("pflanzenschutz"))
    instance = model.model_validate({})
    assert instance.model_dump()["pflanzenschutzmittel"] is None


def test_extraction_model_can_report_a_field_as_unclear(domain: Domain) -> None:
    """A vague mention is neither a value nor silence, so it has its own answer.

    Only the record type's shared fields can be named, and the stored record
    has no such column.
    """
    record_type = domain.record_type("bewaesserung")
    model = extraction_model(record_type)
    reported = model.model_validate({UNCLEAR_FIELD: ["datum"]}).model_dump()
    assert reported[UNCLEAR_FIELD] == ["datum"]
    assert model.model_validate({}).model_dump()[UNCLEAR_FIELD] == []
    with pytest.raises(ValidationError):
        model.model_validate({UNCLEAR_FIELD: ["kein_feld"]})
    assert UNCLEAR_FIELD not in record_model(record_type).model_fields


def test_an_empty_quantity_object_means_not_said(domain: Domain) -> None:
    """`{"value": null, "unit": null}` is how a small model sometimes writes null.

    Refusing it fails the whole extraction after its retries, losing every
    value that was right; a unit with no number is still refused.
    """
    model = extraction_model(domain.record_type("pflanzenschutz"))
    empty = {"value": None, "unit": None}
    dumped = model.model_validate(
        {"aufwandmenge": empty, "beete": ["Beet 4"]}
    ).model_dump()
    assert dumped["aufwandmenge"] is None
    assert dumped["beete"] == ["Beet 4"]
    with pytest.raises(ValidationError):
        model.model_validate({"aufwandmenge": {"value": None, "unit": "l/ha"}})


def test_the_name_of_the_unclear_list_is_reserved() -> None:
    with pytest.raises(ValidationError, match="reserved"):
        RecordTypeDecl.model_validate(
            {
                "id": "x",
                "label": "X",
                "description": "",
                "fields": [{"name": UNCLEAR_FIELD, "label": "X", "type": "string"}],
            }
        )


def test_an_unclear_field_loses_the_value_the_model_gave_it(domain: Domain) -> None:
    """The model judged the mention too vague, so its value is a guess."""
    record_type = domain.record_type("bewaesserung")
    extraction = split_payload(
        record_type,
        {
            "datum": "2026-03-09",
            "giesswagen": "Gießwagen 2",
            UNCLEAR_FIELD: ["datum", "datum"],
        },
    )
    assert extraction.unclear == ("datum",)
    assert extraction.values["datum"] is None
    assert extraction.values["giesswagen"] == "Gießwagen 2"
    assert UNCLEAR_FIELD not in extraction.values


def test_extraction_model_ignores_invented_fields(domain: Domain) -> None:
    """Qwen fuses fields occasionally; one stray key must not lose the rest."""
    model = extraction_model(domain.record_type("pflanzenschutz"))
    instance = model.model_validate(
        {
            "pflanzenschutzmittel": "Previcur",
            "aufwandmenge_oder_konzentration": "0,1%",
        }
    )
    dumped = instance.model_dump()
    assert dumped["pflanzenschutzmittel"] == "Previcur"
    assert "aufwandmenge_oder_konzentration" not in dumped


def test_record_model_enforces_required(domain: Domain) -> None:
    model = record_model(domain.record_type("pflanzenschutz"))
    with pytest.raises(ValidationError):
        model.model_validate({"pflanzenschutzmittel": "Previcur"})


def test_extraction_parses_a_real_german_utterance(domain: Domain) -> None:
    """The shape a model returns for: 'Previcur, null Komma eins Prozent'."""
    model = extraction_model(domain.record_type("pflanzenschutz"))
    instance = model.model_validate(
        {
            "pflanzenschutzmittel": "Previcur",
            "konzentration": "0,1%",
            "beete": ["Beet 4"],
            "wartezeit": "3 Tage",
        }
    )
    dumped = instance.model_dump()
    assert dumped["konzentration"]["value"] == "0.1"
    assert dumped["konzentration"]["unit"] == "%"
    assert dumped["beete"] == ["Beet 4"]


def test_enum_rejects_undeclared_value(domain: Domain) -> None:
    model = extraction_model(domain.record_type("ernte"))
    with pytest.raises(ValidationError):
        model.model_validate({"qualitaetsklasse": "Klasse 1"})


def test_generated_models_are_cached(domain: Domain) -> None:
    record_type = domain.record_type("ernte")
    assert extraction_model(record_type) is extraction_model(record_type)


def test_subset_model_covers_only_requested_fields(domain: Domain) -> None:
    record_type = domain.record_type("pflanzenschutz")
    model = subset_extraction_model(record_type, ["konzentration", "kultur"])
    assert set(model.model_fields) == {"konzentration", "kultur"}


def test_an_answer_wrapped_in_the_schema_structure_is_kept(domain: Domain) -> None:
    """Observed live: the correct value, inside a `properties` wrapper.

    Discarded as an unknown key, it came back as nothing, and the speaker who
    had just answered was asked the same question again.
    """
    record_type = domain.record_type("pflanzenschutz")
    model = subset_extraction_model(record_type, ["aufwandmenge"])
    out = model.model_validate(
        {"properties": {"aufwandmenge": {"value": 2, "unit": "l/ha"}}}
    )
    assert out.model_dump()["aufwandmenge"] == {"value": "2", "unit": "l/ha"}


def test_a_wrapper_beside_declared_fields_is_not_unwrapped(domain: Domain) -> None:
    record_type = domain.record_type("pflanzenschutz")
    model = subset_extraction_model(record_type, ["aufwandmenge", "kultur"])
    out = model.model_validate(
        {"kultur": "Tomaten", "properties": {"aufwandmenge": "2 l/ha"}}
    )
    assert out.model_dump()["kultur"] == "Tomaten"
    assert out.model_dump()["aufwandmenge"] is None


# --- defaults and blankness ---------------------------------------------


def test_today_default_resolves(domain: Domain) -> None:
    import datetime as dt

    decl = domain.record_type("ernte").field("datum")
    assert resolve_default(decl, today=dt.date(2026, 9, 7)) == "2026-09-07"


@pytest.mark.parametrize(
    ("value", "blank"),
    [(None, True), ("", True), ("  ", True), ([], True), (0, False), ("x", False)],
)
def test_is_blank(value: object, blank: bool) -> None:
    # 0 is an answer, not an absence — a speed setting of 0 must survive.
    assert is_blank(value) is blank


# --- spoken dates ----------------------------------------------------------

WEDNESDAY = dt.date(2026, 10, 28)
WEEKDAYS = [
    "Montag",
    "Dienstag",
    "Mittwoch",
    "Donnerstag",
    "Freitag",
    "Samstag",
    "Sonntag",
]


@pytest.mark.parametrize(
    ("said", "expected"),
    [
        ({"days_ago": 0}, "2026-10-28"),  # heute
        ({"days_ago": 1}, "2026-10-27"),  # gestern
        ({"days_ago": 2}, "2026-10-26"),  # vorgestern
        ({"weekday": "Montag"}, "2026-10-26"),
        ({"weekday": "dienstag"}, "2026-10-27"),
        ({"weekday": "Mittwoch"}, "2026-10-21"),  # today's name: a week ago
        ({"weekday": "Freitag"}, "2026-10-23"),
        ({"weekday": "Dienstag", "last_week": True}, "2026-10-20"),
        ({"weekday": "Montag", "last_week": True}, "2026-10-19"),
        ({"weekday": "Sonntag", "last_week": True}, "2026-10-25"),
        ({"day": 12, "month": 10}, "2026-10-12"),
        ({"day": 15, "month": 9}, "2026-09-15"),
        ({"day": 15, "month": 11}, "2025-11-15"),  # still to come: last year
        ({"day": 3, "month": 10, "year": 2026}, "2026-10-03"),
    ],
)
def test_a_spoken_date_is_counted_from_the_day_it_was_said(
    said: dict[str, object], expected: str
) -> None:
    assert resolve_spoken_date(said, WEDNESDAY, WEEKDAYS) == dt.date.fromisoformat(
        expected
    )


@pytest.mark.parametrize(
    "said",
    [
        {"last_week": True},  # "letzte Woche" names no day
        {"vague": True},  # "neulich"
        {"weekday": "Funday"},
        {"day": 30, "month": 2},
        {"day": 12},  # a day with no month
        {"days_ago": -1},  # tomorrow: work not yet done
        {"day": 1, "month": 1, "year": 2027},
    ],
)
def test_a_date_that_names_no_single_day_is_not_guessed(
    said: dict[str, object],
) -> None:
    assert resolve_spoken_date(said, WEDNESDAY, WEEKDAYS) is None


def test_extraction_asks_for_the_parts_of_a_date(domain: Domain) -> None:
    """The model reports what was said; a calendar date is read as its parts."""
    model = extraction_model(domain.record_type("bewaesserung"))
    parts = model.model_validate({"datum": {"days_ago": 1}}).model_dump()["datum"]
    assert parts["days_ago"] == 1
    iso = model.model_validate({"datum": "2026-10-12"}).model_dump()["datum"]
    assert (iso["day"], iso["month"], iso["year"]) == (12, 10, 2026)
    assert (
        model.model_validate({"datum": {"days_ago": None}}).model_dump()["datum"]
        is None
    )
    assert record_model(domain.record_type("bewaesserung")).model_fields["datum"]


def test_resolving_dates_reports_the_vague_ones(domain: Domain) -> None:
    fields = domain.record_type("bewaesserung").fields
    holder: dict[str, Any] = {
        "datum": {"weekday": "Dienstag", "last_week": True},
        "giesswagen": "Gießwagen 2",
    }
    assert resolve_dates(fields, holder, WEDNESDAY, WEEKDAYS) == []
    assert holder["datum"] == "2026-10-20"

    holder = {"datum": {"last_week": True}}
    assert resolve_dates(fields, holder, WEDNESDAY, WEEKDAYS) == ["datum"]
    assert holder["datum"] is None

    holder = {"datum": {"last_week": False}}
    assert resolve_dates(fields, holder, WEDNESDAY, WEEKDAYS) == []
    assert holder["datum"] is None


# --- one spelling per unit ------------------------------------------------


def _domain_with_spellings(spellings: dict[str, list[str]]) -> Domain:
    return Domain.model_validate(
        {
            "name": "probe",
            "version": "1",
            "language": "de",
            "unit_spellings": spellings,
            "record_types": [
                {
                    "id": "ernte",
                    "label": "Ernte",
                    "description": "Ernte mit einer Menge.",
                    "fields": [
                        {
                            "name": "menge",
                            "label": "Menge",
                            "type": "quantity",
                            "units": ["Töpfe", "kg"],
                        }
                    ],
                }
            ],
        }
    )


def test_a_unit_spelling_maps_to_the_stored_one() -> None:
    domain = _domain_with_spellings({"Töpfe": ["Topf", "Töpfen"], "kg": ["Kilo"]})
    decl = domain.record_type("ernte").field("menge")
    assert decl.canonical_unit("Töpfen") == "Töpfe"
    assert decl.canonical_unit(" KILO ") == "kg"
    assert decl.canonical_unit("töpfe") == "Töpfe"
    assert decl.canonical_unit("Kisten") == "Kisten"  # unknown: kept as said
    assert decl.canonical_unit(None) is None


def test_a_spelling_given_for_two_units_is_rejected() -> None:
    with pytest.raises(ValidationError):
        _domain_with_spellings({"Töpfe": ["Topf"], "kg": ["topf"]})


def test_only_if_said_is_for_enums_and_booleans() -> None:
    with pytest.raises(ValidationError):
        FieldDecl(name="x", label="X", type="string", only_if_said=True)
    with pytest.raises(ValidationError):
        FieldDecl(name="x", label="X", type="boolean", only_if_said=True)
    FieldDecl(
        name="x", label="X", type="boolean", only_if_said=True, vocab_hints=["ja"]
    )


@pytest.mark.parametrize(
    ("field", "problem"),
    [
        ({"type": "string", "plausible": {"%": [0, 1]}}, "plausible is for"),
        (
            {"type": "quantity", "units": ["%", "l/ha"], "plausible": {"kg": [0, 1]}},
            "not one of its units",
        ),
        ({"type": "decimal", "plausible": {"%": [10, 1]}}, "runs from"),
    ],
)
def test_a_plausible_range_must_fit_its_field(
    field: dict[str, object], problem: str
) -> None:
    with pytest.raises(ValidationError, match=problem):
        FieldDecl.model_validate({"name": "menge", "label": "Menge", **field})


def test_a_plausible_range_is_matched_by_unit_and_size() -> None:
    decl = FieldDecl.model_validate(
        {
            "name": "stufe",
            "label": "Stufe",
            "type": "integer",
            "plausible": {"%": [5, 100]},
        }
    )
    assert decl.takes(Decimal(70), "%")
    assert not decl.takes(Decimal(4), "%")
    assert not decl.takes(Decimal("7.5"), "%")  # an integer field takes whole numbers
    assert not decl.takes(Decimal(70), "kg")


def _two_fields_in_percent() -> RecordTypeDecl:
    """A dose and a speed whose ranges in % overlap from 5 to 10."""
    domain = Domain.model_validate(
        {
            "name": "probe",
            "version": "1",
            "language": "de",
            "unit_spellings": {"%": ["Prozent"]},
            "record_types": [
                {
                    "id": "spritzung",
                    "label": "Spritzung",
                    "description": "Ein Mittel ausgebracht.",
                    "fields": [
                        {
                            "name": "menge",
                            "label": "Menge",
                            "type": "quantity",
                            "units": ["%", "l/ha"],
                            "plausible": {"%": [0, 10]},
                        },
                        {
                            "name": "tempo",
                            "label": "Tempo",
                            "type": "decimal",
                            "plausible": {"%": [5, 100]},
                        },
                        {
                            "name": "wasser",
                            "label": "Wasser",
                            "type": "quantity",
                            "unit": "l/m2",
                        },
                    ],
                }
            ],
        }
    )
    return domain.record_type("spritzung")


@pytest.mark.parametrize(
    ("utterance", "dose", "kept", "tempo", "ambiguous"),
    [
        ("Gespritzt, sieben Prozent.", "7 %", None, None, True),
        ("Gespritzt, Menge sieben Prozent.", "7 Prozent", "7", None, False),
        ("Gespritzt, siebzig Prozent.", "70 %", None, "70", False),
        ("Gespritzt, drei Prozent.", "3 %", "3", None, False),
    ],
)
def test_a_value_two_fields_could_take_is_settled_by_size_or_asked_about(
    utterance: str, dose: str, kept: str | None, tempo: str | None, ambiguous: bool
) -> None:
    record_type = _two_fields_in_percent()
    extraction = ExtractionResult(record_type, {"menge": dose}, [])
    _, found = place_by_range(record_type, extraction, utterance)
    menge = extraction.values["menge"]
    assert (None if menge is None else Quantity.model_validate(menge).value) == (
        None if kept is None else Decimal(kept)
    )
    moved = extraction.values.get("tempo")
    assert (None if moved is None else Decimal(str(moved))) == (
        None if tempo is None else Decimal(tempo)
    )
    assert [a.labels for a in found] == ([("Menge", "Tempo")] if ambiguous else [])


@pytest.mark.parametrize(
    ("water", "kept", "tempo"),
    [("70 %", None, "70"), ("2 l/m2", "2", None), ("2", "2", None)],
)
def test_a_value_in_another_fields_unit_is_not_kept_in_a_one_unit_field(
    water: str, kept: str | None, tempo: str | None
) -> None:
    record_type = _two_fields_in_percent()
    extraction = ExtractionResult(record_type, {"wasser": water}, [])
    place_by_range(record_type, extraction, "")
    got = extraction.values["wasser"]
    assert (None if got is None else Quantity.model_validate(got).value) == (
        None if kept is None else Decimal(kept)
    )
    moved = extraction.values.get("tempo")
    assert (None if moved is None else Decimal(str(moved))) == (
        None if tempo is None else Decimal(tempo)
    )
