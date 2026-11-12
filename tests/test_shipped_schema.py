"""The shipped schema itself: `config/schema.yaml` and the rules beside it.

Tests of the format and the pipeline run against a frozen fixture, so that the
shipped schema can change without rewriting them. This module is the one place
that pins the shipped file: that it loads, that nothing in it is unconfirmed,
that the database follows from it, and that a record built from the domain
source's own example values can be written and read back.
"""

from __future__ import annotations

import datetime as dt
import sqlite3
from decimal import Decimal
from pathlib import Path

import pytest

from s2r.clarification import questions_for
from s2r.config import load_settings
from s2r.eval.rules import Rules, load_rules
from s2r.extraction import ExtractionResult, place_by_range
from s2r.persistence import Database, encode_value
from s2r.schema import (
    Domain,
    Quantity,
    extraction_model,
    lacks_unit,
    load_domain,
    merge_answer,
    record_model,
)
from s2r.state.session import Draft

RECORD_TYPES = [
    "pflanzenschutz",
    "duengung",
    "bewaesserung",
    "bonitur",
    "pflanzung",
    "ernte_verkauf",
]
MASTER_DATA = [
    "felder",
    "giesswagen",
    "kulturen",
    "pflanzenschutzmittel",
    "duengemittel",
    "benutzer",
]
TODAY = dt.date(2026, 10, 13)


@pytest.fixture(scope="module")
def domain() -> Domain:
    return load_domain(load_settings().paths.schema_file)


@pytest.fixture(scope="module")
def rules() -> Rules:
    return load_rules(Path("config/eval.yaml"))


@pytest.fixture
def database(domain: Domain, tmp_path: Path) -> Database:
    return Database(tmp_path / "records.db", domain)


@pytest.fixture
def known(database: Database) -> Database:
    """The test database with a few master-data rows, for this module only.

    Test fixtures, not holding data: the shipped database stays empty until
    the real carts, products and fertilizers are confirmed.
    """
    connection = sqlite3.connect(database.path)
    connection.execute("PRAGMA foreign_keys = ON")
    connection.execute(
        "INSERT INTO felder (name, flaeche_m2) VALUES ('Testfeld', '100')"
    )
    connection.executemany(
        "INSERT INTO giesswagen (name, aliase, feld, steuerung) "
        "VALUES (?, ?, 1, 'gestuft')",
        [(f"Wagen {n}", None) for n in range(1, 6)],
    )
    connection.executemany(
        "INSERT INTO pflanzenschutzmittel (name, kategorie) VALUES (?, ?)",
        [
            ("Previcur", "Pflanzenschutzmittel"),
            ("Zweites Mittel", "Pflanzenschutzmittel"),
        ],
    )
    connection.execute(
        "INSERT INTO duengemittel (name, aliase, art) "
        "VALUES ('Stammlösung A', '[\"Stammlösung A\", \"Lösung A\"]', 'Stammlösung')"
    )
    connection.commit()
    connection.close()
    return database


def test_it_declares_six_measures_and_six_master_tables(domain: Domain) -> None:
    assert domain.record_type_ids == RECORD_TYPES
    assert [table.id for table in domain.master_data] == MASTER_DATA


def test_nothing_in_it_is_provisional(domain: Domain) -> None:
    """What `s2r validate --strict` checks before an evaluation run."""
    assert domain.provisional_fields() == []


def test_every_measure_names_a_watering_cart(domain: Domain) -> None:
    """The cart is the anchor: field, area and crops all follow from it."""
    for record_type in domain.record_types:
        assert "giesswagen" in record_type.required_field_names(), record_type.id


def test_every_record_type_yields_its_models(domain: Domain) -> None:
    for record_type in domain.record_types:
        assert extraction_model(record_type).model_fields
        assert record_model(record_type).model_fields


def test_the_database_follows_from_the_schema(
    database: Database, tmp_path: Path
) -> None:
    connection = sqlite3.connect(tmp_path / "records.db")
    tables = {
        name
        for (name,) in connection.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table'"
        )
    }
    assert tables == {*RECORD_TYPES, *MASTER_DATA}
    for table in tables:
        assert connection.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone() == (0,)
    connection.close()


def test_irrigation_is_filled_out_by_declared_defaults(
    domain: Domain, known: Database
) -> None:
    """ "Wagen 4 gegossen, 40 Prozent." — purpose and passes were not spoken."""
    record_type = domain.record_type("bewaesserung")
    draft = Draft(
        record_type=record_type,
        values={"giesswagen": "Wagen 4", "geschwindigkeit": "40"},
    )
    assert sorted(draft.apply_defaults(today=TODAY)) == [
        "datum",
        "durchgaenge",
        "zweck",
    ]
    draft.match_names(known.entries)
    assert draft.missing_required() == []
    assert draft.validate() == []

    known.insert_rows(record_type, draft.rows())
    (row,) = known.fetch_all(record_type)
    assert row["datum"] == "2026-10-13"
    assert (row["giesswagen"], row["giesswagen_spoken"]) == (4, "Wagen 4")
    assert row["zweck"] == "Gießen"
    assert row["durchgaenge"] == 2
    assert row["geschwindigkeit"] == "40"


def test_a_plant_protection_record_writes_one_row_per_product(
    domain: Domain, known: Database
) -> None:
    """ "Wagen 2, Previcur 0,15 Prozent gegen Pythium, Stufe 1." plus a second
    product, to show the header is shared and the German decimal survives."""
    record_type = domain.record_type("pflanzenschutz")
    draft = Draft(
        record_type=record_type,
        values={
            "giesswagen": "Wagen 2",
            "schaderreger": "Pythium",
            "geschwindigkeit": "1",
        },
        items=[
            {"pflanzenschutzmittel": "Previcur", "menge": "0,15 %"},
            {"pflanzenschutzmittel": "Zweites Mittel", "menge": "2 ml/L"},
        ],
    )
    draft.apply_defaults(today=TODAY)
    draft.match_names(known.entries)
    assert draft.missing_required() == []
    assert draft.validate() == []

    known.insert_rows(record_type, draft.rows())
    rows = {
        row["pflanzenschutzmittel_spoken"]: row for row in known.fetch_all(record_type)
    }
    assert set(rows) == {"Previcur", "Zweites Mittel"}
    assert rows["Previcur"]["pflanzenschutzmittel"] == 1
    assert (rows["Previcur"]["menge"], rows["Previcur"]["menge_unit"]) == ("0.15", "%")
    assert all(row["giesswagen"] == 2 for row in rows.values())


def test_a_product_without_an_amount_is_asked_about(
    domain: Domain, known: Database
) -> None:
    draft = Draft(
        record_type=domain.record_type("pflanzenschutz"),
        values={"giesswagen": "Wagen 2"},
        items=[{"pflanzenschutzmittel": "Previcur"}],
    )
    draft.apply_defaults(today=TODAY)
    draft.match_names(known.entries)
    assert draft.missing_required() == ["menge"]


def test_fertilisation_stores_the_ec_value_with_its_unit(
    domain: Domain, known: Database
) -> None:
    """ "Wagen 1 mit Stammlösung A gedüngt, EC 1,8, zweimal drüber." """
    record_type = domain.record_type("duengung")
    draft = Draft(
        record_type=record_type,
        values={
            "giesswagen": "Wagen 1",
            "duengemittel": "Stammlösung A",
            "ec": "1,8",
            "durchgaenge": 2,
        },
    )
    draft.apply_defaults(today=TODAY)
    draft.match_names(known.entries)
    assert draft.validate() == []

    known.insert_rows(record_type, draft.rows())
    (row,) = known.fetch_all(record_type)
    assert (row["ec"], row["ec_unit"]) == ("1.8", "mS/cm")
    assert (row["duengemittel"], row["duengemittel_spoken"]) == (1, "Stammlösung A")


def test_irrigation_needs_a_speed_or_a_water_rate(
    domain: Domain, known: Database
) -> None:
    """ "Wagen 4 gegossen." names a cart and nothing about how."""
    record_type = domain.record_type("bewaesserung")
    draft = Draft(record_type=record_type, values={"giesswagen": "Wagen 4"})
    draft.apply_defaults(today=TODAY)
    draft.match_names(known.entries)
    assert draft.missing_required() == ["geschwindigkeit", "wassermenge"]
    (question,) = questions_for(record_type, draft.missing_required())
    assert question.text == "Welche Geschwindigkeit oder welche Wassermenge?"

    draft.values["wassermenge"] = "2 L/m²"
    assert draft.missing_required() == []


def test_fertilisation_needs_an_ec_value_or_a_concentration(
    domain: Domain, known: Database
) -> None:
    record_type = domain.record_type("duengung")
    draft = Draft(
        record_type=record_type,
        values={"giesswagen": "Wagen 1", "duengemittel": "Lösung A"},  # an alias
    )
    draft.apply_defaults(today=TODAY)
    draft.match_names(known.entries)
    assert draft.missing_required() == ["ec", "konzentration"]

    draft.values["konzentration"] = "2 g/L"
    assert draft.missing_required() == []
    assert draft.validate() == []


def test_a_count_without_its_unit_is_asked_for_the_unit(domain: Domain) -> None:
    """ "Basilikum Genovese ausgesät, 40, unter Wagen 5." — forty of what?"""
    record_type = domain.record_type("pflanzung")
    draft = Draft(
        record_type=record_type,
        values={"giesswagen": "Wagen 5", "sorte": "Basilikum Genovese", "menge": "40"},
    )
    draft.apply_defaults(today=TODAY)
    assert draft.awaiting_unit() == ["menge"]
    (question,) = questions_for(record_type, ["menge"], draft.awaiting_unit())
    assert question.field_name == "menge"
    assert question.text.endswith("(Platten | Töpfe | Pflanzen)")


def test_cleared_is_a_yes_or_no_column(domain: Domain, known: Database) -> None:
    """ "Wagen 2 abgeräumt, 300 Töpfe an den Großmarkt." """
    record_type = domain.record_type("ernte_verkauf")
    draft = Draft(
        record_type=record_type,
        values={
            "giesswagen": "Wagen 2",
            "menge": "300 Töpfe",
            "kunde": "Großmarkt",
            "abgeraeumt": True,
        },
    )
    draft.apply_defaults(today=TODAY)
    draft.match_names(known.entries)
    assert draft.validate() == []

    known.insert_rows(record_type, draft.rows())
    (row,) = known.fetch_all(record_type)
    assert row["abgeraeumt"] == 1
    assert (row["menge"], row["menge_unit"]) == ("300", "Töpfe")


# --- the scoring rules beside it -------------------------------------------


def test_every_declared_unit_is_known_to_the_shipped_rules(
    domain: Domain, rules: Rules
) -> None:
    unknown = [
        f"{rt.id}.{f.name} ({f.unit})"
        for rt in domain.record_types
        for f in rt.all_fields
        if f.unit and rules.canonical_unit(f.unit) is None
    ]
    assert not unknown, f"units missing from config/eval.yaml: {unknown}"


def test_the_shipped_rules_name_only_fields_that_exist(
    domain: Domain, rules: Rules
) -> None:
    declared = {
        f"{rt.id}.{f.name}" for rt in domain.record_types for f in rt.all_fields
    }
    names = {f.name for rt in domain.record_types for f in rt.all_fields}

    grouped = {path for group in rules.report_groups.values() for path in group.fields}
    assert grouped <= declared, f"unknown report-group fields: {grouped - declared}"

    exact = {path.removeprefix("*.") for path in rules.exact_only}
    assert exact <= names | declared, f"unknown exact_only fields: {exact - names}"
    assert set(rules.enum_lexicon) <= names


# --- one written form for every number and unit ----------------------------


def test_an_inflected_unit_is_recorded_in_the_declared_spelling(
    domain: Domain,
) -> None:
    """ "Zweihundert Töpfen" is a complete answer, not a number without a unit."""
    record_type = domain.record_type("pflanzung")
    decl = record_type.field("menge")
    extracted = extraction_model(record_type).model_validate(
        {"menge": {"value": "200", "unit": "Töpfen"}}
    )
    assert extracted.model_dump()["menge"] == {"value": "200", "unit": "Töpfe"}
    assert not lacks_unit(decl, {"value": "200", "unit": "Töpfen"})
    assert merge_answer(decl, {"value": "20", "unit": None}, "Topf") == {
        "value": "20",
        "unit": "Töpfe",
    }


def test_a_unit_outside_the_field_stays_refused_whatever_its_spelling(
    domain: Domain,
) -> None:
    """Spellings say what a word means; which units a field takes is unchanged."""
    decl = domain.record_type("pflanzenschutz").field("menge")
    assert lacks_unit(decl, {"value": "2", "unit": "Kilo"})  # kg, not kg/ha
    assert not lacks_unit(decl, {"value": "2", "unit": "Kilo pro Hektar"})


def test_a_quantity_is_stored_in_one_form_however_it_was_said(domain: Domain) -> None:
    dose = domain.record_type("pflanzenschutz").field("menge")
    water = domain.record_type("bewaesserung").field("wassermenge")
    assert encode_value(dose, "0,30 Prozent") == {"menge": "0.3", "menge_unit": "%"}
    assert encode_value(dose, {"value": "0.3", "unit": "%"}) == {
        "menge": "0.3",
        "menge_unit": "%",
    }
    assert encode_value(water, "2 Liter pro Quadratmeter") == {
        "wassermenge": "2",
        "wassermenge_unit": "L/m²",
    }


def test_an_empty_object_in_any_field_means_not_said(domain: Domain) -> None:
    """Observed: `{value: null, unit: null}` in a text field after a misheard
    dose. It must cost that field, not the whole utterance."""
    record_type = domain.record_type("duengung")
    extracted = extraction_model(record_type).model_validate(
        {"bemerkung": {"value": None, "unit": None}, "giesswagen": {"name": None}}
    )
    assert extracted.model_dump()["bemerkung"] is None
    assert extracted.model_dump()["giesswagen"] is None


def test_a_value_nobody_said_is_not_kept(domain: Domain) -> None:
    """A category or a yes/no the model filled without its words being said."""
    from s2r.extraction.extractor import ExtractionResult, drop_unsaid

    scouting = domain.record_type("bonitur")
    guessed = ExtractionResult(
        scouting, {"befund": "Blattläuse", "kategorie": "Schädling"}, []
    )
    assert drop_unsaid(scouting, guessed, "Haus vier, Blattläuse, wenig.") == [
        "kategorie"
    ]
    assert guessed.values["kategorie"] is None
    said = ExtractionResult(
        scouting, {"befund": "Mehltau", "kategorie": "Krankheit"}, []
    )
    assert drop_unsaid(scouting, said, "Mehltau gefunden, eine Krankheit.") == []

    harvest = domain.record_type("ernte_verkauf")
    unasked = ExtractionResult(harvest, {"abgeraeumt": False}, [])
    assert drop_unsaid(harvest, unasked, "Dreißig Kilo geerntet.") == ["abgeraeumt"]
    denied = ExtractionResult(harvest, {"abgeraeumt": False}, [])
    assert drop_unsaid(harvest, denied, "Dreißig Kilo, noch nicht abgeräumt.") == []


def _spraying(domain: Domain, dose: str, **shared: object) -> ExtractionResult:
    return ExtractionResult(
        domain.record_type("pflanzenschutz"),
        dict(shared),
        [{"pflanzenschutzmittel": "Cuprozin", "menge": dose}],
    )


@pytest.mark.parametrize(
    ("utterance", "dose", "shared", "kept", "speed", "ambiguous"),
    [
        # Too large for a dose, a speed: moved, and the dose is asked for.
        ("Mit Cuprozin gespritzt, siebzig Prozent.", "70 %", {}, None, 70, False),
        # The speed already holds it: only the dose is emptied.
        (
            "Cuprozin, siebzig Prozent.",
            "70 %",
            {"geschwindigkeit": 70},
            None,
            70,
            False,
        ),
        # A dose and a speed, each fitting only its own field.
        (
            "Cuprozin null Komma vier Prozent, sechzig Prozent.",
            "0,4 %",
            {"geschwindigkeit": 60},
            "0.4",
            60,
            False,
        ),
        # Within the dose range, whatever else was said.
        ("Cuprozin gespritzt, sieben Prozent.", "7 Prozent", {}, "7", None, False),
        # Between the two ranges: neither, so emptied and asked for.
        ("Cuprozin gespritzt, fünfzehn Prozent.", "15 %", {}, None, None, False),
        # Above both: emptied and asked for.
        ("Cuprozin hundertfünfzig Prozent.", "150 %", {}, None, None, False),
        # Other dose units: a real dose is kept, a gross error is not.
        ("SWITCH ein Kilo pro Hektar.", "1 kg/ha", {}, "1", None, False),
        ("SWITCH ein Kilo pro Hektar.", "1000 kg/ha", {}, None, None, False),
        ("Serenade acht Liter pro Hektar.", "8 L/ha", {}, "8", None, False),
        ("Serenade achtzig Liter pro Hektar.", "80 L/ha", {}, None, None, False),
        ("NeemAzal drei Milliliter pro Liter.", "3 ml/L", {}, "3", None, False),
        ("NeemAzal dreißig Milliliter pro Liter.", "30 ml/L", {}, None, None, False),
    ],
)
def test_a_percentage_goes_to_the_field_its_size_fits(
    domain: Domain,
    utterance: str,
    dose: str,
    shared: dict[str, object],
    kept: str | None,
    speed: int | None,
    ambiguous: bool,
) -> None:
    """Dose and speed are both said in %; the declared ranges tell them apart."""
    extraction = _spraying(domain, dose, **shared)
    _, found = place_by_range(extraction.record_type, extraction, utterance)
    menge = extraction.items[0]["menge"]
    if kept is None:
        assert menge is None
    else:
        assert Quantity.model_validate(menge).value == Decimal(kept)
    got = extraction.values.get("geschwindigkeit")
    assert (None if got is None else Decimal(str(got))) == speed
    assert bool(found) == ambiguous


@pytest.mark.parametrize(
    ("record_type_id", "water", "kept", "speed"),
    [
        # The dose copied into the water amount: not a water amount.
        ("pflanzenschutz", "10 %", None, None),
        # A water amount in its own unit, however it was spelled.
        ("pflanzenschutz", "0,1 L/m²", "0.1", None),
        ("pflanzenschutz", "0,1 Liter pro Quadratmeter", "0.1", None),
        # A spelling nobody listed may be the field's own unit: left alone.
        ("pflanzenschutz", "2 Liter je Quadratmeter", "2", None),
        # A speed in % written into the water amount: moved to the speed.
        ("bewaesserung", "40 %", None, 40),
    ],
)
def test_a_value_in_a_unit_its_field_cannot_take_is_not_kept_there(
    domain: Domain,
    record_type_id: str,
    water: str,
    kept: str | None,
    speed: int | None,
) -> None:
    record_type = domain.record_type(record_type_id)
    items = (
        [{"pflanzenschutzmittel": "Serenade", "menge": "10 %"}]
        if record_type.repeat
        else []
    )
    extraction = ExtractionResult(record_type, {"wassermenge": water}, items)
    place_by_range(record_type, extraction, "")
    got = extraction.values["wassermenge"]
    assert (None if got is None else Quantity.model_validate(got).value) == (
        None if kept is None else Decimal(kept)
    )
    moved = extraction.values.get("geschwindigkeit")
    assert (None if moved is None else Decimal(str(moved))) == speed
    for item in extraction.items:
        assert Quantity.model_validate(item["menge"]).value == 10
