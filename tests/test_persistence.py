"""Schema-derived tables, quantity flattening and provenance.

The flattening test is the one that matters: a `quantity` stays whole everywhere
it is spoken and reasoned about, and splits into value and unit columns only at
the storage boundary. If that split drifts, dosages lose their units silently.
"""

from __future__ import annotations

import threading
from pathlib import Path

import pytest

from s2r.persistence import Database, columns_for, encode_value, table_columns
from s2r.schema import Domain, load_domain


@pytest.fixture(scope="module")
def domain() -> Domain:
    return load_domain("tests/fixtures/schema.yaml")


@pytest.fixture
def database(domain: Domain, tmp_path: Path) -> Database:
    return Database(tmp_path / "records.db", domain)


def test_quantity_becomes_two_columns(domain: Domain) -> None:
    decl = domain.record_type("ernte").field("menge")
    assert [name for name, _ in columns_for(decl)] == ["menge", "menge_unit"]


def test_ernte_menge_and_einheit_round_trip(domain: Domain) -> None:
    """Spoken as one value, stored as the two columns the source schema uses."""
    decl = domain.record_type("ernte").field("menge")
    encoded = encode_value(decl, "400 kg")
    assert encoded == {"menge": "400", "menge_unit": "kg"}


def test_german_decimal_survives_storage(domain: Domain) -> None:
    decl = domain.record_type("pflanzenschutz").field("konzentration")
    assert encode_value(decl, "0,1%") == {
        "konzentration": "0.1",
        "konzentration_unit": "%",
    }


def test_quantity_without_unit_falls_back_to_declared_unit(domain: Domain) -> None:
    """'zwei Liter pro Hektar' heard as bare '2' still stores l/ha."""
    decl = domain.record_type("pflanzenschutz").field("aufwandmenge")
    assert encode_value(decl, "2")["aufwandmenge_unit"] == "l/ha"


def test_string_list_is_stored_as_json(domain: Domain) -> None:
    decl = domain.record_type("pflanzenschutz").field("beete")
    encoded = encode_value(decl, ["Beet 4", "Beet 5"])
    assert encoded["beete"] == '["Beet 4", "Beet 5"]'


def test_every_table_carries_provenance(domain: Domain) -> None:
    names = [name for name, _ in table_columns(domain.record_type("ernte"))]
    for column in ("_id", "_domain", "_domain_version", "_written_at", "_capture_id"):
        assert column in names


def test_write_and_read_back(database: Database, domain: Domain) -> None:
    record_type = domain.record_type("pflanzenschutz")
    ids = database.insert_rows(
        record_type,
        [
            {
                "datum": "2026-09-07",
                "pflanzenschutzmittel": "Previcur",
                "aufwandmenge": "2 l/ha",
                "konzentration": "0,1%",
                "beete": ["Beet 4"],
                "kultur": "Tomaten",
                "wartezeit": "3 Tage",
            }
        ],
        session_id="s1",
        capture_ids=["c1"],
    )
    assert len(ids) == 1

    (row,) = database.fetch_all(record_type)
    assert row["pflanzenschutzmittel"] == "Previcur"
    assert row["konzentration"] == "0.1"
    assert row["konzentration_unit"] == "%"
    assert row["_domain_version"] == domain.version
    assert row["_capture_id"] == "c1"


def test_repeat_group_writes_one_row_per_item(domain: Domain, tmp_path: Path) -> None:
    """One utterance, several rows, shared header copied onto each."""
    from s2r.schema import RecordTypeDecl
    from s2r.state.session import Draft

    record_type = domain.record_type("bewaesserung")
    draft = Draft(record_type=record_type, values={"giesswagen": "Gießwagen 2"})
    assert len(draft.rows()) == 1

    # A record type that does declare a repeat group flattens per item.
    declared = RecordTypeDecl.model_validate(
        {
            "id": "inspection",
            "label": "Inspection",
            "description": "test",
            "fields": [{"name": "mast", "label": "Mast", "type": "string"}],
            "repeat": {
                "name": "eintraege",
                "label": "Einträge",
                "fields": [{"name": "problem", "label": "Problem", "type": "string"}],
            },
        }
    )
    multi = Draft(
        record_type=declared,
        values={"mast": "5"},
        items=[{"problem": "Stromschlaufe"}, {"problem": "Vogelnest"}],
    )
    rows = multi.rows()
    assert len(rows) == 2
    assert all(row["mast"] == "5" for row in rows)
    assert {row["problem"] for row in rows} == {"Stromschlaufe", "Vogelnest"}


def test_migration_adds_new_columns(domain: Domain, tmp_path: Path) -> None:
    """A domain gains a field while rows already exist; nothing is lost."""
    path = tmp_path / "records.db"
    database = Database(path, domain)
    record_type = domain.record_type("ernte")
    database.insert_rows(record_type, [{"kultur_sorte": "Tomaten"}])
    database.close()

    extended = domain.model_copy(deep=True)
    extended.record_type("ernte").fields.append(
        type(record_type.fields[0])(name="neu", label="Neu", type="string")
    )
    reopened = Database(path, extended)
    (row,) = reopened.fetch_all(extended.record_type("ernte"))
    assert row["kultur_sorte"] == "Tomaten"
    assert "neu" in row


def test_database_is_usable_from_a_worker_thread(
    database: Database, domain: Domain
) -> None:
    """The web UI calls in from worker threads, not the thread that opened the file."""
    record_type = domain.record_types[0]
    errors: list[Exception] = []

    def work() -> None:
        try:
            database.fetch_all(record_type)
            database.count(record_type)
        except Exception as exc:
            errors.append(exc)

    thread = threading.Thread(target=work)
    thread.start()
    thread.join()
    assert errors == []
