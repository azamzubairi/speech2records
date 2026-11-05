"""Master-data tables: declared in the schema, created and guarded by the database.

Rows of a master-data table are typed in by hand, so no validated write path
stands in front of them. These tests pin that the declared rules — required,
unique, permitted values, references — reach the table itself, and that
declaring master data changes nothing about what is routed or extracted.

The declaration used here is deliberately not the shipped one: the mechanism is
generic, and a test that only passed for horticulture would not show that.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from s2r.persistence import Database, create_master_table_sql, master_columns
from s2r.schema import Domain, MasterFieldDecl, MasterTableDecl

ROOMS: dict[str, Any] = {
    "id": "rooms",
    "fields": [
        {"name": "name", "required": True, "unique": True},
        {"name": "area_m2", "type": "decimal", "required": True},
    ],
}

MACHINES: dict[str, Any] = {
    "id": "machines",
    "fields": [
        {"name": "name", "required": True, "unique": True},
        {"name": "spoken_names", "type": "string_list"},
        {"name": "room", "type": "reference", "references": "rooms", "required": True},
        {
            "name": "drive",
            "type": "enum",
            "enum_values": ["belt", "direct"],
            "required": True,
        },
        {"name": "speeds", "type": "decimal_list"},
        {
            "name": "state",
            "type": "enum",
            "enum_values": ["in use", "retired"],
            "required": True,
            "default": "in use",
        },
    ],
}


def _domain(*master_data: dict[str, Any]) -> Domain:
    return Domain.model_validate(
        {
            "name": "workshop",
            "version": "1",
            "language": "en",
            "record_types": [
                {
                    "id": "repair",
                    "label": "Repair",
                    "description": "A repair carried out on a machine.",
                    "fields": [{"name": "note", "label": "Note"}],
                }
            ],
            "master_data": list(master_data),
        }
    )


@pytest.fixture
def path(tmp_path: Path) -> Path:
    database = Database(tmp_path / "records.db", _domain(ROOMS, MACHINES))
    database.close()
    return tmp_path / "records.db"


@pytest.fixture
def by_hand(path: Path) -> Iterator[sqlite3.Connection]:
    """A connection of the kind a person maintaining the lists would open."""
    connection = sqlite3.connect(path)
    connection.execute("PRAGMA foreign_keys = ON")
    connection.execute("INSERT INTO rooms (name, area_m2) VALUES ('Hall 1', '120.5')")
    connection.commit()
    yield connection
    connection.close()


# --- declaration ---------------------------------------------------------


def test_master_data_is_neither_routed_nor_extracted() -> None:
    domain = _domain(ROOMS, MACHINES)
    assert domain.record_type_ids == ["repair"]
    assert [table.id for table in domain.master_data] == ["rooms", "machines"]


def test_a_schema_without_master_data_is_unchanged() -> None:
    assert _domain().master_data == []


@pytest.mark.parametrize(
    "field",
    [
        {"name": "x", "type": "enum"},
        {"name": "x", "type": "string", "enum_values": ["a"]},
        {"name": "x", "type": "reference"},
        {"name": "x", "type": "string", "references": "rooms"},
        {"name": "x", "type": "enum", "enum_values": ["a", "b"], "default": "c"},
        {"name": "Not Snake Case"},
    ],
)
def test_an_inconsistent_field_is_rejected(field: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        MasterFieldDecl.model_validate(field)


def test_a_table_needs_fields_with_distinct_names() -> None:
    with pytest.raises(ValidationError):
        MasterTableDecl.model_validate({"id": "rooms", "fields": []})
    with pytest.raises(ValidationError):
        MasterTableDecl.model_validate(
            {"id": "rooms", "fields": [{"name": "name"}, {"name": "name"}]}
        )


def test_a_reference_must_point_at_a_declared_table() -> None:
    with pytest.raises(ValidationError, match="not a declared master-data table"):
        _domain(MACHINES)  # `rooms` is missing


def test_a_master_table_may_not_take_a_record_types_name() -> None:
    with pytest.raises(ValidationError, match="already declared"):
        _domain({"id": "repair", "fields": [{"name": "name"}]})
    with pytest.raises(ValidationError, match="already declared"):
        _domain(ROOMS, ROOMS)


# --- tables --------------------------------------------------------------


def test_tables_are_created_empty_beside_the_record_tables(path: Path) -> None:
    connection = sqlite3.connect(path)
    tables = {
        name
        for (name,) in connection.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table'"
        )
    }
    assert tables == {"repair", "rooms", "machines"}
    assert connection.execute("SELECT COUNT(*) FROM machines").fetchone() == (0,)
    connection.close()


def test_every_master_table_carries_its_own_bookkeeping() -> None:
    table = _domain(ROOMS).master_data[0]
    names = [name for name, _ in master_columns(table)]
    assert names == ["_id", "_created_at", "name", "area_m2"]


def test_a_complete_row_is_accepted(by_hand: sqlite3.Connection) -> None:
    by_hand.execute(
        "INSERT INTO machines (name, spoken_names, room, drive, speeds) VALUES "
        "('Lathe 3', '[\"lathe three\", \"the big lathe\"]', 1, 'belt', '[1.5, 3]')"
    )
    row_id, created_at, state = by_hand.execute(
        "SELECT _id, _created_at, state FROM machines"
    ).fetchone()
    assert row_id == 1
    assert created_at  # filled in by the database, not by the person typing
    assert state == "in use"  # the declared default


def test_a_spoken_name_finds_its_entry(by_hand: sqlite3.Connection) -> None:
    by_hand.execute(
        "INSERT INTO machines (name, spoken_names, room, drive) "
        "VALUES ('Lathe 3', '[\"lathe three\", \"the big lathe\"]', 1, 'belt')"
    )
    found = by_hand.execute(
        "SELECT m.name FROM machines m, json_each(m.spoken_names) s WHERE s.value = ?",
        ("the big lathe",),
    ).fetchall()
    assert found == [("Lathe 3",)]


@pytest.mark.parametrize(
    ("label", "statement"),
    [
        ("required", "INSERT INTO rooms (name) VALUES ('Hall 2')"),
        ("unique", "INSERT INTO rooms (name, area_m2) VALUES ('Hall 1', '80')"),
        (
            "permitted value",
            "INSERT INTO machines (name, room, drive) VALUES ('M', 1, 'steam')",
        ),
        (
            "reference",
            "INSERT INTO machines (name, room, drive) VALUES ('M', 99, 'belt')",
        ),
        (
            "well-formed list",
            "INSERT INTO machines (name, spoken_names, room, drive) "
            "VALUES ('M', '[lathe', 1, 'belt')",
        ),
    ],
)
def test_the_database_refuses_a_row_that_breaks_a_declared_rule(
    by_hand: sqlite3.Connection, label: str, statement: str
) -> None:
    with pytest.raises(sqlite3.IntegrityError):
        by_hand.execute(statement)


def test_reopening_the_database_leaves_hand_entered_rows_alone(
    path: Path, by_hand: sqlite3.Connection
) -> None:
    Database(path, _domain(ROOMS, MACHINES)).close()
    assert by_hand.execute("SELECT name, area_m2 FROM rooms").fetchall() == [
        ("Hall 1", "120.5")
    ]


def test_a_quote_in_a_permitted_value_cannot_break_the_table() -> None:
    table = MasterTableDecl.model_validate(
        {
            "id": "owners",
            "fields": [{"name": "kind", "type": "enum", "enum_values": ["O'Neill"]}],
        }
    )
    connection = sqlite3.connect(":memory:")
    connection.execute(create_master_table_sql(table))
    connection.execute("INSERT INTO owners (kind) VALUES ('O''Neill')")
    assert connection.execute("SELECT kind FROM owners").fetchone() == ("O'Neill",)
    connection.close()
