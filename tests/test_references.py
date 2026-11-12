"""Names that must come from a master-data list.

A cart, product or fertilizer counts only if what was said names exactly one
entry of its list. These tests run against a small schema declared here and a
temporary database holding test entries; the shipped database is never touched.
"""

from __future__ import annotations

import datetime as dt
import json
import sqlite3
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from s2r.config import Settings
from s2r.eval.gold import GoldFile, validate_gold
from s2r.extraction import ExtractionResult
from s2r.persistence import Database
from s2r.prompts import Prompts, load_prompts
from s2r.render import format_value
from s2r.routing import RoutingResult
from s2r.schema import (
    Domain,
    Entry,
    FieldDecl,
    MasterFieldDecl,
    MasterTableDecl,
    RecordTypeDecl,
    RepeatDecl,
    extraction_model,
    fold,
    match_entry,
    record_model,
)
from s2r.state import Session


def _list(table_id: str) -> MasterTableDecl:
    return MasterTableDecl(
        id=table_id,
        fields=[
            MasterFieldDecl(
                name="name", type="string", required=True, unique=True, matched=True
            ),
            MasterFieldDecl(name="aliase", type="string_list", matched=True),
        ],
    )


def _reference(name: str, label: str, table_id: str, question: str) -> FieldDecl:
    return FieldDecl(
        name=name,
        label=label,
        type="reference",
        references=table_id,
        required=True,
        clarify=question,
    )


KONTROLLE = RecordTypeDecl(
    id="kontrolle",
    label="Kontrolle",
    description="Ein Befund an einem Wagen.",
    fields=[
        _reference("wagen", "Wagen", "wagen_liste", "Welcher Wagen?"),
        FieldDecl(name="befund", label="Befund", type="string", required=True),
    ],
)
EINSATZ = RecordTypeDecl(
    id="einsatz",
    label="Einsatz",
    description="Mittel, an einem Wagen ausgebracht.",
    fields=[_reference("wagen", "Wagen", "wagen_liste", "Welcher Wagen?")],
    repeat=RepeatDecl(
        name="mittel",
        label="Mittel",
        fields=[_reference("produkt", "Produkt", "mittel_liste", "Welches Mittel?")],
    ),
)
DOMAIN = Domain(
    name="betrieb",
    version="1",
    language="de",
    record_types=[KONTROLLE, EINSATZ],
    master_data=[_list("wagen_liste"), _list("mittel_liste")],
)

CARTS = [
    ("Wagen 1", ["Wagen eins"]),
    ("Wagen 2", ["Wagen zwei", "der große Wagen"]),
    ("Wagen 3", None),
]
PRODUCTS = [("Previcur", ["Previkur"]), ("Ortiva", None)]


def _enter(database: Database, table_id: str, rows: Sequence[tuple[str, Any]]) -> None:
    """Type rows into a master-data table, as the holding would by hand."""
    connection = sqlite3.connect(database.path)
    connection.executemany(
        f"INSERT INTO {table_id} (name, aliase) VALUES (?, ?)",
        [(name, json.dumps(aliases) if aliases else None) for name, aliases in rows],
    )
    connection.commit()
    connection.close()


@pytest.fixture
def database(tmp_path: Path) -> Database:
    database = Database(tmp_path / "records.db", DOMAIN)
    _enter(database, "wagen_liste", CARTS)
    _enter(database, "mittel_liste", PRODUCTS)
    return database


@pytest.fixture(scope="module")
def prompts() -> Prompts:
    return load_prompts(Settings(), DOMAIN)


class StubRouter:
    def __init__(self, record_type: RecordTypeDecl) -> None:
        self.record_type = record_type

    async def route(self, utterance: str) -> RoutingResult:
        return RoutingResult(self.record_type, 1.0, "stub", "routed")


class StubExtractor:
    def __init__(
        self, values: dict[str, Any], items: list[dict[str, Any]] | None = None
    ) -> None:
        self.values = values
        self.items = items or []

    async def extract(
        self,
        utterance: str,
        record_type: RecordTypeDecl,
        *,
        today: dt.date | None = None,
    ) -> ExtractionResult:
        return ExtractionResult(
            record_type, dict(self.values), [dict(item) for item in self.items]
        )


class StubClarifier:
    """Answers each clarification turn with the next prepared answer."""

    def __init__(self, *answers: dict[str, Any]) -> None:
        self.answers = list(answers)

    async def fill(
        self,
        utterance: str,
        record_type: RecordTypeDecl,
        missing: list[str],
        awaiting_unit: Sequence[str] = (),
        *,
        today: dt.date | None = None,
        notes: Mapping[str, str] | None = None,
    ) -> dict[str, Any]:
        answer = self.answers.pop(0) if self.answers else {}
        return {k: v for k, v in answer.items() if k in missing}


def _session(
    database: Database,
    prompts: Prompts,
    record_type: RecordTypeDecl,
    values: dict[str, Any],
    items: list[dict[str, Any]] | None = None,
    *answers: dict[str, Any],
) -> Session:
    return Session(
        Settings(),
        DOMAIN,
        prompts,
        database=database,
        router=StubRouter(record_type),  # type: ignore[arg-type]
        extractor=StubExtractor(values, items),  # type: ignore[arg-type]
        clarifier=StubClarifier(*answers),  # type: ignore[arg-type]
    )


# --------------------------------------------------------------------------
# The declaration


def test_a_reference_must_say_which_list() -> None:
    with pytest.raises(ValidationError, match="requires `references`"):
        FieldDecl(name="wagen", label="Wagen", type="reference")


def test_a_reference_to_an_undeclared_list_is_refused() -> None:
    with pytest.raises(ValidationError, match="not a declared master-data table"):
        Domain(
            name="betrieb",
            version="1",
            language="de",
            record_types=[KONTROLLE],
            master_data=[_list("mittel_liste")],
        )


def test_a_list_must_say_what_speech_is_matched_against() -> None:
    unmatched = MasterTableDecl(
        id="wagen_liste",
        fields=[MasterFieldDecl(name="name", type="string", required=True)],
    )
    with pytest.raises(ValidationError, match="no `matched` string column"):
        Domain(
            name="betrieb",
            version="1",
            language="de",
            record_types=[KONTROLLE],
            master_data=[unmatched],
        )
    with pytest.raises(ValidationError, match="only a string or string_list"):
        MasterFieldDecl(name="flaeche", type="decimal", matched=True)


def test_the_model_reports_words_and_the_record_requires_an_entry() -> None:
    extracted = extraction_model(KONTROLLE).model_validate({"wagen": "Wagen zwei"})
    assert extracted.model_dump()["wagen"] == "Wagen zwei"

    record = record_model(KONTROLLE)
    with pytest.raises(ValidationError):
        record.model_validate({"wagen": "Wagen zwei", "befund": "Blattläuse"})
    matched = {"id": 2, "name": "Wagen 2", "spoken": "Wagen zwei"}
    record.model_validate({"wagen": matched, "befund": "Blattläuse"})


# --------------------------------------------------------------------------
# Matching


ENTRIES = [
    Entry(1, "Wagen 1", (fold("Wagen 1"), fold("Wagen eins"))),
    Entry(2, "Wagen 2", (fold("Wagen 2"), fold("der große Wagen"), fold("Wagen B"))),
    Entry(3, "Wagen 3", (fold("Wagen 3"), fold("Wagen B"))),
]


@pytest.mark.parametrize(
    ("spoken", "entry_id"),
    [
        ("Wagen 2", 2),
        ("  wagen   2. ", 2),
        ("„Wagen eins“", 1),
        ("Der große Wagen", 2),
        ("Wagen 7", None),  # not on the list
        ("Wagen", None),  # part of a name is not the name
        ("Wagen zwo", None),  # close is not the same
        ("Wagen B", None),  # an alias two entries share names neither
    ],
)
def test_a_name_matches_exactly_one_entry_or_none(
    spoken: str, entry_id: int | None
) -> None:
    entry = match_entry(spoken, ENTRIES)
    assert (entry.id if entry else None) == entry_id


def test_the_database_offers_its_rows_as_entries(database: Database) -> None:
    (first, second, third) = database.entries("wagen_liste")
    assert (first.id, first.name) == (1, "Wagen 1")
    assert second.forms == ("wagen 2", "wagen zwei", "der grosse wagen")
    assert third.forms == ("wagen 3",)


# --------------------------------------------------------------------------
# In the conversation


@pytest.mark.anyio
async def test_a_cart_on_the_list_completes_the_record(
    database: Database, prompts: Prompts
) -> None:
    session = _session(
        database, prompts, KONTROLLE, {"wagen": "Wagen zwei", "befund": "Blattläuse"}
    )
    turn = await session.submit("Bei Wagen zwei Blattläuse.")

    assert turn.kind == "confirm"
    assert turn.values["wagen"] == {"id": 2, "name": "Wagen 2", "spoken": "Wagen zwei"}
    assert format_value(turn.values["wagen"]) == "Wagen 2"


@pytest.mark.anyio
async def test_a_cart_not_on_the_list_is_asked_for_with_the_list(
    database: Database, prompts: Prompts
) -> None:
    session = _session(
        database,
        prompts,
        KONTROLLE,
        {"wagen": "Wagen 7", "befund": "Blattläuse"},
        None,
        {"wagen": "Wagen 3"},
    )
    asked = await session.submit("Bei Wagen sieben Blattläuse.")

    assert asked.kind == "question"
    assert asked.pending_fields == ["wagen"]
    assert asked.prompt_text() == "- Welcher Wagen? (Wagen 1 | Wagen 2 | Wagen 3)"
    assert asked.values["wagen"] == "Wagen 7"  # kept as heard, shown as heard

    answered = await session.submit("Wagen drei.")
    assert answered.kind == "confirm"
    assert session.confirm().kind == "complete"
    (row,) = database.fetch_all(KONTROLLE)
    assert (row["wagen"], row["wagen_spoken"]) == (3, "Wagen 3")


@pytest.mark.anyio
async def test_a_cart_added_to_the_list_is_found_at_once(
    database: Database, prompts: Prompts
) -> None:
    """No restart: the list is read again on every turn."""
    session = _session(
        database,
        prompts,
        KONTROLLE,
        {"wagen": "Wagen 7", "befund": "Blattläuse"},
        None,
        {"wagen": "Wagen 7"},
    )
    assert (await session.submit("Bei Wagen sieben Blattläuse.")).kind == "question"

    _enter(database, "wagen_liste", [("Wagen 7", None)])
    turn = await session.submit("Wagen sieben.")

    assert turn.kind == "confirm"
    assert turn.values["wagen"]["name"] == "Wagen 7"


@pytest.mark.anyio
async def test_an_empty_list_says_so(tmp_path: Path, prompts: Prompts) -> None:
    empty = Database(tmp_path / "empty.db", DOMAIN)
    session = _session(
        empty, prompts, KONTROLLE, {"wagen": "Wagen 1", "befund": "Blattläuse"}
    )
    turn = await session.submit("Bei Wagen eins Blattläuse.")

    assert turn.kind == "question"
    note = prompts.message("session.no_entries", label="Wagen")
    assert turn.prompt_text() == f"- Welcher Wagen? {note}"


@pytest.mark.anyio
async def test_each_product_is_matched_in_its_own_item(
    database: Database, prompts: Prompts
) -> None:
    session = _session(
        database,
        prompts,
        EINSATZ,
        {"wagen": "Wagen 1"},
        [{"produkt": "Previkur"}, {"produkt": "Unbekannt"}],
        {"produkt": "Ortiva"},
    )
    asked = await session.submit("Wagen eins, Previkur und Unbekannt.")

    assert asked.pending_fields == ["produkt"]
    assert asked.items[0]["produkt"]["name"] == "Previcur"
    assert asked.items[1]["produkt"] == "Unbekannt"

    # The answer goes to the product that did not match, not over the other.
    answered = await session.submit("Ortiva.")
    assert [item["produkt"]["name"] for item in answered.items] == [
        "Previcur",
        "Ortiva",
    ]
    assert session.confirm().kind == "complete"
    rows = database.fetch_all(EINSATZ)
    assert sorted(row["produkt"] for row in rows) == [1, 2]


@pytest.mark.anyio
async def test_a_name_typed_by_hand_must_be_on_the_list(
    database: Database, prompts: Prompts
) -> None:
    session = _session(
        database, prompts, KONTROLLE, {"wagen": "Wagen 1", "befund": "Blattläuse"}
    )
    await session.submit("Bei Wagen eins Blattläuse.")

    refused = session.correct("wagen", "Wagen 9")
    assert refused.kind == "failed"
    assert "Wagen (Wagen 1 | Wagen 2 | Wagen 3)" in refused.message
    assert session.draft is not None
    assert session.draft.values["wagen"]["id"] == 1

    accepted = session.correct("wagen", "der große wagen")
    assert accepted.kind == "confirm"
    assert accepted.values["wagen"]["id"] == 2
    assert session.confirm().kind == "complete"
    (row,) = database.fetch_all(KONTROLLE)
    assert row["_corrected"] == '["wagen"]'


@pytest.mark.anyio
async def test_an_entry_removed_before_saving_is_not_written(
    database: Database, prompts: Prompts
) -> None:
    session = _session(
        database, prompts, KONTROLLE, {"wagen": "Wagen 3", "befund": "Blattläuse"}
    )
    assert (await session.submit("Bei Wagen drei Blattläuse.")).kind == "confirm"

    connection = sqlite3.connect(database.path)
    connection.execute("DELETE FROM wagen_liste WHERE name = 'Wagen 3'")
    connection.commit()
    connection.close()

    assert session.confirm().kind == "failed"
    assert database.fetch_all(KONTROLLE) == []


def test_the_database_holds_the_record_to_its_list(database: Database) -> None:
    """The link is in the table, not only in the code that writes it."""
    connection = sqlite3.connect(database.path)
    links = {
        (row[3], row[2])
        for row in connection.execute("PRAGMA foreign_key_list(einsatz)")
    }
    assert ("wagen", "wagen_liste") in links
    assert ("produkt", "mittel_liste") in links

    connection.execute("PRAGMA foreign_keys = ON")
    with pytest.raises(sqlite3.IntegrityError):
        connection.execute(
            "INSERT INTO kontrolle (_id, _domain, _domain_version, _written_at, "
            "wagen, befund) VALUES ('x', 'betrieb', '1', 'now', 99, 'Blattläuse')"
        )
    connection.close()


def test_gold_annotates_a_reference_as_the_name() -> None:
    gold = GoldFile.model_validate(
        {
            "meta": {"split": "dev", "schema": "betrieb", "schema_version": "1"},
            "utterances": [
                {
                    "id": "k1",
                    "text": "Bei Wagen zwei Blattläuse.",
                    "record_type": "kontrolle",
                    "spoken_on": "2026-10-22",
                    "values": {"wagen": "Wagen 2", "befund": "Blattläuse"},
                },
                {
                    "id": "k2",
                    "text": "Bei Wagen zwei Blattläuse.",
                    "record_type": "kontrolle",
                    "spoken_on": "2026-10-22",
                    "values": {"wagen": 2, "befund": "Blattläuse"},
                },
            ],
        }
    )
    assert validate_gold([gold], DOMAIN) == ["k2: wagen=2 is not a name"]
