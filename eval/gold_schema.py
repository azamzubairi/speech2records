"""One gold label per phrase of the synthetic corpus, and the checks it must pass.

A label holds the record a phrase should produce, written the way
`docs/annotation_rules.md` says. Every record is checked against the record
model the pipeline writes rows with, built from `config/schema.yaml`, so a label
the database would refuse is caught here instead of being scored as a system
error.

Only what a label says about itself is checked here. Whether the corpus is
labelled completely, and whether answers agree with their parents, is checked by
`validate_gold.py`, so that a second annotator's file that disagrees with the
first one still loads.
"""

from __future__ import annotations

import datetime as dt
import functools
from pathlib import Path
from typing import Any, Literal, get_args

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from s2r.schema import (
    Domain,
    FieldDecl,
    RecordTypeDecl,
    Reference,
    is_blank,
    load_domain,
    record_model,
    resolve_default,
    unmet_one_of,
)

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = ROOT / "config" / "schema.yaml"
MASTER_DATA = ROOT / "data" / "seed" / "master-data.yaml"

REFERENCE_DATE = dt.date(2026, 11, 4)
"""The day every phrase counts as spoken. The evaluation passes it to the
pipeline as today, so the gold dates hold whichever day it is run."""

Table = Literal[
    "pflanzenschutz",
    "duengung",
    "bewaesserung",
    "bonitur",
    "pflanzung",
    "ernte_verkauf",
]

Record = dict[str, Any]

Reason = Literal["omitted", "unclear", "invalid"]


class MissingField(BaseModel):
    """A required field the phrase leaves without a usable value."""

    model_config = ConfigDict(extra="forbid")

    field: str
    """The field, or an either-or pair written `ec|konzentration`."""

    reason: Reason
    """Not said; said without one value; said but refused by the schema. All
    three lead to a question, but they are different failures to miss."""


class GoldItem(BaseModel):
    """The gold label of one phrase or one answer."""

    model_config = ConfigDict(extra="forbid")

    phrase_id: str
    set: Literal["dev", "test"]
    text: str
    expected_table: Table | None
    """None for a phrase that is not a record."""

    expected_record: Record | None
    """What this utterance says. For a phrase: every declared field, null when
    not said or missing, defaults filled in. For an answer: only the fields the
    answer fills."""

    missing_fields: list[MissingField] = Field(default_factory=list)
    defaulted: list[str] = Field(default_factory=list)
    """Fields filled from the schema's default because they were not said."""

    parent_id: str | None = None
    final_record: Record | None = None
    """Answers only: the complete record once the answer is merged in."""

    difficulty: Literal["easy", "medium", "hard"]
    annotator: str
    notes: str = ""

    @model_validator(mode="after")
    def _valid(self) -> GoldItem:
        problems = check_item(self)
        if problems:
            raise ValueError("; ".join(problems))
        return self


@functools.cache
def domain() -> Domain:
    return load_domain(SCHEMA)


@functools.cache
def master_names() -> dict[str, dict[str, int]]:
    """Each master-data list's entry names, numbered in the order loaded.

    The number only has to be a row id for the record model to accept a
    reference; which row it is, the database decides at run time.
    """
    raw = yaml.safe_load(MASTER_DATA.read_text(encoding="utf-8")) or {}
    return {
        table: {row["name"]: number for number, row in enumerate(rows or [], 1)}
        for table, rows in raw.items()
    }


def check_item(item: GoldItem) -> list[str]:
    if item.expected_table is None:
        return _check_no_record(item)
    record_type = domain().record_type(item.expected_table)
    if item.parent_id is None:
        return _check_phrase(item, record_type)
    return _check_answer(item, record_type)


def gaps(record_type: RecordTypeDecl, record: Record) -> set[str]:
    """Required fields without a value, and either-or pairs with neither."""
    found = {
        decl.name
        for decl in record_type.fields
        if decl.required and is_blank(record.get(decl.name))
    }
    repeat = record_type.repeat
    if repeat is not None:
        for entry in record.get(repeat.name) or []:
            found |= {
                decl.name
                for decl in repeat.fields
                if decl.required and is_blank(entry.get(decl.name))
            }
    found |= {"|".join(group.fields) for group in unmet_one_of(record_type, record)}
    return found


def _check_no_record(item: GoldItem) -> list[str]:
    filled = [
        name
        for name in ("expected_record", "final_record", "missing_fields", "defaulted")
        if getattr(item, name)
    ]
    if filled:
        return [f"has no table, so {', '.join(filled)} must be empty"]
    return []


def _check_phrase(item: GoldItem, record_type: RecordTypeDecl) -> list[str]:
    record = item.expected_record
    if record is None:
        return ["expected_record is missing"]
    problems = _check_values(record_type, record)
    empty = gaps(record_type, record)
    if not empty and not problems:
        problems.extend(_check_whole(record_type, record))
    labelled = {missing.field for missing in item.missing_fields}
    if labelled != empty:
        problems.append(
            f"missing_fields lists {sorted(labelled)}, but the record has no "
            f"value for {sorted(empty)}"
        )
    problems.extend(_check_defaulted(item, record_type, record))
    if item.final_record is not None:
        problems.append("final_record belongs on the answer, not the phrase")
    return problems


def _check_answer(item: GoldItem, record_type: RecordTypeDecl) -> list[str]:
    problems: list[str] = []
    if item.missing_fields or item.defaulted:
        problems.append("an answer lists nothing as missing or defaulted")
    if not item.expected_record:
        problems.append("expected_record should hold what the answer says")
    else:
        problems.extend(_check_values(record_type, item.expected_record, answer=True))
    final = item.final_record
    if final is None:
        return [*problems, "final_record is missing"]
    final_problems = _check_values(record_type, final)
    empty = gaps(record_type, final)
    if empty:
        final_problems.append(f"final_record still has no value for {sorted(empty)}")
    elif not final_problems:
        final_problems.extend(_check_whole(record_type, final))
    return [*problems, *final_problems]


def _check_defaulted(
    item: GoldItem, record_type: RecordTypeDecl, record: Record
) -> list[str]:
    problems: list[str] = []
    for name in item.defaulted:
        try:
            default = resolve_default(record_type.field(name), today=REFERENCE_DATE)
        except KeyError:
            problems.append(f"defaulted names {name!r}, which is not a field")
            continue
        if default is None:
            problems.append(f"{name} is listed as defaulted but has no default")
        elif str(record.get(name)) != str(default):
            problems.append(f"{name} is defaulted, so it is {default!r}")
    return problems


def _check_values(
    record_type: RecordTypeDecl, record: Record, *, answer: bool = False
) -> list[str]:
    """Each value checked on its own against the record model, so that a
    missing field is not reported as an error here."""
    model = record_model(record_type)
    repeat = record_type.repeat
    entry_fields = {decl.name for decl in repeat.fields} if repeat else set()
    problems: list[str] = []
    for name, value in record.items():
        if repeat is not None and name == repeat.name and not answer:
            problems.extend(_check_entries(record_type, model, value))
        elif repeat is not None and name in entry_fields and answer:
            entry_model = _entry_model(model, repeat.name)
            problems.extend(_check_value(record_type, entry_model, name, value))
        else:
            problems.extend(_check_value(record_type, model, name, value))
    return problems


def _check_entries(
    record_type: RecordTypeDecl, model: type[BaseModel], value: Any
) -> list[str]:
    repeat = record_type.repeat
    assert repeat is not None
    if not isinstance(value, list) or not all(isinstance(e, dict) for e in value):
        return [f"{repeat.name} must be a list, one entry per product"]
    entry_model = _entry_model(model, repeat.name)
    return [
        f"{repeat.name}[{number}] {problem}"
        for number, entry in enumerate(value, 1)
        for name, field_value in entry.items()
        for problem in _check_value(record_type, entry_model, name, field_value)
    ]


def _check_value(
    record_type: RecordTypeDecl, model: type[BaseModel], name: str, value: Any
) -> list[str]:
    if name not in model.model_fields:
        return [f"{name!r} is not a field of {record_type.id}"]
    if value is None:
        return []
    try:
        stored = _stored(record_type, name, value)
        model.__pydantic_validator__.validate_assignment(
            model.model_construct(), name, stored
        )
    except ValueError as exc:
        return [f"{name}={value!r}: {_reason(exc)}"]
    return []


def _check_whole(record_type: RecordTypeDecl, record: Record) -> list[str]:
    """The complete record, validated as the database would before writing.
    Only run once every value has passed on its own."""
    try:
        record_model(record_type).model_validate(_as_row(record_type, record))
    except ValidationError as exc:
        return [f"the record model refuses it: {_reason(exc)}"]
    return []


def _as_row(record_type: RecordTypeDecl, record: Record) -> Record:
    repeat = record_type.repeat
    row: Record = {}
    for name, value in record.items():
        if repeat is not None and name == repeat.name:
            row[name] = [
                {key: _stored(record_type, key, v) for key, v in entry.items()}
                for entry in value
            ]
        else:
            row[name] = _stored(record_type, name, value)
    return row


def _stored(record_type: RecordTypeDecl, name: str, value: Any) -> Any:
    if value is None:
        return None
    try:
        decl = record_type.field(name)
    except KeyError:
        return value  # undeclared: the record model refuses it by name
    return _as_stored(decl, value)


def _as_stored(decl: FieldDecl, value: Any) -> Any:
    """A reference is labelled by its entry's name; the row stores the entry."""
    if decl.type != "reference":
        return value
    names = master_names().get(decl.references or "", {})
    if value not in names:
        raise ValueError(f"not the name of an entry in {decl.references}")
    return Reference(id=names[value], name=value, spoken=value)


def _entry_model(model: type[BaseModel], repeat_name: str) -> type[BaseModel]:
    entry: type[BaseModel] = get_args(model.model_fields[repeat_name].annotation)[0]
    return entry


def _reason(exc: ValueError) -> str:
    if isinstance(exc, ValidationError) and exc.errors():
        error = exc.errors()[0]
        where = ".".join(str(part) for part in error["loc"])
        return f"{where}: {error['msg']}" if where else error["msg"]
    return str(exc)
