"""Turn declarations into Pydantic models at runtime.

Two models are generated per record type, and the split matters:

* the **extraction model** makes every field optional, because the model's job
  is to report what was *said*. A missing value is a fact about the utterance,
  not an error.
* the **record model** enforces `required`, and is what a row must satisfy
  before it is written.

Keeping them apart is what lets the clarification loop exist at all: the gap
between the two is exactly the set of questions to ask. It also keeps the
language model out of the business of applying defaults -- a model that invents
a default cannot be distinguished from one that misheard a real value.

Field `description`s from the declaration are attached to the generated model,
so they travel into the JSON schema the model is prompted with. Per-field
extraction guidance therefore needs no hand-written prompt text.
"""

from __future__ import annotations

import datetime as dt
import json
import logging
from collections.abc import Sequence
from decimal import Decimal
from typing import Annotated, Any, Literal

from pydantic import (
    AfterValidator,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    ValidationError,
    create_model,
    model_validator,
)

from s2r.schema.domain import UNCLEAR_FIELD, FieldDecl, OneOfDecl, RecordTypeDecl
from s2r.schema.values import (
    SPOKEN_DATE_PARTS,
    Quantity,
    Reference,
    permitted_unit,
    resolve_spoken_date,
)

log = logging.getLogger(__name__)

_SCALARS: dict[str, type] = {
    "string": str,
    "integer": int,
    "decimal": Decimal,
    "date": dt.date,
    "quantity": Quantity,
    "string_list": list,
    "boolean": bool,
    "reference": str,
}


def python_type(decl: FieldDecl) -> Any:
    """The annotation a declared field maps to in what the model fills in.

    A reference is the words that were spoken; matching them to an entry is
    done in code, and only the record model requires the match.
    """
    if decl.type == "enum":
        values = decl.enum_values or []
        return Literal[tuple(values)]
    if decl.type == "string_list":
        return list[str]
    return _SCALARS[decl.type]


Hints = dict[str, str]
"""Type-keyed suffixes appended to field descriptions in the extraction schema,
in the schema's language: keys ``unit``, ``units``, ``unit_only``, ``quantity``,
``date``, ``string_list``, ``boolean``, ``repeat``. Supplied by the caller from
``prompts/messages/<language>.yaml`` so that no language-specific text lives
here."""


def _describe(decl: FieldDecl, hints: Hints, *, unit_only: bool = False) -> str:
    """Prompt-facing description of a field, assembled from its declaration."""
    parts: list[str] = [decl.description or decl.label]
    units = ", ".join(decl.units or [])
    if unit_only:
        if "unit_only" in hints:
            parts.append(hints["unit_only"].format(units=units))
        return " ".join(p for p in parts if p)
    if decl.unit and "unit" in hints:
        parts.append(hints["unit"].format(unit=decl.unit))
    if decl.units and "units" in hints:
        # Says what a quantity looks like and when its unit may be given, so
        # the general quantity hint would only repeat half of it.
        parts.append(hints["units"].format(units=units))
    elif decl.type in hints:
        parts.append(hints[decl.type])
    return " ".join(p for p in parts if p)


def _with_permitted_unit(decl: FieldDecl) -> Any:
    """A quantity that is only valid in one of the field's permitted units.

    Used for the record model alone. The extraction model stays open, so that
    a unit the speaker really said is reported as said and then asked about,
    not bent by the model into the nearest permitted one.
    """
    units = decl.units or []

    def check(quantity: Quantity) -> Quantity:
        unit = permitted_unit(units, decl.canonical_unit(quantity.unit) or decl.unit)
        if unit is None:
            raise ValueError(f"unit {quantity.unit!r} is not one of {', '.join(units)}")
        return quantity.model_copy(update={"unit": unit})

    return Annotated[Quantity, AfterValidator(check)]


def _canonical_quantity(decl: FieldDecl) -> Any:
    """A quantity whose unit, if the domain knows it by another spelling, is
    held in the spelling that is stored: "Töpfen" and "Topf" become "Töpfe".
    Any other unit is kept as said, so it can still be asked about."""

    def canonical(quantity: Quantity) -> Quantity:
        unit = decl.canonical_unit(quantity.unit)
        if unit == quantity.unit:
            return quantity
        return quantity.model_copy(update={"unit": unit})

    return Annotated[Quantity, AfterValidator(canonical)]


def _unit_or_quantity(decl: FieldDecl) -> Any:
    """What may answer a question for the unit alone: a permitted unit, or the
    whole quantity again if the speaker repeats or corrects the number."""
    units = decl.units or []

    def unwrap(data: Any) -> Any:
        # {"value": null, "unit": "kg"} is the unit alone, said structurally.
        if isinstance(data, dict) and data.get("value") is None and data.get("unit"):
            data = data["unit"]
        if isinstance(data, str):
            return permitted_unit(units, decl.canonical_unit(data)) or data
        return data

    return Annotated[
        _canonical_quantity(decl) | Literal[tuple(units)], BeforeValidator(unwrap)
    ]


def _nothing_to_none(data: Any) -> Any:
    """An object whose every key is empty, read as no value at all.

    Shown a structured type, a small model sometimes writes "not said" as
    `{"value": null, "unit": null}` rather than `null` -- observed on a water
    rate nobody mentioned, and on a text field after a misheard dose. Refused,
    the whole extraction fails after its retries; it carries no information,
    so it is read as the null it means.
    """
    if isinstance(data, dict) and data and all(v is None for v in data.values()):
        return None
    return data


_DATE_PART_TYPES: dict[str, Any] = {
    "days_ago": int,
    "weekday": str,
    "last_week": bool,
    "day": int,
    "month": int,
    "year": int,
    "vague": bool,
}


def _spoken_date_model(hints: Hints) -> type[BaseModel]:
    """The parts of a date as said; computed into a date by `resolve_dates`."""
    key = ("_spoken_date", True, json.dumps(hints, sort_keys=True))
    cached = _CACHE.get(key)
    if cached is not None:
        return cached
    definitions = {
        part: (
            Annotated[
                _DATE_PART_TYPES[part] | None,
                Field(description=hints.get(f"date_{part}", "")),
            ],
            None,
        )
        for part in SPOKEN_DATE_PARTS
    }
    built = _create("SpokenDate", definitions, _SpokenDateBase)
    _CACHE[key] = built
    return built


def _field_definitions(
    decls: list[FieldDecl],
    *,
    optional: bool,
    hints: Hints,
    unit_only: Sequence[str] = (),
) -> dict[str, tuple[Any, Any]]:
    definitions: dict[str, tuple[Any, Any]] = {}
    for decl in decls:
        annotation = python_type(decl)
        description = _describe(decl, hints, unit_only=decl.name in unit_only)
        if decl.name in unit_only:
            annotation = _unit_or_quantity(decl)
        elif decl.type == "date" and optional:
            annotation = _spoken_date_model(hints)
        elif decl.units and not optional:
            annotation = _with_permitted_unit(decl)
        elif decl.type == "quantity":
            annotation = _canonical_quantity(decl)
        elif decl.type == "reference" and not optional:
            annotation = Reference
        if optional and decl.type in ("quantity", "date"):
            definitions[decl.name] = (
                Annotated[
                    annotation | None,
                    BeforeValidator(_nothing_to_none),
                    Field(description=description),
                ],
                None,
            )
        elif optional or not decl.required:
            # An empty object means "not said" for any field, not only for a
            # quantity: refused, it would cost the whole utterance, not one field.
            definitions[decl.name] = (
                Annotated[
                    annotation | None,
                    BeforeValidator(_nothing_to_none),
                    Field(description=description),
                ],
                None,
            )
        else:
            definitions[decl.name] = (
                Annotated[annotation, Field(description=description)],
                ...,
            )
    return definitions


class _ExtractionBase(BaseModel):
    """Base for models the language model fills in.

    `extra="ignore"`, deliberately. Qwen will occasionally invent a key —
    observed fusing two fields into `aufwandmenge_oder_konzentration` when their
    descriptions referred to each other. Under `extra="forbid"` that one stray
    key fails validation and the whole extraction is lost, including the fields
    it got right. An undeclared key is noise to discard, not a reason to throw
    away good values; the fields that matter are still validated by type, and
    anything genuinely missing is caught by the clarification loop.
    """

    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    @model_validator(mode="before")
    @classmethod
    def _unwrap_schema_echo(cls, data: Any) -> Any:
        """Accept an answer the model wrapped in the schema's own structure.

        Shown a JSON schema, a small model sometimes answers
        `{"properties": {"field": value}}` — observed on short clarification
        answers, with the value itself correct. Under `extra="ignore"` the
        wrapper is an unknown key, so every field silently came back empty and
        the speaker was asked the same question again. Unwrapping is safe only
        when nothing declared sits beside the wrapper and no field is itself
        called `properties`.
        """
        key = "properties"
        if (
            isinstance(data, dict)
            and key not in cls.model_fields
            and isinstance(data.get(key), dict)
            and not set(data) & set(cls.model_fields)
        ):
            log.warning("Model wrapped its answer in %r; unwrapping", key)
            return data[key]
        return data


class _SpokenDateBase(_ExtractionBase):
    """A date given as a calendar date is read as its parts."""

    @model_validator(mode="before")
    @classmethod
    def _from_calendar_date(cls, data: Any) -> Any:
        if isinstance(data, str):
            try:
                data = dt.date.fromisoformat(data.strip())
            except ValueError:
                return data
        if isinstance(data, dt.date):
            return {"day": data.day, "month": data.month, "year": data.year}
        return data


class _RecordBase(BaseModel):
    """Base for models a row must satisfy. Strict: nothing undeclared is stored."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)


def _create(
    name: str,
    definitions: dict[str, tuple[Any, Any]],
    base: type[BaseModel],
) -> type[BaseModel]:
    """Thin wrapper around `create_model`.

    Generating models at runtime costs type-checker visibility, and this is
    where that cost is paid. `create_model` is dynamically typed by nature, so
    the ignore is confined to this one call rather than scattered.
    """
    model: type[BaseModel] = create_model(  # type: ignore[call-overload]
        name, __base__=base, **definitions
    )
    return model


# Generated classes are cached so that a record type maps to one stable class
# for the life of the process: Pydantic AI derives a JSON schema per class, and
# rebuilding on every call would redo that work and break identity comparisons.
# Declarations are Pydantic models and therefore unhashable, so the cache is
# keyed on the serialised declaration rather than on the object.
_CACHE: dict[tuple[str, bool, str], type[BaseModel]] = {}


def _cache_key(record_type: RecordTypeDecl, tag: str, hints: Hints) -> str:
    return f"{tag}|{record_type.model_dump_json()}|{json.dumps(hints, sort_keys=True)}"


def _build(
    record_type: RecordTypeDecl, optional: bool, hints: Hints
) -> type[BaseModel]:
    key = (record_type.id, optional, _cache_key(record_type, "full", hints))
    cached = _CACHE.get(key)
    if cached is not None:
        return cached
    built = _build_uncached(record_type, optional, hints)
    _CACHE[key] = built
    return built


def _build_uncached(
    record_type: RecordTypeDecl, optional: bool, hints: Hints
) -> type[BaseModel]:
    base = _ExtractionBase if optional else _RecordBase
    suffix = "Extraction" if optional else "Record"
    name = "".join(part.title() for part in record_type.id.split("_")) + suffix

    definitions = _field_definitions(record_type.fields, optional=optional, hints=hints)

    if record_type.repeat is not None:
        item_name = (
            "".join(part.title() for part in record_type.repeat.name.split("_"))
            + "Item"
            + suffix
        )
        item_model = _create(
            item_name,
            _field_definitions(
                record_type.repeat.fields, optional=optional, hints=hints
            ),
            base,
        )
        repeat_text = hints.get("repeat", "{label}").format(
            label=record_type.repeat.label
        )
        definitions[record_type.repeat.name] = (
            Annotated[
                list[item_model],  # type: ignore[valid-type]
                Field(description=repeat_text),
            ],
            Field(default_factory=list),
        )

    if optional and record_type.fields:
        # A vague mention ("last week") is neither a value nor silence. Without
        # a way to say so, the model can only guess a value or leave the field
        # empty, and an empty field with a default is filled and never asked.
        names = tuple(decl.name for decl in record_type.fields)
        definitions[UNCLEAR_FIELD] = (
            Annotated[
                list[Literal[names]],  # type: ignore[valid-type]
                Field(description=hints.get("unclear", "")),
            ],
            Field(default_factory=list),
        )

    return _create(name, definitions, base)


def extraction_model(
    record_type: RecordTypeDecl, hints: Hints | None = None
) -> type[BaseModel]:
    """Model the language model fills in. Every field optional."""
    return _build(record_type, True, hints or {})


def record_model(record_type: RecordTypeDecl) -> type[BaseModel]:
    """Model a row must satisfy to be written. `required` enforced."""
    return _build(record_type, False, {})


def subset_extraction_model(
    record_type: RecordTypeDecl,
    field_names: list[str],
    hints: Hints | None = None,
    unit_only: Sequence[str] = (),
) -> type[BaseModel]:
    """An extraction model over just `field_names`.

    Used by the clarification loop. Asking the model for only the fields still
    outstanding keeps the schema small and, more importantly, stops it
    re-reporting values it already gave — a follow-up utterance is short and
    contains no evidence for anything else.

    Fields in `unit_only` already have their number; for those the model is
    asked for the unit, and may return it alone.
    """
    decls = [record_type.field(name) for name in field_names]
    hints = hints or {}
    wanted = sorted(set(unit_only) & set(field_names))
    key = (
        f"{record_type.id}:subset:{','.join(field_names)}:units:{','.join(wanted)}",
        True,
        _cache_key(record_type, "subset", hints),
    )
    cached = _CACHE.get(key)
    if cached is not None:
        return cached

    stem = "".join(part.title() for part in record_type.id.split("_"))
    built = _create(
        f"{stem}PartialExtraction",
        _field_definitions(decls, optional=True, hints=hints, unit_only=wanted),
        _ExtractionBase,
    )
    _CACHE[key] = built
    return built


def resolve_dates(
    decls: Sequence[FieldDecl],
    holder: dict[str, Any],
    today: dt.date,
    weekdays: Sequence[str],
) -> list[str]:
    """Turn the date parts in `holder` into ISO dates. Returns the vague ones.

    A date with nothing in it was not said and becomes null. One whose parts
    name no single day ("last week" alone) also becomes null, and its name is
    returned, so that it is asked about rather than defaulted.
    """
    vague: list[str] = []
    for decl in decls:
        spoken = holder.get(decl.name)
        if decl.type != "date" or not isinstance(spoken, dict):
            continue
        if all(value in (None, False) for value in spoken.values()):
            holder[decl.name] = None
            continue
        when = resolve_spoken_date(spoken, today, weekdays)
        holder[decl.name] = None if when is None else when.isoformat()
        if when is None:
            vague.append(decl.name)
    return vague


def resolve_default(decl: FieldDecl, *, today: dt.date | None = None) -> Any:
    """Resolve a declared default to a value, or None if there is none."""
    if decl.default is None:
        return None
    if decl.default == "today":
        return (today or dt.date.today()).isoformat()
    return decl.default


def lacks_unit(decl: FieldDecl, value: Any) -> bool:
    """Whether a quantity was given as a number whose unit is still wanted.

    True when the field permits a list of units and the value's unit is missing
    or not among them. A blank value is not "lacking a unit": it is absent, and
    whether that matters is a question of `required`.
    """
    if decl.type != "quantity" or not decl.units or is_blank(value):
        return False
    try:
        quantity = Quantity.model_validate(value)
    except ValidationError:
        return False  # unreadable altogether; the record model reports that
    unit = decl.canonical_unit(quantity.unit) or decl.unit
    return permitted_unit(decl.units, unit) is None


def unresolved(decl: FieldDecl, value: Any) -> bool:
    """Whether a name was given that matches no entry, or several, of its list.

    Like a number without its unit: something was said, and it is not yet an
    answer the record can hold.
    """
    return (
        decl.type == "reference"
        and not is_blank(value)
        and not (isinstance(value, dict) and "id" in value)
    )


def with_unit(value: Any, unit: str) -> dict[str, Any]:
    """The quantity `value` carrying `unit` in place of whatever it had."""
    quantity = Quantity.model_validate(value)
    return quantity.model_copy(update={"unit": unit}).model_dump()


def merge_answer(decl: FieldDecl, current: Any, answer: Any) -> Any:
    """Combine a clarification answer with what the field already holds.

    The one case that is not a plain replacement: the answer is a unit on its
    own. It completes a number that is waiting for one, and is otherwise not an
    answer to anything.
    """
    if isinstance(answer, str) and decl.type == "quantity" and decl.units:
        unit = permitted_unit(decl.units, decl.canonical_unit(answer))
        if unit is not None:
            return with_unit(current, unit) if lacks_unit(decl, current) else current
    return answer


def strict_value(decl: FieldDecl, value: Any) -> Any:
    """`value` as the record model will accept it, in the form extraction reports.

    For a value entered by hand. It is held to the rules a row must satisfy to
    be written — type, permitted values, permitted units — so a refusal reaches
    the speaker while they are looking at the field rather than when they save.
    A blank value clears the field. Raises ValueError if the record model would
    refuse the value.
    """
    if is_blank(value):
        return None
    model = _create(
        "".join(part.title() for part in decl.name.split("_")) + "Value",
        _field_definitions([decl], optional=False, hints={}),
        _RecordBase,
    )
    try:
        checked = model.model_validate({decl.name: value})
    except ValidationError as exc:
        raise ValueError(f"{decl.name}: {exc.errors()[0]['msg']}") from exc
    return checked.model_dump()[decl.name]


def unmet_one_of(
    record_type: RecordTypeDecl, values: dict[str, Any]
) -> list[OneOfDecl]:
    """The one-of sets of which no field has been filled."""
    return [
        group
        for group in record_type.require_one_of
        if all(is_blank(values.get(name)) for name in group.fields)
    ]


def is_blank(value: Any) -> bool:
    """Whether a value counts as absent for clarification purposes.

    An empty string and an empty list are absences, not answers; `0` and
    `False` are answers and must survive.
    """
    if value is None:
        return True
    if isinstance(value, str):
        return not value.strip()
    if isinstance(value, list | dict):
        return len(value) == 0
    return False
