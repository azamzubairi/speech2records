"""Value types used by generated record models.

These live in the core, not in a domain, because they are properties of a
*type* rather than of a subject area. German decimal-comma handling is the clear
example: growers say "null Komma eins Prozent", and splitting the number from
its unit at extraction time is where dosage errors are introduced. That risk is
the same in a greenhouse and in a power-line inspection log, so it belongs here.
"""

from __future__ import annotations

import datetime as dt
import re
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Any

from pydantic import BaseModel, field_serializer, model_validator

# "0,1%" -> ("0,1", "%");  "2 l/ha" -> ("2", "l/ha");  "5" -> ("5", "")
_VALUE_UNIT = re.compile(r"^\s*([+-]?\d+(?:[.,]\d+)?)\s*(.*?)\s*$")


def parse_decimal(raw: str | int | float | Decimal) -> Decimal:
    """Parse a number that may use a German decimal comma.

    Raises ValueError rather than returning a sentinel: a dosage that cannot be
    parsed must stop the write, not silently become zero.
    """
    if isinstance(raw, Decimal):
        return raw
    if isinstance(raw, int):
        return Decimal(raw)
    if isinstance(raw, float):
        return Decimal(str(raw))

    text = raw.strip().replace(" ", "")
    if not text:
        raise ValueError("empty numeric value")

    # A German thousands separator ("1.234,5") only ever appears alongside a
    # decimal comma, so it is safe to strip dots only in that case.
    if "," in text:
        text = text.replace(".", "").replace(",", ".")

    try:
        return Decimal(text)
    except InvalidOperation as exc:
        raise ValueError(f"not a number: {raw!r}") from exc


class Quantity(BaseModel):
    """A magnitude with an optional unit, kept together as one value.

    Deliberately a first-class type rather than two fields: "zwei Liter pro
    Hektar" is one utterance, and separating value from unit downstream is where
    errors creep in.
    """

    value: Decimal
    unit: str | None = None

    @model_validator(mode="before")
    @classmethod
    def _coerce(cls, data: Any) -> Any:
        """Accept a bare string/number as well as the structured form.

        Models emit all of `"0,1%"`, `2`, and `{"value": 2, "unit": "l/ha"}`
        depending on the utterance, so all three are normalised here rather than
        being fought over in the prompt.
        """
        if isinstance(data, Quantity):
            return data
        if isinstance(data, dict):
            if "value" in data:
                raw_value = data["value"]
                unit = data.get("unit")
                if raw_value is None:
                    # A unit with no number. Say so as a validation error, so
                    # it is retried or dropped like any other unreadable value.
                    raise ValueError("a quantity needs a number")
                # A dict whose value still carries the unit, e.g. {"value": "0,1%"}.
                if isinstance(raw_value, str) and not unit:
                    return cls._split(raw_value)
                if isinstance(raw_value, str):
                    return cls._unit_said_twice(raw_value, unit)
                return {"value": parse_decimal(raw_value), "unit": _clean_unit(unit)}
            return data
        if isinstance(data, str | int | float | Decimal):
            return cls._split(data)
        return data

    @staticmethod
    def _split(raw: str | int | float | Decimal) -> dict[str, Any]:
        if not isinstance(raw, str):
            return {"value": parse_decimal(raw), "unit": None}
        match = _VALUE_UNIT.match(raw)
        if match is None:
            raise ValueError(f"cannot read a quantity from {raw!r}")
        number, unit = match.groups()
        return {"value": parse_decimal(number), "unit": _clean_unit(unit)}

    @classmethod
    def _unit_said_twice(cls, raw: str, unit: Any) -> dict[str, Any]:
        """`{"value": "7%", "unit": "%"}`: the unit in the number and beside it.

        One value, written twice, is accepted. Two different units for one
        number are refused: choosing between them would be a guess.
        """
        split = cls._split(raw)
        given = _clean_unit(unit)
        inner = split["unit"]
        if (
            inner is not None
            and given is not None
            and inner.casefold() != given.casefold()
        ):
            raise ValueError(f"two units for one number: {raw!r} and {unit!r}")
        return {"value": split["value"], "unit": given or inner}

    @field_serializer("value")
    def _serialize_value(self, value: Decimal) -> str:
        return format(value.normalize(), "f")

    def __str__(self) -> str:
        number = format(self.value.normalize(), "f")
        return f"{number} {self.unit}" if self.unit else number


def permitted_unit(units: Sequence[str], unit: str | None) -> str | None:
    """`unit` in the spelling the declaration uses, or None if not permitted.

    Matched without regard to case: "l/ha" and "L/ha" are one unit.
    """
    if unit is None:
        return None
    wanted = unit.strip().casefold()
    return next((known for known in units if known.casefold() == wanted), None)


class Reference(BaseModel):
    """A spoken name matched to one entry of a master-data list.

    The entry is what the record refers to; the words are kept beside it,
    because "der große Wagen" and "Wagen 3" are the same cart but not the same
    evidence of what was said.
    """

    id: int
    name: str
    spoken: str


@dataclass(frozen=True)
class Entry:
    """One row of a master-data list, as speech can name it."""

    id: int
    name: str
    forms: tuple[str, ...]
    """Every name the row answers to, folded with `fold`."""


def fold(text: str) -> str:
    """Case, inner whitespace and surrounding punctuation removed, nothing else.

    Punctuation is recognised by its Unicode category, so quotation marks of
    any language are stripped without naming one. There is no similarity of any
    kind: a name that is merely close to an entry is a different name, and on a
    plant protection product the nearest entry is a different product.
    """
    folded = " ".join(text.casefold().split())
    start, end = 0, len(folded)
    while start < end and unicodedata.category(folded[start]).startswith("P"):
        start += 1
    while end > start and unicodedata.category(folded[end - 1]).startswith("P"):
        end -= 1
    return folded[start:end].strip()


def match_entry(spoken: str, entries: Sequence[Entry]) -> Entry | None:
    """The one entry `spoken` names, or None if it names none or several."""
    wanted = fold(spoken)
    found = [entry for entry in entries if wanted in entry.forms]
    return found[0] if len(found) == 1 else None


def resolve_reference(value: Any, entries: Sequence[Entry]) -> Any:
    """`value` matched to its entry, or the spoken words alone if it is not one.

    Takes either the words as extracted or an earlier match, so a name can be
    matched again on every turn: an entry added while a record is open is then
    found, and one removed is no longer claimed.
    """
    spoken = (
        str(value.get("spoken") or value.get("name") or "")
        if isinstance(value, dict)
        else str(value)
    )
    entry = match_entry(spoken, entries)
    if entry is None:
        return spoken
    return Reference(id=entry.id, name=entry.name, spoken=spoken).model_dump()


SPOKEN_DATE_PARTS = (
    "days_ago",
    "weekday",
    "last_week",
    "day",
    "month",
    "year",
    "vague",
)
"""What the model reports of a spoken date: the parts that were said, never a
calendar date it worked out. Counting back from a weekday is arithmetic, and a
small model gets it wrong in ways that move with the prompt's punctuation."""


def resolve_spoken_date(
    spoken: Mapping[str, Any], today: dt.date, weekdays: Sequence[str]
) -> dt.date | None:
    """The day a spoken date names, counted from `today`; None if it names none.

    `weekdays` are the speech language's names, Monday first. A day and month
    is that day this year, or last year if it is still to come. A number of days
    back counts from today. A weekday on its own is its most recent occurrence
    before today; with "last week" it is that day of the previous calendar week.
    "Last week" alone, a time reported as vague ("recently"), an unknown
    weekday, a day in the future or an impossible date names no single day, and
    has to be asked about.
    """
    day, month, year = spoken.get("day"), spoken.get("month"), spoken.get("year")
    try:
        if day is not None and month is not None:
            this_year = today.year if year is None else int(year)
            when = dt.date(this_year, int(month), int(day))
            if year is None and when > today:
                when = when.replace(year=this_year - 1)
            return when if when <= today else None
        days_ago = spoken.get("days_ago")
        if days_ago is not None:
            back = int(days_ago)
            return today - dt.timedelta(days=back) if back >= 0 else None
    except (TypeError, ValueError):  # 30 February, or a part that is no number
        return None

    named = spoken.get("weekday")
    if not named:
        return None
    names = [fold(name) for name in weekdays]
    if fold(str(named)) not in names:
        return None
    weekday = names.index(fold(str(named)))
    if spoken.get("last_week"):
        monday = today - dt.timedelta(days=today.weekday() + 7)
        return monday + dt.timedelta(days=weekday)
    return today - dt.timedelta(days=(today.weekday() - weekday) % 7 or 7)


def _clean_unit(unit: Any) -> str | None:
    if unit is None:
        return None
    text = str(unit).strip()
    return text or None
