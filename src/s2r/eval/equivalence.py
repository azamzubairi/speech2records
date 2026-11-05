"""Is this value the same as that one?

The question extraction scoring turns on, and the one the evaluation plan poses
directly: *is "2 l/ha" equal to "2 Liter pro Hektar"?* Here it is a function
with tests rather than a discussion.

Two decisions shape the whole module.

**Dispatch on the declared type, never on the field.** A `quantity` is compared
as a quantity whatever it is called and whatever domain it belongs to. Every
German word involved comes from the rules file. The scorer therefore has no
opinion about horticulture, which is what lets the same harness score a second
domain — and a scorer that quietly knew the first domain would exempt itself
from the portability claim while the thesis asserted it.

**Reuse the pipeline's own parsing.** `parse_decimal` and `Quantity` are
imported, not reimplemented. If the scorer had its own idea of what "0,1" means,
a disagreement between the two would be scored as a model error, and the
experiment would be measuring the scorer.

`EXACT` and `EQUIVALENT` are reported apart. The first question anyone asks
about a normalised metric is how much of it the normalisation is doing, and
this answers it without a second run.
"""

from __future__ import annotations

import datetime as dt
import re
import unicodedata
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from enum import StrEnum
from typing import Any

from s2r.eval.rules import Rules
from s2r.schema import FieldDecl, Quantity, is_blank
from s2r.schema.values import parse_decimal


class Match(StrEnum):
    EXACT = "exact"
    """Equal after case and whitespace folding only — no rule was needed."""

    EQUIVALENT = "equivalent"
    """Equal once a declared rule fired: a unit word, an enum synonym, a
    relative date, list order."""

    MISMATCH = "mismatch"
    GOLD_ABSENT = "gold_absent"
    """Nothing was said, but the system produced a value. A false positive, and
    the failure the extraction prompt is written to prevent."""

    PRED_ABSENT = "pred_absent"
    """Something was said and the system missed it."""

    BOTH_ABSENT = "both_absent"
    """Correctly silent. Counted nowhere, but not a mismatch either."""


@dataclass(frozen=True)
class Comparison:
    match: Match
    gold: str
    pred: str
    rule: str = ""
    """Which rule made them equal, for the error analysis."""

    @property
    def correct(self) -> bool:
        return self.match in (Match.EXACT, Match.EQUIVALENT, Match.BOTH_ABSENT)


def compare(
    decl: FieldDecl,
    gold: Any,
    pred: Any,
    rules: Rules,
    *,
    record_type_id: str = "",
    spoken_on: dt.date | None = None,
) -> Comparison:
    """Compare one field's gold value against what the system produced."""
    gold_absent, pred_absent = is_blank(gold), is_blank(pred)
    if gold_absent and pred_absent:
        return Comparison(Match.BOTH_ABSENT, "", "")
    if gold_absent:
        return Comparison(Match.GOLD_ABSENT, "", _show(pred))
    if pred_absent:
        return Comparison(Match.PRED_ABSENT, _show(gold), "")

    if rules.is_exact_only(record_type_id, decl.name):
        # Statutory identity: no rule may fire here, not even case folding of a
        # product name's surrounding whitespace beyond the obvious.
        left, right = str(gold).strip(), str(pred).strip()
        same = left.casefold() == right.casefold()
        return Comparison(
            Match.EXACT if same else Match.MISMATCH, left, right, "exact_only"
        )

    if str(gold).strip() == str(pred).strip():
        return Comparison(Match.EXACT, _show(gold), _show(pred))

    handler = _HANDLERS.get(decl.type, _compare_string)
    return handler(decl, gold, pred, rules, spoken_on)


# -- per-type comparison -----------------------------------------------------


def _compare_string(
    decl: FieldDecl, gold: Any, pred: Any, rules: Rules, _on: dt.date | None
) -> Comparison:
    left, right = _fold(str(gold), rules), _fold(str(pred), rules)
    if left == right:
        return Comparison(Match.EQUIVALENT, left, right, "string")
    return Comparison(Match.MISMATCH, _show(gold), _show(pred))


def _compare_integer(
    decl: FieldDecl, gold: Any, pred: Any, rules: Rules, _on: dt.date | None
) -> Comparison:
    try:
        if int(str(gold).strip()) == int(str(pred).strip()):
            return Comparison(Match.EQUIVALENT, _show(gold), _show(pred), "integer")
    except (TypeError, ValueError):
        pass
    return Comparison(Match.MISMATCH, _show(gold), _show(pred))


def _compare_decimal(
    decl: FieldDecl, gold: Any, pred: Any, rules: Rules, _on: dt.date | None
) -> Comparison:
    left, right = _decimal(gold), _decimal(pred)
    if left is not None and right is not None and left == right:
        return Comparison(Match.EQUIVALENT, _show(gold), _show(pred), "decimal")
    return Comparison(Match.MISMATCH, _show(gold), _show(pred))


def _compare_quantity(
    decl: FieldDecl, gold: Any, pred: Any, rules: Rules, _on: dt.date | None
) -> Comparison:
    left = _quantity(gold, decl, rules)
    right = _quantity(pred, decl, rules)
    if left is None or right is None:
        return Comparison(Match.MISMATCH, _show(gold), _show(pred))

    left_value, left_unit = left
    right_value, right_unit = right
    if left_unit != right_unit:
        return Comparison(
            Match.MISMATCH, f"{left_value} {left_unit}", f"{right_value} {right_unit}"
        )

    tolerance = rules.quantity.numeric_tolerance
    if abs(left_value - right_value) <= tolerance:
        return Comparison(
            Match.EQUIVALENT,
            f"{left_value} {left_unit}",
            f"{right_value} {right_unit}",
            "quantity",
        )
    return Comparison(
        Match.MISMATCH, f"{left_value} {left_unit}", f"{right_value} {right_unit}"
    )


def _compare_date(
    decl: FieldDecl, gold: Any, pred: Any, rules: Rules, spoken_on: dt.date | None
) -> Comparison:
    left = _date(gold, rules, spoken_on)
    right = _date(pred, rules, spoken_on)
    if left is not None and right is not None and left == right:
        return Comparison(Match.EQUIVALENT, left.isoformat(), right.isoformat(), "date")
    return Comparison(Match.MISMATCH, _show(gold), _show(pred))


def _compare_enum(
    decl: FieldDecl, gold: Any, pred: Any, rules: Rules, _on: dt.date | None
) -> Comparison:
    left = rules.canonical_enum(decl.name, str(gold)) or str(gold).strip()
    right = rules.canonical_enum(decl.name, str(pred)) or str(pred).strip()
    if left == right:
        return Comparison(Match.EQUIVALENT, left, right, "enum_lexicon")
    return Comparison(Match.MISMATCH, left, right)


def _compare_list(
    decl: FieldDecl, gold: Any, pred: Any, rules: Rules, _on: dt.date | None
) -> Comparison:
    left = _items(gold, rules)
    right = _items(pred, rules)
    if rules.string_list.ignore_duplicates:
        left, right = sorted(set(left)), sorted(set(right))
    elif not rules.string_list.ordered:
        left, right = sorted(left), sorted(right)
    if left == right:
        return Comparison(
            Match.EQUIVALENT, ", ".join(left), ", ".join(right), "string_list"
        )
    return Comparison(Match.MISMATCH, ", ".join(left), ", ".join(right))


_HANDLERS = {
    "string": _compare_string,
    "integer": _compare_integer,
    "decimal": _compare_decimal,
    "quantity": _compare_quantity,
    "date": _compare_date,
    "enum": _compare_enum,
    "string_list": _compare_list,
}


# -- coercion helpers --------------------------------------------------------


def _fold(text: str, rules: Rules) -> str:
    result = text.strip()
    if rules.string.casefold:
        result = result.casefold()
    if rules.string.strip_punctuation:
        result = result.translate(
            {ord(ch): None for ch in rules.string.strip_punctuation}
        )
    if rules.string.collapse_whitespace:
        result = " ".join(result.split())
    if rules.string.fold_diacritics:
        decomposed = unicodedata.normalize("NFKD", result)
        result = "".join(c for c in decomposed if not unicodedata.combining(c))
    return result


def _decimal(value: Any) -> Decimal | None:
    if isinstance(value, Decimal):
        return value
    if isinstance(value, int):
        return Decimal(value)
    try:
        return parse_decimal(str(value))
    except (ValueError, InvalidOperation):
        return None


_VALUE_UNIT = re.compile(r"^\s*(?P<value>[-+]?[\d.,]+)\s*(?P<unit>.*?)\s*$")


def _quantity(value: Any, decl: FieldDecl, rules: Rules) -> tuple[Decimal, str] | None:
    """A value and its canonical unit, however the value was expressed.

    Models emit all three of these for the same thing, so all three are
    accepted: a `Quantity`, a `{"value": …, "unit": …}` mapping, and a bare
    string like "2 l/ha".
    """
    number: Decimal | None
    unit: str
    if isinstance(value, Quantity):
        number, unit = value.value, value.unit or ""
    elif isinstance(value, dict) and "value" in value:
        number = _decimal(value["value"])
        unit = str(value.get("unit") or "")
    else:
        matched = _VALUE_UNIT.match(str(value))
        if matched is None:
            return None
        number = _decimal(matched.group("value"))
        unit = matched.group("unit")

    if number is None:
        return None

    unit = unit.strip()
    if not unit and rules.quantity.missing_unit == "assume_declared":
        unit = decl.unit or ""

    canonical = rules.canonical_unit(unit) if unit else ""
    if canonical is None:
        conversion = rules.unit_conversions.get(unit)
        if conversion is not None:
            number = number * conversion.factor
            canonical = conversion.to
        else:
            canonical = unit  # undeclared: compared as written, not silently equal
    return number.normalize(), canonical


def _date(value: Any, rules: Rules, spoken_on: dt.date | None) -> dt.date | None:
    if isinstance(value, dt.datetime):
        return value.date()
    if isinstance(value, dt.date):
        return value
    text = str(value).strip()
    try:
        return dt.date.fromisoformat(text)
    except ValueError:
        pass
    offset = rules.date.relative.get(text.casefold())
    if offset is not None and spoken_on is not None:
        return spoken_on + dt.timedelta(days=offset)
    return None


def _items(value: Any, rules: Rules) -> list[str]:
    raw = value if isinstance(value, list) else [value]
    return [_fold(str(item), rules) for item in raw if not is_blank(item)]


def _show(value: Any) -> str:
    if isinstance(value, list):
        return ", ".join(str(item) for item in value)
    if isinstance(value, dict) and "value" in value:
        unit = value.get("unit")
        return f"{value['value']} {unit}" if unit else str(value["value"])
    return str(value)
