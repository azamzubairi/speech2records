"""Shared rendering of turn values for whichever driver is showing them.

Both the CLI and the web interface display a draft; the filtering of empty
values, the labelling of repeat-group items and the formatting of quantities
were implemented twice. This is the one place for it. Drivers decide the
surrounding markup; this decides what a value looks like.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from s2r.schema import FieldDecl, RecordTypeDecl, is_blank, parse_decimal


def format_value(value: Any, yes_no: tuple[str, str] | None = None) -> str:
    """Human-readable form of a stored or extracted value.

    A quantity arrives as ``{"value": "12", "unit": "l/min"}`` and reads far
    better as ``12 l/min``; a list reads better joined than as Python syntax.
    A yes/no value is shown in the driver's words for the two, `yes_no`.
    """
    if isinstance(value, bool):
        return yes_no[0 if value else 1] if yes_no else str(value)
    if isinstance(value, dict) and "id" in value and "name" in value:
        return str(value["name"])
    if isinstance(value, dict) and "value" in value:
        unit = value.get("unit")
        return f"{value['value']} {unit}" if unit else str(value["value"])
    if isinstance(value, list):
        return ", ".join(format_value(item, yes_no) for item in value)
    return str(value)


def parse_value(
    decl: FieldDecl, text: str, yes_no: tuple[str, str] | None = None
) -> Any:
    """What a value typed by hand means: the inverse of `format_value`.

    The speaker edits what they were shown, so text is read the way it is
    displayed: a list as comma-separated entries, a yes/no value in the
    driver's words for the two, a decimal with either separator. Whether the
    result is acceptable is decided by `strict_value`, not here; text that
    cannot be read is passed on unchanged for it to refuse.
    """
    text = text.strip()
    if not text:
        return None
    if decl.type == "string_list":
        return [part.strip() for part in text.split(",") if part.strip()]
    if decl.type == "boolean" and yes_no is not None:
        folded = text.casefold()
        if folded == yes_no[0].casefold():
            return True
        if folded == yes_no[1].casefold():
            return False
    if decl.type == "decimal":
        try:
            return parse_decimal(text)
        except ValueError:
            return text
    return text


def describe(
    values: dict[str, Any],
    items: list[dict[str, Any]],
    *,
    item_label: Callable[[int], str],
    record_type: RecordTypeDecl | None = None,
    yes_no: tuple[str, str] | None = None,
) -> list[tuple[str, str]]:
    """``(label, text)`` pairs for every filled value, then one per item.

    Given the record type, each value is titled with its declared `label` rather
    than its field name. The declaration already carries the words the speaker
    uses; showing `wirkstoff` on the screen where they approve a statutory
    record asks them to check a database column instead.
    """
    labels = _labels(record_type)
    pairs = [
        (labels.get(name, name), format_value(value, yes_no))
        for name, value in values.items()
        if not is_blank(value)
    ]
    for index, item in enumerate(items, start=1):
        filled = ", ".join(
            f"{labels.get(k, k)}={format_value(v, yes_no)}"
            for k, v in item.items()
            if not is_blank(v)
        )
        pairs.append((item_label(index), filled))
    return pairs


def _labels(record_type: RecordTypeDecl | None) -> dict[str, str]:
    if record_type is None:
        return {}
    return {decl.name: decl.label for decl in record_type.all_fields}
