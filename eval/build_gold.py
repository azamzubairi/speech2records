"""Draft the JSONL gold and its review sheet from the YAML gold.

The YAML files under `data/gold/` stay the one source of the labels. This
script rebuilds `gold_dev.jsonl`, `gold_test.jsonl` and `gold_review.csv` from
them, so a correction found in review is made in the YAML and the three files
are built again; two copies edited by hand would drift apart.

Run with `uv run python eval/build_gold.py`.
"""

from __future__ import annotations

import csv
import json
import logging
import sys
from pathlib import Path
from typing import Any

from gold_schema import (
    REFERENCE_DATE,
    ROOT,
    GoldItem,
    MissingField,
    Reason,
    Record,
    domain,
)

from s2r.eval import GoldFile, load_gold, validate_gold
from s2r.eval import GoldItem as YamlItem
from s2r.schema import RecordTypeDecl, resolve_default

log = logging.getLogger(__name__)

HERE = Path(__file__).resolve().parent
SPLITS = ("dev", "test")
ANNOTATOR = "llm-draft"

HARD = {
    "dg-t07": "a number said with neither 'EC' nor a unit",
    "ps-d10": "a real dose in a unit the field refuses",
    "ps-t20": "an amount without 'pro'",
    "ps-t21": "an amount without 'pro'",
}
"""Phrases the annotation rules list as ambiguous, beyond what `difficulty`
finds on its own."""

REVIEW_COLUMNS = ("ok?", "correction")


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    files = load_gold(ROOT / "data" / "gold")
    problems = validate_gold(files, domain())
    if problems:
        log.error(
            "The YAML gold has problems; fix them first:\n%s", "\n".join(problems)
        )
        return 1
    items: list[GoldItem] = []
    for split in SPLITS:
        drafted = [
            label
            for gold in files
            if gold.meta.split == split
            for label in convert(gold)
        ]
        path = HERE / f"gold_{split}.jsonl"
        path.write_text(
            "".join(
                json.dumps(label.model_dump(mode="json"), ensure_ascii=False) + "\n"
                for label in drafted
            ),
            encoding="utf-8",
        )
        log.info("Wrote %d labels to %s", len(drafted), path.relative_to(ROOT))
        items.extend(drafted)
    review = HERE / "gold_review.csv"
    write_review(items, review)
    log.info("Wrote %d rows to %s", len(items), review.relative_to(ROOT))
    return 0


def convert(gold: GoldFile) -> list[GoldItem]:
    """One YAML file's utterances as labels, in the same order."""
    finals = {
        turn: scenario.expected
        for scenario in gold.scenarios
        for turn in scenario.turns
    }
    labels: dict[str, GoldItem] = {}
    for item in gold.utterances:
        parent_id = item.id.removesuffix("-a") if item.id.endswith("-a") else None
        parent = labels.get(parent_id) if parent_id else None
        labels[item.id] = _label(item, gold.meta.split, parent, finals.get(item.id))
    return list(labels.values())


def _label(
    item: YamlItem,
    split: str,
    parent: GoldItem | None,
    final: Record | None,
) -> GoldItem:
    fields: dict[str, Any] = {
        "phrase_id": item.id,
        "set": split,
        "text": item.text,
        "expected_table": item.record_type,
        "expected_record": None,
        "annotator": ANNOTATOR,
        "notes": item.notes,
    }
    if item.record_type is None:
        return GoldItem.model_validate({**fields, "difficulty": "easy"})
    record_type = domain().record_type(item.record_type)
    if parent is not None:
        return GoldItem.model_validate(
            {
                **fields,
                "expected_record": dict(item.values),
                "parent_id": parent.phrase_id,
                "final_record": full_record(record_type, final or {}, []),
                "difficulty": parent.difficulty,
            }
        )
    missing = missing_fields(item, record_type)
    return GoldItem.model_validate(
        {
            **fields,
            "expected_record": full_record(record_type, item.values, item.defaulted),
            "missing_fields": missing,
            "defaulted": item.defaulted,
            "difficulty": difficulty(item, record_type, missing),
        }
    )


def full_record(
    record_type: RecordTypeDecl, values: Record, defaulted: list[str]
) -> Record:
    """Every declared field, null where nothing is said, defaults filled in."""
    record: Record = {decl.name: values.get(decl.name) for decl in record_type.fields}
    for name in defaulted:
        decl = record_type.field(name)
        default = resolve_default(decl, today=REFERENCE_DATE)
        record[name] = int(default) if decl.type == "integer" else default
    repeat = record_type.repeat
    if repeat is not None:
        record[repeat.name] = [
            {decl.name: entry.get(decl.name) for decl in repeat.fields}
            for entry in values.get(repeat.name) or []
        ]
    return record


def missing_fields(item: YamlItem, record_type: RecordTypeDecl) -> list[MissingField]:
    """The YAML's three lists as one, an either-or pair named as the pair."""
    pairs = {
        name: "|".join(group.fields)
        for group in record_type.require_one_of
        for name in group.fields
    }
    completing = set(record_type.completing_field_names())
    lists: tuple[tuple[Reason, list[str]], ...] = (
        ("omitted", item.omitted),
        ("unclear", item.unclear),
        ("invalid", item.invalid),
    )
    return [
        MissingField(field=pairs.get(name, name), reason=reason)
        for reason, names in lists
        for name in names
        if name in completing
    ]


def difficulty(
    item: YamlItem, record_type: RecordTypeDecl, missing: list[MissingField]
) -> str:
    """Hard: listed in HARD, several products, or two percentages to tell apart.
    Medium: one thing to ask about. Easy: the rest, noise included. An answer
    takes its phrase's difficulty."""
    repeat = record_type.repeat
    products = len(item.values.get(repeat.name) or []) if repeat else 0
    if item.id in HARD or products > 1 or item.text.count("Prozent") > 1:
        return "hard"
    return "medium" if missing else "easy"


def write_review(items: list[GoldItem], path: Path) -> None:
    """One row per label, one column per field. An answer's row shows the
    record after the answer, so it can be checked against the phrase above."""
    fields = _field_columns()
    defaulted = {item.phrase_id: item.defaulted for item in items}
    header = ["phrase_id", "set", "parent_id", "text", "table", *fields]
    header += ["missing_fields", "difficulty", "notes", *REVIEW_COLUMNS]
    # utf-8-sig: Excel reads the umlauts right only with the byte-order mark.
    with path.open("w", encoding="utf-8-sig", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(header)
        for item in items:
            record = (
                item.final_record if item.parent_id else item.expected_record
            ) or {}
            marked = defaulted.get(item.parent_id or item.phrase_id, [])
            writer.writerow(
                [
                    item.phrase_id,
                    item.set,
                    item.parent_id or "",
                    item.text,
                    item.expected_table or "",
                    *(_cell(record, name, name in marked) for name in fields),
                    "; ".join(f"{m.field} ({m.reason})" for m in item.missing_fields),
                    item.difficulty,
                    item.notes,
                    *("" for _ in REVIEW_COLUMNS),
                ]
            )


def _field_columns() -> list[str]:
    """Every field of every table once, in the order the schema declares them."""
    columns: dict[str, None] = {}
    for record_type in domain().record_types:
        columns.update(dict.fromkeys(decl.name for decl in record_type.all_fields))
    return list(columns)


def _cell(record: Record, name: str, defaulted: bool) -> str:
    if name in record:
        value = record[name]
    else:
        # A field of a repeat group: one value per entry.
        entries = next((v for v in record.values() if isinstance(v, list)), [])
        values = [entry.get(name) for entry in entries if isinstance(entry, dict)]
        value = " + ".join(str(v) for v in values if v is not None) or None
    if value is None:
        return ""
    return f"{value} (default)" if defaulted else str(value)


if __name__ == "__main__":
    sys.exit(main())
