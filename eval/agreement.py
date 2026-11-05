"""Agreement between two annotators who labelled the same phrases.

    uv run python eval/agreement.py A.jsonl B.jsonl

* **Cohen's kappa on `expected_table`**, over the phrases only: an answer takes
  its table from its phrase, so it is not a separate judgement. A phrase that
  is not a record counts as the category "none".
* **Field-level F1** over the values the two files give, per field and over
  all fields. A value is a (field, value) pair, compared after the same
  normalisation as the annotation rules: case folded, whitespace collapsed,
  numbers and quantities by value. Defaulted values are left out, because no
  annotator decides them. F1 is symmetric, so neither file is the reference.
* **F1 on `missing_fields`**, the same way, over (field, reason) pairs.

Both files must pass `GoldItem`; run `validate_gold.py` on each first.
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

from gold_schema import GoldItem, Record, domain
from pydantic import ValidationError

from s2r.schema import Quantity

Pair = tuple[str, str]


@dataclass
class Tally:
    both: int = 0
    only_a: int = 0
    only_b: int = 0

    def add(self, a: Counter[Pair], b: Counter[Pair]) -> None:
        shared = sum((a & b).values())
        self.both += shared
        self.only_a += sum(a.values()) - shared
        self.only_b += sum(b.values()) - shared

    @property
    def f1(self) -> float | None:
        total = 2 * self.both + self.only_a + self.only_b
        return 2 * self.both / total if total else None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("a", type=Path, help="first annotator's JSONL")
    parser.add_argument("b", type=Path, help="second annotator's JSONL")
    args = parser.parse_args()
    try:
        a, b = load(args.a), load(args.b)
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 1

    shared = [pid for pid in a if pid in b]
    only_a, only_b = len(a.keys() - b.keys()), len(b.keys() - a.keys())
    print(f"labelled in both: {len(shared)} (only in A: {only_a}, only in B: {only_b})")

    phrases = [pid for pid in shared if a[pid].parent_id is None]
    tables_a = [a[pid].expected_table or "none" for pid in phrases]
    tables_b = [b[pid].expected_table or "none" for pid in phrases]
    agreed = sum(x == y for x, y in zip(tables_a, tables_b, strict=True))
    print(f"\nexpected_table over {len(phrases)} phrases")
    print(f"  observed agreement: {agreed}/{len(phrases)}")
    print(f"  Cohen's kappa: {_show(cohen_kappa(tables_a, tables_b))}")

    fields: dict[str, Tally] = {}
    missing = Tally()
    for pid in shared:
        for name, (pairs_a, pairs_b) in _by_field(
            value_pairs(a[pid]), value_pairs(b[pid])
        ):
            fields.setdefault(name, Tally()).add(pairs_a, pairs_b)
        missing.add(missing_pairs(a[pid]), missing_pairs(b[pid]))

    overall = Tally(
        both=sum(tally.both for tally in fields.values()),
        only_a=sum(tally.only_a for tally in fields.values()),
        only_b=sum(tally.only_b for tally in fields.values()),
    )
    print("\nfield values (F1; both / only A / only B)")
    for name in sorted(fields):
        print(f"  {name:22} {_show(fields[name].f1):>20}  {_counts(fields[name])}")
    print(f"  {'all fields':22} {_show(overall.f1):>20}  {_counts(overall)}")
    print(f"\nmissing_fields F1: {_show(missing.f1)}  {_counts(missing)}")
    return 0


def load(path: Path) -> dict[str, GoldItem]:
    items: dict[str, GoldItem] = {}
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            item = GoldItem.model_validate_json(line)
        except ValidationError as exc:
            raise ValueError(
                f"{path}:{number} is not a valid label; run validate_gold.py "
                f"first.\n{exc}"
            ) from exc
        items[item.phrase_id] = item
    return items


def cohen_kappa(a: Sequence[str], b: Sequence[str]) -> float | None:
    """Agreement beyond chance. None when chance agreement is already total,
    i.e. both annotators used one and the same category throughout."""
    n = len(a)
    if n == 0:
        return None
    observed = sum(x == y for x, y in zip(a, b, strict=True)) / n
    counts_a, counts_b = Counter(a), Counter(b)
    expected = sum(counts_a[c] * counts_b[c] for c in counts_a) / (n * n)
    if expected == 1:
        return None
    return (observed - expected) / (1 - expected)


def value_pairs(item: GoldItem) -> Counter[Pair]:
    """What the label says was spoken, as (field, normalised value) pairs.
    Entries of a repeat group are flattened into their fields."""
    record = item.expected_record or {}
    if item.expected_table is None:
        return Counter()
    record_type = domain().record_type(item.expected_table)
    pairs: Counter[Pair] = Counter()
    for name, value in _flatten(record):
        if value is None or name in item.defaulted:
            continue
        pairs[(name, normalise(record_type.field(name).type, value))] += 1
    return pairs


def missing_pairs(item: GoldItem) -> Counter[Pair]:
    return Counter((m.field, m.reason) for m in item.missing_fields)


def normalise(field_type: str, value: Any) -> str:
    if field_type == "quantity":
        try:
            quantity = Quantity.model_validate(value)
        except ValueError:
            return _text(value)
        unit = (quantity.unit or "").casefold()
        return f"{_number(quantity.value)} {unit}".strip()
    if field_type in ("decimal", "integer"):
        return _number(value)
    return _text(value)


def _flatten(record: Record) -> list[tuple[str, Any]]:
    flat: list[tuple[str, Any]] = []
    for name, value in record.items():
        if isinstance(value, list) and all(isinstance(e, dict) for e in value):
            flat.extend(pair for entry in value for pair in entry.items())
        else:
            flat.append((name, value))
    return flat


def _by_field(
    a: Counter[Pair], b: Counter[Pair]
) -> list[tuple[str, tuple[Counter[Pair], Counter[Pair]]]]:
    names = {name for name, _ in a} | {name for name, _ in b}
    return [
        (
            name,
            (
                Counter({p: n for p, n in a.items() if p[0] == name}),
                Counter({p: n for p, n in b.items() if p[0] == name}),
            ),
        )
        for name in sorted(names)
    ]


def _number(value: Any) -> str:
    try:
        return format(Decimal(str(value).replace(",", ".")).normalize(), "f")
    except InvalidOperation:
        return _text(value)


def _text(value: Any) -> str:
    return " ".join(str(value).casefold().split())


def _show(value: float | None) -> str:
    return "undefined" if value is None else repr(value)


def _counts(tally: Tally) -> str:
    return f"{tally.both} / {tally.only_a} / {tally.only_b}"


if __name__ == "__main__":
    sys.exit(main())
