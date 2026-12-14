"""Check the JSONL gold: every label valid, every phrase labelled exactly once.

Each line is loaded through `GoldItem`, which checks its records against the
real table models. On top of that, the corpus as a whole is checked:

* every item of the recording scripts has exactly one label, with the same text;
* every phrase in the audio manifests has exactly one label, with the same text;
* each label's table is the one its ID prefix stands for;
* an answer's final record is its phrase's record with the answer merged in.

Run with `uv run python eval/validate_gold.py`. Exits 1 if anything is wrong.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

from gold_schema import ROOT, GoldItem, Record, domain
from pydantic import ValidationError

from s2r.schema import RecordTypeDecl, is_blank

HERE = Path(__file__).resolve().parent
GOLD = {"dev": HERE / "gold_dev.jsonl", "test": HERE / "gold_test.jsonl"}
SCRIPTS = {
    "dev": ROOT / "data" / "gold" / "recording-script-train.md",
    "test": ROOT / "data" / "gold" / "recording-script-test.md",
}
TABLES: dict[str, str | None] = {
    "ps": "pflanzenschutz",
    "dg": "duengung",
    "bw": "bewaesserung",
    "bo": "bonitur",
    "pf": "pflanzung",
    "ev": "ernte_verkauf",
    "no": None,
}
SCRIPT_LINE = re.compile(r"^\s*- \*\*(?P<id>[a-z]{2}-[dt]\d+(?:-a)?)\*\* (?P<text>.+)$")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--manifest",
        type=Path,
        action="append",
        default=[],
        help="audio manifest CSV to check against the labels; repeat for several. "
        "Without one, only the labels and recording scripts are checked",
    )
    args = parser.parse_args()
    manifests: list[Path] = args.manifest

    problems: list[str] = []
    labels: dict[str, list[GoldItem]] = {}
    for split, path in GOLD.items():
        labels[split] = load(path, split, problems)
    everything = [item for items in labels.values() for item in items]

    problems.extend(_check_unique(everything))
    by_id = {item.phrase_id: item for item in everything}
    for split, path in SCRIPTS.items():
        problems.extend(_check_script(path, labels[split]))
    for item in everything:
        problems.extend(_check_table(item))
        problems.extend(_check_answer(item, by_id))
    for manifest in manifests:
        problems.extend(_check_manifest(manifest, by_id))

    _summary(labels)
    if problems:
        print(f"\n{len(problems)} problem(s):")
        print("\n".join(f"  {problem}" for problem in problems))
        return 1
    print("\nNo problems.")
    return 0


def load(path: Path, split: str, problems: list[str]) -> list[GoldItem]:
    """Every valid label in `path`; each invalid one is added to `problems`."""
    items: list[GoldItem] = []
    lines = path.read_text(encoding="utf-8").splitlines()
    for number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        where = f"{path.name}:{number}"
        try:
            item = GoldItem.model_validate_json(line)
        except ValidationError as exc:
            for error in exc.errors():
                problems.append(f"{where} {_id_in(line)}: {error['msg']}")
            continue
        if item.set != split:
            problems.append(f"{where} {item.phrase_id}: set is {item.set!r}")
        items.append(item)
    return items


def _id_in(line: str) -> str:
    try:
        return str(json.loads(line).get("phrase_id", "?"))
    except (json.JSONDecodeError, AttributeError):
        return "?"


def _check_unique(items: list[GoldItem]) -> list[str]:
    counts = Counter(item.phrase_id for item in items)
    return [f"{pid}: labelled {n} times" for pid, n in counts.items() if n > 1]


def _check_script(path: Path, items: list[GoldItem]) -> list[str]:
    script: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        match = SCRIPT_LINE.match(line)
        if match:
            script[match["id"]] = match["text"].strip()
    labelled = {item.phrase_id: item for item in items}
    problems = [
        f"{pid}: in {path.name} but not labelled"
        for pid in script
        if pid not in labelled
    ]
    problems += [
        f"{pid}: labelled but not in {path.name}"
        for pid in labelled
        if pid not in script
    ]
    problems += [
        f"{pid}: text differs from {path.name}"
        for pid, text in script.items()
        if pid in labelled and labelled[pid].text != text
    ]
    return problems


def _check_table(item: GoldItem) -> list[str]:
    prefix = item.phrase_id[:2]
    if prefix not in TABLES:
        return [f"{item.phrase_id}: unknown category {prefix!r}"]
    if item.expected_table != TABLES[prefix]:
        return [
            f"{item.phrase_id}: table is {item.expected_table!r}, but the prefix "
            f"stands for {TABLES[prefix]!r}"
        ]
    return []


def _check_answer(item: GoldItem, by_id: dict[str, GoldItem]) -> list[str]:
    """An answer belongs to a phrase of the same set, fills what that phrase
    is missing, and its final record is the two merged."""
    pid = item.phrase_id
    expected_parent = pid.removesuffix("-a") if pid.endswith("-a") else None
    if item.parent_id != expected_parent:
        return [f"{pid}: parent_id should be {expected_parent!r}"]
    if expected_parent is None:
        return []
    parent = by_id.get(expected_parent)
    if parent is None or parent.set != item.set:
        return [f"{pid}: its phrase {expected_parent} is not labelled in {item.set}"]
    if not parent.missing_fields:
        return [f"{pid}: answers {expected_parent}, which is missing nothing"]
    answered = set(item.expected_record or {})
    asked = [set(missing.field.split("|")) for missing in parent.missing_fields]
    problems = [
        f"{pid}: does not answer for {'|'.join(sorted(group))}"
        for group in asked
        if not group & answered
    ]
    if parent.expected_table is None or parent.expected_record is None:
        return problems
    record_type = domain().record_type(parent.expected_table)
    merged = merge(record_type, parent.expected_record, item.expected_record or {})
    if merged != item.final_record:
        problems.append(f"{pid}: final_record is not {expected_parent} plus the answer")
    return problems


def merge(record_type: RecordTypeDecl, record: Record, answer: Record) -> Record:
    """`record` with the answer's values filled in. A value for a field of a
    repeat group goes into every entry that lacks it."""
    merged = copy.deepcopy(record)
    repeat = record_type.repeat
    entry_fields = {decl.name for decl in repeat.fields} if repeat else set()
    for name, value in answer.items():
        if repeat is not None and name in entry_fields:
            for entry in merged.get(repeat.name) or []:
                if is_blank(entry.get(name)):
                    entry[name] = value
        else:
            merged[name] = value
    return merged


def _check_manifest(path: Path, by_id: dict[str, GoldItem]) -> list[str]:
    if not path.is_file():
        return [f"{path}: no such manifest"]
    with path.open(encoding="utf-8", newline="") as source:
        rows = list(csv.DictReader(source))
    problems: list[str] = []
    for pid in sorted({row["phrase_id"] for row in rows}):
        if pid not in by_id:
            problems.append(f"{pid}: in {path.name} but not labelled")
    for row in rows:
        item = by_id.get(row["phrase_id"])
        if item is not None and item.text != row["text"]:
            problems.append(f"{row['file']}: text differs from the label")
    voices = len({row["voice"] for row in rows})
    print(f"{path}: {len(rows)} files, {voices} voices, ", end="")
    print(f"{len({row['phrase_id'] for row in rows})} phrase ids")
    return problems


def _summary(labels: dict[str, list[GoldItem]]) -> None:
    for split, items in labels.items():
        answers = sum(item.parent_id is not None for item in items)
        tables = Counter(
            item.expected_table or "none" for item in items if item.parent_id is None
        )
        difficulty = Counter(
            item.difficulty for item in items if item.parent_id is None
        )
        missing = Counter(m.reason for item in items for m in item.missing_fields)
        print(
            f"{GOLD[split].name}: {len(items)} labels "
            f"({len(items) - answers} phrases, {answers} answers)"
        )
        print(f"  tables: {dict(sorted(tables.items()))}")
        print(f"  difficulty: {dict(sorted(difficulty.items()))}")
        print(f"  missing fields by reason: {dict(sorted(missing.items()))}")


if __name__ == "__main__":
    sys.exit(main())
