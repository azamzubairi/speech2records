"""Rewrite the dev phrases by fixed rules, to test whether the system was tuned
to their exact wording.

    uv run python eval/perturb.py --manifest PATH --out DIR

For each variant this writes `DIR/<variant>/manifest.csv` (the texts, for
`run_eval.py --input gold-text`), `DIR/<variant>/gold_dev.jsonl` (the gold
labels, changed where a rule changes what is expected) and
`DIR/<variant>/changes.csv` (every text before and after, for review).

The rules were fixed before any perturbed run was scored, and nothing is tuned
on their results:

* `digits`    number words as digits, the way a transcriber often writes them;
* `fillers`   hesitation words at the start and after the first pause;
* `closings`  a closing remark after the phrase and after the answer;
* `carts`     each cart named by another of the same kind from the master data;
* `names`     each product, fertiliser and crop replaced by the next one in its
              master-data list;
* `all`       every rule above, in that order: names, carts, digits, fillers,
              closings.

A replaced name is spoken in the same form as the original: a cart said as
"Haus zwei" becomes the next cart's word form, a product said by its alias
becomes the next product's alias. The gold labels change with it, so a
correct system scores as before.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import yaml
from gold_schema import ROOT, GoldItem
from num2words import num2words  # type: ignore[import-untyped]

GOLD = ROOT / "eval" / "gold_dev.jsonl"
MASTER_DATA = ROOT / "data" / "seed" / "master-data.yaml"
VARIANTS = ("digits", "fillers", "closings", "carts", "names", "all")

# German words for numbers. "ein"/"eine" are left alone: they are also articles.
_NUMBERS = {num2words(n, lang="de"): n for n in range(1001)}
_NUMBERS.update({"hundert": 100, "tausend": 1000})
_DIGIT_WORDS = {word: n for word, n in _NUMBERS.items() if n < 10}
_TOKEN = re.compile(r"\w+|[^\w\s]+|\s+")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    gold = [json.loads(line) for line in GOLD.read_text("utf-8").splitlines() if line]
    with args.manifest.open(encoding="utf-8", newline="") as source:
        rows = list(csv.DictReader(source))
    master = yaml.safe_load(MASTER_DATA.read_text("utf-8"))
    dev = {item["phrase_id"] for item in gold}
    families = _families(rows, dev)
    texts = {row["phrase_id"]: row["text"] for row in rows if row["phrase_id"] in dev}

    for variant in VARIANTS:
        folder = args.out / variant
        folder.mkdir(parents=True, exist_ok=True)
        new_gold, rewrite = _apply(variant, gold, families, texts, master)
        _write_manifest(folder / "manifest.csv", rows, rewrite)
        _write_gold(folder / "gold_dev.jsonl", new_gold)
        _write_changes(folder / "changes.csv", rows, rewrite)
        print(f"{variant}: written to {folder}")
    return 0


# -- the rules -------------------------------------------------------------


def digits(text: str) -> str:
    """'null Komma vier Prozent' -> '0,4 Prozent'; 'Haus sechzehn' -> 'Haus 16'."""
    tokens = _TOKEN.findall(text)
    out: list[str] = []
    i = 0
    while i < len(tokens):
        number = _NUMBERS.get(tokens[i].casefold())
        if number is None:
            out.append(tokens[i])
            i += 1
            continue
        # A decimal: <number> <space> Komma <space> <digit> [<space> <digit>]…
        decimals, end, k = "", i + 1, i + 4
        if _word_at(tokens, i + 2) == "komma":
            while _word_at(tokens, k) in _DIGIT_WORDS:
                decimals += str(_DIGIT_WORDS[_word_at(tokens, k)])
                end, k = k + 1, k + 2
        out.append(f"{number},{decimals}" if decimals else str(number))
        i = end
    return "".join(out)


def _word_at(tokens: list[str], index: int) -> str:
    return tokens[index].casefold() if 0 <= index < len(tokens) else ""


def fillers(text: str, reply: bool) -> str:
    if reply:
        return f"Äh, {text}"
    return "Also, äh, " + text.replace(", ", ", ähm, ", 1)


def closings(text: str, reply: bool) -> str:
    return f"{text} Das ist alles, danke." if reply else f"{text} Das war's."


def _cart_mapping(master: dict[str, Any]) -> dict[str, str]:
    """Each cart's name -> the next cart of the same kind (Haus, Schiff)."""
    carts = master["giesswagen"]
    mapping: dict[str, str] = {}
    for kind in dict.fromkeys(c["name"].split()[1] for c in carts):
        group = [c for c in carts if c["name"].split()[1] == kind]
        for i, cart in enumerate(group):
            mapping[cart["name"]] = group[(i + 1) % len(group)]["name"]
    return mapping


def _list_mapping(entries: list[dict[str, Any]], key: str) -> dict[str, str]:
    names = list(dict.fromkeys(e[key] for e in entries))
    return {name: names[(i + 1) % len(names)] for i, name in enumerate(names)}


def _spoken(master: dict[str, Any], tables: list[str]) -> dict[str, list[str]]:
    """Entry name -> the ways it is spoken: the name, then its aliases."""
    return {
        e["name"]: [e["name"], *(e.get("aliase") or [])]
        for table in tables
        for e in master[table]
    }


# -- applying them -------------------------------------------------------------

TextRule = Callable[[str, bool], str]


def _apply(
    variant: str,
    gold: list[dict[str, Any]],
    families: dict[str, list[str]],
    original: dict[str, str],
    master: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """The gold labels for `variant`, and each phrase id's new text."""
    steps: list[str] = (
        ["names", "carts", "digits", "fillers", "closings"]
        if variant == "all"
        else [variant]
    )
    texts = dict(original)
    replies = {pid for family, ids in families.items() for pid in ids if pid != family}
    new_gold = json.loads(json.dumps(gold))
    for step in steps:
        if step in ("carts", "names"):
            mapping, spoken = _renames(step, master)
            for family, members in families.items():
                _rename(family, members, texts, new_gold, mapping, spoken)
        else:
            rule: TextRule = {
                "digits": lambda t, r: digits(t),
                "fillers": fillers,
                "closings": closings,
            }[step]
            for pid in texts:
                texts[pid] = rule(texts[pid], pid in replies)
    return new_gold, texts


def _renames(
    step: str, master: dict[str, Any]
) -> tuple[dict[str, str], dict[str, list[str]]]:
    if step == "carts":
        return _cart_mapping(master), _spoken(master, ["giesswagen"])
    mapping = {
        **_list_mapping(master["pflanzenschutzmittel"], "name"),
        **_list_mapping(master["duengemittel"], "name"),
        **_list_mapping(master["kulturen"], "sorte"),
    }
    spoken = _spoken(master, ["pflanzenschutzmittel", "duengemittel"])
    for crop in dict.fromkeys(e["sorte"] for e in master["kulturen"]):
        spoken[crop] = [crop]
    return mapping, spoken


def _rename(
    family: str,
    members: list[str],
    texts: dict[str, str],
    gold: list[dict[str, Any]],
    mapping: dict[str, str],
    spoken: dict[str, list[str]],
) -> None:
    """Rename every entry the family's texts mention, in texts and labels alike.

    An entry in the labels that no text of the family mentions is left alone,
    so a label never names something the speaker did not say.
    """
    forms = sorted(
        ((form, name) for name, all_forms in spoken.items() for form in all_forms),
        key=lambda pair: -len(pair[0]),
    )
    pattern = re.compile(
        r"(?<!\w)(" + "|".join(re.escape(form) for form, _ in forms) + r")(?!\w)"
    )
    owner = {form: name for form, name in forms}
    mentioned = {
        owner[m.group(1)] for pid in members for m in pattern.finditer(texts[pid])
    }
    if not mentioned:
        return

    def swap(match: re.Match[str]) -> str:
        name = owner[match.group(1)]
        index = spoken[name].index(match.group(1))
        target = spoken[mapping[name]]
        return target[index] if index < len(target) else target[0]

    for pid in members:
        texts[pid] = pattern.sub(swap, texts[pid])
    changed = {name: mapping[name] for name in mentioned}
    for item in gold:
        if item["phrase_id"] in members:
            for key in ("expected_record", "final_record"):
                item[key] = _replace_values(item[key], changed)


def _replace_values(value: Any, changed: dict[str, str]) -> Any:
    if isinstance(value, dict):
        return {k: _replace_values(v, changed) for k, v in value.items()}
    if isinstance(value, list):
        return [_replace_values(v, changed) for v in value]
    if isinstance(value, str) and value in changed:
        return changed[value]
    return value


# -- files ---------------------------------------------------------------------


def _families(rows: list[dict[str, str]], dev: set[str]) -> dict[str, list[str]]:
    """Dev phrase id -> its own id and its answers' ids."""
    families: dict[str, list[str]] = {}
    for row in rows:
        pid = row["phrase_id"]
        if pid in dev:
            members = families.setdefault(row["parent_id"] or pid, [])
            if pid not in members:
                members.append(pid)
    return families


def _write_manifest(
    path: Path, rows: list[dict[str, str]], texts: dict[str, str]
) -> None:
    with path.open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            if row["phrase_id"] in texts:
                writer.writerow({**row, "text": texts[row["phrase_id"]]})


def _write_gold(path: Path, gold: list[dict[str, Any]]) -> None:
    for item in gold:
        GoldItem.model_validate(item)  # a broken label stops here, not mid-run
    path.write_text(
        "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in gold),
        encoding="utf-8",
    )


def _write_changes(
    path: Path, rows: list[dict[str, str]], texts: dict[str, str]
) -> None:
    original = {row["phrase_id"]: row["text"] for row in rows}
    with path.open("w", encoding="utf-8", newline="") as target:
        writer = csv.writer(target)
        writer.writerow(["phrase_id", "before", "after"])
        for pid, text in texts.items():
            writer.writerow([pid, original[pid], text])


if __name__ == "__main__":
    sys.exit(main())
