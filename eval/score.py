"""Score a results file from `run_eval.py` against the gold labels.

    uv run python eval/score.py eval/results/<run>.csv [--bootstrap 1000] [--seed 0]

Reports, each with n and, where it is a rate, a 95 % bootstrap confidence
interval resampled by phrase (all voices and repeats of a phrase move
together, because they are not independent):

* WER and CER of the transcripts (audio input only), computed with jiwer after
  the normalisation `config/eval.yaml` declares, applied to both sides; WER of
  phrases and of replies separately; the term-weighted error rate;
* routing accuracy, macro-F1, per-type precision/recall/F1 and the confusion
  matrix;
* field-level precision, recall and F1, per field, overall (micro) and as the
  mean over fields (macro), for the first extraction and for the final record,
  compared with the declared equivalence rules (`s2r.eval.equivalence`);
  record exact match; required-field accuracy; the report groups of
  `config/eval.yaml` (the statutory plant-protection fields) as their own lines;
* completeness: the share of the gold record's required values that the
  session's final record holds, right or wrong, saved or not; records saved;
* clarification: asked when needed, asked about the right field, asked
  unnecessarily, number of questions; silent errors (a wrong record saved
  without asking); invented values (a value where the gold has none); guessed
  gaps (the first extraction filled a field the phrase left out);
* consistency of each phrase's outcome across voices and repeats;
* latency p50 and p95 per stage;
* the main figures broken down by voice, sex, engine, SNR, table and difficulty.

The term-weighted error rate charges each reference word its weight when it is
substituted or deleted, and the default weight for each inserted word, over the
summed weights of the reference words. A reference word weighs `weight` when it
is part of a domain term and `default_weight` otherwise. The terms are derived,
never picked: the schema's `vocabulary` and every field's `vocab_hints`, plus,
when `weighted_terms.source` names `master_data`, every master-data name and
alias in `data/seed/master-data.yaml`.

Writes everything, unrounded, to `<run>.scores.json` beside the results, and
every session that did not end correctly to `<run>.errors.csv`, with empty
`cause` and `note` columns for the error analysis.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

import jiwer
import numpy as np
import yaml
from gold_schema import MASTER_DATA, REFERENCE_DATE, ROOT, GoldItem, Record, domain
from num2words import num2words  # type: ignore[import-untyped]

from s2r.eval.equivalence import Comparison, Match, compare
from s2r.eval.rules import Rules, load_rules
from s2r.schema import RecordTypeDecl, RepeatDecl

HERE = Path(__file__).resolve().parent
NONE = "none"
STAGES = ("asr", "routing", "extraction", "clarification", "write", "total")
GROUPS = ("voice", "sex", "engine", "snr", "table", "difficulty")
SEXES = ("female", "male")
"""Voice-id prefixes that name the voice's sex, as the TTS manifests do."""
Term = tuple[str, ...]
MONTHS = (
    "Januar|Februar|März|April|Mai|Juni|Juli|August|September|Oktober|November|Dezember"
)
LANGUAGE = "de"
DECIMAL_WORD = "Komma"
"""How the decimal comma is spoken. Digits after it are read as one number,
"0,15" as "null Komma fünfzehn", which is how the corpus says them."""


@dataclass
class Scored:
    """One results row, reduced to what the metrics need."""

    phrase_id: str
    groups: dict[str, str]
    words: tuple[int, int] | None = None
    """(errors, reference words) of the phrase."""
    reply_words: tuple[int, int] | None = None
    """The same for the reply, when one was transcribed."""
    chars: tuple[int, int] | None = None
    """(errors, reference characters) over the phrase and its reply."""
    weighted: tuple[float, float] | None = None
    """(weighted errors, summed reference weights) over phrase and reply."""
    route: tuple[str, str] | None = None
    """(gold, predicted) table; None when the gold table was handed over."""
    first: dict[str, Counter[str]] = field(default_factory=dict)
    final: dict[str, Counter[str]] = field(default_factory=dict)
    defaulted: set[str] = field(default_factory=set)
    exact: bool = False
    has_table: bool = False
    needs_question: bool = False
    asked: bool = False
    asked_right: bool | None = None
    silent_error: bool = False
    signature: str = ""
    latency: dict[str, float] = field(default_factory=dict)
    saved: bool = False
    questions: int = 0
    required: tuple[int, int] = (0, 0)
    """(correct, gold values) over the required fields, one-of sets as one."""
    filled: tuple[int, int] = (0, 0)
    """(with a value, gold values) over the same fields."""
    invented: bool = False
    guessed_missing: bool = False
    problems: list[str] = field(default_factory=list)
    source: dict[str, str] = field(default_factory=dict)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("results", type=Path)
    parser.add_argument("--bootstrap", type=int, default=1000, help="resamples")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    meta = json.loads(args.results.with_suffix(".json").read_text(encoding="utf-8"))
    rules = load_rules(ROOT / "config" / "eval.yaml")
    gold = _gold_of(meta)
    rows, failed = _rows(args.results)
    audio = meta["input"] == "audio"
    terms = _domain_terms(rules)
    scored = [_score(row, gold, rules, audio, terms) for row in rows]
    if not scored:
        print("No finished rows to score.", file=sys.stderr)
        return 1

    report = {
        "results": str(args.results),
        "input": meta["input"],
        "set": meta["set"],
        "rows": len(scored),
        "rows_failed": failed,
        "phrases": len({s.phrase_id for s in scored}),
        "bootstrap": {"resamples": args.bootstrap, "seed": args.seed},
        "domain_terms": len(terms),
        "metrics": _with_intervals(scored, rules, args.bootstrap, args.seed),
        "routing_per_type": _routing_per_type(scored),
        "confusion": _confusion(scored),
        "fields_final": _per_field(scored, "final"),
        "fields_first": _per_field(scored, "first"),
        "report_groups": _report_groups(scored, rules),
        "questions": _questions(scored),
        "consistency": _consistency(scored),
        "latency_s": _latency(scored),
        "breakdown": {key: _breakdown(scored, key) for key in GROUPS},
    }
    out = args.results.with_name(args.results.stem + ".scores.json")
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", "utf-8")
    errors = args.results.with_name(args.results.stem + ".errors.csv")
    _write_errors(errors, scored, gold)
    _print(report)
    print(f"\nWritten to {out} and {errors}")
    return 0


# -- reading -------------------------------------------------------------


def _gold_of(meta: dict[str, Any]) -> dict[str, GoldItem]:
    """The gold labels a run was made against: its own file if it named one."""
    return _gold(Path(meta.get("gold") or HERE / f"gold_{meta['set']}.jsonl"))


def _gold(path: Path) -> dict[str, GoldItem]:
    lines = path.read_text(encoding="utf-8").splitlines()
    items = [GoldItem.model_validate_json(line) for line in lines if line.strip()]
    return {item.phrase_id: item for item in items}


def _rows(path: Path) -> tuple[list[dict[str, str]], int]:
    """The last finished row per file and repeat; rows that failed are
    counted, not scored."""
    with path.open(encoding="utf-8", newline="") as source:
        rows = list(csv.DictReader(source))
    finished = {
        (r["manifest"], r["file"], r["repeat"]): r for r in rows if not r["error"]
    }
    failed = {(r["manifest"], r["file"], r["repeat"]) for r in rows if r["error"]}
    return list(finished.values()), len(failed - set(finished))


# -- one row -------------------------------------------------------------


def _score(
    row: dict[str, str],
    gold: dict[str, GoldItem],
    rules: Rules,
    audio: bool,
    terms: list[Term],
) -> Scored:
    phrase = gold[row["phrase_id"]]
    answer = gold.get(f"{phrase.phrase_id}-a")
    gold_table = phrase.expected_table or NONE
    pred_table = row["routed_table"] or NONE
    final_pred = json.loads(row["final_record"] or "null")
    final_gold = answer.final_record if answer else phrase.expected_record
    asked = [fields for fields in json.loads(row["asked"] or "[]") if fields]

    scored = Scored(
        phrase_id=phrase.phrase_id,
        groups={
            "voice": row["voice"],
            "sex": _sex(row["voice"]),
            "engine": row["engine"],
            "snr": row["snr"],
            "table": gold_table,
            "difficulty": phrase.difficulty,
        },
        route=None
        if row["input"] == "gold-text-and-table"
        else (gold_table, pred_table),
        defaulted=set(phrase.defaulted),
        has_table=phrase.expected_table is not None,
        needs_question=bool(phrase.missing_fields),
        asked=bool(asked),
        latency={s: float(row[f"latency_{s}_s"] or 0) for s in STAGES},
        questions=len(asked),
        source=row,
    )
    if audio:
        _transcription(scored, row, phrase, answer, rules, terms)
    first_pred = json.loads(row["extracted_record"] or "null")
    scored.first = _fields(
        gold_table, phrase.expected_record, pred_table, first_pred, rules
    )
    scored.final = _fields(
        gold_table, final_gold, pred_table, final_pred, rules, scored.problems
    )
    saved = row["saved"] == "True"
    scored.saved = saved
    if scored.has_table:
        _gaps_and_guesses(scored, phrase, gold_table)
    wrong = any(c["fp"] or c["fn"] for c in scored.final.values())
    scored.exact = not saved if not scored.has_table else saved and not wrong
    scored.silent_error = saved and not asked and not scored.exact
    if scored.needs_question and asked:
        wanted = [set(m.field.split("|")) for m in phrase.missing_fields]
        scored.asked_right = all(group & set(asked[0]) for group in wanted)
    scored.signature = json.dumps(
        [pred_table, saved, _canonical(final_pred)], sort_keys=True, ensure_ascii=False
    )
    return scored


def _sex(voice: str) -> str:
    prefix = voice.split("_", 1)[0]
    return prefix if prefix in SEXES else ""


def _transcription(
    scored: Scored,
    row: dict[str, str],
    phrase: GoldItem,
    answer: GoldItem | None,
    rules: Rules,
    terms: list[Term],
) -> None:
    pairs = [(phrase.text, row["transcript"])]
    if answer is not None and row["reply_transcript"]:
        pairs.append((answer.text, row["reply_transcript"]))
    chars: list[int] = [0, 0]
    weighted = [0.0, 0.0]
    for index, (reference, hypothesis) in enumerate(pairs):
        ref, hyp = normalise(reference, rules), normalise(hypothesis, rules)
        errors, length = _edits(ref, hyp, jiwer.process_words, ref.split())
        if index == 0:
            scored.words = (errors, length)
        else:
            scored.reply_words = (errors, length)
        _add(chars, *_edits(ref, hyp, jiwer.process_characters, list(ref)))
        weights = _term_weights(ref.split(), terms, rules)
        default = rules.transcript.weighted_terms.default_weight
        cost, total = _weighted_edits(ref, hyp, weights, default)
        weighted[0] += cost
        weighted[1] += total
    scored.chars = (chars[0], chars[1])
    scored.weighted = (weighted[0], weighted[1])


def _edits(ref: str, hyp: str, process: Any, units: list[str]) -> tuple[int, int]:
    """Edit operations and reference length; an empty reference costs every
    hypothesis unit as an insertion."""
    if not ref:
        return len(hyp.split() if process is jiwer.process_words else hyp), 0
    out = process(ref, hyp)
    return out.substitutions + out.deletions + out.insertions, len(units)


def _add(total: list[int], errors: int, length: int) -> None:
    total[0] += errors
    total[1] += length


def _domain_terms(rules: Rules) -> list[Term]:
    """The domain terms, normalised as the transcripts are: the schema's
    vocabulary and field hints, and the master-data names and aliases when the
    rules ask for them."""
    current = domain()
    raw = list(current.vocabulary)
    for record_type in current.record_types:
        for decl in record_type.all_fields:
            raw.extend(decl.vocab_hints)
    if "master_data" in rules.transcript.weighted_terms.source:
        seed = yaml.safe_load(MASTER_DATA.read_text(encoding="utf-8")) or {}
        for entries in seed.values():
            for entry in entries or []:
                raw.append(str(entry.get("name", "")))
                raw.extend(str(alias) for alias in entry.get("aliase") or [])
    terms = {tuple(normalise(term, rules).split()) for term in raw}
    return sorted(term for term in terms if term)


def _term_weights(tokens: list[str], terms: list[Term], rules: Rules) -> list[float]:
    """Each reference word's weight: `weight` inside a domain term."""
    declared = rules.transcript.weighted_terms
    marked = [False] * len(tokens)
    for term in terms:
        size = len(term)
        for start in range(len(tokens) - size + 1):
            if tuple(tokens[start : start + size]) == term:
                marked[start : start + size] = [True] * size
    return [declared.weight if m else declared.default_weight for m in marked]


def _weighted_edits(
    ref: str, hyp: str, weights: list[float], default: float
) -> tuple[float, float]:
    """Weighted errors and summed reference weight: a substituted or deleted
    reference word costs its weight, an inserted word the default weight."""
    if not ref:
        return default * len(hyp.split()), 0.0
    errors = 0.0
    for chunk in jiwer.process_words(ref, hyp).alignments[0]:
        if chunk.type in ("substitute", "delete"):
            errors += sum(weights[chunk.ref_start_idx : chunk.ref_end_idx])
        elif chunk.type == "insert":
            errors += default * (chunk.hyp_end_idx - chunk.hyp_start_idx)
    return errors, sum(weights)


# -- transcript normalisation ---------------------------------------------


def normalise(text: str, rules: Rules) -> str:
    """Both sides of a WER comparison, made comparable as declared in
    `config/eval.yaml`: symbols read out, numbers written as words, case
    folded, punctuation and fillers removed."""
    declared = rules.transcript
    for symbol, words in sorted(declared.symbols.items(), key=lambda s: -len(s[0])):
        pattern = rf"(?<![^\W\d_]){re.escape(symbol)}(?![^\W\d_])"
        text = re.sub(pattern, f" {words} ", text, flags=re.IGNORECASE)
    if declared.numbers == "words":
        text = numbers_as_words(text)
    if declared.casefold:
        text = text.casefold()
    if declared.strip_punctuation:
        text = re.sub(r"[^\w\s]", " ", text)
    fillers = {filler.casefold() for filler in declared.fillers}
    return " ".join(word for word in text.split() if word not in fillers)


def numbers_as_words(text: str) -> str:
    """Digits as the corpus speaks them: "0,15" null Komma fünfzehn, "28."
    before a month achtundzwanzigsten, "13er" dreizehner, "1" before a noun
    ein and otherwise eins, "100" hundert rather than einhundert."""
    text = re.sub(
        rf"\b(\d+)\.\s+({MONTHS})\b",
        lambda m: f"{num2words(int(m[1]), lang=LANGUAGE, to='ordinal')}n {m[2]}",
        text,
    )
    text = re.sub(r"\b(\d+)er\b", lambda m: f"{_cardinal(m[1])}er", text)
    text = re.sub(
        r"\b(\d+),(\d+)\b",
        lambda m: f"{_cardinal(m[1])} {DECIMAL_WORD} {_fraction(m[2])}",
        text,
    )
    text = re.sub(r"\b1\b(?=\s+[A-ZÄÖÜ])", "ein", text)
    return re.sub(r"\b\d+\b", lambda m: _cardinal(m[0]), text)


def _cardinal(digits: str) -> str:
    words = str(num2words(int(digits), lang=LANGUAGE))
    for prefix in ("einhundert", "eintausend"):
        if words.startswith(prefix):
            return words.removeprefix("ein")
    return words


def _fraction(digits: str) -> str:
    zeros = len(digits) - len(digits.lstrip("0"))
    rest = digits.lstrip("0")
    return " ".join([_cardinal("0")] * zeros + ([_cardinal(rest)] if rest else []))


# -- field comparison ------------------------------------------------------


def _fields(
    gold_table: str,
    gold: Record | None,
    pred_table: str,
    pred: Record | None,
    rules: Rules,
    problems: list[str] | None = None,
) -> dict[str, Counter[str]]:
    """tp / fp / fn per `table.field`, and `invented` for a value where the
    gold has none. A record of the wrong table misses every gold value and
    adds every value it has. Wrong values are listed in `problems`."""
    tallies: dict[str, Counter[str]] = defaultdict(Counter)
    seen = problems if problems is not None else []
    if gold_table != NONE and gold is not None:
        theirs = pred if pred_table == gold_table and pred is not None else {}
        record_type = domain().record_type(gold_table)
        _compare_record(record_type, gold, theirs, rules, tallies, seen)
    if pred_table != NONE and pred is not None and pred_table != gold_table:
        record_type = domain().record_type(pred_table)
        _compare_record(record_type, {}, pred, rules, tallies, seen)
    return dict(tallies)


def _compare_record(
    record_type: RecordTypeDecl,
    gold: Record,
    pred: Record,
    rules: Rules,
    tallies: dict[str, Counter[str]],
    problems: list[str],
) -> None:
    def tally(decl: Any, g: Any, p: Any) -> None:
        result = compare(
            decl,
            g,
            _value(p),
            rules,
            record_type_id=record_type.id,
            spoken_on=REFERENCE_DATE,
        )
        key = f"{record_type.id}.{decl.name}"
        _count(tallies[key], result)
        if result.match != Match.BOTH_ABSENT and not result.correct:
            shown = json.dumps(_canonical(p), ensure_ascii=False)
            problems.append(f"{key} ({result.match}): gold {g!r}, got {shown}")

    for decl in record_type.fields:
        tally(decl, gold.get(decl.name), pred.get(decl.name))
    repeat = record_type.repeat
    if repeat is not None:
        pairs = _pair(
            repeat, gold.get(repeat.name) or [], pred.get(repeat.name) or [], rules
        )
        for gold_entry, pred_entry in pairs:
            for decl in repeat.fields:
                tally(decl, gold_entry.get(decl.name), pred_entry.get(decl.name))


def _pair(
    repeat: RepeatDecl, gold: list[Record], pred: list[Record], rules: Rules
) -> list[tuple[Record, Record]]:
    """Gold and predicted entries matched by their first field, so the order
    products were named in does not matter; the rest in order."""
    key = repeat.fields[0]
    left = list(pred)
    pairs: list[tuple[Record, Record]] = []
    for entry in gold:
        match = next(
            (
                p
                for p in left
                if compare(
                    key, entry.get(key.name), _value(p.get(key.name)), rules
                ).correct
            ),
            left[0] if left else {},
        )
        if match in left:
            left.remove(match)
        pairs.append((entry, match))
    return pairs + [({}, p) for p in left]


def _count(counter: Counter[str], result: Comparison) -> None:
    if result.match == Match.BOTH_ABSENT:
        return
    if result.correct:
        counter["tp"] += 1
        return
    if result.match != Match.PRED_ABSENT:
        counter["fp"] += 1
    if result.match == Match.GOLD_ABSENT:
        counter["invented"] += 1
    if result.match != Match.GOLD_ABSENT:
        counter["fn"] += 1


def _gaps_and_guesses(scored: Scored, phrase: GoldItem, gold_table: str) -> None:
    """Required-field accuracy, completeness, invented values and guessed
    gaps of one session whose gold has a record."""
    record_type = domain().record_type(gold_table)
    units = [[name] for name in record_type.required_field_names()]
    units += [list(group.fields) for group in record_type.require_one_of]
    correct = filled = total = 0
    for unit in units:
        counts = [scored.final.get(f"{gold_table}.{name}", Counter()) for name in unit]
        if not any(c["tp"] + c["fn"] for c in counts):
            continue  # the gold has no value here either
        total += 1
        filled += any(c["tp"] + c["fp"] for c in counts)
        correct += all(not c["fp"] and not c["fn"] for c in counts) and any(
            c["tp"] for c in counts
        )
    scored.required = (correct, total)
    scored.filled = (filled, total)
    prefix = f"{gold_table}."
    scored.invented = any(
        c["invented"] for key, c in scored.final.items() if key.startswith(prefix)
    )
    omitted = {
        f"{prefix}{name}" for m in phrase.missing_fields for name in m.field.split("|")
    }
    scored.guessed_missing = any(
        scored.first.get(key, Counter())["invented"] for key in omitted
    )


def _value(value: Any) -> Any:
    """A matched master-data entry by its name, as the gold labels it."""
    if isinstance(value, dict) and "name" in value and "id" in value:
        return value["name"]
    return value


def _canonical(value: Any) -> Any:
    if isinstance(value, dict) and "name" in value and "id" in value:
        return value["name"]
    if isinstance(value, dict) and set(value) == {"value", "unit"}:
        return f"{_number(value['value'])} {value['unit'] or ''}".strip()
    if isinstance(value, dict):
        return {key: _canonical(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_canonical(item) for item in value]
    return value


def _number(value: Any) -> str:
    try:
        return format(Decimal(str(value)).normalize(), "f")
    except InvalidOperation:
        return str(value)


# -- metrics ----------------------------------------------------------------

Metric = Callable[[list[Scored]], float | None]


def _ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def _sum_counts(
    rows: Iterable[Scored], part: str, skip_defaulted: bool = False
) -> Counter[str]:
    total: Counter[str] = Counter()
    for row in rows:
        for name, counts in getattr(row, part).items():
            if skip_defaulted and name.split(".", 1)[1] in row.defaulted:
                continue
            total.update(counts)
    return total


def prf(counts: Counter[str]) -> dict[str, float | None]:
    tp, fp, fn = counts["tp"], counts["fp"], counts["fn"]
    return {
        "precision": _ratio(tp, tp + fp),
        "recall": _ratio(tp, tp + fn),
        "f1": _ratio(2 * tp, 2 * tp + fp + fn),
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


def _error_rate(rows: list[Scored], *attributes: str) -> float | None:
    pairs = [
        getattr(r, a) for r in rows for a in attributes if getattr(r, a) is not None
    ]
    total = sum(p[1] for p in pairs)
    return sum(p[0] for p in pairs) / total if total else None


def _share(rows: list[Scored], attribute: str) -> float | None:
    pairs = [getattr(r, attribute) for r in rows]
    return _ratio(sum(p[0] for p in pairs), sum(p[1] for p in pairs))


def _length(rows: list[Scored], *attributes: str) -> int:
    pairs = [getattr(r, a) for r in rows for a in attributes]
    return int(sum(p[1] for p in pairs if p is not None))


def _mean(flags: list[bool]) -> float | None:
    return _ratio(sum(flags), len(flags))


def routing_macro_f1(rows: list[Scored]) -> float | None:
    pairs = [r.route for r in rows if r.route is not None]
    if not pairs:
        return None
    labels = {label for pair in pairs for label in pair}
    scores = []
    for label in labels:
        tp = sum(g == p == label for g, p in pairs)
        fp = sum(p == label != g for g, p in pairs)
        fn = sum(g == label != p for g, p in pairs)
        scores.append(2 * tp / (2 * tp + fp + fn))
    return sum(scores) / len(scores)


METRICS: dict[str, Metric] = {
    "wer": lambda rows: _error_rate(rows, "words", "reply_words"),
    "wer_phrases": lambda rows: _error_rate(rows, "words"),
    "wer_replies": lambda rows: _error_rate(rows, "reply_words"),
    "cer": lambda rows: _error_rate(rows, "chars"),
    "term_weighted_er": lambda rows: _error_rate(rows, "weighted"),
    "routing_accuracy": lambda rows: _mean(
        [r.route[0] == r.route[1] for r in rows if r.route]
    ),
    "routing_macro_f1": routing_macro_f1,
    "field_f1_first": lambda rows: prf(_sum_counts(rows, "first"))["f1"],
    "field_f1_final": lambda rows: prf(_sum_counts(rows, "final"))["f1"],
    "field_f1_final_without_defaults": lambda rows: prf(
        _sum_counts(rows, "final", skip_defaulted=True)
    )["f1"],
    "field_macro_f1_final": lambda rows: _macro_f1(rows, "final"),
    "required_field_accuracy": lambda rows: _share(rows, "required"),
    "completeness": lambda rows: _share(rows, "filled"),
    "record_exact_match": lambda rows: _mean([r.exact for r in rows]),
    "saved_rate": lambda rows: _mean([r.saved for r in rows if r.has_table]),
    "asked_when_needed": lambda rows: _mean(
        [r.asked for r in rows if r.needs_question]
    ),
    "asked_right_field": lambda rows: _mean(
        [bool(r.asked_right) for r in rows if r.asked_right is not None]
    ),
    "asked_unnecessarily": lambda rows: _mean(
        [r.asked for r in rows if r.has_table and not r.needs_question]
    ),
    "silent_error_rate": lambda rows: _mean([r.silent_error for r in rows]),
    "invented_value_rate": lambda rows: _mean(
        [r.invented for r in rows if r.has_table]
    ),
    "guessed_missing_rate": lambda rows: _mean(
        [r.guessed_missing for r in rows if r.needs_question and r.has_table]
    ),
}

DENOMINATORS: dict[str, Callable[[list[Scored]], int]] = {
    "wer": lambda rows: _length(rows, "words", "reply_words"),
    "wer_phrases": lambda rows: _length(rows, "words"),
    "wer_replies": lambda rows: _length(rows, "reply_words"),
    "cer": lambda rows: _length(rows, "chars"),
    "term_weighted_er": lambda rows: _length(rows, "words", "reply_words"),
    "routing_accuracy": lambda rows: sum(r.route is not None for r in rows),
    "routing_macro_f1": lambda rows: sum(r.route is not None for r in rows),
    "asked_when_needed": lambda rows: sum(r.needs_question for r in rows),
    "asked_right_field": lambda rows: sum(r.asked_right is not None for r in rows),
    "asked_unnecessarily": lambda rows: sum(
        r.has_table and not r.needs_question for r in rows
    ),
    "required_field_accuracy": lambda rows: _length(rows, "required"),
    "completeness": lambda rows: _length(rows, "filled"),
    "saved_rate": lambda rows: sum(r.has_table for r in rows),
    "invented_value_rate": lambda rows: sum(r.has_table for r in rows),
    "guessed_missing_rate": lambda rows: sum(
        r.needs_question and r.has_table for r in rows
    ),
}


def _macro_f1(rows: list[Scored], part: str) -> float | None:
    per = _per_field(rows, part)["per_field"]
    scores = [m["f1"] for m in per.values() if m["f1"] is not None]
    return sum(scores) / len(scores) if scores else None


def _group_metrics(
    rules: Rules,
) -> tuple[dict[str, Metric], dict[str, Callable[[list[Scored]], int]]]:
    """F1 over a report group's fields, and the share of its tables'
    sessions with every one of those fields right."""
    metrics: dict[str, Metric] = {}
    sizes: dict[str, Callable[[list[Scored]], int]] = {}
    for name, group in rules.report_groups.items():
        keys = frozenset(group.fields)
        tables = frozenset(key.split(".", 1)[0] for key in keys)

        def f1(rows: list[Scored], keys: frozenset[str] = keys) -> float | None:
            return prf(_sum_keys(rows, keys))["f1"]

        def all_right(
            rows: list[Scored],
            keys: frozenset[str] = keys,
            tables: frozenset[str] = tables,
        ) -> float | None:
            return _mean([_right(r, keys) for r in rows if r.groups["table"] in tables])

        def size(rows: list[Scored], tables: frozenset[str] = tables) -> int:
            return sum(r.groups["table"] in tables for r in rows)

        metrics[f"{name}_f1"] = f1
        metrics[f"{name}_all_correct"] = all_right
        sizes[f"{name}_f1"] = sizes[f"{name}_all_correct"] = size
    return metrics, sizes


def _sum_keys(rows: Iterable[Scored], keys: frozenset[str]) -> Counter[str]:
    total: Counter[str] = Counter()
    for row in rows:
        for key in keys:
            total.update(row.final.get(key, Counter()))
    return total


def _right(row: Scored, keys: frozenset[str]) -> bool:
    return all(
        not c["fp"] and not c["fn"] for c in (row.final.get(k, Counter()) for k in keys)
    )


def _with_intervals(
    rows: list[Scored], rules: Rules, resamples: int, seed: int
) -> dict[str, Any]:
    """Each metric with its n and a percentile bootstrap 95 % interval,
    resampling phrases with replacement."""
    groups, sizes = _group_metrics(rules)
    metrics = {**METRICS, **groups}
    denominators = {**DENOMINATORS, **sizes}
    by_phrase: dict[str, list[Scored]] = defaultdict(list)
    for row in rows:
        by_phrase[row.phrase_id].append(row)
    phrases = sorted(by_phrase)
    rng = np.random.default_rng(seed)
    samples: dict[str, list[float]] = {name: [] for name in metrics}
    for _ in range(resamples):
        drawn = rng.choice(len(phrases), size=len(phrases), replace=True)
        resampled = [row for i in drawn for row in by_phrase[phrases[i]]]
        for name, metric in metrics.items():
            value = metric(resampled)
            if value is not None:
                samples[name].append(value)
    out: dict[str, Any] = {}
    for name, metric in metrics.items():
        values = samples[name]
        interval = (
            [float(v) for v in np.percentile(values, [2.5, 97.5])] if values else None
        )
        out[name] = {
            "value": metric(rows),
            "n": denominators.get(name, len)(rows),
            "ci95": interval,
        }
    return out


def _routing_per_type(rows: list[Scored]) -> dict[str, dict[str, Any]]:
    pairs = [r.route for r in rows if r.route is not None]
    labels = sorted({label for pair in pairs for label in pair})
    return {
        label: prf(
            Counter(
                tp=sum(g == p == label for g, p in pairs),
                fp=sum(p == label != g for g, p in pairs),
                fn=sum(g == label != p for g, p in pairs),
            )
        )
        for label in labels
    }


def _report_groups(rows: list[Scored], rules: Rules) -> dict[str, Any]:
    out = {}
    for name, group in rules.report_groups.items():
        keys = frozenset(group.fields)
        out[name] = {
            "label": group.label,
            "all": prf(_sum_keys(rows, keys)),
            "per_field": {key: prf(_sum_keys(rows, frozenset([key]))) for key in keys},
        }
    return out


def _questions(rows: list[Scored]) -> dict[str, Any]:
    """How many questions sessions took: all, and those that saved."""

    def spread(selected: list[Scored]) -> dict[str, int]:
        counts = Counter(r.questions for r in selected)
        return {str(k): counts[k] for k in sorted(counts)}

    return {
        "all": spread(rows),
        "saved": spread([r for r in rows if r.saved]),
        "mean": _ratio_float(sum(r.questions for r in rows), len(rows)),
    }


def _confusion(rows: list[Scored]) -> dict[str, dict[str, int]]:
    matrix: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for row in rows:
        if row.route is not None:
            matrix[row.route[0]][row.route[1]] += 1
    return {gold: dict(preds) for gold, preds in sorted(matrix.items())}


def _per_field(rows: list[Scored], part: str) -> dict[str, Any]:
    names = sorted(
        {
            name
            for row in rows
            for name, c in getattr(row, part).items()
            if c["tp"] + c["fp"] + c["fn"]
        }
    )
    per = {
        name: prf(
            sum((Counter(getattr(r, part).get(name, {})) for r in rows), Counter())
        )
        for name in names
    }
    scores = [m["f1"] for m in per.values() if m["f1"] is not None]
    return {
        "all": prf(_sum_counts(rows, part)),
        "macro_f1": sum(scores) / len(scores) if scores else None,
        "per_field": per,
    }


def _consistency(rows: list[Scored]) -> dict[str, Any]:
    """How often each phrase came out the same across voices and repeats:
    the share of its runs that agree with its most common outcome."""
    runs: dict[str, list[str]] = defaultdict(list)
    for row in rows:
        runs[row.phrase_id].append(row.signature)
    shares = {
        pid: Counter(sigs).most_common(1)[0][1] / len(sigs)
        for pid, sigs in runs.items()
        if len(sigs) > 1
    }
    return {
        "phrases_with_several_runs": len(shares),
        "mean_agreement": _ratio_float(sum(shares.values()), len(shares)),
        "fully_consistent": sum(share == 1 for share in shares.values()),
        "per_phrase": dict(sorted(shares.items())),
    }


def _ratio_float(numerator: float, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def _latency(rows: list[Scored]) -> dict[str, dict[str, float]]:
    out = {}
    for stage in STAGES:
        values = [r.latency[stage] for r in rows if r.latency.get(stage)]
        if values:
            p50, p95 = np.percentile(values, [50, 95])
            out[stage] = {"p50": float(p50), "p95": float(p95), "n": len(values)}
    return out


def _breakdown(rows: list[Scored], key: str) -> dict[str, Any]:
    groups: dict[str, list[Scored]] = defaultdict(list)
    for row in rows:
        groups[row.groups[key]].append(row)
    if set(groups) == {""}:
        return {}
    shown = [
        "wer",
        "cer",
        "routing_accuracy",
        "field_f1_final",
        "required_field_accuracy",
        "completeness",
        "record_exact_match",
        "asked_when_needed",
        "asked_unnecessarily",
        "silent_error_rate",
    ]
    return {
        value or "(none)": {
            "n": len(members),
            **{m: METRICS[m](members) for m in shown},
        }
        for value, members in sorted(groups.items())
    }


# -- error table --------------------------------------------------------------

ERROR_COLUMNS = [
    "phrase_id", "voice", "repeat", "file", "gold_table", "routed_table",
    "saved", "reason", "asked", "gold_text", "transcript", "gold_reply",
    "reply_transcript", "problems", "cause", "note",
]  # fmt: skip
CAUSES = "asr | routing | extraction | clarification | validation | gold | tts"


def _write_errors(path: Path, rows: list[Scored], gold: dict[str, GoldItem]) -> None:
    """Every session that did not end correctly, for the error analysis.
    `cause` is left empty: it is filled in by hand, one of CAUSES."""
    with path.open("w", encoding="utf-8-sig", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=ERROR_COLUMNS)
        writer.writeheader()
        for row in rows:
            if row.exact:
                continue
            source = row.source
            answer = gold.get(f"{row.phrase_id}-a")
            writer.writerow(
                {
                    "phrase_id": row.phrase_id,
                    "voice": source["voice"],
                    "repeat": source["repeat"],
                    "file": source["file"],
                    "gold_table": row.groups["table"],
                    "routed_table": source["routed_table"] or NONE,
                    "saved": source["saved"],
                    "reason": source["reason"],
                    "asked": source["asked"],
                    "gold_text": gold[row.phrase_id].text,
                    "transcript": source["transcript"],
                    "gold_reply": answer.text if answer else "",
                    "reply_transcript": source["reply_transcript"],
                    "problems": "\n".join(row.problems),
                    "cause": "",
                    "note": "",
                }
            )


# -- printing ---------------------------------------------------------------


def _print(report: dict[str, Any]) -> None:
    print(f"{report['results']}  ({report['input']}, {report['set']} set)")
    rows, phrases, failed = report["rows"], report["phrases"], report["rows_failed"]
    print(f"{rows} rows, {phrases} phrases, {failed} failed")
    print("\nmetric" + " " * 30 + "value    n     95% CI (bootstrap by phrase)")
    for name, m in report["metrics"].items():
        ci = m["ci95"]
        shown = f"[{ci[0]:.3f}, {ci[1]:.3f}]" if ci else "-"
        print(f"  {name:32} {_fmt(m['value']):>7} {m['n']:>5}   {shown}")
    if report["confusion"]:
        print("\nrouting confusion (rows gold, columns predicted)")
        confusion = report["confusion"]
        labels = sorted(
            {p for preds in confusion.values() for p in preds} | set(confusion)
        )
        print("  " + " " * 15 + "".join(f"{label[:8]:>9}" for label in labels))
        for gold, preds in report["confusion"].items():
            print(
                f"  {gold[:15]:15}" + "".join(f"{preds.get(p, 0):>9}" for p in labels)
            )
    per_type = report["routing_per_type"]
    if per_type:
        print("\nrouting per type        precision  recall     F1")
        for label, m in per_type.items():
            cells = (_fmt(m["precision"]), _fmt(m["recall"]), _fmt(m["f1"]))
            print(f"  {label:20} {cells[0]:>9} {cells[1]:>7} {cells[2]:>6}")
    for group in report["report_groups"].values():
        m = group["all"]
        print(f"\n{group['label']}: F1 {_fmt(m['f1'])} ({m['tp']}/{m['fp']}/{m['fn']})")
    q = report["questions"]
    print(f"\nquestions per session: {q['all']} (saved: {q['saved']})")
    print("\nfields, final record (tp/fp/fn)")
    for name, m in report["fields_final"]["per_field"].items():
        print(f"  {name:38} F1 {_fmt(m['f1']):>6}   {m['tp']}/{m['fp']}/{m['fn']}")
    c = report["consistency"]
    same, several = c["fully_consistent"], c["phrases_with_several_runs"]
    print(
        f"\nconsistency: {same}/{several} phrases identical across runs, "
        f"mean agreement {_fmt(c['mean_agreement'])}"
    )
    print("\nlatency (s)        p50      p95")
    for stage, m in report["latency_s"].items():
        print(f"  {stage:14} {m['p50']:8.2f} {m['p95']:8.2f}")
    for key, groups in report["breakdown"].items():
        if not groups:
            continue
        print(f"\nby {key}")
        for value, m in groups.items():
            figures = "  ".join(f"{k}={_fmt(v)}" for k, v in m.items() if k != "n")
            print(f"  {value:16} n={m['n']:<4} {figures}")


def _fmt(value: float | None) -> str:
    return "-" if value is None else f"{value:.3f}"


if __name__ == "__main__":
    sys.exit(main())
