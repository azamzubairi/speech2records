"""Score a results file from `run_eval.py` against the gold labels.

    uv run python eval/score.py eval/results/<run>.csv [--bootstrap 1000] [--seed 0]

Reports, each with n and, where it is a rate, a 95 % bootstrap confidence
interval resampled by phrase (all voices and repeats of a phrase move
together, because they are not independent):

* WER and CER of the transcripts (audio input only), computed with jiwer after
  the normalisation `config/eval.yaml` declares, applied to both sides;
* routing accuracy, macro-F1 and the confusion matrix;
* field-level precision, recall and F1, per field and overall, for the first
  extraction and for the final record, compared with the declared equivalence
  rules (`s2r.eval.equivalence`); record exact match;
* clarification: asked when needed, asked about the right field, asked
  unnecessarily; silent errors (a wrong record saved without asking);
* consistency of each phrase's outcome across voices and repeats;
* latency p50 and p95 per stage;
* the main figures broken down by voice, engine, SNR and table.

Writes everything, unrounded, to `<run>.scores.json` beside the results.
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
from gold_schema import REFERENCE_DATE, ROOT, GoldItem, Record, domain
from num2words import num2words  # type: ignore[import-untyped]

from s2r.eval.equivalence import Comparison, Match, compare
from s2r.eval.rules import Rules, load_rules
from s2r.schema import RecordTypeDecl, RepeatDecl

HERE = Path(__file__).resolve().parent
NONE = "none"
STAGES = ("asr", "routing", "extraction", "clarification", "write", "total")
GROUPS = ("voice", "engine", "snr", "table")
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
    """(errors, reference words) over the phrase and its reply."""
    chars: tuple[int, int] | None = None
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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("results", type=Path)
    parser.add_argument("--bootstrap", type=int, default=1000, help="resamples")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    meta = json.loads(args.results.with_suffix(".json").read_text(encoding="utf-8"))
    rules = load_rules(ROOT / "config" / "eval.yaml")
    gold = _gold(meta["set"])
    rows, failed = _rows(args.results)
    audio = meta["input"] == "audio"
    scored = [_score(row, gold, rules, audio) for row in rows]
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
        "metrics": _with_intervals(scored, args.bootstrap, args.seed),
        "confusion": _confusion(scored),
        "fields_final": _per_field(scored, "final"),
        "fields_first": _per_field(scored, "first"),
        "consistency": _consistency(scored),
        "latency_s": _latency(scored),
        "breakdown": {key: _breakdown(scored, key) for key in GROUPS},
    }
    out = args.results.with_name(args.results.stem + ".scores.json")
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", "utf-8")
    _print(report)
    print(f"\nWritten to {out}")
    return 0


# -- reading -------------------------------------------------------------


def _gold(split: str) -> dict[str, GoldItem]:
    lines = (HERE / f"gold_{split}.jsonl").read_text(encoding="utf-8").splitlines()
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
    row: dict[str, str], gold: dict[str, GoldItem], rules: Rules, audio: bool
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
            "engine": row["engine"],
            "snr": row["snr"],
            "table": gold_table,
        },
        route=None
        if row["input"] == "gold-text-and-table"
        else (gold_table, pred_table),
        defaulted=set(phrase.defaulted),
        has_table=phrase.expected_table is not None,
        needs_question=bool(phrase.missing_fields),
        asked=bool(asked),
        latency={s: float(row[f"latency_{s}_s"] or 0) for s in STAGES},
    )
    if audio:
        scored.words, scored.chars = _transcription(row, phrase, answer, rules)
    first_pred = json.loads(row["extracted_record"] or "null")
    scored.first = _fields(
        gold_table, phrase.expected_record, pred_table, first_pred, rules
    )
    scored.final = _fields(gold_table, final_gold, pred_table, final_pred, rules)
    saved = row["saved"] == "True"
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


def _transcription(
    row: dict[str, str], phrase: GoldItem, answer: GoldItem | None, rules: Rules
) -> tuple[tuple[int, int], tuple[int, int]]:
    pairs = [(phrase.text, row["transcript"])]
    if answer is not None and row["reply_transcript"]:
        pairs.append((answer.text, row["reply_transcript"]))
    words, chars = [0, 0], [0, 0]
    for reference, hypothesis in pairs:
        ref, hyp = normalise(reference, rules), normalise(hypothesis, rules)
        _add(words, *_edits(ref, hyp, jiwer.process_words, ref.split()))
        _add(chars, *_edits(ref, hyp, jiwer.process_characters, list(ref)))
    return (words[0], words[1]), (chars[0], chars[1])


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
) -> dict[str, Counter[str]]:
    """tp / fp / fn per `table.field`. A record of the wrong table misses
    every gold value and adds every value it has."""
    tallies: dict[str, Counter[str]] = defaultdict(Counter)
    if gold_table != NONE and gold is not None:
        theirs = pred if pred_table == gold_table and pred is not None else {}
        _compare_record(domain().record_type(gold_table), gold, theirs, rules, tallies)
    if pred_table != NONE and pred is not None and pred_table != gold_table:
        _compare_record(domain().record_type(pred_table), {}, pred, rules, tallies)
    return dict(tallies)


def _compare_record(
    record_type: RecordTypeDecl,
    gold: Record,
    pred: Record,
    rules: Rules,
    tallies: dict[str, Counter[str]],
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
        _count(tallies[f"{record_type.id}.{decl.name}"], result)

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
    if result.match != Match.GOLD_ABSENT:
        counter["fn"] += 1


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


def _error_rate(rows: list[Scored], attribute: str) -> float | None:
    pairs = [getattr(r, attribute) for r in rows if getattr(r, attribute) is not None]
    return _ratio(sum(p[0] for p in pairs), sum(p[1] for p in pairs))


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
    "wer": lambda rows: _error_rate(rows, "words"),
    "cer": lambda rows: _error_rate(rows, "chars"),
    "routing_accuracy": lambda rows: _mean(
        [r.route[0] == r.route[1] for r in rows if r.route]
    ),
    "routing_macro_f1": routing_macro_f1,
    "field_f1_first": lambda rows: prf(_sum_counts(rows, "first"))["f1"],
    "field_f1_final": lambda rows: prf(_sum_counts(rows, "final"))["f1"],
    "field_f1_final_without_defaults": lambda rows: prf(
        _sum_counts(rows, "final", skip_defaulted=True)
    )["f1"],
    "record_exact_match": lambda rows: _mean([r.exact for r in rows]),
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
}

DENOMINATORS: dict[str, Callable[[list[Scored]], int]] = {
    "wer": lambda rows: sum(r.words[1] for r in rows if r.words),
    "cer": lambda rows: sum(r.chars[1] for r in rows if r.chars),
    "routing_accuracy": lambda rows: sum(r.route is not None for r in rows),
    "routing_macro_f1": lambda rows: sum(r.route is not None for r in rows),
    "asked_when_needed": lambda rows: sum(r.needs_question for r in rows),
    "asked_right_field": lambda rows: sum(r.asked_right is not None for r in rows),
    "asked_unnecessarily": lambda rows: sum(
        r.has_table and not r.needs_question for r in rows
    ),
}


def _with_intervals(rows: list[Scored], resamples: int, seed: int) -> dict[str, Any]:
    """Each metric with its n and a percentile bootstrap 95 % interval,
    resampling phrases with replacement."""
    by_phrase: dict[str, list[Scored]] = defaultdict(list)
    for row in rows:
        by_phrase[row.phrase_id].append(row)
    phrases = sorted(by_phrase)
    rng = np.random.default_rng(seed)
    samples: dict[str, list[float]] = {name: [] for name in METRICS}
    for _ in range(resamples):
        drawn = rng.choice(len(phrases), size=len(phrases), replace=True)
        resampled = [row for i in drawn for row in by_phrase[phrases[i]]]
        for name, metric in METRICS.items():
            value = metric(resampled)
            if value is not None:
                samples[name].append(value)
    out: dict[str, Any] = {}
    for name, metric in METRICS.items():
        values = samples[name]
        interval = (
            [float(v) for v in np.percentile(values, [2.5, 97.5])] if values else None
        )
        out[name] = {
            "value": metric(rows),
            "n": DENOMINATORS.get(name, len)(rows),
            "ci95": interval,
        }
    return out


def _confusion(rows: list[Scored]) -> dict[str, dict[str, int]]:
    matrix: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for row in rows:
        if row.route is not None:
            matrix[row.route[0]][row.route[1]] += 1
    return {gold: dict(preds) for gold, preds in sorted(matrix.items())}


def _per_field(rows: list[Scored], part: str) -> dict[str, Any]:
    names = sorted(
        {name for row in rows for name, c in getattr(row, part).items() if c.total()}
    )
    per = {
        name: prf(
            sum((Counter(getattr(r, part).get(name, {})) for r in rows), Counter())
        )
        for name in names
    }
    return {"all": prf(_sum_counts(rows, part)), "per_field": per}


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
        "routing_accuracy",
        "field_f1_final",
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
