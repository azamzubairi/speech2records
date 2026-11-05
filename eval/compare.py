"""Compare two runs of the same inputs: the paired difference B minus A.

    uv run python eval/compare.py A.csv B.csv [--bootstrap 1000] [--seed 0]

The E4 ablation: A without clarification (`--max-turns 1`), B with it. Rows
are paired by phrase, voice, SNR and repeat; only pairs in both runs count.
Each metric is reported for A, for B, and as B minus A, with a 95 % bootstrap
interval resampled by phrase. Writes `<B>.vs.<A>.json` beside B.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from gold_schema import ROOT
from score import METRICS, Scored, _domain_terms, _gold, _rows, _score

from s2r.eval.rules import load_rules

COMPARED = (
    "completeness",
    "required_field_accuracy",
    "field_f1_final",
    "record_exact_match",
    "saved_rate",
    "silent_error_rate",
    "invented_value_rate",
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("a", type=Path)
    parser.add_argument("b", type=Path)
    parser.add_argument("--bootstrap", type=int, default=1000, help="resamples")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    a, b, meta = _scored(args.a), _scored(args.b), _meta(args.a, args.b)
    common = sorted(set(a) & set(b))
    if not common:
        print("The two runs share no finished rows.", file=sys.stderr)
        return 1
    pairs = [(a[key], b[key]) for key in common]
    report = {
        "a": str(args.a),
        "b": str(args.b),
        **meta,
        "pairs": len(pairs),
        "only_in_a": len(set(a) - set(b)),
        "only_in_b": len(set(b) - set(a)),
        "phrases": len({x.phrase_id for x, _ in pairs}),
        "bootstrap": {"resamples": args.bootstrap, "seed": args.seed},
        "metrics": _intervals(pairs, args.bootstrap, args.seed),
        "questions_mean": {
            "a": sum(x.questions for x, _ in pairs) / len(pairs),
            "b": sum(y.questions for _, y in pairs) / len(pairs),
        },
    }
    out = args.b.with_name(f"{args.b.stem}.vs.{args.a.stem}.json")
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    _print(report)
    print(f"\nWritten to {out}")
    return 0


def _scored(path: Path) -> dict[tuple[str, ...], Scored]:
    meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    rules = load_rules(ROOT / "config" / "eval.yaml")
    gold, terms = _gold(meta["set"]), _domain_terms(rules)
    rows, _ = _rows(path)
    audio = meta["input"] == "audio"
    return {
        (row["phrase_id"], row["voice"], row["snr"], row["repeat"]): _score(
            row, gold, rules, audio, terms
        )
        for row in rows
    }


def _meta(a: Path, b: Path) -> dict[str, Any]:
    first, second = (
        json.loads(p.with_suffix(".json").read_text(encoding="utf-8")) for p in (a, b)
    )
    if (first["input"], first["set"]) != (second["input"], second["set"]):
        raise SystemExit("the two runs differ in input or set; nothing to pair")
    return {
        "input": first["input"],
        "set": first["set"],
        "max_turns": {"a": first.get("max_turns"), "b": second.get("max_turns")},
    }


def _intervals(
    pairs: list[tuple[Scored, Scored]], resamples: int, seed: int
) -> dict[str, Any]:
    by_phrase: dict[str, list[tuple[Scored, Scored]]] = defaultdict(list)
    for pair in pairs:
        by_phrase[pair[0].phrase_id].append(pair)
    phrases = sorted(by_phrase)
    rng = np.random.default_rng(seed)
    samples: dict[str, list[float]] = {name: [] for name in COMPARED}
    for _ in range(resamples):
        drawn = rng.choice(len(phrases), size=len(phrases), replace=True)
        resampled = [pair for i in drawn for pair in by_phrase[phrases[i]]]
        for name in COMPARED:
            difference = _difference(name, resampled)
            if difference is not None:
                samples[name].append(difference)
    out = {}
    for name in COMPARED:
        values = samples[name]
        out[name] = {
            "a": METRICS[name]([x for x, _ in pairs]),
            "b": METRICS[name]([y for _, y in pairs]),
            "b_minus_a": _difference(name, pairs),
            "ci95": [float(v) for v in np.percentile(values, [2.5, 97.5])]
            if values
            else None,
        }
    return out


def _difference(name: str, pairs: list[tuple[Scored, Scored]]) -> float | None:
    a = METRICS[name]([x for x, _ in pairs])
    b = METRICS[name]([y for _, y in pairs])
    return None if a is None or b is None else b - a


def _print(report: dict[str, Any]) -> None:
    turns = report["max_turns"]
    print(f"{report['pairs']} paired rows, {report['phrases']} phrases")
    print(f"A = {report['a']} (max turns {turns['a']})")
    print(f"B = {report['b']} (max turns {turns['b']})")
    print("\nmetric" + " " * 22 + "A        B      B-A     95% CI")
    for name, m in report["metrics"].items():
        ci = m["ci95"]
        shown = f"[{ci[0]:+.3f}, {ci[1]:+.3f}]" if ci else "-"
        cells = [_fmt(m["a"]), _fmt(m["b"]), _fmt(m["b_minus_a"], signed=True)]
        print(f"  {name:24} {cells[0]:>7} {cells[1]:>7} {cells[2]:>8}   {shown}")
    q = report["questions_mean"]
    print(f"\nquestions per session: A {q['a']:.3f}, B {q['b']:.3f}")


def _fmt(value: float | None, signed: bool = False) -> str:
    if value is None:
        return "-"
    return f"{value:+.3f}" if signed else f"{value:.3f}"


if __name__ == "__main__":
    sys.exit(main())
