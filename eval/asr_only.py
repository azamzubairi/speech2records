"""Transcribe every recording of a manifest with and without the domain prompt.

    uv run python eval/asr_only.py --manifest PATH --set dev|test [--limit N]

The E1 ablation. Whisper alone, no language model. Each file is transcribed
under each condition that applies to it:

* `none`: no prompt at all;
* `domain`: the schema's base prompt, which every first utterance gets;
* `fields` (answers only): the base prompt plus the hints of the fields the
  phrase left out, which a reply gets when the right question was asked.

Transcripts share the cache of `run_eval.py`, so `domain` costs nothing after
an audio run. Writes `eval/results/<timestamp>_asr-only.csv` (one row per file
and condition), a `.json` with what was used, and a `.scores.json` with WER,
CER and the term-weighted rate per condition and kind of recording, and the
paired difference of each condition to `domain`, each with a 95 % bootstrap
interval resampled by phrase (an answer moves with its phrase).
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import platform
import sys
from collections import defaultdict
from collections.abc import Callable
from importlib import metadata
from pathlib import Path
from typing import Any

import jiwer
import numpy as np
from gold_schema import ROOT, GoldItem
from run_eval import (
    CACHE,
    RESULTS,
    TranscriptCache,
    _dataset_version,
    _git,
    _gold,
    _now,
    _write_json,
    default_gold,
)
from score import _domain_terms, _edits, _term_weights, _weighted_edits, normalise

from s2r.config import load_settings
from s2r.eval.rules import Rules, load_rules
from s2r.prompts import load_prompts
from s2r.schema import Domain, load_domain

log = logging.getLogger("asr_only")

CONDITIONS = ("none", "domain", "fields")
COLUMNS = [
    "file", "voice", "phrase_id", "group", "kind", "condition", "prompt",
    "reference", "transcript", "word_errors", "words", "char_errors", "chars",
    "weighted_errors", "weight",
]  # fmt: skip
Rate = Callable[[list[dict[str, Any]]], float | None]


def main() -> int:
    args = _parse()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("faster_whisper").setLevel(logging.WARNING)
    settings = load_settings()
    domain = load_domain(settings.paths.schema_file)
    prompts = load_prompts(settings, domain)
    rules = load_rules(ROOT / "config" / "eval.yaml")
    gold = _gold(default_gold(args.set))
    rows = _manifest_rows(args.manifest, gold)[: args.limit]
    bare = domain.model_copy(update={"asr_prompt": ""})
    caches = {
        "none": TranscriptCache(CACHE, settings, bare, prompts),
        "domain": TranscriptCache(CACHE, settings, domain, prompts),
    }
    terms = _domain_terms(rules)
    out = RESULTS / f"{_now():%Y%m%dT%H%M%S}_asr-only.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    results = []
    for index, row in enumerate(rows, 1):
        for condition in _conditions(row):
            results.append(
                _transcribe(row, condition, caches, domain, gold, rules, terms)
            )
        log.info("%d/%d %s", index, len(rows), row["file"])
    with out.open("w", encoding="utf-8", newline="") as sink:
        writer = csv.DictWriter(sink, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(results)
    meta = _metadata(args, settings, domain, rules, caches, out)
    _write_json(out.with_suffix(".json"), meta)
    report = _report(results, args.bootstrap, args.seed)
    report["domain_terms"] = len(terms)
    scores = out.with_name(out.stem + ".scores.json")
    scores.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    _print(report)
    print(f"\nWritten to {out} and {scores}")
    return 0


def _parse() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--set", choices=("dev", "test"), required=True)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--bootstrap", type=int, default=1000, help="resamples")
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def _manifest_rows(manifest: Path, gold: dict[str, GoldItem]) -> list[dict[str, str]]:
    manifest = manifest.resolve()
    with manifest.open(encoding="utf-8", newline="") as source:
        rows = [r for r in csv.DictReader(source) if r["phrase_id"] in gold]
    for row in rows:
        row["path"] = str(manifest.parent / row["file"])
    return rows


def _conditions(row: dict[str, str]) -> tuple[str, ...]:
    return CONDITIONS if row["parent_id"] else CONDITIONS[:2]


def _transcribe(
    row: dict[str, str],
    condition: str,
    caches: dict[str, TranscriptCache],
    domain: Domain,
    gold: dict[str, GoldItem],
    rules: Rules,
    terms: list[tuple[str, ...]],
) -> dict[str, Any]:
    record_type, pending = None, []
    if condition == "fields":
        parent = gold[row["parent_id"]]
        if parent.expected_table is not None:
            record_type = domain.record_type(parent.expected_table)
            pending = [n for m in parent.missing_fields for n in m.field.split("|")]
    cache = caches["none" if condition == "none" else "domain"]
    heard = cache(Path(row["path"]), record_type, pending)
    reference = gold[row["phrase_id"]].text
    ref, hyp = normalise(reference, rules), normalise(heard.text, rules)
    words = _edits(ref, hyp, jiwer.process_words, ref.split())
    chars = _edits(ref, hyp, jiwer.process_characters, list(ref))
    weights = _term_weights(ref.split(), terms, rules)
    default = rules.transcript.weighted_terms.default_weight
    weighted = _weighted_edits(ref, hyp, weights, default)
    return {
        "file": row["file"],
        "voice": row["voice"],
        "phrase_id": row["phrase_id"],
        "group": row["parent_id"] or row["phrase_id"],
        "kind": "answer" if row["parent_id"] else "phrase",
        "condition": condition,
        "prompt": heard.prompt,
        "reference": reference,
        "transcript": heard.text,
        "word_errors": words[0],
        "words": words[1],
        "char_errors": chars[0],
        "chars": chars[1],
        "weighted_errors": weighted[0],
        "weight": weighted[1],
    }


# -- scoring -------------------------------------------------------------------

RATES = {
    "wer": ("word_errors", "words"),
    "cer": ("char_errors", "chars"),
    "term_weighted_er": ("weighted_errors", "weight"),
}


def _rate(errors: str, size: str) -> Rate:
    def rate(rows: list[dict[str, Any]]) -> float | None:
        total = sum(float(r[size]) for r in rows)
        return sum(float(r[errors]) for r in rows) / total if total else None

    return rate


def _report(results: list[dict[str, Any]], resamples: int, seed: int) -> dict[str, Any]:
    """Each rate per condition and kind, and its difference to `domain` on
    the same files, with bootstrap intervals by phrase."""
    cells: dict[str, Rate] = {}
    for kind in ("phrase", "answer", "all"):
        for condition in CONDITIONS:
            if condition == "fields" and kind != "answer":
                continue  # only answers are primed with fields
            chosen = _select(condition, kind)
            for name, (errors, size) in RATES.items():
                rate = _rate(errors, size)
                cells[f"{kind}.{condition}.{name}"] = _on(chosen, rate)
                if condition != "domain":
                    base = _select("domain", kind)
                    cells[f"{kind}.{condition}-domain.{name}"] = _difference(
                        chosen, base, rate
                    )
    return {
        "files": len({r["file"] for r in results}),
        "phrases": len({r["group"] for r in results}),
        "bootstrap": {"resamples": resamples, "seed": seed},
        "metrics": _intervals(results, cells, resamples, seed),
    }


def _select(condition: str, kind: str) -> Callable[[dict[str, Any]], bool]:
    def chosen(row: dict[str, Any]) -> bool:
        return row["condition"] == condition and kind in ("all", row["kind"])

    return chosen


def _on(chosen: Callable[[dict[str, Any]], bool], rate: Rate) -> Rate:
    return lambda rows: rate([r for r in rows if chosen(r)])


def _difference(
    chosen: Callable[[dict[str, Any]], bool],
    base: Callable[[dict[str, Any]], bool],
    rate: Rate,
) -> Rate:
    """The rate under `chosen` minus the rate under `base`, on the files that
    have both."""

    def difference(rows: list[dict[str, Any]]) -> float | None:
        both = {r["file"] for r in rows if chosen(r)} & {
            r["file"] for r in rows if base(r)
        }
        mine = rate([r for r in rows if chosen(r) and r["file"] in both])
        theirs = rate([r for r in rows if base(r) and r["file"] in both])
        return None if mine is None or theirs is None else mine - theirs

    return difference


def _intervals(
    rows: list[dict[str, Any]], cells: dict[str, Rate], resamples: int, seed: int
) -> dict[str, Any]:
    by_group: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_group[row["group"]].append(row)
    groups = sorted(by_group)
    rng = np.random.default_rng(seed)
    samples: dict[str, list[float]] = {name: [] for name in cells}
    for _ in range(resamples):
        drawn = rng.choice(len(groups), size=len(groups), replace=True)
        resampled = [row for i in drawn for row in by_group[groups[i]]]
        for name, cell in cells.items():
            value = cell(resampled)
            if value is not None:
                samples[name].append(value)
    out = {}
    for name, cell in cells.items():
        values = samples[name]
        out[name] = {
            "value": cell(rows),
            "ci95": [float(v) for v in np.percentile(values, [2.5, 97.5])]
            if values
            else None,
        }
    return out


# -- metadata and printing -------------------------------------------------------


def _metadata(
    args: argparse.Namespace,
    settings: Any,
    domain: Domain,
    rules: Rules,
    caches: dict[str, TranscriptCache],
    out: Path,
) -> dict[str, Any]:
    compute = {c: t.transcriber.effective_compute_type for c, t in caches.items()}
    return {
        "run_id": out.stem,
        "finished": _now().isoformat(),
        "input": "asr-only",
        "set": args.set,
        "limit": args.limit,
        "manifests": [str(args.manifest.resolve())],
        "git_commit": _git("rev-parse", "--verify", "--quiet", "HEAD") or None,
        "git_dirty": bool(_git("status", "--porcelain")),
        "whisper_model": settings.whisper.model,
        "whisper_settings": settings.whisper.model_dump(mode="json"),
        "whisper_effective_compute_type": compute,
        "faster_whisper_version": metadata.version("faster-whisper"),
        "domain_prompt": domain.asr_prompt.strip(),
        "schema": f"{domain.name} {domain.version}",
        "eval_rules_version": rules.version,
        "dataset_version": _dataset_version([args.manifest], default_gold(args.set)),
        "python": platform.python_version(),
    }


def _print(report: dict[str, Any]) -> None:
    print(f"{report['files']} files, {report['phrases']} phrases")
    print("\n" + " " * 34 + "value     95% CI (bootstrap by phrase)")
    for name, m in report["metrics"].items():
        value, ci = m["value"], m["ci95"]
        sign = "+" if "-domain." in name else ""
        shown = f"[{ci[0]:{sign}.3f}, {ci[1]:{sign}.3f}]" if ci else "-"
        figure = "-" if value is None else f"{value:{sign}.4f}"
        print(f"  {name:32} {figure:>8}   {shown}")


if __name__ == "__main__":
    sys.exit(main())
