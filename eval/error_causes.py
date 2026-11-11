"""Give every audio session that did not end correctly one cause (protocol step 4).

The question asked of each failed session is: would it have ended correctly if
the system had heard everything perfectly? The gold-text run of the same phrase
answers that, as it is the same session with perfect hearing.

- The gold-text session also failed: the cause is in the system. It is taken
  from a table coded by hand, one row per phrase (`--system-causes`).
- The gold-text session ended correctly: the audio made the difference.
  - The phrase file was judged faulty by a listener (`--tts-faulty`): tts.
  - The first turn (routed type, first extraction, first question) was worse
    than on gold text: asr, phrase misheard; unless the transcript equals the
    script once normalised (numbers written as digits), in which case the
    stage that reacted differently is the cause.
  - Otherwise the reply decided it: asr, reply misheard, when the normalised
    transcript differs from the gold reply; clarification, reply heard right
    but not taken up, when it does not.

Usage:
    uv run python eval/error_causes.py AUDIO.csv GOLDTEXT.csv \\
        --system-causes CAUSES.csv [--tts-faulty FILES.txt]

Writes AUDIO.errors.coded.csv next to the audio run and prints the counts.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

from gold_schema import ROOT, GoldItem
from score import Scored, _domain_terms, _gold, _rows, _score, normalise

from s2r.eval.rules import Rules, load_rules

COLUMNS = [
    "phrase_id",
    "voice",
    "file",
    "gold_table",
    "routed_table",
    "reason",
    "cause",
    "subcause",
    "also_misheard",
    "note",
    "transcript",
    "reply_transcript",
    "gold_reply",
]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("audio", type=Path)
    parser.add_argument("gold_text", type=Path)
    parser.add_argument("--system-causes", type=Path, required=True)
    parser.add_argument("--tts-faulty", type=Path, help="one file path per line")
    args = parser.parse_args()

    rules = load_rules(ROOT / "config" / "eval.yaml")
    meta = json.loads(args.audio.with_suffix(".json").read_text(encoding="utf-8"))
    gold = _gold(meta["set"])
    terms = _domain_terms(rules)

    def scored(path: Path, audio: bool) -> list[Scored]:
        rows, _ = _rows(path)
        return [_score(row, gold, rules, audio, terms) for row in rows]

    text = {
        s.phrase_id: s
        for s in scored(args.gold_text, False)
        if s.source["repeat"] == "1"
    }
    system = _read_causes(args.system_causes)
    faulty = _read_lines(args.tts_faulty) if args.tts_faulty else set()

    coded = []
    for s in scored(args.audio, True):
        if s.exact:
            continue
        cause, sub, note = _cause(s, text[s.phrase_id], system, faulty, gold, rules)
        # A system cause holds even with perfect hearing; flag the sessions
        # that were misheard as well, so the hearing problem is not hidden.
        misheard = (
            cause not in ("asr", "tts")
            and _first_turn_worse(s, text[s.phrase_id])
            and normalise(s.source["transcript"], rules)
            != normalise(gold[s.phrase_id].text, rules)
        )
        answer = gold.get(f"{s.phrase_id}-a")
        coded.append(
            {
                "phrase_id": s.phrase_id,
                "voice": s.source["voice"],
                "file": s.source["file"],
                "gold_table": s.groups["table"],
                "routed_table": s.source["routed_table"],
                "reason": s.source["reason"],
                "cause": cause,
                "subcause": sub,
                "also_misheard": "yes" if misheard else "",
                "note": note,
                "transcript": s.source["transcript"],
                "reply_transcript": s.source["reply_transcript"],
                "gold_reply": answer.text if answer else "",
            }
        )

    out = args.audio.with_suffix(".errors.coded.csv")
    with out.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(coded)
    _report(coded, out)
    return 0


def _cause(
    s: Scored,
    t: Scored,
    system: dict[str, tuple[str, str, str]],
    faulty: set[str],
    gold: dict[str, GoldItem],
    rules: Rules,
) -> tuple[str, str, str]:
    if not t.exact:
        if s.phrase_id not in system:
            raise SystemExit(f"{s.phrase_id} fails on gold text but has no coded cause")
        return system[s.phrase_id]
    if s.source["file"] in faulty:
        return "tts", "extra speech in the phrase", "judged faulty by ear"
    if _first_turn_worse(s, t):
        # Heard right, only written differently (digits for number words):
        # the system, not the hearing, reacted differently.
        heard_phrase = normalise(s.source["transcript"], rules)
        if heard_phrase == normalise(gold[s.phrase_id].text, rules):
            stage = "routing" if s.route and t.route and s.route != t.route else ""
            return (
                stage or "extraction",
                "phrase heard right, but in digits",
                "the same words written as number words succeed",
            )
        return "asr", "phrase misheard", ""
    answer = gold.get(f"{s.phrase_id}-a")
    heard = normalise(s.source["reply_transcript"], rules)
    said = normalise(answer.text, rules) if answer else ""
    if heard != said:
        return "asr", "reply misheard", ""
    return "clarification", "reply heard right but not taken up", ""


def _first_turn_worse(s: Scored, t: Scored) -> bool:
    """Routed type, first-extraction errors or first question worse than gold text."""
    if s.route and t.route and s.route[1] != t.route[1]:
        return True
    wrong = {k for k, c in s.first.items() if c["fp"] or c["fn"]}
    wrong_text = {k for k, c in t.first.items() if c["fp"] or c["fn"]}
    if not wrong <= wrong_text:
        return True
    return _first_question(s) != _first_question(t)


def _first_question(s: Scored) -> frozenset[str]:
    asked = [f for f in json.loads(s.source["asked"] or "[]") if f]
    return frozenset(asked[0]) if asked else frozenset()


def _read_causes(path: Path) -> dict[str, tuple[str, str, str]]:
    with path.open(encoding="utf-8") as f:
        return {
            r["phrase_id"]: (r["cause"], r["subcause"], r["note"])
            for r in csv.DictReader(f)
        }


def _read_lines(path: Path) -> set[str]:
    return {
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }


def _report(coded: list[dict[str, str]], out: Path) -> None:
    print(f"{len(coded)} sessions did not end correctly; written to {out}")
    also = sum(1 for r in coded if r["also_misheard"])
    print(f"{also} of the sessions with a system cause were also misheard")
    for cause, n in Counter(r["cause"] for r in coded).most_common():
        print(f"\n{cause}: {n}")
        subs = Counter(r["subcause"] for r in coded if r["cause"] == cause)
        for sub, m in subs.most_common():
            print(f"    {m:4d}  {sub}")


if __name__ == "__main__":
    sys.exit(main())
