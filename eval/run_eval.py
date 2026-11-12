"""Run the pipeline over the recordings listed in one or more manifests.

    uv run python eval/run_eval.py --manifest PATH [--manifest PATH ...]
        --input audio|gold-text|gold-text-and-table --set dev|test
        [--repeats N] [--limit N] [--max-turns N] [--resume RESULTS.csv]

Each phrase recording is one input; an answer recording (`-a`) is only ever
played as the reply to a question about its phrase, from the same voice. Every
input runs against a fresh copy of a database holding only the master data, so
what one record writes cannot change the next. The text inputs do not depend on
the voice, so they run once per phrase, from the first manifest row that has it.

Writes `eval/results/<timestamp>_<input>.csv` (one row per file per repeat),
a `.jsonl` beside it with every turn of every row, and a `.json` with what the
run used: commit, Ollama version, model tags, Whisper model and settings.
Rerun with `--resume` to finish a run that stopped; finished rows are kept.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import datetime as dt
import hashlib
import json
import logging
import platform
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import urllib.request
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path
from typing import Any

import yaml
from gold_schema import MASTER_DATA, REFERENCE_DATE, ROOT, GoldItem

from s2r.asr import Transcriber, Transcript, build_prompt
from s2r.config import Settings, load_settings
from s2r.llm import preload
from s2r.persistence import Database
from s2r.prompts import Prompts, load_prompts
from s2r.replay import Outcome, Replayer, Speech
from s2r.routing import Router, RoutingResult
from s2r.schema import Domain, MasterFieldDecl, RecordTypeDecl, load_domain

log = logging.getLogger("run_eval")

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
CACHE = HERE / "cache" / "transcripts.jsonl"
INPUTS = ("audio", "gold-text", "gold-text-and-table")
LATENCIES = ("asr", "routing", "extraction", "clarification", "write", "total")
COLUMNS = [
    "run_id", "input", "set", "repeat", "manifest", "engine", "voice", "snr",
    "file", "phrase_id", "category", "gold_table", "reply_file", "reply_existed",
    "replies_used", "transcript", "reply_transcript", "routed_table",
    "routing_status", "routing_confidence", "asked", "clarification_question",
    "extracted_record", "final_record", "not_understood", "validation_errors",
    "saved", "reason", "committed_rows", "turns",
    *(f"latency_{stage}_s" for stage in LATENCIES), "error",
]  # fmt: skip


@dataclass(frozen=True)
class Item:
    """One phrase recording, and the answer recording from the same voice."""

    manifest: Path
    engine: str
    row: dict[str, str]
    reply: dict[str, str] | None

    @property
    def file(self) -> str:
        return self.row["file"]

    def path(self, row: dict[str, str]) -> Path:
        return self.manifest.parent / row["file"]


class GoldRouter(Router):
    """Hands over the gold table instead of asking the model, so extraction
    and clarification are measured without routing errors. A phrase that is
    no record abstains, as the router should."""

    def __init__(self, record_type: RecordTypeDecl | None) -> None:
        self.record_type = record_type

    async def route(self, utterance: str) -> RoutingResult:
        if self.record_type is None:
            return RoutingResult(None, 1.0, "gold", "abstained")
        return RoutingResult(self.record_type, 1.0, "gold", "routed")


class TranscriptCache:
    """Whisper transcripts by audio content, priming prompt and settings, so
    that the language-model stages can be rerun without transcribing again."""

    def __init__(
        self, path: Path, settings: Settings, domain: Domain, prompts: Prompts
    ) -> None:
        self.path = path
        self.settings = settings
        self.domain = domain
        self.prefix = prompts.message("asr.expected_prefix")
        self.transcriber = Transcriber(settings, domain, prompts)
        self.entries: dict[str, dict[str, Any]] = {}
        if path.is_file():
            for line in path.read_text(encoding="utf-8").splitlines():
                entry = json.loads(line)
                self.entries[entry["key"]] = entry

    def __call__(
        self, path: Path, record_type: RecordTypeDecl | None, pending: list[str]
    ) -> Transcript:
        prompt = build_prompt(
            self.domain,
            prefix=self.prefix,
            record_type=record_type,
            pending_fields=pending,
        )
        key = self._key(path, prompt)
        entry = self.entries.get(key)
        if entry is None:
            made = self.transcriber.transcribe_file(
                path, record_type=record_type, pending_fields=pending
            )
            entry = {"key": key, "file": str(path), "text": made.text, **made.meta()}
            entry["elapsed_s"] = made.elapsed_s  # unrounded, for latency
            self.entries[key] = entry
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as out:
                out.write(json.dumps(entry, ensure_ascii=False) + "\n")
        return Transcript(
            text=entry["text"],
            language=entry["language"],
            duration_s=entry["duration_s"],
            elapsed_s=entry["elapsed_s"],
            prompt=entry["prompt"],
            peak=entry["peak"],
            silent=entry["silent"],
            model=entry["model"],
            compute_type=entry["compute_type"],
        )

    def _key(self, path: Path, prompt: str) -> str:
        whisper = self.settings.whisper.model_dump(mode="json")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        return _sha(json.dumps([digest, prompt, whisper], sort_keys=True))


def main() -> int:
    args = _parse()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    for noisy in ("httpx", "faster_whisper"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    settings = load_settings()
    domain = load_domain(settings.paths.schema_file)
    prompts = load_prompts(settings, domain)
    gold_path = args.gold or default_gold(args.set)
    gold = _gold(gold_path)
    items = _items(args.manifest, gold, once=args.input != "audio")[: args.limit]
    if not items:
        log.error("No phrase of the %s set is in the given manifests.", args.set)
        return 1

    csv_path = args.resume or RESULTS / f"{_now():%Y%m%dT%H%M%S}_{args.input}.csv"
    meta = _metadata(args, settings, domain, csv_path, gold_path)
    done = _finished(csv_path)
    log.info(
        "%d inputs x %d repeats; %d already done", len(items), args.repeats, len(done)
    )

    if not preload(settings):
        log.error("The language model could not be loaded; is Ollama running?")
        return 1
    cache = (
        TranscriptCache(CACHE, settings, domain, prompts)
        if args.input == "audio"
        else None
    )
    replayer = Replayer(settings, domain, prompts, transcribe=cache)
    with tempfile.TemporaryDirectory() as scratch:
        template = _template_database(Path(scratch), domain)
        asyncio.run(
            _run_all(
                args, replayer, gold, items, done, template, csv_path, meta["run_id"]
            )
        )
    if cache is not None:
        meta["whisper_effective_compute_type"] = (
            cache.transcriber.effective_compute_type
        )
    meta["finished"] = _now().isoformat()
    _write_json(csv_path.with_suffix(".json"), meta)
    log.info("Results: %s", csv_path)
    return 0


def _parse() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--manifest", type=Path, action="append", required=True)
    parser.add_argument("--input", choices=INPUTS, required=True)
    parser.add_argument("--set", choices=("dev", "test"), required=True)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--max-turns",
        type=int,
        default=2,
        help="utterances per record, the phrase included; 1 = no clarification",
    )
    parser.add_argument("--resume", type=Path, help="a results CSV to finish")
    parser.add_argument(
        "--gold",
        type=Path,
        help="gold labels to use instead of eval/gold_<set>.jsonl, e.g. a "
        "perturbed copy; the scorer reads it from the run's metadata",
    )
    return parser.parse_args()


async def _run_all(
    args: argparse.Namespace,
    replayer: Replayer,
    gold: dict[str, GoldItem],
    items: list[Item],
    done: set[tuple[str, str, int]],
    template: Path,
    csv_path: Path,
    run_id: str,
) -> None:
    total = len(items) * args.repeats
    count = 0
    for repeat in range(1, args.repeats + 1):
        for item in items:
            count += 1
            if (str(item.manifest), item.file, repeat) in done:
                continue
            log.info("[%d/%d] %s repeat %d", count, total, item.file, repeat)
            label = gold[item.row["phrase_id"]]
            row, outcome = await _run_one(args, replayer, item, label, template)
            row.update(run_id=run_id, repeat=repeat)
            _append(csv_path, row, outcome)


async def _run_one(
    args: argparse.Namespace,
    replayer: Replayer,
    item: Item,
    label: GoldItem,
    template: Path,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    row = _describe(args, item, label)
    first, replies = _speech(args.input, item)
    replies = replies[: max(args.max_turns - 1, 0)]
    table = (
        replayer.domain.record_type(label.expected_table)
        if label.expected_table
        else None
    )
    router = GoldRouter(table) if args.input == "gold-text-and-table" else None
    path = template.with_name(f"item-{_sha(item.file)[:8]}.db")
    shutil.copyfile(template, path)
    database = Database(path, replayer.domain)
    try:
        outcome = await replayer.run(
            first, replies, database=database, today=REFERENCE_DATE, router=router
        )
    except Exception as exc:  # one failed record must not end the run
        log.exception("%s failed", item.file)
        row["error"] = f"{type(exc).__name__}: {exc}"
        return row, None
    finally:
        database.close()
        path.unlink(missing_ok=True)
    row.update(_summarise(outcome))
    return row, outcome.as_dict()


def _speech(mode: str, item: Item) -> tuple[Speech, list[Speech]]:
    if mode == "audio":
        replies: list[Speech] = [item.path(item.reply)] if item.reply else []
        return item.path(item.row), replies
    return item.row["text"], [item.reply["text"]] if item.reply else []


def _describe(args: argparse.Namespace, item: Item, label: GoldItem) -> dict[str, Any]:
    return {
        "input": args.input,
        "set": args.set,
        "manifest": str(item.manifest),
        "engine": item.engine,
        "voice": item.row.get("voice", "") if args.input == "audio" else "",
        "snr": item.row.get("snr", "") if args.input == "audio" else "",
        "file": item.file,
        "phrase_id": item.row["phrase_id"],
        "category": item.row.get("category", ""),
        "gold_table": label.expected_table or "",
        "reply_file": item.reply["file"] if item.reply else "",
        "reply_existed": item.reply is not None,
    }


def _summarise(outcome: Outcome) -> dict[str, Any]:
    result = outcome.as_dict()
    heard = [turn.heard for turn in outcome.turns if turn.heard is not None]
    first_route = outcome.routing[0] if outcome.routing else {}
    asked = [turn.asked for turn in outcome.turns if turn.kind == "question"]
    return {
        "replies_used": outcome.replies_used,
        "transcript": heard[0].text if heard else "",
        "reply_transcript": heard[1].text if len(heard) > 1 else "",
        "routed_table": result["routed_table"] or "",
        "routing_status": first_route.get("status", ""),
        "routing_confidence": first_route.get("confidence", ""),
        "asked": _json(asked),
        "clarification_question": result["clarification_question"] or "",
        "extracted_record": _json(result["extracted_record"]),
        "final_record": _json(result["final_record"]),
        "not_understood": _json(result["not_understood"]),
        "validation_errors": _json(result["validation_errors"]),
        "saved": outcome.saved,
        "reason": outcome.reason,
        "committed_rows": _json(result["committed_rows"]),
        "turns": len(heard),
        **{f"latency_{s}_s": outcome.latency_s.get(s, 0.0) for s in LATENCIES},
        "error": "",
    }


def _append(
    csv_path: Path, row: dict[str, Any], outcome: dict[str, Any] | None
) -> None:
    """One finished row, written and flushed at once so a crash loses at most
    the row in progress."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    new = not csv_path.exists()
    with csv_path.open("a", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=COLUMNS)
        if new:
            writer.writeheader()
        writer.writerow({name: row.get(name, "") for name in COLUMNS})
    detail = {"file": row["file"], "repeat": row["repeat"], "outcome": outcome}
    with csv_path.with_suffix(".jsonl").open("a", encoding="utf-8") as out:
        out.write(json.dumps(detail, ensure_ascii=False) + "\n")


def _finished(csv_path: Path) -> set[tuple[str, str, int]]:
    """Rows already written without an error; those with one are run again."""
    if not csv_path.is_file():
        return set()
    with csv_path.open(encoding="utf-8", newline="") as source:
        return {
            (row["manifest"], row["file"], int(row["repeat"]))
            for row in csv.DictReader(source)
            if not row["error"]
        }


def default_gold(split: str) -> Path:
    """The gold labels of a set, unless a run names others."""
    return HERE / f"gold_{split}.jsonl"


def _gold(path: Path) -> dict[str, GoldItem]:
    lines = path.read_text(encoding="utf-8").splitlines()
    items = [GoldItem.model_validate_json(line) for line in lines if line.strip()]
    return {item.phrase_id: item for item in items}


def _items(
    manifests: list[Path], gold: dict[str, GoldItem], *, once: bool = False
) -> list[Item]:
    """Phrase recordings of the chosen set, each with its voice's answer;
    with `once`, only the first recording of each phrase."""
    items: list[Item] = []
    seen: set[str] = set()
    for manifest in manifests:
        manifest = manifest.resolve()
        with manifest.open(encoding="utf-8", newline="") as source:
            rows = list(csv.DictReader(source))
        replies = {(r["voice"], r["parent_id"]): r for r in rows if r["parent_id"]}
        engine = manifest.parent.name
        for row in rows:
            if row["parent_id"] or row["phrase_id"] not in gold:
                continue
            if once and row["phrase_id"] in seen:
                continue
            seen.add(row["phrase_id"])
            reply = replies.get((row["voice"], row["phrase_id"]))
            items.append(Item(manifest, row.get("engine") or engine, row, reply))
    return items


def _template_database(folder: Path, domain: Domain) -> Path:
    """A database holding the master data and nothing else, to copy per item."""
    path = folder / "template.db"
    Database(path, domain).close()
    seed = yaml.safe_load(MASTER_DATA.read_text(encoding="utf-8")) or {}
    connection = sqlite3.connect(path)
    for table in domain.master_data:
        for entry in seed.get(table.id) or []:
            columns = {decl.name: decl for decl in table.fields if decl.name in entry}
            values = [
                _cell(connection, decl, entry[name]) for name, decl in columns.items()
            ]
            names = ", ".join(f'"{name}"' for name in columns)
            marks = ", ".join("?" for _ in columns)
            connection.execute(
                f'INSERT INTO "{table.id}" ({names}) VALUES ({marks})', values
            )
    connection.commit()
    connection.close()
    return path


def _cell(connection: sqlite3.Connection, decl: MasterFieldDecl, value: Any) -> Any:
    """A seed value as its column holds it: a reference by row id, a list as JSON."""
    if decl.type == "reference":
        found = connection.execute(
            f'SELECT "_id" FROM "{decl.references}" WHERE "name" = ?', (value,)
        ).fetchone()
        if found is None:
            raise ValueError(f"{decl.name}: no {decl.references} entry named {value!r}")
        return found[0]
    if isinstance(value, list):
        return json.dumps(value, ensure_ascii=False)
    return value


def _metadata(
    args: argparse.Namespace,
    settings: Settings,
    domain: Domain,
    csv_path: Path,
    gold_path: Path,
) -> dict[str, Any]:
    """What this run used. A resumed run keeps the first run's record and
    notes each restart; a restart under different software is refused."""
    path = csv_path.with_suffix(".json")
    current = {
        "git_commit": _git("rev-parse", "--verify", "--quiet", "HEAD") or None,
        "git_dirty": bool(_git("status", "--porcelain")),
        "ollama_version": _ollama(settings, "/api/version").get("version"),
        "llm_model": settings.llm.model,
        "llm_model_digest": _model_digest(settings),
        "whisper_model": settings.whisper.model,
        "faster_whisper_version": metadata.version("faster-whisper"),
    }
    if path.is_file():
        meta: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
        changed = [
            k for k, v in current.items() if k != "git_dirty" and meta.get(k) != v
        ]
        if changed or meta["input"] != args.input or meta["set"] != args.set:
            raise SystemExit(
                f"cannot resume {csv_path.name}: {changed or 'input/set'} differ"
            )
        meta.setdefault("resumed", []).append(_now().isoformat())
    else:
        meta = {
            "run_id": csv_path.stem,
            "started": _now().isoformat(),
            "input": args.input,
            "set": args.set,
            "repeats": args.repeats,
            "limit": args.limit,
            "max_turns": args.max_turns,
            "manifests": [str(m.resolve()) for m in args.manifest],
            "reference_date": REFERENCE_DATE.isoformat(),
            **current,
            "llm_settings": settings.llm.model_dump(mode="json"),
            "whisper_settings": settings.whisper.model_dump(mode="json"),
            "schema": f"{domain.name} {domain.version}",
            "gold": str(gold_path.resolve()),
            "dataset_version": _dataset_version(args.manifest, gold_path),
            "python": platform.python_version(),
        }
    _write_json(path, meta)
    return meta


def _dataset_version(manifests: list[Path], gold_path: Path) -> str:
    files = [gold_path, *manifests]
    return _sha("".join(_sha(f.read_text(encoding="utf-8")) for f in files))[:12]


def _git(*command: str) -> str:
    try:
        done = subprocess.run(
            ["git", *command], cwd=ROOT, capture_output=True, text=True
        )
    except OSError:
        return ""
    return done.stdout.strip() if done.returncode == 0 else ""


def _ollama(settings: Settings, endpoint: str) -> dict[str, Any]:
    try:
        with urllib.request.urlopen(
            settings.ollama_native_url + endpoint, timeout=5
        ) as reply:
            answer: dict[str, Any] = json.load(reply)
            return answer
    except (OSError, ValueError):
        return {}


def _model_digest(settings: Settings) -> str | None:
    for model in _ollama(settings, "/api/tags").get("models", []):
        if model.get("name") == settings.llm.model:
            return str(model.get("digest"))
    return None


def _write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False)


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _now() -> dt.datetime:
    return dt.datetime.now().astimezone()


if __name__ == "__main__":
    sys.exit(main())
