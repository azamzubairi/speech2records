"""Running the pipeline on stored audio or text, without a microphone.

The web interface and the CLI drive a `Session` turn by turn with a person in
the loop. `Replayer` drives the same session from prepared input: a first
utterance, then a prepared reply for each question the session asks while
replies last. A complete record is saved, as a person pressing save would. The
outcome says, turn by turn, what was heard, which record type was chosen, what
was extracted, what was asked and what was written, and how long each stage
took.

Nothing in the live path changes. Every stage is the one the microphone path
uses, called in the same order; only the speech comes from a file and the save
from code. A recording is transcribed as the web interface does it, primed with
the record type and the fields being asked for.
"""

from __future__ import annotations

import asyncio
import dataclasses
import datetime as dt
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from s2r.asr import Transcriber, Transcript
from s2r.clarification import Clarifier, Turn
from s2r.config import Settings, load_settings
from s2r.extraction import ExtractionResult, Extractor
from s2r.persistence import Database
from s2r.prompts import Prompts, load_prompts
from s2r.routing import Router, RoutingResult
from s2r.schema import Domain, RecordTypeDecl, load_domain
from s2r.state import Session

Speech = Path | str
"""A recording to transcribe, or the words themselves."""

Transcribe = Callable[[Path, RecordTypeDecl | None, list[str]], Transcript]
"""A recording to text, given the record type and the fields being asked for,
which prime the transcriber."""

STAGES = ("asr", "routing", "extraction", "clarification", "write")


class StageClock:
    """Seconds spent in each stage, summed over the turns of one record."""

    def __init__(self) -> None:
        self.seconds: dict[str, float] = dict.fromkeys(STAGES, 0.0)

    def add(self, stage: str, seconds: float) -> None:
        self.seconds[stage] = self.seconds.get(stage, 0.0) + seconds

    @contextmanager
    def stage(self, name: str) -> Iterator[None]:
        started = time.perf_counter()
        try:
            yield
        finally:
            self.add(name, time.perf_counter() - started)


class _TimedRouter(Router):
    """Times another router and keeps its decisions. A proxy: it sets up
    nothing of its own, the wrapped router does the work."""

    def __init__(self, inner: Router, clock: StageClock) -> None:
        self._inner = inner
        self._clock = clock
        self.decisions: list[RoutingResult] = []

    async def route(self, utterance: str) -> RoutingResult:
        with self._clock.stage("routing"):
            decision = await self._inner.route(utterance)
        self.decisions.append(decision)
        return decision


class _TimedExtractor(Extractor):
    """Times another extractor. A proxy, like `_TimedRouter`."""

    def __init__(self, inner: Extractor, clock: StageClock) -> None:
        self._inner = inner
        self._clock = clock

    async def extract(
        self,
        utterance: str,
        record_type: RecordTypeDecl,
        *,
        today: dt.date | None = None,
    ) -> ExtractionResult:
        with self._clock.stage("extraction"):
            return await self._inner.extract(utterance, record_type, today=today)


class _TimedClarifier(Clarifier):
    """Times another clarifier. A proxy, like `_TimedRouter`."""

    def __init__(self, inner: Clarifier, clock: StageClock) -> None:
        self._inner = inner
        self._clock = clock

    async def fill(
        self,
        utterance: str,
        record_type: RecordTypeDecl,
        missing: list[str],
        awaiting_unit: Sequence[str] = (),
        *,
        today: dt.date | None = None,
        notes: Mapping[str, str] | None = None,
    ) -> dict[str, Any]:
        with self._clock.stage("clarification"):
            return await self._inner.fill(
                utterance, record_type, missing, awaiting_unit, today=today, notes=notes
            )


@dataclass
class Heard:
    """One utterance as the session received it."""

    text: str
    audio: str | None = None
    asr_s: float | None = None
    """Transcription time of the model alone, without loading it."""
    silent: bool = False


@dataclass
class TurnLog:
    """What one utterance, or the save, led to."""

    heard: Heard | None
    """None for the save, which nobody says."""
    kind: str
    record_type: str | None
    asked: list[str]
    """Fields the session asked for, empty unless `kind` is "question"."""
    question: str
    record: dict[str, Any]
    """The record as it stood after this turn."""
    errors: list[str]
    message: str


@dataclass
class Outcome:
    """Everything one record went through, from first utterance to save."""

    session_id: str
    replies_given: int
    turns: list[TurnLog] = field(default_factory=list)
    routing: list[dict[str, Any]] = field(default_factory=list)
    replies_used: int = 0
    saved: bool = False
    reason: str = ""
    """saved | no_reply | asked_again | type_undecided | not_confirmed |
    rejected | failed. "asked_again": the replies ran out while the session
    still asked; "no_reply": it asked and there was no reply at all."""
    final_record: dict[str, Any] | None = None
    """What the system understood when it stopped, saved or not."""
    not_understood: list[str] = field(default_factory=list)
    """Required fields still without a value when it stopped unsaved."""
    committed_rows: list[dict[str, Any]] = field(default_factory=list)
    """The rows as read back from the database, empty unless one was given."""
    latency_s: dict[str, float] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        first = next((t.heard for t in self.turns if t.heard is not None), None)
        drafted = next(
            (t for t in self.turns if t.kind in ("question", "confirm")), None
        )
        questions = [t for t in self.turns if t.kind == "question"]
        return {
            "transcript": first.text if first else None,
            "routed_table": self.routing[0]["record_type"] if self.routing else None,
            "extracted_record": drafted.record if drafted else None,
            "validation_errors": [error for t in self.turns for error in t.errors],
            "clarification_question": questions[0].question if questions else None,
            "committed_rows": self.committed_rows,
            "latency_s": self.latency_s,
            "saved": self.saved,
            "reason": self.reason,
            "final_record": self.final_record,
            "not_understood": self.not_understood,
            "replies_given": self.replies_given,
            "replies_used": self.replies_used,
            "routing": self.routing,
            "turns": [dataclasses.asdict(turn) for turn in self.turns],
        }


class Replayer:
    """The pipeline's stages, set up once and run on prepared input."""

    def __init__(
        self,
        settings: Settings,
        domain: Domain | None = None,
        prompts: Prompts | None = None,
        *,
        router: Router | None = None,
        extractor: Extractor | None = None,
        clarifier: Clarifier | None = None,
        transcribe: Transcribe | None = None,
    ) -> None:
        self.settings = settings
        self.domain = domain or load_domain(settings.paths.schema_file)
        self.prompts = prompts or load_prompts(settings, self.domain)
        self.router = router or Router(settings, self.domain, self.prompts)
        self.extractor = extractor or Extractor(settings, self.prompts)
        self.clarifier = clarifier or Clarifier(settings, self.prompts)
        self._transcribe = transcribe
        self._transcriber: Transcriber | None = None

    def transcribe(
        self, path: Path, record_type: RecordTypeDecl | None, pending: list[str]
    ) -> Transcript:
        if self._transcribe is not None:
            return self._transcribe(path, record_type, pending)
        if self._transcriber is None:
            self._transcriber = Transcriber(self.settings, self.domain, self.prompts)
        return self._transcriber.transcribe_file(
            path, record_type=record_type, pending_fields=pending
        )

    async def run(
        self,
        first: Speech,
        replies: Sequence[Speech] = (),
        *,
        database: Database | None = None,
        today: dt.date | None = None,
        router: Router | None = None,
        save: bool = True,
    ) -> Outcome:
        """Say `first`, answer each question with the next reply, save.

        Each reply is used once, in order. When the session asks and no reply
        is left, it stops unsaved. `router` replaces the configured one for
        this record only, e.g. to hand over a known record type. Without a
        `database` nothing is written and no names can be matched.
        """
        clock = StageClock()
        timed_router = _TimedRouter(router or self.router, clock)
        session = Session(
            self.settings,
            self.domain,
            self.prompts,
            database=database,
            today=today,
            router=timed_router,
            extractor=_TimedExtractor(self.extractor, clock),
            clarifier=_TimedClarifier(self.clarifier, clock),
        )
        outcome = Outcome(session_id=session.id, replies_given=len(replies))
        started = time.perf_counter()

        turn = await self._say(session, first, clock, outcome)
        waiting = list(replies)
        while turn.kind == "question" and waiting:
            outcome.replies_used += 1
            turn = await self._say(session, waiting.pop(0), clock, outcome)
        if turn.kind == "confirm" and save:
            with clock.stage("write"):
                turn = session.confirm()
            outcome.turns.append(_log(None, turn))

        outcome.latency_s = {**clock.seconds, "total": time.perf_counter() - started}
        outcome.routing = [_decision(decision) for decision in timed_router.decisions]
        _settle(outcome, session, turn, database)
        return outcome

    async def _say(
        self, session: Session, speech: Speech, clock: StageClock, outcome: Outcome
    ) -> Turn:
        heard = self._hear(session, speech, clock)
        turn = await session.submit(heard.text)
        outcome.turns.append(_log(heard, turn))
        return turn

    def _hear(self, session: Session, speech: Speech, clock: StageClock) -> Heard:
        if not isinstance(speech, Path):
            return Heard(text=speech)
        transcript = self.transcribe(
            speech, session.record_type, session.pending_fields
        )
        clock.add("asr", transcript.elapsed_s)
        return Heard(
            text=transcript.text,
            audio=str(speech),
            asr_s=transcript.elapsed_s,
            silent=transcript.silent,
        )


def process_audio(
    path: str | Path,
    replies: Sequence[str | Path] = (),
    *,
    settings: Settings | None = None,
    database: Database | None = None,
    today: dt.date | None = None,
    save: bool = True,
) -> dict[str, Any]:
    """Run one recording, and its replies, through the whole pipeline.

    Returns the transcript, the routed table, the extracted record, any
    validation errors, the clarification question, the committed rows and the
    time per stage (`Outcome.as_dict`). Rows are written only to `database`.
    The models are loaded on every call; for many files keep one `Replayer`.
    """
    replayer = Replayer(settings or load_settings())
    outcome = asyncio.run(
        replayer.run(
            Path(path),
            [Path(reply) for reply in replies],
            database=database,
            today=today,
            save=save,
        )
    )
    return outcome.as_dict()


def _log(heard: Heard | None, turn: Turn) -> TurnLog:
    record_type = turn.record_type
    return TurnLog(
        heard=heard,
        kind=turn.kind,
        record_type=record_type.id if record_type else None,
        asked=turn.pending_fields,
        question=turn.prompt_text(),
        record=_record(record_type, turn.values, turn.items) if record_type else {},
        errors=list(turn.errors),
        message=turn.message,
    )


def _settle(
    outcome: Outcome, session: Session, turn: Turn, database: Database | None
) -> None:
    outcome.saved = turn.kind == "complete"
    outcome.reason = _reason(turn, outcome)
    record_type = turn.record_type
    if record_type is not None:
        outcome.final_record = _record(record_type, turn.values, turn.items)
    if not outcome.saved and session.draft is not None:
        outcome.not_understood = session.draft.missing_required()
    if outcome.saved and database is not None and record_type is not None:
        outcome.committed_rows = [
            plain(row)
            for row in database.fetch_all(record_type)
            if row["_session_id"] == session.id
        ]


def _reason(turn: Turn, outcome: Outcome) -> str:
    if turn.kind == "complete":
        return "saved"
    if turn.kind == "question":
        return "asked_again" if outcome.replies_used else "no_reply"
    if turn.kind == "choose":
        return "type_undecided"
    if turn.kind == "confirm":
        return "not_confirmed"
    return "rejected" if turn.errors else "failed"


def _decision(decision: RoutingResult) -> dict[str, Any]:
    return {
        "record_type": decision.record_type.id if decision.record_type else None,
        "confidence": decision.confidence,
        "status": decision.status,
        "reason": decision.reason,
    }


def _record(
    record_type: RecordTypeDecl, values: dict[str, Any], items: list[dict[str, Any]]
) -> dict[str, Any]:
    """Values and repeat-group items as one record, ready for JSON."""
    record: dict[str, Any] = dict(values)
    if record_type.repeat is not None:
        record[record_type.repeat.name] = list(items)
    return {name: plain(value) for name, value in record.items()}


def plain(value: Any) -> Any:
    """`value` with every model, decimal and date turned into JSON types."""
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if isinstance(value, Decimal):
        return str(value)
    if isinstance(value, dt.date):
        return value.isoformat()
    if isinstance(value, dict):
        return {str(key): plain(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [plain(item) for item in value]
    return value
