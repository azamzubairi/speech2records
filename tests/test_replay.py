"""Running the pipeline from stored audio or text instead of a microphone."""

from __future__ import annotations

import asyncio
import datetime as dt
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest

from s2r.asr import Transcript
from s2r.config import Settings
from s2r.extraction import ExtractionResult
from s2r.persistence import Database
from s2r.prompts import Prompts, load_prompts
from s2r.replay import STAGES, Outcome, Replayer, Speech
from s2r.routing import RoutingResult
from s2r.schema import Domain, RecordTypeDecl, load_domain

SPOKEN_ON = dt.date(2026, 11, 4)
UTTERANCE = "Gießwagen zwei, Beet drei, Stufe zwei, zwölf Liter pro Minute."
WITHOUT_STEP = "Gießwagen zwei, Beet drei, zwölf Liter pro Minute."
REPLY = "Stufe zwei."

COMPLETE = {
    "giesswagen": "Gießwagen 2",
    "beete": ["Beet 3"],
    "geschwindigkeitsstufe": 2,
    "volumenstrom": "12 l/min",
}
NO_STEP = {k: v for k, v in COMPLETE.items() if k != "geschwindigkeitsstufe"}


@pytest.fixture(scope="module")
def domain() -> Domain:
    return load_domain("tests/fixtures/schema.yaml")


@pytest.fixture(scope="module")
def prompts(domain: Domain) -> Prompts:
    return load_prompts(Settings(), domain)


class StubRouter:
    def __init__(self, record_type: RecordTypeDecl | None) -> None:
        self.record_type = record_type

    async def route(self, utterance: str) -> RoutingResult:
        if self.record_type is None:
            return RoutingResult(None, 0.9, "stub", "abstained")
        return RoutingResult(self.record_type, 1.0, "stub", "routed")


class StubExtractor:
    def __init__(self, values: dict[str, Any]) -> None:
        self.values = values

    async def extract(
        self,
        utterance: str,
        record_type: RecordTypeDecl,
        *,
        today: dt.date | None = None,
    ) -> ExtractionResult:
        return ExtractionResult(record_type, dict(self.values), [])


class StubClarifier:
    def __init__(self, answers: dict[str, Any]) -> None:
        self.answers = answers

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
        return {k: v for k, v in self.answers.items() if k in missing}


class FakeTranscriber:
    """Hands out prepared text per file and remembers how it was primed."""

    def __init__(self, texts: dict[str, str]) -> None:
        self.texts = texts
        self.calls: list[tuple[str, str | None, list[str]]] = []

    def __call__(
        self, path: Path, record_type: RecordTypeDecl | None, pending: list[str]
    ) -> Transcript:
        self.calls.append((path.name, record_type.id if record_type else None, pending))
        return Transcript(
            text=self.texts[path.name],
            language="de",
            duration_s=3.0,
            elapsed_s=0.5,
            prompt="",
        )


def _run(
    domain: Domain,
    prompts: Prompts,
    first: Speech,
    replies: Sequence[Speech] = (),
    *,
    extracted: dict[str, Any] | None = None,
    answers: dict[str, Any] | None = None,
    routed: str | None = "bewaesserung",
    database: Database | None = None,
    transcribe: FakeTranscriber | None = None,
) -> Outcome:
    replayer = Replayer(
        Settings(),
        domain,
        prompts,
        router=StubRouter(domain.record_type(routed) if routed else None),  # type: ignore[arg-type]
        extractor=StubExtractor(COMPLETE if extracted is None else extracted),  # type: ignore[arg-type]
        clarifier=StubClarifier(answers or {}),  # type: ignore[arg-type]
        transcribe=transcribe,
    )
    return asyncio.run(replayer.run(first, replies, database=database, today=SPOKEN_ON))


def test_a_complete_utterance_is_saved_and_read_back(
    domain: Domain, prompts: Prompts, tmp_path: Path
) -> None:
    database = Database(tmp_path / "records.db", domain)
    result = _run(domain, prompts, UTTERANCE, database=database).as_dict()

    assert result["saved"] and result["reason"] == "saved"
    assert result["transcript"] == UTTERANCE
    assert result["routed_table"] == "bewaesserung"
    assert result["clarification_question"] is None
    assert len(result["committed_rows"]) == 1
    row = result["committed_rows"][0]
    assert row["giesswagen"] == "Gießwagen 2"
    assert row["datum"] == SPOKEN_ON.isoformat()
    assert set(result["latency_s"]) == {*STAGES, "total"}


def test_nothing_is_written_without_a_database(
    domain: Domain, prompts: Prompts
) -> None:
    result = _run(domain, prompts, UTTERANCE).as_dict()
    assert result["saved"]
    assert result["committed_rows"] == []


def test_a_reply_answers_the_question(
    domain: Domain, prompts: Prompts, tmp_path: Path
) -> None:
    database = Database(tmp_path / "records.db", domain)
    outcome = _run(
        domain,
        prompts,
        WITHOUT_STEP,
        [REPLY],
        extracted=NO_STEP,
        answers={"geschwindigkeitsstufe": 2},
        database=database,
    )
    result = outcome.as_dict()

    assert result["saved"]
    assert outcome.replies_used == 1
    assert result["clarification_question"]
    assert "geschwindigkeitsstufe" not in result["extracted_record"]
    assert result["committed_rows"][0]["geschwindigkeitsstufe"] == 2


def test_a_second_question_stops_unsaved_with_what_was_understood(
    domain: Domain, prompts: Prompts
) -> None:
    result = _run(
        domain, prompts, WITHOUT_STEP, [REPLY], extracted=NO_STEP, answers={}
    ).as_dict()

    assert not result["saved"]
    assert result["reason"] == "asked_again"
    assert result["not_understood"] == ["geschwindigkeitsstufe"]
    assert result["final_record"]["giesswagen"] == "Gießwagen 2"
    assert [turn["kind"] for turn in result["turns"]] == ["question", "question"]


def test_a_question_without_a_reply_stops_unsaved(
    domain: Domain, prompts: Prompts
) -> None:
    result = _run(domain, prompts, WITHOUT_STEP, extracted=NO_STEP).as_dict()
    assert not result["saved"]
    assert result["reason"] == "no_reply"


def test_an_utterance_that_is_no_record_ends_undecided(
    domain: Domain, prompts: Prompts
) -> None:
    result = _run(domain, prompts, "Hallo, hallo, hallo.", routed=None).as_dict()
    assert not result["saved"]
    assert result["reason"] == "type_undecided"
    assert result["routed_table"] is None
    assert result["final_record"] is None


def test_a_reply_recording_is_primed_with_the_question(
    domain: Domain, prompts: Prompts
) -> None:
    fake = FakeTranscriber({"first.wav": WITHOUT_STEP, "reply.wav": REPLY})
    result = _run(
        domain,
        prompts,
        Path("first.wav"),
        [Path("reply.wav")],
        extracted=NO_STEP,
        answers={"geschwindigkeitsstufe": 2},
        transcribe=fake,
    ).as_dict()

    assert fake.calls == [
        ("first.wav", None, []),
        ("reply.wav", "bewaesserung", ["geschwindigkeitsstufe"]),
    ]
    assert result["transcript"] == WITHOUT_STEP
    assert result["latency_s"]["asr"] == pytest.approx(1.0)
    assert result["turns"][1]["heard"]["audio"] == "reply.wav"
