"""The clarification loop and the state machine, driven without a model.

The whole point of the turn protocol is that it can be driven programmatically
(see `s2r.clarification.turns`). These tests are what that boundary buys: the
loop is exercised with stub agents, so they run with Ollama stopped and assert
on behaviour rather than on model output.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import json
from collections.abc import Mapping, Sequence
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

from s2r.asr import build_prompt
from s2r.clarification import Turn, questions_for
from s2r.config import Settings
from s2r.extraction import Ambiguity, ExtractionResult
from s2r.persistence import Database
from s2r.prompts import Prompts, load_prompts
from s2r.render import parse_value
from s2r.routing import RoutingResult
from s2r.schema import (
    Domain,
    FieldDecl,
    RecordTypeDecl,
    RepeatDecl,
    is_blank,
    load_domain,
    strict_value,
)
from s2r.state import Session


@pytest.fixture(scope="module")
def domain() -> Domain:
    return load_domain("tests/fixtures/schema.yaml")


@pytest.fixture(scope="module")
def prompts(domain: Domain) -> Prompts:
    return load_prompts(Settings(), domain)


class StubRouter:
    def __init__(self, record_type: RecordTypeDecl) -> None:
        self.record_type = record_type

    async def route(self, utterance: str) -> RoutingResult:
        return RoutingResult(self.record_type, 1.0, "stub", "routed")


class StubExtractor:
    def __init__(
        self, values: dict[str, Any], items: list[dict[str, Any]] | None = None
    ) -> None:
        self.values = values
        self.items = items or []

    async def extract(
        self,
        utterance: str,
        record_type: RecordTypeDecl,
        *,
        today: dt.date | None = None,
    ) -> ExtractionResult:
        return ExtractionResult(
            record_type, dict(self.values), [dict(item) for item in self.items]
        )


class StubClarifier:
    def __init__(self, answers: dict[str, Any]) -> None:
        self.answers = answers
        self.asked: list[list[str]] = []
        self.today: dt.date | None = None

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
        self.today = today
        self.asked.append(list(missing))
        return {k: v for k, v in self.answers.items() if k in missing}


def _session(
    domain: Domain,
    prompts: Prompts,
    record_type_id: str,
    extracted: dict[str, Any],
    answers: dict[str, Any] | None = None,
    database: Database | None = None,
) -> tuple[Session, StubClarifier]:
    record_type = domain.record_type(record_type_id)
    clarifier = StubClarifier(answers or {})
    session = Session(
        Settings(),
        domain,
        prompts,
        database=database,
        router=StubRouter(record_type),  # type: ignore[arg-type]
        extractor=StubExtractor(extracted),  # type: ignore[arg-type]
        clarifier=clarifier,  # type: ignore[arg-type]
    )
    return session, clarifier


COMPLETE_BEWAESSERUNG = {
    "giesswagen": "Gießwagen 2",
    "beete": ["Beet 3"],
    "geschwindigkeitsstufe": 2,
    "volumenstrom": "12 l/min",
}

# Complete, but with a word where the record declares an integer: a value no
# validated extraction would return, standing in for anything that reaches the
# draft unchecked.
WRONGLY_TYPED_BEWAESSERUNG = {
    **COMPLETE_BEWAESSERUNG,
    "geschwindigkeitsstufe": "schnell",
}


@pytest.mark.anyio
async def test_complete_utterance_goes_straight_to_confirmation(
    domain: Domain, prompts: Prompts
) -> None:
    session, _ = _session(domain, prompts, "bewaesserung", COMPLETE_BEWAESSERUNG)
    turn = await session.submit(
        "Heute Morgen Beet drei mit dem Gießwagen zwei gewässert, Stufe zwei, "
        "zwölf Liter pro Minute."
    )
    assert turn.kind == "confirm"
    assert session.state == "confirming"


@pytest.mark.anyio
async def test_nothing_is_written_without_confirmation(
    domain: Domain, prompts: Prompts, tmp_path: Path
) -> None:
    """Statutory records must never be written silently."""
    database = Database(tmp_path / "records.db", domain)
    session, _ = _session(
        domain, prompts, "bewaesserung", COMPLETE_BEWAESSERUNG, database=database
    )
    await session.submit("...")
    assert database.count(domain.record_type("bewaesserung")) == 0

    session.confirm()
    assert database.count(domain.record_type("bewaesserung")) == 1


@pytest.mark.anyio
async def test_missing_fields_become_questions(
    domain: Domain, prompts: Prompts
) -> None:
    session, _ = _session(
        domain,
        prompts,
        "bewaesserung",
        {"giesswagen": "Gießwagen 2", "beete": ["Beet 3"]},
    )
    turn = await session.submit("Beet drei mit dem Gießwagen zwei gewässert.")
    assert turn.kind == "question"
    assert set(turn.pending_fields) == {"geschwindigkeitsstufe", "volumenstrom"}
    # The declared German question, not a generated one.
    assert "Geschwindigkeitsstufe" in turn.prompt_text()


@pytest.mark.anyio
async def test_clarification_completes_the_record(
    domain: Domain, prompts: Prompts
) -> None:
    session, clarifier = _session(
        domain,
        prompts,
        "bewaesserung",
        {"giesswagen": "Gießwagen 2", "beete": ["Beet 3"]},
        answers={"geschwindigkeitsstufe": 2, "volumenstrom": "12 l/min"},
    )
    await session.submit("Beet drei mit dem Gießwagen zwei gewässert.")
    turn = await session.submit("Stufe zwei, zwölf Liter pro Minute.")

    assert turn.kind == "confirm"
    # The clarifier is only ever asked about outstanding fields, never about
    # values the speaker already gave.
    assert clarifier.asked == [["geschwindigkeitsstufe", "volumenstrom"]]


@pytest.mark.anyio
async def test_unanswered_clarification_keeps_asking(
    domain: Domain, prompts: Prompts
) -> None:
    session, _ = _session(
        domain, prompts, "bewaesserung", {"giesswagen": "Gießwagen 2"}, answers={}
    )
    await session.submit("Mit dem Gießwagen zwei.")
    turn = await session.submit("Ähm.")
    assert turn.kind == "question"
    assert session.state == "clarifying"


@pytest.mark.anyio
async def test_date_default_is_applied_by_code(
    domain: Domain, prompts: Prompts
) -> None:
    """`datum` has `default: today` and must never need to be asked about."""
    session, _ = _session(domain, prompts, "bewaesserung", COMPLETE_BEWAESSERUNG)
    turn = await session.submit("...")
    assert turn.values["datum"], "today's date should have been filled in"


@pytest.mark.anyio
async def test_empty_utterance_is_rejected(domain: Domain, prompts: Prompts) -> None:
    session, _ = _session(domain, prompts, "bewaesserung", {})
    turn = await session.submit("   ")
    assert turn.kind == "failed"
    # The message comes from prompts/messages/de.yaml, not from the core.
    assert turn.message == prompts.message("session.no_speech")


@pytest.mark.anyio
async def test_invalid_draft_is_refused_at_the_write_boundary(
    domain: Domain, prompts: Prompts, tmp_path: Path
) -> None:
    """A value of the wrong type must not be stored, however it reached the draft."""
    database = Database(tmp_path / "records.db", domain)
    session, _ = _session(
        domain, prompts, "bewaesserung", WRONGLY_TYPED_BEWAESSERUNG, database=database
    )
    await session.submit("...")

    turn = session.confirm()
    assert turn.kind == "failed"
    assert any(e.startswith("geschwindigkeitsstufe:") for e in turn.errors)
    # The speaker sees the field's label, not the validator's English.
    label = domain.record_type("bewaesserung").field("geschwindigkeitsstufe").label
    assert label in turn.message
    assert "Input should" not in turn.message
    assert database.count(domain.record_type("bewaesserung")) == 0
    # The draft survives, so the speaker can correct it again.
    assert session.state == "confirming"


def test_questions_follow_declaration_order(domain: Domain) -> None:
    record_type = domain.record_type("pflanzenschutz")
    questions = questions_for(record_type, ["wartezeit", "datum", "kultur"])
    assert [q.field_name for q in questions] == ["datum", "kultur", "wartezeit"]


def test_a_question_primes_asr_for_the_field_it_asks(
    domain: Domain, prompts: Prompts
) -> None:
    """A question names the fields it asks for, and the ASR prior for the
    answer is built from exactly those fields' declared hints."""
    record_type = domain.record_type("pflanzenschutz")
    turn = Turn(
        kind="question", questions=questions_for(record_type, ["konzentration"])
    )
    assert turn.pending_fields == ["konzentration"]

    primed = build_prompt(
        domain,
        prefix=prompts.message("asr.expected_prefix"),
        record_type=record_type,
        pending_fields=turn.pending_fields,
    )
    assert any(
        "Prozent" in hint for hint in record_type.field("konzentration").vocab_hints
    )
    assert "Prozent" in primed.removeprefix(domain.asr_prompt.strip())


# --------------------------------------------------------------------------
# Deciding the record type
#
# Routing is the one stage that can be wrong without any field looking wrong,
# so an undecided route asks rather than guesses. The state that question opens
# is a state like any other: what was already said is still on the record.
# --------------------------------------------------------------------------


class UndecidedRouter:
    """Returns whatever the test wants, and counts how often it was asked."""

    def __init__(self, *results: RoutingResult) -> None:
        self.results = list(results)
        self.seen: list[str] = []

    async def route(self, utterance: str) -> RoutingResult:
        self.seen.append(utterance)
        return self.results.pop(0) if len(self.results) > 1 else self.results[0]


class RecordingExtractor(StubExtractor):
    """A stub extractor that remembers what it was asked to extract from."""

    def __init__(self, values: dict[str, Any]) -> None:
        super().__init__(values)
        self.seen: list[str] = []

    async def extract(
        self,
        utterance: str,
        record_type: RecordTypeDecl,
        *,
        today: dt.date | None = None,
    ) -> ExtractionResult:
        self.seen.append(utterance)
        return await super().extract(utterance, record_type)


def _undecided(
    domain: Domain,
    prompts: Prompts,
    router: UndecidedRouter,
    extracted: dict[str, Any],
) -> tuple[Session, RecordingExtractor]:
    extractor = RecordingExtractor(extracted)
    session = Session(
        Settings(),
        domain,
        prompts,
        router=router,  # type: ignore[arg-type]
        extractor=extractor,  # type: ignore[arg-type]
        clarifier=StubClarifier({}),  # type: ignore[arg-type]
    )
    return session, extractor


@pytest.mark.anyio
async def test_an_unrouted_utterance_asks_instead_of_failing(
    domain: Domain, prompts: Prompts
) -> None:
    router = UndecidedRouter(RoutingResult(None, 0.0, "kein Treffer", "abstained"))
    session, _ = _undecided(domain, prompts, router, COMPLETE_BEWAESSERUNG)

    turn = await session.submit("Irgendwas mit Beet drei.")

    assert turn.kind == "choose"
    assert session.state == "disambiguating"
    # Every declared record type is on offer; nothing is hard-coded.
    assert {o.record_type_id for o in turn.options} == set(domain.record_type_ids)
    # The words survive the question — that is the whole point of the state.
    assert session.said == ["Irgendwas mit Beet drei."]


@pytest.mark.anyio
async def test_a_route_the_model_does_not_believe_is_not_used(
    domain: Domain, prompts: Prompts
) -> None:
    """Below `routing.min_confidence` the speaker decides, not the model."""
    unsure = RoutingResult(
        domain.record_type("duengung"), 0.2, "unsicher", "low_confidence"
    )
    router = UndecidedRouter(unsure)
    session, extractor = _undecided(domain, prompts, router, COMPLETE_BEWAESSERUNG)

    turn = await session.submit("Zwanzig Liter ausgebracht.")

    assert turn.kind == "choose"
    assert extractor.seen == [], "extraction must not run against a guessed schema"
    # The guess is offered first rather than discarded.
    assert turn.options[0].record_type_id == "duengung"
    assert turn.options[0].suggested


@pytest.mark.anyio
async def test_naming_the_record_type_continues_the_same_utterance(
    domain: Domain, prompts: Prompts
) -> None:
    """The answer settles the type; extraction still runs on what was said."""
    router = UndecidedRouter(RoutingResult(None, 0.0, "kein Treffer", "abstained"))
    session, extractor = _undecided(domain, prompts, router, COMPLETE_BEWAESSERUNG)

    await session.submit("Beet drei, Stufe zwei, zwölf Liter pro Minute.")
    turn = await session.submit("Bewässerung.")

    assert turn.kind == "confirm"
    assert session.record_type is not None
    assert session.record_type.id == "bewaesserung"
    # A named answer is resolved from the declaration, without a second route.
    assert len(router.seen) == 1
    # The original utterance is what gets extracted, not the one-word answer.
    assert "zwölf Liter pro Minute" in extractor.seen[0]


@pytest.mark.anyio
async def test_an_unnamed_answer_is_routed_over_everything_said(
    domain: Domain, prompts: Prompts
) -> None:
    router = UndecidedRouter(
        RoutingResult(None, 0.0, "kein Treffer", "abstained"),
        RoutingResult(domain.record_type("ernte"), 0.9, "geerntet", "routed"),
    )
    session, extractor = _undecided(domain, prompts, router, {})

    await session.submit("Zwei Kisten vom Beet geholt.")
    await session.submit("Das war, was wir eingebracht haben.")

    assert (
        router.seen[1]
        == "Zwei Kisten vom Beet geholt. Das war, was wir eingebracht haben."
    )
    assert extractor.seen[0] == router.seen[1]


@pytest.mark.anyio
async def test_picking_from_the_list_needs_no_model(
    domain: Domain, prompts: Prompts
) -> None:
    """The deterministic escape hatch when speaking the name does not work."""
    router = UndecidedRouter(RoutingResult(None, 0.0, "kein Treffer", "abstained"))
    session, extractor = _undecided(domain, prompts, router, COMPLETE_BEWAESSERUNG)

    await session.submit("Heute Morgen gemacht.")
    turn = await session.choose("bewaesserung")

    assert turn.kind == "confirm"
    assert len(router.seen) == 1
    assert extractor.seen == ["Heute Morgen gemacht."]


@pytest.mark.anyio
async def test_a_second_utterance_after_a_written_record_starts_fresh(
    domain: Domain, prompts: Prompts
) -> None:
    """Continuation is for open questions only; a finished record is finished."""
    session, _ = _session(domain, prompts, "bewaesserung", COMPLETE_BEWAESSERUNG)
    await session.submit("Erste Aufnahme.")
    session.confirm()

    await session.submit("Zweite Aufnahme.")
    assert session.said == ["Zweite Aufnahme."]


# --------------------------------------------------------------------------
# What the speaker is still being asked
# --------------------------------------------------------------------------


@pytest.mark.anyio
async def test_an_unusable_recording_does_not_lose_the_question(
    domain: Domain, prompts: Prompts
) -> None:
    """A driver must be able to re-ask exactly what it asked before.

    An empty transcript, a silent microphone or a refused save all arrive here
    as "nothing happened". If the outstanding question were not retrievable,
    every such interruption would look to the speaker like a lost conversation.
    """
    session, _ = _session(
        domain,
        prompts,
        "bewaesserung",
        {"giesswagen": "Gießwagen 2", "beete": ["Beet 3"]},
    )
    asked = await session.submit("Beet drei mit dem Gießwagen zwei gewässert.")

    interrupted = await session.submit("   ")
    assert interrupted.kind == "failed"
    assert session.current_turn is asked
    assert session.state == "clarifying"


@pytest.mark.anyio
async def test_a_refused_save_keeps_the_draft_on_screen(
    domain: Domain, prompts: Prompts, tmp_path: Path
) -> None:
    database = Database(tmp_path / "records.db", domain)
    session, _ = _session(
        domain, prompts, "bewaesserung", WRONGLY_TYPED_BEWAESSERUNG, database=database
    )
    ready = await session.submit("...")

    assert session.confirm().kind == "failed"
    assert session.current_turn is not None
    assert session.current_turn.values["giesswagen"] == ready.values["giesswagen"]


@pytest.mark.anyio
async def test_a_repeat_answer_arriving_before_any_item_is_kept(
    domain: Domain, prompts: Prompts
) -> None:
    """A detail answer with no item yet must not be silently dropped.

    Nothing in the shipped schema repeats, so this guards the mechanism rather
    than a live record type: without it the answer vanishes and the same
    question is asked for ever.
    """
    record_type = RecordTypeDecl(
        id="inspektion",
        label="Inspektion",
        description="Mehrere Befunde je Aufnahme.",
        fields=[FieldDecl(name="mast", label="Mast", type="string", required=True)],
        repeat=RepeatDecl(
            name="befunde",
            label="Befunde",
            fields=[
                FieldDecl(name="schaden", label="Schaden", type="string", required=True)
            ],
        ),
    )
    only = domain.model_copy(update={"record_types": [record_type]})
    session = Session(
        Settings(),
        only,
        prompts,
        router=StubRouter(record_type),  # type: ignore[arg-type]
        extractor=StubExtractor({"mast": "Mast 12"}),  # type: ignore[arg-type]
        clarifier=StubClarifier({"schaden": "Isolator gerissen"}),  # type: ignore[arg-type]
    )

    await session.submit("Mast zwölf kontrolliert.")
    turn = await session.submit("Isolator gerissen.")

    assert turn.items == [{"schaden": "Isolator gerissen"}]
    assert turn.kind == "confirm"


@pytest.mark.anyio
async def test_defaults_resolve_to_the_date_the_utterance_was_spoken(
    domain: Domain, prompts: Prompts
) -> None:
    """Reprocessing stored audio must not re-date the record to the rerun.

    `datum` is declared `default: today`. Left to resolve on its own it takes
    the day the session runs, which is right live and wrong for every replayed
    recording — the corpus would disagree with its own gold annotation on a
    required field, on every record.
    """
    spoken_on = dt.date(2026, 3, 14)
    record_type = domain.record_type("bewaesserung")
    session = Session(
        Settings(),
        domain,
        prompts,
        router=StubRouter(record_type),  # type: ignore[arg-type]
        extractor=StubExtractor(COMPLETE_BEWAESSERUNG),  # type: ignore[arg-type]
        clarifier=StubClarifier({}),  # type: ignore[arg-type]
        today=spoken_on,
    )

    turn = await session.submit("Beet drei gewässert.")
    assert turn.values["datum"] == "2026-03-14"
    assert turn.values["datum"] != dt.date.today().isoformat()


class VagueExtractor(StubExtractor):
    """Reports fields as unclear, as the model does for "letzte Woche"."""

    def __init__(self, values: dict[str, Any], unclear: Sequence[str]) -> None:
        super().__init__(values)
        self.unclear = tuple(unclear)
        self.today: dt.date | None = None

    async def extract(
        self,
        utterance: str,
        record_type: RecordTypeDecl,
        *,
        today: dt.date | None = None,
    ) -> ExtractionResult:
        self.today = today
        result = await super().extract(utterance, record_type)
        return dataclasses.replace(result, unclear=self.unclear)


def _vague_session(
    domain: Domain, prompts: Prompts, answers: dict[str, Any]
) -> tuple[Session, VagueExtractor, StubClarifier]:
    record_type = domain.record_type("bewaesserung")
    extractor = VagueExtractor(COMPLETE_BEWAESSERUNG, ["datum"])
    clarifier = StubClarifier(answers)
    session = Session(
        Settings(),
        domain,
        prompts,
        router=StubRouter(record_type),  # type: ignore[arg-type]
        extractor=extractor,  # type: ignore[arg-type]
        clarifier=clarifier,  # type: ignore[arg-type]
        today=dt.date(2026, 3, 14),
    )
    return session, extractor, clarifier


@pytest.mark.anyio
async def test_a_vague_date_is_asked_about_instead_of_defaulted(
    domain: Domain, prompts: Prompts
) -> None:
    """A span such as "letzte Woche" names no day.

    Defaulting it to today would record a day the speaker did not say, on a
    field that is otherwise never asked about.
    """
    session, _, _ = _vague_session(domain, prompts, {"datum": "2026-03-10"})

    turn = await session.submit("Letzte Woche Beet drei gewässert, Stufe zwei.")
    assert turn.kind == "question"
    assert [q.field_name for q in turn.questions] == ["datum"]
    assert is_blank(turn.values.get("datum"))

    turn = await session.submit("Am Dienstag.")
    assert turn.kind == "confirm"
    assert turn.values["datum"] == "2026-03-10"


@pytest.mark.anyio
async def test_both_agents_are_told_the_day_the_utterance_was_spoken(
    domain: Domain, prompts: Prompts
) -> None:
    """Relative dates resolve against the recording, not the day of a rerun."""
    session, extractor, clarifier = _vague_session(
        domain, prompts, {"datum": "2026-03-10"}
    )
    await session.submit("Letzte Woche Beet drei gewässert, Stufe zwei.")
    await session.submit("Am Dienstag.")
    assert extractor.today == dt.date(2026, 3, 14)
    assert clarifier.today == dt.date(2026, 3, 14)


@pytest.mark.anyio
async def test_every_recording_behind_a_record_is_linked_to_it(
    domain: Domain, prompts: Prompts, tmp_path: Path
) -> None:
    """A record built over several turns has several recordings behind it.

    The clarification answers are the evidence for what the speaker was asked
    and what they said, so losing them from the row makes that turn of the
    conversation unreachable from the record it produced.
    """
    database = Database(tmp_path / "records.db", domain)
    session, _ = _session(
        domain,
        prompts,
        "bewaesserung",
        {"giesswagen": "Gießwagen 2", "beete": ["Beet 3"]},
        answers={"geschwindigkeitsstufe": 2, "volumenstrom": "12 l/min"},
        database=database,
    )
    await session.submit("Beet drei gewässert.", capture_id="cap-initial")
    await session.submit("Stufe zwei, zwölf Liter.", capture_id="cap-answer")
    assert session.confirm().kind == "complete"

    row = database.fetch_all(domain.record_type("bewaesserung"))[0]
    assert json.loads(row["_capture_ids"]) == ["cap-initial", "cap-answer"]
    # The first one stays addressable on its own: it is the utterance that
    # started the record, which is a different question from what contributed.
    assert row["_capture_id"] == "cap-initial"


# --------------------------------------------------------------------------
# Correcting a value by hand
#
# On the confirmation screen the speaker may replace any value by typing it.
# The value is held at once to the rules the row must satisfy, a refusal leaves
# the draft untouched, and a stored row says which of its values were typed
# rather than spoken.


@pytest.mark.anyio
async def test_a_value_entered_by_hand_replaces_the_spoken_one(
    domain: Domain, prompts: Prompts
) -> None:
    session, _ = _session(domain, prompts, "bewaesserung", COMPLETE_BEWAESSERUNG)
    await session.submit("Beet drei mit dem Gießwagen zwei gewässert.")

    turn = session.correct("beete", ["Beet 4"])

    assert turn.kind == "confirm"
    assert turn.values["beete"] == ["Beet 4"]
    assert session.state == "confirming"


@pytest.mark.anyio
async def test_a_wrong_value_is_refused_at_once_and_the_draft_is_kept(
    domain: Domain, prompts: Prompts
) -> None:
    session, _ = _session(domain, prompts, "bewaesserung", COMPLETE_BEWAESSERUNG)
    ready = await session.submit("Beet drei mit dem Gießwagen zwei gewässert.")

    refused = session.correct("geschwindigkeitsstufe", "schnell")  # declared integer

    assert refused.kind == "failed"
    label = domain.record_type("bewaesserung").field("geschwindigkeitsstufe").label
    assert label in refused.message
    assert "Input should" not in refused.message
    assert session.draft is not None
    assert session.draft.values["geschwindigkeitsstufe"] == 2
    assert session.current_turn is ready


@pytest.mark.anyio
async def test_a_value_entered_by_hand_can_supply_what_is_missing(
    domain: Domain, prompts: Prompts
) -> None:
    incomplete = {
        k: v for k, v in COMPLETE_BEWAESSERUNG.items() if k != "geschwindigkeitsstufe"
    }
    session, _ = _session(domain, prompts, "bewaesserung", incomplete)
    asked = await session.submit("Beet drei mit dem Gießwagen zwei gewässert.")
    assert asked.pending_fields == ["geschwindigkeitsstufe"]

    turn = session.correct("geschwindigkeitsstufe", "2")

    assert turn.kind == "confirm"
    assert turn.values["geschwindigkeitsstufe"] == 2


@pytest.mark.anyio
async def test_clearing_a_required_value_asks_for_it_again(
    domain: Domain, prompts: Prompts
) -> None:
    session, _ = _session(domain, prompts, "bewaesserung", COMPLETE_BEWAESSERUNG)
    await session.submit("Beet drei mit dem Gießwagen zwei gewässert.")

    turn = session.correct("giesswagen", None)

    assert turn.kind == "question"
    assert turn.pending_fields == ["giesswagen"]
    assert session.state == "clarifying"


@pytest.mark.anyio
async def test_values_entered_by_hand_are_marked_in_the_stored_row(
    domain: Domain, prompts: Prompts, tmp_path: Path
) -> None:
    """A typed value in a statutory record must stay distinguishable."""
    database = Database(tmp_path / "records.db", domain)
    record_type = domain.record_type("bewaesserung")

    spoken, _ = _session(
        domain, prompts, "bewaesserung", COMPLETE_BEWAESSERUNG, database=database
    )
    await spoken.submit("Beet drei mit dem Gießwagen zwei gewässert.")
    assert spoken.confirm().kind == "complete"
    assert database.fetch_all(record_type)[0]["_corrected"] is None

    typed, _ = _session(
        domain, prompts, "bewaesserung", COMPLETE_BEWAESSERUNG, database=database
    )
    await typed.submit("Beet drei mit dem Gießwagen zwei gewässert.")
    typed.correct("beete", ["Beet 4"])
    typed.correct("volumenstrom", "15 l/min")
    assert typed.confirm().kind == "complete"

    rows = {row["_session_id"]: row for row in database.fetch_all(record_type)}
    assert json.loads(rows[typed.id]["_corrected"]) == ["beete", "volumenstrom"]
    assert rows[typed.id]["volumenstrom"] == "15"


@pytest.mark.anyio
async def test_a_field_of_one_item_is_corrected_in_that_item_only(
    domain: Domain, prompts: Prompts, tmp_path: Path
) -> None:
    """The removed first version wrote such a value into the shared header,
    which made the record impossible to save."""
    record_type = RecordTypeDecl(
        id="inspektion",
        label="Inspektion",
        description="Mehrere Befunde je Aufnahme.",
        fields=[FieldDecl(name="mast", label="Mast", type="string", required=True)],
        repeat=RepeatDecl(
            name="befunde",
            label="Befunde",
            fields=[
                FieldDecl(name="schaden", label="Schaden", type="string", required=True)
            ],
        ),
    )
    only = domain.model_copy(update={"record_types": [record_type]})
    database = Database(tmp_path / "records.db", only)
    session = Session(
        Settings(),
        only,
        prompts,
        database=database,
        router=StubRouter(record_type),  # type: ignore[arg-type]
        extractor=StubExtractor(  # type: ignore[arg-type]
            {"mast": "Mast 12"},
            [{"schaden": "Isolator gerissen"}, {"schaden": "Seil verdreht"}],
        ),
    )
    await session.submit(
        "Mast zwölf, Isolator gerissen, nächster Eintrag, Seil verdreht."
    )

    # A field of an item needs the item; a shared field takes none.
    assert session.correct("schaden", "Seil gerissen").kind == "failed"
    assert session.correct("schaden", "Seil gerissen", item=5).kind == "failed"
    assert session.correct("mast", "Mast 13", item=0).kind == "failed"

    turn = session.correct("schaden", "Seil gerissen", item=1)

    assert turn.items == [
        {"schaden": "Isolator gerissen"},
        {"schaden": "Seil gerissen"},
    ]
    assert "schaden" not in turn.values
    assert session.confirm().kind == "complete"
    rows = sorted(database.fetch_all(record_type), key=lambda row: row["schaden"])
    assert [row["schaden"] for row in rows] == ["Isolator gerissen", "Seil gerissen"]
    assert [row["_corrected"] for row in rows] == [None, '["schaden"]']


def test_there_is_nothing_to_correct_without_a_draft(
    domain: Domain, prompts: Prompts
) -> None:
    session, _ = _session(domain, prompts, "bewaesserung", COMPLETE_BEWAESSERUNG)
    turn = session.correct("beete", ["Beet 4"])
    assert turn.kind == "failed"
    assert turn.message == prompts.message("session.no_draft")


@pytest.mark.parametrize(
    ("decl", "typed", "stored"),
    [
        (
            FieldDecl(name="faktor", label="Faktor", type="decimal"),
            "0,5",
            Decimal("0.5"),
        ),
        (
            FieldDecl(name="beete", label="Beete", type="string_list"),
            "Beet 3, Beet 4",
            ["Beet 3", "Beet 4"],
        ),
        (FieldDecl(name="abgeraeumt", label="Abgeräumt", type="boolean"), "Ja", True),
        (
            FieldDecl(name="abgeraeumt", label="Abgeräumt", type="boolean"),
            "nein",
            False,
        ),
        (
            FieldDecl(
                name="menge", label="Menge", type="quantity", units=["ml", "g", "L"]
            ),
            "0,5 g",
            {"value": "0.5", "unit": "g"},
        ),
        (
            FieldDecl(
                name="art", label="Art", type="enum", enum_values=["Nebel", "Düse"]
            ),
            "Düse",
            "Düse",
        ),
        (
            FieldDecl(name="datum", label="Datum", type="date"),
            "2026-10-14",
            dt.date(2026, 10, 14),
        ),
        (FieldDecl(name="bemerkung", label="Bemerkung"), "  ", None),
    ],
)
def test_typed_text_is_read_the_way_it_is_shown(
    decl: FieldDecl, typed: str, stored: Any
) -> None:
    assert strict_value(decl, parse_value(decl, typed, ("ja", "nein"))) == stored


@pytest.mark.parametrize(
    ("decl", "typed"),
    [
        (FieldDecl(name="stufe", label="Stufe", type="integer"), "schnell"),
        (FieldDecl(name="faktor", label="Faktor", type="decimal"), "etwas"),
        (FieldDecl(name="abgeraeumt", label="Abgeräumt", type="boolean"), "vielleicht"),
        (
            FieldDecl(name="menge", label="Menge", type="quantity", units=["ml", "g"]),
            "5",
        ),
        (
            FieldDecl(name="menge", label="Menge", type="quantity", units=["ml", "g"]),
            "5 Kisten",
        ),
        (
            FieldDecl(
                name="art", label="Art", type="enum", enum_values=["Nebel", "Düse"]
            ),
            "Sprühen",
        ),
        (FieldDecl(name="datum", label="Datum", type="date"), "14.10.2026"),
    ],
)
def test_typed_text_the_record_would_refuse_is_refused(
    decl: FieldDecl, typed: str
) -> None:
    with pytest.raises(ValueError):
        strict_value(decl, parse_value(decl, typed, ("ja", "nein")))


class AmbiguousExtractor(StubExtractor):
    """Returns `values` with one value taken out as could-be-either."""

    def __init__(self, values: dict[str, Any], ambiguity: Ambiguity) -> None:
        super().__init__(values)
        self.ambiguity = ambiguity

    async def extract(
        self,
        utterance: str,
        record_type: RecordTypeDecl,
        *,
        today: dt.date | None = None,
    ) -> ExtractionResult:
        result = await super().extract(utterance, record_type, today=today)
        return dataclasses.replace(result, ambiguous=(self.ambiguity,))


class NotingClarifier(StubClarifier):
    def __init__(self) -> None:
        super().__init__({})
        self.notes: list[dict[str, str]] = []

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
        self.notes.append(dict(notes or {}))
        return {}


@pytest.mark.anyio
async def test_a_value_that_could_be_either_field_is_asked_about_by_name(
    domain: Domain, prompts: Prompts
) -> None:
    """The question says what was heard, and the answer is read with it."""
    record_type = domain.record_type("bewaesserung")
    values = {k: v for k, v in COMPLETE_BEWAESSERUNG.items() if k != "volumenstrom"}
    clarifier = NotingClarifier()
    session = Session(
        Settings(),
        domain,
        prompts,
        router=StubRouter(record_type),  # type: ignore[arg-type]
        extractor=AmbiguousExtractor(  # type: ignore[arg-type]
            values,
            Ambiguity("volumenstrom", "12 l/min", ("Volumenstrom", "Durchfluss")),
        ),
        clarifier=clarifier,  # type: ignore[arg-type]
    )
    turn = await session.submit("Gießwagen zwei, Beet drei, Stufe zwei, zwölf.")
    assert turn.kind == "question"
    (question,) = turn.questions
    note = prompts.message(
        "session.which_field",
        value="12 l/min",
        labels=prompts.message("session.or").join(["Volumenstrom", "Durchfluss"]),
    )
    assert question.text.endswith(note)
    await session.submit("Der Volumenstrom.")
    assert clarifier.notes == [{"volumenstrom": note}]
