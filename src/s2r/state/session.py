"""The per-session state machine.

One `Session` is one conversation about one record. It accepts utterances and
returns `Turn`s; it performs no I/O of its own, so the same object backs the
Gradio app, a CLI and the test harness.

The state is deliberately small:

    IDLE ──utterance──▶ ROUTED ──missing?──▶ CLARIFYING ──answers──┐
             │            │                       ▲                │
             │            │                       └────────────────┘
             │            ▼ complete
             │       CONFIRMING ──approve──▶ WRITTEN
             │            ▲
             └─unsure─▶ DISAMBIGUATING ──which kind?──┘

Every state that asks something keeps what was already said. A speaker who is
asked a question and answers it is continuing one record, not starting another,
and that is true whether the question was "which activity was that?" or "how
much?". The utterance that could not be routed is held, not discarded, so the
answer only has to supply the one thing that was missing.

Confirmation is not optional. Pesticide records are statutory data under EU Reg.
(EC) No 1107/2009, and a silently written mishearing of a dosage is the worst
failure this system has. The speaker sees what is about to be stored.
"""

from __future__ import annotations

import datetime as dt
import logging
import re
import unicodedata
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import ValidationError

from s2r.clarification import Clarifier, Question, Turn, choices_for, questions_for
from s2r.config import Settings
from s2r.extraction import ExtractionResult, Extractor
from s2r.persistence import Database
from s2r.prompts import Prompts
from s2r.routing import Router
from s2r.schema import (
    Domain,
    Entry,
    FieldDecl,
    RecordTypeDecl,
    is_blank,
    lacks_unit,
    merge_answer,
    record_model,
    resolve_default,
    resolve_reference,
    strict_value,
    unmet_one_of,
    unresolved,
)

log = logging.getLogger(__name__)

State = Literal["idle", "disambiguating", "clarifying", "confirming", "written"]


@dataclass
class Draft:
    """A record being assembled across turns."""

    record_type: RecordTypeDecl
    values: dict[str, Any] = field(default_factory=dict)
    items: list[dict[str, Any]] = field(default_factory=list)
    capture_ids: list[str] = field(default_factory=list)
    corrected: set[tuple[int | None, str]] = field(default_factory=set)
    """Values entered by hand rather than spoken, as (item index, field name);
    the index is None for a shared field."""
    notes: dict[str, str] = field(default_factory=dict)
    """Per field, what to add to its question: a value that was said but could
    belong to more than one field."""

    def missing_required(self) -> list[str]:
        result = ExtractionResult(
            record_type=self.record_type, values=self.values, items=self.items
        )
        return result.missing_required()

    def awaiting_unit(self) -> list[str]:
        """Fields whose number is known and whose unit is still wanted."""
        result = ExtractionResult(
            record_type=self.record_type, values=self.values, items=self.items
        )
        return result.awaiting_unit()

    def apply_defaults(
        self, *, today: dt.date | None = None, skip: Sequence[str] = ()
    ) -> list[str]:
        """Fill declared defaults for still-empty fields. Returns what it filled.

        Applied in code, never by the model: a model that invents a plausible
        default is indistinguishable from one that misheard a real value.
        Fields in `skip` were mentioned too vaguely to fill. A default would
        overrule what was said, so they stay empty and are asked about.
        """
        filled: list[str] = []
        for decl in self.record_type.fields:
            if decl.name in skip or not is_blank(self.values.get(decl.name)):
                continue
            default = resolve_default(decl, today=today)
            if default is not None:
                self.values[decl.name] = default
                filled.append(decl.name)
        return filled

    def match_names(self, entries: Callable[[str], Sequence[Entry]]) -> None:
        """Match every spoken name against the list it has to come from.

        Run on every turn, so an entry added to a list while a record is open
        is found, and one removed is no longer claimed. A name that matches no
        entry, or several, is kept as it was spoken, and is then asked about.
        """
        record_type = self.record_type
        repeated = (
            {f.name for f in record_type.repeat.fields} if record_type.repeat else set()
        )
        lists: dict[str, Sequence[Entry]] = {}
        for decl in record_type.all_fields:
            if decl.type != "reference" or decl.references is None:
                continue
            if decl.references not in lists:
                lists[decl.references] = entries(decl.references)
            holders = self.items if decl.name in repeated else [self.values]
            for holder in holders:
                if not is_blank(holder.get(decl.name)):
                    holder[decl.name] = resolve_reference(
                        holder[decl.name], lists[decl.references]
                    )

    def validate(self) -> list[str]:
        """Check the draft against the strict record model. Empty means valid.

        The extraction model lets everything be optional so the model can
        report what was said; this is the other half of that split. `required`
        and every type constraint — enum membership, integer-ness, dates — are
        enforced here, at the one place a row can be written, whatever route a
        value took into the draft: extraction, a merged clarification answer or
        a declared default.
        """
        payload: dict[str, Any] = dict(self.values)
        if self.record_type.repeat is not None:
            payload[self.record_type.repeat.name] = list(self.items)
        errors: list[str] = []
        try:
            record_model(self.record_type).model_validate(payload)
        except ValidationError as exc:
            errors = [
                f"{'.'.join(str(part) for part in error['loc']) or '?'}: {error['msg']}"
                for error in exc.errors()
            ]
        errors.extend(
            f"{group.fields[0]}: one of {', '.join(group.fields)} is required"
            for group in unmet_one_of(self.record_type, self.values)
        )
        return errors

    def rows(self) -> list[dict[str, Any]]:
        """Flatten to the rows that will be written.

        A repeat group produces one row per item, each carrying a copy of the
        shared header fields.
        """
        if self.record_type.repeat is None or not self.items:
            return [dict(self.values)]
        return [{**self.values, **item} for item in self.items]

    def corrected_by_row(self) -> list[list[str]]:
        """For each of `rows()`, the fields whose value was entered by hand."""
        shared = {name for index, name in self.corrected if index is None}
        if self.record_type.repeat is None or not self.items:
            return [sorted(shared)]
        return [
            sorted(shared | {name for index, name in self.corrected if index == row})
            for row in range(len(self.items))
        ]


class Session:
    """Drives one record from utterance to written row."""

    def __init__(
        self,
        settings: Settings,
        domain: Domain,
        prompts: Prompts,
        *,
        database: Database | None = None,
        router: Router | None = None,
        extractor: Extractor | None = None,
        clarifier: Clarifier | None = None,
        session_id: str | None = None,
        today: dt.date | None = None,
    ) -> None:
        self.settings = settings
        self.domain = domain
        self.prompts = prompts
        self.id = session_id or uuid.uuid4().hex[:12]
        self.today = today
        """The date the utterance was spoken, for fields declared `default: today`.

        Left unset this is the day the session runs, which is right for a live
        conversation and wrong for anything that reprocesses stored audio: the
        default would resolve to the day of the rerun rather than the day of the
        recording, and every dated record would disagree with what was said.
        """

        self.router = router or Router(settings, domain, prompts)
        self.extractor = extractor or Extractor(settings, prompts)
        self.clarifier = clarifier or Clarifier(settings, prompts)
        self.database = database
        self.state: State = "idle"
        self.draft: Draft | None = None
        self.said: list[str] = []
        """Everything spoken about the record in progress, oldest first.

        Held so that an utterance which could not be routed survives the
        question about it: the speaker names the activity, and extraction then
        runs over what they originally said rather than over the one word.
        """

        self.capture_ids: list[str] = []
        """Captures recorded before a draft existed, handed to it on creation."""

        self.current_turn: Turn | None = None
        """The last thing asked of the speaker.

        A driver that cannot advance the session — an unusable recording, a
        rejected save — re-renders this instead of showing nothing. Without it
        every interruption looks to the speaker like the conversation was lost,
        and they start again.
        """

    # -- introspection used by drivers to set the ASR prior ----------------

    @property
    def pending_fields(self) -> list[str]:
        if self.state != "clarifying" or self.draft is None:
            return []
        return self.draft.missing_required()

    @property
    def record_type(self) -> RecordTypeDecl | None:
        return self.draft.record_type if self.draft else None

    @property
    def awaiting(self) -> str:
        """What the session wants next, for a driver labelling a recording."""
        if self.state in ("disambiguating", "clarifying"):
            return self.state
        return "initial"

    def reset(self) -> None:
        self.state = "idle"
        self.draft = None
        self.said = []
        self.capture_ids = []
        self.current_turn = None

    def _emit(self, turn: Turn) -> Turn:
        """Record what was asked, so a driver can ask it again unchanged."""
        if turn.kind != "failed":
            self.current_turn = turn
        return turn

    # -- the loop ----------------------------------------------------------

    async def submit(self, utterance: str, *, capture_id: str | None = None) -> Turn:
        """Feed one utterance in and get back what the system wants next."""
        if not utterance.strip():
            return Turn(
                kind="failed", message=self.prompts.message("session.no_speech")
            )

        if self.state == "clarifying" and self.draft is not None:
            return await self._continue(utterance, capture_id)
        if self.state == "disambiguating":
            return await self._resolve(utterance, capture_id)
        return await self._begin(utterance, capture_id)

    def _remember(self, utterance: str, capture_id: str | None) -> None:
        """Attach an utterance and its recording to the record in progress."""
        self.said.append(utterance.strip())
        if capture_id is None:
            return
        if self.draft is not None:
            self.draft.capture_ids.append(capture_id)
        else:
            self.capture_ids.append(capture_id)

    async def _begin(self, utterance: str, capture_id: str | None) -> Turn:
        self.reset()
        self._remember(utterance, capture_id)
        routing = await self.router.route(utterance)

        # Abstention and a route the model itself does not believe are the same
        # situation: the record type is not known. Guessing here sends
        # extraction after the wrong schema and produces a confidently wrong
        # row, so the speaker is asked instead.
        if routing.record_type is None or routing.status == "low_confidence":
            log.info(
                "Routing undecided (%s, confidence=%.2f); asking the speaker",
                routing.status,
                routing.confidence,
            )
            return self._ask_record_type(routing.record_type)

        return await self._start_draft(routing.record_type)

    # -- disambiguation ----------------------------------------------------

    def _ask_record_type(
        self, suggested: RecordTypeDecl | None, *, again: bool = False
    ) -> Turn:
        """Ask which kind of record this is, keeping what was already said.

        The router's own reason is not shown: it is free text the model writes
        in whatever language it prefers, so it would put a second language in
        front of the speaker. It is in the log, where error analysis needs it.
        """
        self.state = "disambiguating"
        key = "session.still_unrouted" if again else "session.which_record_type"
        return self._emit(
            Turn(
                kind="choose",
                options=choices_for(self.domain, suggested=suggested),
                message=self.prompts.message(key),
            )
        )

    async def _resolve(self, utterance: str, capture_id: str | None) -> Turn:
        """Interpret an answer to "which kind of record is this?"."""
        self._remember(utterance, capture_id)

        named = self._named_record_type(utterance)
        if named is not None:
            log.info("Speaker named record type %s", named.id)
            return await self._start_draft(named)

        # Not a bare name, so re-route — over everything said so far. The
        # answer on its own is a sentence about the activity and carries none
        # of the detail the routing catalogue matches against.
        routing = await self.router.route(self._transcript())
        if routing.record_type is None or routing.status == "low_confidence":
            return self._ask_record_type(routing.record_type, again=True)
        return await self._start_draft(routing.record_type)

    def _named_record_type(self, utterance: str) -> RecordTypeDecl | None:
        """Match a spoken answer against the declared ids and labels.

        Deterministic on purpose: when the speaker answers with the name they
        were offered, no model needs to be asked again. Anything less than one
        unambiguous match falls through to the router.

        Short tokens are ignored, because a declaration's label often contains
        articles and conjunctions that would match any sentence at all.
        """
        spoken = set(_words(utterance))
        if not spoken:
            return None
        floor = self.settings.routing.name_token_min_length
        matched = [
            rt
            for rt in self.domain.record_types
            if spoken & {w for w in _words(rt.id) + _words(rt.label) if len(w) >= floor}
        ]
        return matched[0] if len(matched) == 1 else None

    def _transcript(self) -> str:
        """Everything said about this record, as one utterance."""
        return " ".join(self.said)

    async def choose(self, record_type_id: str) -> Turn:
        """Settle the record type directly, for a driver that offers a list.

        The deterministic counterpart to answering by voice: no model decides,
        and the utterance that could not be routed is extracted as spoken.
        """
        if self.state not in ("idle", "disambiguating"):
            return Turn(
                kind="failed", message=self.prompts.message("session.no_choice")
            )
        try:
            record_type = self.domain.record_type(record_type_id)
        except KeyError:
            log.warning("Ignoring unknown record type %r", record_type_id)
            return Turn(
                kind="failed", message=self.prompts.message("session.no_choice")
            )
        return await self._start_draft(record_type)

    async def _start_draft(self, record_type: RecordTypeDecl) -> Turn:
        """Extract into a new draft from everything said so far."""
        extraction = await self.extractor.extract(
            self._transcript(), record_type, today=self.today
        )
        draft = Draft(
            record_type=record_type,
            values=dict(extraction.values),
            items=list(extraction.items),
            capture_ids=list(self.capture_ids),
        )
        self.capture_ids = []
        draft.apply_defaults(today=self.today, skip=extraction.unclear)
        or_word = self.prompts.message("session.or")
        for ambiguity in extraction.ambiguous:
            draft.notes[ambiguity.field_name] = self.prompts.message(
                "session.which_field",
                value=ambiguity.said,
                labels=or_word.join(ambiguity.labels),
            )
        self.draft = draft
        return self._next_turn()

    async def _continue(self, utterance: str, capture_id: str | None) -> Turn:
        assert self.draft is not None
        self._remember(utterance, capture_id)
        record_type = self.draft.record_type
        missing = self.draft.missing_required()
        answered = await self.clarifier.fill(
            utterance,
            record_type,
            missing,
            self.draft.awaiting_unit(),
            today=self.today,
            notes=self.draft.notes,
        )

        repeat = record_type.repeat
        repeat_names = {f.name for f in repeat.fields} if repeat is not None else set()
        for name, value in answered.items():
            decl = record_type.field(name)
            if name in repeat_names:
                # A detail answer applies to whichever items lack it. With one
                # item this is unambiguous; with several it is a simplification
                # worth revisiting once real multi-item audio exists.
                if not self.draft.items:
                    # The speaker answered a detail question before any item
                    # existed. Dropping it here would lose the answer and ask
                    # the same question again, for ever.
                    self.draft.items.append({})

                # An item with a number but no unit is settled only once no
                # item is open, so a whole value never overwrites a number. A
                # name that matched nothing is open: it is not an answer yet.
                def is_open(current: Any, decl: FieldDecl = decl) -> bool:
                    return is_blank(current) or unresolved(decl, current)

                has_gap = any(is_open(item.get(name)) for item in self.draft.items)
                for item in self.draft.items:
                    current = item.get(name)
                    if is_open(current) or (not has_gap and lacks_unit(decl, current)):
                        item[name] = merge_answer(decl, current, value)
            else:
                self.draft.values[name] = merge_answer(
                    decl, self.draft.values.get(name), value
                )

        if not answered:
            # Nothing new was said, but a list may have changed meanwhile.
            self.draft.match_names(self._entries)
            still = self.draft.missing_required()
            if not still:
                return self._next_turn()
            return self._emit(
                Turn(
                    kind="question",
                    record_type=self.draft.record_type,
                    questions=self._questions(still),
                    values=dict(self.draft.values),
                    items=list(self.draft.items),
                    message=self.prompts.message("session.nothing_extracted"),
                )
            )
        return self._next_turn()

    def _entries(self, table_id: str) -> list[Entry]:
        """A master-data list as it stands now; empty without a database."""
        if self.database is None:
            return []
        return self.database.entries(table_id)

    def _questions(self, missing: list[str]) -> list[Question]:
        """Questions for what is missing. A name that must come from a list is
        asked for with the list's entries, or told that the list is empty."""
        assert self.draft is not None
        record_type = self.draft.record_type
        notes = dict(self.draft.notes)
        for name in missing:
            decl = record_type.field(name)
            if decl.type != "reference" or decl.references is None:
                continue
            names = [entry.name for entry in self._entries(decl.references)]
            notes[name] = (
                f"({' | '.join(names)})"
                if names
                else self.prompts.message("session.no_entries", label=decl.label)
            )
        return questions_for(record_type, missing, self.draft.awaiting_unit(), notes)

    def _next_turn(self) -> Turn:
        assert self.draft is not None
        self.draft.match_names(self._entries)
        missing = self.draft.missing_required()
        if missing:
            self.state = "clarifying"
            return self._emit(
                Turn(
                    kind="question",
                    record_type=self.draft.record_type,
                    questions=self._questions(missing),
                    values=dict(self.draft.values),
                    items=list(self.draft.items),
                )
            )
        self.state = "confirming"
        return self._emit(
            Turn(
                kind="confirm",
                record_type=self.draft.record_type,
                values=dict(self.draft.values),
                items=list(self.draft.items),
            )
        )

    def confirm(self) -> Turn:
        """Approve the draft and write it. The only path that persists a record."""
        if self.state != "confirming" or self.draft is None:
            return Turn(
                kind="failed",
                message=self.prompts.message("session.no_draft_to_confirm"),
            )

        record_type = self.draft.record_type
        # Matched again: an entry deleted since the draft was shown must not be
        # written as a reference to nothing.
        self.draft.match_names(self._entries)
        errors = self.draft.validate()
        if errors:
            log.warning("Draft rejected at write boundary: %s", errors)
            return Turn(
                kind="failed",
                record_type=record_type,
                values=dict(self.draft.values),
                items=list(self.draft.items),
                errors=errors,
                message=self.prompts.message(
                    "session.invalid",
                    errors=", ".join(_invalid_labels(record_type, errors)),
                ),
            )

        rows = self.draft.rows()
        if self.database is not None:
            self.database.insert_rows(
                record_type,
                rows,
                session_id=self.id,
                capture_ids=list(self.draft.capture_ids),
                corrected=self.draft.corrected_by_row(),
            )
        turn = Turn(
            kind="complete",
            record_type=record_type,
            values=dict(self.draft.values),
            items=list(self.draft.items),
            message=self.prompts.message("session.saved", count=len(rows)),
        )
        self.reset()
        self.state = "written"
        return self._emit(turn)

    def correct(self, field_name: str, value: Any, *, item: int | None = None) -> Turn:
        """Replace one value of the draft with one entered by hand.

        The value is held at once to the rules the row must satisfy, and a
        refused value leaves the draft as it was: the speaker learns that
        "schnell" is not a speed step while looking at it, not when saving. A
        field of a repeated item is changed in that item only, `item` counting
        from zero. The draft is then evaluated again, so clearing a required
        field brings its question back.
        """
        if self.draft is None or self.state not in ("clarifying", "confirming"):
            return Turn(kind="failed", message=self.prompts.message("session.no_draft"))

        draft = self.draft
        record_type = draft.record_type
        repeated = (
            {f.name for f in record_type.repeat.fields} if record_type.repeat else set()
        )
        in_item = field_name in repeated
        if (
            field_name not in {f.name for f in record_type.all_fields}
            or in_item != (item is not None)
            or (item is not None and not 0 <= item < len(draft.items))
        ):
            log.warning("Ignoring correction of %r (item %r)", field_name, item)
            return Turn(
                kind="failed", message=self.prompts.message("session.no_such_field")
            )

        decl = record_type.field(field_name)
        try:
            checked = self._checked(decl, value)
        except ValueError as exc:
            log.info("Correction refused: %s", exc)
            return Turn(
                kind="failed",
                errors=[str(exc)],
                message=self.prompts.message(
                    "session.correction_invalid", label=self._accepted(decl)
                ),
            )

        target = draft.values if item is None else draft.items[item]
        target[field_name] = checked
        # Marked only while the field holds a value typed by hand: a cleared
        # field that is then answered by voice holds a spoken value again.
        if checked is None:
            draft.corrected.discard((item, field_name))
        else:
            draft.corrected.add((item, field_name))
        log.info("Corrected %s (item %s) by hand", field_name, item)
        return self._next_turn()

    def _checked(self, decl: FieldDecl, value: Any) -> Any:
        """A value entered by hand, as the record will hold it.

        A name must match exactly one entry of its list, as a spoken one must;
        everything else is held to the record model. ValueError otherwise.
        """
        if decl.type != "reference" or decl.references is None or is_blank(value):
            return strict_value(decl, value)
        matched = resolve_reference(value, self._entries(decl.references))
        if unresolved(decl, matched):
            raise ValueError(f"{decl.name}: {value!r} names no single entry")
        return matched

    def _accepted(self, decl: FieldDecl) -> str:
        """The field's label, followed by what it accepts when that is a list."""
        if decl.type == "reference" and decl.references is not None:
            options = [entry.name for entry in self._entries(decl.references)]
        else:
            options = list(decl.units or decl.enum_values or [])
        return f"{decl.label} ({' | '.join(options)})" if options else decl.label


def _invalid_labels(record_type: RecordTypeDecl, errors: list[str]) -> list[str]:
    """The declared labels of the fields named in validation errors.

    The errors themselves are the validator's text, in its language rather than
    the speaker's, so they go to the log and the speaker is told which fields.
    """
    fields = {decl.name: decl.label for decl in record_type.all_fields}
    labels: list[str] = []
    for error in errors:
        path = error.split(":", 1)[0].split(".")
        label = next((fields[part] for part in path if part in fields), path[0])
        if label not in labels:
            labels.append(label)
    return labels


def _words(text: str) -> list[str]:
    """Lower-case, accent-free word tokens.

    Unicode decomposition rather than any per-language mapping: it is the same
    operation for every alphabet the schema might be written in.
    """
    folded = unicodedata.normalize("NFKD", text.casefold())
    stripped = "".join(c for c in folded if not unicodedata.combining(c))
    return [w for w in re.split(r"[^0-9a-z]+", stripped) if w]
