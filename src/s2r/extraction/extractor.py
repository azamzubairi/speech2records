"""The Action Agent: utterance -> field values.

The model is handed the generated extraction model as its output type, so
Pydantic AI does the schema construction, validation and retry-on-invalid. The
prototype's `format="json"` plus regex fence-stripping plus manual `json.loads`
plus manual blank-checking all collapses into that. The output is prompted
JSON, not a tool call; the measurement behind that is at `s2r.llm.build_agent`.

Two rules are load-bearing and both are about keeping the model honest:

* **Omit rather than guess.** A field the speaker did not mention comes back
  null. The clarification loop exists to fill those, and it can only do that if
  silence is distinguishable from an answer.
* **Never apply defaults.** Defaults are applied afterwards, in code. A model
  that invents a plausible default is indistinguishable from one that misheard a
  real value, and dosage fields are where that matters.

A third case sits between the two: a field mentioned too vaguely to fill, such
as a date given only as "last week". The model reports it in a list of its own,
because a field left empty and declared with a default would otherwise be filled
in silently and never asked about.
"""

from __future__ import annotations

import datetime as dt
import logging
from dataclasses import dataclass, replace
from typing import Any

from pydantic import BaseModel
from pydantic_ai import Agent

from s2r.config import Settings
from s2r.llm import build_agent
from s2r.prompts import Prompts
from s2r.schema import (
    UNCLEAR_FIELD,
    FieldDecl,
    RecordTypeDecl,
    extraction_model,
    is_blank,
    lacks_unit,
    resolve_dates,
    unmet_one_of,
    unresolved,
)

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class ExtractionResult:
    record_type: RecordTypeDecl
    values: dict[str, Any]
    """Shared field values, keyed by declared field name."""

    items: list[dict[str, Any]]
    """Repeat-group items, empty when the record type has no repeat group."""

    unclear: tuple[str, ...] = ()
    """Shared fields mentioned without a value the words settle. Their values
    are empty, and they are asked about even where a default exists."""

    def missing_required(self) -> list[str]:
        """Fields the record cannot be written without, in declaration order.

        Four things make a field outstanding: it is required and empty; it is
        a number still waiting for a permitted unit; it is a name that matches
        no entry of its list, or several; or it belongs to a one-of set of
        which nothing has been filled, in which case every member is listed and
        any one of them settles it.

        For a repeat group, a detail field counts as missing if *any* item
        lacks it — a partially filled set of rows is not writable.
        """
        missing: set[str] = set(self.awaiting_unit())
        for decl in self.record_type.fields:
            value = self.values.get(decl.name)
            if (decl.required and is_blank(value)) or unresolved(decl, value):
                missing.add(decl.name)
        for group in unmet_one_of(self.record_type, self.values):
            missing.update(group.fields)

        repeat = self.record_type.repeat
        if repeat is not None:
            for decl in repeat.fields:
                given = [item.get(decl.name) for item in self.items]
                if decl.required and (not given or any(map(is_blank, given))):
                    missing.add(decl.name)
                if any(unresolved(decl, value) for value in given):
                    missing.add(decl.name)
        return [d.name for d in self.record_type.all_fields if d.name in missing]

    def awaiting_unit(self) -> list[str]:
        """Fields given as a number whose unit is missing or not permitted.

        For these the speaker is asked for the unit alone. A repeat field
        qualifies only if no item lacks the number as well; otherwise the whole
        value has to be asked for.
        """
        waiting = [
            decl.name
            for decl in self.record_type.fields
            if lacks_unit(decl, self.values.get(decl.name))
        ]
        repeat = self.record_type.repeat
        if repeat is not None and self.items:
            for decl in repeat.fields:
                given = [item.get(decl.name) for item in self.items]
                if any(lacks_unit(decl, value) for value in given) and not any(
                    is_blank(value) for value in given
                ):
                    waiting.append(decl.name)
        return waiting


class Extractor:
    """Extracts field values for an already-routed record type."""

    def __init__(self, settings: Settings, prompts: Prompts) -> None:
        self.settings = settings
        self.prompts = prompts
        self._agents: dict[str, Agent[None, BaseModel]] = {}

    def _agent_for(self, record_type: RecordTypeDecl) -> Agent[None, BaseModel]:
        cached = self._agents.get(record_type.id)
        if cached is not None:
            return cached

        repeat_rule = ""
        if record_type.repeat is not None:
            separators = (
                ", ".join(f'"{s}"' for s in record_type.repeat.separator_hints)
                or "signalling a new entry"
            )
            repeat_rule = self.prompts.render(
                "extraction_repeat",
                separators=separators,
                repeat_name=record_type.repeat.name,
            )

        agent = build_agent(
            self.settings,
            extraction_model(record_type, self.prompts.schema_hints()),
            self.prompts.render(
                "extraction",
                label=record_type.label,
                record_type_id=record_type.id,
                description=" ".join(record_type.description.split()),
                repeat_rule=repeat_rule,
                unclear_field=UNCLEAR_FIELD,
            ),
        )
        self._agents[record_type.id] = agent
        return agent

    async def extract(
        self,
        utterance: str,
        record_type: RecordTypeDecl,
        *,
        today: dt.date | None = None,
    ) -> ExtractionResult:
        """Extract from `utterance`, counting spoken dates from `today`.

        `today` is the day the utterance was spoken; left unset it is the day
        of the run. A date whose parts name no single day is reported unclear.
        """
        agent = self._agent_for(record_type)
        result = await agent.run(utterance)
        extraction = split_payload(record_type, result.output.model_dump())
        day = today or dt.date.today()
        weekdays = self.prompts.weekday_names()
        vague = resolve_dates(record_type.fields, extraction.values, day, weekdays)
        if record_type.repeat is not None:
            for item in extraction.items:
                vague += resolve_dates(record_type.repeat.fields, item, day, weekdays)
        extraction = replace(
            extraction, unclear=tuple(dict.fromkeys([*extraction.unclear, *vague]))
        )
        dropped = drop_unsaid(record_type, extraction, utterance)
        if dropped:
            log.info("Dropped %s: no words stating them were said", dropped)
        log.info(
            "Extracted %s: %d shared values, %d items, unclear %s",
            record_type.id,
            sum(1 for v in extraction.values.values() if not is_blank(v)),
            len(extraction.items),
            list(extraction.unclear),
        )
        return extraction


def drop_unsaid(
    record_type: RecordTypeDecl, extraction: ExtractionResult, utterance: str
) -> list[str]:
    """Empty every `only_if_said` value that `utterance` does not state.

    Returns the names emptied. Changes `extraction` in place: its value
    dicts are the result's own.
    """
    dropped: list[str] = []
    groups: list[tuple[list[FieldDecl], list[dict[str, Any]]]] = [
        (record_type.fields, [extraction.values])
    ]
    if record_type.repeat is not None:
        groups.append((record_type.repeat.fields, extraction.items))
    for decls, holders in groups:
        for decl in decls:
            if not decl.only_if_said:
                continue
            for holder in holders:
                value = holder.get(decl.name)
                if not is_blank(value) and not decl.stated_in(value, utterance):
                    holder[decl.name] = None
                    dropped.append(decl.name)
    return dropped


def split_payload(
    record_type: RecordTypeDecl, payload: dict[str, Any]
) -> ExtractionResult:
    """The model's answer as shared values, repeat items and unclear fields.

    A field reported as unclear loses any value the model gave it as well. A
    value for a mention the model itself judged too vague is a guess, and a
    guessed date is exactly the error the report exists to prevent.
    """
    values = dict(payload)
    unclear = tuple(dict.fromkeys(values.pop(UNCLEAR_FIELD, None) or []))
    items: list[dict[str, Any]] = []
    if record_type.repeat is not None:
        raw_items = values.pop(record_type.repeat.name, None) or []
        items = [dict(item) for item in raw_items]
    for name in unclear:
        values[name] = None
    return ExtractionResult(
        record_type=record_type, values=values, items=items, unclear=unclear
    )
