"""Extract answers to outstanding questions from a short follow-up utterance.

A separate stage from initial extraction, because the input is different in kind:
a fill-in answer is brief, often a bare noun phrase ("Düse", "null Komma eins
Prozent"), and carries no evidence about anything except what was asked. Running
the full extraction schema over it invites the model to re-report — or quietly
revise — values it already has.

So the model sees only the outstanding fields, and anything it does not find is
omitted rather than nulled: a null here would overwrite a good value with
nothing.
"""

from __future__ import annotations

import datetime as dt
import logging
from collections.abc import Mapping, Sequence
from typing import Any

from s2r.config import Settings
from s2r.llm import build_agent
from s2r.prompts import Prompts
from s2r.schema import RecordTypeDecl, is_blank, resolve_dates
from s2r.schema.build import subset_extraction_model

log = logging.getLogger(__name__)


class Clarifier:
    """Fills outstanding fields from a follow-up utterance."""

    def __init__(self, settings: Settings, prompts: Prompts) -> None:
        self.settings = settings
        self.prompts = prompts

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
        """Return only the fields actually answered. Never returns nulls.

        A field in `awaiting_unit` already has its number. The model is asked
        for its unit and may answer with the unit alone. A date in the answer
        is counted from `today`, the day it was spoken. A field in `notes` was
        asked about with its note, so the model sees the note as well.
        """
        if not utterance.strip() or not missing:
            return {}

        notes = notes or {}
        questions = {
            name: record_type.field(name).unit_question
            if name in awaiting_unit
            else " ".join(
                filter(None, [record_type.field(name).question, notes.get(name)])
            )
            for name in missing
        }
        described = "\n".join(f"- {name}: {q}" for name, q in questions.items())
        agent = build_agent(
            self.settings,
            subset_extraction_model(
                record_type, missing, self.prompts.schema_hints(), awaiting_unit
            ),
            self.prompts.render("clarification", fields=described),
        )

        # The answer goes in with the question it answers. Alone, a bare
        # answer such as a place name is often not read as answering a question
        # about the thing at that place, and the model returns nothing.
        result = await agent.run(
            self.prompts.render(
                "clarification_answer",
                questions=" ".join(questions.values()),
                answer=utterance.strip(),
            )
        )
        given = {
            name: value
            for name, value in result.output.model_dump().items()
            if name in missing
        }
        # A date answer that still names no single day is not an answer.
        resolve_dates(
            [record_type.field(name) for name in given],
            given,
            today or dt.date.today(),
            self.prompts.weekday_names(),
        )
        answered = {name: value for name, value in given.items() if not is_blank(value)}
        log.info(
            "Clarification %r answered %s of %s",
            utterance,
            sorted(answered),
            missing,
        )
        return answered
