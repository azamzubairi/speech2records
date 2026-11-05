"""The turn protocol — the boundary between the pipeline and any interface.

Nothing in this package performs I/O. The clarification loop *emits questions as
data* and *consumes answers as data*; a Gradio app, a CLI and the test harness
are all drivers of the same protocol.

This is the same discipline the core applies to domain knowledge, on a second
axis. Two reasons it is worth the indirection:

* The people who set the system up and the people who speak into it are not the
  same people. A future interface must not mean rewriting the stage where the
  conversation actually happens.
* Evaluating the clarification loop — turns to completion, questions asked for
  things already said — means driving it programmatically. If it read stdin,
  every test would be mocking stdin.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from s2r.schema import Domain, OneOfDecl, RecordTypeDecl

TurnKind = Literal["choose", "question", "confirm", "complete", "failed"]


@dataclass(frozen=True)
class Choice:
    """One record type offered when the routing stage could not decide.

    Carried as data for the same reason questions are: the web interface
    renders these as a list, the CLI prints them, the test harness picks one by
    id.
    """

    record_type_id: str
    label: str
    suggested: bool = False
    """True for the type the router leaned towards but was not confident about."""


@dataclass(frozen=True)
class Question:
    """One thing to ask about, rendered by whatever is driving the loop."""

    field_name: str
    text: str

    any_of: list[str] = field(default_factory=list)
    """When one question stands for a one-of set: every field that would
    answer it. `field_name` is then the first of them."""


@dataclass(frozen=True)
class Turn:
    """What the pipeline wants from the speaker next.

    `kind`:
      * `choose`   — the record type is not settled; `options` says what is on
        offer. The utterance is held by the session, not thrown away.
      * `question` — values are missing; `questions` says which.
      * `confirm`  — everything is present; show it and wait for approval.
      * `complete` — written.
      * `failed`   — could not proceed; `message` says why, `errors` say where.
    """

    kind: TurnKind
    record_type: RecordTypeDecl | None = None
    questions: list[Question] = field(default_factory=list)
    options: list[Choice] = field(default_factory=list)
    """Record types to choose between when `kind` is `choose`."""

    values: dict[str, Any] = field(default_factory=dict)
    items: list[dict[str, Any]] = field(default_factory=list)
    message: str = ""
    errors: list[str] = field(default_factory=list)
    """Field-level validation errors, ``name: problem``, when `kind` is
    `failed` because a draft did not satisfy the record model."""

    @property
    def pending_fields(self) -> list[str]:
        """Field names being asked for — the ASR prior for the next recording."""
        return [name for q in self.questions for name in (q.any_of or [q.field_name])]

    def prompt_text(self) -> str:
        """All outstanding questions as one block, for a driver that asks at once.

        Batched deliberately: five sequential questions is a system people stop
        using, and a speaker answering freely will often supply several at once.
        """
        return "\n".join(f"- {q.text}" for q in self.questions)


def choices_for(
    domain: Domain, *, suggested: RecordTypeDecl | None = None
) -> list[Choice]:
    """Offer every declared record type, the router's best guess first.

    Everything on offer comes from the declaration, so a new domain needs no
    code change to become answerable.
    """
    options = [
        Choice(
            record_type_id=rt.id,
            label=rt.label,
            suggested=suggested is not None and rt.id == suggested.id,
        )
        for rt in domain.record_types
    ]
    options.sort(key=lambda c: not c.suggested)
    return options


def questions_for(
    record_type: RecordTypeDecl,
    missing: list[str],
    awaiting_unit: Sequence[str] = (),
    notes: Mapping[str, str] | None = None,
) -> list[Question]:
    """Build questions for missing fields, in declaration order.

    A field in `awaiting_unit` already has its number and is asked for the unit
    alone. The fields of an unfilled one-of set share a single question. A
    field in `notes` has its note appended to the question: what a name may be,
    when only the entries of a list will do.
    """
    notes = notes or {}
    order = {decl.name: index for index, decl in enumerate(record_type.all_fields)}
    ordered = sorted(set(missing), key=lambda name: order.get(name, 1_000))
    group_of = {
        name: group for group in record_type.require_one_of for name in group.fields
    }

    questions: list[Question] = []
    asked: list[OneOfDecl] = []
    for name in ordered:
        decl = record_type.field(name)
        group = group_of.get(name)
        if name in awaiting_unit:
            questions.append(Question(name, decl.unit_question))
        elif group is None:
            text = f"{decl.question} {notes[name]}" if name in notes else decl.question
            questions.append(Question(name, text))
        elif group not in asked:
            asked.append(group)
            questions.append(
                Question(group.fields[0], group.question, any_of=list(group.fields))
            )
    return questions
