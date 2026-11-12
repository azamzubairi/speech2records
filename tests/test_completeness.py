"""Three things a declaration can say about when a record is complete.

* a quantity may be given in one of several permitted units, and a number
  without one of them is asked about — for the unit alone;
* a record may be complete with any one of a set of fields;
* a field may be a plain yes or no.

Driven without a model, like the rest of the loop, and on a declaration that
is deliberately not the shipped one: these are properties of the format.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from s2r.clarification import questions_for
from s2r.config import Settings
from s2r.extraction import ExtractionResult
from s2r.persistence import Database, encode_value
from s2r.prompts import Prompts, load_prompts
from s2r.render import describe, format_value
from s2r.routing import RoutingResult
from s2r.schema import (
    Domain,
    FieldDecl,
    RecordTypeDecl,
    extraction_model,
    lacks_unit,
    merge_answer,
    record_model,
)
from s2r.state import Session
from s2r.state.session import Draft

COATING: dict[str, Any] = {
    "id": "coating",
    "label": "Coating",
    "description": "A coat applied to a part.",
    "fields": [
        {"name": "part", "label": "Part", "required": True},
        {
            "name": "amount",
            "label": "Amount",
            "type": "quantity",
            "units": ["ml", "g", "L"],
            "required": True,
        },
        {"name": "thickness", "label": "Thickness", "type": "quantity", "unit": "mm"},
        {"name": "weight", "label": "Weight", "type": "quantity", "unit": "g"},
        {"name": "sealed", "label": "Sealed", "type": "boolean"},
    ],
    "require_one_of": [
        {
            "fields": ["thickness", "weight"],
            "label": "Thickness or weight",
            "clarify": "How thick, or how heavy?",
        }
    ],
}

# The same amount inside a repeat group, one row per coat.
LAYERS: dict[str, Any] = {
    "id": "layers",
    "label": "Layers",
    "description": "Several coats applied to one part.",
    "fields": [{"name": "part", "label": "Part", "required": True}],
    "repeat": {
        "name": "coats",
        "label": "Coats",
        "fields": [
            {"name": "paint", "label": "Paint", "required": True},
            {
                "name": "amount",
                "label": "Amount",
                "type": "quantity",
                "units": ["ml", "g", "L"],
                "required": True,
            },
        ],
    },
}


@pytest.fixture(scope="module")
def domain() -> Domain:
    return Domain.model_validate(
        {
            "name": "workshop",
            "version": "1",
            "language": "en",
            "record_types": [COATING, LAYERS],
        }
    )


@pytest.fixture(scope="module")
def coating(domain: Domain) -> RecordTypeDecl:
    return domain.record_type("coating")


@pytest.fixture(scope="module")
def prompts(domain: Domain) -> Prompts:
    return load_prompts(Settings(), domain)


class StubRouter:
    def __init__(self, record_type: RecordTypeDecl) -> None:
        self.record_type = record_type

    async def route(self, utterance: str) -> RoutingResult:
        return RoutingResult(self.record_type, 1.0, "stub", "routed")


class StubExtractor:
    def __init__(self, values: dict[str, Any], items: list[dict[str, Any]]) -> None:
        self.values, self.items = values, items

    async def extract(
        self,
        utterance: str,
        record_type: RecordTypeDecl,
        *,
        today: dt.date | None = None,
    ) -> ExtractionResult:
        return ExtractionResult(record_type, dict(self.values), list(self.items))


class StubClarifier:
    """Answers in turn, and records what it was asked for."""

    def __init__(self, *answers: dict[str, Any]) -> None:
        self.answers = list(answers)
        self.asked: list[tuple[list[str], list[str]]] = []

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
        self.asked.append((list(missing), list(awaiting_unit)))
        answer = self.answers.pop(0) if self.answers else {}
        return {k: v for k, v in answer.items() if k in missing}


def _session(
    domain: Domain,
    prompts: Prompts,
    record_type_id: str,
    values: dict[str, Any],
    *answers: dict[str, Any],
    items: list[dict[str, Any]] | None = None,
    database: Database | None = None,
) -> tuple[Session, StubClarifier]:
    record_type = domain.record_type(record_type_id)
    clarifier = StubClarifier(*answers)
    session = Session(
        Settings(),
        domain,
        prompts,
        database=database,
        router=StubRouter(record_type),  # type: ignore[arg-type]
        extractor=StubExtractor(values, items or []),  # type: ignore[arg-type]
        clarifier=clarifier,  # type: ignore[arg-type]
    )
    return session, clarifier


COMPLETE = {"part": "Door", "amount": "5 ml", "thickness": "2 mm"}


# --- declaring it --------------------------------------------------------


@pytest.mark.parametrize(
    "field",
    [
        {"name": "x", "label": "X", "type": "string", "units": ["kg"]},
        {"name": "x", "label": "X", "type": "quantity", "units": []},
        {"name": "x", "label": "X", "type": "quantity", "units": ["kg", "KG"]},
        {"name": "x", "label": "X", "type": "quantity", "units": ["kg"], "unit": "g"},
    ],
)
def test_an_inconsistent_unit_list_is_rejected(field: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        FieldDecl.model_validate(field)


@pytest.mark.parametrize(
    ("one_of", "reason"),
    [
        ([{"fields": ["thickness"], "label": "x"}], "at least two"),
        ([{"fields": ["thickness", "nowhere"], "label": "x"}], "not one of its"),
        ([{"fields": ["part", "weight"], "label": "x"}], "always satisfied"),
        (
            [
                {"fields": ["thickness", "weight"], "label": "x"},
                {"fields": ["weight", "sealed"], "label": "y"},
            ],
            "two one-of sets",
        ),
    ],
)
def test_an_inconsistent_one_of_set_is_rejected(
    one_of: list[dict[str, Any]], reason: str
) -> None:
    with pytest.raises(ValidationError, match=reason):
        RecordTypeDecl.model_validate({**COATING, "require_one_of": one_of})


def test_fields_that_can_leave_a_record_incomplete(coating: RecordTypeDecl) -> None:
    assert coating.required_field_names() == ["part", "amount"]
    assert coating.completing_field_names() == [
        "part",
        "amount",
        "thickness",
        "weight",
    ]


# --- permitted units -----------------------------------------------------


@pytest.mark.parametrize(
    ("value", "lacking"),
    [
        ("5 ml", False),
        ("5 ML", False),  # matched without regard to case
        ({"value": "5", "unit": "g"}, False),
        ("5", True),  # a number with no unit
        ("5 buckets", True),  # a unit, but not a permitted one
        (None, False),  # absent is not "lacking a unit"
        ("", False),
    ],
)
def test_a_number_without_a_permitted_unit_lacks_its_unit(
    coating: RecordTypeDecl, value: Any, lacking: bool
) -> None:
    assert lacks_unit(coating.field("amount"), value) is lacking


def test_a_declared_unit_is_what_a_bare_number_is_in() -> None:
    decl = FieldDecl(name="x", label="X", type="quantity", units=["kg", "g"], unit="kg")
    assert lacks_unit(decl, "5") is False
    assert encode_value(decl, "5") == {"x": "5", "x_unit": "kg"}


def test_extraction_reports_the_unit_as_said(coating: RecordTypeDecl) -> None:
    """The extraction model stays open on purpose. Refusing "buckets" there
    would push the model to return the nearest permitted unit instead."""
    extracted = extraction_model(coating).model_validate({"amount": "5 buckets"})
    assert extracted.model_dump()["amount"] == {"value": "5", "unit": "buckets"}


@pytest.mark.parametrize("amount", ["5", "5 buckets"])
def test_the_record_model_refuses_what_extraction_let_through(
    coating: RecordTypeDecl, amount: str
) -> None:
    with pytest.raises(ValidationError, match="is not one of ml, g, L"):
        record_model(coating).model_validate({"part": "Door", "amount": amount})
    record_model(coating).model_validate({"part": "Door", "amount": "5 ML"})


def test_the_unit_is_stored_in_the_declared_spelling(
    coating: RecordTypeDecl,
) -> None:
    assert encode_value(coating.field("amount"), "5 ML") == {
        "amount": "5",
        "amount_unit": "ml",
    }


def test_the_unit_alone_is_asked_for(coating: RecordTypeDecl) -> None:
    draft = Draft(coating, {"part": "Door", "amount": "5", "weight": "3 g"})
    assert draft.missing_required() == ["amount"]
    assert draft.awaiting_unit() == ["amount"]

    (question,) = questions_for(coating, ["amount"], ["amount"])
    assert question.text == "Amount? (ml | g | L)"


@pytest.mark.parametrize(
    ("current", "answer", "merged"),
    [
        ("5", "ml", {"value": "5", "unit": "ml"}),
        ("5", "ML", {"value": "5", "unit": "ml"}),
        ("5 buckets", "g", {"value": "5", "unit": "g"}),
        # The speaker repeats or corrects the whole amount: it replaces.
        ("5", {"value": "7", "unit": "g"}, {"value": "7", "unit": "g"}),
        # A unit with no number waiting for it answers nothing.
        (None, "ml", None),
        ("5 ml", "g", "5 ml"),
    ],
)
def test_an_answer_is_merged_with_what_is_already_known(
    coating: RecordTypeDecl, current: Any, answer: Any, merged: Any
) -> None:
    assert merge_answer(coating.field("amount"), current, answer) == merged


@pytest.mark.anyio
async def test_a_unit_only_answer_completes_the_amount(
    domain: Domain, prompts: Prompts, tmp_path: Path
) -> None:
    database = Database(tmp_path / "records.db", domain)
    session, clarifier = _session(
        domain,
        prompts,
        "coating",
        {**COMPLETE, "amount": "5"},
        {"amount": "ml"},
        database=database,
    )
    turn = await session.submit("Door, five, two millimetres.")
    assert turn.kind == "question"
    assert [q.text for q in turn.questions] == ["Amount? (ml | g | L)"]

    turn = await session.submit("Millilitres.")
    assert clarifier.asked == [(["amount"], ["amount"])]
    assert turn.kind == "confirm"
    assert turn.values["amount"] == {"value": "5", "unit": "ml"}

    session.confirm()
    (row,) = database.fetch_all(domain.record_type("coating"))
    assert (row["amount"], row["amount_unit"]) == ("5", "ml")


@pytest.mark.anyio
async def test_an_unlisted_unit_is_asked_about_again(
    domain: Domain, prompts: Prompts
) -> None:
    session, _ = _session(
        domain, prompts, "coating", {**COMPLETE, "amount": "5 buckets"}, {}
    )
    turn = await session.submit("Door, five buckets, two millimetres.")
    assert turn.kind == "question"
    assert turn.values["amount"] == "5 buckets"  # shown as said, not altered

    turn = await session.submit("Buckets.")  # nothing usable in the answer
    assert turn.kind == "question"
    assert [q.text for q in turn.questions] == ["Amount? (ml | g | L)"]


@pytest.mark.anyio
async def test_a_whole_answer_never_overwrites_a_number_in_another_row(
    domain: Domain, prompts: Prompts
) -> None:
    """Two coats: one has a number without a unit, the other has no amount.

    The whole amount that is asked for belongs to the empty row. The row with
    a number keeps it and is asked for its unit afterwards.
    """
    session, clarifier = _session(
        domain,
        prompts,
        "layers",
        {"part": "Door"},
        {"amount": {"value": "7", "unit": "g"}},
        {"amount": "ml"},
        items=[{"paint": "Primer", "amount": "5"}, {"paint": "Varnish"}],
    )
    turn = await session.submit("Door, primer five, then varnish.")
    assert turn.kind == "question"
    assert clarifier.asked == []

    turn = await session.submit("Seven grams.")
    assert clarifier.asked[-1] == (["amount"], [])  # the whole value was wanted
    assert turn.items[0]["amount"] == "5"
    assert turn.items[1]["amount"] == {"value": "7", "unit": "g"}
    assert [q.text for q in turn.questions] == ["Amount? (ml | g | L)"]

    turn = await session.submit("Millilitres.")
    assert clarifier.asked[-1] == (["amount"], ["amount"])
    assert turn.kind == "confirm"
    assert turn.items[0]["amount"] == {"value": "5", "unit": "ml"}
    assert turn.items[1]["amount"] == {"value": "7", "unit": "g"}


# --- one of several fields -----------------------------------------------


def test_every_field_of_an_unfilled_set_is_outstanding(
    coating: RecordTypeDecl,
) -> None:
    draft = Draft(coating, {"part": "Door", "amount": "5 ml"})
    assert draft.missing_required() == ["thickness", "weight"]
    assert draft.awaiting_unit() == []


@pytest.mark.parametrize("filled", [{"thickness": "2 mm"}, {"weight": "3 g"}])
def test_any_one_field_settles_the_set(
    coating: RecordTypeDecl, filled: dict[str, Any]
) -> None:
    draft = Draft(coating, {"part": "Door", "amount": "5 ml", **filled})
    assert draft.missing_required() == []
    assert draft.validate() == []


def test_the_set_is_asked_about_once(coating: RecordTypeDecl) -> None:
    (question,) = questions_for(coating, ["thickness", "weight"])
    assert question.text == "How thick, or how heavy?"
    assert question.any_of == ["thickness", "weight"]


@pytest.mark.anyio
async def test_one_answer_to_the_set_completes_the_record(
    domain: Domain, prompts: Prompts
) -> None:
    session, clarifier = _session(
        domain,
        prompts,
        "coating",
        {"part": "Door", "amount": "5 ml"},
        {"weight": "3 g"},
    )
    turn = await session.submit("Door, five millilitres.")
    assert turn.kind == "question"
    assert len(turn.questions) == 1
    # Both fields are primed for and listened for, though one question is asked.
    assert turn.pending_fields == ["thickness", "weight"]

    turn = await session.submit("Three grams.")
    assert clarifier.asked == [(["thickness", "weight"], [])]
    assert turn.kind == "confirm"


def test_an_unfilled_set_cannot_be_written(coating: RecordTypeDecl) -> None:
    """The write boundary holds even if the loop were bypassed."""
    draft = Draft(coating, {"part": "Door", "amount": "5 ml"})
    assert draft.validate() == ["thickness: one of thickness, weight is required"]


# --- yes or no -----------------------------------------------------------


@pytest.mark.parametrize("answer", [True, False])
def test_a_yes_or_no_value_is_stored_as_one(
    domain: Domain, coating: RecordTypeDecl, tmp_path: Path, answer: bool
) -> None:
    draft = Draft(coating, {**COMPLETE, "sealed": answer})
    assert draft.validate() == []

    database = Database(tmp_path / "records.db", domain)
    database.insert_rows(coating, draft.rows())
    (row,) = database.fetch_all(coating)
    assert row["sealed"] == int(answer)


def test_no_is_an_answer_and_absence_is_not(coating: RecordTypeDecl) -> None:
    model = extraction_model(coating)
    assert model.model_validate({"sealed": False}).model_dump()["sealed"] is False
    assert model.model_validate({}).model_dump()["sealed"] is None
    with pytest.raises(ValidationError):
        record_model(coating).model_validate({**COMPLETE, "sealed": "perhaps"})


def test_a_yes_or_no_value_is_shown_in_the_speakers_words(
    coating: RecordTypeDecl, prompts: Prompts
) -> None:
    assert format_value(True, ("ja", "nein")) == "ja"
    assert format_value(False, ("ja", "nein")) == "nein"

    words = (prompts.message("value.affirmed"), prompts.message("value.denied"))
    shown = dict(
        describe(
            {"sealed": False},
            [],
            item_label=str,
            record_type=coating,
            yes_no=words,
        )
    )
    assert shown == {"Sealed": "no"}  # shown, not dropped as empty
