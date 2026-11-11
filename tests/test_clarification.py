"""The fill-in step of a clarification turn, without a model.

The step must hand the model the question together with the answer. Given only
the answer, the model often does not read a bare place name ("Haus zwei") as an
answer to "Welcher Gießwagen?" and returns nothing.
"""

from __future__ import annotations

from typing import Any

import pytest

from s2r.clarification import Clarifier, filler
from s2r.config import load_settings
from s2r.prompts import load_prompts
from s2r.schema import load_domain


class _Output:
    def model_dump(self) -> dict[str, Any]:
        return {"giesswagen": "Haus zwei"}


class _Result:
    output = _Output()


class _Agent:
    def __init__(self, seen: list[str]) -> None:
        self.seen = seen

    async def run(self, message: str) -> _Result:
        self.seen.append(message)
        return _Result()


@pytest.mark.anyio
async def test_the_answer_is_given_with_its_question(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = load_settings()
    domain = load_domain(settings.paths.schema_file)
    prompts = load_prompts(settings, domain)
    seen: list[str] = []
    monkeypatch.setattr(filler, "build_agent", lambda *args: _Agent(seen))

    record_type = domain.record_type("bonitur")
    answered = await Clarifier(settings, prompts).fill(
        "Haus zwei.", record_type, ["giesswagen"]
    )

    assert answered == {"giesswagen": "Haus zwei"}
    assert len(seen) == 1
    question = record_type.field("giesswagen").question
    assert question in seen[0]
    assert "Haus zwei." in seen[0]
    assert seen[0].index(question) < seen[0].index("Haus zwei.")
