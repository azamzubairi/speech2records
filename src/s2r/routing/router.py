"""The Context Agent: which kind of record is this?

Routing targets are the domain's record types, and the prompt is assembled from
their `description` and `routing_examples`. Nothing here knows what a
Bewässerung is.

The stage returns a confidence and an `abstain` option rather than always
committing. A wrong route sends extraction after the wrong schema and produces a
confidently-populated wrong row, which is worse than admitting uncertainty and
asking. For the statutory record types especially, "I am not sure" is a correct
answer.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, Field

from s2r.config import Settings
from s2r.llm import build_agent
from s2r.prompts import Prompts
from s2r.schema import Domain, RecordTypeDecl

log = logging.getLogger(__name__)


class RouteDecision(BaseModel):
    """What the Context Agent returns."""

    record_type: str = Field(
        description="The id of the matching record type, or the abstain token."
    )
    confidence: float = Field(
        ge=0.0, le=1.0, description="Probability that record_type is correct."
    )
    reason: str = Field(
        default="", description="One short sentence justifying the choice."
    )


@dataclass(frozen=True)
class RoutingResult:
    """A decision, resolved against the domain."""

    record_type: RecordTypeDecl | None
    confidence: float
    reason: str
    status: Literal["routed", "abstained", "low_confidence"]


def build_catalogue(domain: Domain) -> str:
    """Render the routing targets, derived wholly from declarations."""
    blocks: list[str] = []
    for record_type in domain.record_types:
        lines = [
            f"- id: {record_type.id}",
            f"  label: {record_type.label}",
            f"  description: {' '.join(record_type.description.split())}",
        ]
        if record_type.routing_examples:
            lines.append("  examples:")
            lines.extend(f"    - {ex}" for ex in record_type.routing_examples)
        blocks.append("\n".join(lines))
    return "\n".join(blocks)


class Router:
    """Routes an utterance to a record type."""

    def __init__(self, settings: Settings, domain: Domain, prompts: Prompts) -> None:
        self.settings = settings
        self.domain = domain
        self.min_confidence = settings.routing.min_confidence
        self.abstain = settings.routing.abstain_token
        self._agent = build_agent(
            settings,
            RouteDecision,
            prompts.render(
                "routing", catalogue=build_catalogue(domain), abstain=self.abstain
            ),
        )

    async def route(self, utterance: str) -> RoutingResult:
        if not utterance.strip():
            return RoutingResult(None, 0.0, "empty utterance", "abstained")

        result = await self._agent.run(utterance)
        decision = result.output
        log.info(
            "Routed %r -> %s (confidence=%.2f) %s",
            utterance,
            decision.record_type,
            decision.confidence,
            decision.reason,
        )

        if decision.record_type == self.abstain:
            return RoutingResult(
                None, decision.confidence, decision.reason, "abstained"
            )

        try:
            record_type = self.domain.record_type(decision.record_type)
        except KeyError:
            # The model returned an id that is not in the domain. Treated as an
            # abstention rather than an error: it is a routing failure, and the
            # caller's recovery for both is the same.
            log.warning(
                "Router returned unknown record type %r; treating as abstention",
                decision.record_type,
            )
            return RoutingResult(
                None, decision.confidence, decision.reason, "abstained"
            )

        if decision.confidence < self.min_confidence:
            return RoutingResult(
                record_type, decision.confidence, decision.reason, "low_confidence"
            )
        return RoutingResult(
            record_type, decision.confidence, decision.reason, "routed"
        )
