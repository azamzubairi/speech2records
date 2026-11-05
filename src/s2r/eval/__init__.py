"""Evaluation harness: gold annotations, value equivalence, metrics.

Separate from the pipeline and subject to the same rule: nothing here may know
a record type id, a field name or a German word. The equivalence *engine*
dispatches on the declared field type; the equivalence *rules* — which unit
words mean the same thing, which spoken phrase maps to which enum value — are
declared in `config/eval.yaml`, exactly as domain knowledge is declared in
`config/schema.yaml`.

That is not tidiness. The portability claim is that a second domain needs no
code change, and a scorer that hard-codes the first domain's vocabulary would
quietly exempt itself from that claim while the thesis asserted it.

The rules file is also a thesis artefact. What counts as a correct answer has to
be stated before results exist and printed in full alongside them, and a
machine-readable file that the scorer actually reads is a better statement of
that than a paragraph describing what it was supposed to do.
"""

from s2r.eval.gold import (
    GoldError,
    GoldFile,
    GoldItem,
    GoldScenario,
    dataset_version,
    load_gold,
    validate_gold,
)

__all__ = [
    "GoldError",
    "GoldFile",
    "GoldItem",
    "GoldScenario",
    "dataset_version",
    "load_gold",
    "validate_gold",
]
