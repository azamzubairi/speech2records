"""The declared evaluation rules, loaded and checked.

Everything language- or domain-specific about scoring lives in
`config/eval.yaml` and arrives here as data. The engine in `equivalence` reads
these and dispatches on the declared field type; it contains no German and no
field names, which is the same discipline the pipeline core follows and for the
same reason — a second domain must need no code change.

`extra="forbid"` throughout: a misspelt key in the rules file would otherwise
be ignored, and the run would score under a rule the author believed was in
force. That is the one failure mode that produces plausible wrong numbers.
"""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError


class RulesError(Exception):
    """The rules file cannot be used, with the reason and the file named."""


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid")


class StringRules(_Section):
    casefold: bool = True
    collapse_whitespace: bool = True
    strip_punctuation: str = ".,;:!?"
    fold_diacritics: bool = False


class QuantityRules(_Section):
    missing_unit: str = "assume_declared"
    numeric_tolerance: Decimal = Decimal("0")


class Conversion(_Section):
    to: str
    factor: Decimal


class DateRules(_Section):
    relative: dict[str, int] = Field(default_factory=dict)


class ListRules(_Section):
    ordered: bool = False
    ignore_duplicates: bool = True


class WeightedTerms(_Section):
    source: str = "schema"
    weight: float = 5.0
    default_weight: float = 1.0


class TranscriptRules(_Section):
    casefold: bool = True
    strip_punctuation: bool = True
    numbers: str = "words"
    symbols: dict[str, str] = Field(default_factory=dict)
    """Written symbols and their spoken words, e.g. "%" read as the word for
    per cent, applied to both sides before numbers are written out."""
    fillers: list[str] = Field(default_factory=list)
    weighted_terms: WeightedTerms = Field(default_factory=WeightedTerms)


class ReportGroup(_Section):
    label: str
    fields: list[str]


class Rules(_Section):
    """Everything `config/eval.yaml` declares."""

    version: str
    string: StringRules = Field(default_factory=StringRules)
    quantity: QuantityRules = Field(default_factory=QuantityRules)
    units: dict[str, list[str]] = Field(default_factory=dict)
    unit_conversions: dict[str, Conversion] = Field(default_factory=dict)
    date: DateRules = Field(default_factory=DateRules)
    string_list: ListRules = Field(default_factory=ListRules)
    enum_lexicon: dict[str, dict[str, list[str]]] = Field(default_factory=dict)
    exact_only: list[str] = Field(default_factory=list)
    transcript: TranscriptRules = Field(default_factory=TranscriptRules)
    report_groups: dict[str, ReportGroup] = Field(default_factory=dict)

    def canonical_unit(self, spoken: str) -> str | None:
        """The canonical symbol for a spoken or written unit, if declared."""
        wanted = spoken.strip().casefold()
        for canonical, forms in self.units.items():
            if wanted == canonical.casefold():
                return canonical
            if any(wanted == form.casefold() for form in forms):
                return canonical
        return None

    def canonical_enum(self, field_name: str, spoken: str) -> str | None:
        """The declared enum value a spoken phrase means, if any."""
        lexicon = self.enum_lexicon.get(field_name)
        if lexicon is None:
            return None
        wanted = spoken.strip().casefold()
        for value, forms in lexicon.items():
            if wanted == value.casefold():
                return value
            if any(wanted == form.casefold() for form in forms):
                return value
        return None

    def is_exact_only(self, record_type_id: str, field_name: str) -> bool:
        """Whether this field is compared with no normalisation at all."""
        return (
            f"{record_type_id}.{field_name}" in self.exact_only
            or f"*.{field_name}" in self.exact_only
        )


def load_rules(path: Path) -> Rules:
    """Read and validate the rules file."""
    path = Path(path)
    if not path.is_file():
        raise RulesError(f"{path}: evaluation rules file not found")
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise RulesError(f"{path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise RulesError(f"{path}: expected a mapping at the top level")
    try:
        return Rules.model_validate(raw)
    except ValidationError as exc:
        raise RulesError(f"{path}: {exc}") from exc
