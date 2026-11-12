"""The domain declaration format and its loader.

A domain is data — one YAML file. It declares *what* is documented; the core
derives routing
targets, extraction schemas, validation rules, clarification questions and ASR
vocabulary from those declarations. There is deliberately no way to express
behaviour here -- no control flow, no callables. If a domain needs something
this format cannot say, extend the format rather than adding an escape hatch
into code, because such a hatch is exactly the leak this separation prevents.

The declarations are themselves Pydantic models, so a malformed domain fails at
load time with a located error rather than halfway through a session.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from decimal import Decimal
from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, model_validator

FieldType = Literal[
    "string",
    "integer",
    "decimal",
    "date",
    "quantity",
    "enum",
    "string_list",
    "boolean",
    "reference",
]

_SNAKE_CASE = re.compile(r"^[a-z][a-z0-9_]*$")

Identifier = Annotated[str, Field(pattern=_SNAKE_CASE.pattern)]

UNCLEAR_FIELD = "unclear_fields"
"""Reserved: the extraction output's list of fields that were mentioned but
whose words do not settle a value. No declared field may use the name."""


class DomainError(Exception):
    """Raised when a domain is missing, malformed, or internally inconsistent."""


class FieldDecl(BaseModel):
    """One column of one record type."""

    model_config = ConfigDict(extra="forbid")

    name: Identifier
    label: str
    type: FieldType = "string"
    required: bool = False

    unit: str | None = None
    """Expected unit for `quantity` fields, e.g. `l/ha`. Used in prompts and
    surfaced in clarification questions, so the speaker is asked in the unit the
    record expects."""

    units: list[str] | None = None
    """Permitted units for `quantity` fields, when more than one is in use. A
    value whose unit is missing or not among them is incomplete, and the
    speaker is asked for the unit alone. If `unit` is also given it is the one
    a bare number is taken to be in."""

    enum_values: list[str] | None = None

    references: Identifier | None = None
    """`reference` only: the master-data table whose entries this field names.
    The model reports the words that were spoken; they count as an answer only
    once they match exactly one entry."""

    description: str | None = None
    """Extraction guidance for this field, in the domain's language. Becomes
    part of the prompt; this is where per-field disambiguation lives."""

    clarify: str | None = None
    """The question to ask when the field is missing. Falls back to a generated
    one built from `label`."""

    default: str | None = None
    """`today` or a literal. Applied by code after extraction, never by the
    model -- a model that invents defaults cannot be distinguished from one that
    heard them."""

    vocab_hints: list[str] = Field(default_factory=list)
    """Phrases to bias the ASR toward while this field is being asked for. A
    clarification turn is a strong prior on what is about to be said, and this
    is what lets the transcription stage exploit it."""

    provisional: bool = False
    """Marks a declaration not yet confirmed with the domain source. Surfaced by
    validation so placeholder values cannot quietly become permanent."""

    only_if_said: bool = False
    """Keep an extracted value only if words stating it were said: for an
    `enum`, the chosen value itself; for a `boolean`, one of `vocab_hints`.
    A model asked not to guess still fills such fields from what is likely
    (a category from the finding, "no" for an unmentioned yes/no); this
    makes "not said, not recorded" a rule the code enforces."""

    def stated_in(self, value: Any, utterance: str) -> bool:
        """Whether `utterance` holds words that state `value` for this field."""
        text = utterance.casefold()
        if self.type == "enum":
            return str(value).casefold() in text
        return any(hint.casefold() in text for hint in self.vocab_hints)

    plausible: dict[str, tuple[Decimal, Decimal]] = Field(default_factory=dict)
    """Per unit, the lowest and highest value this field takes when said in
    that unit: `{"%": [0, 10]}`. For a `quantity`, the unit is one it permits;
    for an `integer` or `decimal`, it is the unit the number may be said in.
    Where two fields of a record type take the same unit, the size of a value
    decides which one it is; a value that fits both, with nothing said to tell
    them apart, is asked about."""

    def plausible_range(self, unit: str | None) -> tuple[Decimal, Decimal] | None:
        """The declared range for values said in `unit`, if there is one."""
        if unit is None:
            return None
        wanted = unit.casefold()
        return next(
            (span for key, span in self.plausible.items() if key.casefold() == wanted),
            None,
        )

    def takes(self, value: Decimal, unit: str | None) -> bool:
        """Whether `value`, said in `unit`, lies in this field's range for it."""
        span = self.plausible_range(unit)
        if span is None:
            return False
        if self.type == "integer" and value != value.to_integral_value():
            return False
        return span[0] <= value <= span[1]

    _unit_spellings: dict[str, str] = PrivateAttr(default_factory=dict)
    """Casefolded spelling -> the unit's stored spelling. Set by the domain from
    its `unit_spellings`, so every field shares one set."""

    def canonical_unit(self, unit: str | None) -> str | None:
        """`unit` in its stored spelling when the domain declares it as another
        spelling of a unit, otherwise as given. However a unit was said or
        written, a known one is recorded in one form."""
        if unit is None:
            return None
        text = unit.strip()
        if not text:
            return None
        return self._unit_spellings.get(text.casefold(), text)

    @model_validator(mode="after")
    def _check_consistency(self) -> FieldDecl:
        if self.type == "enum" and not self.enum_values:
            raise ValueError(f"field {self.name!r}: type 'enum' requires enum_values")
        if self.type != "enum" and self.enum_values:
            raise ValueError(
                f"field {self.name!r}: enum_values is only meaningful for type 'enum'"
            )
        if self.unit and self.type != "quantity":
            raise ValueError(
                f"field {self.name!r}: unit is only meaningful for type 'quantity'"
            )
        if self.type == "reference" and not self.references:
            raise ValueError(
                f"field {self.name!r}: type 'reference' requires `references`"
            )
        if self.type != "reference" and self.references:
            raise ValueError(
                f"field {self.name!r}: `references` is only meaningful for type "
                "'reference'"
            )
        if self.only_if_said:
            if self.type not in ("enum", "boolean"):
                raise ValueError(
                    f"field {self.name!r}: only_if_said is for enum and boolean fields"
                )
            if self.type == "boolean" and not self.vocab_hints:
                raise ValueError(
                    f"field {self.name!r}: only_if_said on a boolean needs "
                    "vocab_hints, the words that state it"
                )
        self._check_plausible()
        if self.units is not None:
            if self.type != "quantity":
                raise ValueError(
                    f"field {self.name!r}: units is only meaningful for type 'quantity'"
                )
            folded = [unit.casefold() for unit in self.units]
            if not folded or len(set(folded)) != len(folded):
                raise ValueError(f"field {self.name!r}: units must list distinct units")
            if self.unit and self.unit.casefold() not in folded:
                raise ValueError(
                    f"field {self.name!r}: unit {self.unit!r} is not one of its units"
                )
        return self

    def _check_plausible(self) -> None:
        if not self.plausible:
            return
        if self.type not in ("quantity", "integer", "decimal"):
            raise ValueError(
                f"field {self.name!r}: plausible is for quantity, integer and "
                "decimal fields"
            )
        permitted = [u.casefold() for u in [*(self.units or []), self.unit or ""] if u]
        for unit, (low, high) in self.plausible.items():
            if self.type == "quantity" and unit.casefold() not in permitted:
                raise ValueError(
                    f"field {self.name!r}: plausible names {unit!r}, which is not "
                    "one of its units"
                )
            if low > high:
                raise ValueError(
                    f"field {self.name!r}: plausible range for {unit!r} runs from "
                    f"{low} down to {high}"
                )

    @property
    def question(self) -> str:
        """The question to ask when this field is missing."""
        if self.clarify:
            return self.clarify
        if self.unit:
            return f"{self.label}? (in {self.unit})"
        if self.units:
            return self.unit_question
        return f"{self.label}?"

    @property
    def unit_question(self) -> str:
        """The question to ask when the number was given and only the unit is
        wanted. Built from the label and the permitted units, so it needs no
        words of its own."""
        return f"{self.label}? ({' | '.join(self.units or [])})"


class RepeatDecl(BaseModel):
    """A repeating detail group within a record type.

    This exists because one utterance can legitimately produce several rows that
    share a header. The proof case is a power-line inspection log where
    "nächster Eintrag" starts a new fault under the same pylon and conductor.
    Modelling that as a flat list would duplicate the header on every row and
    rely on the model repeating it consistently, which is precisely where
    inconsistencies get introduced.
    """

    model_config = ConfigDict(extra="forbid")

    name: Identifier
    label: str
    fields: list[FieldDecl]

    separator_hints: list[str] = Field(default_factory=list)
    """Spoken phrases that signal the start of a new item, e.g.
    "nächster Eintrag". Used as extraction guidance and as ASR vocabulary."""

    @model_validator(mode="after")
    def _check_fields(self) -> RepeatDecl:
        if not self.fields:
            raise ValueError(f"repeat group {self.name!r} declares no fields")
        _reject_duplicates(self.fields, f"repeat group {self.name!r}")
        return self


class OneOfDecl(BaseModel):
    """A set of fields of which at least one must be filled.

    Some records are complete with either of two values. Marking both required
    would ask for both; marking neither would ask for nothing. This says what
    is meant, and the speaker is asked one question for the set.
    """

    model_config = ConfigDict(extra="forbid")

    fields: list[Identifier]
    label: str

    clarify: str | None = None
    """The question to ask when none of the fields is filled. Falls back to a
    generated one built from `label`."""

    @model_validator(mode="after")
    def _check_fields(self) -> OneOfDecl:
        if len(set(self.fields)) < 2 or len(set(self.fields)) != len(self.fields):
            raise ValueError("a one-of set needs at least two distinct fields")
        return self

    @property
    def question(self) -> str:
        return self.clarify or f"{self.label}?"


class RecordTypeDecl(BaseModel):
    """One kind of record: a routing target and an extraction schema."""

    model_config = ConfigDict(extra="forbid")

    id: Identifier
    label: str

    description: str
    """Used by the routing stage. Write it so it *discriminates* against the
    other types in the domain, not merely describes this one."""

    fields: list[FieldDecl]
    routing_examples: list[str] = Field(default_factory=list)
    repeat: RepeatDecl | None = None

    require_one_of: list[OneOfDecl] = Field(default_factory=list)
    """Sets of fields of which at least one must be filled for the record to
    be complete."""

    table: str | None = None
    """Physical table name. Defaults to the record type id."""

    @model_validator(mode="after")
    def _check_fields(self) -> RecordTypeDecl:
        if not self.fields and self.repeat is None:
            raise ValueError(f"record type {self.id!r} declares no fields")
        _reject_duplicates(self.fields, f"record type {self.id!r}")
        names = {decl.name for decl in self.all_fields}
        if self.repeat is not None:
            names.add(self.repeat.name)
        if UNCLEAR_FIELD in names:
            raise ValueError(
                f"record type {self.id!r}: {UNCLEAR_FIELD!r} is reserved for the "
                "extraction output"
            )
        if self.repeat is not None:
            clash = {f.name for f in self.fields} & {f.name for f in self.repeat.fields}
            if clash:
                raise ValueError(
                    f"record type {self.id!r}: {sorted(clash)} declared both as a "
                    f"shared field and inside repeat group {self.repeat.name!r}"
                )
        shared = {decl.name: decl for decl in self.fields}
        grouped: set[str] = set()
        for group in self.require_one_of:
            for name in group.fields:
                if name not in shared:
                    raise ValueError(
                        f"record type {self.id!r}: require_one_of names {name!r}, "
                        "which is not one of its shared fields"
                    )
                if shared[name].required:
                    raise ValueError(
                        f"record type {self.id!r}: {name!r} is required, so a "
                        "one-of set containing it is always satisfied"
                    )
                if name in grouped:
                    raise ValueError(
                        f"record type {self.id!r}: {name!r} appears in two one-of sets"
                    )
                grouped.add(name)
        return self

    @property
    def table_name(self) -> str:
        return self.table or self.id

    @property
    def all_fields(self) -> list[FieldDecl]:
        """Shared fields followed by repeat-group fields, in declaration order."""
        return [*self.fields, *(self.repeat.fields if self.repeat else [])]

    def field(self, name: str) -> FieldDecl:
        for decl in self.all_fields:
            if decl.name == name:
                return decl
        raise KeyError(f"record type {self.id!r} has no field {name!r}")

    def required_field_names(self) -> list[str]:
        return [f.name for f in self.all_fields if f.required]

    def completing_field_names(self) -> list[str]:
        """Fields whose absence can leave a record incomplete: the required
        ones and every member of a one-of set."""
        grouped = {name for group in self.require_one_of for name in group.fields}
        return [f.name for f in self.all_fields if f.required or f.name in grouped]


MasterFieldType = Literal[
    "string",
    "integer",
    "decimal",
    "enum",
    "string_list",
    "decimal_list",
    "reference",
]


class MasterFieldDecl(BaseModel):
    """One column of a master-data table."""

    model_config = ConfigDict(extra="forbid")

    name: Identifier
    type: MasterFieldType = "string"
    required: bool = False

    unique: bool = False
    """No two rows may share this value. A name people refer to by is the
    usual case."""

    enum_values: list[str] | None = None

    references: Identifier | None = None
    """`reference` only: the id of the master-data table this column points
    at. The column holds that table's row id."""

    default: str | None = None
    """A literal the database fills in when a row is entered without a value."""

    matched: bool = False
    """Spoken names are matched against this column: an entry's name, or the
    list of other names people use for it. The first matched `string` column is
    what an entry is called on screen."""

    @model_validator(mode="after")
    def _check_consistency(self) -> MasterFieldDecl:
        if self.type == "enum" and not self.enum_values:
            raise ValueError(f"field {self.name!r}: type 'enum' requires enum_values")
        if self.type != "enum" and self.enum_values:
            raise ValueError(
                f"field {self.name!r}: enum_values is only meaningful for type 'enum'"
            )
        if self.type == "reference" and not self.references:
            raise ValueError(
                f"field {self.name!r}: type 'reference' requires `references`"
            )
        if self.type != "reference" and self.references:
            raise ValueError(
                f"field {self.name!r}: `references` is only meaningful for type "
                "'reference'"
            )
        if (
            self.default is not None
            and self.enum_values
            and self.default not in self.enum_values
        ):
            raise ValueError(
                f"field {self.name!r}: default {self.default!r} is not one of its "
                "enum_values"
            )
        if self.matched and self.type not in ("string", "string_list"):
            raise ValueError(
                f"field {self.name!r}: only a string or string_list column can be "
                "matched against speech"
            )
        return self


class MasterTableDecl(BaseModel):
    """A hand-maintained list that records refer to: one table, nothing more.

    Master data is what the people documenting their work take for granted —
    the equipment, the products, the places. It is entered once and looked up,
    never spoken as a record, so a master-data table is not a routing target
    and no extraction model is built for it. Its rows are typed in by hand, with
    no validated write path in front of them, which is why uniqueness, required
    values and permitted values are declared here and enforced by the database.
    """

    model_config = ConfigDict(extra="forbid")

    id: Identifier
    """Becomes the table name."""

    fields: list[MasterFieldDecl]

    @model_validator(mode="after")
    def _check_fields(self) -> MasterTableDecl:
        if not self.fields:
            raise ValueError(f"master-data table {self.id!r} declares no fields")
        _reject_duplicates(self.fields, f"master-data table {self.id!r}")
        return self

    @property
    def matched_fields(self) -> list[MasterFieldDecl]:
        return [decl for decl in self.fields if decl.matched]

    @property
    def label_field(self) -> MasterFieldDecl | None:
        """The column an entry is called by on screen, if speech can name one."""
        return next((d for d in self.matched_fields if d.type == "string"), None)


class Domain(BaseModel):
    """A complete, validated domain declaration."""

    model_config = ConfigDict(extra="forbid")

    name: Identifier
    version: str

    language: str
    """Language code of the *speech*, e.g. `de`. Drives the ASR language and the
    language clarification questions are asked in."""

    description: str = ""
    record_types: list[RecordTypeDecl] = Field(default_factory=list)

    master_data: list[MasterTableDecl] = Field(default_factory=list)
    """Hand-maintained lists the records refer to. Each becomes a table; none
    is routed to or extracted from speech."""

    vocabulary: list[str] = Field(default_factory=list)

    asr_prompt: str = ""
    """A natural-sounding sentence in the domain's language, used as the ASR
    stage's base prompt. Phrased as prose rather than a term list, because a
    word-salad prompt encourages hallucinated tokens."""

    messages: dict[str, str] = Field(default_factory=dict)
    """Overrides for individual user-facing strings from
    ``prompts/messages/<language>.yaml``. Most schemas need none."""

    unit_spellings: dict[str, list[str]] = Field(default_factory=dict)
    """Other ways a unit is said or written, keyed by the spelling that is
    stored: ``{"Töpfe": ["Topf", "Töpfen"]}``. A quantity given in any of them
    is recorded in the key's spelling. Matched without regard to case."""

    @model_validator(mode="after")
    def _check_record_types(self) -> Domain:
        if not self.record_types:
            raise ValueError(f"domain {self.name!r} declares no record types")
        seen: set[str] = set()
        for record_type in self.record_types:
            if record_type.id in seen:
                raise ValueError(f"duplicate record type id {record_type.id!r}")
            seen.add(record_type.id)
        return self

    @model_validator(mode="after")
    def _attach_unit_spellings(self) -> Domain:
        spellings: dict[str, str] = {}
        for unit, others in self.unit_spellings.items():
            for word in (unit, *others):
                key = word.strip().casefold()
                if not key:
                    raise ValueError(f"unit_spellings: empty spelling for {unit!r}")
                if spellings.get(key, unit) != unit:
                    raise ValueError(
                        f"unit_spellings: {word!r} is listed for both "
                        f"{spellings[key]!r} and {unit!r}"
                    )
                spellings[key] = unit
        for record_type in self.record_types:
            for decl in record_type.all_fields:
                decl._unit_spellings = spellings
        return self

    @model_validator(mode="after")
    def _check_master_data(self) -> Domain:
        taken = {record_type.table_name for record_type in self.record_types}
        declared = {table.id for table in self.master_data}
        for table in self.master_data:
            if table.id in taken:
                raise ValueError(
                    f"master-data table {table.id!r}: a table of that name is "
                    "already declared"
                )
            taken.add(table.id)
            for decl in table.fields:
                if decl.references and decl.references not in declared:
                    raise ValueError(
                        f"master-data table {table.id!r}: field {decl.name!r} "
                        f"references {decl.references!r}, which is not a declared "
                        "master-data table"
                    )
        return self

    @model_validator(mode="after")
    def _check_references(self) -> Domain:
        tables = {table.id: table for table in self.master_data}
        for record_type in self.record_types:
            for decl in record_type.all_fields:
                if decl.type != "reference":
                    continue
                table = tables.get(decl.references or "")
                if table is None:
                    raise ValueError(
                        f"record type {record_type.id!r}: field {decl.name!r} "
                        f"references {decl.references!r}, which is not a declared "
                        "master-data table"
                    )
                if table.label_field is None:
                    raise ValueError(
                        f"record type {record_type.id!r}: field {decl.name!r} "
                        f"references {table.id!r}, which has no `matched` string "
                        "column for speech to be matched against"
                    )
        return self

    def master_table(self, table_id: str) -> MasterTableDecl:
        for table in self.master_data:
            if table.id == table_id:
                return table
        raise KeyError(f"domain {self.name!r} has no master-data table {table_id!r}")

    def record_type(self, record_type_id: str) -> RecordTypeDecl:
        for record_type in self.record_types:
            if record_type.id == record_type_id:
                return record_type
        raise KeyError(f"domain {self.name!r} has no record type {record_type_id!r}")

    @property
    def record_type_ids(self) -> list[str]:
        return [rt.id for rt in self.record_types]

    def provisional_fields(self) -> list[tuple[str, str]]:
        """(record_type_id, field_name) for every declaration still unconfirmed."""
        return [
            (rt.id, f.name)
            for rt in self.record_types
            for f in rt.all_fields
            if f.provisional
        ]


def _reject_duplicates(
    fields: Sequence[FieldDecl | MasterFieldDecl], context: str
) -> None:
    seen: set[str] = set()
    for decl in fields:
        if decl.name in seen:
            raise ValueError(f"{context}: duplicate field {decl.name!r}")
        seen.add(decl.name)


def load_domain(path: str | Path) -> Domain:
    """Load and validate the schema file.

    One YAML document holds everything: metadata, vocabulary, the record
    types and the master data. The database tables, extraction models,
    clarification questions and ASR priming are all derived from it, so
    adapting the framework to a new project means editing this one file.
    """
    file = Path(path)
    if not file.is_file():
        raise DomainError(f"{file}: schema file not found")
    try:
        raw = yaml.safe_load(file.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise DomainError(f"{file}: invalid YAML: {exc}") from exc
    if raw is None:
        raise DomainError(f"{file}: file is empty")
    if not isinstance(raw, dict):
        raise DomainError(f"{file}: expected a mapping at the top level")

    raw.setdefault("vocabulary", [])
    raw["vocabulary"] = [
        str(term).strip() for term in raw["vocabulary"] if str(term).strip()
    ]
    try:
        return Domain.model_validate(raw)
    except Exception as exc:  # ValidationError, re-raised carrying the path
        raise DomainError(f"{file}: {exc}") from exc
