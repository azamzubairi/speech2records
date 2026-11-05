"""Gold annotations: what a human decided each recording actually says.

The format is YAML, sharded one file per recording session, with the evaluation
split encoded in the directory name. Each choice earns its place:

* **YAML, not JSONL.** The annotator writes German prose with umlauts and needs
  to leave notes about ambiguity. JSONL escapes the umlauts, puts a whole record
  on one line and cannot carry a comment. The rest of the project already reads
  YAML for its declarations.
* **One file per session.** Merge conflicts stay bounded, and a batch recorded
  in one sitting stays one reviewable unit.
* **Split by directory.** "Fix the test split before tuning" becomes a fact
  about the filesystem. Moving an item between splits is a file move, which
  shows up in review; a one-character edit to a `split:` field does not.

The annotations are validated against the live domain, so a field name that does
not exist, an enum value that is not declared or a value of the wrong type is
refused at load rather than silently scored as a miss. An annotation error that
survives into scoring is indistinguishable from a system error, which is the one
confusion an evaluation cannot afford.
"""

from __future__ import annotations

import datetime as dt
import hashlib
from pathlib import Path
from typing import Any, Literal, get_args

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from s2r.schema import Domain, RecordTypeDecl, record_model


class GoldError(Exception):
    """An annotation that cannot be trusted, with the file and item named."""


class GoldItem(BaseModel):
    """One annotated utterance."""

    model_config = ConfigDict(extra="forbid")

    id: str
    capture: str | None = None
    """The recording this annotates. Absent for a written item.

    Text-only items are deliberate: routing and extraction can be measured from
    written scenarios before any microphone exists, and a second domain can be
    evaluated without recording it at all."""

    text: str
    """The verbatim transcript. The reference for transcription scoring, and the
    input to every stage that is measured on gold rather than on ASR output."""

    record_type: str | None
    """A declared record type id, or None meaning the utterance fits none of
    them. None is a label, not a gap: it is the case that tests whether routing
    abstains rather than guesses, and it must be written deliberately."""

    spoken_on: dt.date
    """Without this, no relative date in the utterance can be resolved, and it
    cannot be recovered afterwards."""

    turn: Literal["initial", "clarification"] = "initial"

    values: dict[str, Any] = Field(default_factory=dict)
    """Only what this utterance expresses. A field absent here is gold-absent,
    and a system that produces a value for it is wrong — that is what makes
    extraction precision measurable at all."""

    defaulted: list[str] = Field(default_factory=list)
    """Fields the code fills from a declared default because they were not
    spoken. Neither a model success nor a clarification failure, so they are
    kept apart and reported both ways."""

    omitted: list[str] = Field(default_factory=list)
    """Required fields the utterance deliberately does not express. The input to
    the clarification ablation, and the reason it must be designed in rather
    than found afterwards."""

    unclear: list[str] = Field(default_factory=list)
    """Fields gestured at but not resolvable — "das übliche Mittel". Distinct
    from omitted: both should produce a question, but a value invented from an
    unclear mention is a much worse failure than one missed from silence, and
    the two cannot be told apart in the results unless they are told apart
    here."""

    invalid: list[str] = Field(default_factory=list)
    """Fields said with a value the schema refuses: a name that is in no list,
    a unit that is not permitted, a value outside a declared list. The spoken
    value is not in `values`, because the record model would refuse it there.

    Distinct from omitted: a required one should still produce a question, but
    the system has to notice that what it heard is wrong, which is harder than
    noticing silence. An optional one is not asked about and should simply not
    be stored."""

    ambiguous_with: list[str] = Field(default_factory=list)
    """Other record types the utterance plausibly fits. Scored separately, so
    items where the reference itself is uncertain do not distort the rest."""

    answers: dict[str, str] = Field(default_factory=dict)
    """What the speaker would say if asked for each omitted field. Lets the
    clarification loop be replayed without a human in it, which is the only way
    the ablation can be re-run after a change."""

    notes: str = ""
    annotator: str = ""


class GoldScenario(BaseModel):
    """Several utterances that together make one record."""

    model_config = ConfigDict(extra="forbid")

    id: str
    record_type: str | None
    turns: list[str]
    """`GoldItem` ids, in the order they were spoken."""

    expected: dict[str, Any] = Field(default_factory=dict)
    """The complete correct record once clarification has finished."""

    expected_questions: list[str] = Field(default_factory=list)
    """Required fields the system ought to ask about. Compared with what it
    actually asked: asking for something already said is its own failure."""


class GoldMeta(BaseModel):
    model_config = ConfigDict(extra="forbid")

    split: Literal["dev", "test"]
    schema_name: str = Field(alias="schema")
    schema_version: str
    recorded_on: dt.date | None = None
    annotator: str = ""
    guide_version: str = ""


class GoldFile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    meta: GoldMeta
    utterances: list[GoldItem]
    scenarios: list[GoldScenario] = Field(default_factory=list)


def load_gold(root: Path, *, split: str | None = None) -> list[GoldFile]:
    """Read every annotation file under `root`, optionally one split only."""
    root = Path(root)
    if not root.is_dir():
        raise GoldError(f"{root}: no annotation directory")

    files: list[GoldFile] = []
    for path in sorted(root.rglob("*.yaml")):
        if split is not None and path.parent.name != split:
            continue
        try:
            raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        except yaml.YAMLError as exc:
            raise GoldError(f"{path}: {exc}") from exc
        if not isinstance(raw, dict):
            raise GoldError(f"{path}: expected a mapping at the top level")
        try:
            gold = GoldFile.model_validate(raw)
        except ValidationError as exc:
            raise GoldError(f"{path}: {exc}") from exc
        if gold.meta.split != path.parent.name:
            raise GoldError(
                f"{path}: declares split {gold.meta.split!r} but sits in "
                f"{path.parent.name!r}. The directory is what counts; fix one."
            )
        files.append(gold)
    return files


def validate_gold(files: list[GoldFile], domain: Domain) -> list[str]:
    """Check annotations against the domain. Empty means usable.

    Every problem is reported rather than the first, because an annotator fixing
    a batch wants the whole list.
    """
    problems: list[str] = []
    seen: dict[str, str] = {}
    items: dict[str, GoldItem] = {}

    for gold in files:
        where = f"{gold.meta.schema_name} {gold.meta.split}"
        if gold.meta.schema_name != domain.name:
            problems.append(
                f"{where}: annotated against schema {gold.meta.schema_name!r}, "
                f"but the loaded domain is {domain.name!r}"
            )
        for item in gold.utterances:
            if item.id in seen:
                problems.append(
                    f"{item.id}: appears in both {seen[item.id]} and {where}. "
                    "An item in two splits makes the test split meaningless."
                )
                continue
            seen[item.id] = where
            items[item.id] = item
            problems.extend(_check_item(item, domain))

        for scenario in gold.scenarios:
            problems.extend(_check_scenario(scenario, items, domain))

    return problems


def _record_type(
    item_id: str, record_type_id: str | None, domain: Domain, problems: list[str]
) -> RecordTypeDecl | None:
    if record_type_id is None:
        return None
    try:
        return domain.record_type(record_type_id)
    except KeyError:
        problems.append(f"{item_id}: record type {record_type_id!r} is not declared")
        return None


def _check_item(item: GoldItem, domain: Domain) -> list[str]:
    problems: list[str] = []
    record_type = _record_type(item.id, item.record_type, domain, problems)

    if record_type is None:
        if item.values:
            problems.append(
                f"{item.id}: has field values but no record type. If it fits "
                "none of them the values cannot be scored against anything."
            )
        return problems

    declared = {decl.name for decl in record_type.all_fields}
    if record_type.repeat is not None:
        declared.add(record_type.repeat.name)
    required = set(record_type.completing_field_names())

    for label, names in (
        ("values", set(item.values)),
        ("omitted", set(item.omitted)),
        ("unclear", set(item.unclear)),
        ("invalid", set(item.invalid)),
        ("defaulted", set(item.defaulted)),
        ("answers", set(item.answers)),
    ):
        for name in sorted(names - declared):
            problems.append(
                f"{item.id}: {label} names {name!r}, which {record_type.id} "
                "does not declare"
            )

    for name in sorted(set(item.omitted) - required):
        problems.append(
            f"{item.id}: omitted names {name!r}, which is optional. Only a "
            "required field, or one of a one-of set, being absent makes a "
            "record incomplete."
        )

    for label, names in (
        ("omitted", set(item.omitted)),
        ("unclear", set(item.unclear)),
        ("invalid", set(item.invalid)),
    ):
        for name in sorted(set(item.values) & names):
            problems.append(
                f"{item.id}: {name!r} is both given a value and listed as {label}"
            )

    # Every field the system should ask about needs the answer the speaker
    # would give, or the loop cannot be replayed without a person in it.
    asked = set(item.omitted) | (set(item.unclear) | set(item.invalid)) & required
    missing_answers = asked - set(item.answers)
    if missing_answers:
        problems.append(
            f"{item.id}: leaves {sorted(missing_answers)} to be asked about with "
            "no prepared answer, so the clarification loop cannot be replayed for it"
        )

    for other in item.ambiguous_with:
        _record_type(item.id, other, domain, problems)

    problems.extend(_check_values(item.id, record_type, item.values))
    return problems


def _check_values(
    item_id: str, record_type: RecordTypeDecl, values: dict[str, Any]
) -> list[str]:
    """Type-check the annotated values against the strict record model.

    Checked one field at a time so that a missing required field — normal in an
    under-specified item — is not reported as an error. A repeat group is a
    list with one entry per item, each checked against the group's own fields.
    """
    model = record_model(record_type)
    references = {d.name for d in record_type.all_fields if d.type == "reference"}
    repeat = record_type.repeat
    problems: list[str] = []
    for name, value in values.items():
        if repeat is not None and name == repeat.name:
            problems.extend(_check_entries(item_id, record_type, model, value))
        else:
            problems.extend(_check_value(item_id, model, references, name, value))
    return problems


def _check_entries(
    item_id: str, record_type: RecordTypeDecl, model: type[BaseModel], value: Any
) -> list[str]:
    repeat = record_type.repeat
    assert repeat is not None
    if not isinstance(value, list) or not all(isinstance(e, dict) for e in value):
        return [f"{item_id}: {repeat.name} must be a list, one entry per item"]
    entry_model = get_args(model.model_fields[repeat.name].annotation)[0]
    declared = {decl.name for decl in repeat.fields}
    references = {decl.name for decl in repeat.fields if decl.type == "reference"}
    problems: list[str] = []
    for number, entry in enumerate(value, 1):
        where = f"{item_id} {repeat.name}[{number}]"
        for name in sorted(set(entry) - declared):
            problems.append(
                f"{where}: names {name!r}, which {repeat.name} does not declare"
            )
        for name, field_value in entry.items():
            if name in declared:
                problems.extend(
                    _check_value(where, entry_model, references, name, field_value)
                )
    return problems


def _check_value(
    where: str,
    model: type[BaseModel],
    references: set[str],
    name: str,
    value: Any,
) -> list[str]:
    field = model.model_fields.get(name)
    if field is None:
        return []  # already reported as undeclared
    if name in references:
        # Annotated as the name, not as a matched entry: which entry it is
        # depends on the master data at the time of the run.
        if not isinstance(value, str) or not value.strip():
            return [f"{where}: {name}={value!r} is not a name"]
        return []
    try:
        model.__pydantic_validator__.validate_assignment(
            model.model_construct(), name, value
        )
    except ValidationError as exc:
        reason = exc.errors()[0]["msg"] if exc.errors() else str(exc)
        return [f"{where}: {name}={value!r} is not valid — {reason}"]
    return []


def _check_scenario(
    scenario: GoldScenario, items: dict[str, GoldItem], domain: Domain
) -> list[str]:
    problems: list[str] = []
    _record_type(scenario.id, scenario.record_type, domain, problems)
    if not scenario.turns:
        problems.append(f"{scenario.id}: declares no turns")
    for turn_id in scenario.turns:
        if turn_id not in items:
            problems.append(
                f"{scenario.id}: turn {turn_id!r} is not an annotated utterance"
            )
    return problems


def dataset_version(root: Path) -> str:
    """A content hash over every annotation file, as the dataset version.

    Hashed rather than hand-written because a version someone remembers to bump
    is a version that eventually does not get bumped, and an experiment file
    naming the wrong dataset is worse than one naming none.
    """
    digest = hashlib.sha256()
    for path in sorted(Path(root).rglob("*.yaml")):
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()[:12]
