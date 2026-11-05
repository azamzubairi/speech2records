"""Gold annotations are validated against the domain, not trusted.

An annotation error that survives into scoring is indistinguishable from a
system error: both show up as a mismatch. These tests are what stops a typo in
a field name from being reported as a model failure.
"""

from __future__ import annotations

import textwrap
from pathlib import Path

import pytest
import yaml

from s2r.eval import GoldError, dataset_version, load_gold, validate_gold
from s2r.schema import Domain, load_domain


@pytest.fixture(scope="module")
def domain() -> Domain:
    return load_domain("tests/fixtures/schema.yaml")


COMPLETE = """
meta:
  split: dev
  schema: horticulture
  schema_version: "0.1.0"
  recorded_on: 2026-09-17
  annotator: az
utterances:
- id: bew-001
  spoken_on: 2026-09-17
  text: "Heute Beet drei mit dem Gießwagen zwei gewässert, Stufe zwei."
  record_type: bewaesserung
  values:
    datum: 2026-09-17
    giesswagen: "Gießwagen 2"
    beete: ["Beet 3"]
    geschwindigkeitsstufe: 2
    volumenstrom: "12 l/min"
"""


def _write(root: Path, split: str, name: str, body: str) -> Path:
    directory = root / split
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    path.write_text(textwrap.dedent(body), encoding="utf-8")
    return path


def test_a_clean_annotation_loads_and_validates(domain: Domain, tmp_path: Path) -> None:
    _write(tmp_path, "dev", "batch-01.yaml", COMPLETE)
    files = load_gold(tmp_path)
    assert validate_gold(files, domain) == []
    assert files[0].utterances[0].record_type == "bewaesserung"


def test_the_directory_decides_the_split(domain: Domain, tmp_path: Path) -> None:
    """Otherwise moving an item between splits is a one-character edit."""
    _write(tmp_path, "test", "batch-01.yaml", COMPLETE)  # declares dev
    with pytest.raises(GoldError, match="declares split"):
        load_gold(tmp_path)


def test_an_undeclared_field_is_refused(domain: Domain, tmp_path: Path) -> None:
    body = COMPLETE.replace("    volumenstrom:", "    wassermenge:")
    _write(tmp_path, "dev", "batch-01.yaml", body)
    problems = validate_gold(load_gold(tmp_path), domain)
    assert any("wassermenge" in p for p in problems)


def test_a_value_of_the_wrong_type_is_refused(domain: Domain, tmp_path: Path) -> None:
    """`geschwindigkeitsstufe` is a declared integer."""
    body = COMPLETE.replace(
        "geschwindigkeitsstufe: 2", 'geschwindigkeitsstufe: "schnell"'
    )
    _write(tmp_path, "dev", "batch-01.yaml", body)
    problems = validate_gold(load_gold(tmp_path), domain)
    assert any("geschwindigkeitsstufe" in p for p in problems)


def test_an_undeclared_enum_value_is_refused(domain: Domain, tmp_path: Path) -> None:
    body = """
    meta:
      split: dev
      schema: horticulture
      schema_version: "0.1.0"
    utterances:
    - id: ern-001
      spoken_on: 2026-09-17
      text: "Zwanzig Kilo Tomaten geerntet, Klasse drei."
      record_type: ernte
      values:
        qualitaetsklasse: "III"
    """
    _write(tmp_path, "dev", "batch-01.yaml", body)
    problems = validate_gold(load_gold(tmp_path), domain)
    assert any("qualitaetsklasse" in p for p in problems)


def test_only_required_fields_may_be_omitted(domain: Domain, tmp_path: Path) -> None:
    """An optional field going unspoken does not make a record incomplete.

    Listing one would inflate the incomplete count with records that are
    perfectly valid, and the clarification ablation is a count of exactly that.
    """
    body = (
        COMPLETE
        + """  omitted: [bemerkung]
  answers:
    bemerkung: "nichts besonderes"
"""
    )
    _write(tmp_path, "dev", "batch-01.yaml", body)
    problems = validate_gold(load_gold(tmp_path), domain)
    assert any("optional" in p for p in problems)


def test_an_omitted_field_needs_a_prepared_answer(
    domain: Domain, tmp_path: Path
) -> None:
    """Without one the clarification loop cannot be replayed for that item."""
    body = COMPLETE.replace(
        '    volumenstrom: "12 l/min"\n', "  omitted: [volumenstrom]\n"
    )
    _write(tmp_path, "dev", "batch-01.yaml", body)
    problems = validate_gold(load_gold(tmp_path), domain)
    assert any("cannot be replayed" in p for p in problems)


def test_a_wrong_value_is_labelled_apart_from_its_correction(
    domain: Domain, tmp_path: Path
) -> None:
    """A cart that does not exist is said, refused, asked about and corrected."""
    body = (
        COMPLETE.replace('    giesswagen: "Gießwagen 2"\n', "")
        + """  invalid: [giesswagen]
  answers:
    giesswagen: "Gießwagen zwei"
"""
    )
    _write(tmp_path, "dev", "batch-01.yaml", body)
    assert validate_gold(load_gold(tmp_path), domain) == []


def test_a_wrong_required_value_needs_a_prepared_answer(
    domain: Domain, tmp_path: Path
) -> None:
    body = COMPLETE.replace('    giesswagen: "Gießwagen 2"\n', "") + (
        "  invalid: [giesswagen]\n"
    )
    _write(tmp_path, "dev", "batch-01.yaml", body)
    problems = validate_gold(load_gold(tmp_path), domain)
    assert any("cannot be replayed" in p for p in problems)


def test_a_wrong_optional_value_is_not_asked_about(
    domain: Domain, tmp_path: Path
) -> None:
    """Optional fields are never asked, so no answer is prepared for one."""
    body = COMPLETE + "  invalid: [bemerkung]\n"
    _write(tmp_path, "dev", "batch-01.yaml", body)
    assert validate_gold(load_gold(tmp_path), domain) == []


def test_a_wrong_value_is_not_also_a_value(domain: Domain, tmp_path: Path) -> None:
    body = (
        COMPLETE
        + """  invalid: [giesswagen]
  answers:
    giesswagen: "Gießwagen zwei"
"""
    )
    _write(tmp_path, "dev", "batch-01.yaml", body)
    problems = validate_gold(load_gold(tmp_path), domain)
    assert any("listed as invalid" in p for p in problems)


def test_a_vague_required_field_needs_a_prepared_answer(
    domain: Domain, tmp_path: Path
) -> None:
    """A date given only as "letzte Woche" is asked about, like a missing one."""
    body = COMPLETE.replace("    datum: 2026-09-17\n", "") + "  unclear: [datum]\n"
    _write(tmp_path, "dev", "batch-01.yaml", body)
    problems = validate_gold(load_gold(tmp_path), domain)
    assert any("cannot be replayed" in p for p in problems)


REPEATED_SCHEMA = """
name: inspection
version: "1"
language: de
master_data:
- id: teile
  fields:
    - {name: name, type: string, required: true, unique: true, matched: true}
record_types:
- id: inspektion
  label: Inspektion
  description: Eine Inspektion mit einem Eintrag je Befund.
  fields:
    - {name: mast, label: Mast, type: string, required: true}
  repeat:
    name: befunde
    label: Befund
    fields:
      - {name: teil, label: Teil, type: reference, references: teile, required: true}
      - {name: anzahl, label: Anzahl, type: integer, required: false}
"""

REPEATED_GOLD = """
meta:
  split: dev
  schema: inspection
  schema_version: "1"
utterances:
- id: ins-001
  spoken_on: 2026-11-04
  text: "Mast zwölf, Isolator zweimal, Leiter einmal."
  record_type: inspektion
  values:
    mast: "Mast 12"
    befunde:
      - {teil: "Isolator", anzahl: 2}
      - {teil: "Leiter", anzahl: 1}
"""


def test_a_repeat_group_is_annotated_one_entry_per_item(tmp_path: Path) -> None:
    """Two products in one tank are two entries, each checked on its own."""
    schema = tmp_path / "schema.yaml"
    schema.write_text(REPEATED_SCHEMA, encoding="utf-8")
    repeated = load_domain(schema)
    _write(tmp_path / "gold", "dev", "batch-01.yaml", REPEATED_GOLD)
    assert validate_gold(load_gold(tmp_path / "gold"), repeated) == []

    broken = REPEATED_GOLD.replace("anzahl: 1}", "anzahl: viele, farbe: rot}")
    _write(tmp_path / "gold", "dev", "batch-01.yaml", broken)
    problems = validate_gold(load_gold(tmp_path / "gold"), repeated)
    assert any("befunde[2]" in p and "'farbe'" in p for p in problems)
    assert any("befunde[2]" in p and "anzahl" in p for p in problems)


def test_an_item_in_two_splits_is_refused(domain: Domain, tmp_path: Path) -> None:
    """The one error that silently invalidates every held-out number."""
    _write(tmp_path, "dev", "batch-01.yaml", COMPLETE)
    _write(
        tmp_path, "test", "batch-02.yaml", COMPLETE.replace("split: dev", "split: test")
    )
    problems = validate_gold(load_gold(tmp_path), domain)
    assert any("two splits" in p for p in problems)


def test_out_of_domain_items_carry_no_values(domain: Domain, tmp_path: Path) -> None:
    """`record_type: null` is a label, and it is the abstention case."""
    body = """
    meta:
      split: dev
      schema: horticulture
      schema_version: "0.1.0"
    utterances:
    - id: ood-001
      spoken_on: 2026-09-17
      text: "Der Schlepper hat wieder ein Problem mit der Hydraulik."
      record_type: null
    """
    _write(tmp_path, "dev", "batch-01.yaml", body)
    files = load_gold(tmp_path)
    assert validate_gold(files, domain) == []
    assert files[0].utterances[0].record_type is None


def test_a_scenario_turn_must_be_an_annotated_utterance(
    domain: Domain, tmp_path: Path
) -> None:
    body = (
        COMPLETE
        + """
scenarios:
- id: bew-scenario-01
  record_type: bewaesserung
  turns: [bew-001, bew-999]
"""
    )
    _write(tmp_path, "dev", "batch-01.yaml", body)
    problems = validate_gold(load_gold(tmp_path), domain)
    assert any("bew-999" in p for p in problems)


def test_the_dataset_version_tracks_content_not_names(tmp_path: Path) -> None:
    """A version someone must remember to bump is a version that goes stale."""
    _write(tmp_path, "dev", "batch-01.yaml", COMPLETE)
    before = dataset_version(tmp_path)

    _write(tmp_path, "dev", "batch-01.yaml", COMPLETE)  # identical rewrite
    assert dataset_version(tmp_path) == before

    _write(tmp_path, "dev", "batch-01.yaml", COMPLETE.replace("Beet 3", "Beet 4"))
    assert dataset_version(tmp_path) != before


def test_a_split_can_be_loaded_on_its_own(domain: Domain, tmp_path: Path) -> None:
    _write(tmp_path, "dev", "batch-01.yaml", COMPLETE)
    _write(
        tmp_path,
        "test",
        "batch-02.yaml",
        COMPLETE.replace("split: dev", "split: test").replace("bew-001", "bew-002"),
    )
    assert len(load_gold(tmp_path)) == 2
    assert [f.meta.split for f in load_gold(tmp_path, split="test")] == ["test"]


def test_malformed_yaml_names_the_file(tmp_path: Path) -> None:
    _write(tmp_path, "dev", "batch-01.yaml", "meta: [unclosed\n")
    with pytest.raises(GoldError, match=r"batch-01\.yaml"):
        load_gold(tmp_path)


def test_an_unknown_key_is_refused(tmp_path: Path) -> None:
    """A typo in a key must not be silently ignored as an unused note."""
    raw = yaml.safe_load(COMPLETE)
    raw["utterances"][0]["reccord_type"] = "bewaesserung"
    _write(tmp_path, "dev", "batch-01.yaml", yaml.safe_dump(raw, allow_unicode=True))
    with pytest.raises(GoldError):
        load_gold(tmp_path)
