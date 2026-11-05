"""What counts as a correct answer, as executable cases.

The evaluation plan asks directly: *is "2 l/ha" equal to "2 Liter pro Hektar"?*
Every rule the annotation guide states is answered here by a test rather than by
a paragraph, so a change to the rules file that alters what counts as correct
cannot pass unnoticed.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Any

import pytest

from s2r.eval.equivalence import Comparison, Match, compare
from s2r.eval.rules import Rules, RulesError, load_rules
from s2r.schema import Domain, FieldDecl, load_domain

RULES_FILE = Path("tests/fixtures/eval.yaml")


@pytest.fixture(scope="module")
def rules() -> Rules:
    return load_rules(RULES_FILE)


@pytest.fixture(scope="module")
def domain() -> Domain:
    return load_domain("tests/fixtures/schema.yaml")


def _field(domain: Domain, path: str) -> FieldDecl:
    record_type_id, name = path.split(".")
    return domain.record_type(record_type_id).field(name)


def _compare(
    domain: Domain,
    rules: Rules,
    path: str,
    gold: Any,
    pred: Any,
    *,
    spoken_on: dt.date | None = None,
) -> Comparison:
    """Compare one field, named `record_type.field` for readability."""
    record_type_id, _ = path.split(".")
    return compare(
        _field(domain, path),
        gold,
        pred,
        rules,
        record_type_id=record_type_id,
        spoken_on=spoken_on,
    )


# -- quantities --------------------------------------------------------------


@pytest.mark.parametrize(
    "pred",
    [
        "2 Liter pro Hektar",
        "2 l/ha",
        "2l/ha",
        "2,0 l/ha",
        {"value": "2", "unit": "l/ha"},
    ],
)
def test_the_same_dose_said_differently_is_the_same_dose(
    domain: Domain, rules: Rules, pred: object
) -> None:
    """The evaluation plan's own question, answered."""
    result = _compare(domain, rules, "pflanzenschutz.aufwandmenge", "2 l/ha", pred)
    assert result.correct, f"{pred!r} should equal 2 l/ha"


def test_dosages_compare_exactly(domain: Domain, rules: Rules) -> None:
    """No tolerance. These are pesticide concentrations."""
    for pred in ("0,11%", "1%", "0,01%"):
        result = _compare(domain, rules, "pflanzenschutz.konzentration", "0,1%", pred)
        assert result.match is Match.MISMATCH, f"0,1% must not equal {pred}"


def test_german_and_english_decimal_separators_agree(
    domain: Domain, rules: Rules
) -> None:
    result = _compare(domain, rules, "pflanzenschutz.konzentration", "0,1%", "0.1 %")
    assert result.correct


def test_a_bare_number_takes_the_declared_unit(domain: Domain, rules: Rules) -> None:
    """Matching what the pipeline already writes to the database.

    Scoring it wrong would punish the system for a convention the speaker is
    using correctly.
    """
    result = _compare(domain, rules, "pflanzenschutz.aufwandmenge", "2 l/ha", "2")
    assert result.correct


def test_different_units_are_not_equal(domain: Domain, rules: Rules) -> None:
    result = _compare(domain, rules, "duengung.aufwandmenge", "2 kg/ha", "2 l/ha")
    assert result.match is Match.MISMATCH


def test_a_declared_conversion_is_applied(domain: Domain, rules: Rules) -> None:
    result = _compare(
        domain, rules, "pflanzenschutz.aufwandmenge", "2 l/ha", "2000 ml/ha"
    )
    assert result.correct


# -- statutory identity ------------------------------------------------------


def test_a_misspelt_product_name_is_wrong(domain: Domain, rules: Rules) -> None:
    """The one place the rules are deliberately harsh.

    A product name is an identity, not a description: a different product has a
    different active substance, dose and pre-harvest interval, and the record
    exists to prove which was applied. A rule that accepted a near-miss would
    report the system as accurate on exactly the field where being
    approximately right is worth nothing.
    """
    result = _compare(
        domain, rules, "pflanzenschutz.pflanzenschutzmittel", "Previcur", "Previcure"
    )
    assert result.match is Match.MISMATCH


def test_product_names_still_ignore_case(domain: Domain, rules: Rules) -> None:
    result = _compare(
        domain, rules, "pflanzenschutz.pflanzenschutzmittel", "Previcur", "previcur"
    )
    assert result.correct


# -- enums -------------------------------------------------------------------


def test_a_declared_enum_synonym_is_accepted(domain: Domain, rules: Rules) -> None:
    result = _compare(domain, rules, "ernte.qualitaetsklasse", "I", "Klasse eins")
    assert result.correct
    assert result.rule == "enum_lexicon"


def test_an_undeclared_synonym_is_not_accepted(domain: Domain, rules: Rules) -> None:
    """No fuzzy matching. Only what the lexicon declares."""
    result = _compare(domain, rules, "ernte.qualitaetsklasse", "I", "erstklassig")
    assert result.match is Match.MISMATCH


# -- dates -------------------------------------------------------------------


def test_a_relative_date_resolves_against_the_spoken_date(
    domain: Domain, rules: Rules
) -> None:
    result = _compare(
        domain,
        rules,
        "bewaesserung.datum",
        "2026-09-16",
        "gestern",
        spoken_on=dt.date(2026, 9, 17),
    )
    assert result.correct


def test_a_relative_date_without_an_anchor_cannot_resolve(
    domain: Domain, rules: Rules
) -> None:
    result = _compare(domain, rules, "bewaesserung.datum", "2026-09-16", "gestern")
    assert result.match is Match.MISMATCH


# -- lists -------------------------------------------------------------------


def test_bed_lists_ignore_order_and_duplicates(domain: Domain, rules: Rules) -> None:
    result = _compare(
        domain,
        rules,
        "bewaesserung.beete",
        ["Beet 3", "Beet 4"],
        ["Beet 4", "Beet 3", "Beet 3"],
    )
    assert result.correct


# -- presence and absence ----------------------------------------------------


def test_an_invented_value_is_distinguishable_from_a_missed_one(
    domain: Domain, rules: Rules
) -> None:
    """The two failures the extraction prompt treats differently.

    Producing a value nobody spoke is the failure that rule exists to prevent;
    missing one that was spoken is an ordinary miss. Collapsing them into
    'wrong' would hide which of the two the system actually does.
    """
    invented = _compare(domain, rules, "bewaesserung.volumenstrom", None, "12 l/min")
    missed = _compare(domain, rules, "bewaesserung.volumenstrom", "12 l/min", None)
    assert invented.match is Match.GOLD_ABSENT
    assert missed.match is Match.PRED_ABSENT
    assert not invented.correct and not missed.correct


def test_correctly_saying_nothing_is_not_a_mismatch(
    domain: Domain, rules: Rules
) -> None:
    result = _compare(domain, rules, "bewaesserung.bemerkung", None, None)
    assert result.match is Match.BOTH_ABSENT
    assert result.correct


# -- exact vs equivalent -----------------------------------------------------


def test_exact_and_equivalent_are_reported_apart(domain: Domain, rules: Rules) -> None:
    """So the thesis can say how much of the score normalisation is doing.

    It is the first question anyone asks about a normalised metric, and
    answering it should not need a second run.
    """
    identical = _compare(
        domain, rules, "bewaesserung.giesswagen", "Gießwagen 2", "Gießwagen 2"
    )
    normalised = _compare(
        domain, rules, "bewaesserung.giesswagen", "Gießwagen 2", "gießwagen  2."
    )
    assert identical.match is Match.EXACT
    assert normalised.match is Match.EQUIVALENT


def test_diacritics_are_not_folded(domain: Domain, rules: Rules) -> None:
    """A dropped umlaut is a transcription error, not a spelling variant.

    Folding them would also fold distinctions the recogniser gets right when it
    hears them, and would quietly credit it for output it did not produce.
    """
    result = _compare(domain, rules, "pflanzenschutz.kultur", "Grünkohl", "Grunkohl")
    assert result.match is Match.MISMATCH


def test_sharp_s_and_double_s_are_the_same_word(domain: Domain, rules: Rules) -> None:
    """Deliberate, and worth stating because it surprises people.

    Unicode case folding maps ß to ss, so "Gießwagen" and "Giesswagen" compare
    equal. That is the right answer linguistically — the two spellings are
    interchangeable in German and exclusive in Swiss usage — but it is a
    consequence of `casefold`, not of a rule anyone wrote, so it is pinned here
    rather than left to be discovered in the results.
    """
    result = _compare(
        domain, rules, "bewaesserung.giesswagen", "Gießwagen 2", "Giesswagen 2"
    )
    assert result.correct


# -- the shipped rules file --------------------------------------------------


def test_the_shipped_rules_load(rules: Rules) -> None:
    assert rules.version == "1"


def test_every_declared_unit_is_known_to_the_rules(
    domain: Domain, rules: Rules
) -> None:
    """A unit the schema declares but the rules cannot canonicalise would score
    every value of that field against itself as written, silently."""
    unknown = [
        f"{rt.id}.{f.name} ({f.unit})"
        for rt in domain.record_types
        for f in rt.all_fields
        if f.unit and rules.canonical_unit(f.unit) is None
    ]
    assert not unknown, f"units missing from the rules file: {unknown}"


def test_every_report_group_field_exists(domain: Domain, rules: Rules) -> None:
    missing: list[str] = []
    for group in rules.report_groups.values():
        for path in group.fields:
            record_type_id, name = path.split(".")
            try:
                domain.record_type(record_type_id).field(name)
            except KeyError:
                missing.append(path)
    assert not missing, f"report_groups name undeclared fields: {missing}"


def test_a_misspelt_key_in_the_rules_file_is_refused(tmp_path: Path) -> None:
    """Otherwise a run scores under a rule the author believed was in force."""
    path = tmp_path / "eval.yaml"
    path.write_text('version: "1"\nstrng:\n  casefold: true\n', encoding="utf-8")
    with pytest.raises(RulesError):
        load_rules(path)
