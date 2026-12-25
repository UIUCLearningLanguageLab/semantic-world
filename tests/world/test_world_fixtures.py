"""Stage a3: the conformance fixtures, the brute-force evaluator, and ``check-fixtures``."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from semantic_world.world.__main__ import main
from semantic_world.world.config import load_config
from semantic_world.world.fixtures import (
    FIXTURES_DIR,
    BruteEvent,
    BruteForce,
    FixtureError,
    check_fixture,
    check_fixture_brute,
    check_fixtures,
    fixture_initial_numeric,
    fixture_initial_pairs,
    fixture_initial_places,
    fixture_inputs,
    fixture_paths,
    fixture_places,
    generate_fixture,
    read_fixture,
    world_fixtures,
)
from semantic_world.world.generate import WorldResult, define
from semantic_world.world.identity import rule_set_id, to_json

DATA = Path("data/world")
HAND_CASES = (
    "no_event",
    "effect_sets",
    "effect_clears",
    "effect_no_change",
    "derived_changes",
    "precondition_blocks",
    "two_events_independent",
    "two_events_interfere",
    # stage b1: conditional effects
    "condition_holds",
    "condition_fails",
    "fluent_condition_holds",
    "fluent_condition_fails",
    "condition_read_by_another_event",
    # stage b2: comparisons and numeric fluents
    "comparison_ties",
    "comparison_entity",
    "comparison_category_mean",
    "numeric_effect",
    "numeric_drift",
    "numeric_clamp_both_ends",
    "numeric_effect_and_drift",
    "numeric_precondition_at_threshold",
    "numeric_condition",
    "numeric_read_by_another_event",
    # stage c3a: locations (the pair cases of stage c2a are listed in test_world_pairs.py)
    "move_replaces_old_place",
    "move_to_own_place_blocked",
    "act_at_the_place_and_not_elsewhere",
    "same_holds_event_legal",
    "same_fails_after_move",
    "someof_of_a_place_in_a_precondition",
    "interference_move_and_same",
    # stage d2: computed facts and the backward functional profile
    "with_literal_holds_and_fails_after_partner_changes",
    "backward_functional_add_blocked_by_full_column",
    "up_move_toward_higher_place_only",
    "partners_lower_holds_and_fails_after_move",
    # stage d3a: links between pair fluents
    "inclusion_blocks_add_without_including_pair",
    "exclusion_blocks_add_when_excluded_pair_holds",
    "move_ends_scoped_pairs_as_first_and_second_argument",
    "inclusions_ending",
    # stage d3b: carrying
    "carrying_always_through_a_chain_of_two",
    "carried_entity_cannot_move_by_itself",
    "carrying_conditional_comes_along_or_stays",
    "interference_move_with_carried_entity_and_reader_of_its_place",
    # stage d6: chains
    "acyclic_add_blocked_by_closing_a_loop",
    "chain_holds_through_two_links_and_fails_when_a_link_ends",
    "interference_chain_reader_and_adder_of_the_same_pair_fluent",
)


@pytest.fixture(scope="module")
def tiny() -> WorldResult:
    return define(load_config(DATA / "tiny.yaml"))


def test_the_fixture_folder_holds_the_spec_cases_and_the_tiny_fixtures() -> None:
    names = [path.stem for path in fixture_paths(FIXTURES_DIR)]
    assert len(names) >= 8 + 2
    for case in HAND_CASES:
        assert any(name.startswith("hand_") and name.endswith(case) for name in names), case
    assert {"tiny_seed1", "tiny_illegal", "tiny_interference"} <= set(names)
    # stage d2: the fixtures of tiny_full carry the computed literals the tiny world turns off
    assert {"tiny_full_seed1", "tiny_full_illegal", "tiny_full_interference"} <= set(names)


@pytest.mark.parametrize("path", fixture_paths(FIXTURES_DIR), ids=lambda p: p.stem)
def test_every_fixture_passes(path: Path) -> None:
    fixture = read_fixture(path)
    report = check_fixture(fixture)
    assert report.name == path.stem == fixture["name"]
    assert report.steps == len(fixture["steps"])
    assert report.error == (fixture["error"] or {}).get("kind")
    # The identity recorded in the file is the identity of the inline definition.
    record = fixture["definition"]
    assert fixture["rule_set_id"] == record["rule_set_id"]
    assert fixture["rule_set_id"] == rule_set_id(
        record["symbols"], record["literals"], record["rules"], record["event_types"]
    )
    # The file is in the indented JSON form, so a reader can diff it.
    assert path.read_text(encoding="utf-8") == to_json(fixture, indent=1, sort_keys=False) + "\n"


@pytest.mark.parametrize("path", fixture_paths(FIXTURES_DIR), ids=lambda p: p.stem)
def test_every_fixture_passes_the_brute_force_evaluator(path: Path) -> None:
    """Independently of the runtime: the brute-force evaluator, which reads truth tables only,
    reproduces every expected value of every fixture, hand-written or generated."""
    fixture = read_fixture(path)
    report = check_fixture_brute(fixture)
    assert report.steps == len(fixture["steps"])
    assert report.error == (fixture["error"] or {}).get("kind")


def test_brute_force_check_reports_disagreements(tiny: WorldResult) -> None:
    record, entities, initial = fixture_inputs(tiny.definition)
    numeric = fixture_initial_numeric(tiny.definition)
    fixture = generate_fixture(
        "probe",
        "a probe",
        record,
        entities,
        initial,
        3,
        3,
        initial_numeric=numeric,
        places=fixture_places(tiny.definition),
        initial_pairs=fixture_initial_pairs(tiny.definition),
        initial_places=fixture_initial_places(tiny.definition),
    )
    broken = json.loads(json.dumps(fixture))
    first = next(k for k, v in broken["steps"][0]["legal"].items() if v)
    broken["steps"][0]["legal"][first] = []
    with pytest.raises(FixtureError, match="brute-force legal bindings"):
        check_fixture_brute(broken)
    broken = json.loads(json.dumps(fixture))
    entity = broken["entities"][0]["label"]
    fluents = broken["steps"][0]["state"][entity]
    broken["steps"][0]["state"][entity] = [] if fluents else ["BOOLFL.1"]
    with pytest.raises(FixtureError, match="brute-force state"):
        check_fixture_brute(broken)
    illegal = generate_fixture(
        "probe",
        "a probe",
        record,
        entities,
        initial,
        3,
        3,
        error="illegal",
        initial_numeric=numeric,
        places=fixture_places(tiny.definition),
        initial_pairs=fixture_initial_pairs(tiny.definition),
        initial_places=fixture_initial_places(tiny.definition),
    )
    wrong = json.loads(json.dumps(illegal))
    wrong["error"]["kind"] = "interference"
    with pytest.raises(FixtureError, match="finds illegal"):
        check_fixture_brute(wrong)
    broken = json.loads(json.dumps(fixture))
    entity = broken["entities"][0]["label"]
    broken["steps"][0]["numeric"][entity]["NUMFL.1"] += 0.001
    with pytest.raises(FixtureError, match="brute-force numeric values"):
        check_fixture_brute(broken)


def test_hand_fixtures_are_what_the_hand_world_script_writes() -> None:
    """The committed hand fixtures are the files ``tests/world/hand_world.py`` assembles from
    the hand world and the hand-typed cases."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("hand_world", Path("tests/world/hand_world.py"))
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    fixtures = module.hand_fixtures()
    assert len(fixtures) == len(list(FIXTURES_DIR.glob("hand_*.json")))
    for fixture in fixtures:
        path = FIXTURES_DIR / f"{fixture['name']}.json"
        assert (
            path.read_text(encoding="utf-8") == to_json(fixture, indent=1, sort_keys=False) + "\n"
        ), path


def test_generated_fixtures_are_reproducible(tiny: WorldResult) -> None:
    """Regenerating the tiny world's fixtures gives the committed files byte for byte."""
    for fixture in world_fixtures(tiny.definition, "tiny"):
        path = FIXTURES_DIR / f"{fixture['name']}.json"
        assert (
            path.read_text(encoding="utf-8") == to_json(fixture, indent=1, sort_keys=False) + "\n"
        ), path


def test_generated_fixtures_record_the_tiny_world_identity(tiny: WorldResult) -> None:
    for path in fixture_paths(FIXTURES_DIR):
        # the tiny_full fixtures of stage d2 record their own world's identity
        if path.stem.startswith("tiny_") and not path.stem.startswith("tiny_full_"):
            assert read_fixture(path)["rule_set_id"] == tiny.rule_set_id


def test_brute_force_reads_truth_tables_only(tiny: WorldResult) -> None:
    record, entities, initial = fixture_inputs(tiny.definition)
    record = json.loads(json.dumps(record))
    record["layers"] = []
    brute = BruteForce(record, entities, fixture_places(tiny.definition) or ())
    state = {e: frozenset(initial[e]) for e in brute.entity_labels}
    numeric = fixture_initial_numeric(tiny.definition)
    pairs = brute.pairs_from_record(
        fixture_initial_pairs(tiny.definition) or [], fixture_initial_places(tiny.definition)
    )
    derived = brute.derived_record(state, numeric, pairs)
    assert set(derived) == set(brute.entity_labels)
    legal = brute.legal_record(state, numeric, pairs)
    assert set(legal) == set(brute.performable())
    for label, bindings in legal.items():
        for binding in bindings:
            assert brute.legal(BruteEvent(label, binding), state, numeric, pairs)


def test_check_fixture_reports_disagreements(tiny: WorldResult) -> None:
    record, entities, initial = fixture_inputs(tiny.definition)
    numeric = fixture_initial_numeric(tiny.definition)
    fixture = generate_fixture(
        "probe",
        "a probe",
        record,
        entities,
        initial,
        1,
        3,
        initial_numeric=numeric,
        places=fixture_places(tiny.definition),
        initial_pairs=fixture_initial_pairs(tiny.definition),
        initial_places=fixture_initial_places(tiny.definition),
    )
    check_fixture(fixture)
    broken = json.loads(json.dumps(fixture))
    broken["rule_set_id"] = "0" * 64
    with pytest.raises(FixtureError, match="hashes to"):
        check_fixture(broken)
    broken = json.loads(json.dumps(fixture))
    first = next(k for k, v in broken["steps"][0]["legal"].items() if v)
    broken["steps"][0]["legal"][first] = []
    with pytest.raises(FixtureError, match="legal bindings"):
        check_fixture(broken)
    broken = json.loads(json.dumps(fixture))
    entity = broken["entities"][0]["label"]
    fluents = broken["steps"][0]["state"][entity]
    broken["steps"][0]["state"][entity] = [] if fluents else ["BOOLFL.1"]
    with pytest.raises(FixtureError, match="state after the step"):
        check_fixture(broken)
    broken = json.loads(json.dumps(fixture))
    broken["error"] = {"step": 3, "kind": "illegal"}
    del broken["steps"][2]["state"]
    with pytest.raises(FixtureError, match="raised no error"):
        check_fixture(broken)
    broken = json.loads(json.dumps(fixture))
    entity = broken["entities"][0]["label"]
    broken["steps"][0]["numeric"][entity]["NUMFL.1"] += 0.001
    with pytest.raises(FixtureError, match="numeric values after the step"):
        check_fixture(broken)


def test_error_fixtures_need_the_right_kind(tiny: WorldResult) -> None:
    record, entities, initial = fixture_inputs(tiny.definition)
    numeric = fixture_initial_numeric(tiny.definition)
    fixture = generate_fixture(
        "probe",
        "a probe",
        record,
        entities,
        initial,
        2,
        4,
        error="illegal",
        initial_numeric=numeric,
        places=fixture_places(tiny.definition),
        initial_pairs=fixture_initial_pairs(tiny.definition),
        initial_places=fixture_initial_places(tiny.definition),
    )
    assert fixture["error"] == {"step": 4, "kind": "illegal"}
    assert "state" not in fixture["steps"][-1]
    check_fixture(fixture)
    wrong = json.loads(json.dumps(fixture))
    wrong["error"]["kind"] = "interference"
    with pytest.raises(FixtureError, match="expects interference"):
        check_fixture(wrong)


def test_check_fixtures_command(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["check-fixtures"]) == 0
    out = capsys.readouterr().out
    assert f"{len(fixture_paths(FIXTURES_DIR))} fixtures passed" in out
    assert main(["check-fixtures", str(tmp_path)]) == 1
    assert "no fixture found" in capsys.readouterr().err
    paths = check_fixtures(FIXTURES_DIR)
    assert len(paths) == len(fixture_paths(FIXTURES_DIR))


def test_make_fixtures_command(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "fixtures"
    assert (
        main(
            [
                "make-fixtures",
                "data/world/tiny.yaml",
                "--out",
                str(out),
                "--count",
                "1",
                "--steps",
                "2",
            ]
        )
        == 0
    )
    names = sorted(p.name for p in out.glob("*.json"))
    assert names == ["tiny_illegal.json", "tiny_interference.json", "tiny_seed1.json"]
    assert main(["check-fixtures", str(out)]) == 0
    assert "3 fixtures passed" in capsys.readouterr().out
