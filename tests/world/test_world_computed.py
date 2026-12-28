"""Stage d2 of phase (d): computed facts, the backward functional profile, the reachability
analysis, and the role analysis (``docs/specs/WORLD_PHASE_D.md``, "Computed facts", "Declared
profiles", "The reachability analysis and the depth measure", "The role analysis").

Since stage d7b ``data/world/tiny.yaml`` carries the stage's settings (until then the held-apart
``tiny_full.yaml`` did, the pattern of Jon's ruling WM.63, so that the tiny and default corpora
kept running on their own worlds). The module's world is the tiny world with the attachment
quota of stage d5b off (``no_attachment``), under which the draws these tests were written
against hold. The identity of every world with a feature off is checked against the snapshot's
baselines in ``test_world_off_settings.py``; here the tiny world with the phase (d) settings off
is compared with the baseline of the tag ``pre-d7``.

Acceptance: ``legal`` and ``derive`` agree with the brute-force evaluator in 1,000 random states
of the world; no fact that the statistics episodes or a breadth-first search of the world's
reachable states reach is judged impossible by the analysis, and none is reached before its
depth; the rules of WM.70, WM.75 (2), and WM.76 (3) give the same results through the analysis as
the rules of phase (c) gave; and the hand fixtures ``hand_45`` to ``hand_48`` and the ``tiny``
fixtures pass both evaluators (``test_world_fixtures.py``).
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
import yaml
from world_support import mapping_phase_d_off

from semantic_world.figures import SNAPSHOT_FILE, load_snapshot
from semantic_world.taxonomy.config import ConfigError
from semantic_world.world.computed import (
    CHAIN,
    PARTNER_RELATED_TO,
    PARTNER_WITH,
    PARTNERS_RELATED,
    ComputedFact,
    fact_from_label,
)
from semantic_world.world.config import config_from_mapping, load_config
from semantic_world.world.definition import RuntimeDefinition, load_definition
from semantic_world.world.dynamics import COMPUTED_CHAIN, COMPUTED_KINDS, PAIR_SOMEOF, PairLiteral
from semantic_world.world.episodes import (
    STATS_STREAM,
    EpisodeGenerator,
    EpisodeSettings,
    Relatedness,
)
from semantic_world.world.errors import DefinitionError, WorldError
from semantic_world.world.event_types import dead_boolean_values
from semantic_world.world.fixtures import (
    FIXTURES_DIR,
    BruteForce,
    fixture_inputs,
    fixture_places,
    read_fixture,
    world_fixtures,
)
from semantic_world.world.generate import WorldResult, define
from semantic_world.world.history import replay
from semantic_world.world.identity import to_json
from semantic_world.world.pair_fluents import PairFluent, draw_initial_pairs, profile_violations
from semantic_world.world.planning_graph import (
    COMPUTED_FACT,
    DEPENDENCIES_FILE,
    FACT_KINDS,
    FLUENT_FACT,
    NEVER_ABLE_FILE,
    NUMERIC_FACT,
    PAIR_FACT,
    REACHABILITY_FILE,
    REACHABILITY_INDIVIDUAL_FILE,
    SOME_FACT,
    SOMEOF_FACT,
    Reachability,
)
from semantic_world.world.reachability import analyze
from semantic_world.world.roles import (
    BOTH,
    CHARACTERS,
    NEITHER,
    PATIENT,
    ROLES_FILE,
    THEME,
    role_rows,
)
from semantic_world.world.runtime import (
    Event,
    State,
    able_table,
    apply,
    computed_literal_holds,
    derive,
    initial_state,
    legal_bindings,
    place_able_table,
)
from semantic_world.world.streams import STREAM_NAMES, WorldStreams

DATA = Path("data/world")
RANDOM_STATES = 1000
WALK_EPISODES = 200
"""The statistics episodes of the module's world that the reachability check walks."""
SEARCH_LAYERS = 2
SEARCH_STATES = 3000
"""The breadth-first search of the module's world's reachable states: every legal event from
every state of a layer, for this many layers or until this many states are known."""
PHASE_D_OFF = {
    "taxonomy": {"config": "data/taxonomy/tiny_relations.yaml"},
    "event_types": {"preconditions": {"computed_share": 0}, "effects": {"computed_share": 0}},
    "pair_fluents": {
        "backward_functional_rate": 0,
        "with_share": 0,
        "links": {"scope_share": 0, "inclusions": 0, "exclusions": 0},
        "carry": {"conditional_share": 0},
    },
    "places": {"space": None},
    "parts": {
        "requirement_rules": 0,
        "attachment": 0,
        "arrangement_rules": 0,
        "arrangement_preconditions": 0,
    },
}
"""The three settings of stage d2 off, stage d3a's links, stage d3b's carrying, stage d4's
space, and stage d5's parts (the taxonomy without rich kinds of part, and the quotas at 0): the
world of stage d1."""
HEAVY_SETTINGS: dict[str, Any] = {
    "event_types": {"preconditions": {"computed_share": 1.0}},
    "pair_fluents": {
        "symmetry": {"symmetric": 0, "asymmetric": 0, "general": 1},
        "functional_rate": 0,
        "backward_functional_rate": 1.0,
        "with_share": 1.0,
    },
    # the quotas of stage d5b off: with every pair fluent general the attachment quota would
    # set one profile and the arrangement quota would replace rule inputs of its own, which
    # these tests of the stage d2 draws keep apart
    "parts": {"attachment": 0, "arrangement_rules": 0, "arrangement_preconditions": 0},
}
"""The tiny world with every stage d2 draw forced (the ``heavy`` fixture), and the quotas of
stage d5b off."""


# ---------------------------------------------------------------------------------------------
# Worlds and helpers
# ---------------------------------------------------------------------------------------------


def _mapping(name: str) -> dict[str, Any]:
    return yaml.safe_load((DATA / f"{name}.yaml").read_text(encoding="utf-8"))


def _deep_update(data: dict[str, Any], changes: dict[str, Any]) -> dict[str, Any]:
    for key, value in changes.items():
        if isinstance(value, dict) and isinstance(data.get(key), dict):
            _deep_update(data[key], value)
        else:
            data[key] = value
    return data


ATTACHMENT_OFF = {
    "parts": {"attachment": 0, "arrangement_rules": 0, "arrangement_preconditions": 0}
}
"""Since the stage d5b follow-up (WM.144) the attachment quota takes one of ``tiny``'s two
symmetric pair fluents between entities and makes it asymmetric, functional, and carrying always,
which changes the draws these tests of an earlier stage were written against (its moves carry,
and the arrangement quotas read it). The module's tiny full worlds are the world with the
attachment off; ``test_world_attachment.py`` tests ``tiny`` itself, and the tests of the
committed fixtures below read the real world."""


def _world(name: str, *settings: dict[str, Any]) -> WorldResult:
    data = _mapping(name)
    if name == "tiny":
        _deep_update(data, json.loads(json.dumps(ATTACHMENT_OFF)))
    for setting in settings:
        _deep_update(data, json.loads(json.dumps(setting)))
    return define(config_from_mapping(data, source=str(DATA / f"{name}.yaml")))


@pytest.fixture(scope="module")
def no_attachment() -> WorldResult:
    return _world("tiny")


@pytest.fixture(scope="module")
def tiny() -> WorldResult:
    return define(load_config(DATA / "tiny.yaml"))


@pytest.fixture(scope="module")
def heavy() -> WorldResult:
    """The tiny world with every stage d2 draw forced: every drawn precondition literal is replaced
    by a computed literal where one can be, every pair fluent between entities is drawn general
    and not functional, so that each is backward functional at the rate 1.0, and every derived
    rule gets a form-2 literal where one can be read (``with_share`` 1.0)."""
    return _world("tiny", HEAVY_SETTINGS)


@pytest.fixture(scope="module")
def runtime(no_attachment: WorldResult) -> RuntimeDefinition:
    return no_attachment.definition.runtime()


@pytest.fixture(scope="module")
def brute(no_attachment: WorldResult) -> BruteForce:
    record, entities, _ = fixture_inputs(no_attachment.definition)
    return BruteForce(record, entities, fixture_places(no_attachment.definition) or ())


def _performable(definition: RuntimeDefinition) -> list[str]:
    return [et.label for et in definition.event_types if et.performable]


def _all_effects(definition: RuntimeDefinition) -> list:
    return [e for et in definition.event_types if et.performable for e in et.effects]


def _computed_literals(definition: RuntimeDefinition) -> list[tuple[str, str, PairLiteral]]:
    """Every computed literal of the preconditions (``precondition``) and the conditions
    (``condition``) with its event type."""
    found = []
    for et in definition.event_types:
        if not et.performable:
            continue
        for lit in et.precondition:
            if isinstance(lit, PairLiteral) and lit.kind in COMPUTED_KINDS:
                found.append((et.label, "precondition", lit))
        for effect in et.effects:
            for lit in effect.condition:
                if isinstance(lit, PairLiteral) and lit.kind in COMPUTED_KINDS:
                    found.append((et.label, "condition", lit))
    return found


def _random_state(definition: RuntimeDefinition, rng: np.random.Generator) -> State:
    shape = (definition.entity_count, len(definition.base_fluents))
    values = rng.integers(0, 2, size=shape, dtype=np.uint8)
    low, high = definition.range_bounds
    numeric = rng.uniform(
        low, high, size=(definition.entity_count, len(definition.numeric_fluents))
    )
    pairs = []
    for fluent in definition.pair_fluents:
        if fluent.total:
            matrix = np.zeros((shape[0], definition.place_count), dtype=bool)
            matrix[np.arange(shape[0]), rng.integers(0, definition.place_count, size=shape[0])] = (
                True
            )
            pairs.append(matrix)
            continue
        rate = float(rng.choice([0.0, 0.1, 0.3, 0.6]))
        pairs.append(
            draw_initial_pairs(dataclasses.replace(fluent, initial_rate=rate), shape[0], rng)
        )
    return State(values, numeric, tuple(pairs))


def _brute_state(definition: RuntimeDefinition, state: State) -> dict[str, frozenset[str]]:
    return {
        label: frozenset(f for j, f in enumerate(definition.base_fluents) if state.values[i, j])
        for i, label in enumerate(definition.entity_labels)
    }


def _brute_numeric(definition: RuntimeDefinition, state: State) -> dict[str, dict[str, float]]:
    return {
        label: {f: float(state.numeric[i, j]) for j, f in enumerate(definition.numeric_fluents)}
        for i, label in enumerate(definition.entity_labels)
    }


def _brute_pairs(definition: RuntimeDefinition, state: State) -> dict[str, frozenset]:
    labels = definition.entity_labels
    return {
        fluent.label: frozenset(
            (labels[int(i)], (definition.place_labels if fluent.total else labels)[int(j)])
            for i, j in zip(*np.nonzero(matrix), strict=True)
        )
        for fluent, matrix in zip(definition.pair_fluents, state.pairs, strict=True)
    }


# ---------------------------------------------------------------------------------------------
# Streams, settings, and the identity with the features off
# ---------------------------------------------------------------------------------------------


def test_the_two_streams_come_after_every_existing_stream(
    no_attachment: WorldResult,
) -> None:
    # stage d3a added world:links after them, stage d3b world:carry and
    # world:computed_conditions, stage d4 world:coordinates, stage d5 world:part_quota, and
    # stage d6 world:acyclic
    assert STREAM_NAMES[-9:-6] == ("pair_fluents_d", "computed", "with_rules")
    assert list(WorldStreams(1).seeds())[-9:-6] == [
        "world:pair_fluents_d",
        "world:computed",
        "world:with_rules",
    ]
    assert "world:pair_fluents_d" in no_attachment.stream_seeds
    assert "world:computed" in no_attachment.stream_seeds


def test_the_defaults_are_the_specifications_and_the_example_worlds_turn_them_off() -> None:
    """Since stage d7b (WM.161, WM.162) the code's defaults are the specification's, and the
    tiny and default worlds list them; the example worlds of the earlier stages write the
    values of before (0), so that they stay the worlds of their stages. The level of the
    reachability analysis keeps the code default ``symbol``: the tiny and default worlds set
    ``individual`` as a measurement (WM.111)."""
    defaults = config_from_mapping({}, source="<test>")
    assert defaults.event_types.preconditions.computed_share == 0.1
    assert defaults.pair_fluents.backward_functional_rate == 0.25
    assert defaults.pair_fluents.with_share == 1.0
    assert defaults.analysis.reachability == "symbol" and not defaults.analysis.by_individual
    for name in ("tiny_pairs", "tiny_place_chain", "tiny_carry", "tiny_assembly"):
        listed = load_config(DATA / f"{name}.yaml")
        assert listed.event_types.preconditions.computed_share == 0
        assert listed.pair_fluents.backward_functional_rate == 0
        assert listed.pair_fluents.with_share == 0
    for name in ("tiny", "default"):
        full = load_config(DATA / f"{name}.yaml")
        assert full.event_types.preconditions.computed_share == 0.1
        assert full.pair_fluents.backward_functional_rate == 0.25
        assert full.pair_fluents.with_share == 1.0
        assert full.analysis.reachability == "individual"
        assert full.resolved()["analysis"] == {"reachability": "individual"}
    with pytest.raises(ConfigError, match="reachability"):
        config_from_mapping({"analysis": {"reachability": "everything"}}, source="<test>")
    individual = config_from_mapping({"analysis": {"reachability": "individual"}}, source="<test>")
    assert individual.analysis.by_individual


def test_with_the_features_off_the_tiny_world_is_the_world_of_stage_d1(tiny: WorldResult) -> None:
    """The three settings draw from streams created after every other stream, so with them off
    the world is the world of stage d1, whose identity the snapshot keeps as the baseline
    ``phase_d_off`` (every phase (d) setting off), checked against the tag ``pre-d7`` at stage
    d7b and by ``test_world_off_settings.py`` since; the records differ from the real tiny
    world's in the phase (d) symbols and literals alone."""
    off = define(config_from_mapping(mapping_phase_d_off("tiny"), source="<test>"))
    snapshot = load_snapshot(SNAPSHOT_FILE)
    assert off.rule_set_id == snapshot["baselines"]["phase_d_off"]["tiny"]["rule_set_id"]
    assert off.rule_set_id != tiny.rule_set_id

    # the same entities, apart from the part properties and counts of the parts-less taxonomy
    # and the initial places, which the carry invariant moves (stage d3b: an entity carried
    # always starts at its carrier's place)
    def plain(rows: list[dict]) -> list[dict]:
        return [
            {
                k: v
                for k, v in row.items()
                if ".PARTPROPERTY." not in k
                and not k.startswith("COUNT.")
                and not k.startswith("PAIRFL.")
            }
            for row in rows
        ]

    assert plain(fixture_inputs(off.definition)[1]) == plain(fixture_inputs(tiny.definition)[1])
    assert not any(f.backward_functional for f in off.definition.pair_fluents)
    # the analyses run on it all the same
    assert off.reachability is not None and off.roles
    assert "computed" in off.stats and off.stats["computed"]["literals"]["rule_inputs"] == 0


def test_two_definitions_of_tiny_full_are_the_same(no_attachment: WorldResult) -> None:
    again = _world("tiny")
    assert again.rule_set_id == no_attachment.rule_set_id
    assert again.definition.record() == no_attachment.definition.record()
    assert again.stats == no_attachment.stats


# ---------------------------------------------------------------------------------------------
# Computed facts: declared, read, generated
# ---------------------------------------------------------------------------------------------


def test_tiny_full_declares_the_computed_facts_its_literals_read(
    no_attachment: WorldResult, runtime: RuntimeDefinition, tmp_path: Path
) -> None:
    facts = {fact.label: fact for fact in runtime.computed}
    same = {
        label
        for label, fact in facts.items()
        if fact.form == PARTNERS_RELATED and not fact.relation
    }
    assert same == {f"SAME.{f.label}" for f in runtime.pair_fluents if f.functional}
    others = set(facts) - same
    assert others, "no_attachment reads no computed fact of forms 1 to 3"
    read: set[str] = set()
    for _, _, lit in _computed_literals(runtime):
        assert lit.fact in facts and facts[lit.fact].pair_fluent == lit.pair_fluent
        read.add(lit.fact)
    for rule in no_attachment.fluents.rules:
        for key in getattr(rule, "inputs", ()):
            if isinstance(key, str) and key in facts:
                read.add(key)
    for literal in no_attachment.definition.record()["literals"]:
        if literal.get("kind") in COMPUTED_KINDS:
            assert literal["fact"] in others and literal["role"] is None
            read.add(literal["fact"])
    assert read == others, "a declared fact of forms 1 to 3 that nothing reads, or the reverse"
    # every declared fact is what its label says, and the record round-trips through the loader
    record = no_attachment.definition.record()
    symbols = [s for s in record["symbols"] if s["kind"] == "computed"]
    assert [s["label"] for s in symbols] == list(facts)
    for symbol in symbols:
        assert ComputedFact.from_record(symbol) == facts[symbol["label"]]
        assert facts[symbol["label"]].symbol_record() == symbol
        assert set(symbol) == {
            "label", "kind", "derived", "fluent", "arity", "signature", "symmetry",
            "functional", "total", "rule",
        }  # fmt: skip
    folder = no_attachment.write(tmp_path / "tiny")
    loaded = load_definition(folder)
    assert loaded.computed == runtime.computed
    # the stats describe the same facts and literals
    block = no_attachment.stats["computed"]
    assert block["facts"]["count"] == len(facts) and block["facts"]["same"] == len(same)
    # SAME is a form-1 fact and is counted under partners_related
    assert sum(block["facts"]["by_form"].values()) == len(facts)
    # stage d6 counts the chain facts too (the attachment's CHAIN.PAIRFL.k, test_world_chains.py)
    assert block["facts"]["by_form"] == {
        PARTNERS_RELATED: sum(1 for f in facts.values() if f.form == PARTNERS_RELATED),
        PARTNER_WITH: sum(1 for f in facts.values() if f.form == PARTNER_WITH),
        PARTNER_RELATED_TO: sum(1 for f in facts.values() if f.form == PARTNER_RELATED_TO),
        CHAIN: sum(1 for f in facts.values() if f.form == CHAIN),
    }
    literals = _computed_literals(runtime)
    for where in ("preconditions", "conditions"):
        assert sum(block["literals"][where].values()) == sum(
            1 for _, place, _ in literals if place == where[:-1]
        )
    assert block["literals"]["rule_inputs"] == sum(
        1 for literal in record["literals"] if literal.get("kind") in COMPUTED_KINDS
    )
    # the chain (stage d6) is never drawn, so it has no replacement count
    assert block["replacements"]["precondition_replacements"] == sum(
        block["replacements"][f"replacements_{kind}"]
        for kind in COMPUTED_KINDS
        if kind != COMPUTED_CHAIN
    )


def test_computed_literals_are_drawn_where_the_roles_can_fill_a_fact(heavy: WorldResult) -> None:
    runtime = heavy.definition.runtime()
    literals = _computed_literals(runtime)
    assert literals, "with computed_share 1.0 no computed literal was drawn"
    forms = set()
    for label, _, lit in literals:
        et = runtime.event_type(label)
        fact = runtime.computed_fact(lit.fact)
        forms.add(fact.form)
        # the argument sorts are the fact's signature
        roles = (lit.first,) if lit.second is None else (lit.first, lit.second)
        assert tuple(et.sort_of(role) for role in roles) == fact.signature, (label, lit.key)
        assert lit.pair_fluent == fact.pair_fluent
        # a form-1 fact reads a functional pair fluent; forms 2 and 3 have a direction; a chain
        # fact (form 4, stage d6) reads an acyclic pair fluent and has none
        if fact.form == PARTNERS_RELATED:
            assert runtime.pair_fluent(fact.pair_fluent).functional
        elif fact.form == COMPUTED_CHAIN:
            assert runtime.pair_fluent(fact.pair_fluent).acyclic and fact.direction is None
        else:
            assert fact.direction in ("forward", "backward")
        assert lit.backward == (fact.direction == "backward")
    # every fact a literal names is declared, and the stats count the literals
    assert {lit.fact for _, _, lit in literals} <= {f.label for f in runtime.computed}
    # the stats count the literals of the leaves and the place event types (a literal drawn
    # at a category event type is inherited by its leaves, so replacements and literals differ)
    block = heavy.stats["computed"]
    assert sum(block["literals"]["preconditions"].values()) == len(
        [1 for _, place, _ in literals if place == "precondition"]
    )
    assert block["replacements"]["precondition_replacements"] > 0
    assert block["literals"]["rule_inputs"] > 0, "with_share 1 drew no form-2 rule input"
    assert block["rule_replacements"]["replaced"] == block["literals"]["rule_inputs"]


def test_a_derived_fluent_over_a_form_2_literal_follows_the_partners(heavy: WorldResult) -> None:
    """A rule that reads ``SOME.PAIRFL.k.WITH.F`` of its own entity is true exactly when the
    runtime's computed literal is, in random states."""
    runtime = heavy.definition.runtime()
    record = heavy.definition.record()
    inputs = {
        literal["index"]: literal
        for literal in record["literals"]
        if literal.get("kind") in COMPUTED_KINDS
    }
    assert inputs
    rules = [
        rule
        for rule in record["rules"]
        if rule["scope"] == "entity" and set(rule["inputs"]) & set(inputs)
    ]
    assert rules
    rng = np.random.default_rng(20261220)
    entities = np.arange(runtime.entity_count)[:, None]
    for _ in range(50):
        state = _random_state(runtime, rng)
        derived = derive(runtime, state).true_fluents(runtime)
        for rule in rules:
            if len(rule["inputs"]) != 1:
                continue  # a rule over one computed literal alone is read off directly
            literal = inputs[rule["inputs"][0]]
            lit = PairLiteral.from_record({**literal, "role": "agent", "value": True})
            holds = computed_literal_holds(runtime, state, lit, ("agent",), entities)
            table = rule["truth_table"]
            expected = {
                runtime.entity_labels[i] for i in range(runtime.entity_count)
                if table[int(holds[i])] == "1"
            }  # fmt: skip
            assert {e for e, fl in derived.items() if rule["output"] in fl} == expected


# ---------------------------------------------------------------------------------------------
# The backward functional profile (WM.80)
# ---------------------------------------------------------------------------------------------


def test_backward_functional_is_drawn_at_the_rate_and_compiled(
    no_attachment: WorldResult, heavy: WorldResult
) -> None:
    # at the rate 0.25 of the tiny world both pair fluents are symmetric, so none can be; at the
    # rate 1.0 every pair fluent that is not symmetric is
    assert not any(f.backward_functional for f in no_attachment.definition.pair_fluents)
    for symbol in no_attachment.definition.record()["symbols"]:
        assert "backward_functional" not in symbol
    runtime = heavy.definition.runtime()
    first = runtime.pair_fluent("PAIRFL.1")
    assert first.symmetry == "general" and first.backward_functional and not first.total
    for fluent in runtime.pair_fluents:
        assert fluent.backward_functional == (not fluent.symmetric and not fluent.total)
    symbol = next(s for s in heavy.definition.record()["symbols"] if s["label"] == "PAIRFL.1")
    keys = list(symbol)
    assert symbol["backward_functional"] is True
    assert keys.index("backward_functional") == keys.index("functional") + 1
    # between it and total stand only the keys of stages d3b to d6, written when they apply
    between = keys[keys.index("backward_functional") + 1 : keys.index("total")]
    assert set(between) <= {"carry", "attachment", "acyclic"}
    # every add on a backward functional fluent carries the compiled literal
    # NOT SOMEOF.PAIRFL.k(second), origin profile (hand_46 and the event-file test below
    # exercise the literal where the draws of this world leave no add)
    backward = {f.label for f in runtime.pair_fluents if f.backward_functional}
    adds = 0
    for et in runtime.event_types:
        if not et.performable:
            continue
        for effect in et.effects:
            if effect.pair and effect.fluent in backward and effect.value is True:
                adds += 1
                compiled = [
                    lit
                    for lit in et.precondition
                    if isinstance(lit, PairLiteral)
                    and lit.kind == PAIR_SOMEOF
                    and lit.pair_fluent == effect.fluent
                    and lit.first == effect.second
                    and lit.value is False
                ]
                assert compiled and all(lit.origin == "profile" for lit in compiled), et.label
    compiled = heavy.stats["pair_fluents"]["compiled_literals"]
    assert compiled["by_origin"].get("profile", 0) >= adds


def test_the_backward_functional_profile_is_kept_and_checked() -> None:
    fluent = PairFluent("PAIRFL.1", 0, "general", False, 0.9, signature=("entity", "entity"),
                        backward_functional=True)  # fmt: skip
    rng = np.random.default_rng(7)
    for _ in range(20):
        matrix = draw_initial_pairs(fluent, 12, rng)
        assert (matrix.sum(axis=0) <= 1).all() and not np.diag(matrix).any()
        assert profile_violations(fluent, matrix) == []
    broken = np.zeros((3, 3), dtype=bool)
    broken[0, 2] = broken[1, 2] = True
    [message] = profile_violations(fluent, broken)
    assert "backward functional" in message and "column" in message
    assert profile_violations(dataclasses.replace(fluent, backward_functional=False), broken) == []
    with pytest.raises(WorldError, match="symmetric pair fluent is backward functional"):
        PairFluent("PAIRFL.1", 0, "symmetric", False, 0.0, signature=("entity", "entity"),
                   backward_functional=True)  # fmt: skip
    assert fluent.symbol_record()["backward_functional"] is True
    assert (
        "backward_functional"
        not in dataclasses.replace(fluent, backward_functional=False).symbol_record()
    )
    loaded = PairFluent.from_record(fluent.symbol_record())
    assert dataclasses.replace(loaded, index=fluent.index) == fluent


# ---------------------------------------------------------------------------------------------
# Explicit event files
# ---------------------------------------------------------------------------------------------

BASE_PAIRS = {
    "PAIRFL.1": {"symmetry": "symmetric", "functional": False, "initial_rate": 0.2},
    "PAIRFL.2": {"symmetry": "general", "functional": False, "initial_rate": 0.1},
    "PAIRFL.3": {"symmetry": "general", "functional": True, "initial_rate": 0.2},
}
EVENT_FILE = {
    "pair_fluents": BASE_PAIRS,
    "computed": ["SOMEOF.PAIRFL.2.WITH.PROPERTY.1"],
    "event_types": {
        "EVENTTYPE1.1": {
            "requirement": "TRUE",
            "precondition": "SOME.PAIRFL.1.WITH.PROPERTY.1(agent)",
            "effects": ["agent.BOOLFL.1 := 1"],
        },
        "EVENTTYPE2.1.1": {
            "requirement": "TRUE",
            "precondition": "PARTNERS.PAIRFL.3.HIGHER.SCALARDIM.1(agent, patient)",
            "effects": ["patient.BOOLFL.1 := 0"],
        },
        "EVENTTYPE2.1.2": {
            "requirement": "TRUE",
            "precondition": "NOT PAIRFL.3(agent, patient)",
            "effects": [
                "PAIRFL.3(agent, patient) := 1",
                "when VIA.PAIRFL.2.LOWER.SCALARDIM.1(agent, patient) then patient.BOOLFL.2 := 1",
            ],
        },
    },
}


def _file_world(tmp_path: Path, data: dict[str, Any], **pair_fluents: Any) -> WorldResult:
    path = tmp_path / "events.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    world = _mapping("tiny")
    world["event_types"]["event_file"] = str(path)
    world["pair_fluents"]["count"] = len(data["pair_fluents"])
    # the stage d2 tests read the compiled literals of the profiles alone: no links (d3a)
    world["pair_fluents"]["links"] = {"scope_share": 0, "inclusions": 0, "exclusions": 0}
    world["pair_fluents"].update(pair_fluents)
    return define(config_from_mapping(world, source=str(DATA / "tiny.yaml")))


def test_an_event_file_declares_and_reads_computed_facts(tmp_path: Path) -> None:
    result = _file_world(tmp_path, EVENT_FILE)
    runtime = result.definition.runtime()
    labels = [fact.label for fact in runtime.computed]
    for label in (
        "SOME.PAIRFL.1.WITH.PROPERTY.1",
        "SOMEOF.PAIRFL.2.WITH.PROPERTY.1",
        "PARTNERS.PAIRFL.3.HIGHER.SCALARDIM.1",
        "VIA.PAIRFL.2.LOWER.SCALARDIM.1",
        "SAME.PAIRFL.3",
    ):
        assert label in labels, label
    assert runtime.event_type("EVENTTYPE1.1").precondition[0].text == (
        "SOME.PAIRFL.1.WITH.PROPERTY.1(agent)"
    )
    mount = runtime.event_type("EVENTTYPE2.1.2")
    assert any(
        isinstance(lit, PairLiteral) and lit.kind == "via"
        for effect in mount.effects
        for lit in effect.condition
    )
    via = runtime.computed_fact("VIA.PAIRFL.2.LOWER.SCALARDIM.1")
    assert via.form == PARTNER_RELATED_TO and via.direction == "forward"
    assert via.signature == ("entity", "entity") and via.symmetry == "general"
    partners = runtime.computed_fact("PARTNERS.PAIRFL.3.HIGHER.SCALARDIM.1")
    assert partners.symmetry == "asymmetric" and partners.relation == "HIGHER.SCALARDIM.1"
    backward = runtime.computed_fact("SOMEOF.PAIRFL.2.WITH.PROPERTY.1")
    assert backward.direction == "backward" and backward.feature == "PROPERTY.1"
    # the runtime and the brute-force evaluator agree on them
    record, entities, _ = fixture_inputs(result.definition)
    brute = BruteForce(record, entities, fixture_places(result.definition) or ())
    rng = np.random.default_rng(20261220)
    seen = {label: 0 for label in ("EVENTTYPE1.1", "EVENTTYPE2.1.1", "EVENTTYPE2.1.2")}
    for _ in range(200):
        state = _random_state(runtime, rng)
        brute_state = _brute_state(runtime, state)
        numeric = _brute_numeric(runtime, state)
        pairs = _brute_pairs(runtime, state)
        for label in seen:
            got = [
                Event(label, b).binding_labels(runtime)
                for b in legal_bindings(runtime, state, label)
            ]
            assert got == brute.legal_bindings(label, brute_state, None, numeric, pairs), label
            seen[label] += bool(got)
    assert all(seen.values()), seen


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"computed": ["SOME.PAIRFL.1.WITH.PROPERTY.99"]}, "PROPERTY.99"),
        ({"computed": ["SOME.PAIRFL.1.WITH.PLACEPROPERTY.1"]}, "PLACEPROPERTY.1"),
        ({"computed": ["PARTNERS.PAIRFL.2.LOWER.SCALARDIM.1"]}, "functional"),
        ({"computed": ["VIA.PAIRFL.1.LOWER.PLACESCALARDIM.1"]}, "PLACESCALARDIM.1"),
        ({"computed": ["VIA.PAIRFL.1.NEAR.SCALARDIM.1"]}, "not a static relation"),
        # stage d6: a chain fact needs an acyclic pair fluent, and PAIRFL.1 is not one
        ({"computed": ["CHAIN.PAIRFL.1"]}, "acyclic"),
        (
            {
                "pair_fluents": {
                    **BASE_PAIRS,
                    "PAIRFL.1": {**BASE_PAIRS["PAIRFL.1"], "backward_functional": True},
                }
            },
            "backward_functional",
        ),
    ],
)
def test_an_event_file_with_a_broken_computed_fact_is_refused(
    tmp_path: Path, change: dict[str, Any], message: str
) -> None:
    data = json.loads(json.dumps(EVENT_FILE))
    data.update(change)
    with pytest.raises((WorldError, DefinitionError, ConfigError), match=message):
        _file_world(tmp_path, data)


def test_an_event_file_may_make_a_pair_fluent_backward_functional(tmp_path: Path) -> None:
    data = json.loads(json.dumps(EVENT_FILE))
    data["pair_fluents"]["PAIRFL.2"]["backward_functional"] = True
    data["event_types"]["EVENTTYPE2.2.1"] = {
        "requirement": "TRUE",
        "precondition": "TRUE",
        "effects": ["PAIRFL.2(agent, patient) := 1"],
    }
    result = _file_world(tmp_path, data)
    runtime = result.definition.runtime()
    assert runtime.pair_fluent("PAIRFL.2").backward_functional
    compiled = [lit for lit in runtime.event_type("EVENTTYPE2.2.1").precondition]
    assert [lit.text for lit in compiled] == ["NOT SOMEOF.PAIRFL.2(patient)"]
    assert all(lit.origin == "profile" for lit in compiled)
    # the initial pairs keep the profile
    state = initial_state(runtime)
    index = runtime.pair_index("PAIRFL.2")
    assert (np.asarray(state.pairs[index]).sum(axis=0) <= 1).all()


# ---------------------------------------------------------------------------------------------
# Acceptance: the runtime against the brute-force evaluator in 1,000 random states
# ---------------------------------------------------------------------------------------------


def test_legal_and_derive_agree_with_brute_force_in_random_states(
    runtime: RuntimeDefinition, brute: BruteForce
) -> None:
    rng = np.random.default_rng(20261220)
    seen = {label: 0 for label in _performable(runtime)}
    reads_computed = {label for label, _, _ in _computed_literals(runtime)}
    assert reads_computed
    for _ in range(RANDOM_STATES):
        state = _random_state(runtime, rng)
        brute_state = _brute_state(runtime, state)
        numeric = _brute_numeric(runtime, state)
        pairs = _brute_pairs(runtime, state)
        assert derive(runtime, state).true_fluents(runtime) == brute.derived_record(
            brute_state, numeric, pairs
        )
        for label in seen:
            got = [
                Event(label, b).binding_labels(runtime)
                for b in legal_bindings(runtime, state, label)
            ]
            assert got == brute.legal_bindings(label, brute_state, None, numeric, pairs), label
            seen[label] += bool(got)
    assert any(seen[label] for label in reads_computed)


def test_the_tiny_fixtures_are_reproducible_and_carry_computed_literals(tiny: WorldResult) -> None:
    """Since stage d7b the committed tiny fixtures are those of the world with every phase (d)
    feature (until then the ``tiny_full`` fixtures of stage d2 carried them): their
    preconditions hold computed literals, and each names its fact."""
    fixtures = world_fixtures(tiny.definition, "tiny")
    assert len(fixtures) == 6
    for fixture in fixtures:
        path = FIXTURES_DIR / f"{fixture['name']}.json"
        assert (
            path.read_text(encoding="utf-8") == to_json(fixture, indent=1, sort_keys=False) + "\n"
        )
        assert fixture["rule_set_id"] == tiny.rule_set_id
        literals = [
            lit
            for et in fixture["definition"]["event_types"]
            for lit in et["precondition"]["literals"]
            if lit.get("kind") in COMPUTED_KINDS
        ]
        assert literals and all("fact" in lit for lit in literals)


# ---------------------------------------------------------------------------------------------
# Acceptance: the reachability analysis against the states a search reaches
# ---------------------------------------------------------------------------------------------


def _numeric_thresholds(reach: Reachability) -> list[tuple[str, str, float]]:
    found = []
    for fact in reach.facts:
        if fact.kind == NUMERIC_FACT:
            fluent, _, threshold = fact.label.partition(">")
            found.append((fact.label, fluent, float(threshold)))
    return found


def _observed(
    runtime: RuntimeDefinition, reach: Reachability, state: State
) -> set[tuple[str, bool]]:
    """Every fact value of the analysis that holds of some individual (or pair) in the state."""
    found: set[tuple[str, bool]] = set()
    n = runtime.entity_count
    for j, label in enumerate(runtime.base_fluents):
        column = state.values[:, j].astype(bool)
        found |= {(label, True)} if column.any() else set()
        found |= {(label, False)} if not column.all() else set()
    derived = derive(runtime, state).true_fluents(runtime)
    for label in runtime.derived_fluents:
        holders = sum(1 for fl in derived.values() if label in fl)
        if holders:
            found.add((label, True))
        if holders < n:
            found.add((label, False))
    for label, fluent, threshold in _numeric_thresholds(reach):
        column = state.numeric[:, runtime.numeric_fluents.index(fluent)] > threshold
        if column.any():
            found.add((label, True))
        if not column.all():
            found.add((label, False))
    for fluent, matrix in zip(runtime.pair_fluents, state.pairs, strict=True):
        m = np.asarray(matrix, dtype=bool)
        absent = ~m
        if not fluent.total:
            np.fill_diagonal(absent, False)
        if m.any():
            found.add((fluent.label, True))
        if absent.any():
            found.add((fluent.label, False))
        rows, columns = m.any(axis=1), m.any(axis=0)
        for prefix, column in (("SOME", rows), ("SOMEOF", columns)):
            label = f"{prefix}.{fluent.label}"
            if label in reach:
                if column.any():
                    found.add((label, True))
                if not column.all():
                    found.add((label, False))
    entities = np.arange(n)
    for fact in runtime.computed:
        if fact.label not in reach:
            continue
        if fact.relation is None and fact.form == PARTNERS_RELATED:  # SAME
            m = np.asarray(state.pairs[runtime.pair_index(fact.pair_fluent)], dtype=bool)
            shared = (m.astype(int) @ m.astype(int).T) > 0
            np.fill_diagonal(shared, False)
            holds = shared
            possible = ~np.eye(n, dtype=bool)
        elif len(fact.signature) == 1:
            lit = PairLiteral("with", fact.pair_fluent, "agent", None, True, None, fact.label)
            holds = computed_literal_holds(runtime, state, lit, ("agent",), entities[:, None])
            possible = np.ones(n, dtype=bool)
        else:
            seconds = np.arange(runtime.place_count) if fact.signature[1] == "place" else entities
            array = np.array(
                [
                    (x, y)
                    for x in entities
                    for y in seconds
                    if fact.signature[1] == "place" or x != y
                ]
            )
            kind = {PARTNERS_RELATED: "partners", CHAIN: "chain"}.get(fact.form, "via")
            lit = PairLiteral(kind, fact.pair_fluent, "agent", "patient", True, None, fact.label)
            holds = computed_literal_holds(runtime, state, lit, ("agent", "patient"), array)
            possible = np.ones(len(array), dtype=bool)
        if holds[possible].any():
            found.add((fact.label, True))
        if not holds[possible].all():
            found.add((fact.label, False))
    return found


def _check_reached(
    reach: Reachability, observed: set[tuple[str, bool]], steps: int, where: str
) -> None:
    for label, value in observed:
        fact = reach.fact(label)
        assert fact.can(value), (
            f"{where}: {label}={value} holds after {steps} steps but is judged impossible"
        )
        depth = fact.depth(value)
        assert depth is not None and depth <= steps, (
            f"{where}: {label}={value} after {steps} steps, depth {depth}"
        )


def test_no_fact_the_statistics_episodes_reach_is_judged_impossible(
    no_attachment: WorldResult, runtime: RuntimeDefinition
) -> None:
    reach = no_attachment.reachability
    assert reach is not None and reach.level == no_attachment.config.analysis.reachability
    generator = EpisodeGenerator(
        runtime,
        Relatedness.from_statics(no_attachment.statics, runtime),
        EpisodeSettings(),
    )
    occurred: set[str] = set()
    checked = 0
    for history in generator.run(no_attachment.config.seed, WALK_EPISODES, STATS_STREAM):
        states = replay(runtime, history)
        for k, state in enumerate(states):
            _check_reached(reach, _observed(runtime, reach, state), k, history.label)
            checked += 1
        for step in history.steps:
            for event in step.events:
                occurred.add(event.type)
                depth = reach.depths[event.type]
                assert depth is not None and depth <= step.step - 1, (event.type, step.step)
    assert checked > WALK_EPISODES and occurred
    # what the analysis says can never hold never held in the walks either (the analysis is
    # an over-approximation, so this direction is not promised; it is reported when it fails)
    never = set(reach.never())
    assert never, "no_attachment has no impossible fact value, so the never side is untested"


def test_no_fact_a_breadth_first_search_reaches_is_judged_impossible(
    no_attachment: WorldResult, runtime: RuntimeDefinition
) -> None:
    """From the world's initial state, every single legal event, layer by layer: a fact the
    search reaches at layer k has depth at most k in the analysis."""
    reach = no_attachment.reachability
    assert reach is not None
    start = initial_state(runtime)
    _check_reached(reach, _observed(runtime, reach, start), 0, "initial")
    seen = {_key(start)}
    layer = [start]
    for k in range(1, SEARCH_LAYERS + 1):
        following = []
        for state in layer:
            for label in _performable(runtime):
                for binding in legal_bindings(runtime, state, label):
                    after = apply(runtime, state, [Event(label, binding)])
                    key = _key(after)
                    if key in seen:
                        continue
                    seen.add(key)
                    following.append(after)
                    assert reach.depths[label] is not None and reach.depths[label] <= k - 1
                    _check_reached(reach, _observed(runtime, reach, after), k, f"layer {k}")
                    if len(seen) >= SEARCH_STATES:
                        break
                if len(seen) >= SEARCH_STATES:
                    break
            if len(seen) >= SEARCH_STATES:
                break
        layer = following
        if not layer or len(seen) >= SEARCH_STATES:
            break
    assert len(seen) > 1


def _key(state: State) -> bytes:
    return b"".join(
        [
            np.ascontiguousarray(state.values).tobytes(),
            np.ascontiguousarray(state.numeric).tobytes(),
        ]
        + [np.ascontiguousarray(m).tobytes() for m in state.pairs]
    )


def test_the_hand_world_search_agrees_with_the_analysis() -> None:
    """The hand world of stage d2 (``hand_48``'s initial state): every state within three steps
    of one legal event each."""
    fixture = read_fixture(FIXTURES_DIR / "hand_48_partners_lower_holds_and_fails_after_move.json")
    from semantic_world.world.fixtures import runtime_definition

    runtime = runtime_definition(fixture["definition"], fixture["entities"], fixture.get("places"))
    reach = analyze(runtime)
    start = State.from_true(
        runtime,
        fixture["initial"],
        fixture.get("initial_numeric"),
        fixture.get("initial_pairs"),
        fixture.get("initial_places"),
    )
    _check_reached(reach, _observed(runtime, reach, start), 0, "initial")
    seen = {_key(start)}
    layer = [start]
    for k in range(1, 4):
        following = []
        for state in layer:
            for label in _performable(runtime):
                for binding in legal_bindings(runtime, state, label):
                    after = apply(runtime, state, [Event(label, binding)])
                    key = _key(after)
                    if key in seen:
                        continue
                    seen.add(key)
                    following.append(after)
                    assert reach.depths[label] is not None and reach.depths[label] <= k - 1
                    _check_reached(reach, _observed(runtime, reach, after), k, f"layer {k}")
        layer = following
    assert len(seen) > 100
    # the climb and the look-up read the place scalar through computed facts
    assert reach.can_true("VIA.PAIRFL.10.LOWER.PLACESCALARDIM.1")
    assert reach.can_true("PARTNERS.PAIRFL.10.LOWER.PLACESCALARDIM.1")
    assert reach.can_true("SOME.PAIRFL.1.WITH.PROPERTY.1") and reach.can_true("BOOLFL.5")


# ---------------------------------------------------------------------------------------------
# The rules of phase (c) through the analysis (WM.70, WM.75 (2), WM.76 (3))
# ---------------------------------------------------------------------------------------------


def _dead_values_by_the_rule_of_wm70(result: WorldResult) -> set[tuple[str, bool]]:
    """WM.70 as stage c4a wrote it: a value every entity has at the start (a rate of 1 for
    true, 0 for false) that no effect anywhere in the world sets the other way."""
    runtime = result.definition.runtime()
    sets = {
        (e.fluent, bool(e.value)) for e in _all_effects(runtime) if not e.pair and not e.numeric
    }
    dead = set()
    for fluent in result.fluents.base:
        if fluent.initial_rate == 1.0 and (fluent.label, False) not in sets:
            dead.add((fluent.label, True))
        if fluent.initial_rate == 0.0 and (fluent.label, True) not in sets:
            dead.add((fluent.label, False))
    return dead


def _can_hold_by_the_rule_of_phase_c(result: WorldResult, label: str) -> bool:
    """WM.75 (2) and WM.76 (3) as stage c5b wrote them: a pair fluent can hold when its initial
    rate is positive or some effect adds a pair of it; a location fluent always."""
    runtime = result.definition.runtime()
    fluent = runtime.pair_fluent(label)
    if fluent.total:
        return True
    if fluent.initial_rate and fluent.initial_rate > 0:
        return True
    return any(e.pair and e.fluent == label and e.value is True for e in _all_effects(runtime))


def _check_the_rules(result: WorldResult) -> None:
    runtime = result.definition.runtime()
    assert result.reachability is not None
    assert dead_boolean_values(
        result.fluents, _all_effects(runtime)
    ) == _dead_values_by_the_rule_of_wm70(result)
    for fluent in runtime.pair_fluents:
        assert result.reachability.can_true(fluent.label) == _can_hold_by_the_rule_of_phase_c(
            result, fluent.label
        ), fluent.label


@pytest.mark.parametrize("name", ["tiny", "tiny_pairs", "tiny_place_chain", "tiny_carry"])
def test_the_rules_of_phase_c_give_the_same_results_through_the_analysis(name: str) -> None:
    _check_the_rules(define(load_config(DATA / f"{name}.yaml")))


@pytest.mark.slow
def test_the_rules_of_phase_c_give_the_same_results_on_the_default_world() -> None:
    _check_the_rules(define(load_config(DATA / "default.yaml")))


# ---------------------------------------------------------------------------------------------
# The derived files and the statistics of the analyses
# ---------------------------------------------------------------------------------------------


def test_the_reachability_files_describe_every_fact_and_event_type(
    no_attachment: WorldResult, runtime: RuntimeDefinition, tmp_path: Path
) -> None:
    folder = no_attachment.write(tmp_path / "tiny")
    reach = no_attachment.reachability
    assert reach is not None
    frame = pl.read_csv(folder / "derived" / REACHABILITY_FILE)
    assert frame.columns == ["fact", "kind", "can_true", "can_false", "depth_true", "depth_false"]
    assert frame["fact"].to_list() == [f.label for f in reach.facts]
    assert set(frame["kind"].to_list()) <= set(FACT_KINDS)
    for row in frame.iter_rows(named=True):
        assert row["can_true"] == (row["depth_true"] is not None)
        assert row["can_false"] == (row["depth_false"] is not None)
        assert row["can_true"] or row["can_false"], row
    kinds = dict(zip(frame["kind"].to_list(), range(len(frame)), strict=False))
    facts = {f.label: f for f in reach.facts}
    assert set(runtime.base_fluents) | set(runtime.derived_fluents) <= set(facts)
    assert all(facts[f].kind == FLUENT_FACT for f in runtime.base_fluents)
    for fluent in runtime.pair_fluents:
        assert facts[fluent.label].kind == PAIR_FACT
        assert facts[f"SOME.{fluent.label}"].kind == SOME_FACT
        assert facts[f"SOMEOF.{fluent.label}"].kind == SOMEOF_FACT
        if fluent.total:  # a location fluent always holds, and is absent iff there are places
            assert facts[fluent.label].can_true and facts[fluent.label].depth_true == 0
            assert (
                facts[f"SOME.{fluent.label}"].can_true
                and not facts[f"SOME.{fluent.label}"].can_false
            )
    for fact in runtime.computed:
        assert facts[fact.label].kind == COMPUTED_FACT
    assert any(kind == NUMERIC_FACT for kind in kinds) == bool(runtime.numeric_fluents)
    del kinds
    assert (folder / "derived" / REACHABILITY_INDIVIDUAL_FILE).exists() == (
        no_attachment.config.analysis.reachability == "individual"
    )
    dependencies = pl.read_csv(folder / "derived" / DEPENDENCIES_FILE)
    assert dependencies.columns == ["event_type", "depth", "enabler", "fact", "value"]
    heads = dependencies.filter(pl.col("enabler").is_null())
    assert heads["event_type"].to_list() == _performable(runtime)
    assert dict(zip(heads["event_type"], heads["depth"], strict=True)) == {
        label: reach.depths[label] for label in _performable(runtime)
    }
    edges = dependencies.filter(pl.col("enabler").is_not_null())
    assert len(edges) == len(reach.edges) == no_attachment.stats["dependencies"]["edges"]
    for row in edges.iter_rows(named=True):
        assert row["fact"] in facts and row["enabler"] in reach.depths
        # the enabler produces the value the enabled needs
        assert (row["fact"], bool(row["value"])) in reach.requires[row["event_type"]]
    block = no_attachment.stats["reachability"]
    assert block["level"] == no_attachment.config.analysis.reachability
    assert block["facts"] == len(reach.facts)
    assert sum(block["by_kind"].values()) == len(reach.facts)
    assert set(block["never_true"]) == {f for f, v in reach.never() if v}
    assert set(block["never_false"]) == {f for f, v in reach.never() if not v}
    summary = no_attachment.stats["dependencies"]
    assert summary["event_types"] == len(_performable(runtime))
    assert sum(summary["depths"].values()) == summary["event_types"]
    assert sum(summary["fact_depths"].values()) == 2 * len(reach.facts)
    assert summary["rounds"] >= 1 and summary["max_depth"] is not None
    keys = {
        "rounds", "event_types", "depths", "max_depth", "edges", "branches", "shared_subgoals",
        "fact_depths",
    }  # fmt: skip
    if no_attachment.config.analysis.reachability == "individual":
        keys.add("by_individual")
    assert set(summary) == keys


def test_the_individual_level_adds_the_exceptions_and_changes_nothing_else(
    no_attachment: WorldResult, runtime: RuntimeDefinition, tmp_path: Path
) -> None:
    by_individual = _world("tiny", {"analysis": {"reachability": "individual"}})
    assert by_individual.rule_set_id == no_attachment.rule_set_id
    assert by_individual.definition.record() == no_attachment.definition.record()
    reach = by_individual.reachability
    assert reach is not None and reach.level == "individual"
    symbol = no_attachment.reachability
    assert symbol is not None
    assert (
        reach.facts == symbol.facts
        and reach.depths == symbol.depths
        and reach.edges == symbol.edges
    )
    folder = by_individual.write(tmp_path / "individual")
    frame = pl.read_csv(folder / "derived" / REACHABILITY_INDIVIDUAL_FILE)
    assert frame.columns == ["fact", "individual", "value"]
    assert (
        len(frame)
        == len(reach.exceptions)
        == by_individual.stats["reachability"]["individual_exceptions"]
    )
    facts = {f.label: f for f in reach.facts}
    individuals = set(runtime.entity_labels) | set(runtime.place_labels)
    for row in frame.iter_rows(named=True):
        assert facts[row["fact"]].can(bool(row["value"])), row
        # a pair of individuals is written "A, B" (the guide, "reachability_individual.csv")
        for individual in str(row["individual"]).split(", "):
            assert individual in individuals, row
    again = analyze(runtime, "individual")
    assert again.exceptions == reach.exceptions
    # the individuals that can never perform an event type although its requirement admits
    # them (Jon's ruling WM.187, the stage d8b follow-up): a file beside the exceptions, and a
    # count in the statistics; each is an entity the able table admits as the agent, and the
    # depth by individual counts it among the never
    never_able = pl.read_csv(folder / "derived" / NEVER_ABLE_FILE)
    assert never_able.columns == ["event_type", "individual"]
    assert again.never_able == reach.never_able
    assert set(reach.never_able) == set(_performable(runtime))
    total = sum(len(found) for found in reach.never_able.values())
    assert len(never_able) == total == by_individual.stats["reachability"]["never_able"]
    by_event_type = reach.individual_depths["event_types"]
    ables = able_table(runtime) | place_able_table(runtime)
    for label, found in reach.never_able.items():
        assert len(found) <= by_event_type[label]["never"]
        for individual in found:
            index = runtime.entity_labels.index(individual)
            admitted = ables[label][index]
            assert bool(np.asarray(admitted).any()), (label, individual)
    at_symbol_level = analyze(runtime, "symbol")
    assert at_symbol_level.never_able == {} and at_symbol_level.never_able_frame().is_empty()
    with pytest.raises(WorldError, match="symbol or individual"):
        analyze(runtime, "everything")


def test_the_role_analysis_reads_the_effects(
    no_attachment: WorldResult, runtime: RuntimeDefinition, tmp_path: Path
) -> None:
    rows = role_rows(runtime)
    assert rows == list(no_attachment.roles)
    folder = no_attachment.write(tmp_path / "tiny")
    frame = pl.read_csv(folder / "derived" / ROLES_FILE)
    assert frame.columns == [
        "event_type", "event_kind", "role", "sort", "character", "patient_effects", "theme_effects"
    ]  # fmt: skip
    assert (
        len(frame)
        == len(rows)
        == sum(len(et.roles) for et in runtime.event_types if et.performable)
    )
    locations = {f.label for f in runtime.pair_fluents if f.total}
    for row in rows:
        et = runtime.event_type(row["event_type"])
        assert row["character"] in CHARACTERS
        assert row["sort"] == et.sort_of(row["role"])
        assert row["event_kind"] == (
            "move"
            if et.move
            else "act"
            if et.place
            else "one_place"
            if et.arity == 1
            else "two_place"
        )
        # a compiled effect of a link (an ending or the delete of an included pair, stage
        # d3a) makes no patient (Jon's ruling WM.119)
        changes = [
            e for e in et.effects
            if not e.compiled
            and (
                (not e.pair and e.role == row["role"])
                or (e.pair and e.fluent not in locations and row["role"] in e.roles)
            )
        ]  # fmt: skip
        moves = [
            e for e in et.effects if e.pair and e.fluent in locations and e.role == row["role"]
        ]
        expected = (
            BOTH if changes and moves else PATIENT if changes else THEME if moves else NEITHER
        )
        assert row["character"] == expected, row
        assert bool(row["patient_effects"]) == bool(changes) and bool(row["theme_effects"]) == bool(
            moves
        )
        if et.move and row["role"] == "patient":
            assert row["character"] == NEITHER  # the place of a move is neither
        if et.move and row["role"] == "agent":
            assert row["character"] in (THEME, BOTH)
    summary = no_attachment.stats["roles"]
    assert summary["roles"] == len(rows)
    assert sum(summary["by_character"].values()) == len(rows)
    assert set(summary["by_character"]) == set(CHARACTERS)
    assert sum(sum(block.values()) for block in summary["by_kind"].values()) == len(rows)
    assert summary["by_kind"]["move.patient"][NEITHER] == summary["by_kind"]["move.patient"].get(
        NEITHER
    )
    assert summary["by_kind"]["move.agent"][PATIENT] == 0


def test_a_world_without_pair_fluents_has_no_computed_block_and_still_the_analyses() -> None:
    result = _world("tiny", {"pair_fluents": {"count": 0, "locations": 0}})
    assert result.stats.get("computed") is None
    assert result.reachability is not None and result.roles
    assert result.stats["reachability"]["by_kind"].get("pair", 0) == 0
    assert set(result.stats["roles"]["by_kind"]) <= {
        "one_place.agent", "two_place.agent", "two_place.patient", "act.agent", "act.patient",
        "move.agent", "move.patient",
    }  # fmt: skip


def test_fact_from_label_rebuilds_the_declared_facts_of_the_hand_world() -> None:
    fixture = read_fixture(FIXTURES_DIR / "hand_47_up_move_toward_higher_place_only.json")
    symbols = fixture["definition"]["symbols"]
    pair_fluents = {
        s["label"]: PairFluent.from_record(s) for s in symbols if s["kind"] == "pair_fluent"
    }
    scalar_sorts = {
        "SCALARDIM.1": "entity",
        "PLACESCALARDIM.1": "place",
        "PLACECOORDINATE.1": "place",
        "PLACECOORDINATE.2": "place",
        "PLACERELATION.ADJACENT": "place",
    }
    feature_sorts = {"PROPERTY.1": "entity", "PROPERTY.2": "entity", "PLACEPROPERTY.1": "place"}
    computed = [s for s in symbols if s["kind"] == "computed"]
    # stage d3b added SAME.PAIRFL.9, the functional follow fluent's; stage d4 added the adjacency
    # facts of PLACEEVENTTYPE.5 (VIA) and EVENTTYPE2.16 (PARTNERS); stage d6 the chain facts of
    # the three acyclic pair fluents (PAIRFL.2, and the carrying PAIRFL.8 and PAIRFL.9)
    assert len(computed) == 11
    for symbol in computed:
        fact = fact_from_label(symbol["label"], pair_fluents, scalar_sorts, feature_sorts)
        assert fact.symbol_record() == symbol, symbol["label"]


# ---------------------------------------------------------------------------------------------
# The stage's follow-up: Jon's rulings WM.109 to WM.111
# ---------------------------------------------------------------------------------------------


def _with_pair_fluent(key: str) -> str:
    """The pair fluent a form-2 rule input reads: ``SOME.PAIRFL.k.WITH.F`` gives ``PAIRFL.k``."""
    return key.split(".WITH.")[0].split(".", 1)[1]


@pytest.mark.parametrize("settings", [(), (HEAVY_SETTINGS,)], ids=["tiny", "heavy"])
def test_the_form_2_rule_inputs_come_from_a_draw_of_their_own_after_the_effects(
    settings: tuple[dict[str, Any], ...],
) -> None:
    """Jon's rulings WM.109 and WM.110: the derived rules are drawn as without the feature, and
    a second draw from ``world:with_rules`` replaces one input of a share of them by a form-2
    literal, keeping the truth table, a fluent of the layer below, and a quota rule's pair
    literals; the literal's pair fluent can hold by the effects-only reading (a positive rate
    or an add somewhere), and the rules the draw did not pick are the off world's."""
    on = _world("tiny", *settings)
    off = _world("tiny", *settings, {"pair_fluents": {"with_share": 0}})
    assert on.config.pair_fluents.with_share > 0 and off.config.pair_fluents.with_share == 0
    counts = on.stats["computed"]["rule_replacements"]
    assert "rule_replacements" not in off.stats["computed"]
    assert counts["rules"] == len(on.fluents.derived) == len(off.fluents.derived)
    assert counts["drawn"] == (
        counts["replaced"] + counts["no_candidate"] + counts["no_slot"] + counts["duplicate"]
    )
    assert counts["replaced"] > 0, "the share 1.0 replaced no input; the test is vacuous"
    # what is drawn before the replacement is the off world's: the pair fluents and their
    # initial pairs, the fluents and their initial values, the numeric fluents
    on_record, off_record = on.definition.record(), off.definition.record()
    for kind in ("pair_fluent", "fluent", "numeric_fluent"):
        assert [s for s in on_record["symbols"] if s["kind"] == kind] == [
            s for s in off_record["symbols"] if s["kind"] == kind
        ]
    assert np.array_equal(on.fluents.initial_values, off.fluents.initial_values)
    quota = on.config.pair_fluents.derived_rules
    order = sorted(
        on.fluents.rules, key=lambda r: (on.fluents[r.output].layer, on.fluents[r.output].index)
    )
    rates = {f.label: f.initial_rate for f in on.definition.pair_fluents if not f.total}
    adds = {
        e.fluent
        for et in [*on.event_types.event_types, *(on.places.performable if on.places else [])]
        for e in et.effects
        if e.pair and e.value
    }
    replaced = 0
    for number, rule in enumerate(order):
        before = off.fluents.rule_for(rule.output)
        if rule == before:
            assert not any(".WITH." in k for k in rule.inputs)
            continue
        replaced += 1
        assert rule.table.bits == before.table.bits
        assert (rule.family, rule.nesting_depth) == (before.family, before.nesting_depth)
        assert len(rule.inputs) == len(before.inputs)
        changed = [(a, b) for a, b in zip(rule.inputs, before.inputs, strict=True) if a != b]
        assert len(changed) == 1, changed
        new, old = changed[0]
        assert ".WITH." in new and ".WITH." not in old and new not in before.inputs
        assert set(rule.expression.variables()) == set(rule.inputs)
        output = on.fluents[rule.output]
        assert any(
            k in on.fluents and on.fluents[k].layer == output.layer - 1 for k in rule.inputs
        ), "the replacement removed the rule's only fluent of the layer below"
        if number < quota:
            assert set(before.pair_inputs) <= set(rule.pair_inputs)
        assert {t.key for t in rule.thresholds} == {t.key for t in before.thresholds} - {old}
        assert {t.key for t in rule.numeric_thresholds} == {
            t.key for t in before.numeric_thresholds
        } - {old}
        pair_fluent = _with_pair_fluent(new)
        assert (rates.get(pair_fluent) or 0) > 0 or pair_fluent in adds, (
            f"{new} reads {pair_fluent}, which has rate 0 and no add: a dead pair fluent"
        )
    assert replaced == counts["replaced"] == on.stats["computed"]["literals"]["rule_inputs"]
    assert on.stats["computed"]["literals"]["rule_inputs_never_true"] == 0


def test_the_depth_by_individual_is_a_measurement_only(
    no_attachment: WorldResult, runtime: RuntimeDefinition
) -> None:
    """Jon's ruling WM.111: under ``analysis.reachability: individual`` the dependencies block
    reports, for each performable event type, the median depth of the individuals of its
    first role, how many need two rounds or more, and how many never can; the world and its
    identity are the same as by symbol; the symbol depth bounds every individual's depth from
    below; and no individual performs an event type in the statistics episodes before its
    depth."""
    from semantic_world.world.reachability import _Individuals

    assert no_attachment.config.analysis.reachability == "individual"
    symbol = _world("tiny", {"analysis": {"reachability": "symbol"}})
    assert symbol.rule_set_id == no_attachment.rule_set_id
    assert symbol.definition.record() == no_attachment.definition.record()
    assert "by_individual" not in symbol.stats["dependencies"]
    block = no_attachment.stats["dependencies"]["by_individual"]
    rows = block["event_types"]
    assert set(rows) == set(_performable(runtime))
    reach = no_attachment.reachability
    assert reach is not None and reach.individual_depths == block
    n = runtime.entity_count
    two_or_more = 0
    with_two = 0
    for label, row in rows.items():
        assert set(row) == {"median_depth", "two_or_more", "never", "can"}
        assert row["can"] + row["never"] == n
        assert 0 <= row["two_or_more"] <= row["can"]
        assert (row["median_depth"] is None) == (row["can"] == 0)
        depth = reach.depths[label]
        if row["median_depth"] is not None:
            assert depth is not None and depth <= row["median_depth"], (label, depth, row)
        two_or_more += row["two_or_more"]
        with_two += 1 if row["two_or_more"] else 0
    assert block["two_or_more"] == two_or_more
    assert block["event_types_with_two_or_more"] == with_two
    # the depth of each individual, against the statistics episodes: an individual that
    # performs an event type at step t could do it at round t - 1 at the latest
    analysis = _Individuals(runtime)
    analysis.run()
    index = {label: i for i, label in enumerate(runtime.entity_labels)}
    generator = EpisodeGenerator(
        runtime,
        Relatedness.from_statics(no_attachment.statics, runtime),
        EpisodeSettings(),
    )
    seen = 0
    for history in generator.run(no_attachment.config.seed, WALK_EPISODES, STATS_STREAM):
        for step in history.steps:
            for event in step.events:
                depth = int(analysis.event_depth[event.type][index[event.agent]])
                assert 0 <= depth <= step.step - 1, (event.type, event.agent, depth, step.step)
                seen += 1
    assert seen > 0
    for label, row in rows.items():
        depth = analysis.event_depth[label]
        assert row["can"] == int((depth >= 0).sum()) and row["never"] == int((depth < 0).sum())
