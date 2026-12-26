"""Stage d6 of phase (d): chains (``docs/specs/WORLD_PHASE_D.md``, "Chains", WM.81).

What the tests check, as properties: the stream ``world:acyclic`` comes after every other
stream, the code default is the specification's share since stage d7b (0 until then, with the
held-apart full configurations turning it on), and the example worlds turn it off (with the
share off the tiny world is the world of the stage d5b follow-up with the compiled literal on its
carrying pair fluent, the identity kept in ``tests/figures/snapshot.yaml`` as
``baselines.acyclic_off`` and checked by ``test_world_off_settings.py``); every acyclic pair
fluent is between entities and not symmetric, every carrying one is acyclic, and every acyclic
one has its chain fact, declared asymmetric; every add on an acyclic pair fluent carries the
compiled literal ``NOT CHAIN.PAIRFL.k(second, first)`` of origin ``acyclic``, after its profile
literals and before the links' literals, on a conditional add too (Jon's ruling WM.160, the stage
d6 follow-up: an add on an acyclic pair fluent may keep a condition, from an event file or from
the draws, and the override ``pair_fluents.fluents.PAIRFL.<n>.acyclic`` sets the profile); the
runtime and the brute-force
evaluator agree on legality and derivation in 1,000 random states; the chain fact agrees with
the brute-force closure at every time point of the statistics episodes, where the longest chain
of the statistics is the longest the closure finds; no loop forms in 1,000 episodes of the full
worlds; an event that reads a chain and an event that writes a pair of the same pair fluent never
share a step, and the verdicts agree with the brute-force evaluator; a loop is a profile
violation; an event file declares the profile and a broken one names the entry; the loader
validates the records; the analyses read the chain facts soundly; the statistics describe the
profiles and the chains; and the hand fixtures 11, 12, and 15 and the generated fixtures pass
both checkers. The never-able redraw of Jon's rulings WM.152 and WM.153 is checked on the full
worlds: no entity event type stays never able unless its tries are spent.
"""

from __future__ import annotations

import dataclasses
import itertools
import json
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
import yaml

from semantic_world.taxonomy.config import ConfigError
from semantic_world.world.computed import CHAIN, chain_label
from semantic_world.world.config import PairFluentsConfig, config_from_mapping, load_config
from semantic_world.world.definition import RuntimeDefinition, runtime_definition
from semantic_world.world.dynamics import (
    ACYCLIC_ORIGIN,
    COMPUTED_CHAIN,
    LINK_ORIGIN,
    PROFILE_ORIGIN,
    SCOPE_ORIGIN,
    PairLiteral,
)
from semantic_world.world.episodes import (
    STATS_EPISODES,
    STATS_STREAM,
    EpisodeGenerator,
    Relatedness,
)
from semantic_world.world.errors import DefinitionError, WorldError
from semantic_world.world.event_types import keeps_no_condition, redraw_preconditions
from semantic_world.world.fixtures import (
    FIXTURES_DIR,
    BruteEvent,
    BruteForce,
    check_fixture,
    check_fixture_brute,
    fixture_inputs,
    fixture_places,
    read_fixture,
)
from semantic_world.world.fluents import derived_initial_values
from semantic_world.world.generate import (
    MAX_REDRAW_ROUNDS,
    WorldResult,
    define,
    never_able_entity_types,
    redraw_requirements,
)
from semantic_world.world.history import replay
from semantic_world.world.links import draw_pairs_under_links
from semantic_world.world.pair_fluents import (
    ACYCLIC_KEY,
    PairFluent,
    draw_initial_pairs,
    profile_violations,
    transitive_closure,
)
from semantic_world.world.runtime import (
    Event,
    State,
    able_table,
    apply,
    chain_closure,
    derive,
    interferes,
    legal_bindings,
    link_relations,
    link_violations_of,
)
from semantic_world.world.streams import STREAM_NAMES, WorldStreams

DATA = Path("data/world")
RANDOM_STATES = 1000
EPISODES = 1000
SLOW = pytest.mark.slow


def _mapping(name: str) -> dict[str, Any]:
    return yaml.safe_load((DATA / f"{name}.yaml").read_text(encoding="utf-8"))


def _deep_update(data: dict[str, Any], changes: dict[str, Any]) -> dict[str, Any]:
    for key, value in changes.items():
        if isinstance(value, dict) and isinstance(data.get(key), dict):
            _deep_update(data[key], value)
        else:
            data[key] = value
    return data


def _world(name: str, *settings: dict[str, Any], seed: int | None = None) -> WorldResult:
    data = _mapping(name)
    for setting in settings:
        _deep_update(data, json.loads(json.dumps(setting)))
    return define(config_from_mapping(data, source=str(DATA / f"{name}.yaml"), seed=seed))


@pytest.fixture(scope="module")
def tiny() -> WorldResult:
    return _world("tiny")


@pytest.fixture(scope="module")
def runtime(tiny: WorldResult) -> RuntimeDefinition:
    return tiny.definition.runtime()


@pytest.fixture(scope="module")
def brute(tiny: WorldResult) -> BruteForce:
    record, entities, _ = fixture_inputs(tiny.definition)
    return BruteForce(record, entities, fixture_places(tiny.definition) or ())


@pytest.fixture(scope="module")
def heavy() -> WorldResult:
    """Every pair fluent between entities that is not symmetric acyclic."""
    return _world("tiny", {"pair_fluents": {"acyclic_share": 1.0}})


def _performable(definition: RuntimeDefinition) -> list[str]:
    return [et.label for et in definition.event_types if et.performable]


def _generator(result: WorldResult) -> EpisodeGenerator:
    definition = result.definition.runtime()
    places = result.config.places
    return EpisodeGenerator(
        definition,
        Relatedness.from_statics(result.statics, definition),
        record_legal=True,
        habitat_strength=1.0 if places is None else places.habitat_strength,
    )


def _random_state(definition: RuntimeDefinition, rng: np.random.Generator) -> State:
    """A random state that obeys the profiles and the links (as ``test_world_links.py`` draws
    one): the unlinked pair fluents by the initial-pair procedure, which keeps an acyclic pair
    fluent acyclic, and the linked ones under the links."""
    n = definition.entity_count
    values = rng.integers(0, 2, size=(n, len(definition.base_fluents)), dtype=np.uint8)
    low, high = definition.range_bounds
    numeric = rng.uniform(low, high, size=(n, len(definition.numeric_fluents)))
    pairs: list[np.ndarray] = []
    for fluent in definition.pair_fluents:
        if fluent.location:
            matrix = np.zeros((n, definition.pair_targets(fluent.label)), dtype=bool)
            matrix[np.arange(n), rng.integers(0, matrix.shape[1], size=n)] = True
            pairs.append(matrix)
            continue
        rate = float(rng.choice([0.0, 0.3, 0.6]))
        pairs.append(draw_initial_pairs(dataclasses.replace(fluent, initial_rate=rate), n, rng))
    matrices = {f.label: m for f, m in zip(definition.pair_fluents, pairs, strict=True)}
    fluents = [
        dataclasses.replace(f, initial_rate=float(rng.choice([0.0, 0.3, 0.6])))
        for f in definition.pair_fluents
        if not f.location and definition.links.of_fluent(f.label)
    ]
    linked = draw_pairs_under_links(
        fluents,
        matrices,
        definition.links,
        definition.computed_by_label,
        link_relations(definition),
        rng,
    )
    for k, fluent in enumerate(definition.pair_fluents):
        if fluent.label in linked:
            pairs[k] = linked[fluent.label]
    state = State(values, numeric, tuple(pairs))
    assert link_violations_of(definition, state.pairs) == []
    for fluent, matrix in zip(definition.pair_fluents, state.pairs, strict=True):
        assert profile_violations(fluent, matrix) == [], fluent.label
    return state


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
    found = {}
    for fluent, matrix in zip(definition.pair_fluents, state.pairs, strict=True):
        targets = definition.place_labels if fluent.location else definition.entity_labels
        found[fluent.label] = frozenset(
            (definition.entity_labels[int(i)], targets[int(j)])
            for i, j in zip(*np.nonzero(matrix), strict=True)
        )
    return found


def _labels(definition: RuntimeDefinition, label: str, binding: tuple[int, ...]) -> dict:
    et = definition.event_type(label)
    found = {}
    for role, sort, i in zip(et.roles, et.signature, binding, strict=True):
        found[role] = (definition.place_labels if sort == "place" else definition.entity_labels)[i]
    return found


def _brute_event(definition: RuntimeDefinition, event: Event) -> BruteEvent:
    return BruteEvent(event.event_type, _labels(definition, event.event_type, event.binding))


def _legal_events(definition: RuntimeDefinition, state: State) -> list[Event]:
    return [
        Event(label, b)
        for label in _performable(definition)
        for b in legal_bindings(definition, state, label)
    ]


def _brute_interferes(
    definition: RuntimeDefinition, brute: BruteForce, state: State, a: Event, b: Event
) -> bool:
    return brute.interfere(
        _brute_event(definition, a),
        _brute_event(definition, b),
        _brute_state(definition, state),
        _brute_pairs(definition, state),
        _brute_numeric(definition, state),
    )


def _acyclic(definition: RuntimeDefinition) -> list[PairFluent]:
    return [f for f in definition.pair_fluents if f.acyclic]


def _reaches(pairs: frozenset[tuple[str, str]], start: str) -> set[str]:
    """The individuals one or more pairs lead to from ``start``: a walk over the pair set."""
    seen: set[str] = set()
    frontier = [start]
    while frontier:
        current = frontier.pop()
        for a, b in pairs:
            if a == current and b not in seen:
                seen.add(b)
                frontier.append(b)
    return seen


def _brute_closure(definition: RuntimeDefinition, state: State, fluent: str) -> np.ndarray:
    """The chain fact over every ordered pair of entities, by a walk over the pair set, written
    apart from the runtime's matrix squaring and the evaluator's walk."""
    labels = definition.entity_labels
    pairs = _brute_pairs(definition, state)[fluent]
    found = np.zeros((len(labels), len(labels)), dtype=bool)
    for i, a in enumerate(labels):
        for b in _reaches(pairs, a):
            found[i, labels.index(b)] = True
    return found


def _longest_chain(pairs: frozenset[tuple[str, str]]) -> int:
    """The length in pairs of the longest chain of an acyclic pair set."""
    best = 0
    for a, _ in pairs:
        frontier = [(a, 0)]
        while frontier:
            node, length = frontier.pop()
            best = max(best, length)
            frontier.extend((b, length + 1) for x, b in pairs if x == node)
    return best


# ---------------------------------------------------------------------------------------------
# The stream, the setting, and the profile
# ---------------------------------------------------------------------------------------------


def test_the_acyclic_stream_comes_after_every_existing_stream(tiny: WorldResult) -> None:
    assert STREAM_NAMES[-1] == "acyclic"
    assert list(WorldStreams(1).seeds())[-1] == "world:acyclic"
    assert "world:acyclic" in tiny.stream_seeds


def test_the_default_share_is_the_specifications_and_the_example_worlds_turn_it_off() -> None:
    assert PairFluentsConfig.__dataclass_fields__["acyclic_share"].default == 0.5  # WM.157
    for name in ("tiny_pairs", "tiny_place_chain", "tiny_carry", "tiny_assembly"):
        assert load_config(DATA / f"{name}.yaml").pair_fluents.acyclic_share == 0.0
    for name in ("tiny", "default"):
        config = load_config(DATA / f"{name}.yaml")
        assert config.pair_fluents.acyclic_share > 0.0
        assert (
            config.resolved()["pair_fluents"]["acyclic_share"] == config.pair_fluents.acyclic_share
        )


def test_with_the_share_off_the_acyclic_pair_fluents_are_the_carrying_ones() -> None:
    result = _world("tiny", {"pair_fluents": {"acyclic_share": 0}})
    fluents = result.definition.runtime().pair_fluents
    assert [f.label for f in fluents if f.acyclic] == [f.label for f in fluents if f.carries]
    assert result.stats["pair_fluents"]["profiles"]["acyclic_not_carrying"] == 0
    # the carrying pair fluent still has its chain fact and its compiled literal (WM.120)
    assert any(c.form == CHAIN for c in result.definition.computed)


def test_every_acyclic_pair_fluent_is_declared_with_its_chain_fact(
    tiny: WorldResult, runtime: RuntimeDefinition, heavy: WorldResult
) -> None:
    for result in (tiny, heavy):
        definition = result.definition.runtime()
        computed = {c.label: c for c in definition.computed}
        assert _acyclic(definition), "the attachment pair fluent carries, so it is acyclic"
        for fluent in definition.pair_fluents:
            if fluent.carries:
                assert fluent.acyclic
            if fluent.acyclic:
                assert not fluent.symmetric and not fluent.location
                fact = computed[chain_label(fluent.label)]
                assert fact.form == CHAIN and fact.symmetry == "asymmetric"
                assert not fact.functional and not fact.total
                assert fact.signature == ("entity", "entity")
            else:
                assert chain_label(fluent.label) not in computed
        for symbol in result.definition.record()["symbols"]:
            if symbol["kind"] != "pair_fluent":
                continue
            fluent = definition.pair_fluent(symbol["label"])
            keys = list(symbol)
            if fluent.acyclic:
                assert symbol[ACYCLIC_KEY] is True
                assert keys.index("total") == keys.index(ACYCLIC_KEY) + 1
                assert keys.index(ACYCLIC_KEY) > keys.index("functional")
            else:
                assert ACYCLIC_KEY not in symbol
    # with the share at 1 every pair fluent between entities that is not symmetric is acyclic
    heavy_runtime = heavy.definition.runtime()
    for fluent in heavy_runtime.pair_fluents:
        assert fluent.acyclic == (not fluent.symmetric and not fluent.location), fluent.label
    assert len(_acyclic(heavy_runtime)) >= len(_acyclic(runtime))


def test_the_profile_refuses_a_symmetric_or_total_pair_fluent() -> None:
    with pytest.raises(WorldError, match="symmetric"):
        PairFluent("PAIRFL.1", 0, "symmetric", False, 0.1, acyclic=True)
    with pytest.raises(WorldError, match="location"):
        PairFluent("PAIRFL.1", 0, "general", True, None, total=True, acyclic=True)
    fluent = PairFluent("PAIRFL.1", 0, "general", False, 0.1, acyclic=True)
    assert fluent.acyclic and fluent.symbol_record()[ACYCLIC_KEY] is True
    plain = PairFluent("PAIRFL.1", 0, "general", False, 0.1)
    assert not plain.acyclic and ACYCLIC_KEY not in plain.symbol_record()
    assert PairFluent.from_record(fluent.symbol_record()).acyclic


def test_a_loop_is_a_profile_violation_and_the_closure_finds_it() -> None:
    fluent = PairFluent(
        "PAIRFL.1", 0, "general", False, 0.0, signature=("entity", "entity"), acyclic=True
    )
    chain = np.zeros((4, 4), dtype=bool)
    chain[0, 1] = chain[1, 2] = chain[2, 3] = True
    closure = transitive_closure(chain)
    assert closure[0, 3] and closure[1, 3] and not closure[3, 0] and not closure.diagonal().any()
    assert profile_violations(fluent, chain) == []
    loop = chain.copy()
    loop[3, 0] = True
    assert transitive_closure(loop).all()
    found = profile_violations(fluent, loop)
    assert len(found) == 1 and "acyclic" in found[0] and "back to itself" in found[0]
    assert profile_violations(dataclasses.replace(fluent, acyclic=False), loop) == []
    # the initial-pair procedure never draws a loop, at any rate
    rng = np.random.default_rng(6)
    for rate in (0.2, 0.6, 1.0):
        for _ in range(20):
            matrix = draw_initial_pairs(dataclasses.replace(fluent, initial_rate=rate), 8, rng)
            assert not transitive_closure(matrix).diagonal().any()


# ---------------------------------------------------------------------------------------------
# The compiled literal
# ---------------------------------------------------------------------------------------------


def _adds_on_acyclic(definition: RuntimeDefinition) -> list[tuple[Any, Any]]:
    acyclic = {f.label for f in _acyclic(definition)}
    return [
        (et, effect)
        for et in definition.event_types
        if et.performable
        for effect in et.effects
        if effect.pair and effect.value is True and effect.fluent in acyclic
    ]


def test_every_add_on_an_acyclic_pair_fluent_carries_the_chain_literal(
    tiny: WorldResult, runtime: RuntimeDefinition, heavy: WorldResult
) -> None:
    for result in (tiny, heavy):
        definition = result.definition.runtime()
        adds = _adds_on_acyclic(definition)
        assert adds, "the attachment pair fluent has its attaching event type"
        for et, effect in adds:
            # a conditional add keeps the chain literal too (Jon's ruling WM.160)
            chain = [
                lit
                for lit in et.precondition
                if isinstance(lit, PairLiteral)
                and lit.kind == COMPUTED_CHAIN
                and lit.pair_fluent == effect.fluent
            ]
            assert len(chain) == 1, et.label
            (lit,) = chain
            assert lit.fact == chain_label(effect.fluent)
            assert lit.first == effect.second and lit.second == effect.role
            assert lit.value is False and lit.origin == ACYCLIC_ORIGIN
            assert lit.text == f"NOT {chain_label(effect.fluent)}({effect.second}, {effect.role})"
            # after the profile literals of the add, before the links' literals
            position = et.precondition.index(lit)
            for other in et.precondition:
                if not isinstance(other, PairLiteral) or other.pair_fluent != effect.fluent:
                    continue
                if other.origin == PROFILE_ORIGIN:
                    assert et.precondition.index(other) < position
                if other.origin in (LINK_ORIGIN, SCOPE_ORIGIN):
                    assert et.precondition.index(other) > position
        compiled = result.stats["pair_fluents"]["compiled_literals"]
        assert compiled["by_origin"].get(ACYCLIC_ORIGIN, 0) == len(adds)
    # the records carry the literal as the runtime reads it
    for record in tiny.definition.record()["event_types"]:
        for lit in record["precondition"]["literals"]:
            if lit.get("origin") == ACYCLIC_ORIGIN:
                assert lit["kind"] == COMPUTED_CHAIN and lit["value"] is False
                assert lit["fact"] == chain_label(lit["pair_fluent"])


# ---------------------------------------------------------------------------------------------
# Acceptance: the runtime against the brute-force evaluator, and the closure
# ---------------------------------------------------------------------------------------------


def test_legal_and_derive_agree_with_brute_force_in_random_states(
    tiny: WorldResult, runtime: RuntimeDefinition, brute: BruteForce
) -> None:
    rng = np.random.default_rng(20261225)
    seen = {label: 0 for label in _performable(runtime)}
    never_able = {
        label
        for label, reason in tiny.stats["episodes"]["never_legal"].items()
        if reason == "never_able"
    }
    chain_blocked = 0
    for _ in range(RANDOM_STATES):
        state = _random_state(runtime, rng)
        brute_state = _brute_state(runtime, state)
        numeric = _brute_numeric(runtime, state)
        pairs = _brute_pairs(runtime, state)
        assert derive(runtime, state).true_fluents(runtime) == brute.derived_record(
            brute_state, numeric, pairs
        )
        for label in seen:
            got = [_labels(runtime, label, b) for b in legal_bindings(runtime, state, label)]
            assert got == brute.legal_bindings(label, brute_state, None, numeric, pairs), label
            seen[label] += bool(got)
        # a binding the chain literal alone blocks: the reverse chain holds without the
        # reverse pair
        for _et, effect in _adds_on_acyclic(runtime):
            closure = chain_closure(runtime, state, effect.fluent)
            matrix = state.pairs[runtime.pair_index(effect.fluent)]
            chain_blocked += int((closure & ~matrix.T).any())
    assert all(count > 0 for label, count in seen.items() if label not in never_able), seen
    assert chain_blocked > 0


def brute_length(
    brute: BruteForce, definition: RuntimeDefinition, state: State, fluent: str
) -> int:
    """The evaluator's longest chain, read with the state's pairs set on it."""
    brute.legal_bindings(
        _performable(definition)[0],
        _brute_state(definition, state),
        None,
        _brute_numeric(definition, state),
        _brute_pairs(definition, state),
    )
    return brute.chain_length(fluent)


@pytest.mark.parametrize("name", ["tiny", "tiny_carry"])
def test_the_chain_fact_agrees_with_the_brute_force_closure_at_every_time_point(
    name: str,
) -> None:
    """On the attachment of ``tiny`` (functional, so a chain of two needs a host that is
    itself a component) and on the two carrying pair fluents of ``tiny_carry``, where chains of
    several pairs form."""
    result = _world(name)
    runtime = result.definition.runtime()
    record, entities, _ = fixture_inputs(result.definition)
    brute = BruteForce(record, entities, fixture_places(result.definition) or ())
    acyclic = _acyclic(runtime)
    longest = dict.fromkeys((f.label for f in acyclic), 0)
    chains_of_two = 0
    histories = _generator(result).run(result.config.seed, STATS_EPISODES, STATS_STREAM)
    for history in histories:
        for state in replay(runtime, history):
            for fluent in acyclic:
                closure = chain_closure(runtime, state, fluent.label)
                expected = _brute_closure(runtime, state, fluent.label)
                assert np.array_equal(closure, expected), fluent.label
                assert not closure.diagonal().any(), "no loop at any time point"
                matrix = np.asarray(state.pairs[runtime.pair_index(fluent.label)], dtype=bool)
                assert (closure | ~matrix).all(), "every pair is a chain"
                chains_of_two += int((closure & ~matrix).any())
                length = _longest_chain(_brute_pairs(runtime, state)[fluent.label])
                assert length == brute_length(brute, runtime, state, fluent.label)
                longest[fluent.label] = max(longest[fluent.label], length)
    # the statistics' longest chain is the longest the closure finds in the same episodes
    assert result.stats["episodes"]["longest_chain"] == longest
    if name == "tiny_carry":
        assert chains_of_two > 0, "some chain of two or more forms in the statistics episodes"


@pytest.mark.parametrize("name", ["tiny", "tiny_carry", pytest.param("default", marks=SLOW)])
def test_no_loop_forms_in_episodes_of_the_full_worlds(name: str) -> None:
    result = _world(name)
    runtime = result.definition.runtime()
    acyclic = _acyclic(runtime)
    assert acyclic
    adds = states_with_pairs = 0
    for history in _generator(result).run(7, EPISODES, STATS_STREAM):
        for state in replay(runtime, history):
            for fluent in acyclic:
                matrix = np.asarray(state.pairs[runtime.pair_index(fluent.label)], dtype=bool)
                assert profile_violations(fluent, matrix) == [], fluent.label
                states_with_pairs += int(matrix.any())
        for step in history.steps:
            for event in step.events:
                adds += sum(
                    1
                    for c in event.changes
                    if c.pair and c.to and c.pair_fluent in {f.label for f in acyclic}
                )
    assert states_with_pairs > 0, "some state holds a pair of an acyclic pair fluent"
    if name != "default":
        # the default world's one acyclic pair fluent at seed 1 is its attachment, whose
        # attaching event type is legal in a percent of the bindings and never chosen in the
        # episodes at the attachment's rate 0.6 (the stage d7b follow-up, WM.168), so its
        # chains are the initial pairs' alone there: an open question of the follow-up
        assert adds > 0, "some add on an acyclic pair fluent happens"


def test_a_chain_reader_and_a_writer_of_the_same_pair_fluent_never_share_a_step(
    runtime: RuntimeDefinition, brute: BruteForce
) -> None:
    rng = np.random.default_rng(61)
    acyclic = {f.label for f in _acyclic(runtime)}
    judged = 0
    for _ in range(300):
        state = _random_state(runtime, rng)
        events = _legal_events(runtime, state)
        for a, b in itertools.combinations(events, 2):
            verdict = interferes(runtime, a, b, state)
            assert verdict == _brute_interferes(runtime, brute, state, a, b), (a, b)
            for reader, writer in ((a, b), (b, a)):
                reads = {
                    lit.pair_fluent
                    for lit in runtime.event_type(reader.event_type).precondition
                    if isinstance(lit, PairLiteral) and lit.kind == COMPUTED_CHAIN
                }
                writes = {
                    e.fluent
                    for e in runtime.event_type(writer.event_type).effects
                    if e.pair and e.fluent in acyclic and e.value is not None
                }
                if reads & writes:
                    assert verdict, (reader, writer)
                    judged += 1
    assert judged > 0, "two events on one acyclic pair fluent were legal together somewhere"


# ---------------------------------------------------------------------------------------------
# Event files and the loader
# ---------------------------------------------------------------------------------------------

EVENT_FILE: dict[str, Any] = {
    "pair_fluents": {
        "PAIRFL.1": {
            "symmetry": "general",
            "functional": False,
            "initial_rate": 0.0,
            "acyclic": True,
        },
        "PAIRFL.2": {"symmetry": "symmetric", "functional": False, "initial_rate": 0.0},
    },
    "event_types": {
        "EVENTTYPE2.1.1": {
            "requirement": "TRUE",
            "precondition": "TRUE",
            "effects": ["PAIRFL.1(agent, patient) := 1"],
        },
        "EVENTTYPE2.1.2": {
            "requirement": "TRUE",
            "precondition": "CHAIN.PAIRFL.1(agent, patient)",
            "effects": ["agent.BOOLFL.1 := 1"],
        },
    },
}
"""A general pair fluent declared acyclic, an add on it, and a reader of its chain."""


def _file_world(tmp_path: Path, data: dict[str, Any], **more: Any) -> WorldResult:
    path = tmp_path / "events.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    world = _mapping("tiny")
    world["event_types"]["event_file"] = str(path)
    world["pair_fluents"]["count"] = len(data["pair_fluents"])
    world["pair_fluents"]["links"] = {"scope_share": 0, "inclusions": 0, "exclusions": 0}
    world["parts"] = {"attachment": 0, "arrangement_rules": 0, "arrangement_preconditions": 0}
    _deep_update(world, more)
    return define(config_from_mapping(world, source=str(DATA / "tiny.yaml")))


def test_an_event_file_declares_the_acyclic_profile(tmp_path: Path) -> None:
    result = _file_world(tmp_path, EVENT_FILE, pair_fluents={"acyclic_share": 0})
    runtime = result.definition.runtime()
    fluent = runtime.pair_fluent("PAIRFL.1")
    assert fluent.acyclic and not fluent.carries
    assert chain_label("PAIRFL.1") in runtime.computed_by_label
    add = runtime.event_type("EVENTTYPE2.1.1")
    assert [lit.text for lit in add.precondition] == ["NOT CHAIN.PAIRFL.1(patient, agent)"]
    assert add.precondition[0].origin == ACYCLIC_ORIGIN
    reader = runtime.event_type("EVENTTYPE2.1.2")
    assert [lit.text for lit in reader.precondition] == ["CHAIN.PAIRFL.1(agent, patient)"]
    assert reader.precondition[0].kind == COMPUTED_CHAIN and reader.precondition[0].origin is None
    assert result.stats["pair_fluents"]["profiles"]["acyclic_not_carrying"] == 1
    # the reader is legal exactly where a chain leads from the agent to the patient, among the
    # bindings its category's requirement allows
    rng = np.random.default_rng(3)
    legal_somewhere = 0
    able = able_table(runtime)["EVENTTYPE2.1.2"]
    for _ in range(50):
        state = _random_state(runtime, rng)
        closure = chain_closure(runtime, state, "PAIRFL.1") & able
        expected = sorted((int(i), int(j)) for i, j in zip(*np.nonzero(closure), strict=True))
        got = sorted(
            tuple(int(x) for x in b) for b in legal_bindings(runtime, state, "EVENTTYPE2.1.2")
        )
        assert got == expected
        legal_somewhere += bool(got)
    assert legal_somewhere > 0


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (
            {
                "pair_fluents": {
                    **EVENT_FILE["pair_fluents"],
                    "PAIRFL.2": {
                        "symmetry": "symmetric",
                        "functional": False,
                        "initial_rate": 0.0,
                        "acyclic": True,
                    },
                }
            },
            "symmetric",
        ),
        ({"computed": ["CHAIN.PAIRFL.2"]}, "acyclic"),
        (
            {
                "pair_fluents": {
                    **EVENT_FILE["pair_fluents"],
                    "PAIRFL.1": {**EVENT_FILE["pair_fluents"]["PAIRFL.1"], "acyclic": "yes"},
                }
            },
            "acyclic",
        ),
    ],
)
def test_a_broken_acyclic_entry_names_the_file_and_the_entry(
    tmp_path: Path, change: dict[str, Any], message: str
) -> None:
    data = json.loads(json.dumps(EVENT_FILE))
    data.update(change)
    with pytest.raises((WorldError, DefinitionError, ConfigError), match=message):
        _file_world(tmp_path, data, pair_fluents={"acyclic_share": 0})


def test_the_loader_validates_the_acyclic_records(tiny: WorldResult, tmp_path: Path) -> None:
    from semantic_world.world.generate import write_result
    from semantic_world.world.identity import rule_set_id

    folder = write_result(tiny, tmp_path / "world")
    record = json.loads((folder / "definition.json").read_text(encoding="utf-8"))
    entities = pl.read_csv(folder / "entities.csv", schema_overrides={"label": pl.Utf8})
    places = pl.read_csv(folder / "places.csv", schema_overrides={"label": pl.Utf8})
    pairs = pl.read_csv(
        folder / "initial_pairs.csv",
        schema_overrides={c: pl.Utf8 for c in ("pair_fluent", "first", "second")},
    )

    def rehash(data: dict) -> dict:
        data["rule_set_id"] = rule_set_id(
            data["symbols"], data["literals"], data["rules"], data["event_types"]
        )
        return data

    def broken() -> dict:
        return json.loads(json.dumps(record))

    def symbol(data: dict, label: str) -> dict:
        return next(s for s in data["symbols"] if s["label"] == label)

    loaded = runtime_definition(record, entities, places, pairs)
    assert loaded.record == record
    acyclic = next(f for f in loaded.pair_fluents if f.acyclic)
    symmetric = next(f for f in loaded.pair_fluents if f.symmetric)
    # the chain fact of an acyclic pair fluent is required
    data = broken()
    data["symbols"] = [s for s in data["symbols"] if s["label"] != chain_label(acyclic.label)]
    with pytest.raises(DefinitionError, match="has no computed fact"):
        runtime_definition(rehash(data), entities, places, pairs)
    # a symmetric pair fluent is never acyclic
    data = broken()
    symbol(data, symmetric.label)[ACYCLIC_KEY] = True
    with pytest.raises(DefinitionError, match="symmetric"):
        runtime_definition(rehash(data), entities, places, pairs)
    # a chain fact needs an acyclic pair fluent (a carrying one stays acyclic by its mode)
    plain = next(
        (f for f in loaded.pair_fluents if not f.acyclic and not f.symmetric and not f.location),
        None,
    )
    if plain is not None:
        data = broken()
        chain = json.loads(json.dumps(symbol(data, chain_label(acyclic.label))))
        chain["label"] = chain_label(plain.label)
        chain["rule"]["pair_fluent"] = plain.label
        data["symbols"].append(chain)
        with pytest.raises(DefinitionError, match="acyclic"):
            runtime_definition(rehash(data), entities, places, pairs)
    # a chain fact with the wrong profile
    data = broken()
    symbol(data, chain_label(acyclic.label))["symmetry"] = "general"
    with pytest.raises(DefinitionError):
        runtime_definition(rehash(data), entities, places, pairs)


# ---------------------------------------------------------------------------------------------
# The analyses and the statistics
# ---------------------------------------------------------------------------------------------


def test_the_analysis_reads_the_chain_facts_soundly(
    tiny: WorldResult, runtime: RuntimeDefinition
) -> None:
    reach = tiny.reachability
    assert reach is not None
    acyclic = _acyclic(runtime)
    for fluent in acyclic:
        assert chain_label(fluent.label) in reach
    never = {
        (fact, individual, value)
        for fact, individual, value in (
            (e["fact"], e["individual"], e["value"]) for e in reach.exceptions
        )
    }
    observed_true = 0
    for history in _generator(tiny).run(tiny.config.seed, 200, STATS_STREAM):
        for state in replay(runtime, history):
            for fluent in acyclic:
                label = chain_label(fluent.label)
                closure = chain_closure(runtime, state, fluent.label)
                if closure.any():
                    assert reach.can_true(label)
                    observed_true += 1
                off = ~closure
                np.fill_diagonal(off, False)
                if off.any():
                    assert reach.can_false(label)
                # by individual: a fact that held of an entity is not one that can never hold
                for i in np.flatnonzero(closure.any(axis=1)):
                    assert (label, runtime.entity_labels[int(i)], True) not in never
    assert observed_true > 0


def test_the_statistics_describe_the_profiles_and_the_chains(
    tiny: WorldResult, runtime: RuntimeDefinition
) -> None:
    stats = tiny.stats
    profiles = stats["pair_fluents"]["profiles"]
    fluents = list(runtime.pair_fluents)
    assert profiles["acyclic"] == sum(1 for f in fluents if f.acyclic)
    assert profiles["acyclic_not_carrying"] == sum(
        1 for f in fluents if f.acyclic and not f.carries
    )
    assert profiles["acyclic_candidates"] == sum(
        1 for f in fluents if not f.location and not f.symmetric
    )
    assert profiles["backward_functional"] == sum(1 for f in fluents if f.backward_functional)
    assert sum(profiles["carry"].values()) == sum(1 for f in fluents if not f.location)
    for fluent in fluents:
        row = stats["pair_fluents"]["fluents"][fluent.label]
        assert row.get("acyclic", False) == fluent.acyclic
    assert stats["computed"]["facts"]["by_form"][CHAIN] == profiles["acyclic"]
    longest = stats["episodes"]["longest_chain"]
    assert set(longest) == {f.label for f in fluents if f.acyclic}
    assert all(isinstance(v, int) and v >= 0 for v in longest.values())


# ---------------------------------------------------------------------------------------------
# The never-able redraw (Jon's rulings WM.152 and WM.153)
# ---------------------------------------------------------------------------------------------


def test_never_able_event_types_are_drawn_again_before_the_episodes(tiny: WorldResult) -> None:
    episodes = tiny.stats["episodes"]
    redraws = episodes.get("requirement_redraws") or {}
    for label, reason in episodes["never_legal"].items():
        if reason == "never_able":
            assert redraws.get(label) == MAX_REDRAW_ROUNDS, label
    assert never_able_entity_types(tiny.definition) == [
        label for label, reason in episodes["never_legal"].items() if reason == "never_able"
    ]


@SLOW
@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_default_full_leaves_no_entity_event_type_never_able(seed: int) -> None:
    result = _world("default", seed=seed)
    episodes = result.stats["episodes"]
    redraws = episodes.get("requirement_redraws") or {}
    never_able = [
        label for label, reason in episodes["never_legal"].items() if reason == "never_able"
    ]
    for label in never_able:
        assert redraws.get(label) == MAX_REDRAW_ROUNDS, (seed, label, redraws)
    # a two-place requirement drawn again keeps whether it reads a part
    assert all(count <= MAX_REDRAW_ROUNDS for count in redraws.values())


def test_redraw_requirements_replaces_a_two_place_own_constraint(tiny: WorldResult) -> None:
    statics = tiny.statics
    relations = statics.relations
    assert relations is not None
    labels = sorted(relations.own_constraints)
    assert labels, "tiny has two-place event types with an own constraint"
    reading = next((label for label in labels if relations.own_constraints[label].reads_part), None)
    plain = next(
        (label for label in labels if not relations.own_constraints[label].reads_part), None
    )
    chosen = [label for label in (reading, plain) if label is not None]
    streams = WorldStreams(tiny.config.seed)
    new_statics, new_event_types = redraw_requirements(
        statics, tiny.event_types, chosen, tiny.config, streams
    )
    assert new_statics.relations is not None and new_statics.relation_stats is not None
    for label in chosen:
        old = relations.own_constraints[label]
        new = new_statics.relations.own_constraints[label]
        assert new.label == old.label
        assert new.reads_part == old.reads_part
        spec = next(c for c in new_event_types.constraints if c.label == new.label)
        assert spec.inputs == tuple(item.key for item in new.literals)
    # every other own constraint stands, and the one-place rules stand
    for label in labels:
        if label not in chosen:
            assert new_statics.relations.own_constraints[label] is relations.own_constraints[label]
    assert new_statics.unary.requirement_rules == statics.unary.requirement_rules
    # the draw is deterministic
    again, _ = redraw_requirements(
        statics,
        tiny.event_types,
        chosen,
        tiny.config,
        WorldStreams(tiny.config.seed),
    )
    for label in chosen:
        assert again.relations is not None
        assert (
            again.relations.own_constraints[label].expression
            == new_statics.relations.own_constraints[label].expression
        )


# ---------------------------------------------------------------------------------------------
# The fixtures
# ---------------------------------------------------------------------------------------------


def test_the_hand_fixtures_cover_the_chain_cases() -> None:
    names = {path.stem for path in FIXTURES_DIR.glob("hand_*.json")}
    cases = {
        "acyclic_add_blocked_by_closing_a_loop": "illegal",
        "chain_holds_through_two_links_and_fails_when_a_link_ends": "illegal",
        "interference_chain_reader_and_adder_of_the_same_pair_fluent": "interference",
    }
    for case, error in cases.items():
        name = next(n for n in names if n.endswith(case))
        fixture = read_fixture(FIXTURES_DIR / f"{name}.json")
        assert check_fixture(fixture).error == error
        assert check_fixture_brute(fixture).error == error
        record = fixture["definition"]
        above = next(s for s in record["symbols"] if s["label"] == "PAIRFL.2")
        assert above[ACYCLIC_KEY] is True and above["symmetry"] == "asymmetric"
        chain = next(s for s in record["symbols"] if s["label"] == "CHAIN.PAIRFL.2")
        assert chain["kind"] == "computed" and chain["symmetry"] == "asymmetric"
        assert chain["rule"] == {"form": CHAIN, "pair_fluent": "PAIRFL.2"}
        add = next(e for e in record["event_types"] if e["label"] == "EVENTTYPE2.4")
        literals = add["precondition"]["literals"]
        assert [lit.get("origin") for lit in literals] == [PROFILE_ORIGIN, ACYCLIC_ORIGIN]
        assert literals[1]["kind"] == COMPUTED_CHAIN and literals[1]["fact"] == "CHAIN.PAIRFL.2"
        # the carrying pair fluents are acyclic too, with the literal on lift and follow (WM.120)
        for label, add_label in (("PAIRFL.8", "EVENTTYPE2.14"), ("PAIRFL.9", "EVENTTYPE2.15")):
            assert next(s for s in record["symbols"] if s["label"] == label)[ACYCLIC_KEY] is True
            lifted = next(e for e in record["event_types"] if e["label"] == add_label)
            assert any(
                lit.get("origin") == ACYCLIC_ORIGIN and lit["fact"] == chain_label(label)
                for lit in lifted["precondition"]["literals"]
            )
    # the chain case's second step deletes a pair and the fact fails after it
    name = next(
        n for n in names if n.endswith("chain_holds_through_two_links_and_fails_when_a_link_ends")
    )
    fixture = read_fixture(FIXTURES_DIR / f"{name}.json")
    assert len(fixture["steps"]) == 3 and fixture["error"] == {"step": 3, "kind": "illegal"}


def test_generated_fixtures_of_the_tiny_world_carry_the_chain_literal() -> None:
    found = 0
    for path in FIXTURES_DIR.glob("tiny_*.json"):
        fixture = read_fixture(path)
        assert check_fixture(fixture).error == check_fixture_brute(fixture).error
        record = fixture["definition"]
        acyclic = [
            s["label"]
            for s in record["symbols"]
            if s["kind"] == "pair_fluent" and s.get(ACYCLIC_KEY)
        ]
        assert acyclic
        for label in acyclic:
            assert any(s["label"] == chain_label(label) for s in record["symbols"])
        found += sum(
            1
            for e in record["event_types"]
            for lit in e["precondition"]["literals"]
            if lit.get("origin") == ACYCLIC_ORIGIN
        )
    assert found > 0


# ---------------------------------------------------------------------------------------------
# Jon's ruling WM.160 (the stage d6 follow-up): conditional adds on acyclic pair fluents
# ---------------------------------------------------------------------------------------------

CONDITIONAL_FILE: dict[str, Any] = {
    "pair_fluents": EVENT_FILE["pair_fluents"],
    "event_types": {
        **EVENT_FILE["event_types"],
        "EVENTTYPE2.2.1": {
            "requirement": "TRUE",
            "precondition": "TRUE",
            "effects": ["when agent.BOOLFL.1 then PAIRFL.1(agent, patient) := 1"],
        },
    },
}
"""``EVENT_FILE`` with a conditional add on the general acyclic ``PAIRFL.1``."""


def _conditional_adds_on_acyclic(definition: RuntimeDefinition) -> list[tuple[Any, Any]]:
    return [(et, effect) for et, effect in _adds_on_acyclic(definition) if effect.condition]


def _check_conditional_adds_against_brute_force(
    result: WorldResult, labels: list[str], rng: np.random.Generator, states: int
) -> None:
    """In random states, the runtime and the brute-force evaluator agree on the legal bindings
    of the event types ``labels`` and on the pairs after each legal event; the add happens where
    the condition holds and is skipped where it fails, and no state formed has a loop."""
    runtime = result.definition.runtime()
    record, entities, _ = fixture_inputs(result.definition)
    brute = BruteForce(record, entities, fixture_places(result.definition) or ())
    added = skipped = 0
    for _ in range(states):
        state = _random_state(runtime, rng)
        for label in labels:
            et = runtime.event_type(label)
            effect = next(e for e in et.effects if e.pair and e.value and e.condition)
            k = runtime.pair_index(effect.fluent)
            got = [_labels(runtime, label, b) for b in legal_bindings(runtime, state, label)]
            assert got == brute.legal_bindings(
                label,
                _brute_state(runtime, state),
                None,
                _brute_numeric(runtime, state),
                _brute_pairs(runtime, state),
            ), label
            for binding in legal_bindings(runtime, state, label):
                event = Event(label, binding)
                after = apply(runtime, state, [event], drift=False)
                brute.step(
                    _brute_state(runtime, state),
                    _brute_numeric(runtime, state),
                    [_brute_event(runtime, event)],
                    _brute_pairs(runtime, state),
                )
                assert brute.pairs_record(brute.pairs_after) == after.pairs_record(runtime)
                fluent = runtime.pair_fluent(effect.fluent)
                assert profile_violations(fluent, np.asarray(after.pairs[k], dtype=bool)) == []
                first = binding[et.roles.index(effect.role)]
                second = binding[et.roles.index(effect.second)]
                if after.pairs[k][first, second] and not state.pairs[k][first, second]:
                    added += 1
                else:
                    skipped += 1
    assert added > 0 and skipped > 0, (added, skipped)


def test_an_event_file_gives_a_conditional_add_on_an_acyclic_pair_fluent(tmp_path: Path) -> None:
    result = _file_world(tmp_path, CONDITIONAL_FILE, pair_fluents={"acyclic_share": 0})
    runtime = result.definition.runtime()
    fluent = runtime.pair_fluent("PAIRFL.1")
    assert fluent.acyclic and not fluent.functional and not fluent.asymmetric
    # the chain literal is in the precondition, where the roles are bound, and the add keeps
    # its condition
    add = runtime.event_type("EVENTTYPE2.2.1")
    assert [lit.text for lit in add.precondition] == ["NOT CHAIN.PAIRFL.1(patient, agent)"]
    assert add.precondition[0].origin == ACYCLIC_ORIGIN
    assert [e.text for e in add.effects] == [
        "when agent.BOOLFL.1 then PAIRFL.1(agent, patient) := 1"
    ]
    # the loader accepts the record
    from semantic_world.world.generate import write_result

    folder = write_result(result, tmp_path / "world")
    record = json.loads((folder / "definition.json").read_text(encoding="utf-8"))
    entities = pl.read_csv(folder / "entities.csv", schema_overrides={"label": pl.Utf8})
    places = pl.read_csv(folder / "places.csv", schema_overrides={"label": pl.Utf8})
    pairs = pl.read_csv(
        folder / "initial_pairs.csv",
        schema_overrides={c: pl.Utf8 for c in ("pair_fluent", "first", "second")},
    )
    assert runtime_definition(record, entities, places, pairs).record == record
    _check_conditional_adds_against_brute_force(
        result, ["EVENTTYPE2.2.1"], np.random.default_rng(20261226), 200
    )
    # the world runs, and no loop forms
    for history in _generator(result).run(7, 200, STATS_STREAM):
        for state in replay(runtime, history):
            matrix = np.asarray(state.pairs[runtime.pair_index("PAIRFL.1")], dtype=bool)
            assert profile_violations(fluent, matrix) == []


GENERAL_ACYCLIC: dict[str, Any] = {
    "pair_fluents": {
        "fluents": {
            "PAIRFL.1": {
                "symmetry": "general",
                "functional": False,
                "backward_functional": False,
                "acyclic": True,
            }
        },
        "carry": {"conditional_share": 0, "conditional_rules": 0},
    },
    "parts": {"attachment": 0, "arrangement_rules": 0, "arrangement_preconditions": 0},
}
"""``tiny`` with ``PAIRFL.1`` a general acyclic pair fluent that neither carries nor is the
attachment (the share and the quota ``conditional_rules`` of the stage d7b follow-up off): the
override of Jon's ruling WM.160 sets the profile, and a conditional add on it is possible."""


def test_the_override_sets_the_acyclic_profile() -> None:
    result = _world("tiny", GENERAL_ACYCLIC, {"pair_fluents": {"acyclic_share": 0}})
    runtime = result.definition.runtime()
    fluent = runtime.pair_fluent("PAIRFL.1")
    assert fluent.acyclic and fluent.symmetry == "general" and not fluent.functional
    assert chain_label("PAIRFL.1") in runtime.computed_by_label
    assert result.config.pair_fluents.fluents["PAIRFL.1"].resolved()["acyclic"] is True
    # the override clears a drawn profile too, except on a carrying pair fluent
    cleared = _world(
        "tiny",
        GENERAL_ACYCLIC,
        {"pair_fluents": {"acyclic_share": 1.0, "fluents": {"PAIRFL.1": {"acyclic": False}}}},
    )
    assert not cleared.definition.runtime().pair_fluent("PAIRFL.1").acyclic
    # on a symmetric pair fluent the override is ignored, as the draw is never made
    symmetric = _world(
        "tiny",
        {"pair_fluents": {"fluents": {"PAIRFL.1": {"symmetry": "symmetric", "acyclic": True}}}},
    )
    assert not symmetric.definition.runtime().pair_fluent("PAIRFL.1").acyclic


def test_generation_draws_conditions_on_adds_on_acyclic_pair_fluents() -> None:
    """With every effect conditional, some add on the general acyclic pair fluent is
    conditional in some seed; it carries the chain literal in its precondition, and the runtime
    agrees with the brute-force evaluator on it in random states, with no loop formed."""
    every_effect = {"event_types": {"effects": {"conditional_share": 1.0}}}
    found = False
    for seed in (3, 5, 1, 2, 4):
        result = _world("tiny", GENERAL_ACYCLIC, every_effect, seed=seed)
        runtime = result.definition.runtime()
        conditional = _conditional_adds_on_acyclic(runtime)
        if not conditional:
            continue
        found = True
        for et, effect in conditional:
            assert effect.fluent == "PAIRFL.1"
            # the compiled literal alone: the quota chain_rules and the chain kind of the
            # pool draw chain literals of their own since stage d7b
            chain = [
                lit
                for lit in et.precondition
                if isinstance(lit, PairLiteral) and lit.kind == COMPUTED_CHAIN and lit.compiled
            ]
            assert [lit.text for lit in chain] == [
                f"NOT CHAIN.PAIRFL.1({effect.second}, {effect.role})"
            ]
            assert chain[0].origin == ACYCLIC_ORIGIN
            assert not keeps_no_condition(effect, runtime.pair_fluents)
        _check_conditional_adds_against_brute_force(
            result, [et.label for et, _ in conditional], np.random.default_rng(seed), 300
        )
        for history in _generator(result).run(7, 200, STATS_STREAM):
            for state in replay(runtime, history):
                fluent = runtime.pair_fluent("PAIRFL.1")
                matrix = np.asarray(state.pairs[runtime.pair_index("PAIRFL.1")], dtype=bool)
                assert profile_violations(fluent, matrix) == []
        break
    assert found, "no conditional add on the acyclic pair fluent in five seeds"


# ---------------------------------------------------------------------------------------------
# The chain kind in the drawn pool (stage d7a, Jon's ruling WM.156)
# ---------------------------------------------------------------------------------------------

NO_ACYCLIC = {"parts": {"attachment": 0}, "pair_fluents": {"acyclic_share": 0.0}}
"""The tiny world without an acyclic pair fluent: its attachment (acyclic, as every carrying
pair fluent) off, and the acyclic share at 0."""
CHAIN_KINDS = {"pair": 0.6, "same": 0.1, "some": 0.3, "partners": 0.05, "chain": 20}
"""Kind weights under which nearly every drawn pair literal of a two-place event type is
replaced by a chain literal."""
CHAIN_POOL = {
    "pair_fluents": {"same_rules": 0, "chain_rules": 0, "literal_kinds": CHAIN_KINDS},
    "event_types": {"preconditions": {"pair_share": 1.0}},
}
"""The quota ``same_rules`` runs first and fills the two-place event types' pair slots with
``SAME`` on the location fluent (WM.132), so the tests turn it off, and the quota ``chain_rules``
(stage d7b) places a chain literal that is no replacement, so they turn it off too, and draw
every precondition literal as a pair literal, to see the kind land."""


def _drawn_chain_literals(result: WorldResult) -> dict[str, list[PairLiteral]]:
    """The chain literals of the preconditions that are not compiled, by leaf event type."""
    return {
        et.label: [
            lit
            for lit in et.precondition
            if isinstance(lit, PairLiteral) and lit.kind == COMPUTED_CHAIN and not lit.compiled
        ]
        for et in result.event_types.leaves
    }


def _chain_conditions(result: WorldResult) -> list[tuple[str, PairLiteral]]:
    return [
        (et.label, lit)
        for et in result.event_types.leaves
        for effect in et.effects
        for lit in effect.condition
        if isinstance(lit, PairLiteral) and lit.kind == COMPUTED_CHAIN
    ]


def test_the_chain_kind_is_on_in_tiny_and_default_and_off_in_the_example_worlds() -> None:
    """Since stage d7b (WM.161, WM.162) the chain kind's weight 0.3 is the code's default and
    ``tiny.yaml`` and ``default.yaml`` list it; the example worlds of the earlier stages write
    0 out."""
    assert config_from_mapping({}, source="<test>").pair_fluents.literal_kinds["chain"] == 0.3
    for name in ("tiny", "default"):
        assert load_config(DATA / f"{name}.yaml").pair_fluents.literal_kinds["chain"] == 0.3
    for name in ("tiny_pairs", "tiny_place_chain", "tiny_carry", "tiny_assembly", "tiny_chain"):
        assert load_config(DATA / f"{name}.yaml").pair_fluents.literal_kinds["chain"] == 0
    with pytest.raises(ConfigError, match="literal_kinds"):
        config_from_mapping(
            _deep_update(_mapping("tiny"), {"pair_fluents": {"literal_kinds": {"chains": 1}}}),
            source="<test>",
        )


def test_without_an_acyclic_pair_fluent_the_chain_kind_reads_nothing() -> None:
    """The tiny world's one acyclic pair fluent is its attachment (carrying always): with the
    attachment off and the acyclic share at 0 the chain kind has nothing to read."""
    plain = _world("tiny", NO_ACYCLIC)
    weighted = _world("tiny", NO_ACYCLIC, {"pair_fluents": {"literal_kinds": CHAIN_KINDS}})
    assert weighted.rule_set_id == plain.rule_set_id
    chain_stats = {
        k: v for k, v in weighted.event_types.pair_stats.items() if k.startswith("chain")
    }
    assert chain_stats and all(v == 0 for k, v in chain_stats.items() if k != "chain_rules_short")
    assert chain_stats["chain_rules_short"] == weighted.config.pair_fluents.chain_rules == 1


def test_the_chain_kind_replaces_pair_literals_at_its_share_from_its_own_part() -> None:
    zero = _world(
        "tiny",
        GENERAL_ACYCLIC,
        CHAIN_POOL,
        {"pair_fluents": {"literal_kinds": {**CHAIN_KINDS, "chain": 0}}},
    )
    assert zero.event_types.pair_stats.get("chain_replacement_draws", 0) == 0
    assert not any(_drawn_chain_literals(zero).values())
    high = _world("tiny", GENERAL_ACYCLIC, CHAIN_POOL)
    stats = high.event_types.pair_stats
    assert stats["chain_replacement_draws"] > 0
    assert stats["chain_replacements"] > 0
    found = {label: lits for label, lits in _drawn_chain_literals(high).items() if lits}
    assert found
    # an event-type feature's literal, inherited by every event type with the feature, is
    # never replaced by a chain literal (as WM.145 keeps SAME between entities out of them)
    assert not any(
        isinstance(lit, PairLiteral) and lit.kind == COMPUTED_CHAIN
        for lit in high.event_types.feature_preconditions.values()
        if lit is not None
    )
    runtime = high.definition.runtime()
    acyclic = {f.label for f in runtime.pair_fluents if f.acyclic}
    by_label = {et.label: et for et in high.event_types.event_types}
    for label, literals in found.items():
        assert by_label[label].arity == 2
        for lit in literals:
            assert lit.pair_fluent in acyclic
            assert lit.fact == chain_label(lit.pair_fluent)
            assert set(lit.roles) == {"agent", "patient"}
            assert lit.origin is None
    assert high.stats["computed"]["literals"]["preconditions"]["chain"] >= sum(
        len(lits) for lits in found.values()
    )
    # the kind draws from the part world:acyclic:chain: the event types that got no replacement
    # are those of the world with the weight 0 (the pair literal drawn before the replacement
    # is the same draw), but for the fix-ups a changed precondition sets off
    on = {et["label"]: et for et in high.definition.record()["event_types"]}
    off = {et["label"]: et for et in zero.definition.record()["event_types"]}
    unchanged = [label for label in on if label not in found and on[label] == off[label]]
    assert len(unchanged) >= len(on) - len(found) - 4
    # the runtime and the brute-force evaluator agree on the legal bindings of the event types
    # that read a drawn chain literal, in random states
    record, entities, _ = fixture_inputs(high.definition)
    brute = BruteForce(record, entities, fixture_places(high.definition) or ())
    rng = np.random.default_rng(20261226)
    legal = 0
    for _ in range(40):
        state = _random_state(runtime, rng)
        brute_state = _brute_state(runtime, state)
        numeric = _brute_numeric(runtime, state)
        pairs = _brute_pairs(runtime, state)
        for label in found:
            got = [_labels(runtime, label, b) for b in legal_bindings(runtime, state, label)]
            assert got == brute.legal_bindings(label, brute_state, None, numeric, pairs), label
            legal += len(got)
    assert legal > 0


def test_the_chain_kind_replaces_condition_literals_from_its_own_part() -> None:
    """With every effect conditional and every condition literal a pair literal, some condition
    of some seed gets a chain literal over the event type's two roles, from
    ``world:acyclic:chain_conditions``."""
    every = {
        "event_types": {
            "effects": {
                "conditional_share": 1.0,
                "condition_kinds": {"feature": 0, "fluent": 0, "numeric": 0, "pair": 1.0},
            }
        },
        # with pair conditions alone, the conditional carrier the quota conditional_rules
        # (the stage d7b follow-up, WM.168) would make can draw no condition
        "pair_fluents": {"carry": {"conditional_rules": 0}},
    }
    draws = replacements = 0
    for seed in (1, 2, 3, 4, 5):
        result = _world("tiny", GENERAL_ACYCLIC, CHAIN_POOL, every, seed=seed)
        stats = result.event_types.pair_stats
        draws += stats["chain_condition_replacement_draws"]
        replacements += stats["chain_condition_replacements"]
        conditions = _chain_conditions(result)
        # a replaced condition on an event-type feature's effect reaches the leaves that
        # keep the effect, and a dropped effect takes its condition with it
        on_features = [
            lit
            for effect in result.event_types.feature_effects.values()
            if effect is not None
            for lit in effect.condition
            if isinstance(lit, PairLiteral) and lit.kind == COMPUTED_CHAIN
        ]
        dropped = sum(
            v
            for k, v in result.event_types.stats.items()
            if k.startswith("effects_dropped") or k == "conditions_dropped"
        )
        assert len(conditions) + len(on_features) >= stats["chain_condition_replacements"] - dropped
        runtime = result.definition.runtime()
        acyclic = {f.label for f in runtime.pair_fluents if f.acyclic}
        for label, lit in conditions:
            assert result.event_types.event_type(label).arity == 2
            assert lit.pair_fluent in acyclic and lit.fact == chain_label(lit.pair_fluent)
            assert set(lit.roles) == {"agent", "patient"}
        assert result.stats["computed"]["literals"]["conditions"]["chain"] == len(conditions)
    assert draws > 0
    assert replacements > 0


# ---------------------------------------------------------------------------------------------
# The quota chain_rules (stage d7b, WM.163)
# ---------------------------------------------------------------------------------------------


def test_the_quota_gives_chain_rules_two_place_event_types_a_chain_literal(
    tiny: WorldResult,
) -> None:
    """``pair_fluents.chain_rules`` two-place event types carry a chain literal on an acyclic
    pair fluent between entities, drawn as a quota literal (not compiled, not a replacement);
    the statistics count the quota, and the record carries the literal."""
    quota = tiny.config.pair_fluents.chain_rules
    assert quota == 1
    assert len(tiny.event_types.chain_quota) == quota
    runtime = tiny.definition.runtime()
    acyclic = {f.label for f in runtime.pair_fluents if f.acyclic and not f.location}
    assert acyclic
    by_label = {et.label: et for et in tiny.event_types.event_types}
    for label, literal in tiny.event_types.chain_quota.items():
        et = by_label[label]
        assert et.arity == 2 and not et.category and not et.explicit
        assert literal.kind == COMPUTED_CHAIN and not literal.compiled
        assert literal.pair_fluent in acyclic and literal.fact == chain_label(literal.pair_fluent)
        assert set(literal.roles) == {"agent", "patient"}
        assert literal in et.precondition
        record = next(e for e in tiny.definition.record()["event_types"] if e["label"] == label)
        assert literal.record() in record["precondition"]["literals"]
    fix_ups = tiny.stats["pair_fluents"]["fix_ups"]
    assert fix_ups["chain_rules_added"] == quota and fix_ups["chain_rules_short"] == 0
    block = tiny.stats["pair_fluents"]["chain_rules"]
    assert block["added"] == quota and block["short"] == 0
    assert block["two_place_requiring_chain"] >= quota
    # the quota's literals are among the drawn chain literals, which the chain kind adds to
    drawn = _drawn_chain_literals(tiny)
    for label, literal in tiny.event_types.chain_quota.items():
        assert literal in drawn[label]


def test_the_chain_quota_draws_from_its_own_part_and_changes_nothing_else(
    tiny: WorldResult,
) -> None:
    """With ``chain_rules`` 0 the event types are those of the quota world with the quota's
    literals removed, record for record (the quota draws from ``world:acyclic:chain_rules``,
    a part of its own), and every other draw is unchanged."""
    none = _world("tiny", {"pair_fluents": {"chain_rules": 0}})
    assert none.stats["pair_fluents"]["fix_ups"]["chain_rules_added"] == 0
    assert not none.event_types.chain_quota
    on = {et["label"]: et for et in tiny.definition.record()["event_types"]}
    off = {et["label"]: et for et in none.definition.record()["event_types"]}
    assert set(on) == set(off)
    for label, record in on.items():
        if label in tiny.event_types.chain_quota:
            literal = tiny.event_types.chain_quota[label].record()
            others = [lit for lit in record["precondition"]["literals"] if lit != literal]
            assert others == off[label]["precondition"]["literals"]
            assert record["effects"] == off[label]["effects"]
        else:
            assert record == off[label], label
    assert none.fluents.rules == tiny.fluents.rules
    assert none.pair_fluents.fluents == tiny.pair_fluents.fluents


def test_the_chain_quotas_literal_is_kept_through_the_redraws(tiny: WorldResult) -> None:
    """A never-legal redraw of the quota's event type draws its own literals again and keeps
    the quota's chain literal, as it keeps the literals of ``same_rules`` and
    ``adjacent_rules``."""
    streams = WorldStreams(tiny.config.seed)
    labels = list(tiny.event_types.chain_quota)
    derived_initial = derived_initial_values(
        tiny.fluents, tiny.taxonomy, tiny.numeric, tiny.pair_fluents
    )
    redrawn = redraw_preconditions(
        tiny.event_types,
        labels,
        tiny.fluents,
        tiny.config,
        {label: streams.part("preconditions", label) for label in labels},
        derived_initial,
        tiny.numeric,
        {label: streams.part("numeric_preconditions", label) for label in labels},
        tiny.pair_fluents,
        {label: streams.part("pair_preconditions", label) for label in labels},
        [e for et in tiny.places.event_types for e in et.effects],  # type: ignore[union-attr]
        links=tiny.definition.runtime().links,
    )
    for label, literal in tiny.event_types.chain_quota.items():
        after = redrawn.event_type(label).precondition
        assert literal in after
        assert (
            sum(
                1
                for lit in after
                if isinstance(lit, PairLiteral) and lit.kind == COMPUTED_CHAIN and not lit.compiled
            )
            == 1
        )
    assert redrawn.chain_quota == tiny.event_types.chain_quota


def test_a_quota_the_candidates_cannot_fill_is_reported_short() -> None:
    """A world without an acyclic pair fluent between entities draws nothing and reports the
    whole quota short; a quota above the number of fitting event types reports the rest."""
    none = _world("tiny", NO_ACYCLIC)
    assert not any(f.acyclic for f in none.definition.runtime().pair_fluents)
    fix_ups = none.stats["pair_fluents"]["fix_ups"]
    assert fix_ups["chain_rules_added"] == 0 and fix_ups["chain_rules_short"] == 1
    assert none.stats["pair_fluents"]["chain_rules"] == {
        "added": 0,
        "short": 1,
        "two_place_requiring_chain": 0,
    }
    assert not none.event_types.chain_quota
    many = _world("tiny", {"pair_fluents": {"chain_rules": 50}})
    added = many.stats["pair_fluents"]["fix_ups"]["chain_rules_added"]
    assert added == len(many.event_types.chain_quota) >= 1
    assert many.stats["pair_fluents"]["fix_ups"]["chain_rules_short"] == 50 - added
    binary = [et for et in many.event_types.binary if not et.explicit]
    assert added <= len(binary)


def test_chain_rules_is_read_validated_and_listed() -> None:
    """``chain_rules`` is a count, 1 by default (WM.163), listed in the resolved block; the
    tiny and default worlds carry 1, and the example worlds of the earlier stages write 0."""
    defaults = config_from_mapping({}, source="<test>")
    assert defaults.pair_fluents.chain_rules == 1
    assert defaults.pair_fluents.resolved()["chain_rules"] == 1
    with pytest.raises(ConfigError, match="chain_rules"):
        config_from_mapping(
            _deep_update(_mapping("tiny"), {"pair_fluents": {"chain_rules": -1}}),
            source="<test>",
        )
    with pytest.raises(ConfigError, match="chain_rules"):
        config_from_mapping(
            _deep_update(_mapping("tiny"), {"pair_fluents": {"chain_rules": 0.5}}),
            source="<test>",
        )
    for name in ("tiny", "default"):
        assert load_config(DATA / f"{name}.yaml").pair_fluents.chain_rules == 1
    for name in ("tiny_pairs", "tiny_place_chain", "tiny_carry", "tiny_assembly", "tiny_chain"):
        assert load_config(DATA / f"{name}.yaml").pair_fluents.chain_rules == 0
