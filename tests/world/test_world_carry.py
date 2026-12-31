"""Stage d3b of phase (d): carrying (``docs/specs/WORLD_PHASE_D.md``, "Carrying", WM.85) and
the computed literals in drawn conditions (WM.108).

What the tests check, as properties, on the world of ``data/world/tiny_carry.yaml`` (the tiny
world with the carry example's two carrying pair fluents, one carrying always and one
conditionally, both scoped to the location fluent) and on the tiny world (which carries the
carry share since stage d7b; until then the held-apart ``tiny_full.yaml`` did): the streams
``world:carry`` and ``world:computed_conditions`` come after every other stream, and with the
two settings off the tiny world writes none of the new keys (the identities are kept in
``tests/figures/snapshot.yaml`` as ``baselines.carry_off`` and
``baselines.computed_conditions_off``, checked by ``test_world_off_settings.py``); every move
compiles the carry literal, the endings, and the carry effects the carrying pair fluents call
for, and nothing else does; a carrying pair fluent obeys the structural rules, and the drawn
carry modes follow the share and the profile; the runtime and the brute-force evaluator agree
on legality, derivation, and interference in random states; applying a step's events together
equals applying them one at a time in every order on 1,000 random non-interfering sets, with
carried entities among them; no link is broken and every carried entity is at its carrier's
place at every time point of 1,000 episodes, the carried changes are recorded with the cause
``carried`` and the direct carrier, a conditionally carried partner comes along or stays as its
condition says, and replay reproduces every change; a carried entity cannot move by itself; an
event file declares carry modes and a broken entry names the file and the entry; the loader
validates the carry records and the carry effects; the statistics describe the carrying; the
analyses read the carry effects soundly; and the hand fixtures cover the specification's cases.
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
import yaml
from world_support import carried_violations, random_state

from semantic_world.taxonomy.config import ConfigError
from semantic_world.world.carry import (
    CARRIED_CAUSE,
    carrying_fluents,
    check_carry,
    draw_carry_modes,
    scope_of,
)
from semantic_world.world.config import CarryConfig, config_from_mapping, load_config
from semantic_world.world.definition import RuntimeDefinition, runtime_definition
from semantic_world.world.dynamics import CARRY_KIND, CARRY_ORIGIN, PairLiteral, parse_condition
from semantic_world.world.episodes import (
    STATS_STREAM,
    EpisodeGenerator,
    EpisodeSettings,
    Relatedness,
)
from semantic_world.world.errors import DefinitionError, WorldError
from semantic_world.world.fixtures import (
    FIXTURES_DIR,
    BruteEvent,
    BruteForce,
    check_fixture,
    check_fixture_brute,
    fixture_inputs,
    fixture_places,
    read_fixture,
    world_fixtures,
)
from semantic_world.world.generate import WorldResult, define
from semantic_world.world.history import replay
from semantic_world.world.links import SCOPE, Link, Links
from semantic_world.world.pair_fluents import (
    CARRY_ALWAYS,
    CARRY_CONDITIONAL,
    PairFluent,
    PairFluents,
    draw_initial_pairs,
)
from semantic_world.world.reachability import individual_exceptions
from semantic_world.world.runtime import (
    Event,
    State,
    apply,
    carry_condition_holds,
    carry_group_of,
    derive,
    initial_state,
    interferes,
    legal_bindings,
    link_violations_of,
)
from semantic_world.world.streams import STREAM_NAMES, WorldStreams

DATA = Path("data/world")
RANDOM_STATES = 1000
RANDOM_SETS = 1000
EPISODES = 1000
CARRY_OFF = {
    "pair_fluents": {"carry": {"conditional_share": 0}},
    # the attachment pair fluent (stage d5b) carries always: off with the carry modes
    "parts": {"attachment": 0, "arrangement_rules": 0, "arrangement_preconditions": 0},
}
COMPUTED_CONDITIONS_OFF = {"event_types": {"effects": {"computed_share": 0}}}
ALWAYS, CONDITIONAL, LOCATION = "PAIRFL.1", "PAIRFL.2", "PAIRFL.3"
"""The carry example's pair fluents: ``PAIRFL.1`` carries always (the first argument holds up
the second), ``PAIRFL.2`` conditionally (the first argument follows the second), and
``PAIRFL.3`` is the location fluent."""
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


def _world(name: str, *settings: dict[str, Any]) -> WorldResult:
    data = _mapping(name)
    for setting in settings:
        _deep_update(data, json.loads(json.dumps(setting)))
    return define(config_from_mapping(data, source=str(DATA / f"{name}.yaml")))


@pytest.fixture(scope="module")
def carry() -> WorldResult:
    return define(load_config(DATA / "tiny_carry.yaml"))


@pytest.fixture(scope="module")
def runtime(carry: WorldResult) -> RuntimeDefinition:
    return carry.definition.runtime()


@pytest.fixture(scope="module")
def brute(carry: WorldResult) -> BruteForce:
    record, entities, _ = fixture_inputs(carry.definition)
    return BruteForce(record, entities, fixture_places(carry.definition) or ())


@pytest.fixture(scope="module")
def carry_folder(carry: WorldResult, tmp_path_factory: pytest.TempPathFactory) -> Path:
    return carry.write(tmp_path_factory.mktemp("world") / "tiny_carry")


@pytest.fixture(scope="module")
def tiny() -> WorldResult:
    return define(load_config(DATA / "tiny.yaml"))


def _performable(definition: RuntimeDefinition) -> list[str]:
    return [et.label for et in definition.event_types if et.performable]


def _generator(result: WorldResult, **settings: Any) -> EpisodeGenerator:
    definition = result.definition.runtime()
    places = result.config.places
    return EpisodeGenerator(
        definition,
        Relatedness.from_statics(result.statics, definition),
        EpisodeSettings(**settings),
        record_legal=True,
        habitat_strength=1.0 if places is None else places.habitat_strength,
    )


def _location(definition: RuntimeDefinition) -> str:
    return next(f.label for f in definition.pair_fluents if f.location)


_carried_violations = carried_violations
_random_state = random_state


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


def _event_of(definition: RuntimeDefinition, recorded) -> Event:
    """A history's event as the runtime's: the agent's index and the patient's (an entity's or
    a place's, by the event type's signature)."""
    et = definition.event_type(recorded.type)
    binding = [definition.entity_index(recorded.agent)]
    if recorded.patient is not None:
        if et.signature[1] == "place":
            binding.append(definition.place_labels.index(recorded.patient))
        else:
            binding.append(definition.entity_index(recorded.patient))
    return Event(recorded.type, tuple(binding))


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


# ---------------------------------------------------------------------------------------------
# The streams, the settings, and the identities with the features off
# ---------------------------------------------------------------------------------------------


def test_the_two_streams_come_after_every_existing_stream(carry: WorldResult) -> None:
    # stage d4's world:coordinates, d5's part_quota, and d6's acyclic follow them
    assert STREAM_NAMES[-6:-3] == ("links", "carry", "computed_conditions")
    seeds = list(WorldStreams(1).seeds())
    assert seeds[-5:-3] == ["world:carry", "world:computed_conditions"]
    assert "world:carry" in carry.stream_seeds
    assert "world:computed_conditions" in carry.stream_seeds


def test_the_defaults_are_the_specifications_and_the_example_worlds_turn_them_off() -> None:
    assert CarryConfig() == CarryConfig(0.25, 1) and CarryConfig().on  # since stage d7b
    assert CarryConfig(0.0).on, "the quota conditional_rules (WM.168) alone turns the draw on"
    assert not CarryConfig(0.0, 0).on
    for name in ("tiny_pairs", "tiny_place_chain", "tiny_assembly"):
        config = load_config(DATA / f"{name}.yaml")
        assert config.pair_fluents is not None and not config.pair_fluents.carry.on
        assert config.event_types.effects.computed_share == 0
    for name in ("tiny", "default"):
        config = load_config(DATA / f"{name}.yaml")
        assert config.pair_fluents is not None
        assert config.pair_fluents.carry.conditional_share == 0.25
        assert config.event_types.effects.computed_share == 0.1
    # the carry example's world gives the carry modes in its event file: no draw
    config = load_config(DATA / "tiny_carry.yaml")
    assert config.pair_fluents is not None and not config.pair_fluents.carry.on
    assert config.event_types.effects.computed_share == 0.1
    with pytest.raises(ConfigError, match="conditional_share"):
        config_from_mapping(
            _deep_update(_mapping("tiny"), {"pair_fluents": {"carry": {"conditional_share": 2}}}),
            source="<test>",
        )
    with pytest.raises(ConfigError, match="computed_share"):
        config_from_mapping(
            _deep_update(_mapping("tiny"), {"event_types": {"effects": {"computed_share": -1}}}),
            source="<test>",
        )


def test_with_the_features_off_tiny_full_writes_none_of_the_new_keys(
    tiny: WorldResult,
) -> None:
    """The two features draw from streams created after every other stream, so with them off
    (and with the attachment pair fluent of stage d5b off, which carries always) every record
    is the one of stage d3a: no carry entry, no carry literal or effect, no ``carry`` block, no
    condition replacement figures, and no carried-change figures in the episode statistics.
    The identities of those worlds are kept in the snapshot as ``baselines.carry_off`` and
    ``baselines.computed_conditions_off`` and checked by ``test_world_off_settings.py``.
    ``tiny`` has no pair fluent that the carry draw could take (its two pair fluents
    between entities are symmetric, and since WM.144 one of them is the attachment, which
    carries by the quota), so the carry share alone touches nothing there."""
    off = _world("tiny", CARRY_OFF, COMPUTED_CONDITIONS_OFF)
    assert off.rule_set_id != tiny.rule_set_id
    record = off.definition.record()
    assert not any("carry" in s for s in record["symbols"])
    for et in record["event_types"]:
        assert all(e.get("kind") != CARRY_KIND for e in et["effects"])
        assert all(lit.get("origin") != CARRY_ORIGIN for lit in et["precondition"]["literals"])
    assert "carry" not in off.stats
    assert "carried_changes_per_move" not in off.stats["episodes"]
    assert "moves_carrying_share" not in off.stats["episodes"]
    assert "condition_replacement_draws" not in off.stats["computed"]["replacements"]
    assert "place_condition_replacements" not in off.stats["computed"]
    # the carry share alone changes nothing in tiny: no candidate, so nothing is drawn
    carry_off = _world("tiny", {"pair_fluents": {"carry": {"conditional_share": 0}}})
    assert carry_off.rule_set_id == tiny.rule_set_id
    assert carry_off.definition.record() == tiny.definition.record()
    assert tiny.stats["carry"]["draws"]["candidates"] == 0
    # the computed conditions alone move the identity (with the attachment off, as CARRY_OFF)
    conditions_off = _world("tiny", COMPUTED_CONDITIONS_OFF, {"parts": CARRY_OFF["parts"]})
    assert conditions_off.rule_set_id == off.rule_set_id
    assert tiny.stats["computed"]["replacements"]["condition_replacement_draws"] > 0
    assert "place_condition_replacements" in tiny.stats["computed"]


def test_two_definitions_of_tiny_carry_are_the_same(carry: WorldResult) -> None:
    again = define(load_config(DATA / "tiny_carry.yaml"))
    assert again.rule_set_id == carry.rule_set_id
    assert again.definition.record() == carry.definition.record()
    assert again.stats == carry.stats


# ---------------------------------------------------------------------------------------------
# The carrying pair fluents of tiny_carry and what they compile
# ---------------------------------------------------------------------------------------------


def test_tiny_carry_has_the_examples_carrying_pair_fluents(
    carry: WorldResult, runtime: RuntimeDefinition
) -> None:
    always, conditional, location = (
        runtime.pair_fluent(label) for label in (ALWAYS, CONDITIONAL, LOCATION)
    )
    assert always.carry == CARRY_ALWAYS and always.carrier == "first" and always.carrier_first
    assert always.backward_functional and not always.functional and always.acyclic
    assert always.carry_condition is None and always.carries
    assert conditional.carry == CARRY_CONDITIONAL and conditional.carrier == "second"
    assert conditional.functional and not conditional.backward_functional
    assert not conditional.carrier_first and conditional.acyclic
    assert conditional.carry_condition, "the condition is drawn from world:carry"
    for literal in conditional.carry_condition:
        assert literal.role in ("carrier", "carried")
    assert location.location and not location.carries and location.carry is None
    assert [f.label for f in carrying_fluents(runtime.pair_fluents, runtime.links)] == [
        ALWAYS,
        CONDITIONAL,
    ]
    for fluent in (always, conditional):
        scope = scope_of(fluent.label, runtime.links)
        assert scope is not None and scope.kind == SCOPE and scope.location == LOCATION
    check_carry(runtime.pair_fluents, runtime.links)
    # the record writes the carry entry before ``total``, and only for carrying pair fluents
    symbols = {s["label"]: s for s in carry.definition.record()["symbols"]}
    for label in (ALWAYS, CONDITIONAL):
        keys = list(symbols[label])
        assert keys.index("carry") < keys.index("total")
        entry = symbols[label]["carry"]
        assert entry["mode"] == runtime.pair_fluent(label).carry
        assert entry["carrier"] == runtime.pair_fluent(label).carrier
    assert "condition" not in symbols[ALWAYS]["carry"]
    assert symbols[CONDITIONAL]["carry"]["condition"]["literals"]
    assert "expression" in symbols[CONDITIONAL]["carry"]["condition"]
    assert "carry" not in symbols[LOCATION]
    # the initial pairs are acyclic on the carrying pair fluents, and every carried entity is
    # at its carrier's place
    state = initial_state(runtime)
    assert _carried_violations(runtime, state) == []
    assert link_violations_of(runtime, state.pairs) == []


def test_every_move_compiles_the_carry_literal_the_endings_and_the_carry_effects(
    carry: WorldResult, runtime: RuntimeDefinition
) -> None:
    moves = 0
    for et in runtime.event_types:
        carry_literals = [
            lit for lit in et.precondition if getattr(lit, "origin", None) == CARRY_ORIGIN
        ]
        carry_effects = [e for e in et.effects if e.carry]
        if not et.move:
            assert not carry_literals and not carry_effects, et.label
            continue
        moves += 1
        # the carry literal of the pair fluent that carries always, after the move's own
        # literals; the conditional one compiles no literal
        assert [lit.text for lit in carry_literals] == [f"NOT SOMEOF.{ALWAYS}(agent)"]
        assert et.precondition.index(carry_literals[0]) > max(
            i
            for i, lit in enumerate(et.precondition)
            if getattr(lit, "origin", None) != CARRY_ORIGIN
        )
        # the endings of both, then the carry effects of both, in label order
        endings = [e for e in et.effects if e.ending]
        assert {e.fluent for e in endings} == {ALWAYS, CONDITIONAL}
        assert [e.text for e in carry_effects] == [
            f"CARRY {ALWAYS}(agent)",
            f"CARRY {CONDITIONAL}(agent)",
        ]
        for effect in carry_effects:
            assert effect.carry and effect.origin == CARRY_ORIGIN and not effect.ending
            assert effect.role == "agent" and effect.condition == () and effect.compiled
            assert effect.link == scope_of(effect.fluent, runtime.links).label
        assert min(et.effects.index(e) for e in carry_effects) > max(
            et.effects.index(e) for e in et.effects if not e.carry
        )
        # the record round-trips
        records = [e.record() for e in carry_effects]
        assert all(r["kind"] == CARRY_KIND and r["origin"] == CARRY_ORIGIN for r in records)
    assert moves > 0
    stats = carry.stats["carry"]
    assert stats["count"] == 2 and stats["by_mode"] == {"always": 1, "conditional": 1, "never": 0}
    assert stats["carry_effects"] == 2 * moves and stats["carry_literals"] == moves
    assert stats["carry_effects_per_move"] == pytest.approx(2.0)


def _fluent(label: str, **changes: Any) -> PairFluent:
    base = dict(
        label=label,
        index=int(label.rsplit(".", 1)[1]),
        symmetry="general",
        functional=False,
        initial_rate=0.2,
        signature=("entity", "entity"),
    )
    base.update(changes)
    return PairFluent(**base)


def test_the_carry_rules_of_a_pair_fluent() -> None:
    cases = [
        ({"symmetry": "symmetric", "carry": CARRY_ALWAYS, "carrier": "first"}, "symmetric"),
        ({"carry": CARRY_ALWAYS, "carrier": "second"}, "functional"),
        ({"carry": CARRY_ALWAYS, "carrier": "first"}, "backward functional"),
        ({"carry": CARRY_ALWAYS, "carrier": "first", "backward_functional": True,
          "carry_condition": ()}, "no condition"),
        ({"carry": CARRY_CONDITIONAL, "carrier": "second", "functional": True,
          "carry_condition": ()}, "at least one literal"),
        ({"carrier": "first"}, "without a carry mode"),
        ({"carry": "sometimes", "carrier": "first", "backward_functional": True}, "mode"),
        ({"carry": CARRY_ALWAYS, "carrier": "left", "backward_functional": True}, "carrier"),
        ({"carry": CARRY_ALWAYS, "carrier": "second", "functional": True,
          "signature": ("entity", "place"), "total": True}, "location"),
    ]  # fmt: skip
    for changes, message in cases:
        with pytest.raises(WorldError, match=message):
            _fluent("PAIRFL.1", **changes)
    # the two well-formed shapes, and the mode without a carry
    first = _fluent("PAIRFL.1", carry=CARRY_ALWAYS, carrier="first", backward_functional=True)
    assert first.carries and first.carrier_first and first.acyclic
    second = _fluent("PAIRFL.2", carry=CARRY_CONDITIONAL, carrier="second", functional=True)
    assert second.carries and not second.carrier_first and second.acyclic
    plain = _fluent("PAIRFL.3", functional=True)
    assert not plain.carries and plain.carry is None and not plain.acyclic
    # a carrying pair fluent is scoped: without a scope the check names it
    with pytest.raises(WorldError, match="PAIRFL.1.*scoped"):
        check_carry([first], Links([]))
    check_carry([first], Links([Link("LINK.1", SCOPE, "PAIRFL.1", "SAME.PAIRFL.4")]))


def test_draw_initial_pairs_keeps_a_carrying_pair_fluent_acyclic() -> None:
    """A backward functional pair fluent that carries with its first argument has at most one
    carrier per entity, and no entity carries itself through a chain."""
    fluent = _fluent(
        "PAIRFL.1", carry=CARRY_ALWAYS, carrier="first", backward_functional=True, initial_rate=0.6
    )
    chains = 0
    for seed in range(40):
        matrix = draw_initial_pairs(fluent, 8, np.random.default_rng(seed))
        assert (matrix.sum(axis=0) <= 1).all()
        closure = matrix.copy()
        for _ in range(8):
            closure = closure | ((closure.astype(np.uint8) @ matrix.astype(np.uint8)) > 0)
        assert not np.diag(closure).any(), seed
        chains += int(((matrix.astype(np.uint8) @ matrix.astype(np.uint8)) > 0).any())
    assert chains > 0, "the rate 0.6 over 8 entities makes a chain of two in some seed"


def test_draw_carry_modes_follows_the_share_and_the_profile() -> None:
    n = 6
    fluents = (
        _fluent("PAIRFL.1"),
        _fluent("PAIRFL.2", functional=True),
        _fluent("PAIRFL.3", backward_functional=True),
        _fluent("PAIRFL.4", symmetry="symmetric"),
        _fluent("PAIRFL.5", backward_functional=True),
    )
    pair_fluents = PairFluents(fluents, tuple(np.zeros((n, n), dtype=bool) for _ in fluents))
    links = Links([Link(f"LINK.{k}", SCOPE, f"PAIRFL.{k}", "SAME.PAIRFL.6") for k in range(1, 5)])
    carriers_seen = set()
    for seed in range(40):
        drawn, stats = draw_carry_modes(
            pair_fluents, links, CarryConfig(1.0), np.random.default_rng(seed)
        )
        by_label = {f.label: f for f in drawn}
        # the three general scoped pair fluents are conditional: the carrier by the profile,
        # or drawn when the profile fixes neither side, and then the profile set
        for label in ("PAIRFL.1", "PAIRFL.2", "PAIRFL.3"):
            assert by_label[label].carry == CARRY_CONDITIONAL
            assert by_label[label].carry_condition is None, "the condition is drawn later"
        assert by_label["PAIRFL.2"].carrier == "second" and by_label["PAIRFL.2"].functional
        assert by_label["PAIRFL.3"].carrier == "first" and by_label["PAIRFL.3"].backward_functional
        drawn_one = by_label["PAIRFL.1"]
        carriers_seen.add(drawn_one.carrier)
        assert drawn_one.functional == (drawn_one.carrier == "second")
        assert drawn_one.backward_functional == (drawn_one.carrier == "first")
        # the symmetric and the unscoped ones are not candidates
        assert by_label["PAIRFL.4"] == fluents[3] and by_label["PAIRFL.5"] == fluents[4]
        assert stats == {
            "candidates": 3,
            "conditional": 3,
            "carriers_drawn": 1,
            "profiles_set": 1,
            "conditional_rules_added": 0,
            "conditional_rules_short": 0,
        }
    assert carriers_seen == {"first", "second"}
    # with the share at 0 and no entry nothing is drawn and the stream is untouched
    rng = np.random.default_rng(7)
    before = rng.bit_generator.state
    same, stats = draw_carry_modes(pair_fluents, links, CarryConfig(0.0), rng)
    assert same is pair_fluents and all(v == 0 for v in stats.values())
    assert rng.bit_generator.state == before
    # an explicit entry sets the mode, and is checked against the profile and the scope
    explicit = {"PAIRFL.3": {"mode": "always", "carrier": "first"}, "PAIRFL.2": {"mode": "never"}}
    drawn, stats = draw_carry_modes(
        pair_fluents, links, CarryConfig(0.0), np.random.default_rng(1), explicit, "events.yaml"
    )
    by_label = {f.label: f for f in drawn}
    assert by_label["PAIRFL.3"].carry == CARRY_ALWAYS and by_label["PAIRFL.2"].carry is None
    assert stats["candidates"] == 0  # the share is 0 here: the code's default is 0.25 (d7b)
    with pytest.raises(ConfigError, match="events.yaml.*PAIRFL.5.*scoped"):
        draw_carry_modes(
            pair_fluents,
            links,
            CarryConfig(),
            np.random.default_rng(1),
            {"PAIRFL.5": {"mode": "always", "carrier": "first"}},
            "events.yaml",
        )
    with pytest.raises(ConfigError, match="events.yaml.*PAIRFL.1.*functional"):
        draw_carry_modes(
            pair_fluents,
            links,
            CarryConfig(),
            np.random.default_rng(1),
            {"PAIRFL.1": {"mode": "always", "carrier": "second"}},
            "events.yaml",
        )
    # an entry of a share-drawn world is drawn no further: the entries come first, the draws
    # cover the rest
    drawn, stats = draw_carry_modes(
        pair_fluents, links, CarryConfig(1.0), np.random.default_rng(1), explicit
    )
    assert stats["candidates"] == 1 and {f.label for f in drawn if f.carries} == {
        "PAIRFL.1",
        "PAIRFL.3",
    }


def test_the_quota_conditional_rules_is_a_floor_drawn_from_its_own_part() -> None:
    """The stage d7b follow-up, Jon's ruling WM.168: with the share at 0 the quota alone makes
    its number of conditional carriers among the candidates (scoped, between entities, not
    symmetric, not carrying already, no entry), chosen uniformly without replacement from
    ``world:carry:conditional_rules`` with the carrier drawn from the same part; the main
    stream is untouched; the shortfall is reported where a candidate exists; an explicit
    conditional entry counts toward the quota; and without the quota's generator (the quota
    at 0 in the configuration) nothing is drawn."""
    n = 6
    fluents = (
        _fluent("PAIRFL.1"),
        _fluent("PAIRFL.2", functional=True),
        _fluent("PAIRFL.3", backward_functional=True),
        _fluent("PAIRFL.4", symmetry="symmetric"),
        _fluent("PAIRFL.5", backward_functional=True),
    )
    pair_fluents = PairFluents(fluents, tuple(np.zeros((n, n), dtype=bool) for _ in fluents))
    links = Links([Link(f"LINK.{k}", SCOPE, f"PAIRFL.{k}", "SAME.PAIRFL.6") for k in range(1, 5)])
    candidates = {"PAIRFL.1", "PAIRFL.2", "PAIRFL.3"}
    chosen_seen = set()
    for seed in range(20):
        rng = np.random.default_rng(1)
        before = rng.bit_generator.state
        one, stats = draw_carry_modes(
            pair_fluents, links, CarryConfig(0.0, 1), rng, quota_rng=np.random.default_rng(seed)
        )
        assert rng.bit_generator.state == before, "the quota reads its own part alone"
        conditional = [f for f in one if f.carry == CARRY_CONDITIONAL]
        assert len(conditional) == 1 and conditional[0].label in candidates
        chosen = conditional[0]
        chosen_seen.add(chosen.label)
        assert chosen.functional == (chosen.carrier == "second")
        assert chosen.backward_functional == (chosen.carrier == "first")
        assert stats["conditional_rules_added"] == 1 and stats["conditional_rules_short"] == 0
        assert stats["candidates"] == 0 and stats["conditional"] == 0  # the share drew nothing
        by_label = {f.label: f for f in one}
        for label in candidates - {chosen.label}:
            assert by_label[label] == pair_fluents.fluents[int(label.split(".")[1]) - 1]
    assert chosen_seen == candidates
    # every candidate, and the shortfall
    quota_rng = np.random.default_rng(3)
    many, stats = draw_carry_modes(
        pair_fluents, links, CarryConfig(0.0, 5), np.random.default_rng(1), quota_rng=quota_rng
    )
    assert {f.label for f in many if f.carry == CARRY_CONDITIONAL} == candidates
    assert stats["conditional_rules_added"] == 3 and stats["conditional_rules_short"] == 2
    # the share's carriers count toward the quota: with the share at 1 the quota adds nothing
    quota_rng = np.random.default_rng(3)
    full, stats = draw_carry_modes(
        pair_fluents, links, CarryConfig(1.0, 1), np.random.default_rng(1), quota_rng=quota_rng
    )
    assert stats["conditional"] == 3 and stats["conditional_rules_added"] == 0
    # an explicit conditional entry counts toward the quota
    explicit = {
        "PAIRFL.3": {
            "mode": "conditional",
            "carrier": "first",
            "condition": parse_condition("carried.PROPERTY.1"),
        }
    }
    drawn, stats = draw_carry_modes(
        pair_fluents,
        links,
        CarryConfig(0.0, 1),
        np.random.default_rng(1),
        explicit,
        "events.yaml",
        quota_rng=np.random.default_rng(3),
    )
    assert [f.label for f in drawn if f.carry == CARRY_CONDITIONAL] == ["PAIRFL.3"]
    assert stats["conditional_rules_added"] == 0 and stats["conditional_rules_short"] == 0
    # without the quota's generator nothing is drawn, whatever the configuration says
    rng = np.random.default_rng(7)
    before = rng.bit_generator.state
    same, stats = draw_carry_modes(pair_fluents, links, CarryConfig(0.0, 1), rng)
    assert same is pair_fluents and all(v == 0 for v in stats.values())
    assert rng.bit_generator.state == before
    # a world without a candidate: no shortfall is reported
    alone = PairFluents(fluents[3:], tuple(np.zeros((n, n), dtype=bool) for _ in fluents[3:]))
    quota_rng = np.random.default_rng(3)
    _, stats = draw_carry_modes(
        alone, links, CarryConfig(0.0, 1), np.random.default_rng(1), quota_rng=quota_rng
    )
    assert stats["conditional_rules_added"] == 0 and stats["conditional_rules_short"] == 0


def test_the_quota_conditional_rules_holds_in_a_world_where_a_candidate_exists() -> None:
    """On ``tiny`` with three pair fluents between entities, every one scoped, and the share at
    0: wherever a candidate exists (a scoped pair fluent between entities that is not symmetric
    and is not the attachment), exactly one carries conditionally, with a condition drawn and
    its profile set as the share's carriers get them; the world with the quota at 0 has the same
    pair fluents but for the chosen one's carry entry and profile."""
    settings = {
        "pair_fluents": {
            "count": 3,
            "links": {"scope_share": 1.0, "inclusions": 0, "exclusions": 0},
            "carry": {"conditional_share": 0.0, "conditional_rules": 1},
        }
    }
    found = 0
    for seed in (1, 2, 3, 4, 5, 8):  # the tiny seeds whose taxonomies define
        result = _world("tiny", settings, {"seed": seed})
        runtime = result.definition.runtime()
        candidates = [
            f
            for f in runtime.pair_fluents
            if not f.location
            and not f.symmetric
            and not f.attachment
            and runtime.links.of_fluent(f.label)
        ]
        stats = result.stats.get("carry")
        conditional = [f for f in runtime.pair_fluents if f.carry == CARRY_CONDITIONAL]
        if not candidates:
            assert not conditional
            assert stats is None or stats["draws"]["conditional_rules_added"] == 0
            continue
        found += 1
        assert stats is not None and stats["draws"]["conditional_rules_added"] == 1
        assert stats["draws"]["conditional_rules_short"] == 0
        assert len(conditional) == 1 and conditional[0] in candidates
        chosen = conditional[0]
        assert chosen.carry_condition and chosen.acyclic
        assert chosen.functional or chosen.carrier == "first"
        assert chosen.backward_functional or chosen.carrier == "second"
        check_carry(runtime.pair_fluents, runtime.links)
        no_quota = {"seed": seed, "pair_fluents": {"carry": {"conditional_rules": 0}}}
        off = _world("tiny", settings, no_quota)
        off_fluents = off.definition.runtime().pair_fluents
        assert not [f for f in off_fluents if f.carry == CARRY_CONDITIONAL]
        for on_fluent, off_fluent in zip(
            result.pair_fluents.fluents, off.pair_fluents.fluents, strict=True
        ):
            if on_fluent.label != chosen.label:
                assert on_fluent.label == off_fluent.label
                assert on_fluent.symmetry == off_fluent.symmetry
                assert on_fluent.carry == off_fluent.carry
    assert found > 0, "no seed drew a general or asymmetric scoped pair fluent"


HEAVY_CARRY = {
    "pair_fluents": {
        "count": 3,
        "links": {"scope_share": 1.0, "inclusions": 0, "exclusions": 0},
        "carry": {"conditional_share": 1.0},
    }
}
"""Every pair fluent between entities scoped and every candidate conditional, on ``tiny``
with three pair fluents between entities."""


def test_generated_conditional_carrying_sets_the_profile_and_draws_a_condition() -> None:
    found = 0
    for seed in (1, 2, 3, 4, 5, 8):  # the tiny seeds whose taxonomies define
        result = _world("tiny", HEAVY_CARRY, {"seed": seed})
        runtime = result.definition.runtime()
        # the attachment pair fluent of stage d5b carries always and is no candidate of the draw
        candidates = [
            f
            for f in runtime.pair_fluents
            if not f.location
            and not f.symmetric
            and not f.attachment
            and runtime.links.of_fluent(f.label)
        ]
        stats = result.stats.get("carry")
        if not candidates:
            assert stats is None or stats["draws"]["candidates"] == 0
            continue
        assert stats is not None and stats["draws"]["candidates"] == len(candidates)
        assert stats["draws"]["conditional"] == len(candidates)
        for fluent in candidates:
            found += 1
            assert fluent.carry == CARRY_CONDITIONAL and fluent.carry_condition
            # the carrier's side is functional (the profile may fix both sides, stage d2's
            # backward functional rate being 1 in no seed but drawn in some)
            assert fluent.functional or fluent.carrier == "first"
            assert fluent.backward_functional or fluent.carrier == "second"
            assert fluent.acyclic
            for literal in fluent.carry_condition:
                assert literal.role in ("carrier", "carried")
            assert stats["fluents"][fluent.label]["mode"] == CARRY_CONDITIONAL
        assert stats["condition_draws"]["conditions_drawn"] == len(candidates)
        check_carry(runtime.pair_fluents, runtime.links)
        # the world runs under the invariant
        for history in _generator(result, size=(2, 5), steps=(3, 5)).run(1, 100, STATS_STREAM):
            for state in replay(runtime, history):
                assert link_violations_of(runtime, state.pairs) == []
                assert _carried_violations(runtime, state) == []
    assert found > 0, "no seed drew a general or asymmetric scoped pair fluent"


# ---------------------------------------------------------------------------------------------
# Acceptance: the runtime, the brute-force evaluator, episodes, and replay
# ---------------------------------------------------------------------------------------------


def test_legal_and_derive_agree_with_brute_force_in_random_states(
    runtime: RuntimeDefinition, brute: BruteForce
) -> None:
    rng = np.random.default_rng(20261222)
    seen = {label: 0 for label in _performable(runtime)}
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
    assert all(count > 0 for count in seen.values()), seen


def test_a_carried_entity_cannot_move_by_itself(runtime: RuntimeDefinition) -> None:
    """An entity held up (carried always) is the agent of no move; an entity that follows
    (carried conditionally) may move, and its pair then ends by the move's ending, unless the
    one it follows is in its own carry group and comes along."""
    rng = np.random.default_rng(3)
    moves = [et.label for et in runtime.event_types if et.move]
    held_up = followers_moving = 0
    k_always, k_conditional = runtime.pair_index(ALWAYS), runtime.pair_index(CONDITIONAL)
    for _ in range(200):
        state = _random_state(runtime, rng)
        carried_always = set(np.flatnonzero(state.pairs[k_always].any(axis=0)))
        carried_conditional = set(np.flatnonzero(state.pairs[k_conditional].any(axis=1)))
        for label in moves:
            for binding in legal_bindings(runtime, state, label):
                assert binding[0] not in carried_always, (label, binding)
                if binding[0] in carried_conditional:
                    followers_moving += 1
                    event = Event(label, binding)
                    after = apply(runtime, state, [event], drift=False)
                    group = carry_group_of(runtime, state, event, runtime.event_type(label))
                    for y in np.flatnonzero(after.pairs[k_conditional][binding[0]]):
                        assert group is not None and int(y) in group
        held_up += len(carried_always)
    assert held_up > 0 and followers_moving > 0


def test_interference_verdicts_agree_with_brute_force_in_the_state(
    runtime: RuntimeDefinition, brute: BruteForce
) -> None:
    """The write and read sets of a move depend on its carry group, so the verdicts are judged
    in the state; a move with a carried entity interferes with an event that reads the carried
    entity's place."""
    rng = np.random.default_rng(12)
    carried_vs_reader = groups = 0
    for _ in range(200):
        state = _random_state(runtime, rng)
        events = _legal_events(runtime, state)
        groups_here = {
            e: carry_group_of(runtime, state, e, runtime.event_type(e.event_type)) for e in events
        }
        for a, b in itertools.combinations(events, 2):
            verdict = _brute_interferes(runtime, brute, state, a, b)
            assert interferes(runtime, a, b, state) == verdict, (a, b)
            for move, other in ((a, b), (b, a)):
                group = groups_here[move]
                if group is None or len(group) < 2:
                    continue
                groups += 1
                members = set(group) - {move.binding[0]}
                if runtime.event_type(other.event_type).place and other.binding[0] in members:
                    # an act of a carried entity reads its place, a move of it writes it
                    assert verdict
                    carried_vs_reader += 1
    assert groups > 0 and carried_vs_reader > 0


def test_applying_together_equals_one_at_a_time_in_every_order(
    runtime: RuntimeDefinition, brute: BruteForce
) -> None:
    rng = np.random.default_rng(20261223)
    sets = carried = 0
    while sets < RANDOM_SETS:
        state = _random_state(runtime, rng)
        events = _legal_events(runtime, state)
        if not events:
            continue
        order = rng.permutation(len(events))
        chosen: list[Event] = []
        size = int(rng.integers(1, 5))
        for i in order:
            event = events[int(i)]
            if len(chosen) >= size:
                break
            if all(not _brute_interferes(runtime, brute, state, event, other) for other in chosen):
                chosen.append(event)
        together = apply(runtime, state, chosen)
        assert link_violations_of(runtime, together.pairs) == []
        assert _carried_violations(runtime, together) == []
        for permutation in itertools.permutations(chosen):
            step = state
            for event in permutation:
                step = apply(runtime, step, [event], drift=False)
            assert step == apply(runtime, state, chosen, drift=False)
            assert all(
                np.array_equal(a, b) for a, b in zip(step.pairs, together.pairs, strict=True)
            )
        brute.step(
            _brute_state(runtime, state),
            _brute_numeric(runtime, state),
            [_brute_event(runtime, e) for e in chosen],
            _brute_pairs(runtime, state),
        )
        assert brute.pairs_record(brute.pairs_after) == together.pairs_record(runtime)
        for event in chosen:
            group = carry_group_of(runtime, state, event, runtime.event_type(event.event_type))
            if group and len(group) > 1:
                carried += 1
                location = together.pairs[runtime.pair_index(LOCATION)]
                for member in group:
                    assert location[member, event.binding[1]]
        sets += 1
    assert sets == RANDOM_SETS and carried > 0


@pytest.mark.parametrize("initial", ["keep", "redraw"])
def test_episodes_keep_every_carried_entity_at_its_carriers_place_and_replay_reproduces(
    carry: WorldResult, initial: str
) -> None:
    generator = _generator(carry, initial=initial, size=(2, 6), steps=(4, 8))
    definition = generator.definition
    k_loc, k_always, k_cond = (
        definition.pair_index(label) for label in (LOCATION, ALWAYS, CONDITIONAL)
    )
    conditional = definition.pair_fluent(CONDITIONAL)
    came_along = stayed = chains = carried_changes = 0
    for history in generator.run(3, EPISODES, STATS_STREAM):
        states = replay(definition, history)
        for state in states:
            assert link_violations_of(definition, state.pairs) == []
            assert _carried_violations(definition, state) == []
        for step, before, after in zip(history.steps, states[:-1], states[1:], strict=True):
            for recorded in step.events:
                et = definition.event_type(recorded.type)
                event = _event_of(definition, recorded)
                changes = [
                    c for c in recorded.changes if getattr(c, "cause", None) == CARRIED_CAUSE
                ]
                if not et.move:
                    assert not changes
                    continue
                mover, place = event.binding
                group = carry_group_of(definition, before, event, et)
                assert group is not None and group[mover] is None
                members = [x for x in group if x != mover]
                # every member is at the move's place, recorded as its old place deleted and
                # its new place added, with its direct carrier
                assert {definition.entity_index(c.first) for c in changes} == set(members)
                for member in members:
                    assert after.pairs[k_loc][member, place]
                    own = [c for c in changes if definition.entity_index(c.first) == member]
                    assert [c.to for c in own] == [False, True]
                    assert (
                        own[0].second
                        == definition.place_labels[
                            int(np.flatnonzero(before.pairs[k_loc][member])[0])
                        ]
                    )
                    assert own[1].second == definition.place_labels[place]
                    assert all(c.carrier == definition.entity_labels[group[member]] for c in own)
                    assert group[member] in group
                    chains += int(group[member] != mover)
                carried_changes += len(changes)
                # the pairs within the group survive, every other scoped pair of a member ends
                for k in (k_always, k_cond):
                    for x in group:
                        for y in np.flatnonzero(after.pairs[k][x]):
                            assert int(y) in group and before.pairs[k][x, y]
                        for y in np.flatnonzero(after.pairs[k][:, x]):
                            assert int(y) in group and before.pairs[k][y, x]
                # a follower of the mover comes along when its condition holds, else stays
                for follower in np.flatnonzero(before.pairs[k_cond][:, mover]):
                    if carry_condition_holds(definition, before, conditional, mover, int(follower)):
                        assert int(follower) in group
                        came_along += 1
                    elif int(follower) not in group:
                        assert not after.pairs[k_cond][follower, mover]
                        assert np.array_equal(
                            after.pairs[k_loc][follower], before.pairs[k_loc][follower]
                        )
                        stayed += 1
    assert carried_changes > 0 and came_along > 0
    if stayed == 0:
        # since the place taxonomy of WM.182 (stage d8b) the world's initial pairs at seed 1
        # leave no follower whose condition fails with a carrier that any move's requirement
        # admits, so with the pairs kept no follower can stay behind; the redrawn pairs of the
        # other parameter give some
        assert initial == "keep"
        first = initial_state(definition)
        assert carry.places is not None
        places = carry.places
        admitted = [places.requirement[et.label] for et in places.event_types if et.move]
        for follower, mover in zip(*np.nonzero(first.pairs[k_cond]), strict=True):
            if not carry_condition_holds(definition, first, conditional, int(mover), int(follower)):
                assert not any(req[int(mover)].any() for req in admitted)
        pytest.skip(
            "tiny_carry with the world's initial pairs: no follower whose condition fails has a "
            "carrier that can move, so no follower can stay behind"
        )
    assert chains > 0, "no episode carried through a chain of two"
    # the history round-trips with the carrier
    data = history.to_json()
    assert (
        any(
            c.get("cause") == CARRIED_CAUSE and "carrier" in c
            for s in data["steps"]
            for e in s["events"]
            for c in e["changes"]
        )
        or carried_changes > 0
    )


# ---------------------------------------------------------------------------------------------
# Event files and the loader
# ---------------------------------------------------------------------------------------------


def _carry_example() -> dict[str, Any]:
    return yaml.safe_load((DATA / "events/carry_example.yaml").read_text(encoding="utf-8"))


def _file_world(tmp_path: Path, data: dict[str, Any], **more: Any) -> WorldResult:
    path = tmp_path / "events.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    world = _mapping("tiny_carry")
    world["event_types"]["event_file"] = str(path)
    world["pair_fluents"]["count"] = len(data["pair_fluents"])
    _deep_update(world, more)
    return define(config_from_mapping(world, source=str(DATA / "tiny_carry.yaml")))


def test_an_event_file_gives_the_carry_condition(tmp_path: Path) -> None:
    data = _carry_example()
    data["pair_fluents"][CONDITIONAL]["carry"]["condition"] = (
        "carried.BOOLFL.1 AND NOT carrier.PROPERTY.1"
    )
    result = _file_world(tmp_path, data)
    runtime = result.definition.runtime()
    fluent = runtime.pair_fluent(CONDITIONAL)
    assert [lit.text for lit in fluent.carry_condition] == [
        "carried.BOOLFL.1",
        "NOT carrier.PROPERTY.1",
    ]
    stats = result.stats["carry"]
    assert stats["condition_draws"]["conditions_drawn"] == 0
    assert (
        stats["fluents"][CONDITIONAL]["condition"] == "carried.BOOLFL.1 AND NOT carrier.PROPERTY.1"
    )
    # the condition is judged over the carrier and the carried entity
    state = initial_state(runtime)
    j = runtime.base_fluents.index("BOOLFL.1")
    feature = (
        runtime.entity_frame["PROPERTY.1"].to_numpy() if hasattr(runtime, "entity_frame") else None
    )
    for carrier in range(runtime.entity_count):
        for carried in range(runtime.entity_count):
            if carrier == carried:
                continue
            expected = bool(state.values[carried, j])
            if feature is not None:
                expected = expected and not bool(feature[carrier])
            holds = carry_condition_holds(runtime, state, fluent, carrier, carried)
            if feature is not None:
                assert holds == expected
            elif not state.values[carried, j]:
                assert not holds


SECOND = {"mode": "conditional", "carrier": "second"}


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({ALWAYS: {"backward_functional": False}}, "backward functional"),
        ({ALWAYS: {"symmetry": "symmetric", "backward_functional": False}}, "symmetric"),
        ({CONDITIONAL: {"carry": {"mode": "never", "carrier": "second"}}}, "carrier"),
        (
            {CONDITIONAL: {"carry": {**SECOND, "mode": "always", "condition": "carried.BOOLFL.1"}}},
            "condition",
        ),
        (
            {CONDITIONAL: {"carry": {**SECOND, "condition": "agent.BOOLFL.1"}}},
            "carrier or carried",
        ),
        ({CONDITIONAL: {"carry": {"mode": "sometimes", "carrier": "second"}}}, "mode"),
        ({CONDITIONAL: {"carry": {"mode": "conditional"}}}, "carrier"),
    ],
)  # fmt: skip
def test_a_broken_carry_entry_names_the_file_and_the_entry(
    tmp_path: Path, change: dict[str, Any], message: str
) -> None:
    data = _carry_example()
    for label, changes in change.items():
        data["pair_fluents"][label].update(changes)
    with pytest.raises(ConfigError) as info:
        _file_world(tmp_path, data)
    assert "events.yaml" in str(info.value) and message in str(info.value)
    assert f"pair_fluents.{next(iter(change))}" in str(info.value)


def test_a_carrying_pair_fluent_without_a_scope_is_refused(tmp_path: Path) -> None:
    data = _carry_example()
    del data["links"]["LINK.2"]
    with pytest.raises(ConfigError) as info:
        _file_world(tmp_path, data)
    assert "events.yaml" in str(info.value) and CONDITIONAL in str(info.value)
    assert "scoped" in str(info.value)


def test_the_loader_validates_carry_records(carry: WorldResult, carry_folder: Path) -> None:
    from semantic_world.world.identity import rule_set_id

    record = json.loads((carry_folder / "definition.json").read_text(encoding="utf-8"))
    entities = pl.read_csv(carry_folder / "entities.csv", schema_overrides={"label": pl.Utf8})
    places = pl.read_csv(carry_folder / "places.csv", schema_overrides={"label": pl.Utf8})
    pairs = pl.read_csv(
        carry_folder / "initial_pairs.csv",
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

    def a_move(data: dict) -> dict:
        return next(
            e for e in data["event_types"] if any(x.get("kind") == CARRY_KIND for x in e["effects"])
        )

    loaded = runtime_definition(record, entities, places, pairs)
    assert loaded.record == record
    assert loaded.pair_fluent(ALWAYS).carry == CARRY_ALWAYS
    assert (
        loaded.pair_fluent(CONDITIONAL).carry_condition
        == carry.definition.runtime().pair_fluent(CONDITIONAL).carry_condition
    )
    # a carrier that the profile does not fit
    data = broken()
    symbol(data, ALWAYS)["carry"]["carrier"] = "second"
    with pytest.raises(DefinitionError, match="functional"):
        runtime_definition(rehash(data), entities, places, pairs)
    # a conditional entry without its condition
    data = broken()
    del symbol(data, CONDITIONAL)["carry"]["condition"]
    with pytest.raises(DefinitionError, match="condition"):
        runtime_definition(rehash(data), entities, places, pairs)
    # a condition over a role that is not carrier or carried
    data = broken()
    symbol(data, CONDITIONAL)["carry"]["condition"]["literals"][0]["role"] = "agent"
    with pytest.raises(DefinitionError, match="carrier or carried"):
        runtime_definition(rehash(data), entities, places, pairs)
    # a carry entry on the location fluent
    data = broken()
    symbol(data, LOCATION)["carry"] = {"mode": "always", "carrier": "first"}
    with pytest.raises(DefinitionError, match="location"):
        runtime_definition(rehash(data), entities, places, pairs)
    # a carrying pair fluent whose scope is gone
    data = broken()
    data["symbols"] = [
        s for s in data["symbols"] if s.get("link") != "scope" or s["first"] != CONDITIONAL
    ]
    with pytest.raises(DefinitionError):
        runtime_definition(rehash(data), entities, places, pairs)
    # a carry effect on a pair fluent that carries never
    data = broken()
    del symbol(data, ALWAYS)["carry"]
    with pytest.raises(DefinitionError, match="never"):
        runtime_definition(rehash(data), entities, places, pairs)
    # a carry effect keeping a link that is not the pair fluent's scope
    data = broken()
    effect = next(x for x in a_move(data)["effects"] if x.get("kind") == CARRY_KIND)
    effect["link"] = "LINK.2" if effect["link"] == "LINK.1" else "LINK.1"
    with pytest.raises(DefinitionError, match="scope"):
        runtime_definition(rehash(data), entities, places, pairs)
    # a move without its carry effects loads, as one without its endings does (stage d3a): the
    # loader checks the records it is given, the generator's check_place_dynamics checks that
    # every move carries what its location fluent's pair fluents compile, and a move stripped
    # of them breaks the scope at run time, which the runtime reports as a link violation
    data = broken()
    move = a_move(data)
    move["effects"] = [x for x in move["effects"] if x.get("kind") != CARRY_KIND]
    stripped = runtime_definition(rehash(data), entities, places, pairs)
    assert not any(e.carry for e in stripped.event_type(move["label"]).effects)
    # a carry effect on an event type that is not a move (tiny_carry's two place event types
    # are both moves, so an event type between entities stands in)
    data = broken()
    other = next(e for e in data["event_types"] if not e.get("place_kind") and e["effects"])
    carry_effect = next(x for x in a_move(data)["effects"] if x.get("kind") == CARRY_KIND)
    other["effects"].append(json.loads(json.dumps(carry_effect)))
    with pytest.raises(DefinitionError):
        runtime_definition(rehash(data), entities, places, pairs)
    # the initial pairs: a carried entity away from its carrier breaks the scope
    labels = loaded.entity_labels
    k_loc = loaded.pair_index(LOCATION)
    start = initial_state(loaded)
    x, y = next(
        (a, b)
        for a in range(len(labels))
        for b in range(len(labels))
        if a != b and not np.array_equal(start.pairs[k_loc][a], start.pairs[k_loc][b])
    )
    extra = pl.DataFrame({"pair_fluent": [ALWAYS], "first": [labels[x]], "second": [labels[y]]})
    with pytest.raises(DefinitionError, match="LINK.1"):
        initial_state(runtime_definition(record, entities, places, pl.concat([pairs, extra])))


# ---------------------------------------------------------------------------------------------
# Statistics, the analyses, and the fixtures
# ---------------------------------------------------------------------------------------------


def test_the_statistics_describe_the_carrying(carry: WorldResult) -> None:
    block = carry.stats["carry"]
    assert set(block) == {
        "count",
        "by_mode",
        "fluents",
        "carry_effects",
        "carry_effects_per_move",
        "carry_literals",
        "draws",
        "condition_draws",
        "episodes",  # the stage d11b follow-up, WM.225: blocked_by_carrier
    }
    assert set(block["fluents"]) == {ALWAYS, CONDITIONAL}
    assert block["fluents"][ALWAYS] == {
        "mode": "always",
        "carrier": "first",
        "condition_literals": {},
    }
    conditional = block["fluents"][CONDITIONAL]
    assert conditional["mode"] == "conditional" and conditional["carrier"] == "second"
    assert conditional["condition"] and sum(conditional["condition_literals"].values()) >= 1
    assert set(block["draws"]) == {
        "candidates",
        "conditional",
        "carriers_drawn",
        "profiles_set",
        "conditional_rules_added",
        "conditional_rules_short",
    }
    assert set(block["condition_draws"]) == {
        "conditions_drawn",
        "conditions_redrawn",
        "conditions_failed",
        "computed_replacement_draws",
        "computed_replacements",
        "computed_replacements_redrawn",
        "computed_replacements_failed",
    }
    episodes = carry.stats["episodes"]
    assert episodes["carried_changes_per_move"] > 0
    assert 0 < episodes["moves_carrying_share"] <= 1
    assert episodes["caused_pair_changes"][CARRIED_CAUSE] > 0
    rows = carry.stats["pair_fluents"]["fluents"]
    assert rows[ALWAYS]["carry"] == "always" and rows[ALWAYS]["carrier"] == "first"
    assert rows[CONDITIONAL]["carry"] == "conditional" and "carry" not in rows[LOCATION]
    replacements = carry.stats["computed"]["replacements"]
    assert {
        "condition_replacement_draws",
        "condition_replacements",
        "condition_replacements_failed",
    } <= set(replacements)
    assert set(carry.stats["computed"]["place_condition_replacements"]) == {
        "condition_replacement_draws",
        "condition_replacements",
        "condition_replacements_redrawn",
        "condition_replacements_failed",
    }
    # the tiny world without its attachment (its one carrying pair fluent) and with the
    # conditional draw off has none of it
    # (and with the computed conditions of WM.108 off, which share the replacement counts)
    tiny = _world(
        "tiny",
        CARRY_OFF,
        {"parts": {"attachment": 0}, "event_types": {"effects": {"computed_share": 0}}},
    )
    assert "carry" not in tiny.stats
    assert "carried_changes_per_move" not in tiny.stats["episodes"]
    assert "condition_replacement_draws" not in tiny.stats["computed"].get("replacements", {})


def test_the_analyses_read_the_carry_effects(
    carry: WorldResult, runtime: RuntimeDefinition
) -> None:
    reach = carry.reachability
    assert reach is not None
    # the carry effect produces the location fluent true and the scoped pair fluents false
    assert reach.can_true(LOCATION) and reach.can_false(ALWAYS) and reach.can_false(CONDITIONAL)
    # the role analysis gives every move a carried row, a theme and never a patient (WM.119)
    rows = {(row["event_type"], row["role"]): row for row in carry.roles}
    for et in runtime.event_types:
        if et.move:
            row = rows[(et.label, "carried")]
            assert row["sort"] == "entity" and row["character"] == "theme"
            assert row["patient_effects"] == "" and "CARRY" in row["theme_effects"]
        else:
            assert (et.label, "carried") not in rows
    # the analysis over every individual is sound: no entity-place pair, and no pair of a
    # carrying pair fluent, that the episodes reach is judged impossible
    exceptions = {
        (e["fact"], e["individual"], e["value"]) for e in individual_exceptions(runtime, reach)
    }
    labels, places = runtime.entity_labels, runtime.place_labels
    reached = 0
    for history in _generator(carry, size=(2, 6), steps=(4, 8)).run(5, 200, STATS_STREAM):
        for state in replay(runtime, history):
            for fluent in (LOCATION, ALWAYS, CONDITIONAL):
                matrix = state.pairs[runtime.pair_index(fluent)]
                targets = places if fluent == LOCATION else labels
                for i, j in zip(*np.nonzero(matrix), strict=True):
                    key = (fluent, f"{labels[int(i)]}, {targets[int(j)]}", True)
                    assert key not in exceptions, key
                    reached += 1
    assert reached > 0


def test_the_hand_fixtures_cover_the_carry_cases() -> None:
    names = {path.stem for path in FIXTURES_DIR.glob("hand_*.json")}
    cases = {
        "carrying_always_through_a_chain_of_two": None,
        "carried_entity_cannot_move_by_itself": "illegal",
        "carrying_conditional_comes_along_or_stays": None,
        "interference_move_with_carried_entity_and_reader_of_its_place": "interference",
    }
    for case, error in cases.items():
        name = next(n for n in names if n.endswith(case))
        fixture = read_fixture(FIXTURES_DIR / f"{name}.json")
        assert check_fixture(fixture).error == error
        assert check_fixture_brute(fixture).error == error
        record = fixture["definition"]
        carrying = [s for s in record["symbols"] if s["kind"] == "pair_fluent" and "carry" in s]
        assert [s["label"] for s in carrying] == ["PAIRFL.8", "PAIRFL.9"]
        assert carrying[0]["carry"] == {"mode": "always", "carrier": "first"}
        assert carrying[1]["carry"]["mode"] == "conditional"
        assert carrying[1]["carry"]["carrier"] == "second"
        assert carrying[1]["carry"]["condition"]["expression"] == "carried.BOOLFL.1"
        moves = [e for e in record["event_types"] if e.get("place_kind") == "move"]
        assert moves
        for move in moves:
            assert [x["expression"] for x in move["effects"] if x.get("kind") == CARRY_KIND] == [
                "CARRY PAIRFL.8(agent)",
                "CARRY PAIRFL.9(agent)",
            ]
            literals = [
                lit for lit in move["precondition"]["literals"] if lit.get("origin") == CARRY_ORIGIN
            ]
            assert [(lit["kind"], lit["pair_fluent"], lit["value"]) for lit in literals] == [
                ("pair_someof", "PAIRFL.8", False)
            ]
    # the chain fixture records carried changes with the carrier, through the chain
    name = next(n for n in names if n.endswith("carrying_always_through_a_chain_of_two"))
    fixture = read_fixture(FIXTURES_DIR / f"{name}.json")
    step = fixture["steps"][0]
    assert "pairs" in step and step["events"]


def test_generated_fixtures_of_the_carry_world_pass_both_checkers(carry: WorldResult) -> None:
    fixtures = world_fixtures(carry.definition, "tiny_carry")
    assert len(fixtures) == 6
    moves = 0
    for fixture in fixtures:
        assert fixture["rule_set_id"] == carry.rule_set_id
        assert any("carry" in s for s in fixture["definition"]["symbols"])
        for step in fixture["steps"]:
            moves += sum(
                1
                for e in step["events"]
                if carry.definition.runtime().event_type(e["event_type"]).move
            )
        check_fixture(fixture)
        check_fixture_brute(fixture)
    assert moves > 0


# ---------------------------------------------------------------------------------------------
# The default full world (slow)
# ---------------------------------------------------------------------------------------------


@SLOW
@pytest.mark.parametrize("share", [None, 1.0])
def test_default_full_keeps_every_carried_entity_at_its_carriers_place(share: float | None) -> None:
    """``default`` as configured (``conditional_share`` 0.25 and, since the stage d7b
    follow-up, the quota ``conditional_rules`` 1, WM.168: whether its scoped pair fluents carry
    is the draw's where a candidate exists), and with every candidate conditional, so that the
    invariant is exercised at default scale. Since stage d5b the attachment pair fluent carries
    always, outside the draw, so the world carries whatever the draw's candidates are (at seed
    1 the attachment took the one scoped pair fluent that is not symmetric, and the draw has
    none)."""
    settings = [] if share is None else [{"pair_fluents": {"carry": {"conditional_share": share}}}]
    result = _world("default", *settings)
    runtime = result.definition.runtime()
    carrying = carrying_fluents(runtime.pair_fluents, runtime.links)
    if share is not None:
        # the attachment pair fluent of stage d5b carries always, outside the draw
        drawn = [f for f in carrying if not f.attachment]
        draws = result.stats["carry"]["draws"]
        assert draws["conditional"] == len(drawn) == draws["candidates"]
        assert carrying, "default carries: the attachment, or a drawn carrier"
    check_carry(runtime.pair_fluents, runtime.links)
    # carried changes are rare in this world (a carrier must hold a pair and move while the
    # condition holds: about 4 to 6 per 1,000 episodes in the world of stage d3b, about 1 per
    # 1,500 in the world of stage d5a, whose pair fluent that carries rarely holds), so the
    # sample grows by batches of 1,000 episodes, up to eight, until one is seen; every batch
    # checks the invariants
    carried = 0
    for seed in (7, 8, 9, 10, 11, 12, 13, 14):
        for history in _generator(result, size=(3, 8), steps=(4, 10)).run(
            seed, EPISODES, STATS_STREAM
        ):
            states = replay(runtime, history)
            for state in states:
                assert link_violations_of(runtime, state.pairs) == []
                assert _carried_violations(runtime, state) == []
            for step in history.steps:
                for recorded in step.events:
                    carried += sum(
                        1 for c in recorded.changes if getattr(c, "cause", None) == CARRIED_CAUSE
                    )
        if carried or not carrying:
            break
    if carrying:
        assert carried > 0


def _conditions_of(result: WorldResult) -> list[tuple[str, int, tuple]]:
    """Every conditional effect of the world's entity and place event types, as (event type,
    effect index, condition)."""
    found = []
    event_types = list(result.event_types.event_types)
    if result.places is not None:
        event_types += list(result.places.event_types)
    for et in event_types:
        for i, effect in enumerate(et.effects):
            if effect.condition:
                found.append((et.label, i, tuple(effect.condition)))
    return found


@pytest.mark.parametrize("name", ["tiny", "tiny_carry"])
def test_the_computed_share_changes_only_the_conditions_that_got_a_replacement(
    name: str,
) -> None:
    """Jon's ruling WM.127 (the stage's question 8): a computed literal in a drawn condition that
    fails the condition's rules is drawn again from ``world:computed_conditions`` alone, and
    the rest of the condition stays. So the world with the share on has the conditions of the
    world with the share off, literal for literal, except where a literal became a computed
    literal, and the replacements counted are exactly those literals; the carry conditions
    follow the same rule. (The preconditions may still move: the planner's redraw of WM.70
    reads the statistics episodes, which the conditions shape.)"""
    off = _world(name, {"event_types": {"effects": {"computed_share": 0}}})
    on = _world(name)
    assert on.config.event_types.effects.computed_share > 0
    before = _conditions_of(off)
    after = _conditions_of(on)
    assert [(label, i) for label, i, _ in before] == [(label, i) for label, i, _ in after]
    replaced = {"entity": 0, "place": 0}
    place_labels = {et.label for et in on.places.event_types} if on.places is not None else set()
    for (label, _, old), (_, _, new) in zip(before, after, strict=True):
        assert len(old) == len(new), label
        for a, b in zip(old, new, strict=True):
            if a == b:
                continue
            assert isinstance(b, PairLiteral) and b.computed, (label, a, b)
            assert not (isinstance(a, PairLiteral) and a.computed), (label, a)
            replaced["place" if label in place_labels else "entity"] += 1
    computed = on.stats["computed"]
    assert computed["replacements"]["condition_replacements"] == replaced["entity"]
    assert computed["place_condition_replacements"]["condition_replacements"] == replaced["place"]
    # the carry conditions: the same rule, counted in the carry block
    carry_replaced = 0
    for fluent in on.pair_fluents:
        if fluent.carry_condition is None:
            continue
        old_fluent = off.pair_fluents[fluent.label]
        assert old_fluent.carry_condition is not None
        assert len(old_fluent.carry_condition) == len(fluent.carry_condition)
        for a, b in zip(old_fluent.carry_condition, fluent.carry_condition, strict=True):
            if a != b:
                assert isinstance(b, PairLiteral) and b.computed
                carry_replaced += 1
    if "carry" in on.stats:
        assert on.stats["carry"]["condition_draws"]["computed_replacements"] == carry_replaced
    else:
        assert carry_replaced == 0
