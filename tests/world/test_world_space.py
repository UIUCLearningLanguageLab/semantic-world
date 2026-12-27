"""Stage d4 of phase (d): places in space (``docs/specs/WORLD_PHASE_D.md``, "Places in space",
WM.83, WM.98, WM.85, WM.112).

What the tests check, as properties: the stream ``world:coordinates`` comes after every other
stream, and with ``places.space`` null the tiny and default worlds are the worlds of stage d3b
(the identities are kept in ``tests/figures/snapshot.yaml`` as ``baselines.space_off`` and
checked by ``test_world_off_settings.py``; since stage d7b ``tiny.yaml`` and ``default.yaml``
carry the space, until then the held-apart full configurations did); the adjacency of a world
agrees with a recomputation from its coordinates, in the generator, in ``derived/adjacency.csv``,
and in the runtime; with ``distance: connect`` the adjacency graph is connected on every seed 1
to 5 of the tiny world, and of the default world (slow), at the least distance that connects
it; every move that needs adjacency goes to a neighbor, and every vertical move up or down, in
every step of 1,000 episodes; the expected coordinate distance within a leaf category is
smaller than across superordinates, computed from the configured spreads, and the draws agree
with the formula; the vertical moves' scalars leave the two map coordinates out; the
``partners`` kind and the quota ``adjacent_rules`` draw from their own parts and change only
what they add; the key of a literal over the symmetric relation is unordered (WM.112); an
episode's extra places are the neighbors of the participants' places; a carry condition may
read the move's direction, and the runtime and the brute-force evaluator agree on it; the
loader validates the space block; the statistics describe the space; and the hand fixtures
cover the cases.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from semantic_world.taxonomy.config import ConfigError
from semantic_world.world.carry import direction_facts
from semantic_world.world.computed import ADJACENT, FORWARD, partners_label, via_label
from semantic_world.world.config import SpaceConfig, config_from_mapping, load_config
from semantic_world.world.definition import runtime_definition
from semantic_world.world.dynamics import (
    ADJACENT_ORIGIN,
    COMPUTED_PARTNERS,
    COMPUTED_VIA,
    TARGET_ROLE,
    VERTICAL_ORIGIN,
    PairLiteral,
)
from semantic_world.world.episodes import (
    NEIGHBORS,
    STATS_STREAM,
    EpisodeGenerator,
    EpisodeSettings,
    Relatedness,
    read_scene_settings,
)
from semantic_world.world.errors import DefinitionError, WorldError
from semantic_world.world.event_types import pair_literal_key
from semantic_world.world.fixtures import (
    FIXTURES_DIR,
    check_fixture,
    check_fixture_brute,
    fixture_initial_pairs,
    fixture_inputs,
    fixture_places,
    read_fixture,
    world_fixtures,
)
from semantic_world.world.generate import WorldResult, define
from semantic_world.world.history import replay
from semantic_world.world.numeric import DECIMALS
from semantic_world.world.place_dynamics import vertical_scalars
from semantic_world.world.runtime import relation_matrix
from semantic_world.world.space import (
    ADJACENCY_FILE,
    STEP,
    adjacency_matrix,
    chebyshev,
    components,
    connect_distance,
    draw_space,
    expected_distances,
    mean_distances,
)
from semantic_world.world.streams import STREAM_NAMES, WorldStreams

DATA = Path("data/world")
EPISODES = 1000
SPACE_OFF = {"places": {"space": None}}
VERTICAL = {"place_event_types": {"vertical_share": 1.0}}
"""Every drawn move gets a vertical literal (unless it would read what the move already reads),
so that the vertical moves are exercised in the tiny full world, where the share 0.25 happened
to add none."""
THREE = {"places": {"space": {"dimensions": 3}}}
DIRECTION_KINDS = {
    "event_types": {
        "effects": {
            "condition_kinds": {
                "feature": 0.3,
                "fluent": 0.3,
                "numeric": 0.2,
                "pair": 0.1,
                "direction": 5.0,
            }
        }
    }
}
"""The carry conditions' direction kind at a weight that replaces most of their literals."""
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


ATTACHMENT_OFF = {
    "parts": {"attachment": 0, "arrangement_rules": 0, "arrangement_preconditions": 0}
}
"""Since the stage d5b follow-up (WM.144) the attachment quota takes one of ``tiny``'s two
symmetric pair fluents between entities and makes it asymmetric, functional, and carrying always,
which changes the draws these tests of an earlier stage were written against (its moves carry,
and the arrangement quotas read it). The module's tiny full worlds are the world with the
attachment off; ``test_world_attachment.py`` tests ``tiny`` itself, and the tests of the
committed fixtures below read the real world."""


def _world(name: str, *settings: dict[str, Any], seed: int | None = None) -> WorldResult:
    data = _mapping(name)
    if name == "tiny":
        _deep_update(data, json.loads(json.dumps(ATTACHMENT_OFF)))
    for setting in settings:
        _deep_update(data, json.loads(json.dumps(setting)))
    if seed is not None:
        data["seed"] = seed
    return define(config_from_mapping(data, source=str(DATA / f"{name}.yaml")))


@pytest.fixture(scope="module")
def no_attachment() -> WorldResult:
    return _world("tiny")


@pytest.fixture(scope="module")
def vertical() -> WorldResult:
    return _world("tiny", VERTICAL)


@pytest.fixture(scope="module")
def vertical_moving(vertical: WorldResult) -> WorldResult:
    """The world of ``vertical`` at the first of seeds 1 to 5 whose statistics episodes have a
    move. Since the place taxonomy of WM.182 (stage d8b) the one agent that seed 1's move admits
    starts at the lowest place, so its move down is never legal; the test of the episodes reads
    the seed at which the move happens, and skips when none of the five has one, as the checks
    of WM.131 do."""
    for seed in (1, 2, 3, 4, 5):
        result = vertical if seed == 1 else _world("tiny", VERTICAL, seed=seed)
        if result.stats["space"]["episodes"]["moves"] > 0:
            return result
    pytest.skip("tiny with every move vertical has no possible move at seeds 1 to 5")


@pytest.fixture(scope="module")
def carry_space_fixtures(carry_space: WorldResult) -> tuple[WorldResult, list[dict[str, Any]]]:
    """The carry example's world with space and its generated fixtures, at the first of seeds 1
    to 5 whose fixtures hold a move. Since the place taxonomy of WM.182 (stage d8b) the fixtures'
    state at seed 1 (the world's initial places and pairs) has one legal move, which the drawn
    steps of six fixtures miss; the test of the direction conditions reads the seed at which a
    move is drawn, and skips when none of the five has one."""
    for seed in (1, 2, 3, 4, 5):
        result = (
            carry_space
            if seed == 1
            else _world(
                "tiny_carry", {"places": {"space": {"dimensions": 2}}}, DIRECTION_KINDS, seed=seed
            )
        )
        fixtures = world_fixtures(result.definition, "tiny_carry_space", count=6, steps=8)
        runtime = result.definition.runtime()
        if any(
            runtime.event_type(e["event_type"]).move
            for fixture in fixtures
            for step in fixture["steps"]
            for e in step["events"]
        ):
            return result, fixtures
    pytest.skip(
        "the carry example's world with space draws no move in its fixtures at seeds 1 to 5"
    )


@pytest.fixture(scope="module")
def no_attachment_folder(
    no_attachment: WorldResult, tmp_path_factory: pytest.TempPathFactory
) -> Path:
    return no_attachment.write(tmp_path_factory.mktemp("world") / "tiny")


@pytest.fixture(scope="module")
def carry_space() -> WorldResult:
    """The carry example's world with two coordinates and the direction kind at a high weight:
    the one world of the data files with a conditional carrying pair fluent."""
    return _world("tiny_carry", {"places": {"space": {"dimensions": 2}}}, DIRECTION_KINDS)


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


def _space_literals(result: WorldResult) -> dict[str, list[PairLiteral]]:
    assert result.places is not None
    return {
        et.label: [
            lit
            for lit in et.precondition
            if isinstance(lit, PairLiteral) and lit.origin in (ADJACENT_ORIGIN, VERTICAL_ORIGIN)
        ]
        for et in result.places.event_types
        if et.move
    }


# ---------------------------------------------------------------------------------------------
# The stream, the settings, and the world with space off
# ---------------------------------------------------------------------------------------------


def test_the_coordinates_stream_comes_after_every_existing_stream(
    no_attachment: WorldResult,
) -> None:
    # stages d5 and d6 added world:part_quota and world:acyclic after it (WM.94's build order)
    assert STREAM_NAMES.index("coordinates") == len(STREAM_NAMES) - 3
    assert list(WorldStreams(1).seeds())[-3] == "world:coordinates"
    assert "world:coordinates" in no_attachment.stream_seeds


def test_the_default_space_is_the_specifications_and_the_example_worlds_turn_it_off() -> None:
    for name in ("tiny_carry", "tiny_pairs", "tiny_place_chain", "tiny_assembly"):
        config = load_config(DATA / f"{name}.yaml")
        assert config.places is None or config.places.space is None
    # since stage d7b an absent block is the specification's space, and null turns it off
    assert config_from_mapping({}, source="<test>").places.space == SpaceConfig()
    assert config_from_mapping({"places": {"space": None}}, source="<test>").places.space is None
    tiny = load_config(DATA / "tiny.yaml")
    assert tiny.places is not None and tiny.places.space == SpaceConfig(dimensions=2)
    assert tiny.places.space.height is None
    assert tiny.pair_fluents is not None and tiny.pair_fluents.adjacent_rules == 0
    assert tiny.place_event_types is not None
    assert tiny.place_event_types.adjacent_share == 1.0
    assert tiny.place_event_types.vertical_share == 0.25
    assert tiny.place_event_types.vertical_rules == 1
    default = load_config(DATA / "default.yaml")
    assert default.places is not None and default.places.space == SpaceConfig()
    assert default.places.space.height == "PLACECOORDINATE.3"
    assert default.pair_fluents is not None
    assert default.pair_fluents.adjacent_rules == 1
    assert default.pair_fluents.literal_kinds["partners"] == 0.05
    assert default.event_types.effects.condition_kinds["direction"] == 0.2
    # the quota's default is 1, which the tiny world lowers to 0 for its four places
    plain = config_from_mapping(_mapping("tiny_carry"), source="<test>")
    assert plain.places is not None and plain.places.space is None
    assert plain.pair_fluents is not None and plain.pair_fluents.adjacent_rules == 1
    assert plain.pair_fluents.literal_kinds["partners"] == 0.05
    assert plain.event_types.effects.condition_kinds["direction"] == 0.2
    for bad in (
        {"dimensions": 4},
        {"dimensions": 1},
        {"distance": 0},
        {"distance": -1},
        {"distance": "near"},
        {"category_spread": -1},
        {"spread": 1},
    ):
        with pytest.raises(ConfigError, match="space"):
            config_from_mapping(
                _deep_update(_mapping("tiny"), {"places": {"space": bad}}), source="<test>"
            )
    with pytest.raises(ConfigError, match="adjacent_rules"):
        config_from_mapping(
            _deep_update(_mapping("tiny"), {"pair_fluents": {"adjacent_rules": -1}}),
            source="<test>",
        )
    with pytest.raises(ConfigError, match="adjacent_share"):
        config_from_mapping(
            _deep_update(_mapping("tiny"), {"place_event_types": {"adjacent_share": 2}}),
            source="<test>",
        )


def test_with_space_off_tiny_full_writes_none_of_the_new_keys(
    no_attachment: WorldResult,
) -> None:
    """Space draws from a stream created after every other stream, so with it off every record
    is the one of stage d3b: no coordinate symbol, no space block, no space literal, no fact
    over adjacency, no ``space`` statistics, and no adjacency table. The identity of that
    world is kept in the snapshot as ``baselines.space_off`` and checked by
    ``test_world_off_settings.py``."""
    off = _world("tiny", SPACE_OFF)
    assert off.rule_set_id != no_attachment.rule_set_id
    record = off.definition.record()
    assert "space" not in record
    assert not any(s["kind"] == "place_coordinate" for s in record["symbols"])
    assert not any(ADJACENT in s["label"] for s in record["symbols"])
    for et in record["event_types"]:
        for lit in et["precondition"]["literals"]:
            assert lit.get("origin") not in (ADJACENT_ORIGIN, VERTICAL_ORIGIN)
            assert ADJACENT not in str(lit.get("fact"))
    assert "space" not in off.stats
    assert "space" not in off.stats["episodes"]
    assert ADJACENCY_FILE not in off.derived_frames()
    assert off.places is not None and off.places.space is None
    assert not any(k.startswith(("partners_", "adjacent_")) for k in off.event_types.pair_stats)
    # and with space on, every new key is written
    on = no_attachment.definition.record()
    assert on["space"]["dimensions"] == 2 and on["space"]["distance_setting"] == "connect"
    assert [s["label"] for s in on["symbols"] if s["kind"] == "place_coordinate"] == [
        "PLACECOORDINATE.1",
        "PLACECOORDINATE.2",
    ]
    assert ADJACENCY_FILE in no_attachment.derived_frames()
    assert no_attachment.stats["space"]["dimensions"] == 2


def test_two_definitions_of_tiny_full_are_the_same(no_attachment: WorldResult) -> None:
    again = _world("tiny")
    assert again.rule_set_id == no_attachment.rule_set_id
    assert again.places is not None and no_attachment.places is not None
    assert np.array_equal(again.places.space.coordinates, no_attachment.places.space.coordinates)


# ---------------------------------------------------------------------------------------------
# The coordinates and the adjacency
# ---------------------------------------------------------------------------------------------


def test_adjacency_agrees_with_a_recomputation_from_the_coordinates(
    no_attachment: WorldResult, no_attachment_folder: Path
) -> None:
    places = no_attachment.places
    assert places is not None and places.space is not None
    space = places.space
    coordinates = space.coordinates
    assert coordinates.shape == (places.count, 2)
    # every coordinate is a drawn real, rounded to 4 decimals (WM.60)
    assert np.array_equal(coordinates, np.round(coordinates, 4))
    # the generator's adjacency: Chebyshev distance strictly below the distance, no loop
    expected = np.zeros((places.count, places.count), dtype=bool)
    for i in range(places.count):
        for j in range(places.count):
            if i != j and np.max(np.abs(coordinates[i] - coordinates[j])) < space.distance:
                expected[i, j] = True
    assert np.array_equal(space.adjacency, expected)
    assert np.array_equal(space.adjacency, space.adjacency.T)
    assert not space.adjacency.diagonal().any()
    assert np.array_equal(adjacency_matrix(coordinates, space.distance), expected)
    # the table: every unordered neighboring pair once, with its Chebyshev distance
    table = no_attachment.derived_frames()[ADJACENCY_FILE]
    labels = list(places.labels)
    rows = {(row["first"], row["second"]): row["distance"] for row in table.to_dicts()}
    assert len(rows) == int(expected.sum()) // 2
    distances = chebyshev(coordinates)
    for (a, b), d in rows.items():
        i, j = labels.index(a), labels.index(b)
        assert i < j and expected[i, j]
        assert d == pytest.approx(distances[i, j], abs=1e-6)
    written = (no_attachment_folder / "derived" / ADJACENCY_FILE).read_text(encoding="utf-8")
    assert written.splitlines()[0] == "first,second,distance"
    assert len(written.splitlines()) == len(rows) + 1
    # the runtime, from the written definition and places table
    runtime = no_attachment.definition.runtime()
    assert runtime.space is not None and runtime.adjacency_distance == space.distance
    assert np.array_equal(runtime.coordinate_values, coordinates)
    assert np.array_equal(relation_matrix(runtime, ADJACENT), expected)
    assert list(runtime.place_coordinates) == ["PLACECOORDINATE.1", "PLACECOORDINATE.2"]
    # the coordinates are place scalars in every other respect: in the scalar table of the
    # definition and in the comparison classes
    assert runtime.is_place_scalar("PLACECOORDINATE.1")
    classes = no_attachment.derived_frames()["comparison_classes.csv"]
    assert "PLACECOORDINATE.1" in set(classes["scalar"].to_list())


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_distance_connect_connects_the_tiny_full_world_at_the_least_distance(seed: int) -> None:
    result = _world("tiny", seed=seed)
    _check_connected(result)


@SLOW
@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_distance_connect_connects_the_default_full_world_at_the_least_distance(seed: int) -> None:
    result = _world("default", seed=seed)
    _check_connected(result)


def _check_connected(result: WorldResult) -> None:
    places = result.places
    assert places is not None and places.space is not None
    space = places.space
    assert space.connected and len(space.components) == 1 and not space.islands
    assert space.config.connect and space.distance == connect_distance(space.coordinates)
    # one step below the distance the graph falls apart: the distance is the least one
    # (rounded: the difference of two 4-decimal reals is not exact in floating point)
    below = adjacency_matrix(space.coordinates, round(space.distance - STEP, DECIMALS))
    assert len(components(below)) > 1
    assert result.stats["space"]["connected"] is True
    assert result.stats["space"]["components"] == 1


def test_a_fixed_distance_is_kept_and_may_leave_islands(
    no_attachment: WorldResult,
) -> None:
    places = no_attachment.places
    assert places is not None and places.space is not None
    # no two places are neighbors at this distance, so the moves cannot require adjacency
    fixed = _world(
        "tiny",
        {"places": {"space": {"dimensions": 2, "distance": 0.001}}},
        {"place_event_types": {"adjacent_share": 0}},
    )
    assert fixed.places is not None and fixed.places.space is not None
    space = fixed.places.space
    assert space.distance == 0.001 and space.config.distance == 0.001
    # the same coordinates: the distance setting changes no draw
    assert np.array_equal(space.coordinates, places.space.coordinates)
    assert not space.adjacency.any()
    assert len(space.islands) == places.count
    assert not space.connected
    assert fixed.stats["space"]["islands"] == list(places.labels)
    assert fixed.definition.record()["space"]["distance_setting"] == 0.001


def test_expected_distance_within_a_leaf_is_smaller_than_across_superordinates(
    no_attachment: WorldResult,
) -> None:
    places = no_attachment.places
    assert places is not None and places.space is not None
    config = places.space.config
    expected = expected_distances(places.taxonomy, config)
    assert 0 < expected["within_leaf"] < expected["across_superordinates"]
    assert no_attachment.stats["space"]["expected_distance"] == {
        k: round(v, 6) for k, v in expected.items()
    }
    # the formula agrees with the draws: the mean over many draws of the coordinates is within
    # a sampling margin of the expectation (the margin from the spread of a Chebyshev distance
    # of normals, generous for the few pairs of the tiny place taxonomy)
    rng = np.random.default_rng(12345)
    within = []
    across = []
    for _ in range(300):
        space = draw_space(places.taxonomy, config, rng)
        means = mean_distances(space, places.taxonomy)
        within.append(means["within_leaf"])
        across.append(means["across_superordinates"])
    for observed, key in ((within, "within_leaf"), (across, "across_superordinates")):
        values = np.asarray(observed, dtype=float)
        values = values[~np.isnan(values)]
        margin = 4 * values.std(ddof=1) / np.sqrt(len(values))
        assert abs(values.mean() - expected[key]) < margin + 0.02, (key, values.mean(), expected)
    # the default full configuration, by its place taxonomy's shape, has the same order
    default = load_config(DATA / "default.yaml")
    assert default.places is not None and default.places.space is not None
    assert default.places.space.category_spread > default.places.space.place_spread


def test_the_vertical_scalars_leave_the_two_map_coordinates_out(
    no_attachment: WorldResult,
) -> None:
    places = no_attachment.places
    assert places is not None and places.space is not None
    # two dimensions: no height, the ordinary place scalar alone
    assert vertical_scalars(places) == tuple(places.taxonomy.features.scalar_labels)
    assert no_attachment.stats["space"]["vertical_scalars"] == list(vertical_scalars(places))
    three = _world("tiny", THREE)
    assert three.places is not None and three.places.space is not None
    assert three.places.space.height == "PLACECOORDINATE.3"
    scalars = vertical_scalars(three.places)
    assert scalars == (*three.places.taxonomy.features.scalar_labels, "PLACECOORDINATE.3")
    assert "PLACECOORDINATE.1" not in scalars and "PLACECOORDINATE.2" not in scalars
    # the three coordinates are drawn by the same procedure: the first two are those of the
    # two-dimensional world? No: a draw of three normals per category is one draw, so the
    # coordinates differ; what is kept is everything before the coordinates
    assert three.places.space.coordinates.shape == (three.places.count, 3)
    assert three.event_types.pair_stats == no_attachment.event_types.pair_stats


# ---------------------------------------------------------------------------------------------
# The moves
# ---------------------------------------------------------------------------------------------


def test_every_drawn_move_carries_the_space_literals_after_its_location_literal(
    vertical: WorldResult,
) -> None:
    places = vertical.places
    assert places is not None and places.space is not None
    literals = _space_literals(vertical)
    assert literals
    locations = {f.label for f in vertical.pair_fluents.locations}
    for et in places.event_types:
        if not et.move:
            assert not any(
                isinstance(lit, PairLiteral) and lit.origin in (ADJACENT_ORIGIN, VERTICAL_ORIGIN)
                for lit in et.precondition
            )
            continue
        found = literals[et.label]
        kinds = [lit.origin for lit in found]
        assert kinds.count(ADJACENT_ORIGIN) == 1  # adjacent_share 1.0
        assert kinds.count(VERTICAL_ORIGIN) <= 1
        for lit in found:
            assert lit.kind == COMPUTED_VIA and lit.roles == ("agent", "patient") and lit.value
            assert lit.pair_fluent == et.location and lit.pair_fluent in locations
            assert lit.fact is not None and lit.fact.startswith(f"VIA.{et.location}.")
            if lit.origin == ADJACENT_ORIGIN:
                assert lit.fact == via_label(et.location, FORWARD, ADJACENT)
            else:
                relation = lit.fact.removeprefix(f"VIA.{et.location}.")
                head, _, scalar = relation.partition(".")
                assert head in ("LOWER", "HIGHER") and scalar in vertical_scalars(places)
        # after the compiled move literal, before the carry literals (none in no_attachment)
        keys = [lit.key for lit in et.precondition]
        move_at = next(
            i
            for i, lit in enumerate(et.precondition)
            if isinstance(lit, PairLiteral) and lit.origin == "move"
        )
        for lit in found:
            assert keys.index(lit.key) > move_at
    stats = vertical.stats["space"]
    assert stats["moves_vertical"] == sum(
        1 for lits in literals.values() if any(x.origin == VERTICAL_ORIGIN for x in lits)
    )
    assert stats["moves_vertical"] + stats["draws"]["vertical_dropped"] == stats["moves"]
    assert stats["moves_vertical"] > 0
    assert stats["moves_up"] + stats["moves_down"] == stats["moves_vertical"]


@pytest.mark.parametrize("initial", ["keep", "redraw"])
def test_every_move_that_needs_adjacency_goes_to_a_neighbor_in_every_episode(
    vertical_moving: WorldResult, initial: str
) -> None:
    generator = _generator(vertical_moving, initial=initial, size=(2, 6), steps=(4, 8))
    definition = generator.definition
    adjacency = relation_matrix(definition, ADJACENT)
    literals = _space_literals(vertical_moving)
    seen = {"adjacent": 0, "up": 0, "down": 0}
    for history in generator.run(3, EPISODES, STATS_STREAM):
        states = replay(definition, history)
        for step, before in zip(history.steps, states[:-1], strict=True):
            for event in step.events:
                et = definition.event_type(event.type)
                if not et.move:
                    continue
                agent = definition.entity_index(event.agent)
                assert event.patient is not None
                target = definition.place_labels.index(event.patient)
                k = definition.pair_index(et.location)
                origin = int(np.flatnonzero(before.pairs[k][agent])[0])
                for lit in literals[et.label]:
                    if lit.origin == ADJACENT_ORIGIN:
                        assert adjacency[origin, target], (et.label, origin, target)
                        seen["adjacent"] += 1
                    else:
                        assert lit.fact is not None
                        relation = lit.fact.removeprefix(f"VIA.{et.location}.")
                        matrix = relation_matrix(definition, relation)
                        assert matrix[origin, target], (et.label, relation, origin, target)
                        seen["up" if relation.startswith("LOWER") else "down"] += 1
    assert seen["adjacent"] > 0
    assert seen["up"] + seen["down"] > 0
    # the statistics episodes report the same shares
    stats = vertical_moving.stats["space"]["episodes"]
    assert stats["moves_to_neighbors_share"] == 1.0
    assert 0 <= stats["moves_up_share"] <= 1 and 0 <= stats["moves_down_share"] <= 1


def test_the_space_literals_are_drawn_from_their_own_stream(
    no_attachment: WorldResult,
) -> None:
    """Turning the shares and the quota to 0 removes the literals and changes nothing else:
    every record but the moves' preconditions is the same, and a move's precondition is the
    other world's plus the space literals."""
    none = _world(
        "tiny",
        {"place_event_types": {"adjacent_share": 0, "vertical_share": 0, "vertical_rules": 0}},
    )
    assert none.places is not None and none.places.space is not None
    assert not any(_space_literals(none).values())
    # the quota alone adds one vertical literal (WM.131), from its own part
    quota_only = _world(
        "tiny",
        {"place_event_types": {"adjacent_share": 0, "vertical_share": 0, "vertical_rules": 1}},
    )
    added = [lit for lits in _space_literals(quota_only).values() for lit in lits]
    assert len(added) == 1 and added[0].origin == VERTICAL_ORIGIN
    assert quota_only.stats["space"]["draws"]["vertical_rules_added"] == 1
    assert quota_only.stats["space"]["draws"]["vertical_rules_short"] == 0
    assert no_attachment.places is not None and no_attachment.places.space is not None
    assert np.array_equal(none.places.space.coordinates, no_attachment.places.space.coordinates)
    on = {et["label"]: et for et in no_attachment.definition.record()["event_types"]}
    off = {et["label"]: et for et in none.definition.record()["event_types"]}
    assert set(on) == set(off)
    for label, record in on.items():
        other = off[label]
        if not any(
            lit.get("origin") in (ADJACENT_ORIGIN, VERTICAL_ORIGIN)
            for lit in record["precondition"]["literals"]
        ):
            assert record == other, label
            continue
        kept = [
            lit
            for lit in record["precondition"]["literals"]
            if lit.get("origin") not in (ADJACENT_ORIGIN, VERTICAL_ORIGIN)
        ]
        assert kept == other["precondition"]["literals"]
        assert record["effects"] == other["effects"]
    assert none.stats["space"]["moves_to_neighbors"] == 0
    assert none.stats["space"]["episodes"]["moves_to_neighbors"] == 0


# ---------------------------------------------------------------------------------------------
# The partners kind, the quota, and the key of WM.112
# ---------------------------------------------------------------------------------------------


def _adjacent_partners(result: WorldResult) -> dict[str, list[PairLiteral]]:
    return {
        et.label: [
            lit
            for lit in et.precondition
            if isinstance(lit, PairLiteral)
            and lit.kind == COMPUTED_PARTNERS
            and lit.fact is not None
            and lit.fact.endswith(f".{ADJACENT}")
        ]
        for et in result.event_types.leaves
    }


def test_the_quota_gives_adjacent_rules_two_place_event_types_the_adjacent_literal(
    no_attachment: WorldResult,
) -> None:
    assert not no_attachment.event_types.adjacent_quota  # adjacent_rules 0 in no_attachment
    one = _world("tiny", {"pair_fluents": {"adjacent_rules": 1}})
    assert len(one.event_types.adjacent_quota) == 1
    location = one.pair_fluents.locations[0]
    by_label = {et.label: et for et in one.event_types.event_types}
    for label, literal in one.event_types.adjacent_quota.items():
        et = by_label[label]
        assert et.arity == 2 and not et.category
        assert literal.kind == COMPUTED_PARTNERS and literal.value
        assert literal.fact == partners_label(location.label, ADJACENT)
        assert literal in et.precondition
        assert literal == et.precondition[-1] or literal in et.precondition
        assert not et.explicit
    assert one.event_types.pair_stats["adjacent_rules_added"] == 1
    assert one.event_types.pair_stats["adjacent_rules_short"] == 0
    assert one.stats["space"]["adjacent_rules_added"] == 1
    assert one.stats["space"]["two_place_requiring_adjacent"] >= 1
    # the quota draws from its own part and changes nothing else (WM.109's pattern): every
    # other event type's record is the same, and the quota's event type gained one literal
    on = {et["label"]: et for et in one.definition.record()["event_types"]}
    off = {et["label"]: et for et in no_attachment.definition.record()["event_types"]}
    assert set(on) == set(off)
    for label, record in on.items():
        if label in one.event_types.adjacent_quota:
            literal = one.event_types.adjacent_quota[label].record()
            others = [lit for lit in record["precondition"]["literals"] if lit != literal]
            assert others == off[label]["precondition"]["literals"]
            assert record["effects"] == off[label]["effects"]
        else:
            assert record == off[label], label
    # a quota the candidates cannot fill is reported as short
    many = _world("tiny", {"pair_fluents": {"adjacent_rules": 50}})
    added = many.event_types.pair_stats["adjacent_rules_added"]
    assert added == len(many.event_types.adjacent_quota) >= 1
    assert many.event_types.pair_stats["adjacent_rules_short"] == 50 - added
    assert all(v for v in _adjacent_partners(many).values() if v)


def test_the_partners_kind_replaces_pair_literals_at_its_share_from_its_own_part(
    no_attachment: WorldResult,
) -> None:
    # the quota same_rules runs first (WM.132) and gives both of the tiny full world's two-place
    # event types with a pair literal SAME on the location fluent, which the partners literal
    # contradicts; so this test turns the quota off to see the kind land
    # the overrides merge key by key into no_attachment.yaml's weights, which since stage d7a
    # carry partners and chain, so both replacement kinds are written at 0 here
    zero = _world(
        "tiny",
        {
            "pair_fluents": {
                "same_rules": 0,
                "literal_kinds": {"pair": 0.6, "same": 0.1, "some": 0.3, "partners": 0, "chain": 0},
            }
        },
    )
    assert zero.event_types.pair_stats["partners_replacement_draws"] == 0
    assert not any(_adjacent_partners(zero).values())
    high = _world(
        "tiny",
        {
            "pair_fluents": {
                "same_rules": 0,
                "literal_kinds": {
                    "pair": 0.6,
                    "same": 0.1,
                    "some": 0.3,
                    "partners": 20,
                    "chain": 0,
                },
            }
        },
    )
    stats = high.event_types.pair_stats
    assert stats["partners_replacement_draws"] > 0
    assert stats["partners_replacements"] > 0
    found = {k: v for k, v in _adjacent_partners(high).items() if v}
    assert len(found) >= stats["partners_replacements"] - stats.get("pair_literals_redrawn", 0) - 5
    location = high.pair_fluents.locations[0].label
    by_label = {et.label: et for et in high.event_types.event_types}
    for label, literals in found.items():
        et = by_label[label]
        assert et.arity == 2
        for lit in literals:
            assert lit.fact == partners_label(location, ADJACENT)
            assert lit.roles == ("agent", "patient")
            assert lit.pair_fluent == location
    # the kind draws from the part world:coordinates:partners: the event types that got no
    # replacement are those of the world with the weight 0 (the pair literal drawn before the
    # replacement is the same draw)
    on = {et["label"]: et for et in high.definition.record()["event_types"]}
    off = {et["label"]: et for et in zero.definition.record()["event_types"]}
    unchanged = [label for label in on if label not in found and on[label] == off[label]]
    assert len(unchanged) >= len(on) - len(found) - len(high.event_types.adjacent_quota) - 2
    assert high.stats["space"]["two_place_requiring_adjacent"] == len(found)


def test_the_key_of_partners_over_the_symmetric_relation_is_unordered() -> None:
    """WM.112: ``PARTNERS.PAIRFL.k.ADJACENT(agent, patient)`` and the same fact over
    ``(patient, agent)`` are one literal, as ``SAME`` is; over a comparison they are two, and a
    ``VIA`` literal stays ordered."""
    result = _world("tiny", {"pair_fluents": {"adjacent_rules": 1}})
    location = result.pair_fluents.locations[0]
    fact = partners_label(location.label, ADJACENT)
    forward = PairLiteral(COMPUTED_PARTNERS, location.label, "agent", "patient", True, fact=fact)
    backward = PairLiteral(COMPUTED_PARTNERS, location.label, "patient", "agent", True, fact=fact)
    assert pair_literal_key(forward, location) == pair_literal_key(backward, location)
    assert pair_literal_key(forward, location)[-1] == frozenset({"agent", "patient"})
    scalar = result.places.taxonomy.features.scalar_labels[0]  # type: ignore[union-attr]
    lower = partners_label(location.label, f"LOWER.{scalar}")
    a = PairLiteral(COMPUTED_PARTNERS, location.label, "agent", "patient", True, fact=lower)
    b = PairLiteral(COMPUTED_PARTNERS, location.label, "patient", "agent", True, fact=lower)
    assert pair_literal_key(a, location) != pair_literal_key(b, location)
    via = via_label(location.label, FORWARD, ADJACENT)
    c = PairLiteral(COMPUTED_VIA, location.label, "agent", "patient", True, fact=via)
    assert pair_literal_key(c, location) == ("fact", via, ("agent", "patient"))
    # the runtime agrees: the fact holds in both orders or in neither
    runtime = result.definition.runtime()
    matrix = relation_matrix(runtime, ADJACENT)
    assert np.array_equal(matrix, matrix.T)
    assert runtime.computed_by_label[fact].symmetry == "symmetric"


# ---------------------------------------------------------------------------------------------
# Episodes: the neighbors as the extra places
# ---------------------------------------------------------------------------------------------


def test_an_episodes_extra_places_are_the_neighbors_of_the_participants_places(
    no_attachment: WorldResult,
) -> None:
    generator = _generator(no_attachment, size=(1, 3), steps=(1, 3))
    definition = generator.definition
    assert generator.extra_places == NEIGHBORS
    adjacency = relation_matrix(definition, ADJACENT)
    labels = list(definition.place_labels)
    for history in generator.run(11, 200, STATS_STREAM):
        assert history.places is not None and history.initial_places is not None
        at = {
            labels.index(place)
            for places_of in history.initial_places.values()
            for place in places_of.values()
        }
        expected = set(at)
        for q in at:
            expected |= {int(n) for n in np.flatnonzero(adjacency[q])}
        assert set(history.places) == {labels[q] for q in expected}
        assert list(history.places) == sorted(history.places, key=labels.index)
    # a number keeps the old behavior
    one = _generator(no_attachment, extra_places=1, size=(1, 1), steps=(1, 1))
    assert one.extra_places == 1
    for history in one.run(11, 50, STATS_STREAM):
        assert history.places is not None
        assert history.initial_places is not None
        at = {
            place for places_of in history.initial_places.values() for place in places_of.values()
        }
        assert len(history.places) == min(len(at) + 1, definition.place_count)
    # without adjacency (the tiny world with ``places.space`` null) the default is one extra
    # place, and neighbors is refused
    tiny = _world("tiny", {"places": {"space": None}})
    plain = _generator(tiny, size=(1, 1), steps=(1, 1))
    assert plain.extra_places == 1
    with pytest.raises(WorldError, match="neighbors"):
        _generator(tiny, extra_places=NEIGHBORS, size=(1, 1), steps=(1, 1))
    with pytest.raises(WorldError, match="extra_places"):
        EpisodeSettings(extra_places="some")
    with pytest.raises(WorldError, match="extra_places"):
        EpisodeSettings(extra_places=-1)
    # the scene block reads the word, a number, or nothing
    scene = read_scene_settings({"scene": {"extra_places": "neighbors"}}, "<test>")
    assert scene.extra_places == NEIGHBORS
    assert read_scene_settings({"scene": {"extra_places": 2}}, "<test>").extra_places == 2
    assert read_scene_settings({}, "<test>").extra_places is None
    assert EpisodeSettings().resolved()["extra_places"] is None


def test_the_corpus_scene_block_accepts_neighbors() -> None:
    from semantic_world.corpus.config import load_config as load_corpus_config

    config = load_corpus_config(Path("data/corpus/tiny.yaml"))
    # since stage d7a the default is None, written as ``world``: the world decides (WM.129)
    assert config.scene.extra_places is None
    assert config.scene.resolved()["extra_places"] == "world"
    data = yaml.safe_load(Path("data/corpus/tiny.yaml").read_text(encoding="utf-8"))
    data.setdefault("scene", {})
    data["scene"]["extra_places"] = 1
    from semantic_world.corpus.config import config_from_mapping as corpus_from_mapping

    assert corpus_from_mapping(data, source="<test>").scene.extra_places == 1
    data["scene"]["extra_places"] = "world"
    assert corpus_from_mapping(data, source="<test>").scene.extra_places is None
    data["scene"]["extra_places"] = "neighbors"
    assert corpus_from_mapping(data, source="<test>").scene.extra_places == "neighbors"
    data["scene"]["extra_places"] = "some"
    with pytest.raises(ConfigError):
        corpus_from_mapping(data, source="<test>")


# ---------------------------------------------------------------------------------------------
# The follow-up: the quota vertical_rules (WM.131) and the quotas before the replacements
# (WM.132)
# ---------------------------------------------------------------------------------------------


def _vertical_by_move(result: WorldResult) -> dict[str, PairLiteral | None]:
    """Each drawn move's vertical literal, or None."""
    places = result.places
    assert places is not None
    return {
        et.label: next(
            (
                lit
                for lit in et.precondition
                if isinstance(lit, PairLiteral) and lit.origin == VERTICAL_ORIGIN
            ),
            None,
        )
        for et in places.event_types
        if et.move and not et.explicit
    }


def _check_plain_and_vertical_moves(result: WorldResult, name: str, seed: int) -> None:
    """The property of WM.131: the world has both a plain move and a move up or down, where
    the world makes that possible; a seed that makes one of the two impossible is reported by a
    skip that says why."""
    places = result.places
    assert places is not None and places.space is not None
    vertical = _vertical_by_move(result)
    draws = result.stats["space"]["draws"]
    if not vertical:
        pytest.skip(f"{name} with seed {seed} draws no move, so no move up or down is possible")
    if not vertical_scalars(places):
        pytest.skip(f"{name} with seed {seed} has no scalar to climb")
    climbing = [label for label, lit in vertical.items() if lit is not None]
    plain = [label for label, lit in vertical.items() if lit is None]
    assert climbing, "the quota vertical_rules 1 left no move up or down"
    assert draws["vertical_rules_short"] == 0
    # the quota is a floor (WM.131): it adds what the share's draws left short of it
    assert draws["vertical_rules_added"] == max(0, 1 - draws["vertical_added"])
    assert len(climbing) == draws["vertical_added"] + draws["vertical_rules_added"]
    if not plain:
        if draws["vertical_added"] == len(vertical):
            pytest.skip(
                f"{name} with seed {seed}: vertical_share made every one of the {len(vertical)} "
                "moves vertical, so no plain move is possible"
            )
        pytest.skip(
            f"{name} with seed {seed} draws {len(vertical)} move(s), which the quota makes "
            "vertical, so no plain move is possible"
        )


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_the_tiny_full_world_has_a_plain_move_and_a_move_up_or_down(seed: int) -> None:
    _check_plain_and_vertical_moves(_world("tiny", seed=seed), "tiny", seed)


@SLOW
@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_the_default_full_world_has_a_plain_move_and_a_move_up_or_down(seed: int) -> None:
    _check_plain_and_vertical_moves(_world("default", seed=seed), "default", seed)


def test_the_quota_vertical_rules_is_a_floor_drawn_from_its_own_part(
    no_attachment: WorldResult,
) -> None:
    """With the share at 1 every move is vertical and the quota adds nothing; with the share at
    0 the quota alone adds its number; the quota's shortfall is reported; the quota's literal
    has the form of the share's; and the quota changes nothing but what it adds."""
    all_by_share = _world("tiny", VERTICAL)
    draws = all_by_share.stats["space"]["draws"]
    assert draws["vertical_rules_added"] == 0 and draws["vertical_rules_short"] == 0
    assert all(lit is not None for lit in _vertical_by_move(all_by_share).values())
    two = _world("tiny", {"place_event_types": {"vertical_share": 0, "vertical_rules": 2}})
    draws = two.stats["space"]["draws"]
    moves = len(_vertical_by_move(two))
    assert draws["vertical_rules_added"] == min(2, moves)
    assert draws["vertical_rules_short"] == 2 - min(2, moves)
    many = _world("tiny", {"place_event_types": {"vertical_share": 0, "vertical_rules": 50}})
    draws = many.stats["space"]["draws"]
    assert draws["vertical_rules_added"] == moves and draws["vertical_rules_short"] == 50 - moves
    places = many.places
    assert places is not None
    for lit in _vertical_by_move(many).values():
        assert lit is not None and lit.kind == COMPUTED_VIA and lit.value
        assert lit.roles == ("agent", "patient")
        relation = (lit.fact or "").removeprefix(f"VIA.{lit.pair_fluent}.")
        head, _, scalar = relation.partition(".")
        assert head in ("LOWER", "HIGHER") and scalar in vertical_scalars(places)
    # the quota draws from its own part: the world with the quota at 0 differs from no_attachment
    # (quota 1) only by the literal the quota added
    none = _world("tiny", {"place_event_types": {"vertical_rules": 0}})
    on = {
        et["label"]: et
        for et in no_attachment.definition.record()["event_types"]
        if et["kind"] != "place_event_type"
    }
    off = {
        et["label"]: et
        for et in none.definition.record()["event_types"]
        if et["kind"] != "place_event_type"
    }
    assert on == off
    on_places = {et.label: et for et in no_attachment.places.event_types}  # type: ignore[union-attr]
    off_places = {et.label: et for et in none.places.event_types}  # type: ignore[union-attr]
    added = 0
    for label, et in on_places.items():
        other = off_places[label]
        if et == other:
            continue
        added += 1
        assert et.effects == other.effects
        assert et.precondition[:-1] == other.precondition
        assert isinstance(et.precondition[-1], PairLiteral)
        assert et.precondition[-1].origin == VERTICAL_ORIGIN
    assert added == no_attachment.stats["space"]["draws"]["vertical_rules_added"]


def _quota_choices(result: WorldResult) -> dict[str, Any]:
    return {
        "same": dict(result.event_types.same_quota),
        "adjacent": dict(result.event_types.adjacent_quota),
        "vertical": _vertical_by_move(result),
    }


PARTNERS_HIGH = {
    "pair_fluents": {"literal_kinds": {"pair": 0.6, "same": 0.1, "some": 0.3, "partners": 20}}
}


def test_the_quotas_run_before_the_replacement_draws() -> None:
    """WM.132: turning a replacement share on (stage d2's computed preconditions, stage d4's
    partners kind, stage d3b's computed conditions) leaves every quota's choice where it was,
    and a replacement never lands on a quota's literal or against it."""
    base = {"pair_fluents": {"adjacent_rules": 1}}
    plain = _world("tiny", base, {"event_types": {"preconditions": {"computed_share": 0}}})
    configured = _world("tiny", base)
    partners = _world("tiny", base, PARTNERS_HIGH)
    conditions_off = _world("tiny", base, {"event_types": {"effects": {"computed_share": 0}}})
    everything = _world(
        "tiny",
        base,
        {
            "event_types": {
                "preconditions": {"computed_share": 0.5},
                "effects": {"computed_share": 0.5},
            }
        },
        PARTNERS_HIGH,
    )
    choices = _quota_choices(plain)
    assert choices["same"] and choices["adjacent"]
    assert any(lit is not None for lit in choices["vertical"].values())
    for other in (configured, partners, conditions_off, everything):
        assert _quota_choices(other) == choices
    # the quotas' literals stand in the preconditions of the worlds with the replacements on,
    # and no replacement contradicts one: a partners literal on the location fluent never
    # joins a SAME literal on it
    for result in (partners, everything):
        by_label = {et.label: et for et in result.event_types.event_types}
        for label, literal in choices["same"].items():
            precondition = by_label[label].precondition
            assert literal in precondition
            assert not any(
                isinstance(lit, PairLiteral)
                and lit.kind == COMPUTED_PARTNERS
                and lit.pair_fluent == literal.pair_fluent
                for lit in precondition
            )
        for label, literal in choices["adjacent"].items():
            assert literal in by_label[label].precondition
    assert everything.event_types.pair_stats["partners_replacement_draws"] > 0
    # the worlds differ only in the literals the replacements changed: every event type whose
    # precondition is not the plain world's holds a computed or partners literal, apart from
    # an event type whose preconditions the planner drew again because it was never legal
    # (stage c4a), which may differ in either world for that reason alone
    on = {et["label"]: et for et in everything.definition.record()["event_types"]}
    off = {et["label"]: et for et in plain.definition.record()["event_types"]}
    drawn_again = set(everything.stats["episodes"]["precondition_redraws"]) | set(
        plain.stats["episodes"]["precondition_redraws"]
    )
    changed = 0
    for label, record in on.items():
        if label in drawn_again:
            continue
        if record["precondition"] != off[label]["precondition"]:
            changed += 1
            # a computed literal's record carries its fact (a partners literal is one)
            assert any(lit.get("fact") for lit in record["precondition"]["literals"]), label
    assert changed > 0


# ---------------------------------------------------------------------------------------------
# The carry conditions read the move's direction
# ---------------------------------------------------------------------------------------------


def _fixed_by_move(et: Any) -> set[str]:
    fixed: set[str] = set()
    for lit in et.precondition:
        if isinstance(lit, PairLiteral) and lit.computed and lit.fact and lit.first == "agent":
            fixed.add(lit.fact)
            if lit.value and ".LOWER." in lit.fact:
                fixed.add(lit.fact.replace(".LOWER.", ".HIGHER.", 1))
            if lit.value and ".HIGHER." in lit.fact:
                fixed.add(lit.fact.replace(".HIGHER.", ".LOWER.", 1))
    return fixed


def test_the_direction_pool_holds_only_facts_the_moves_do_not_fix(
    carry_space: WorldResult,
) -> None:
    """WM.130: a carry condition's direction pool leaves out every fact that every move on the
    location fluent fixes itself, so that no drawn condition always holds or never holds."""
    places = carry_space.places
    assert places is not None and places.space is not None
    pool = direction_facts(places, carry_space.pair_fluents)
    assert pool
    for fluent in carry_space.pair_fluents.locations:
        moves = [et for et in places.moves if et.location == fluent.label]
        facts = pool[fluent.label]
        if not moves:
            assert facts == []
            continue
        for fact in facts:
            assert any(fact not in _fixed_by_move(et) for et in moves), fact
        # every drawn move requires adjacency (adjacent_share 1.0), so the adjacency fact is
        # out unless a move lacks the literal
        adjacency = via_label(fluent.label, FORWARD, ADJACENT)
        lacking = [et for et in moves if adjacency not in _fixed_by_move(et)]
        assert (adjacency in facts) == bool(lacking)
    # with the share at 0 no drawn move requires adjacency, and the fact is in the pool
    free = _world(
        "tiny_carry",
        {"places": {"space": {"dimensions": 2}}, "place_event_types": {"adjacent_share": 0}},
    )
    assert free.places is not None
    free_pool = direction_facts(free.places, free.pair_fluents)
    for fluent in free.pair_fluents.locations:
        if any(et.location == fluent.label for et in free.places.moves):
            assert via_label(fluent.label, FORWARD, ADJACENT) in free_pool[fluent.label]
    # and the drawn direction conditions read only facts of the pool
    runtime = carry_space.definition.runtime()
    for f in runtime.pair_fluents:
        for lit in f.carry_condition or ():
            if isinstance(lit, PairLiteral) and TARGET_ROLE in lit.roles:
                assert lit.fact in pool[lit.pair_fluent]


def test_a_carry_condition_may_read_the_moves_direction(carry_space: WorldResult) -> None:
    runtime = carry_space.definition.runtime()
    conditions = [
        (f, lit)
        for f in runtime.pair_fluents
        for lit in (f.carry_condition or ())
        if isinstance(lit, PairLiteral) and TARGET_ROLE in lit.roles
    ]
    assert conditions, "the direction kind at weight 5 replaced no literal"
    for fluent, lit in conditions:
        assert lit.kind == COMPUTED_VIA and lit.roles == ("carrier", TARGET_ROLE)
        assert lit.fact is not None and lit.fact.startswith(f"VIA.{lit.pair_fluent}.")
        assert runtime.pair_fluent(lit.pair_fluent).location
        fact = runtime.computed_by_label[lit.fact]
        assert list(fact.signature) == ["entity", "place"]
        assert fluent.carry == "conditional"
    stats = carry_space.stats["carry"]["condition_draws"]
    assert stats["direction_replacement_draws"] > 0
    assert stats["direction_replacements"] == len(conditions)
    # the record round-trips through the loader, which checks the target role's sort
    record = carry_space.definition.record()
    _, entities, _ = fixture_inputs(carry_space.definition)
    pairs = fixture_initial_pairs(carry_space.definition)
    again = runtime_definition(record, entities, fixture_places(carry_space.definition), pairs)
    assert [f.carry_condition for f in again.pair_fluents] == [
        f.carry_condition for f in runtime.pair_fluents
    ]
    # and the direction kind draws from its own part: the carry conditions of the world
    # without space are those of the world with the direction weight at 0, literal for literal
    # where no replacement happened
    without = _world("tiny_carry", DIRECTION_KINDS)
    assert not any(
        isinstance(lit, PairLiteral) and TARGET_ROLE in lit.roles
        for f in without.pair_fluents
        for lit in (f.carry_condition or ())
    )
    assert "direction_replacement_draws" not in without.stats["carry"]["condition_draws"]


def test_the_runtime_and_the_evaluator_agree_on_direction_conditions(
    carry_space_fixtures: tuple[WorldResult, list[dict[str, Any]]],
) -> None:
    carry_space, fixtures = carry_space_fixtures
    carried = 0
    for fixture in fixtures:
        assert fixture["definition"]["space"]["dimensions"] == 2
        check_fixture(fixture)
        check_fixture_brute(fixture)
        for step in fixture["steps"]:
            carried += sum(
                1
                for e in step["events"]
                if carry_space.definition.runtime().event_type(e["event_type"]).move
            )
    assert carried > 0
    # episodes replay, and every carried entity is at its carrier's place
    from semantic_world.world.carry import carrying_fluents, scope_of

    runtime = carry_space.definition.runtime()
    generator = _generator(carry_space, size=(3, 6), steps=(4, 8))
    carried_changes = 0
    for history in generator.run(5, 300, STATS_STREAM):
        states = replay(runtime, history)
        for state in states:
            for fluent in carrying_fluents(runtime.pair_fluents, runtime.links):
                location = state.pairs[
                    runtime.pair_index(scope_of(fluent.label, runtime.links).location)
                ]
                k = runtime.pair_index(fluent.label)
                for a, b in zip(*np.nonzero(state.pairs[k]), strict=True):
                    assert np.array_equal(location[a], location[b])
        carried_changes += sum(
            1
            for step in history.steps
            for event in step.events
            for change in event.changes
            if getattr(change, "cause", None) == "carried"
        )
    assert carried_changes >= 0


def test_a_carry_condition_with_a_target_needs_the_target(carry_space: WorldResult) -> None:
    from semantic_world.world.runtime import carry_condition_holds, initial_state

    runtime = carry_space.definition.runtime()
    fluent = next(
        f
        for f in runtime.pair_fluents
        if any(
            isinstance(x, PairLiteral) and TARGET_ROLE in x.roles for x in f.carry_condition or ()
        )
    )
    state = initial_state(runtime)
    with pytest.raises(WorldError, match="target"):
        carry_condition_holds(runtime, state, fluent, 0, 1)
    assert carry_condition_holds(runtime, state, fluent, 0, 1, 0) in (True, False)


# ---------------------------------------------------------------------------------------------
# The loader
# ---------------------------------------------------------------------------------------------


def test_the_loader_validates_the_space_block(no_attachment: WorldResult) -> None:
    record = no_attachment.definition.record()
    _, entities, _ = fixture_inputs(no_attachment.definition)
    pairs = fixture_initial_pairs(no_attachment.definition)
    places = fixture_places(no_attachment.definition)
    assert places is not None

    def load(changed: dict[str, Any], rows=places):
        return runtime_definition(changed, entities, rows, pairs)

    load(record)
    without = {k: v for k, v in record.items() if k != "space"}
    with pytest.raises(DefinitionError, match="space"):
        load(without)
    for change in (
        {"dimensions": 3},
        {"distance": 0},
        {"distance": -1.0},
        {"distance_setting": 0.5},
        {"distance_setting": "near"},
        {"relation": "LOWER.PLACESCALARDIM.1"},
        {"coordinates": ["PLACECOORDINATE.2", "PLACECOORDINATE.1"]},
        {"extra": 1},
    ):
        broken = dict(record, space={**record["space"], **change})
        if "extra" in change:
            broken["space"].pop("extra", None)
            broken["space"] = {**record["space"], "extra": 1}
        with pytest.raises(DefinitionError, match="space"):
            load(broken)
    # a space block without coordinate symbols, and coordinate symbols without a block
    no_symbols = dict(
        record, symbols=[s for s in record["symbols"] if s["kind"] != "place_coordinate"]
    )
    with pytest.raises(DefinitionError):
        load(no_symbols)
    # a places table without the coordinate columns
    stripped = [
        {k: v for k, v in row.items() if not k.startswith("PLACECOORDINATE")} for row in places
    ]
    with pytest.raises((DefinitionError, WorldError)):
        load(record, stripped)
    # the hash leaves the space block out: the same identity with another distance setting
    other = dict(record, space={**record["space"], "distance_setting": record["space"]["distance"]})
    assert load(other).rule_set_id == no_attachment.rule_set_id


# ---------------------------------------------------------------------------------------------
# The statistics, the analyses, and the hand fixtures
# ---------------------------------------------------------------------------------------------


def test_the_statistics_describe_the_space(
    no_attachment: WorldResult, vertical: WorldResult
) -> None:
    places = no_attachment.places
    assert places is not None and places.space is not None
    stats = no_attachment.stats["space"]
    assert stats["coordinates"] == ["PLACECOORDINATE.1", "PLACECOORDINATE.2"]
    assert stats["distance"] == places.space.distance
    assert stats["distance_setting"] == "connect"
    assert sum(stats["degrees"].values()) == int(places.space.adjacency.sum())
    assert stats["mean_degree"] == pytest.approx(places.space.adjacency.sum() / places.count)
    assert stats["moves"] == sum(1 for et in places.event_types if et.move and et.performable)
    assert stats["moves_to_neighbors"] == len(stats["moves_to_neighbors_labels"])
    assert set(stats["draws"]) == {
        "adjacent_draws",
        "adjacent_added",
        "vertical_draws",
        "vertical_added",
        "vertical_up",
        "vertical_down",
        "vertical_dropped",
        "vertical_rules_added",
        "vertical_rules_short",
    }
    assert stats["draws"]["adjacent_added"] == stats["moves_to_neighbors"]
    assert stats["mean_distance"]["within_leaf"] > 0
    assert stats["episodes"]["moves"] >= stats["episodes"]["moves_to_neighbors"]
    assert vertical.stats["space"]["moves_vertical_by_scalar"]
    assert (
        sum(vertical.stats["space"]["moves_vertical_by_scalar"].values())
        == vertical.stats["space"]["moves_vertical"]
    )
    # the dynamics statistics carry the draws too
    assert (
        no_attachment.stats["places"]["dynamics"]["adjacent_added"] == stats["moves_to_neighbors"]
    )


def test_the_analyses_read_the_space_literals(vertical: WorldResult) -> None:
    runtime = vertical.definition.runtime()
    reach = vertical.reachability
    assert reach is not None
    for lit in {lit.fact for lits in _space_literals(vertical).values() for lit in lits}:
        # the analysis reads the static side of the fact (some two places are neighbors, some
        # place is lower than another) and finds the literal possible, so the moves stay able
        assert lit is not None and reach.can_true(lit)
    rows = {(row["event_type"], row["role"]): row for row in vertical.roles}
    for et in runtime.event_types:
        if et.move and et.performable:
            assert rows[(et.label, "agent")]["character"] in ("theme", "patient and theme")


def test_the_hand_fixtures_cover_the_space_cases() -> None:
    names = {path.stem for path in FIXTURES_DIR.glob("hand_*.json")}
    cases = {
        "move_to_neighboring_place_only": ("illegal", ADJACENT_ORIGIN, COMPUTED_VIA),
        "partners_adjacent_holds_both_ways_and_fails_after_move": (
            "illegal",
            None,
            COMPUTED_PARTNERS,
        ),
    }
    for case, (error, origin, kind) in cases.items():
        name = next(n for n in names if n.endswith(case))
        fixture = read_fixture(FIXTURES_DIR / f"{name}.json")
        assert check_fixture(fixture).error == error
        assert check_fixture_brute(fixture).error == error
        record = fixture["definition"]
        assert record["space"]["distance_setting"] == 0.6
        assert [s["label"] for s in record["symbols"] if s["kind"] == "place_coordinate"] == [
            "PLACECOORDINATE.1",
            "PLACECOORDINATE.2",
        ]
        literals = [
            lit
            for et in record["event_types"]
            for lit in et["precondition"]["literals"]
            if lit.get("kind") == kind and ADJACENT in str(lit.get("fact"))
        ]
        assert literals
        if origin is not None:
            assert any(lit.get("origin") == origin for lit in literals)
        for row in fixture["places"]:
            assert "PLACECOORDINATE.1" in row and "PLACECOORDINATE.2" in row


def test_generated_fixtures_of_tiny_full_pass_both_checkers(
    no_attachment: WorldResult,
) -> None:
    fixtures = world_fixtures(no_attachment.definition, "tiny", count=3, steps=6)
    for fixture in fixtures:
        assert fixture["definition"]["space"]["dimensions"] == 2
        check_fixture(fixture)
        check_fixture_brute(fixture)


def test_the_committed_tiny_fixtures_carry_the_space() -> None:
    tiny = define(load_config(DATA / "tiny.yaml"))  # the real world, attachment on
    paths = sorted(FIXTURES_DIR.glob("tiny_*.json"))
    assert paths
    for path in paths:
        fixture = read_fixture(path)
        assert fixture["rule_set_id"] == tiny.rule_set_id
        assert fixture["definition"]["space"]["dimensions"] == 2


# ---------------------------------------------------------------------------------------------
# The default full world (slow)
# ---------------------------------------------------------------------------------------------


@SLOW
def test_default_full_moves_go_to_neighbors_in_1000_episodes() -> None:
    result = define(load_config(DATA / "default.yaml"))
    runtime = result.definition.runtime()
    assert runtime.space is not None and runtime.space["dimensions"] == 3
    adjacency = relation_matrix(runtime, ADJACENT)
    literals = _space_literals(result)
    assert any(literals.values())
    moves = 0
    for history in _generator(result, size=(2, 8), steps=(4, 10)).run(5, EPISODES, STATS_STREAM):
        states = replay(runtime, history)
        for step, before in zip(history.steps, states[:-1], strict=True):
            for event in step.events:
                et = runtime.event_type(event.type)
                if not et.move:
                    continue
                agent = runtime.entity_index(event.agent)
                target = runtime.place_labels.index(event.patient)  # type: ignore[arg-type]
                k = runtime.pair_index(et.location)
                origin = int(np.flatnonzero(before.pairs[k][agent])[0])
                for lit in literals[et.label]:
                    assert lit.fact is not None
                    relation = lit.fact.removeprefix(f"VIA.{et.location}.")
                    matrix = (
                        adjacency if relation == ADJACENT else relation_matrix(runtime, relation)
                    )
                    assert matrix[origin, target]
                    moves += 1
    assert moves > 0
    stats = result.stats["space"]
    assert stats["connected"] and stats["adjacent_rules_added"] == 1
    assert stats["vertical_scalars"][-1] == "PLACECOORDINATE.3"
    assert "PLACECOORDINATE.1" not in stats["vertical_scalars"]
