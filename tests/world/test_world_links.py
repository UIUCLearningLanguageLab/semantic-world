"""Stage d3a of phase (d): the links between pair fluents (``docs/specs/WORLD_PHASE_D.md``,
"Links between pair fluents", WM.82).

What the tests check, as properties: the stream ``world:links`` comes after every other stream,
and with the links off the tiny world is the world of stage d2 (the identity is kept in
``tests/figures/snapshot.yaml`` as ``baselines.links_off``, checked by
``test_world_off_settings.py``; since stage d7b ``tiny.yaml`` carries the links, until then the
held-apart ``tiny_full.yaml`` did); every link of the tiny world obeys the structural rules, and
every add, delete, and move carries the literals, effects, and endings the links compile; no
link is broken at any time point of 1,000 episodes, and replay reproduces every ending; applying
a step's events together equals applying them one at a time in every order on 1,000 random
non-interfering sets, over states drawn under the links; the runtime and the brute-force
evaluator agree on legality and derivation in 1,000 random states; a state that breaks a link
is the documented error; an event file declares links and a broken one names the entry; the
loader validates the link records; the initial pairs and the redrawn pairs of episodes obey the
links; the statistics describe them; and the analyses read the endings.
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
from semantic_world.world.carry import CARRIED_CAUSE
from semantic_world.world.config import LinksConfig, config_from_mapping, load_config
from semantic_world.world.definition import RuntimeDefinition, runtime_definition
from semantic_world.world.dynamics import LINK_ORIGIN, SCOPE_ORIGIN, Effect, PairLiteral
from semantic_world.world.episodes import (
    STATS_STREAM,
    EpisodeGenerator,
    EpisodeSettings,
    Relatedness,
)
from semantic_world.world.errors import DefinitionError, LinkViolationError
from semantic_world.world.event_types import pair_effect_key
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
from semantic_world.world.generate import WorldResult, _initial_present, define
from semantic_world.world.history import replay
from semantic_world.world.links import (
    EXCLUSION,
    INCLUSION,
    SCOPE,
    Link,
    Links,
    check_links,
    draw_inclusions_and_exclusions,
    draw_links,
    draw_pairs_under_links,
    draw_scopes,
    link_effects,
)
from semantic_world.world.planning_graph import dead_values_of_effects
from semantic_world.world.runtime import (
    Event,
    State,
    apply,
    derive,
    initial_state,
    legal_bindings,
    link_relations,
    link_violations_of,
)
from semantic_world.world.streams import STREAM_NAMES, WorldStreams

DATA = Path("data/world")
RANDOM_STATES = 1000
RANDOM_SETS = 1000
EPISODES = 1000
LIVE_FIRST_PAIR = {"pair_fluents": {"fluents": {"PAIRFL.1": {"initial_rate": 0.2}}}}
"""The tiny world's first pair fluent between entities starts empty and nothing adds it, so
since stage d10 (Jon's ruling WM.203) the inclusion draw leaves it out and, with one candidate
left, draws nothing: a rate that lets it hold keeps the inclusion these tests are about. In
``LINKS_OFF`` and ``ATTACHMENT_OFF`` alike, so that the worlds differ by the links alone."""
LINKS_OFF = {
    "pair_fluents": {
        "links": {"scope_share": 0, "inclusions": 0, "exclusions": 0},
        **LIVE_FIRST_PAIR["pair_fluents"],
    },
    # the attachment pair fluent (stage d5b) needs a scope link: off with the links
    "parts": {"attachment": 0, "arrangement_rules": 0, "arrangement_preconditions": 0},
    # the two moves of ``ATTACHMENT_OFF``, so that the two worlds differ by the links alone
    "place_event_types": {"act_rules": 0},
}
"""The links off, as ``figures.OFF_SETTINGS["links_off"]`` turns them off, on the world of
``ATTACHMENT_OFF``."""
HEAVY_LINKS = {"pair_fluents": {"links": {"scope_share": 1.0, "inclusions": 1, "exclusions": 1}}}
"""Every pair fluent between entities scoped, and the inclusion and the exclusion the two pair
fluents of ``tiny`` allow (an exclusion of the included fluent from the including one is
refused, so the exclusion may fail)."""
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


ATTACHMENT_OFF = {
    "parts": {"attachment": 0, "arrangement_rules": 0, "arrangement_preconditions": 0},
    "place_event_types": {"act_rules": 0},
    **LIVE_FIRST_PAIR,
}
"""The quota ``act_rules`` of the stage d7b follow-up (WM.173) would make one of ``tiny``'s two
moves an act, and the one move left is legal too rarely for the episodes to end a pair, so the
links tests keep the two moves. Since the stage d5b follow-up (WM.144) the attachment quota
takes one of ``tiny``'s two symmetric pair fluents between entities and makes it asymmetric,
functional, and carrying, a profile under which the inclusion these tests read cannot be drawn.
The links tests run on the world of stage d3a, with the attachment off;
``test_world_attachment.py`` checks the links and the carrying of ``tiny`` itself."""


@pytest.fixture(scope="module")
def no_attachment() -> WorldResult:
    return _world("tiny", ATTACHMENT_OFF)


@pytest.fixture(scope="module")
def runtime(no_attachment: WorldResult) -> RuntimeDefinition:
    return no_attachment.definition.runtime()


@pytest.fixture(scope="module")
def brute(no_attachment: WorldResult) -> BruteForce:
    record, entities, _ = fixture_inputs(no_attachment.definition)
    return BruteForce(record, entities, fixture_places(no_attachment.definition) or ())


@pytest.fixture(scope="module")
def heavy() -> WorldResult:
    return _world("tiny", HEAVY_LINKS, ATTACHMENT_OFF)


@pytest.fixture(scope="module")
def no_attachment_folder(
    no_attachment: WorldResult, tmp_path_factory: pytest.TempPathFactory
) -> Path:
    return no_attachment.write(tmp_path_factory.mktemp("world") / "tiny")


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


def _random_state(definition: RuntimeDefinition, rng: np.random.Generator) -> State:
    """A random state that obeys the links: Boolean fluents at 0 or 1, numeric fluents uniform
    in their ranges, every entity at a place drawn uniformly, the unlinked pair fluents drawn
    by the initial-pair procedure at a rate from ``[0, 0.3, 0.6]``, and the linked ones under
    the links at the same rates."""
    from semantic_world.world.pair_fluents import draw_initial_pairs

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


def _linked(definition: RuntimeDefinition) -> list[str]:
    return [
        f.label
        for f in definition.pair_fluents
        if not f.location and definition.links.of_fluent(f.label)
    ]


# ---------------------------------------------------------------------------------------------
# The stream, the settings, and the identity with the links off
# ---------------------------------------------------------------------------------------------


def test_the_links_stream_comes_after_every_existing_stream(
    no_attachment: WorldResult,
) -> None:
    # stage d3b's world:carry and world:computed_conditions follow it (test_world_carry.py),
    # then stage d4's world:coordinates (test_world_space.py)
    assert STREAM_NAMES[-6] == "links"
    assert list(WorldStreams(1).seeds())[-6] == "world:links"
    assert "world:links" in no_attachment.stream_seeds


def test_the_defaults_are_the_specifications_and_the_example_worlds_turn_the_links_off() -> None:
    assert LinksConfig() == LinksConfig(0.5, 1, 1) and LinksConfig().on  # since stage d7b
    assert not LinksConfig(0.0, 0, 0).on
    for name in ("tiny_pairs", "tiny_place_chain", "tiny_carry", "tiny_assembly"):
        config = load_config(DATA / f"{name}.yaml")
        assert config.pair_fluents is not None and not config.pair_fluents.links.on
    for name in ("tiny", "default"):
        config = load_config(DATA / f"{name}.yaml")
        assert config.pair_fluents is not None and config.pair_fluents.links.on
        assert config.pair_fluents.links.scope_share == 0.5
        assert config.pair_fluents.links.inclusions == 1
    assert load_config(DATA / "default.yaml").pair_fluents.links.exclusions == 1  # type: ignore[union-attr]
    assert load_config(DATA / "tiny.yaml").pair_fluents.links.exclusions == 0  # type: ignore[union-attr]
    with pytest.raises(ConfigError, match="scope_share"):
        config_from_mapping(
            _deep_update(_mapping("tiny"), {"pair_fluents": {"links": {"scope_share": 2}}}),
            source="<test>",
        )
    with pytest.raises(ConfigError, match="inclusions"):
        config_from_mapping(
            _deep_update(_mapping("tiny"), {"pair_fluents": {"links": {"inclusions": -1}}}),
            source="<test>",
        )


def test_with_the_links_off_tiny_full_is_the_world_of_stage_d2(
    no_attachment: WorldResult,
) -> None:
    """The links draw from a stream created after every other stream, so with them off (and
    with the attachment pair fluent of stage d5b off, which needs a scope link) every record is
    the one of stage d2: no link symbol, no compiled literal or effect of a link, no ending, no
    ``links`` block, and no ending figure in the episode statistics. The identity of that world
    is kept in the snapshot as ``baselines.links_off.no_attachment`` and checked by
    ``test_world_off_settings.py``."""
    off = _world("tiny", LINKS_OFF)
    assert off.rule_set_id != no_attachment.rule_set_id
    assert not off.definition.links
    record = off.definition.record()
    assert not any(s["kind"] == "link" for s in record["symbols"])
    for et in record["event_types"]:
        assert all(e.get("kind") != "ending" and "link" not in e for e in et["effects"])
        assert all(
            lit.get("origin") not in (LINK_ORIGIN, SCOPE_ORIGIN)
            for lit in et["precondition"]["literals"]
        )
    assert "links" not in off.stats
    assert "ending_changes_per_move" not in off.stats["episodes"]
    assert "caused_pair_changes" not in off.stats["episodes"]
    # the pair fluents, places, and computed facts are those of the world: the links change
    # nothing drawn before them
    same = ("pair_fluent", "computed", "place_property", "place_scalar")
    assert [s for s in record["symbols"] if s["kind"] in same] == [
        s for s in no_attachment.definition.record()["symbols"] if s["kind"] in same
    ]


def test_two_definitions_of_tiny_full_are_the_same(no_attachment: WorldResult) -> None:
    again = _world("tiny", ATTACHMENT_OFF)
    assert again.rule_set_id == no_attachment.rule_set_id
    assert again.definition.record() == no_attachment.definition.record()
    assert again.stats == no_attachment.stats


# ---------------------------------------------------------------------------------------------
# The links of no_attachment and what they compile
# ---------------------------------------------------------------------------------------------


def _compiled_literals(definition: RuntimeDefinition, et) -> list:
    return [lit for lit in et.precondition if lit.origin in (LINK_ORIGIN, SCOPE_ORIGIN)]


def test_tiny_full_has_links_that_obey_the_rules(no_attachment: WorldResult) -> None:
    links = no_attachment.definition.links
    assert links and links.labels == tuple(f"LINK.{i}" for i in range(1, len(links) + 1))
    runtime = no_attachment.definition.runtime()
    check_links(links, {f.label: f for f in runtime.pair_fluents}, runtime.computed_by_label)
    between = {f.label for f in runtime.pair_fluents if not f.location}
    locations = [f.label for f in runtime.pair_fluents if f.location]
    for link in links:
        assert link.first in between
        if link.kind == SCOPE:
            assert link.computed and link.location in locations
            assert link.second == f"SAME.{link.location}"
        elif link.kind == EXCLUSION:
            assert link.second in between and link.second != link.first
        else:
            assert link.second in between or link.second in runtime.computed_by_label
    # the symbol table carries them after the computed facts and before the event types
    kinds = [s["kind"] for s in no_attachment.definition.record()["symbols"]]
    assert kinds.index("link") > max(i for i, k in enumerate(kinds) if k == "computed")
    assert max(i for i, k in enumerate(kinds) if k == "link") < min(
        i for i, k in enumerate(kinds) if k in ("event_type", "place_event_type")
    )
    assert no_attachment.stats["links"]["count"] == len(links)


def test_every_add_delete_and_move_carries_what_the_links_compile(
    no_attachment: WorldResult,
) -> None:
    runtime = no_attachment.definition.runtime()
    links = runtime.links
    compiled_literals = compiled_effects = endings = 0
    for et in runtime.event_types:
        if not et.performable:
            continue
        for effect in et.effects:
            if effect.ending:
                continue
            if not effect.pair or runtime.pair_fluent(effect.fluent).location:
                continue
            if effect.value:
                # an add on a linked pair fluent, conditional or not (WM.116), carries one
                # compiled literal per link of its pair fluent, naming the other side
                for link in links.of_fluent(effect.fluent):
                    wanted = [
                        lit
                        for lit in _compiled_literals(runtime, et)
                        if lit.first == effect.role
                        and lit.second == effect.second
                        and (
                            (
                                link.kind == SCOPE
                                and lit.kind == "pair_same"
                                and lit.pair_fluent == link.location
                            )
                            or (
                                link.kind == EXCLUSION
                                and lit.kind == "pair"
                                and lit.pair_fluent == link.second
                                and not lit.value
                            )
                            or (
                                link.kind == INCLUSION
                                and not link.computed
                                and lit.kind == "pair"
                                and lit.pair_fluent == link.second
                                and lit.value
                            )
                            or (
                                link.kind == INCLUSION and link.computed and lit.fact == link.second
                            )
                        )
                    ]
                    assert len(wanted) == 1, (et.label, link.text, effect.text)
                    assert wanted[0].origin == link.origin
                    compiled_literals += 1
            else:
                # a delete on an including pair fluent deletes the included pairs too
                for link in links.including(effect.fluent):
                    # the same written pair: unordered on a symmetric included pair fluent,
                    # as ``link_effects`` keys it, so a delete the event type has in the other
                    # order counts
                    included = runtime.pair_fluent(link.first)
                    key = pair_effect_key(
                        Effect(effect.role, link.first, False, (), effect.second), included
                    )
                    wanted = [
                        e
                        for e in et.effects
                        if e.pair
                        and not e.value
                        and e.fluent == link.first
                        and pair_effect_key(e, included) == key
                    ]
                    assert len(wanted) == 1, (et.label, link.text, effect.text)
                    if wanted[0].origin == LINK_ORIGIN:
                        # compiled; an effect the event type had already is not added twice
                        assert wanted[0].link == link.label
                        assert wanted[0].condition == effect.condition
                        compiled_effects += 1
        if et.move:
            location = next(
                e.fluent for e in et.effects if e.pair and runtime.pair_fluent(e.fluent).location
            )
            scoped = {link.first for link in links.scopes_on(location)}
            found = [e for e in et.effects if e.ending]
            assert {e.fluent for e in found} == scoped
            assert all(
                e.role == "agent" and e.origin == SCOPE_ORIGIN and e.link in links for e in found
            )
            assert all(not e.value and e.condition == () and e.second is None for e in found)
            assert et.effects.index(found[0]) > max(
                i for i, e in enumerate(et.effects) if not e.ending
            )
            endings += len(found)
        else:
            assert not any(e.ending for e in et.effects) or any(
                links[e.link].computed and links[e.link].kind != SCOPE
                for e in et.effects
                if e.ending
            )
    assert endings > 0
    stats = no_attachment.stats["links"]
    assert stats["compiled_literals"]["total"] == compiled_literals
    assert stats["compiled_effects"]["total"] == compiled_effects + endings
    assert stats["compiled_effects"]["by_origin"].get("ending_scope", 0) == endings
    moves = [et for et in runtime.event_types if et.move]
    assert stats["endings_per_move"] == pytest.approx(endings / len(moves))


def test_the_heavy_settings_scope_every_pair_fluent(heavy: WorldResult) -> None:
    runtime = heavy.definition.runtime()
    between = [f.label for f in runtime.pair_fluents if not f.location]
    scoped = {link.first for link in runtime.links if link.kind == SCOPE}
    assert scoped == set(between)
    assert heavy.stats["links"]["draws"]["scopes"] == len(between)
    assert heavy.stats["links"]["draws"]["inclusions"] == 1
    check_links(
        runtime.links, {f.label: f for f in runtime.pair_fluents}, runtime.computed_by_label
    )
    for et in runtime.event_types:
        if et.move:
            assert {e.fluent for e in et.effects if e.ending} == set(between)


def test_draw_links_obeys_the_rules_for_every_seed() -> None:
    """Over three pair fluents between entities (two leave no room for an exclusion beside an
    inclusion), every drawn set obeys the structural rules, and every kind is drawn."""
    three = _world("tiny", LINKS_OFF, ATTACHMENT_OFF, {"pair_fluents": {"count": 3}})
    pair_fluents = three.definition.pair_fluents
    assert pair_fluents is not None and len(pair_fluents) == 4
    facts = three.definition.runtime().computed_by_label
    by_label = {f.label: f for f in pair_fluents}
    config = LinksConfig(scope_share=0.5, inclusions=2, exclusions=2)
    kinds_seen = set()
    for seed in range(60):
        links, stats = draw_links(pair_fluents, config, np.random.default_rng(seed))
        check_links(links, by_label, facts)
        kinds_seen |= {link.kind for link in links}
        assert stats["scopes"] + stats["inclusions"] + stats["exclusions"] == len(links)
        assert stats["inclusions"] + stats["inclusions_failed"] == 2
        assert stats["exclusions"] + stats["exclusions_failed"] == 2
    assert kinds_seen == {SCOPE, INCLUSION, EXCLUSION}
    # with every setting at 0 nothing is drawn and the stream is untouched
    rng = np.random.default_rng(7)
    before = rng.bit_generator.state
    links, stats = draw_links(pair_fluents, LinksConfig(0.0, 0, 0), rng)
    assert len(links) == 0 and all(v == 0 for v in stats.values())
    assert rng.bit_generator.state == before
    # an event file's links come first, and the drawn ones follow in label order
    given = Links([Link("LINK.1", EXCLUSION, "PAIRFL.1", "PAIRFL.2")])
    links, _ = draw_links(
        pair_fluents,
        LinksConfig(scope_share=1.0, inclusions=0, exclusions=0),
        np.random.default_rng(1),
        given,
    )
    assert links[0] == given[0] and links.labels == tuple(
        f"LINK.{i}" for i in range(1, len(links) + 1)
    )
    assert all(link.kind == SCOPE for link in list(links)[1:])


def _dead_pair_fluents(result: WorldResult) -> set[str]:
    """The pair fluents between entities that the effects-only reading of the reachability
    analysis finds can never hold, read from the finished definition's effects as the dynamics
    read them between the effects and the preconditions (``_Dynamics.dead_pair_fluents``)."""
    runtime = result.definition.runtime()
    rates = {f.label: f.initial_rate for f in runtime.pair_fluents if not f.total}
    effects = [e for et in runtime.event_types for e in et.effects]
    _, dead = dead_values_of_effects({}, rates, effects)
    return dead


def test_the_inclusions_and_exclusions_are_drawn_over_pair_fluents_that_can_hold() -> None:
    """Jon's ruling WM.203 (stage d10): the second half of the link draw offers only the pair
    fluents between entities that the effects-only reading finds can hold, counts the ones it
    left out, and is the second half of ``draw_links`` with the same generator."""
    four = _world("tiny", LINKS_OFF, ATTACHMENT_OFF, {"pair_fluents": {"count": 4}})
    pair_fluents = four.definition.pair_fluents
    assert pair_fluents is not None
    between = [f.label for f in pair_fluents if not f.location]
    assert len(between) == 4  # three candidates: room for an exclusion beside an inclusion
    config = LinksConfig(scope_share=0.5, inclusions=2, exclusions=2)
    dead = {between[0]}
    drawn_kinds = set()
    for seed in range(60):
        links, stats = draw_links(pair_fluents, config, np.random.default_rng(seed), dead=dead)
        assert stats["dead_excluded"] == 1
        for link in links:
            if link.kind == SCOPE:
                continue  # a scope is not the ruling's: drawn before the effects, as ever
            assert link.first not in dead and link.second not in dead
            drawn_kinds.add(link.kind)
        # the two halves with one generator are the draw in one go
        rng = np.random.default_rng(seed)
        scopes, half = draw_scopes(pair_fluents, config, rng)
        assert all(link.kind == SCOPE for link in scopes)
        assert half["inclusions"] == 0 and half["exclusions"] == 0 and half["dead_excluded"] == 0
        again, stats_again = draw_inclusions_and_exclusions(
            pair_fluents, config, rng, scopes, half, dead
        )
        assert list(again) == list(links) and stats_again == stats
    assert drawn_kinds == {INCLUSION, EXCLUSION}
    # with one live candidate nothing is drawn and the failure is counted, not the redraws
    links, stats = draw_links(
        pair_fluents, config, np.random.default_rng(1), dead=set(between[:-1])
    )
    assert all(link.kind == SCOPE for link in links)
    assert stats["inclusions_failed"] == 2 and stats["exclusions_failed"] == 2
    assert stats["inclusions_redrawn"] == 0 and stats["dead_excluded"] == len(between) - 1
    # with no inclusion or exclusion wanted the second half touches neither the generator nor
    # the counts, so a world that wants none is the world of before (the snapshot's identities)
    rng = np.random.default_rng(7)
    scopes, half = draw_scopes(pair_fluents, LinksConfig(0.5, 0, 0), rng)
    before = rng.bit_generator.state
    same, stats = draw_inclusions_and_exclusions(
        pair_fluents, LinksConfig(0.5, 0, 0), rng, scopes, half, dead
    )
    assert list(same) == list(scopes) and stats == half and stats["dead_excluded"] == 0
    assert rng.bit_generator.state == before


def test_a_drawn_world_links_only_pair_fluents_that_can_hold(heavy: WorldResult) -> None:
    """In a generated world (WM.203) no drawn inclusion or exclusion names a pair fluent that
    the effects-only reading finds dead; the count of the ones kept out is reported; and the
    initial pairs obey the links drawn after the effects, as they obey the scopes."""
    dead = _dead_pair_fluents(heavy)
    links = heavy.definition.links
    draws = heavy.stats["links"]["draws"]
    assert draws["dead_excluded"] == len(
        {f.label for f in heavy.definition.pair_fluents if not f.location} & dead  # type: ignore[union-attr]
    )
    for link in links:
        if link.kind != SCOPE:
            assert link.first not in dead and link.second not in dead
    runtime = heavy.definition.runtime()
    assert link_violations_of(runtime, initial_state(runtime).pairs) == []


@SLOW
def test_the_default_world_links_only_pair_fluents_that_can_hold() -> None:
    """The default world after the fix (WM.203): its inclusion and exclusion draws are over the
    pair fluents that can hold, so that the corpus's rule against empty statements (WM.92)
    does not silence the link it states."""
    result = define(load_config(DATA / "default.yaml"))
    dead = _dead_pair_fluents(result)
    assert result.definition.links
    for link in result.definition.links:
        if link.kind != SCOPE:
            assert link.first not in dead and link.second not in dead
    assert any(link.kind != SCOPE for link in result.definition.links)


# ---------------------------------------------------------------------------------------------
# Acceptance: the runtime, the brute-force evaluator, episodes, and replay
# ---------------------------------------------------------------------------------------------


def test_legal_and_derive_agree_with_brute_force_in_random_states(
    no_attachment: WorldResult, runtime: RuntimeDefinition, brute: BruteForce
) -> None:
    rng = np.random.default_rng(20261222)
    seen = {label: 0 for label in _performable(runtime)}
    # an event type the generator reports as never able (no binding satisfies its requirement;
    # since stage d5 the tiny world has one, whose key-lock constraint reads a count threshold) is
    # legal in no state, and the comparison covers every other
    never_able = {
        label
        for label, reason in no_attachment.stats["episodes"]["never_legal"].items()
        if reason == "never_able"
    }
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
    assert all(count > 0 for label, count in seen.items() if label not in never_able), seen
    assert all(seen[label] == 0 for label in never_able), seen


def test_applying_together_equals_one_at_a_time_in_every_order(
    runtime: RuntimeDefinition, brute: BruteForce
) -> None:
    rng = np.random.default_rng(20261223)
    sets = 0
    movers = 0
    ended = 0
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
            if all(
                not brute.interfere(_brute_event(runtime, event), _brute_event(runtime, other))
                for other in chosen
            ):
                chosen.append(event)
        together = apply(runtime, state, chosen)
        assert link_violations_of(runtime, together.pairs) == []
        for permutation in itertools.permutations(chosen):
            step = state
            for event in permutation:
                step = apply(runtime, step, [event], drift=False)
            assert step == apply(runtime, state, chosen, drift=False)
            assert all(
                np.array_equal(a, b) for a, b in zip(step.pairs, together.pairs, strict=True)
            )
        # the brute-force evaluator reaches the same pairs
        brute.step(
            _brute_state(runtime, state),
            _brute_numeric(runtime, state),
            [_brute_event(runtime, e) for e in chosen],
            _brute_pairs(runtime, state),
        )
        assert brute.pairs_record(brute.pairs_after) == together.pairs_record(runtime)
        for event in chosen:
            et = runtime.event_type(event.event_type)
            if et.move:
                movers += 1
                for fluent in {e.fluent for e in et.effects if e.ending}:
                    k = runtime.pair_index(fluent)
                    ended += int(
                        state.pairs[k][event.binding[0]].any()
                        or state.pairs[k][:, event.binding[0]].any()
                    )
                    assert not together.pairs[k][event.binding[0]].any()
                    assert not together.pairs[k][:, event.binding[0]].any()
        sets += 1
    assert sets == RANDOM_SETS and movers > 0 and ended > 0


@pytest.mark.parametrize("initial", ["keep", "redraw"])
def test_no_link_is_broken_in_episodes_and_replay_reproduces_every_ending(
    no_attachment: WorldResult, initial: str
) -> None:
    generator = _generator(no_attachment, initial=initial, size=(2, 6), steps=(4, 8))
    definition = generator.definition
    linked = _linked(definition)
    assert linked
    endings = 0
    compiled = 0
    for history in generator.run(3, EPISODES, STATS_STREAM):
        states = replay(definition, history)
        for state in states:
            assert link_violations_of(definition, state.pairs) == []
        for step, before, after in zip(history.steps, states[:-1], states[1:], strict=True):
            for event in step.events:
                et = definition.event_type(event.type)
                agent = definition.entity_index(event.agent)
                caused = [
                    c
                    for c in event.changes
                    if getattr(c, "cause", None) in (SCOPE_ORIGIN, LINK_ORIGIN)
                ]
                if et.move:
                    scoped = {e.fluent for e in et.effects if e.ending}
                    for fluent in scoped:
                        k = definition.pair_index(fluent)
                        held = before.pairs[k][agent].sum() + before.pairs[k][:, agent].sum()
                        kept = after.pairs[k][agent].sum() + after.pairs[k][:, agent].sum()
                        if definition.pair_fluent(fluent).carries:
                            # a carrying pair fluent (the tiny world's attachment since the d5b
                            # follow-up, WM.144) keeps the pairs within the carry group, which
                            # moves with the mover (stage d3b); every other pair of the mover ends
                            k_loc = definition.pair_index(et.location)
                            place = int(np.argmax(after.pairs[k_loc][agent]))
                            others = after.pairs[k][agent] | after.pairs[k][:, agent]
                            for other in np.nonzero(others)[0]:
                                assert after.pairs[k_loc][int(other), place]
                        else:
                            assert kept == 0
                        if definition.pair_fluent(fluent).symmetric:
                            held //= 2
                            kept //= 2
                        ending_changes = [
                            c for c in caused if c.cause == SCOPE_ORIGIN and c.pair_fluent == fluent
                        ]
                        assert len(ending_changes) == held - kept
                        assert all(
                            not c.to
                            and agent
                            in (definition.entity_index(c.first), definition.entity_index(c.second))
                            for c in ending_changes
                        )
                        endings += len(ending_changes)
                else:
                    assert all(c.cause == LINK_ORIGIN for c in caused)
                    compiled += len(caused)
    assert endings > 0
    assert compiled >= 0


def _two_at_one_place(runtime: RuntimeDefinition, state: State) -> tuple[int, int]:
    """Two entities, in entity order, that start at the same place."""
    location = next(f.label for f in runtime.pair_fluents if f.location)
    places = state.pairs[runtime.pair_index(location)].argmax(axis=1)
    return next(
        (i, j)
        for i in range(len(places))
        for j in range(len(places))
        if i != j and places[i] == places[j]
    )


def test_a_state_that_breaks_a_link_is_the_documented_error(runtime: RuntimeDefinition) -> None:
    """A link violation after a step is ``LinkViolationError`` (kind ``link``), which a correct
    definition never raises: here a pair of an included pair fluent is planted without its
    including pair, and an event that writes that pair fluent's row brings the check to it."""
    links = [link for link in runtime.links if link.kind == INCLUSION and not link.computed]
    assert links, "no_attachment has an inclusion in a pair fluent"
    link = links[0]
    state = initial_state(runtime)
    k = runtime.pair_index(link.first)
    pairs = [m.copy() for m in state.pairs]
    # two entities at one place, so that the planted pair breaks the inclusion alone and not
    # the scope of the included pair fluent (the no_attachment world scopes it too)
    first, second = _two_at_one_place(runtime, state)
    pairs[k][first, second] = True
    if runtime.pair_fluent(link.first).symmetric:
        pairs[k][second, first] = True
    pairs[runtime.pair_index(link.second)][first, second] = False
    pairs[runtime.pair_index(link.second)][second, first] = False
    broken = State(state.values, state.numeric, tuple(pairs))
    violations = link_violations_of(runtime, broken.pairs)
    assert [v[0].label for v in violations] == [link.label]
    assert violations[0][1][first, second]
    # a step that writes the broken pair fluent finds the violation
    writers = [
        et
        for et in runtime.event_types
        if et.performable
        and any(e.pair and e.fluent in (link.first, link.second) for e in et.effects)
    ]
    assert writers
    raised = False
    for et in writers:
        for binding in legal_bindings(runtime, broken, et.label):
            if first in binding or second in binding:
                continue  # an event about the planted pair could mend it
            with pytest.raises(LinkViolationError, match=link.label) as info:
                apply(runtime, broken, [Event(et.label, binding)])
            assert info.value.kind == "link"
            raised = True
            break
        if raised:
            break
    assert raised
    # the initial pairs of the world obey the links
    assert link_violations_of(runtime, state.pairs) == []


def test_redrawn_episodes_draw_the_linked_pairs_under_the_links(heavy: WorldResult) -> None:
    generator = _generator(heavy, initial="redraw", size=(3, 6), steps=(1, 2))
    definition = generator.definition
    linked = _linked(definition)
    held = dict.fromkeys(linked, 0)
    for history in generator.run(11, 300, STATS_STREAM):
        state = replay(definition, history)[0]
        assert link_violations_of(definition, state.pairs) == []
        participants = {definition.entity_index(p) for p in history.participants}
        for fluent in linked:
            matrix = state.pairs[definition.pair_index(fluent)]
            for i, j in zip(*np.nonzero(matrix), strict=True):
                assert int(i) in participants and int(j) in participants
            held[fluent] += int(matrix.any())
    # with the initial rate 0.2 some episode draws a scoped pair among entities at one place
    assert any(count > 0 for count in held.values()), held


# ---------------------------------------------------------------------------------------------
# Event files and the loader
# ---------------------------------------------------------------------------------------------

EVENT_FILE: dict[str, Any] = {
    "pair_fluents": {
        "PAIRFL.1": {"symmetry": "general", "functional": False, "initial_rate": 0.2},
        "PAIRFL.2": {"symmetry": "general", "functional": False, "initial_rate": 0.2},
        "PAIRFL.3": {"symmetry": "symmetric", "functional": False, "initial_rate": 0.2},
    },
    "links": {
        "LINK.1": {"kind": "scope", "first": "PAIRFL.1", "second": "PAIRFL.4"},
        "LINK.2": {"kind": "inclusion", "first": "PAIRFL.2", "second": "PAIRFL.1"},
        "LINK.3": {"kind": "exclusion", "first": "PAIRFL.3", "second": "PAIRFL.2"},
    },
    "event_types": {
        "EVENTTYPE2.1.1": {
            "requirement": "TRUE",
            "precondition": "TRUE",
            "effects": ["PAIRFL.2(agent, patient) := 1"],
        },
        "EVENTTYPE2.1.2": {
            "requirement": "TRUE",
            "precondition": "PAIRFL.1(agent, patient)",
            "effects": ["PAIRFL.1(agent, patient) := 0"],
        },
    },
}
"""Three pair fluents between entities and three links, on the tiny world with its location
fluent ``PAIRFL.4``: a scope naming the location fluent itself, an inclusion, and an exclusion."""


def _file_world(tmp_path: Path, data: dict[str, Any], **more: Any) -> WorldResult:
    path = tmp_path / "events.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    world = _mapping("tiny")
    world["event_types"]["event_file"] = str(path)
    world["pair_fluents"]["count"] = len(data["pair_fluents"])
    world["pair_fluents"]["links"] = {"scope_share": 0, "inclusions": 0, "exclusions": 0}
    # the quota conditional_rules (the stage d7b follow-up, WM.168) would make the file's
    # scoped PAIRFL.1 a conditional carrier, and so functional, which refuses the file's
    # conditional add on it; the share drew none at seed 1
    world["pair_fluents"]["carry"] = {"conditional_share": 0.25, "conditional_rules": 0}
    _deep_update(world, more)
    return define(config_from_mapping(world, source=str(DATA / "tiny.yaml")))


def test_an_event_file_declares_links_and_the_generator_compiles_them(tmp_path: Path) -> None:
    result = _file_world(tmp_path, EVENT_FILE)
    runtime = result.definition.runtime()
    assert [(link.kind, link.first, link.second) for link in runtime.links] == [
        (SCOPE, "PAIRFL.1", "SAME.PAIRFL.4"),
        (INCLUSION, "PAIRFL.2", "PAIRFL.1"),
        (EXCLUSION, "PAIRFL.3", "PAIRFL.2"),
    ]
    # the add of PAIRFL.2 carries the inclusion's literal and, PAIRFL.3 being excluded from
    # PAIRFL.2, the exclusion's, in link order
    add = runtime.event_type("EVENTTYPE2.1.1")
    assert [lit.text for lit in add.precondition] == [
        "PAIRFL.1(agent, patient)",
        "NOT PAIRFL.3(agent, patient)",
    ]
    assert all(lit.origin == LINK_ORIGIN for lit in add.precondition)
    # the delete of PAIRFL.1 deletes the included pair of PAIRFL.2
    delete = runtime.event_type("EVENTTYPE2.1.2")
    assert [e.text for e in delete.effects] == [
        "PAIRFL.1(agent, patient) := 0",
        "PAIRFL.2(agent, patient) := 0",
    ]
    assert delete.effects[1].origin == LINK_ORIGIN and delete.effects[1].link == "LINK.2"
    # every move ends the scoped PAIRFL.1
    for et in runtime.event_types:
        if et.move:
            assert [e.text for e in et.effects if e.ending] == ["END PAIRFL.1(agent)"]
    assert result.stats["links"]["count"] == 3 and result.stats["links"]["draws"]["scopes"] == 0
    # the world runs
    assert link_violations_of(runtime, initial_state(runtime).pairs) == []
    for history in _generator(result, size=(2, 5), steps=(3, 5)).run(1, 50, STATS_STREAM):
        for state in replay(runtime, history):
            assert link_violations_of(runtime, state.pairs) == []


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"LINK.1": {"kind": "scope", "first": "PAIRFL.1", "second": "PAIRFL.2"}}, "location"),
        ({"LINK.4": {"kind": "inclusion", "first": "PAIRFL.1", "second": "PAIRFL.2"}}, "cycle"),
        ({"LINK.2": {"kind": "inclusion", "first": "PAIRFL.9", "second": "PAIRFL.1"}}, "PAIRFL.9"),
        ({"LINK.3": {"kind": "exclusion", "first": "PAIRFL.3", "second": "PAIRFL.3"}}, "itself"),
        ({"LINK.4": {"kind": "exclusion", "first": "PAIRFL.2", "second": "PAIRFL.3"}}, "repeats"),
        ({"LINK.5": {"kind": "exclusion", "first": "PAIRFL.1", "second": "PAIRFL.3"}}, "LINK.4"),
        ({"LINK.3": {"kind": "friendship", "first": "PAIRFL.3", "second": "PAIRFL.2"}}, "kind"),
    ],
)
def test_a_broken_link_entry_names_the_file_and_the_entry(
    tmp_path: Path, change: dict[str, Any], message: str
) -> None:
    data = json.loads(json.dumps(EVENT_FILE))
    data["links"].update(change)
    with pytest.raises(ConfigError) as info:
        _file_world(tmp_path, data)
    assert "events.yaml" in str(info.value) and message in str(info.value)


CONDITIONAL_FILE: dict[str, Any] = json.loads(json.dumps(EVENT_FILE))
CONDITIONAL_FILE["event_types"]["EVENTTYPE2.1.1"]["effects"] = [
    "when agent.BOOLFL.1 then PAIRFL.2(agent, patient) := 1"
]
CONDITIONAL_FILE["event_types"]["EVENTTYPE2.2.1"] = {
    "requirement": "TRUE",
    "precondition": "NOT PAIRFL.1(agent, patient)",
    "effects": ["when patient.BOOLFL.2 then PAIRFL.1(agent, patient) := 1"],
}
"""``EVENT_FILE`` with conditional adds on linked pair fluents (Jon's ruling WM.116): on the
included and excluded ``PAIRFL.2``, and on the scoped ``PAIRFL.1``."""


def test_an_event_file_gives_a_conditional_add_on_a_linked_pair_fluent(tmp_path: Path) -> None:
    result = _file_world(tmp_path, CONDITIONAL_FILE)
    runtime = result.definition.runtime()
    # the link's literal is in the precondition, where the roles are bound, and the add keeps
    # its condition
    add = runtime.event_type("EVENTTYPE2.1.1")
    assert [lit.text for lit in add.precondition] == [
        "PAIRFL.1(agent, patient)",
        "NOT PAIRFL.3(agent, patient)",
    ]
    assert all(lit.origin == LINK_ORIGIN for lit in add.precondition)
    assert [e.text for e in add.effects] == [
        "when agent.BOOLFL.1 then PAIRFL.2(agent, patient) := 1"
    ]
    scoped = runtime.event_type("EVENTTYPE2.2.1")
    assert [lit.text for lit in scoped.precondition] == [
        "NOT PAIRFL.1(agent, patient)",
        "SAME.PAIRFL.4(agent, patient)",
    ]
    assert scoped.precondition[1].origin == SCOPE_ORIGIN
    assert scoped.effects[0].condition != ()
    # the loader accepts the record, and the brute-force evaluator agrees with the runtime
    # on every legal binding of the two event types in random states
    folder = result.write(tmp_path / "world")
    record = json.loads((folder / "definition.json").read_text(encoding="utf-8"))
    entities = pl.read_csv(folder / "entities.csv", schema_overrides={"label": pl.Utf8})
    places = pl.read_csv(folder / "places.csv", schema_overrides={"label": pl.Utf8})
    pairs = pl.read_csv(
        folder / "initial_pairs.csv",
        schema_overrides={c: pl.Utf8 for c in ("pair_fluent", "first", "second")},
    )
    loaded = runtime_definition(record, entities, places, pairs)
    assert loaded.record == record
    brute_record, brute_entities, _ = fixture_inputs(result.definition)
    brute = BruteForce(brute_record, brute_entities, fixture_places(result.definition) or ())
    rng = np.random.default_rng(20261224)
    added = skipped = 0
    for _ in range(200):
        state = _random_state(runtime, rng)
        for label in ("EVENTTYPE2.1.1", "EVENTTYPE2.2.1"):
            et = runtime.event_type(label)
            effect = et.effects[0]
            k = runtime.pair_index(effect.fluent)
            for binding in legal_bindings(runtime, state, label):
                event = Event(label, binding)
                after = apply(runtime, state, [event], drift=False)
                assert link_violations_of(runtime, after.pairs) == []
                brute.step(
                    _brute_state(runtime, state),
                    _brute_numeric(runtime, state),
                    [_brute_event(runtime, event)],
                    _brute_pairs(runtime, state),
                )
                assert brute.pairs_record(brute.pairs_after) == after.pairs_record(runtime)
                if after.pairs[k][binding[0], binding[1]]:
                    added += 1
                else:
                    skipped += 1
    assert added > 0 and skipped > 0
    # the world runs, and no link is broken
    for history in _generator(result, size=(2, 5), steps=(3, 5)).run(1, 50, STATS_STREAM):
        for state in replay(runtime, history):
            assert link_violations_of(runtime, state.pairs) == []


def test_generation_draws_conditions_on_adds_on_linked_pair_fluents() -> None:
    from semantic_world.world.event_types import compiled_literals

    every_effect = {
        "event_types": {"effects": {"conditional_share": 1.0}},
        # the conditional carrier's quota finds no condition under some seeds
        "pair_fluents": {"carry": {"conditional_share": 0, "conditional_rules": 0}},
    }
    found: list[tuple[WorldResult, str, Any]] = []
    # tiny seeds whose taxonomies define (``TINY_SEEDS`` of the pair-generation tests), without
    # the attachment, whose quota's add is the one add on its pair fluent (since stage d10's
    # link draw moved the other draws, WM.203, seeds 8 and 18 draw the conditional add)
    for seed in (1, 2, 3, 4, 5, 8, 18):
        result = _world("tiny", HEAVY_LINKS, ATTACHMENT_OFF, every_effect, {"seed": seed})
        runtime = result.definition.runtime()
        for et in runtime.event_types:
            if not et.performable:
                continue
            for effect in et.effects:
                if effect.pair and effect.value and effect.condition:
                    fluent = runtime.pair_fluent(effect.fluent)
                    if runtime.links.of_fluent(fluent.label):
                        found.append((result, et.label, effect))
                        # the links' literals are in the precondition
                        wanted = compiled_literals(
                            effect, fluent, runtime.links, runtime.computed_by_label
                        )
                        assert wanted
                        present = {lit.text for lit in et.precondition}
                        assert all(lit.text in present for lit in wanted), (et.label, effect.text)
    # with every effect conditional and every pair fluent linked, some add on a linked pair
    # fluent is conditional in some seed
    assert found, "no conditional add on a linked pair fluent in six seeds"
    for result in {id(r): r for r, _, _ in found}.values():
        runtime = result.definition.runtime()
        for history in _generator(result, size=(2, 5), steps=(3, 5)).run(1, 100, STATS_STREAM):
            for state in replay(runtime, history):
                assert link_violations_of(runtime, state.pairs) == []


def test_a_drawn_condition_never_reads_a_pair_a_compiled_delete_writes() -> None:
    """The compiled delete of an included pair fluent carries the including delete's condition
    (``link_effects``), so a drawn condition on a delete may not read a pair those deletes
    write either: "when NOT A(x, y) then B(x, y) := 0" would compile "when NOT A(x, y) then
    A(x, y) := 0", which reads the pair it writes (the rule of the dynamics; found at seed 5
    of the default full world, stage d5a). The sampler rejects such a literal and counts the
    rejection; with every effect conditional, the pair kind weighted up, and three pair
    fluents between entities (since stage d10's link draw, WM.203, the two of ``tiny`` with the
    first live give an inclusion whose compiled deletes the event types write already), seed 1
    of the tiny world draws one."""
    from semantic_world.world.event_types import pair_effect_key, pair_literal_key

    result = _world(
        "tiny",
        HEAVY_LINKS,
        ATTACHMENT_OFF,
        {
            "event_types": {"effects": {"conditional_share": 1.0, "condition_kinds": {"pair": 5}}},
            "pair_fluents": {"count": 3, "carry": {"conditional_share": 0, "conditional_rules": 0}},
        },
    )
    fix_ups = result.stats["pair_fluents"]["fix_ups"]
    assert fix_ups["pair_conditions_rejected_included"] >= 1
    runtime = result.definition.runtime()
    compiled = 0
    for et in runtime.event_types:
        for effect in et.effects:
            if not effect.pair or not effect.condition:
                continue
            key = pair_effect_key(effect, runtime.pair_fluent(effect.fluent))
            for lit in effect.condition:
                if isinstance(lit, PairLiteral):
                    assert pair_literal_key(lit, runtime.pair_fluent(lit.pair_fluent)) != key
            compiled += effect.origin == LINK_ORIGIN
    assert compiled, "the heavy links compile a conditional delete"
    # the statistic is in every world's fix-ups, 0 without links
    assert _world("tiny").stats["pair_fluents"]["fix_ups"]["pair_conditions_rejected_included"] == 0


def test_a_symmetric_pair_fluent_is_never_included_in_an_asymmetric_one(tmp_path: Path) -> None:
    data = json.loads(json.dumps(EVENT_FILE))
    data["pair_fluents"]["PAIRFL.2"]["symmetry"] = "asymmetric"
    data["links"]["LINK.3"] = {"kind": "inclusion", "first": "PAIRFL.3", "second": "PAIRFL.2"}
    with pytest.raises(ConfigError, match="symmetric"):
        _file_world(tmp_path, data)
    # in a general pair fluent it may be included
    data["pair_fluents"]["PAIRFL.2"]["symmetry"] = "general"
    runtime = _file_world(tmp_path, data).definition.runtime()
    assert runtime.links["LINK.3"].kind == INCLUSION


def test_the_loader_validates_link_records(
    no_attachment: WorldResult, no_attachment_folder: Path
) -> None:
    from semantic_world.world.identity import rule_set_id

    record = json.loads((no_attachment_folder / "definition.json").read_text(encoding="utf-8"))
    entities = pl.read_csv(
        no_attachment_folder / "entities.csv", schema_overrides={"label": pl.Utf8}
    )
    places = pl.read_csv(no_attachment_folder / "places.csv", schema_overrides={"label": pl.Utf8})
    pairs = pl.read_csv(
        no_attachment_folder / "initial_pairs.csv",
        schema_overrides={c: pl.Utf8 for c in ("pair_fluent", "first", "second")},
    )

    def rehash(data: dict) -> dict:
        data["rule_set_id"] = rule_set_id(
            data["symbols"], data["literals"], data["rules"], data["event_types"]
        )
        return data

    loaded = runtime_definition(record, entities, places, pairs)
    assert loaded.links == no_attachment.definition.links
    assert loaded.record == record
    # a link symbol whose pair fluent is not of the world
    broken = json.loads(json.dumps(record))
    symbol = next(s for s in broken["symbols"] if s["kind"] == "link")
    symbol["first"] = "PAIRFL.9"
    with pytest.raises(DefinitionError, match="PAIRFL.9"):
        runtime_definition(rehash(broken), entities, places, pairs)
    # a link symbol with a signature that is not two entities
    broken = json.loads(json.dumps(record))
    next(s for s in broken["symbols"] if s["kind"] == "link")["signature"] = ["entity", "place"]
    with pytest.raises(DefinitionError, match="two entities"):
        runtime_definition(rehash(broken), entities, places, pairs)
    # an ending that keeps a link that is not a scope or an inclusion in a computed fact, and
    # one that names a missing link
    scope = next(s for s in record["symbols"] if s["kind"] == "link" and s["link"] == "scope")
    other = next(s for s in record["symbols"] if s["kind"] == "link" and s["link"] != "scope")
    for link_label, message in ((other["label"], "not a scope"), ("LINK.9", "not a link")):
        broken = json.loads(json.dumps(record))
        move = next(
            e for e in broken["event_types"] if any(x.get("kind") == "ending" for x in e["effects"])
        )
        ending = next(x for x in move["effects"] if x.get("kind") == "ending")
        ending["link"] = link_label
        with pytest.raises(DefinitionError, match=message):
            runtime_definition(rehash(broken), entities, places, pairs)
    # an ending of a location fluent
    broken = json.loads(json.dumps(record))
    move = next(
        e for e in broken["event_types"] if any(x.get("kind") == "ending" for x in e["effects"])
    )
    ending = next(x for x in move["effects"] if x.get("kind") == "ending")
    ending["pair_fluent"] = scope["second"].removeprefix("SAME.")
    with pytest.raises(DefinitionError, match="between entities"):
        runtime_definition(rehash(broken), entities, places, pairs)
    # the initial pairs must obey the links: an included pair without its including pair
    inclusion = next(
        link
        for link in no_attachment.definition.links
        if link.kind == INCLUSION and not link.computed
    )
    labels = no_attachment.definition.runtime().entity_labels
    including = {
        (row["first"], row["second"])
        for row in pairs.filter(pl.col("pair_fluent") == inclusion.second).to_dicts()
    }
    # two entities at one place, so that the planted pair breaks the inclusion alone and not
    # the scope of the included pair fluent
    location = next(f.label for f in no_attachment.definition.runtime().pair_fluents if f.location)
    place_of = dict(zip(entities["label"].to_list(), entities[location].to_list(), strict=True))
    x, y = next(
        (a, b)
        for a in labels
        for b in labels
        if a != b and (a, b) not in including and place_of[a] == place_of[b]
    )
    # both directions, so that a symmetric profile holds and the link alone is broken
    extra = pl.DataFrame({"pair_fluent": [inclusion.first] * 2, "first": [x, y], "second": [y, x]})
    with pytest.raises(DefinitionError, match=inclusion.label):
        initial_state(runtime_definition(record, entities, places, pl.concat([pairs, extra])))


# ---------------------------------------------------------------------------------------------
# Statistics, the analyses, and the hand fixtures
# ---------------------------------------------------------------------------------------------


def test_the_statistics_describe_the_links(no_attachment: WorldResult, heavy: WorldResult) -> None:
    for result in (no_attachment, heavy):
        block = result.stats["links"]
        links = result.definition.links
        assert block["count"] == len(links) == sum(block["by_kind"].values())
        assert block["by_kind"] == {
            kind: sum(1 for link in links if link.kind == kind)
            for kind in (INCLUSION, EXCLUSION, SCOPE)
        }
        assert block["links"] == links.record()
        assert set(block["draws"]) == {
            "scopes",
            "inclusions",
            "exclusions",
            "inclusions_redrawn",
            "exclusions_redrawn",
            "inclusions_failed",
            "exclusions_failed",
            "dead_excluded",
        }
        episodes = result.stats["episodes"]
        assert episodes["ending_changes_per_move"] >= 0.0
        # the carried cause is the attachment's (no_attachment carries since WM.144)
        assert set(episodes["caused_pair_changes"]) <= {SCOPE_ORIGIN, LINK_ORIGIN, CARRIED_CAUSE}
    # the tiny world without its links (the draws off and the attachment, whose scope is a
    # link, off) has none of it
    tiny = _world("tiny", LINKS_OFF, ATTACHMENT_OFF)
    assert "links" not in tiny.stats
    assert "ending_changes_per_move" not in tiny.stats["episodes"]


def test_the_analyses_read_the_endings(no_attachment: WorldResult) -> None:
    runtime = no_attachment.definition.runtime()
    reach = no_attachment.reachability
    assert reach is not None
    for link in runtime.links:
        if link.kind == SCOPE:
            # the ending can make every pair of the scoped pair fluent absent
            assert reach.can_false(link.first)
    rows = {(row["event_type"], row["role"]): row for row in no_attachment.roles}
    locations = {f.label for f in runtime.pair_fluents if f.location}

    def changes_state(effect, role: str) -> bool:
        if effect.pair:
            return effect.fluent not in locations and role in effect.roles
        return effect.role == role

    compiled_seen = 0
    for et in runtime.event_types:
        if not et.performable:
            continue
        for role in et.roles:
            row = rows[(et.label, role)]
            # a compiled effect of a link (an ending or the delete of an included pair) makes
            # no patient (Jon's ruling WM.119): the character follows the named effects alone
            named = [e for e in et.effects if not e.compiled and changes_state(e, role)]
            moved = [
                e
                for e in et.effects
                if e.pair and e.fluent in locations and e.role == role and not e.compiled
            ]
            expected = (
                "patient and theme"
                if named and moved
                else "patient"
                if named
                else "theme"
                if moved
                else "neither"
            )
            assert row["character"] == expected, (et.label, role, row)
            for effect in et.effects:
                if effect.compiled and role in effect.roles:
                    compiled_seen += 1
                    assert "END " not in row["patient_effects"]
                    if effect.pair:
                        assert effect.unconditional.assignment not in row["patient_effects"]
        if et.move:
            assert rows[(et.label, "agent")]["character"] in ("theme", "patient and theme")
    assert compiled_seen > 0


def test_the_hand_fixtures_cover_the_link_cases() -> None:
    names = {path.stem for path in FIXTURES_DIR.glob("hand_*.json")}
    cases = {
        "inclusion_blocks_add_without_including_pair": ("illegal", LINK_ORIGIN),
        "exclusion_blocks_add_when_excluded_pair_holds": ("illegal", LINK_ORIGIN),
        "move_ends_scoped_pairs_as_first_and_second_argument": (None, SCOPE_ORIGIN),
        "inclusions_ending": (None, LINK_ORIGIN),
    }
    for case, (error, origin) in cases.items():
        name = next(n for n in names if n.endswith(case))
        fixture = read_fixture(FIXTURES_DIR / f"{name}.json")
        assert check_fixture(fixture).error == error
        assert check_fixture_brute(fixture).error == error
        record = fixture["definition"]
        # since stage d3b the hand world's two carrying pair fluents add two scopes
        assert [s["label"] for s in record["symbols"] if s["kind"] == "link"] == [
            f"LINK.{i}" for i in range(1, 6)
        ]
        items = [
            item
            for et in record["event_types"]
            for item in (*et["precondition"]["literals"], *et["effects"])
            if item.get("origin") == origin
        ]
        assert items
        assert any(e.get("kind") == "ending" for et in record["event_types"] for e in et["effects"])


# ---------------------------------------------------------------------------------------------
# The default full world (slow)
# ---------------------------------------------------------------------------------------------


@SLOW
def test_default_full_keeps_every_link_in_1000_episodes() -> None:
    result = define(load_config(DATA / "default.yaml"))
    runtime = result.definition.runtime()
    assert runtime.links and _linked(runtime)
    check_links(
        runtime.links, {f.label: f for f in runtime.pair_fluents}, runtime.computed_by_label
    )
    assert link_violations_of(runtime, initial_state(runtime).pairs) == []
    generator = _generator(result, size=(2, 8), steps=(4, 10))
    endings = 0
    for history in generator.run(5, EPISODES, STATS_STREAM):
        for state in replay(runtime, history):
            assert link_violations_of(runtime, state.pairs) == []
        endings += sum(
            1
            for step in history.steps
            for event in step.events
            for change in event.changes
            if getattr(change, "cause", None) == SCOPE_ORIGIN
        )
    assert endings > 0
    stats = result.stats["links"]
    assert stats["count"] == len(runtime.links)
    assert stats["compiled_effects"]["by_origin"].get("ending_scope", 0) > 0


def test_a_redraw_of_preconditions_compiles_the_link_effects_it_uncovers(
    heavy: WorldResult,
) -> None:
    """``redraw_preconditions`` with the links (stage d3b, found by the default full world with
    every carry candidate conditional): an event type whose drawn ``NOT A(u, v)`` literal spared
    the inclusion's compiled delete of ``A(u, v)`` loses that literal in a redraw, so the delete
    is compiled then, with any endings it brings; without the links the redraw would leave the
    event type short of it, which the dynamics check refuses."""
    from semantic_world.world.computed_literals import computed_pool
    from semantic_world.world.event_types import check_dynamics, redraw_preconditions
    from semantic_world.world.fluents import derived_initial_values

    runtime = heavy.definition.runtime()
    links = runtime.links
    pair_fluents = heavy.pair_fluents
    inclusion = next(link for link in links if link.kind == INCLUSION and not link.computed)
    # the event type that deletes the including pair fluent, as the generator would have left
    # it had it drawn the sparing literal: the literal in, the compiled delete out
    et = next(
        et
        for et in heavy.event_types.event_types
        if any(e.pair and not e.value and e.fluent == inclusion.second for e in et.effects)
    )
    delete = next(e for e in et.effects if e.pair and not e.value and e.fluent == inclusion.second)
    sparing = PairLiteral("pair", inclusion.first, delete.role, delete.second, False)
    stripped = dataclasses.replace(
        et,
        precondition=tuple(et.precondition) + (sparing,),
        effects=tuple(e for e in et.effects if not (e.pair and e.fluent == inclusion.first)),
    )
    assert link_effects(stripped.effects, stripped.precondition, pair_fluents, links) == []
    event_types = dataclasses.replace(
        heavy.event_types,
        event_types=tuple(
            stripped if x.label == et.label else x for x in heavy.event_types.event_types
        ),
    )
    derived_initial = derived_initial_values(
        heavy.fluents, heavy.taxonomy, heavy.numeric, pair_fluents
    )
    pool = computed_pool(heavy.statics, heavy.places, pair_fluents)
    uncovered = 0

    def args(seed: int) -> tuple:
        # fresh generators for each redraw, so that the two redraws of a seed draw alike
        streams = WorldStreams(seed)
        return (
            event_types,
            [et.label],
            heavy.fluents,
            heavy.config,
            {et.label: streams.part("preconditions", et.label)},
            derived_initial,
            heavy.numeric,
            {et.label: streams.part("numeric_preconditions", et.label)},
            pair_fluents,
            {et.label: streams.part("pair_preconditions", et.label)},
            (),
            {et.label: streams.part("computed", et.label)},
            pool,
        )

    for seed in range(1, 6):
        with_links = redraw_preconditions(*args(seed), links).event_type(et.label)
        without = redraw_preconditions(*args(seed)).event_type(et.label)
        assert with_links.precondition == without.precondition
        # the redraw with the links leaves nothing for the links to compile, and the dynamics
        # check with the links accepts the event types
        assert link_effects(with_links.effects, with_links.precondition, pair_fluents, links) == []
        check_dynamics(
            dataclasses.replace(
                event_types,
                event_types=tuple(
                    with_links if x.label == et.label else x for x in event_types.event_types
                ),
            ),
            heavy.fluents,
            _initial_present(heavy.fluents, derived_initial),
            tuple(f.label for f in heavy.taxonomy.features.features),
            heavy.numeric,
            pair_fluents,
            (),
            pool,
            links,
        )
        missing = link_effects(without.effects, without.precondition, pair_fluents, links)
        if missing:
            # the sparing literal is gone: the redraw with the links compiled exactly what the
            # redraw without them lacks, and the delete is marked as the link's
            uncovered += 1
            assert [e.text for e in with_links.effects[len(without.effects) :]][: len(missing)] == [
                e.text for e in missing
            ]
            assert all(e.origin == LINK_ORIGIN for e in missing)
        else:
            assert with_links.effects == without.effects
    assert uncovered > 0, "no redraw dropped the sparing literal"
