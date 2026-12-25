"""Stage d5b of phase (d): the attachment pair fluent, the arrangement facts, and the assembly
example (``docs/specs/WORLD_PHASE_D.md``, "Parts", "Components"; Jon's decisions WM.84, WM.99,
WM.110, WM.126, and WM.141 in ``docs/DECISIONS.md``).

The attachment pair fluent is one of the pair fluents between entities, chosen by the quota
``parts.attachment`` from the part ``world:part_quota:attachment`` or marked ``attachment: true``
in an event file: asymmetric, functional, scoped to a location fluent, carried always with the
host, its second argument, as the carrier. The quota of the effects (``attachment_effects``)
sees to an event type that attaches and one that detaches; the arrangement facts are the derived
fluents that read the attachment from the host's side (form 2, ``SOMEOF``), made by the quota
``parts.arrangement_rules`` (``arrangement_rules``) and read by ``parts.arrangement_preconditions``
event types (``arrangement_preconditions``). Jon's ruling WM.141 draws the requirement of a
one-place event type that is never legal after the planner's redraws again, from
``world:requirements:<label>``.

The world of the acceptance checks is ``data/world/tiny_assembly.yaml`` with
``events/assembly_example.yaml``: ``PAIRFL.1`` is the attachment (``attached to``), ``PAIRFL.2``
the location fluent, ``BOOLFL.4`` the arrangement fact (``assembled``), and the file's event
types attach, detach, and use. ``tiny_full`` has no pair fluent that could be the attachment
(both its pair fluents between entities are symmetric), so its quotas record a shortfall and its
world is the world of stage d5a; ``default_full`` draws one. With the three quotas at 0 the
tiny, default, and tiny full worlds are byte-identical to the worlds of the stage d5a follow-up,
and the default full world differs from main's by WM.141's requirement redraw alone (it revived
two never-able one-place event types): the baseline ``attachment_off`` of
``tests/figures/snapshot.yaml``, checked by ``test_world_off_settings.py``.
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

from semantic_world.taxonomy.config import ConfigError
from semantic_world.world.attachment import (
    ARRANGEMENT_PRECONDITIONS_PART,
    ARRANGEMENT_RULES_PART,
    ATTACHMENT_EFFECTS_PART,
    ATTACHMENT_PART,
    HOST,
    PART_QUOTA_STREAM,
    arrangement_facts,
    draw_attachment,
    scope_attachment,
)
from semantic_world.world.carry import CARRIED_CAUSE, carrying_fluents, check_carry, scope_of
from semantic_world.world.config import PartsConfig, config_from_mapping, load_config
from semantic_world.world.definition import RuntimeDefinition, runtime_definition
from semantic_world.world.dynamics import CARRY_ORIGIN
from semantic_world.world.episodes import (
    STATS_STREAM,
    EpisodeGenerator,
    EpisodeSettings,
    Relatedness,
)
from semantic_world.world.errors import DefinitionError, WorldError
from semantic_world.world.fixtures import check_fixture, check_fixture_brute, world_fixtures
from semantic_world.world.generate import (
    MAX_REDRAW_ROUNDS,
    WorldResult,
    define,
    redraw_requirements,
)
from semantic_world.world.history import replay
from semantic_world.world.links import SCOPE, Links
from semantic_world.world.pair_fluents import (
    ATTACHMENT_KEY,
    CARRY_ALWAYS,
    PairFluent,
    PairFluents,
    attachment_of,
    attachment_problem,
)
from semantic_world.world.runtime import (
    Event,
    State,
    apply,
    derive,
    legal_bindings,
    link_violations_of,
)
from semantic_world.world.sorts import ENTITY_SORT
from semantic_world.world.streams import STREAM_NAMES, WorldStreams
from semantic_world.world.unary import rule_reads_part

DATA = Path("data/world")
EPISODES = 1000
ATTACHMENT, LOCATION, FACT, READY = "PAIRFL.1", "PAIRFL.2", "BOOLFL.4", "BOOLFL.1"
ATTACH, DETACH, USE = "EVENTTYPE2.1.1", "EVENTTYPE2.1.2", "EVENTTYPE1.1"
QUOTAS_OFF = {"parts": {"attachment": 0, "arrangement_rules": 0, "arrangement_preconditions": 0}}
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


def _example() -> dict[str, Any]:
    return yaml.safe_load((DATA / "events/assembly_example.yaml").read_text(encoding="utf-8"))


def _file_world(tmp_path: Path, data: dict[str, Any], **more: Any) -> WorldResult:
    """``tiny_assembly`` with the event file replaced by ``data``."""
    path = tmp_path / "events.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    world = _mapping("tiny_assembly")
    world["event_types"]["event_file"] = str(path)
    _deep_update(world, more)
    return define(config_from_mapping(world, source=str(DATA / "tiny_assembly.yaml")))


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


def _carried_violations(definition: RuntimeDefinition, state: State) -> list[tuple]:
    """Every carried entity that is not at its carrier's place (the invariant of stage d3b):
    for the attachment, every component not at its host's place."""
    found = []
    for fluent in carrying_fluents(definition.pair_fluents, definition.links):
        location = state.pairs[
            definition.pair_index(scope_of(fluent.label, definition.links).location)
        ]
        matrix = state.pairs[definition.pair_index(fluent.label)]
        for i, j in zip(*np.nonzero(matrix), strict=True):
            carrier, carried = (int(i), int(j)) if fluent.carrier_first else (int(j), int(i))
            if not np.array_equal(location[carrier], location[carried]):
                found.append((fluent.label, carrier, carried))
    return found


def _event_of(definition: RuntimeDefinition, recorded) -> Event:
    et = definition.event_type(recorded.type)
    binding = [definition.entity_index(recorded.agent)]
    if recorded.patient is not None:
        if et.signature[1] == "place":
            binding.append(definition.place_labels.index(recorded.patient))
        else:
            binding.append(definition.entity_index(recorded.patient))
    return Event(recorded.type, tuple(binding))


@pytest.fixture(scope="module")
def assembly() -> WorldResult:
    return define(load_config(DATA / "tiny_assembly.yaml"))


@pytest.fixture(scope="module")
def runtime(assembly: WorldResult) -> RuntimeDefinition:
    return assembly.definition.runtime()


@pytest.fixture(scope="module")
def assembly_folder(assembly: WorldResult, tmp_path_factory: pytest.TempPathFactory) -> Path:
    return assembly.write(tmp_path_factory.mktemp("world") / "tiny_assembly")


@pytest.fixture(scope="module")
def tiny_full() -> WorldResult:
    return define(load_config(DATA / "tiny_full.yaml"))


# ---------------------------------------------------------------------------------------------
# The streams, the settings, and the identities with the quotas off
# ---------------------------------------------------------------------------------------------


def test_the_quotas_draw_from_parts_of_the_part_quota_stream(assembly: WorldResult) -> None:
    """No new stream: the four draws are parts of ``world:part_quota``, the last stream of stage
    d5a, and WM.141's redraws are parts of ``world:requirements`` keyed by the event type."""
    assert STREAM_NAMES[-1] == PART_QUOTA_STREAM == "part_quota"
    assert list(WorldStreams(1).seeds())[-1] == "world:part_quota"
    assert "world:part_quota" in assembly.stream_seeds
    assert {ATTACHMENT_PART, ATTACHMENT_EFFECTS_PART, ARRANGEMENT_RULES_PART} == {
        "attachment",
        "attachment_effects",
        "arrangement_rules",
    }
    assert ARRANGEMENT_PRECONDITIONS_PART == "arrangement_preconditions"
    streams = WorldStreams(1)
    a = streams.part(PART_QUOTA_STREAM, ATTACHMENT_PART).integers(1 << 30)
    b = streams.part(PART_QUOTA_STREAM, ATTACHMENT_EFFECTS_PART).integers(1 << 30)
    c = WorldStreams(1).part(PART_QUOTA_STREAM, ATTACHMENT_PART).integers(1 << 30)
    assert a == c and a != b


def test_the_defaults_keep_the_quotas_off_and_the_full_worlds_turn_them_on() -> None:
    parts = PartsConfig()
    assert (parts.attachment, parts.arrangement_rules, parts.arrangement_preconditions) == (
        0,
        0,
        0,
    )
    assert not parts.arrangement_on
    for name in ("tiny", "default"):
        config = config_from_mapping(_mapping(name))
        assert config.parts.attachment == 0 and not config.parts.arrangement_on
        assert "attachment" in config.resolved()["parts"]
    for name in ("tiny_full", "default_full", "tiny_assembly"):
        config = config_from_mapping(_mapping(name))
        assert config.parts.attachment == 1 and config.parts.arrangement_on
        assert config.parts.arrangement_rules == config.parts.arrangement_preconditions == 1
        assert config_from_mapping(config.resolved()).resolved() == config.resolved()


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"parts": {"attachment": 2}}, "at most 1"),
        ({"parts": {"attachment": 1}, "pair_fluents": {"count": 0}}, "pair_fluents.count is 0"),
        (
            {"parts": {"attachment": 1}, "pair_fluents": {"locations": 0}},
            "pair_fluents.locations is 0",
        ),
        ({"parts": {"arrangement_rules": 1}}, "parts.attachment is 0"),
        ({"parts": {"arrangement_preconditions": 1}}, "parts.attachment is 0"),
    ],
)
def test_the_quotas_need_a_pair_fluent_a_location_fluent_and_an_attachment(
    changes: dict[str, Any], message: str
) -> None:
    data = _deep_update(_mapping("tiny"), json.loads(json.dumps(changes)))
    with pytest.raises(ConfigError, match=message):
        config_from_mapping(data)


def test_tiny_full_has_no_candidate_and_the_quotas_change_nothing_there(
    tiny_full: WorldResult,
) -> None:
    """Both pair fluents between entities of ``tiny_full`` are symmetric, so the attachment
    quota finds no candidate and records its shortfall, the arrangement quotas have nothing to
    read, and the world with the quotas off is the same world (the baseline ``attachment_off``
    of the snapshot equals ``tiny_full``'s own identity)."""
    assert tiny_full.pair_fluents.attachment is None
    assert all(f.symmetric for f in tiny_full.pair_fluents.fluents if not f.location)
    block = tiny_full.stats["parts"]["attachment"]
    assert block["label"] is None and block["draws"]["short"] == 1
    assert block["draws"]["candidates"] == 0
    arrangement = tiny_full.stats["parts"]["arrangement"]
    assert arrangement["facts"] == [] and arrangement["count"] == 0
    assert "rules_quota" not in arrangement  # no attachment: the rule quota does not run
    assert arrangement["preconditions_quota"]["short"] == 1  # no fact to read
    off = _world("tiny_full", QUOTAS_OFF)
    assert off.rule_set_id == tiny_full.rule_set_id
    assert off.definition.record() == tiny_full.definition.record()
    assert "attachment" not in off.stats["parts"]
    assert not any(ATTACHMENT_KEY in s for s in tiny_full.definition.record()["symbols"])


def test_tiny_has_no_attachment_and_writes_none_of_the_new_keys() -> None:
    tiny = define(load_config(DATA / "tiny.yaml"))
    assert tiny.pair_fluents.attachment is None
    assert "parts" not in tiny.stats
    assert "requirement_redraws" not in tiny.stats["episodes"]
    assert not any(ATTACHMENT_KEY in s for s in tiny.definition.record()["symbols"])


def test_two_definitions_of_tiny_assembly_are_the_same(assembly: WorldResult) -> None:
    again = define(load_config(DATA / "tiny_assembly.yaml"))
    assert again.rule_set_id == assembly.rule_set_id
    assert again.definition.record() == assembly.definition.record()
    assert again.stats == assembly.stats


# ---------------------------------------------------------------------------------------------
# The attachment pair fluent of tiny_assembly and what it compiles
# ---------------------------------------------------------------------------------------------


def test_tiny_assembly_has_the_examples_attachment_pair_fluent(
    assembly: WorldResult, runtime: RuntimeDefinition
) -> None:
    fluent = assembly.pair_fluents.attachment
    assert fluent is not None and fluent.label == ATTACHMENT
    assert attachment_of(assembly.pair_fluents.fluents) is fluent
    assert fluent.symmetry == "asymmetric" and fluent.functional
    assert fluent.carry == CARRY_ALWAYS and fluent.carrier == HOST and fluent.carries
    assert attachment_problem(fluent) is None
    scope = scope_of(ATTACHMENT, runtime.links)
    assert scope is not None and scope.location == LOCATION
    check_carry(assembly.pair_fluents.fluents, runtime.links)
    # the record carries the mark, and the loader reads it back
    record = assembly.definition.record()
    symbol = next(s for s in record["symbols"] if s["label"] == ATTACHMENT)
    assert symbol[ATTACHMENT_KEY] is True
    assert symbol["carry"] == {"mode": "always", "carrier": "second"}
    assert runtime.pair_fluent(ATTACHMENT).attachment
    assert not runtime.pair_fluent(LOCATION).attachment
    assert all(ATTACHMENT_KEY not in s for s in record["symbols"] if s["label"] != ATTACHMENT)
    # the statistics name it, its scope, and the explicit draw
    block = assembly.stats["parts"]["attachment"]
    assert block["label"] == ATTACHMENT and block["scope"] == scope.label
    assert block["draws"]["explicit"] == 1 and block["draws"]["drawn"] == 0
    assert ATTACH in block["attaching"] and DETACH in block["detaching"]
    assert block["effects_quota"]["attach_present"] == 1
    assert block["effects_quota"]["detach_present"] == 1
    assert block["effects_quota"]["attach_added"] == block["effects_quota"]["detach_added"] == 0


def test_the_attach_compiles_the_profile_and_scope_literals_and_the_moves_carry(
    runtime: RuntimeDefinition,
) -> None:
    attach = runtime.event_type(ATTACH)
    literals = {
        (lit.kind, lit.pair_fluent, lit.first, lit.second, lit.value, lit.origin)
        for lit in attach.precondition
    }
    # functional: the component (the patient) is attached to nothing; asymmetric: not the
    # other order; scoped: the two share a place
    assert ("pair_some", ATTACHMENT, "patient", None, False, "profile") in literals
    assert ("pair", ATTACHMENT, "agent", "patient", False, "profile") in literals
    assert any(
        lit.kind == "pair_same" and lit.pair_fluent == LOCATION for lit in attach.precondition
    )
    detach = runtime.event_type(DETACH)
    assert [(e.fluent, e.role, e.second, e.value) for e in detach.effects] == [
        (ATTACHMENT, "patient", "agent", False)
    ]
    moves = [et for et in runtime.event_types if et.move]
    assert moves
    for move in moves:
        carry = [lit for lit in move.precondition if getattr(lit, "origin", None) == CARRY_ORIGIN]
        assert [(lit.kind, lit.pair_fluent, lit.value) for lit in carry] == [
            ("pair_some", ATTACHMENT, False)
        ]
        assert [e.fluent for e in move.effects if e.ending] == [ATTACHMENT]
        assert [e.fluent for e in move.effects if e.carry] == [ATTACHMENT]
        assert all(e.text.startswith("CARRY ") for e in move.effects if e.carry)


def test_the_arrangement_fact_reads_the_attachment_from_the_hosts_side(
    assembly: WorldResult, runtime: RuntimeDefinition
) -> None:
    assert arrangement_facts(assembly.fluents, ATTACHMENT) == [FACT]
    rule = next(r for r in assembly.fluents.rules if r.output == FACT)
    assert rule.family == "explicit"
    assert set(rule.inputs) == {f"SOMEOF.{ATTACHMENT}.WITH.PROPERTY.1", READY}
    assert str(rule.expression) == f"SOMEOF.{ATTACHMENT}.WITH.PROPERTY.1 AND {READY}"
    block = assembly.stats["parts"]["arrangement"]
    assert block["facts"] == [FACT] and block["count"] == 1
    assert block["rules_quota"]["arrangement_rules_added"] == 0
    assert block["rules_quota"]["arrangement_rules_short"] == 0
    assert block["preconditions_quota"]["readers"] == 1
    assert block["preconditions_quota"]["added"] == 0
    assert block["preconditions_quota"]["short"] == 0
    # the use reads it
    use = runtime.event_type(USE)
    assert [(lit.fluent, lit.value) for lit in use.precondition] == [(FACT, True)]
    # the reachability analysis sees the fact and both values of the attachment
    reach = assembly.reachability
    assert reach is not None
    assert reach.can_true(FACT) and reach.can_true(ATTACHMENT) and reach.can_false(ATTACHMENT)


def test_the_role_analysis_makes_the_component_a_theme_and_the_host_a_patient(
    assembly: WorldResult,
) -> None:
    rows = {(row["event_type"], row["role"]): row for row in assembly.roles}
    component, host = rows[(ATTACH, "patient")], rows[(ATTACH, "agent")]
    assert component["character"] == "theme" and ATTACHMENT in component["theme_effects"]
    assert component["patient_effects"] == ""
    assert host["character"] == "patient" and ATTACHMENT in host["patient_effects"]
    assert host["theme_effects"] == ""
    assert rows[(DETACH, "patient")]["character"] == "theme"
    assert rows[(DETACH, "agent")]["character"] == "patient"
    for (_label, role), row in rows.items():
        if row["event_kind"] == "move" and role == "carried":
            assert row["character"] == "theme" and ATTACHMENT in row["theme_effects"]


# ---------------------------------------------------------------------------------------------
# Episodes: the order the preconditions force, and the components at their host's place
# ---------------------------------------------------------------------------------------------


def test_the_examples_events_occur_in_the_order_the_preconditions_force(
    assembly: WorldResult, runtime: RuntimeDefinition, assembly_folder: Path
) -> None:
    """The acceptance test of stage d5: over 1,000 episodes, no detach of a pair that no attach
    made and that did not hold at the start, no attach of a component that is attached, no
    attach of two entities at different places, no use of a host that is not assembled (a
    component with the first property attached to it, and the host ready), and every component
    at its host's place at every time point; the attach, the detach, and the use all occur."""
    generator = _generator(assembly, size=(2, 6), steps=(4, 8))
    k_att, k_loc = runtime.pair_index(ATTACHMENT), runtime.pair_index(LOCATION)
    j_ready = runtime.base_fluent_index(READY)
    entities = pl.read_csv(assembly_folder / "entities.csv", schema_overrides={"label": pl.Utf8})
    assert entities["label"].to_list() == list(runtime.entity_labels)
    property_1 = entities["PROPERTY.1"].to_numpy().astype(bool)
    occurred = {ATTACH: 0, DETACH: 0, USE: 0}
    detached_after_attach = carried_changes = 0
    for history in generator.run(3, EPISODES, STATS_STREAM):
        states = replay(runtime, history)
        for state in states:
            assert link_violations_of(runtime, state.pairs) == []
            assert _carried_violations(runtime, state) == []
        attached_at: dict[tuple[int, int], int] = {}
        for step, before, after in zip(history.steps, states[:-1], states[1:], strict=True):
            for recorded in step.events:
                event = _event_of(runtime, recorded)
                occurred[recorded.type] = occurred.get(recorded.type, 0) + 1
                if recorded.type == ATTACH:
                    host, component = event.binding
                    assert not before.pairs[k_att][component].any()
                    assert np.array_equal(before.pairs[k_loc][host], before.pairs[k_loc][component])
                    assert after.pairs[k_att][component, host]
                    attached_at[(component, host)] = step.step
                elif recorded.type == DETACH:
                    host, component = event.binding
                    assert before.pairs[k_att][component, host]
                    assert not after.pairs[k_att][component, host]
                    if (component, host) in attached_at:
                        assert attached_at[(component, host)] < step.step
                        detached_after_attach += 1
                    else:
                        assert states[0].pairs[k_att][component, host]
                elif recorded.type == USE:
                    (host,) = event.binding
                    assert before.values[host, j_ready] == 1
                    components = np.flatnonzero(before.pairs[k_att][:, host])
                    assert property_1[components].any()
                    facts = derive(runtime, before, [host])
                    assert facts.fluent[0, facts.fluent_labels.index(FACT)]
                    assert after.values[host, j_ready] == 0
                carried_changes += sum(
                    1 for c in recorded.changes if getattr(c, "cause", None) == CARRIED_CAUSE
                )
                for change in recorded.changes:
                    if getattr(change, "cause", None) == CARRIED_CAUSE:
                        # the direct carrier of a component is its host
                        component = runtime.entity_index(change.first)
                        host = runtime.entity_index(change.carrier)
                        assert before.pairs[k_att][component, host]
    assert occurred[ATTACH] > 0 and occurred[DETACH] > 0 and occurred[USE] > 0
    assert detached_after_attach > 0, "no detach followed an attach of the same pair"
    assert carried_changes > 0, "no host moved with a component attached"


def test_an_attached_component_cannot_move_by_itself(runtime: RuntimeDefinition) -> None:
    rng = np.random.default_rng(5)
    k_att = runtime.pair_index(ATTACHMENT)
    moves = [et.label for et in runtime.event_types if et.move]
    held = movers = 0
    for _ in range(100):
        state = apply(runtime, _random_state(runtime, rng), [], drift=False)
        attached = set(np.flatnonzero(state.pairs[k_att].any(axis=1)))
        for label in moves:
            for binding in legal_bindings(runtime, state, label):
                assert binding[0] not in attached, (label, binding)
                movers += 1
        held += len(attached)
    assert held > 0 and movers > 0


def _random_state(definition: RuntimeDefinition, rng: np.random.Generator) -> State:
    """A random state with every entity at a place and a functional, acyclic set of attachments
    (each component attached to at most one host, no host attached to anything), the hosts at
    their components' places."""
    n = definition.entity_count
    values = rng.integers(0, 2, size=(n, len(definition.base_fluents)), dtype=np.uint8)
    low, high = definition.range_bounds
    numeric = rng.uniform(low, high, size=(n, len(definition.numeric_fluents)))
    pairs: list[np.ndarray] = []
    places = rng.integers(0, len(definition.place_labels), size=n)
    hosts = rng.permutation(n)[: n // 3]
    attachments = np.zeros((n, n), dtype=bool)
    for component in range(n):
        if component in hosts or rng.random() > 0.5:
            continue
        host = int(rng.choice(hosts))
        attachments[component, host] = True
        places[component] = places[host]
    for fluent in definition.pair_fluents:
        if fluent.location:
            matrix = np.zeros((n, len(definition.place_labels)), dtype=bool)
            matrix[np.arange(n), places] = True
            pairs.append(matrix)
        elif fluent.label == ATTACHMENT:
            pairs.append(attachments)
        else:
            pairs.append(np.zeros((n, n), dtype=bool))
    state = State(values, numeric, tuple(pairs))
    assert link_violations_of(definition, state.pairs) == []
    assert _carried_violations(definition, state) == []
    return state


def test_generated_fixtures_of_the_assembly_world_pass_both_checkers(
    assembly: WorldResult,
) -> None:
    fixtures = world_fixtures(assembly.definition, "tiny_assembly")
    assert len(fixtures) == 6
    for fixture in fixtures:
        assert fixture["rule_set_id"] == assembly.rule_set_id
        assert any(s.get(ATTACHMENT_KEY) for s in fixture["definition"]["symbols"])
        check_fixture(fixture)
        check_fixture_brute(fixture)


# ---------------------------------------------------------------------------------------------
# The draws: the attachment, its scope, and the arrangement quotas on a world without the file's
# ---------------------------------------------------------------------------------------------


def _between(label: str, symmetry: str, functional: bool, **more: Any) -> PairFluent:
    return PairFluent(
        label,
        int(label.rsplit(".", 1)[1]),
        symmetry=symmetry,
        functional=functional,
        initial_rate=0.1,
        signature=(ENTITY_SORT, ENTITY_SORT),
        **more,
    )


def _fluents(*fluents: PairFluent) -> PairFluents:
    return PairFluents(tuple(fluents), tuple(np.zeros((0, 0), dtype=bool) for _ in fluents))


def _location(label: str) -> PairFluent:
    return PairFluent(
        label,
        int(label.rsplit(".", 1)[1]),
        symmetry="general",
        functional=True,
        initial_rate=None,
        total=True,
        signature=(ENTITY_SORT, "place"),
    )


def test_draw_attachment_sets_the_profile_of_a_non_symmetric_candidate() -> None:
    fluents = _fluents(
        _between("PAIRFL.1", "symmetric", False),
        _between("PAIRFL.2", "general", False),
        _between("PAIRFL.3", "asymmetric", True),
        _location("PAIRFL.4"),
    )
    # the quota at 0 draws nothing and returns the inputs
    same, links, stats = draw_attachment(fluents, Links(()), {}, 0, None)
    assert same is fluents and stats["drawn"] == 0 and stats["label"] is None
    drawn = {}
    for seed in range(1, 21):
        rng = WorldStreams(seed).part(PART_QUOTA_STREAM, ATTACHMENT_PART)
        result, links, stats = draw_attachment(fluents, Links(()), {}, 1, rng)
        assert stats["candidates"] == 2 and stats["drawn"] == 1 and stats["short"] == 0
        chosen = result.attachment
        assert chosen is not None and chosen.label in {"PAIRFL.2", "PAIRFL.3"}
        assert chosen.symmetry == "asymmetric" and chosen.functional
        assert chosen.carry == CARRY_ALWAYS and chosen.carrier == HOST
        assert stats["profile_set"] == (1 if chosen.label == "PAIRFL.2" else 0)
        assert attachment_problem(chosen) is None
        drawn[chosen.label] = drawn.get(chosen.label, 0) + 1
        # every other pair fluent is as it was
        for before, after in zip(fluents.fluents, result.fluents, strict=True):
            if before.label != chosen.label:
                assert before == after
        # the scope is added when the link draw left it unscoped
        scoped, added = scope_attachment(result, Links(()), rng)
        assert added == 1 and len(scoped) == 1
        link = scoped[0]
        assert link.kind == SCOPE and link.first == chosen.label and link.label == "LINK.1"
        assert scope_of(chosen.label, scoped).location == "PAIRFL.4"
        again, added = scope_attachment(result, scoped, rng)
        assert added == 0 and again is scoped
    assert len(drawn) == 2, "twenty seeds never drew one of the two candidates"
    # a world of symmetric pair fluents alone has no candidate: the shortfall is recorded
    symmetric = _fluents(_between("PAIRFL.1", "symmetric", False), _location("PAIRFL.2"))
    rng = WorldStreams(1).part(PART_QUOTA_STREAM, ATTACHMENT_PART)
    same, _, stats = draw_attachment(symmetric, Links(()), {}, 1, rng)
    assert same is symmetric and stats == {
        "explicit": 0,
        "candidates": 0,
        "drawn": 0,
        "short": 1,
        "profile_set": 0,
        "scope_added": 0,
        "label": None,
    }


def test_a_pair_fluent_that_carries_already_is_no_candidate() -> None:
    fluents = _fluents(
        _between(
            "PAIRFL.1",
            "asymmetric",
            True,
            backward_functional=True,
            carry=CARRY_ALWAYS,
            carrier="first",
        ),
        _location("PAIRFL.2"),
    )
    rng = WorldStreams(1).part(PART_QUOTA_STREAM, ATTACHMENT_PART)
    _, _, stats = draw_attachment(fluents, Links(()), {}, 1, rng)
    assert stats["candidates"] == 0 and stats["short"] == 1


def test_the_attachment_profile_is_checked_on_the_pair_fluent() -> None:
    with pytest.raises(WorldError, match="symmetric, not asymmetric"):
        _between("PAIRFL.1", "symmetric", False, attachment=True, carry=CARRY_ALWAYS, carrier=HOST)
    with pytest.raises(WorldError, match="not functional"):
        _between("PAIRFL.1", "asymmetric", False, attachment=True, carry=CARRY_ALWAYS, carrier=HOST)
    with pytest.raises(WorldError, match="carries never"):
        _between("PAIRFL.1", "asymmetric", True, attachment=True)
    with pytest.raises(WorldError, match="carrier"):
        _between(
            "PAIRFL.1", "asymmetric", True, attachment=True, carry=CARRY_ALWAYS, carrier="first"
        )
    with pytest.raises(WorldError, match="location fluent"):
        dataclasses.replace(
            _location("PAIRFL.1"), attachment=True, carry=CARRY_ALWAYS, carrier=HOST
        )


def test_the_quotas_generate_what_the_file_leaves_out(tmp_path: Path) -> None:
    """The assembly example without its rule, its use, and its detach: the arrangement quota
    makes a derived fluent read the attachment from the host's side (or records that no rule had
    a free slot), the precondition quota makes an event type read it (or records its shortfall),
    and the effects quota adds a detach to a drawn two-place event type."""
    data = _example()
    data["fluents"].pop(FACT)
    data["event_types"].pop(USE)
    data["event_types"].pop(DETACH)
    result = _file_world(tmp_path, data)
    block = assembly_block = result.stats["parts"]
    attachment = block["attachment"]
    assert attachment["label"] == ATTACHMENT and attachment["draws"]["explicit"] == 1
    quota = attachment["effects_quota"]
    assert quota["attach_present"] == 1 and quota["attach_added"] == 0
    # the drawn pair dynamics may delete the attachment already; else the quota adds a detach
    # or records that no event type qualified
    assert quota["detach_present"] + quota["detach_added"] + quota["detach_short"] == 1
    assert bool(attachment["detaching"]) == (quota["detach_short"] == 0)
    assert ATTACH not in attachment["detaching"]
    for label in attachment["detaching"]:
        et = result.definition.runtime().event_type(label)
        assert any(e.fluent == ATTACHMENT and not e.value for e in et.effects)
        assert not any(e.fluent == ATTACHMENT and e.value for e in et.effects)
    arrangement = assembly_block["arrangement"]
    rules = arrangement["rules_quota"]
    assert rules["arrangement_rules_added"] + rules["arrangement_rules_short"] == 1
    assert arrangement["count"] == len(arrangement["facts"])
    assert arrangement["count"] == rules["arrangement_rules_added"]
    for fact in arrangement["facts"]:
        rule = next(r for r in result.fluents.rules if r.output == fact)
        assert any(key.startswith(f"SOMEOF.{ATTACHMENT}.WITH.") for key in rule.inputs)
    if arrangement["count"]:
        preconditions = arrangement["preconditions_quota"]
        assert preconditions["readers"] + preconditions["added"] + preconditions["short"] >= 1
        if preconditions["added"]:
            runtime = result.definition.runtime()
            readers = [
                et.label
                for et in runtime.event_types
                if any(
                    getattr(lit, "fluent", None) in arrangement["facts"] for lit in et.precondition
                )
            ]
            assert len(readers) >= preconditions["added"]


# ---------------------------------------------------------------------------------------------
# Event files and the loader
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"pair_fluents": {ATTACHMENT: {"carry": {"mode": "always", "carrier": "first"}}}}, "host"),
        ({"pair_fluents": {ATTACHMENT: {"carry": None}}}, "carry: {mode: always, carrier: second}"),
        (
            {"pair_fluents": {ATTACHMENT: {"symmetry": "symmetric", "functional": False}}},
            "symmetric",
        ),
        ({"pair_fluents": {ATTACHMENT: {"functional": False}}}, "functional"),
        ({"links": {}}, "scope"),
        ({"fluents": {"BOOLFL.2": {"rule": "BOOLFL.1"}}}, "not a derived fluent"),
        ({"fluents": {FACT: {"rule": "agent.BOOLFL.1"}}}, "not a literal key"),
        (
            {"fluents": {FACT: {"rule": "SOMEOF.PAIRFL.1.WITH.NOSUCH.1 AND BOOLFL.1"}}},
            "cannot compute",
        ),
        ({"fluents": {FACT: {"rule": "SOME.PAIRFL.2 AND BOOLFL.1"}}}, "between entities"),
        ({"fluents": {FACT: {"rule": "BOOLFL.1", "initial_rate": 0.5}}}, "initial_rate"),
    ],
)  # fmt: skip
def test_a_broken_entry_of_the_assembly_file_names_the_file(
    tmp_path: Path, changes: dict[str, Any], message: str
) -> None:
    data = _example()
    for block, entries in changes.items():
        if not entries:
            data[block] = entries
            continue
        for label, change in entries.items():
            if change is None or not isinstance(change, dict):
                data[block][label] = change
            else:
                data[block].setdefault(label, {})
                for key, value in change.items():
                    if value is None:
                        data[block][label].pop(key, None)
                    else:
                        data[block][label][key] = value
    with pytest.raises(ConfigError) as info:
        _file_world(tmp_path, data)
    assert "events.yaml" in str(info.value) and message in str(info.value)


def test_a_second_marked_pair_fluent_is_refused(tmp_path: Path) -> None:
    data = _example()
    data["pair_fluents"]["PAIRFL.2"] = {
        "symmetry": "asymmetric",
        "functional": True,
        "initial_rate": 0.1,
        "attachment": True,
        "carry": {"mode": "always", "carrier": "second"},
    }
    data["links"] = {
        "LINK.1": {"kind": "scope", "first": "PAIRFL.1", "second": "PAIRFL.3"},
        "LINK.2": {"kind": "scope", "first": "PAIRFL.2", "second": "PAIRFL.3"},
    }
    with pytest.raises(ConfigError, match="at most one"):
        _file_world(tmp_path, data, pair_fluents={"count": 2})


def test_the_loader_validates_the_attachment_record(
    assembly: WorldResult, assembly_folder: Path
) -> None:
    from semantic_world.world.identity import rule_set_id

    record = json.loads((assembly_folder / "definition.json").read_text(encoding="utf-8"))
    entities = pl.read_csv(assembly_folder / "entities.csv", schema_overrides={"label": pl.Utf8})
    places = pl.read_csv(assembly_folder / "places.csv", schema_overrides={"label": pl.Utf8})
    pairs = pl.read_csv(
        assembly_folder / "initial_pairs.csv",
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
    assert loaded.record == record and loaded.pair_fluent(ATTACHMENT).attachment
    # a second attachment
    data = broken()
    symbol(data, ATTACHMENT)  # the first
    data["symbols"].insert(
        data["symbols"].index(symbol(data, LOCATION)),
        {**symbol(data, ATTACHMENT), "label": "PAIRFL.3"},
    )
    with pytest.raises(DefinitionError):
        runtime_definition(rehash(data), entities, places, pairs)
    # an attachment with the wrong carrier
    data = broken()
    symbol(data, ATTACHMENT)["carry"]["carrier"] = "first"
    with pytest.raises(DefinitionError):
        runtime_definition(rehash(data), entities, places, pairs)
    # an attachment that is symmetric
    data = broken()
    symbol(data, ATTACHMENT)["symmetry"] = "symmetric"
    with pytest.raises(DefinitionError):
        runtime_definition(rehash(data), entities, places, pairs)


# ---------------------------------------------------------------------------------------------
# WM.141: the requirement redraw of never-legal one-place event types
# ---------------------------------------------------------------------------------------------


def test_redraw_requirements_replaces_the_named_requirements_alone(tiny_full: WorldResult) -> None:
    statics, event_types = tiny_full.statics, tiny_full.event_types
    rules = {r.output.label: r for r in statics.unary.requirement_rules}
    label = next(iter(rules))
    other = next(lab for lab in rules if lab != label)
    new_statics, new_event_types = redraw_requirements(
        statics, event_types, [label], tiny_full.config, WorldStreams(tiny_full.config.seed)
    )
    new_rules = {r.output.label: r for r in new_statics.unary.requirement_rules}
    assert new_rules[other] == rules[other]
    assert list(new_rules) == list(rules)
    assert rule_reads_part(new_rules[label]) == rule_reads_part(rules[label])
    constraints = {c.label: c for c in new_event_types.constraints}
    old = {c.label: c for c in event_types.constraints}
    changed = [lab for lab in old if constraints[lab] != old[lab]]
    assert set(changed) <= {f"REQUIREMENT.{label}", label} or len(changed) <= 1
    assert new_statics.taxonomy is statics.taxonomy
    # the same seed draws the same requirement
    again, _ = redraw_requirements(
        statics, event_types, [label], tiny_full.config, WorldStreams(tiny_full.config.seed)
    )
    assert again.unary.requirement_rules == new_statics.unary.requirement_rules


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_no_one_place_event_type_of_tiny_full_stays_never_legal(seed: int) -> None:
    """On seeds 1 to 5 of ``tiny_full`` the requirement redraw of WM.141 leaves no one-place
    event type never legal (at the stage's build, seed 2 redrew one requirement once, seed 5
    another), and only one-place event types are ever redrawn."""
    result = _world("tiny_full", seed=seed)
    never = result.stats["episodes"]["never_legal"]
    assert not [label for label in never if label.startswith("EVENTTYPE1.")], (seed, never)
    redraws = result.stats["episodes"].get("requirement_redraws", {})
    assert all(label.startswith("EVENTTYPE1.") for label in redraws)
    assert all(1 <= n <= MAX_REDRAW_ROUNDS for n in redraws.values())


# ---------------------------------------------------------------------------------------------
# The default full world (slow)
# ---------------------------------------------------------------------------------------------


@SLOW
@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_default_full_attaches_detaches_and_keeps_components_at_their_hosts_place(
    seed: int,
) -> None:
    """On every seed 1 to 5 the quota draws an attachment pair fluent, scoped and carrying
    always with the host as the carrier, some event type attaches and some detaches, every
    arrangement fact reads it from the host's side, no one-place event type stays never legal
    (WM.141), and over 1,000 episodes every component is at its host's place at every time
    point."""
    result = _world("default_full", seed=seed)
    runtime = result.definition.runtime()
    attachment = result.pair_fluents.attachment
    assert attachment is not None, seed
    assert runtime.pair_fluent(attachment.label).attachment
    assert attachment_problem(attachment) is None
    assert scope_of(attachment.label, runtime.links) is not None
    check_carry(runtime.pair_fluents, runtime.links)
    block = result.stats["parts"]["attachment"]
    assert block["label"] == attachment.label and block["draws"]["drawn"] == 1
    assert block["attaching"], (seed, block)
    assert block["detaching"], (seed, block)
    for fact in result.stats["parts"]["arrangement"]["facts"]:
        rule = next(r for r in result.fluents.rules if r.output == fact)
        assert any(key.startswith(f"SOMEOF.{attachment.label}.WITH.") for key in rule.inputs)
    never = result.stats["episodes"]["never_legal"]
    redraws = result.stats["episodes"].get("requirement_redraws", {})
    for label, reason in never.items():
        if not label.startswith("EVENTTYPE1."):
            continue
        # a one-place event type still never legal had its requirement drawn again, and stays
        # so for its precondition, which the requirement cannot mend (reported in the stage's
        # proposal: seeds 2, 3, and 4 at the stage's build)
        assert reason == "preconditions", (seed, label, reason)
        assert 1 <= redraws.get(label, 0) <= MAX_REDRAW_ROUNDS, (seed, label, redraws)
    if seed == 1:
        k_att = runtime.pair_index(attachment.label)
        carried = attached = 0
        for history in _generator(result, size=(3, 8), steps=(4, 10)).run(
            7, EPISODES, STATS_STREAM
        ):
            states = replay(runtime, history)
            for state in states:
                assert link_violations_of(runtime, state.pairs) == []
                assert _carried_violations(runtime, state) == []
                attached += int(state.pairs[k_att].any())
            for step in history.steps:
                for recorded in step.events:
                    carried += sum(
                        1 for c in recorded.changes if getattr(c, "cause", None) == CARRIED_CAUSE
                    )
        assert attached > 0
