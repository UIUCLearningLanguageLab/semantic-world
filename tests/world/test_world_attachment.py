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
types attach, detach, and use. The tiny world (which carries the quotas since stage d7b;
until then the held-apart ``tiny_full.yaml`` did) has no pair fluent between entities that is
not symmetric, so since the stage's follow-up (Jon's ruling WM.144) the quota takes a symmetric
one and sets its symmetry with the rest of the profile; the default world draws one among those
that are not symmetric. The follow-up also draws the feature literals' ``SAME`` on the location
fluents alone and draws again the literal of a feature whose every inheritor stays never legal
(WM.145), and makes the redraws after the planner's rounds read the reason (WM.146). With the
three quotas at 0 the worlds are those of the stage d5a follow-up (at the stage, the default
full world differed from main's by WM.141's requirement redraw alone, which revived two
never-able one-place event types): the baseline ``attachment_off`` of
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
from semantic_world.world.config import (
    DEFAULT_ATTACHMENT_RATE,
    PartsConfig,
    config_from_mapping,
    load_config,
)
from semantic_world.world.definition import RuntimeDefinition, runtime_definition
from semantic_world.world.dynamics import CARRY_ORIGIN
from semantic_world.world.episodes import (
    STATS_STREAM,
    EpisodeGenerator,
    EpisodeSettings,
    Relatedness,
)
from semantic_world.world.errors import DefinitionError, WorldError
from semantic_world.world.event_types import (
    PAIR_SAME,
    ROLES,
    EventTypes,
    PairLiteral,
    dead_features,
    inheritors_of,
    random_pair_literal,
    redraw_feature_literals,
)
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
def tiny() -> WorldResult:
    return define(load_config(DATA / "tiny.yaml"))


# ---------------------------------------------------------------------------------------------
# The streams, the settings, and the identities with the quotas off
# ---------------------------------------------------------------------------------------------


def test_the_quotas_draw_from_parts_of_the_part_quota_stream(assembly: WorldResult) -> None:
    """No new stream: the four draws are parts of ``world:part_quota``, the last stream of stage
    d5a, and WM.141's redraws are parts of ``world:requirements`` keyed by the event type."""
    assert STREAM_NAMES[-2] == PART_QUOTA_STREAM == "part_quota"
    assert list(WorldStreams(1).seeds())[-2] == "world:part_quota"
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
    for name in ("tiny_pairs", "tiny_place_chain", "tiny_carry"):
        config = config_from_mapping(_mapping(name))
        assert config.parts.attachment == 0 and not config.parts.arrangement_on
        assert "attachment" in config.resolved()["parts"]
    # since stage d7b the quotas default to 1 in a world with a pair fluent between entities
    # and a location fluent, and to 0 in one without either
    plain = config_from_mapping({"pair_fluents": {"count": 1, "locations": 1}}, source="<test>")
    assert plain.parts.attachment == 1 and plain.parts.arrangement_on
    for mapping in ({"pair_fluents": {"count": 0}}, {"pair_fluents": {"count": 1, "locations": 0}}):
        config = config_from_mapping(mapping, source="<test>")
        assert config.parts.attachment == 0 and not config.parts.arrangement_on
    for name in ("tiny", "default", "tiny_assembly"):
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
        ({"parts": {"attachment": 0, "arrangement_rules": 1}}, "parts.attachment is 0"),
        ({"parts": {"attachment": 0, "arrangement_preconditions": 1}}, "parts.attachment is 0"),
    ],
)
def test_the_quotas_need_a_pair_fluent_a_location_fluent_and_an_attachment(
    changes: dict[str, Any], message: str
) -> None:
    data = _deep_update(_mapping("tiny"), json.loads(json.dumps(changes)))
    with pytest.raises(ConfigError, match=message):
        config_from_mapping(data)


def test_tiny_full_takes_a_symmetric_pair_fluent_for_the_attachment(
    tiny: WorldResult,
) -> None:
    """Both pair fluents between entities of ``tiny`` are symmetric, so no pair fluent
    that is not symmetric qualifies, and the quota takes a symmetric one and sets its symmetry
    with the rest of the profile (Jon's ruling WM.144, the stage d5b follow-up): the world has
    an attachment, scoped and carrying always, the draws record the symmetric candidates and
    the profile set, and the world with the quotas off is the world without them (the baseline
    ``attachment_off`` of the snapshot)."""
    attachment = tiny.pair_fluents.attachment
    assert attachment is not None
    assert attachment_problem(attachment) is None
    assert attachment.symmetry == "asymmetric" and attachment.functional
    off = _world("tiny", QUOTAS_OFF)
    before = off.pair_fluents[attachment.label]
    assert before.symmetric and not before.attachment
    block = tiny.stats["parts"]["attachment"]
    assert block["label"] == attachment.label
    assert block["draws"]["candidates"] == 0 and block["draws"]["short"] == 0
    assert block["draws"]["symmetric_candidates"] >= 1
    assert block["draws"]["drawn"] == 1 and block["draws"]["profile_set"] == 1
    runtime = tiny.definition.runtime()
    assert runtime.pair_fluent(attachment.label).attachment
    assert scope_of(attachment.label, runtime.links) is not None
    check_carry(runtime.pair_fluents, runtime.links)
    assert tiny.stats["carry"]["count"] >= 1  # WM.126: the tiny full world carries
    assert off.pair_fluents.attachment is None
    assert off.rule_set_id != tiny.rule_set_id
    assert "attachment" not in off.stats["parts"]
    assert not any(ATTACHMENT_KEY in s for s in off.definition.record()["symbols"])
    # the attachment's initial pairs obey the new profile, and the invariant holds in episodes
    k = runtime.pair_index(attachment.label)
    for history in _generator(tiny, size=(3, 6), steps=(3, 8)).run(3, 200, STATS_STREAM):
        for state in replay(runtime, history):
            pairs = state.pairs[k]
            assert (pairs.sum(axis=1) <= 1).all(), "a component with two hosts"
            assert not (pairs & pairs.T).any(), "a symmetric attachment pair"
            assert link_violations_of(runtime, state.pairs) == []
            assert _carried_violations(runtime, state) == []


def test_a_symmetric_candidate_is_taken_only_when_no_other_qualifies() -> None:
    """The draw prefers a pair fluent that is not symmetric: with one such candidate among
    symmetric ones the symmetric ones are never counted, and with none they are."""
    fluents = _fluents(
        _between("PAIRFL.1", "symmetric", False),
        _between("PAIRFL.2", "general", False),
        _between("PAIRFL.3", "symmetric", True),
        _location("PAIRFL.4"),
    )
    rng = np.random.default_rng(3)
    drawn, _, stats = draw_attachment(fluents, Links([]), {}, 1, rng)
    assert stats["candidates"] == 1 and stats["symmetric_candidates"] == 0
    assert drawn.attachment is not None and drawn.attachment.label == "PAIRFL.2"
    symmetric_only = _fluents(
        _between("PAIRFL.1", "symmetric", False),
        _between("PAIRFL.2", "symmetric", True),
        _location("PAIRFL.3"),
    )
    drawn, _, stats = draw_attachment(symmetric_only, Links([]), {}, 1, np.random.default_rng(3))
    assert stats["candidates"] == 0 and stats["symmetric_candidates"] == 2
    assert stats["drawn"] == 1 and stats["profile_set"] == 1 and stats["short"] == 0
    assert drawn.attachment is not None
    assert drawn.attachment.symmetry == "asymmetric" and drawn.attachment.functional
    assert attachment_problem(drawn.attachment) is None
    # with the quota at 0 nothing is drawn, whatever qualifies
    same, _, stats = draw_attachment(symmetric_only, Links([]), {}, 0, np.random.default_rng(3))
    assert same is symmetric_only and stats["drawn"] == 0 and stats["symmetric_candidates"] == 0


def test_tiny_without_the_quota_has_no_attachment_and_writes_none_of_the_new_keys() -> None:
    """Since stage d7b ``tiny.yaml`` takes the attachment quota's default of 1; with the quota
    at 0 the world has no attachment, and the record and the statistics carry none of its
    keys."""
    tiny = _world("tiny", {"parts": {"attachment": 0}})
    assert tiny.pair_fluents.attachment is None
    assert "attachment" not in tiny.stats["parts"] and "arrangement" not in tiny.stats["parts"]
    assert not any(ATTACHMENT_KEY in s for s in tiny.definition.record()["symbols"])
    real = define(load_config(DATA / "tiny.yaml"))
    assert real.pair_fluents.attachment is not None
    assert real.stats["parts"]["attachment"]["label"] == real.pair_fluents.attachment.label


def test_the_attachment_rate_sets_the_drawn_attachments_initial_rate(
    assembly: WorldResult,
) -> None:
    """The stage d7b follow-up, Jon's ruling WM.168: ``parts.attachment_rate`` (the code's
    0.6 in the default world, 0.5 in the tiny world under WM.172) replaces the initial rate
    the drawn attachment pair fluent drew, and the statistics say whether it did
    (``rate_set``); with the setting null the drawn rate stays; an attachment an event file
    gives keeps the file's rate; and the setting changes nothing but the rate and the initial
    pairs drawn at it."""
    assert load_config(DATA / "default.yaml").parts.attachment_rate == DEFAULT_ATTACHMENT_RATE
    assert DEFAULT_ATTACHMENT_RATE == 0.6
    tiny = _world("tiny")
    attachment = attachment_of(tiny.definition.runtime().pair_fluents)
    assert tiny.config.parts.attachment_rate == 0.5
    assert attachment is not None and attachment.initial_rate == 0.5
    drawn = _world("tiny", {"parts": {"attachment_rate": None}})
    drawn_attachment = attachment_of(drawn.definition.runtime().pair_fluents)
    assert drawn_attachment is not None and drawn_attachment.label == attachment.label
    assert tiny.stats["parts"]["attachment"]["draws"]["rate_set"] == (
        drawn_attachment.initial_rate != 0.5
    )
    assert drawn.stats["parts"]["attachment"]["draws"]["rate_set"] == 0
    assert dataclasses.replace(drawn_attachment, initial_rate=0.5) == attachment
    for on, off in zip(tiny.pair_fluents.fluents, drawn.pair_fluents.fluents, strict=True):
        if on.label != attachment.label:
            assert on == off
    # the file's attachment keeps the file's rate, whatever the setting says (tiny_assembly
    # keeps the quota at 1, so the parser gives it the code's rate)
    given = attachment_of(assembly.definition.runtime().pair_fluents)
    assert given is not None
    assert assembly.config.parts.attachment_rate == DEFAULT_ATTACHMENT_RATE
    assert given.initial_rate == _example()["pair_fluents"][given.label]["initial_rate"]
    assert given.initial_rate != DEFAULT_ATTACHMENT_RATE
    assert assembly.stats["parts"]["attachment"]["draws"]["rate_set"] == 0
    # the default of the setting: the code's rate with the quota, none without
    assert PartsConfig(attachment=1).attachment_rate is None  # the dataclass's default
    with pytest.raises(ConfigError, match="attachment_rate"):
        _world("tiny", {"parts": {"attachment_rate": 2}})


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
    # a world of symmetric pair fluents alone has no candidate that is not symmetric: the
    # symmetric one is taken (WM.144); only a world with no pair fluent between entities that
    # could be the attachment records the shortfall
    symmetric = _fluents(_between("PAIRFL.1", "symmetric", False), _location("PAIRFL.2"))
    rng = WorldStreams(1).part(PART_QUOTA_STREAM, ATTACHMENT_PART)
    taken, _, stats = draw_attachment(symmetric, Links(()), {}, 1, rng)
    assert taken.attachment is not None and taken.attachment.label == "PAIRFL.1"
    assert stats["candidates"] == 0 and stats["symmetric_candidates"] == 1
    assert stats["drawn"] == 1 and stats["profile_set"] == 1 and stats["short"] == 0
    carrying = _fluents(_between("PAIRFL.1", "asymmetric", True, carry=CARRY_ALWAYS, carrier=HOST))
    rng = WorldStreams(1).part(PART_QUOTA_STREAM, ATTACHMENT_PART)
    same, _, stats = draw_attachment(carrying, Links(()), {}, 1, rng)
    assert same is carrying and stats == {
        "explicit": 0,
        "candidates": 0,
        "drawn": 0,
        "short": 1,
        "profile_set": 0,
        "rate_set": 0,
        "scope_added": 0,
        "symmetric_candidates": 0,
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


def test_redraw_requirements_replaces_the_named_requirements_alone(tiny: WorldResult) -> None:
    statics, event_types = tiny.statics, tiny.event_types
    rules = {r.output.label: r for r in statics.unary.requirement_rules}
    label = next(iter(rules))
    other = next(lab for lab in rules if lab != label)
    new_statics, new_event_types = redraw_requirements(
        statics, event_types, [label], tiny.config, WorldStreams(tiny.config.seed)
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
        statics, event_types, [label], tiny.config, WorldStreams(tiny.config.seed)
    )
    assert again.unary.requirement_rules == new_statics.unary.requirement_rules


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_no_one_place_event_type_of_tiny_full_stays_never_legal(seed: int) -> None:
    """On seeds 1 to 5 of ``tiny`` the requirement redraw of WM.141 leaves no one-place
    event type never legal, only one-place event types are ever redrawn, the world has an
    attachment (WM.144), and no event-type feature's literal is carried by inheritors that
    are all never legal (WM.145 (2))."""
    result = _world("tiny", seed=seed)
    never = result.stats["episodes"]["never_legal"]
    assert not [label for label in never if label.startswith("EVENTTYPE1.")], (seed, never)
    redraws = result.stats["episodes"].get("requirement_redraws", {})
    assert all(label.startswith("EVENTTYPE1.") for label in redraws)
    assert all(1 <= n <= MAX_REDRAW_ROUNDS for n in redraws.values())
    assert result.pair_fluents.attachment is not None, seed
    assert dead_features(result.event_types, never) == [], (seed, never)
    for feature, n in result.stats["episodes"].get("feature_redraws", {}).items():
        assert feature in result.event_types.features and 1 <= n <= MAX_REDRAW_ROUNDS


# ---------------------------------------------------------------------------------------------
# The stage d5b follow-up: SAME on the location fluents alone for the feature literals, the
# redraw of a dead feature literal, and the redraw that reads the reason
# ---------------------------------------------------------------------------------------------


SAME_HEAVY = {
    "pair_fluents": {
        "symmetry": {"symmetric": 0, "asymmetric": 1, "general": 0},
        "functional_rate": 1.0,
        "literal_kinds": {"pair": 0, "same": 1, "some": 0},
    },
    "event_types": {"preconditions": {"feature_rate": 1.0, "pair_share": 1.0}},
}
"""tiny with every pair fluent between entities asymmetric and functional, every drawn
pair literal ``SAME``, every Boolean literal replaced by a pair literal, and a literal on every
event-type feature: the draws that could put ``SAME`` on a pair fluent between entities."""


def test_feature_literals_draw_same_on_the_location_fluents_alone() -> None:
    """Jon's ruling WM.145 (1): a ``SAME`` literal drawn on an event-type feature, which every
    event type with the feature inherits, is on a location fluent; an event type's own
    literals may still read ``SAME`` on a pair fluent between entities (some do, over the
    three seeds)."""
    own_between_entities = 0
    for seed in (1, 2, 3):
        result = _world("tiny", SAME_HEAVY, QUOTAS_OFF, seed=seed)
        pair_fluents = result.pair_fluents
        feature_literals = [
            lit for lit in result.event_types.feature_preconditions.values() if lit is not None
        ]
        same_features = [
            lit
            for lit in feature_literals
            if isinstance(lit, PairLiteral) and lit.kind == PAIR_SAME
        ]
        assert same_features, (seed, "no feature drew a SAME literal; the settings force them")
        assert all(pair_fluents[lit.pair_fluent].location for lit in same_features), seed
        own_between_entities += sum(
            1
            for et in result.event_types.event_types
            if not et.category
            for lit in et.precondition
            if isinstance(lit, PairLiteral)
            and lit.kind == PAIR_SAME
            and not pair_fluents[lit.pair_fluent].location
            and lit not in feature_literals
        )
    assert own_between_entities > 0


def test_random_pair_literal_for_a_feature_never_draws_same_between_entities() -> None:
    """The draw itself, over many calls: with ``feature`` the ``same`` kind falls on a
    location fluent, or is not offered without one; without the flag it may fall on a
    functional pair fluent between entities that is not symmetric."""
    fluents = _fluents(
        _between("PAIRFL.1", "asymmetric", True), _between("PAIRFL.2", "general", True)
    )
    with_location = _fluents(_between("PAIRFL.1", "asymmetric", True), _location("PAIRFL.2"))
    kinds = {"pair": 0, "same": 1, "some": 0}
    rng = np.random.default_rng(1)
    for _ in range(50):
        assert random_pair_literal(ROLES, rng, fluents, kinds, None, feature=True) is None
        lit = random_pair_literal(ROLES, rng, with_location, kinds, rng, feature=True)
        assert lit is not None and lit.kind == PAIR_SAME and lit.pair_fluent == "PAIRFL.2"
    seen = {
        lit.pair_fluent
        for lit in (random_pair_literal(ROLES, rng, with_location, kinds, rng) for _ in range(50))
        if lit is not None
    }
    assert seen == {"PAIRFL.1", "PAIRFL.2"}


def test_dead_features_are_those_whose_inheritors_are_all_never_legal(
    tiny: WorldResult,
) -> None:
    event_types = tiny.event_types
    carried = [f for f in event_types.features if inheritors_of(event_types, f)]
    assert carried, "tiny has a feature literal some leaf carries"
    feature = carried[0]
    labels = [et.label for et in inheritors_of(event_types, feature)]
    assert all(not et.category for et in inheritors_of(event_types, feature))
    assert dead_features(event_types, {}) == []
    assert dead_features(event_types, dict.fromkeys(labels, "preconditions")) == [feature]
    assert dead_features(event_types, dict.fromkeys(labels, "never_able")) == []
    assert dead_features(event_types, dict.fromkeys(labels[:-1], "preconditions")) == []
    mixed = {**dict.fromkeys(labels, "never_able"), labels[0]: "preconditions"}
    assert dead_features(event_types, mixed) == [feature]
    # an explicit precondition is left out of the count
    assert dead_features(event_types, dict.fromkeys(labels[1:], "preconditions"), {labels[0]}) == (
        [feature] if len(labels) > 1 else []
    )


def test_redraw_feature_literals_replaces_the_inherited_literal_alone(
    tiny: WorldResult,
) -> None:
    """The named feature's literal is drawn again from parts named after the feature; every
    inheritor loses the old literal and gets the new one where it fits; no other event type
    and no other literal changes; the dynamics still pass their checks; the same seed draws
    the same literal."""
    from semantic_world.world.event_types import check_dynamics
    from semantic_world.world.fluents import derived_initial_values

    event_types = tiny.event_types
    feature = next(f for f in event_types.features if inheritors_of(event_types, f))
    old = event_types.feature_preconditions[feature]
    inheritors = {et.label for et in inheritors_of(event_types, feature)}
    streams = WorldStreams(tiny.config.seed)
    derived_initial = derived_initial_values(
        tiny.fluents,
        tiny.taxonomy,
        tiny.numeric,
        tiny.pair_fluents,
        tiny.places,
    )

    def redraw() -> EventTypes:
        return redraw_feature_literals(
            event_types,
            [feature],
            tiny.fluents,
            tiny.config,
            {feature: streams.part("preconditions", feature)},
            derived_initial,
            tiny.numeric,
            {feature: streams.part("numeric_preconditions", feature)},
            tiny.pair_fluents,
            {feature: streams.part("pair_preconditions", feature)},
            [e for et in tiny.places.event_types for e in et.effects],
            {feature: streams.part("computed", feature)},
            None,
            tiny.definition.runtime().links,
        )

    new_types = redraw()
    new = new_types.feature_preconditions[feature]
    assert new is not None and new != old
    others = {f: lit for f, lit in event_types.feature_preconditions.items() if f != feature}
    assert {f: lit for f, lit in new_types.feature_preconditions.items() if f != feature} == others
    for et, before in zip(new_types.event_types, event_types.event_types, strict=True):
        assert et.label == before.label
        if et.label not in inheritors:
            assert et == before
            continue
        assert old not in et.precondition
        kept = [lit for lit in et.precondition if lit != new]
        assert kept == [lit for lit in before.precondition if lit != old]
        if isinstance(new, PairLiteral) and new.kind == PAIR_SAME:
            assert tiny.pair_fluents[new.pair_fluent].location  # WM.145 (1)
    assert any(new in et.precondition for et in new_types.event_types if et.label in inheritors)
    initial_present = {
        (f.label, bool(v))
        for i, f in enumerate(tiny.fluents.base)
        for v in np.unique(tiny.fluents.initial_values[:, i])
    } | {(label, bool(v)) for label, col in derived_initial.items() for v in np.unique(col)}
    initial_present |= set(tiny.event_types.derived_achievable)  # WM.147, WM.164
    check_dynamics(
        new_types,
        tiny.fluents,
        initial_present,
        tuple(f.label for f in tiny.taxonomy.features.features),
        tiny.numeric,
        tiny.pair_fluents,
        [e for et in tiny.places.event_types for e in et.effects],
        None,
        tiny.definition.runtime().links,
    )
    again = redraw()
    assert again.feature_preconditions[feature] == new
    assert again.event_types == new_types.event_types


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
    result = _world("default", seed=seed)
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
    own = result.stats["episodes"].get("precondition_redraws", {})
    for label, reason in never.items():
        # the redraw read the reason (WM.146): a one-place event type never able had its
        # requirement drawn again every round; one never legal for its preconditions had its
        # own literals drawn again
        if reason == "never_able" and label.startswith("EVENTTYPE1."):
            assert redraws.get(label) == MAX_REDRAW_ROUNDS, (seed, label, redraws)
        if reason == "preconditions":
            assert own.get(label, 0) >= 1, (seed, label, own)
    # no event-type feature's literal is carried by inheritors that are all never legal, unless
    # its redraws are spent (WM.145 (2))
    feature_redraws = result.stats["episodes"].get("feature_redraws", {})
    for feature in dead_features(result.event_types, never):
        assert feature_redraws.get(feature) == MAX_REDRAW_ROUNDS, (seed, feature, never)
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
