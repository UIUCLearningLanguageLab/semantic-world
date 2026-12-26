"""Stage d5 of phase (d) of the world-and-language refactor: the readers of parts in the world.

What the tests check, as properties: the stream ``world:part_quota`` comes after every existing
stream, and with the quota at 0 nothing is drawn from it; the ``parts`` block of the world
configuration loads and refuses a quota on a taxonomy without rich kinds of part; the
requirements read part properties and count thresholds, through the sampled constraint families
and through an event file, and their matrices agree with the truth tables, the brute-force
evaluator, and the runtime; the quota ``parts.requirement_rules`` draws requirements again until
that many read a part, and reports its shortfall; the definition declares the counts as symbols
after the scalars, the count thresholds as literals after the scalar thresholds, and the entity
sort's ``count`` prefix, and ``entities.csv`` carries the counts after the scalars; the loader
checks the counts against the parts and the count thresholds' form; the projections with count
literals agree with a brute force; the reachability analysis lists the count thresholds as kinds
of fact; the views list the counts; and ``world_stats.yaml`` gains ``parts``.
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

from semantic_world.figures import taxonomy_without_parts
from semantic_world.taxonomy import generate as generate_taxonomy
from semantic_world.taxonomy.config import ConfigError
from semantic_world.taxonomy.rules import CountThreshold
from semantic_world.taxonomy.tree import Role
from semantic_world.world.config import (
    DEFAULT_PART_REQUIREMENT_WEIGHT,
    config_from_mapping,
    load_config,
)
from semantic_world.world.constraints import (
    CATEGORY_REDRAW_PART,
    RoleCount,
    constraint_label,
    generate_relations,
)
from semantic_world.world.definition import (
    COUNT_KIND,
    COUNT_THRESHOLD_KIND,
    check_definition,
    load_definition,
    runtime_definition,
)
from semantic_world.world.errors import DefinitionError
from semantic_world.world.event_types import REQUIREMENT_PREFIX
from semantic_world.world.fixtures import BruteForce, fixture_inputs, fixture_places
from semantic_world.world.generate import WorldResult, define
from semantic_world.world.identity import rule_set_id
from semantic_world.world.planning_graph import COUNT_FACT
from semantic_world.world.runtime import able_table
from semantic_world.world.sorts import ENTITY_SORT
from semantic_world.world.statics import requirements_reading_parts
from semantic_world.world.streams import STREAM_NAMES, WorldStreams
from semantic_world.world.unary import rule_reads_part
from semantic_world.world.views import write_view

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "data" / "world"
SLOW = pytest.mark.slow


def _mapping(name: str) -> dict[str, Any]:
    return yaml.safe_load((DATA / f"{name}.yaml").read_text(encoding="utf-8"))


def _deep_update(data: dict[str, Any], changes: dict[str, Any]) -> None:
    for key, value in changes.items():
        if isinstance(value, dict) and isinstance(data.get(key), dict):
            _deep_update(data[key], value)
        else:
            data[key] = value


def _world(name: str, *settings: dict[str, Any], seed: int | None = None) -> WorldResult:
    data = _mapping(name)
    for setting in settings:
        _deep_update(data, json.loads(json.dumps(setting)))
    if seed is not None:
        data["seed"] = seed
    return define(config_from_mapping(data, source=str(DATA / f"{name}.yaml")))


@pytest.fixture(scope="module")
def tiny() -> WorldResult:
    return define(load_config(DATA / "tiny.yaml"))


@pytest.fixture(scope="module")
def tiny_folder(tiny: WorldResult, tmp_path_factory: pytest.TempPathFactory) -> Path:
    return tiny.write(tmp_path_factory.mktemp("world") / "tiny")


@pytest.fixture(scope="module")
def without_parts() -> WorldResult:
    """The tiny world on its taxonomy without the parts block (``rich_kinds`` 0, a copy in a
    temporary folder): since stage d7b ``tiny_relations.yaml`` carries the parts, so the world
    without them is built from the copy."""
    return _world(
        "tiny",
        {"taxonomy": {"config": taxonomy_without_parts(_mapping("tiny")["taxonomy"]["config"])}},
    )


FULL_WEIGHT = {"parts": {"requirement_weights": {"part_property": 1.0, "count": 1.0}}}
"""The part weights of stage d5a, under which the tiny full world's draws read parts as often as
any feature; the tests of the quota's idleness and of the count literals use them."""


@pytest.fixture(scope="module")
def tiny_heavy() -> WorldResult:
    """The tiny full world with the part weights at 1, where the draws alone read parts."""
    return _world("tiny", FULL_WEIGHT)


def _count_literals(result: WorldResult) -> list[dict[str, Any]]:
    literals = result.definition.literals_record()
    return [lit for lit in literals if lit["kind"] == COUNT_THRESHOLD_KIND]


# ---------------------------------------------------------------------------------------------
# Streams and configuration
# ---------------------------------------------------------------------------------------------


def test_the_part_quota_stream_comes_after_every_existing_stream(tiny: WorldResult) -> None:
    assert STREAM_NAMES[-2] == "part_quota"
    assert list(WorldStreams(1).seeds())[-2] == "world:part_quota"
    assert "world:part_quota" in tiny.stream_seeds


def test_the_parts_block_loads_and_its_quotas_default_by_the_world() -> None:
    """Since stage d7b the quotas have conditional defaults (WM.161, WM.162): 2 requirement
    rules in a world whose taxonomy has rich kinds of part and 0 in one without, and the
    attachment and the arrangement quotas 1 in a world with a pair fluent between entities and a
    location fluent; ``tiny.yaml`` lists none of them and takes the defaults, and sets the
    attachment's rate 0.5 (WM.172), where the code's default is 0.75."""
    plain = _mapping("tiny")
    plain["taxonomy"] = {
        **plain["taxonomy"],
        "config": taxonomy_without_parts(plain["taxonomy"]["config"]),
    }
    assert config_from_mapping(plain).parts.requirement_rules == 0
    config = config_from_mapping(_mapping("tiny"))
    assert "requirement_rules" not in _mapping("tiny")["parts"]
    assert config.parts.requirement_rules == 2
    weight = DEFAULT_PART_REQUIREMENT_WEIGHT
    weights = {"part_property": weight, "count": weight}
    assert config.resolved()["parts"] == {
        "requirement_rules": 2,
        "requirement_weights": weights,
        "attachment": 1,
        "arrangement_rules": 1,
        "arrangement_preconditions": 1,
        "attachment_rate": 0.5,
    }
    assert config_from_mapping(config.resolved()).resolved() == config.resolved()


def test_the_part_weights_of_the_requirement_draws_are_lower_than_a_features(tiny: WorldResult):
    """WM.138: the part properties and the counts carry a lower default weight in the
    requirement draws of the world's event types than the taxonomy's weight of 1 for any
    feature; the three requirement samplings read it as their base, and the taxonomy's rules
    keep their own weights."""
    config = tiny.config
    assert 0 < DEFAULT_PART_REQUIREMENT_WEIGHT < 1
    for sampling in (
        config.event_types.unary.rules,
        config.event_types.binary.rules,
        config.place_event_types.rules,
    ):
        assert sampling.part_property_weight == DEFAULT_PART_REQUIREMENT_WEIGHT
        assert sampling.count_weight == DEFAULT_PART_REQUIREMENT_WEIGHT
        assert sampling.input_type_weights["property"] == 1
    taxonomy_sampling = config.taxonomy_run.rules.sampling
    assert taxonomy_sampling.part_property_weight == 1 and taxonomy_sampling.count_weight == 1


def test_the_part_weights_load_validate_and_yield_to_an_explicit_rules_weight() -> None:
    data = _mapping("tiny")
    data["parts"]["requirement_weights"] = {"part_property": 0.5}
    config = config_from_mapping(data)
    assert config.parts.requirement_weights == {
        "part_property": 0.5,
        "count": DEFAULT_PART_REQUIREMENT_WEIGHT,
    }
    assert config.event_types.unary.rules.part_property_weight == 0.5
    assert config.event_types.binary.rules.count_weight == DEFAULT_PART_REQUIREMENT_WEIGHT
    # a rules block's own entry overrides the base for that block alone
    weights = {"property": 1, "part": 1, "part_property": 2.0}
    data["event_types"]["unary"] = {"rules": {"input_type_weights": weights}}
    config = config_from_mapping(data)
    assert config.event_types.unary.rules.part_property_weight == 2.0
    assert config.event_types.unary.rules.count_weight == DEFAULT_PART_REQUIREMENT_WEIGHT
    assert config.event_types.binary.rules.part_property_weight == 0.5
    assert config_from_mapping(config.resolved()).resolved() == config.resolved()
    for bad in ({"part_property": -1}, {"scalar": 1}, {"part_property": "heavy"}):
        data = _mapping("tiny")
        data["parts"]["requirement_weights"] = bad
        with pytest.raises(ConfigError) as error:
            config_from_mapping(data)
        assert "requirement_weights" in str(error.value)


def test_with_part_weights_of_zero_no_requirement_reads_a_part() -> None:
    """With both weights 0 the part properties and the counts leave the requirement pools, so
    no requirement reads a part, and a positive quota, which could not be met, is refused."""
    zero = {"part_property": 0, "count": 0}
    world = _world("tiny", {"parts": {"requirement_rules": 0, "requirement_weights": zero}})
    reading = world.stats["parts"]["requirements_reading_parts"]
    assert reading["one_place"] + reading["two_place"] == 0
    data = _mapping("tiny")
    data["parts"]["requirement_weights"] = zero
    with pytest.raises(ConfigError) as error:
        config_from_mapping(data)
    assert "requirement_weights" in str(error.value) and "requirement_rules" in str(error.value)


def test_a_quota_needs_rich_kinds_of_part() -> None:
    data = _mapping("tiny")
    data["taxonomy"] = {
        **data["taxonomy"],
        "config": taxonomy_without_parts(data["taxonomy"]["config"]),
    }
    data["parts"] = {"requirement_rules": 1}
    with pytest.raises(ConfigError) as error:
        config_from_mapping(data)
    assert "requirement_rules" in str(error.value) and "rich_kinds" in str(error.value)
    data["parts"] = {"requirement_rules": 0}
    assert config_from_mapping(data).parts.requirement_rules == 0
    data["parts"] = {"weather": 1}
    with pytest.raises(ConfigError):
        config_from_mapping(data)


def test_the_tiny_world_has_no_counts_and_no_parts_block(without_parts: WorldResult) -> None:
    assert not without_parts.taxonomy.features.has_parts
    record = without_parts.definition.record()
    assert not any(s["kind"] in (COUNT_KIND, "part_property") for s in record["symbols"])
    assert not _count_literals(without_parts)
    assert "count" not in without_parts.definition.sorts[ENTITY_SORT].prefixes
    # the attachment quota and its arrangement facts (stage d5b) live under ``parts`` too, and
    # need no rich kind of part: the block holds nothing else
    assert set(without_parts.stats.get("parts", {})) <= {"attachment", "arrangement"}
    assert without_parts.statics.part_quota is None


# ---------------------------------------------------------------------------------------------
# The readers: requirements and rules
# ---------------------------------------------------------------------------------------------


def test_requirements_read_part_properties_and_count_thresholds(tiny: WorldResult) -> None:
    statics = tiny.statics
    reading = requirements_reading_parts(statics.unary, statics.relations)
    assert set(reading) == {r.output.label for r in statics.unary.requirement_rules} | {
        et.label for et in statics.event_tree.event_types
    }
    assert any(reading.values())
    one_place = [r for r in statics.unary.requirement_rules if rule_reads_part(r)]
    assert statics.relations is not None
    two_place = [c for c in statics.relations.constraints if c.reads_part]
    assert one_place or two_place
    for rule in one_place:
        assert any(
            isinstance(item, CountThreshold) or getattr(item, "gate", None) is not None
            for item in rule.inputs
        )
    for constraint in two_place:
        assert any(
            isinstance(item, RoleCount) or getattr(item, "reads_part", False)
            for item in constraint.literals
        )
    block = tiny.stats["parts"]
    assert block["requirements_reading_parts"]["one_place"] == len(one_place)
    assert set(block["requirements_reading_parts"]["labels"]) == {
        label for label, reads in reading.items() if reads
    }
    assert block["rules_reading_parts"]["labels"] == [
        r.output.label for r in tiny.taxonomy.rules.rules if rule_reads_part(r)
    ]
    assert block["rich_kinds"] == [p.label for p in tiny.taxonomy.features.rich_parts]
    assert block["quota"] == tiny.statics.part_quota


def test_count_thresholds_hold_of_the_entities_as_the_counts_say(tiny: WorldResult) -> None:
    """Every count threshold literal of the definition, in the entity scope and in the two
    roles, takes the value the entities' counts give it, and ``check_definition`` agrees."""
    definition = tiny.definition
    features = tiny.taxonomy.features
    counts = tiny.taxonomy.instances.counts
    literals = _count_literals(tiny)
    assert literals
    for lit in literals:
        assert lit["operator"] == ">=" and isinstance(lit["threshold"], int)
        assert lit["count"] in features.count_labels
        assert lit["threshold"] in features.count_thresholds
        assert lit["role"] in (None, "agent", "patient")
        prefix = "" if lit["role"] is None else f"{lit['role']}."
        assert lit["key"] == f"{prefix}{lit['count']}>={lit['threshold']}"
    values, scalars = tiny.statics.values, tiny.statics.instances.scalars
    base = definition.entity_literal_values(values, scalars, tiny.fluents.initial_values)
    for lit in literals:
        if lit["role"] is not None:
            continue
        column = features.count_labels.index(lit["count"])
        expected = (counts[:, column] >= lit["threshold"]).astype(np.uint8)
        assert np.array_equal(base[:, lit["index"]], expected), lit["key"]
    n = len(tiny.taxonomy.instances)
    agents = np.repeat(np.arange(n), n)
    patients = np.tile(np.arange(n), n)
    binding = definition.binding_literal_values(values, scalars, agents, patients)
    for lit in literals:
        if lit["role"] is None:
            continue
        column = features.count_labels.index(lit["count"])
        rows = agents if lit["role"] == "agent" else patients
        expected = (counts[rows, column] >= lit["threshold"]).astype(np.uint8)
        assert np.array_equal(binding[:, lit["index"]], expected), lit["key"]
    check_definition(definition)


def test_the_runtime_and_the_brute_force_agree_on_the_able_tables(tiny: WorldResult) -> None:
    runtime = tiny.definition.runtime()
    record, entities, _ = fixture_inputs(tiny.definition)
    brute = BruteForce(record, entities, fixture_places(tiny.definition) or ())
    statics = tiny.statics
    able = able_table(runtime)
    labels = runtime.entity_labels
    reading = requirements_reading_parts(statics.unary, statics.relations)
    assert any(reading.values())
    requirement_of = {et["label"]: et["requirement"]["output"] for et in record["event_types"]}
    for label, reads in reading.items():
        if not reads:
            continue
        output = requirement_of[label]
        if label.startswith("EVENTTYPE1."):
            expected = statics.unary.column(label).astype(bool)
            assert np.array_equal(able[label], expected), label
            for i, entity in enumerate(labels):
                assert brute.rule(output, {"agent": entity}, None) == int(expected[i])
        else:
            assert output == f"{REQUIREMENT_PREFIX}.{label}"
            event_type = next(et for et in statics.event_tree.event_types if et.label == label)
            assert statics.relations is not None
            expected = statics.relations.matrix(event_type)
            assert np.array_equal(able[label], expected), label
            for i, j in itertools.product(range(len(labels)), repeat=2):
                if i == j:
                    continue
                roles = {"agent": labels[i], "patient": labels[j]}
                got = brute.rule(output, roles, None)
                assert got == int(expected[i, j]), (label, i, j)


def test_an_event_file_may_read_part_properties_and_count_thresholds(
    tiny: WorldResult, tmp_path: Path
) -> None:
    features = tiny.taxonomy.features
    count = features.count_labels[0]
    part = features.rich_parts[0]
    prop = features.part_properties_of(part)[0]
    other_count = features.count_labels[1]
    k = features.count_thresholds[-1]
    file = tmp_path / "events.yaml"
    file.write_text(
        yaml.safe_dump(
            {
                "event_types": {
                    "EVENTTYPE1.1": {
                        "requirement": f"agent.{count} >= {k} AND NOT agent.{prop.label}"
                    },
                    "EVENTTYPE2.1.1": {
                        "requirement": f"agent.{prop.label} OR patient.{other_count} >= 2"
                    },
                }
            }
        )
    )
    world = _world("tiny", {"event_types": {"event_file": str(file)}})
    statics = world.statics
    instances = world.taxonomy.instances
    column = features.count_column(part)
    expected = (instances.counts[:, column] >= k) & (instances.values[:, prop.position] == 0)
    assert np.array_equal(statics.unary.column("EVENTTYPE1.1").astype(bool), expected)
    rule = statics.unary.rule_for("EVENTTYPE1.1")
    assert rule.family == "explicit" and rule_reads_part(rule)
    assert str(rule.expression) == f"{count} >= {k} AND NOT {prop.label}"
    assert statics.relations is not None
    own = statics.relations.own_constraints["EVENTTYPE2.1.1"]
    assert own.reads_part and own.family == "explicit"
    assert str(own.expression) == f"agent.{prop.label} OR patient.{other_count} >= 2"
    event_type = next(et for et in statics.event_tree.event_types if et.label == "EVENTTYPE2.1.1")
    matrix = statics.relations.matrix(event_type)
    other = features.count_labels.index(other_count)
    n = len(instances)
    for i, j in itertools.product(range(n), repeat=2):
        if i == j:
            continue
        own_holds = instances.values[i, prop.position] == 1 or instances.counts[j, other] >= 2
        inherited = all(
            c.pair_values(instances.values, instances.scalars, [i], [j], instances.counts)[0]
            for c in statics.relations.relation(event_type).constraints
            if c is not own
        )
        assert matrix[i, j] == (own_holds and inherited), (i, j)
    check_definition(world.definition)
    # the quota counts the explicit requirements, and never draws them again
    assert world.stats["parts"]["requirements_reading_parts"]["one_place"] >= 1


@pytest.mark.parametrize(
    ("requirement", "message"),
    [
        ("agent.COUNT.PART.9 >= 2", "unknown count"),
        ("agent.COUNT.PART.2 >= 3", "thresholds"),
        ("patient.COUNT.PART.2 >= 2", "role agent only"),
    ],
)
def test_a_bad_count_requirement_names_the_problem(
    tiny: WorldResult, tmp_path: Path, requirement: str, message: str
) -> None:
    count = tiny.taxonomy.features.count_labels[0]
    requirement = requirement.replace("COUNT.PART.2", count)
    file = tmp_path / "events.yaml"
    file.write_text(yaml.safe_dump({"event_types": {"EVENTTYPE1.1": {"requirement": requirement}}}))
    with pytest.raises(ConfigError) as error:
        _world("tiny", {"event_types": {"event_file": str(file)}})
    assert message in str(error.value)


def test_a_place_requirement_reads_no_count_of_the_place(tiny: WorldResult, tmp_path: Path) -> None:
    count = tiny.taxonomy.features.count_labels[0]
    assert tiny.places is not None
    place_event_type = tiny.places.event_types[0].label
    file = tmp_path / "events.yaml"
    entry = {"kind": "act", "requirement": f"patient.{count} >= 2"}
    file.write_text(yaml.safe_dump({"place_event_types": {place_event_type: entry}}))
    with pytest.raises(ConfigError) as error:
        _world("tiny", {"event_types": {"event_file": str(file)}})
    assert "places have no counts" in str(error.value)
    # the agent's count is fine
    entry["requirement"] = f"agent.{count} >= 2"
    file.write_text(yaml.safe_dump({"place_event_types": {place_event_type: entry}}))
    world = _world("tiny", {"event_types": {"event_file": str(file)}})
    assert world.places is not None
    counts = world.taxonomy.instances.counts[:, 0]
    assert np.array_equal(world.places.requirement[place_event_type].any(axis=1), counts >= 2)
    check_definition(world.definition)


# ---------------------------------------------------------------------------------------------
# The quota
# ---------------------------------------------------------------------------------------------


def test_the_quota_draws_requirements_again_until_they_read_a_part() -> None:
    """With a quota beyond what the draws give, every event type that no event file gives has
    its requirement drawn again from ``world:part_quota`` until it reads a part, and the
    shortfall is reported; the runs are deterministic."""
    world = _world("tiny", {"parts": {"requirement_rules": 12}})
    statics = world.statics
    reading = requirements_reading_parts(statics.unary, statics.relations)
    assert all(reading.values()), reading
    quota = statics.part_quota
    assert quota is not None and quota["requirement_rules_added"] >= 1
    assert quota["requirement_rules_short"] == 12 - len(reading)
    assert world.stats["parts"]["quota"] == quota
    check_definition(world.definition)
    again = _world("tiny", {"parts": {"requirement_rules": 12}})
    assert again.rule_set_id == world.rule_set_id


def test_the_quota_leaves_the_requirements_alone_when_enough_read_a_part(
    tiny_heavy: WorldResult,
) -> None:
    """The quota reads the requirements as drawn and draws again only when fewer than the quota
    read a part; with the part weights at 1 the tiny full world's draws already meet the quota,
    so the world with the quota at 0 is the same world, identity for identity."""
    assert tiny_heavy.statics.part_quota == {
        "requirement_rules_added": 0,
        "requirement_rules_short": 0,
    }
    off = _world("tiny", FULL_WEIGHT, {"parts": {"requirement_rules": 0}})
    assert off.statics.part_quota is None
    assert off.rule_set_id == tiny_heavy.rule_set_id
    assert off.definition.record() == tiny_heavy.definition.record()
    assert "quota" not in off.stats["parts"]


def test_the_quota_does_its_work_under_the_lower_part_weights(tiny: WorldResult) -> None:
    """WM.138: at the default part weights the quota is met, and what it adds is counted; the
    requirements it drew again read a part, and the others are the requirements drawn without
    the quota."""
    quota = tiny.statics.part_quota
    assert quota is not None and quota["requirement_rules_short"] == 0
    reading = requirements_reading_parts(tiny.statics.unary, tiny.statics.relations)
    assert sum(reading.values()) >= tiny.config.parts.requirement_rules
    off = _world("tiny", {"parts": {"requirement_rules": 0}})
    before = requirements_reading_parts(off.statics.unary, off.statics.relations)
    assert quota["requirement_rules_added"] == max(
        0, tiny.config.parts.requirement_rules - sum(before.values())
    )
    changed = {
        rule.output.label
        for rule in tiny.statics.unary.requirement_rules
        if rule.record() != off.statics.unary.rule_for(rule.output.label).record()
    }
    assert tiny.statics.relations is not None and off.statics.relations is not None
    for label, constraint in tiny.statics.relations.own_constraints.items():
        if off.statics.relations.own_constraints.get(label) != constraint:
            changed.add(label)
    assert len(changed) == quota["requirement_rules_added"]
    assert all(reading[label] and not before[label] for label in changed)


def test_the_quota_keeps_the_other_requirements_and_the_taxonomy(
    tiny_heavy: WorldResult,
) -> None:
    world = _world("tiny", FULL_WEIGHT, {"parts": {"requirement_rules": 12}})
    assert world.taxonomy.rules.records() == tiny_heavy.taxonomy.rules.records()
    statics = tiny_heavy.statics
    before = requirements_reading_parts(statics.unary, statics.relations)
    kept = {label for label, reads in before.items() if reads}
    for rule in statics.unary.requirement_rules:
        if rule.output.label in kept:
            assert world.statics.unary.rule_for(rule.output.label).record() == rule.record()
    assert statics.relations is not None and world.statics.relations is not None
    assert world.statics.relations.feature_constraints == statics.relations.feature_constraints
    for label, constraint in statics.relations.own_constraints.items():
        if label in kept:
            assert world.statics.relations.own_constraints[label] == constraint


@SLOW
@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_the_default_full_world_meets_the_quota_on_every_seed(seed: int) -> None:
    world = _world("default", seed=seed)
    block = world.stats["parts"]
    reading = block["requirements_reading_parts"]
    assert reading["one_place"] + reading["two_place"] >= world.config.parts.requirement_rules
    assert block["quota"]["requirement_rules_short"] == 0
    # WM.135: no category of two-place event types is wholly never able; where every event
    # type of a category had leaf-pair density 0 after the tuner, the category's defining
    # constraints were drawn again and some event type of it came alive
    relations = world.statics.relations
    assert relations is not None and relations.event_type_density is not None
    for category in world.statics.event_tree.categories:
        if not category.is_leaf:
            assert any(relations.event_type_density[leaf.label] > 0 for leaf in category.leaves())
    for record in relations.category_redraws:
        assert record["alive"] >= 1, record
    for warning in world.warnings:
        assert "category" not in warning, warning


# ---------------------------------------------------------------------------------------------
# The redraw of a wholly never-able category (WM.135)
# ---------------------------------------------------------------------------------------------


def _relations(config, with_redraw: bool):
    taxonomy = generate_taxonomy(config.taxonomy_config())
    streams = WorldStreams(config.seed)
    event_tree, relations = generate_relations(
        config.event_types.binary,
        taxonomy.config.scalars,
        taxonomy.rules,
        taxonomy.tree,
        taxonomy.instances,
        streams.constraints,
        streams.event_tree,
        streams.part("constraints", CATEGORY_REDRAW_PART) if with_redraw else None,
    )
    assert event_tree is not None and relations is not None
    return relations


def _config(name: str, *settings, seed: int | None = None):
    data = _mapping(name)
    for setting in settings:
        _deep_update(data, json.loads(json.dumps(setting)))
    if seed is not None:
        data["seed"] = seed
    return config_from_mapping(data, source=str(DATA / f"{name}.yaml"))


def test_a_world_without_a_dead_category_reads_nothing_from_the_redraw_part() -> None:
    """The part ``world:constraints:categories`` is read only when every event type of a
    category has leaf-pair density 0 after the tuner; otherwise the build is the build without
    it, so every earlier world keeps its identity."""
    for name in ("tiny",):
        config = _config(name)
        with_part = _relations(config, True)
        without = _relations(config, False)
        assert with_part.category_redraws == ()
        assert with_part.records() == without.records()
        assert with_part.relation_records() == without.relation_records()
        assert with_part.event_type_density == without.event_type_density
        assert with_part.warnings == without.warnings


def test_a_dead_category_has_its_defining_constraints_drawn_again() -> None:
    """At seed 22 of the tiny full world every event type of one category has leaf-pair density
    0 after the tuner (the tuner cannot change a defining feature's constraint); the category's
    own defining constraints are drawn again from the part, its event types tuned again, and
    the other event types that carry a drawn-again feature see the new constraint. The redraw
    is deterministic, and the world builds."""
    config = _config("tiny", seed=22)
    before = _relations(config, False)
    after = _relations(config, True)
    dead = [
        c
        for c in before.event_tree.categories
        if not c.is_leaf and all(before.event_type_density[v.label] == 0.0 for v in c.leaves())
    ]
    assert dead, "the seed was chosen for a wholly never-able category"
    assert [r["category"] for r in after.category_redraws] == [c.label for c in dead]
    for record in after.category_redraws:
        category = after.event_tree.tree[record["category"]]
        assert record["event_types"] == [v.label for v in category.leaves()]
        assert record["rounds"] >= 1 and record["alive"] == len(record["event_types"])
        own_defining = [
            after.event_tree.features.labels[i]
            for i in np.flatnonzero(
                (category.roles == Role.DEFINING_NEW) & (category.free_values == 1)
            )
        ]
        assert record["constraints"] == [constraint_label(f) for f in own_defining]
        for label in record["constraints"]:
            assert after.constraint(label).record() != before.constraint(label).record()
        for leaf in category.leaves():
            assert after.event_type_density[leaf.label] > 0.0
            assert after.event_type_tries[leaf.label] >= before.event_type_tries[leaf.label]
        # the other constraints are the constraints of the build without the redraw
        for constraint in before.constraints:
            if constraint.label not in record["constraints"] and not constraint.label.startswith(
                "CONSTRAINT.EVENTTYPE"
            ):
                assert after.constraint(constraint.label).record() == constraint.record()
    assert not any("category" in w for w in after.warnings)
    assert _relations(config, True).records() == after.records()
    world = define(config)
    assert world.stats["relations"]["category_redraws"] == len(after.category_redraws)
    assert world.stats["relations"]["category_redraw_records"] == [
        dict(r) for r in after.category_redraws
    ]
    check_definition(world.definition)


def test_a_redraw_that_cannot_revive_every_event_type_keeps_its_best_round_and_warns() -> None:
    """At seed 36 of the tiny full world with the part weights at 0.15, the redraw revives one
    of a dead category's two event types in 200 rounds: the round with the most event types
    alive stands, and the warning names the category and what is still dead."""
    weights = {"parts": {"requirement_weights": {"part_property": 0.15, "count": 0.15}}}
    config = _config("tiny", weights, seed=36)
    relations = _relations(config, True)
    records = relations.category_redraws
    assert len(records) == 1 and records[0]["alive"] == 1 and records[0]["rounds"] == 200
    [record] = records
    alive = [v for v in record["event_types"] if relations.event_type_density[v] > 0.0]
    assert len(alive) == 1
    [warning] = [w for w in relations.warnings if w.startswith("category ")]
    assert record["category"] in warning and "1 of 2 event types" in warning
    assert "200 redraws" in warning


# ---------------------------------------------------------------------------------------------
# The definition, the files, and the loader
# ---------------------------------------------------------------------------------------------


def test_the_definition_declares_the_counts_after_the_scalars(tiny: WorldResult) -> None:
    record = tiny.definition.record()
    symbols = record["symbols"]
    kinds = [s["kind"] for s in symbols]
    counts = [s for s in symbols if s["kind"] == COUNT_KIND]
    features = tiny.taxonomy.features
    assert [s["label"] for s in counts] == list(features.count_labels)
    for s in counts:
        assert not s["derived"] and not s["fluent"] and s["arity"] == 1
        assert s["signature"] == [ENTITY_SORT]
    assert max(i for i, k in enumerate(kinds) if k == "scalar") < min(
        i for i, k in enumerate(kinds) if k == COUNT_KIND
    )
    properties = [s for s in symbols if s["kind"] == "part_property"]
    assert [s["label"] for s in properties] == [f.label for f in features.of_type("part_property")]
    assert min(i for i, k in enumerate(kinds) if k == "part_property") > max(
        i for i, k in enumerate(kinds) if k in ("property", "part")
    )
    # the entity sort declares the count prefix, and the sorts block is not in the identity
    sorts = tiny.definition.sorts
    assert sorts[ENTITY_SORT].prefixes["count"] == "COUNT"
    assert sorts.sort_of_label(features.count_labels[0]) == ENTITY_SORT
    # the count thresholds of a scope are contiguous, after the scope's features and scalar
    # thresholds and before its fluents
    literals = record["literals"]
    for role in (None, "agent", "patient"):
        counts_at = [
            i
            for i, lit in enumerate(literals)
            if lit["kind"] == COUNT_THRESHOLD_KIND and lit["role"] == role
        ]
        if not counts_at:
            continue
        assert counts_at == list(range(counts_at[0], counts_at[-1] + 1))
        before = literals[counts_at[0] - 1]
        assert before["kind"] in ("feature", "threshold") and before["role"] == role
        after = literals[counts_at[-1] + 1]
        assert after["kind"] not in ("feature", "threshold") or after["role"] != role


def test_entities_csv_carries_the_counts_after_the_scalars(
    tiny: WorldResult, tiny_folder: Path
) -> None:
    frame = pl.read_csv(tiny_folder / "entities.csv")
    features = tiny.taxonomy.features
    columns = frame.columns
    scalar_at = max(columns.index(c) for c in features.scalar_labels)
    count_at = [columns.index(c) for c in features.count_labels]
    assert min(count_at) == scalar_at + 1
    for c in features.count_labels:
        assert frame[c].dtype == pl.Int64
    assert np.array_equal(
        frame.select(list(features.count_labels)).to_numpy(),
        tiny.taxonomy.instances.counts,
    )
    runtime = load_definition(tiny_folder)
    assert runtime.counts == features.count_labels
    assert runtime.count_values is not None
    assert np.array_equal(runtime.count_values, tiny.taxonomy.instances.counts)
    again = tiny.definition.runtime()
    assert again.counts == runtime.counts
    assert np.array_equal(again.count_values, runtime.count_values)
    assert {k: v for k, v in able_table(runtime).items()}.keys() == able_table(again).keys()
    for label, table in able_table(runtime).items():
        assert np.array_equal(table, able_table(again)[label])


def _loader_inputs(result: WorldResult):
    record, entities, _ = fixture_inputs(result.definition)
    return record, entities, fixture_places(result.definition)


def test_the_loader_checks_the_counts_against_the_parts(tiny: WorldResult) -> None:
    record, entities, places = _loader_inputs(tiny)
    features = tiny.taxonomy.features
    count = features.count_labels[0]
    part = features.rich_parts[0].label
    runtime_definition(record, entities, places, None)
    rows = [dict(r) for r in entities]
    with_part = next(r for r in rows if r[part] == 1)
    with_part[count] = 0
    with pytest.raises(DefinitionError, match="positive exactly with the part"):
        runtime_definition(record, rows, places, None)
    rows = [dict(r) for r in entities]
    without = next(r for r in rows if r[part] == 0)
    without[count] = 2
    with pytest.raises(DefinitionError, match="positive exactly with the part"):
        runtime_definition(record, rows, places, None)
    rows = [dict(r) for r in entities]
    rows[0][count] = -1
    with pytest.raises(DefinitionError, match="non-negative integer"):
        runtime_definition(record, rows, places, None)
    rows = [dict(r) for r in entities]
    rows[0][count] = 1.5
    with pytest.raises(DefinitionError, match="non-negative integer"):
        runtime_definition(record, rows, places, None)
    rows = [{k: v for k, v in r.items() if k != count} for r in entities]
    with pytest.raises(DefinitionError, match=f"no column {count}"):
        runtime_definition(record, rows, places, None)


def _rehashed(record: dict[str, Any]) -> dict[str, Any]:
    """A copy of a record with its identity recomputed, so that the loader's checks after the
    identity check are the ones that fire."""
    copy = json.loads(json.dumps(record))
    copy["rule_set_id"] = rule_set_id(
        copy["symbols"], copy["literals"], copy["rules"], copy["event_types"]
    )
    return copy


def test_the_loader_checks_the_form_of_a_count_threshold(tiny: WorldResult) -> None:
    record, entities, places = _loader_inputs(tiny)
    index = next(
        i for i, lit in enumerate(record["literals"]) if lit["kind"] == COUNT_THRESHOLD_KIND
    )
    broken = json.loads(json.dumps(record))
    broken["literals"][index]["operator"] = ">"
    with pytest.raises(DefinitionError, match="count threshold is >="):
        runtime_definition(_rehashed(broken), entities, places, None)
    broken = json.loads(json.dumps(record))
    broken["literals"][index]["threshold"] = 2.5
    with pytest.raises(DefinitionError, match="positive integer"):
        runtime_definition(_rehashed(broken), entities, places, None)
    broken = json.loads(json.dumps(record))
    broken["literals"][index]["count"] = "SCALARDIM.1"
    with pytest.raises(DefinitionError, match="not a count"):
        runtime_definition(_rehashed(broken), entities, places, None)
    broken = json.loads(json.dumps(record))
    count_symbol = next(s for s in broken["symbols"] if s["kind"] == COUNT_KIND)
    count_symbol["derived"] = True
    with pytest.raises(DefinitionError, match="written as derived"):
        runtime_definition(_rehashed(broken), entities, places, None)


def test_the_views_list_the_counts_after_the_scalars(tiny: WorldResult, tiny_folder: Path) -> None:
    features = tiny.taxonomy.features
    for preset in ("base", "static", "classic"):
        out = tiny_folder / f"{preset}.csv"
        table = pl.read_csv(write_view(tiny_folder, preset, out=out))
        columns = table.columns
        for count in features.count_labels:
            assert count in columns
            assert columns.index(count) > columns.index(features.scalar_labels[-1])
        for prop in features.part_free:
            assert prop.label in columns
        if preset != "base":
            for prop in features.of_type("part_property"):
                assert prop.label in columns


# ---------------------------------------------------------------------------------------------
# The analyses: projections and reachability
# ---------------------------------------------------------------------------------------------


def _brute_force_projection(statics, event_type, unknown: str) -> np.ndarray:
    """Enumerate every free binary setting of the unknown entity, every count value of every
    rich kind of part that any rule or constraint reads (gated by the part), and a grid of
    scalar values that crosses every threshold and every comparison bound, and ask whether some
    setting makes the relation true with each instance on the known side."""
    rules = statics.taxonomy.rules
    features = rules.features
    instances = statics.instances
    constraints = statics.relations.relation(event_type).constraints
    n_free = len(features.free)
    grid = np.array(list(itertools.product((0, 1), repeat=n_free)), dtype=np.uint8).reshape(
        -1, n_free
    )
    count_items = [item for c in constraints for item in c.literals if isinstance(item, RoleCount)]
    read_columns = sorted(
        {t.column for rule in rules.rules for t in rule.count_thresholds}
        | {item.count.column for item in count_items}
    )
    count_grid = np.array(
        list(itertools.product(features.count_values, repeat=len(read_columns))), dtype=np.int64
    ).reshape(-1, len(read_columns))
    rows_free = np.repeat(grid, count_grid.shape[0], axis=0)
    raw_counts = np.zeros((rows_free.shape[0], len(features.rich_parts)), dtype=np.int64)
    for k, column in enumerate(read_columns):
        raw_counts[:, column] = np.tile(count_grid[:, k], grid.shape[0])
    thresholds = sorted({t.threshold for rule in rules.rules for t in rule.thresholds})
    k_scalars = features.scalar_count
    comparisons = [
        item for c in constraints for item in c.literals if hasattr(item, "agent_scalar")
    ]
    cache: dict[tuple, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    out = np.zeros(len(instances), dtype=bool)
    for x in range(len(instances)):
        cuts = set(thresholds)
        for item in comparisons:
            scalar = item.agent_scalar if unknown == "patient" else item.patient_scalar
            known = instances.scalars[x, scalar - 1]
            sign = -1.0 if unknown == "patient" else 1.0
            cuts.add(known + sign * item.low)
            if item.high is not None:
                cuts.add(known + sign * item.high)
        cuts_sorted = sorted(cuts) or [0.0]
        points = tuple(
            [cuts_sorted[0] - 1]
            + cuts_sorted
            + [(a + b) / 2 for a, b in zip(cuts_sorted[:-1], cuts_sorted[1:], strict=True)]
            + [cuts_sorted[-1] + 1]
        )
        if points not in cache:
            scalar_grid = np.array(list(itertools.product(points, repeat=k_scalars)))
            scalar_grid = scalar_grid.reshape(-1, k_scalars)
            all_free = np.repeat(rows_free, scalar_grid.shape[0], axis=0)
            all_counts = np.repeat(raw_counts, scalar_grid.shape[0], axis=0)
            all_scalars = np.tile(scalar_grid, (rows_free.shape[0], 1))
            # a rich kind may be a determined part whose rule reads a count: gate the counts
            # by the parts and compute the rules again until nothing changes (the parts'
            # layers order the dependencies, so the fixed point is reached in a few rounds)
            gated = all_counts
            for _ in range(len(features.rich_parts) + 2):
                other_values = rules.compute(all_free, all_scalars, gated)
                again = all_counts * other_values[:, features.rich_positions].astype(np.int64)
                if np.array_equal(again, gated):
                    break
                gated = again
            else:  # pragma: no cover - the layers bound the rounds
                raise AssertionError("the gated counts did not settle")
            cache[points] = (other_values, all_scalars, gated)
        other_values, other_scalars, other_counts = cache[points]
        m = other_values.shape[0]
        own_values = np.repeat(instances.values[x : x + 1], m, axis=0)
        own_scalars = np.repeat(instances.scalars[x : x + 1], m, axis=0)
        own_counts = np.repeat(instances.counts[x : x + 1], m, axis=0)
        held = np.ones(m, dtype=bool)
        own = (own_values, own_scalars)
        other = (other_values, other_scalars)
        for c in constraints:
            if unknown == "patient":
                held &= c.evaluate(*own, *other, own_counts, other_counts)
            else:
                held &= c.evaluate(*other, *own, other_counts, own_counts)
        out[x] = held.any()
    return out


def test_projections_with_count_literals_match_brute_force(tiny_heavy: WorldResult) -> None:
    statics = tiny_heavy.statics
    projections = statics.projections
    assert projections is not None and statics.relations is not None
    event_types = statics.event_tree.event_types
    assert any(
        isinstance(item, RoleCount)
        for et in event_types
        for c in statics.relations.relation(et).constraints
        for item in c.literals
    )
    for vi, event_type in enumerate(event_types):
        assert np.array_equal(
            projections.agent[:, vi], _brute_force_projection(statics, event_type, "patient")
        ), (event_type.label, "agent")
        assert np.array_equal(
            projections.patient[:, vi], _brute_force_projection(statics, event_type, "agent")
        ), (event_type.label, "patient")
    assert not projections.agent_approximate.any() and not projections.patient_approximate.any()
    assert np.all(projections.actual_agent <= projections.agent)
    assert np.all(projections.actual_patient <= projections.patient)


def test_projections_match_brute_force_when_a_rich_part_is_determined(tmp_path: Path) -> None:
    """A rich kind may be a determined part (WM.E454): a count literal on it is gated by the
    part's rule over the enumerated free features, not by a free bit, and the gate's own count
    thresholds join the enumeration. A small taxonomy makes every one of its four parts rich,
    half of them determined, so that the two seeds' constraints read counts of determined
    parts, and the brute force stays small (nine free features, four counts)."""
    taxonomy = yaml.safe_load(
        (REPO / "data" / "taxonomy" / "tiny_relations.yaml").read_text(encoding="utf-8")
    )
    taxonomy["features"]["property"]["count"] = 6
    taxonomy["features"]["part"] = {
        "count": 4,
        "proportion_determined": 0.5,
        "expected_true_free": 1,
    }
    taxonomy["parts"].update({"rich_kinds": 4, "properties": 1})
    file = tmp_path / "taxonomy.yaml"
    file.write_text(yaml.safe_dump(taxonomy), encoding="utf-8")
    found = False
    for seed in (2, 5):
        world = _world("tiny", FULL_WEIGHT, {"taxonomy": {"config": str(file)}}, seed=seed)
        statics = world.statics
        features = statics.taxonomy.rules.features
        determined = {p.label for p in features.rich_parts if not p.free}
        assert determined, "half of the parts are determined, and every part is rich"
        projections = statics.projections
        assert projections is not None and statics.relations is not None
        event_types = statics.event_tree.event_types
        for vi, event_type in enumerate(event_types):
            constraints = statics.relations.relation(event_type).constraints
            for c in constraints:
                for item in c.literals:
                    if isinstance(item, RoleCount) and item.count.part.label in determined:
                        found = True
            assert np.array_equal(
                projections.agent[:, vi], _brute_force_projection(statics, event_type, "patient")
            ), (seed, event_type.label, "agent")
            assert np.array_equal(
                projections.patient[:, vi], _brute_force_projection(statics, event_type, "agent")
            ), (seed, event_type.label, "patient")
        check_definition(world.definition)
    assert found, "no count literal on a determined part in the two seeds"


def test_the_reachability_analysis_lists_the_count_thresholds(
    tiny: WorldResult, tiny_folder: Path
) -> None:
    reachability = tiny.reachability
    assert reachability is not None
    facts = [f for f in reachability.facts if f.kind == COUNT_FACT]
    keys = {f"{lit['count']}>={lit['threshold']}" for lit in _count_literals(tiny)}
    assert {f.label for f in facts} == keys and keys
    counts = tiny.taxonomy.instances.counts
    labels = tiny.taxonomy.features.count_labels
    for fact in facts:
        count, k = fact.label.split(">=")
        column = counts[:, labels.index(count)] >= int(k)
        assert fact.can_true == bool(column.any()) and fact.can_false == bool((~column).any())
        assert fact.depth_true in (0, None) and fact.depth_false in (0, None)
        assert (fact.depth_true == 0) == fact.can_true
    frame = pl.read_csv(tiny_folder / "derived" / "reachability.csv")
    rows = frame.filter(pl.col("kind") == COUNT_FACT)
    assert set(rows["fact"].to_list()) == keys
    assert tiny.stats["reachability"]["by_kind"][COUNT_FACT] == len(keys)
    assert "parts" in yaml.safe_load((tiny_folder / "world_stats.yaml").read_text())
