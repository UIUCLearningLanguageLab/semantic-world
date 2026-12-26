"""The achievability of a derived fluent's value from the reachability analysis (stage d7 of
phase (d), Jon's ruling WM.147 on stage d5b's question 4).

What the tests check, as properties: an explicit precondition on a derived fluent at a value
that no entity has at the start but that events make true loads, where before stage d7 the
generator refused it as not achievable; the same precondition is still refused when no effect
can make the value true; the values the analysis finds include every value present at the
start; the analysis changes no world of the staged runs whose quotas and explicit entries read
no such value (the assembly world keeps its identity); and the arrangement quota may draw a
value that the start lacks.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from semantic_world.taxonomy.config import ConfigError
from semantic_world.world.config import config_from_mapping, load_config
from semantic_world.world.fluents import derived_initial_values
from semantic_world.world.generate import WorldResult, define

DATA = Path("data/world")


def _mapping(name: str) -> dict[str, Any]:
    return yaml.safe_load((DATA / f"{name}.yaml").read_text(encoding="utf-8"))


def _deep_update(data: dict[str, Any], changes: dict[str, Any]) -> dict[str, Any]:
    for key, value in changes.items():
        if isinstance(value, dict) and isinstance(data.get(key), dict):
            _deep_update(data[key], value)
        else:
            data[key] = value
    return data


def _file_world(tmp_path: Path, data: dict[str, Any], **more: Any) -> WorldResult:
    """``tiny_assembly`` with the event file replaced by ``data``."""
    path = tmp_path / "events.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    world = _mapping("tiny_assembly")
    world["event_types"]["event_file"] = str(path)
    _deep_update(world, more)
    return define(config_from_mapping(world, source=str(DATA / "tiny_assembly.yaml")))


# An event file whose derived fluent BOOLFL.4 reads SOME.PAIRFL.1 of an entity, where PAIRFL.1
# holds for no pair at the start (rate 0) and the attach adds it: no entity starts with
# BOOLFL.4, and the use's precondition on it is achievable by the analysis alone.
NEVER_AT_THE_START: dict[str, Any] = {
    "pair_fluents": {
        "PAIRFL.1": {
            "symmetry": "asymmetric",
            "functional": True,
            "initial_rate": 0.0,
            "attachment": True,
            "carry": {"mode": "always", "carrier": "second"},
        }
    },
    "links": {"LINK.1": {"kind": "scope", "first": "PAIRFL.1", "second": "PAIRFL.2"}},
    "fluents": {
        "BOOLFL.1": {"initial_rate": 0.5},
        "BOOLFL.4": {"rule": "SOMEOF.PAIRFL.1.WITH.PROPERTY.1 AND BOOLFL.1"},
    },
    "event_types": {
        "EVENTTYPE2.1.1": {
            "requirement": "TRUE",
            "precondition": "TRUE",
            "effects": ["PAIRFL.1(patient, agent) := 1"],
        },
        "EVENTTYPE2.1.2": {
            "requirement": "TRUE",
            "precondition": "PAIRFL.1(patient, agent)",
            "effects": ["PAIRFL.1(patient, agent) := 0"],
        },
        "EVENTTYPE1.1": {
            "requirement": "TRUE",
            "precondition": "agent.BOOLFL.4",
            "effects": ["agent.BOOLFL.1 := 0"],
        },
    },
}


def _derived_initial(result: WorldResult) -> dict[str, Any]:
    return derived_initial_values(
        result.fluents, result.taxonomy, result.numeric, result.pair_fluents, result.places
    )


def test_a_precondition_on_a_derived_value_that_events_make_true_loads(tmp_path: Path) -> None:
    result = _file_world(tmp_path, NEVER_AT_THE_START)
    column = _derived_initial(result)["BOOLFL.4"]
    assert not column.any(), "the test needs a derived fluent that no entity starts with"
    use = result.event_types.event_type("EVENTTYPE1.1")
    assert any(lit.text == "agent.BOOLFL.4" for lit in use.precondition)
    assert ("BOOLFL.4", True) in result.event_types.derived_achievable
    assert result.event_types.stats["derived_values_from_analysis"] >= 1


def test_a_precondition_on_a_derived_value_nothing_makes_true_is_refused(tmp_path: Path) -> None:
    # without the attach no effect adds PAIRFL.1, so SOMEOF.PAIRFL.1.WITH.PROPERTY.1 and with
    # it BOOLFL.4 can never hold: the generator refuses the use's precondition as before
    # (the pair fluent is a plain one here, so that the quota parts.attachment, which would
    # add an attach of its own, is off with the other quotas, and no drawn effect writes pairs)
    data = yaml.safe_load(yaml.safe_dump(NEVER_AT_THE_START))
    del data["event_types"]["EVENTTYPE2.1.1"]
    del data["event_types"]["EVENTTYPE2.1.2"]
    del data["links"]
    data["pair_fluents"]["PAIRFL.1"] = {
        "symmetry": "asymmetric",
        "functional": True,
        "initial_rate": 0.0,
    }
    with pytest.raises(ConfigError, match="not achievable"):
        _file_world(
            tmp_path,
            data,
            event_types={"effects": {"pair_share": 0}},
            parts={"attachment": 0, "arrangement_rules": 0, "arrangement_preconditions": 0},
        )


def test_the_analysis_finds_every_value_present_at_the_start(tmp_path: Path) -> None:
    result = _file_world(tmp_path, NEVER_AT_THE_START)
    found = result.event_types.derived_achievable
    present = {
        (label, bool(v))
        for label, column in _derived_initial(result).items()
        for v in set(column.tolist())
    }
    assert present <= found
    assert found >= {("BOOLFL.4", True), ("BOOLFL.4", False)}


def test_the_assembly_world_keeps_its_identity() -> None:
    # the assembly example's attachment holds at the rate 0.2, so every value its quota and its
    # explicit entries read is present at the start: the analysis adds nothing, and the world
    # of the stage d5b follow-up is byte for byte the world of stage d7
    result = define(load_config(DATA / "tiny_assembly.yaml"))
    assert result.event_types.stats["derived_values_from_analysis"] == 0


@pytest.mark.parametrize("name", ["tiny", pytest.param("default", marks=pytest.mark.slow)])
def test_one_notion_of_achievability_holds_for_every_drawn_literal(name: str) -> None:
    """Jon's ruling WM.164 (stage d7b): every draw reads one notion of achievability, the
    effects' values and the derived values the reachability analysis finds. So every Boolean
    literal of a precondition or a condition of the world's event types names a value among
    them, and a literal on a value that no effect produces and no entity starts with is one
    the analysis found (``derived_values_from_analysis`` counts those values)."""
    result = define(load_config(DATA / f"{name}.yaml"))
    event_types = result.event_types
    effects = [e for et in event_types.event_types for e in et.effects] + [
        e
        for et in (result.places.event_types if result.places is not None else ())
        for e in et.effects
    ]
    produced = {(e.fluent, e.value) for e in effects if e.boolean}
    derived_initial = _derived_initial(result)
    initial = {
        (f.label, bool(v))
        for i, f in enumerate(result.fluents.base)
        for v in set(result.fluents.initial_values[:, i].tolist())
    } | {(label, bool(v)) for label, col in derived_initial.items() for v in set(col.tolist())}
    by_analysis = set(event_types.derived_achievable)
    fluents = {f.label for f in result.fluents.fluents}
    literals = [
        lit
        for et in event_types.event_types
        for lit in list(et.precondition) + [c for e in et.effects for c in e.condition]
        if getattr(lit, "symbol", None) in fluents and lit.value is not None
    ]
    assert literals
    outside = {(lit.symbol, lit.value) for lit in literals} - produced - initial
    assert outside <= by_analysis
    assert event_types.stats["derived_values_from_analysis"] >= len(outside)
