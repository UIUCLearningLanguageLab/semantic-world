"""Shared helpers for the world package's tests.

Since stage c4a ``data/world/tiny.yaml`` carries the phase (c) settings (Jon's ruling WM.63):
two pair fluents between entities, a location fluent, the density band of the place
requirements, and the habitat strength 2. The tests of the earlier stages (the Boolean and
numeric dynamics, the conditional effects, the episodes, the places of stage c1) are about the
world without them, so they define the tiny world with the phase (c) settings put back to the
values they had before stage c4a (``PHASE_C_OFF``), which is the tiny world of stage c3b, and
the tests of stages c2b and c3b run on ``tiny.yaml`` as it is. Since stage d7b ``tiny.yaml``
carries the phase (d) settings too (WM.161, WM.162), and the same helpers put them back
(``PHASE_D_OFF``), so that those tests keep their world; the tests of phase (d) run on
``tiny.yaml`` as it is.
"""

from __future__ import annotations

import copy
import dataclasses
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from semantic_world.figures import taxonomy_without_parts
from semantic_world.world.carry import carrying_fluents, scope_of
from semantic_world.world.config import Config, config_from_mapping
from semantic_world.world.definition import RuntimeDefinition
from semantic_world.world.links import draw_pairs_under_links
from semantic_world.world.pair_fluents import draw_initial_pairs
from semantic_world.world.runtime import State, link_relations, link_violations_of

DATA = Path("data/world")
PHASE_C_OFF: dict[str, Any] = {
    "pair_fluents": {"count": 0, "locations": 0},
    "places": {"habitat_strength": 1},
    "place_event_types": {"density": None},
}
"""The phase (c) settings of ``tiny.yaml`` and ``default.yaml`` put back to their values before
stage c4a: no pair fluent and no location fluent, the habitat strength 1, and no density band of
the place requirements."""
PHASE_D_OFF: dict[str, Any] = {
    "places": {"space": None},
    "place_event_types": {"vertical_rules": 0, "act_rules": 0},
    "event_types": {
        "preconditions": {"computed_share": 0},
        "effects": {"computed_share": 0},
    },
    "pair_fluents": {
        "backward_functional_rate": 0,
        "with_share": 0,
        "links": {"scope_share": 0, "inclusions": 0, "exclusions": 0},
        "carry": {"conditional_share": 0, "conditional_rules": 0},
        "acyclic_share": 0,
        "literal_kinds": {"pair": 0.6, "same": 0.1, "some": 0.3, "partners": 0.05, "chain": 0},
        "chain_rules": 0,
    },
    "analysis": {"reachability": "symbol"},
    "parts": {
        "requirement_rules": 0,
        "requirement_weights": {"part_property": 0, "count": 0},
        "attachment": 0,
        "arrangement_rules": 0,
        "arrangement_preconditions": 0,
    },
}
"""The phase (d) settings of ``tiny.yaml`` and ``default.yaml`` put back to their values before
stage d7b (the code's defaults until then, WM.63's pattern): no places in space, no computed
literal, no link, no carry draw, no acyclic draw, no chain kind or quota, the analysis by
symbol, and nothing of the parts in the dynamics; ``mapping_before_phase_c`` also swaps the
taxonomy for its copy without the parts block."""


def deep_update(data: dict[str, Any], changes: dict[str, Any]) -> dict[str, Any]:
    """``data`` with ``changes`` merged in, mapping by mapping; returns ``data``."""
    for key, value in changes.items():
        if isinstance(value, dict) and isinstance(data.get(key), dict):
            deep_update(data[key], value)
        else:
            data[key] = copy.deepcopy(value)
    return data


def mapping_phase_d_off(name: str = "tiny", **overrides: Any) -> dict[str, Any]:
    """The mapping of ``data/world/<name>.yaml`` with the phase (d) settings off
    (``PHASE_D_OFF``) and the taxonomy without its parts block (a copy with ``rich_kinds`` 0,
    byte-identical to the taxonomy before stage d5), and ``overrides`` merged in after them,
    block by block: the world of the tag ``pre-d7``, identity for identity (the snapshot's
    baseline ``phase_d_off``)."""
    data = yaml.safe_load((DATA / f"{name}.yaml").read_text(encoding="utf-8"))
    deep_update(data, PHASE_D_OFF)
    data["taxonomy"] = {
        **data["taxonomy"],
        "config": taxonomy_without_parts(data["taxonomy"]["config"]),
    }
    return deep_update(data, overrides)


def mapping_before_phase_c(name: str = "tiny", **overrides: Any) -> dict[str, Any]:
    """The mapping of ``data/world/<name>.yaml`` with the phase (c) settings off
    (``PHASE_C_OFF``), and since stage d7b the phase (d) settings too (``mapping_phase_d_off``),
    and ``overrides`` merged in after them, block by block: the world of stage c3b, identity
    for identity."""
    data = mapping_phase_d_off(name)
    deep_update(data, PHASE_C_OFF)
    return deep_update(data, overrides)


def random_state(definition: RuntimeDefinition, rng: np.random.Generator) -> State:
    """A random state that obeys the links and the carry profiles: Boolean fluents at 0 or 1,
    numeric fluents uniform in their ranges, every entity at a place drawn uniformly, the
    unlinked pair fluents drawn by the initial-pair procedure at a rate from ``[0, 0.3, 0.6]``,
    and the linked ones under the links at the same rates (the carrying ones acyclic)."""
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
    assert carried_violations(definition, state) == []
    return state


def carried_violations(definition: RuntimeDefinition, state: State) -> list[tuple]:
    """Every carried entity that is not at its carrier's place: the invariant of stage d3b."""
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


def config_before_phase_c(name: str = "tiny", seed: int | None = None, **overrides: Any) -> Config:
    """The configuration of ``data/world/<name>.yaml`` with the phase (c) settings off: for
    ``tiny``, the tiny world of stage c3b."""
    return config_from_mapping(
        mapping_before_phase_c(name, **overrides), source=str(DATA / f"{name}.yaml"), seed=seed
    )
