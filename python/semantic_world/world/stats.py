"""``world_stats.yaml`` (``docs/specs/WORLD_AND_LANGUAGE.md``, "World statistics").

This stage reports the structural statistics: counts of fluents, event types, precondition
literals, and effects by kind and role, with the conditional effects and their literals (stage
b1); the effects, literals, and conditions dropped or redrawn by the fix-ups; the enabling graph
(an edge from A to B when an effect of A produces a value that a precondition literal of B
requires), its edge count and longest chain; and the absorbing fluents. The episode statistics
come from 1,000 episodes of the default policy on the ``world:stats`` stream: for each event
type, the share of steps at which it had a legal binding among the participants and the share at
which it occurred; the mean number of changes per event; the share of quiescent episodes; the
number of times each event type's preconditions were redrawn because it was never legal
(``precondition_redraws``); and, for each event type still never legal, why: ``never_able`` (no
entity, or no ordered pair, meets its requirement) or
``preconditions`` (its preconditions were never met in the episodes, after the redraws).
The ``relations`` block reports what the taxonomy's ``summary.yaml`` reported about the
two-place event types before stage a5b: the counts of event-type features, categories, event
types, and constraints, the constraints by family, the share of approximate projections, whether
the relation proportions were estimated from a sample of pairs, the event types with fewer sampled
pairs than requested, and the event types the generator could not bring inside the density range
(stage a6, Jon's ruling 6 on the a5b questions). It is null in a world without two-place event
types. The ``pair_fluents`` block (stage c2b of ``docs/specs/WORLD_PHASE_C.md``, "World
statistics") reports the pair fluents by profile, their initial rates and initial pairs, the
pair literals of preconditions by kind, role, polarity, and kind of event type, the compiled
literals by origin, the pair effects by value, the pair condition literals, the derived rules
that read a pair literal, the pair draws and redraws, and the episodes' pair changes per event;
it is written only when the world has pair fluents, so that the statistics of every other world
are as before. In a world with location fluents (stage c3b) the ``places`` block gains the place
event types by kind, the counts of the drawn dynamics, and the concentration of habitats; the
``pair_fluents`` block counts the location fluents apart and the place event types' literals
and effects; and the episodes report the move share, the act share, and the two-place share
counting the place event types apart; every such key is written only with location fluents.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

from semantic_world.world.carry import carry_stats
from semantic_world.world.computed import FORMS, ComputedFact
from semantic_world.world.dynamics import (
    ADJACENT_ORIGIN,
    COMPUTED_CHAIN,
    COMPUTED_KINDS,
    SPACE_ORIGINS,
    VERTICAL_ORIGIN,
    PairLiteral,
)
from semantic_world.world.errors import WorldError
from semantic_world.world.event_types import EventTypes
from semantic_world.world.fluents import Fluents
from semantic_world.world.history import History
from semantic_world.world.links import Links
from semantic_world.world.numeric import NumericFluents
from semantic_world.world.pair_fluents import PairFluents
from semantic_world.world.place_dynamics import (
    PLACE_COMPUTED_STATS,
    PLACE_CONDITION_STATS,
    PLACE_SPACE_STATS,
    vertical_scalars,
)
from semantic_world.world.places import Places, places_stats
from semantic_world.world.planning_graph import Reachability
from semantic_world.world.roles import roles_summary

if TYPE_CHECKING:
    from semantic_world.world.statics import StaticWorld


def _produces(effect) -> tuple[str, Any]:
    """What an effect produces, as a precondition literal would require it: ``(fluent, value)``
    for a Boolean effect, ``(fluent, True)`` for a numeric effect that adds (it can bring a
    value above a threshold) and ``(fluent, False)`` for one that subtracts."""
    if effect.numeric:
        return (effect.fluent, effect.amount > 0)
    return (effect.fluent, effect.value)


def enabling_edges(event_types: EventTypes) -> list[tuple[str, str]]:
    """Every edge (A, B) of the enabling graph over the event types that can occur."""
    leaves = event_types.leaves
    produced = {et.label: {_produces(e) for e in et.effects} for et in leaves}
    edges = []
    for a in leaves:
        for b in leaves:
            if any((lit.fluent, lit.value) in produced[a.label] for lit in b.precondition):
                edges.append((a.label, b.label))
    return edges


def longest_chain(nodes: list[str], edges: list[tuple[str, str]]) -> int:
    """The longest path (in edges) through the graph's strongly connected components, with a
    component of several nodes counting as one step; a cyclic graph therefore reports a finite
    length."""
    successors: dict[str, set[str]] = {n: set() for n in nodes}
    for a, b in edges:
        successors[a].add(b)
    index: dict[str, int] = {}
    low: dict[str, int] = {}
    on_stack: set[str] = set()
    stack: list[str] = []
    component: dict[str, int] = {}
    counter = [0]
    components = [0]

    def connect(v: str) -> None:
        index[v] = low[v] = counter[0]
        counter[0] += 1
        stack.append(v)
        on_stack.add(v)
        for w in sorted(successors[v]):
            if w not in index:
                connect(w)
                low[v] = min(low[v], low[w])
            elif w in on_stack:
                low[v] = min(low[v], index[w])
        if low[v] == index[v]:
            while True:
                w = stack.pop()
                on_stack.discard(w)
                component[w] = components[0]
                if w == v:
                    break
            components[0] += 1

    for node in nodes:
        if node not in index:
            connect(node)
    dag: dict[int, set[int]] = {c: set() for c in range(components[0])}
    for a, b in edges:
        if component[a] != component[b]:
            dag[component[a]].add(component[b])
    memo: dict[int, int] = {}

    def depth(c: int) -> int:
        if c not in memo:
            memo[c] = max((1 + depth(d) for d in dag[c]), default=0)
        return memo[c]

    return max((depth(c) for c in dag), default=0)


def absorbing_fluents(event_types: EventTypes, fluents: Fluents) -> list[str]:
    """Base fluents that some effect sets to one value and no effect sets back."""
    set_to: dict[str, set[bool]] = {f.label: set() for f in fluents.base}
    for et in event_types.leaves:
        for effect in et.effects:
            if effect.boolean:
                set_to[effect.fluent].add(effect.value)
    return [label for label, values in set_to.items() if len(values) == 1]


def _longest_chain(histories: Sequence[History], fluent: str) -> int:
    """The length in pairs of the longest chain of an acyclic pair fluent at any time point of
    the histories (stage d6): each history's pair set is replayed from its initial pairs
    through its pair changes, and the longest path is found after every step."""
    longest = 0
    for history in histories:
        held = {(a, b) for f, a, b in history.initial_pairs or () if f == fluent}
        longest = max(longest, _longest_path(held, fluent))
        for step in history.steps:
            for event in step.events:
                for change in event.changes:
                    if not change.pair or change.pair_fluent != fluent:
                        continue
                    if change.to:
                        held.add((change.first, change.second))
                    else:
                        held.discard((change.first, change.second))
            longest = max(longest, _longest_path(held, fluent))
    return longest


def _longest_path(held: set[tuple[str, str]], fluent: str) -> int:
    """The longest path, in pairs, through a set of ordered pairs without a loop."""
    out: dict[str, list[str]] = {}
    for a, b in held:
        out.setdefault(a, []).append(b)
    memo: dict[str, int] = {}

    def depth(node: str, path: frozenset[str]) -> int:
        if node in memo:
            return memo[node]
        if node in path:
            raise WorldError(f"{fluent} is acyclic, but a history holds a loop through {node}")
        best = 0
        for nxt in out.get(node, ()):
            best = max(best, 1 + depth(nxt, path | {node}))
        memo[node] = best
        return best

    return max((depth(a, frozenset()) for a in out), default=0)


def episode_stats(
    histories: Sequence[History],
    event_types: Sequence[str],
    redraws: Mapping[str, int] | None = None,
    never_able: Sequence[str] = (),
    place_kinds: Mapping[str, str | None] | None = None,
    links_present: bool = False,
    carrying_present: bool = False,
    move_space: Mapping[str, tuple[str, ...]] | None = None,
    requirement_redraws: Mapping[str, int] | None = None,
    feature_redraws: Mapping[str, int] | None = None,
    acyclic_fluents: Sequence[str] = (),
) -> dict[str, Any]:
    """The statistics of a set of histories with legal counts recorded: per event type, the share
    of steps with a legal binding and the share at which it occurred; the mean number of changes
    per event; the share of quiescent episodes; the precondition redraws; and the event types
    never legal, each with its reason. With ``place_kinds`` (the kind, ``move`` or ``act``, of
    every performable place event type; stage c3b, given only in a world with location
    fluents) also the share of events that are moves (``move_share``), the share that are acts
    (``act_share``), and the two-place share counting the place event types apart
    (``two_place_share_entities``: the share of events of two-place event types between
    entities), beside ``two_place_share``, which counts every event with a patient. With
    ``links_present`` (stage d3a) also the pairs the automatic endings of the moves ended per
    move (``ending_changes_per_move``) and the pair changes by cause; with ``carrying_present``
    (stage d3b) also the carried changes of place per move (``carried_changes_per_move``), the
    share of moves that carried someone (``moves_carrying_share``), and (the stage d11b
    follow-up, WM.225) ``blocked_by_carrier``, how often the carry literal blocked a move,
    which ``world_stats`` moves into the ``carry`` block. With ``move_space``
    (stage d4: for each move, which of ``adjacent``, ``up``, and ``down`` its space literals
    require) also the ``space`` block: the moves that went to a neighbor, up, and down, as
    counts and as shares of the moves. With ``acyclic_fluents`` (stage d6: the labels of the
    acyclic pair fluents) also ``longest_chain``, the length in pairs of the longest chain of
    each at any time point of the histories, replayed from their initial pairs and pair
    changes."""
    steps = [step for history in histories for step in history.steps]
    total = len(steps)
    legal_steps = dict.fromkeys(event_types, 0)
    occurred_steps = dict.fromkeys(event_types, 0)
    for step in steps:
        for label, count in (step.legal or {}).items():
            if count:
                legal_steps[label] += 1
        for label in {e.type for e in step.events}:
            occurred_steps[label] += 1
    events = [e for step in steps for e in step.events]
    changes = sum(1 for e in events for c in e.changes if not c.numeric and not c.pair)
    numeric_changes = sum(1 for e in events for c in e.changes if c.numeric)
    pair_changes = sum(1 for e in events for c in e.changes if c.pair)
    drift_changes = sum(len(step.drift) for step in steps)
    never = [label for label in event_types if legal_steps[label] == 0]
    quiescent = sum(1 for h in histories if h.quiescent)
    reasons = {label: "never_able" if label in never_able else "preconditions" for label in never}
    # the pair changes per event (stage c2b), only in a world with pair fluents, whose
    # histories list their initial pairs
    pairs = (
        {"pair_changes_per_event": round(pair_changes / len(events), 6) if events else 0.0}
        if any(h.initial_pairs is not None for h in histories)
        else {}
    )
    # the automatic endings and the compiled deletes (stage d3a), by their cause, per event,
    # written only in a world with links (where some change carries a cause)
    caused: dict[str, int] = {}
    for e in events:
        for c in e.changes:
            if c.pair and c.cause is not None:
                caused[c.cause] = caused.get(c.cause, 0) + 1
    if acyclic_fluents:
        pairs["longest_chain"] = {
            fluent: _longest_chain(histories, fluent) for fluent in acyclic_fluents
        }
    if links_present:
        moves = sum(
            1 for e in events if place_kinds is not None and place_kinds.get(e.type) == "move"
        )
        pairs["ending_changes_per_move"] = (
            round(caused.get("scope", 0) / moves, 6) if moves else 0.0
        )
        pairs["caused_pair_changes"] = dict(sorted(caused.items()))
        if carrying_present:
            # a carried change of place is one add with the cause carried (its delete goes with
            # it); a move carried someone when some change of its has the cause
            carried_adds = sum(
                1 for e in events for c in e.changes if c.pair and c.cause == "carried" and c.to
            )
            carrying_moves = sum(
                1
                for e in events
                if place_kinds is not None
                and place_kinds.get(e.type) == "move"
                and any(c.pair and c.cause == "carried" for c in e.changes)
            )
            pairs["carried_changes_per_move"] = round(carried_adds / moves, 6) if moves else 0.0
            pairs["moves_carrying_share"] = round(carrying_moves / moves, 6) if moves else 0.0
            # how often the carry literal blocks a move (the stage d11b follow-up, Jon's ruling
            # WM.225): over the bindings of the moves with a carry literal whose requirement
            # held at a step, the share the carry literal failed for, and the share it alone
            # failed for; ``world_stats`` moves the block into the ``carry`` block
            blocks = [step.carrier_blocks for step in steps if step.carrier_blocks is not None]
            bindings = sum(b["bindings"] for b in blocks)
            blocked = sum(b["blocked"] for b in blocks)
            blocked_only = sum(b["blocked_only"] for b in blocks)
            pairs["blocked_by_carrier"] = {
                "bindings": bindings,
                "blocked": blocked,
                "blocked_only": blocked_only,
                "blocked_share": _share(blocked, bindings),
                "blocked_only_share": _share(blocked_only, bindings),
            }
    shares: dict[str, Any] = {}
    if place_kinds is not None:
        moves = sum(1 for e in events if place_kinds.get(e.type) == "move")
        acts = sum(1 for e in events if place_kinds.get(e.type) == "act")
        between = sum(1 for e in events if e.patient is not None and e.type not in place_kinds)
        shares = {
            "move_share": _share(moves, len(events)),
            "act_share": _share(acts, len(events)),
            "two_place_share_entities": _share(between, len(events)),
        }
        if move_space is not None:
            counts = {
                kind: sum(1 for e in events if kind in move_space.get(e.type, ()))
                for kind in ("adjacent", "up", "down")
            }
            shares["space"] = {
                "moves": moves,
                "moves_to_neighbors": counts["adjacent"],
                "moves_up": counts["up"],
                "moves_down": counts["down"],
                "moves_to_neighbors_share": _share(counts["adjacent"], moves),
                "moves_up_share": _share(counts["up"], moves),
                "moves_down_share": _share(counts["down"], moves),
            }
    return {
        "count": len(histories),
        "steps": total,
        "events": len(events),
        "legal_share": {
            label: round(legal_steps[label] / total, 6) if total else 0.0 for label in event_types
        },
        "occurrence_share": {
            label: round(occurred_steps[label] / total, 6) if total else 0.0
            for label in event_types
        },
        "mean_changes_per_event": round(changes / len(events), 6) if events else 0.0,
        "numeric_changes_per_event": round(numeric_changes / len(events), 6) if events else 0.0,
        "drift_changes_per_step": round(drift_changes / total, 6) if total else 0.0,
        "quiescent_share": round(quiescent / len(histories), 6) if histories else 0.0,
        "two_place_share": round(sum(1 for e in events if e.patient is not None) / len(events), 6)
        if events
        else 0.0,
        **shares,
        **pairs,
        "precondition_redraws": dict(redraws or {}),
        **({"requirement_redraws": dict(requirement_redraws)} if requirement_redraws else {}),
        **({"feature_redraws": dict(feature_redraws)} if feature_redraws else {}),
        "never_legal": reasons,
        "warnings": [
            f"{label} was never legal in any episode ({reason})"
            for label, reason in reasons.items()
        ],
    }


def move_directions(precondition: Sequence[Any]) -> tuple[str, ...]:
    """Which directions a move's space literals require (stage d4): ``adjacent`` for the
    neighbor literal, ``up`` for a vertical literal over ``LOWER`` (the mover's place lower
    than the target), ``down`` for one over ``HIGHER``."""
    found: list[str] = []
    for lit in precondition:
        if not isinstance(lit, PairLiteral) or lit.origin not in SPACE_ORIGINS:
            continue
        if lit.origin == ADJACENT_ORIGIN:
            found.append("adjacent")
        elif lit.fact is not None and ".LOWER." in lit.fact:
            found.append("up")
        else:
            found.append("down")
    return tuple(found)


def space_stats(
    places: Places | None,
    pair_fluents: PairFluents | None,
    episodes: Mapping[str, Any] | None,
    event_types: EventTypes | None = None,
) -> dict[str, Any] | None:
    """The ``space`` block of ``world_stats.yaml`` (stage d4, WM.83, WM.98), or None without
    coordinates: the dimensions and the coordinate labels, the distance in effect and its
    setting, the adjacency degree of each place with its mean, the components and the islands
    (places without a neighbor), the expected distance between two places of one leaf
    category and between two places of different superordinates from the configured spreads
    beside the means of the drawn coordinates, the moves with a neighbor literal and with a
    vertical literal (up and down, and by scalar), the draws (``PLACE_SPACE_STATS``), the
    two-place event types that require ``PARTNERS.PAIRFL.loc.PLACERELATION.ADJACENT`` (the quota and
    the ``partners`` kind together), and from the statistics episodes the moves to neighbors, up,
    and down."""
    if places is None or places.space is None:
        return None
    from semantic_world.world.space import expected_distances, mean_distances

    space = places.space
    degrees = space.degrees
    labels = places.labels
    moves = [et for et in places.moves if et.performable]
    adjacent = [
        et.label
        for et in moves
        if any(isinstance(x, PairLiteral) and x.origin == ADJACENT_ORIGIN for x in et.precondition)
    ]
    vertical: dict[str, dict[str, Any]] = {}
    for et in moves:
        for lit in et.precondition:
            if isinstance(lit, PairLiteral) and lit.origin == VERTICAL_ORIGIN and lit.fact:
                up = ".LOWER." in lit.fact
                scalar = lit.fact.split(".LOWER." if up else ".HIGHER.")[1]
                vertical[et.label] = {"direction": "up" if up else "down", "scalar": scalar}
    by_scalar: dict[str, int] = {}
    for entry in vertical.values():
        by_scalar[entry["scalar"]] = by_scalar.get(entry["scalar"], 0) + 1
    expected = expected_distances(places.taxonomy, space.config)
    observed = mean_distances(space, places.taxonomy)
    block: dict[str, Any] = {
        "dimensions": space.dimensions,
        "coordinates": list(space.labels),
        "distance": space.distance,
        "distance_setting": space.config.distance,
        "category_spread": space.config.category_spread,
        "place_spread": space.config.place_spread,
        "degrees": {label: int(d) for label, d in zip(labels, degrees, strict=True)},
        "mean_degree": round(float(degrees.mean()), 6) if len(degrees) else 0.0,
        "components": len(space.components),
        "connected": space.connected,
        "islands": [labels[i] for i in space.islands],
        "expected_distance": {k: round(v, 6) for k, v in expected.items()},
        "mean_distance": {k: (round(v, 6) if v == v else None) for k, v in observed.items()},
        "vertical_scalars": list(vertical_scalars(places)),
        "moves": len(moves),
        "moves_to_neighbors": len(adjacent),
        "moves_to_neighbors_labels": adjacent,
        "moves_vertical": len(vertical),
        "moves_up": sum(1 for v in vertical.values() if v["direction"] == "up"),
        "moves_down": sum(1 for v in vertical.values() if v["direction"] == "down"),
        "moves_vertical_by_scalar": dict(sorted(by_scalar.items())),
        "moves_vertical_labels": vertical,
        "draws": {k: places.dynamics_stats.get(k, 0) for k in PLACE_SPACE_STATS},
    }
    if event_types is not None:
        requiring = [
            et.label
            for et in event_types.leaves
            if et.arity == 2
            and any(
                isinstance(x, PairLiteral)
                and x.computed
                and x.fact is not None
                and x.fact.startswith("PARTNERS.")
                and x.fact.endswith(".PLACERELATION.ADJACENT")
                for x in et.precondition
            )
        ]
        block["two_place_requiring_adjacent"] = len(requiring)
        block["two_place_requiring_adjacent_labels"] = requiring
        block["adjacent_rules_added"] = len(event_types.adjacent_quota)
        block["adjacent_rules_short"] = event_types.pair_stats.get("adjacent_rules_short", 0)
    if episodes is not None and isinstance(episodes.get("space"), dict):
        block["episodes"] = dict(episodes["space"])
    return block


def relation_stats(statics: StaticWorld) -> dict[str, Any] | None:
    """The ``relations`` block of ``world_stats.yaml``, or None without two-place event types."""
    relations, projections, stats = statics.relations, statics.projections, statics.relation_stats
    if relations is None or projections is None or stats is None or statics.event_tree is None:
        return None
    families: dict[str, int] = {}
    for constraint in relations.constraints:
        families[constraint.family] = families.get(constraint.family, 0) + 1
    approximate = int(projections.agent_approximate.sum() + projections.patient_approximate.sum())
    total = 2 * len(projections.event_type_labels)
    block: dict[str, Any] = {
        "event_type_features": len(statics.event_tree.features),
        "event_type_categories": len(statics.event_tree.categories)
        - len(statics.event_tree.event_types),
        "event_types": len(statics.event_tree.event_types),
        "constraints": len(relations.constraints),
        "constraint_families": families,
        "approximate_projections": round(approximate / total, 6) if total else 0.0,
        "proportions_estimated": stats.estimated,
        "pairs_short": {label: dict(short) for label, short in stats.pairs_short.items()},
    }
    if relations.event_type_density is not None:
        block["outside_density"] = len(relations.outside_range)
        block["outside_density_labels"] = list(relations.outside_range)
        # the categories whose every event type had leaf-pair density 0 after the tuner and
        # whose defining constraints were drawn again (WM.135), with the rounds and the event
        # types alive after
        block["category_redraws"] = len(relations.category_redraws)
        block["category_redraw_records"] = [
            {key: (list(value) if isinstance(value, list) else value) for key, value in r.items()}
            for r in relations.category_redraws
        ]
    return block


def _share(count: int, total: int) -> float:
    return round(count / total, 6) if total else 0.0


def numeric_stats(
    numeric: NumericFluents | None, event_types: EventTypes, fluents: Fluents
) -> dict[str, Any]:
    """The ``numeric_fluents`` block of ``world_stats.yaml`` (stage b2): the fluents with their
    ranges, initial distributions, and drifts; the numeric effects, precondition literals, and
    condition literals by kind of event type and role; and the derived Boolean rules that read a
    numeric threshold."""
    leaves = event_types.leaves
    effects = {
        "total": 0,
        "add": 0,
        "subtract": 0,
        "one_place": 0,
        "two_place": 0,
        "agent": 0,
        "patient": 0,
    }
    literals = {
        "total": 0,
        "above": 0,
        "at_or_below": 0,
        "one_place": 0,
        "two_place": 0,
        "agent": 0,
        "patient": 0,
    }
    conditions = {"total": 0, "above": 0, "at_or_below": 0, "agent": 0, "patient": 0}
    for et in leaves:
        kind = "one_place" if et.arity == 1 else "two_place"
        for effect in et.effects:
            if effect.numeric:
                effects["total"] += 1
                effects["add" if effect.amount > 0 else "subtract"] += 1
                effects[kind] += 1
                effects[effect.role] += 1
            for lit in effect.condition:
                if lit.numeric:
                    conditions["total"] += 1
                    conditions["above" if lit.value else "at_or_below"] += 1
                    conditions[lit.role] += 1
        for lit in et.precondition:
            if lit.numeric:
                literals["total"] += 1
                literals["above" if lit.value else "at_or_below"] += 1
                literals[kind] += 1
                literals[lit.role] += 1
    rules_reading = sum(1 for rule in fluents.rules if rule.numeric_thresholds)
    fluent_rows = {}
    if numeric is not None:
        for f in numeric.fluents:
            fluent_rows[f.label] = {
                "range": [f.low, f.high],
                "initial": f.initial.record(),
                "drift": f.drift,
            }
    return {
        "count": len(fluent_rows),
        "drifting": sum(1 for row in fluent_rows.values() if row["drift"] != 0.0),
        "fluents": fluent_rows,
        "effects": {
            "total": effects["total"],
            "by_operator": {"add": effects["add"], "subtract": effects["subtract"]},
            "by_kind": {"one_place": effects["one_place"], "two_place": effects["two_place"]},
            "by_role": {"agent": effects["agent"], "patient": effects["patient"]},
            "from_features": sum(
                1 for v in event_types.feature_effects.values() if v is not None and v.numeric
            ),
        },
        "precondition_literals": {
            "total": literals["total"],
            "by_side": {"above": literals["above"], "at_or_below": literals["at_or_below"]},
            "by_kind": {"one_place": literals["one_place"], "two_place": literals["two_place"]},
            "by_role": {"agent": literals["agent"], "patient": literals["patient"]},
            "from_features": sum(
                1 for v in event_types.feature_preconditions.values() if v is not None and v.numeric
            ),
        },
        "condition_literals": {
            "total": conditions["total"],
            "by_side": {"above": conditions["above"], "at_or_below": conditions["at_or_below"]},
            "by_role": {"agent": conditions["agent"], "patient": conditions["patient"]},
        },
        "rules_reading_a_threshold": rules_reading,
    }


def _place_dynamics_stats(places: Places, pair_fluents: PairFluents) -> dict[str, Any]:
    """The literals and effects of the place event types with dynamics (stage c3b): the
    precondition literals by kind, role, and polarity (the pair literals, and the Boolean and
    numeric literals on the agent), the compiled literals by origin (``move`` and ``act``),
    the effects by kind (the moves' adds on a location fluent, the Boolean and numeric effects
    on the agent), and the condition literals by kind."""
    kinds = ("pair", "pair_some", "pair_someof", "pair_same")
    literals: dict[str, Any] = {
        "total": 0,
        "by_kind": {"boolean": 0, "numeric": 0, **dict.fromkeys(kinds, 0)},
        "by_role": {"agent": 0, "patient": 0},
        "by_polarity": {"positive": 0, "negative": 0},
    }
    compiled: dict[str, Any] = {"total": 0, "by_origin": {}}
    effects: dict[str, Any] = {
        "total": 0,
        "by_kind": {"location": 0, "boolean": 0, "numeric": 0},
        "conditional": 0,
    }
    conditions: dict[str, Any] = {
        "total": 0,
        "by_kind": {"feature": 0, "fluent": 0, "numeric": 0, **dict.fromkeys(kinds, 0)},
        "by_role": {"agent": 0, "patient": 0},
    }
    for et in places.performable:
        for lit in et.precondition:
            if lit.pair and lit.compiled:
                compiled["total"] += 1
                compiled["by_origin"][lit.origin] = compiled["by_origin"].get(lit.origin, 0) + 1
                continue
            literals["total"] += 1
            # a computed literal (stage d2) counts under its kind, listed only when one occurs
            key = lit.kind if lit.pair else "numeric" if lit.numeric else "boolean"
            literals["by_kind"][key] = literals["by_kind"].get(key, 0) + 1
            literals["by_role"][lit.role] += 1
            literals["by_polarity"]["positive" if lit.value else "negative"] += 1
        for effect in et.effects:
            effects["total"] += 1
            # an automatic ending (stage d3a) counts under ending, listed only when one occurs
            kind = (
                "ending"
                if effect.ending
                else "location"
                if effect.pair
                else "numeric"
                if effect.numeric
                else "boolean"
            )
            effects["by_kind"][kind] = effects["by_kind"].get(kind, 0) + 1
            if effect.condition:
                effects["conditional"] += 1
            for lit in effect.condition:
                conditions["total"] += 1
                conditions["by_kind"][lit.kind] = conditions["by_kind"].get(lit.kind, 0) + 1
                conditions["by_role"][lit.role] += 1
    return {
        "precondition_literals": literals,
        "compiled_literals": compiled,
        "effects": effects,
        "condition_literals": conditions,
    }


def pair_fluent_stats(
    pair_fluents: PairFluents | None,
    event_types: EventTypes,
    fluents: Fluents,
    episodes: dict[str, Any] | None = None,
    places: Places | None = None,
) -> dict[str, Any] | None:
    """The ``pair_fluents`` block of ``world_stats.yaml`` (stage c2b), or None without pair
    fluents. In a world with location fluents (stage c3b) the block also counts the location
    fluents apart from the pair fluents between entities (``between_entities``, ``locations``)
    and the place event types' literals and effects (``place_event_types``)."""
    if pair_fluents is None or not len(pair_fluents):
        return None
    leaves = event_types.leaves
    kinds = ("pair", "pair_some", "pair_someof", "pair_same")
    literals: dict[str, Any] = {
        "total": 0,
        "by_kind": dict.fromkeys(kinds, 0),
        "by_role": {"agent": 0, "patient": 0},
        "by_polarity": {"positive": 0, "negative": 0},
        "by_event_kind": {"one_place": 0, "two_place": 0},
        "from_features": sum(
            1 for v in event_types.feature_preconditions.values() if v is not None and v.pair
        ),
    }
    compiled: dict[str, Any] = {"total": 0, "by_origin": {}}
    effects: dict[str, Any] = {
        "total": 0,
        "by_value": {"add": 0, "delete": 0},
        "by_role": {"agent": 0, "patient": 0},
        "by_event_kind": {"one_place": 0, "two_place": 0},
        "by_pair_fluent": {f.label: 0 for f in pair_fluents},
        "from_features": sum(
            1 for v in event_types.feature_effects.values() if v is not None and v.pair
        ),
    }
    conditions: dict[str, Any] = {
        "total": 0,
        "by_kind": dict.fromkeys(kinds, 0),
        "by_role": {"agent": 0, "patient": 0},
    }
    for et in leaves:
        kind = "one_place" if et.arity == 1 else "two_place"
        for lit in et.precondition:
            if not lit.pair:
                continue
            if lit.compiled:
                compiled["total"] += 1
                compiled["by_origin"][lit.origin] = compiled["by_origin"].get(lit.origin, 0) + 1
                continue
            literals["total"] += 1
            # a computed literal (stage d2) counts under its kind, listed only when one occurs
            literals["by_kind"][lit.kind] = literals["by_kind"].get(lit.kind, 0) + 1
            literals["by_role"][lit.role] += 1
            literals["by_polarity"]["positive" if lit.value else "negative"] += 1
            literals["by_event_kind"][kind] += 1
        for effect in et.effects:
            if effect.pair:
                effects["total"] += 1
                effects["by_value"]["add" if effect.value else "delete"] += 1
                effects["by_role"][effect.role] += 1
                effects["by_event_kind"][kind] += 1
                effects["by_pair_fluent"][effect.fluent] += 1
            for lit in effect.condition:
                if lit.pair:
                    conditions["total"] += 1
                    conditions["by_kind"][lit.kind] = conditions["by_kind"].get(lit.kind, 0) + 1
                    conditions["by_role"][lit.role] += 1
    by_symmetry = {"symmetric": 0, "asymmetric": 0, "general": 0}
    rows: dict[str, Any] = {}
    for fluent, matrix in zip(pair_fluents.fluents, pair_fluents.initial_pairs, strict=True):
        by_symmetry[fluent.symmetry] += 1
        rows[fluent.label] = {
            "symmetry": fluent.symmetry,
            "functional": fluent.functional,
            # stage d2: written only when true, so that no earlier row changes
            **({"backward_functional": True} if fluent.backward_functional else {}),
            # stage d3b: the carry mode and the carrier, written for a carrying pair fluent only
            **({"carry": fluent.carry, "carrier": fluent.carrier} if fluent.carries else {}),
            # stage d6: the acyclic profile, written only when true
            **({"acyclic": True} if fluent.acyclic else {}),
            "initial_rate": fluent.initial_rate,
            "initial_pairs": int(matrix.sum()),
        }
    locations = len(pair_fluents.locations)
    return {
        "count": len(pair_fluents),
        **(
            {"between_entities": len(pair_fluents.between_entities), "locations": locations}
            if locations
            else {}
        ),
        "by_symmetry": by_symmetry,
        "functional": sum(1 for f in pair_fluents if f.functional),
        # the declared profiles of phase (d) (stage d6, "World statistics"): the backward
        # functional and the acyclic pair fluents, the acyclic ones drawn or given apart from
        # the carrying ones (always acyclic), and the carry modes of the pair fluents between
        # entities
        "profiles": {
            "backward_functional": sum(1 for f in pair_fluents if f.backward_functional),
            "acyclic": sum(1 for f in pair_fluents if f.acyclic),
            "acyclic_not_carrying": sum(1 for f in pair_fluents if f.acyclic and not f.carries),
            "acyclic_candidates": sum(
                1 for f in pair_fluents if not f.location and not f.symmetric
            ),
            "carry": {
                mode: sum(1 for f in pair_fluents if not f.location and f.carry_mode == mode)
                for mode in ("always", "conditional", "never")
            },
        },
        # the quota chain_rules (stage d7b, WM.163): the two-place leaves whose precondition
        # holds a chain literal, from the quota or from the chain kind's replacements
        "chain_rules": {
            "added": len(event_types.chain_quota),
            "short": event_types.pair_stats.get("chain_rules_short", 0),
            "two_place_requiring_chain": sum(
                1
                for et in event_types.leaves
                if et.arity == 2
                and any(
                    isinstance(x, PairLiteral) and x.kind == COMPUTED_CHAIN for x in et.precondition
                )
            ),
        },
        "fluents": rows,
        "initial_pairs": sum(row["initial_pairs"] for row in rows.values()),
        "precondition_literals": literals,
        "compiled_literals": compiled,
        "effects": effects,
        "condition_literals": conditions,
        "rules_reading_a_pair_literal": sum(1 for rule in fluents.rules if rule.pair_inputs),
        "fix_ups": dict(event_types.pair_stats),
        "pair_changes_per_event": (episodes or {}).get("pair_changes_per_event"),
        **(
            {"place_event_types": _place_dynamics_stats(places, pair_fluents)}
            if locations and places is not None
            else {}
        ),
    }


def computed_stats(
    computed: Sequence[ComputedFact],
    event_types: EventTypes,
    fluents: Fluents,
    places: Places | None,
    pair_fluents: PairFluents | None,
    rule_replacements: Mapping[str, int] | None = None,
    reachability: Reachability | None = None,
) -> dict[str, Any] | None:
    """The ``computed`` block (stage d2): the computed facts by form and by direction (``SAME``
    counted apart), the computed literals by kind in the preconditions and the conditions of
    the entity and place event types and in the rules of the derived fluents (with
    ``reachability`` also ``rule_inputs_never_true``, the rule inputs on a pair fluent that
    can never hold), and the replacement counts of the draws (``replacements`` for the entity
    event types, ``place_replacements`` for the place event types, and since the stage's
    follow-up ``rule_replacements`` for the derived rules' form-2 inputs, each written only
    when its share is positive). None in a world without pair fluents."""
    if pair_fluents is None or not len(pair_fluents):
        return None
    # the four forms (stage d6 added the chain, declared for every acyclic pair fluent)
    by_form = dict.fromkeys(FORMS, 0)
    by_direction = {"forward": 0, "backward": 0}
    same = 0
    for fact in computed:
        by_form[fact.form] += 1
        if fact.same:
            same += 1
        if fact.direction is not None:
            by_direction[fact.direction] += 1
    preconditions = dict.fromkeys(COMPUTED_KINDS, 0)
    conditions = dict.fromkeys(COMPUTED_KINDS, 0)
    event_types_with = [et for et in event_types.leaves]
    place_types = list(places.performable) if places is not None else []
    for et in [*event_types_with, *place_types]:
        for lit in et.precondition:
            if lit.pair and lit.kind in COMPUTED_KINDS:
                preconditions[lit.kind] += 1
        for effect in et.effects:
            for lit in effect.condition:
                if lit.pair and lit.kind in COMPUTED_KINDS:
                    conditions[lit.kind] += 1
    rule_inputs = sum(1 for rule in fluents.rules for key in rule.inputs if ".WITH." in key)
    block: dict[str, Any] = {
        "facts": {
            "count": len(computed),
            "same": same,
            "by_form": by_form,
            "by_direction": by_direction,
        },
        "literals": {
            "preconditions": preconditions,
            "conditions": conditions,
            "rule_inputs": rule_inputs,
            **(
                {
                    "rule_inputs_never_true": sum(
                        1
                        for rule in fluents.rules
                        for key in rule.inputs
                        if ".WITH." in key
                        and key in reachability
                        and not reachability.can_true(key)
                    )
                }
                if reachability is not None
                else {}
            ),
        },
    }
    if event_types.computed_stats:
        block["replacements"] = dict(event_types.computed_stats)
    if rule_replacements is not None:
        block["rule_replacements"] = dict(rule_replacements)
    if places is not None and any(k in places.dynamics_stats for k in PLACE_COMPUTED_STATS):
        block["place_replacements"] = {
            k: places.dynamics_stats[k] for k in PLACE_COMPUTED_STATS if k in places.dynamics_stats
        }
    if places is not None and any(k in places.dynamics_stats for k in PLACE_CONDITION_STATS):
        # the computed literals in the place event types' drawn conditions (stage d3b, WM.108)
        block["place_condition_replacements"] = {
            k: places.dynamics_stats[k] for k in PLACE_CONDITION_STATS if k in places.dynamics_stats
        }
    return block


def world_stats(
    fluents: Fluents,
    event_types: EventTypes,
    episodes: dict[str, Any] | None = None,
    statics: StaticWorld | None = None,
    numeric: NumericFluents | None = None,
    places: Places | None = None,
    pair_fluents: PairFluents | None = None,
    computed: Sequence[ComputedFact] = (),
    reachability: Reachability | None = None,
    roles: Sequence[dict[str, Any]] | None = None,
    rule_replacements: Mapping[str, int] | None = None,
    links: Links | None = None,
    link_draws: Mapping[str, int] | None = None,
    carry_draws: Mapping[str, int] | None = None,
    carry_condition_draws: Mapping[str, int] | None = None,
    attachment_draws: Mapping[str, Any] | None = None,
    arrangement_draws: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """The statistics of a world (``world_stats.yaml``). Since stage d2 also the ``computed``
    block (in a world with pair fluents; ``rule_replacements`` are the counts of the form-2
    rule inputs' second draw, when the share is positive), and with the analysis given the
    ``reachability``, ``dependencies``, and ``roles`` blocks. Since stage d3a the ``links``
    block (``link_stats``) in a world with links, and since stage d3b the ``carry`` block
    (``carry_stats``) in a world where a pair fluent carries. Since stage d5b the ``parts``
    block carries ``attachment`` and ``arrangement`` entries (``attachment_stats``) in a world
    with an attachment pair fluent, or whose quota found no candidate. Since the stage d11b
    follow-up (WM.225) the ``carry`` block holds ``episodes.blocked_by_carrier``, which the
    episode statistics computed, moved out of the ``episodes`` block."""
    blocked_by_carrier = None
    if episodes is not None and "blocked_by_carrier" in episodes:
        episodes = dict(episodes)
        blocked_by_carrier = episodes.pop("blocked_by_carrier")
    leaves = event_types.leaves
    by_kind = {
        "one_place": sum(1 for et in leaves if et.arity == 1),
        "two_place": sum(1 for et in leaves if et.arity == 2),
        "two_place_categories": len(event_types.categories),
    }
    literals_by_role = {"agent": 0, "patient": 0}
    effects_by_role = {"agent": 0, "patient": 0}
    literals_by_kind = {"one_place": 0, "two_place": 0}
    effects_by_kind = {"one_place": 0, "two_place": 0}
    conditional = {"one_place": 0, "two_place": 0}
    condition_literals = {
        "total": 0,
        "feature": 0,
        "fluent": 0,
        "numeric": 0,
        "agent": 0,
        "patient": 0,
    }
    for et in leaves:
        kind = "one_place" if et.arity == 1 else "two_place"
        for lit in et.precondition:
            literals_by_role[lit.role] += 1
            literals_by_kind[kind] += 1
        for effect in et.effects:
            effects_by_role[effect.role] += 1
            effects_by_kind[kind] += 1
            if effect.condition:
                conditional[kind] += 1
            for lit in effect.condition:
                condition_literals["total"] += 1
                # a pair condition literal (stage c2a) counts under pair, written only when
                # the world has one, so that a world without pair fluents writes its statistics
                # as before
                condition_literals["pair" if lit.pair else lit.kind] = (
                    condition_literals.get("pair" if lit.pair else lit.kind, 0) + 1
                )
                condition_literals[lit.role] += 1
    edges = enabling_edges(event_types)
    return {
        "fluents": {"base": len(fluents.base), "derived": len(fluents.derived)},
        "event_types": by_kind,
        "precondition_literals": {
            "total": sum(literals_by_kind.values()),
            "by_kind": literals_by_kind,
            "by_role": literals_by_role,
            "from_features": sum(
                1 for v in event_types.feature_preconditions.values() if v is not None
            ),
        },
        "effects": {
            "total": sum(effects_by_kind.values()),
            "by_kind": effects_by_kind,
            "by_role": effects_by_role,
            "from_features": sum(1 for v in event_types.feature_effects.values() if v is not None),
            "conditional": {
                "total": sum(conditional.values()),
                "by_kind": conditional,
                # Jon's ruling 2 on stage b1: the share of the effects a condition was drawn for
                # (an inherited effect once) that got one, beside the share of all effects of
                # all event types, which inheritance makes larger
                "share_of_drawn": _share(
                    event_types.condition_draws.get("conditional", 0),
                    event_types.condition_draws.get("drawn", 0),
                ),
                "share_of_all": _share(sum(conditional.values()), sum(effects_by_kind.values())),
            },
            "condition_literals": {
                "total": condition_literals["total"],
                "by_symbol": {
                    "feature": condition_literals["feature"],
                    "fluent": condition_literals["fluent"],
                    "numeric": condition_literals["numeric"],
                    **(
                        {"pair": condition_literals["pair"]}
                        if condition_literals.get("pair")
                        else {}
                    ),
                },
                "by_role": {
                    "agent": condition_literals["agent"],
                    "patient": condition_literals["patient"],
                },
                "from_features": sum(
                    len(v.condition) for v in event_types.feature_effects.values() if v is not None
                ),
            },
        },
        "fix_ups": dict(event_types.stats),
        "enabling_graph": {
            "edges": len(edges),
            "longest_chain": longest_chain([et.label for et in leaves], edges),
        },
        "absorbing_fluents": absorbing_fluents(event_types, fluents),
        "numeric_fluents": numeric_stats(numeric, event_types, fluents),
        "relations": relation_stats(statics) if statics is not None else None,
        "places": places_stats(
            places, pair_fluents, statics.taxonomy if statics is not None else None
        ),
        **(
            {
                "pair_fluents": pair_fluent_stats(
                    pair_fluents, event_types, fluents, episodes, places
                )
            }
            if pair_fluents is not None and len(pair_fluents)
            else {}
        ),
        **(
            {"computed": computed_block}
            if (
                computed_block := computed_stats(
                    computed,
                    event_types,
                    fluents,
                    places,
                    pair_fluents,
                    rule_replacements,
                    reachability,
                )
            )
            is not None
            else {}
        ),
        **(
            {
                "reachability": reachability.reachability_summary(),
                "dependencies": reachability.summary(),
            }
            if reachability is not None
            else {}
        ),
        **({"roles": roles_summary(roles)} if roles is not None else {}),
        **(
            {"links": link_stats(links, event_types, places, link_draws)}
            if links is not None and len(links)
            else {}
        ),
        **(
            {"space": space_block}
            if (space_block := space_stats(places, pair_fluents, episodes, event_types)) is not None
            else {}
        ),
        **(
            {"carry": carry_block}
            if links is not None
            and pair_fluents is not None
            and (
                carry_block := carry_stats(
                    pair_fluents,
                    links,
                    places,
                    carry_draws,
                    carry_condition_draws,
                    blocked_by_carrier,
                )
            )
            is not None
            else {}
        ),
        **(
            {"parts": parts_block}
            if (
                parts_block := parts_stats(
                    statics,
                    pair_fluents,
                    links,
                    attachment_draws,
                    event_types,
                    arrangement_draws,
                    fluents,
                )
            )
            is not None
            else {}
        ),
        "episodes": episodes,
    }


def parts_stats(
    statics: StaticWorld | None,
    pair_fluents: PairFluents | None = None,
    links: Links | None = None,
    attachment_draws: Mapping[str, Any] | None = None,
    event_types: EventTypes | None = None,
    arrangement_draws: Mapping[str, Any] | None = None,
    fluents: Fluents | None = None,
) -> dict[str, Any] | None:
    """The ``parts`` block of ``world_stats.yaml`` (stage d5), or None when the taxonomy has no
    rich kind of part and the world has no attachment pair fluent: the taxonomy's parts summary
    (the rich kinds, the part properties, the typical counts, and the exceptions), the
    requirements that read a part property or a count threshold (by kind of event type, with
    the labels), the taxonomy's rules that read one, and the counts of the quota
    ``parts.requirement_rules``; since stage d5b also the ``attachment`` and ``arrangement``
    entries of ``attachment_stats`` in a world with an attachment pair fluent, or whose quota
    found no candidate."""
    from semantic_world.world.attachment import attachment_stats
    from semantic_world.world.statics import requirements_reading_parts
    from semantic_world.world.unary import rule_reads_part

    attachment_block = attachment_stats(
        pair_fluents,
        links,
        attachment_draws,
        event_types.parts_stats if event_types is not None else None,
        arrangement_draws,
        fluents,
        event_types.leaves if event_types is not None else (),
    )
    if statics is None or not statics.taxonomy.features.has_parts:
        return attachment_block
    taxonomy = statics.taxonomy
    reading = requirements_reading_parts(statics.unary, statics.relations)
    one_place = sorted(
        label for label, reads in reading.items() if reads and label.startswith("EVENTTYPE1.")
    )
    two_place = sorted(
        label for label, reads in reading.items() if reads and not label.startswith("EVENTTYPE1.")
    )
    rules = [r.output.label for r in taxonomy.rules.rules if rule_reads_part(r)]
    block: dict[str, Any] = {
        **taxonomy.summary["parts"],
        "requirements_reading_parts": {
            "one_place": len(one_place),
            "two_place": len(two_place),
            "labels": one_place + two_place,
        },
        "rules_reading_parts": {"count": len(rules), "labels": rules},
    }
    if statics.part_quota is not None:
        block["quota"] = dict(statics.part_quota)
    if attachment_block is not None:
        block.update(attachment_block)
    return block


def link_stats(
    links: Links,
    event_types: EventTypes,
    places: Places | None,
    draws: Mapping[str, int] | None,
) -> dict[str, Any]:
    """The ``links`` block of ``world_stats.yaml`` (stage d3a, WM.82): the links by kind and
    each with its pair fluents, the compiled literals by origin (``link``, ``scope``) over the
    entity event types and the place event types, the compiled effects by origin (the deletes
    of included pairs, origin ``link``; the automatic endings, origin ``scope`` or ``link``),
    the endings per move, and the counts of the draws from ``world:links`` (since stage d10
    with ``dead_excluded``, the pair fluents between entities that the effects-only reading
    kept out of the inclusion and exclusion draws, WM.203)."""
    by_kind = {"inclusion": 0, "exclusion": 0, "scope": 0}
    for link in links:
        by_kind[link.kind] += 1
    all_event_types = list(event_types.leaves) + (
        [et for et in places.performable] if places is not None else []
    )
    literals: dict[str, int] = {}
    effects: dict[str, int] = {}
    endings = 0
    for et in all_event_types:
        for lit in et.precondition:
            if lit.pair and lit.compiled and lit.origin in ("link", "scope"):
                literals[lit.origin] = literals.get(lit.origin, 0) + 1
        for effect in et.effects:
            if effect.ending:
                endings += 1
                key = f"ending_{effect.origin}"
                effects[key] = effects.get(key, 0) + 1
            elif effect.compiled:
                effects[effect.origin or "link"] = effects.get(effect.origin or "link", 0) + 1
    moves = (
        [et for et in places.performable if et.dynamics_kind == "move"]
        if places is not None
        else []
    )
    move_endings = sum(1 for et in moves for e in et.effects if e.ending)
    return {
        "count": len(links),
        "by_kind": by_kind,
        "links": links.record(),
        "compiled_literals": {
            "total": sum(literals.values()),
            "by_origin": dict(sorted(literals.items())),
        },
        "compiled_effects": {
            "total": sum(effects.values()),
            "by_origin": dict(sorted(effects.items())),
        },
        "endings_per_move": round(move_endings / len(moves), 6) if moves else 0.0,
        "draws": dict(draws or {}),
    }
