"""Stage d3b of phase (d): carrying (``docs/specs/WORLD_PHASE_D.md``, "Carrying", WM.85).

A scoped pair fluent between entities has a carry mode: ``always``, ``never``, or
``conditional``. A carrying pair fluent (``always`` or ``conditional``) names its carrier, the
first or the second argument, and gives a carried entity at most one carrier: it is backward
functional when the first argument carries and functional when the second does. When a carrier
moves, the entities it carries, directly or through chains of carrying pair fluents on the
same location fluent, move with it to the same place: the carry group. Under ``always`` every
carried entity comes along, and a carried entity cannot be the agent of a move (every move
gains ``NOT SOME.PAIRFL.k(agent)`` or ``NOT SOMEOF.PAIRFL.k(agent)``, by the carrier's side,
with the origin ``carry``); under ``conditional`` a carried entity comes along when the pair
fluent's condition holds over the carrier and the carried in the step's starting state, and
otherwise stays behind, its pair ending by the scope as a ``never`` pair does. The pairs
within the carry group survive the move; every other pair of a group member on a pair fluent
scoped to the location fluent, or included in one, ends, in the order move, carried changes,
endings. A move's record carries one compiled effect ``CARRY PAIRFL.k(agent)`` (the kind
``carry``, origin ``carry``, keeping the scope) per carrying pair fluent scoped to its
location fluent, and a history records a carried entity's change of place with the cause
``carried`` and its carrier.

The generator draws the carry modes from ``world:carry``, a stream of its own created after
every stream of stage d3a: one draw per scoped pair fluent between entities that is not
symmetric, in label order, conditional with probability ``pair_fluents.carry.conditional_share``
(0.25 by default since stage d7b, as the specification says; 0 until then, under which
nothing is read from the stream and every world is byte-identical to the world of stage d3a).
The attachment pair fluent of stage d5b (``attachment.py``) carries always, set before the
carry draw, which skips it; no other drawn pair fluent carries always, and an event file gives
the mode ``always`` by hand. A drawn conditional pair
fluent's carrier follows its profile (functional: the second; backward functional: the first);
when the profile fixes neither, or both, the carrier is drawn uniformly from ``world:carry``
and the profile is set to what the carrier needs. The condition of a conditional pair fluent
is drawn from ``world:carry`` as a condition of an effect is (the number of literals from
``event_types.effects.condition_literals``, each literal's role uniformly among ``carrier`` and
``carried``, its kind by ``condition_kinds`` over static features, Boolean fluents, and numeric
thresholds, its symbol uniformly and its value uniformly), once every effect of the world is
known, and each drawn literal is replaced by a computed literal at
``event_types.effects.computed_share`` (WM.108) from the part ``world:computed_conditions:carry``.
The initial pairs of a carrying pair fluent are drawn acyclic (``PairFluent.acyclic``), and since
stage d6 every add on one carries the compiled literal ``NOT CHAIN.PAIRFL.k(second, first)``, so
that no add closes a loop (WM.120).
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from typing import Any, TypeVar

import numpy as np

from semantic_world.taxonomy.config import ConfigError
from semantic_world.world.computed_literals import ComputedPool, random_computed_literal
from semantic_world.world.dynamics import (
    CARRY_ORIGIN,
    CARRY_ROLES,
    COMPUTED_VIA,
    PAIR_SOME,
    PAIR_SOMEOF,
    TARGET_ROLE,
    AnyConditionLiteral,
    ConditionLiteral,
    Effect,
    PairLiteral,
)
from semantic_world.world.errors import WorldError
from semantic_world.world.links import SCOPE, Link, Links
from semantic_world.world.pair_fluents import (
    CARRIERS,
    CARRY_ALWAYS,
    CARRY_CONDITIONAL,
    CARRY_NEVER,
    PairFluent,
    PairFluents,
)
from semantic_world.world.sorts import ENTITY_SORT

CARRY_STREAM = "carry"
"""The stream of the carry modes, the drawn carriers, and the carry conditions (``world:carry``)."""
COMPUTED_CONDITIONS_STREAM = "computed_conditions"
"""The stream of the computed literals in drawn conditions (``world:computed_conditions``,
WM.108): the entity event types read it directly, the place event types its part ``places``,
and the carry conditions its part ``carry``."""
PLACES_PART = "places"
CARRY_PART = "carry"
CONDITIONAL_RULES_PART = "conditional_rules"
"""The part of ``world:carry`` the quota ``conditional_rules`` draws from (the stage d7b
follow-up, WM.168)."""
MAX_TRIES = 100
CARRY_ROLE_SORTS = dict.fromkeys(CARRY_ROLES, ENTITY_SORT)
"""The sorts of a carry condition's roles: two entities."""
CARRIED_CAUSE = "carried"
"""The cause of a carried entity's change of place in a history."""

T = TypeVar("T", bound=Hashable)


# ---------------------------------------------------------------------------------------------
# Questions of the pair fluents and the links
# ---------------------------------------------------------------------------------------------


def scope_of(fluent: str, links: Links) -> Link | None:
    """The scope link of a pair fluent, or None when it is not scoped."""
    for link in links:
        if link.kind == SCOPE and link.first == fluent:
            return link
    return None


def carrying_fluents(
    pair_fluents: Iterable[PairFluent], links: Links, location: str | None = None
) -> list[PairFluent]:
    """The carrying pair fluents, in label order; with ``location`` those scoped to that
    location fluent alone."""
    found = []
    for fluent in pair_fluents:
        if not fluent.carries:
            continue
        scope = scope_of(fluent.label, links)
        if scope is None:
            continue
        if location is None or scope.location == location:
            found.append(fluent)
    return found


def check_carry(
    pair_fluents: Iterable[PairFluent], links: Links, source: str | None = None
) -> None:
    """A carrying pair fluent is scoped to a location fluent (the move that carries is a move
    on that fluent); :class:`WorldError` names the pair fluent, and the event file when the
    entry is a file's (``source``)."""
    for fluent in pair_fluents:
        if fluent.carries and scope_of(fluent.label, links) is None:
            where = f" of {source}" if source else ""
            raise WorldError(
                f"the pair fluent {fluent.label}{where} carries ({fluent.carry}), but no scope "
                f"links it to a location fluent; a carrying pair fluent is scoped"
            )


def carried_partners(
    fluent: PairFluent, holds: Callable[[Any, Any], bool], carrier: T, others: Iterable[T]
) -> list[T]:
    """The entities the carrier carries on the pair fluent among ``others``: the second
    arguments of its row when the first argument carries, the first arguments of its column
    when the second does. ``holds(first, second)`` reads the pair."""
    if fluent.carrier_first:
        return [y for y in others if y != carrier and holds(carrier, y)]
    return [y for y in others if y != carrier and holds(y, carrier)]


def carry_group(
    mover: T,
    carrying: Sequence[PairFluent],
    partners: Callable[[PairFluent, T], Iterable[T]],
    condition_holds: Callable[[PairFluent, T, T], bool],
) -> dict[T, T | None]:
    """The carry group of a mover, in the order the members are found (a breadth-first walk
    from the mover over the carrying pair fluents in label order, each member's carried
    partners in the order ``partners`` gives them): each member to its direct carrier, the
    mover to None. A carried partner comes along under ``always``, and under ``conditional``
    when ``condition_holds(fluent, carrier, carried)``; an entity reached twice (two carrying
    pair fluents may join two members both ways) is counted once. Since stage d6 the carrying
    pair fluents are acyclic by their compiled literals too, so the walk over one of them is a
    walk down its chain fact; the walk stays, because conditional carrying prunes it where the
    condition fails."""
    group: dict[T, T | None] = {mover: None}
    queue = [mover]
    while queue:
        carrier = queue.pop(0)
        for fluent in carrying:
            for carried in partners(fluent, carrier):
                if carried in group:
                    continue
                if fluent.carry == CARRY_CONDITIONAL and not condition_holds(
                    fluent, carrier, carried
                ):
                    continue
                group[carried] = carrier
                queue.append(carried)
    return group


def carry_candidates(
    mover: T, carrying: Sequence[PairFluent], partners: Callable[[PairFluent, T], Iterable[T]]
) -> dict[T, T | None]:
    """The entities that may be in the mover's carry group whatever the conditions say (the
    walk of :func:`carry_group` with every condition taken to hold): what the move's
    non-interference reads."""
    return carry_group(mover, carrying, partners, lambda fluent, x, y: True)


# ---------------------------------------------------------------------------------------------
# The compiled effects and literals of the moves
# ---------------------------------------------------------------------------------------------


def _written_location(
    effects: Sequence[Effect], pair_fluents: Mapping[str, PairFluent]
) -> str | None:
    for effect in effects:
        if effect.pair and effect.value:
            fluent = pair_fluents.get(effect.fluent)
            if fluent is not None and fluent.total:
                return effect.fluent
    return None


def carry_effects(
    effects: Sequence[Effect], pair_fluents: PairFluents, links: Links
) -> list[Effect]:
    """The carry effects a move's effects compile: ``CARRY PAIRFL.k(agent)`` for every carrying
    pair fluent scoped to the location fluent the move writes, in label order, none the move
    already carries; nothing for an event type that writes no location fluent."""
    location = _written_location(effects, {f.label: f for f in pair_fluents})
    if location is None:
        return []
    carried = {e.fluent for e in effects if e.carry}
    found = []
    for fluent in carrying_fluents(pair_fluents, links, location):
        if fluent.label in carried:
            continue
        scope = scope_of(fluent.label, links)
        assert scope is not None
        found.append(
            Effect("agent", fluent.label, True, (), None, False, CARRY_ORIGIN, scope.label, True)
        )
    return found


def carry_literal(fluent: PairFluent) -> PairLiteral:
    """The compiled literal under which a carried entity cannot move by itself (WM.85): ``NOT
    SOMEOF.PAIRFL.k(agent)`` when the first argument carries (the carried is the second
    argument, the agent would be in some column), ``NOT SOME.PAIRFL.k(agent)`` when the second
    does; the origin ``carry``."""
    kind = PAIR_SOMEOF if fluent.carrier_first else PAIR_SOME
    return PairLiteral(kind, fluent.label, "agent", None, False, CARRY_ORIGIN)


def carry_literals(
    effects: Sequence[Effect], precondition: Sequence[Any], pair_fluents: PairFluents, links: Links
) -> list[PairLiteral]:
    """The carry literals a move compiles: one per always-carrying pair fluent scoped to the
    location fluent the move writes, in label order, none the precondition has already."""
    location = _written_location(effects, {f.label: f for f in pair_fluents})
    if location is None:
        return []
    present = {
        (lit.kind, lit.pair_fluent, lit.first)
        for lit in precondition
        if isinstance(lit, PairLiteral) and lit.origin == CARRY_ORIGIN
    }
    found = []
    for fluent in carrying_fluents(pair_fluents, links, location):
        if fluent.carry != CARRY_ALWAYS:
            continue
        literal = carry_literal(fluent)
        if (literal.kind, literal.pair_fluent, literal.first) in present:
            continue
        found.append(literal)
    return found


def with_carries(places, pair_fluents: PairFluents | None, links: Links):
    """The places with the carry effects and the carry literals (stage d3b, WM.85) appended to
    every performable move on a location fluent with carrying pair fluents: the literals after
    the move's own (the compiled ``move`` literal stays last of the drawn ones, so the carry
    literals follow it), the effects after the automatic endings."""
    if places is None or pair_fluents is None or not carrying_fluents(pair_fluents, links):
        return places
    event_types = []
    for et in places.event_types:
        if not et.performable:
            event_types.append(et)
            continue
        effects = carry_effects(et.effects, pair_fluents, links)
        literals = carry_literals(et.effects, et.precondition, pair_fluents, links)
        if not effects and not literals:
            event_types.append(et)
            continue
        event_types.append(
            dataclasses.replace(
                et,
                precondition=tuple(et.precondition) + tuple(literals),
                effects=tuple(et.effects) + tuple(effects),
            )
        )
    return dataclasses.replace(places, event_types=tuple(event_types))


def check_carry_effect(
    effect: Effect, pair_fluents: Any, links: Links, location: str | None
) -> str | None:
    """Why a carry effect is not what its pair fluent compiles, or None: a pair fluent between
    entities that carries, scoped by the link the effect keeps, to the move's location fluent,
    on the agent."""
    fluent = pair_fluents[effect.fluent] if effect.fluent in pair_fluents else None
    if fluent is None or fluent.location:
        return (
            f"{effect.text} carries on {effect.fluent}, which is not a pair fluent between entities"
        )
    if not fluent.carries:
        return f"{effect.text} carries on {fluent.label}, which carries never"
    if effect.role != "agent":
        return f"{effect.text} names a role that is not the agent"
    scope = scope_of(fluent.label, links)
    if scope is None or scope.label != effect.link:
        return f"{effect.text} keeps {effect.link}, which is not the scope of {fluent.label}"
    if location is not None and scope.location != location:
        return f"{effect.text} keeps a scope on {scope.location}, but the move uses {location}"
    return None


# ---------------------------------------------------------------------------------------------
# Generation: the carry modes
# ---------------------------------------------------------------------------------------------


def draw_carry_modes(
    pair_fluents: PairFluents,
    links: Links,
    config: Any,
    rng: np.random.Generator,
    explicit: Mapping[str, Mapping[str, Any]] | None = None,
    explicit_source: str | None = None,
    quota_rng: np.random.Generator | None = None,
) -> tuple[PairFluents, dict[str, int]]:
    """The pair fluents with their carry modes (WM.85): an event file's entries first
    (``explicit``: ``{label: {"mode", "carrier", "condition"}}``, checked against the profile
    and the scope, the file named in an error), then one draw from ``rng`` (``world:carry``)
    per scoped pair fluent between entities that is not symmetric and has no entry, in label
    order, conditional with probability ``conditional_share``; the carrier of a drawn
    conditional pair fluent by its profile, or drawn uniformly when the profile fixes neither
    side or both, the profile then set to what the carrier needs. Then the quota
    ``conditional_rules`` (the stage d7b follow-up, Jon's ruling WM.168) is a floor: where
    fewer pair fluents than the quota carry conditionally (the file's counted), that many of
    the candidates the share left (scoped, not symmetric, not carrying, no entry) get the mode,
    chosen uniformly without replacement from ``quota_rng`` (the part
    ``world:carry:conditional_rules``) in label order, the carrier drawn from the same part as
    the share's is; nothing where no candidate exists. Returns the pair fluents and the counts
    of the draws (``candidates``, ``conditional``, ``carriers_drawn``, ``profiles_set``,
    ``conditional_rules_added``, and ``conditional_rules_short``, the quota's shortfall where a
    candidate exists). With the share and the quota at 0 and no entry nothing is drawn, and the
    pair fluents are returned as they are."""
    stats = {
        "candidates": 0,
        "conditional": 0,
        "carriers_drawn": 0,
        "profiles_set": 0,
        "conditional_rules_added": 0,
        "conditional_rules_short": 0,
    }
    explicit = dict(explicit or {})
    share = float(getattr(config, "conditional_share", 0.0))
    quota = int(getattr(config, "conditional_rules", 0)) if quota_rng is not None else 0
    if not explicit and share <= 0 and quota <= 0:
        return pair_fluents, stats
    fluents = list(pair_fluents)
    changed = False

    def candidate(fluent: PairFluent) -> bool:
        return not (
            fluent.label in explicit
            or fluent.location
            or fluent.symmetric
            or fluent.carries
            or scope_of(fluent.label, links) is None
        )

    def conditional(fluent: PairFluent, draw: np.random.Generator) -> PairFluent:
        if fluent.functional and not fluent.backward_functional:
            carrier = "second"
        elif fluent.backward_functional and not fluent.functional:
            carrier = "first"
        else:
            carrier = CARRIERS[int(draw.integers(2))]
            stats["carriers_drawn"] += 1
        functional = fluent.functional or carrier == "second"
        backward = fluent.backward_functional or carrier == "first"
        if functional != fluent.functional or backward != fluent.backward_functional:
            stats["profiles_set"] += 1
        return dataclasses.replace(
            fluent,
            functional=functional,
            backward_functional=backward,
            carry=CARRY_CONDITIONAL,
            carrier=carrier,
        )

    for k, fluent in enumerate(fluents):
        entry = explicit.get(fluent.label)
        if entry is not None:
            fluents[k] = _explicit_carry(fluent, entry, links, explicit_source or "<event file>")
            changed = True
            continue
        if share <= 0 or not candidate(fluent):
            # a pair fluent that carries already is the attachment pair fluent (stage d5b),
            # which carries always: no draw
            continue
        stats["candidates"] += 1
        if rng.random() >= share:
            continue
        stats["conditional"] += 1
        fluents[k] = conditional(fluent, rng)
        changed = True
    # the quota conditional_rules (the stage d7b follow-up, WM.168), from its own part
    if quota > 0:
        assert quota_rng is not None
        have = sum(1 for f in fluents if f.carry == CARRY_CONDITIONAL)
        remaining = [k for k, f in enumerate(fluents) if candidate(f)]
        count = min(max(quota - have, 0), len(remaining))
        if remaining:
            stats["conditional_rules_short"] = max(quota - have - count, 0)
        if count:
            chosen = sorted(
                int(i) for i in quota_rng.choice(len(remaining), size=count, replace=False)
            )
            for c in chosen:
                k = remaining[c]
                fluents[k] = conditional(fluents[k], quota_rng)
                stats["conditional_rules_added"] += 1
                changed = True
    if not changed:
        return pair_fluents, stats
    return PairFluents(tuple(fluents), pair_fluents.initial_pairs), stats


def _explicit_carry(
    fluent: PairFluent, entry: Mapping[str, Any], links: Links, source: str
) -> PairFluent:
    mode = entry.get("mode")
    if mode == CARRY_NEVER:
        return fluent
    try:
        found = dataclasses.replace(
            fluent,
            carry=mode,
            carrier=entry.get("carrier"),
            carry_condition=entry.get("condition"),
        )
        check_carry([found], links, source)
    except WorldError as error:
        raise ConfigError(source, f"pair_fluents.{fluent.label}.carry", str(error)) from None
    return found


# ---------------------------------------------------------------------------------------------
# Generation: the carry conditions
# ---------------------------------------------------------------------------------------------


def _draw(rng: np.random.Generator, weights: Mapping[Any, float]) -> Any:
    keys = list(weights)
    values = np.array([float(weights[k]) for k in keys])
    return keys[int(rng.choice(len(keys), p=values / values.sum()))]


def draw_carry_conditions(
    pair_fluents: PairFluents,
    links: Links,
    effects_config: Any,
    rng: np.random.Generator,
    computed_rng: np.random.Generator,
    feature_values: Mapping[str, np.ndarray],
    fluent_labels: Sequence[str],
    numeric_labels: Sequence[str],
    numeric_point: Callable[[str, float], float],
    numeric_thresholds: Sequence[float],
    achievable: set[tuple[str, bool]],
    numeric_achievable: Callable[[str, bool, float], bool],
    pool: ComputedPool | None,
    adds: set[str],
    deletes: set[str],
    direction_rng: np.random.Generator | None = None,
    direction_pool: Mapping[str, Sequence[str]] | None = None,
) -> tuple[PairFluents, dict[str, int]]:
    """The pair fluents with a condition drawn from ``rng`` (``world:carry``) for every
    conditional carrying pair fluent that has none, in label order, as an effect's condition
    is drawn: the number of literals from ``condition_literals``, each literal's role uniformly
    among ``carrier`` and ``carried``, its kind by ``condition_kinds`` over the static features
    that some entity has and some lacks (``feature_values``), the Boolean fluents, and the
    numeric thresholds (a pair kind is left out: a carry condition reads the two entities), its
    symbol uniformly within the kind and its value uniformly. A condition is drawn again, up to
    ``MAX_TRIES`` times, when a literal reads a symbol of a role twice or a fluent literal or a
    numeric literal is not achievable. Then each literal of the accepted condition is replaced
    by a computed literal over the two roles at ``computed_share`` (WM.108), drawn from
    ``computed_rng`` (the part ``world:computed_conditions:carry``), so that with the share at 0
    nothing is read; a computed literal whose static side is fixed, whose pair side cannot
    hold, or that names what another literal names is drawn again, up to ``MAX_TRIES`` times,
    and the drawn literal kept when none fits (Jon's ruling WM.127). Then, in a world with
    adjacency (stage d4, WM.85), each literal is replaced at the ``direction`` kind's share of
    the condition kinds' weights by a direction literal ``VIA.PAIRFL.loc.R(carrier, target)``
    over the carrier and the move's target (the carrier's place next to the target, or lower
    or higher than it on a place scalar), ``R`` uniform over ``direction_pool`` (the fact
    labels by location fluent, the scope's, less the facts every move fixes itself,
    ``direction_facts``) and its polarity uniform, from ``direction_rng``
    (the part ``world:coordinates:carry``), so that with no adjacency nothing is read; a
    direction literal that names what another literal names is drawn again, up to
    ``MAX_TRIES`` times, and the drawn literal kept when none fits. Returns the pair fluents
    and the counts of the draws."""
    stats = {
        "conditions_drawn": 0,
        "conditions_redrawn": 0,
        "conditions_failed": 0,
        "computed_replacement_draws": 0,
        "computed_replacements": 0,
        "computed_replacements_redrawn": 0,
        "computed_replacements_failed": 0,
    }
    if direction_rng is not None and direction_pool:
        stats.update(
            {
                "direction_replacement_draws": 0,
                "direction_replacements": 0,
                "direction_replacements_failed": 0,
            }
        )
    wanted = [
        f
        for f in carrying_fluents(pair_fluents, links)
        if f.carry == CARRY_CONDITIONAL and f.carry_condition is None
    ]
    if not wanted:
        return pair_fluents, stats
    features = tuple(
        label
        for label, column in feature_values.items()
        if bool(np.asarray(column, dtype=bool).any())
        and not bool(np.asarray(column, dtype=bool).all())
    )
    pools: dict[str, Sequence[str]] = {
        "feature": features,
        "fluent": tuple(fluent_labels),
        "numeric": tuple(numeric_labels),
    }
    weights = {
        kind: weight
        for kind, weight in effects_config.condition_kinds.items()
        if weight > 0 and pools.get(kind)
    }
    share = float(getattr(effects_config, "computed_share", 0.0))
    direction_weight = float(effects_config.condition_kinds.get("direction", 0.0))
    direction_share = (
        direction_weight / (sum(weights.values()) + direction_weight)
        if direction_rng is not None and direction_pool and direction_weight > 0 and weights
        else 0.0
    )
    fluents = list(pair_fluents)
    for fluent in wanted:
        condition = None
        for _ in range(MAX_TRIES):
            if not weights:
                break
            count = _draw(rng, effects_config.condition_literals)
            literals: list[AnyConditionLiteral] = []
            for _ in range(count):
                role = CARRY_ROLES[int(rng.integers(2))]
                kind = next(iter(weights)) if len(weights) == 1 else _draw(rng, weights)
                literal: AnyConditionLiteral
                if kind == "numeric":
                    symbol = pools["numeric"][int(rng.integers(len(pools["numeric"])))]
                    above = bool(rng.integers(2) == 0)
                    fraction = numeric_thresholds[int(rng.integers(len(numeric_thresholds)))]
                    literal = ConditionLiteral(role, symbol, above, numeric_point(symbol, fraction))
                else:
                    pool_labels = pools[kind]
                    symbol = pool_labels[int(rng.integers(len(pool_labels)))]
                    literal = ConditionLiteral(role, symbol, bool(rng.integers(2)))
                literals.append(literal)
            candidate = tuple(literals)
            if _carry_condition_ok(candidate, achievable, numeric_achievable):
                condition = candidate
                break
            stats["conditions_redrawn"] += 1
        if condition is not None and share > 0 and pool is not None:
            condition = _replace_carry_literals(
                condition,
                computed_rng,
                pool,
                pair_fluents,
                adds,
                deletes,
                share,
                achievable,
                numeric_achievable,
                stats,
            )
        if condition is not None and direction_share > 0:
            scope = scope_of(fluent.label, links)
            assert direction_rng is not None and direction_pool is not None
            facts = direction_pool.get(scope.location, ()) if scope is not None else ()
            if facts and scope is not None:
                condition = _replace_direction_literals(
                    condition, direction_rng, scope.location, facts, direction_share, stats
                )
        if condition is None:
            stats["conditions_failed"] += 1
            continue
        stats["conditions_drawn"] += 1
        k = pair_fluents.index(fluent.label)
        fluents[k] = dataclasses.replace(fluent, carry_condition=condition)
    return PairFluents(tuple(fluents), pair_fluents.initial_pairs), stats


def _replace_carry_literals(
    condition: tuple[AnyConditionLiteral, ...],
    rng: np.random.Generator,
    pool: ComputedPool,
    pair_fluents: PairFluents,
    adds: set[str],
    deletes: set[str],
    share: float,
    achievable: set[tuple[str, bool]],
    numeric_achievable: Callable[[str, bool, float], bool],
    stats: dict[str, int],
) -> tuple[AnyConditionLiteral, ...]:
    """The accepted carry condition with each literal replaced at ``share`` by a computed
    literal over ``carrier`` and ``carried`` (WM.108, WM.127): one that fails ``_computed_ok``
    or the condition's rules in the drawn literal's place is drawn again, up to ``MAX_TRIES``
    times, and the drawn literal kept when none fits."""
    literals = list(condition)
    for i in range(len(literals)):
        stats["computed_replacement_draws"] += 1
        if rng.random() >= share:
            continue
        replaced = False
        for _ in range(MAX_TRIES):
            drawn = random_computed_literal(rng, pool, CARRY_ROLES, CARRY_ROLE_SORTS)
            if drawn is None:
                break
            candidate = tuple(literals[:i]) + (drawn[0],) + tuple(literals[i + 1 :])
            if _computed_ok(
                drawn[0], drawn[1], pool, pair_fluents, adds, deletes
            ) and _carry_condition_ok(candidate, achievable, numeric_achievable):
                literals[i] = drawn[0]
                replaced = True
                break
            stats["computed_replacements_redrawn"] += 1
        if replaced:
            stats["computed_replacements"] += 1
        else:
            stats["computed_replacements_failed"] += 1
    return tuple(literals)


def _replace_direction_literals(
    condition: tuple[AnyConditionLiteral, ...],
    rng: np.random.Generator,
    location: str,
    facts: Sequence[str],
    share: float,
    stats: dict[str, int],
) -> tuple[AnyConditionLiteral, ...]:
    """The accepted carry condition with each literal replaced at ``share`` by a direction
    literal (stage d4, WM.85) over the carrier and the move's target: ``VIA.<location>.R
    (carrier, target)`` with ``R`` uniform among ``facts`` and the polarity uniform; one that
    names what another literal names is drawn again, up to ``MAX_TRIES`` times, and the drawn
    literal kept when none fits."""
    literals = list(condition)
    for i in range(len(literals)):
        stats["direction_replacement_draws"] += 1
        if rng.random() >= share:
            continue
        replaced = False
        for _ in range(MAX_TRIES):
            fact = facts[int(rng.integers(len(facts)))]
            value = bool(rng.integers(2))
            candidate = PairLiteral(
                COMPUTED_VIA, location, CARRY_ROLES[0], TARGET_ROLE, value, None, fact
            )
            keys = {
                (lit.role, lit.symbol)
                if isinstance(lit, ConditionLiteral)
                else (lit.first, lit.key)
                for j, lit in enumerate(literals)
                if j != i
            }
            if (candidate.first, candidate.key) not in keys:
                literals[i] = candidate
                replaced = True
                break
        if replaced:
            stats["direction_replacements"] += 1
        else:
            stats["direction_replacements_failed"] += 1
    return tuple(literals)


def direction_facts(places, pair_fluents: PairFluents) -> dict[str, list[str]]:
    """The direction facts a carry condition may read (stage d4), by location fluent: the
    neighbor fact ``VIA.PAIRFL.loc.PLACERELATION.ADJACENT`` and the vertical facts
    ``VIA.PAIRFL.loc.LOWER.S`` and ``HIGHER.S`` over the vertical scalars of the world, less the
    facts every move on the location fluent fixes itself (Jon's ruling WM.130 on stage d4's question
    3: a condition reading one would always hold or never hold, the principle of WM.68): a move's
    literal on a fact fixes it, and a positive literal on ``LOWER.S`` or ``HIGHER.S`` fixes the
    other too. So adjacency is offered only when some move does not require it, and the vertical
    facts only when some move does not climb that way. Empty without adjacency, and empty for a
    location fluent without moves."""
    from semantic_world.world.computed import ADJACENT, FORWARD, HIGHER, LOWER, via_label
    from semantic_world.world.place_dynamics import vertical_scalars

    if places is None or places.space is None:
        return {}
    found: dict[str, list[str]] = {}
    for fluent in pair_fluents.locations:
        labels = [via_label(fluent.label, FORWARD, ADJACENT)]
        for scalar in vertical_scalars(places):
            labels.append(via_label(fluent.label, FORWARD, f"{LOWER}.{scalar}"))
            labels.append(via_label(fluent.label, FORWARD, f"{HIGHER}.{scalar}"))
        moves = [et for et in places.moves if et.location == fluent.label]
        if not moves:
            found[fluent.label] = []
            continue
        fixed_by_every_move = set(labels)
        for et in moves:
            fixed: set[str] = set()
            for lit in et.precondition:
                if not (isinstance(lit, PairLiteral) and lit.computed and lit.fact):
                    continue
                if lit.pair_fluent != fluent.label or lit.first != "agent":
                    continue
                fixed.add(lit.fact)
                if lit.value:
                    converse = ((f".{LOWER}.", f".{HIGHER}."), (f".{HIGHER}.", f".{LOWER}."))
                    for one, other in converse:
                        if one in lit.fact:
                            fixed.add(lit.fact.replace(one, other, 1))
            fixed_by_every_move &= fixed
        found[fluent.label] = [label for label in labels if label not in fixed_by_every_move]
    return found


def _computed_ok(
    literal: PairLiteral,
    fact,
    pool: ComputedPool,
    pair_fluents: PairFluents,
    adds: set[str],
    deletes: set[str],
) -> bool:
    from semantic_world.world.event_types import pair_literal_achievable

    if pool.static_problem(fact) is not None:
        return False
    return pair_literal_achievable(literal, pair_fluents[literal.pair_fluent], adds, deletes)


def _carry_condition_ok(
    condition: tuple[AnyConditionLiteral, ...],
    achievable: set[tuple[str, bool]],
    numeric_achievable: Callable[[str, bool, float], bool],
) -> bool:
    seen: set[tuple] = set()
    for lit in condition:
        key = (lit.role, lit.symbol) if isinstance(lit, ConditionLiteral) else (lit.first, lit.key)
        if key in seen:
            return False
        seen.add(key)
        if isinstance(lit, PairLiteral):
            continue
        if lit.numeric:
            assert lit.threshold is not None
            if not numeric_achievable(lit.symbol, lit.value, lit.threshold):
                return False
        elif lit.kind == "fluent" and (lit.symbol, lit.value) not in achievable:
            return False
    return True


def never_conditional_without_condition(pair_fluents: Iterable[PairFluent]) -> list[str]:
    """The conditional carrying pair fluents whose condition is missing: an error of the
    definition once the generator has run (the draw failed), listed by label."""
    return [
        f.label for f in pair_fluents if f.carry == CARRY_CONDITIONAL and f.carry_condition is None
    ]


# ---------------------------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------------------------


def carry_stats(
    pair_fluents: PairFluents,
    links: Links,
    places,
    draws: Mapping[str, int] | None,
    condition_draws: Mapping[str, int] | None,
    blocked_by_carrier: Mapping[str, Any] | None = None,
) -> dict[str, Any] | None:
    """The ``carry`` block of ``world_stats.yaml``, or None in a world where no pair fluent
    carries and no carry mode was drawn (no scoped pair fluent between entities that is not
    symmetric, so that a world without the stage's settings writes its statistics as before):
    the carrying pair fluents with their mode, carrier, and condition, the counts by mode over
    the scoped pair fluents between entities, the carry effects and the carry literals on the
    moves, the counts of the draws, and (the stage d11b follow-up, Jon's ruling WM.225) under
    ``episodes`` how often the carry literal blocked a move in the statistics episodes: over
    the bindings of the moves with a carry literal whose requirement held, the share the carry
    literal failed for (``blocked_share``) and the share it alone failed for
    (``blocked_only_share``), with the counts."""
    carrying = carrying_fluents(pair_fluents, links)
    if not carrying and not (draws or {}).get("candidates"):
        return None
    by_mode = {CARRY_ALWAYS: 0, CARRY_CONDITIONAL: 0, CARRY_NEVER: 0}
    for fluent in pair_fluents:
        if not fluent.location and scope_of(fluent.label, links) is not None:
            by_mode[fluent.carry_mode] += 1
    moves = (
        [et for et in places.performable if et.dynamics_kind == "move"]
        if places is not None
        else []
    )
    effects = sum(1 for et in moves for e in et.effects if e.carry)
    literals = sum(
        1
        for et in moves
        for lit in et.precondition
        if isinstance(lit, PairLiteral) and lit.origin == CARRY_ORIGIN
    )
    return {
        "count": len(carrying),
        "by_mode": by_mode,
        "fluents": {
            f.label: {
                "mode": f.carry,
                "carrier": f.carrier,
                **(
                    {"condition": " AND ".join(lit.text for lit in f.carry_condition)}
                    if f.carry_condition is not None
                    else {}
                ),
                "condition_literals": {
                    kind: sum(1 for lit in (f.carry_condition or ()) if lit.kind == kind)
                    for kind in sorted({lit.kind for lit in (f.carry_condition or ())})
                },
            }
            for f in carrying
        },
        "carry_effects": effects,
        "carry_effects_per_move": round(effects / len(moves), 6) if moves else 0.0,
        "carry_literals": literals,
        "draws": dict(draws or {}),
        "condition_draws": dict(condition_draws or {}),
        **(
            {"episodes": {"blocked_by_carrier": dict(blocked_by_carrier)}}
            if blocked_by_carrier is not None
            else {}
        ),
    }


__all__ = [
    "CARRIED_CAUSE",
    "CARRY_PART",
    "CARRY_ROLE_SORTS",
    "direction_facts",
    "CARRY_STREAM",
    "COMPUTED_CONDITIONS_STREAM",
    "CONDITIONAL_RULES_PART",
    "PLACES_PART",
    "carried_partners",
    "carry_candidates",
    "carry_effects",
    "carry_group",
    "carry_literal",
    "carry_literals",
    "carry_stats",
    "carrying_fluents",
    "check_carry",
    "check_carry_effect",
    "draw_carry_conditions",
    "draw_carry_modes",
    "never_conditional_without_condition",
    "scope_of",
    "with_carries",
]
