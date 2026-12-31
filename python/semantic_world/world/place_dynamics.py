"""The dynamics of place event types (stage c3a of ``docs/specs/WORLD_PHASE_C.md``, "Place
event types" and "Explicit event files"): moves and acts at a place as an event file gives them.

A place event type has an entity as its agent and a place as its patient. An event file's
``place_event_types`` entry makes it performable: a **move** (``kind: move``) gets the effect
``PAIRFL.k(agent, patient) := 1`` on its location fluent, which the runtime applies as the
total functional replacement, and the compiled precondition literal ``NOT PAIRFL.k(agent,
patient)`` with the origin ``move`` (WM.53), so that an entity never moves to where it is; an
**act** (``kind: act``) gets the precondition literal ``PAIRFL.k(agent, patient)`` with the
origin ``act``, so that it happens at the agent's place. A literal or an effect the entry
already gives by what it names is kept as given and not added twice (the rule of
``add_compiled_literals``). An entry's further precondition literals read the agent (its
fluents, numeric thresholds, and ``SOME`` and ``SOMEOF`` of its pair fluents between entities)
and, as ``SOMEOF`` on the location fluent, the place; its further effects write the agent's
Boolean and numeric fluents; nothing writes a fact about the place, and nothing deletes a pair
of a location fluent. ``location`` names the location fluent the entry uses and may be left out
when the world has one. Every error names the file and the entry. A place event type without an
entry stays as in stage c1 until stage c3b draws its dynamics from ``world:place_dynamics``
(below, "Drawn dynamics").

Since stage c3b every place event type without an entry draws its dynamics, in label order, from
``world:place_dynamics`` (``draw_place_dynamics``): its kind (a move at
``place_event_types.move_share``, an act otherwise), its location fluent uniformly among the
world's location fluents, and its further effects and precondition literals as the entity event
types draw theirs (``_Dynamics`` in ``event_types.py``): the number of effects from
``event_types.effects.count`` (a move's add on its location fluent counts as its first effect),
each a Boolean effect on the agent replaced by a numeric one at ``effects.numeric_share``; the
number of literals from ``preconditions.literals``, each a Boolean literal on the agent (an
enabling one at ``enabled_share``), replaced by a numeric threshold at ``numeric_share`` and by a
pair literal at ``pair_share``, where the pair literals a place event type can read are ``SOME``
and ``SOMEOF`` of the agent on the pair fluents between entities and ``SOMEOF`` of the place on
its location fluent (``random_place_pair_literal``); a condition on a further effect at
``conditional_share``, its literals on the agent (a static feature, a Boolean fluent, a numeric
threshold) or such a pair literal. An explicit entry's condition whose value the precondition
fixes under the implications of ``fixed_pair_literals`` (an act's location literal fixes
``SOMEOF`` of the place true, so a condition of an act never reads it) is an error that names
the file and the entry, as a drawn condition is drawn again for it (Jon's ruling WM.68 of the
stage c3b follow-up). Every rule the checker holds is a redraw here: a slot taken,
an effect the precondition makes empty, a literal that is not achievable (over every effect of
the world, WM.66), a pair literal implied by or contradicting another or the compiled literal,
a condition that reads what the precondition fixes or names, the fluent the effect sets, or a
feature no able binding has. The compiled ``move`` literal or the ``act`` literal comes last in
the precondition, as the compiled literals of the entity event types do, and a move's add comes
first among its effects. A never-legal place event type draws its further literals again from
its own part, ``world:place_dynamics:<label>`` (``redraw_place_preconditions``), as ``define``
redraws the entity event types.

``check_place_dynamics`` holds the same rules as invariants of a built world, which the
generator and the tests check.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from semantic_world.taxonomy.config import ConfigError
from semantic_world.taxonomy.features import FeatureSet
from semantic_world.taxonomy.rules import MAX_TRIES, _draw
from semantic_world.world.carry import (
    CARRY_ALWAYS,
    carry_effects,
    carry_literal,
    carry_literals,
    carrying_fluents,
    check_carry_effect,
)
from semantic_world.world.computed import (
    ADJACENT,
    FORWARD,
    HIGHER,
    LOWER,
    ComputedFact,
    via_label,
)
from semantic_world.world.computed_literals import (
    ComputedPool,
    random_computed_literal,
    resolve_fact,
)
from semantic_world.world.config import Config
from semantic_world.world.dynamics import (
    ACT_ORIGIN,
    ADJACENT_ORIGIN,
    COMPUTED_VIA,
    PAIR_KIND,
    PAIR_SOME,
    PAIR_SOMEOF,
    SPACE_ORIGINS,
    VERTICAL_ORIGIN,
    AnyConditionLiteral,
    AnyLiteral,
    ConditionLiteral,
    Effect,
    Literal,
    PairLiteral,
    deleted_pair_fluents,
)
from semantic_world.world.errors import WorldError
from semantic_world.world.event_file import EventFile, ExplicitPlaceEventType
from semantic_world.world.event_types import (
    compiled_literals,
    condition_keys,
    dead_boolean_values,
    fixed_condition_problem,
    fixed_pair_literals,
    fixed_value_of,
    implied_conflict,
    link_facts,
    pair_effect_key,
    pair_literal_achievable,
    pair_literal_key,
    pair_literal_names,
    precondition_literal_fits_conditions,
)
from semantic_world.world.fluents import Fluents
from semantic_world.world.links import EMPTY as NO_LINKS
from semantic_world.world.links import Links, ending_effects
from semantic_world.world.numeric import NumericFluents, drawn, empty_numeric
from semantic_world.world.pair_fluents import PairFluents, empty_pair_fluents
from semantic_world.world.places import PLACE_EVENT_ROLE_SORTS, PlaceEventType, Places

ROLES = ("agent", "patient")


def _sort_problem(literal: PairLiteral, fluent, fact: ComputedFact | None = None) -> str | None:
    """Why a pair literal does not fit a place event type (stage d1): a role of the wrong sort
    for the argument it fills, by the pair fluent's signature and the place event types' role
    sorts (an entity as the agent, a place as the patient)."""
    from semantic_world.world.definition import pair_literal_sort_problem

    return pair_literal_sort_problem(literal, fluent, PLACE_EVENT_ROLE_SORTS, fact)


class _Checker:
    """The rules of a place event type's dynamics, raising through ``fail``."""

    def __init__(
        self,
        fluents: Fluents,
        numeric: NumericFluents,
        pair_fluents: PairFluents,
        achievable: set[tuple[str, bool]],
        signs: set[tuple[str, int]],
        adds: set[str],
        deletes: set[str],
        dead: set[tuple[str, bool]] = frozenset(),  # type: ignore[assignment]
        pool: ComputedPool | None = None,
        links: Links = NO_LINKS,
    ) -> None:
        self.pool = pool
        self.links = links
        """The links between pair fluents (stage d3a): what an automatic ending of a move must
        keep."""
        """What resolves a computed literal's fact (stage d2); without it the fact is not
        checked, only the literal's roles against the pair fluent's signature."""
        self.fluents = fluents
        self.numeric = numeric
        self.pair_fluents = pair_fluents
        self.achievable = achievable
        self.signs = signs
        self.adds = adds
        self.deletes = deletes
        self.dead = dead
        """The Boolean values an effect can never change (WM.70, stage c4a), checked on the
        drawn place event types alone; empty for an explicit entry."""

    def literal_ok(self, lit: AnyLiteral, fail, location: str | None, kind: str | None) -> None:
        """A precondition literal of a place event type."""
        if isinstance(lit, PairLiteral):
            self.pair_literal_ok(lit, fail, location, kind, "precondition")
            return
        if lit.role != "agent":
            fail(f"{lit.text} reads the patient, which is a place and has no fluent")
        if lit.numeric:
            if lit.fluent not in self.numeric:
                fail(f"{lit.text} reads unknown numeric fluent {lit.fluent}")
            low, high = self.numeric[lit.fluent].range
            if lit.threshold is None or not low < lit.threshold < high:
                fail(f"the threshold {lit.threshold!r} on {lit.fluent} is not inside its range")
            if not self.numeric.achievable(lit.fluent, lit.value, lit.threshold, self.signs):
                fail(f"{lit.text} is not achievable")
            return
        if lit.fluent not in self.fluents:
            fail(f"{lit.text} reads unknown fluent {lit.fluent}")
        if (lit.fluent, lit.value) not in self.achievable:
            fail(
                f"{lit.text} is not achievable: no entity starts with that value and no effect "
                f"produces it"
            )

    def pair_literal_ok(
        self, lit: PairLiteral, fail, location: str | None, kind: str | None, where: str
    ) -> None:
        if lit.pair_fluent not in self.pair_fluents:
            fail(
                f"{lit.key} reads unknown pair fluent {lit.pair_fluent}; the world's pair "
                f"fluents are {', '.join(self.pair_fluents.labels) or 'none'}"
            )
        fluent = self.pair_fluents[lit.pair_fluent]
        fact: ComputedFact | None = None
        if lit.computed and self.pool is not None:
            try:
                fact = resolve_fact(self.pool, lit)
            except WorldError as error:
                fail(f"{lit.key}: {error}")
        problem = _sort_problem(lit, fluent, fact)
        if problem is not None:
            fail(f"{lit.key} {problem}")
        if fluent.location and lit.kind == PAIR_KIND:
            if location is not None and lit.pair_fluent != location:
                fail(
                    f"{lit.key} reads the location fluent {lit.pair_fluent}, but the entry uses "
                    f"{location}"
                )
            if where == "condition":
                fail(
                    f"the condition reads {lit.key}, the agent's place at the bound place, which "
                    f"the {'act' if kind == 'act' else 'move'} already fixes"
                )
            if kind == "act" and not lit.value:
                fail(
                    f"an act needs its location literal {lit.positive}, but the precondition "
                    f"denies it"
                )
            if kind == "move" and lit.value:
                fail(
                    f"a move's agent is never at the bound place (the compiled literal NOT "
                    f"{lit.positive}), but the precondition requires it"
                )
        if not pair_literal_achievable(lit, fluent, self.adds, self.deletes):
            fail(f"{lit.text} is not achievable")

    def effect_ok(
        self, effect: Effect, fail, location: str | None, kind: str | None, seen: dict
    ) -> None:
        if effect.role != "agent":
            fail(f"{effect.text} writes a fact about the patient, which is a place")
        if effect.carry:
            # a carry effect of a move (stage d3b): on a carrying pair fluent scoped to the
            # move's location fluent, keeping the scope
            problem = check_carry_effect(effect, self.pair_fluents, self.links, location)
            if problem is not None:
                fail(problem)
            if kind == "act":
                fail(f"{effect.text} is a carry effect, but the entry is an act")
            return
        if effect.ending:
            # an automatic ending of a move (stage d3a): on a pair fluent between entities,
            # for a scope on the move's location fluent or an inclusion in a computed fact
            between = (
                effect.fluent in self.pair_fluents and not self.pair_fluents[effect.fluent].location
            )
            if not between:
                fail(f"{effect.text} ends pairs of {effect.fluent}, which is not between entities")
            if effect.link not in self.links:
                fail(f"{effect.text} keeps {effect.link}, which is not a link of the world")
            link = self.links[effect.link]  # type: ignore[index]
            if link.first != effect.fluent or not (link.inclusion and link.computed):
                fail(f"{effect.text} keeps {link.label} ({link.text}), which compiles no ending")
            if link.kind == "scope" and location is not None and link.location != location:
                fail(
                    f"{effect.text} keeps a scope on {link.location}, but the move uses {location}"
                )
            if kind == "act":
                fail(f"{effect.text} is an automatic ending, but the entry is an act")
            return
        if effect.pair:
            if effect.fluent not in self.pair_fluents:
                fail(f"{effect.text} writes unknown pair fluent {effect.fluent}")
            fluent = self.pair_fluents[effect.fluent]
            from semantic_world.world.definition import pair_effect_sort_problem

            problem = pair_effect_sort_problem(effect, fluent, PLACE_EVENT_ROLE_SORTS)
            if problem is not None:
                fail(f"{effect.text} {problem}")
            if not effect.value:
                fail(f"{effect.text} deletes a pair of the location fluent; nothing does")
            if kind == "act":
                fail(f"{effect.text} moves the agent, but the entry is an act")
            if location is not None and effect.fluent != location:
                fail(f"{effect.text} writes {effect.fluent}, but the entry uses {location}")
            if effect.second != "patient":
                fail(f"a move's effect is PAIRFL.k(agent, patient) := 1, got {effect.text}")
            if effect.condition:
                fail(f"{effect.text} is a conditional move; a move's add has no condition")
            key = pair_effect_key(effect, fluent)
        else:
            if effect.numeric:
                if effect.fluent not in self.numeric:
                    fail(f"{effect.text} adds to unknown numeric fluent {effect.fluent}")
            else:
                if effect.fluent not in self.fluents:
                    fail(f"{effect.text} writes unknown fluent {effect.fluent}")
                if self.fluents[effect.fluent].derived:
                    fail(f"{effect.fluent} is a derived fluent; effects write base fluents only")
                if (effect.fluent, bool(effect.value)) in self.dead:
                    fail(
                        f"{effect.text} can never change the state: the initial rate of "
                        f"{effect.fluent} makes every entity "
                        f"{'true' if effect.value else 'false'}, and no effect sets it "
                        f"{'false' if effect.value else 'true'} (WM.70)"
                    )
            key = (effect.role, effect.fluent)
        if key in seen:
            fail(
                f"contradicts an earlier effect on {effect.key}"
                if seen[key] != effect.value
                else f"writes {effect.key} twice"
            )
        seen[key] = effect.value
        self.condition_ok(effect, fail, location, kind)

    def condition_ok(self, effect: Effect, fail, location: str | None, kind: str | None) -> None:
        keys: set[tuple] = set()
        for lit in effect.condition:
            if isinstance(lit, PairLiteral):
                self.pair_literal_ok(lit, fail, location, kind, "condition")
                key = pair_literal_key(lit, self.pair_fluents[lit.pair_fluent])
            else:
                assert isinstance(lit, ConditionLiteral)
                if lit.role != "agent":
                    fail(
                        f"the condition of {effect.text} reads {lit.key} of the patient, which is "
                        f"a place"
                    )
                if lit.kind == "numeric":
                    if lit.symbol not in self.numeric:
                        fail(f"the condition reads unknown numeric fluent {lit.symbol}")
                elif lit.kind == "fluent":
                    if lit.symbol not in self.fluents:
                        fail(f"the condition reads unknown fluent {lit.symbol}")
                    if (lit.symbol, lit.value) not in self.achievable:
                        fail(f"the condition literal {lit.text} is not achievable")
                    if (lit.role, lit.symbol) == (effect.role, effect.fluent):
                        fail(f"the condition reads {lit.key}, the fluent the effect sets")
                key = (lit.role, lit.symbol)
            if key in keys:
                fail(f"the condition of {effect.text} reads {lit.key} twice")
            keys.add(key)


def _achievable(
    fluents: Fluents,
    initial_present: set[tuple[str, bool]],
    effects: Sequence[Effect],
) -> set[tuple[str, bool]]:
    found = set(initial_present)
    found |= {(e.fluent, e.value) for e in effects if e.boolean}
    return found


def apply_place_dynamics(
    places: Places | None,
    event_file: EventFile | None,
    fluents: Fluents,
    numeric: NumericFluents | None,
    pair_fluents: PairFluents | None,
    initial_present: set[tuple[str, bool]],
    entity_effects: Sequence[Effect],
    signs: set[tuple[str, int]],
    pool: ComputedPool | None = None,
) -> Places | None:
    """The places with the moves and acts of the event file's ``place_event_types`` entries
    applied (stage c3a). ``initial_present`` and ``entity_effects`` give the Boolean values an
    agent literal can take (the values of ``TIME.1`` and those the entity event types' effects
    produce; the entries' own effects count too), ``signs`` the numeric directions."""
    if event_file is None or not event_file.place_event_types:
        return places
    source = event_file.source
    numeric = numeric if numeric is not None else empty_numeric(0)
    pair_fluents = pair_fluents if pair_fluents is not None else empty_pair_fluents()
    if places is None:
        entry = next(iter(event_file.place_event_types.values()))
        raise ConfigError(source, entry.field, "the world has no places (places: null)")
    locations = [f.label for f in pair_fluents.locations]
    all_effects = list(entity_effects) + [
        e for entry in event_file.place_event_types.values() for e in (entry.effects or ())
    ]
    achievable = _achievable(fluents, initial_present, all_effects)
    adds = {e.fluent for e in all_effects if e.pair and e.value} | set(locations)
    deletes = deleted_pair_fluents(all_effects)
    checker = _Checker(fluents, numeric, pair_fluents, achievable, signs, adds, deletes, pool=pool)
    by_label = {et.label: et for et in places.event_types}
    updated = dict(by_label)
    for label, entry in event_file.place_event_types.items():
        updated[label] = _apply_entry(entry, by_label, checker, locations, source)
    return dataclasses.replace(
        places, event_types=tuple(updated[et.label] for et in places.event_types)
    )


def _apply_entry(
    entry: ExplicitPlaceEventType,
    by_label: Mapping[str, PlaceEventType],
    checker: _Checker,
    locations: Sequence[str],
    source: str,
) -> PlaceEventType:
    def fail(message: str, where: str | None = None):
        raise ConfigError(source, where or entry.field, message)

    if entry.label not in by_label:
        fail("unknown place event type; the world has none with this label")
    if not locations:
        fail(
            "the world has no location fluent, so no place event type can be a move or an act; "
            "set pair_fluents.locations above 0"
        )
    location = entry.location
    if location is None:
        if len(locations) > 1:
            fail(
                f"the world has {len(locations)} location fluents ({', '.join(locations)}); name "
                f"the one the entry uses under location"
            )
        location = locations[0]
    elif location not in locations:
        fail(
            f"{location} is not a location fluent of the world; the location fluents are "
            f"{', '.join(locations)}",
            f"{entry.field}.location",
        )
    kind = entry.kind
    literals: list[AnyLiteral] = list(entry.precondition or ())
    seen_literals: dict[tuple, bool] = {}
    for lit in literals:
        checker.literal_ok(lit, lambda m: fail(m, f"{entry.field}.precondition"), location, kind)
        key = _literal_slot(lit, checker.pair_fluents)
        if key in seen_literals:
            fail(
                f"holds {lit.key} twice"
                if lit.numeric or seen_literals[key] == lit.value
                else f"holds {lit.key} and its negation",
                f"{entry.field}.precondition",
            )
        seen_literals[key] = lit.value
    effects: list[Effect] = list(entry.effects or ())
    seen_effects: dict[tuple, bool | float] = {}
    for i, effect in enumerate(effects):
        checker.effect_ok(
            effect,
            lambda m, i=i: fail(m, f"{entry.field}.effects[{i}]"),
            location,
            kind,
            seen_effects,
        )
        slot = (effect.role, effect.fluent) if not effect.pair else None
        if slot is not None and not effect.numeric and seen_literals.get(slot) == effect.value:
            fail(
                f"the effect {effect.text} sets a fluent to the value the precondition already "
                f"requires, so it changes nothing"
            )
        for lit in effect.condition:
            if isinstance(lit, PairLiteral):
                names = pair_literal_names(lit, checker.pair_fluents[lit.pair_fluent])
                for other in literals:
                    if isinstance(other, PairLiteral) and names & pair_literal_names(
                        other, checker.pair_fluents[other.pair_fluent]
                    ):
                        fail(
                            f"the condition of {effect.text} reads {lit.key}, which names what "
                            f"the precondition already names ({other.key})",
                            f"{entry.field}.effects[{i}]",
                        )
            elif lit.kind != "feature" and (lit.role, lit.symbol) in seen_literals:
                fail(
                    f"the condition of {effect.text} reads {lit.key}, which the precondition "
                    f"already fixes",
                    f"{entry.field}.effects[{i}]",
                )
    fluent = checker.pair_fluents[location]
    if kind == "move":
        add = Effect("agent", location, True, (), "patient")
        if pair_effect_key(add, fluent) not in seen_effects:
            effects.append(add)
        for compiled in compiled_literals(add, fluent):
            if pair_literal_key(compiled, fluent) not in seen_literals:
                literals.append(compiled)
    else:
        act = PairLiteral(PAIR_KIND, location, "agent", "patient", True, ACT_ORIGIN)
        if pair_literal_key(act, fluent) not in seen_literals:
            literals.append(act)
    # WM.68: no condition whose value the precondition fixes under the implications the
    # generator uses, the location literal included (an act's fixes SOMEOF of the place true)
    for i, effect in enumerate(effects):
        problem = fixed_condition_problem(effect, literals, checker.pair_fluents, ROLES)
        if problem is not None:
            fail(problem, f"{entry.field}.effects[{i}]")
    return dataclasses.replace(
        by_label[entry.label],
        precondition=tuple(literals),
        effects=tuple(effects),
        explicit=True,
    )


def _literal_slot(literal: AnyLiteral, pair_fluents: PairFluents) -> tuple:
    if isinstance(literal, PairLiteral):
        return pair_literal_key(literal, pair_fluents[literal.pair_fluent])
    return (literal.role, literal.fluent)


def check_place_dynamics(
    places: Places | None,
    fluents: Fluents,
    initial_present: set[tuple[str, bool]],
    entity_effects: Sequence[Effect],
    signs: set[tuple[str, int]],
    numeric: NumericFluents | None = None,
    pair_fluents: PairFluents | None = None,
    pool: ComputedPool | None = None,
    links: Links = NO_LINKS,
) -> None:
    """The invariants of the place event types' dynamics (stage c3a), raising
    :class:`ValueError` naming the place event type: a performable place event type is a move
    (exactly one add on a location fluent, of the agent at the patient, unconditional, with
    its compiled ``move`` literal) or an act (its location literal, positive, and no location
    effect); every further literal reads the agent, or ``SOMEOF`` of the place, and is
    achievable; every effect writes the agent's base fluents, and (WM.70, stage c4a) no drawn
    Boolean effect can never change the state; no literal twice; no condition whose value the
    precondition fixes under ``fixed_pair_literals`` (WM.68); and a place event type without
    dynamics has an empty precondition and no effects. With ``links`` (stage d3a, WM.82) every
    move carries the automatic endings of the scoped pair fluents, and no other ending."""
    if places is None:
        return
    numeric = numeric if numeric is not None else empty_numeric(0)
    pair_fluents = pair_fluents if pair_fluents is not None else empty_pair_fluents()
    locations = [f.label for f in pair_fluents.locations]
    all_effects = list(entity_effects) + [e for et in places.event_types for e in et.effects]
    achievable = _achievable(fluents, initial_present, all_effects)
    adds = {e.fluent for e in all_effects if e.pair and e.value} | set(locations)
    deletes = deleted_pair_fluents(all_effects)
    dead = dead_boolean_values(fluents, all_effects)
    checker = _Checker(
        fluents, numeric, pair_fluents, achievable, signs, adds, deletes, pool=pool, links=links
    )
    facts = link_facts(links, pool) if links else {}
    for et in places.event_types:
        if not et.performable:
            continue
        if links:
            missing = ending_effects(et.effects, links, facts, PLACE_EVENT_ROLE_SORTS)
            if missing:
                raise ValueError(f"{et.label}: lacks the automatic ending {missing[0].text}")
            # the carry effects and the carry literals (stage d3b, WM.85): every move on a
            # location fluent with carrying pair fluents carries them, and no other move does
            missing = carry_effects(et.effects, pair_fluents, links)
            if missing:
                raise ValueError(f"{et.label}: lacks the carry effect {missing[0].text}")
            missing_literals = carry_literals(et.effects, et.precondition, pair_fluents, links)
            if missing_literals:
                raise ValueError(f"{et.label}: lacks the carry literal {missing_literals[0].text}")
        # an event file's effects are what the file says (the dead-delete rule leaves them too)
        checker.dead = frozenset() if et.explicit else dead  # type: ignore[assignment]

        def fail(message: str, label: str = et.label):
            raise ValueError(f"{label}: {message}")

        location = et.location
        if location is None or location not in locations:
            fail("a performable place event type names a location fluent")
        kind = et.dynamics_kind
        seen_literals: dict[tuple, bool] = {}
        location_literals = 0
        for lit in et.precondition:
            checker.literal_ok(lit, fail, location, kind)
            key = _literal_slot(lit, pair_fluents)
            if key in seen_literals:
                fail(f"the precondition reads {lit.key} twice")
            seen_literals[key] = lit.value
            if (
                isinstance(lit, PairLiteral)
                and lit.kind == PAIR_KIND
                and lit.pair_fluent == location
            ):
                location_literals += 1
        if location_literals != 1:
            fail(
                "a move has its compiled literal NOT PAIRFL.k(agent, patient) and an act its "
                "location literal PAIRFL.k(agent, patient), exactly once"
            )
        seen_effects: dict[tuple, bool | float] = {}
        for effect in et.effects:
            checker.effect_ok(effect, fail, location, kind, seen_effects)
            if (
                not effect.pair
                and not effect.numeric
                and seen_literals.get((effect.role, effect.fluent)) == effect.value
            ):
                fail(f"the effect {effect.text} changes nothing")
            for lit in effect.condition:
                if isinstance(lit, PairLiteral):
                    names = pair_literal_names(lit, pair_fluents[lit.pair_fluent])
                    if any(
                        isinstance(o, PairLiteral)
                        and names & pair_literal_names(o, pair_fluents[o.pair_fluent])
                        for o in et.precondition
                    ):
                        fail(f"the condition of {effect.text} reads what the precondition names")
                elif lit.kind != "feature" and (lit.role, lit.symbol) in seen_literals:
                    fail(f"the condition of {effect.text} reads what the precondition fixes")
            problem = fixed_condition_problem(effect, et.precondition, pair_fluents, ROLES)
            if problem is not None:
                fail(problem)
        moves = sum(1 for e in et.effects if e.pair and e.value)
        if kind == "move" and moves != 1:
            fail("a move has exactly one add on its location fluent")


def with_endings(
    places: Places | None, links: Links, facts: Mapping[str, ComputedFact]
) -> Places | None:
    """The places with the automatic endings (stage d3a, WM.82) appended to the effects of
    every performable place event type that writes what a scope or a computed inclusion
    reads: a move ends the mover's pairs of every pair fluent scoped on its location fluent,
    as first and as second argument, in link order."""
    if places is None or not links.computed_inclusions:
        return places
    event_types = tuple(
        dataclasses.replace(
            et,
            effects=tuple(et.effects)
            + tuple(ending_effects(et.effects, links, facts, PLACE_EVENT_ROLE_SORTS)),
        )
        if et.performable
        else et
        for et in places.event_types
    )
    return dataclasses.replace(places, event_types=event_types)


def place_produced(places: Places | None) -> set[tuple[str, bool]]:
    """The Boolean values the place event types' effects produce (stage c3a)."""
    if places is None:
        return set()
    return {(e.fluent, bool(e.value)) for et in places.event_types for e in et.effects if e.boolean}


def place_signs(places: Places | None) -> set[tuple[str, int]]:
    """``(fluent, +1 or -1)`` for every numeric effect of the place event types."""
    if places is None:
        return set()
    return {
        (e.fluent, 1 if e.amount > 0 else -1)
        for et in places.event_types
        for e in et.effects
        if e.numeric
    }


# ---------------------------------------------------------------------------------------------
# Drawn dynamics (stage c3b)
# ---------------------------------------------------------------------------------------------

ACT_RULES_PART = "act_rules"
"""The part of ``world:place_dynamics`` the quota ``act_rules`` draws from (the stage d7b
follow-up, WM.173)."""

PLACE_DYNAMICS_STATS = (
    "drawn",
    "moves",
    "acts",
    "effects_drawn",
    "effects_redrawn",
    "effects_redrawn_dead",
    "effects_dropped_no_slot",
    "numeric_effect_replacements",
    "literals_drawn",
    "literals_redrawn",
    "literals_dropped",
    "numeric_literal_replacements",
    "pair_replacement_draws",
    "pair_replacements",
    "pair_replacements_failed",
    "pair_literals_redrawn",
    "conditions_drawn",
    "conditions_redrawn",
    "conditions_dropped",
    "pair_conditions_drawn",
    "act_rules_added",
    "act_rules_short",
)
PLACE_COMPUTED_STATS = (
    "computed_replacement_draws",
    "computed_replacements",
    "computed_replacements_failed",
    "computed_literals_redrawn",
)
PLACE_CONDITION_STATS = (
    "condition_replacement_draws",
    "condition_replacements",
    "condition_replacements_redrawn",
    "condition_replacements_failed",
)
PLACE_SPACE_STATS = (
    "adjacent_draws",
    "adjacent_added",
    "vertical_draws",
    "vertical_added",
    "vertical_up",
    "vertical_down",
    "vertical_dropped",
    "vertical_rules_added",
    "vertical_rules_short",
)
"""The counts of the moves' space literals (stage d4, WM.83), added to the dynamics statistics
only in a world with adjacency: the draws against ``adjacent_share`` and the neighbor literals
added, the draws against ``vertical_share`` and the vertical literals added (up and down), the
vertical literals the quota ``vertical_rules`` added and its shortfall (the stage d4 follow-up,
WM.131), and the vertical literals dropped because a drawn literal of the move already reads
the same comparison (a duplicate or a contradiction)."""
"""The counts of the computed literals in the place event types' drawn conditions (stage d3b,
WM.108), added to the dynamics statistics only when ``effects.computed_share`` is positive."""
"""The counts of the computed literal draws of the place event types (stage d2), added to
``places.dynamics`` when ``computed_share`` is positive."""
"""The counts of the drawn place dynamics (``places.dynamics`` of ``world_stats.yaml``): the
place event types drawn, the moves and the acts among them (after the quota ``act_rules``), the
effects and literals drawn and drawn again (a slot taken, a Boolean effect that can never change
the state, WM.70, counted apart under ``effects_redrawn_dead``, an empty effect, an unachievable
or implied literal), the Boolean effects and literals replaced by numeric ones and the literals
replaced by pair literals (the draws against the share, the replacements, and the ones that
found no pair literal), the pair literal candidates drawn again, the conditions drawn, drawn
again, and dropped, and the acts the quota ``act_rules`` made of drawn moves with its shortfall
(the stage d7b follow-up, WM.173)."""


def random_place_pair_literal(
    rng: np.random.Generator, pair_fluents: PairFluents, location: str
) -> PairLiteral:
    """One drawn pair literal a place event type can read (stage c3b), unchecked: its pair
    fluent uniformly among the pair fluents between entities and the event type's location
    fluent; on a pair fluent between entities ``SOME`` or ``SOMEOF`` of the agent (the form
    uniformly), on the location fluent ``SOMEOF`` of the place; its polarity uniformly. The
    kind of the literal is not drawn: by stage c3a's rules a place event type's ``pair``
    literal on its location fluent is its location literal, which it already has, and ``SAME``
    is never read between an entity and a place, so ``some`` is the one kind it can take."""
    pool = list(pair_fluents.between_entities) + [pair_fluents[location]]
    fluent = pool[int(rng.integers(len(pool)))]
    if fluent.location:
        return PairLiteral(PAIR_SOMEOF, fluent.label, "patient", None, bool(rng.integers(2)))
    form = PAIR_SOME if rng.integers(2) == 0 else PAIR_SOMEOF
    return PairLiteral(form, fluent.label, "agent", None, bool(rng.integers(2)))


class _PlaceDrawer:
    """Draws the dynamics of place event types from a generator, as ``_Dynamics`` draws the
    entity event types': the pools of achievable values hold the initial values and every
    effect of the world known when a literal is drawn (the entity event types', the explicit
    place entries', and the place event types drawn so far; WM.66)."""

    def __init__(
        self,
        config: Config,
        fluents: Fluents,
        numeric: NumericFluents,
        pair_fluents: PairFluents,
        features: FeatureSet,
        entity_values: np.ndarray,
        places: Places,
        initial_present: set[tuple[str, bool]],
        effects: Sequence[Effect],
        pool: ComputedPool | None = None,
        computed_rng: np.random.Generator | None = None,
        links: Links = NO_LINKS,
    ) -> None:
        assert config.place_event_types is not None
        self.links = links
        """The links (stage d3a): read for the carry literals the moves will compile."""
        self.effects_config = config.event_types.effects
        self.preconditions_config = config.event_types.preconditions
        self.pool = pool
        """What a computed literal can be drawn from (stage d2); None without pair fluents."""
        self.computed_rng = computed_rng
        """The computed literals in drawn conditions (stage d3b, WM.108): the part
        ``world:computed_conditions:places``, read only when ``effects.computed_share`` is
        positive."""
        self.move_share = config.place_event_types.move_share
        self.pair_drawable = config.pair_fluents.literal_kinds.get("some", 0) > 0
        """Whether a place event type can draw a pair literal at all: ``some`` is the one kind
        it can take, so the kind needs a positive weight in ``pair_fluents.literal_kinds``."""
        self.fluents = fluents
        self.numeric = numeric
        self.pair_fluents = pair_fluents
        self.locations = [f.label for f in pair_fluents.locations]
        self.base_labels = fluents.base_labels
        self.all_labels = fluents.labels
        self.numeric_labels = numeric.labels
        self.feature_labels = tuple(f.label for f in features.features)
        self.feature_position = {f.label: f.position for f in features.features}
        self.entity_values = entity_values
        self.places = places
        self.initial_present = set(initial_present)
        self.effects: list[Effect] = list(effects)
        """Every effect of the world known so far: the pools read them."""
        self.stats: dict[str, int] = dict.fromkeys(PLACE_DYNAMICS_STATS, 0)
        if pool is not None and self.preconditions_config.computed_share > 0:
            # the computed draws of stage d2, counted only when the share is positive, so that
            # a world without them writes its statistics as before
            self.stats.update(dict.fromkeys(PLACE_COMPUTED_STATS, 0))
        if pool is not None and computed_rng is not None and self.effects_config.computed_share > 0:
            # the computed literals in drawn conditions (stage d3b, WM.108)
            self.stats.update(dict.fromkeys(PLACE_CONDITION_STATS, 0))

    # Pools ----------------------------------------------------------------------------------

    def produced(self) -> list[tuple[str, bool]]:
        return sorted({(e.fluent, e.value) for e in self.effects if e.boolean})

    def achievable(self) -> set[tuple[str, bool]]:
        return set(self.produced()) | self.initial_present

    def signs(self) -> set[tuple[str, int]]:
        return {(e.fluent, 1 if e.amount > 0 else -1) for e in self.effects if e.numeric}

    def adds_and_deletes(self) -> tuple[set[str], set[str]]:
        adds = {e.fluent for e in self.effects if e.pair and e.value} | set(self.locations)
        deletes = deleted_pair_fluents(self.effects)
        return adds, deletes

    # Effects ---------------------------------------------------------------------------------

    def _numeric_effect(self, rng: np.random.Generator) -> Effect:
        cfg = self.effects_config
        fluent = self.numeric_labels[int(rng.integers(len(self.numeric_labels)))]
        sign = 1.0 if rng.integers(2) == 0 else -1.0
        amount = drawn(rng.uniform(cfg.numeric_amounts[0], cfg.numeric_amounts[1]))
        return Effect("agent", fluent, sign * amount)

    def _draw_effect(self, rng: np.random.Generator, forbidden: set[tuple]) -> Effect | None:
        """An effect on the agent whose slot is free and that can change the state (WM.70: a
        Boolean effect ``:= v`` on a fluent that can never be ``not v``, over every effect of
        the world known so far, is drawn again), or None after ``MAX_TRIES``."""
        share = self.effects_config.numeric_share
        dead = dead_boolean_values(self.fluents, self.effects)
        for _ in range(MAX_TRIES):
            if self.base_labels:
                fluent = self.base_labels[int(rng.integers(len(self.base_labels)))]
                effect = Effect("agent", fluent, bool(rng.integers(2)))
                if self.numeric_labels and share > 0 and rng.random() < share:
                    self.stats["numeric_effect_replacements"] += 1
                    effect = self._numeric_effect(rng)
            else:
                effect = self._numeric_effect(rng)
            if (effect.role, effect.fluent) in forbidden:
                self.stats["effects_redrawn"] += 1
                continue
            if not effect.numeric and (effect.fluent, bool(effect.value)) in dead:
                self.stats["effects_redrawn"] += 1
                self.stats["effects_redrawn_dead"] += 1
                continue
            return effect
        return None

    # Literals --------------------------------------------------------------------------------

    def _numeric_literal(
        self, rng: np.random.Generator, forbidden: set[tuple], signs: set[tuple[str, int]]
    ) -> Literal | None:
        cfg = self.preconditions_config
        for _ in range(MAX_TRIES):
            fluent = self.numeric_labels[int(rng.integers(len(self.numeric_labels)))]
            above = bool(rng.integers(2) == 0)
            fraction = cfg.numeric_thresholds[int(rng.integers(len(cfg.numeric_thresholds)))]
            threshold = self.numeric[fluent].point(fraction)
            if ("agent", fluent) in forbidden or not self.numeric.achievable(
                fluent, above, threshold, signs
            ):
                self.stats["literals_redrawn"] += 1
                continue
            return Literal("agent", fluent, above, threshold)
        return None

    def carry_slots(self, location: str) -> dict[tuple, PairLiteral]:
        """The carry literals ``with_carries`` will compile onto a move on ``location`` (stage
        d3b), by slot: one per always-carrying pair fluent scoped to it. A drawn literal of the
        move avoids their slots, and a drawn condition reads them as the precondition's (since
        stage d5b, when the attachment pair fluent is the first always-carrying pair fluent
        that generation makes); nothing without such a pair fluent."""
        found: dict[tuple, PairLiteral] = {}
        for fluent in carrying_fluents(self.pair_fluents, self.links, location):
            if fluent.carry == CARRY_ALWAYS:
                literal = carry_literal(fluent)
                found[pair_literal_key(literal, fluent)] = literal
        return found

    def _pair_literal(
        self,
        rng: np.random.Generator,
        kept: Mapping[tuple, AnyLiteral],
        effects: Sequence[Effect],
        location: str,
    ) -> PairLiteral | None:
        """A pair literal the place event type can read, drawn again while its slot is taken
        (the slot of a carry literal the move will compile included), it is not achievable, it
        clashes with a pair condition of the effects, or it is implied by, contradicts, or
        implies another pair literal of the precondition (the location literal included); None
        after ``MAX_TRIES``."""
        if not self.pair_drawable:
            return None
        adds, deletes = self.adds_and_deletes()
        kept = {**kept, **self.carry_slots(location)}
        others = [lit for lit in kept.values() if isinstance(lit, PairLiteral)]
        for _ in range(MAX_TRIES):
            literal = random_place_pair_literal(rng, self.pair_fluents, location)
            fluent = self.pair_fluents[literal.pair_fluent]
            if (
                pair_literal_key(literal, fluent) in kept
                or not pair_literal_achievable(literal, fluent, adds, deletes)
                or not precondition_literal_fits_conditions(
                    literal, effects, self.pair_fluents, ROLES
                )
                or implied_conflict(literal, others, self.pair_fluents, ROLES)
            ):
                self.stats["pair_literals_redrawn"] += 1
                continue
            return literal
        return None

    def _draw_literal(
        self,
        rng: np.random.Generator,
        kept: Mapping[tuple, AnyLiteral],
        effects: Sequence[Effect],
        location: str,
    ) -> AnyLiteral | None:
        """A precondition literal on the agent: a Boolean literal (an enabling one at
        ``enabled_share``), replaced by a numeric literal at ``numeric_share`` and by a pair
        literal at ``pair_share``; achievable, in a free slot, making no Boolean effect of the
        event type empty, and fixing nothing a condition reads."""
        cfg = self.preconditions_config
        achievable = self.achievable()
        produced = self.produced()
        signs = self.signs()
        if not achievable and not self.numeric_labels:
            return None
        forbidden = set(kept) | condition_keys(effects)
        empty = {(e.role, e.fluent, e.value) for e in effects if e.boolean}
        for _ in range(MAX_TRIES):
            if not self.all_labels:
                literal = self._numeric_literal(rng, forbidden, signs)
                if literal is None:
                    return None
                return self._maybe_pair_literal(rng, literal, kept, effects, location)
            if produced and rng.random() < cfg.enabled_share:
                fluent, value = produced[int(rng.integers(len(produced)))]
            else:
                fluent = self.all_labels[int(rng.integers(len(self.all_labels)))]
                value = bool(rng.integers(2))
            if (
                (fluent, value) not in achievable
                or ("agent", fluent) in forbidden
                or ("agent", fluent, value) in empty
            ):
                self.stats["literals_redrawn"] += 1
                continue
            literal = Literal("agent", fluent, value)
            if self.numeric_labels and cfg.numeric_share > 0 and rng.random() < cfg.numeric_share:
                numeric = self._numeric_literal(rng, forbidden, signs)
                if numeric is not None:
                    self.stats["numeric_literal_replacements"] += 1
                    literal = numeric
            return self._maybe_pair_literal(rng, literal, kept, effects, location)
        return None

    def _maybe_pair_literal(
        self,
        rng: np.random.Generator,
        literal: Literal,
        kept: Mapping[tuple, AnyLiteral],
        effects: Sequence[Effect],
        location: str,
    ) -> AnyLiteral:
        share = self.preconditions_config.pair_share
        if share <= 0 or not self.pair_drawable:
            return self._maybe_computed_literal(rng, literal, kept, effects)
        self.stats["pair_replacement_draws"] += 1
        chosen: AnyLiteral = literal
        if rng.random() < share:
            candidate = self._pair_literal(rng, kept, effects, location)
            if candidate is not None:
                self.stats["pair_replacements"] += 1
                chosen = candidate
            else:
                self.stats["pair_replacements_failed"] += 1
        return self._maybe_computed_literal(rng, chosen, kept, effects)

    def _computed_literal(
        self,
        rng: np.random.Generator,
        kept: Mapping[tuple, AnyLiteral],
        effects: Sequence[Effect],
    ) -> PairLiteral | None:
        """A computed literal the place event type can read (stage d2): among the facts an
        entity agent and a place patient fill (``SOME.PAIRFL.k.WITH.F(agent)``,
        ``SOMEOF.PAIRFL.k.WITH.F`` of either role, ``VIA.PAIRFL.k.R(agent, patient)``), drawn
        again while its slot is taken, it is not achievable, it clashes with a pair condition,
        or it is implied by, contradicts, or implies another pair literal of the precondition;
        None after ``MAX_TRIES``."""
        if self.pool is None:
            return None
        adds, deletes = self.adds_and_deletes()
        others = [lit for lit in kept.values() if isinstance(lit, PairLiteral)]
        for _ in range(MAX_TRIES):
            drawn_literal = random_computed_literal(rng, self.pool, ROLES, PLACE_EVENT_ROLE_SORTS)
            if drawn_literal is None:
                return None
            literal, _fact = drawn_literal
            fluent = self.pair_fluents[literal.pair_fluent]
            if (
                pair_literal_key(literal, fluent) in kept
                or not pair_literal_achievable(literal, fluent, adds, deletes)
                or not precondition_literal_fits_conditions(
                    literal, effects, self.pair_fluents, ROLES
                )
                or implied_conflict(literal, others, self.pair_fluents, ROLES)
            ):
                self.stats["computed_literals_redrawn"] += 1
                continue
            return literal
        return None

    def _maybe_computed_literal(
        self,
        rng: np.random.Generator,
        literal: AnyLiteral,
        kept: Mapping[tuple, AnyLiteral],
        effects: Sequence[Effect],
    ) -> AnyLiteral:
        """The literal, or a computed literal at ``computed_share`` (stage d2), drawn from the
        same generator after the other replacements; nothing is drawn with the share at 0."""
        share = self.preconditions_config.computed_share
        if share <= 0 or self.pool is None:
            return literal
        self.stats["computed_replacement_draws"] += 1
        if rng.random() < share:
            candidate = self._computed_literal(rng, kept, effects)
            if candidate is not None:
                self.stats["computed_replacements"] += 1
                return candidate
            self.stats["computed_replacements_failed"] += 1
        return literal

    def draw_literals(
        self,
        rng: np.random.Generator,
        kept: dict[tuple, AnyLiteral],
        effects: Sequence[Effect],
        location: str,
    ) -> None:
        """Draw the further precondition literals into ``kept`` (which holds the location
        literal), their number from ``preconditions.literals``."""
        if not self.all_labels and not self.numeric_labels:
            return
        n = _draw(rng, self.preconditions_config.literals)
        for _ in range(n):
            self.stats["literals_drawn"] += 1
            literal = self._draw_literal(rng, kept, effects, location)
            if literal is None:
                self.stats["literals_dropped"] += 1
                continue
            kept[_literal_slot(literal, self.pair_fluents)] = literal

    # Conditions ------------------------------------------------------------------------------

    def _static_satisfiable(self, et: PlaceEventType, condition: Sequence[Any]) -> bool:
        """Whether some able binding of the place event type (an agent able at some place)
        satisfies the condition's static literals; vacuously true for a never-able one."""
        able = self.places.requirement[et.label].any(axis=1)
        if not able.any():
            return True
        mask = np.ones(self.entity_values.shape[0], dtype=bool)
        for lit in condition:
            if isinstance(lit, ConditionLiteral) and lit.kind == "feature":
                column = self.entity_values[:, self.feature_position[lit.symbol]]
                mask &= column == int(lit.value)
        return bool((able & mask).any())

    def _condition_ok(
        self,
        et: PlaceEventType,
        effect: Effect,
        condition: tuple[AnyConditionLiteral, ...],
        kept: Mapping[tuple, AnyLiteral],
        achievable: set[tuple[str, bool]],
    ) -> bool:
        """The rules of a drawn condition (those of ``_Dynamics._condition_ok``, over the agent):
        no symbol twice; a fluent literal achievable, not on a fluent the precondition fixes,
        and not on the fluent the effect sets; a numeric literal achievable and not on a fluent
        the precondition fixes; a pair literal achievable, naming no pair or row the
        precondition names, and not fixed by the precondition; and some able binding
        satisfying the static literals."""
        keys: set[tuple] = set()
        pair_literals = [lit for lit in kept.values() if isinstance(lit, PairLiteral)]
        names = {
            name
            for lit in pair_literals
            for name in pair_literal_names(lit, self.pair_fluents[lit.pair_fluent])
        }
        fixed = fixed_pair_literals(pair_literals, self.pair_fluents, ROLES)
        adds, deletes = self.adds_and_deletes()
        for lit in condition:
            if isinstance(lit, PairLiteral):
                fluent = self.pair_fluents[lit.pair_fluent]
                key = pair_literal_key(lit, fluent)
                # ``fixed_value_of`` reads the derived values too (a computed literal whose
                # read is fixed), as ``fixed_condition_problem`` does in the final check
                if (
                    not pair_literal_achievable(lit, fluent, adds, deletes)
                    or pair_literal_names(lit, fluent) & names
                    or fixed_value_of(lit, fluent, fixed) is not None
                ):
                    return False
            else:
                key = (lit.role, lit.symbol)
                if lit.kind == "numeric":
                    assert lit.threshold is not None
                    if key in kept or not self.numeric.achievable(
                        lit.symbol, lit.value, lit.threshold, self.signs()
                    ):
                        return False
                elif lit.kind == "fluent":
                    if (
                        (lit.symbol, lit.value) not in achievable
                        or key in kept
                        or key == (effect.role, effect.fluent)
                    ):
                        return False
            if key in keys:
                return False
            keys.add(key)
        return self._static_satisfiable(et, condition)

    def _draw_condition(
        self,
        rng: np.random.Generator,
        et: PlaceEventType,
        effect: Effect,
        kept: Mapping[tuple, AnyLiteral],
        location: str,
    ) -> tuple[AnyConditionLiteral, ...] | None:
        """A condition for the effect, or None after ``MAX_TRIES`` rejected draws: the number
        of literals from ``condition_literals``, each literal's kind by the weights
        ``condition_kinds`` over the kinds the place event type can take (a static feature, a
        Boolean fluent, or a numeric threshold of the agent, or a pair literal of
        ``random_place_pair_literal``), its symbol uniformly within the kind, and its value
        uniformly."""
        kept = {**kept, **self.carry_slots(location)}
        cfg = self.effects_config
        pools: dict[str, Sequence[str]] = {
            "feature": self.feature_labels,
            "fluent": self.all_labels,
            "numeric": self.numeric_labels,
        }
        weights = {
            kind: weight
            for kind, weight in cfg.condition_kinds.items()
            if weight > 0 and (pools.get(kind) or (kind == "pair" and self.pair_drawable))
        }
        if not weights:
            return None
        fractions = self.preconditions_config.numeric_thresholds
        achievable = self.achievable()
        for _ in range(MAX_TRIES):
            count = _draw(rng, cfg.condition_literals)
            literals: list[AnyConditionLiteral] = []
            for _ in range(count):
                kind = next(iter(weights)) if len(weights) == 1 else _draw(rng, weights)
                literal: AnyConditionLiteral
                if kind == "numeric":
                    symbol = self.numeric_labels[int(rng.integers(len(self.numeric_labels)))]
                    above = bool(rng.integers(2) == 0)
                    fraction = fractions[int(rng.integers(len(fractions)))]
                    literal = ConditionLiteral(
                        "agent", symbol, above, self.numeric[symbol].point(fraction)
                    )
                elif kind == "pair":
                    self.stats["pair_conditions_drawn"] += 1
                    literal = random_place_pair_literal(rng, self.pair_fluents, location)
                else:
                    pool = pools[kind]
                    symbol = pool[int(rng.integers(len(pool)))]
                    literal = ConditionLiteral("agent", symbol, bool(rng.integers(2)))
                literals.append(literal)
            condition = tuple(literals)
            if self._condition_ok(et, effect, condition, kept, achievable):
                # the computed replacements of stage d3b (WM.108) on the accepted condition
                # (Jon's ruling WM.127)
                return self._replace_condition_literals(et, effect, condition, kept, achievable)
            self.stats["conditions_redrawn"] += 1
        return None

    def _replace_condition_literals(
        self,
        et: PlaceEventType,
        effect: Effect,
        condition: tuple[AnyConditionLiteral, ...],
        kept: Mapping[tuple, AnyLiteral],
        achievable: set[tuple[str, bool]],
    ) -> tuple[AnyConditionLiteral, ...]:
        """The accepted condition with each literal replaced, at ``effects.computed_share``
        (stage d3b, WM.108), by a computed literal over the agent and the place, drawn from the
        part ``world:computed_conditions:places`` after the condition is drawn and accepted;
        nothing is read with the share at 0. A computed literal whose static side is fixed or
        that fails the condition's rules (``_condition_ok``) in the drawn literal's place is
        drawn again, up to ``MAX_TRIES`` times, and the drawn literal kept when none fits (Jon's
        ruling WM.127), so that the share changes only the conditions that got a replacement."""
        share = self.effects_config.computed_share
        if share <= 0 or self.pool is None or self.computed_rng is None:
            return condition
        rng = self.computed_rng
        literals = list(condition)
        for i in range(len(literals)):
            self.stats["condition_replacement_draws"] += 1
            if rng.random() >= share:
                continue
            replaced = False
            for _ in range(MAX_TRIES):
                drawn = random_computed_literal(rng, self.pool, ROLES, PLACE_EVENT_ROLE_SORTS)
                if drawn is None:
                    break
                candidate = tuple(literals[:i]) + (drawn[0],) + tuple(literals[i + 1 :])
                if self.pool.static_problem(drawn[1]) is None and self._condition_ok(
                    et, effect, candidate, kept, achievable
                ):
                    literals[i] = drawn[0]
                    replaced = True
                    break
                self.stats["condition_replacements_redrawn"] += 1
            if replaced:
                self.stats["condition_replacements"] += 1
            else:
                self.stats["condition_replacements_failed"] += 1
        return tuple(literals)

    # One place event type --------------------------------------------------------------------

    def draw(
        self, et: PlaceEventType, rng: np.random.Generator, kind: str | None = None
    ) -> PlaceEventType:
        """The place event type with its dynamics drawn from ``rng``: the kind, the location
        fluent, the effects (a move's add first), the further literals, and the conditions, in
        that order; the compiled ``move`` literal or the ``act`` literal last in the
        precondition. With ``kind`` (``move`` or ``act``) the kind is fixed and not drawn: the
        quota ``act_rules`` draws a move again as an act (WM.173)."""
        cfg = self.effects_config
        self.stats["drawn"] += 1
        move = kind == "move" if kind is not None else bool(rng.random() < self.move_share)
        location = self.locations[int(rng.integers(len(self.locations)))]
        fluent = self.pair_fluents[location]
        self.stats["moves" if move else "acts"] += 1
        effects: dict[tuple, Effect] = {}
        if move:
            add = Effect("agent", location, True, (), "patient")
            effects[pair_effect_key(add, fluent)] = add
            fixed = compiled_literals(add, fluent)[0]
        else:
            fixed = PairLiteral(PAIR_KIND, location, "agent", "patient", True, ACT_ORIGIN)
        if self.base_labels or self.numeric_labels:
            n = _draw(rng, cfg.count) - (1 if move else 0)
            for _ in range(max(n, 0)):
                self.stats["effects_drawn"] += 1
                effect = self._draw_effect(rng, set(effects))
                if effect is None:
                    self.stats["effects_dropped_no_slot"] += 1
                    continue
                effects[(effect.role, effect.fluent)] = effect
        kept: dict[tuple, AnyLiteral] = {pair_literal_key(fixed, fluent): fixed}
        self.draw_literals(rng, kept, tuple(effects.values()), location)
        if cfg.conditional_share > 0 and (self.base_labels or self.numeric_labels):
            for key, effect in list(effects.items()):
                if effect.pair:
                    continue
                self.stats["conditions_drawn"] += 1
                if rng.random() >= cfg.conditional_share:
                    continue
                condition = self._draw_condition(rng, et, effect, kept, location)
                if condition is None:
                    self.stats["conditions_dropped"] += 1
                    continue
                effects[key] = Effect(effect.role, effect.fluent, effect.value, condition)
        self.effects.extend(effects.values())
        return dataclasses.replace(
            et,
            precondition=_ordered_precondition(kept, fixed, fluent),
            effects=tuple(effects.values()),
        )

    def redraw(self, et: PlaceEventType, rng: np.random.Generator) -> PlaceEventType:
        """The place event type with its further precondition literals drawn again from
        ``rng`` (its own part of ``world:place_dynamics``), keeping its kind, its location
        fluent, its location literal, and its effects with their conditions."""
        location = et.location
        assert location is not None
        fluent = self.pair_fluents[location]
        fixed = next(
            lit
            for lit in et.precondition
            if isinstance(lit, PairLiteral)
            and lit.kind == PAIR_KIND
            and lit.pair_fluent == location
        )
        kept: dict[tuple, AnyLiteral] = {pair_literal_key(fixed, fluent): fixed}
        # the space literals of stage d4 stay too, and the redrawn literals avoid them
        space = tuple(
            lit
            for lit in et.precondition
            if isinstance(lit, PairLiteral) and lit.origin in SPACE_ORIGINS
        )
        for lit in space:
            kept[pair_literal_key(lit, self.pair_fluents[lit.pair_fluent])] = lit
        self.draw_literals(rng, kept, et.effects, location)
        return dataclasses.replace(
            et, precondition=_ordered_precondition(kept, fixed, fluent, space)
        )


def _ordered_precondition(
    kept: Mapping[tuple, AnyLiteral],
    fixed: PairLiteral,
    fluent,
    trailing: Sequence[AnyLiteral] = (),
) -> tuple[AnyLiteral, ...]:
    """The further literals in draw order, then the location literal, then ``trailing`` (the
    space literals of stage d4, which follow the location literal)."""
    key = pair_literal_key(fixed, fluent)
    skip = {key} | {
        pair_literal_key(lit, fluent) for lit in trailing if isinstance(lit, PairLiteral)
    }
    return tuple(lit for k, lit in kept.items() if k not in skip) + (fixed,) + tuple(trailing)


def vertical_scalars(places: Places) -> tuple[str, ...]:
    """The place scalars a vertical move may compare on (stage d4, WM.83): height
    (``PLACECOORDINATE.3``, with three dimensions) and the ordinary place scalars, the two map
    coordinates left out; a scalar on which every place has one value is left out too, since
    no move could then go up or down on it. In label order: the ordinary scalars, then
    height."""
    space = places.space
    if space is None:
        return ()
    labels = list(places.taxonomy.features.scalar_labels)
    values = places.taxonomy.instances.scalars.reshape(places.count, -1)
    found = [label for j, label in enumerate(labels) if np.unique(values[:, j]).size >= 2]
    if space.height is not None and np.unique(space.coordinates[:, 2]).size >= 2:
        found.append(space.height)
    return tuple(found)


def with_space_literals(
    places: Places | None,
    config: Config,
    pair_fluents: PairFluents | None,
    rng: np.random.Generator,
    quota_rng: np.random.Generator | None = None,
) -> Places | None:
    """The places with the space literals of stage d4 (WM.83) appended to every drawn move, in
    label order, from ``rng`` (``world:coordinates``, after the coordinates): at
    ``place_event_types.adjacent_share`` the neighbor literal
    ``VIA.PAIRFL.loc.PLACERELATION.ADJACENT(agent, patient)`` (origin ``adjacent``), then at
    ``place_event_types.vertical_share`` a vertical literal (origin ``vertical``): up
    (``VIA.PAIRFL.loc.LOWER.S(agent, patient)``, the mover's place lower than the target) or down
    (``HIGHER.S``) with equal chance, ``S`` uniform among ``vertical_scalars``. A vertical literal
    that reads a comparison a drawn literal of the move already reads (a duplicate or a
    contradiction) is dropped and counted. Then the quota ``place_event_types.vertical_rules`` (the
    stage d4 follow-up, Jon's ruling WM.131) is a floor: where fewer drawn moves than the quota are
    vertical after the share draws, that many more drawn moves without a vertical literal get one,
    drawn uniformly without replacement from ``quota_rng`` (the part
    ``world:coordinates:vertical_rules``) in label order, each with its direction uniform and its
    scalar uniform among the vertical scalars the move does not read yet; the shortfall is counted
    when fewer moves qualify (no move, no scalar to climb). The share's draws are not changed by the
    quota. The literals follow the location literal; the carry literals (``with_carries``) come
    after them. A move an event file gave keeps the file's precondition. Nothing is drawn without
    ``places.space``, without location fluents, or with both shares and the quota at 0; the counts
    go to ``Places.dynamics_stats``."""
    if places is None or places.space is None or pair_fluents is None:
        return places
    if not pair_fluents.locations:
        return places
    settings = config.place_event_types
    assert settings is not None
    stats = dict(places.dynamics_stats)
    stats.update(dict.fromkeys(PLACE_SPACE_STATS, 0))
    scalars = vertical_scalars(places)
    event_types = []
    for et in places.event_types:
        if not et.move or et.explicit:
            event_types.append(et)
            continue
        location = et.location
        assert location is not None
        fluent = pair_fluents[location]
        added: list[PairLiteral] = []
        stats["adjacent_draws"] += 1
        if rng.random() < settings.adjacent_share:
            added.append(
                PairLiteral(
                    COMPUTED_VIA,
                    location,
                    "agent",
                    "patient",
                    True,
                    ADJACENT_ORIGIN,
                    via_label(location, FORWARD, ADJACENT),
                )
            )
            stats["adjacent_added"] += 1
        if scalars:
            stats["vertical_draws"] += 1
            if rng.random() < settings.vertical_share:
                up = bool(rng.integers(2) == 0)
                scalar = scalars[int(rng.integers(len(scalars)))]
                relation = f"{LOWER if up else HIGHER}.{scalar}"
                literal = PairLiteral(
                    COMPUTED_VIA,
                    location,
                    "agent",
                    "patient",
                    True,
                    VERTICAL_ORIGIN,
                    via_label(location, FORWARD, relation),
                )
                taken = {
                    pair_literal_key(lit, fluent)
                    for lit in et.precondition
                    if isinstance(lit, PairLiteral) and lit.pair_fluent == location
                }
                reads = _reads_scalar(et, location, scalar)
                if pair_literal_key(literal, fluent) in taken or reads:
                    stats["vertical_dropped"] += 1
                else:
                    added.append(literal)
                    stats["vertical_added"] += 1
                    stats["vertical_up" if up else "vertical_down"] += 1
        if not added:
            event_types.append(et)
            continue
        event_types.append(
            dataclasses.replace(et, precondition=tuple(et.precondition) + tuple(added))
        )
    # the quota vertical_rules (the stage d4 follow-up, WM.131), from its own part
    quota = settings.vertical_rules
    if quota > 0 and quota_rng is not None:
        candidates: list[tuple[int, list[str]]] = []
        vertical_already = 0
        for index, et in enumerate(event_types):
            if not et.move or et.explicit or et.location is None:
                continue
            if any(
                isinstance(lit, PairLiteral) and lit.origin == VERTICAL_ORIGIN
                for lit in et.precondition
            ):
                vertical_already += 1
                continue
            free = [s for s in scalars if not _reads_scalar(et, et.location, s)]
            if free:
                candidates.append((index, free))
        count = min(max(quota - vertical_already, 0), len(candidates))
        stats["vertical_rules_short"] = max(quota - vertical_already - count, 0)
        if count:
            chosen = sorted(
                int(i) for i in quota_rng.choice(len(candidates), size=count, replace=False)
            )
            for c in chosen:
                index, free = candidates[c]
                et = event_types[index]
                assert et.location is not None
                up = bool(quota_rng.integers(2) == 0)
                scalar = free[int(quota_rng.integers(len(free)))]
                relation = f"{LOWER if up else HIGHER}.{scalar}"
                literal = PairLiteral(
                    COMPUTED_VIA,
                    et.location,
                    "agent",
                    "patient",
                    True,
                    VERTICAL_ORIGIN,
                    via_label(et.location, FORWARD, relation),
                )
                event_types[index] = dataclasses.replace(
                    et, precondition=tuple(et.precondition) + (literal,)
                )
                stats["vertical_rules_added"] += 1
    return dataclasses.replace(places, event_types=tuple(event_types), dynamics_stats=stats)


def _reads_scalar(et: PlaceEventType, location: str, scalar: str) -> bool:
    """Whether a literal of the move already reads a comparison of the places on ``scalar``
    through the location fluent (a vertical literal on it would duplicate or contradict it)."""
    return any(
        isinstance(lit, PairLiteral)
        and lit.computed
        and lit.fact is not None
        and lit.fact.endswith(f".{scalar}")
        and lit.fact.startswith(f"VIA.{location}.")
        for lit in et.precondition
    )


def _drawer(
    places: Places,
    config: Config,
    fluents: Fluents,
    numeric: NumericFluents | None,
    pair_fluents: PairFluents | None,
    features: FeatureSet,
    entity_values: np.ndarray,
    initial_present: set[tuple[str, bool]],
    effects: Sequence[Effect],
    pool: ComputedPool | None = None,
    computed_rng: np.random.Generator | None = None,
    links: Links = NO_LINKS,
) -> _PlaceDrawer:
    return _PlaceDrawer(
        config,
        fluents,
        numeric if numeric is not None else empty_numeric(0),
        pair_fluents if pair_fluents is not None else empty_pair_fluents(),
        features,
        entity_values,
        places,
        initial_present,
        effects,
        pool,
        computed_rng,
        links=links,
    )


def draw_place_dynamics(
    places: Places | None,
    config: Config,
    rng: np.random.Generator,
    fluents: Fluents,
    numeric: NumericFluents | None,
    pair_fluents: PairFluents | None,
    features: FeatureSet,
    entity_values: np.ndarray,
    initial_present: set[tuple[str, bool]],
    entity_effects: Sequence[Effect],
    pool: ComputedPool | None = None,
    computed_rng: np.random.Generator | None = None,
    links: Links = NO_LINKS,
    quota_rng: np.random.Generator | None = None,
) -> Places | None:
    """The places with the dynamics of every place event type without an event-file entry
    drawn from ``rng`` (``world:place_dynamics``), in label order (stage c3b); nothing is drawn
    in a world without location fluents, or without places. ``entity_effects`` are the effects
    of the entity event types; the explicit entries' effects are read off ``places``. The
    counts of the draws go to ``Places.dynamics_stats``. ``computed_rng`` (stage d3b, WM.108)
    is the part ``world:computed_conditions:places``, read at ``effects.computed_share``.
    Then the quota ``place_event_types.act_rules`` (the stage d7b follow-up, Jon's ruling
    WM.173) is a floor: where fewer place event types than the quota are acts after the kind
    draws (the event file's acts counted), that many drawn moves, chosen uniformly without
    replacement from ``quota_rng`` (the part ``world:place_dynamics:act_rules``) in label
    order, have their dynamics drawn again from the same part with the kind fixed to act; the
    shortfall is recorded when fewer drawn moves exist, and the share's kind draws of the other
    place event types do not change."""
    if places is None or pair_fluents is None or not pair_fluents.locations:
        return places
    explicit = [e for et in places.event_types for e in et.effects]
    drawer = _drawer(
        places,
        config,
        fluents,
        numeric,
        pair_fluents,
        features,
        entity_values,
        initial_present,
        list(entity_effects) + explicit,
        pool,
        computed_rng,
        links=links,
    )
    event_types = [et if et.performable else drawer.draw(et, rng) for et in places.event_types]
    # the quota act_rules (the stage d7b follow-up, WM.173), from its own part
    quota = config.place_event_types.act_rules if config.place_event_types is not None else 0
    if quota > 0 and quota_rng is not None:
        acts = sum(1 for et in event_types if et.act)
        drawn_moves = [
            index
            for index, (before, et) in enumerate(zip(places.event_types, event_types, strict=True))
            if not before.performable and et.move
        ]
        count = min(max(quota - acts, 0), len(drawn_moves))
        drawer.stats["act_rules_short"] = max(quota - acts - count, 0)
        if count:
            chosen = sorted(
                int(i) for i in quota_rng.choice(len(drawn_moves), size=count, replace=False)
            )
            for c in chosen:
                index = drawn_moves[c]
                event_types[index] = drawer.draw(places.event_types[index], quota_rng, kind="act")
                # the move's draw is replaced, not added: the counts of place event types drawn
                # and of moves give the kinds the world ends with
                drawer.stats["drawn"] -= 1
                drawer.stats["moves"] -= 1
                drawer.stats["act_rules_added"] += 1
    return dataclasses.replace(
        places, event_types=tuple(event_types), dynamics_stats=dict(drawer.stats)
    )


def redraw_place_preconditions(
    places: Places,
    labels: Sequence[str],
    config: Config,
    parts: Mapping[str, np.random.Generator],
    fluents: Fluents,
    numeric: NumericFluents | None,
    pair_fluents: PairFluents | None,
    features: FeatureSet,
    entity_values: np.ndarray,
    initial_present: set[tuple[str, bool]],
    entity_effects: Sequence[Effect],
    pool: ComputedPool | None = None,
    links: Links = NO_LINKS,
) -> Places:
    """The places with the further precondition literals of the named place event types drawn
    again, each from its own generator (the part ``world:place_dynamics:<label>``), as
    ``define`` redraws a place event type that was never legal in the statistics episodes; the
    kind, the location fluent, the location literal, and the effects with their conditions
    stay, and no other place event type changes."""
    all_effects = list(entity_effects) + [e for et in places.event_types for e in et.effects]
    drawer = _drawer(
        places,
        config,
        fluents,
        numeric,
        pair_fluents,
        features,
        entity_values,
        initial_present,
        all_effects,
        pool,
        links=links,
    )
    redrawn = {label: drawer.redraw(places.event_type(label), parts[label]) for label in labels}
    return dataclasses.replace(
        places, event_types=tuple(redrawn.get(et.label, et) for et in places.event_types)
    )


__all__ = [
    "ACT_RULES_PART",
    "PLACE_CONDITION_STATS",
    "PLACE_DYNAMICS_STATS",
    "PLACE_SPACE_STATS",
    "apply_place_dynamics",
    "check_place_dynamics",
    "draw_place_dynamics",
    "place_produced",
    "place_signs",
    "random_place_pair_literal",
    "redraw_place_preconditions",
    "vertical_scalars",
    "with_endings",
    "with_space_literals",
]
