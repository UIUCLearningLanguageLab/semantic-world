"""Drawing computed literals (stage d2, ``docs/specs/WORLD_PHASE_D.md``, "Computed facts"):
what the generator can draw a computed literal from, and the draw itself.

A computed literal of a precondition replaces a drawn literal at
``event_types.preconditions.computed_share``, from the stream ``world:computed``, after every
existing replacement (the numeric one, then the pair one). The pool (``ComputedPool``) holds
what the world offers: its pair fluents, the static Boolean features of each sort that some
individual has and some lacks (a feature every individual has, or none has, would make the
literal fixed), and the static relations of each sort that hold between some two individuals
(``LOWER.<scalar>`` and ``HIGHER.<scalar>`` on a scalar with two distinct values). The candidates
for an event type are every fact of forms 1 to 3 its roles can fill, by their sorts: a two-place
event type between entities can read ``PARTNERS.PAIRFL.k.R`` on a functional pair fluent whose
partners carry a relation (in stage d2 the location fluent, whose partners are places with
scalars), ``SOME.PAIRFL.k.WITH.F`` and ``SOMEOF.PAIRFL.k.WITH.F`` of either role, and a place
event type can read ``VIA.PAIRFL.k.R(agent, patient)`` (the agent's place stands in ``R`` to the
bound place), ``SOME.PAIRFL.k.WITH.F(agent)``, and ``SOMEOF.PAIRFL.k.WITH.F(patient)`` (some
entity at the place has ``F``). The draw is uniform over the forms that have a candidate, then
uniform over that form's candidates, then uniform over the polarity. The checks on the drawn
literal (achievable, a free slot, fitting the conditions, no implication) are the caller's, as
for a pair literal.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from semantic_world.world.computed import (
    ADJACENT,
    BUILT_FORMS,
    CHAIN,
    HIGHER,
    LOWER,
    PARTNER_RELATED_TO,
    PARTNER_WITH,
    PARTNERS_RELATED,
    ComputedFact,
    StaticRelation,
    fact_from_label,
    parse_relation,
    partners_fact,
    via_fact,
    with_fact,
)
from semantic_world.world.computed import BACKWARD as BACKWARD_DIRECTION
from semantic_world.world.computed import FORWARD as FORWARD_DIRECTION
from semantic_world.world.dynamics import (
    COMPUTED_CHAIN,
    COMPUTED_PARTNERS,
    COMPUTED_VIA,
    COMPUTED_WITH,
    PairLiteral,
)
from semantic_world.world.errors import WorldError
from semantic_world.world.pair_fluents import PairFluents, empty_pair_fluents
from semantic_world.world.places import Places
from semantic_world.world.sorts import ENTITY_SORT, PLACE_SORT
from semantic_world.world.statics import StaticWorld

KIND_OF_FORM = {
    PARTNERS_RELATED: COMPUTED_PARTNERS,
    PARTNER_WITH: COMPUTED_WITH,
    PARTNER_RELATED_TO: COMPUTED_VIA,
    CHAIN: COMPUTED_CHAIN,
}
"""The literal kind of each form (``SAME``, form 1 with the relation ``null``, is drawn as a
pair literal of the kind ``same`` and keeps its kind ``pair_same``). The chain (stage d6) is
never drawn from the pool; its kind serves the compiled literals and the event files."""


@dataclass(frozen=True)
class Candidate:
    """A computed fact an event type's roles can fill, with the roles in argument order."""

    fact: ComputedFact
    roles: tuple[str, ...]

    def literal(self, value: bool) -> PairLiteral:
        second = self.roles[1] if len(self.roles) == 2 else None
        return PairLiteral(
            KIND_OF_FORM[self.fact.form],
            self.fact.pair_fluent,
            self.roles[0],
            second,
            value,
            None,
            self.fact.label,
        )


@dataclass
class ComputedPool:
    """What computed literals can be drawn from in one world (see the module docstring)."""

    pair_fluents: PairFluents
    feature_sorts: dict[str, str]
    """Every static Boolean feature of the world, by label, to its sort."""
    feature_values: dict[str, np.ndarray]
    """Each static Boolean feature's values over its sort's individuals, as bool."""
    scalar_sorts: dict[str, str]
    """Every scalar of the world, by label, to its sort."""
    relations: dict[str, tuple[StaticRelation, ...]]
    """The static relations of each sort that hold between some two of its individuals."""
    held_relations: frozenset[str] = frozenset()
    """The relations that hold between some two individuals but are never drawn from the pool
    (stage d4): ``PLACERELATION.ADJACENT`` and ``LOWER`` and ``HIGHER`` on the coordinates,
    which the moves and the ``partners`` kind read from their own stream, so that the pool's
    draws stay what they were without space."""
    _candidates: dict[tuple, dict[str, tuple[Candidate, ...]]] = field(default_factory=dict)

    def fact(self, label: str) -> ComputedFact:
        """The declared fact a label names, checked against the world's pair fluents,
        scalars, and features (``fact_from_label``)."""
        return fact_from_label(label, self.pair_fluents, self.scalar_sorts, self.feature_sorts)

    def features(self, sort: str) -> tuple[str, ...]:
        """The static features of a sort that some individual has and some lacks, in label
        order."""
        return tuple(
            label
            for label, feature_sort in self.feature_sorts.items()
            if feature_sort == sort and self._both_values(label)
        )

    def _both_values(self, feature: str) -> bool:
        column = self.feature_values[feature]
        return bool(column.any()) and not bool(column.all())

    def static_problem(self, fact: ComputedFact) -> str | None:
        """Why a fact's static side makes it fixed, or None: a feature of form 2 that every
        individual of the partners' sort has, or none has; a relation of forms 1 and 3 that
        holds between no two individuals."""
        if fact.form == PARTNER_WITH:
            assert fact.feature is not None
            column = self.feature_values.get(fact.feature)
            if column is None:
                return f"{fact.feature} is not a static feature of the world"
            if not column.any():
                return (
                    f"no {self.feature_sorts[fact.feature]} has {fact.feature}, so {fact.label} "
                    f"never holds"
                )
            if column.all():
                return (
                    f"every {self.feature_sorts[fact.feature]} has {fact.feature}, so "
                    f"{fact.label} is SOME or SOMEOF on {fact.pair_fluent} under another name"
                )
            return None
        if fact.relation is None:
            return None
        if fact.relation in self.held_relations:
            return None
        sort = self.pair_fluents[fact.pair_fluent].signature[fact.partner_position]  # type: ignore[index]
        if not any(r.label == fact.relation for r in self.relations.get(sort, ())):
            return (
                f"the relation {fact.relation} holds between no two {sort}s of the world, so "
                f"{fact.label} never holds"
            )
        return None

    def candidates(
        self, roles: Sequence[str], role_sorts: Mapping[str, str]
    ) -> dict[str, tuple[Candidate, ...]]:
        """The facts the roles can fill, by form, in a fixed order (pair fluent, then direction,
        then feature or relation, then the roles)."""
        key = tuple((role, role_sorts[role]) for role in roles)
        found = self._candidates.get(key)
        if found is None:
            found = self._enumerate(roles, role_sorts)
            self._candidates[key] = found
        return found

    def _enumerate(
        self, roles: Sequence[str], role_sorts: Mapping[str, str]
    ) -> dict[str, tuple[Candidate, ...]]:
        partners: list[Candidate] = []
        with_: list[Candidate] = []
        via: list[Candidate] = []
        ordered_pairs = [(x, y) for x in roles for y in roles if x != y]
        for fluent in self.pair_fluents:
            assert fluent.signature is not None
            first_sort, second_sort = fluent.signature
            # form 1: both roles are of the first sort, the pair fluent is functional, and the
            # partners' sort has a relation
            if fluent.functional:
                for relation in self.relations.get(second_sort, ()):
                    fact = partners_fact(fluent, relation)
                    for x, y in ordered_pairs:
                        if role_sorts[x] == first_sort and role_sorts[y] == first_sort:
                            partners.append(Candidate(fact, (x, y)))
            # form 2: the role is of the read sort, and the partners' sort has a feature
            directions = [(FORWARD_DIRECTION, first_sort, second_sort)]
            if not fluent.symmetric:
                directions.append((BACKWARD_DIRECTION, second_sort, first_sort))
            for direction, read_sort, partner_sort in directions:
                for feature in self.features(partner_sort):
                    fact = with_fact(fluent, direction, feature, partner_sort)
                    for x in roles:
                        if role_sorts[x] == read_sort:
                            with_.append(Candidate(fact, (x,)))
            # form 3: the first role is of the read sort, the second of the partners' sort,
            # which has a relation
            for direction, read_sort, partner_sort in directions:
                for relation in self.relations.get(partner_sort, ()):
                    fact = via_fact(fluent, direction, relation)
                    for x, y in ordered_pairs:
                        if role_sorts[x] == read_sort and role_sorts[y] == partner_sort:
                            via.append(Candidate(fact, (x, y)))
        return {
            PARTNERS_RELATED: tuple(partners),
            PARTNER_WITH: tuple(with_),
            PARTNER_RELATED_TO: tuple(via),
        }

    def drawable(self, roles: Sequence[str], role_sorts: Mapping[str, str]) -> bool:
        return any(self.candidates(roles, role_sorts).values())


def _relations_of(
    scalar_labels: Sequence[str], scalars: np.ndarray, sort: str
) -> tuple[StaticRelation, ...]:
    """``LOWER`` and ``HIGHER`` on each scalar of a sort with two distinct values."""
    found: list[StaticRelation] = []
    scalar_sorts = dict.fromkeys(scalar_labels, sort)
    for j, label in enumerate(scalar_labels):
        if scalars.shape[0] < 2 or np.unique(scalars[:, j]).size < 2:
            continue
        for head in (LOWER, HIGHER):
            found.append(parse_relation(f"{head}.{label}", scalar_sorts))
    return tuple(found)


def computed_pool(
    statics: StaticWorld | None, places: Places | None, pair_fluents: PairFluents | None
) -> ComputedPool | None:
    """The pool of one world, or None without statics or pair fluents (nothing can be drawn,
    and no label can be resolved)."""
    if statics is None or pair_fluents is None or not len(pair_fluents):
        return None
    feature_sorts: dict[str, str] = {}
    feature_values: dict[str, np.ndarray] = {}
    scalar_sorts: dict[str, str] = {}
    relations: dict[str, tuple[StaticRelation, ...]] = {}
    taxonomy = statics.taxonomy
    for feature in taxonomy.features.features:
        feature_sorts[feature.label] = ENTITY_SORT
        feature_values[feature.label] = np.asarray(
            taxonomy.instances.values[:, feature.position], dtype=bool
        )
    scalar_sorts.update(dict.fromkeys(taxonomy.features.scalar_labels, ENTITY_SORT))
    relations[ENTITY_SORT] = _relations_of(
        taxonomy.features.scalar_labels, taxonomy.instances.scalars, ENTITY_SORT
    )
    if places is not None:
        place_taxonomy = places.taxonomy
        for feature in place_taxonomy.features.features:
            feature_sorts[feature.label] = PLACE_SORT
            feature_values[feature.label] = np.asarray(
                place_taxonomy.instances.values[:, feature.position], dtype=bool
            )
        scalar_sorts.update(dict.fromkeys(place_taxonomy.features.scalar_labels, PLACE_SORT))
        relations[PLACE_SORT] = _relations_of(
            place_taxonomy.features.scalar_labels, place_taxonomy.instances.scalars, PLACE_SORT
        )
        if places.space is not None:
            # stage d4: the coordinates are place scalars for a fact's resolution, and the
            # adjacency relation is known by its sort; neither is drawn from the pool, so the
            # relations of the place sort stay what they were without space (WM.109's
            # pattern). A literal over them from an event file or from the space draws is
            # accepted when its relation holds between two places: those relations are held.
            scalar_sorts.update(dict.fromkeys(places.space.labels, PLACE_SORT))
            scalar_sorts[ADJACENT] = PLACE_SORT
            held = {
                r.label
                for r in _relations_of(places.space.labels, places.space.coordinates, PLACE_SORT)
            }
            if places.space.adjacency.any():
                held.add(ADJACENT)
            return ComputedPool(
                pair_fluents,
                feature_sorts,
                feature_values,
                scalar_sorts,
                relations,
                frozenset(held),
            )
    return ComputedPool(pair_fluents, feature_sorts, feature_values, scalar_sorts, relations)


def empty_pool() -> ComputedPool:
    return ComputedPool(empty_pair_fluents(), {}, {}, {}, {})


def random_computed_literal(
    rng: np.random.Generator,
    pool: ComputedPool,
    roles: Sequence[str],
    role_sorts: Mapping[str, str],
) -> tuple[PairLiteral, ComputedFact] | None:
    """One drawn computed literal over the roles, unchecked: its form uniformly among the forms
    with a candidate, the candidate uniformly within the form, its polarity uniformly; None
    when the roles can fill no computed fact."""
    candidates = pool.candidates(roles, role_sorts)
    forms = [form for form in BUILT_FORMS if candidates[form]]
    if not forms:
        return None
    form = forms[int(rng.integers(len(forms)))]
    options = candidates[form]
    chosen = options[int(rng.integers(len(options)))]
    return chosen.literal(bool(rng.integers(2))), chosen.fact


def resolve_fact(pool: ComputedPool | None, literal: PairLiteral) -> ComputedFact:
    """The fact a computed literal names, resolved through the pool; a WorldError names what
    is wrong (no pool, an unknown pair fluent, relation, or feature, or a fixed static side)."""
    if pool is None:
        raise WorldError(
            f"{literal.key} reads a computed fact, but the world has no pair fluents to compute "
            f"it from"
        )
    assert literal.fact is not None
    fact = pool.fact(literal.fact)
    problem = pool.static_problem(fact)
    if problem is not None:
        raise WorldError(problem)
    return fact


def facts_of_literals(pool: ComputedPool | None, literals: Sequence[Any]) -> list[ComputedFact]:
    """The facts the computed literals among ``literals`` name, each once, in first-read order."""
    found: dict[str, ComputedFact] = {}
    for lit in literals:
        if isinstance(lit, PairLiteral) and lit.computed and lit.fact not in found:
            found[lit.fact] = resolve_fact(pool, lit)  # type: ignore[index]
    return list(found.values())


__all__ = [
    "KIND_OF_FORM",
    "Candidate",
    "ComputedPool",
    "computed_pool",
    "empty_pool",
    "facts_of_literals",
    "random_computed_literal",
    "resolve_fact",
]
