"""The runtime: ``derive``, ``able``, ``legal``, ``legal_bindings``, and ``apply``.

The runtime is a small interpreter of a :class:`RuntimeDefinition` (``docs/specs/
WORLD_AND_LANGUAGE.md``, "The runtime's operations"). Every operation evaluates the matrix layers
of the definition (REL.18), vectorized over all the given entities or bindings at once. Nothing
here reads a truth table. The runtime draws no random number and chooses no event: the same
definition, state, and events always give the same result.

Entities are referred to by index into the definition's entities table, and bindings are tuples
of entity indices in role order (``(agent,)`` or ``(agent, patient)``). A :class:`State` holds
every entity's base fluents at one time point. ``apply`` takes the state at ``TIME.k`` and the
events of step k to the state at ``TIME.k+1``: every event must be legal, the events must not
interfere, every effect whose condition holds in the state at ``TIME.k`` is applied (an effect
without a condition always is), unwritten base fluents keep their values (inertia), and derived
fluents are never carried over, only recomputed. Non-interference counts every effect as a write
of its fluent, whether or not its condition holds, and counts what a condition reads beside what
a precondition reads (stage b1).

Since stage b2 a state also holds every entity's numeric fluents (float64), a precondition or a
condition may read a numeric threshold, a derived fluent may read one through its rule, and an
effect may add a constant to a numeric fluent or subtract one. Within a step each numeric value
becomes ``clamp(clamp(v + e) + d)``: the one effect that wrote it (non-interference allows at
most one), then the drift, each clamped to the range, in float64. ``apply_step`` also returns
the values after the effects and before the drift, which histories record. The comparisons of
"Phase (b): the world" (``greater``, ``above``, ``below``, ``increase``, ``decrease``) are judged
on demand by direct arithmetic on the values, for entities or category means.

Since stage c2a (``docs/specs/WORLD_PHASE_C.md``, "The runtime") a state also holds, for each
pair fluent, the set of its pairs among the entities, as a Boolean matrix whose rows are the
entities and whose columns are the fluent's targets (entities; places for a location fluent,
stage c3a). ``derive`` computes the pair literals ``SOME`` and ``SOMEOF`` before the matrices;
``legal`` judges the pair literals of a precondition over the binding; ``apply`` writes the pairs
its effects add or delete, both directions of a symmetric pair, and checks every profile after
the step (:class:`ProfileViolationError`, which a correct definition never raises). An event reads
the pairs, rows, and columns its precondition and conditions read, through the cones of derived
fluents, and writes the pairs its effects write; two events interfere when one writes a pair the
other writes or reads, a row or a column counting as every pair in it.

Since stage c3a a location fluent (a total pair fluent, from entities to places) has a matrix of
shape ``(entities, places)``: ``PAIRFL.k(agent, patient)`` and ``SOMEOF.PAIRFL.k(patient)`` are
judged for a place event type's binding, an entity and a place, and ``SAME.PAIRFL.k(agent,
patient)`` for two entities (at the same place); ``apply`` applies an add on a location fluent
as the total functional replacement, deleting the old pair of the row in the same step, and
checks that every entity is at exactly one place; for non-interference the add writes the whole
row of its entity, and ``SOMEOF`` of a place reads the place's column.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from semantic_world.world.carry import carry_candidates, carry_group
from semantic_world.world.computed import ADJACENT, parse_relation
from semantic_world.world.definition import (
    COUNT_THRESHOLD_KIND,
    EventTypeRecord,
    RuntimeDefinition,
)
from semantic_world.world.dynamics import (
    CARRY_CONDITION_ROLES,
    CARRY_ROLES,
    COMPUTED_CHAIN,
    COMPUTED_PARTNERS,
    COMPUTED_VIA,
    COMPUTED_WITH,
    PAIR_KIND,
    PAIR_SAME,
    PAIR_SOME,
    PAIR_SOMEOF,
    TARGET_ROLE,
    Effect,
    PairLiteral,
)
from semantic_world.world.errors import (
    DefinitionError,
    IllegalEventError,
    InterferenceError,
    LinkViolationError,
    ProfileViolationError,
    WorldError,
)
from semantic_world.world.links import SCOPE, link_violations
from semantic_world.world.matrices import AgreementReport, check_agreement
from semantic_world.world.numeric import clamp
from semantic_world.world.pair_fluents import (
    matrices_from_rows,
    pair_rows,
    profile_violations,
    transitive_closure,
)
from semantic_world.world.places import EVERYPLACE
from semantic_world.world.sorts import ENTITY_SORT, PLACE_SORT

Binding = tuple[int, ...]
ABLE_CHUNK_ROWS = 32768
"""Ordered pairs are evaluated in chunks of this many rows when the requirement table is built."""
ENTITY = "ENTITY"
"""The world symbol for all entities: the comparison class of a top-level category."""
RANGE = "RANGE"
"""The standard of an absolute comparison of a numeric fluent: the ends of its range."""


# ---------------------------------------------------------------------------------------------
# States, events, and derived facts
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class State:
    """The base fluents of every entity at one time point: ``values``, shape ``(entities, base
    fluents)`` with 0 and 1, ``numeric``, shape ``(entities, numeric fluents)`` in float64
    (stage b2; a world without numeric fluents has an empty second axis), and ``pairs`` (stage
    c2a), one Boolean matrix per pair fluent in symbol order, shape ``(entities, entities)``
    for a pair fluent between entities and ``(entities, places)`` for a location fluent (stage
    c3a); an empty tuple in a world without pair fluents. The arrays are read-only; ``apply``
    returns a new state."""

    values: np.ndarray
    numeric: np.ndarray = None  # type: ignore[assignment]
    pairs: tuple[np.ndarray, ...] = ()

    def __post_init__(self) -> None:
        values = np.array(self.values, dtype=np.uint8, copy=True)
        if values.ndim != 2:
            raise WorldError(f"a state is a 2-D array (entities, base fluents), got {values.shape}")
        if values.size and values.max() > 1:
            raise WorldError("a state holds 0 and 1 only")
        values.setflags(write=False)
        object.__setattr__(self, "values", values)
        numeric = (
            np.zeros((values.shape[0], 0), dtype=np.float64)
            if self.numeric is None
            else np.array(self.numeric, dtype=np.float64, copy=True)
        )
        if numeric.ndim != 2 or numeric.shape[0] != values.shape[0]:
            raise WorldError(
                f"the numeric part of a state is a 2-D array (entities, numeric fluents) with "
                f"the entities of the Boolean part, got {numeric.shape} beside {values.shape}"
            )
        if numeric.size and not np.isfinite(numeric).all():
            raise WorldError("a state holds finite numeric values only")
        numeric.setflags(write=False)
        object.__setattr__(self, "numeric", numeric)
        pairs = []
        for matrix in self.pairs:
            # A read-only Boolean matrix (another state's, which no one can write) is shared
            # rather than copied, so that a step copies only the matrices it writes (stage
            # c2b's follow-up); anything else is copied and frozen.
            if not (
                isinstance(matrix, np.ndarray)
                and matrix.dtype == bool
                and not matrix.flags.writeable
            ):
                matrix = np.array(matrix, dtype=bool, copy=True)
            if matrix.ndim != 2 or matrix.shape[0] != values.shape[0]:
                raise WorldError(
                    f"the pairs of a state are 2-D matrices with one row per entity, got "
                    f"{matrix.shape} beside {values.shape}"
                )
            matrix.setflags(write=False)
            pairs.append(matrix)
        object.__setattr__(self, "pairs", tuple(pairs))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, State):
            return NotImplemented
        return (
            self.values.shape == other.values.shape
            and bool(np.array_equal(self.values, other.values))
            and self.numeric.shape == other.numeric.shape
            and bool(np.array_equal(self.numeric, other.numeric))
            and len(self.pairs) == len(other.pairs)
            and all(
                a.shape == b.shape and bool(np.array_equal(a, b))
                for a, b in zip(self.pairs, other.pairs, strict=True)
            )
        )

    def __hash__(self) -> int:
        return hash(
            (
                self.values.shape,
                self.values.tobytes(),
                self.numeric.shape,
                self.numeric.tobytes(),
                tuple((m.shape, m.tobytes()) for m in self.pairs),
            )
        )

    @classmethod
    def from_true(
        cls,
        definition: RuntimeDefinition,
        true: Mapping[str, Iterable[str]],
        numeric: Mapping[str, Mapping[str, float]] | None = None,
        pairs: Sequence[Sequence[str]] | None = None,
        places: Mapping[str, Mapping[str, str]] | None = None,
    ) -> State:
        """A state from the base fluents that are true, as ``{entity label: [fluent labels]}``,
        the numeric values as ``{entity label: {fluent label: value}}`` (the entities table's
        initial values when None, and every entity and fluent must be given otherwise), the
        pairs that hold (stage c2a) as ``(pair fluent, first, second)`` label triples, every
        ordered pair listed (the initial pairs of the definition when None; a location fluent's
        pair names a place second), and the places (stage c3a) as ``{entity label: {location
        fluent: place label}}``: an entity whose place neither ``pairs`` nor ``places`` gives
        keeps its initial place of the entities table, and an entity with no place at all is an
        error. Every entity of the definition must be listed in ``true``; a fluent not listed is
        false."""
        values = np.zeros((definition.entity_count, len(definition.base_fluents)), dtype=np.uint8)
        missing = [label for label in definition.entity_labels if label not in true]
        if missing:
            raise WorldError(f"the state lists no fluents for {missing[0]}")
        for label, fluents in true.items():
            row = definition.entity_index(label)
            for fluent in fluents:
                if not definition.is_base_fluent(fluent):
                    raise WorldError(
                        f"{fluent} is not a base fluent; a state holds base fluents only"
                    )
                values[row, definition.base_fluent_index(fluent)] = 1
        pair_matrices = _pairs_of(definition, pairs, places)
        if numeric is None:
            return cls(values, _initial_numeric(definition), pair_matrices)
        matrix = np.zeros((definition.entity_count, len(definition.numeric_fluents)))
        if not numeric:
            # every numeric fluent at 0, for a caller that fills them
            return cls(values, matrix, pair_matrices)
        for i, label in enumerate(definition.entity_labels):
            entry = numeric.get(label)
            if entry is None:
                raise WorldError(f"the state lists no numeric values for {label}")
            for fluent in definition.numeric_fluents:
                if fluent not in entry:
                    raise WorldError(f"the state lists no value of {fluent} for {label}")
                matrix[i, definition.numeric_index(fluent)] = float(entry[fluent])
            for fluent in entry:
                if not definition.is_numeric_fluent(fluent):
                    raise WorldError(f"{fluent} is not a numeric fluent of the definition")
        return cls(values, matrix, pair_matrices)

    def pairs_record(self, definition: RuntimeDefinition) -> list[list[str]]:
        """Every pair that holds, as ``[pair fluent, first, second]`` label triples, by pair
        fluent in symbol order, then by first and second in entity order (in place order for the
        second argument of a location fluent, stage c3a); both directions of a symmetric pair.
        The form of a fixture's ``pairs`` and, for the pair fluents between entities, of a
        history's ``initial_pairs``."""
        _check_state(definition, self)
        return [
            list(row)
            for row in pair_rows(
                definition.pair_fluents,
                self.pairs,
                {ENTITY_SORT: definition.entity_labels, PLACE_SORT: definition.place_labels},
            )
        ]

    def places_record(self, definition: RuntimeDefinition) -> dict[str, dict[str, str]]:
        """Every entity's place on every location fluent (stage c3a), as ``{entity label:
        {location fluent: place label}}``; empty in a world without location fluents."""
        _check_state(definition, self)
        found: dict[str, dict[str, str]] = {}
        for fluent, matrix in zip(definition.pair_fluents, self.pairs, strict=True):
            if not fluent.location:
                continue
            for i, label in enumerate(definition.entity_labels):
                where = np.flatnonzero(matrix[i])
                if where.size != 1:
                    raise WorldError(f"{label} is at {where.size} places on {fluent.label}")
                found.setdefault(label, {})[fluent.label] = definition.place_labels[int(where[0])]
        return found

    def true_fluents(self, definition: RuntimeDefinition) -> dict[str, list[str]]:
        """The base fluents that are true, as ``{entity label: [fluent labels]}``, every entity
        listed, fluents in definition order."""
        _check_state(definition, self)
        return {
            label: [f for j, f in enumerate(definition.base_fluents) if self.values[i, j]]
            for i, label in enumerate(definition.entity_labels)
        }

    def numeric_values(self, definition: RuntimeDefinition) -> dict[str, dict[str, float]]:
        """Every entity's numeric fluents, as ``{entity label: {fluent label: value}}``."""
        _check_state(definition, self)
        return {
            label: {f: float(self.numeric[i, j]) for j, f in enumerate(definition.numeric_fluents)}
            for i, label in enumerate(definition.entity_labels)
        }


def _initial_numeric(definition: RuntimeDefinition) -> np.ndarray:
    if definition.initial_numeric is None:
        raise WorldError("the definition's entities table carries no initial numeric values")
    return definition.initial_numeric


def _initial_pairs(definition: RuntimeDefinition) -> tuple[np.ndarray, ...]:
    """The definition's initial pairs, or no pair at all when none were given (a fixture's
    definition, whose initial pairs come apart from the record); a location fluent without
    initial places (stage c3a) is then an empty matrix, which no state may keep."""
    if not definition.pair_fluents:
        return ()
    if definition.initial_pairs is None:
        n = definition.entity_count
        return tuple(
            np.zeros((n, definition.pair_targets(f.label)), dtype=bool)
            for f in definition.pair_fluents
        )
    return definition.initial_pairs


def _pairs_of(
    definition: RuntimeDefinition,
    pairs: Sequence[Sequence[str]] | None,
    places: Mapping[str, Mapping[str, str]] | None = None,
) -> tuple[np.ndarray, ...]:
    """The pair matrices from label triples (the definition's initial pairs when None) and,
    for the location fluents (stage c3a), the places given apart, an entity's row filled from
    the definition's initial places when neither gives it."""
    if pairs is None and places is None:
        found = _initial_pairs(definition)
    else:
        if not definition.pair_fluents:
            if list(pairs or ()) or places:
                raise WorldError("the state lists pairs, but the definition has no pair fluents")
            return ()
        entity_index = {label: i for i, label in enumerate(definition.entity_labels)}
        place_index = {label: i for i, label in enumerate(definition.place_labels)}
        matrices = list(
            matrices_from_rows(
                pairs or [],
                definition.pair_fluents,
                {ENTITY_SORT: entity_index, PLACE_SORT: place_index},
                "the state's pairs",
            )
        )
        for entity, at in (places or {}).items():
            if entity not in entity_index:
                raise WorldError(f"the state's places name {entity}, which is not an entity")
            for fluent, place in at.items():
                if (
                    not definition.is_pair_fluent(fluent)
                    or not definition.pair_fluent(fluent).location
                ):
                    raise WorldError(
                        f"the state's places name {fluent}, which is not a location fluent"
                    )
                if place not in place_index:
                    raise WorldError(f"the state's places name {place}, which is not a place")
                k = definition.pair_index(fluent)
                matrices[k][entity_index[entity], :] = False
                matrices[k][entity_index[entity], place_index[place]] = True
        found = tuple(matrices)
    # every entity is at exactly one place: a row no one gave keeps the definition's place
    filled = list(found)
    for k, fluent in enumerate(definition.pair_fluents):
        if not fluent.total:
            continue
        matrix = np.array(filled[k], dtype=bool, copy=True)
        empty = ~matrix.any(axis=1)
        if empty.any():
            if definition.initial_pairs is None:
                raise WorldError(
                    f"{definition.entity_labels[int(np.flatnonzero(empty)[0])]} has no place on "
                    f"{fluent.label}, and the definition carries no initial places"
                )
            matrix[empty] = definition.initial_pairs[k][empty]
        filled[k] = matrix
    return tuple(filled)


def initial_state(definition: RuntimeDefinition) -> State:
    """The state at ``TIME.1`` of every episode: the initial base fluents and numeric values of
    the entities table, and the initial pairs of ``initial_pairs.csv`` (stage c2a)."""
    if definition.initial_values is None:
        raise WorldError("the definition's entities table carries no initial fluents")
    return State(
        definition.initial_values, _initial_numeric(definition), _initial_pairs(definition)
    )


@dataclass(frozen=True)
class Event:
    """One occurrence of an event type with a binding of entity indices in role order."""

    event_type: str
    binding: Binding

    @classmethod
    def from_labels(
        cls, definition: RuntimeDefinition, event_type: str, binding: Mapping[str, str]
    ) -> Event:
        """An event from a binding of labels; the patient of a place event type (stage c3a) is
        a place label, read as a place index."""
        et = definition.event_type(event_type)
        roles = et.roles
        if set(binding) != set(roles):
            raise WorldError(
                f"{event_type} has the roles {', '.join(roles)}, but the binding names "
                f"{', '.join(binding) or 'none'}"
            )
        return cls(
            event_type,
            tuple(definition.index_of(et.sort_of(role), binding[role]) for role in roles),
        )

    def binding_labels(self, definition: RuntimeDefinition) -> dict[str, str]:
        """Each role's label, from the table of the role's sort (stage d1)."""
        et = definition.event_type(self.event_type)
        return {
            role: definition.labels_of(et.sort_of(role))[i]
            for role, i in zip(et.roles, self.binding, strict=True)
        }

    def describe(self, definition: RuntimeDefinition) -> str:
        """``EVENTTYPE2.1.2(agent=INSTANCE.1.1.1, patient=INSTANCE.1.2.1)``; the patient of a
        place event type is a place label, by the role's sort."""

        def name(i: int, sort: str = ENTITY_SORT) -> str:
            labels = definition.labels_of(sort)
            return labels[i] if 0 <= i < len(labels) else str(i)

        try:
            et = definition.event_type(self.event_type)
            roles = et.roles
            role_sorts = et.role_sorts
        except WorldError:
            roles = ()
            role_sorts = {}
        if len(roles) == len(self.binding):
            inside = ", ".join(
                f"{r}={name(i, role_sorts[r])}" for r, i in zip(roles, self.binding, strict=True)
            )
        else:
            inside = ", ".join(name(i) for i in self.binding)
        return f"{self.event_type}({inside})"


@dataclass(frozen=True)
class DerivedFacts:
    """The derived facts of some entities: the derived static features (the same in every
    state) and the derived fluents in one state. Rows follow ``entities``; columns follow the
    label tuples."""

    entities: tuple[int, ...]
    static_labels: tuple[str, ...]
    static: np.ndarray
    fluent_labels: tuple[str, ...]
    fluent: np.ndarray

    def true_fluents(self, definition: RuntimeDefinition) -> dict[str, list[str]]:
        """The derived fluents that are true, as ``{entity label: [fluent labels]}``."""
        return {
            definition.entity_labels[e]: [
                f for j, f in enumerate(self.fluent_labels) if self.fluent[k, j]
            ]
            for k, e in enumerate(self.entities)
        }


# ---------------------------------------------------------------------------------------------
# Static facts (cached once per definition)
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class StaticFacts:
    """Every static fact of every entity, computed once from the free features, the scalars, and
    the entity layers: the entity literal matrix with its static columns filled (fluent columns
    0), and each static feature's column, free and derived."""

    literals: np.ndarray
    """Shape ``(entities, literals)``, uint8."""
    values: dict[str, np.ndarray]
    """Each static feature's column over every entity, free and derived."""
    derived: np.ndarray
    """Shape ``(entities, derived static features)``, in ``definition.derived_features`` order."""


def static_facts(definition: RuntimeDefinition) -> StaticFacts:
    """The static facts, computed on the first call and cached on the definition."""
    cached = definition.cache.get("static")
    if cached is not None:
        return cached
    n = definition.entity_count
    free_index = {label: j for j, label in enumerate(definition.free_features)}
    scalar_index = {label: j for j, label in enumerate(definition.scalars)}
    count_index = {label: j for j, label in enumerate(definition.counts)}
    literals = definition.entity_matrices.literal_matrix(n)
    for i, spec in enumerate(definition.literals):
        reads = spec.reads
        if reads["role"] is not None:
            continue
        if reads["kind"] == "feature" and reads["feature"] in free_index:
            literals[:, i] = definition.free_values[:, free_index[reads["feature"]]]
        elif reads["kind"] == "threshold" and reads["scalar"] in scalar_index:
            column = definition.scalar_values[:, scalar_index[reads["scalar"]]]
            literals[:, i] = (column > reads["threshold"]).astype(np.uint8)
        elif reads["kind"] == COUNT_THRESHOLD_KIND and reads["count"] in count_index:
            # a count threshold (stage d5): the entity's count of the part is at least k
            assert definition.count_values is not None
            column = definition.count_values[:, count_index[reads["count"]]]
            literals[:, i] = (column >= reads["threshold"]).astype(np.uint8)
    outputs = definition.entity_matrices.evaluate(literals)
    values = {label: definition.free_values[:, j] for label, j in free_index.items()}
    for label in definition.derived_features:
        values[label] = outputs[label]
        column = _literal_column(definition, label)
        if column is not None:
            literals[:, column] = outputs[label]
    derived = (
        np.stack([values[label] for label in definition.derived_features], axis=1)
        if definition.derived_features
        else np.zeros((n, 0), dtype=np.uint8)
    )
    # the counts of parts (stage d5) are positive exactly with the part; the loader checks the
    # counts of free parts, and the counts of determined parts are checked here, once
    for j, label in enumerate(definition.counts):
        part = label.split(".", 1)[1]
        if part in definition.derived_features:
            assert definition.count_values is not None
            positive = definition.count_values[:, j] > 0
            if not np.array_equal(positive, values[part].astype(bool)):
                raise DefinitionError(
                    f"the count {label} is positive for entities that lack {part}, or 0 for "
                    f"entities that have it; a count is positive exactly with the part"
                )
    facts = StaticFacts(literals, values, derived)
    definition.cache["static"] = facts
    return facts


def _literal_column(definition: RuntimeDefinition, key: str) -> int | None:
    try:
        return definition.entity_matrices.literal_index(key)
    except KeyError:
        return None


@dataclass(frozen=True)
class PlaceFacts:
    """Every static fact of every place (stage c1): the place literal matrix with its columns
    filled, and each place feature's column, free and derived."""

    literals: np.ndarray
    values: dict[str, np.ndarray]


def place_facts(definition: RuntimeDefinition) -> PlaceFacts:
    """The places' static facts, computed on the first call and cached on the definition."""
    cached = definition.cache.get("place_static")
    if cached is not None:
        return cached
    if not definition.has_places:
        raise WorldError("the definition has no places")
    assert definition.place_matrices is not None
    assert definition.place_free_values is not None and definition.place_scalar_values is not None
    n = definition.place_count
    free_index = {label: j for j, label in enumerate(definition.place_free_features)}
    scalar_index = {label: j for j, label in enumerate(definition.place_scalars)}
    literals = definition.place_matrices.literal_matrix(n)
    for i, spec in enumerate(definition.literals):
        reads = spec.reads
        if reads["role"] is not None:
            continue
        if reads["kind"] == "feature" and reads["feature"] in free_index:
            literals[:, i] = definition.place_free_values[:, free_index[reads["feature"]]]
        elif reads["kind"] == "threshold" and reads["scalar"] in scalar_index:
            column = definition.place_scalar_values[:, scalar_index[reads["scalar"]]]
            literals[:, i] = (column > reads["threshold"]).astype(np.uint8)
    outputs = definition.place_matrices.evaluate(literals)
    values = {label: definition.place_free_values[:, j] for label, j in free_index.items()}
    for label in definition.place_derived_features:
        values[label] = outputs[label]
        try:
            literals[:, definition.place_matrices.literal_index(label)] = outputs[label]
        except KeyError:
            pass
    facts = PlaceFacts(literals, values)
    definition.cache["place_static"] = facts
    return facts


def feature_column(definition: RuntimeDefinition, sort: str, feature: str) -> np.ndarray:
    """A static Boolean feature's column over every individual of a sort, free or derived
    (stage d2: what a form-2 computed fact reads of the partners), as a bool array."""
    if sort == PLACE_SORT:
        values = place_facts(definition).values
    else:
        values = static_facts(definition).values
    try:
        return np.asarray(values[feature], dtype=bool)
    except KeyError:
        raise WorldError(f"{feature} is not a static feature of {an(sort)}") from None


def relation_matrix(definition: RuntimeDefinition, relation: str) -> np.ndarray:
    """A static relation over the individuals of its sort (stage d2), ``R[z1, z2]``, computed
    once per definition and cached: ``LOWER.<scalar>`` and ``HIGHER.<scalar>`` from the scalar's
    values, strictly, as ``greater`` compares; ``PLACERELATION.ADJACENT`` (stage d4) from the
    places' coordinates and the world's distance."""
    cache = definition.cache.setdefault("relations", {})
    found = cache.get(relation)
    if found is not None:
        return found
    scalar_sorts = {
        label: definition.signature(label)[0]
        for label in (*definition.scalars, *definition.place_scalars)
    }
    if definition.space is not None:
        scalar_sorts[ADJACENT] = PLACE_SORT
    spec = parse_relation(relation, scalar_sorts)
    if spec.adjacent:
        # the adjacency relation (stage d4), from the coordinates and the distance in effect
        matrix = spec.matrix(definition.coordinate_values, definition.adjacency_distance)
    else:
        assert spec.scalar is not None
        matrix = spec.matrix(_dimension_column(definition, spec.scalar, None))
    cache[relation] = matrix
    return matrix


def an(sort: str) -> str:
    return f"{'an' if sort[0] in 'aeiou' else 'a'} {sort}"


def computed_literal_holds(
    definition: RuntimeDefinition,
    state: State,
    lit: PairLiteral,
    roles: Sequence[str],
    array: np.ndarray,
) -> np.ndarray:
    """Whether a computed literal of stage d2 holds for each binding of ``array`` (one column
    per role), positively: ``PARTNERS.PAIRFL.k.R(x, y)`` when some partner of ``x`` stands in
    ``R`` to some partner of ``y``; ``SOME.PAIRFL.k.WITH.F(x)`` when some partner in the row of
    ``x`` has ``F`` (``SOMEOF``: in its column); ``VIA.PAIRFL.k.R(x, y)`` when some partner in
    the row of ``x`` stands in ``R`` to ``y`` (``VIAOF``: in its column); ``CHAIN.PAIRFL.k(x,
    y)`` (stage d6) when one or more pairs lead from ``x`` to ``y``, read from the transitive
    closure of the pair fluent's matrix, computed once per state (``chain_closure``)."""
    assert lit.fact is not None
    fact = definition.computed_fact(lit.fact)
    fluent = definition.pair_fluent(fact.pair_fluent)
    matrix = np.asarray(state.pairs[definition.pair_index(fact.pair_fluent)], dtype=bool)
    first = array[:, roles.index(lit.first)]
    if lit.kind == COMPUTED_CHAIN:
        assert lit.second is not None
        second = array[:, roles.index(lit.second)]
        return chain_closure(definition, state, fact.pair_fluent)[first, second]
    read = matrix if fact.forward else matrix.T
    rows = read[first]  # (bindings, partners)
    if lit.kind == COMPUTED_WITH:
        assert fact.feature is not None
        has = feature_column(definition, fluent.signature[fact.partner_position], fact.feature)
        return (rows & has[None, :]).any(axis=1)
    assert lit.second is not None and fact.relation is not None
    second = array[:, roles.index(lit.second)]
    relation = relation_matrix(definition, fact.relation)
    if lit.kind == COMPUTED_VIA:
        return (rows & relation[:, second].T).any(axis=1)
    assert lit.kind == COMPUTED_PARTNERS
    related = rows.astype(np.int64) @ relation.astype(np.int64)  # (bindings, partners of y)
    return ((related > 0) & read[second]).any(axis=1)


def chain_closure(definition: RuntimeDefinition, state: State, pair_fluent: str) -> np.ndarray:
    """The transitive closure of a pair fluent's matrix in ``state`` (stage d6): the chain fact
    ``CHAIN.PAIRFL.k`` over every ordered pair. Cached per state object and pair fluent in the
    definition's cache, since the runtime reads one state many times in a step (every event
    type's legal bindings); a new state computes it afresh."""
    key = ("chain", pair_fluent)
    cached = definition.cache.get(key)
    if cached is not None and cached[0] is state:
        return cached[1]
    matrix = np.asarray(state.pairs[definition.pair_index(pair_fluent)], dtype=bool)
    closure = transitive_closure(matrix)
    definition.cache[key] = (state, closure)
    return closure


# ---------------------------------------------------------------------------------------------
# derive
# ---------------------------------------------------------------------------------------------


def _check_state(definition: RuntimeDefinition, state: State) -> None:
    expected = (definition.entity_count, len(definition.base_fluents))
    if state.values.shape != expected:
        raise WorldError(
            f"the state has shape {state.values.shape}; the definition needs {expected}"
        )
    numeric = (definition.entity_count, len(definition.numeric_fluents))
    if state.numeric.shape != numeric:
        raise WorldError(
            f"the state's numeric part has shape {state.numeric.shape}; the definition needs "
            f"{numeric}"
        )
    if len(state.pairs) != len(definition.pair_fluents):
        raise WorldError(
            f"the state holds the pairs of {len(state.pairs)} pair fluents; the definition has "
            f"{len(definition.pair_fluents)}"
        )
    n = definition.entity_count
    # The irreflexive check (a pair fluent between entities never holds between an entity and
    # itself) needs the fluent, because a location matrix of a world with as many places as
    # entities is square too (stage c3a); it runs once per state object, since the runtime
    # checks one state many times in a step (every event type's legal bindings).
    checked = definition.cache.get("checked_state") is state
    for fluent, matrix in zip(definition.pair_fluents, state.pairs, strict=True):
        shape = (n, definition.pair_targets(fluent.label))
        if matrix.shape != shape:
            raise WorldError(
                f"the pairs of {fluent.label} have shape {matrix.shape}; the definition needs "
                f"{shape}"
            )
        if not checked and not fluent.toward_other_sort and np.diagonal(matrix).any():
            raise WorldError(f"{fluent.label} never holds between an entity and itself")
    definition.cache["checked_state"] = state


def _entity_rows(definition: RuntimeDefinition, entities: Sequence[int] | None) -> np.ndarray:
    if entities is None:
        return np.arange(definition.entity_count, dtype=np.intp)
    rows = np.asarray(list(entities), dtype=np.intp).reshape(-1)
    if rows.size and (rows.min() < 0 or rows.max() >= definition.entity_count):
        raise WorldError(f"an entity index is outside 0..{definition.entity_count - 1}")
    return rows


def derive(
    definition: RuntimeDefinition, state: State, entities: Sequence[int] | None = None
) -> DerivedFacts:
    """The derived static facts (cached once per definition) and the derived fluents of the
    given entities (every entity when None) in ``state``."""
    _check_state(definition, state)
    rows = _entity_rows(definition, entities)
    facts = static_facts(definition)
    literals = np.array(facts.literals[rows], dtype=np.uint8, copy=True)
    for i, spec in enumerate(definition.literals):
        reads = spec.reads
        if reads["role"] is not None:
            continue
        if reads["kind"] == "fluent":
            fluent = reads["fluent"]
            if definition.is_base_fluent(fluent):
                literals[:, i] = state.values[rows, definition.base_fluent_index(fluent)]
        elif reads["kind"] == "numeric_threshold":
            column = state.numeric[rows, definition.numeric_index(reads["fluent"])]
            literals[:, i] = (column > reads["threshold"]).astype(np.uint8)
        elif reads["kind"] == PAIR_SOME:
            matrix = state.pairs[definition.pair_index(reads["pair_fluent"])]
            literals[:, i] = matrix[rows].any(axis=1).astype(np.uint8)
        elif reads["kind"] == PAIR_SOMEOF:
            matrix = state.pairs[definition.pair_index(reads["pair_fluent"])]
            literals[:, i] = matrix[:, rows].any(axis=0).astype(np.uint8)
        elif reads["kind"] == COMPUTED_WITH:
            # a form-2 computed literal of the entity (stage d2), computed after the pair
            # literals and before the matrices
            fact = definition.computed_fact(reads["fact"])
            literal = PairLiteral(
                COMPUTED_WITH, fact.pair_fluent, "entity", None, True, None, fact.label
            )
            literals[:, i] = computed_literal_holds(
                definition, state, literal, ("entity",), rows[:, None]
            ).astype(np.uint8)
    outputs = definition.entity_matrices.evaluate(literals)
    fluent = (
        np.stack([outputs[label] for label in definition.derived_fluents], axis=1)
        if definition.derived_fluents
        else np.zeros((rows.size, 0), dtype=np.uint8)
    )
    return DerivedFacts(
        tuple(int(r) for r in rows),
        definition.derived_features,
        facts.derived[rows],
        definition.derived_fluents,
        fluent,
    )


# ---------------------------------------------------------------------------------------------
# able and legal
# ---------------------------------------------------------------------------------------------


def _event_type(definition: RuntimeDefinition, label: str) -> EventTypeRecord:
    et = definition.event_type(label)
    if et.is_category:
        raise WorldError(f"{label} is a category of event types, not an event type")
    return et


def _bindings_array(
    definition: RuntimeDefinition, et: EventTypeRecord, bindings: Sequence[Binding] | np.ndarray
) -> np.ndarray:
    array = np.asarray(bindings, dtype=np.intp)
    if array.size == 0:
        return np.zeros((0, et.arity), dtype=np.intp)
    if array.ndim != 2 or array.shape[1] != et.arity:
        what = "an entity and a place" if et.place else f"{et.arity} entities"
        raise WorldError(
            f"a binding of {et.label} names {what} ({', '.join(et.roles)}); "
            f"got an array of shape {array.shape}"
        )
    if et.place:
        if array[:, 0].min() < 0 or array[:, 0].max() >= definition.entity_count:
            raise WorldError(
                f"a binding names an entity index outside 0..{definition.entity_count - 1}"
            )
        if array[:, 1].min() < 0 or array[:, 1].max() >= definition.place_count:
            raise WorldError(
                f"a binding names a place index outside 0..{definition.place_count - 1}"
            )
        return array
    if array.min() < 0 or array.max() >= definition.entity_count:
        raise WorldError(
            f"a binding names an entity index outside 0..{definition.entity_count - 1}"
        )
    if et.arity == 2 and np.any(array[:, 0] == array[:, 1]):
        raise WorldError("a binding never uses one entity twice")
    return array


def _place_binding_literals(definition: RuntimeDefinition, array: np.ndarray) -> np.ndarray:
    """The base literal matrix of bindings of an entity (``array[:, 0]``) and a place
    (``array[:, 1]``): the agent's features and thresholds from the entities' static facts, the
    place's from the places', comparisons of an entity scalar with a place scalar, constraint
    outputs 0."""
    assert definition.place_binding_matrices is not None
    facts = static_facts(definition)
    places = place_facts(definition)
    scalar_index = {label: j for j, label in enumerate(definition.scalars)}
    place_scalar_index = {label: j for j, label in enumerate(definition.place_scalars)}
    agents, patients = array[:, 0], array[:, 1]
    literals = definition.place_binding_matrices.literal_matrix(array.shape[0])
    assert definition.place_scalar_values is not None
    for i, spec in enumerate(definition.literals):
        reads = spec.reads
        role = reads["role"]
        if role is None or reads["kind"] == "constraint":
            continue
        if reads["kind"] == "comparison":
            if reads["patient_scalar"] not in place_scalar_index:
                continue
            a = definition.scalar_values[agents, scalar_index[reads["agent_scalar"]]]
            p = definition.place_scalar_values[
                patients, place_scalar_index[reads["patient_scalar"]]
            ]
            difference = a - p
            holds = difference > reads["low"]
            if reads["high"] is not None:
                holds &= difference < reads["high"]
            literals[:, i] = holds.astype(np.uint8)
        elif role == "agent":
            if reads["kind"] == "feature":
                literals[:, i] = facts.values[reads["feature"]][agents]
            elif reads["kind"] == COUNT_THRESHOLD_KIND:
                literals[:, i] = _count_threshold(definition, reads, agents)
            else:
                column = definition.scalar_values[agents, scalar_index[reads["scalar"]]]
                literals[:, i] = (column > reads["threshold"]).astype(np.uint8)
        elif reads["kind"] == "feature":
            if reads["feature"] in places.values:
                literals[:, i] = places.values[reads["feature"]][patients]
        elif reads["kind"] == "threshold" and reads["scalar"] in place_scalar_index:
            column = definition.place_scalar_values[patients, place_scalar_index[reads["scalar"]]]
            literals[:, i] = (column > reads["threshold"]).astype(np.uint8)
        # a count threshold of the patient (stage d5) is an entity binding's literal: places
        # have no counts, so it stays 0 here
    return literals


def place_able_table(definition: RuntimeDefinition) -> dict[str, np.ndarray]:
    """Every place event type's requirement over every binding of an entity and a place, as a
    bool matrix of shape ``(entities, places)``, computed once and cached on the definition."""
    cached = definition.cache.get("place_able")
    if cached is not None:
        return cached
    table: dict[str, np.ndarray] = {}
    if definition.has_places:
        n, m = definition.entity_count, definition.place_count
        agents = np.repeat(np.arange(n, dtype=np.intp), m)
        patients = np.tile(np.arange(m, dtype=np.intp), n)
        pairs = np.stack([agents, patients], axis=1)
        outputs: dict[str, list[np.ndarray]] = {}
        for start in range(0, pairs.shape[0], ABLE_CHUNK_ROWS):
            chunk = pairs[start : start + ABLE_CHUNK_ROWS]
            part = definition.place_binding_matrices.evaluate(  # type: ignore[union-attr]
                _place_binding_literals(definition, chunk)
            )
            for key, column in part.items():
                outputs.setdefault(key, []).append(column)
        for et in definition.event_types:
            if et.place:
                matrix = np.zeros((n, m), dtype=bool)
                matrix[agents, patients] = np.concatenate(outputs[et.requirement]).astype(bool)
                table[et.label] = matrix
    definition.cache["place_able"] = table
    return table


def _binding_literals(
    definition: RuntimeDefinition, roles: Sequence[str], array: np.ndarray
) -> np.ndarray:
    """The base literal matrix of the bindings (one column of ``array`` per role): features and
    thresholds of each role from the static facts, comparisons from the scalars, constraint
    outputs 0 (the layers compute them). A role the bindings lack leaves its literals 0; a
    one-place requirement never reads them."""
    facts = static_facts(definition)
    scalar_index = {label: j for j, label in enumerate(definition.scalars)}
    rows = {role: array[:, k] for k, role in enumerate(roles)}
    literals = definition.binding_matrices.literal_matrix(array.shape[0])
    for i, spec in enumerate(definition.literals):
        reads = spec.reads
        role = reads["role"]
        if role is None or reads["kind"] == "constraint":
            continue
        if reads["kind"] == "comparison":
            if "patient" not in rows or reads["patient_scalar"] not in scalar_index:
                continue
            a = definition.scalar_values[rows["agent"], scalar_index[reads["agent_scalar"]]]
            p = definition.scalar_values[rows["patient"], scalar_index[reads["patient_scalar"]]]
            difference = a - p
            holds = difference > reads["low"]
            if reads["high"] is not None:
                holds &= difference < reads["high"]
            literals[:, i] = holds.astype(np.uint8)
        elif role in rows:
            if reads["kind"] == "feature":
                if reads["feature"] in facts.values:
                    literals[:, i] = facts.values[reads["feature"]][rows[role]]
            elif reads["kind"] == COUNT_THRESHOLD_KIND:
                literals[:, i] = _count_threshold(definition, reads, rows[role])
            elif reads["scalar"] in scalar_index:
                column = definition.scalar_values[rows[role], scalar_index[reads["scalar"]]]
                literals[:, i] = (column > reads["threshold"]).astype(np.uint8)
    return literals


def _count_threshold(
    definition: RuntimeDefinition, reads: Mapping[str, Any], entities: np.ndarray
) -> np.ndarray:
    """A count threshold literal (stage d5) over the given entities: their count of the part is
    at least the threshold."""
    assert definition.count_values is not None
    column = definition.count_values[entities, definition.counts.index(reads["count"])]
    return (column >= reads["threshold"]).astype(np.uint8)


def able_table(definition: RuntimeDefinition) -> dict[str, np.ndarray]:
    """Every event type's requirement over every binding of the definition's entities, computed
    once on first use and cached on the definition: for a one-place event type a bool array over
    the entities, for a two-place one a bool matrix over ordered pairs (agent, patient), with the
    diagonal false. Requirements are static, so the table holds in every state."""
    cached = definition.cache.get("able")
    if cached is not None:
        return cached
    n = definition.entity_count
    table: dict[str, np.ndarray] = {}
    singles = np.arange(n, dtype=np.intp).reshape(-1, 1)
    outputs = definition.binding_matrices.evaluate(
        _binding_literals(definition, ("agent",), singles)
    )
    for et in definition.event_types:
        if et.arity == 1:
            table[et.label] = outputs[et.requirement].astype(bool)
    if any(et.arity == 2 and not et.place for et in definition.event_types):
        agents = np.repeat(np.arange(n, dtype=np.intp), n)
        patients = np.tile(np.arange(n, dtype=np.intp), n)
        keep = agents != patients
        pairs = np.stack([agents[keep], patients[keep]], axis=1)
        outputs = {}
        for start in range(0, pairs.shape[0], ABLE_CHUNK_ROWS):
            chunk = pairs[start : start + ABLE_CHUNK_ROWS]
            part = definition.binding_matrices.evaluate(
                _binding_literals(definition, ("agent", "patient"), chunk)
            )
            for key, column in part.items():
                outputs.setdefault(key, []).append(column)
        for et in definition.event_types:
            if et.arity == 2 and not et.place:
                matrix = np.zeros((n, n), dtype=bool)
                matrix[pairs[:, 0], pairs[:, 1]] = np.concatenate(outputs[et.requirement]).astype(
                    bool
                )
                table[et.label] = matrix
    definition.cache["able"] = table
    return table


def able(
    definition: RuntimeDefinition, event_type: str, bindings: Sequence[Binding] | np.ndarray
) -> np.ndarray:
    """Whether each binding's requirement holds (a bool array, one entry per binding). Static:
    the answer is the same in every state, and comes from the cached table."""
    et = _event_type(definition, event_type)
    array = _bindings_array(definition, et, bindings)
    if array.shape[0] == 0:
        return np.zeros(0, dtype=bool)
    if et.place:
        return place_able_table(definition)[et.label][array[:, 0], array[:, 1]]
    table = able_table(definition)[et.label]
    if et.arity == 1:
        return table[array[:, 0]]
    return table[array[:, 0], array[:, 1]]


def check_definition_agreement(
    definition: RuntimeDefinition,
) -> tuple[AgreementReport, AgreementReport]:
    """The agreement test (REL.18) over a loaded definition: every entity rule on every entity
    (with the initial base fluents, or none when the entities table has none), and every binding
    rule on every ordered pair of entities. Returns the entity and binding reports, and raises
    :class:`AgreementError` on a disagreement."""
    facts = static_facts(definition)
    literals = np.array(facts.literals, dtype=np.uint8, copy=True)
    if definition.initial_values is not None:
        state = State(definition.initial_values, definition.initial_numeric)
        for i, spec in enumerate(definition.literals):
            reads = spec.reads
            if reads["role"] is not None:
                continue
            if reads["kind"] == "fluent":
                if definition.is_base_fluent(reads["fluent"]):
                    literals[:, i] = state.values[:, definition.base_fluent_index(reads["fluent"])]
            elif reads["kind"] == "numeric_threshold" and definition.initial_numeric is not None:
                column = state.numeric[:, definition.numeric_index(reads["fluent"])]
                literals[:, i] = (column > reads["threshold"]).astype(np.uint8)
            elif reads["kind"] in (PAIR_SOME, PAIR_SOMEOF) and definition.initial_pairs is not None:
                matrix = definition.initial_pairs[definition.pair_index(reads["pair_fluent"])]
                axis = 1 if reads["kind"] == PAIR_SOME else 0
                literals[:, i] = matrix.any(axis=axis).astype(np.uint8)
    entity_report = check_agreement(definition.entity_matrices, definition.entity_rules, literals)
    n = definition.entity_count
    agents = np.repeat(np.arange(n), n)
    patients = np.tile(np.arange(n), n)
    keep = agents != patients
    array = np.stack([agents[keep], patients[keep]], axis=1)
    binding_literals = _binding_literals(definition, ("agent", "patient"), array)
    binding_report = check_agreement(
        definition.binding_matrices, definition.binding_rules, binding_literals
    )
    if definition.has_places:
        assert definition.place_matrices is not None
        assert definition.place_binding_matrices is not None
        check_agreement(
            definition.place_matrices, definition.place_rules, place_facts(definition).literals
        )
        m = definition.place_count
        place_array = np.stack(
            [np.repeat(np.arange(n), m), np.tile(np.arange(m), n)], axis=1
        ).astype(np.intp)
        check_agreement(
            definition.place_binding_matrices,
            definition.place_binding_rules,
            _place_binding_literals(definition, place_array),
        )
    return entity_report, binding_report


def _precondition_holds(
    definition: RuntimeDefinition, state: State, et: EventTypeRecord, array: np.ndarray
) -> np.ndarray:
    """Whether each binding's precondition holds in ``state``: a bool array. Derived fluents
    are computed over the bound entities only."""
    holds = np.ones(array.shape[0], dtype=bool)
    if not et.precondition or array.shape[0] == 0:
        return holds
    for values in precondition_literal_values(definition, state, et, array):
        holds &= values
    return holds


def precondition_literal_values(
    definition: RuntimeDefinition, state: State, et: EventTypeRecord, array: np.ndarray
) -> list[np.ndarray]:
    """Whether each literal of the event type's precondition holds for each binding in
    ``state``: one bool array per literal, in the precondition's order (stage d9a factors it
    out of the legality check, so that the corpus can say what blocked a binding). Derived
    fluents are computed over the bound entities only."""
    if not et.precondition or array.shape[0] == 0:
        return [np.ones(array.shape[0], dtype=bool) for _ in et.precondition]
    needed = np.unique(array[:, :1] if et.place else array)
    facts = (
        derive(definition, state, needed)
        if any(
            not lit.numeric and not lit.pair and not definition.is_base_fluent(lit.fluent)
            for lit in et.precondition
        )
        else None
    )
    found: list[np.ndarray] = []
    for lit in et.precondition:
        if isinstance(lit, PairLiteral):
            found.append(pair_literal_holds(definition, state, lit, et.roles, array))
            continue
        rows = array[:, et.roles.index(lit.role)]
        if lit.numeric:
            column = state.numeric[rows, definition.numeric_index(lit.fluent)]
            found.append((column > lit.threshold) if lit.value else (column <= lit.threshold))
            continue
        if definition.is_base_fluent(lit.fluent):
            values = state.values[rows, definition.base_fluent_index(lit.fluent)]
        else:
            assert facts is not None
            positions = np.searchsorted(needed, rows)
            values = facts.fluent[positions, definition.derived_fluent_index(lit.fluent)]
        found.append(values == int(lit.value))
    return found


def pair_literal_holds(
    definition: RuntimeDefinition,
    state: State,
    lit: PairLiteral,
    roles: Sequence[str],
    array: np.ndarray,
) -> np.ndarray:
    """Whether a pair literal holds for each binding of ``array`` (one column per role) in the
    state: ``PAIRFL.k(x, y)`` when the pair holds; ``SOME.PAIRFL.k(x)`` when the row of ``x``
    holds a pair; ``SOMEOF.PAIRFL.k(x)`` when its column does; ``SAME.PAIRFL.k(x, y)`` when
    some ``z`` has both ``(x, z)`` and ``(y, z)``. A symmetric pair fluent holds both directions
    of every pair, so a literal about it reads both. A negated literal holds when the positive
    one does not."""
    if lit.computed:
        positive = computed_literal_holds(definition, state, lit, roles, array)
        return positive if lit.value else ~positive
    matrix = state.pairs[definition.pair_index(lit.pair_fluent)]
    first = array[:, roles.index(lit.first)]
    if lit.kind == PAIR_KIND:
        assert lit.second is not None
        second = array[:, roles.index(lit.second)]
        positive = matrix[first, second]
    elif lit.kind == PAIR_SOME:
        positive = matrix[first].any(axis=1)
    elif lit.kind == PAIR_SOMEOF:
        positive = matrix[:, first].any(axis=0)
    else:
        assert lit.second is not None and lit.kind == PAIR_SAME
        second = array[:, roles.index(lit.second)]
        positive = (matrix[first] & matrix[second]).any(axis=1)
    return positive if lit.value else ~positive


def _pair_literal_value(
    definition: RuntimeDefinition, state: State, lit: PairLiteral, roles: Sequence[str], binding
) -> bool:
    array = np.asarray([binding], dtype=np.intp)
    return bool(pair_literal_holds(definition, state, lit, roles, array)[0])


def legal(
    definition: RuntimeDefinition,
    state: State,
    event_type: str,
    bindings: Sequence[Binding] | np.ndarray,
) -> np.ndarray:
    """Whether each binding is legal in ``state``: its requirement holds and its precondition
    holds."""
    _check_state(definition, state)
    et = _event_type(definition, event_type)
    array = _bindings_array(definition, et, bindings)
    return able(definition, event_type, array) & _precondition_holds(definition, state, et, array)


def legal_bindings(
    definition: RuntimeDefinition,
    state: State,
    event_type: str,
    entities: Sequence[int] | None = None,
    places: Sequence[int] | None = None,
) -> list[Binding]:
    """Every legal binding of the event type among the given entities (every entity when None),
    in a fixed order: by agent, then patient, in entity order (the order of the entities table,
    whatever order the entities are given in). For a place event type (stage c1), the patients
    are the given places (every place when None), in place order, after the agent."""
    _check_state(definition, state)
    et = _event_type(definition, event_type)
    rows = np.unique(_entity_rows(definition, entities))
    if et.place:
        place_rows = (
            np.arange(definition.place_count, dtype=np.intp)
            if places is None
            else np.unique(np.asarray(places, dtype=np.intp))
        )
        if place_rows.size and (place_rows.min() < 0 or place_rows.max() >= definition.place_count):
            raise WorldError(f"a place index is outside 0..{definition.place_count - 1}")
        array = np.stack(
            [np.repeat(rows, place_rows.size), np.tile(place_rows, rows.size)], axis=1
        ).reshape(-1, 2)
    elif et.arity == 1:
        array = rows.reshape(-1, 1)
    else:
        agents = np.repeat(rows, rows.size)
        patients = np.tile(rows, rows.size)
        keep = agents != patients
        array = np.stack([agents[keep], patients[keep]], axis=1)
    mask = legal(definition, state, event_type, array)
    return [tuple(int(i) for i in binding) for binding in array[mask]]


# ---------------------------------------------------------------------------------------------
# apply
# ---------------------------------------------------------------------------------------------


def _check_event(definition: RuntimeDefinition, event: Event) -> EventTypeRecord:
    """The event's event type, after checking that the event is well formed. A malformed event
    is an illegal event."""
    text = event.describe(definition)
    try:
        et = definition.event_type(event.event_type)
    except WorldError:
        raise IllegalEventError(
            f"{text} is illegal: {event.event_type} is not an event type of the definition"
        ) from None
    if et.is_category:
        raise IllegalEventError(
            f"{text} is illegal: {et.label} is a category of event types, not an event type"
        )
    if et.place and not et.performable:
        raise IllegalEventError(
            f"{text} is illegal: {et.label} is a place event type with a requirement alone (no "
            f"move or act), so no event of it can be applied"
        )
    if len(event.binding) != et.arity:
        raise IllegalEventError(
            f"{text} is illegal: {et.label} has the roles {', '.join(et.roles)}, but the "
            f"binding names {len(event.binding)} entities"
        )
    if et.place:
        agent, place = event.binding
        if not 0 <= int(agent) < definition.entity_count:
            raise IllegalEventError(
                f"{text} is illegal: entity index {agent} is outside the entities table"
            )
        if not 0 <= int(place) < definition.place_count:
            raise IllegalEventError(
                f"{text} is illegal: place index {place} is outside the places table"
            )
        return et
    for i in event.binding:
        if not 0 <= int(i) < definition.entity_count:
            raise IllegalEventError(
                f"{text} is illegal: entity index {i} is outside the entities table"
            )
    if len(set(event.binding)) != len(event.binding):
        raise IllegalEventError(f"{text} is illegal: a binding never uses one entity twice")
    return et


def _check_legal(
    definition: RuntimeDefinition, state: State, event: Event, et: EventTypeRecord
) -> None:
    array = np.asarray([event.binding], dtype=np.intp)
    text = event.describe(definition)
    if not able(definition, et.label, array)[0]:
        raise IllegalEventError(
            f"{text} is illegal: its requirement {et.requirement} does not hold"
        )
    if not _precondition_holds(definition, state, et, array)[0]:
        facts = derive(definition, state, _entities_of(et, event.binding))
        for lit in et.precondition:
            if isinstance(lit, PairLiteral):
                if not _pair_literal_value(definition, state, lit, et.roles, event.binding):
                    raise IllegalEventError(
                        f"{text} is illegal: the precondition literal {lit.text} does not hold"
                        + (" (a compiled literal of the profile)" if lit.compiled else "")
                    )
                continue
            row = et.roles.index(lit.role)
            entity = event.binding[row]
            if lit.numeric:
                number = float(state.numeric[entity, definition.numeric_index(lit.fluent)])
                if not lit.holds_for(number):
                    raise IllegalEventError(
                        f"{text} is illegal: the precondition literal {lit.text} does not hold "
                        f"({lit.fluent} of {definition.entity_labels[entity]} is {number!r})"
                    )
                continue
            if definition.is_base_fluent(lit.fluent):
                value = state.values[entity, definition.base_fluent_index(lit.fluent)]
            else:
                value = facts.fluent[row, definition.derived_fluent_index(lit.fluent)]
            if int(value) != int(lit.value):
                raise IllegalEventError(
                    f"{text} is illegal: the precondition literal {lit.text} does not hold "
                    f"({lit.fluent} of {definition.entity_labels[entity]} is {int(value)})"
                )
        raise AssertionError("the precondition fails but every literal holds")


Key = tuple
"""A fact an event reads or writes: ``(entity, fluent)`` for a base Boolean or numeric fluent,
``(pair fluent, first, second)`` for one ordered pair of a pair fluent (stage c2a; the second
argument of a location fluent's pair is a place index, stage c3a), and, since stage c2b's
follow-up (Jon's ruling 3 of October 21, 2026), ``("row", pair fluent, entity)`` for every pair
of a row and ``("column", pair fluent, entity)`` for every pair of a column, so that a row or a
column is one entry of a read or write set rather than every pair in it; since stage c3a also
``("place_column", location fluent, place)`` for every pair of a place's column (what ``SOMEOF``
of a place reads). A move writes the row of its agent on its location fluent. ``overlaps`` says
when two keys share a fact."""
ROW = "row"
COLUMN = "column"
PLACE_COLUMN = "place_column"
ALL = "all"
"""The tag of the key ``(ALL, fluent, -1)``: every pair of a pair fluent, what a chain literal
reads (stage d6)."""
_TAGS = (ROW, COLUMN, PLACE_COLUMN)


def _fluent_of(key: Key) -> str:
    """The pair fluent a pair key is about: the tag's second element, or a pair key's first."""
    return key[1] if key[0] in _TAGS or key[0] == ALL else key[0]


def overlaps(a: Key, b: Key) -> bool:
    """Whether two keys share a fact: equal keys; a pair and the row of its first argument or
    the column of its second (the place's column, for a location fluent); a row and a column of
    one pair fluent of two different entities (they share the pair from the one to the other);
    and a row and a place's column of one location fluent (they share the pair from the entity
    to the place). Two different rows, or two different columns, share nothing, and a base
    fluent shares nothing with a pair. The key of every pair of a pair fluent (stage d6, what a
    chain literal reads) shares a fact with every key of that pair fluent."""
    if a == b:
        return True
    if len(a) != 3 or len(b) != 3:
        return False
    if a[0] == ALL or b[0] == ALL:
        return _fluent_of(a) == _fluent_of(b)
    if a[0] in _TAGS:
        if b[0] in _TAGS:
            if a[0] == b[0] or a[1] != b[1]:
                return False
            if PLACE_COLUMN in (a[0], b[0]):
                return ROW in (a[0], b[0])
            return a[2] != b[2]
        return overlaps(b, a)
    if b[0] == ROW:
        return b[1] == a[0] and b[2] == a[1]
    if b[0] in (COLUMN, PLACE_COLUMN):
        return b[1] == a[0] and b[2] == a[2]
    return False


def covered(writes: Iterable[Key], reads: Iterable[Key]) -> list[Key]:
    """The written keys that share a fact with some read key, sorted (base keys before pair
    keys, each kind in its own order, so that keys of two kinds never compare)."""
    reads = tuple(reads)
    return sorted(
        (w for w in writes if any(overlaps(w, r) for r in reads)), key=lambda k: (len(k), k)
    )


def _any_overlap(writes: Iterable[Key], reads: Iterable[Key]) -> bool:
    reads = tuple(reads)
    return any(overlaps(w, r) for w in writes for r in reads)


def _pair_keys(
    definition: RuntimeDefinition,
    effect: Effect,
    event: Event,
    et: EventTypeRecord,
    for_interference: bool = False,
) -> list[Key]:
    """The ordered pairs a pair effect writes: the pair between its roles, and its reverse for a
    symmetric pair fluent. For non-interference (``for_interference``), an add on a location
    fluent writes the whole row of its agent (the total functional replacement, stage c3a)."""
    assert effect.second is not None
    first = event.binding[et.roles.index(effect.role)]
    second = event.binding[et.roles.index(effect.second)]
    fluent = definition.pair_fluent(effect.fluent)
    if fluent.total and for_interference:
        return [(ROW, effect.fluent, first)]
    keys: list[Key] = [(effect.fluent, first, second)]
    if fluent.symmetric:
        keys.append((effect.fluent, second, first))
    return keys


def _writes(
    event: Event,
    et: EventTypeRecord,
    definition: RuntimeDefinition | None = None,
    group: Mapping[int, int | None] | None = None,
) -> dict[Key, bool | float]:
    """The facts the event may write, ``{key: value}`` (a numeric effect's signed constant for a
    numeric fluent; an ordered pair, and its reverse for a symmetric pair fluent, for a pair
    effect): every effect counts, whether or not its condition holds in the state. An automatic
    ending (stage d3a) writes the row and the column of its role's entity on its pair fluent
    and on every pair fluent included in it. With the move's carry group (stage d3b, computed
    in the step's starting state by :func:`carry_group_of`) the move also writes the place of
    every member, and its endings write every member's rows and columns."""
    found: dict[Key, bool | float] = {}
    members = list(group) if group else None
    for effect in et.effects:
        if effect.carry:
            assert definition is not None and et.location is not None
            for member in members or ():
                found[(ROW, et.location, member)] = True
        elif effect.ending:
            assert definition is not None
            entity = event.binding[et.roles.index(effect.role)]
            for fluent in _ended_fluents(definition, effect):
                for member in members or [entity]:
                    found[(ROW, fluent, member)] = False
                    found[(COLUMN, fluent, member)] = False
        elif effect.pair:
            assert definition is not None
            for key in _pair_keys(definition, effect, event, et, for_interference=True):
                found[key] = effect.value
        else:
            found[(event.binding[et.roles.index(effect.role)], effect.fluent)] = effect.value
    return found


def _ended_fluents(definition: RuntimeDefinition, effect: Effect) -> list[str]:
    """The pair fluents an automatic ending writes (stage d3a): its own, and every base pair
    fluent included in it, transitively, whose pairs end with the including pairs."""
    return [effect.fluent, *definition.links.included_in(effect.fluent)]


def _pair_reads(
    definition: RuntimeDefinition, lit: PairLiteral, roles: Sequence[str], binding: Binding
) -> list[Key]:
    """The ordered pairs a pair literal reads, every pair of a row or a column counted: the pair
    (both directions for a symmetric pair fluent), the row of the role (``SOME``), the column
    (``SOMEOF``; a place's column on a location fluent, stage c3a), the rows of both roles
    (``SAME``), or every pair of the pair fluent (a chain, stage d6)."""
    fluent = definition.pair_fluent(lit.pair_fluent)
    first = binding[roles.index(lit.first)]
    if lit.kind == PAIR_KIND:
        assert lit.second is not None
        second = binding[roles.index(lit.second)]
        keys: list[Key] = [(fluent.label, first, second)]
        if fluent.symmetric:
            keys.append((fluent.label, second, first))
        return keys
    if lit.kind == PAIR_SOME:
        return _row_keys(definition, fluent.label, first)
    if lit.kind in (PAIR_SOMEOF, COMPUTED_WITH, COMPUTED_VIA) and (
        lit.kind == PAIR_SOMEOF or lit.backward
    ):
        # the column of the first role: a place's column on a location fluent (stage c3a)
        if fluent.location:
            return [(PLACE_COLUMN, fluent.label, first)]
        return _column_keys(definition, fluent.label, first)
    if lit.kind in (COMPUTED_WITH, COMPUTED_VIA):
        # a forward computed literal of stage d2 reads the row of its first role; the static
        # feature or relation it also reads is never written
        return _row_keys(definition, fluent.label, first)
    if lit.kind == COMPUTED_CHAIN:
        # a chain literal (stage d6) reads every pair of its pair fluent
        return [(ALL, fluent.label, -1)]
    assert lit.second is not None and lit.kind in (PAIR_SAME, COMPUTED_PARTNERS)
    second = binding[roles.index(lit.second)]
    return _row_keys(definition, fluent.label, first) + _row_keys(definition, fluent.label, second)


def _row_keys(definition: RuntimeDefinition, fluent: str, entity: int) -> list[Key]:
    """The row of an entity as one key (every pair ``(entity, z)``)."""
    return [(ROW, fluent, entity)]


def _column_keys(definition: RuntimeDefinition, fluent: str, entity: int) -> list[Key]:
    """The column of an entity as one key (every pair ``(z, entity)``)."""
    return [(COLUMN, fluent, entity)]


def _cone_reads(definition: RuntimeDefinition, fluent: str, entity: int) -> list[Key]:
    """What a literal on a fluent of an entity reads: the base fluents of its cone, and, through
    the pair literals of its rule, the rows and columns of the entity (stage c2a)."""
    keys: list[Key] = [(entity, base) for base in definition.cone(fluent)]
    for kind, pair_fluent in definition.pair_cone(fluent):
        if kind == "row":
            keys.extend(_row_keys(definition, pair_fluent, entity))
        else:
            keys.extend(_column_keys(definition, pair_fluent, entity))
    return keys


def _reads_by_reader(
    definition: RuntimeDefinition, event: Event, et: EventTypeRecord, state: State | None = None
) -> dict[Key, str]:
    """The facts the event's precondition and its effects' conditions read, through the cone of
    every derived fluent: ``{key: reader}``, the reader being ``"the precondition"`` or ``"a
    condition"`` (the precondition when both read). A static literal of a condition reads
    nothing that an event can write. A pair literal reads its pair (both directions of a
    symmetric one), or the row or the column it names, as one key each (stage c2a; the keys
    since stage c2b's follow-up). A move with carry effects (stage d3b) also reads, in
    ``state``, what its carry group depends on: the row or the column of every candidate
    member on every carrying pair fluent, and the carry conditions over every candidate
    carrier and its carried partners (``"the carrying"``)."""
    found: dict[Key, str] = {}
    if state is not None:
        for key in _carry_reads(definition, state, event, et):
            found[key] = "the carrying"
    for effect in et.effects:
        for lit in effect.condition:
            if isinstance(lit, PairLiteral):
                for key in _pair_reads(definition, lit, et.roles, event.binding):
                    found[key] = "a condition"
                continue
            if lit.kind == "feature":
                continue
            entity = event.binding[et.roles.index(lit.role)]
            for key in _cone_reads(definition, lit.symbol, entity):
                found[key] = "a condition"
    for lit in et.precondition:
        if isinstance(lit, PairLiteral):
            for key in _pair_reads(definition, lit, et.roles, event.binding):
                found[key] = "the precondition"
            continue
        entity = event.binding[et.roles.index(lit.role)]
        for key in _cone_reads(definition, lit.fluent, entity):
            found[key] = "the precondition"
    return found


def _reader_of(reads: Mapping[Key, str], key: Key) -> str:
    """Who reads a written fact: ``"the precondition"`` when any precondition read shares the
    fact (a row or a column read covers every pair in it), else ``"a condition"``."""
    readers = {reader for read, reader in reads.items() if overlaps(key, read)}
    return "the precondition" if "the precondition" in readers else "a condition"


def _reads(definition: RuntimeDefinition, event: Event, et: EventTypeRecord) -> set[Key]:
    """The facts the event's precondition and its effects' conditions read, through the cone of
    every derived fluent."""
    return set(_reads_by_reader(definition, event, et))


InterferenceSets = tuple[frozenset, dict]
"""What non-interference needs of one event: its write keys and its read keys by reader."""


def interference_sets(
    definition: RuntimeDefinition, event: Event, state: State | None = None
) -> InterferenceSets:
    """The write keys and the read keys of a well-formed event, computed once so that a policy
    can compare one event with many (stage c2b's follow-up). A move with carry effects (stage
    d3b) writes the places and the pairs of its carry group, which the step's starting state
    decides: give ``state`` in a world with carrying pair fluents."""
    et = definition.event_type(event.event_type)
    group = carry_group_of(definition, state, event, et) if state is not None else None
    return (
        frozenset(_writes(event, et, definition, group)),
        _reads_by_reader(definition, event, et, state),
    )


def interferes_sets(a: InterferenceSets, b: InterferenceSets) -> bool:
    """Whether two events interfere, by their sets: a shared write, or a write of one that
    shares a fact with a read of the other."""
    writes_a, reads_a = a
    writes_b, reads_b = b
    return (
        _any_overlap(writes_a, writes_b)
        or _any_overlap(writes_a, reads_b)
        or _any_overlap(writes_b, reads_a)
    )


def _entities_of(et: EventTypeRecord, binding: Binding) -> list[int]:
    """The entities of a binding: the agent alone for a place event type, whose patient is a
    place (stage c3a)."""
    return list(binding[:1]) if et.place else list(binding)


def _condition_holds(
    definition: RuntimeDefinition,
    state: State,
    event: Event,
    et: EventTypeRecord,
    effect: Effect,
    facts: DerivedFacts | None,
) -> bool:
    """Whether the effect's condition holds for the event's binding in ``state``: every literal
    has its value, a static feature from the static facts, a base fluent from the state, a
    derived fluent from ``facts`` (the derived facts of the bound entities in the state). An
    effect without a condition always holds."""
    statics = static_facts(definition)
    for lit in effect.condition:
        if isinstance(lit, PairLiteral):
            if not _pair_literal_value(definition, state, lit, et.roles, event.binding):
                return False
            continue
        row = et.roles.index(lit.role)
        entity = event.binding[row]
        if lit.numeric:
            if not lit.holds_for(
                float(state.numeric[entity, definition.numeric_index(lit.symbol)])
            ):
                return False
            continue
        if lit.kind == "feature":
            value = statics.values[lit.symbol][entity]
        elif definition.is_base_fluent(lit.symbol):
            value = state.values[entity, definition.base_fluent_index(lit.symbol)]
        else:
            assert facts is not None
            value = facts.fluent[row, definition.derived_fluent_index(lit.symbol)]
        if int(value) != int(lit.value):
            return False
    return True


def _needs_derived(definition: RuntimeDefinition, et: EventTypeRecord) -> bool:
    return any(
        not lit.pair and lit.kind == "fluent" and not definition.is_base_fluent(lit.symbol)
        for effect in et.effects
        for lit in effect.condition
    )


def _fired(
    definition: RuntimeDefinition, state: State, event: Event, et: EventTypeRecord
) -> dict[Key, bool | float]:
    """The facts the event writes in ``state``: its effects whose conditions hold there, judged
    before any effect of the step (a numeric effect's value is its signed constant; a pair
    effect's both directions for a symmetric pair fluent)."""
    facts = None
    if _needs_derived(definition, et):
        facts = derive(definition, state, _entities_of(et, event.binding))
    found: dict[Key, bool | float] = {}
    for effect in et.effects:
        if effect.ending or effect.carry:
            continue  # applied by ``apply_step`` after every named effect (stages d3a, d3b)
        if not _condition_holds(definition, state, event, et, effect, facts):
            continue
        if effect.pair:
            for key in _pair_keys(definition, effect, event, et):
                found[key] = effect.value
        else:
            found[(event.binding[et.roles.index(effect.role)], effect.fluent)] = effect.value
    return found


def _fact(definition: RuntimeDefinition, key: Key) -> str:
    labels = definition.entity_labels
    if len(key) == 3:
        if key[0] == ROW:
            what = "the place" if definition.pair_fluent(key[1]).location else "the row"
            return f"{what} of {labels[key[2]]} on {key[1]}"
        if key[0] == COLUMN:
            return f"the column of {labels[key[2]]} on {key[1]}"
        if key[0] == PLACE_COLUMN:
            return f"the column of {definition.place_labels[key[2]]} on {key[1]}"
        if key[0] == ALL:
            return f"every pair of {key[1]}"
        second = definition.labels_of(definition.pair_fluent(key[0]).targets_sort)[key[2]]
        return f"{key[0]} between {labels[key[1]]} and {second}"
    return f"{key[1]} of {labels[key[0]]}"


def interferes(
    definition: RuntimeDefinition, a: Event, b: Event, state: State | None = None
) -> bool:
    """Whether two well-formed events interfere: both write the same fluent of the same entity
    (an effect counts whatever its condition), one writes a base fluent that the other's
    precondition or a condition of one of its effects reads (through the cones of derived
    fluents), or the two are the same event. In a world with carrying pair fluents (stage d3b)
    the step's starting state decides what a move writes: give ``state``."""
    if a == b:
        return True
    return interferes_sets(
        interference_sets(definition, a, state), interference_sets(definition, b, state)
    )


# Carrying (stage d3b) --------------------------------------------------------------------------


def _carrying_of(definition: RuntimeDefinition, et: EventTypeRecord) -> list:
    """The carrying pair fluents of a move's carry effects, in effect order (label order)."""
    return [definition.pair_fluent(e.fluent) for e in et.effects if e.carry]


def _carried_partners(definition: RuntimeDefinition, state: State):
    """The entities an entity carries on a pair fluent in ``state``, in entity order: the
    second arguments of its row when the first argument carries, else the first arguments of
    its column."""

    def partners(fluent, x: int) -> list[int]:
        matrix = state.pairs[definition.pair_index(fluent.label)]
        row = matrix[x] if fluent.carrier_first else matrix[:, x]
        return [int(y) for y in np.flatnonzero(row)]

    return partners


def carry_condition_holds(
    definition: RuntimeDefinition,
    state: State,
    fluent,
    carrier: int,
    carried: int,
    target: int | None = None,
) -> bool:
    """Whether a conditional carrying pair fluent's condition holds over a carrier and a
    carried entity in ``state``: every literal has its value, over the roles ``carrier`` and
    ``carried``, as an effect's condition is judged; a direction literal (stage d4, WM.85)
    reads the move's ``target`` too. A pair fluent without a condition (one that carries
    always) carries."""
    condition = fluent.carry_condition or ()
    if not condition:
        return True
    if target is None:
        if any(isinstance(lit, PairLiteral) and TARGET_ROLE in lit.roles for lit in condition):
            raise WorldError(
                f"the carry condition of {fluent.label} reads the move's target, which was not "
                f"given"
            )
        target = 0
    binding = (carrier, carried, target)
    facts = None
    if any(
        not lit.pair and lit.kind == "fluent" and not definition.is_base_fluent(lit.symbol)
        for lit in condition
    ):
        facts = derive(definition, state, list(binding))
    statics = static_facts(definition)
    for lit in condition:
        if isinstance(lit, PairLiteral):
            if not _pair_literal_value(definition, state, lit, CARRY_CONDITION_ROLES, binding):
                return False
            continue
        row = CARRY_ROLES.index(lit.role)
        entity = binding[row]
        if lit.numeric:
            if not lit.holds_for(
                float(state.numeric[entity, definition.numeric_index(lit.symbol)])
            ):
                return False
            continue
        if lit.kind == "feature":
            value = statics.values[lit.symbol][entity]
        elif definition.is_base_fluent(lit.symbol):
            value = state.values[entity, definition.base_fluent_index(lit.symbol)]
        else:
            assert facts is not None
            value = facts.fluent[row, definition.derived_fluent_index(lit.symbol)]
        if int(value) != int(lit.value):
            return False
    return True


def carry_group_of(
    definition: RuntimeDefinition, state: State, event: Event, et: EventTypeRecord
) -> dict[int, int | None] | None:
    """The carry group of a move in ``state`` (stage d3b, WM.85): every entity the mover
    carries, directly or through chains, on the carrying pair fluents of the move's carry
    effects, each to its direct carrier (the mover to None), in the order found; None for an
    event without carry effects."""
    carrying = _carrying_of(definition, et)
    if not carrying:
        return None
    return carry_group(
        int(event.binding[0]),
        carrying,
        _carried_partners(definition, state),
        lambda fluent, x, y: carry_condition_holds(
            definition, state, fluent, x, y, int(event.binding[1])
        ),
    )


def _carry_reads(
    definition: RuntimeDefinition, state: State, event: Event, et: EventTypeRecord
) -> list[Key]:
    """What a move's carry group depends on in ``state``: for every candidate member (the
    mover, and every entity reached whatever the conditions say) its row or its column on every
    carrying pair fluent, and for every conditional carrying pair fluent the condition's reads
    over the candidate and each of its carried partners."""
    carrying = _carrying_of(definition, et)
    if not carrying:
        return []
    partners = _carried_partners(definition, state)
    candidates = carry_candidates(int(event.binding[0]), carrying, partners)
    found: list[Key] = []
    for x in candidates:
        for fluent in carrying:
            found.append((ROW if fluent.carrier_first else COLUMN, fluent.label, x))
            if not fluent.carry_condition:
                continue
            for y in partners(fluent, x):
                for lit in fluent.carry_condition:
                    if isinstance(lit, PairLiteral):
                        target = int(event.binding[1])
                        found.extend(
                            _pair_reads(definition, lit, CARRY_CONDITION_ROLES, (x, y, target))
                        )
                        continue
                    if lit.kind == "feature":
                        continue
                    entity = (x, y)[CARRY_ROLES.index(lit.role)]
                    if lit.numeric:
                        found.append((entity, lit.symbol))
                    else:
                        found.extend(_cone_reads(definition, lit.symbol, entity))
    return found


@dataclass(frozen=True)
class StepResult:
    """What one step computes: the state after it, and the numeric values after the effects
    and before the drift (shape ``(entities, numeric fluents)``), which histories record as the
    effects' changes."""

    state: State
    after_effects: np.ndarray


def apply(
    definition: RuntimeDefinition, state: State, events: Iterable[Event], drift: bool = True
) -> State:
    """The state after one step. Every event must be legal in ``state``, and the events must
    not interfere; otherwise :class:`IllegalEventError` or :class:`InterferenceError` names the
    event and the reason. The effects whose conditions hold in ``state`` are applied (every
    condition is judged in the starting state, before any effect of the step); unwritten base
    fluents keep their values; each numeric value becomes ``clamp(clamp(v + e) + d)``. With
    ``drift`` false the effects alone are applied, each clamped, and the drift is left out: the
    device by which a step's events can be applied one at a time (the drift is added once per
    step, not once per event)."""
    return apply_step(definition, state, events, drift).state


def apply_step(
    definition: RuntimeDefinition, state: State, events: Iterable[Event], drift: bool = True
) -> StepResult:
    """``apply``, with the numeric values after the effects and before the drift beside the
    state after the step."""
    _check_state(definition, state)
    events = tuple(events)
    types = [_check_event(definition, event) for event in events]
    for event, et in zip(events, types, strict=True):
        _check_legal(definition, state, event, et)
    # the carry groups of the moves (stage d3b), in the starting state
    groups = [
        carry_group_of(definition, state, event, et)
        for event, et in zip(events, types, strict=True)
    ]
    writes = [
        _writes(event, et, definition, group)
        for (event, et), group in zip(zip(events, types, strict=True), groups, strict=True)
    ]
    reads = [
        _reads_by_reader(definition, event, et, state)
        for event, et in zip(events, types, strict=True)
    ]
    for a in range(len(events)):
        for b in range(a + 1, len(events)):
            first, second = events[a].describe(definition), events[b].describe(definition)
            if events[a] == events[b]:
                raise InterferenceError(f"{first} occurs twice in the step")
            shared = covered(writes[a], writes[b])
            if shared:
                raise InterferenceError(
                    f"{first} and {second} interfere: both write {_fact(definition, shared[0])}"
                )
            for writer, reader, w, r in (
                (first, second, writes[a], reads[b]),
                (second, first, writes[b], reads[a]),
            ):
                shared = covered(w, r)
                if shared:
                    raise InterferenceError(
                        f"{writer} and {reader} interfere: {writer} writes "
                        f"{_fact(definition, shared[0])}, which {_reader_of(r, shared[0])} of "
                        f"{reader} reads"
                    )
    values = np.array(state.values, dtype=np.uint8, copy=True)
    numeric = np.array(state.numeric, dtype=np.float64, copy=True)
    # The pair matrices are copied only where a fired effect writes one (stage c2b's follow-up);
    # an unwritten matrix is shared with the state before the step, read-only as every state's.
    fired = [_fired(definition, state, event, et) for event, et in zip(events, types, strict=True)]
    written = {definition.pair_index(key[0]) for found in fired for key in found if len(key) == 3}
    # the automatic endings (stage d3a): the entity whose role an ending names, and the pair
    # fluents it ends, applied after every named effect of the step; with a carry group (stage
    # d3b) every member's pairs end, those within the group spared under a scope (the members
    # share the new place), none spared under an inclusion in another computed fact
    endings = [
        (
            list(group) if group else [event.binding[et.roles.index(effect.role)]],
            _ended_fluents(definition, effect),
            bool(group) and definition.links[effect.link].kind == SCOPE,
        )
        for (event, et), group in zip(zip(events, types, strict=True), groups, strict=True)
        for effect in et.effects
        if effect.ending
    ]
    written |= {definition.pair_index(f) for _, fluents, _ in endings for f in fluents}
    pairs = [
        np.array(matrix, dtype=bool, copy=True) if k in written else matrix
        for k, matrix in enumerate(state.pairs)
    ]
    low, high = definition.range_bounds
    for found in fired:
        for key, value in found.items():
            if len(key) == 3:
                k = definition.pair_index(key[0])
                if definition.pair_fluents[k].total:
                    # the total functional replacement (stage c3a): the add of a location pair
                    # deletes the old pair of the row in the same step
                    pairs[k][key[1], :] = False
                pairs[k][key[1], key[2]] = bool(value)
                continue
            entity, fluent = key
            if definition.is_numeric_fluent(fluent):
                j = definition.numeric_index(fluent)
                numeric[entity, j] = clamp(
                    float(numeric[entity, j]) + float(value), low[j], high[j]
                )
            else:
                values[entity, definition.base_fluent_index(fluent)] = int(value)
    # the carried changes (stage d3b): every member of a move's carry group but the mover goes
    # to the mover's new place, after the moves and before the endings
    for (event, et), group in zip(zip(events, types, strict=True), groups, strict=True):
        if not group:
            continue
        k = definition.pair_index(et.location)
        mover, target = int(event.binding[0]), int(event.binding[1])
        for member in group:
            if member != mover:
                pairs[k][member, :] = False
                pairs[k][member, target] = True
    for members, fluents, spare in endings:
        for fluent in fluents:
            k = definition.pair_index(fluent)
            kept = pairs[k][np.ix_(members, members)].copy() if spare else None
            pairs[k][members, :] = False
            pairs[k][:, members] = False
            if kept is not None:
                pairs[k][np.ix_(members, members)] = kept
    after_effects = np.array(numeric, copy=True)
    if numeric.shape[1] and drift:
        numeric = np.minimum(np.maximum(numeric + definition.drift_vector[None, :], low), high)
    _check_profiles(definition, pairs, events, written)
    _check_links(definition, pairs, events, written)
    return StepResult(State(values, numeric, tuple(pairs)), after_effects)


def link_relations(definition: RuntimeDefinition) -> dict[str, np.ndarray]:
    """The matrices of the static relations the links' computed facts read (stage d3a), by
    relation label, computed once per definition."""
    cache = definition.cache.get("link_relations")
    if cache is not None:
        return cache
    found: dict[str, np.ndarray] = {}
    for link in definition.links:
        if link.computed and link.kind != "scope":
            relation = definition.computed_fact(link.second).relation
            if relation is not None and relation not in found:
                found[relation] = relation_matrix(definition, relation)
    definition.cache["link_relations"] = found
    return found


def link_violations_of(
    definition: RuntimeDefinition, pairs: Sequence[np.ndarray], only: Iterable[str] | None = None
):
    """The links that do not hold in the pair matrices, with the pairs that break each (stage
    d3a); with ``only`` the pair fluents a step wrote, the links no written pair fluent touches
    are skipped."""
    if not definition.links:
        return []
    matrices = {f.label: m for f, m in zip(definition.pair_fluents, pairs, strict=True)}
    return link_violations(
        definition.links,
        matrices,
        definition.computed_by_label,
        link_relations(definition),
        only,
    )


def _check_links(
    definition: RuntimeDefinition,
    pairs: Sequence[np.ndarray],
    events: Sequence[Event],
    written: set[int],
) -> None:
    """Every link holds after the step (stage d3a); otherwise :class:`LinkViolationError` names
    the link, the pairs that break it, and the events. The compiled literals and effects and the
    automatic endings make a violation impossible for a correct definition."""
    if not definition.links:
        return
    only = [definition.pair_fluents[k].label for k in sorted(written)]
    violations = link_violations_of(definition, pairs, only)
    if violations:
        link, bad = violations[0]
        labels = definition.entity_labels
        held = ", ".join(
            f"({labels[int(i)]}, {labels[int(j)]})" for i, j in zip(*np.nonzero(bad), strict=True)
        )
        raise LinkViolationError(
            f"after the step the link {link.label} ({link.text}) does not hold: the pairs "
            f"{held} of {link.first} break it; the events were "
            f"{', '.join(e.describe(definition) for e in events) or 'none'}"
        )


def _check_profiles(
    definition: RuntimeDefinition,
    pairs: Sequence[np.ndarray],
    events: Sequence[Event],
    written: set[int] | None = None,
) -> None:
    """Every profile holds after the step; otherwise :class:`ProfileViolationError` names the
    pair fluent, the pairs, and the events. The compiled literals (F4) make a violation
    impossible for a correct definition. A pair fluent no effect wrote (``written`` gives the
    indices of those written) held its profile before the step and holds it after."""
    for k, (fluent, matrix) in enumerate(zip(definition.pair_fluents, pairs, strict=True)):
        if written is not None and k not in written:
            continue
        violations = profile_violations(fluent, matrix)
        if violations:
            labels = definition.entity_labels
            targets = definition.labels_of(fluent.targets_sort)
            held = ", ".join(
                f"({labels[int(i)]}, {targets[int(j)]})"
                for i, j in zip(*np.nonzero(matrix), strict=True)
            )
            raise ProfileViolationError(
                f"after the step the profile of {fluent.label} does not hold: {violations[0]}; "
                f"its pairs are {held or 'none'}; the events were "
                f"{', '.join(e.describe(definition) for e in events) or 'none'}"
            )


def fired_effects(definition: RuntimeDefinition, state: State, event: Event) -> tuple[Effect, ...]:
    """The effects of a well-formed event whose conditions hold in ``state`` (every
    unconditional effect among them): what the event writes when it is applied in that state."""
    et = _check_event(definition, event)
    facts = None
    if any(
        lit.kind == "fluent" and not definition.is_base_fluent(lit.symbol)
        for effect in et.effects
        for lit in effect.condition
    ):
        facts = derive(definition, state, _entities_of(et, event.binding))
    return tuple(
        effect
        for effect in et.effects
        if _condition_holds(definition, state, event, et, effect, facts)
    )


# ---------------------------------------------------------------------------------------------
# Comparisons (phase (b): the world)
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Mean:
    """A category's mean on a dimension, as an argument of a comparison: ``MEAN(CATEGORY.1.4)``,
    or ``MEAN(ENTITY)`` for all entities."""

    category: str


Argument = int | Mean
"""An argument of a comparison: an entity (by index) or a category mean."""


def class_sort(definition: RuntimeDefinition, category: str) -> str:
    """The sort of a comparison class (stage d1): the sort whose comparison root the class is
    (``ENTITY``, ``EVERYPLACE``) or whose category prefix it carries, by the sorts block."""
    sort = definition.sort_of_label(category)
    if sort is None:
        raise WorldError(f"{category} is not a comparison class of any sort of the definition")
    return sort


def is_place_class(definition: RuntimeDefinition, category: str) -> bool:
    """Whether a comparison class is a class of places, by its sort."""
    return class_sort(definition, category) == PLACE_SORT


def _leaf_members(leaves: Sequence[str], category: str) -> list[int]:
    prefix = category + "."
    return [i for i, leaf in enumerate(leaves) if leaf == category or leaf.startswith(prefix)]


def members(definition: RuntimeDefinition, category: str) -> np.ndarray:
    """The indices of the entities below a category: those whose leaf is the category or below
    it, read off the leaf labels (``CATEGORY.1.3.2`` is below ``CATEGORY.1.3``); every entity
    for ``ENTITY``. For a class of places (stage c1), ``EVERYPLACE`` or a place category, the
    indices of the places below it."""
    sort = class_sort(definition, category)
    if definition.sorts.is_comparison_root(category):
        return np.arange(definition.count_of(sort), dtype=np.intp)
    found = _leaf_members(definition.leaves_of(sort), category)
    if not found:
        raise WorldError(
            f"{category} is not a category of the definition's "
            f"{'places' if sort == PLACE_SORT else 'entities'}"
        )
    return np.array(found, dtype=np.intp)


def _ancestor_categories(leaves: Sequence[str]) -> tuple[str, ...]:
    found: dict[str, None] = {}
    for leaf in leaves:
        parts = leaf.split(".")
        for k in range(2, len(parts) + 1):
            found.setdefault(".".join(parts[:k]), None)
    return tuple(
        sorted(found, key=lambda c: tuple(int(p) if p.isdigit() else p for p in c.split(".")))
    )


def categories(definition: RuntimeDefinition) -> tuple[str, ...]:
    """Every category the leaves name, from the top down, with every ancestor: the comparison
    classes beside ``ENTITY``."""
    return _ancestor_categories(definition.leaves)


def place_categories(definition: RuntimeDefinition) -> tuple[str, ...]:
    """Every category of places the place leaves name (stage c1): the comparison classes beside
    ``EVERYPLACE``."""
    return _ancestor_categories(definition.place_leaves)


def comparison_classes(
    definition: RuntimeDefinition,
) -> dict[tuple[str, str], tuple[int, float, float]]:
    """For every category and ``ENTITY``, and every scalar: the number of instances, the mean,
    and the population standard deviation of the scalar over the instances below the category
    (``derived/comparison_classes.csv`` holds the same figures); with places, ``EVERYPLACE``
    and every place category on every place scalar too. Computed once and cached."""
    cached = definition.cache.get("comparison_classes")
    if cached is not None:
        return cached
    table: dict[tuple[str, str], tuple[int, float, float]] = {}
    for sort in definition.sorts:
        scalars, values = definition.scalars_of(sort.name)
        classes = (sort.comparison_root, *_ancestor_categories(definition.leaves_of(sort.name)))
        for category in classes:
            rows = members(definition, category)
            for j, scalar in enumerate(scalars):
                column = values[rows, j]
                table[(category, scalar)] = (
                    int(rows.size),
                    float(column.mean()),
                    float(column.std()),
                )
    definition.cache["comparison_classes"] = table
    return table


def _dimension_column(
    definition: RuntimeDefinition, dimension: str, state: State | None
) -> np.ndarray:
    if dimension in definition.scalars:
        return definition.scalar_values[:, definition.scalars.index(dimension)]
    if definition.is_place_scalar(dimension):
        assert definition.place_scalar_values is not None
        return definition.place_scalar_values[:, definition.place_scalars.index(dimension)]
    if definition.is_numeric_fluent(dimension):
        if state is None:
            raise WorldError(f"a comparison of {dimension} needs a state: it is a numeric fluent")
        _check_state(definition, state)
        return state.numeric[:, definition.numeric_index(dimension)]
    raise WorldError(f"{dimension} is not a scalar dimension or a numeric fluent")


def _dimension_sort(definition: RuntimeDefinition, dimension: str) -> str:
    """The sort of a dimension's argument (stage d1): a scalar's or a numeric fluent's."""
    try:
        return definition.signature(dimension)[0]
    except WorldError:
        raise WorldError(f"{dimension} is not a scalar dimension or a numeric fluent") from None


def _check_class_of_dimension(definition: RuntimeDefinition, dimension: str, category: str) -> None:
    """A comparison never mixes sorts (stage d1): the class's sort is the dimension's argument's
    sort, so a place scalar takes a class of places and an entity dimension a class of
    entities."""
    dimension_sort = _dimension_sort(definition, dimension)
    sort = class_sort(definition, category)
    if dimension_sort != sort:
        article = "an" if dimension_sort[0] in "aeiou" else "a"
        raise WorldError(
            f"a comparison of {dimension}, a dimension of {article} {dimension_sort}, cannot "
            f"take {category}, a class of {sort}s"
        )


def value_of(
    definition: RuntimeDefinition, dimension: str, x: Argument, state: State | None = None
) -> float:
    """An argument's value on a dimension: the entity's value, or the mean over a category's
    members, on the static scalars, or on a numeric fluent in ``state``; on a place scalar
    (stage c1), a place's value by its index, or the mean of a class of places."""
    column = _dimension_column(definition, dimension, state)
    if isinstance(x, Mean):
        _check_class_of_dimension(definition, dimension, x.category)
        return float(column[members(definition, x.category)].mean())
    sort = _dimension_sort(definition, dimension)
    count = definition.count_of(sort)
    if not 0 <= int(x) < count:
        raise WorldError(
            f"{'an' if sort[0] in 'aeiou' else 'a'} {sort} index is outside 0..{count - 1}"
        )
    return float(column[int(x)])


def greater(
    definition: RuntimeDefinition,
    dimension: str,
    x: Argument,
    y: Argument,
    state: State | None = None,
) -> bool:
    """``GREATER(dimension, x, y)``: ``x`` exceeds ``y`` on the dimension, strictly, so two
    equal values give false both ways."""
    return value_of(definition, dimension, x, state) > value_of(definition, dimension, y, state)


def above(
    definition: RuntimeDefinition,
    dimension: str,
    x: Argument,
    standard: str,
    z: float,
    state: State | None = None,
) -> bool:
    """``ABOVE(dimension, x, K, z)``: on a scalar, the value is at least ``z`` standard
    deviations above the mean of the comparison class ``K`` (a category, or ``ENTITY``); a class
    with no spread has nothing above it. On a numeric fluent, with ``RANGE`` as the standard,
    the value is strictly greater than the point at the fraction ``z`` of the way through the
    fluent's range: ``above`` at ``z`` is the numeric literal ``> point`` and ``below`` at ``z``
    its negation ``<= point`` (Jon's ruling WM.35, October 15, 2026), so a value exactly at the
    point is not above and is below."""
    value = value_of(definition, dimension, x, state)
    if definition.is_numeric_fluent(dimension):
        if standard != RANGE:
            raise WorldError(f"a comparison of {dimension} takes RANGE as its standard")
        low, high = definition.numeric_ranges[dimension]
        return value > low + z * (high - low)
    if standard == RANGE:
        raise WorldError(f"a comparison of the scalar {dimension} takes a comparison class")
    _check_class_of_dimension(definition, dimension, standard)
    _, mean, sd = comparison_classes(definition)[(standard, dimension)]
    return sd > 0 and value >= mean + z * sd


def below(
    definition: RuntimeDefinition,
    dimension: str,
    x: Argument,
    standard: str,
    z: float,
    state: State | None = None,
) -> bool:
    """``BELOW(dimension, x, K, z)``: at least ``z`` standard deviations below the mean of the
    comparison class, or, on a numeric fluent with ``RANGE``, at most the point at the fraction
    ``z`` of the way through the range (inclusive: the negation of ``above`` at ``z``)."""
    value = value_of(definition, dimension, x, state)
    if definition.is_numeric_fluent(dimension):
        if standard != RANGE:
            raise WorldError(f"a comparison of {dimension} takes RANGE as its standard")
        low, high = definition.numeric_ranges[dimension]
        return value <= low + z * (high - low)
    if standard == RANGE:
        raise WorldError(f"a comparison of the scalar {dimension} takes a comparison class")
    _check_class_of_dimension(definition, dimension, standard)
    _, mean, sd = comparison_classes(definition)[(standard, dimension)]
    return sd > 0 and value <= mean - z * sd


def increase(
    definition: RuntimeDefinition, fluent: str, x: int, before: State, after: State
) -> bool:
    """``INCREASE``: the entity's value of the numeric fluent is greater after the step than
    before it."""
    return value_of(definition, fluent, x, after) > value_of(definition, fluent, x, before)


def decrease(
    definition: RuntimeDefinition, fluent: str, x: int, before: State, after: State
) -> bool:
    """``DECREASE``: the value is less after the step than before it."""
    return value_of(definition, fluent, x, after) < value_of(definition, fluent, x, before)


__all__ = [
    "ENTITY",
    "EVERYPLACE",
    "RANGE",
    "Argument",
    "Binding",
    "DerivedFacts",
    "Event",
    "Mean",
    "State",
    "StaticFacts",
    "StepResult",
    "Key",
    "PLACE_COLUMN",
    "able",
    "able_table",
    "above",
    "apply",
    "apply_step",
    "below",
    "categories",
    "check_definition_agreement",
    "comparison_classes",
    "decrease",
    "derive",
    "fired_effects",
    "greater",
    "increase",
    "initial_state",
    "interference_sets",
    "interferes",
    "carry_condition_holds",
    "carry_group_of",
    "interferes_sets",
    "overlaps",
    "legal",
    "legal_bindings",
    "class_sort",
    "is_place_class",
    "pair_literal_holds",
    "members",
    "place_able_table",
    "place_categories",
    "place_facts",
    "static_facts",
    "value_of",
]
