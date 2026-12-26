"""Constraints and relations: the requirements of two-place event types.

A two-place event type is a relation ``R(agent, patient)`` between two entities: a conjunction
of constraints. Each constraint is a rule over the static facts of one or both roles. Its inputs
are binary PROPERTY and PART features (free or determined) and scalar threshold literals of either
role, named with the prefixes ``agent.`` and ``patient.``, and scalar comparisons between the two
roles. No constraint reads an ISA feature, a fluent, or a capacity. An entity is never related to
itself.

Every constraint is stored as its Boolean skeleton (a truth table over its literals) plus the
definitions of its literals, and printed expressions parse back to the same constraint. Every
event-type feature ``EVENTFEAT.<n>`` gets one constraint ``CONSTRAINT.EVENTFEAT.<n>``, and, with
``event_types.binary.own_constraint`` on, every event type gets one of its own,
``CONSTRAINT.<event type>``. An event type's relation is the conjunction of the constraints of its
true event-type features plus its own constraint. Every category of event types has a base
relation: the constraints of the event-type features that are defining with value 1 at the
category. Constraint sampling draws from the ``world:constraints`` stream (Part B of
``docs/specs/TAXONOMY_RELATIONS.md``, with "verb" read as "event type").
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from statistics import NormalDist
from typing import Any

import numpy as np

from semantic_world.common.boolean import TruthTable, dnf_literal_count
from semantic_world.taxonomy.config import RuleSampling, ScalarsConfig
from semantic_world.taxonomy.errors import GenerationError
from semantic_world.taxonomy.expressions import Cmp, Expr, Ge, Gt, Op, Var, literal
from semantic_world.taxonomy.features import Feature, FeatureSet
from semantic_world.taxonomy.instances import Instances
from semantic_world.taxonomy.rules import (
    MAX_TRIES,
    CountEntry,
    CountThreshold,
    PoolEntry,
    RuleSet,
    Threshold,
    _draw,
    build_function,
    count_entries,
    entry_weight,
    model_quantile_threshold,
    part_property_entries,
)
from semantic_world.taxonomy.tree import Category, Role, Tree
from semantic_world.world.config import BinaryConfig
from semantic_world.world.event_tree import EventTree, generate_event_tree, redraw_event_features

ROLES = ("agent", "patient")
FAMILIES = ("agent", "patient", "cross", "key_lock", "comparison")
CONSTRAINT_PREFIX = "CONSTRAINT"
CHUNK_ROWS = 2048


def constraint_label(owner: str) -> str:
    """The label of the constraint of an event-type feature or an event type's own."""
    return f"{CONSTRAINT_PREFIX}.{owner}"


# ---------------------------------------------------------------------------------------------
# Literals
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class RoleFeature:
    """A binary feature of the agent (``agent.PROPERTY.7``) or the patient (``patient.PART.4``)."""

    role: str
    feature: Feature

    @property
    def key(self) -> str:
        return f"{self.role}.{self.feature.label}"

    def atom(self) -> Expr:
        return Var(self.key)

    def instance_values(
        self, values: np.ndarray, scalars: np.ndarray, counts: np.ndarray | None = None
    ) -> np.ndarray:
        return values[:, self.feature.position]

    @property
    def reads_part(self) -> bool:
        """Whether the literal reads a part property (stage d5)."""
        return self.feature.gate is not None


@dataclass(frozen=True)
class RoleThreshold:
    """A threshold literal on a scalar of the agent or the patient: ``patient.SCALARDIM.1 >
    0.2031``."""

    role: str
    threshold: Threshold

    @property
    def key(self) -> str:
        return f"{self.role}.{self.threshold.key}"

    def atom(self) -> Expr:
        return Gt(f"{self.role}.{self.threshold.label}", self.threshold.threshold)

    def instance_values(
        self, values: np.ndarray, scalars: np.ndarray, counts: np.ndarray | None = None
    ) -> np.ndarray:
        return self.threshold.values(scalars)

    reads_part = False


@dataclass(frozen=True)
class RoleCount:
    """A count threshold on a rich kind of part of the agent or the patient (stage d5, WM.88):
    ``agent.COUNT.PART.3 >= 2``, true when the entity has the part and its count is at least
    the threshold. It reads the gated count column of the entity's taxonomy, which is 0 without
    the part."""

    role: str
    count: CountThreshold

    @property
    def key(self) -> str:
        return f"{self.role}.{self.count.key}"

    def atom(self) -> Expr:
        return Ge(f"{self.role}.{self.count.label}", self.count.threshold)

    def instance_values(
        self, values: np.ndarray, scalars: np.ndarray, counts: np.ndarray | None = None
    ) -> np.ndarray:
        if counts is None:
            raise ValueError(f"the literal {self.key} needs the entities' counts")
        return (np.asarray(counts)[:, self.count.column] >= self.count.threshold).astype(np.uint8)

    reads_part = True


@dataclass(frozen=True)
class ScalarComparison:
    """An order ``agent.SCALARDIM.i - patient.SCALARDIM.j > low`` (``high`` None) or a window
    ``low < agent.SCALARDIM.i - patient.SCALARDIM.j < high`` between the roles' scalars."""

    agent_scalar: int
    patient_scalar: int
    low: float
    high: float | None
    patient_prefix: str = "SCALARDIM"
    """The patient scalar's label prefix: ``SCALARDIM``, or ``PLACESCALARDIM`` when the patient
    is a place (stage c1); the agent is always an entity."""

    @property
    def agent_label(self) -> str:
        return f"SCALARDIM.{self.agent_scalar}"

    @property
    def patient_label(self) -> str:
        return f"{self.patient_prefix}.{self.patient_scalar}"

    def atom(self) -> Cmp:
        return Cmp(
            f"agent.{self.agent_label}", f"patient.{self.patient_label}", self.low, self.high
        )

    @property
    def key(self) -> str:
        return self.atom().key

    def of_difference(self, difference: np.ndarray) -> np.ndarray:
        if self.high is None:
            return difference > self.low
        return (difference > self.low) & (difference < self.high)

    def pair_values(self, agent_scalars: np.ndarray, patient_scalars: np.ndarray) -> np.ndarray:
        difference = (
            agent_scalars[:, self.agent_scalar - 1] - patient_scalars[:, self.patient_scalar - 1]
        )
        return self.of_difference(difference)


ConstraintLiteral = RoleFeature | RoleThreshold | RoleCount | ScalarComparison


def reads_part(literals) -> bool:
    """Whether any literal reads a part property or a count threshold (stage d5)."""
    return any(getattr(item, "reads_part", False) for item in literals)


def literal_role(item: ConstraintLiteral) -> str:
    """``agent``, ``patient``, or ``both`` for a comparison."""
    return "both" if isinstance(item, ScalarComparison) else item.role


# ---------------------------------------------------------------------------------------------
# Constraints
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Constraint:
    label: str
    family: str
    literals: tuple[ConstraintLiteral, ...]
    table: TruthTable
    expression: Expr
    min_dnf_literals: int

    @property
    def arity(self) -> int:
        return len(self.literals)

    @property
    def keys(self) -> list[str]:
        return [item.key for item in self.literals]

    @property
    def agent_literals(self) -> tuple[ConstraintLiteral, ...]:
        return tuple(item for item in self.literals if literal_role(item) == "agent")

    @property
    def patient_literals(self) -> tuple[ConstraintLiteral, ...]:
        return tuple(item for item in self.literals if literal_role(item) == "patient")

    @property
    def comparisons(self) -> tuple[ScalarComparison, ...]:
        return tuple(item for item in self.literals if isinstance(item, ScalarComparison))

    def depends_on_both_roles(self) -> bool:
        """Whether the skeleton depends on at least one agent input and one patient input (a
        comparison counts for both)."""
        roles = {literal_role(self.literals[i]) for i in self.table.relevant_inputs()}
        return ("agent" in roles or "both" in roles) and ("patient" in roles or "both" in roles)

    @property
    def reads_part(self) -> bool:
        """Whether the constraint reads a part property or a count threshold (stage d5)."""
        return reads_part(self.literals)

    def pair_values(
        self,
        values: np.ndarray,
        scalars: np.ndarray,
        agents: np.ndarray,
        patients: np.ndarray,
        counts: np.ndarray | None = None,
    ) -> np.ndarray:
        """The constraint for aligned pairs ``(agents[k], patients[k])``, as a bool array.
        ``counts`` (stage d5) is the entities' count matrix, needed when a literal reads one."""
        agents = np.asarray(agents, dtype=np.intp)
        patients = np.asarray(patients, dtype=np.intp)
        return self.evaluate(
            values[agents],
            scalars[agents],
            values[patients],
            scalars[patients],
            None if counts is None else counts[agents],
            None if counts is None else counts[patients],
        )

    def evaluate(
        self,
        agent_values: np.ndarray,
        agent_scalars: np.ndarray,
        patient_values: np.ndarray,
        patient_scalars: np.ndarray,
        agent_counts: np.ndarray | None = None,
        patient_counts: np.ndarray | None = None,
    ) -> np.ndarray:
        """The constraint for aligned rows of agent and patient feature and scalar matrices
        (and count matrices, stage d5)."""
        columns = {}
        for item in self.literals:
            if isinstance(item, ScalarComparison):
                columns[item.key] = item.pair_values(agent_scalars, patient_scalars)
            elif item.role == "agent":
                columns[item.key] = item.instance_values(agent_values, agent_scalars, agent_counts)
            else:
                columns[item.key] = item.instance_values(
                    patient_values, patient_scalars, patient_counts
                )
        return self.evaluate_columns(columns, agent_values.shape[0])

    def evaluate_columns(self, columns: Mapping[str, np.ndarray], rows: int) -> np.ndarray:
        """The skeleton over given literal columns, keyed by literal key."""
        if not self.literals:
            return np.full(rows, bool(self.table.bits[0]))
        stacked = np.stack(
            [
                np.broadcast_to(np.asarray(columns[key], dtype=np.uint8), (rows,))
                for key in self.keys
            ],
            axis=1,
        )
        return self.table.evaluate(stacked).astype(bool)

    def matrix(
        self,
        values: np.ndarray,
        scalars: np.ndarray,
        agents: np.ndarray,
        patient_values: np.ndarray | None = None,
        patient_scalars: np.ndarray | None = None,
        counts: np.ndarray | None = None,
        patient_counts: np.ndarray | None = None,
    ) -> np.ndarray:
        """The constraint for every pair of an agent in ``agents`` and any instance as patient:
        shape ``(len(agents), instances)``. Each literal is evaluated once per instance and the
        agent and patient columns are combined by broadcasting. The patients are the rows of
        ``patient_values`` and ``patient_scalars`` when given (the places, stage c1), and the
        agents' own table otherwise; ``counts`` and ``patient_counts`` (stage d5) are the count
        matrices of the two sides, the agents' for both when the patients' are not given and
        the patients are the agents' table."""
        agents = np.asarray(agents, dtype=np.intp)
        own_patients = patient_values is None
        if patient_values is None:
            patient_values = values
        if patient_scalars is None:
            patient_scalars = scalars
        if patient_counts is None and own_patients:
            patient_counts = counts
        n = patient_values.shape[0]
        index = np.zeros((len(agents), n), dtype=np.int64)
        for k, item in enumerate(self.literals):
            bit = 1 << (self.arity - 1 - k)
            if isinstance(item, ScalarComparison):
                difference = (
                    scalars[agents, item.agent_scalar - 1][:, None]
                    - patient_scalars[:, item.patient_scalar - 1][None, :]
                )
                index += bit * item.of_difference(difference).astype(np.int64)
            elif item.role == "agent":
                column = item.instance_values(values, scalars, counts).astype(np.int64)
                index += bit * column[agents][:, None]
            else:
                column = item.instance_values(
                    patient_values, patient_scalars, patient_counts
                ).astype(np.int64)
                index += bit * column[None, :]
        return np.asarray(self.table.bits, dtype=np.uint8)[index].astype(bool)

    def record(self) -> dict[str, Any]:
        """The constraint as a record (the form the old ``constraints.yaml`` held)."""
        return {
            "label": self.label,
            "family": self.family,
            "agent_literals": [_literal_record(item) for item in self.agent_literals],
            "patient_literals": [_literal_record(item) for item in self.patient_literals],
            "comparisons": [
                {
                    "agent": c.agent_label,
                    "patient": c.patient_label,
                    "low": c.low,
                    "high": c.high,
                }
                for c in self.comparisons
            ],
            "expression": str(self.expression),
            "truth_table": self.table.bit_string(),
            "min_dnf_literals": self.min_dnf_literals,
        }


def _literal_record(item: ConstraintLiteral) -> dict[str, Any]:
    if isinstance(item, RoleThreshold):
        return {"scalar": item.threshold.label, "threshold": item.threshold.threshold}
    if isinstance(item, RoleCount):
        return {"count": item.count.label, "threshold": item.count.threshold}
    assert isinstance(item, RoleFeature)
    return {"feature": item.feature.label}


# ---------------------------------------------------------------------------------------------
# Relations
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Relation:
    """The relation of an event type (``base`` False) or the base relation of a category of
    event types."""

    label: str
    base: bool
    constraints: tuple[Constraint, ...]

    @property
    def expression(self) -> str:
        if not self.constraints:
            return "TRUE"
        if len(self.constraints) == 1:
            return str(self.constraints[0].expression)
        return " AND ".join(f"({c.expression})" for c in self.constraints)

    def record(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "base": self.base,
            "constraints": [c.label for c in self.constraints],
            "expression": self.expression,
        }


def relation_pair_matrix(
    constraints: Sequence[Constraint],
    values: np.ndarray,
    scalars: np.ndarray,
    counts: np.ndarray | None = None,
) -> np.ndarray:
    """A conjunction of constraints over every ordered pair of rows, including a row paired with
    itself: shape ``(rows, rows)``."""
    n = values.shape[0]
    out = np.ones((n, n), dtype=bool)
    agents = np.arange(n)
    for constraint in constraints:
        out &= constraint.matrix(values, scalars, agents, counts=counts)
    return out


def leaf_pair_density(
    constraints: Sequence[Constraint],
    leaf_values: np.ndarray,
    leaf_scalars: np.ndarray,
    leaf_counts: np.ndarray | None = None,
) -> float:
    """The proportion of ordered leaf pairs (a leaf paired with itself included) for which the
    conjunction holds between the leaves' generative vectors, with their own scalars (and their
    counts, stage d5: the typical count where the leaf has the part)."""
    if leaf_values.shape[0] == 0:
        return math.nan
    return float(relation_pair_matrix(constraints, leaf_values, leaf_scalars, leaf_counts).mean())


def relations_with_own(
    relations: Relations,
    own: dict[str, Constraint],
    tree: Tree,
    redrawn: Iterable[str],
    explicit: frozenset[str] | None = None,
) -> Relations:
    """``relations`` with the own constraints replaced by ``own``, after a redraw of the own
    constraints of the event types ``redrawn`` (the planner's rounds, WM.141 and WM.152) or an
    event file's explicit requirements (``explicit``, their labels). With the density check on,
    the density of every redrawn constraint is measured again over the leaves, and so is the
    density of every event type's relation (stage d7b: until then the relation's density was
    carried over, stale for every event type whose constraints changed, so that
    ``event_type_stats.csv`` disagreed with the constraints)."""
    new = Relations(
        relations.event_tree,
        relations.feature_constraints,
        own,
        relations.instances,
        constraint_density=relations.constraint_density,
        event_type_density=relations.event_type_density,
        event_type_tries=relations.event_type_tries,
        outside_range=relations.outside_range,
        warnings=relations.warnings,
        category_redraws=relations.category_redraws,
        explicit=relations.explicit if explicit is None else explicit,
    )
    if relations.constraint_density is None:
        return new
    leaves = tree.leaves
    leaf_values = np.stack([leaf.values for leaf in leaves])
    leaf_scalars = np.stack([leaf.scalars for leaf in leaves])
    leaf_counts = np.stack([leaf.counts for leaf in leaves])
    density = dict(relations.constraint_density)
    for label in redrawn:
        density[own[label].label] = leaf_pair_density(
            [own[label]], leaf_values, leaf_scalars, leaf_counts
        )
    new.constraint_density = density
    if relations.event_type_density is not None:
        new.event_type_density = {
            **relations.event_type_density,
            **{
                event_type.label: leaf_pair_density(
                    new.relation(event_type).constraints, leaf_values, leaf_scalars, leaf_counts
                )
                for event_type in relations.event_tree.event_types
            },
        }
    return new


class Relations:
    """Every constraint and every relation of a world, with evaluation over the world's
    entities."""

    def __init__(
        self,
        event_tree: EventTree,
        feature_constraints: Sequence[Constraint],
        own_constraints: dict[str, Constraint],
        instances: Instances,
        constraint_density: dict[str, float] | None = None,
        event_type_density: dict[str, float] | None = None,
        event_type_tries: dict[str, int] | None = None,
        outside_range: tuple[str, ...] = (),
        warnings: tuple[str, ...] = (),
        explicit: frozenset[str] = frozenset(),
        category_redraws: tuple[dict[str, Any], ...] = (),
    ) -> None:
        self.event_tree = event_tree
        self.feature_constraints = tuple(feature_constraints)
        self.own_constraints = dict(own_constraints)
        self.instances = instances
        self.explicit = explicit
        """The event types whose own constraint is an explicit requirement from an event file.
        Such an event type keeps the constraints of the features that are defining at its
        ancestors (their base relations, REL.10) and loses those of its other true features."""
        self.constraint_density = constraint_density
        """Leaf-pair density of every constraint alone, when a density check is on."""
        self.event_type_density = event_type_density
        """Leaf-pair density of every event type's relation, when the density check is on."""
        self.event_type_tries = event_type_tries
        self.outside_range = outside_range
        """The event types the generator could not bring inside the density range."""
        self.warnings = warnings
        self.category_redraws = category_redraws
        """One record per category of event types whose every event type had leaf-pair density
        0 after the tuner, and whose defining constraints were drawn again (Jon's ruling
        WM.135): the category, its event types, the constraints drawn again, the tries, the
        event types alive after, and the event types outside the category tuned again."""
        self.constraints: tuple[Constraint, ...] = self.feature_constraints + tuple(
            self.own_constraints[v.label]
            for v in event_tree.event_types
            if v.label in self.own_constraints
        )
        self._by_label = {c.label: c for c in self.constraints}

    def constraint(self, label: str) -> Constraint:
        try:
            return self._by_label[label]
        except KeyError:
            raise KeyError(f"unknown constraint {label!r}") from None

    def category(self, event_type: Category | str) -> Category:
        return event_type if isinstance(event_type, Category) else self.event_tree.tree[event_type]

    def relation(self, event_type: Category | str) -> Relation:
        """An event type's relation, or the base relation of a category of event types."""
        category = self.category(event_type)
        if category.is_leaf:
            mask = category.values == 1
            if category.label in self.explicit:
                mask &= category.roles == Role.DEFINING_INHERITED
            constraints = [self.feature_constraints[i] for i in np.flatnonzero(mask)]
            own = self.own_constraints.get(category.label)
            if own is not None:
                constraints.append(own)
            return Relation(category.label, False, tuple(constraints))
        mask = category.defining_mask() & (category.free_values == 1)
        return Relation(
            category.label, True, tuple(self.feature_constraints[i] for i in np.flatnonzero(mask))
        )

    def relations(self) -> list[Relation]:
        return [self.relation(c) for c in self.event_tree.categories]

    def holds(
        self, event_type: Category | str, agents: np.ndarray, patients: np.ndarray
    ) -> np.ndarray:
        """Whether the relation holds for the aligned pairs ``(agents[k], patients[k])`` of
        instance indices. An instance is never related to itself."""
        agents = np.asarray(agents, dtype=np.intp)
        patients = np.asarray(patients, dtype=np.intp)
        result = agents != patients
        values, scalars = self.instances.values, self.instances.scalars
        for constraint in self.relation(event_type).constraints:
            result &= constraint.pair_values(
                values, scalars, agents, patients, self.instances.counts
            )
        return result

    def matrix(self, event_type: Category | str, chunk_rows: int = CHUNK_ROWS) -> np.ndarray:
        """The relation over every ordered pair of instances, as an ``(n, n)`` bool array with a
        False diagonal, computed in chunks of agents."""
        n = len(self.instances)
        values, scalars = self.instances.values, self.instances.scalars
        constraints = self.relation(event_type).constraints
        out = np.zeros((n, n), dtype=bool)
        for start in range(0, n, chunk_rows):
            agents = np.arange(start, min(start + chunk_rows, n))
            block = np.ones((len(agents), n), dtype=bool)
            for constraint in constraints:
                block &= constraint.matrix(values, scalars, agents, counts=self.instances.counts)
            block[np.arange(len(agents)), agents] = False
            out[start : start + len(agents)] = block
        return out

    def records(self) -> list[dict[str, Any]]:
        """Every constraint's record, with its leaf-pair density when a density check is on."""
        entries = []
        for c in self.constraints:
            entry = c.record()
            if self.constraint_density is not None:
                entry["leaf_pair_density"] = self.constraint_density[c.label]
            entries.append(entry)
        return entries

    def relation_records(self) -> list[dict[str, Any]]:
        return [r.record() for r in self.relations()]


# ---------------------------------------------------------------------------------------------
# Sampling
# ---------------------------------------------------------------------------------------------


def generate_constraints(
    binary: BinaryConfig | None,
    scalars: ScalarsConfig,
    features: FeatureSet,
    event_tree: EventTree | None,
    instances: Instances,
    rng: np.random.Generator,
) -> Relations | None:
    """Sample one constraint per event-type feature and, when on, one per event type, from the
    ``world:constraints`` stream, and assemble the relations. This is the build without the
    density checks; :func:`generate_relations` is the full build."""
    if event_tree is None or binary is None:
        return None
    sampler = _ConstraintSampler(binary, scalars, features, rng)
    feature_constraints = [
        sampler.sample(constraint_label(label)) for label in event_tree.features.labels
    ]
    own: dict[str, Constraint] = {}
    if binary.own_constraint:
        for event_type in event_tree.event_types:
            own[event_type.label] = sampler.sample(constraint_label(event_type.label))
    return Relations(event_tree, feature_constraints, own, instances)


def generate_relations(
    binary: BinaryConfig | None,
    scalars: ScalarsConfig,
    rules: RuleSet,
    tree: Tree,
    instances: Instances,
    rng_constraints: np.random.Generator,
    rng_event_tree: np.random.Generator,
    rng_redraw: np.random.Generator | None = None,
) -> tuple[EventTree | None, Relations | None]:
    """The full build of the two-place event types: the constraints of the event-type features
    (with the constraint density floor), the event-type tree, and each event type's own
    constraint with the density range (``docs/proposals/2026-09-29-taxonomy-verb-density.md``).

    Densities are measured over the leaves of the category tree, never the entities. Constraints
    draw from ``world:constraints`` and the event tree from ``world:event_tree``, so with both
    checks off the build equals the one without them. With the density range on and
    ``rng_redraw`` given (the part ``world:constraints:categories``), a category of event types
    whose every event type has leaf-pair density 0 after the tuner has the constraints of its
    own defining features drawn again from ``rng_redraw`` (Jon's ruling WM.135; a corpus should
    not describe event types no one can perform); a world without such a category reads nothing
    from it.
    """
    if binary is None:
        return None, None
    settings = binary
    leaf_values = np.stack([leaf.values for leaf in tree.leaves])
    leaf_scalars = np.stack([leaf.scalars for leaf in tree.leaves])
    leaf_counts = np.stack([leaf.counts for leaf in tree.leaves])
    checks_on = settings.density is not None or settings.constraint_min_density is not None
    sampler = _ConstraintSampler(settings, scalars, rules.features, rng_constraints)
    warnings: list[str] = []
    constraint_density: dict[str, float] = {}

    def density(constraints: Sequence[Constraint]) -> float:
        return leaf_pair_density(constraints, leaf_values, leaf_scalars, leaf_counts)

    feature_constraints: list[Constraint] = []
    for label in settings.feature_labels:
        name = constraint_label(label)
        if settings.density is None and settings.constraint_min_density is None:
            constraint = sampler.sample(name)
        else:
            constraint, warning = _sample_dense_constraint(
                sampler, name, density, settings.constraint_min_density, settings.density_tries
            )
            if warning:
                warnings.append(warning)
        feature_constraints.append(constraint)
        if checks_on:
            constraint_density[name] = density([constraint])

    event_tree = generate_event_tree(binary, rng_event_tree)
    assert event_tree is not None
    own: dict[str, Constraint] = {}
    event_type_density: dict[str, float] = {}
    event_type_tries: dict[str, int] = {}
    outside: list[str] = []
    if settings.density is None:
        for event_type in event_tree.event_types:
            if settings.own_constraint:
                own[event_type.label] = sampler.sample(constraint_label(event_type.label))
    category_redraws: list[dict[str, Any]] = []
    if settings.density is not None:
        tuner = _DensityTuner(
            settings, event_tree, feature_constraints, sampler, density, rng_event_tree
        )
        for event_type in event_tree.event_types:
            result = tuner.tune(event_type)
            if result.own is not None:
                own[event_type.label] = result.own
            event_type_density[event_type.label] = result.density
            event_type_tries[event_type.label] = result.tries
        if rng_redraw is not None:
            redraw_sampler = _ConstraintSampler(settings, scalars, rules.features, rng_redraw)
            category_redraws, redraw_warnings = _redraw_dead_categories(
                settings,
                event_tree,
                feature_constraints,
                own,
                event_type_density,
                event_type_tries,
                redraw_sampler,
                density,
                rng_redraw,
            )
            warnings += redraw_warnings
            if checks_on:
                for constraint in feature_constraints:
                    constraint_density[constraint.label] = density([constraint])
        for event_type in event_tree.event_types:
            value = event_type_density[event_type.label]
            if settings.density.distance(value) != 0.0:
                outside.append(event_type.label)
                warnings.append(
                    f"event type {event_type.label} has leaf-pair density {value:.4f}, "
                    f"outside ({settings.density.min}, {settings.density.max}) after "
                    f"{event_type_tries[event_type.label]} tries"
                )
    if checks_on:
        for constraint in own.values():
            constraint_density[constraint.label] = density([constraint])
    relations = Relations(
        event_tree,
        feature_constraints,
        own,
        instances,
        constraint_density=constraint_density if checks_on else None,
        event_type_density=event_type_density if settings.density is not None else None,
        event_type_tries=event_type_tries if settings.density is not None else None,
        outside_range=tuple(outside),
        warnings=tuple(warnings),
        category_redraws=tuple(category_redraws),
    )
    return event_tree, relations


def _redraw_dead_categories(
    settings: BinaryConfig,
    event_tree: EventTree,
    feature_constraints: list[Constraint],
    own: dict[str, Constraint],
    event_type_density: dict[str, float],
    event_type_tries: dict[str, int],
    sampler: _ConstraintSampler,
    density,
    rng: np.random.Generator,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Jon's ruling WM.135. In category order, a category of event types whose every event type
    has leaf-pair density 0 has the constraints of its own defining features (defining at this
    category, with value 1) drawn again from ``sampler`` (the part
    ``world:constraints:categories``), each with the single-constraint floor, and its event
    types tuned again by a tuner on the same stream, up to ``density.max_tries`` rounds, until
    every event type of the category has a positive density; otherwise the round with the most
    event types alive (then the smallest total distance from the range) stands. Another event
    type that carries a drawn-again feature is tuned again when its density left the range. The
    feature constraints, the own constraints, the densities, and the tries are updated in
    place; the records and the warnings are returned. A category with no defining feature of
    its own to draw again is reported and left as it is."""
    assert settings.density is not None
    tuner = _DensityTuner(settings, event_tree, feature_constraints, sampler, density, rng)
    labels = event_tree.features.labels
    records: list[dict[str, Any]] = []
    warnings: list[str] = []

    def install(constraints: Mapping[int, Constraint]) -> None:
        for index, constraint in constraints.items():
            feature_constraints[index] = constraint
        tuner.feature_constraints = tuple(feature_constraints)

    def retune(event_type: Category) -> _TuneResult:
        result = tuner.tune(event_type)
        if result.own is not None:
            own[event_type.label] = result.own
        else:
            own.pop(event_type.label, None)
        event_type_density[event_type.label] = result.density
        event_type_tries[event_type.label] += result.tries
        return result

    def restore(event_type: Category, state: tuple) -> None:
        free_values, values, own_constraint, value, tries = state
        event_type.free_values = free_values.copy()
        event_type.values = values.copy()
        tuner.vectors[event_type.label] = values.tobytes()
        if own_constraint is not None:
            own[event_type.label] = own_constraint
        else:
            own.pop(event_type.label, None)
        event_type_density[event_type.label] = value
        event_type_tries[event_type.label] = tries

    def state_of(event_type: Category) -> tuple:
        return (
            event_type.free_values.copy(),
            event_type.values.copy(),
            own.get(event_type.label),
            event_type_density[event_type.label],
            event_type_tries[event_type.label],
        )

    for category in event_tree.categories:
        if category.is_leaf:
            continue
        leaves = category.leaves()
        if any(event_type_density[leaf.label] > 0.0 for leaf in leaves):
            continue
        defining = [
            int(i)
            for i in np.flatnonzero(
                (category.roles == Role.DEFINING_NEW) & (category.free_values == 1)
            )
        ]
        record: dict[str, Any] = {
            "category": category.label,
            "event_types": [leaf.label for leaf in leaves],
            "constraints": [constraint_label(labels[i]) for i in defining],
            "rounds": 0,
            "alive": 0,
            "retuned": [],
        }
        if not defining:
            warnings.append(
                f"category {category.label} has leaf-pair density 0.0000 at every event type "
                f"and no defining constraint of its own to draw again"
            )
            records.append(record)
            continue
        best: tuple[tuple[int, float], dict[int, Constraint], dict[str, tuple]] | None = None
        rounds = 0
        while rounds < settings.density.max_tries:
            rounds += 1
            drawn = {
                i: _sample_dense_constraint(
                    sampler,
                    constraint_label(labels[i]),
                    density,
                    settings.constraint_min_density,
                    settings.density_tries,
                )[0]
                for i in defining
            }
            install(drawn)
            alive = 0
            distance = 0.0
            for leaf in leaves:
                result = retune(leaf)
                alive += int(result.density > 0.0)
                distance += settings.density.distance(result.density)
            key = (alive, -distance)
            if best is None or key > best[0]:
                best = (key, drawn, {leaf.label: state_of(leaf) for leaf in leaves})
            if alive == len(leaves):
                break
        assert best is not None
        install(best[1])
        for leaf in leaves:
            restore(leaf, best[2][leaf.label])
        record["rounds"] = rounds
        record["alive"] = best[0][0]
        if best[0][0] < len(leaves):
            dead = len(leaves) - best[0][0]
            warnings.append(
                f"category {category.label} has leaf-pair density 0.0000 at {dead} of "
                f"{len(leaves)} event types after {rounds} redraws of its defining constraints"
            )
        # every other event type that carries a drawn-again feature sees a new constraint
        under = {leaf.label for leaf in leaves}
        for other in event_tree.event_types:
            if other.label in under or not any(other.values[i] == 1 for i in defining):
                continue
            constraints = tuner.base_constraints(other)
            if other.label in own:
                constraints.append(own[other.label])
            value = density(constraints)
            event_type_density[other.label] = value
            if settings.density.distance(value) != 0.0:
                retune(other)
                record["retuned"].append(other.label)
        records.append(record)
    return records, warnings


def _sample_dense_constraint(
    sampler: _ConstraintSampler, label: str, density, minimum: float | None, max_tries: int
) -> tuple[Constraint, str | None]:
    """Resample a constraint until its leaf-pair density is not degenerate (neither 0 nor 1: a
    constraint that no leaf pair satisfies makes every event type that carries its feature
    impossible, and one that every pair satisfies constrains nothing) and, with ``minimum``
    given, reaches it; otherwise keep the best candidate and return a warning."""
    floor = minimum or 0.0
    best: tuple[float, Constraint] | None = None
    for _ in range(max_tries):
        constraint = sampler.sample(label)
        value = density([constraint])
        if value >= floor and 0.0 < value < 1.0:
            return constraint, None
        score = value if value < 1.0 else -1.0
        if best is None or score > best[0]:
            best = (score, constraint)
    assert best is not None
    value = density([best[1]])
    if minimum is None:
        return best[1], (
            f"constraint {label} has leaf-pair density {value:.4f} after {max_tries} tries: "
            f"it holds for no leaf pair or for every leaf pair"
        )
    return best[1], (
        f"constraint {label} has leaf-pair density {value:.4f}, below "
        f"event_types.binary.constraint_min_density {minimum} after {max_tries} tries"
    )


CATEGORY_REDRAW_PART = "categories"
"""The part of ``world:constraints`` the redraw of a wholly never-able category's defining
constraints draws from (WM.135): ``world:constraints:categories``."""


@dataclass(frozen=True)
class _TuneResult:
    own: Constraint | None
    density: float
    tries: int
    in_range: bool


class _DensityTuner:
    """Brings each event type's leaf-pair density into the configured range, in category
    order. A density of 0 or 1 is always outside the range."""

    def __init__(
        self,
        settings: BinaryConfig,
        event_tree: EventTree,
        feature_constraints: Sequence[Constraint],
        sampler: _ConstraintSampler,
        density,
        rng: np.random.Generator,
    ) -> None:
        assert settings.density is not None
        self.settings = settings
        self.range = settings.density
        self.event_tree = event_tree
        self.feature_constraints = tuple(feature_constraints)
        self.sampler = sampler
        self.density = density
        self.rng = rng
        self.base_rates = event_tree.features.base_rates
        self.vectors: dict[str, bytes] = {
            v.label: v.values.tobytes() for v in event_tree.event_types
        }

    def distance(self, value: float) -> float:
        return self.range.distance(value)

    def base_constraints(self, event_type: Category) -> list[Constraint]:
        return [self.feature_constraints[i] for i in np.flatnonzero(event_type.values == 1)]

    def redraw(self, event_type: Category) -> bool | None:
        """Redraw the event type's non-defining features. None when nothing can change (every
        feature is defining at the parent); False when the draw duplicates another event type
        and distinct leaves are required, which counts as a failed try; True otherwise."""
        if event_type.parent is not None and event_type.parent.defining_mask().all():
            return None
        values = redraw_event_features(event_type, self.settings, self.base_rates, self.rng)
        key = values.tobytes()
        if self.settings.inheritance.require_distinct_leaves and any(
            other == key for label, other in self.vectors.items() if label != event_type.label
        ):
            return False
        event_type.free_values = values
        event_type.values = values.copy()
        self.vectors[event_type.label] = key
        return True

    def tune(self, event_type: Category) -> _TuneResult:
        label = constraint_label(event_type.label)
        best: tuple[float, np.ndarray, Constraint | None, float] | None = None
        tries = 0
        stuck = False
        while tries < self.range.max_tries and not stuck:
            tries += 1
            base_density = self.density(self.base_constraints(event_type))
            too_sparse = base_density <= max(self.range.min, 0.0)
            too_dense_without_own = not self.settings.own_constraint and (
                base_density >= min(self.range.max, 1.0)
            )
            if too_sparse or too_dense_without_own:
                candidate = (
                    self.distance(base_density),
                    event_type.values.copy(),
                    None,
                    base_density,
                )
                if best is None or candidate[0] < best[0]:
                    best = candidate
                if self.redraw(event_type) is None:
                    stuck = True
                continue
            own = self.sampler.sample(label) if self.settings.own_constraint else None
            value = self.density(self.base_constraints(event_type) + ([own] if own else []))
            candidate = (self.distance(value), event_type.values.copy(), own, value)
            if best is None or candidate[0] < best[0]:
                best = candidate
            if candidate[0] == 0.0:
                break
        assert best is not None
        _, values, own, value = best
        event_type.free_values = values.copy()
        event_type.values = values.copy()
        self.vectors[event_type.label] = values.tobytes()
        if own is None and self.settings.own_constraint:
            # Every candidate was too sparse before its own constraint; it still gets one.
            own = self.sampler.sample(label)
            value = self.density(self.base_constraints(event_type) + [own])
        return _TuneResult(own, value, tries, self.distance(value) == 0.0)


class _ConstraintSampler:
    """Samples constraints over an agent pool and a patient pool. For two-place event types
    both pools are the entity taxonomy's features and scalars; for place event types (stage c1)
    the patient pool is the place taxonomy's (``patient_scalars`` and ``patient_features``
    given), its thresholds carry the place scalar prefix, and a comparison compares an entity
    scalar with a place scalar, as a cross-dimension comparison does. ``binary`` supplies
    ``rules``, ``constraint_families``, ``key_lock_pairs``, and ``comparison``."""

    def __init__(
        self,
        binary: Any,
        scalars: ScalarsConfig,
        features: FeatureSet,
        rng: np.random.Generator,
        patient_scalars: ScalarsConfig | None = None,
        patient_features: FeatureSet | None = None,
    ) -> None:
        self.binary = binary
        self.scalars = scalars
        self.features = features
        self.rng = rng
        self.cross_taxonomy = patient_features is not None
        self.patient_scalars = scalars if patient_scalars is None else patient_scalars
        self.patient_features = features if patient_features is None else patient_features
        self.sampling: RuleSampling = binary.rules
        comparison_possible = scalars.count > 0 and self.patient_scalars.count > 0
        self.families = {
            f: w
            for f, w in binary.constraint_families.items()
            if w > 0 and (f != "comparison" or comparison_possible)
        }
        # the pools: the binary features, then the part properties (stage d5), then the
        # scalars, then the counts of the rich kinds of part; without rich kinds the pools are
        # those before stage d5
        types = self.sampling.input_types
        self.pool: list[PoolEntry] = [f for f in features.features if f.type in types]
        self.pool.extend(part_property_entries(features, self.sampling))
        if scalars.count and self.sampling.scalar_weight > 0:
            self.pool.extend(range(1, scalars.count + 1))
        self.pool.extend(count_entries(features, self.sampling))
        self.patient_pool: list[PoolEntry] = [
            f for f in self.patient_features.features if f.type in types
        ]
        self.patient_pool.extend(part_property_entries(self.patient_features, self.sampling))
        if self.patient_scalars.count and self.sampling.scalar_weight > 0:
            self.patient_pool.extend(range(1, self.patient_scalars.count + 1))
        self.patient_pool.extend(count_entries(self.patient_features, self.sampling))
        self.difference = NormalDist(
            0.0, math.sqrt(scalars.model_std**2 + self.patient_scalars.model_std**2)
        )

    # Entry point -----------------------------------------------------------------------------

    def sample(self, label: str) -> Constraint:
        for _ in range(MAX_TRIES):
            family = _draw(self.rng, self.families)
            builder = {
                "agent": lambda: self._role_rule("agent", "agent"),
                "patient": lambda: self._role_rule("patient", "patient"),
                "cross": self._cross,
                "key_lock": self._key_lock,
                "comparison": self._comparison,
            }[family]
            constraint = builder()
            if family in ("cross", "key_lock") and not constraint.depends_on_both_roles():
                continue
            return Constraint(
                label,
                constraint.family,
                constraint.literals,
                constraint.table,
                constraint.expression,
                constraint.min_dnf_literals,
            )
        raise GenerationError(
            f"could not sample constraint {label} in {MAX_TRIES} tries: every cross-role candidate "
            f"depended on one argument only; raise the arity or change the operator mix"
        )

    # Literal pools -----------------------------------------------------------------------------

    def _weights(self, entries: Sequence[PoolEntry]) -> np.ndarray:
        return np.array([entry_weight(e, self.sampling) for e in entries], dtype=float)

    def _pick(self, entries: Sequence[Any], count: int) -> list[Any]:
        if count == 0:
            return []
        if len(entries) < count:
            raise GenerationError(
                f"a constraint needs {count} literals but only {len(entries)} inputs are eligible; "
                f"lower the arity in event_types.binary.rules or loosen its input_type_weights"
            )
        p = self._weights([e[1] if isinstance(e, tuple) else e for e in entries])
        picks = self.rng.choice(len(entries), size=count, replace=False, p=p / p.sum())
        return [entries[int(i)] for i in picks]

    def _literals(self, role: str, entries: Sequence[PoolEntry]) -> list[ConstraintLiteral]:
        """Literals of one role from pool entries: features by position, then thresholds by
        scalar, then count thresholds by rich kind (stage d5), with the thresholds drawn in that
        order."""
        binary = sorted((e for e in entries if isinstance(e, Feature)), key=lambda f: f.position)
        scalars = sorted(e for e in entries if isinstance(e, int))
        counts = sorted((e for e in entries if isinstance(e, CountEntry)), key=lambda e: e.column)
        result: list[ConstraintLiteral] = [RoleFeature(role, f) for f in binary]
        for scalar in scalars:
            result.append(RoleThreshold(role, self._draw_threshold(scalar, role)))
        for entry in counts:
            result.append(RoleCount(role, self._draw_count(entry, role)))
        return result

    def _draw_count(self, entry: CountEntry, role: str = "agent") -> CountThreshold:
        """A count threshold on a rich kind of part: ``k`` uniformly among the thresholds of the
        side's taxonomy (stage d5)."""
        features = self.patient_features if role == "patient" else self.features
        thresholds = features.count_thresholds
        k = thresholds[int(self.rng.integers(len(thresholds)))]
        return CountThreshold(entry.part, entry.column, k)

    def sample_reading_part(self, label: str) -> Constraint:
        """A constraint that reads a part property or a count threshold (stage d5, the quota
        ``parts.requirement_rules``): sampled as any constraint is, from this sampler's stream,
        until one reads a part."""
        if not any(
            isinstance(e, CountEntry) or (isinstance(e, Feature) and e.gate is not None)
            for e in self.pool + self.patient_pool
        ):
            raise GenerationError(
                f"no constraint can read a part for {label}: the pools hold no part property "
                f"and no count"
            )
        for _ in range(MAX_TRIES):
            constraint = self.sample(label)
            if constraint.reads_part:
                return constraint
        raise GenerationError(
            f"could not sample a constraint that reads a part for {label} in {MAX_TRIES} tries"
        )

    def _draw_threshold(self, scalar: int, role: str = "agent") -> Threshold:
        settings = self.patient_scalars if role == "patient" else self.scalars
        features = self.patient_features if role == "patient" else self.features
        low, high = settings.threshold_quantiles
        quantile = float(self.rng.uniform(low, high))
        return Threshold(
            scalar, model_quantile_threshold(settings, quantile), quantile, features.scalar_prefix
        )

    def _pool_of(self, role: str) -> list[PoolEntry]:
        return self.patient_pool if role == "patient" else self.pool

    def _function(self, family: str, literals: Sequence[ConstraintLiteral]) -> Constraint:
        atoms = [item.atom() for item in literals]
        keys = [item.key for item in literals]
        draw = build_function(self.rng, self.sampling, atoms, keys)
        return Constraint(
            "", family, tuple(literals), draw.table, draw.expression, dnf_literal_count(draw.table)
        )

    # Families ------------------------------------------------------------------------------------

    def _role_rule(self, role: str, family: str) -> Constraint:
        arity = _draw(self.rng, self.sampling.arity)
        literals = self._literals(role, self._pick(self._pool_of(role), arity))
        return self._function(family, literals)

    def _cross(self) -> Constraint:
        weights = {a: w for a, w in self.sampling.arity.items() if a >= 2 and w > 0}
        if not weights:
            raise GenerationError(
                "cross-role constraints need an arity of at least 2 with positive weight in "
                "event_types.binary.rules.arity"
            )
        arity = _draw(self.rng, weights)
        agent_entry = self._pick(self.pool, 1)[0]
        patient_entry = self._pick(self.patient_pool, 1)[0]
        rest = [("agent", e) for e in self.pool if e != agent_entry] + [
            ("patient", e) for e in self.patient_pool if e != patient_entry
        ]
        more = self._pick(rest, arity - 2)
        agent_entries = [agent_entry] + [e for role, e in more if role == "agent"]
        patient_entries = [patient_entry] + [e for role, e in more if role == "patient"]
        literals = self._literals("agent", agent_entries) + self._literals(
            "patient", patient_entries
        )
        return self._function("cross", literals)

    def _key_lock(self) -> Constraint:
        pairs = _draw(self.rng, self.binary.key_lock_pairs)
        agent_entries = self._pick(self.pool, pairs)
        patient_entries = self._pick(self.patient_pool, pairs)
        agent_literals = self._literals("agent", agent_entries)
        patient_literals = self._literals("patient", patient_entries)
        negated = [bool(v) for v in self.rng.random(2 * pairs) < self.sampling.negation_probability]
        literals: list[ConstraintLiteral] = []
        terms: list[Expr] = []
        for k in range(pairs):
            a, p = agent_literals[k], patient_literals[k]
            literals.extend([a, p])
            terms.append(
                Op(
                    "AND",
                    (literal(a.atom(), negated[2 * k]), literal(p.atom(), negated[2 * k + 1])),
                )
            )
        expression = terms[0] if pairs == 1 else Op("OR", tuple(terms))
        table = expression.truth_table([item.key for item in literals])
        return Constraint(
            "", "key_lock", tuple(literals), table, expression, dnf_literal_count(table)
        )

    def _comparison(self) -> Constraint:
        count = self.scalars.count
        i = int(self.rng.integers(1, count + 1))
        if self.cross_taxonomy:
            # an entity scalar against a place scalar: always across dimensions
            j = int(self.rng.integers(1, self.patient_scalars.count + 1))
        else:
            j = i
            if (
                count >= 2
                and self.rng.random() < self.binary.comparison.cross_dimension_probability
            ):
                others = [s for s in range(1, count + 1) if s != i]
                j = others[int(self.rng.integers(len(others)))]
        window = bool(self.rng.random() < self.binary.comparison.window_probability)
        prefix = self.patient_features.scalar_prefix
        low_q, high_q = self.binary.comparison.margin_quantiles
        if window:
            for _ in range(MAX_TRIES):
                q1, q2 = sorted(float(q) for q in self.rng.uniform(low_q, high_q, size=2))
                m1 = round(self.difference.inv_cdf(q1), 4)
                m2 = round(self.difference.inv_cdf(q2), 4)
                if m1 < m2:
                    break
            else:
                raise GenerationError(
                    "could not draw two distinct window margins; widen margin_quantiles"
                )
            comparison = ScalarComparison(i, j, m1, m2, prefix)
        else:
            margin = round(self.difference.inv_cdf(float(self.rng.uniform(low_q, high_q))), 4)
            comparison = ScalarComparison(i, j, margin, None, prefix)
        table = TruthTable(1, (0, 1))
        return Constraint("", "comparison", (comparison,), table, comparison.atom(), 1)
