"""The world definition: ``definition.json`` and ``entities.csv``.

The definition is the language-neutral description of a world (``docs/specs/WORLD_AND_LANGUAGE.md``,
"Files"): every symbol, one literal table, every rule in Boolean form and in matrix form, and
every event type. Rules come in two scopes. Entity rules (derived static features, derived
fluents) read literals of one entity, with ``role: null``. Binding rules (constraints and the
requirement that ANDs an event type's constraints) read literals of a binding: a feature or a
threshold of the agent or the patient, a comparison between the two, or a constraint's output.
Both scopes share the literal table; each has its own layers, written with a ``scope`` tag.
Since stage c1 a world with places has two more scopes: ``place`` rules (the determined place
features) read literals of one place, and ``place_binding`` rules (the constraints and
requirements of the place event types) read literals of a binding of an entity and a place: a
feature or a threshold of the agent (shared with the binding scope), a place feature or a place
threshold of the patient, a comparison of an entity scalar with a place scalar, or a constraint's
output. Place symbols, literals, rules, layers, and event types appear only when the world has
places, so with ``places: null`` the definition and its identity are those of the world before
places. Since stage c2a a world with pair fluents (``docs/specs/WORLD_PHASE_C.md``) has symbols
of kind ``pair_fluent`` with their profiles, entity-scope literals of the kinds ``pair_some`` and
``pair_someof`` where a derived fluent's rule reads ``SOME.PAIRFL.k`` or ``SOMEOF.PAIRFL.k`` of
its own entity (computed before the matrices, from the state's pairs), pair literals in the
preconditions and conditions and pair effects in the event-type records, and, when an event file
gives one, a ``spatial`` block with its own ``spatial_id`` outside the rule-set identity. A world
without pair fluents has none of these keys. Since stage c3a a world with location fluents
(``pair_fluents.locations`` above 0, with places) has ``pair_fluent`` symbols that are ``total``
(general, functional, and total, from entities to places, with ``initial_rate`` null), labeled
after the pair fluents between entities; ``entities.csv`` holds one column per location fluent,
named by its label, with each entity's initial place; a place event type an event file makes a
move or an act has a precondition and effects in its record, with ``explicit`` true; and a
precondition or a condition may read ``PAIRFL.k(agent, patient)`` and ``SOMEOF.PAIRFL.k(patient)``
of a location fluent in a place event type (whose patient is a place) and ``SAME.PAIRFL.k(agent,
patient)`` in an entity event type, never ``SOME`` of an entity on a location fluent. A world
without location fluents has none of these keys either.

The rule-set identity is the SHA-256 of the canonical JSON of ``symbols``, ``literals``,
``rules``, and ``event_types``. The agreement test checks every entity rule on every entity and
every binding rule on every ordered pair of entities, and every rule with at most 12 inputs on
every input setting.
"""

from __future__ import annotations

import json
from collections.abc import Container, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from semantic_world.common.boolean import TruthTable
from semantic_world.taxonomy.config import PART_PROPERTY_TYPE
from semantic_world.taxonomy.rules import CountThreshold, Rule, Threshold, input_key
from semantic_world.world.carry import check_carry, never_conditional_without_condition
from semantic_world.world.computed import (
    ADJACENT,
    COMPUTED_KIND,
    PARTNER_WITH,
    ComputedFact,
    chain_label,
    declared_facts,
    fact_from_label,
    parse_label,
    same_label,
)
from semantic_world.world.constraints import (
    Constraint,
    RoleCount,
    RoleFeature,
    RoleThreshold,
    ScalarComparison,
)
from semantic_world.world.dynamics import (
    CARRY_KIND,
    CARRY_ORIGIN,
    CARRY_ROLES,
    COMPUTED_KINDS,
    COMPUTED_PARTNERS,
    COMPUTED_VIA,
    COMPUTED_WITH,
    ENDING_KIND,
    LINK_ORIGIN,
    PAIR_KIND,
    PAIR_KINDS,
    PAIR_SAME,
    PAIR_SOME,
    PAIR_SOMEOF,
    ROLES,
    TARGET_ROLE,
    TWO_ARGUMENT_KINDS,
    ConditionLiteral,
    Effect,
    Literal,
    PairLiteral,
)
from semantic_world.world.errors import DefinitionError, WorldError
from semantic_world.world.event_types import ConstraintSpec, EventTypes
from semantic_world.world.fluents import Fluents, ThresholdLiteral
from semantic_world.world.identity import (
    DEFINITION_VERSION,
    canonical_json,
    read_json,
    rule_set_id,
    to_json,
    write_json,
)
from semantic_world.world.links import EMPTY as NO_LINKS
from semantic_world.world.links import LINK_KIND, Link, Links, check_links
from semantic_world.world.locations import location_columns, location_matrices_from_columns
from semantic_world.world.matrices import (
    AgreementReport,
    LiteralSpec,
    RuleMatrices,
    RuleSpec,
    build_matrices,
    check_agreement,
    evaluate_by_tables,
)
from semantic_world.world.numeric import (
    NUMERIC_KIND,
    InitialDistribution,
    NumericFluents,
    NumericThreshold,
    empty_numeric,
)
from semantic_world.world.pair_fluents import (
    INITIAL_PAIRS_FILE,
    PAIR_FLUENT_KIND,
    PairFluent,
    PairFluents,
    empty_pair_fluents,
    initial_pairs_frame,
    matrices_from_rows,
)
from semantic_world.world.places import (
    PLACE_EVENT_TYPE_KIND,
    PLACE_KIND_OF_TYPE,
    PLACE_KINDS,
    PLACE_SCALAR_KIND,
    PLACES_FILE,
    Places,
    places_frame,
)
from semantic_world.world.sorts import (
    ENTITY_SORT,
    PLACE_SORT,
    SIGNATURE_KEY,
    SORTS_KEY,
    Sorts,
    world_sorts,
)
from semantic_world.world.space import COORDINATE_KIND
from semantic_world.world.statics import StaticWorld

DEFINITION_FILE = "definition.json"
ENTITIES_FILE = "entities.csv"
BINDING_CHUNK_ROWS = 32768
KIND_OF_TYPE = {"property": "property", "part": "part", PART_PROPERTY_TYPE: PART_PROPERTY_TYPE}
"""The symbol kind of each taxonomy feature type; the part properties of stage d5 have the
kind ``part_property``, after the PROPERTY and PART features in the symbol table."""
COUNT_KIND = "count"
"""The symbol kind of a count of parts, ``COUNT.PART.<n>`` (stage d5): an integer static
feature of the entity, listed after the scalars."""
COUNT_THRESHOLD_KIND = "count_threshold"
"""The literal kind of ``COUNT.PART.<n> >= k`` (stage d5): ``{"kind": "count_threshold",
"role": ..., "count": "COUNT.PART.<n>", "operator": ">=", "threshold": k}``."""


def _natural(label: str) -> tuple:
    return tuple(
        int(part) if part.isdigit() else part for part in label.replace(">", ".").split(".")
    )


# ---------------------------------------------------------------------------------------------
# Literal specifications
# ---------------------------------------------------------------------------------------------


def feature_literal(label: str, role: str | None) -> LiteralSpec:
    key = label if role is None else f"{role}.{label}"
    return LiteralSpec(key, {"kind": "feature", "role": role, "feature": label})


def threshold_literal(scalar_label: str, threshold: float, role: str | None) -> LiteralSpec:
    key = f"{scalar_label}>{threshold:.4f}"
    if role is not None:
        key = f"{role}.{key}"
    return LiteralSpec(
        key,
        {
            "kind": "threshold",
            "role": role,
            "scalar": scalar_label,
            "operator": ">",
            "threshold": float(threshold),
        },
    )


def fluent_literal(label: str) -> LiteralSpec:
    return LiteralSpec(label, {"kind": "fluent", "role": None, "fluent": label})


def numeric_threshold_literal(label: str, threshold: float) -> LiteralSpec:
    """A numeric threshold literal of the entity scope (stage b2): ``NUMFL.1 > 0.75``."""
    return LiteralSpec(
        f"{label}>{threshold:.4f}",
        {
            "kind": "numeric_threshold",
            "role": None,
            "fluent": label,
            "operator": ">",
            "threshold": float(threshold),
        },
    )


PAIR_LITERAL_PREFIX = {PAIR_SOME: "SOME.", PAIR_SOMEOF: "SOMEOF."}


def pair_literal_spec(kind: str, pair_fluent: str) -> LiteralSpec:
    """An entity-scope pair literal (stage c2a), read by a derived fluent's rule of its own
    entity: ``SOME.PAIRFL.1`` (the entity's row holds a pair) or ``SOMEOF.PAIRFL.1`` (its
    column does)."""
    if kind not in PAIR_LITERAL_PREFIX:
        raise WorldError(f"a rule reads {kind} literals; a rule reads SOME and SOMEOF only")
    key = f"{PAIR_LITERAL_PREFIX[kind]}{pair_fluent}"
    return LiteralSpec(key, {"kind": kind, "role": None, "pair_fluent": pair_fluent})


def pair_literal_key_of_rule_input(key: str) -> tuple[str, str] | None:
    """``(kind, pair fluent)`` when a rule's input key is a pair literal, ``SOME.PAIRFL.1`` or
    ``SOMEOF.PAIRFL.1``; None otherwise (a form-2 computed literal, ``SOME.PAIRFL.1.WITH.F``, is
    not one: see ``computed_key_of_rule_input``)."""
    if computed_key_of_rule_input(key) is not None:
        return None
    for kind, prefix in PAIR_LITERAL_PREFIX.items():
        if key.startswith(prefix) and key[len(prefix) :].startswith("PAIRFL."):
            return kind, key[len(prefix) :]
    return None


def computed_key_of_rule_input(key: str) -> str | None:
    """The key when a rule's input is a form-2 computed literal of its own entity (stage d2),
    ``SOME.PAIRFL.1.WITH.PROPERTY.2`` or ``SOMEOF.PAIRFL.1.WITH.PROPERTY.2``; None otherwise."""
    parsed = parse_label(key)
    return key if parsed is not None and parsed.form == PARTNER_WITH else None


def computed_literal_spec(fact: ComputedFact) -> LiteralSpec:
    """An entity-scope computed literal of form 2 (stage d2), read by a derived fluent's rule
    of its own entity: the fact's label is the key, and the literal reads the fact and the
    pair fluent the fact reads."""
    if fact.form != PARTNER_WITH:
        raise WorldError(
            f"a rule reads {fact.label}; a rule reads form-2 computed literals (WITH) alone"
        )
    return LiteralSpec(
        fact.label,
        {"kind": COMPUTED_WITH, "role": None, "fact": fact.label, "pair_fluent": fact.pair_fluent},
    )


def world_sort_tables(
    statics: StaticWorld, places: Places | None
) -> tuple[dict[str, str], dict[str, str]]:
    """The sorts of the world's scalars and of its static Boolean features, by label (stage
    d2): what ``fact_from_label`` checks a computed fact's relation and feature against. The
    scalar table holds the coordinates (stage d4) after the place scalars, and
    ``PLACERELATION.ADJACENT`` when the world has coordinates."""
    scalar_sorts = {label: ENTITY_SORT for label in statics.taxonomy.features.scalar_labels}
    feature_sorts = {f.label: ENTITY_SORT for f in statics.taxonomy.features.features}
    if places is not None:
        scalar_sorts.update({label: PLACE_SORT for label in places.scalar_labels})
        feature_sorts.update({f.label: PLACE_SORT for f in places.taxonomy.features.features})
        if places.space is not None:
            # the adjacency relation (stage d4), listed under its own label with the sort of
            # its arguments, which is how parse_relation learns that the world has it
            scalar_sorts[ADJACENT] = PLACE_SORT
    return scalar_sorts, feature_sorts


def spatial_identity(block: Mapping[str, Any]) -> str:
    """``spatial_id`` (F6): the SHA-256 hash of the canonical JSON of the ``spatial`` block."""
    import hashlib

    return hashlib.sha256(canonical_json(dict(block)).encode("utf-8")).hexdigest()


def check_space_block(block: Any, coordinates: Sequence[str], has_places: bool) -> dict[str, Any]:
    """The form of a ``space`` block (stage d4): ``dimensions`` (2 or 3), ``coordinates`` (the
    labels of the coordinate symbols, in order), ``distance`` (the positive distance in
    effect), ``distance_setting`` (``connect`` or the fixed number), and ``relation``
    (``PLACERELATION.ADJACENT``)."""
    if not isinstance(block, Mapping):
        raise DefinitionError("the space block is not a mapping")
    if not has_places:
        raise DefinitionError("the definition has a space block but no places")
    expected = {"dimensions", "coordinates", "distance", "distance_setting", "relation"}
    if set(block) != expected:
        raise DefinitionError(
            f"the space block has the keys {sorted(block)}; it has exactly {sorted(expected)}"
        )
    dimensions = block["dimensions"]
    if dimensions not in (2, 3) or isinstance(dimensions, bool):
        raise DefinitionError(f"the space block has {dimensions!r} dimensions; 2 or 3 are defined")
    if list(block["coordinates"]) != list(coordinates) or len(coordinates) != dimensions:
        raise DefinitionError(
            f"the space block lists the coordinates {list(block['coordinates'])}, and the "
            f"symbols declare {list(coordinates)} for {dimensions} dimensions"
        )
    distance = block["distance"]
    if isinstance(distance, bool) or not isinstance(distance, (int, float)) or distance <= 0:
        raise DefinitionError(
            f"the space block's distance is {distance!r}; it is a positive number"
        )
    setting = block["distance_setting"]
    if setting != "connect" and (
        isinstance(setting, bool) or not isinstance(setting, (int, float)) or setting <= 0
    ):
        raise DefinitionError(
            f"the space block's distance_setting is {setting!r}; it is connect or a positive number"
        )
    if setting != "connect" and float(setting) != float(distance):
        raise DefinitionError(
            f"the space block fixes the distance {setting!r} but reports {distance!r} in effect"
        )
    if block["relation"] != ADJACENT:
        raise DefinitionError(
            f"the space block's relation is {block['relation']!r}; it is {ADJACENT}"
        )
    return {
        "dimensions": int(dimensions),
        "coordinates": [str(c) for c in block["coordinates"]],
        "distance": float(distance),
        "distance_setting": setting if setting == "connect" else float(setting),
        "relation": ADJACENT,
    }


def check_spatial_block(block: Any, pair_fluents: Sequence[str]) -> dict[str, dict[str, Any]]:
    """The form of a ``spatial`` block: a mapping from a pair fluent of the definition to a
    mapping with a ``detector`` name and a ``parameters`` mapping. The runtime checks nothing
    else."""
    if not isinstance(block, Mapping):
        raise DefinitionError("the spatial block is not a mapping")
    found: dict[str, dict[str, Any]] = {}
    for label, entry in block.items():
        if label not in pair_fluents:
            raise DefinitionError(f"the spatial block names {label}, which is not a pair fluent")
        if (
            not isinstance(entry, Mapping)
            or not isinstance(entry.get("detector"), str)
            or not isinstance(entry.get("parameters", {}), Mapping)
            or set(entry) - {"detector", "parameters"}
        ):
            raise DefinitionError(
                f"the spatial entry of {label} is not {{detector: name, parameters: mapping}}"
            )
        found[str(label)] = {
            "detector": str(entry["detector"]),
            "parameters": dict(entry.get("parameters", {})),
        }
    return found


def comparison_literal(item: ScalarComparison) -> LiteralSpec:
    key = item.key
    return LiteralSpec(
        key,
        {
            "kind": "comparison",
            "role": "binding",
            "agent_scalar": item.agent_label,
            "patient_scalar": item.patient_label,
            "operator": ">",
            "low": float(item.low),
            "high": None if item.high is None else float(item.high),
        },
    )


def constraint_literal(label: str) -> LiteralSpec:
    return LiteralSpec(label, {"kind": "constraint", "role": "binding", "constraint": label})


def count_literal(count_label: str, threshold: int, role: str | None) -> LiteralSpec:
    """A count threshold literal (stage d5): ``COUNT.PART.3>=2``, or ``agent.COUNT.PART.3>=2``
    with a role."""
    key = f"{count_label}>={threshold}"
    if role is not None:
        key = f"{role}.{key}"
    return LiteralSpec(
        key,
        {
            "kind": COUNT_THRESHOLD_KIND,
            "role": role,
            "count": count_label,
            "operator": ">=",
            "threshold": int(threshold),
        },
    )


def _rule_input_literals(rule: Rule, role: str | None) -> list[LiteralSpec]:
    specs = []
    for item in rule.inputs:
        if isinstance(item, Threshold):
            specs.append(threshold_literal(item.label, item.threshold, role))
        elif isinstance(item, CountThreshold):
            specs.append(count_literal(item.label, item.threshold, role))
        else:
            specs.append(feature_literal(item.label, role))
    return specs


def _constraint_input_literals(constraint: Constraint) -> list[LiteralSpec]:
    specs = []
    for item in constraint.literals:
        if isinstance(item, RoleFeature):
            specs.append(feature_literal(item.feature.label, item.role))
        elif isinstance(item, RoleThreshold):
            specs.append(
                threshold_literal(item.threshold.label, item.threshold.threshold, item.role)
            )
        elif isinstance(item, RoleCount):
            specs.append(count_literal(item.count.label, item.count.threshold, item.role))
        else:
            specs.append(comparison_literal(item))
    return specs


def constraint_literals(spec: ConstraintSpec) -> list[LiteralSpec]:
    """The literal specifications of a constraint's inputs, in input order."""
    if isinstance(spec.source, Rule):
        return _rule_input_literals(spec.source, "agent")
    return _constraint_input_literals(spec.source)


def _is_place_literal(
    reads: Mapping[str, Any],
    signature_of: Mapping[str, Sequence[str]],
    place_constraints: Container[str],
) -> bool:
    """Whether a literal belongs to the place or the place-binding scope alone: it reads a
    symbol whose argument is a place, by the symbol's signature (stage d1), or a constraint
    that a place-binding rule computes. A literal of the agent (``agent.PROPERTY.3``) is shared
    with the binding scope and is not a place literal."""
    kind = reads["kind"]
    if kind == "feature":
        symbol = reads["feature"]
    elif kind == "threshold":
        symbol = reads["scalar"]
    elif kind == COUNT_THRESHOLD_KIND:
        symbol = reads["count"]
    elif kind == "comparison":
        symbol = reads["patient_scalar"]
    elif kind == "constraint":
        return reads["constraint"] in place_constraints
    else:
        return False
    return signature_of[symbol][0] == PLACE_SORT


_GROUP_ORDER = {
    key: position
    for position, key in enumerate(
        (
            (None, "feature"),
            (None, "threshold"),
            (None, COUNT_THRESHOLD_KIND),
            (None, "fluent"),
            (None, "numeric_threshold"),
            (None, PAIR_SOME),
            (None, PAIR_SOMEOF),
            (None, COMPUTED_WITH),
            ("agent", "feature"),
            ("agent", "threshold"),
            ("agent", COUNT_THRESHOLD_KIND),
            ("patient", "feature"),
            ("patient", "threshold"),
            ("patient", COUNT_THRESHOLD_KIND),
            ("binding", "comparison"),
            ("binding", "constraint"),
        )
    )
}
"""The order of the literal groups in the literal table. The entity-scope pair literals of
stage c2a (``SOME`` and ``SOMEOF`` of the entity) follow the numeric thresholds, and the
form-2 computed literals of stage d2 (``SOME.PAIRFL.k.WITH.F`` of the entity) follow them; the
count thresholds of stage d5 follow the scalar thresholds of their scope; a world without them
orders its literals as before."""


def _literal_sort_key(
    spec: LiteralSpec,
    position_of: dict[str, int],
    place_position_of: dict[str, int],
    signature_of: Mapping[str, Sequence[str]],
    place_constraints: Container[str],
) -> tuple:
    """The order of the literal table: the entity groups of ``_GROUP_ORDER``, then the same
    groups for the place literals (stage c1), so that a world without places orders its
    literals as before. A literal is a place literal by the signatures (stage d1)."""
    reads = spec.reads
    group = _GROUP_ORDER[(reads["role"], reads["kind"])]
    if _is_place_literal(reads, signature_of, place_constraints):
        group += len(_GROUP_ORDER)
        if reads["kind"] == "feature":
            return (group, place_position_of[reads["feature"]], 0.0)
    if reads["kind"] == "feature":
        return (group, position_of[reads["feature"]], 0.0)
    if reads["kind"] == "threshold":
        return (group, _natural(reads["scalar"]), reads["threshold"])
    if reads["kind"] == COUNT_THRESHOLD_KIND:
        return (group, _natural(reads["count"]), float(reads["threshold"]))
    if reads["kind"] == "fluent":
        return (group, _natural(reads["fluent"]), 0.0)
    if reads["kind"] == "numeric_threshold":
        return (group, _natural(reads["fluent"]), reads["threshold"])
    if reads["kind"] == COMPUTED_WITH:
        return (group, _natural(reads["fact"]), 0.0)
    if reads["kind"] in PAIR_KINDS:
        return (group, _natural(reads["pair_fluent"]), 0.0)
    if reads["kind"] == "comparison":
        return (
            group,
            _natural(reads["agent_scalar"]) + _natural(reads["patient_scalar"]),
            reads["low"],
            reads["high"] or 0.0,
        )
    return (group, _natural(reads["constraint"]), 0.0)


# ---------------------------------------------------------------------------------------------
# The definition
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Definition:
    statics: StaticWorld
    fluents: Fluents
    event_types: EventTypes
    symbols: tuple[dict[str, Any], ...]
    literals: tuple[LiteralSpec, ...]
    entity_rules: tuple[RuleSpec, ...]
    binding_rules: tuple[RuleSpec, ...]
    families: dict[str, str]
    """Each rule output's family (``shj``, ``cross``, ``requirement``, and so on)."""
    entity_matrices: RuleMatrices
    binding_matrices: RuleMatrices
    rule_set_id: str
    numeric: NumericFluents = None  # type: ignore[assignment]
    """The numeric fluents (stage b2); none when the world has none."""
    places: Places | None = None
    """The places (stage c1); None without them."""
    place_rules: tuple[RuleSpec, ...] = ()
    """The rules of the determined place features (scope ``place``)."""
    place_binding_rules: tuple[RuleSpec, ...] = ()
    """The constraints and requirements of the place event types (scope ``place_binding``)."""
    place_matrices: RuleMatrices | None = None
    place_binding_matrices: RuleMatrices | None = None
    pair_fluents: PairFluents = None  # type: ignore[assignment]
    """The pair fluents between entities and their initial pairs (stage c2a); none when the
    world has none."""
    spatial: dict[str, dict[str, Any]] | None = None
    """The ``spatial`` block (F6), from an event file; None when there is none."""
    sorts: Sorts = None  # type: ignore[assignment]
    """The sorts of the world (stage d1): the entity sort, and the place sort with places."""
    computed: tuple[ComputedFact, ...] = ()
    """The computed facts the definition declares (stage d1: ``SAME`` on every functional pair
    fluent; stage d2: and every fact of forms 1 to 3 that a rule, a precondition, a condition,
    or an event file declares), in symbol order."""
    links: Links = None  # type: ignore[assignment]
    """The links between pair fluents (stage d3a, WM.82), in label order; none when the world
    has none."""

    def __post_init__(self) -> None:
        object.__setattr__(self, "_index", {lit.key: i for i, lit in enumerate(self.literals)})
        if self.links is None:
            object.__setattr__(self, "links", NO_LINKS)
        if self.numeric is None:
            object.__setattr__(self, "numeric", empty_numeric(len(self.statics.instances)))
        if self.pair_fluents is None:
            object.__setattr__(self, "pair_fluents", empty_pair_fluents())
        if self.sorts is None:
            object.__setattr__(
                self,
                "sorts",
                world_sorts(self.places is not None, self.statics.taxonomy.features.has_parts),
            )
        if self.places is not None and (
            self.place_matrices is None or self.place_binding_matrices is None
        ):
            raise WorldError("a definition with places needs the place matrices")
        object.__setattr__(
            self,
            "_signature_of",
            {str(sym["label"]): tuple(sym[SIGNATURE_KEY]) for sym in self.symbols},
        )
        object.__setattr__(
            self, "_place_constraints", frozenset(r.output for r in self.place_binding_rules)
        )

    def signature(self, label: str) -> tuple[str, ...]:
        """The sorts of a symbol's arguments (stage d1)."""
        return self._signature_of[label]  # type: ignore[attr-defined]

    def _is_place_literal(self, reads: Mapping[str, Any]) -> bool:
        return _is_place_literal(
            reads,
            self._signature_of,  # type: ignore[attr-defined]
            self._place_constraints,  # type: ignore[attr-defined]
        )

    @property
    def literal_count(self) -> int:
        return len(self.literals)

    def literal_index(self, key: str) -> int:
        return self._index[key]  # type: ignore[attr-defined]

    def literals_record(self) -> list[dict[str, Any]]:
        return [lit.record(i) for i, lit in enumerate(self.literals)]

    def rules_record(self) -> list[dict[str, Any]]:
        index = self._index  # type: ignore[attr-defined]
        records = []
        for scope, rules in (
            ("entity", self.entity_rules),
            ("binding", self.binding_rules),
            ("place", self.place_rules),
            ("place_binding", self.place_binding_rules),
        ):
            for rule in rules:
                entry = rule.record(index)
                records.append(
                    {
                        "output": entry["output"],
                        "scope": scope,
                        "family": self.families[rule.output],
                        "inputs": entry["inputs"],
                        "truth_table": entry["truth_table"],
                        "expression": entry["expression"],
                    }
                )
        return records

    def layers_record(self) -> list[dict[str, Any]]:
        records = []
        scopes: list[tuple[str, RuleMatrices | None]] = [
            ("entity", self.entity_matrices),
            ("binding", self.binding_matrices),
            ("place", self.place_matrices),
            ("place_binding", self.place_binding_matrices),
        ]
        for scope, matrices in scopes:
            if matrices is None:
                continue
            for layer in matrices.layers_record():
                records.append({"scope": scope, **layer})
        return records

    def event_types_record(self) -> list[dict[str, Any]]:
        records = [et.record() for et in self.event_types.event_types]
        if self.places is not None:
            records += [et.record() for et in self.places.event_types]
        return records

    @property
    def spatial_id(self) -> str | None:
        return None if self.spatial is None else spatial_identity(self.spatial)

    def record(self) -> dict[str, Any]:
        """The contents of ``definition.json``. The ``sorts`` block (stage d1) follows the
        identity and is not hashed: the signatures on the symbols are. The ``space`` block
        (stage d4) follows it in a world with coordinates, and is not hashed either. The
        ``spatial`` block and its ``spatial_id`` (F6) are written only when the definition has
        the block; neither is hashed."""
        record = {
            "version": DEFINITION_VERSION,
            "rule_set_id": self.rule_set_id,
            SORTS_KEY: self.sorts.record(),
        }
        if self.places is not None and self.places.space is not None:
            # the places in space (stage d4): the coordinates' labels and the distance, not
            # hashed, as the sorts block is not: the symbols and the places table carry what
            # the identity covers, and the block says how to recompute the adjacency
            record[SPACE_KEY] = self.places.space.record()
        record |= {
            "symbols": list(self.symbols),
            "literals": self.literals_record(),
            "rules": self.rules_record(),
            "layers": self.layers_record(),
            "event_types": self.event_types_record(),
        }
        if self.spatial is not None:
            record["spatial"] = {k: dict(v) for k, v in self.spatial.items()}
            record["spatial_id"] = self.spatial_id
        return record

    def runtime(self) -> RuntimeDefinition:
        """The definition as the runtime reads it, built from this definition's own record and
        entities table through their JSON form, exactly as a reader of the files sees them."""
        record = json.loads(to_json(self.record(), indent=1, sort_keys=False))
        entities = json.loads(to_json(entities_frame(self).to_dicts(), indent=1, sort_keys=False))
        places = None
        if self.places is not None:
            places = json.loads(
                to_json(places_frame(self.places).to_dicts(), indent=1, sort_keys=False)
            )
        initial_pairs = None
        if len(self.pair_fluents):
            initial_pairs = json.loads(
                to_json(
                    initial_pairs_frame(
                        self.pair_fluents, self.taxonomy.instances.labels
                    ).to_dicts(),
                    indent=1,
                    sort_keys=False,
                )
            )
        return runtime_definition(record, entities, places, initial_pairs)

    # Literal values ---------------------------------------------------------------------------

    @property
    def taxonomy(self):
        return self.statics.taxonomy

    def _position(self, label: str) -> int:
        return self.statics.features[label].position

    def entity_literal_values(
        self,
        values: np.ndarray,
        scalars: np.ndarray,
        base_fluents: np.ndarray,
        numeric: np.ndarray | None = None,
        pairs: Sequence[np.ndarray] | None = None,
        counts: np.ndarray | None = None,
    ) -> np.ndarray:
        """The base literal matrix of entities: free features from ``values`` (the static
        feature matrix, by position), thresholds from ``scalars``, base fluents from
        ``base_fluents`` (``(n, base fluents)``), numeric thresholds from ``numeric`` (``(n,
        numeric fluents)``, the initial values when None), the pair literals ``SOME`` and
        ``SOMEOF`` from ``pairs`` (one matrix per pair fluent; the initial pairs when None),
        count thresholds (stage d5) from ``counts`` (the taxonomy's instances' when None), and
        0 for every literal that a rule computes or that a binding reads."""
        n = values.shape[0]
        matrix = self.entity_matrices.literal_matrix(n)
        base_index = {label: i for i, label in enumerate(self.fluents.base_labels)}
        if numeric is None:
            numeric = self.numeric.initial_values
        if pairs is None:
            pairs = self.pair_fluents.initial_pairs
        if counts is None:
            counts = self.statics.instances.counts
        count_labels = self.statics.taxonomy.features.count_labels
        for i, spec in enumerate(self.literals):
            reads = spec.reads
            if reads["role"] is not None or self._is_place_literal(reads):
                continue
            if reads["kind"] == "feature":
                feature = self.statics.features[reads["feature"]]
                if feature.free:
                    matrix[:, i] = values[:, feature.position]
            elif reads["kind"] == "threshold":
                scalar = int(reads["scalar"].split(".")[1])
                matrix[:, i] = (scalars[:, scalar - 1] > reads["threshold"]).astype(np.uint8)
            elif reads["kind"] == COUNT_THRESHOLD_KIND:
                column = count_labels.index(reads["count"])
                matrix[:, i] = (counts[:, column] >= reads["threshold"]).astype(np.uint8)
            elif reads["kind"] == "fluent" and reads["fluent"] in base_index:
                matrix[:, i] = base_fluents[:, base_index[reads["fluent"]]]
            elif reads["kind"] == "numeric_threshold":
                column = numeric[:, self.numeric.index(reads["fluent"])]
                matrix[:, i] = (column > reads["threshold"]).astype(np.uint8)
            elif reads["kind"] == PAIR_SOME:
                pair_matrix = pairs[self.pair_fluents.index(reads["pair_fluent"])]
                matrix[:, i] = np.asarray(pair_matrix, dtype=bool).any(axis=1).astype(np.uint8)
            elif reads["kind"] == PAIR_SOMEOF:
                pair_matrix = pairs[self.pair_fluents.index(reads["pair_fluent"])]
                matrix[:, i] = np.asarray(pair_matrix, dtype=bool).any(axis=0).astype(np.uint8)
            elif reads["kind"] == COMPUTED_WITH:
                # a form-2 computed literal (stage d2): some partner, in the row (forward) or
                # the column (backward) of the entity, has the static feature
                fact = next(c for c in self.computed if c.label == reads["fact"])
                pair_matrix = np.asarray(pairs[self.pair_fluents.index(fact.pair_fluent)], bool)
                partner_sort = self.pair_fluents[fact.pair_fluent].signature[fact.partner_position]
                if partner_sort == PLACE_SORT:
                    assert self.places is not None
                    place_features = self.places.taxonomy.features
                    column = self.places.taxonomy.instances.values[
                        :, place_features[fact.feature].position
                    ]
                else:
                    column = values[:, self.statics.features[fact.feature].position]
                has = np.asarray(column, dtype=bool)
                read = pair_matrix if fact.forward else pair_matrix.T
                matrix[:, i] = (read & has[None, :]).any(axis=1).astype(np.uint8)
        return matrix

    def binding_literal_values(
        self,
        values: np.ndarray,
        scalars: np.ndarray,
        agents: np.ndarray,
        patients: np.ndarray,
        counts: np.ndarray | None = None,
    ) -> np.ndarray:
        """The base literal matrix of aligned bindings ``(agents[k], patients[k])``, from the
        entities' full static values (free and derived), scalars, and counts (stage d5; the
        taxonomy's instances' when None). Constraint outputs are 0."""
        agents = np.asarray(agents, dtype=np.intp)
        patients = np.asarray(patients, dtype=np.intp)
        matrix = self.binding_matrices.literal_matrix(agents.shape[0])
        rows = {"agent": agents, "patient": patients}
        if counts is None:
            counts = self.statics.instances.counts
        count_labels = self.statics.taxonomy.features.count_labels
        for i, spec in enumerate(self.literals):
            reads = spec.reads
            role = reads["role"]
            if role is None or reads["kind"] == "constraint":
                continue
            if self._is_place_literal(reads):
                continue
            if reads["kind"] == "feature":
                matrix[:, i] = values[rows[role], self._position(reads["feature"])]
            elif reads["kind"] == "threshold":
                scalar = int(reads["scalar"].split(".")[1])
                matrix[:, i] = (scalars[rows[role], scalar - 1] > reads["threshold"]).astype(
                    np.uint8
                )
            elif reads["kind"] == COUNT_THRESHOLD_KIND:
                column = count_labels.index(reads["count"])
                matrix[:, i] = (counts[rows[role], column] >= reads["threshold"]).astype(np.uint8)
            else:
                a = int(reads["agent_scalar"].split(".")[1])
                p = int(reads["patient_scalar"].split(".")[1])
                difference = scalars[agents, a - 1] - scalars[patients, p - 1]
                holds = difference > reads["low"]
                if reads["high"] is not None:
                    holds &= difference < reads["high"]
                matrix[:, i] = holds.astype(np.uint8)
        return matrix

    # Places (stage c1) ----------------------------------------------------------------------

    def _place_positions(self) -> dict[str, int]:
        if self.places is None:
            return {}
        return {f.label: f.position for f in self.places.taxonomy.features.features}

    def place_literal_values(self, values: np.ndarray, scalars: np.ndarray) -> np.ndarray:
        """The base literal matrix of places: free place features from ``values`` (the place
        feature matrix, by position) and place thresholds from ``scalars``; 0 elsewhere."""
        assert self.places is not None and self.place_matrices is not None
        matrix = self.place_matrices.literal_matrix(values.shape[0])
        features = self.places.taxonomy.features
        for i, spec in enumerate(self.literals):
            reads = spec.reads
            if reads["role"] is not None or reads["kind"] not in ("feature", "threshold"):
                continue
            if not self._is_place_literal(reads):
                continue
            if reads["kind"] == "feature":
                feature = features[reads["feature"]]
                if feature.free:
                    matrix[:, i] = values[:, feature.position]
            else:
                scalar = int(reads["scalar"].split(".")[1])
                matrix[:, i] = (scalars[:, scalar - 1] > reads["threshold"]).astype(np.uint8)
        return matrix

    def place_binding_literal_values(
        self,
        values: np.ndarray,
        scalars: np.ndarray,
        place_values: np.ndarray,
        place_scalars: np.ndarray,
        agents: np.ndarray,
        places: np.ndarray,
    ) -> np.ndarray:
        """The base literal matrix of aligned bindings ``(agents[k], places[k])`` of an entity
        and a place, from the entities' full static values and scalars and the places' full
        static values and scalars. Constraint outputs are 0."""
        assert self.places is not None and self.place_binding_matrices is not None
        agents = np.asarray(agents, dtype=np.intp)
        places = np.asarray(places, dtype=np.intp)
        matrix = self.place_binding_matrices.literal_matrix(agents.shape[0])
        place_positions = self._place_positions()
        for i, spec in enumerate(self.literals):
            reads = spec.reads
            role = reads["role"]
            if role is None or reads["kind"] == "constraint":
                continue
            place = self._is_place_literal(reads)
            if reads["kind"] == "feature":
                if role == "agent":
                    matrix[:, i] = values[agents, self._position(reads["feature"])]
                elif place:
                    matrix[:, i] = place_values[places, place_positions[reads["feature"]]]
            elif reads["kind"] == "threshold":
                scalar = int(reads["scalar"].split(".")[1])
                if role == "agent":
                    column = scalars[agents, scalar - 1]
                elif place:
                    column = place_scalars[places, scalar - 1]
                else:
                    continue
                matrix[:, i] = (column > reads["threshold"]).astype(np.uint8)
            elif reads["kind"] == COUNT_THRESHOLD_KIND:
                # a count threshold of the agent (stage d5); places have no counts
                if role == "agent":
                    counts = self.statics.instances.counts
                    column = self.statics.taxonomy.features.count_labels.index(reads["count"])
                    matrix[:, i] = (counts[agents, column] >= reads["threshold"]).astype(np.uint8)
            elif place:
                a = int(reads["agent_scalar"].split(".")[1])
                p = int(reads["patient_scalar"].split(".")[1])
                difference = scalars[agents, a - 1] - place_scalars[places, p - 1]
                holds = difference > reads["low"]
                if reads["high"] is not None:
                    holds &= difference < reads["high"]
                matrix[:, i] = holds.astype(np.uint8)
        return matrix


# ---------------------------------------------------------------------------------------------
# Building
# ---------------------------------------------------------------------------------------------


def _place_symbols(places: Places) -> list[dict[str, Any]]:
    """The place symbols (stage c1): the place features, the place scalars, the coordinates
    (stage d4), and the place event types, after every entity symbol."""
    symbols: list[dict[str, Any]] = []
    for feature in places.taxonomy.features.features:
        symbols.append(
            {
                "label": feature.label,
                "kind": PLACE_KIND_OF_TYPE[feature.type],
                "derived": not feature.free,
                "fluent": False,
                "arity": 1,
                SIGNATURE_KEY: [PLACE_SORT],
            }
        )
    for label in places.taxonomy.features.scalar_labels:
        symbols.append(
            {
                "label": label,
                "kind": PLACE_SCALAR_KIND,
                "derived": False,
                "fluent": False,
                "arity": 1,
                SIGNATURE_KEY: [PLACE_SORT],
            }
        )
    for label in places.coordinate_labels:
        # the coordinates (stage d4): place scalars in every other respect, declared by a
        # kind of their own after the place taxonomy's scalars
        symbols.append(
            {
                "label": label,
                "kind": COORDINATE_KIND,
                "derived": False,
                "fluent": False,
                "arity": 1,
                SIGNATURE_KEY: [PLACE_SORT],
            }
        )
    for et in places.event_types:
        symbols.append(
            {
                "label": et.label,
                "kind": PLACE_EVENT_TYPE_KIND,
                "derived": False,
                "fluent": False,
                "arity": 2,
                SIGNATURE_KEY: list(et.signature),
            }
        )
    return symbols


def _symbols(
    statics: StaticWorld,
    fluents: Fluents,
    event_types: EventTypes,
    numeric: NumericFluents,
    pair_fluents: PairFluents | None = None,
    computed: Sequence[ComputedFact] = (),
    links: Links = NO_LINKS,
) -> list[dict[str, Any]]:
    """The entity symbols, each with its signature (stage d1): the static features, the
    scalars, the Boolean fluents, the numeric fluents, the pair fluents, the computed facts
    (``SAME`` on every functional pair fluent, WM.79, and since stage d2 the declared facts of
    forms 1 to 3), the links (stage d3a, after the computed facts, hashed with the rest), and
    the event types."""
    taxonomy = statics.taxonomy
    symbols: list[dict[str, Any]] = []
    for feature in taxonomy.features.features:
        symbols.append(
            {
                "label": feature.label,
                "kind": KIND_OF_TYPE[feature.type],
                "derived": not feature.free,
                "fluent": False,
                "arity": 1,
                SIGNATURE_KEY: [ENTITY_SORT],
            }
        )
    for label in taxonomy.features.scalar_labels:
        symbols.append(
            {
                "label": label,
                "kind": "scalar",
                "derived": False,
                "fluent": False,
                "arity": 1,
                SIGNATURE_KEY: [ENTITY_SORT],
            }
        )
    # the counts of the rich kinds of part (stage d5), after the scalars: integer static
    # features of the entity, read at thresholds
    for label in taxonomy.features.count_labels:
        symbols.append(
            {
                "label": label,
                "kind": COUNT_KIND,
                "derived": False,
                "fluent": False,
                "arity": 1,
                SIGNATURE_KEY: [ENTITY_SORT],
            }
        )
    for fluent in fluents.fluents:
        symbols.append(
            {
                "label": fluent.label,
                "kind": "fluent",
                "derived": fluent.derived,
                "fluent": True,
                "arity": 1,
                SIGNATURE_KEY: [ENTITY_SORT],
                "initial_rate": None if fluent.derived else float(fluent.initial_rate),
            }
        )
    for numeric_fluent in numeric.fluents:
        symbols.append(numeric_fluent.symbol_record())
    for pair_fluent in pair_fluents or ():
        symbols.append(pair_fluent.symbol_record())
    for fact in computed:
        symbols.append(fact.symbol_record())
    symbols.extend(links.symbol_records())
    for et in event_types.event_types:
        symbols.append(
            {
                "label": et.label,
                "kind": et.kind,
                "derived": False,
                "fluent": False,
                "arity": et.arity,
                SIGNATURE_KEY: list(et.signature),
            }
        )
    return symbols


def build_definition(
    statics: StaticWorld,
    fluents: Fluents,
    event_types: EventTypes,
    numeric: NumericFluents | None = None,
    places: Places | None = None,
    pair_fluents: PairFluents | None = None,
    spatial: Mapping[str, Mapping[str, Any]] | None = None,
    computed: Sequence[ComputedFact] = (),
    links: Links = NO_LINKS,
) -> Definition:
    """Assemble the definition: the literal table, the rule scopes (entity and binding, and
    with places the place and place-binding scopes), the matrices, and the identity. With pair
    fluents (stage c2a), their symbols, the entity-scope pair literals the derived rules read,
    and, when given, the ``spatial`` block. ``computed`` (stage d2) gives the computed facts
    the preconditions, the conditions, and an event file declare; the facts the derived
    rules read, and ``SAME`` on every functional pair fluent, are added here. ``links`` (stage
    d3a) are the links between pair fluents, checked against the pair fluents and the facts,
    and written as symbols after the computed facts."""
    taxonomy = statics.taxonomy
    if numeric is None:
        numeric = empty_numeric(len(taxonomy.instances))
    if pair_fluents is None:
        pair_fluents = empty_pair_fluents()
    if spatial is not None:
        spatial = check_spatial_block(spatial, pair_fluents.labels)
    position_of = {f.label: f.position for f in statics.features.features}
    place_position_of = (
        {f.label: f.position for f in places.taxonomy.features.features}
        if places is not None
        else {}
    )
    literal_specs: dict[str, LiteralSpec] = {}
    scalar_sorts, feature_sorts = world_sort_tables(statics, places)
    by_pair_label = {f.label: f for f in pair_fluents}
    rule_facts: list[ComputedFact] = []

    def add(spec: LiteralSpec) -> None:
        literal_specs.setdefault(spec.key, spec)

    entity_rules: list[RuleSpec] = []
    families: dict[str, str] = {}
    for rule in taxonomy.rules.rules:
        for spec in _rule_input_literals(rule, None):
            add(spec)
        output = rule.output.label
        inputs = tuple(input_key(item) for item in rule.inputs)
        entity_rules.append(RuleSpec(output, inputs, rule.table, str(rule.expression)))
        families[output] = rule.family
    for rule in fluents.rules:
        for key in rule.inputs:
            if key in fluents:
                add(fluent_literal(key))
            elif computed_key_of_rule_input(key) is not None:
                # a form-2 computed literal of the rule's own entity (stage d2)
                try:
                    fact = fact_from_label(key, by_pair_label, scalar_sorts, feature_sorts)
                except WorldError as error:
                    raise WorldError(f"the rule for {rule.output} reads {key}: {error}") from None
                if fact.signature[0] != ENTITY_SORT:
                    raise WorldError(
                        f"the rule for {rule.output} reads {key}, which is said of a "
                        f"{fact.signature[0]}, not of an entity"
                    )
                rule_facts.append(fact)
                add(computed_literal_spec(fact))
            elif (pair_input := pair_literal_key_of_rule_input(key)) is not None:
                if pair_input[1] not in pair_fluents:
                    raise WorldError(
                        f"the rule for {rule.output} reads {key}, but {pair_input[1]} is not a "
                        f"pair fluent of the world"
                    )
                read_fluent = pair_fluents[pair_input[1]]
                assert read_fluent.signature is not None
                # the rule's own entity fills the first argument (SOME) or the second (SOMEOF):
                # that argument's sort is the entity sort (stage d1)
                position = 0 if pair_input[0] == PAIR_SOME else 1
                if read_fluent.signature[position] != ENTITY_SORT:
                    raise WorldError(
                        f"the rule for {rule.output} reads {key}, but the "
                        f"{'first' if position == 0 else 'second'} argument of {pair_input[1]} "
                        f"is a {read_fluent.signature[position]}, not an entity (its signature "
                        f"is {list(read_fluent.signature)})"
                    )
                if read_fluent.total:
                    raise WorldError(
                        f"the rule for {rule.output} reads {key}, but {pair_input[1]} is a "
                        f"location fluent: SOME of an entity on it is always true"
                    )
                add(pair_literal_spec(*pair_input))
            elif key.startswith("NUMFL."):
                numeric_literal: NumericThreshold = next(
                    t for t in rule.numeric_thresholds if t.key == key
                )
                add(numeric_threshold_literal(numeric_literal.fluent, numeric_literal.threshold))
            elif ">" in key:
                literal: ThresholdLiteral = next(t for t in rule.thresholds if t.key == key)
                add(threshold_literal(literal.label, literal.threshold, None))
            else:
                add(feature_literal(key, None))
        entity_rules.append(RuleSpec(rule.output, rule.inputs, rule.table, str(rule.expression)))
        families[rule.output] = rule.family
    binding_rules: list[RuleSpec] = []
    for constraint in event_types.constraints:
        for spec in constraint_literals(constraint):
            add(spec)
        binding_rules.append(
            RuleSpec(constraint.label, constraint.inputs, constraint.table, constraint.expression)
        )
        families[constraint.label] = constraint.family
    for et in event_types.event_types:
        for label in et.constraints:
            add(constraint_literal(label))
        k = len(et.constraints)
        table = TruthTable.from_function(k, lambda x: all(x))
        binding_rules.append(
            RuleSpec(et.requirement_label, et.constraints, table, et.requirement_expression)
        )
        families[et.requirement_label] = "requirement"
    place_rules: list[RuleSpec] = []
    place_binding_rules: list[RuleSpec] = []
    if places is not None:
        for rule in places.taxonomy.rules.rules:
            for spec in _rule_input_literals(rule, None):
                add(spec)
            inputs = tuple(input_key(item) for item in rule.inputs)
            place_rules.append(
                RuleSpec(rule.output.label, inputs, rule.table, str(rule.expression))
            )
            families[rule.output.label] = rule.family
        for constraint in places.constraints:
            for spec in _constraint_input_literals(constraint):
                add(spec)
            place_binding_rules.append(
                RuleSpec(
                    constraint.label,
                    tuple(item.key for item in constraint.literals),
                    constraint.table,
                    str(constraint.expression),
                )
            )
            families[constraint.label] = constraint.family
        for pet in places.event_types:
            labels = tuple(c.label for c in pet.constraints)
            for label in labels:
                add(constraint_literal(label))
            table = TruthTable.from_function(len(labels), lambda x: all(x))
            place_binding_rules.append(
                RuleSpec(pet.requirement_label, labels, table, " AND ".join(labels) or "TRUE")
            )
            families[pet.requirement_label] = "requirement"
    sorts = world_sorts(places is not None, statics.taxonomy.features.has_parts)
    # the computed facts the preconditions and the conditions read (stage d2: a fact is
    # declared when something reads it), rebuilt from the literals' labels
    literal_facts: list[ComputedFact] = []
    place_event_types = places.event_types if places is not None else ()
    readers: list[tuple[str, list[Any]]] = [
        (et.label, list(et.precondition) + [lit for e in et.effects for lit in e.condition])
        for et in (*event_types.event_types, *place_event_types)
    ]
    # the carry conditions read computed facts too (stage d3b, WM.108; the direction literals
    # of stage d4)
    readers += [
        (f"the carry condition of {f.label}", list(f.carry_condition))
        for f in pair_fluents
        if f.carry_condition
    ]
    for label, literals in readers:
        for lit in literals:
            if isinstance(lit, PairLiteral) and lit.computed:
                assert lit.fact is not None
                try:
                    literal_facts.append(
                        fact_from_label(lit.fact, by_pair_label, scalar_sorts, feature_sorts)
                    )
                except WorldError as error:
                    raise WorldError(f"{label} reads {lit.key}: {error}") from None
    link_facts: list[ComputedFact] = []
    for link in links:
        if link.computed and link.kind != "scope":
            try:
                link_facts.append(
                    fact_from_label(link.second, by_pair_label, scalar_sorts, feature_sorts)
                )
            except WorldError as error:
                raise WorldError(
                    f"{link.label} includes {link.first} in {link.second}: {error}"
                ) from None
    facts = tuple(
        declared_facts(pair_fluents, list(computed) + rule_facts + literal_facts + link_facts)
    )
    check_links(links, by_pair_label, {f.label: f for f in facts})
    check_carry(pair_fluents, links)
    if missing := never_conditional_without_condition(pair_fluents):
        raise WorldError(
            f"the conditional carrying pair fluents {', '.join(missing)} have no condition"
        )
    symbols = tuple(
        _symbols(statics, fluents, event_types, numeric, pair_fluents, facts, links)
        + (_place_symbols(places) if places is not None else [])
    )
    signature_of = {str(sym["label"]): tuple(sym[SIGNATURE_KEY]) for sym in symbols}
    place_constraints = frozenset(r.output for r in place_binding_rules)
    literals = tuple(
        sorted(
            literal_specs.values(),
            key=lambda s: _literal_sort_key(
                s, position_of, place_position_of, signature_of, place_constraints
            ),
        )
    )
    entity_matrices = build_matrices(literals, entity_rules)
    binding_matrices = build_matrices(literals, binding_rules)
    place_matrices = build_matrices(literals, place_rules) if places is not None else None
    place_binding_matrices = (
        build_matrices(literals, place_binding_rules) if places is not None else None
    )

    def assemble(identity: str) -> Definition:
        return Definition(
            statics,
            fluents,
            event_types,
            symbols,
            literals,
            tuple(entity_rules),
            tuple(binding_rules),
            families,
            entity_matrices,
            binding_matrices,
            identity,
            numeric,
            places,
            tuple(place_rules),
            tuple(place_binding_rules),
            place_matrices,
            place_binding_matrices,
            pair_fluents,
            None if spatial is None else dict(spatial),
            sorts,
            facts,
            links,
        )

    draft = assemble("")
    identity = rule_set_id(
        symbols, draft.literals_record(), draft.rules_record(), draft.event_types_record()
    )
    return assemble(identity)


# ---------------------------------------------------------------------------------------------
# The agreement test
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class DefinitionReport:
    entity: AgreementReport
    binding: AgreementReport
    place: AgreementReport | None = None
    """The place rules (stage c1); None without places."""
    place_binding: AgreementReport | None = None
    """The place event types' constraints and requirements over every entity and place."""


def check_definition(definition: Definition) -> DefinitionReport:
    """The agreement test over the whole definition. Entity rules are checked on every entity
    against the taxonomy's values (static features) and the truth tables (derived fluents).
    Binding rules are checked on every ordered pair of entities against the static world's own
    evaluation of each constraint, and the requirement against the conjunction."""
    statics = definition.statics
    taxonomy = statics.taxonomy
    instances = taxonomy.instances
    values, scalars = statics.values, instances.scalars
    base = definition.entity_literal_values(values, scalars, definition.fluents.initial_values)
    expected = evaluate_by_tables(definition.entity_matrices, definition.entity_rules, base)
    for rule in taxonomy.rules.rules:
        column = values[:, rule.output.position]
        label = rule.output.label
        if not np.array_equal(expected[label], column):
            raise WorldError(f"the truth tables of {label} disagree with the taxonomy's instances")
        expected[label] = column
    entity_report = check_agreement(
        definition.entity_matrices, definition.entity_rules, base, expected
    )

    n = len(instances)
    chunk = max(1, BINDING_CHUNK_ROWS // max(n, 1))
    rules = definition.binding_rules
    total = AgreementReport(len(rules), 0, 0, 0)
    first = True
    for start in range(0, n, chunk):
        agent_rows = np.arange(start, min(start + chunk, n))
        agents = np.repeat(agent_rows, n)
        patients = np.tile(np.arange(n), len(agent_rows))
        literal_values = definition.binding_literal_values(values, scalars, agents, patients)
        expected_binding: dict[str, np.ndarray] = {}
        for spec in definition.event_types.constraints:
            if isinstance(spec.source, Rule):
                expected_binding[spec.label] = values[agents, spec.source.output.position]
                # the one-place capacity column of the static world, by the extended position
            else:
                expected_binding[spec.label] = (
                    spec.source.matrix(values, scalars, agent_rows, counts=instances.counts)
                    .reshape(-1)
                    .astype(np.uint8)
                )
        for et in definition.event_types.event_types:
            out = np.ones(len(agents), dtype=np.uint8)
            for label in et.constraints:
                out &= expected_binding[label]
            expected_binding[et.requirement_label] = out
        report = check_agreement(
            definition.binding_matrices,
            rules,
            literal_values,
            expected_binding,
            max_exhaustive_inputs=12 if first else -1,
        )
        total = AgreementReport(
            len(rules),
            total.entities + report.entities,
            max(total.exhaustive_rules, report.exhaustive_rules),
            max(total.settings, report.settings),
        )
        first = False
    if definition.places is None:
        return DefinitionReport(entity_report, total)
    return DefinitionReport(entity_report, total, *_check_places(definition))


def _check_places(definition: Definition) -> tuple[AgreementReport, AgreementReport]:
    """The agreement test of the place scopes: every place rule on every place against the
    place taxonomy's instances, and every place constraint and requirement on every binding of
    an entity and a place against the constraints' own evaluation."""
    places = definition.places
    assert places is not None
    assert definition.place_matrices is not None
    assert definition.place_binding_matrices is not None
    place_instances = places.taxonomy.instances
    place_values, place_scalars = place_instances.values, place_instances.scalars
    base = definition.place_literal_values(place_values, place_scalars)
    expected: dict[str, np.ndarray] = {}
    for rule in places.taxonomy.rules.rules:
        expected[rule.output.label] = place_values[:, rule.output.position]
    place_report = check_agreement(
        definition.place_matrices, definition.place_rules, base, expected
    )
    instances = definition.statics.taxonomy.instances
    values, scalars = definition.statics.values, instances.scalars
    n, m = len(instances), len(place_instances)
    chunk = max(1, BINDING_CHUNK_ROWS // max(m, 1))
    rules = definition.place_binding_rules
    total = AgreementReport(len(rules), 0, 0, 0)
    first = True
    for start in range(0, n, chunk):
        agent_rows = np.arange(start, min(start + chunk, n))
        agents = np.repeat(agent_rows, m)
        patients = np.tile(np.arange(m), len(agent_rows))
        literal_values = definition.place_binding_literal_values(
            values, scalars, place_values, place_scalars, agents, patients
        )
        expected_binding: dict[str, np.ndarray] = {}
        for constraint in places.constraints:
            expected_binding[constraint.label] = (
                constraint.matrix(
                    values,
                    scalars,
                    agent_rows,
                    place_values,
                    place_scalars,
                    instances.counts,
                    place_instances.counts,
                )
                .reshape(-1)
                .astype(np.uint8)
            )
        for pet in places.event_types:
            out = np.ones(len(agents), dtype=np.uint8)
            for constraint in pet.constraints:
                out &= expected_binding[constraint.label]
            expected_binding[pet.requirement_label] = out
        report = check_agreement(
            definition.place_binding_matrices,
            rules,
            literal_values,
            expected_binding,
            max_exhaustive_inputs=12 if first else -1,
        )
        total = AgreementReport(
            len(rules),
            total.entities + report.entities,
            max(total.exhaustive_rules, report.exhaustive_rules),
            max(total.settings, report.settings),
        )
        first = False
    return place_report, total


# ---------------------------------------------------------------------------------------------
# Writing
# ---------------------------------------------------------------------------------------------


def entities_frame(definition: Definition) -> pl.DataFrame:
    """``entities.csv``: label, leaf, free PROPERTY and PART features, scalars, the initial
    base fluents, Boolean and numeric, and (stage c3a) one column per location fluent, named
    by its label, with each entity's initial place."""
    taxonomy = definition.taxonomy
    instances = taxonomy.instances
    data: dict[str, Any] = {
        "label": list(instances.labels),
        "leaf": list(instances.leaf_labels),
    }
    for feature in taxonomy.features.free:
        data[feature.label] = instances.values[:, feature.position].astype(np.int64).tolist()
    for j, label in enumerate(taxonomy.features.scalar_labels):
        data[label] = instances.scalars[:, j].astype(float).tolist()
    for j, label in enumerate(taxonomy.features.count_labels):
        # the counts of the rich kinds of part (stage d5), after the scalars
        data[label] = instances.counts[:, j].astype(np.int64).tolist()
    for i, fluent in enumerate(definition.fluents.base):
        data[fluent.label] = definition.fluents.initial_values[:, i].astype(np.int64).tolist()
    for i, numeric_fluent in enumerate(definition.numeric.fluents):
        data[numeric_fluent.label] = definition.numeric.initial_values[:, i].astype(float).tolist()
    overrides = {"label": pl.Utf8, "leaf": pl.Utf8}
    if definition.places is not None:
        for label, column in location_columns(
            definition.pair_fluents, definition.places.labels
        ).items():
            data[label] = column
            overrides[label] = pl.Utf8
    return pl.DataFrame(data, schema_overrides=overrides)


def write_definition(definition: Definition, folder: str | Path) -> None:
    """Write ``definition.json``, ``entities.csv``, ``places.csv`` in a world with places, and
    ``initial_pairs.csv`` in a world with pair fluents (stage c2a)."""
    folder = Path(folder)
    write_json(folder / DEFINITION_FILE, definition.record())
    entities_frame(definition).write_csv(folder / ENTITIES_FILE)
    if definition.places is not None:
        places_frame(definition.places).write_csv(folder / PLACES_FILE)
    if len(definition.pair_fluents):
        initial_pairs_frame(
            definition.pair_fluents, definition.taxonomy.instances.labels
        ).write_csv(folder / INITIAL_PAIRS_FILE)


# ---------------------------------------------------------------------------------------------
# Loading: the definition as the runtime reads it
# ---------------------------------------------------------------------------------------------

STATIC_KINDS = ("property", "part", PART_PROPERTY_TYPE)
PLACE_STATIC_KINDS = ("place_property", "place_part")
SYMBOL_KINDS = STATIC_KINDS + (
    "scalar",
    COUNT_KIND,
    "fluent",
    NUMERIC_KIND,
    "event_type",
    "event_type_category",
    *PLACE_STATIC_KINDS,
    PLACE_SCALAR_KIND,
    COORDINATE_KIND,
    PLACE_EVENT_TYPE_KIND,
    PAIR_FLUENT_KIND,
    COMPUTED_KIND,
    LINK_KIND,
)
EVENT_TYPE_KINDS = ("event_type", "event_type_category", PLACE_EVENT_TYPE_KIND)
WHAT_OF_KIND = {
    "property": "property",
    "part": "part",
    PART_PROPERTY_TYPE: PART_PROPERTY_TYPE,
    "scalar": "scalar",
    COUNT_KIND: COUNT_KIND,
    "place_property": "property",
    "place_part": "part",
    PLACE_SCALAR_KIND: "scalar",
    COORDINATE_KIND: "coordinate",
}
"""What a one-argument static symbol is, by its kind (stage d1): the kind names the sort too,
and the loader checks that it agrees with the signature. A coordinate (stage d4) is a place
scalar in every other respect: the loader lists it among the place scalars."""
SCALAR_KINDS = ("scalar", PLACE_SCALAR_KIND, COORDINATE_KIND)
"""The kinds a threshold or a comparison may read."""
SPACE_KEY = "space"
KIND_OF_SORT = {
    ("property", ENTITY_SORT): "property",
    ("part", ENTITY_SORT): "part",
    (PART_PROPERTY_TYPE, ENTITY_SORT): PART_PROPERTY_TYPE,
    ("scalar", ENTITY_SORT): "scalar",
    (COUNT_KIND, ENTITY_SORT): COUNT_KIND,
    ("property", PLACE_SORT): "place_property",
    ("part", PLACE_SORT): "place_part",
    ("scalar", PLACE_SORT): PLACE_SCALAR_KIND,
    ("coordinate", PLACE_SORT): COORDINATE_KIND,
}
SCOPE_SORTS = {
    "entity": (ENTITY_SORT,),
    "binding": (ENTITY_SORT, ENTITY_SORT),
    "place": (PLACE_SORT,),
    "place_binding": (ENTITY_SORT, PLACE_SORT),
}
"""The sorts of the individuals a rule scope ranges over, by role (stage d1): a one-argument
scope has the role null, a two-argument scope the agent and the patient. An event type's
requirement lives in the scope of the event type's signature."""
LITERAL_KINDS = (
    "feature",
    "threshold",
    COUNT_THRESHOLD_KIND,
    "fluent",
    "numeric_threshold",
    "comparison",
    "constraint",
    *PAIR_KINDS,
)
CONDITION_KINDS = ("feature", "fluent", "numeric", *PAIR_KINDS)
SCOPES = ("entity", "binding", "place", "place_binding")
ENTITY_COLUMNS = ("label", "leaf")


@dataclass(frozen=True)
class EventTypeRecord:
    """One event type as the runtime reads it: its roles, the output label of its requirement,
    its precondition literals, and its effects, each with its condition when it has one. A
    category of event types has no events."""

    label: str
    kind: str
    arity: int
    requirement: str
    precondition: tuple[Literal | PairLiteral, ...]
    effects: tuple[Effect, ...]
    place_kind: str | None = None
    """``move`` or ``act`` for a place event type with dynamics (stage c3b, WM.65), as its
    record writes it; None otherwise. The loader checks that it agrees with the record."""
    signature: tuple[str, ...] = ()
    """The sorts of the roles (stage d1), from the event type's symbol."""

    @property
    def roles(self) -> tuple[str, ...]:
        return ROLES[: self.arity]

    @property
    def role_sorts(self) -> dict[str, str]:
        """Each role's sort, from the signature."""
        return dict(zip(self.roles, self.signature, strict=True))

    def sort_of(self, role: str) -> str:
        return self.role_sorts[role]

    @property
    def reads_pairs(self) -> bool:
        """Whether the precondition or a condition holds a pair literal (stage c2a)."""
        return any(lit.pair for lit in self.precondition) or any(
            lit.pair for effect in self.effects for lit in effect.condition
        )

    @property
    def is_category(self) -> bool:
        return self.kind == "event_type_category"

    @property
    def place(self) -> bool:
        """Whether the patient is a place (a place event type, stage c1), by the signature
        (stage d1)."""
        return len(self.signature) == 2 and self.signature[1] == PLACE_SORT

    @property
    def performable(self) -> bool:
        """Whether the event type has events in an episode: an event type proper, never a
        category, and (stage c3a) a place event type with dynamics: a move (an add on a
        location fluent) or an act (its location literal), as an event file gives them; a place
        event type with a requirement alone, as in stage c1, has no events."""
        if self.kind == "event_type":
            return True
        return self.place and bool(self.precondition or self.effects)

    @property
    def move(self) -> bool:
        """A move (stage c3a): a place event type with an add on a location fluent."""
        return self.place and any(e.pair and e.value for e in self.effects)

    @property
    def act(self) -> bool:
        """An act at a place (stage c3a): a performable place event type that is not a move."""
        return self.place and self.performable and not self.move

    @property
    def location(self) -> str | None:
        """The location fluent a move or an act uses (stage c3a), or None."""
        for effect in self.effects:
            if effect.pair and effect.value:
                return effect.fluent
        for lit in self.precondition:
            if lit.pair and lit.kind == PAIR_KIND and lit.value and not lit.compiled:
                return lit.fluent
        for lit in self.precondition:
            if lit.pair and lit.kind == PAIR_KIND and lit.value:
                return lit.fluent
        return None


@dataclass(frozen=True)
class RuntimeDefinition:
    """A world definition loaded from its JSON record and its entities table, never from a
    taxonomy run. The runtime (``runtime.py``) and the fixture checker read nothing else.

    The rule-set identity is recomputed from the four hashed tables when the definition is
    loaded, and a record whose identity differs is refused.
    """

    record: dict[str, Any]
    """The definition record as read."""
    rule_set_id: str
    literals: tuple[LiteralSpec, ...]
    entity_rules: tuple[RuleSpec, ...]
    binding_rules: tuple[RuleSpec, ...]
    entity_matrices: RuleMatrices
    binding_matrices: RuleMatrices
    event_types: tuple[EventTypeRecord, ...]
    free_features: tuple[str, ...]
    """The base static features (free PROPERTY and PART), in symbol order."""
    derived_features: tuple[str, ...]
    """The derived static features, in symbol order."""
    scalars: tuple[str, ...]
    base_fluents: tuple[str, ...]
    derived_fluents: tuple[str, ...]
    entity_labels: tuple[str, ...]
    leaves: tuple[str, ...]
    initial_rates: dict[str, float]
    """Each base fluent's initial rate, from its symbol (``scene.initial: redraw`` draws at
    these rates)."""
    free_values: np.ndarray
    """Shape ``(entities, free features)``, uint8."""
    scalar_values: np.ndarray
    """Shape ``(entities, scalars)``, float64."""
    counts: tuple[str, ...] = ()
    """The counts of the rich kinds of part (stage d5), ``COUNT.PART.<n>``, in symbol order;
    empty without rich kinds."""
    count_values: np.ndarray | None = None
    """Shape ``(entities, counts)``, int64: each entity's count of each rich kind of part, 0
    without the part; None without counts."""
    initial_values: np.ndarray | None = None
    """Shape ``(entities, base fluents)``, uint8: the initial base fluents of ``entities.csv``;
    None when the entities table carries no fluent columns (a fixture gives them apart)."""
    numeric_fluents: tuple[str, ...] = ()
    """The numeric fluents (stage b2), in symbol order."""
    numeric_ranges: dict[str, tuple[float, float]] = None  # type: ignore[assignment]
    numeric_initial: dict[str, InitialDistribution] = None  # type: ignore[assignment]
    """Each numeric fluent's initial distribution (``scene.initial: redraw`` draws from it)."""
    numeric_drift: dict[str, float] = None  # type: ignore[assignment]
    initial_numeric: np.ndarray | None = None
    """Shape ``(entities, numeric fluents)``, float64: the initial values of ``entities.csv``;
    None when the table carries no numeric columns (a fixture gives them apart)."""
    place_labels: tuple[str, ...] = ()
    """The places (stage c1), in the order of ``places.csv``; empty without places."""
    place_leaves: tuple[str, ...] = ()
    place_free_features: tuple[str, ...] = ()
    place_derived_features: tuple[str, ...] = ()
    place_scalars: tuple[str, ...] = ()
    """The place scalars, the coordinates (stage d4) after the place taxonomy's scalars."""
    place_free_values: np.ndarray | None = None
    """Shape ``(places, free place features)``, uint8."""
    place_scalar_values: np.ndarray | None = None
    """Shape ``(places, place scalars)``, float64, the coordinates in the last columns."""
    place_coordinates: tuple[str, ...] = ()
    """The coordinates (stage d4), ``PLACECOORDINATE.1`` and on; empty without a space block."""
    space: dict[str, Any] | None = None
    """The ``space`` block (stage d4): the dimensions, the coordinate labels, the distance in
    effect, the setting it came from, and the relation; None without coordinates."""
    place_rules: tuple[RuleSpec, ...] = ()
    place_binding_rules: tuple[RuleSpec, ...] = ()
    place_matrices: RuleMatrices | None = None
    place_binding_matrices: RuleMatrices | None = None
    pair_fluents: tuple[PairFluent, ...] = ()
    """The pair fluents (stage c2a), in symbol order, with their profiles; the location fluents
    (stage c3a, ``total``) after the pair fluents between entities."""
    initial_pairs: tuple[np.ndarray, ...] | None = None
    """One Boolean matrix per pair fluent, ``(entities, entities)`` for a pair fluent between
    entities (the pairs of ``initial_pairs.csv``) and ``(entities, places)`` for a location
    fluent (the initial places of ``entities.csv``); None when no initial pairs were given (a
    fixture gives them apart)."""
    spatial: dict[str, dict[str, Any]] | None = None
    """The ``spatial`` block (F6), or None."""
    spatial_id: str | None = None
    sorts: Sorts = None  # type: ignore[assignment]
    """The sorts (stage d1), as the ``sorts`` block declares them."""
    signatures: dict[str, tuple[str, ...]] = None  # type: ignore[assignment]
    """Every symbol's signature, by label."""
    computed: tuple[ComputedFact, ...] = ()
    """The computed facts (stage d1: ``SAME`` on every functional pair fluent), in symbol
    order."""
    links: Links = None  # type: ignore[assignment]
    """The links between pair fluents (stage d3a, WM.82), in symbol order; the runtime checks
    them after every step."""

    def __post_init__(self) -> None:
        if self.links is None:
            object.__setattr__(self, "links", NO_LINKS)
        if self.sorts is None:
            object.__setattr__(self, "sorts", world_sorts(bool(self.place_labels)))
        if self.signatures is None:
            object.__setattr__(self, "signatures", {})
        object.__setattr__(self, "_computed_index", {c.label: c for c in self.computed})
        object.__setattr__(self, "_entity_index", {v: i for i, v in enumerate(self.entity_labels)})
        object.__setattr__(
            self, "_pair_index", {f.label: i for i, f in enumerate(self.pair_fluents)}
        )
        object.__setattr__(self, "_pair_cones", _pair_cones(self))
        object.__setattr__(self, "_event_types", {et.label: et for et in self.event_types})
        object.__setattr__(self, "_base_index", {v: i for i, v in enumerate(self.base_fluents)})
        object.__setattr__(
            self, "_derived_index", {v: i for i, v in enumerate(self.derived_fluents)}
        )
        object.__setattr__(
            self, "_numeric_index", {v: i for i, v in enumerate(self.numeric_fluents)}
        )
        for name in ("numeric_ranges", "numeric_initial", "numeric_drift"):
            if getattr(self, name) is None:
                object.__setattr__(self, name, {})
        object.__setattr__(self, "_place_index", {v: i for i, v in enumerate(self.place_labels)})
        object.__setattr__(self, "_cones", _fluent_cones(self))
        object.__setattr__(self, "cache", {})
        for arr in (
            self.free_values,
            self.scalar_values,
            self.count_values,
            self.initial_values,
            self.initial_numeric,
            self.place_free_values,
            self.place_scalar_values,
            *(self.initial_pairs or ()),
        ):
            if arr is not None:
                arr.setflags(write=False)

    # Sorts and signatures (stage d1) ---------------------------------------------------------

    def signature(self, label: str) -> tuple[str, ...]:
        """The sorts of a symbol's arguments."""
        try:
            return self.signatures[label]
        except KeyError:
            raise WorldError(f"{label} is not a symbol of the definition") from None

    def sort_of_label(self, label: str) -> str | None:
        """The sort a label belongs to by the declared prefixes (a category, an individual, a
        feature, a scalar, or a pole of that sort), or whose comparison root it is; None for
        any other label (an event type, a fluent, a pair fluent)."""
        return self.sorts.sort_of_label(label)

    def labels_of(self, sort: str) -> tuple[str, ...]:
        """The individuals of a sort, in table order."""
        if sort == ENTITY_SORT:
            return self.entity_labels
        if sort == PLACE_SORT:
            return self.place_labels
        raise WorldError(f"{sort!r} is not a sort of the definition")

    def count_of(self, sort: str) -> int:
        return len(self.labels_of(sort))

    def leaves_of(self, sort: str) -> tuple[str, ...]:
        """The leaf category of every individual of a sort, in table order."""
        if sort == ENTITY_SORT:
            return self.leaves
        if sort == PLACE_SORT:
            return self.place_leaves
        raise WorldError(f"{sort!r} is not a sort of the definition")

    @property
    def adjacency_distance(self) -> float | None:
        """The adjacency distance in effect (stage d4), or None without coordinates."""
        return None if self.space is None else float(self.space["distance"])

    @property
    def coordinate_values(self) -> np.ndarray:
        """The places' coordinates, ``(places, dimensions)`` (stage d4); empty without them."""
        if not self.place_coordinates:
            return np.zeros((len(self.place_labels), 0))
        assert self.place_scalar_values is not None
        columns = [self.place_scalars.index(label) for label in self.place_coordinates]
        return self.place_scalar_values[:, columns]

    def scalars_of(self, sort: str) -> tuple[tuple[str, ...], np.ndarray]:
        """The static scalars of a sort and their values, ``(individuals, scalars)``; a place's
        include its coordinates (stage d4)."""
        if sort == ENTITY_SORT:
            return self.scalars, self.scalar_values
        if sort == PLACE_SORT:
            assert self.place_scalar_values is not None
            return self.place_scalars, self.place_scalar_values
        raise WorldError(f"{sort!r} is not a sort of the definition")

    def index_of(self, sort: str, label: str) -> int:
        """The index of an individual in the table of its sort."""
        if sort == ENTITY_SORT:
            return self.entity_index(label)
        if sort == PLACE_SORT:
            return self.place_index(label)
        raise WorldError(f"{sort!r} is not a sort of the definition")

    def is_computed(self, label: str) -> bool:
        return label in self._computed_index  # type: ignore[attr-defined]

    def computed_fact(self, label: str) -> ComputedFact:
        try:
            return self._computed_index[label]  # type: ignore[attr-defined]
        except KeyError:
            raise WorldError(f"{label} is not a computed fact of the definition") from None

    def link(self, label: str) -> Link:
        """A link by its label (stage d3a)."""
        try:
            return self.links[label]
        except KeyError:
            raise WorldError(f"{label} is not a link of the definition") from None

    @property
    def computed_by_label(self) -> dict[str, ComputedFact]:
        return dict(self._computed_index)  # type: ignore[attr-defined]

    def declared_symmetry(self, label: str) -> str:
        """The declared symmetry of a pair symbol, base or computed (WM.79): the one place the
        corpus reads whether a pair fact holds both ways."""
        if self.is_pair_fluent(label):
            return self.pair_fluent(label).symmetry
        return self.computed_fact(label).symmetry

    def symmetric(self, label: str) -> bool:
        return self.declared_symmetry(label) == "symmetric"

    # Pair fluents -------------------------------------------------------------------------------

    @property
    def has_pair_fluents(self) -> bool:
        return bool(self.pair_fluents)

    @property
    def location_fluents(self) -> tuple[PairFluent, ...]:
        """The location fluents (stage c3a): the pair fluents from entities to places, by
        their signatures."""
        return tuple(f for f in self.pair_fluents if f.location)

    @property
    def has_location_fluents(self) -> bool:
        return any(f.location for f in self.pair_fluents)

    def pair_targets(self, label: str) -> int:
        """The number of columns of a pair fluent's matrix: the individuals of its second
        argument's sort (the places for a location fluent, the entities otherwise)."""
        return self.count_of(self.pair_fluent(label).targets_sort)

    @property
    def pair_labels(self) -> tuple[str, ...]:
        return tuple(f.label for f in self.pair_fluents)

    def is_pair_fluent(self, label: str) -> bool:
        return label in self._pair_index  # type: ignore[attr-defined]

    def pair_index(self, label: str) -> int:
        try:
            return self._pair_index[label]  # type: ignore[attr-defined]
        except KeyError:
            raise WorldError(f"{label} is not a pair fluent of the definition") from None

    def pair_fluent(self, label: str) -> PairFluent:
        return self.pair_fluents[self.pair_index(label)]

    def pair_cone(self, fluent: str) -> tuple[tuple[str, str], ...]:
        """The rows and columns of its own entity a fluent reads through the pair literals of
        its rule, directly or through other derived fluents (stage c2a): ``("row", "PAIRFL.1")``
        for ``SOME.PAIRFL.1`` and ``("column", "PAIRFL.1")`` for ``SOMEOF.PAIRFL.1``; empty for
        a base fluent, a numeric fluent, or a rule that reads no pair literal."""
        return self._pair_cones.get(fluent, ())  # type: ignore[attr-defined]

    @property
    def entity_count(self) -> int:
        return len(self.entity_labels)

    @property
    def has_places(self) -> bool:
        """Whether the world declares the place sort (stage d1)."""
        return PLACE_SORT in self.sorts

    @property
    def place_count(self) -> int:
        return len(self.place_labels)

    def place_index(self, label: str) -> int:
        try:
            return self._place_index[label]  # type: ignore[attr-defined]
        except KeyError:
            raise WorldError(f"{label} is not a place of the definition") from None

    def is_place_scalar(self, label: str) -> bool:
        return label in self.place_scalars

    def entity_index(self, label: str) -> int:
        try:
            return self._entity_index[label]  # type: ignore[attr-defined]
        except KeyError:
            raise WorldError(f"{label} is not an entity of the definition") from None

    def event_type(self, label: str) -> EventTypeRecord:
        try:
            return self._event_types[label]  # type: ignore[attr-defined]
        except KeyError:
            raise WorldError(f"{label} is not an event type of the definition") from None

    def is_base_fluent(self, label: str) -> bool:
        return label in self._base_index  # type: ignore[attr-defined]

    def base_fluent_index(self, label: str) -> int:
        return self._base_index[label]  # type: ignore[attr-defined]

    def derived_fluent_index(self, label: str) -> int:
        return self._derived_index[label]  # type: ignore[attr-defined]

    def is_numeric_fluent(self, label: str) -> bool:
        return label in self._numeric_index  # type: ignore[attr-defined]

    def numeric_index(self, label: str) -> int:
        return self._numeric_index[label]  # type: ignore[attr-defined]

    @property
    def drift_vector(self) -> np.ndarray:
        """Each numeric fluent's drift per step, in symbol order."""
        return np.array([self.numeric_drift[f] for f in self.numeric_fluents], dtype=np.float64)

    @property
    def range_bounds(self) -> tuple[np.ndarray, np.ndarray]:
        """The low and the high end of every numeric fluent's range, in symbol order."""
        low = np.array([self.numeric_ranges[f][0] for f in self.numeric_fluents], dtype=np.float64)
        high = np.array([self.numeric_ranges[f][1] for f in self.numeric_fluents], dtype=np.float64)
        return low, high

    def cone(self, fluent: str) -> tuple[str, ...]:
        """The base fluents a fluent depends on: itself for a base fluent (Boolean or numeric),
        and for a derived fluent every base fluent its rule reads, directly or through other
        derived fluents, numeric fluents read through threshold literals included."""
        return self._cones[fluent]  # type: ignore[attr-defined]


def _fluent_cones(definition: RuntimeDefinition) -> dict[str, tuple[str, ...]]:
    literal_of = {spec.key: spec.reads for spec in definition.literals}
    rules = {rule.output: rule for rule in definition.entity_rules}
    cones: dict[str, tuple[str, ...]] = {f: (f,) for f in definition.base_fluents}
    cones.update({f: (f,) for f in definition.numeric_fluents})
    base_order = {f: i for i, f in enumerate(definition.base_fluents + definition.numeric_fluents)}

    def cone_of(label: str) -> tuple[str, ...]:
        if label in cones:
            return cones[label]
        found: set[str] = set()
        for key in rules[label].inputs:
            reads = literal_of[key]
            if reads["kind"] in ("fluent", "numeric_threshold"):
                found.update(cone_of(reads["fluent"]))
        cones[label] = tuple(sorted(found, key=base_order.__getitem__))
        return cones[label]

    for label in definition.derived_fluents:
        cone_of(label)
    return cones


def _pair_cones(definition: RuntimeDefinition) -> dict[str, tuple[tuple[str, str], ...]]:
    """Each derived fluent's pair reads (``pair_cone``), through the rules it depends on."""
    literal_of = {spec.key: spec.reads for spec in definition.literals}
    rules = {rule.output: rule for rule in definition.entity_rules}
    cones: dict[str, tuple[tuple[str, str], ...]] = {}
    pair_order = {f.label: i for i, f in enumerate(definition.pair_fluents)}

    def cone_of(label: str) -> tuple[tuple[str, str], ...]:
        if label in cones:
            return cones[label]
        if label not in rules or label not in definition.derived_fluents:
            return ()
        found: set[tuple[str, str]] = set()
        for key in rules[label].inputs:
            reads = literal_of[key]
            if reads["kind"] == PAIR_SOME:
                found.add(("row", reads["pair_fluent"]))
            elif reads["kind"] == PAIR_SOMEOF:
                found.add(("column", reads["pair_fluent"]))
            elif reads["kind"] == COMPUTED_WITH:
                # a form-2 computed literal (stage d2) reads the row (forward) or the column
                # (backward) of the entity on the fact's pair fluent
                fact = definition.computed_fact(reads["fact"])
                found.add(("row" if fact.forward else "column", fact.pair_fluent))
            elif reads["kind"] in ("fluent", "numeric_threshold"):
                found.update(cone_of(reads["fluent"]))
        cones[label] = tuple(sorted(found, key=lambda r: (pair_order[r[1]], r[0])))
        return cones[label]

    for label in definition.derived_fluents:
        cone_of(label)
    return cones


def _expect(condition: bool, message: str) -> None:
    if not condition:
        raise DefinitionError(message)


def _rule_spec(entry: Mapping[str, Any], literals: Sequence[LiteralSpec]) -> RuleSpec:
    inputs = []
    for i in entry["inputs"]:
        _expect(
            isinstance(i, int) and 0 <= i < len(literals),
            f"the rule for {entry['output']} reads literal {i}, which is not in the literal table",
        )
        inputs.append(literals[i].key)
    try:
        table = TruthTable.from_bit_string(str(entry["truth_table"]))
        return RuleSpec(str(entry["output"]), tuple(inputs), table, entry.get("expression"))
    except (ValueError, WorldError) as error:
        raise DefinitionError(f"the rule for {entry['output']} is malformed: {error}") from None


def runtime_definition(
    record: Mapping[str, Any],
    entities: Sequence[Mapping[str, Any]] | pl.DataFrame,
    places: Sequence[Mapping[str, Any]] | pl.DataFrame | None = None,
    initial_pairs: Sequence[Mapping[str, Any]]
    | Sequence[Sequence[str]]
    | pl.DataFrame
    | None = None,
) -> RuntimeDefinition:
    """Build the runtime's definition from a definition record (the contents of
    ``definition.json``), an entities table (the rows of ``entities.csv``, or the same rows
    without the fluent columns), for a world with places the places table (the rows of
    ``places.csv``), and, for a world with pair fluents (stage c2a), the initial pairs (the rows
    of ``initial_pairs.csv``, or triples; None when a caller gives the initial pairs apart, as
    a fixture does). Checks the identity and every reference between the tables."""
    rows = entities.to_dicts() if isinstance(entities, pl.DataFrame) else list(entities)
    place_rows = places.to_dicts() if isinstance(places, pl.DataFrame) else list(places or [])
    pair_rows = (
        initial_pairs.to_dicts()
        if isinstance(initial_pairs, pl.DataFrame)
        else (None if initial_pairs is None else list(initial_pairs))
    )
    try:
        return _runtime_definition(record, rows, place_rows, pair_rows)
    except (KeyError, TypeError) as error:
        raise DefinitionError(f"the definition record is malformed: {error!r}") from None


def _runtime_definition(
    record: Mapping[str, Any],
    rows: Sequence[Mapping[str, Any]],
    place_rows: Sequence,
    pair_rows: Sequence | None = None,
) -> RuntimeDefinition:
    _expect(
        record["version"] == DEFINITION_VERSION,
        f"the definition has version {record['version']!r}; this runtime reads version "
        f"{DEFINITION_VERSION}",
    )
    identity = rule_set_id(
        record["symbols"], record["literals"], record["rules"], record["event_types"]
    )
    _expect(
        record["rule_set_id"] == identity,
        f"the definition says its rule set is {record['rule_set_id']}, but its tables hash to "
        f"{identity}",
    )

    # The sorts (stage d1): declared once, read everywhere below.
    _expect(
        SORTS_KEY in record,
        "the definition has no sorts block: it was written before stage d1 (sorts and "
        "signatures), and this runtime reads nothing older",
    )
    sorts = Sorts.from_record(record[SORTS_KEY])
    has_places = PLACE_SORT in sorts
    agent_sorts = sorts.with_roles("agent")
    fluent_sorts = tuple(s.name for s in sorts if s.fluents)

    def an(sort: str) -> str:
        return f"{'an' if sort[0] in 'aeiou' else 'a'} {sort}"

    # Symbols.
    symbols = {}
    signatures: dict[str, tuple[str, ...]] = {}
    computed: list[ComputedFact] = []
    free_features: list[str] = []
    derived_features: list[str] = []
    scalars: list[str] = []
    base_fluents: list[str] = []
    derived_fluents: list[str] = []
    initial_rates: dict[str, float] = {}
    numeric_fluents: list[str] = []
    numeric_ranges: dict[str, tuple[float, float]] = {}
    numeric_initial: dict[str, InitialDistribution] = {}
    numeric_drift: dict[str, float] = {}
    place_free: list[str] = []
    place_derived: list[str] = []
    place_scalars: list[str] = []
    place_coordinates: list[str] = []
    place_event_types: list[str] = []
    pair_fluents: list[PairFluent] = []
    link_symbols: list[Link] = []
    counts: list[str] = []
    free_by_sort = {ENTITY_SORT: free_features, PLACE_SORT: place_free}
    derived_by_sort = {ENTITY_SORT: derived_features, PLACE_SORT: place_derived}
    scalars_by_sort = {ENTITY_SORT: scalars, PLACE_SORT: place_scalars}
    for symbol in record["symbols"]:
        label, kind = str(symbol["label"]), str(symbol["kind"])
        _expect(kind in SYMBOL_KINDS, f"the symbol {label} has the unknown kind {kind!r}")
        _expect(label not in symbols, f"the symbol {label} is listed twice")
        symbols[label] = symbol
        signature = sorts.check_signature(label, symbol.get(SIGNATURE_KEY), int(symbol["arity"]))
        signatures[label] = signature
        if kind in WHAT_OF_KIND:
            what, sort = WHAT_OF_KIND[kind], signature[0]
            expected_kind = KIND_OF_SORT.get((what, sort))
            _expect(
                kind == expected_kind,
                f"the symbol {label} has the kind {kind!r} and the signature {list(signature)}; "
                f"a {what} of {an(sort)} has the kind {expected_kind!r}",
            )
            if what in ("scalar", "coordinate"):
                scalars_by_sort[sort].append(label)
                if what == "coordinate":
                    place_coordinates.append(label)
            elif what == COUNT_KIND:
                _expect(not symbol["derived"], f"the count {label} is written as derived")
                counts.append(label)
            else:
                (derived_by_sort if symbol["derived"] else free_by_sort)[sort].append(label)
        elif kind in EVENT_TYPE_KINDS:
            for role, sort in zip(ROLES[: len(signature)], signature, strict=True):
                _expect(
                    role in sorts[sort].roles,
                    f"the event type {label} has {an(sort)} as its {role}, and {an(sort)} fills "
                    f"{' or '.join(sorts[sort].roles) or 'no role'}",
                )
            is_place_type = PLACE_SORT in signature
            _expect(
                (kind == PLACE_EVENT_TYPE_KIND) == is_place_type,
                f"the event type {label} has the kind {kind!r} and the signature "
                f"{list(signature)}; a place event type is one with a place in its signature",
            )
            if is_place_type:
                place_event_types.append(label)
        elif kind == PAIR_FLUENT_KIND:
            _expect(
                symbol.get("fluent") is True
                and symbol.get("derived") is False
                and int(symbol.get("arity", 0)) == 2,
                f"the pair fluent {label} is a base fluent of arity 2",
            )
            try:
                pair_fluents.append(PairFluent.from_record(symbol))
            except (KeyError, TypeError, ValueError, WorldError) as error:
                raise DefinitionError(f"the pair fluent {label} is malformed: {error}") from None
            _expect(
                sorts[signature[0]].located or not pair_fluents[-1].location,
                f"the location fluent {label} locates {an(signature[0])}, which is not located",
            )
            _expect(
                not pair_fluents[-1].total or not pair_fluents[-1].initial_rate,
                f"the pair fluent {label} is a location fluent with an initial rate",
            )
        elif kind == COMPUTED_KIND:
            try:
                fact = ComputedFact.from_record(symbol)
            except (KeyError, TypeError, ValueError, WorldError) as error:
                raise DefinitionError(f"the computed fact {label} is malformed: {error}") from None
            _expect(
                symbol.get("fluent") is True and symbol.get("derived") is True,
                f"the computed fact {label} is a derived fluent symbol",
            )
            computed.append(fact)
        elif kind == LINK_KIND:
            # a link between pair fluents (stage d3a): neither a fluent nor derived, over two
            # entities; the structural rules are checked once every symbol is read
            try:
                link_symbols.append(Link.from_record(symbol))
            except (KeyError, TypeError, ValueError, WorldError) as error:
                raise DefinitionError(f"the link {label} is malformed: {error}") from None
            _expect(
                symbol.get("fluent") is False
                and symbol.get("derived") is False
                and tuple(signature) == (ENTITY_SORT, ENTITY_SORT),
                f"the link {label} is a symbol over two entities, neither a fluent nor derived",
            )
        elif kind == "fluent":
            _expect(
                sorts[signature[0]].fluents,
                f"the fluent {label} is a fluent of {an(signature[0])}, which has no fluents",
            )
            rate = symbol.get("initial_rate")
            if symbol["derived"]:
                _expect(rate is None, f"the derived fluent {label} carries an initial rate")
                derived_fluents.append(label)
            else:
                _expect(
                    isinstance(rate, (int, float))
                    and not isinstance(rate, bool)
                    and 0.0 <= float(rate) <= 1.0,
                    f"the base fluent {label} has no initial rate between 0 and 1",
                )
                base_fluents.append(label)
                initial_rates[label] = float(rate)
        elif kind == NUMERIC_KIND:
            _expect(
                sorts[signature[0]].fluents,
                f"the numeric fluent {label} is a fluent of {an(signature[0])}, which has no "
                f"fluents",
            )
            bounds = symbol.get("range")
            _expect(
                isinstance(bounds, list)
                and len(bounds) == 2
                and all(isinstance(b, (int, float)) and not isinstance(b, bool) for b in bounds)
                and float(bounds[0]) < float(bounds[1]),
                f"the numeric fluent {label} has no range [low, high] with low < high",
            )
            try:
                initial = InitialDistribution.from_record(symbol["initial"])
            except (KeyError, TypeError, ValueError):
                raise DefinitionError(
                    f"the numeric fluent {label} has no initial distribution"
                ) from None
            drift = symbol.get("drift", 0.0)
            _expect(
                isinstance(drift, (int, float)) and not isinstance(drift, bool),
                f"the numeric fluent {label} has no numeric drift",
            )
            numeric_fluents.append(label)
            numeric_ranges[label] = (float(bounds[0]), float(bounds[1]))
            numeric_initial[label] = initial
            numeric_drift[label] = float(drift)

    _expect(
        not has_places or place_rows is not None,
        "the definition has places, but no places table was given",
    )
    pair_labels = [f.label for f in pair_fluents]
    _expect(
        pair_labels == [f"PAIRFL.{i}" for i in range(1, len(pair_labels) + 1)],
        "the pair fluents are not PAIRFL.1 to PAIRFL.<k> in order",
    )
    location_labels = [f.label for f in pair_fluents if f.location]
    _expect(
        location_labels == pair_labels[len(pair_labels) - len(location_labels) :],
        "the location fluents (total) do not come after the pair fluents between entities",
    )
    by_pair_label = {f.label: f for f in pair_fluents}
    # The computed facts (stage d1: SAME on every functional pair fluent; stage d2: forms 1 to
    # 3): each is declared as its label says, since the label fixes the form, the pair fluent,
    # the direction, the relation or the feature, and from those the signature and the profile.
    loader_scalar_sorts = {
        label: signatures[label][0]
        for label, sym in symbols.items()
        if sym.get("kind") in SCALAR_KINDS
    }
    loader_feature_sorts = {
        label: signatures[label][0]
        for label, sym in symbols.items()
        if sym.get("kind") in STATIC_KINDS + PLACE_STATIC_KINDS
    }
    # The space block (stage d4): the coordinates and the adjacency distance.
    space_block = None
    if SPACE_KEY in record:
        space_block = check_space_block(record[SPACE_KEY], place_coordinates, has_places)
        loader_scalar_sorts[ADJACENT] = PLACE_SORT
    else:
        _expect(
            not place_coordinates,
            f"the definition declares the coordinates {place_coordinates} but has no "
            f"{SPACE_KEY} block",
        )
    for fact in computed:
        _expect(
            fact.pair_fluent in by_pair_label,
            f"the computed fact {fact.label} reads {fact.pair_fluent}, which is not a pair fluent",
        )
        try:
            expected_fact = fact_from_label(
                fact.label, by_pair_label, loader_scalar_sorts, loader_feature_sorts
            )
        except WorldError as error:
            raise DefinitionError(f"the computed fact {fact.label} is refused: {error}") from None
        _expect(
            fact == expected_fact,
            f"the computed fact {fact.label} is declared with the signature "
            f"{list(fact.signature)}, the symmetry {fact.symmetry}, functional {fact.functional}, "
            f"total {fact.total}, and the rule {fact.symbol_record()['rule']}; its label says "
            f"{list(expected_fact.signature)}, {expected_fact.symmetry}, "
            f"{expected_fact.functional}, {expected_fact.total}, and "
            f"{expected_fact.symbol_record()['rule']}",
        )
    computed_labels = [c.label for c in computed]
    by_fact_label = {c.label: c for c in computed}
    _expect(
        len(set(computed_labels)) == len(computed_labels),
        "a computed fact is declared twice",
    )
    for fluent_spec in pair_fluents:
        _expect(
            not fluent_spec.functional or same_label(fluent_spec.label) in computed_labels,
            f"the functional pair fluent {fluent_spec.label} has no computed fact "
            f"{same_label(fluent_spec.label)}",
        )
        # stage d6: every acyclic pair fluent (the carrying ones included) has its chain fact
        _expect(
            not fluent_spec.acyclic or chain_label(fluent_spec.label) in computed_labels,
            f"the acyclic pair fluent {fluent_spec.label} has no computed fact "
            f"{chain_label(fluent_spec.label)}",
        )
    links = Links(link_symbols)
    # a carry condition's computed literal (stage d3b; the direction literals of stage d4 read
    # the move's target, a place) names a declared fact of its pair fluent
    for fluent_spec in pair_fluents:
        for lit in fluent_spec.carry_condition or ():
            if not isinstance(lit, PairLiteral) or not lit.computed:
                continue
            assert lit.fact is not None
            _expect(
                lit.fact in by_fact_label,
                f"the carry condition of {fluent_spec.label} reads {lit.key}, but {lit.fact} is "
                f"not a declared computed fact",
            )
            _expect(
                by_fact_label[lit.fact].pair_fluent == lit.pair_fluent,
                f"the carry condition of {fluent_spec.label} reads {lit.key} on "
                f"{lit.pair_fluent}, but {lit.fact} reads {by_fact_label[lit.fact].pair_fluent}",
            )
            target_sort = by_pair_label[lit.pair_fluent].signature[1]  # type: ignore[index]
            problem = pair_literal_sort_problem(
                lit,
                by_pair_label[lit.pair_fluent],
                {**dict.fromkeys(CARRY_ROLES, ENTITY_SORT), TARGET_ROLE: target_sort},
                by_fact_label[lit.fact],
            )
            _expect(
                problem is None,
                f"the carry condition of {fluent_spec.label} reads {lit.key}, which {problem}",
            )
    try:
        check_links(links, by_pair_label, by_fact_label)
        check_carry(pair_fluents, links)
    except WorldError as error:
        raise DefinitionError(f"the links are malformed: {error}") from None
    attachments = [f.label for f in pair_fluents if f.attachment]
    _expect(
        len(attachments) <= 1,
        f"a world has at most one attachment pair fluent, found {', '.join(attachments)}",
    )
    if missing := never_conditional_without_condition(pair_fluents):
        raise DefinitionError(
            f"the conditional carrying pair fluents {', '.join(missing)} have no condition"
        )
    for sort_name, labels_of_sort in (
        (PLACE_SORT, [*place_free, *place_derived, *place_scalars, *place_event_types]),
    ):
        _expect(
            not labels_of_sort or sort_name in sorts,
            f"the symbol {labels_of_sort[0] if labels_of_sort else ''} has {an(sort_name)} in its "
            f"signature, but the sorts block does not declare the sort",
        )

    # Literals.
    literals: list[LiteralSpec] = []
    for i, entry in enumerate(record["literals"]):
        _expect(entry["index"] == i, f"literal {i} is written with index {entry['index']}")
        kind, role = str(entry["kind"]), entry["role"]
        key = str(entry["key"])
        _expect(kind in LITERAL_KINDS, f"the literal {key} has the unknown kind {kind!r}")
        if kind == "feature":
            _expect(role in (None, *ROLES), f"the literal {key} has the role {role!r}")
            feature = entry["feature"]
            feature_kind = symbols.get(feature, {}).get("kind")
            _expect(
                feature_kind in STATIC_KINDS + PLACE_STATIC_KINDS,
                f"the literal {key} reads {feature}, which is not a static feature",
            )
            _expect(
                role != "agent" or signatures[feature][0] in agent_sorts,
                f"the literal {key} reads {feature}, a feature of {an(signatures[feature][0])}, "
                f"of the agent, which is {' or '.join(an(s) for s in agent_sorts)}",
            )
        elif kind == "threshold":
            _expect(role in (None, *ROLES), f"the literal {key} has the role {role!r}")
            scalar_kind = symbols.get(entry["scalar"], {}).get("kind")
            _expect(
                scalar_kind in SCALAR_KINDS,
                f"the literal {key} reads {entry['scalar']}, which is not a scalar",
            )
            _expect(
                role != "agent" or signatures[entry["scalar"]][0] in agent_sorts,
                f"the literal {key} reads {entry['scalar']}, a scalar of "
                f"{an(signatures[entry['scalar']][0])}, of the agent, which is "
                f"{' or '.join(an(s) for s in agent_sorts)}",
            )
            _expect(
                entry["operator"] == ">",
                f"the literal {key} has the operator {entry['operator']!r}; only > is defined",
            )
            float(entry["threshold"])
        elif kind == COUNT_THRESHOLD_KIND:
            # a count threshold of stage d5: COUNT.PART.<n> >= k, of the entity or of a role
            _expect(role in (None, *ROLES), f"the literal {key} has the role {role!r}")
            _expect(
                symbols.get(entry["count"], {}).get("kind") == COUNT_KIND,
                f"the literal {key} reads {entry['count']}, which is not a count",
            )
            _expect(
                entry["operator"] == ">=",
                f"the literal {key} has the operator {entry['operator']!r}; a count threshold "
                f"is >=",
            )
            _expect(
                isinstance(entry["threshold"], int)
                and not isinstance(entry["threshold"], bool)
                and entry["threshold"] >= 1,
                f"the literal {key} has the threshold {entry['threshold']!r}; a count threshold "
                f"is a positive integer",
            )
        elif kind == "fluent":
            _expect(
                role is None,
                f"the literal {key} is a fluent literal with the role {role!r}; fluent literals "
                f"belong to the entity scope",
            )
            _expect(
                symbols.get(entry["fluent"], {}).get("kind") == "fluent",
                f"the literal {key} reads {entry['fluent']}, which is not a fluent",
            )
        elif kind == "numeric_threshold":
            _expect(
                role is None,
                f"the literal {key} is a numeric threshold with the role {role!r}; it belongs "
                f"to the entity scope",
            )
            _expect(
                entry["fluent"] in numeric_fluents,
                f"the literal {key} reads {entry['fluent']}, which is not a numeric fluent",
            )
            _expect(
                entry["operator"] == ">",
                f"the literal {key} has the operator {entry['operator']!r}; only > is defined",
            )
            float(entry["threshold"])
        elif kind == "comparison":
            _expect(role == "binding", f"the literal {key} is a comparison with the role {role!r}")
            _expect(
                symbols.get(entry["agent_scalar"], {}).get("kind") in SCALAR_KINDS,
                f"the literal {key} compares {entry['agent_scalar']}, which is not a scalar",
            )
            _expect(
                signatures[entry["agent_scalar"]][0] in agent_sorts,
                f"the literal {key} compares {entry['agent_scalar']}, a scalar of "
                f"{an(signatures[entry['agent_scalar']][0])}, as the agent's, and the agent is "
                f"{' or '.join(an(s) for s in agent_sorts)}",
            )
            _expect(
                symbols.get(entry["patient_scalar"], {}).get("kind") in SCALAR_KINDS,
                f"the literal {key} compares {entry['patient_scalar']}, which is not a scalar",
            )
            _expect(
                entry["operator"] == ">",
                f"the literal {key} has the operator {entry['operator']!r}; only > is defined",
            )
            float(entry["low"])
            if entry["high"] is not None:
                float(entry["high"])
        elif kind == COMPUTED_WITH:
            # a form-2 computed literal of the entity scope (stage d2)
            _expect(
                role is None,
                f"the literal {key} is a computed literal with the role {role!r}; it belongs to "
                f"the entity scope",
            )
            _expect(
                entry.get("fact") in by_fact_label and key == entry.get("fact"),
                f"the literal {key} reads {entry.get('fact')}, which is not a declared computed "
                f"fact",
            )
            read_fact = by_fact_label[entry["fact"]]
            _expect(
                read_fact.form == PARTNER_WITH,
                f"the literal {key} reads {read_fact.label}, which is not of form 2; a rule "
                f"reads WITH literals alone",
            )
            _expect(
                entry.get("pair_fluent") == read_fact.pair_fluent,
                f"the literal {key} names {entry.get('pair_fluent')}, but {read_fact.label} "
                f"reads {read_fact.pair_fluent}",
            )
            _expect(
                read_fact.signature[0] in fluent_sorts,
                f"the literal {key} is said of {an(read_fact.signature[0])}, which has no fluents",
            )
        elif kind in COMPUTED_KINDS:
            raise DefinitionError(
                f"the literal {key} has the kind {kind!r}; only form-2 computed literals (with) "
                f"join the literal table"
            )
        elif kind in PAIR_KINDS:
            _expect(
                entry.get("pair_fluent") in pair_labels,
                f"the literal {key} reads {entry.get('pair_fluent')}, which is not a pair fluent",
            )
            if kind in TWO_ARGUMENT_KINDS:
                _expect(
                    role == "binding"
                    and entry.get("first") in ROLES
                    and entry.get("second") in ROLES
                    and entry.get("first") != entry.get("second"),
                    f"the literal {key} is a {kind} literal, which names two roles of a binding",
                )
            else:
                _expect(
                    role in (None, *ROLES),
                    f"the literal {key} has the role {role!r}; a {kind} literal belongs to the "
                    f"entity scope (role null) or names one role",
                )
            if role is None and kind not in TWO_ARGUMENT_KINDS:
                # an entity-scope pair literal (stage c2a): the entity itself fills the first
                # argument (SOME) or the second (SOMEOF), so that argument's sort has fluents
                read_fluent = by_pair_label[entry["pair_fluent"]]
                assert read_fluent.signature is not None
                position = 0 if kind == PAIR_SOME else 1
                _expect(
                    read_fluent.signature[position] in fluent_sorts,
                    f"the literal {key} reads the {'first' if position == 0 else 'second'} "
                    f"argument of {entry['pair_fluent']}, {an(read_fluent.signature[position])}, "
                    f"as the entity whose fluents it feeds",
                )
                _expect(
                    kind != PAIR_SOME or not read_fluent.total,
                    f"the literal {key} reads a location fluent of an entity: SOME of an entity "
                    f"on it is always true",
                )
        else:
            _expect(
                role == "binding", f"the literal {key} reads a constraint with the role {role!r}"
            )
        literals.append(
            LiteralSpec(key, {k: v for k, v in entry.items() if k not in ("index", "key")})
        )
    literal_keys = {spec.key for spec in literals}
    _expect(len(literal_keys) == len(literals), "the literal table has a duplicate key")

    # Rules.
    rules_by_scope: dict[str, list[RuleSpec]] = {scope: [] for scope in SCOPES}
    outputs: set[str] = set()
    literal_by_key = {spec.key: spec for spec in literals}
    constraint_scope: dict[str, str] = {}
    for entry in record["rules"]:
        if entry.get("scope") in ("binding", "place_binding"):
            if str(entry["output"]) not in symbols:
                constraint_scope[str(entry["output"])] = str(entry["scope"])
    for entry in record["rules"]:
        scope = entry["scope"]
        _expect(scope in SCOPES, f"the rule for {entry['output']} has the scope {scope!r}")
        rule = _rule_spec(entry, literals)
        _expect(rule.output not in outputs, f"{rule.output} has two rules")
        outputs.add(rule.output)
        if scope == "entity":
            _expect(
                rule.output in derived_features or rule.output in derived_fluents,
                f"the entity rule for {rule.output} does not compute a derived symbol",
            )
        elif scope == "place":
            _expect(
                rule.output in place_derived,
                f"the place rule for {rule.output} does not compute a derived place feature",
            )
        else:
            _expect(
                rule.output not in symbols,
                f"the {scope} rule for {rule.output} computes a symbol; constraints and "
                f"requirements are not symbols",
            )
        # every input's argument is of the scope's sort for its role (stage d1)
        scope_sorts: dict[str | None, str] = (
            {None: SCOPE_SORTS[scope][0]}
            if len(SCOPE_SORTS[scope]) == 1
            else dict(zip(ROLES, SCOPE_SORTS[scope], strict=True))
        )
        for input_key_ in rule.inputs:
            reads = literal_by_key[input_key_].reads
            read_role = reads["role"]
            read_kind = reads["kind"]
            if read_kind == "constraint":
                _expect(
                    reads["constraint"] in constraint_scope
                    and constraint_scope[reads["constraint"]] == scope,
                    f"the {scope} rule for {rule.output} reads {reads['constraint']}, a "
                    f"constraint of the {constraint_scope.get(reads['constraint'], 'unknown')} "
                    f"scope",
                )
                continue
            if read_kind == "comparison":
                checks = [
                    ("agent", reads["agent_scalar"], 0),
                    ("patient", reads["patient_scalar"], 0),
                ]
            elif read_kind == COMPUTED_WITH:
                checks = [(read_role, reads["fact"], 0)]
            elif read_kind in PAIR_KINDS:
                checks = [(read_role, reads["pair_fluent"], 0 if read_kind == PAIR_SOME else 1)]
            elif read_kind == "feature":
                checks = [(read_role, reads["feature"], 0)]
            elif read_kind == "threshold":
                checks = [(read_role, reads["scalar"], 0)]
            elif read_kind == COUNT_THRESHOLD_KIND:
                checks = [(read_role, reads["count"], 0)]
            else:
                checks = [(read_role, reads["fluent"], 0)]
            for read_role, read_symbol, position in checks:
                _expect(
                    read_role in scope_sorts,
                    f"the {scope} rule for {rule.output} reads {input_key_}, which has the role "
                    f"{read_role!r}",
                )
                _expect(
                    signatures[read_symbol][position] == scope_sorts[read_role],
                    f"the {scope} rule for {rule.output} reads {input_key_}: the "
                    f"{'argument' if position == 0 else 'second argument'} of {read_symbol} is "
                    f"{an(signatures[read_symbol][position])}, and the "
                    f"{'individual' if read_role is None else read_role} of the scope is "
                    f"{an(scope_sorts[read_role])}",
                )
        rules_by_scope[scope].append(rule)
    entity_rules = rules_by_scope["entity"]
    binding_rules = rules_by_scope["binding"]
    place_rules = rules_by_scope["place"]
    place_binding_rules = rules_by_scope["place_binding"]
    for label in (*derived_features, *derived_fluents, *place_derived):
        _expect(label in outputs, f"the derived symbol {label} has no rule")
    constraint_outputs = {rule.output for rule in binding_rules}
    place_constraint_outputs = {rule.output for rule in place_binding_rules}
    for spec in literals:
        if spec.reads["kind"] == "constraint":
            _expect(
                spec.reads["constraint"] in constraint_outputs | place_constraint_outputs,
                f"the literal {spec.key} reads {spec.reads['constraint']}, which no binding rule "
                f"computes",
            )

    # Layers.
    matrices = {}
    for scope in SCOPES:
        layers = [layer for layer in record["layers"] if layer.get("scope") == scope]
        if scope in ("place", "place_binding") and not has_places and not layers:
            matrices[scope] = None
            continue
        try:
            built = RuleMatrices.from_record(record["literals"], layers)
        except WorldError as error:
            raise DefinitionError(f"the {scope} layers are malformed: {error}") from None
        rules = rules_by_scope[scope]
        _expect(
            sorted(built.outputs) == sorted(rule.output for rule in rules),
            f"the {scope} layers and the {scope} rules do not compute the same outputs",
        )
        matrices[scope] = built
    _expect(
        all(layer.get("scope") in SCOPES for layer in record["layers"]),
        "a layer has no scope, or an unknown one",
    )

    # Event types.
    event_types: list[EventTypeRecord] = []
    seen: set[str] = set()
    for entry in record["event_types"]:
        label = str(entry["label"])
        _expect(
            symbols.get(label, {}).get("kind") in EVENT_TYPE_KINDS,
            f"the event type {label} is not an event-type symbol",
        )
        _expect(label not in seen, f"the event type {label} is listed twice")
        seen.add(label)
        arity = int(entry["arity"])
        _expect(
            arity in (1, 2) and list(entry["roles"]) == list(ROLES[:arity]),
            f"the event type {label} has arity {arity} and roles {entry['roles']}",
        )
        requirement = str(entry["requirement"]["output"])
        signature = signatures[label]
        _expect(
            len(signature) == arity,
            f"the event type {label} has arity {arity} and the signature {list(signature)}",
        )
        _expect(
            str(entry["kind"]) == str(symbols[label]["kind"]),
            f"the event type {label} is written with the kind {entry['kind']!r}, and its symbol "
            f"with {symbols[label]['kind']!r}",
        )
        role_sorts = dict(zip(ROLES[:arity], signature, strict=True))
        # the requirement lives in the two-argument scope of the signature (stage d1): a
        # one-place event type's requirement is a binding rule over its agent's sort
        wanted_sorts = tuple(signature) if arity == 2 else (signature[0], signature[0])
        requirement_scope = next(
            (sc for sc, sc_sorts in SCOPE_SORTS.items() if sc_sorts == wanted_sorts), None
        )
        _expect(
            requirement_scope is not None,
            f"the event type {label} has the signature {list(signature)}, which no rule scope "
            f"ranges over",
        )
        _expect(
            requirement in {r.output for r in rules_by_scope[requirement_scope]},
            f"the requirement {requirement} of {label} has no "
            f"{requirement_scope.replace('_', '-')} rule (its signature is {list(signature)})",
        )
        precondition: list[Literal | PairLiteral] = []
        for lit in entry["precondition"]["literals"]:
            if lit.get("kind") in PAIR_KINDS:
                precondition.append(
                    _pair_literal(
                        label, lit, arity, pair_fluents, "precondition", role_sorts, by_fact_label
                    )
                )
                continue
            _expect(
                lit["role"] in ROLES[:arity],
                f"the precondition of {label} reads the role {lit['role']!r}",
            )
            _expect(
                sorts[role_sorts[lit["role"]]].fluents,
                f"the precondition of {label} reads a fluent ({lit.get('fluent')}) of the "
                f"{lit['role']}, which is {an(role_sorts[lit['role']])}; "
                f"{an(role_sorts[lit['role']])} has no fluents",
            )
            if "threshold" in lit:
                _expect(
                    lit["fluent"] in numeric_fluents,
                    f"the precondition of {label} reads {lit['fluent']} at a threshold, but it "
                    f"is not a numeric fluent",
                )
                _expect(
                    lit.get("operator") in (">", "<="),
                    f"the numeric literal of {label} on {lit['fluent']} has the operator "
                    f"{lit.get('operator')!r}; > and <= are defined",
                )
                precondition.append(
                    Literal(
                        str(lit["role"]),
                        str(lit["fluent"]),
                        lit["operator"] == ">",
                        float(lit["threshold"]),
                    )
                )
                continue
            _expect(
                symbols.get(lit["fluent"], {}).get("kind") == "fluent",
                f"the precondition of {label} reads {lit['fluent']}, which is not a fluent",
            )
            precondition.append(Literal(str(lit["role"]), str(lit["fluent"]), bool(lit["value"])))
        effects = []
        for effect in entry["effects"]:
            second: str | None = None
            if effect.get("kind") == ENDING_KIND:
                effects.append(
                    _ending_effect(label, effect, arity, role_sorts, by_pair_label, links)
                )
                continue
            if effect.get("kind") == CARRY_KIND:
                _expect(
                    entry.get("place_kind") == "move",
                    f"a carry effect of {label}, which is not a move; a move's agent carries",
                )
                effects.append(_carry_effect(label, effect, role_sorts, by_pair_label, links))
                continue
            if effect.get("kind") == PAIR_KIND:
                _expect(
                    effect.get("pair_fluent") in pair_labels,
                    f"an effect of {label} writes {effect.get('pair_fluent')}, which is not a "
                    f"pair fluent",
                )
                _expect(
                    effect.get("first") in ROLES[:arity]
                    and effect.get("second") in ROLES[:arity]
                    and effect["first"] != effect["second"],
                    f"the pair effect of {label} on {effect.get('pair_fluent')} names the roles "
                    f"{effect.get('first')!r} and {effect.get('second')!r}",
                )
                role_of_effect, fluent_of_effect = str(effect["first"]), str(effect["pair_fluent"])
                second = str(effect["second"])
                value: bool | float = bool(effect["value"])
                written = by_pair_label[fluent_of_effect]
                assert written.signature is not None
                _expect(
                    not written.total or value,
                    f"an effect of {label} deletes a pair of the location fluent "
                    f"{fluent_of_effect}; every entity is somewhere",
                )
                for position, (effect_role, wanted) in enumerate(
                    zip((role_of_effect, second), written.signature, strict=True)
                ):
                    _expect(
                        role_sorts[effect_role] == wanted,
                        f"the pair effect of {label} writes {fluent_of_effect}({role_of_effect}, "
                        f"{second}), whose {'first' if position == 0 else 'second'} argument is "
                        f"the {effect_role}, {an(role_sorts[effect_role])}; {fluent_of_effect} "
                        f"takes {an(wanted)} there (its signature is {list(written.signature)})",
                    )
            else:
                role_of_effect, fluent_of_effect = str(effect["role"]), str(effect["fluent"])
                _expect(
                    role_of_effect not in role_sorts or sorts[role_sorts[role_of_effect]].fluents,
                    f"an effect of {label} writes a fluent ({fluent_of_effect}) of the "
                    f"{role_of_effect}, which is {an(role_sorts.get(role_of_effect, 'unknown'))}; "
                    f"{an(role_sorts.get(role_of_effect, 'unknown'))} has no fluents",
                )
            _expect(
                role_of_effect in ROLES[:arity],
                f"an effect of {label} writes the role {role_of_effect!r}",
            )
            if second is not None:
                pass
            elif "amount" in effect:
                _expect(
                    effect["fluent"] in numeric_fluents,
                    f"an effect of {label} adds to {effect['fluent']}, which is not a numeric "
                    f"fluent",
                )
                _expect(
                    effect.get("operator") in ("+=", "-="),
                    f"the numeric effect of {label} on {effect['fluent']} has the operator "
                    f"{effect.get('operator')!r}; += and -= are defined",
                )
                amount = float(effect["amount"])
                _expect(
                    amount > 0, f"a numeric effect of {label} has a constant that is not above 0"
                )
                value = amount if effect["operator"] == "+=" else -amount
            else:
                _expect(
                    effect["fluent"] in base_fluents,
                    f"an effect of {label} writes {effect['fluent']}, which is not a base fluent",
                )
                value = bool(effect["value"])
            condition: list[ConditionLiteral | PairLiteral] = []
            for lit in (effect.get("condition") or {}).get("literals", ()):
                if lit.get("kind") in PAIR_KINDS:
                    condition.append(
                        _pair_literal(
                            label, lit, arity, pair_fluents, "condition", role_sorts, by_fact_label
                        )
                    )
                    continue
                key = f"{lit.get('role')}.{lit.get('symbol')}"
                _expect(
                    lit["role"] in ROLES[:arity],
                    f"the condition of an effect of {label} reads the role {lit['role']!r}",
                )
                kind = symbols.get(lit["symbol"], {}).get("kind")
                _expect(
                    kind is None or signatures[lit["symbol"]][0] == role_sorts[lit["role"]],
                    f"the condition of an effect of {label} reads {lit['symbol']} of the "
                    f"{lit['role']}, which is {an(role_sorts[lit['role']])}; the argument of "
                    f"{lit['symbol']} is {an(signatures.get(lit['symbol'], ('?',))[0])}",
                )
                _expect(
                    (lit["kind"] == "fluent" and kind == "fluent")
                    or (lit["kind"] == "feature" and kind in STATIC_KINDS)
                    or (lit["kind"] == "numeric" and kind == NUMERIC_KIND),
                    f"the condition literal {key} of {label} is a {lit['kind']!r} literal, but "
                    f"{lit['symbol']} is {'not a symbol' if kind is None else 'a ' + kind}",
                )
                if lit["kind"] == "numeric":
                    _expect(
                        lit.get("operator") in (">", "<="),
                        f"the numeric condition literal {key} of {label} has the operator "
                        f"{lit.get('operator')!r}; > and <= are defined",
                    )
                    condition.append(
                        ConditionLiteral(
                            str(lit["role"]),
                            str(lit["symbol"]),
                            lit["operator"] == ">",
                            float(lit["threshold"]),
                        )
                    )
                else:
                    condition.append(
                        ConditionLiteral(str(lit["role"]), str(lit["symbol"]), bool(lit["value"]))
                    )
            _expect(
                len({(c.role, c.symbol) for c in condition if not c.pair})
                == sum(1 for c in condition if not c.pair),
                f"the condition of an effect of {label} reads a symbol twice",
            )
            origin = effect.get("origin")
            if origin is not None:
                # a compiled effect of a link (stage d3a) keeps its origin and its link, which
                # the histories' causes and the statistics read
                _expect(
                    second is not None and origin == LINK_ORIGIN,
                    f"an effect of {label} has the origin {origin!r}, which only a compiled "
                    f"pair effect of a link carries",
                )
                _expect(
                    str(effect.get("link")) in links
                    and links[str(effect.get("link"))].first == fluent_of_effect
                    and not value,
                    f"the effect {effect.get('expression')!r} of {label} is compiled for "
                    f"{effect.get('link')!r}, which is not an inclusion of {fluent_of_effect}",
                )
            effects.append(
                Effect(
                    role_of_effect,
                    fluent_of_effect,
                    value,
                    tuple(condition),
                    second,
                    False,
                    None if origin is None else str(origin),
                    None if origin is None else str(effect.get("link")),
                )
            )
        record_item = EventTypeRecord(
            label,
            str(entry["kind"]),
            arity,
            requirement,
            tuple(precondition),
            tuple(effects),
            None if entry.get("place_kind") is None else str(entry["place_kind"]),
            tuple(signature),
        )
        # the place_kind key (stage c3b, WM.65): present exactly for a place event type with
        # dynamics, and agreeing with its record (a move has its add on a location fluent, an
        # act its location literal)
        if record_item.place and record_item.performable:
            _expect(
                record_item.place_kind in PLACE_KINDS,
                f"the place event type {label} has dynamics but no place_kind of "
                f"{' or '.join(PLACE_KINDS)}, found {entry.get('place_kind')!r}",
            )
            actual = "move" if record_item.move else "act"
            described = (
                "a move (it adds a location pair)"
                if actual == "move"
                else "an act (it requires a location pair and adds none)"
            )
            _expect(
                record_item.place_kind == actual,
                f"the place event type {label} is written as {record_item.place_kind!r}, but "
                f"its record is {described}",
            )
        else:
            _expect(
                "place_kind" not in entry,
                f"{label} carries a place_kind, but "
                + (
                    "it is a place event type without dynamics"
                    if record_item.place
                    else "it is not a place event type"
                ),
            )
        event_types.append(record_item)

    # Entities.
    _expect(len(rows) > 0, "the entities table is empty")
    columns = list(rows[0].keys())
    allowed = (
        set(ENTITY_COLUMNS)
        | set(free_features)
        | set(scalars)
        | set(counts)
        | set(base_fluents)
        | set(numeric_fluents)
        | set(location_labels)
    )
    for column in columns:
        _expect(
            column in allowed,
            f"the entities table has the column {column}, which is not a label, a leaf, a free "
            f"feature, a scalar, a count, a base fluent, or a location fluent",
        )
    location_columns_present = [f for f in location_labels if f in columns]
    _expect(
        not location_columns_present or len(location_columns_present) == len(location_labels),
        "the entities table has some location fluent columns but not all of them",
    )
    for needed in ("label", *free_features, *scalars, *counts):
        _expect(needed in columns, f"the entities table has no column {needed}")
    fluent_columns = [f for f in base_fluents if f in columns]
    _expect(
        not fluent_columns or len(fluent_columns) == len(base_fluents),
        "the entities table has some base fluent columns but not all of them",
    )
    numeric_columns = [f for f in numeric_fluents if f in columns]
    _expect(
        not numeric_columns or len(numeric_columns) == len(numeric_fluents),
        "the entities table has some numeric fluent columns but not all of them",
    )
    labels = []
    for row in rows:
        _expect(
            set(row.keys()) == set(columns), "the entities table has rows with different columns"
        )
        labels.append(str(row["label"]))
    _expect(len(set(labels)) == len(labels), "the entities table has a duplicate label")
    leaves = tuple(str(row.get("leaf", "")) for row in rows)
    free_values = _bit_matrix(rows, free_features)
    scalar_values = np.array(
        [[float(row[s]) for s in scalars] for row in rows], dtype=np.float64
    ).reshape(len(rows), len(scalars))
    count_values = None
    if counts:
        # the counts of parts (stage d5): non-negative integers, 0 without the part
        count_values = _count_matrix(rows, counts, free_features, derived_features)
    initial = _bit_matrix(rows, base_fluents) if fluent_columns or not base_fluents else None
    initial_numeric = None
    if numeric_columns or not numeric_fluents:
        initial_numeric = np.array(
            [[float(row[f]) for f in numeric_fluents] for row in rows], dtype=np.float64
        ).reshape(len(rows), len(numeric_fluents))
        for j, f in enumerate(numeric_fluents):
            low, high = numeric_ranges[f]
            column = initial_numeric[:, j]
            _expect(
                bool(((column >= low) & (column <= high)).all()),
                f"the entities table has a value of {f} outside its range [{low}, {high}]",
            )

    # Places.
    place_free_values = None
    place_scalar_values = None
    place_labels: list[str] = []
    place_leaves: list[str] = []
    if has_places:
        _expect(len(place_rows) > 0, "the definition has places, but the places table is empty")
        place_columns = list(place_rows[0].keys())
        allowed_place = set(ENTITY_COLUMNS) | set(place_free) | set(place_scalars)
        for column in place_columns:
            _expect(
                column in allowed_place,
                f"the places table has the column {column}, which is not a label, a leaf, a "
                f"free place feature, or a place scalar",
            )
        for needed in ("label", *place_free, *place_scalars):
            _expect(needed in place_columns, f"the places table has no column {needed}")
        for row in place_rows:
            _expect(
                set(row.keys()) == set(place_columns),
                "the places table has rows with different columns",
            )
            place_labels.append(str(row["label"]))
        _expect(
            len(set(place_labels)) == len(place_labels), "the places table has a duplicate label"
        )
        _expect(
            not set(place_labels) & set(labels_so_far := [str(r["label"]) for r in rows]),
            "a place has the label of an entity",
        )
        del labels_so_far
        place_leaves = [str(row.get("leaf", "")) for row in place_rows]
        place_free_values = _bit_matrix(place_rows, place_free)
        place_scalar_values = np.array(
            [[float(row[s]) for s in place_scalars] for row in place_rows], dtype=np.float64
        ).reshape(len(place_rows), len(place_scalars))
    else:
        _expect(not place_rows, "a places table was given, but the definition has no places")

    # The spatial block (F6).
    spatial = None
    spatial_id = None
    if "spatial" in record or "spatial_id" in record:
        _expect(
            "spatial" in record and "spatial_id" in record,
            "a definition with a spatial block carries both spatial and spatial_id",
        )
        spatial = check_spatial_block(record["spatial"], pair_labels)
        spatial_id = spatial_identity(spatial)
        _expect(
            record["spatial_id"] == spatial_id,
            f"the definition says its spatial block hashes to {record['spatial_id']}, but it "
            f"hashes to {spatial_id}",
        )

    # The initial pairs (stage c2a) and the initial places (stage c3a): the pairs between
    # entities from the initial-pairs rows, the location fluents' pairs from the location
    # columns of the entities table; None when the pairs of the definition's pair fluents are
    # not all given (a fixture gives them apart).
    initial_pairs = None
    between_entities = [f for f in pair_fluents if not f.location]
    if pair_rows is not None:
        _expect(
            between_entities or not pair_rows,
            "initial pairs were given, but the definition has no pair fluents between entities",
        )
    entity_index = {label: i for i, label in enumerate(labels)}
    place_index = {label: i for i, label in enumerate(place_labels)}
    if (
        pair_fluents
        and (pair_rows is not None or not between_entities)
        and (location_columns_present or not location_labels)
    ):
        try:
            entity_matrices = matrices_from_rows(
                pair_rows or [],
                between_entities,
                {ENTITY_SORT: entity_index, PLACE_SORT: place_index},
            )
            location_matrices = location_matrices_from_columns(rows, pair_fluents, place_index)
        except WorldError as error:
            raise DefinitionError(str(error)) from None
        by_label = dict(zip([f.label for f in between_entities], entity_matrices, strict=True))
        by_label.update(location_matrices)
        initial_pairs = tuple(by_label[f.label] for f in pair_fluents)
        from semantic_world.world.pair_fluents import profile_violations

        for fluent, matrix in zip(pair_fluents, initial_pairs, strict=True):
            violations = profile_violations(fluent, matrix)
            if violations:
                raise DefinitionError(f"the initial pairs break a profile: {violations[0]}")

    definition = RuntimeDefinition(
        record=dict(record),
        rule_set_id=identity,
        literals=tuple(literals),
        entity_rules=tuple(entity_rules),
        binding_rules=tuple(binding_rules),
        entity_matrices=matrices["entity"],
        binding_matrices=matrices["binding"],
        event_types=tuple(event_types),
        free_features=tuple(free_features),
        derived_features=tuple(derived_features),
        scalars=tuple(scalars),
        base_fluents=tuple(base_fluents),
        derived_fluents=tuple(derived_fluents),
        entity_labels=tuple(labels),
        leaves=leaves,
        initial_rates=initial_rates,
        free_values=free_values,
        scalar_values=scalar_values,
        counts=tuple(counts),
        count_values=count_values,
        initial_values=initial,
        numeric_fluents=tuple(numeric_fluents),
        numeric_ranges=numeric_ranges,
        numeric_initial=numeric_initial,
        numeric_drift=numeric_drift,
        initial_numeric=initial_numeric,
        place_labels=tuple(place_labels),
        place_leaves=tuple(place_leaves),
        place_free_features=tuple(place_free),
        place_derived_features=tuple(place_derived),
        place_scalars=tuple(place_scalars),
        place_free_values=place_free_values,
        place_scalar_values=place_scalar_values,
        place_coordinates=tuple(place_coordinates),
        space=space_block,
        place_rules=tuple(place_rules),
        place_binding_rules=tuple(place_binding_rules),
        place_matrices=matrices["place"],
        place_binding_matrices=matrices["place_binding"],
        pair_fluents=tuple(pair_fluents),
        initial_pairs=initial_pairs,
        spatial=spatial,
        spatial_id=spatial_id,
        sorts=sorts,
        signatures=signatures,
        computed=tuple(computed),
        links=links,
    )
    if links and pair_fluents and definition.initial_pairs is not None:
        # the initial pairs obey the links (stage d3a, WM.82)
        from semantic_world.world.runtime import link_violations_of

        broken = link_violations_of(definition, definition.initial_pairs)
        if broken:
            link, bad = broken[0]
            i, j = next(zip(*np.nonzero(bad), strict=True))
            raise DefinitionError(
                f"the initial pairs break the link {link.label} ({link.text}): "
                f"({definition.entity_labels[int(i)]}, {definition.entity_labels[int(j)]}) "
                f"of {link.first}"
            )
    return definition


def _ending_effect(
    label: str,
    effect: Mapping[str, Any],
    arity: int,
    role_sorts: Mapping[str, str],
    by_pair_label: Mapping[str, PairFluent],
    links: Links,
) -> Effect:
    """An automatic ending's record (stage d3a), checked: a role of the event type whose sort
    is the entity sort, a pair fluent between entities, and a link of the definition that the
    ending keeps, whose first pair fluent is the ending's and whose second symbol is computed
    (a scope or an inclusion in a computed fact)."""
    role = str(effect.get("role"))
    _expect(
        role in ROLES[:arity] and role_sorts.get(role) == ENTITY_SORT,
        f"an automatic ending of {label} names the role {effect.get('role')!r}, which is not an "
        f"entity role of the event type",
    )
    fluent = by_pair_label.get(str(effect.get("pair_fluent")))
    _expect(
        fluent is not None and not fluent.location,
        f"an automatic ending of {label} ends {effect.get('pair_fluent')}, which is not a pair "
        f"fluent between entities",
    )
    assert fluent is not None
    link_label = str(effect.get("link"))
    _expect(
        link_label in links,
        f"an automatic ending of {label} keeps {effect.get('link')!r}, which is not a link",
    )
    link = links[link_label]
    _expect(
        link.inclusion and link.computed and link.first == fluent.label,
        f"an automatic ending of {label} ends {fluent.label} for {link.label} ({link.text}), "
        f"which is not a scope or an inclusion in a computed fact of {fluent.label}",
    )
    _expect(
        effect.get("origin") in (None, link.origin),
        f"an automatic ending of {label} has the origin {effect.get('origin')!r}; {link.label} "
        f"compiles the origin {link.origin!r}",
    )
    parsed = Effect.from_record(effect)
    assert parsed is not None
    return Effect(role, fluent.label, False, (), None, True, link.origin, link.label)


def _carry_effect(
    label: str,
    effect: Mapping[str, Any],
    role_sorts: Mapping[str, str],
    by_pair_label: Mapping[str, PairFluent],
    links: Links,
) -> Effect:
    """A carry effect's record (stage d3b), checked: the agent (an entity), a carrying pair
    fluent between entities, and its scope as the link the effect keeps, with the origin
    ``carry``."""
    role = str(effect.get("role"))
    _expect(
        role == "agent" and role_sorts.get(role) == ENTITY_SORT,
        f"a carry effect of {label} names the role {effect.get('role')!r}; a move's agent carries",
    )
    fluent = by_pair_label.get(str(effect.get("pair_fluent")))
    _expect(
        fluent is not None and not fluent.location,
        f"a carry effect of {label} carries on {effect.get('pair_fluent')}, which is not a pair "
        f"fluent between entities",
    )
    assert fluent is not None
    _expect(
        fluent.carries,
        f"a carry effect of {label} carries on {fluent.label}, which carries never",
    )
    link_label = str(effect.get("link"))
    _expect(
        link_label in links
        and links[link_label].kind == "scope"
        and links[link_label].first == fluent.label,
        f"a carry effect of {label} keeps {effect.get('link')!r}, which is not the scope of "
        f"{fluent.label}",
    )
    _expect(
        effect.get("origin") in (None, CARRY_ORIGIN),
        f"a carry effect of {label} has the origin {effect.get('origin')!r}; a carry effect's "
        f"origin is {CARRY_ORIGIN!r}",
    )
    return Effect(role, fluent.label, True, (), None, False, CARRY_ORIGIN, link_label, True)


def _pair_literal(
    label: str,
    lit: Mapping[str, Any],
    arity: int,
    pair_fluents: Sequence[PairFluent],
    where: str,
    role_sorts: Mapping[str, str],
    facts: Mapping[str, ComputedFact] | None = None,
) -> PairLiteral:
    """A pair literal of an event-type record, checked: a pair fluent of the definition, roles
    of the event type, ``SAME`` on a functional pair fluent, and (stage d1) every role of the
    sort the pair fluent's signature gives its argument, which is what phase (c) checked by
    hand (``PAIRFL.k(agent, patient)`` and ``SOMEOF.PAIRFL.k(patient)`` on a location fluent
    belong to a place event type, ``SAME.PAIRFL.k(agent, patient)`` to an event type between
    entities, a pair fluent between entities is read as ``SOME`` or ``SOMEOF`` of the agent
    alone in a place event type); and never ``SOME`` of an entity on a location fluent, which
    is always true."""
    try:
        literal = PairLiteral.from_record(lit)
    except (KeyError, TypeError, ValueError) as error:
        raise DefinitionError(
            f"a pair literal of the {where} of {label} is malformed: {error}"
        ) from None
    by_label = {f.label: f for f in pair_fluents}
    _expect(
        literal.pair_fluent in by_label,
        f"the {where} of {label} reads {literal.pair_fluent}, which is not a pair fluent",
    )
    for role in literal.roles:
        _expect(role in ROLES[:arity], f"the {where} of {label} reads the role {role!r}")
    _expect(
        literal.kind != PAIR_SAME or by_label[literal.pair_fluent].functional,
        f"the {where} of {label} reads {literal.key}, but {literal.pair_fluent} is not functional",
    )
    fact: ComputedFact | None = None
    if literal.computed:
        # a computed literal (stage d2) names a declared fact that reads its pair fluent
        assert literal.fact is not None
        _expect(
            facts is not None and literal.fact in facts,
            f"the {where} of {label} reads {literal.key}, but {literal.fact} is not a declared "
            f"computed fact",
        )
        assert facts is not None
        fact = facts[literal.fact]
        _expect(
            fact.pair_fluent == literal.pair_fluent,
            f"the {where} of {label} reads {literal.key} on {literal.pair_fluent}, but "
            f"{fact.label} reads {fact.pair_fluent}",
        )
        _expect(
            len(fact.signature) == len(literal.roles),
            f"the {where} of {label} reads {literal.key} with {len(literal.roles)} roles, but "
            f"{fact.label} has {len(fact.signature)} arguments",
        )
    problem = pair_literal_sort_problem(literal, by_label[literal.pair_fluent], role_sorts, fact)
    _expect(problem is None, f"the {where} of {label} reads {literal.key}, which {problem}")
    return literal


def pair_literal_positions(literal: PairLiteral) -> tuple[tuple[str, int], ...]:
    """Which argument of the pair fluent each role of a pair literal fills: both for
    ``PAIRFL.k(first, second)``, the first for ``SOME`` and both roles of ``SAME`` (two
    individuals with a common partner), the second for ``SOMEOF``. For a computed literal
    (stage d2): both roles fill the first argument for ``PARTNERS``; the first role fills the
    first argument (forward) or the second (backward) for ``WITH`` and ``VIA``, and the second
    role of ``VIA`` fills the other argument, the relation being over the partners' sort."""
    if literal.kind == PAIR_KIND:
        assert literal.second is not None
        return ((literal.first, 0), (literal.second, 1))
    if literal.kind in (PAIR_SAME, COMPUTED_PARTNERS):
        assert literal.second is not None
        return ((literal.first, 0), (literal.second, 0))
    if literal.kind == COMPUTED_WITH:
        return ((literal.first, 1 if literal.backward else 0),)
    if literal.kind == COMPUTED_VIA:
        assert literal.second is not None
        read = 1 if literal.backward else 0
        return ((literal.first, read), (literal.second, 1 - read))
    if literal.kind == PAIR_SOMEOF:
        return ((literal.first, 1),)
    return ((literal.first, 0),)


def pair_effect_sort_problem(
    effect: Effect, fluent: PairFluent, role_sorts: Mapping[str, str]
) -> str | None:
    """Why a pair effect does not fit its event type (stage d1), or None: a role whose sort is
    not the sort of the argument it fills, by the pair fluent's signature (an event type between
    entities writing a location fluent, a place event type writing a pair between entities, a
    move that puts the place at the agent's place)."""
    assert fluent.signature is not None and effect.second is not None
    for position, (role, wanted) in enumerate(
        zip((effect.role, effect.second), fluent.signature, strict=True)
    ):
        found = role_sorts.get(role)
        if found != wanted:
            article = "an" if wanted[0] in "aeiou" else "a"
            found_article = "an" if found and found[0] in "aeiou" else "a"
            return (
                f"writes {fluent.label}({effect.role}, {effect.second}), whose "
                f"{'first' if position == 0 else 'second'} argument is the {role}, "
                f"{found_article} {found}; {fluent.label} takes {article} {wanted} there (its "
                f"signature is {list(fluent.signature)})"
            )
    return None


def pair_literal_sort_problem(
    literal: PairLiteral,
    fluent: PairFluent,
    role_sorts: Mapping[str, str],
    fact: ComputedFact | None = None,
) -> str | None:
    """Why a pair literal does not fit its event type (stage d1), or None: a role whose sort is
    not the sort of the argument it fills, by the pair fluent's signature, or ``SOME`` on a
    location fluent (always true, by the total profile). A computed literal (stage d2) fits
    when each role's sort is the sort of the fact's argument it fills, by the fact's
    signature (``fact``, the declared fact; without it the pair fluent's signature decides, as
    ``pair_literal_positions`` maps the roles)."""
    assert fluent.signature is not None
    if fact is not None:
        for position, role in enumerate(literal.roles):
            wanted = fact.signature[position]
            found = role_sorts.get(role)
            if found != wanted:
                article = "an" if wanted[0] in "aeiou" else "a"
                found_article = "an" if found and found[0] in "aeiou" else "a"
                return (
                    f"fills the {'first' if position == 0 else 'second'} argument of "
                    f"{fact.label} with the {role}, {found_article} {found}; {fact.label} takes "
                    f"{article} {wanted} there (its signature is {list(fact.signature)})"
                )
        return None
    for role, position in pair_literal_positions(literal):
        wanted = fluent.signature[position]
        found = role_sorts.get(role)
        if found != wanted:
            article = "an" if wanted[0] in "aeiou" else "a"
            found_article = "an" if found and found[0] in "aeiou" else "a"
            return (
                f"fills the {'first' if position == 0 else 'second'} argument of "
                f"{fluent.label} with the {role}, {found_article} {found}; {fluent.label} takes "
                f"{article} {wanted} there (its signature is {list(fluent.signature)})"
            )
    if literal.kind == PAIR_SOME and fluent.total:
        return f"reads SOME on the location fluent {fluent.label}: always true, never allowed"
    return None


def _count_matrix(
    rows: Sequence[Mapping[str, Any]],
    counts: Sequence[str],
    free_features: Sequence[str],
    derived_features: Sequence[str],
) -> np.ndarray:
    """The entities' counts of parts (stage d5): each a non-negative integer, and 0 exactly when
    the entity lacks the part the count is of (``COUNT.PART.<n>`` is of ``PART.<n>``). The
    agreement is checked here for a free part; for a determined part the runtime checks it when
    it first computes the static facts (``static_facts``)."""
    matrix = np.zeros((len(rows), len(counts)), dtype=np.int64)
    for j, column in enumerate(counts):
        part = column.split(".", 1)[1]
        _expect(
            part in free_features or part in derived_features,
            f"the count {column} is of {part}, which is not a static feature of the entities",
        )
        for i, row in enumerate(rows):
            value = row[column]
            number = int(value) if isinstance(value, int | float | str) else None
            _expect(
                number is not None and number == float(value) and number >= 0,
                f"the entities table has the value {value!r} for {column} of {row['label']}; "
                f"expected a non-negative integer",
            )
            if part in free_features:
                _expect(
                    (number > 0) == bool(int(row[part])),
                    f"the entities table gives {row['label']} the count {number} of {column}, "
                    f"but {part} is {row[part]}; a count is positive exactly with the part",
                )
            matrix[i, j] = number
    return matrix


def _bit_matrix(rows: Sequence[Mapping[str, Any]], columns: Sequence[str]) -> np.ndarray:
    matrix = np.zeros((len(rows), len(columns)), dtype=np.uint8)
    for i, row in enumerate(rows):
        for j, column in enumerate(columns):
            value = row[column]
            _expect(
                value in (0, 1, True, False),
                f"the entities table has the value {value!r} for {column} of {row['label']}; "
                f"expected 0 or 1",
            )
            matrix[i, j] = int(value)
    return matrix


def load_definition(folder: str | Path) -> RuntimeDefinition:
    """Read ``definition.json``, ``entities.csv``, and, in a world with places, ``places.csv``
    from a world run folder."""
    folder = Path(folder)
    path = folder / DEFINITION_FILE
    if not path.is_file():
        raise DefinitionError(f"{path} is missing")
    record = read_json(path)
    entities = pl.read_csv(
        folder / ENTITIES_FILE, schema_overrides={"label": pl.Utf8, "leaf": pl.Utf8}
    )
    places = None
    declared = record.get(SORTS_KEY) or ()
    if any(isinstance(s, Mapping) and s.get("name") == PLACE_SORT for s in declared):
        places_path = folder / PLACES_FILE
        if not places_path.is_file():
            raise DefinitionError(f"{places_path} is missing: the definition has places")
        places = pl.read_csv(places_path, schema_overrides={"label": pl.Utf8, "leaf": pl.Utf8})
    initial_pairs = None
    if any(s.get("kind") == PAIR_FLUENT_KIND for s in record.get("symbols", ())):
        pairs_path = folder / INITIAL_PAIRS_FILE
        if not pairs_path.is_file():
            raise DefinitionError(f"{pairs_path} is missing: the definition has pair fluents")
        initial_pairs = pl.read_csv(
            pairs_path, schema_overrides={c: pl.Utf8 for c in ("pair_fluent", "first", "second")}
        )
    return runtime_definition(record, entities, places, initial_pairs)


__all__ = [
    "DEFINITION_FILE",
    "ENTITIES_FILE",
    "Definition",
    "DefinitionReport",
    "EventTypeRecord",
    "RuntimeDefinition",
    "build_definition",
    "check_definition",
    "check_spatial_block",
    "constraint_literals",
    "pair_effect_sort_problem",
    "pair_literal_positions",
    "pair_literal_sort_problem",
    "spatial_identity",
    "entities_frame",
    "load_definition",
    "runtime_definition",
    "write_definition",
]
