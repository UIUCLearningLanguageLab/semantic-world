"""Computed facts (``docs/specs/WORLD_PHASE_D.md``, "Computed facts"): symbols of
``definition.json`` with the kind ``computed``, a label, a signature, a declared profile, and a
rule of one of four forms. Stage d1 carried form 1 for ``SAME`` alone; stage d2 builds forms 1
to 3, with their direction, and reserves the representation of form 4 (the chain, computed in
stage d6).

- Form 1, partners related: ``SAME.PAIRFL.k(x, y)`` holds when ``x`` and ``y`` have a common
  partner on the functional pair fluent ``PAIRFL.k`` (the relation between the partners is
  identity, written ``null``); ``PARTNERS.PAIRFL.k.R(x, y)`` when the partner of ``x`` stands in
  the static relation ``R`` to the partner of ``y``.
- Form 2, partner with a feature: ``SOME.PAIRFL.k.WITH.F(x)`` holds when some partner ``z`` of
  ``x`` (forward: ``(x, z)``) has the static feature ``F``; ``SOMEOF.PAIRFL.k.WITH.F(x)`` reads
  backward (``(z, x)``).
- Form 3, partner related to another: ``VIA.PAIRFL.k.R(x, y)`` holds when some partner ``z`` of
  ``x`` (forward) stands in ``R`` to ``y``; ``VIAOF.PAIRFL.k.R(x, y)`` reads backward.
- Form 4, the chain (stage d6, WM.81): ``CHAIN.PAIRFL.k(x, y)`` holds when one or more pairs of
  the acyclic pair fluent ``PAIRFL.k`` lead from ``x`` to ``y`` (the transitive closure). It is
  declared for every acyclic pair fluent, asymmetric, and read by the compiled literal ``NOT
  CHAIN.PAIRFL.k(y, x)`` of every add on the pair fluent (origin ``acyclic``).

The static relations of forms 1 and 3 (``StaticRelation``) are between individuals of one sort:
in stage d2 the comparisons ``LOWER.<scalar>`` and ``HIGHER.<scalar>``, the existing ``GREATER``
read one way or the other on a scalar of that sort (strict, as ``GREATER`` is: two equal values
give false both ways); ``PLACERELATION.ADJACENT`` (stage d4) is symmetric.
The feature of form 2 is a static Boolean feature (a property or a part, free or derived) of the
partner's sort.

A computed fact's label fixes everything about it (WM.95): its form, its pair fluent, its
direction, and its relation or feature, and from those its signature and its declared profile
(``fact_from_label``). The runtime computes the facts in ``derive`` and in the pair literals of
preconditions and conditions, from the pair matrices and the static facts; the brute-force
evaluator computes them from the pair sets directly.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from semantic_world.world.errors import WorldError
from semantic_world.world.pair_fluents import SYMMETRIES, PairFluent
from semantic_world.world.sorts import SIGNATURE_KEY

COMPUTED_KIND = "computed"
PARTNERS_RELATED = "partners_related"
"""Form 1: partners related. ``SAME.PAIRFL.k`` when the relation is ``null`` (the partners are
one individual), ``PARTNERS.PAIRFL.k.R`` when it is a static relation ``R``."""
PARTNER_WITH = "partner_with"
"""Form 2: a partner with a static feature, ``SOME.PAIRFL.k.WITH.F`` (forward) or
``SOMEOF.PAIRFL.k.WITH.F`` (backward)."""
PARTNER_RELATED_TO = "partner_related_to"
"""Form 3: a partner related to another individual, ``VIA.PAIRFL.k.R`` (forward) or
``VIAOF.PAIRFL.k.R`` (backward)."""
CHAIN = "chain"
"""Form 4: the chain, ``CHAIN.PAIRFL.k``, the transitive closure of an acyclic pair fluent; its
representation was reserved in stage d2 and its computation is stage d6's."""
FORMS = (PARTNERS_RELATED, PARTNER_WITH, PARTNER_RELATED_TO, CHAIN)
BUILT_FORMS = (PARTNERS_RELATED, PARTNER_WITH, PARTNER_RELATED_TO)
"""The forms the form draw of stage d2 picks among. The chain (stage d6) is computed by the
runtime and comes from the compiled literals of the acyclic pair fluents, from event files, and,
since stage d7a (WM.156), from the ``chain`` kind of ``pair_fluents.literal_kinds`` and the quota
``pair_fluents.chain_rules`` (stage d7b, WM.163), which draw from ``world:acyclic``'s parts, not
from the form draw."""
FORWARD = "forward"
BACKWARD = "backward"
DIRECTIONS = (FORWARD, BACKWARD)

SAME_PREFIX = "SAME."
PARTNERS_PREFIX = "PARTNERS."
SOME_PREFIX = "SOME."
SOMEOF_PREFIX = "SOMEOF."
WITH_INFIX = ".WITH."
VIA_PREFIX = "VIA."
VIAOF_PREFIX = "VIAOF."
CHAIN_PREFIX = "CHAIN."

# Static relations ----------------------------------------------------------------------------

LOWER = "LOWER"
HIGHER = "HIGHER"
ADJACENT = "PLACERELATION.ADJACENT"
"""The adjacency relation of stage d4 (WM.83, WM.98): two different places whose coordinates all
differ by less than the world's distance. Symmetric; the first symmetric relation (WM.112). A
world has it when ``places.space`` is set: the sort table that ``parse_relation`` reads then
lists it under its own label with the sort of its arguments."""
ADJACENT_KIND = "adjacent"
COMPARISON_RELATIONS = (LOWER, HIGHER)

_LABEL = re.compile(r"^[A-Z]+(?:\.(?:[A-Z]+|\d+))*$")
_PAIR_FLUENT = re.compile(r"^PAIRFL\.\d+$")


@dataclass(frozen=True)
class StaticRelation:
    """A static relation between two individuals of one sort, as forms 1 and 3 read it."""

    label: str
    sort: str
    """The sort of both arguments."""
    symmetry: str
    kind: str
    """``lower`` or ``higher`` (a comparison on a scalar), ``adjacent`` (stage d4)."""
    scalar: str | None = None
    """The scalar a comparison reads."""

    @property
    def symmetric(self) -> bool:
        return self.symmetry == "symmetric"

    @property
    def adjacent(self) -> bool:
        return self.kind == ADJACENT_KIND

    def matrix(self, values: np.ndarray, distance: float | None = None) -> np.ndarray:
        """The relation over the individuals of its sort as a Boolean matrix, ``R[z1, z2]``,
        from the scalar's column over those individuals: ``LOWER`` when ``z1``'s value is
        strictly below ``z2``'s, ``HIGHER`` when it is strictly above; for ``ADJACENT`` (stage
        d4) from the coordinates, ``(places, dimensions)``, and the distance."""
        if self.adjacent:
            from semantic_world.world.space import adjacency_matrix

            if distance is None:
                raise WorldError(f"the relation {self.label} needs the world's distance")
            return adjacency_matrix(np.asarray(values, dtype=float), distance)
        column = np.asarray(values, dtype=float).reshape(-1)
        if self.kind == "lower":
            return column[:, None] < column[None, :]
        if self.kind == "higher":
            return column[:, None] > column[None, :]
        raise WorldError(f"the relation {self.label} is not computed in this stage")

    def holds(self, first: float, second: float) -> bool:
        """A comparison between two values of the scalar."""
        if self.kind == "lower":
            return first < second
        if self.kind == "higher":
            return first > second
        raise WorldError(f"the relation {self.label} is not a comparison of two values")


def relation_symmetric(label: str) -> bool:
    """Whether a static relation's label names a symmetric relation (stage d4, WM.112): the
    comparisons are asymmetric, ``PLACERELATION.ADJACENT`` symmetric. Read from the label, so
    that a literal's key can be formed without the world's sort table."""
    return label == ADJACENT


def parse_relation(label: str, scalar_sorts: Mapping[str, str]) -> StaticRelation:
    """The static relation a label names: ``LOWER.<scalar>`` or ``HIGHER.<scalar>`` on a scalar
    of ``scalar_sorts`` (a scalar's label to the sort of its argument), or
    ``PLACERELATION.ADJACENT`` (stage d4) when the table lists it under its own label with the
    sort of its arguments (a world with ``places.space``); anything else is not a relation."""
    if label == ADJACENT:
        sort = scalar_sorts.get(ADJACENT)
        if sort is None:
            raise WorldError(
                f"the relation {label} is not in this world: it has no coordinates "
                f"(places.space is null)"
            )
        return StaticRelation(label, sort, "symmetric", ADJACENT_KIND)
    head, _, scalar = label.partition(".")
    if head in COMPARISON_RELATIONS and scalar:
        sort = scalar_sorts.get(scalar)
        if sort is None:
            raise WorldError(
                f"the relation {label} compares on {scalar}, which is not a scalar of the world"
            )
        return StaticRelation(label, sort, "asymmetric", head.lower(), scalar)
    raise WorldError(
        f"{label} is not a static relation: the relations are LOWER.<scalar>, "
        f"HIGHER.<scalar>, and PLACERELATION.ADJACENT"
    )


# Computed facts ------------------------------------------------------------------------------


@dataclass(frozen=True)
class ParsedLabel:
    """A computed fact's label taken apart: its form, its pair fluent, its direction (forms 2
    and 3), and its relation (forms 1 and 3; None for ``SAME``) or feature (form 2)."""

    form: str
    pair_fluent: str
    direction: str | None = None
    relation: str | None = None
    feature: str | None = None

    @property
    def same(self) -> bool:
        return self.form == PARTNERS_RELATED and self.relation is None


def parse_label(label: str) -> ParsedLabel | None:
    """Take a computed fact's label apart, or None for a label of another shape (a pair fluent's
    own label, ``SOME.PAIRFL.k`` without ``WITH``, a feature)."""
    for prefix, form, direction in (
        (SAME_PREFIX, PARTNERS_RELATED, None),
        (PARTNERS_PREFIX, PARTNERS_RELATED, None),
        (SOME_PREFIX, PARTNER_WITH, FORWARD),
        (SOMEOF_PREFIX, PARTNER_WITH, BACKWARD),
        (VIA_PREFIX, PARTNER_RELATED_TO, FORWARD),
        (VIAOF_PREFIX, PARTNER_RELATED_TO, BACKWARD),
        (CHAIN_PREFIX, CHAIN, None),
    ):
        if not label.startswith(prefix):
            continue
        rest = label[len(prefix) :]
        match = re.match(r"^(PAIRFL\.\d+)(.*)$", rest)
        if match is None:
            return None
        pair_fluent, tail = match.group(1), match.group(2)
        if prefix in (SAME_PREFIX, CHAIN_PREFIX):
            return ParsedLabel(form, pair_fluent) if not tail else None
        if prefix in (SOME_PREFIX, SOMEOF_PREFIX):
            if not tail.startswith(WITH_INFIX):
                return None
            feature = tail[len(WITH_INFIX) :]
            return ParsedLabel(form, pair_fluent, direction, None, feature) if feature else None
        if not tail.startswith(".") or len(tail) < 2:
            return None
        return ParsedLabel(form, pair_fluent, direction, tail[1:])
    return None


def is_computed_label(label: str) -> bool:
    return parse_label(label) is not None


@dataclass(frozen=True)
class ComputedFact:
    """One computed fact as ``definition.json`` declares it."""

    label: str
    signature: tuple[str, ...]
    symmetry: str | None
    """The declared symmetry of a two-argument fact; None for a one-argument fact (form 2)."""
    functional: bool
    total: bool
    form: str
    pair_fluent: str
    """The pair fluent the rule reads."""
    relation: str | None = None
    """Forms 1 and 3: the static relation, or None for identity (``SAME``)."""
    direction: str | None = None
    """Forms 2 and 3: ``forward`` (the row of the first argument) or ``backward`` (its column);
    None for forms 1 and 4."""
    feature: str | None = None
    """Form 2: the static feature the partner has."""

    def __post_init__(self) -> None:
        if self.form not in FORMS:
            raise WorldError(f"{self.label}: unknown form {self.form!r} of a computed fact")
        if self.symmetry is not None and self.symmetry not in SYMMETRIES:
            raise WorldError(f"{self.label}: unknown symmetry {self.symmetry!r}")
        object.__setattr__(self, "signature", tuple(self.signature))
        if self.form == PARTNER_WITH:
            if len(self.signature) != 1:
                raise WorldError(f"{self.label}: a computed fact of form 2 has one argument")
            if self.symmetry is not None:
                raise WorldError(f"{self.label}: a one-argument fact declares no symmetry")
            if self.direction not in DIRECTIONS or self.feature is None:
                raise WorldError(f"{self.label}: form 2 names a direction and a feature")
            if self.relation is not None:
                raise WorldError(f"{self.label}: form 2 reads no relation")
        else:
            if len(self.signature) != 2:
                raise WorldError(f"{self.label}: a computed fact of this form has two arguments")
            if self.symmetry is None:
                raise WorldError(f"{self.label}: a two-argument fact declares its symmetry")
            if self.feature is not None:
                raise WorldError(f"{self.label}: only form 2 reads a feature")
            if self.form == PARTNER_RELATED_TO and (
                self.direction not in DIRECTIONS or self.relation is None
            ):
                raise WorldError(f"{self.label}: form 3 names a direction and a relation")
            if self.form in (PARTNERS_RELATED, CHAIN) and self.direction is not None:
                raise WorldError(f"{self.label}: forms 1 and 4 have no direction")
            if self.form == CHAIN and self.relation is not None:
                raise WorldError(f"{self.label}: the chain reads no relation")

    @property
    def symmetric(self) -> bool:
        return self.symmetry == "symmetric"

    @property
    def same(self) -> bool:
        """``SAME.PAIRFL.k``: form 1 with identity as the relation."""
        return self.form == PARTNERS_RELATED and self.relation is None

    @property
    def arity(self) -> int:
        return len(self.signature)

    @property
    def forward(self) -> bool:
        """Whether the fact reads the row of its first argument (every form but a backward form
        2 or 3, which read the column)."""
        return self.direction != BACKWARD

    @property
    def read_position(self) -> int:
        """Which argument of the pair fluent the fact's first argument fills: the first (its
        row is read) or, backward, the second (its column is read)."""
        return 0 if self.forward else 1

    @property
    def partner_position(self) -> int:
        return 1 - self.read_position

    def symbol_record(self) -> dict[str, Any]:
        """The symbol of ``definition.json``. The rule's keys are the form's: ``relation`` for
        forms 1 and 3, ``direction`` for forms 2 and 3, ``feature`` for form 2, so that a
        ``SAME`` record is written as stage d1 wrote it."""
        rule: dict[str, Any] = {"form": self.form, "pair_fluent": self.pair_fluent}
        if self.form in (PARTNERS_RELATED, PARTNER_RELATED_TO):
            rule["relation"] = self.relation
        if self.form in (PARTNER_WITH, PARTNER_RELATED_TO):
            rule["direction"] = self.direction
        if self.form == PARTNER_WITH:
            rule["feature"] = self.feature
        return {
            "label": self.label,
            "kind": COMPUTED_KIND,
            "derived": True,
            "fluent": True,
            "arity": len(self.signature),
            SIGNATURE_KEY: list(self.signature),
            "symmetry": self.symmetry,
            "functional": self.functional,
            "total": self.total,
            "rule": rule,
        }

    @classmethod
    def from_record(cls, data: Mapping[str, Any]) -> ComputedFact:
        rule = data["rule"]
        relation = rule.get("relation")
        direction = rule.get("direction")
        feature = rule.get("feature")
        symmetry = data["symmetry"]
        return cls(
            str(data["label"]),
            tuple(str(s) for s in data[SIGNATURE_KEY]),
            None if symmetry is None else str(symmetry),
            bool(data["functional"]),
            bool(data["total"]),
            str(rule["form"]),
            str(rule["pair_fluent"]),
            None if relation is None else str(relation),
            None if direction is None else str(direction),
            None if feature is None else str(feature),
        )


def same_label(pair_fluent: str) -> str:
    return f"{SAME_PREFIX}{pair_fluent}"


def partners_label(pair_fluent: str, relation: str) -> str:
    return f"{PARTNERS_PREFIX}{pair_fluent}.{relation}"


def with_label(pair_fluent: str, direction: str, feature: str) -> str:
    prefix = SOME_PREFIX if direction == FORWARD else SOMEOF_PREFIX
    return f"{prefix}{pair_fluent}{WITH_INFIX}{feature}"


def via_label(pair_fluent: str, direction: str, relation: str) -> str:
    prefix = VIA_PREFIX if direction == FORWARD else VIAOF_PREFIX
    return f"{prefix}{pair_fluent}.{relation}"


def chain_label(pair_fluent: str) -> str:
    return f"{CHAIN_PREFIX}{pair_fluent}"


def chain_fact(fluent: PairFluent) -> ComputedFact:
    """The declaration of ``CHAIN.PAIRFL.k`` for an acyclic pair fluent (stage d6, WM.81): two
    arguments of the pair fluent's sort, asymmetric (a chain each way would be a loop), neither
    functional nor total."""
    if not fluent.acyclic:
        raise WorldError(
            f"{chain_label(fluent.label)} needs an acyclic pair fluent, and {fluent.label} is not"
        )
    assert fluent.signature is not None
    first = fluent.signature[0]
    return ComputedFact(
        chain_label(fluent.label), (first, first), "asymmetric", False, False, CHAIN, fluent.label
    )


def same_fact(fluent: PairFluent) -> ComputedFact:
    """The declaration of ``SAME.PAIRFL.k`` for a functional pair fluent: two arguments of the
    pair fluent's first sort, symmetric, neither functional nor total."""
    if not fluent.functional:
        raise WorldError(f"SAME needs a functional pair fluent, and {fluent.label} is not")
    assert fluent.signature is not None
    first = fluent.signature[0]
    return ComputedFact(
        same_label(fluent.label),
        (first, first),
        "symmetric",
        False,
        False,
        PARTNERS_RELATED,
        fluent.label,
        None,
    )


def partners_fact(fluent: PairFluent, relation: StaticRelation) -> ComputedFact:
    """``PARTNERS.PAIRFL.k.R``: the partner of ``x`` stands in ``R`` to the partner of ``y``.
    The pair fluent is functional (each has one partner), the relation is over the partners'
    sort, and the fact's symmetry is the relation's (asymmetric for a comparison: the two
    partners cannot each be lower than the other)."""
    assert fluent.signature is not None
    if not fluent.functional:
        raise WorldError(f"PARTNERS needs a functional pair fluent, and {fluent.label} is not")
    if relation.sort != fluent.signature[1]:
        raise WorldError(
            f"{partners_label(fluent.label, relation.label)}: the relation {relation.label} is "
            f"between {relation.sort}s, and the partners on {fluent.label} are "
            f"{fluent.signature[1]}s"
        )
    first = fluent.signature[0]
    return ComputedFact(
        partners_label(fluent.label, relation.label),
        (first, first),
        relation.symmetry,
        False,
        False,
        PARTNERS_RELATED,
        fluent.label,
        relation.label,
    )


def with_fact(fluent: PairFluent, direction: str, feature: str, feature_sort: str) -> ComputedFact:
    """``SOME.PAIRFL.k.WITH.F`` (forward) or ``SOMEOF.PAIRFL.k.WITH.F`` (backward): the fact
    is said of the argument whose row (or column) is read, and the feature is one of the
    partner's sort."""
    assert fluent.signature is not None
    if direction not in DIRECTIONS:
        raise WorldError(f"unknown direction {direction!r} of a computed fact")
    read = 0 if direction == FORWARD else 1
    partner_sort = fluent.signature[1 - read]
    label = with_label(fluent.label, direction, feature)
    if feature_sort != partner_sort:
        raise WorldError(
            f"{label}: the feature {feature} is a feature of {an(feature_sort)}, and the "
            f"partners read on {fluent.label} are {partner_sort}s"
        )
    if direction == FORWARD and fluent.total:
        pass  # every entity is somewhere: SOME.PAIRFL.loc.WITH.F asks whether its place has F
    return ComputedFact(
        label,
        (fluent.signature[read],),
        None,
        False,
        False,
        PARTNER_WITH,
        fluent.label,
        None,
        direction,
        feature,
    )


def via_fact(fluent: PairFluent, direction: str, relation: StaticRelation) -> ComputedFact:
    """``VIA.PAIRFL.k.R`` (forward) or ``VIAOF.PAIRFL.k.R`` (backward): some partner of the
    first argument stands in ``R`` to the second. The relation is over the partners' sort, so
    the second argument is of that sort too; the fact is general."""
    assert fluent.signature is not None
    if direction not in DIRECTIONS:
        raise WorldError(f"unknown direction {direction!r} of a computed fact")
    read = 0 if direction == FORWARD else 1
    partner_sort = fluent.signature[1 - read]
    label = via_label(fluent.label, direction, relation.label)
    if relation.sort != partner_sort:
        raise WorldError(
            f"{label}: the relation {relation.label} is between {relation.sort}s, and the "
            f"partners read on {fluent.label} are {partner_sort}s"
        )
    return ComputedFact(
        label,
        (fluent.signature[read], relation.sort),
        "general",
        False,
        False,
        PARTNER_RELATED_TO,
        fluent.label,
        relation.label,
        direction,
        None,
    )


def an(sort: str) -> str:
    return f"{'an' if sort[0] in 'aeiou' else 'a'} {sort}"


def fact_from_label(
    label: str,
    pair_fluents: Mapping[str, PairFluent],
    scalar_sorts: Mapping[str, str],
    feature_sorts: Mapping[str, str],
) -> ComputedFact:
    """The computed fact a label declares, checked against the world: ``pair_fluents`` maps
    the pair fluents' labels to them, ``scalar_sorts`` each scalar's label to its argument's
    sort, ``feature_sorts`` each static Boolean feature's label to its sort. Raises
    :class:`WorldError` for a label that is not a computed fact's, that reads an unknown pair
    fluent, relation, or feature, or whose parts do not fit by the sorts; and for a chain on a
    pair fluent that is not acyclic (stage d6)."""
    parsed = parse_label(label)
    if parsed is None:
        raise WorldError(
            f"{label} is not a computed fact: the labels are SAME.PAIRFL.k, "
            f"PARTNERS.PAIRFL.k.R, SOME.PAIRFL.k.WITH.F, SOMEOF.PAIRFL.k.WITH.F, "
            f"VIA.PAIRFL.k.R, VIAOF.PAIRFL.k.R, and CHAIN.PAIRFL.k"
        )
    if parsed.pair_fluent not in pair_fluents:
        raise WorldError(f"{label} reads {parsed.pair_fluent}, which is not a pair fluent")
    fluent = pair_fluents[parsed.pair_fluent]
    if parsed.form == CHAIN:
        return chain_fact(fluent)
    if parsed.form == PARTNERS_RELATED:
        if parsed.relation is None:
            return same_fact(fluent)
        return partners_fact(fluent, parse_relation(parsed.relation, scalar_sorts))
    assert parsed.direction is not None
    if parsed.form == PARTNER_WITH:
        assert parsed.feature is not None
        sort = feature_sorts.get(parsed.feature)
        if sort is None:
            raise WorldError(
                f"{label} reads {parsed.feature}, which is not a static feature of the world"
            )
        return with_fact(fluent, parsed.direction, parsed.feature, sort)
    assert parsed.relation is not None
    return via_fact(fluent, parsed.direction, parse_relation(parsed.relation, scalar_sorts))


def same_facts(fluents: Iterable[PairFluent]) -> list[ComputedFact]:
    """``SAME`` on every functional pair fluent, in pair-fluent order."""
    return [same_fact(f) for f in fluents if f.functional]


def chain_facts(fluents: Iterable[PairFluent]) -> list[ComputedFact]:
    """``CHAIN`` on every acyclic pair fluent (stage d6), in pair-fluent order."""
    return [chain_fact(f) for f in fluents if f.acyclic]


FORM_ORDER = {form: i for i, form in enumerate(FORMS)}


def fact_order(fact: ComputedFact, pair_order: Mapping[str, int]) -> tuple:
    """The order of the computed facts among the symbols: by pair fluent, then by form (``SAME``
    before ``PARTNERS``), then forward before backward, then by relation or feature label (a
    natural order on the dotted numbers)."""
    return (
        pair_order.get(fact.pair_fluent, len(pair_order)),
        FORM_ORDER[fact.form],
        0 if fact.relation is None and fact.form == PARTNERS_RELATED else 1,
        0 if fact.forward else 1,
        _natural(fact.relation or fact.feature or ""),
    )


def _natural(label: str) -> tuple:
    return tuple(int(part) if part.isdigit() else part for part in label.split("."))


def declared_facts(
    pair_fluents: Iterable[PairFluent], others: Iterable[ComputedFact]
) -> list[ComputedFact]:
    """The computed facts a definition declares, in symbol order: ``SAME`` on every functional
    pair fluent (stage d1) and ``CHAIN`` on every acyclic one (stage d6), then every other fact
    given (the facts the rules, the preconditions, the conditions, and an event file's
    ``computed`` block read), each once."""
    fluents = list(pair_fluents)
    pair_order = {f.label: i for i, f in enumerate(fluents)}
    found: dict[str, ComputedFact] = {f.label: f for f in same_facts(fluents)}
    found.update({f.label: f for f in chain_facts(fluents)})
    for fact in others:
        if fact.label in found:
            if found[fact.label] != fact:
                raise WorldError(f"the computed fact {fact.label} is declared two ways")
            continue
        found[fact.label] = fact
    return sorted(found.values(), key=lambda f: fact_order(f, pair_order))


__all__ = [
    "ADJACENT",
    "ADJACENT_KIND",
    "relation_symmetric",
    "BACKWARD",
    "BUILT_FORMS",
    "CHAIN",
    "COMPUTED_KIND",
    "DIRECTIONS",
    "FORMS",
    "FORWARD",
    "PARTNERS_RELATED",
    "PARTNER_RELATED_TO",
    "PARTNER_WITH",
    "SAME_PREFIX",
    "ComputedFact",
    "ParsedLabel",
    "StaticRelation",
    "chain_fact",
    "chain_facts",
    "chain_label",
    "declared_facts",
    "fact_from_label",
    "fact_order",
    "is_computed_label",
    "parse_label",
    "parse_relation",
    "partners_fact",
    "partners_label",
    "same_fact",
    "same_facts",
    "same_label",
    "via_fact",
    "via_label",
    "with_fact",
    "with_label",
]
