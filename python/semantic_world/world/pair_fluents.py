"""Pair fluents between entities (stage c2a of ``docs/specs/WORLD_PHASE_C.md``, "Pair fluents").

A pair fluent ``PAIRFL.<n>`` is a Boolean fluent of two arguments, stored as the set of ordered
pairs for which it holds at a time point. Its profile is its symmetry (``symmetric``: ``(x, y)``
holds exactly when ``(y, x)`` holds; ``asymmetric``: never both; ``general``: no constraint)
and whether it is ``functional`` (at most one pair in each row, and for a symmetric functional
pair fluent at most one partner in each row and each column). Every pair fluent is irreflexive.
A pair fluent between entities is never total (WM.38); the total functional profile is the
location fluents' alone, toward places (stage c3a): a location fluent is ``general``,
functional, and total, its targets are the places, its initial pairs are the entities' initial
places drawn with the habitat weights (``locations.py``), and it carries no initial rate.

Since stage c2b the world draws ``pair_fluents.count`` pair fluents between entities from
``world:pair_fluents``, in label order: each one's symmetry from ``pair_fluents.symmetry``,
whether it is functional at ``pair_fluents.functional_rate``, and its initial rate uniformly
from ``pair_fluents.initial_rates``. An override ``pair_fluents.fluents.PAIRFL.<n>`` or an event
file's ``pair_fluents`` entry replaces the drawn values of that pair fluent after the draws are
made, so that no other pair fluent's draws shift (as ``fluents.py`` draws an overridden Boolean
fluent's rate before replacing it); an event file's entries must be among ``PAIRFL.1`` to
``PAIRFL.<count>``. The initial pairs are drawn from ``world:pair_initial`` at each pair
fluent's initial rate, respecting the profile ("Initial pairs between entities"): a symmetric
pair fluent draws each unordered pair at the rate and writes both directions; an asymmetric one
draws each unordered pair at the rate and then one direction; a general one draws each ordered
pair at the rate; a functional one gives each entity, at the rate, one partner drawn uniformly
among the entities that still keep the profile. The pairs are written to ``initial_pairs.csv``,
one ordered pair per row (both directions of a symmetric pair).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import polars as pl

from semantic_world.taxonomy.config import ConfigError
from semantic_world.taxonomy.rules import _draw
from semantic_world.world.dynamics import CARRY_ROLES, COMPUTED_VIA, TARGET_ROLE
from semantic_world.world.errors import WorldError
from semantic_world.world.sorts import ENTITY_SORT, PLACE_SORT, SIGNATURE_KEY

PAIR_PREFIX = "PAIRFL"
PAIR_FLUENT_KIND = "pair_fluent"
"""The symbol kind of a pair fluent in ``definition.json``."""
SYMMETRIES = ("symmetric", "asymmetric", "general")
CARRY_ALWAYS = "always"
CARRY_CONDITIONAL = "conditional"
CARRY_NEVER = "never"
CARRY_MODES = (CARRY_ALWAYS, CARRY_NEVER, CARRY_CONDITIONAL)
"""The carry modes of a scoped pair fluent (stage d3b, WM.85): ``always`` (the carrier's move
takes the carried along, and the carried cannot move by itself), ``never`` (the pair ends by
scope when either side moves), and ``conditional`` (the carried comes along when the pair
fluent's condition holds over the two, and the pair ends otherwise). ``never`` is the mode of
every scoped pair fluent without a ``carry`` key, so that a world without carrying writes its
pair fluents as stage d3a did."""
CARRIERS = ("first", "second")
CARRY_KEY = "carry"
ATTACHMENT_KEY = "attachment"
ACYCLIC_KEY = "acyclic"
"""The key of the acyclic profile in a pair fluent's symbol record (stage d6), written only
when true."""
"""The key of the symbol record that marks the attachment pair fluent (stage d5b, WM.84),
written only when true."""
"""The key of the carry mode in a pair fluent's symbol record: ``{"mode": ..., "carrier": ...}``,
with the ``condition`` of a conditional one; written only for a carrying pair fluent."""
INITIAL_PAIRS_FILE = "initial_pairs.csv"
INITIAL_PAIRS_COLUMNS = ("pair_fluent", "first", "second")
"""The columns of ``initial_pairs.csv``: the pair fluent's label, and the labels of the first
and the second argument of one ordered pair that holds at ``TIME.1``."""


def pair_label(index: int) -> str:
    return f"{PAIR_PREFIX}.{index}"


def is_pair_label(label: str) -> bool:
    prefix, _, number = label.partition(".")
    return prefix == PAIR_PREFIX and number.isdigit()


def attachment_problem(fluent: PairFluent) -> str | None:
    """Why a pair fluent cannot be the attachment pair fluent (stage d5b, WM.84), or None: it
    is between entities, asymmetric, functional, and carries always with the second argument,
    the host, as the carrier. The scope, which the links hold, is checked by ``check_carry``."""
    if fluent.total or (fluent.signature is not None and fluent.signature[1] == PLACE_SORT):
        return "is a location fluent; the attachment pair fluent is between entities"
    if fluent.symmetry != "asymmetric":
        return f"is {fluent.symmetry}, not asymmetric"
    if not fluent.functional:
        return "is not functional; a component is attached to at most one host"
    if fluent.carry != CARRY_ALWAYS:
        return f"carries {fluent.carry_mode}, not always"
    if fluent.carrier != "second":
        return f"has the carrier {fluent.carrier!r}; the host, the second argument, carries"
    return None


@dataclass(frozen=True)
class PairFluent:
    """One pair fluent between entities and its profile."""

    label: str
    index: int
    symmetry: str
    functional: bool
    initial_rate: float | None
    """The rate the initial pairs were drawn at; None for a location fluent, whose initial
    pairs are the habitats."""
    total: bool = False
    """Always False for a pair fluent between entities; a location fluent (stage c3a) is total:
    general, functional, and total, from entities to places."""
    signature: tuple[str, str] | None = None
    """The sorts of the two arguments (stage d1, ``sorts.py``): ``(entity, entity)`` for a pair
    fluent between entities, ``(entity, place)`` for a location fluent. Filled from ``total``
    when not given; read from the symbol record when loaded."""
    backward_functional: bool = False
    """At most one pair in each column (stage d2, WM.80): each individual is the second
    argument of at most one pair. Never declared on a symmetric pair fluent, whose columns are
    its rows (``functional`` says it), nor on a location fluent (a place holds any number).
    Compiled like ``functional``: an add of ``PAIRFL.k(x, y)`` gains ``NOT SOMEOF.PAIRFL.k(y)``
    with the origin ``profile``."""
    carry: str | None = None
    """The carry mode of a carrying pair fluent (stage d3b, WM.85): ``always`` or
    ``conditional``; None for a pair fluent that carries never (every scoped pair fluent
    without a mode, and every unscoped one). A carrying pair fluent is between entities, not
    symmetric, and scoped to a location fluent (the generator and the loader check the scope,
    which the links hold)."""
    carrier: str | None = None
    """Which argument carries: ``first`` (the first argument carries the second, as in "the owl
    holds the mouse"; the pair fluent is backward functional, so that a carried entity has one
    carrier) or ``second`` (the second carries the first, as in "the blade is attached to the
    stick"; the pair fluent is functional). None for a pair fluent that carries never."""
    carry_condition: tuple[Any, ...] | None = None
    """The condition of conditional carrying: a tuple of condition literals over the roles
    ``carrier`` and ``carried`` (``carried.PROPERTY.3 AND NOT carrier.BOOLFL.1``, or a computed
    literal of stage d2 over them), under which the carried comes along; None for the other
    modes, and for a conditional pair fluent whose condition is not drawn yet (the generator
    draws it from ``world:carry`` once every effect of the world is known)."""
    attachment: bool = False
    """Whether this is the attachment pair fluent (stage d5b, WM.84): ``PAIRFL.k(component,
    host)``, one of the pair fluents between entities, asymmetric, functional (a component is
    attached to at most one host), scoped to a location fluent, and carried always with the
    host, the second argument, as the carrier. At most one pair fluent of a world is the
    attachment pair fluent: the quota ``parts.attachment`` makes one from ``world:part_quota``,
    or an event file marks one (``attachment: true``). Written to the symbol record only when
    true, so that the record of every other pair fluent is the record stage d3b wrote."""
    acyclic: bool = False
    """Whether no chain of pairs may lead from an entity back to itself (stage d6, WM.81): the
    declared acyclic profile, drawn at ``pair_fluents.acyclic_share`` from ``world:acyclic``
    over the pair fluents between entities that are not symmetric, or given by an event file's
    ``acyclic: true``; every carrying pair fluent is acyclic, the attachment included (set here
    when the carry mode is). An acyclic pair fluent has its chain fact ``CHAIN.PAIRFL.k``, and
    an add of ``PAIRFL.k(x, y)`` gains the compiled literal ``NOT CHAIN.PAIRFL.k(y, x)``
    (origin ``acyclic``). Never on a symmetric pair fluent (a pair and its reverse are a loop)
    nor on a location fluent. Written to the symbol record only when true."""

    def __post_init__(self) -> None:
        if self.attachment:
            problem = attachment_problem(self)
            if problem is not None:
                raise WorldError(f"{self.label}: the attachment pair fluent {problem}")
        if self.symmetry not in SYMMETRIES:
            raise WorldError(f"{self.label}: unknown symmetry {self.symmetry!r}")
        if self.carry is not None:
            # stage d6: a carrying pair fluent is acyclic (WM.85), whatever the draw said
            object.__setattr__(self, "acyclic", True)
            if self.carry not in (CARRY_ALWAYS, CARRY_CONDITIONAL):
                raise WorldError(
                    f"{self.label}: unknown carry mode {self.carry!r}; a carrying pair fluent is "
                    f"{CARRY_ALWAYS} or {CARRY_CONDITIONAL}, and {CARRY_NEVER} is written as no "
                    f"mode"
                )
            if self.carrier not in CARRIERS:
                raise WorldError(
                    f"{self.label}: a carrying pair fluent names its carrier, first or second, "
                    f"not {self.carrier!r}"
                )
            if self.symmetric:
                raise WorldError(
                    f"{self.label}: a symmetric pair fluent cannot carry (neither side is the "
                    f"carrier)"
                )
            if self.total:
                raise WorldError(f"{self.label}: a location fluent cannot carry")
            if self.carrier == "second" and not self.functional:
                raise WorldError(
                    f"{self.label}: the second argument carries, so the pair fluent is "
                    f"functional (a carried entity has at most one carrier)"
                )
            if self.carrier == "first" and not self.backward_functional:
                raise WorldError(
                    f"{self.label}: the first argument carries, so the pair fluent is backward "
                    f"functional (a carried entity has at most one carrier)"
                )
            if self.carry == CARRY_ALWAYS and self.carry_condition is not None:
                raise WorldError(f"{self.label}: carrying always has no condition")
            if self.carry_condition is not None and not self.carry_condition:
                raise WorldError(f"{self.label}: a carry condition has at least one literal")
            for literal in self.carry_condition or ():
                roles = {literal.role, getattr(literal, "second", None)} - {None}
                # a direction literal of stage d4 (VIA.PAIRFL.loc.R(carrier, target)) reads
                # the move's target too
                allowed = set(CARRY_ROLES)
                if getattr(literal, "kind", None) == COMPUTED_VIA:
                    allowed.add(TARGET_ROLE)
                if not roles <= allowed:
                    raise WorldError(
                        f"{self.label}: the carry condition literal {literal.text} names a role "
                        f"that is not carrier or carried"
                        + (
                            " (or the target of a direction literal)"
                            if TARGET_ROLE in roles
                            else ""
                        )
                    )
        elif self.carrier is not None or self.carry_condition is not None:
            raise WorldError(f"{self.label}: a carrier or a carry condition without a carry mode")
        if self.signature is None:
            object.__setattr__(
                self, "signature", (ENTITY_SORT, PLACE_SORT if self.total else ENTITY_SORT)
            )
        elif len(self.signature) != 2:
            raise WorldError(f"{self.label}: a pair fluent's signature names two sorts")
        else:
            object.__setattr__(self, "signature", tuple(self.signature))
        if self.total != (self.signature[1] != self.signature[0]):
            # in phase (c) a pair fluent is total exactly when it goes toward places (WM.38)
            raise WorldError(
                f"{self.label}: the profile says total={self.total}, but the signature "
                f"{list(self.signature)} says "
                + (
                    "toward another sort"
                    if self.signature[1] != self.signature[0]
                    else "between individuals of one sort"
                )
            )
        if self.backward_functional and self.symmetric:
            raise WorldError(
                f"{self.label}: a symmetric pair fluent is backward functional exactly when it "
                f"is functional (its columns are its rows); say functional"
            )
        if self.acyclic and self.symmetric:
            raise WorldError(
                f"{self.label}: a symmetric pair fluent is never acyclic (a pair and its reverse "
                f"are a loop)"
            )
        if self.acyclic and self.total:
            raise WorldError(f"{self.label}: a location fluent is never acyclic")
        if self.total:
            if self.symmetry != "general" or not self.functional:
                raise WorldError(
                    f"{self.label}: a total pair fluent (a location fluent) is general and "
                    f"functional"
                )
            if self.backward_functional:
                raise WorldError(f"{self.label}: a location fluent is never backward functional")
            if self.initial_rate is not None:
                raise WorldError(f"{self.label}: a location fluent carries no initial rate")
        elif self.initial_rate is None or not 0.0 <= self.initial_rate <= 1.0:
            raise WorldError(f"{self.label}: the initial rate is not between 0 and 1")

    @property
    def symmetric(self) -> bool:
        return self.symmetry == "symmetric"

    @property
    def asymmetric(self) -> bool:
        return self.symmetry == "asymmetric"

    @property
    def location(self) -> bool:
        """A location fluent (stage c3a): from entities to places, by its signature (stage d1);
        in phase (c) exactly the total pair fluents."""
        assert self.signature is not None
        return self.signature[1] == PLACE_SORT

    @property
    def carries(self) -> bool:
        """Whether the pair fluent carries, always or conditionally (stage d3b)."""
        return self.carry is not None

    @property
    def carrier_first(self) -> bool:
        """Whether the first argument carries the second (a carrying pair fluent)."""
        return self.carrier == "first"

    @property
    def carry_mode(self) -> str:
        """The carry mode as the profile states it: ``always``, ``conditional``, or ``never``."""
        return self.carry if self.carry is not None else CARRY_NEVER

    def carry_record(self) -> dict[str, Any] | None:
        """The ``carry`` entry of the symbol record, or None for a pair fluent that carries
        never: the mode, the carrier, and, for a conditional one with its condition drawn, the
        condition's literals and expression."""
        if self.carry is None:
            return None
        record: dict[str, Any] = {"mode": self.carry, "carrier": self.carrier}
        if self.carry_condition is not None:
            record["condition"] = {
                "literals": [lit.record() for lit in self.carry_condition],
                "expression": " AND ".join(lit.text for lit in self.carry_condition),
            }
        return record

    @property
    def targets_sort(self) -> str:
        """The sort of the second argument (stage d1): what the columns of the matrix are."""
        assert self.signature is not None
        return self.signature[1]

    @property
    def toward_other_sort(self) -> bool:
        """Whether the second argument's sort differs from the first's: the matrix is not
        square, and a column is an individual of another table."""
        assert self.signature is not None
        return self.signature[1] != self.signature[0]

    @property
    def rate(self) -> float:
        """The initial rate as a number: 0 for a location fluent, which has none."""
        return 0.0 if self.initial_rate is None else float(self.initial_rate)

    def symbol_record(self) -> dict[str, Any]:
        """The symbol of ``definition.json``: a fluent of arity 2 with its profile and its
        initial rate (``null`` for a location fluent, stage c3a, as for a derived fluent), all
        hashed into the rule-set identity. ``backward_functional`` (stage d2) is written only
        when it is true, so that the record of a pair fluent without it is the record stage d1
        wrote and the identity of a world without the profile does not move."""
        record = {
            "label": self.label,
            "kind": PAIR_FLUENT_KIND,
            "derived": False,
            "fluent": True,
            "arity": 2,
            SIGNATURE_KEY: list(self.signature or ()),
            "symmetry": self.symmetry,
            "functional": self.functional,
        }
        if self.backward_functional:
            record["backward_functional"] = True
        carry = self.carry_record()
        if carry is not None:
            # a carrying pair fluent (stage d3b) writes its mode, its carrier, and its
            # condition; a pair fluent that carries never is written as stage d3a wrote it
            record[CARRY_KEY] = carry
        if self.attachment:
            # the attachment pair fluent (stage d5b) is marked; every other record is as before
            record[ATTACHMENT_KEY] = True
        if self.acyclic:
            # the acyclic profile (stage d6), written on the carrying pair fluents too
            record[ACYCLIC_KEY] = True
        record["total"] = self.total
        record["initial_rate"] = None if self.initial_rate is None else float(self.initial_rate)
        return record

    @classmethod
    def from_record(cls, data: Mapping[str, Any]) -> PairFluent:
        label = str(data["label"])
        prefix, _, number = label.partition(".")
        if prefix != PAIR_PREFIX or not number.isdigit():
            raise WorldError(f"{label} is not a pair fluent label")
        rate = data["initial_rate"]
        signature = data.get(SIGNATURE_KEY)
        carry = data.get(CARRY_KEY)
        mode: str | None = None
        carrier: str | None = None
        condition: tuple[Any, ...] | None = None
        if carry is not None:
            if not isinstance(carry, Mapping):
                raise WorldError(f"{label}: the carry entry is {carry!r}, not a mapping")
            mode = str(carry.get("mode"))
            if mode == CARRY_NEVER:
                raise WorldError(
                    f"{label}: the carry mode {CARRY_NEVER} is written as no carry entry"
                )
            carrier = None if carry.get("carrier") is None else str(carry["carrier"])
            if "condition" in carry:
                from semantic_world.world.dynamics import condition_from_records

                condition = condition_from_records(carry["condition"]["literals"])
        return cls(
            label,
            int(number),
            str(data["symmetry"]),
            bool(data["functional"]),
            None if rate is None else float(rate),
            bool(data.get("total", False)),
            None if signature is None else tuple(str(s) for s in signature),
            bool(data.get("backward_functional", False)),
            mode,
            carrier,
            condition,
            bool(data.get(ATTACHMENT_KEY, False)),
            bool(data.get(ACYCLIC_KEY, False)),
        )


@dataclass(frozen=True)
class PairFluents:
    """The pair fluents of a world and their initial pairs, one Boolean matrix per pair fluent,
    rows the entities and columns the targets: the entities for a pair fluent between entities,
    the places for a location fluent (stage c3a), whose initial pairs are the initial places."""

    fluents: tuple[PairFluent, ...]
    initial_pairs: tuple[np.ndarray, ...]

    def __post_init__(self) -> None:
        if len(self.initial_pairs) != len(self.fluents):
            raise WorldError("every pair fluent needs its initial pairs")
        object.__setattr__(self, "_by_label", {f.label: f for f in self.fluents})
        object.__setattr__(self, "_index", {f.label: i for i, f in enumerate(self.fluents)})
        for matrix in self.initial_pairs:
            matrix.setflags(write=False)

    def __len__(self) -> int:
        return len(self.fluents)

    def __iter__(self):
        return iter(self.fluents)

    def __getitem__(self, label: str) -> PairFluent:
        try:
            return self._by_label[label]  # type: ignore[attr-defined]
        except KeyError:
            raise KeyError(f"unknown pair fluent {label!r}") from None

    def __contains__(self, label: object) -> bool:
        return label in self._by_label  # type: ignore[attr-defined]

    def index(self, label: str) -> int:
        return self._index[label]  # type: ignore[attr-defined]

    @property
    def labels(self) -> tuple[str, ...]:
        return tuple(f.label for f in self.fluents)

    @property
    def between_entities(self) -> tuple[PairFluent, ...]:
        """The pair fluents between entities, in label order."""
        return tuple(f for f in self.fluents if not f.total)

    @property
    def locations(self) -> tuple[PairFluent, ...]:
        """The location fluents (stage c3a), in label order, after the pair fluents between
        entities."""
        return tuple(f for f in self.fluents if f.total)

    @property
    def attachment(self) -> PairFluent | None:
        """The attachment pair fluent (stage d5b, WM.84), or None when no pair fluent is
        marked; at most one is."""
        return attachment_of(self.fluents)


def attachment_of(fluents: Iterable[PairFluent]) -> PairFluent | None:
    """The attachment pair fluent among the pair fluents (stage d5b), or None."""
    for fluent in fluents:
        if fluent.attachment:
            return fluent
    return None


EMPTY = PairFluents((), ())


def empty_pair_fluents() -> PairFluents:
    return EMPTY


# ---------------------------------------------------------------------------------------------
# Profiles
# ---------------------------------------------------------------------------------------------


def profile_violations(fluent: PairFluent, matrix: np.ndarray) -> list[str]:
    """Why a pair matrix breaks the pair fluent's profile: each violation as a sentence, none
    when the profile holds. A pair fluent between entities is irreflexive; symmetric: every
    pair with its reverse; asymmetric: no pair with its reverse; functional: at most one pair
    in each row (and in each column of a symmetric one, which symmetry already gives); total (a
    location fluent, whose columns are the places): exactly one pair in each row."""
    found: list[str] = []
    m = np.asarray(matrix, dtype=bool)
    if m.ndim != 2:
        raise WorldError(f"the pairs of {fluent.label} are a 2-D matrix, got {m.shape}")
    # Each check tests the whole matrix with ``any`` first and locates the first violation only
    # when there is one: the runtime checks every profile after every step of every episode.
    # The checks over pairs of one sort do not apply to a pair fluent whose signature names
    # two sorts (a location fluent, whose columns are places), even when the world has as many
    # places as entities: the signature says so, not the shape.
    if not fluent.toward_other_sort:
        if m.shape[0] != m.shape[1]:
            raise WorldError(
                f"the pairs of {fluent.label} are a square matrix over the entities, got {m.shape}"
            )
        diagonal = np.diagonal(m)
        if diagonal.any():
            found.append(
                f"{fluent.label} holds between entity {int(np.flatnonzero(diagonal)[0])} and itself"
            )
        if fluent.symmetric:
            broken = m & ~m.T
            if broken.any():
                rows, columns = np.nonzero(broken)
                found.append(
                    f"{fluent.label} is symmetric, but ({int(rows[0])}, {int(columns[0])}) "
                    f"holds without ({int(columns[0])}, {int(rows[0])})"
                )
        if fluent.asymmetric:
            broken = m & m.T
            if broken.any():
                rows, columns = np.nonzero(broken)
                found.append(
                    f"{fluent.label} is asymmetric, but ({int(rows[0])}, {int(columns[0])}) "
                    f"and ({int(columns[0])}, {int(rows[0])}) both hold"
                )
    if fluent.functional or fluent.total:
        counts = m.sum(axis=1)
        if fluent.functional and (counts > 1).any():
            over = np.flatnonzero(counts > 1)
            found.append(
                f"{fluent.label} is functional, but the row of entity {int(over[0])} holds "
                f"{int(counts[over[0]])} pairs"
            )
        if fluent.total and (counts == 0).any():
            empty = np.flatnonzero(counts == 0)
            found.append(
                f"{fluent.label} is total, but the row of entity {int(empty[0])} holds no pair"
            )
    if fluent.backward_functional:
        counts = m.sum(axis=0)
        if (counts > 1).any():
            over = np.flatnonzero(counts > 1)
            found.append(
                f"{fluent.label} is backward functional, but the column of entity "
                f"{int(over[0])} holds {int(counts[over[0]])} pairs"
            )
    if fluent.acyclic and not fluent.toward_other_sort and m.any():
        # stage d6: no chain of pairs leads from an entity back to itself; the loop is located
        # only when the closure has a true diagonal
        on_loop = np.flatnonzero(np.diagonal(transitive_closure(m)))
        if on_loop.size:
            found.append(
                f"{fluent.label} is acyclic, but a chain of pairs leads from entity "
                f"{int(on_loop[0])} back to itself"
            )
    return found


# ---------------------------------------------------------------------------------------------
# Initial pairs
# ---------------------------------------------------------------------------------------------


def draw_initial_pairs(
    fluent: PairFluent, n: int, rng: np.random.Generator, allowed: np.ndarray | None = None
) -> np.ndarray:
    """The initial pairs of a pair fluent between ``n`` entities, drawn from ``rng`` at the
    fluent's initial rate by the procedure of "Initial pairs between entities", as a Boolean
    matrix. The draws are made in a fixed order: for a functional pair fluent one draw against
    the rate per entity, in entity order, then the partner uniformly among the entities that
    keep the profile (none when no entity does); otherwise one draw per unordered pair (``i <
    j``, row by row) for a symmetric or an asymmetric pair fluent, with one more draw for the
    direction of an asymmetric pair, and one draw per ordered pair (row by row) for a general
    one. A rate of 0 draws as the others do and selects nothing. With ``allowed`` (stage d3a,
    the ordered pairs the links permit, WM.82) the draw runs over the allowed pairs alone: a
    candidate partner outside them is left out, an ordered pair outside them gets no draw, a
    symmetric pair needs both directions allowed, and an asymmetric pair with one direction
    allowed takes that direction without the direction draw. An acyclic pair fluent (stage
    d3b: the carrying ones; stage d6: the declared profile) draws no pair that closes a loop: a
    candidate partner from which the entity is already reachable is left out, as a candidate
    outside the allowed pairs is."""
    if fluent.total:
        raise WorldError(
            f"{fluent.label} is a location fluent; its initial pairs are the initial places"
        )
    matrix = np.zeros((n, n), dtype=bool)
    rate = fluent.rate
    ok = None if allowed is None else np.asarray(allowed, dtype=bool)

    def permitted(x: int, y: int) -> bool:
        return (ok is None or bool(ok[x, y])) and not (fluent.acyclic and _reaches(matrix, y, x))

    if fluent.backward_functional and not fluent.functional:
        # stage d2: the mirror of the functional procedure over the columns, in entity order
        # (one draw against the rate per entity, then the first argument uniformly among the
        # entities that keep the profile)
        for y in range(n):
            if rng.random() >= rate:
                continue
            candidates = [x for x in _firsts_keeping_profile(fluent, matrix, y) if permitted(x, y)]
            if not candidates:
                continue
            x = candidates[int(rng.integers(len(candidates)))]
            matrix[x, y] = True
        return matrix
    if fluent.functional:
        for x in range(n):
            if rng.random() >= rate:
                continue
            candidates = [
                y
                for y in _partners_keeping_profile(fluent, matrix, x)
                if permitted(x, y) and (not fluent.symmetric or permitted(y, x))
            ]
            if not candidates:
                continue
            y = candidates[int(rng.integers(len(candidates)))]
            matrix[x, y] = True
            if fluent.symmetric:
                matrix[y, x] = True
        return matrix
    if fluent.symmetry == "general":
        for x in range(n):
            for y in range(n):
                if x != y and permitted(x, y) and rng.random() < rate:
                    matrix[x, y] = True
        return matrix
    for x in range(n):
        for y in range(x + 1, n):
            forward, backward = permitted(x, y), permitted(y, x)
            if fluent.symmetric:
                if forward and backward and rng.random() < rate:
                    matrix[x, y] = matrix[y, x] = True
                continue
            if not forward and not backward:
                continue
            if rng.random() < rate:
                if forward and backward:
                    if rng.integers(2) == 0:
                        matrix[x, y] = True
                    else:
                        matrix[y, x] = True
                elif forward:
                    matrix[x, y] = True
                else:
                    matrix[y, x] = True
    return matrix


def transitive_closure(matrix: np.ndarray) -> np.ndarray:
    """The transitive closure of a Boolean pair matrix (stage d6): ``closure[x, y]`` when one or
    more pairs lead from ``x`` to ``y``; the chain fact ``CHAIN.PAIRFL.k`` of an acyclic pair
    fluent, and the loop check of its profile (a true diagonal). By repeated Boolean squaring
    over the entities that hold a pair at all (an entity with an empty row and an empty column
    is on no chain), about log2 of the longest chain's length rounds of one floating-point
    matrix product each: the runtime computes the closure once per state, so the product runs
    on the pair fluent's few active entities, not on every entity of the world."""
    pairs = np.asarray(matrix, dtype=bool)
    if pairs.ndim != 2 or pairs.shape[0] != pairs.shape[1]:
        raise WorldError(f"the closure needs a square matrix, got {pairs.shape}")
    closure = np.zeros(pairs.shape, dtype=bool)
    active = np.flatnonzero(pairs.any(axis=1) | pairs.any(axis=0))
    if active.size == 0:
        return closure
    reach = pairs[np.ix_(active, active)]
    while True:
        product = reach.astype(np.float64) @ reach.astype(np.float64)
        step = reach | (product > 0.5)
        if np.array_equal(step, reach):
            break
        reach = step
    closure[np.ix_(active, active)] = reach
    return closure


def _reaches(matrix: np.ndarray, start: int, goal: int) -> bool:
    """Whether ``goal`` is reachable from ``start`` along the pairs of the matrix (a path of
    one pair or more): adding ``(goal, start)`` would then close a loop."""
    seen = {start}
    frontier = [start]
    while frontier:
        current = frontier.pop()
        for nxt in np.flatnonzero(matrix[current]):
            nxt = int(nxt)
            if nxt == goal:
                return True
            if nxt not in seen:
                seen.add(nxt)
                frontier.append(nxt)
    return False


def _partners_keeping_profile(fluent: PairFluent, matrix: np.ndarray, x: int) -> list[int]:
    """The entities ``y`` such that adding ``(x, y)`` (and ``(y, x)`` for a symmetric pair
    fluent) keeps the functional profile: the row of ``x`` is empty, ``y`` is not ``x``, for an
    asymmetric pair fluent ``(y, x)`` does not hold, and for a symmetric one the row of ``y`` is
    empty too."""
    n = matrix.shape[0]
    if matrix[x].any():
        return []
    found = []
    for y in range(n):
        if y == x:
            continue
        if fluent.asymmetric and matrix[y, x]:
            continue
        if fluent.symmetric and matrix[y].any():
            continue
        if fluent.backward_functional and matrix[:, y].any():
            continue  # stage d2: the column of y is taken
        found.append(y)
    return found


def _firsts_keeping_profile(fluent: PairFluent, matrix: np.ndarray, y: int) -> list[int]:
    """The entities ``x`` such that adding ``(x, y)`` keeps the backward functional profile of
    a pair fluent that is not functional (stage d2): the column of ``y`` is empty, ``x`` is not
    ``y``, and for an asymmetric pair fluent ``(y, x)`` does not hold."""
    n = matrix.shape[0]
    if matrix[:, y].any():
        return []
    return [x for x in range(n) if x != y and not (fluent.asymmetric and matrix[y, x])]


def generate_pair_fluents(
    entity_count: int,
    streams,
    explicit: Mapping[str, Mapping[str, Any]] | None = None,
    explicit_source: str | None = None,
    config=None,
) -> PairFluents:
    """The pair fluents of a world and their initial pairs. ``config`` is the ``pair_fluents``
    block (``PairFluentsConfig``; the code's defaults when None): ``count`` profiles and initial
    rates are drawn from ``world:pair_fluents`` in label order, three draws per pair fluent
    (symmetry, functional, initial rate), and an override of ``fluents.PAIRFL.<n>`` or an event
    file's entry (``explicit``: ``{label: {symmetry, functional, initial_rate}}``, labels among
    ``PAIRFL.1`` to ``PAIRFL.<count>``) replaces the drawn values after the draws. The initial
    pairs come from ``world:pair_initial``, fluent by fluent in label order. Without pair
    fluents nothing is drawn at all."""
    count = config.count if config is not None else 0
    explicit = dict(explicit or {})
    source = explicit_source or "<event file>"
    expected = [pair_label(i) for i in range(1, count + 1)]
    labels = sorted(explicit, key=lambda label: int(label.split(".")[1]))
    if explicit and (not count or labels[-1] not in expected):
        raise ConfigError(
            source,
            "pair_fluents",
            f"the event file defines {', '.join(labels)}, but the world configuration's "
            f"pair_fluents.count is {count}; the file's pair fluents must be among "
            f"{pair_label(1)} to {pair_label(count)}"
            if count
            else f"the event file defines {', '.join(labels)}, but the world configuration's "
            f"pair_fluents.count is 0; set it to at least {labels[-1].split('.')[1]}",
        )
    if not count:
        return EMPTY
    rng = streams.pair_fluents
    overrides = config.fluents if config is not None else {}
    fluents: list[PairFluent] = []
    drawn: list[tuple[str, str, bool, float]] = []
    for label in expected:
        symmetry = str(_draw(rng, config.symmetry))
        functional = bool(rng.random() < config.functional_rate)
        rate = float(config.initial_rates[int(rng.integers(len(config.initial_rates)))])
        drawn.append((label, symmetry, functional, rate))
    # The backward functional profiles (stage d2, WM.80) come from world:pair_fluents_d, a
    # stream of its own created after every existing stream, one draw per pair fluent that is
    # not symmetric, in label order, so that with the rate at 0 the pair fluents are those of
    # the world before; an override or an event file's entry replaces the drawn value after
    # the draws, as for the other three.
    backward_rate = getattr(config, "backward_functional_rate", 0.0)
    rng_d = streams.pair_fluents_d
    # The acyclic profiles (stage d6, WM.81) come from world:acyclic, the last of the phase (d)
    # streams, one draw per pair fluent that is not symmetric, in label order, at
    # pair_fluents.acyclic_share; an override or an event file's entry replaces the drawn value,
    # and a carrying pair fluent (drawn later) is acyclic whatever this draw said.
    acyclic_share = getattr(config, "acyclic_share", 0.0)
    rng_a = streams.acyclic
    for index, (label, symmetry, functional, rate) in enumerate(drawn, start=1):
        backward = False
        if backward_rate > 0 and symmetry != "symmetric":
            backward = bool(rng_d.random() < backward_rate)
        acyclic = False
        if acyclic_share > 0 and symmetry != "symmetric":
            acyclic = bool(rng_a.random() < acyclic_share)
        override = overrides.get(label)
        if override is not None:
            if override.symmetry is not None:
                symmetry = override.symmetry
            if override.functional is not None:
                functional = override.functional
            if override.initial_rate is not None:
                rate = float(override.initial_rate)
            if getattr(override, "backward_functional", None) is not None:
                backward = bool(override.backward_functional)
            if getattr(override, "acyclic", None) is not None:
                acyclic = bool(override.acyclic)
        entry = explicit.get(label)
        if entry is not None:
            symmetry = str(entry["symmetry"])
            functional = bool(entry["functional"])
            rate = float(entry["initial_rate"])
            backward = bool(entry.get("backward_functional", False))
            acyclic = bool(entry.get("acyclic", False))
        if backward and symmetry == "symmetric":
            backward = False  # an override made it symmetric: functional covers the columns
        if acyclic and symmetry == "symmetric":
            acyclic = False  # an override made it symmetric: never acyclic
        fluents.append(
            PairFluent(
                label,
                index,
                symmetry,
                functional,
                rate,
                backward_functional=backward,
                acyclic=acyclic,
            )
        )
    rng = streams.pair_initial
    initial = tuple(draw_initial_pairs(fluent, entity_count, rng) for fluent in fluents)
    for fluent, matrix in zip(fluents, initial, strict=True):
        violations = profile_violations(fluent, matrix)
        if violations:
            raise WorldError(f"the initial pairs break a profile: {violations[0]}")
    return PairFluents(tuple(fluents), initial)


# ---------------------------------------------------------------------------------------------
# initial_pairs.csv
# ---------------------------------------------------------------------------------------------


def pair_rows(
    fluents: Sequence[PairFluent],
    matrices: Sequence[np.ndarray],
    labels_by_sort: Mapping[str, Sequence[str]],
) -> list[tuple[str, str, str]]:
    """Every ordered pair that holds, as ``(pair fluent, first, second)`` label triples, by pair
    fluent in label order, then by first and second in table order; both directions of a
    symmetric pair. Each argument's label comes from the table of its sort (stage d1: the
    signature says which; a location fluent's second argument is a place)."""
    rows: list[tuple[str, str, str]] = []
    for fluent, matrix in zip(fluents, matrices, strict=True):
        assert fluent.signature is not None
        firsts, targets = (labels_by_sort[sort] for sort in fluent.signature)
        for x, y in zip(*np.nonzero(np.asarray(matrix, dtype=bool)), strict=True):
            rows.append((fluent.label, firsts[int(x)], targets[int(y)]))
    return rows


def initial_pairs_frame(pair_fluents: PairFluents, labels: Sequence[str]) -> pl.DataFrame:
    """``initial_pairs.csv``: one row per ordered pair that holds at ``TIME.1`` of a pair
    fluent between entities. The initial places of the location fluents (stage c3a) are
    columns of ``entities.csv``, not rows here."""
    between = [
        (f, m)
        for f, m in zip(pair_fluents.fluents, pair_fluents.initial_pairs, strict=True)
        if not f.total
    ]
    rows = pair_rows([f for f, _ in between], [m for _, m in between], {ENTITY_SORT: labels})
    return pl.DataFrame(
        {
            "pair_fluent": [r[0] for r in rows],
            "first": [r[1] for r in rows],
            "second": [r[2] for r in rows],
        },
        schema={name: pl.Utf8 for name in INITIAL_PAIRS_COLUMNS},
    )


def matrices_from_rows(
    rows: Sequence[Mapping[str, Any]] | Sequence[Sequence[str]],
    fluents: Sequence[PairFluent],
    index_by_sort: Mapping[str, Mapping[str, int]],
    what: str = "the initial pairs",
) -> tuple[np.ndarray, ...]:
    """The pair matrices from rows of ``(pair fluent, first, second)``, given as mappings with
    those keys (the rows of ``initial_pairs.csv``) or as triples (a history's or a fixture's
    ``initial_pairs``, or a state's pairs). Each matrix has the individuals of its first
    argument's sort as rows and those of its second argument's sort as columns, by
    ``index_by_sort`` (stage d1: the signature says which tables; a location fluent's columns
    are the places). An unknown pair fluent, an argument that is not an individual of its
    sort, or a pair of an individual with itself is a :class:`WorldError`."""
    index = {f.label: i for i, f in enumerate(fluents)}
    matrices = []
    for f in fluents:
        assert f.signature is not None
        rows_of, columns_of = (index_by_sort.get(sort, {}) for sort in f.signature)
        matrices.append(np.zeros((len(rows_of), len(columns_of)), dtype=bool))
    for row in rows:
        if isinstance(row, Mapping):
            fluent, first, second = str(row["pair_fluent"]), str(row["first"]), str(row["second"])
        else:
            fluent, first, second = (str(v) for v in row)
        if fluent not in index:
            raise WorldError(f"{what} name {fluent}, which is not a pair fluent of the definition")
        spec = fluents[index[fluent]]
        assert spec.signature is not None
        first_sort, second_sort = spec.signature
        firsts = index_by_sort.get(first_sort, {})
        seconds = index_by_sort.get(second_sort, {})
        if first not in firsts:
            raise WorldError(f"{what} name {first}, which is not an {first_sort} of the definition")
        if second not in seconds:
            raise WorldError(
                f"{what} name {second} as the second argument of {fluent}, which is not "
                f"{'an' if second_sort[0] in 'aeiou' else 'a'} {second_sort} of the definition"
            )
        if first == second:
            raise WorldError(f"{what} hold {fluent} between {first} and itself")
        matrices[index[fluent]][firsts[first], seconds[second]] = True
    return tuple(matrices)


__all__ = [
    "ACYCLIC_KEY",
    "ATTACHMENT_KEY",
    "EMPTY",
    "INITIAL_PAIRS_COLUMNS",
    "INITIAL_PAIRS_FILE",
    "PAIR_FLUENT_KIND",
    "PAIR_PREFIX",
    "SYMMETRIES",
    "PairFluent",
    "PairFluents",
    "attachment_of",
    "attachment_problem",
    "draw_initial_pairs",
    "empty_pair_fluents",
    "generate_pair_fluents",
    "initial_pairs_frame",
    "is_pair_label",
    "matrices_from_rows",
    "pair_label",
    "pair_rows",
    "profile_violations",
    "transitive_closure",
]
