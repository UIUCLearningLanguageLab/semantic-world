"""Precondition literals, condition literals, and effects: the dynamic terms an event type carries.

A precondition is a conjunction of fluent literals (``agent.BOOLFL.1 AND NOT patient.BOOLFL.2``),
each reading a base or derived fluent of one role, or, since stage b2, a numeric threshold literal
(``agent.NUMFL.1 > 0.75``, or its negation ``agent.NUMFL.1 <= 0.75``). An effect sets one base
fluent of one role (``patient.BOOLFL.3 := 1``) or, since stage b2, adds a constant to a numeric
fluent of one role or subtracts one (``patient.NUMFL.1 += 0.3``). Since stage b1 an effect may
carry a condition (``docs/specs/WORLD_AND_LANGUAGE.md``, "Conditional effects"): a conjunction of
one or two condition literals over the binding, each a static feature (base or derived), a
Boolean fluent (base or derived), or a numeric threshold of one role, positive or negated,
written ``when patient.PROPERTY.4 AND patient.BOOLFL.2 then patient.BOOLFL.3 := 1``. The
condition is judged in the step's starting state; when it is false, the effect does nothing.
This module holds the dataclasses and their printed forms; their generation is in
``event_types.py``.

A numeric threshold is written in a text with ``repr``, the shortest form that reads back to the
same float64; the records of ``definition.json`` write every float with 17 significant digits.

Since stage c2a (``docs/specs/WORLD_PHASE_C.md``, "Literals over pairs") a precondition or a
condition may hold a pair literal, :class:`PairLiteral`: ``PAIRFL.1(agent, patient)`` (the pair
holds), ``SOME.PAIRFL.1(agent)`` (the row of the role holds a pair), ``SOMEOF.PAIRFL.1(patient)``
(the column does), or ``SAME.PAIRFL.3(agent, patient)`` (the two roles share a partner, on a
functional pair fluent), each positive or negated; a compiled literal (F4) carries its origin,
``profile``. An effect may add or delete a pair between the roles: ``PAIRFL.1(agent, patient)
:= 1`` or ``:= 0`` (an :class:`Effect` whose ``second`` names the second role).
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

ROLES = ("agent", "patient")
CARRY_ROLES = ("carrier", "carried")
TARGET_ROLE = "target"
"""The third role a carry condition may read since stage d4 (WM.85): the move's target place,
in a direction literal ``VIA.PAIRFL.loc.R(carrier, target)`` (the carrier's place next to,
lower than, or higher than the target)."""
CARRY_CONDITION_ROLES = (*CARRY_ROLES, TARGET_ROLE)
"""The roles of a carry condition (stage d3b, WM.85): the condition of conditional carrying is
about the two entities of a pair of the carrying pair fluent, the one that carries and the one
carried, not about the roles of the move that reads it."""
_ROLE = r"(agent|patient|carrier|carried)"

_LITERAL = re.compile(r"^(agent|patient)\.(BOOLFL\.\d+)$")
_NUMERIC_LITERAL = re.compile(
    r"^\s*" + _ROLE + r"\.(NUMFL\.\d+)\s*(>|<=)\s*([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)\s*$"
)
_CONDITION_LITERAL = re.compile(r"^" + _ROLE + r"\.((?:PROPERTY|PART|BOOLFL)\.\d+)$")
_EFFECT = re.compile(r"^\s*(agent|patient)\.(BOOLFL\.\d+)\s*:=\s*([01])\s*$")
_NUMERIC_EFFECT = re.compile(
    r"^\s*(agent|patient)\.(NUMFL\.\d+)\s*(\+=|-=)\s*((?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)\s*$"
)
_CONDITIONAL = re.compile(r"^\s*when\s+(.+?)\s+then\s+(.+)$", re.DOTALL)
_PAIR_LITERAL = re.compile(
    r"^\s*(?:(SOME|SOMEOF|SAME|PARTNERS|VIA|VIAOF|CHAIN)\.)?(PAIRFL\.\d+)"
    r"((?:\.(?:[A-Z]+|\d+))*)\s*\(\s*" + _ROLE + r"\s*"
    r"(?:,\s*" + _ROLE + r"\s*)?\)\s*$"
)
_PAIR_EFFECT = re.compile(
    r"^\s*(PAIRFL\.\d+)\s*\(\s*(agent|patient)\s*,\s*(agent|patient)\s*\)\s*:=\s*([01])\s*$"
)
FEATURE_KIND = "feature"
FLUENT_KIND = "fluent"
NUMERIC_KIND = "numeric"
NUMERIC_PREFIX = "NUMFL."
PAIR_PREFIX = "PAIRFL."
ABOVE = ">"
AT_OR_BELOW = "<="
PAIR_KIND = "pair"
PAIR_SOME = "pair_some"
PAIR_SOMEOF = "pair_someof"
PAIR_SAME = "pair_same"
BASE_PAIR_KINDS = (PAIR_KIND, PAIR_SOME, PAIR_SOMEOF, PAIR_SAME)
"""The pair literal kinds of phase (c)."""
COMPUTED_PARTNERS = "partners"
COMPUTED_WITH = "with"
COMPUTED_VIA = "via"
COMPUTED_CHAIN = "chain"
COMPUTED_KINDS = (COMPUTED_PARTNERS, COMPUTED_WITH, COMPUTED_VIA, COMPUTED_CHAIN)
"""The computed literal kinds of stage d2 (``docs/specs/WORLD_PHASE_D.md``, "Computed facts"):
``partners`` for ``PARTNERS.PAIRFL.k.R(x, y)`` (form 1 with a relation; ``SAME`` keeps its kind
``pair_same`` of phase (c)), ``with`` for ``SOME.PAIRFL.k.WITH.F(x)`` and
``SOMEOF.PAIRFL.k.WITH.F(x)`` (form 2), and ``via`` for ``VIA.PAIRFL.k.R(x, y)`` and
``VIAOF.PAIRFL.k.R(x, y)`` (form 3); since stage d6 ``chain`` for ``CHAIN.PAIRFL.k(x, y)``
(form 4, WM.81: one or more pairs of the acyclic pair fluent ``k`` lead from ``x`` to ``y``). A
computed literal names its fact (``fact``) and the pair fluent the fact reads."""
PAIR_KINDS = BASE_PAIR_KINDS + COMPUTED_KINDS
"""Every kind of pair literal, the computed kinds included."""
"""The kinds of pair literal (stage c2a), as the literal table, the precondition records, and
the condition records name them."""
PAIR_KIND_OF_PREFIX = {None: PAIR_KIND, "SOME": PAIR_SOME, "SOMEOF": PAIR_SOMEOF, "SAME": PAIR_SAME}
PAIR_PREFIX_OF_KIND = {kind: prefix for prefix, kind in PAIR_KIND_OF_PREFIX.items()}
TWO_ARGUMENT_KINDS = (PAIR_KIND, PAIR_SAME, COMPUTED_PARTNERS, COMPUTED_VIA, COMPUTED_CHAIN)
_COMPUTED_KIND_OF_PREFIX = {
    "PARTNERS": COMPUTED_PARTNERS,
    "VIA": COMPUTED_VIA,
    "VIAOF": COMPUTED_VIA,
    "CHAIN": COMPUTED_CHAIN,
}
PROFILE_ORIGIN = "profile"
MOVE_ORIGIN = "move"
"""The origin of a move's compiled literal ``NOT PAIRFL.k(agent, patient)`` (stage c3a, WM.53):
an entity never moves to where it is."""
ACT_ORIGIN = "act"
"""The origin of an act's precondition literal ``PAIRFL.k(agent, patient)`` (stage c3a): an act
happens at the agent's place."""
LINK_ORIGIN = "link"
"""The origin of a literal or an effect an inclusion or an exclusion compiles (stage d3, WM.82):
an add of the included pair fluent requires the including pair, an add of either side of an
exclusion requires the other's absence, and an effect that ends the including pair ends the
included one."""
SCOPE_ORIGIN = "scope"
"""The origin of what a scope compiles (stage d3, WM.82): an add of a scoped pair fluent
requires ``SAME`` on the location fluent, and a move carries the automatic ending of the
mover's pairs of every scoped pair fluent."""
CARRY_ORIGIN = "carry"
"""The origin of what a carry mode compiles (stage d3b, WM.85): a move's carry effect, which
takes the mover's carried entities along, and the literal ``NOT SOME.PAIRFL.k(agent)`` or ``NOT
SOMEOF.PAIRFL.k(agent)`` of an always-carrying pair fluent, under which a carried entity cannot
move by itself."""
ADJACENT_ORIGIN = "adjacent"
"""The origin of a move's neighbor literal (stage d4, WM.83):
``VIA.PAIRFL.loc.PLACERELATION.ADJACENT(agent, patient)``, the mover's place next to the target,
drawn at ``place_event_types.adjacent_share`` from ``world:coordinates``."""
VERTICAL_ORIGIN = "vertical"
"""The origin of a move's vertical literal (stage d4, WM.83): ``VIA.PAIRFL.loc.LOWER.S(agent,
patient)`` (up: the mover's place lower than the target on the place scalar ``S``) or
``VIA.PAIRFL.loc.HIGHER.S(agent, patient)`` (down), drawn at ``place_event_types.vertical_share``
from ``world:coordinates``."""
SPACE_ORIGINS = (ADJACENT_ORIGIN, VERTICAL_ORIGIN)
ACYCLIC_ORIGIN = "acyclic"
"""The origin of the compiled literal of an acyclic pair fluent (stage d6, WM.81): an add of
``PAIRFL.k(x, y)`` gains ``NOT CHAIN.PAIRFL.k(y, x)``, no chain of pairs already leads from
``y`` back to ``x``, so that no add closes a loop. On a carrying pair fluent it closes the gap
stage d3b left (WM.120)."""
ORIGINS = (
    PROFILE_ORIGIN,
    MOVE_ORIGIN,
    ACT_ORIGIN,
    LINK_ORIGIN,
    SCOPE_ORIGIN,
    CARRY_ORIGIN,
    ADJACENT_ORIGIN,
    VERTICAL_ORIGIN,
    ACYCLIC_ORIGIN,
)
ENDING_KIND = "ending"
"""The kind of an automatic ending in an effect record (stage d3): an effect that ends pairs
the event does not name."""
CARRY_KIND = "carry"
"""The kind of a carry effect in an effect record (stage d3b): ``CARRY PAIRFL.k(agent)``, an
effect of a move that moves every entity the agent carries on the pair fluent, directly or
through a chain, to the move's place, when the pair fluent carries always or its condition
holds over the carrier and the carried; a carried entity whose condition fails stays, and the
pair ends by scope. It names no second role, carries no condition of its own (the condition is
the pair fluent's), and keeps the scope link of the pair fluent."""


def _operator(above: bool) -> str:
    return ABOVE if above else AT_OR_BELOW


@dataclass(frozen=True, order=True)
class Literal:
    """One literal of a precondition: a Boolean fluent with the value it must have, or a numeric
    threshold (``threshold`` is not None): ``value`` True for ``> threshold``, False for
    ``<= threshold``."""

    role: str
    fluent: str
    value: bool
    threshold: float | None = None

    @property
    def numeric(self) -> bool:
        return self.threshold is not None

    @property
    def pair(self) -> bool:
        return False

    @property
    def compiled(self) -> bool:
        return False

    @property
    def operator(self) -> str:
        return _operator(self.value)

    @property
    def key(self) -> str:
        return f"{self.role}.{self.fluent}"

    @property
    def text(self) -> str:
        if self.numeric:
            return f"{self.key} {self.operator} {self.threshold!r}"
        return self.key if self.value else f"NOT {self.key}"

    def holds_for(self, value: float) -> bool:
        """Whether a numeric literal holds for a value of its fluent."""
        assert self.threshold is not None
        return value > self.threshold if self.value else value <= self.threshold

    def record(self) -> dict[str, Any]:
        if self.numeric:
            return {
                "role": self.role,
                "fluent": self.fluent,
                "operator": self.operator,
                "threshold": float(self.threshold),  # type: ignore[arg-type]
            }
        return {"role": self.role, "fluent": self.fluent, "value": self.value}

    @classmethod
    def parse_key(cls, key: str, value: bool) -> Literal:
        match = _LITERAL.match(key)
        if match is None:
            raise ValueError(
                f"{key!r} is not a fluent literal (agent.BOOLFL.<n> or patient.BOOLFL.<n>)"
            )
        return cls(match.group(1), match.group(2), value)

    @classmethod
    def parse_numeric(cls, text: str) -> Literal:
        """``agent.NUMFL.1 > 0.75`` or ``agent.NUMFL.1 <= 0.75``."""
        match = _NUMERIC_LITERAL.match(text)
        if match is None:
            raise ValueError(
                f"{text!r} is not a numeric threshold literal (agent.NUMFL.<n> > 0.75, or <=)"
            )
        return cls(match.group(1), match.group(2), match.group(3) == ABOVE, float(match.group(4)))


@dataclass(frozen=True, order=True)
class ConditionLiteral:
    """One literal of an effect's condition: a static feature, a Boolean fluent, or a numeric
    threshold (``threshold`` is not None) of one role, with the value it must have in the step's
    starting state."""

    role: str
    symbol: str
    value: bool
    threshold: float | None = None

    @property
    def kind(self) -> str:
        """``numeric`` for a numeric threshold, ``fluent`` for a Boolean fluent, ``feature`` for
        a static feature."""
        if self.symbol.startswith(NUMERIC_PREFIX):
            return NUMERIC_KIND
        return FLUENT_KIND if self.symbol.startswith("BOOLFL.") else FEATURE_KIND

    @property
    def numeric(self) -> bool:
        return self.kind == NUMERIC_KIND

    @property
    def pair(self) -> bool:
        return False

    @property
    def operator(self) -> str:
        return _operator(self.value)

    @property
    def key(self) -> str:
        return f"{self.role}.{self.symbol}"

    @property
    def text(self) -> str:
        if self.numeric:
            return f"{self.key} {self.operator} {self.threshold!r}"
        return self.key if self.value else f"NOT {self.key}"

    def holds_for(self, value: float) -> bool:
        assert self.threshold is not None
        return value > self.threshold if self.value else value <= self.threshold

    def record(self) -> dict[str, Any]:
        if self.numeric:
            return {
                "role": self.role,
                "kind": NUMERIC_KIND,
                "symbol": self.symbol,
                "operator": self.operator,
                "threshold": float(self.threshold),  # type: ignore[arg-type]
            }
        return {"role": self.role, "kind": self.kind, "symbol": self.symbol, "value": self.value}

    @classmethod
    def parse_key(cls, key: str, value: bool) -> ConditionLiteral:
        match = _CONDITION_LITERAL.match(key)
        if match is None:
            raise ValueError(
                f"{key!r} is not a condition literal (agent.PROPERTY.<n>, patient.PART.<n>, "
                f"agent.BOOLFL.<n>, with or without NOT, or agent.NUMFL.<n> > 0.75)"
            )
        return cls(match.group(1), match.group(2), value)

    @classmethod
    def parse(cls, text: str) -> ConditionLiteral:
        """One literal: ``agent.PROPERTY.4``, ``NOT patient.BOOLFL.2``, ``agent.NUMFL.1 > 0.75``,
        ``agent.NUMFL.1 <= 0.75``, or ``NOT agent.NUMFL.1 > 0.75``."""
        part = text.strip()
        value = True
        if part.upper().startswith("NOT "):
            value = False
            part = part[4:].strip()
        if not part:
            raise ValueError(f"{text!r} is not a condition literal: an empty literal")
        match = _NUMERIC_LITERAL.match(part)
        if match is not None:
            above = (match.group(3) == ABOVE) == value
            return cls(match.group(1), match.group(2), above, float(match.group(4)))
        return cls.parse_key(part, value)


@dataclass(frozen=True, order=True)
class PairLiteral:
    """One pair literal (stage c2a) of a precondition or a condition: ``kind`` is ``pair``,
    ``pair_some``, ``pair_someof``, or ``pair_same``; ``first`` is the role of the first argument
    (the only one of ``SOME`` and ``SOMEOF``) and ``second`` the role of the second argument, or
    None; ``value`` is True for the positive literal and False for its negation; ``origin`` is
    None for a literal the file or the generator gave, ``profile`` for a compiled literal
    (F4), and since stage c3a ``move`` for a move's ``NOT PAIRFL.k(agent, patient)`` and ``act``
    for an act's ``PAIRFL.k(agent, patient)`` on a location fluent. ``role`` and ``fluent``
    name the first role and the pair fluent, so that code that
    counts literals by role reads a pair literal as the other kinds."""

    kind: str
    pair_fluent: str
    first: str
    second: str | None
    value: bool
    origin: str | None = None
    fact: str | None = None
    """The computed fact a computed literal names (stage d2), ``SOME.PAIRFL.1.WITH.PROPERTY.2``;
    None for a pair literal of phase (c)."""

    def __post_init__(self) -> None:
        if self.kind not in PAIR_KINDS:
            raise ValueError(f"unknown pair literal kind {self.kind!r}")
        if (self.kind in COMPUTED_KINDS) != (self.fact is not None):
            raise ValueError(
                f"a {self.kind} literal "
                + ("names its computed fact" if self.kind in COMPUTED_KINDS else "names no fact")
            )
        two = self.kind in TWO_ARGUMENT_KINDS
        if two and self.second is None:
            raise ValueError(f"a {self.kind} literal names two roles")
        if not two and self.second is not None:
            raise ValueError(f"a {self.kind} literal names one role")
        if two and self.first == self.second:
            raise ValueError(f"a {self.kind} literal names two different roles")

    @property
    def role(self) -> str:
        return self.first

    @property
    def fluent(self) -> str:
        return self.pair_fluent

    @property
    def symbol(self) -> str:
        return self.pair_fluent

    @property
    def numeric(self) -> bool:
        return False

    @property
    def pair(self) -> bool:
        return True

    @property
    def compiled(self) -> bool:
        return self.origin is not None

    @property
    def computed(self) -> bool:
        """Whether the literal names a computed fact of stage d2 (``SAME`` is not one here: it
        keeps its phase (c) kind)."""
        return self.kind in COMPUTED_KINDS

    @property
    def backward(self) -> bool:
        """Whether a computed literal reads the column of its first role (``SOMEOF ... WITH``,
        ``VIAOF``) rather than its row."""
        return self.fact is not None and (
            self.fact.startswith("SOMEOF.") or self.fact.startswith("VIAOF.")
        )

    @property
    def roles(self) -> tuple[str, ...]:
        return (self.first,) if self.second is None else (self.first, self.second)

    @property
    def positive(self) -> str:
        """The literal's text without a negation: ``SAME.PAIRFL.3(agent, patient)``, or a
        computed literal's ``SOME.PAIRFL.1.WITH.PROPERTY.2(agent)``."""
        if self.fact is not None:
            return f"{self.fact}({', '.join(self.roles)})"
        prefix = PAIR_PREFIX_OF_KIND[self.kind]
        head = f"{prefix}.{self.pair_fluent}" if prefix else self.pair_fluent
        return f"{head}({', '.join(self.roles)})"

    @property
    def key(self) -> str:
        return self.positive

    @property
    def text(self) -> str:
        return self.positive if self.value else f"NOT {self.positive}"

    def negated(self) -> PairLiteral:
        return PairLiteral(
            self.kind, self.pair_fluent, self.first, self.second, not self.value, None, self.fact
        )

    def plain(self) -> PairLiteral:
        """The same literal without its origin."""
        return PairLiteral(
            self.kind, self.pair_fluent, self.first, self.second, self.value, None, self.fact
        )

    def record(self) -> dict[str, Any]:
        entry: dict[str, Any] = {"kind": self.kind}
        if self.fact is not None:
            entry["fact"] = self.fact
        entry["pair_fluent"] = self.pair_fluent
        if self.second is None:
            entry["role"] = self.first
        else:
            entry["first"] = self.first
            entry["second"] = self.second
        entry["value"] = bool(self.value)
        if self.origin is not None:
            entry["origin"] = self.origin
        return entry

    @classmethod
    def from_record(cls, data: Mapping[str, Any]) -> PairLiteral:
        kind = str(data["kind"])
        if "role" in data and "first" not in data:
            first, second = str(data["role"]), None
        else:
            first, second = str(data["first"]), str(data["second"])
        origin = data.get("origin")
        fact = data.get("fact")
        return cls(
            kind,
            str(data["pair_fluent"]),
            first,
            second,
            bool(data["value"]),
            None if origin is None else str(origin),
            None if fact is None else str(fact),
        )

    @classmethod
    def match(cls, text: str, value: bool = True) -> PairLiteral | None:
        """The pair literal a text names, ``SOME.PAIRFL.1(agent)`` or ``PAIRFL.2(patient,
        agent)``, with the given value, or None when the text is not one."""
        match = _PAIR_LITERAL.match(text)
        if match is None:
            return None
        prefix, pair_fluent, tail = match.group(1), match.group(2), match.group(3)
        first, second = match.group(4), match.group(5)
        fact: str | None = None
        if prefix == "CHAIN":
            # CHAIN.PAIRFL.k (stage d6): the chain fact takes no tail
            if tail:
                raise ValueError(f"{text.strip()!r}: a CHAIN literal names a pair fluent alone")
            kind = COMPUTED_CHAIN
            fact = f"{prefix}.{pair_fluent}"
        elif prefix in _COMPUTED_KIND_OF_PREFIX:
            # PARTNERS.PAIRFL.k.R, VIA.PAIRFL.k.R, VIAOF.PAIRFL.k.R (stage d2)
            if len(tail) < 2:
                raise ValueError(f"{text.strip()!r}: a {prefix} literal names a relation")
            kind = _COMPUTED_KIND_OF_PREFIX[prefix]
            fact = f"{prefix}.{pair_fluent}{tail}"
        elif tail:
            # SOME.PAIRFL.k.WITH.F, SOMEOF.PAIRFL.k.WITH.F (stage d2)
            if prefix not in ("SOME", "SOMEOF") or not tail.startswith(".WITH.") or len(tail) < 7:
                raise ValueError(
                    f"{text.strip()!r}: a pair literal with a tail is SOME.PAIRFL.k.WITH.F or "
                    f"SOMEOF.PAIRFL.k.WITH.F"
                )
            kind = COMPUTED_WITH
            fact = f"{prefix}.{pair_fluent}{tail}"
        else:
            kind = PAIR_KIND_OF_PREFIX[prefix]
        two = kind in TWO_ARGUMENT_KINDS
        if two and second is None:
            raise ValueError(f"{text.strip()!r}: a {kind} literal names two roles")
        if not two and second is not None:
            raise ValueError(f"{text.strip()!r}: a {kind} literal names one role")
        if two and first == second:
            raise ValueError(f"{text.strip()!r}: a {kind} literal names two different roles")
        return cls(kind, pair_fluent, first, second, value, None, fact)

    @classmethod
    def parse(cls, text: str) -> PairLiteral:
        """A pair literal with an optional ``NOT``."""
        part = text.strip()
        value = True
        if part.upper().startswith("NOT "):
            value = False
            part = part[4:].strip()
        literal = cls.match(part, value)
        if literal is None:
            raise ValueError(
                f"{text!r} is not a pair literal (PAIRFL.<n>(agent, patient), "
                f"SOME.PAIRFL.<n>(agent), SOMEOF.PAIRFL.<n>(patient), "
                f"SAME.PAIRFL.<n>(agent, patient), or a computed literal "
                f"PARTNERS.PAIRFL.<n>.R(agent, patient), SOME.PAIRFL.<n>.WITH.F(agent), "
                f"SOMEOF.PAIRFL.<n>.WITH.F(agent), VIA.PAIRFL.<n>.R(agent, patient), or "
                f"VIAOF.PAIRFL.<n>.R(agent, patient), with or without NOT)"
            )
        return literal


AnyLiteral = Literal | PairLiteral
"""A precondition literal: a Boolean or numeric literal, or, since stage c2a, a pair literal."""
AnyConditionLiteral = ConditionLiteral | PairLiteral


def is_pair_literal(literal: Any) -> bool:
    return isinstance(literal, PairLiteral)


def condition_text(literals: tuple[AnyConditionLiteral, ...]) -> str:
    return " AND ".join(lit.text for lit in literals)


def parse_condition(text: str) -> tuple[AnyConditionLiteral, ...]:
    """A conjunction of condition literals, ``agent.PROPERTY.4 AND NOT patient.BOOLFL.2 AND
    agent.NUMFL.1 > 0.75``, or, since stage c2a, pair literals (``PAIRFL.1(agent, patient)``,
    ``NOT SOME.PAIRFL.2(agent)``)."""
    literals: list[AnyConditionLiteral] = []
    for part in text.split(" AND "):
        stripped = part.strip()
        bare = stripped[4:].strip() if stripped.upper().startswith("NOT ") else stripped
        if _PAIR_LITERAL.match(bare):
            literals.append(PairLiteral.parse(stripped))
        else:
            literals.append(ConditionLiteral.parse(part))
    return tuple(literals)


@dataclass(frozen=True, order=True)
class Effect:
    """One effect: a base Boolean fluent of one role is set to a value, or (a numeric effect,
    on a ``NUMFL`` fluent) a constant is added to a numeric fluent of one role or subtracted
    from it, ``value`` being the signed constant; or, since stage c2a (a pair effect, on a
    ``PAIRFL`` fluent, with ``second`` the role of the second argument), the pair from the role
    to the second role is added (``value`` True) or deleted (False); under a condition when the
    effect has one (an empty tuple is no condition: the effect always applies)."""

    role: str
    fluent: str
    value: bool | float
    condition: tuple[AnyConditionLiteral, ...] = ()
    second: str | None = None
    ending: bool = False
    """An automatic ending (stage d3, WM.82): the effect ends every pair of the role's
    individual on the pair fluent, as first and as second argument, whose link no longer holds
    after the step's named effects; a move carries one for every scoped pair fluent. It names
    no second role and its value is False."""
    origin: str | None = None
    """None for an effect the generator drew or a file gave; ``link`` or ``scope`` for a
    compiled effect (stage d3): the ending of an included pair that goes with the ending of its
    including pair, or an automatic ending; ``carry`` for a carry effect (stage d3b)."""
    link: str | None = None
    """The link a compiled effect keeps (``LINK.<n>``), or None; a carry effect keeps the scope
    of its pair fluent."""
    carry: bool = False
    """A carry effect (stage d3b, WM.85): the move takes the entities the role's individual
    carries on the pair fluent along, to the move's place. It names no second role, no
    condition (the pair fluent's condition decides, for conditional carrying), its value is
    True, and its origin is ``carry``."""

    def __post_init__(self) -> None:
        if self.carry:
            if not self.fluent.startswith(PAIR_PREFIX):
                raise ValueError(f"a carry effect is on a pair fluent, not {self.fluent}")
            if self.second is not None:
                raise ValueError(f"a carry effect on {self.fluent} names one role")
            if self.value is not True or self.condition or self.ending:
                raise ValueError(
                    f"a carry effect on {self.fluent} is an unconditional add that is not an ending"
                )
            if self.origin != CARRY_ORIGIN or self.link is None:
                raise ValueError(
                    f"a carry effect on {self.fluent} has the origin {CARRY_ORIGIN!r} and names "
                    f"the scope it keeps"
                )
            return
        if self.ending:
            if not self.fluent.startswith(PAIR_PREFIX):
                raise ValueError(f"an automatic ending is on a pair fluent, not {self.fluent}")
            if self.second is not None:
                raise ValueError(f"an automatic ending on {self.fluent} names one role")
            if self.value is not False or self.condition:
                raise ValueError(f"an automatic ending on {self.fluent} is unconditional")
            if self.link is None:
                raise ValueError(f"an automatic ending on {self.fluent} names its link")
            return
        if self.pair and self.second is None:
            raise ValueError(f"a pair effect on {self.fluent} names a second role")
        if self.pair and self.second == self.role:
            raise ValueError(f"a pair effect on {self.fluent} names two different roles")
        if not self.pair and self.second is not None:
            raise ValueError(f"an effect on {self.fluent} names one role")

    @property
    def numeric(self) -> bool:
        return self.fluent.startswith(NUMERIC_PREFIX)

    @property
    def pair(self) -> bool:
        """A pair effect (stage c2a): an add or a delete of a pair between the roles. An
        automatic ending (stage d3) and a carry effect (stage d3b) are not one: they name no
        pair."""
        return self.fluent.startswith(PAIR_PREFIX) and not self.ending and not self.carry

    @property
    def compiled(self) -> bool:
        """Whether a link compiled the effect (stage d3)."""
        return self.origin is not None

    @property
    def boolean(self) -> bool:
        """Whether the effect sets a Boolean fluent of its role: neither numeric, nor a pair
        effect, nor an automatic ending (stage d3), nor a carry effect (stage d3b)."""
        return not self.numeric and not self.pair and not self.ending and not self.carry

    @property
    def roles(self) -> tuple[str, ...]:
        return (self.role,) if self.second is None else (self.role, self.second)

    @property
    def literal(self) -> PairLiteral:
        """The pair literal a pair effect makes true: ``PAIRFL.1(agent, patient)`` for an add,
        its negation for a delete."""
        assert self.second is not None
        return PairLiteral(PAIR_KIND, self.fluent, self.role, self.second, bool(self.value))

    @property
    def amount(self) -> float:
        """A numeric effect's signed constant."""
        return float(self.value)

    @property
    def operator(self) -> str:
        return "+=" if self.amount >= 0 else "-="

    @property
    def key(self) -> str:
        if self.carry:
            return f"CARRY {self.fluent}({self.role})"
        if self.ending:
            return f"END {self.fluent}({self.role})"
        if self.pair:
            return f"{self.fluent}({self.role}, {self.second})"
        return f"{self.role}.{self.fluent}"

    @property
    def conditional(self) -> bool:
        return bool(self.condition)

    @property
    def unconditional(self) -> Effect:
        """The same effect without its condition."""
        return Effect(
            self.role,
            self.fluent,
            self.value,
            (),
            self.second,
            self.ending,
            self.origin,
            self.link,
            self.carry,
        )

    @property
    def assignment(self) -> str:
        if self.ending or self.carry:
            return self.key
        if self.numeric:
            return f"{self.key} {self.operator} {abs(self.amount)!r}"
        return f"{self.key} := {int(self.value)}"

    @property
    def text(self) -> str:
        if not self.condition:
            return self.assignment
        return f"when {condition_text(self.condition)} then {self.assignment}"

    def record(self) -> dict[str, Any]:
        """The effect's record. A Boolean effect without a condition is written exactly as
        before stage b1, with no ``condition`` key, so that the identity of a world without
        conditions is unchanged; a numeric effect writes its ``operator`` and its ``amount`` in
        place of a ``value``."""
        entry: dict[str, Any]
        if self.carry:
            return {
                "kind": CARRY_KIND,
                "pair_fluent": self.fluent,
                "role": self.role,
                "link": self.link,
                "origin": self.origin,
                "expression": self.text,
            }
        if self.ending:
            entry = {
                "kind": ENDING_KIND,
                "pair_fluent": self.fluent,
                "role": self.role,
                "link": self.link,
                "origin": self.origin,
                "expression": self.text,
            }
            return entry
        if self.pair:
            entry = {
                "kind": PAIR_KIND,
                "pair_fluent": self.fluent,
                "first": self.role,
                "second": self.second,
                "value": bool(self.value),
                "expression": self.text,
            }
            if self.origin is not None:
                # a compiled effect (stage d3) carries its origin and its link; an effect
                # without one is written as before
                entry["origin"] = self.origin
                entry["link"] = self.link
        elif self.numeric:
            entry = {
                "role": self.role,
                "fluent": self.fluent,
                "operator": self.operator,
                "amount": abs(self.amount),
                "expression": self.text,
            }
        else:
            entry = {
                "role": self.role,
                "fluent": self.fluent,
                "value": bool(self.value),
                "expression": self.text,
            }
        if self.condition:
            entry["condition"] = {
                "literals": [lit.record() for lit in self.condition],
                "expression": condition_text(self.condition),
            }
        return entry

    @classmethod
    def from_record(cls, data: Mapping[str, Any]) -> Effect | None:
        """A pair effect or an automatic ending from its record (stage d3), or a carry effect
        (stage d3b), or None for a Boolean or numeric effect, which the loader parses itself."""
        kind = data.get("kind")
        if kind == CARRY_KIND:
            return cls(
                str(data["role"]),
                str(data["pair_fluent"]),
                True,
                (),
                None,
                False,
                CARRY_ORIGIN,
                str(data["link"]),
                True,
            )
        if kind == ENDING_KIND:
            return cls(
                str(data["role"]),
                str(data["pair_fluent"]),
                False,
                (),
                None,
                True,
                str(data.get("origin") or SCOPE_ORIGIN),
                str(data["link"]),
            )
        return None

    @classmethod
    def parse(cls, text: str) -> Effect:
        """``agent.BOOLFL.<n> := 1``, ``patient.NUMFL.<n> += 0.3`` (or ``-=``), or ``when
        <condition> then <effect>``."""
        condition: tuple[ConditionLiteral, ...] = ()
        match = _CONDITIONAL.match(text)
        if match is not None:
            condition = parse_condition(match.group(1))
            text = match.group(2)
        plain = _EFFECT.match(text)
        if plain is not None:
            return cls(plain.group(1), plain.group(2), plain.group(3) == "1", condition)
        pair = _PAIR_EFFECT.match(text)
        if pair is not None:
            if pair.group(2) == pair.group(3):
                raise ValueError(f"{text!r}: a pair effect names two different roles")
            return cls(pair.group(2), pair.group(1), pair.group(4) == "1", condition, pair.group(3))
        numeric = _NUMERIC_EFFECT.match(text)
        if numeric is not None:
            amount = float(numeric.group(4))
            if amount <= 0:
                raise ValueError(f"{text!r}: a numeric effect's constant is above 0")
            signed = amount if numeric.group(3) == "+=" else -amount
            return cls(numeric.group(1), numeric.group(2), signed, condition)
        raise ValueError(
            f"{text!r} is not an effect (write agent.BOOLFL.<n> := 0 or := 1, agent.NUMFL.<n> "
            f"+= 0.3 or -= 0.3, PAIRFL.<n>(agent, patient) := 0 or := 1, or when <condition> "
            f"then <effect>)"
        )


def condition_from_records(records: Iterable[Mapping[str, Any]]) -> tuple[AnyConditionLiteral, ...]:
    """A condition's literals from their records, as an effect record or a carry entry (stage
    d3b) writes them: a pair literal by its ``kind`` among the pair kinds, a numeric literal by
    its ``operator`` and ``threshold``, a feature or fluent literal by its ``value``."""
    found: list[AnyConditionLiteral] = []
    for lit in records:
        if lit.get("kind") in PAIR_KINDS:
            found.append(PairLiteral.from_record(lit))
        elif lit.get("kind") == NUMERIC_KIND or "threshold" in lit:
            found.append(
                ConditionLiteral(
                    str(lit["role"]),
                    str(lit["symbol"]),
                    str(lit.get("operator")) == ABOVE,
                    float(lit["threshold"]),
                )
            )
        else:
            found.append(ConditionLiteral(str(lit["role"]), str(lit["symbol"]), bool(lit["value"])))
    return tuple(found)


def deleted_pair_fluents(effects: Iterable[Effect]) -> set[str]:
    """The pair fluents some effect deletes a pair of: a delete, or an automatic ending (stage
    d3a), which deletes pairs of its own pair fluent (and of those included in it, which the
    runtime knows; here the ending's own counts)."""
    return {e.fluent for e in effects if (e.pair and not e.value) or e.ending}


def precondition_text(literals: tuple[AnyLiteral, ...]) -> str:
    return " AND ".join(lit.text for lit in literals) if literals else "TRUE"
