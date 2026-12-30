"""Renderings of a sentence: the formal rendering of a sequence of lexemes, and the propositional
rendering of a logical form. The realizer makes the formal and the conceptual renderings of a
sentence from its tokens (``realize.py``), and the spelled rendering comes with the word forms.

**The formal rendering** writes every word as its gloss and its lexeme label: ``the/LEXEME.176
CATEGORY.1.3/LEXEME.5 EVENTTYPE1.2/LEXEME.138``. The gloss of a content lexeme is its concept's
label, and the gloss of a function word is its English gloss.

**The propositional rendering** is the logical form of a sentence, written as a formula. It is
never ambiguous: capacity and event, tense, aspect, number, and the quantifier are explicit in
it, whatever the grammar settings. It is made from the JSON logical form alone
(:func:`propositional`), and it parses back (:func:`parse_propositional`,
:func:`proposition_of`). The notation:

- an atom is a concept label with its arguments: ``CATEGORY.1.3.2(REF.1)`` (membership),
  ``PROPERTY.12(REF.1)``, ``PART.4(REF.1)``, and ``CANBE.EVENTTYPE2.1.1(REF.1)``. ``NOT`` before
  an atom negates it;
- a scalar pole is a comparison (CG.65, stage b3a): ``ABOVE(SCALARDIM.1, REF.1, CATEGORY.1.5,
  1.0)`` says that the referent's value is at least 1.0 standard deviations above the mean of
  its comparison class, the category its noun names, and ``BELOW`` says at least that far below;
  ``ABOVE(SCALARDIM.1, MEAN(CATEGORY.1.4), CATEGORY.1, 1.0)`` compares a category's mean with an
  ancestor, or with ``ENTITY`` (every entity) for a top-level category. The threshold is the
  language's z, which the logical form records under ``z``. A comparative (CG.66) is
  ``GREATER(SCALARDIM.1, REF.1, REF.2)``, the first value exceeds the second, and at the class
  level ``GREATER(SCALARDIM.1, MEAN(CATEGORY.1.2), MEAN(CATEGORY.1.5))``;
- a capacity is wrapped in ``ABLE``: ``ABLE(EVENTTYPE1.3(REF.1))`` and
  ``ABLE(EVENTTYPE2.1.2(REF.1, REF.2))``, with the agent first. ``ABLE`` wraps only event types.
  A negative capacity is ``NOT ABLE(...)``;
- an event is ``EVENT(<event label>, <tense>, <aspect>, <atom>)``:
  ``EVENT(SCENE.8.EVENTINSTANCE.5, PAST, PROGRESSIVE, EVENTTYPE2.1.2(REF.1, REF.2))``. The tense
  and the aspect are always written. A test item names only the scene, ``EVENT(SCENE.8, PAST,
  SIMPLE, EVENTTYPE2.1.2(REF.1, REF.2))``: some event of the scene was this one;
- a state is ``HOLDS(<scene>, <time point>, <tense>, <atom>)``: ``HOLDS(SCENE.8, TIME.2, PAST,
  BOOLFL.3(REF.1))``, and a negative state has ``NOT`` before the atom. A change is ``BECOME``
  with the same arguments: the fluent came to have the atom's value from that time point to the
  next, ``BECOME(SCENE.8, TIME.2, PAST, NOT BOOLFL.3(REF.1))`` for the change to false. What was
  possible at a time point is ``ABLE_NOW(SCENE.8, TIME.2, PAST, EVENTTYPE2.1.2(REF.1,
  REF.2))``, and ``NOT ABLE_NOW(...)`` says that the binding was not legal then. The tense is
  written in all three, as in ``EVENT``, so that the rendering parses back to the logical form.
  A numeric fluent (stage b3b) is stated at a time point through its poles, ``HOLDS(SCENE.8,
  TIME.2, PAST, ABOVE(NUMFL.1, REF.1, RANGE, 0.75))``, at the language's cut for the pole's
  adjective, or through a comparative, ``HOLDS(SCENE.8, TIME.2, PAST, GREATER(NUMFL.1, REF.1,
  REF.2))``; a numeric change is ``INCREASE(SCENE.8, TIME.2, PAST, NUMFL.1(REF.1))`` or
  ``DECREASE``, with the tense written as in ``BECOME``;
- ``REF.n`` is one individual, a referent of the document, and ``VAR.n`` is a variable bound by
  a quantifier;
- a class-level form is a quantifier with a restrictor and a scope:
  ``MOST(CATEGORY.1.3(VAR.1) AND PROPERTY.4(VAR.1), ABLE(EVENTTYPE1.3(VAR.1)))``, with
  ``NEC(ALL(...))``, ``ALL``, ``MOST``, ``SOME``, ``NO``, and ``NEC(NO(...))``. A two-place event
  type's patient category is in the restrictor with a variable of its own, so the quantifier
  ranges over pairs: ``MOST(CATEGORY.1.2(VAR.1) AND CATEGORY.1.5(VAR.2),
  ABLE(EVENTTYPE2.2.1(VAR.1, VAR.2)))``;
- a class-level comparison or comparative is a statement about the category's mean, with no
  quantifier, written as above with ``MEAN``;
- a relative clause about another category means at least one member of it, written ``EXISTS``
  inside the restrictor: ``MOST(CATEGORY.1.2(VAR.1) AND EXISTS(VAR.2, CATEGORY.1.5(VAR.2) AND
  ABLE(EVENTTYPE2.2.1(VAR.1, VAR.2))), PART.3(VAR.1))`` for "owls that eat mice have claws";
- a causal statement binds an event variable in its restrictor, ``EVENT(EVENTVAR.1, atom)``, the
  events of the atom's event type with its participants, and its scope says what holds at the
  time point after the event (``AFTER``) or before it (``BEFORE``):
  ``NEC(ALL(EVENT(EVENTVAR.1, EVENTTYPE2.1.2(VAR.1, VAR.2)), AFTER(EVENTVAR.1, BOOLFL.3(VAR.2))))``
  for "things that things catch become caught". The agent is ``VAR.1`` and the patient
  ``VAR.2``, whichever the statement is about. A numeric effect statement (stage b3b) has
  ``RAISES`` or ``LOWERS`` as its scope, ``LOWERS(EVENTVAR.1, NUMFL.1(VAR.1))``, and a
  conditional statement's condition joins the restrictor after the bound event, a static literal
  as an atom and a fluent literal under ``BEFORE``: ``NEC(ALL(EVENT(EVENTVAR.1,
  EVENTTYPE2.1.2(VAR.1, VAR.2)) AND PROPERTY.4(VAR.2) AND BEFORE(EVENTVAR.1, BOOLFL.2(VAR.1)),
  AFTER(EVENTVAR.1, BOOLFL.3(VAR.2))))``. A pair literal (stage c5a) is an atom over the
  two participants, the statement's role first, ``AFTER(EVENTVAR.1, PAIRFL.2(VAR.1, VAR.2))``
  for "things that approach things become near them", ``BEFORE(EVENTVAR.1, SAME.PAIRFL.5(
  VAR.1, VAR.2))`` for ``SAME``, and ``SOME`` an atom of the role alone, ``BEFORE(EVENTVAR.1,
  NOT SOME.PAIRFL.2(VAR.1))`` for "are near no things before";
- a profile statement (stage c5a) quantifies over the pairs of a pair fluent:
  ``NEC(ALL(PAIRFL.2(VAR.2, VAR.1), PAIRFL.2(VAR.1, VAR.2)))`` for "things that things are near
  are near them", and with ``NOT`` in the scope for the asymmetric form;
- a count (stage d8b, Jon's ruling WM.101) is ``EXACTLY``, ``ATLEAST``, or ``ATMOST`` with the
  number, what is counted, and the argument: ``ATLEAST(2, PART.4, VAR.1)`` counts a kind of part
  ("with at least two wings"), and ``ATMOST(1, PAIRFL.3, VAR.1)`` the argument's partners in a
  pair fluent, as its first argument; ``ATMOST(1, PAIRFL.3, VAR.1, SECOND)`` counts them with the
  argument second ("are held by at most one thing"). A count over a pair fluent always writes
  the argument's side, ``FIRST`` or ``SECOND`` (Jon's ruling WM.186), and a count of a kind of
  part never does. A one-partner profile statement is ``NEC(ALL(THING(VAR.1), ATMOST(1, PAIRFL.3,
  VAR.1, FIRST)))``. The operator is the count's meaning, whatever words say it (WM.90);
- ``SOMEOF.PAIRFL.2(VAR.1)`` (stage d8b, WM.80) is an atom of the role alone, as ``SOME`` is: the
  role stands second in some pair, which the backward word says ("are below some things before").

A sentence about instances is a conjunction. Each noun phrase gives its noun and its modifiers,
then the propositions of its relative clause, and the proposition of the main clause comes last.
Variables are numbered in the order of the logical form: the subject, its relative clauses, then
the patient. Word order never changes the rendering.

**Descriptions (CG.63).** The parts that a descriptive mention contributes (its noun, its
modifiers, and the propositions of its relative clause) are descriptions, which identify the
referent; the rest is the assertion. With ``renderings.propositional.descriptions: marked``, the
descriptions come first, inside braces, and the assertion follows: ``{CATEGORY.1.3.2(REF.1) AND
PROPERTY.12(REF.1)} PART.4(REF.1)`` for "the furry dog has legs". A part that an asserted mention
contributes too is asserted. With ``omitted``, the braces and their contents are left out, and
the rendering parses back to the assertion alone (:func:`assertion`).
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from semantic_world.corpus.errors import CorpusError
from semantic_world.corpus.lexicon import THING, Lexeme
from semantic_world.corpus.propositions import (
    _JSON_KEY,
    ABLE_NOW,
    ABOVE,
    AGENT,
    ALL,
    ARRANGEMENT,
    ASYMMETRIC,
    AT_LEAST,
    AT_MOST,
    BACKWARD_PARTNERS,
    CAN,
    CHANGE,
    CLASS,
    COMPARATIVE,
    COMPARISON,
    COMPUTED_PAIR_PREFIXES,
    COMPUTED_STATE,
    COUNT_FORMS,
    COUNT_KIND,
    COUNT_MARK,
    DECREASE,
    EFFECT,
    EVENT,
    EXACT,
    GREATER,
    HAS,
    HIGH,
    INCREASE,
    INSTANCE,
    IS,
    LABEL_KEY,
    LINK,
    LOW,
    LOWERS,
    MEMBER,
    MOST,
    NEC_ALL,
    NEC_NO,
    NO,
    OPERATORS,
    PAIR_STATE,
    PART_PROPERTY_KIND,
    PARTNERS,
    PATIENT,
    PLACE_EVENT,
    PLACE_RELATION,
    PLACE_RELATION_PREFIX,
    PRECONDITION,
    PREPOSITIONAL_STATE_KINDS,
    PROFILE,
    PROJECTION,
    RAISES,
    SOME,
    STATE,
    STATE_KIND,
    SYMMETRIC,
    TIMED_LEVELS,
    VERB,
    CategoryTerm,
    Clause,
    Condition,
    Count,
    EventTerm,
    Literal,
    PairTerm,
    Predicate,
    Proposition,
    comparison_class_of,
    event_of,
    is_chain_label,
    is_computed_pair_label,
    is_event_variable,
    is_numeric,
    is_pair_label,
    is_same_label,
    is_scalar_pole,
    is_some_label,
    is_someof_label,
    low_word,
    other_role,
    pole_dimension,
    pole_operator,
    scene_of,
)
from semantic_world.corpus.propositions import FIRST_ARGUMENT as FIRST_ROLE
from semantic_world.corpus.world import (
    CATEGORY_PREFIX,
    FLUENT_PREFIX,
    NUMERIC_PREFIX,
    PAIR_PREFIX,
    PART_PREFIX,
    PATIENT_CAPACITY_PREFIX,
    PLACE_CATEGORY_PREFIX,
    PLACE_PART_PREFIX,
    PLACE_PROPERTY_PREFIX,
    PROPERTY_PREFIX,
    SAME_PREFIX,
    SOMEPLACE,
    World,
    is_part_property,
    part_of_count,
)
from semantic_world.world.runtime import RANGE

TWO_PLACE_KINDS = (VERB, PAIR_STATE, PLACE_EVENT, COMPUTED_STATE, PLACE_RELATION)
"""The kinds whose atom has two arguments: a two-place event type, a pair state (stage c4b,
``PAIRFL.2(REF.1, REF.2)``), and a place event type (``PLACEEVENTTYPE.2(REF.1, REF.3)``)."""

REFERENT_MODES = ("local", "instance")
DESCRIPTION_MODES = ("marked", "omitted")
MARKED, OMITTED = DESCRIPTION_MODES
QUANTIFIER_NAMES = {ALL: "ALL", MOST: "MOST", SOME: "SOME", NO: "NO"}
"""The operators of the extensional quantifiers. ``nec_all`` and ``nec_no`` are ``NEC(ALL(...))``
and ``NEC(NO(...))``."""
NEC = "NEC"
_QUANTIFIERS = {name: quantifier for quantifier, name in QUANTIFIER_NAMES.items()}
_NEC_OF = {NEC_ALL: ALL, NEC_NO: NO}
_NEC_BACK = {ALL: NEC_ALL, NO: NEC_NO}
VARIABLE_PREFIX = "VAR."
MEAN_PREFIX = "MEAN("
"""A category's mean as an argument of a comparison: ``MEAN(CATEGORY.1.4)``."""


class RenderingError(CorpusError):
    """A logical form that has no propositional rendering, or a rendering that cannot be read."""


def formal_word(lexeme: Lexeme) -> str:
    """One word of the formal rendering: ``<gloss>/<lexeme label>``."""
    return f"{lexeme.gloss}/{lexeme.label}"


def formal(lexemes: Iterable[Lexeme]) -> str:
    """The formal rendering of a sequence of lexemes, with one space between words."""
    return " ".join(formal_word(lexeme) for lexeme in lexemes)


# ---------------------------------------------------------------------------------------------
# Formulas
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Atom:
    label: str
    arguments: tuple[str, ...]

    def __str__(self) -> str:
        return f"{self.label}({', '.join(self.arguments)})"


@dataclass(frozen=True)
class Not:
    body: Any

    def __str__(self) -> str:
        return f"NOT {self.body}"


@dataclass(frozen=True)
class Able:
    body: Atom

    def __str__(self) -> str:
        return f"ABLE({self.body})"


def mean_of(category: str) -> str:
    """A category's mean as an argument: ``MEAN(CATEGORY.1.4)``."""
    return f"{MEAN_PREFIX}{category})"


def category_of_mean(argument: str) -> str | None:
    """The category of a ``MEAN(...)`` argument, or None for any other argument."""
    if argument.startswith(MEAN_PREFIX) and argument.endswith(")"):
        return argument[len(MEAN_PREFIX) : -1]
    return None


def pole_of(operator: str, dimension: str) -> str:
    """The pole concept of a comparison: ``SCALARDIM.1.HIGH`` for ``ABOVE``, ``.LOW`` for
    ``BELOW``."""
    return f"{dimension}.{HIGH if operator == ABOVE else LOW}"


def z_text(z: float) -> str:
    """A threshold as the rendering writes it: Python's shortest round-trip form (``1.0``)."""
    return repr(float(z))


@dataclass(frozen=True)
class Comparison:
    """A comparison of scalars (stage b3a): ``ABOVE(dimension, x, class, z)``,
    ``BELOW(dimension, x, class, z)``, or ``GREATER(dimension, x, y)``. An argument is a
    referent, a variable, an instance, or a category mean written ``MEAN(CATEGORY.1.4)``."""

    operator: str
    dimension: str
    arguments: tuple[str, ...]
    standard: str | None = None
    """``ABOVE`` and ``BELOW``: the comparison class, a category or ``ENTITY``, or ``RANGE``
    for a numeric fluent (stage b3b)."""
    z: float | None = None
    """``ABOVE`` and ``BELOW``: the threshold, in standard deviations of the class, or, against
    ``RANGE``, the language's cut as a fraction of the range."""

    def __str__(self) -> str:
        parts = [self.dimension, *self.arguments]
        if self.operator != GREATER:
            assert self.standard is not None and self.z is not None
            parts += [self.standard, z_text(self.z)]
        return f"{self.operator}({', '.join(parts)})"

    @property
    def pole(self) -> str:
        return pole_of(self.operator, self.dimension)


COUNT_OPERATOR_NAMES = {EXACT: "EXACTLY", AT_LEAST: "ATLEAST", AT_MOST: "ATMOST"}
"""The operators of a count (stage d8b, WM.101), by the count's meaning."""
_COUNT_OPERATORS = {name: operator for operator, name in COUNT_OPERATOR_NAMES.items()}
FIRST_ARGUMENT = "FIRST"
SECOND_ARGUMENT = "SECOND"
SIDES = (FIRST_ARGUMENT, SECOND_ARGUMENT)
"""The side of a count over a pair fluent (Jon's ruling WM.186, the stage d8b follow-up): the
argument stands first or second in the pairs counted. Always written for a pair fluent, never
for a kind of part."""


@dataclass(frozen=True)
class Counted:
    """A count (stage d8b, WM.101): ``EXACTLY(2, PART.4, REF.1)``, the number of parts of a
    kind that an individual has, with no side; ``ATMOST(1, PAIRFL.3, VAR.1, FIRST)``, the
    number of an argument's partners in a pair fluent, with the argument first, or second:
    ``ATMOST(1, PAIRFL.3, VAR.1, SECOND)``. The side is always written for a pair fluent (Jon's
    ruling WM.186)."""

    operator: str
    number: int
    label: str
    argument: str
    side: str | None = None

    def __str__(self) -> str:
        parts = [str(self.number), self.label, self.argument]
        if self.side is not None:
            parts.append(self.side)
        return f"{COUNT_OPERATOR_NAMES[self.operator]}({', '.join(parts)})"

    @property
    def second(self) -> bool:
        """Whether the argument stands second in the pairs counted."""
        return self.side == SECOND_ARGUMENT

    @property
    def count(self) -> Count:
        return Count(self.operator, self.number)


@dataclass(frozen=True)
class Report:
    """An event: its label, its tense, its aspect, and what happened. The label is the scene's
    in a test item, which names no event."""

    event: str
    tense: str
    aspect: str
    body: Atom

    def __str__(self) -> str:
        return f"EVENT({self.event}, {self.tense.upper()}, {self.aspect.upper()}, {self.body})"


@dataclass(frozen=True)
class Timed:
    """A state (``HOLDS``), a change (``BECOME``), or what was possible (``ABLE_NOW``) at a
    time point of a scene: the operator, the scene, the time point, the tense, and the atom,
    negated inside for a state or a change (the fluent's value), and outside for ``ABLE_NOW``
    (``Not(Timed(...))``)."""

    operator: str
    scene: str
    time: str
    tense: str
    body: Any

    def __str__(self) -> str:
        return f"{self.operator}({self.scene}, {self.time}, {self.tense.upper()}, {self.body})"


TIMED_OPERATORS = {STATE: "HOLDS", CHANGE: "BECOME", ABLE_NOW: "ABLE_NOW"}
CHANGE_OPERATORS = {INCREASE: "INCREASE", DECREASE: "DECREASE"}
"""The operators of a numeric change (stage b3b), in place of ``BECOME``."""
_LEVEL_OF_OPERATOR = {operator: level for level, operator in TIMED_OPERATORS.items()}
_LEVEL_OF_OPERATOR.update(dict.fromkeys(CHANGE_OPERATORS.values(), CHANGE))
_DIRECTION_OF_OPERATOR = {operator: direction for direction, operator in CHANGE_OPERATORS.items()}


@dataclass(frozen=True)
class BoundEvent:
    """The events of an event type, bound to an event variable in the restrictor of a causal
    statement: ``EVENT(EVENTVAR.1, EVENTTYPE2.1.2(VAR.1, VAR.2))``."""

    variable: str
    body: Atom

    def __str__(self) -> str:
        return f"EVENT({self.variable}, {self.body})"


@dataclass(frozen=True)
class Temporal:
    """What holds at the time point after (``AFTER``) or before (``BEFORE``) a bound event: the
    scope of a causal statement, an atom of a fluent, negated for the value false."""

    operator: str
    variable: str
    body: Any

    def __str__(self) -> str:
        return f"{self.operator}({self.variable}, {self.body})"


CAUSAL_OPERATORS = {EFFECT: "AFTER", PRECONDITION: "BEFORE"}
_KIND_OF_CAUSAL_OPERATOR = {operator: kind for kind, operator in CAUSAL_OPERATORS.items()}
EFFECT_OPERATORS = {RAISES: "RAISES", LOWERS: "LOWERS"}
"""The operators of a numeric effect statement (stage b3b), in place of ``AFTER``."""
_DIRECTION_OF_EFFECT_OPERATOR = {
    operator: direction for direction, operator in EFFECT_OPERATORS.items()
}
_TEMPORAL_OPERATORS = set(CAUSAL_OPERATORS.values()) | set(EFFECT_OPERATORS.values())


@dataclass(frozen=True)
class Described:
    """The descriptions of a sentence about instances (CG.63): the parts in braces, which come
    before the assertion."""

    body: tuple[Any, ...]

    def __str__(self) -> str:
        return "{" + _conjunction(self.body) + "}"


@dataclass(frozen=True)
class Exists:
    variable: str
    body: tuple[Any, ...]

    def __str__(self) -> str:
        return f"EXISTS({self.variable}, {_conjunction(self.body)})"


@dataclass(frozen=True)
class Quantified:
    quantifier: str
    restrictor: tuple[Any, ...]
    scope: Any

    def __str__(self) -> str:
        if self.quantifier in _NEC_OF:
            inner = QUANTIFIER_NAMES[_NEC_OF[self.quantifier]]
            return f"{NEC}({inner}({_conjunction(self.restrictor)}, {self.scope}))"
        name = QUANTIFIER_NAMES[self.quantifier]
        return f"{name}({_conjunction(self.restrictor)}, {self.scope})"


Formula = tuple[Any, ...]
"""A conjunction of formulas, with the descriptions first (:class:`Described`) when the
rendering marks them. A class-level form is one :class:`Quantified`."""


def _conjunction(parts: tuple[Any, ...]) -> str:
    return " AND ".join(str(part) for part in parts)


def write(formula: Formula) -> str:
    """A formula as text: the descriptions in braces, a space, then the assertion."""
    if formula and isinstance(formula[0], Described):
        return f"{formula[0]} {_conjunction(formula[1:])}"
    return _conjunction(formula)


# ---------------------------------------------------------------------------------------------
# From the JSON logical form
# ---------------------------------------------------------------------------------------------


def _pole(pole: str, argument: str, comparison: str | None, z: float | None) -> Comparison:
    """The comparison that a pole adjective states of an argument against a comparison class
    (a category, or the generic noun, for every entity) at the form's threshold."""
    if comparison is None:
        raise RenderingError(f"the pole {pole} has no comparison class")
    if z is None:
        raise RenderingError(f"the pole {pole} has no threshold: the logical form records no z")
    return Comparison(
        pole_operator(pole), pole_dimension(pole), (argument,), comparison_class_of(comparison), z
    )


def _literal(text: str, argument: str, comparison: str | None, z: float | None) -> Any:
    literal = Literal.parse(text)
    if literal.pole:
        return _pole(literal.feature, argument, comparison, z)
    if literal.count is not None:
        # a counted part noun (stage d8b): the count of the kind of part
        return Counted(literal.count.operator, literal.count.number, literal.part, argument)
    atom = Atom(literal.feature, (argument,))
    return atom if literal.positive else Not(atom)


class _Variables:
    def __init__(self) -> None:
        self.count = 0

    def new(self) -> str:
        self.count += 1
        return f"{VARIABLE_PREFIX}{self.count}"


def _term(
    term: dict[str, Any], variable: str, variables: _Variables, z: float | None = None
) -> list[Any]:
    """The restrictor of a category term: its category, its literals (a pole against the
    term's own category, at the form's threshold ``z``), and its relative clauses."""
    category = term["category"]
    parts: list[Any] = [] if category == THING else [Atom(category, (variable,))]
    parts += [_literal(text, variable, category, z) for text in term.get("restriction", ())]
    for clause in term.get("clauses", ()):
        label = clause[LABEL_KEY]
        if clause["kind"] == CAN:
            parts.append(Able(Atom(label, (variable,))))
            continue
        other = variables.new()
        if "patient" in clause:
            body = _term(clause["patient"], other, variables, z)
            body.append(Able(Atom(label, (variable, other))))
        else:
            body = _term(clause["agent"], other, variables, z)
            body.append(Able(Atom(label, (other, variable))))
        parts.append(Exists(other, tuple(body)))
    if not parts:
        parts.append(Atom(THING, (variable,)))
    return parts


def _predication(
    predicate: dict[str, Any],
    subject: str,
    patient: str | None,
    polarity: bool = True,
    report: tuple[str, str, str] | None = None,
    timed: tuple[str, str, str, str] | None = None,
    z: float | None = None,
) -> Any:
    """The proposition of one predicate: an atom, a capacity, an event, a comparison (at the
    form's threshold ``z``), or, with ``timed`` (the level, the scene, the time point, and the
    tense), a state, a change, or what was possible."""
    kind = predicate["kind"]
    label = predicate[_JSON_KEY[kind]]
    if timed is not None:
        level, scene, time, tense = timed
        if kind == STATE_KIND and predicate.get("direction") is not None:
            # a numeric change (stage b3b): INCREASE or DECREASE in place of BECOME
            if level != CHANGE:
                raise RenderingError(f"a change of {label} with a direction is a change")
            operator = CHANGE_OPERATORS[predicate["direction"]]
            return Timed(operator, scene, time, tense, Atom(label, (subject,)))
        if kind in (STATE_KIND, ARRANGEMENT):
            # an arrangement noun (stage d10b) states the fact's atom, as the adjective does
            atom = Atom(label, (subject,))
            return Timed(
                TIMED_OPERATORS[level], scene, time, tense, atom if polarity else Not(atom)
            )
        if kind in PREPOSITIONAL_STATE_KINDS:
            # a pair state or a pair change (stage c4b), or a computed state or change (stage
            # d9a): the fact's atom over the two arguments, negated inside for the value, as a
            # Boolean fluent's is
            if patient is None:
                raise RenderingError(f"the pair fluent {label} has no second argument")
            atom = Atom(label, (subject, patient))
            return Timed(
                TIMED_OPERATORS[level], scene, time, tense, atom if polarity else Not(atom)
            )
        if kind == COMPARISON:
            # a numeric pole at a time point, against RANGE at the language's cut
            cut = predicate.get("cut")
            if cut is None:
                raise RenderingError(f"the numeric pole {label} records no cut")
            body = Comparison(
                pole_operator(label), pole_dimension(label), (subject,), RANGE, float(cut)
            )
            return Timed(
                TIMED_OPERATORS[level], scene, time, tense, body if polarity else Not(body)
            )
        if kind == COMPARATIVE:
            if patient is None:
                raise RenderingError(f"the comparative on {label} has no second argument")
            if not polarity:
                raise RenderingError("a comparative is never negated")
            if low_word(predicate):
                subject, patient = patient, subject
            body = Comparison(GREATER, label, (subject, patient))
            return Timed(TIMED_OPERATORS[level], scene, time, tense, body)
        if kind in (VERB, PLACE_EVENT):
            if patient is None:
                raise RenderingError(f"the verb {label} has no patient")
            atom = Atom(label, (subject, patient))
        else:
            atom = Atom(label, (subject,))
        body = Timed(TIMED_OPERATORS[level], scene, time, tense, atom)
        return body if polarity else Not(body)
    if kind in (STATE_KIND, ARRANGEMENT, *PREPOSITIONAL_STATE_KINDS):
        raise RenderingError(f"the fluent {label} is stated at a time point of a scene")
    if kind == COUNT_KIND:
        # a count (stage d10): EXACTLY(3, PART.4, REF.1), the number of parts of a kind
        count = Count.from_json(predicate["count"])
        if count.operator != EXACT or not polarity:
            raise RenderingError("a count predicate says the exact number of parts, positively")
        return Counted(EXACT, count.number, part_of_count(label), subject)
    if kind == COMPARISON:
        comparison = _pole(label, subject, predicate.get("class"), z)
        return comparison if polarity else Not(comparison)
    if kind == COMPARATIVE:
        if patient is None:
            raise RenderingError(f"the comparative on {label} has no second argument")
        if not polarity:
            raise RenderingError("a comparative is never negated")
        if low_word(predicate):
            subject, patient = patient, subject  # "smaller than": the object is the greater
        return Comparison(GREATER, label, (subject, patient))
    if kind in (VERB, PLACE_EVENT, PLACE_RELATION):
        if patient is None:
            raise RenderingError(f"the verb {label} has no patient")
        atom = Atom(label, (subject, patient))
    else:
        atom = Atom(label, (subject,))
    body: Any = atom
    if report is not None:
        body = Report(report[0], report[1], report[2], atom)
    elif kind in (CAN, VERB, PLACE_EVENT):
        body = Able(atom)
    return body if polarity else Not(body)


def _causal(form: dict[str, Any]) -> Formula:
    """The formula of a causal statement: ``NEC(ALL(EVENT(EVENTVAR.1, <event type>(VAR.1[,
    VAR.2])) [AND <condition>], AFTER|BEFORE(EVENTVAR.1, [NOT] <fluent>(<the role's
    variable>))))``, or with ``RAISES`` or ``LOWERS`` for a numeric effect statement (stage
    b3b). A condition's static literal is an atom of the role's variable, a fluent literal
    ``BEFORE(EVENTVAR.1, <fluent>(<variable>))``, and a numeric pole literal (WM.35) the pole's
    comparison with the range at the literal's cut, ``BEFORE(EVENTVAR.1, ABOVE(NUMFL.1, VAR.1,
    RANGE, 0.75))``."""
    subject, predicate = form["subject"], form["predicate"]
    event_type, role = subject["event"], subject["role"]
    variables = {AGENT: "VAR.1"}
    if not event_type.startswith("EVENTTYPE1."):
        variables[PATIENT] = "VAR.2"
    if role not in variables:
        raise RenderingError(f"{event_type} has no {role}")
    bound = BoundEvent("EVENTVAR.1", Atom(event_type, tuple(variables.values())))
    restrictor: list[Any] = [bound]
    for literal in subject.get("condition", ()):
        if literal["role"] not in variables:
            raise RenderingError(f"{event_type} has no {literal['role']} for a condition")
        label = literal["label"]
        if is_numeric(label):
            # a numeric pole at the language's cut (WM.35): always positive
            if not literal["value"] or "cut" not in literal:
                raise RenderingError(
                    f"a numeric condition ({label}) is the positive pole, and records its cut"
                )
            comparison = Comparison(
                pole_operator(label),
                pole_dimension(label),
                (variables[literal["role"]],),
                RANGE,
                float(literal["cut"]),
            )
            restrictor.append(Temporal(CAUSAL_OPERATORS[PRECONDITION], "EVENTVAR.1", comparison))
            continue
        atom = Atom(label, (variables[literal["role"]],))
        body = atom if literal["value"] else Not(atom)
        if label.startswith(FLUENT_PREFIX):
            restrictor.append(Temporal(CAUSAL_OPERATORS[PRECONDITION], "EVENTVAR.1", body))
        else:
            restrictor.append(body)
    label = predicate[LABEL_KEY]
    if is_pair_label(label) or is_same_label(label) or is_computed_pair_label(label):
        # a pair literal (stage c5a), or a computed literal (stage d9b): the statement's role
        # first, then the other participant
        other = other_role(role)
        if other not in variables:
            raise RenderingError(f"{event_type} has one participant, and {label} relates two")
        atom = Atom(label, (variables[role], variables[other]))
    else:
        atom = Atom(label, (variables[role],))  # a fluent, or SOME of the role (stage c5a)
    direction = predicate.get("direction")
    if direction is not None:
        if predicate["kind"] != EFFECT:
            raise RenderingError("only an effect statement has a direction")
        scope: Any = Temporal(EFFECT_OPERATORS[direction], "EVENTVAR.1", atom)
    else:
        operator = CAUSAL_OPERATORS[predicate["kind"]]
        scope = Temporal(operator, "EVENTVAR.1", atom if predicate["value"] else Not(atom))
    return (Quantified(form["quantifier"], tuple(restrictor), scope),)


def _profile(form: dict[str, Any]) -> Formula:
    """The formula of a profile statement (stage c5a): ``NEC(ALL(PAIRFL.2(VAR.2, VAR.1),
    PAIRFL.2(VAR.1, VAR.2)))`` for the symmetric form, and with ``NOT`` in the scope for the
    asymmetric form. ``VAR.1`` is the subject, the second argument of the restrictor's pair. A
    one-partner statement (stage d8b, WM.90) quantifies over every thing and counts its
    partners: ``NEC(ALL(THING(VAR.1), ATMOST(1, PAIRFL.3, VAR.1, FIRST)))``, with ``SECOND`` for
    the backward functional profile (the side always written, WM.186)."""
    predicate = form["predicate"]
    label = predicate[LABEL_KEY]
    if predicate.get("form") in COUNT_FORMS:
        if form["subject"].get("category") != THING or form["subject"].get("restriction"):
            raise RenderingError("a one-partner profile statement is about every thing")
        count = Count.from_json(predicate["count"])
        scope = Counted(
            count.operator,
            count.number,
            label,
            "VAR.1",
            SECOND_ARGUMENT if predicate["form"] == BACKWARD_PARTNERS else FIRST_ARGUMENT,
        )
        return (Quantified(form["quantifier"], (Atom(THING, ("VAR.1",)),), scope),)
    if form["subject"].get("pair") != label:
        raise RenderingError("a profile statement is about one pair fluent")
    if predicate.get("form") not in (SYMMETRIC, ASYMMETRIC):
        raise RenderingError("a profile statement has a form, symmetric or asymmetric")
    scope: Any = Atom(label, ("VAR.1", "VAR.2"))
    if predicate["form"] == ASYMMETRIC:
        scope = Not(scope)
    return (Quantified(form["quantifier"], (Atom(label, ("VAR.2", "VAR.1")),), scope),)


def _link(form: dict[str, Any]) -> Formula:
    """The formula of a link statement (stage d9b, WM.82): ``NEC(ALL(PAIRFL.2(VAR.1, VAR.2),
    SAME.PAIRFL.5(VAR.1, VAR.2)))`` for an inclusion or a scope, and with ``NOT`` in the scope
    for an exclusion. ``VAR.1`` is the subject, the first argument of the restrictor's pair."""
    predicate = form["predicate"]
    label = predicate[LABEL_KEY]
    subject = form["subject"]
    if "pair" not in subject or subject.get("role") != FIRST_ROLE:
        raise RenderingError("a link statement is about the pairs' first arguments")
    if subject["pair"] == label:
        raise RenderingError("a link relates two symbols")
    scope: Any = Atom(label, ("VAR.1", "VAR.2"))
    if not form["polarity"]:
        scope = Not(scope)
    return (Quantified(form["quantifier"], (Atom(subject["pair"], ("VAR.1", "VAR.2")),), scope),)


def formula(form: dict[str, Any], referents: str = "local", descriptions: str = MARKED) -> Formula:
    """The formula of a JSON logical form. ``referents`` is ``local``, for the referent labels
    of the document (``R.1``), or ``instance``, for the taxonomy's instance labels.
    ``descriptions`` is ``marked``, for the descriptions in braces before the assertion, or
    ``omitted``, for the assertion alone."""
    if referents not in REFERENT_MODES:
        raise ValueError(f"unknown referent labels {referents!r}")
    if descriptions not in DESCRIPTION_MODES:
        raise ValueError(f"unknown descriptions mode {descriptions!r}")
    predicate = form["predicate"]
    z = form.get("z")
    if form["level"] == CLASS:
        if predicate["kind"] == PROFILE:
            return _profile(form)
        if predicate["kind"] == LINK:
            return _link(form)
        if "head" in form["subject"] or predicate["kind"] in CAUSAL_OPERATORS:
            return _causal(form)
        if predicate["kind"] in (COMPARISON, COMPARATIVE):
            # a statement about the category's mean, with no quantifier
            subject = mean_of(form["subject"]["category"])
            patient = None
            if "patient" in predicate:
                patient = mean_of(predicate["patient"]["category"])
            return (_predication(predicate, subject, patient, form["polarity"], z=z),)
        variables = _Variables()
        subject = variables.new()
        restrictor = _term(form["subject"], subject, variables, z)
        patient = None
        if "patient" in predicate:
            patient = variables.new()
            restrictor += _term(predicate["patient"], patient, variables, z)
        scope = _predication(predicate, subject, patient, form["polarity"], z=z)
        return (Quantified(form["quantifier"], tuple(restrictor), scope),)

    def name(mention: dict[str, Any]) -> str:
        if referents == "local" and mention.get("referent") is not None:
            return mention["referent"]
        return mention["instance"]

    def mention_parts(mention: dict[str, Any]) -> list[tuple[Any, bool]]:
        """A noun phrase: its noun, its modifiers, and the propositions of its relative
        clause, each after the noun phrases it brings in, and each with whether it is a
        description (the mention is descriptive) or asserted."""
        argument, noun = name(mention), mention.get("noun")
        descriptive = bool(mention.get("descriptive", False))
        parts: list[Any] = [] if noun is None else [Atom(noun, (argument,))]
        parts += [_literal(text, argument, noun, z) for text in mention.get("restriction", ())]
        found = [(part, descriptive) for part in parts]
        for clause in mention.get("clauses", ()):
            report = None
            if clause.get("event") is not None:
                report = (clause["event"], clause["tense"], clause["aspect"])
            polarity = clause.get("polarity", True)
            if "agent" in clause:
                found += mention_parts(clause["agent"])
                said = _predication(clause, name(clause["agent"]), argument, polarity, report)
                found.append((said, descriptive))
                continue
            other = None
            if "patient" in clause:
                found += mention_parts(clause["patient"])
                other = name(clause["patient"])
            found.append((_predication(clause, argument, other, polarity, report), descriptive))
        return found

    found = mention_parts(form["subject"])
    patient = None
    if "patient" in predicate:
        found += mention_parts(predicate["patient"])
        patient = name(predicate["patient"])
    report = timed = None
    if form["level"] == EVENT:
        # a test item names no event: it is written with the label of its scene
        report = (form["event"] or form["scene"], form["tense"], form["aspect"])
    elif form["level"] in TIMED_LEVELS:
        timed = (form["level"], form["scene"], form["time"], form["tense"])
    main = _predication(
        predicate, name(form["subject"]), patient, form["polarity"], report, timed, z
    )
    # a noun phrase said twice gives the same proposition twice: it is written once, and a
    # part that an asserted mention contributes is asserted
    asserted = tuple(dict.fromkeys(part for part, d in found if not d and part != main))
    described = tuple(
        dict.fromkeys(part for part, d in found if d and part != main and part not in asserted)
    )
    if described and descriptions == MARKED:
        return (Described(described), *asserted, main)
    return (*asserted, main)


def assertion(form: dict[str, Any], referents: str = "local") -> Formula:
    """The formula of a logical form with its descriptions removed: what the ``omitted``
    rendering parses back to."""
    return formula(form, referents, OMITTED)


def propositional(
    form: dict[str, Any], referents: str = "local", descriptions: str = MARKED
) -> str:
    """The propositional rendering of a JSON logical form."""
    return write(formula(form, referents, descriptions))


# ---------------------------------------------------------------------------------------------
# Reading a rendering back
# ---------------------------------------------------------------------------------------------

_TOKEN = re.compile(r"\s*([(),{}]|[^\s(),{}]+)")


class _Parser:
    def __init__(self, text: str) -> None:
        self.text = text
        self.tokens = _TOKEN.findall(text)
        if "".join(self.tokens) != re.sub(r"\s+", "", text):
            raise RenderingError(f"cannot read the rendering {text!r}")
        self.position = 0

    def peek(self) -> str | None:
        return self.tokens[self.position] if self.position < len(self.tokens) else None

    def take(self, expected: str | None = None) -> str:
        token = self.peek()
        if token is None or (expected is not None and token != expected):
            wanted = "more" if expected is None else repr(expected)
            raise RenderingError(
                f"cannot read the rendering {self.text!r}: expected {wanted} and found "
                f"{'the end' if token is None else repr(token)}"
            )
        self.position += 1
        return token

    def conjunction(self) -> tuple[Any, ...]:
        parts = [self.item()]
        while self.peek() == "AND":
            self.take()
            parts.append(self.item())
        return tuple(parts)

    def argument(self) -> str:
        """One argument of a comparison: a label, or a category mean ``MEAN(CATEGORY.1.4)``."""
        token = self.take()
        if token != "MEAN":
            return token
        self.take("(")
        category = self.take()
        self.take(")")
        return mean_of(category)

    def item(self) -> Any:
        word = self.take()
        if word == "NOT":
            return Not(self.item())
        self.take("(")
        if word in OPERATORS:
            dimension = self.take()
            self.take(",")
            first = self.argument()
            self.take(",")
            second = self.argument()
            if word == GREATER:
                self.take(")")
                return Comparison(word, dimension, (first, second))
            self.take(",")
            text = self.take()
            try:
                z = float(text)
            except ValueError:
                raise RenderingError(
                    f"cannot read the rendering {self.text!r}: {text!r} is not a threshold"
                ) from None
            self.take(")")
            return Comparison(word, dimension, (first,), second, z)
        if word == "ABLE":
            body = self.item()
            self.take(")")
            if not isinstance(body, Atom):
                raise RenderingError(f"ABLE wraps an atom in {self.text!r}")
            return Able(body)
        if word in _COUNT_OPERATORS:
            # a count (stage d8b, WM.101): the number, what is counted, the argument, and,
            # over a pair fluent, the argument's side, FIRST or SECOND (WM.186)
            text = self.take()
            if not text.isdigit():
                raise RenderingError(f"{word} counts a number in {self.text!r}, not {text!r}")
            self.take(",")
            label = self.take()
            self.take(",")
            argument = self.take()
            side = None
            if self.peek() == ",":
                self.take()
                side = self.take()
                if side not in SIDES:
                    raise RenderingError(f"{word} takes FIRST or SECOND as its fourth argument")
            if is_pair_label(label) != (side is not None):
                raise RenderingError(
                    f"{word} over a pair fluent names the argument's side, and over a kind of "
                    f"part none, in {self.text!r}"
                )
            self.take(")")
            return Counted(_COUNT_OPERATORS[word], int(text), label, argument, side)
        if word == "EVENT" and is_event_variable(self.peek()):
            variable = self.take()
            self.take(",")
            body = self.item()
            self.take(")")
            if not isinstance(body, Atom):
                raise RenderingError(f"EVENT binds an atom in {self.text!r}")
            return BoundEvent(variable, body)
        if word in _TEMPORAL_OPERATORS:
            variable = self.take()
            self.take(",")
            body = self.item()
            self.take(")")
            inner = body.body if isinstance(body, Not) else body
            if (
                word == CAUSAL_OPERATORS[PRECONDITION]
                and isinstance(body, Comparison)
                and body.standard == RANGE
            ):
                # a numeric condition at the language's cut (WM.35)
                return Temporal(word, variable, body)
            if not is_event_variable(variable) or not isinstance(inner, Atom):
                raise RenderingError(
                    f"{word} holds an atom about an event variable in {self.text!r}"
                )
            if word in _DIRECTION_OF_EFFECT_OPERATOR and isinstance(body, Not):
                raise RenderingError(f"{word} is never negated in {self.text!r}")
            return Temporal(word, variable, body)
        if word == "EVENT":
            event = self.take()
            self.take(",")
            tense = self.take().lower()
            self.take(",")
            aspect = self.take().lower()
            self.take(",")
            body = self.item()
            self.take(")")
            if not isinstance(body, Atom):
                raise RenderingError(f"EVENT reports an atom in {self.text!r}")
            return Report(event, tense, aspect, body)
        if word == "EXISTS":
            variable = self.take()
            self.take(",")
            body = self.conjunction()
            self.take(")")
            return Exists(variable, body)
        if word in _LEVEL_OF_OPERATOR:
            scene = self.take()
            self.take(",")
            time = self.take()
            self.take(",")
            tense = self.take().lower()
            self.take(",")
            body = self.item()
            self.take(")")
            inner = body.body if isinstance(body, Not) else body
            if isinstance(inner, Comparison):
                # a numeric pole or comparative at a time point (stage b3b)
                if word != TIMED_OPERATORS[STATE] or not is_numeric(inner.dimension):
                    raise RenderingError(f"{word} holds no comparison in {self.text!r}")
                if isinstance(body, Not) and inner.operator == GREATER:
                    raise RenderingError(f"a comparative is never negated in {self.text!r}")
            elif not isinstance(inner, Atom) or (
                isinstance(body, Not)
                and (word == TIMED_OPERATORS[ABLE_NOW] or word in _DIRECTION_OF_OPERATOR)
            ):
                raise RenderingError(f"{word} holds an atom in {self.text!r}")
            return Timed(word, scene, time, tense, body)
        if word == NEC:
            inner = self.item()
            self.take(")")
            if not isinstance(inner, Quantified) or inner.quantifier not in _NEC_BACK:
                raise RenderingError(f"NEC wraps ALL or NO in {self.text!r}")
            return Quantified(_NEC_BACK[inner.quantifier], inner.restrictor, inner.scope)
        if word in _QUANTIFIERS:
            restrictor = self.conjunction()
            self.take(",")
            scope = self.item()
            self.take(")")
            return Quantified(_QUANTIFIERS[word], restrictor, scope)
        arguments = [self.take()]
        while self.peek() == ",":
            self.take()
            arguments.append(self.take())
        self.take(")")
        return Atom(word, tuple(arguments))


def parse_propositional(text: str) -> Formula:
    """The formula that a propositional rendering writes: the descriptions in braces, when
    there are any, then the assertion."""
    parser = _Parser(text)
    described: tuple[Any, ...] = ()
    if parser.peek() == "{":
        parser.take()
        described = (Described(parser.conjunction()),)
        parser.take("}")
    parsed = parser.conjunction()
    if parser.peek() is not None:
        raise RenderingError(f"cannot read the rendering {text!r}: {parser.peek()!r} is left over")
    return described + parsed


def _kind(world: World, label: str) -> str:
    """The predicate kind that a concept label belongs to. An event type's kind comes from its
    signature (stage d1: a one-place event type, a place event type, or a two-place event type
    or category); the other kinds are kinds of symbol, the same for every sort, told by the
    label's prefix."""
    if label == SOMEPLACE:
        # the generic noun for places (stage d8a): the subject of a rule statement about places
        return MEMBER
    if world.is_event_type(label):
        return world.event_kind(label)
    if is_part_property(label):
        # a part property feature of the whole (stage d10), before the part prefix
        return PART_PROPERTY_KIND
    for prefix, kind in (
        (PROPERTY_PREFIX, IS),
        (PART_PREFIX, HAS),
        (FLUENT_PREFIX, STATE_KIND),
        (NUMERIC_PREFIX, STATE_KIND),
        (PATIENT_CAPACITY_PREFIX, PROJECTION),  # the place patient capacities share the prefix
        (CATEGORY_PREFIX, MEMBER),
        # phase (c) (stage c4b): a pair fluent's atom is a pair state, and the places'
        # categories and features are named as the entities' are
        (PAIR_PREFIX, PAIR_STATE),
        (SAME_PREFIX, PAIR_STATE),  # SAME on a functional pair fluent (stage c4c, WM.73)
        # the computed facts with a preposition and the adjacency relation (stage d9a)
        *((prefix, COMPUTED_STATE) for prefix in COMPUTED_PAIR_PREFIXES),
        (PLACE_RELATION_PREFIX, PLACE_RELATION),
        (PLACE_CATEGORY_PREFIX, MEMBER),
        (PLACE_PROPERTY_PREFIX, IS),
        (PLACE_PART_PREFIX, HAS),
    ):
        if label.startswith(prefix):
            return kind
    if is_scalar_pole(label):
        raise RenderingError(f"a scalar pole is written as a comparison, not as the atom {label}")
    raise RenderingError(f"unknown kind of concept {label!r}")


def _read_term(world: World, variable: str, parts: tuple[Any, ...]) -> CategoryTerm:
    """The category term that the restrictor's parts about one variable describe."""
    category = THING
    literals: list[Literal] = []
    clauses: list[Clause] = []
    for part in parts:
        if isinstance(part, Exists):
            link = part.body[-1]
            if not isinstance(link, Able):
                raise RenderingError("a relative clause ends with the relation to its head")
            agent, patient = link.body.arguments
            other = _read_term(world, part.variable, part.body[:-1])
            if agent == variable:
                clauses.append(Clause(VERB, link.body.label, patient=other))
            else:
                clauses.append(Clause(VERB, link.body.label, agent=other))
        elif isinstance(part, Able):
            clauses.append(Clause(CAN, part.body.label))
        elif isinstance(part, Comparison):
            if part.operator == GREATER:
                raise RenderingError("a restriction holds poles, not comparatives")
            literals.append(Literal(part.pole))
        elif isinstance(part, Counted):
            # a counted part noun (stage d8b): the count of a kind of part
            if not part.label.startswith(PART_PREFIX) or part.side is not None:
                raise RenderingError("a restriction counts the parts of a kind")
            literals.append(Literal(f"{COUNT_MARK}{part.label}", True, part.count))
        else:
            positive = not isinstance(part, Not)
            atom = part if positive else part.body
            if atom.label in (THING, SOMEPLACE):
                # a generic noun stands alone in the restrictor when the term has no literal
                # (a rule statement about an unconditional capacity, "things can swim")
                category = atom.label
            elif _kind(world, atom.label) == MEMBER:
                category = atom.label
            else:
                literals.append(Literal(atom.label, positive))
    return CategoryTerm(category, tuple(literals), tuple(clauses))


def _mentions(part: Any, variable: str) -> bool:
    """Whether a part of a restrictor is about a variable."""
    if isinstance(part, Exists):
        return variable in part.body[-1].body.arguments
    if isinstance(part, Counted):
        return part.argument == variable
    while isinstance(part, Not | Able):
        part = part.body
    return part.arguments[0] == variable


def _comparison_proposition(
    body: Comparison, polarity: bool, names: Mapping[str, str]
) -> Proposition:
    """The proposition of a comparison: a pole of a referent (or a category's mean) against
    its comparison class, or a comparative between two referents (or two means)."""
    first = body.arguments[0]
    category = category_of_mean(first)
    if body.operator == GREATER:
        other = body.arguments[1]
        if not polarity:
            raise RenderingError("a comparative is never negated")
        if category is not None:
            second = category_of_mean(other)
            if second is None:
                raise RenderingError("a comparative compares two means, or two referents")
            return Proposition(
                CLASS,
                CategoryTerm(category),
                Predicate(COMPARATIVE, body.dimension, CategoryTerm(second)),
                True,
                None,
            )
        return Proposition(
            INSTANCE,
            names.get(first, first),
            Predicate(COMPARATIVE, body.dimension, names.get(other, other)),
            True,
        )
    predicate = Predicate(COMPARISON, body.pole, comparison=body.standard)
    if category is not None:
        return Proposition(CLASS, CategoryTerm(category), predicate, polarity, None)
    return Proposition(INSTANCE, names.get(first, first), predicate, polarity)


def _causal_proposition(main: Quantified) -> Proposition:
    """The causal statement that a quantified formula with a temporal scope says: the bound
    event, the condition's literals beside it (stage b3b), and the scope's effect or
    precondition, Boolean or numeric."""
    scope = main.scope
    assert isinstance(scope, Temporal)
    bound = [part for part in main.restrictor if isinstance(part, BoundEvent)]
    if len(bound) != 1 or main.restrictor[0] is not bound[0] or bound[0].variable != scope.variable:
        raise RenderingError("a causal statement binds one event first, which its scope is about")
    event = bound[0].body

    def role_of(argument: str) -> str:
        if argument not in event.arguments:
            raise RenderingError(f"{scope.operator} is about a participant of the event")
        return AGENT if event.arguments.index(argument) == 0 else PATIENT

    condition: list[Condition] = []
    for part in main.restrictor[1:]:
        if isinstance(part, Temporal):
            if part.operator != CAUSAL_OPERATORS[PRECONDITION] or part.variable != scope.variable:
                raise RenderingError("a fluent or numeric condition holds BEFORE the event")
            literal = part.body
        else:
            literal = part
        if isinstance(literal, Comparison):
            # a numeric pole at the language's cut (WM.35): ABOVE or BELOW against RANGE
            if (
                not isinstance(part, Temporal)
                or literal.standard != RANGE
                or len(literal.arguments) != 1
            ):
                raise RenderingError(
                    "a numeric condition is a pole against RANGE, held BEFORE the event"
                )
            condition.append(Condition(role_of(literal.arguments[0]), literal.pole, True))
            continue
        positive = not isinstance(literal, Not)
        atom = literal if positive else literal.body
        if not isinstance(atom, Atom) or len(atom.arguments) != 1:
            raise RenderingError("a condition is a literal about one participant of the event")
        condition.append(Condition(role_of(atom.arguments[0]), atom.label, positive))
    value = not isinstance(scope.body, Not)
    atom = scope.body if value else scope.body.body
    role = role_of(atom.arguments[0])
    two = (
        is_pair_label(atom.label) or is_same_label(atom.label) or is_computed_pair_label(atom.label)
    )
    if len(atom.arguments) != (2 if two else 1):
        raise RenderingError(
            f"{atom.label} takes {'two arguments' if two else 'one argument'} in a causal statement"
        )
    if two and role_of(atom.arguments[1]) == role:
        raise RenderingError(f"{atom.label} relates the two participants of the event")
    if (
        (is_some_label(atom.label) or is_someof_label(atom.label))
        and scope.operator != CAUSAL_OPERATORS[PRECONDITION]
        and value
    ):
        # the one effect on SOME is the automatic ending (stage d9b), which is negative
        raise RenderingError(f"{atom.label} is a precondition, or an ending: no effect adds it")
    if scope.operator in _DIRECTION_OF_EFFECT_OPERATOR:
        predicate = Predicate(
            EFFECT, atom.label, direction=_DIRECTION_OF_EFFECT_OPERATOR[scope.operator]
        )
    else:
        kind = _KIND_OF_CAUSAL_OPERATOR[scope.operator]
        predicate = Predicate(kind, atom.label, value=value)
    return Proposition(
        CLASS, EventTerm(event.label, role, tuple(condition)), predicate, True, main.quantifier
    )


def _is_profile(main: Quantified) -> bool:
    """Whether a quantified formula is a profile statement (stage c5a): its restrictor is one
    atom of a pair fluent over two variables."""
    restrictor = main.restrictor
    return (
        len(restrictor) == 1
        and isinstance(restrictor[0], Atom)
        # a pair fluent, or (stage d11a) a chain fact's asymmetric statement
        and (is_pair_label(restrictor[0].label) or is_chain_label(restrictor[0].label))
        and len(restrictor[0].arguments) == 2
    )


def _counted_profile_proposition(main: Quantified) -> Proposition:
    """The one-partner profile statement (stage d8b, WM.90) that a quantified formula over
    every thing with a count of partners in its scope says."""
    scope = main.scope
    assert isinstance(scope, Counted)
    if (
        main.restrictor != (Atom(THING, (scope.argument,)),)
        or not is_pair_label(scope.label)
        or scope.side is None
    ):
        raise RenderingError(
            "a one-partner profile statement counts the partners of every thing in a pair "
            "fluent, on one side"
        )
    form = BACKWARD_PARTNERS if scope.second else PARTNERS
    return Proposition(
        CLASS,
        CategoryTerm(THING),
        Predicate(PROFILE, scope.label, form=form, count=scope.count),
        True,
        main.quantifier,
    )


def _profile_proposition(main: Quantified) -> Proposition:
    """The profile statement that a quantified formula over the pairs of a pair fluent says:
    the same pair fluent the other way round in its scope, negated for the asymmetric form."""
    pair = main.restrictor[0]
    positive = not isinstance(main.scope, Not)
    atom = main.scope if positive else main.scope.body
    if (
        isinstance(atom, Atom)
        and atom.label != pair.label
        and atom.arguments == pair.arguments
        and len(atom.arguments) == 2
    ):
        # a link statement (stage d9b): another symbol over the same two arguments, negated
        # for an exclusion
        return Proposition(
            CLASS,
            PairTerm(pair.label, FIRST_ROLE),
            Predicate(LINK, atom.label),
            positive,
            main.quantifier,
        )
    if (
        not isinstance(atom, Atom)
        or atom.label != pair.label
        or atom.arguments != (pair.arguments[1], pair.arguments[0])
    ):
        raise RenderingError(
            "a profile statement says the pair of its restrictor the other way round, and a "
            "link statement another symbol over the same arguments"
        )
    form = SYMMETRIC if positive else ASYMMETRIC
    return Proposition(
        CLASS,
        PairTerm(pair.label),
        Predicate(PROFILE, pair.label, form=form),
        True,
        main.quantifier,
    )


def proposition_of(
    formula: Formula, world: World, referents: Mapping[str, str] | None = None
) -> Proposition:
    """The proposition of a formula: the whole logical form of a class-level sentence, and the
    proposition of the main clause of a sentence about instances, which is the last part of the
    conjunction (the descriptions in braces take no part). ``world`` tells the kind of every
    event type by its signature (stage d1); ``referents`` gives the instance of every referent
    label, for the ``local`` labels."""
    names = referents or {}
    main = formula[-1]
    if isinstance(main, Quantified) and isinstance(main.scope, Temporal):
        return _causal_proposition(main)
    if isinstance(main, Quantified) and _is_profile(main):
        return _profile_proposition(main)
    if isinstance(main, Quantified) and isinstance(main.scope, Counted):
        if main.scope.label.startswith(PART_PREFIX):
            # a count of parts at the class level (stage d10), "dogs have four legs"
            variable = main.scope.argument
            subject = _read_term(
                world, variable, tuple(p for p in main.restrictor if _mentions(p, variable))
            )
            predicate = Predicate(
                COUNT_KIND, f"{COUNT_MARK}{main.scope.label}", count=main.scope.count
            )
            return Proposition(CLASS, subject, predicate, True, main.quantifier)
        return _counted_profile_proposition(main)
    if isinstance(main, Quantified):
        scope = main.scope
        polarity = not isinstance(scope, Not)
        scope = scope if polarity else scope.body
        atom = scope.body if isinstance(scope, Able) else scope
        subject_variable = atom.arguments[0]
        kind = _kind(world, atom.label)
        patient = None
        if kind in (VERB, PLACE_EVENT, PLACE_RELATION):
            # a relation fact: a two-place event type, (stage c5b) a place event type with a
            # category of places as its patient, or (stage d9b) the adjacency of two
            # categories of places
            variable = atom.arguments[1]
            patient = _read_term(
                world, variable, tuple(p for p in main.restrictor if _mentions(p, variable))
            )
        subject = _read_term(
            world,
            subject_variable,
            tuple(p for p in main.restrictor if _mentions(p, subject_variable)),
        )
        return Proposition(
            CLASS, subject, Predicate(kind, atom.label, patient), polarity, main.quantifier
        )
    polarity = not isinstance(main, Not)
    body = main if polarity else main.body
    if isinstance(body, Counted):
        # a count of an instance's parts (stage d10), "the dog had three legs"
        if not body.label.startswith(PART_PREFIX) or body.side is not None:
            raise RenderingError("a count about an instance counts the parts of a kind")
        subject = names.get(body.argument, body.argument)
        predicate = Predicate(COUNT_KIND, f"{COUNT_MARK}{body.label}", count=body.count)
        return Proposition(INSTANCE, subject, predicate, polarity)
    if isinstance(body, Comparison):
        return _comparison_proposition(body, polarity, names)
    if isinstance(body, Timed):
        level = _LEVEL_OF_OPERATOR[body.operator]
        inner = body.body
        if isinstance(inner, Not):
            polarity, inner = False, inner.body
        when = {"scene": body.scene, "time": body.time, "tense": body.tense}
        if isinstance(inner, Comparison):
            # a numeric pole or comparative at a time point (stage b3b)
            first = names.get(inner.arguments[0], inner.arguments[0])
            if inner.operator == GREATER:
                other = names.get(inner.arguments[1], inner.arguments[1])
                predicate = Predicate(COMPARATIVE, inner.dimension, other)
            else:
                predicate = Predicate(COMPARISON, inner.pole, comparison=inner.standard)
            return Proposition(level, first, predicate, polarity, **when)
        kind = _kind(world, inner.label)
        subject = names.get(inner.arguments[0], inner.arguments[0])
        patient = None
        if kind in TWO_PLACE_KINDS:
            patient = names.get(inner.arguments[1], inner.arguments[1])
        direction = _DIRECTION_OF_OPERATOR.get(body.operator)
        return Proposition(
            level,
            subject,
            Predicate(kind, inner.label, patient, direction=direction),
            polarity,
            **when,
        )
    atom = body.body if isinstance(body, Able | Report) else body
    kind = _kind(world, atom.label)
    subject = names.get(atom.arguments[0], atom.arguments[0])
    patient = None
    if kind in TWO_PLACE_KINDS:
        patient = names.get(atom.arguments[1], atom.arguments[1])
    predicate = Predicate(kind, atom.label, patient)

    if isinstance(body, Report):
        return Proposition(
            EVENT,
            subject,
            predicate,
            scene=scene_of(body.event),
            event=event_of(body.event),
            tense=body.tense,
            aspect=body.aspect,
        )
    return Proposition(INSTANCE, subject, predicate, polarity)
