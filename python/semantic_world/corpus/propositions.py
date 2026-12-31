"""Layer 2: propositions. Logical forms, and the tests of their truth.

A proposition is a logical form with a level, a polarity, and a truth grounding. This module
holds the logical forms of the three levels, and :class:`Truth`, which checks any logical form
against the world and, for the event level, against the scenes.

**Class level.** The subject is a :class:`CategoryTerm`: a category, or the generic ``THING``,
with a restriction of literals. Its *subject set* is the set of instances below the category that
satisfy the restriction. A proposition with an empty subject set is vacuous, and is never valid.
The quantifier is one of ``nec_all``, ``all``, ``most``, ``some``, ``no``, and ``nec_no``
(``docs/specs/WORLD_AND_LANGUAGE.md``, "Quantifiers"):

- ``all``: every member of the subject set has the predicate, and ``no``: none does. Both are
  extensional, and both are available for every predicate;
- ``nec_all``: the rules guarantee the predicate for the subject (the fixed test), and
  ``nec_no`` the same with the predicate fixed at 0. ``nec_all`` implies ``all``, because a
  subject set is never empty. The ``nec`` quantifiers apply to one-place predicates only:
  PROPERTY and PART features, one-place capacities, and membership. Relation facts and patient
  capacities take the extensional quantifiers only, because no fixed test exists for them;
- ``most``: more than half of the subject set. ``some``: at least one member.

Membership ("penguins are birds") is ``nec_all`` by construction, and a rule statement is always
``nec_all``. A class-level scalar pole is a statement about the category's mean, not a
quantification over its members, and has no quantifier.

**Comparisons of scalars** (``docs/specs/WORLD_AND_LANGUAGE.md``, "Phase (b): the corpus", stage
b3a). A relative gradable adjective ("big") is a comparison: a predicate of kind ``comparison``
whose label is the pole concept (``SCALARDIM.1.HIGH``) and whose operator is ``ABOVE`` (the high
pole) or ``BELOW`` (the low pole), with its comparison class. At the instance level the referent
is compared with the category its noun names, ``ABOVE(SCALARDIM.1, REF.1, CATEGORY.1.5, z)``; at
the class level the category's mean is compared with an ancestor, or with ``ENTITY`` (every
entity) for a top-level category, ``ABOVE(SCALARDIM.1, MEAN(CATEGORY.1.4), CATEGORY.1, z)``, a
statement about the category with no quantifier. The threshold ``z`` is the language's
(``scalar_adjectives.z``), in standard deviations of the comparison class; every logical form
with a pole records it, and the truth tests judge every comparison with the world's runtime
functions (``above``, ``below``) over the world's comparison classes. A comparative ("bigger
than") is a predicate of kind ``comparative`` whose label is the dimension and whose patient is
the other argument: ``GREATER(SCALARDIM.1, REF.1, REF.2)`` says that the subject's value exceeds
the patient's, strictly, and at the class level ``GREATER(SCALARDIM.1, MEAN(CATEGORY.1.2),
MEAN(CATEGORY.1.5))`` compares two categories' means. ``GREATER`` is the only comparative
operator: "smaller than" is the language's word for ``GREATER`` with its arguments in the other
order. A comparative is never negated.

**Numeric fluents** (stage b3b). A numeric fluent's two words are absolute adjectives, judged
against the ends of its range at the language's cuts (``numeric_adjectives.cut_high`` and
``cut_low``): a numeric pole is a predicate of kind ``comparison`` whose label is the pole
(``NUMFL.1.HIGH``), whose comparison class is ``RANGE``, and whose operator is ``ABOVE`` or
``BELOW``, stated at a time point of a scene, ``HOLDS(SCENE.8, TIME.2, PAST, ABOVE(NUMFL.1,
REF.1, RANGE, 0.75))``. A numeric comparative compares two participants at a time point,
``HOLDS(SCENE.8, TIME.2, PAST, GREATER(NUMFL.1, REF.1, REF.2))``. A numeric change is a
predicate of kind ``state`` whose label is the fluent and whose ``direction`` is ``increase`` or
``decrease``: ``INCREASE(SCENE.8, TIME.2, PAST, NUMFL.1(REF.1))`` says that the value at the
next time point exceeds the value at the time point, whatever moved it. A numeric effect
statement is a predicate of kind ``effect`` whose label is the fluent and whose ``direction`` is
``raises`` or ``lowers``: ``NEC(ALL(EVENT(EVENTVAR.1, EVENTTYPE2.1.2(VAR.1, VAR.2)),
LOWERS(EVENTVAR.1, NUMFL.1(VAR.1))))`` says that the event type's effect subtracts from the
fluent (decision 28). A numeric threshold is never stated (decision 23), except as the
condition of a conditional statement when it is exactly the language's cut, ``> cut_high`` or
``<= cut_low``, which the numeric adjective says (WM.35): ``BEFORE(EVENTVAR.1, ABOVE(NUMFL.1,
VAR.1, RANGE, 0.75))`` in the restrictor.

**Conditional causal statements** (stage b3b). The condition of a conditional effect joins the
event term: ``EventTerm(event_type, role, condition)``, with the condition a tuple of
:class:`Condition` literals, each a static feature or a Boolean fluent of a role with a value.
The restrictor of the rendering holds them beside the bound event: ``NEC(ALL(EVENT(EVENTVAR.1,
EVENTTYPE2.1.2(VAR.1, VAR.2)) AND PROPERTY.4(VAR.2), AFTER(EVENTVAR.1, BOOLFL.3(VAR.2))))``, a
static literal as an atom and a fluent literal as ``BEFORE(EVENTVAR.1, BOOLFL.2(VAR.2))``. The
statement is true exactly when every event type below its event type has the effect with that
condition; the statement without its condition is false, because the definition guarantees the
effect only when the condition held.

**Polarity.** A negative proposition denies its predicate: ``most`` with a negative polarity
says that most members of the subject set lack the predicate. ``no`` and ``nec_no`` replace
sentence negation, so they always have a positive polarity in the logical form, and ``all`` and
``nec_all`` never have a negative one.

**Instance level.** The subject is an instance, and truth is read from the instance's values.

**Relative clauses.** A category term can also be restricted by relative clauses, which are
restrictive: "penguins that can swim" are the penguins able to swim, "owls that eat mice" are
the owls that can eat at least one mouse, and "mice that owls eat" are the mice that at least
one owl can eat. No fixed test exists for such a subject, so it takes the extensional
quantifiers only.

**Event level.** The proposition says that something happened in a scene: the subject is the
agent, and the predicate is a one-place event type, or a two-place event type with a patient
instance. The event type can be the event's own or a category above it, as a noun can name a
category above a leaf. The proposition is true when such an event occurred in the scene. An
event-level proposition is never negated. Its tense is the corpus's
(``propositions.events.tense``). Its aspect belongs to the report, not to the event: both
aspects are true of any event that occurred (CG.64). Its grounding says whether the binding is
``able`` (the requirement holds) and ``legal`` (the binding was legal at some time point of the
scene), which is what tells an impossible false test item from one that merely did not happen.

**State, change, and ``able_now`` levels** (``docs/specs/WORLD_AND_LANGUAGE.md``, "States and
changes" and "'Can': what is held fixed"). All three are about one participant of a scene at a
time point, and take the scene's tense and no aspect:

- a *state* says that a fluent, base or derived, held of the subject at the time point:
  ``HOLDS(SCENE.8, TIME.2, PAST, BOOLFL.3(REF.1))``, or with ``NOT`` the negative state;
- a *change* says that the fluent was false at the time point and true at the next, or the
  reverse: ``BECOME(SCENE.8, TIME.2, PAST, BOOLFL.3(REF.1))``. A change says nothing of its
  cause; the grounding records the event of the step whose own effect made it, when one did;
- an *able_now* proposition says that the binding was legal at the time point, the state of
  the scene held fixed: ``ABLE_NOW(SCENE.8, TIME.2, PAST, EVENTTYPE2.1.2(REF.1, REF.2))``. The
  negative one with the requirement true says that a precondition blocked the event.

Their truth is read from the scene's history, replayed through the runtime.

**Causal statements** (``docs/specs/WORLD_AND_LANGUAGE.md``, "Causal statements") are class-level
and timeless: what events of an event type do and what they need. The subject is an
:class:`EventTerm`, the things that take a role in events of an event type ("things that things
catch"), the predicate is an *effect* or a *precondition* of a base fluent with a value, and the
quantifier is ``nec_all``, because the definition guarantees the statement:
``NEC(ALL(EVENT(EVENTVAR.1, EVENTTYPE2.1.2(VAR.1, VAR.2)), AFTER(EVENTVAR.1, BOOLFL.3(VAR.2))))``.
An effect statement is true exactly when the event type has that effect, and a precondition
statement exactly when its precondition holds that literal; a statement about a category of
event types is true when every event type below the category has the entry. The polarity is
always positive: the value is in the predicate.

**Pair literals at the class level** (stage c5a, ``docs/specs/WORLD_PHASE_C.md``, "Class
level"). A causal statement can state a pair literal of the definition: its predicate's label
is then a pair fluent (``PAIRFL.2``: the pair from the subject's role to the other participant,
``AFTER(EVENTVAR.1, PAIRFL.2(VAR.1, VAR.2))`` for an add and with ``NOT`` for a delete or a
required absence), ``SAME`` on a functional pair fluent (``SAME.PAIRFL.5``, a precondition
only), or ``SOME`` on a pair fluent between entities (``SOME.PAIRFL.2``, a precondition only:
the subject's role has at least one partner, ``BEFORE(EVENTVAR.1, NOT SOME.PAIRFL.2(VAR.1))``).
The event type can be a place event type, whose other participant is a place and whose
statements are about its agent. A symmetric pair fluent's pair holds both ways, so the
statement about either role is true, and so is a ``SAME`` statement about either role. A
``SOMEOF`` literal is the entry of no statement (WM.55), and an effect whose condition holds a
pair literal is the entry of no statement, conditional or not (WM.59). A **profile statement**
(:class:`PairTerm`, predicate kind ``profile``) states a pair fluent's symmetry: ``NEC(ALL(
PAIRFL.2(VAR.2, VAR.1), PAIRFL.2(VAR.1, VAR.2)))`` for a symmetric pair fluent, and with ``NOT``
in the scope for an asymmetric one; it is true exactly when the definition records that
symmetry.

**The language's words** decide what a proposition's words mean, never what the proposition
means: which quantifiers "all" and "no" express (``quantifiers.universal_words``), the least
share at which a speaker says "most" (``quantifiers.most.usage_min``), and the implicature of
"some" (``quantifiers.some.exclude_all``). :class:`Truth` answers both questions: whether a
proposition is true, and whether a document can state it (``felicitous``).
"""

from __future__ import annotations

import dataclasses
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from semantic_world.corpus.config import VACUOUS, Config
from semantic_world.corpus.errors import CorpusError
from semantic_world.corpus.histories import (
    SceneEvent,
    event_of,
    scene_events,
    scene_of,
    time_index,
    time_label,
)
from semantic_world.corpus.lexicon import BACKWARD_SUFFIX, NUMBER_WORDS, arrangement_noun
from semantic_world.corpus.world import (
    ENTITY,
    EVERYPLACE,
    FLUENT_PREFIX,
    NUMERIC_PREFIX,
    PAIR_PREFIX,
    PART_PREFIX,
    PLACE_PART_PREFIX,
    PLACE_PROPERTY_PREFIX,
    PLACE_SCALAR_PREFIX,
    PROPERTY_PREFIX,
    SAME_PREFIX,
    SCALAR_PREFIX,
    SOMEPLACE,
    THING,
    World,
    count_key,
    is_part_property,
    part_and_property,
    part_of_count,
)
from semantic_world.taxonomy.rules import CONE_ENUMERATION_LIMIT
from semantic_world.world.computed import (
    CHAIN,
    CHAIN_PREFIX,
    PARTNER_RELATED_TO,
    PARTNERS_PREFIX,
    PARTNERS_RELATED,
    VIA_PREFIX,
    VIAOF_PREFIX,
    WITH_INFIX,
    parse_label,
)
from semantic_world.world.errors import WorldError
from semantic_world.world.history import History, replay
from semantic_world.world.links import EXCLUSION as EXCLUSION_LINK
from semantic_world.world.links import INCLUSION as INCLUSION_LINK
from semantic_world.world.links import SCOPE as SCOPE_LINK
from semantic_world.world.pair_fluents import transitive_closure
from semantic_world.world.runtime import (
    RANGE,
    Mean,
    State,
    above,
    below,
    comparison_classes,
    derive,
    greater,
    legal,
    legal_bindings,
    precondition_literal_values,
    relation_matrix,
)
from semantic_world.world.sorts import ENTITY_SORT, PLACE_SORT

CLASS = "class"
INSTANCE = "instance"
EVENT = "event"
STATE = "state"
CHANGE = "change"
ABLE_NOW = "able_now"
LEVELS = (CLASS, INSTANCE, EVENT, STATE, CHANGE, ABLE_NOW)
TIMED_LEVELS = (STATE, CHANGE, ABLE_NOW)
"""The levels whose proposition is about one time point of a scene."""

NEC_ALL = "nec_all"
ALL = "all"
MOST = "most"
SOME = "some"
NO = "no"
NEC_NO = "nec_no"
QUANTIFIERS = (NEC_ALL, ALL, MOST, SOME, NO, NEC_NO)
POSITIVE_ORDER = (NEC_ALL, ALL, MOST, SOME)
"""The quantifiers of a positive fact, strongest first."""
NEGATIVE_ORDER = (NEC_NO, NO, MOST, SOME)
"""The quantifiers of a negative fact, strongest first: ``no`` and ``nec_no`` with a positive
polarity, ``most`` and ``some`` with a negative one."""
NEC_QUANTIFIERS = (NEC_ALL, NEC_NO)
UNIVERSALS = (NEC_ALL, ALL, NO, NEC_NO)
COUNTERPART = {NEC_ALL: NEC_NO, NEC_NO: NEC_ALL, ALL: NO, NO: ALL, MOST: MOST, SOME: SOME}
"""Each quantifier's counterpart for a fact of the other polarity."""

IS = "property"
"""The kind of a PROPERTY predicate (the constant keeps the name of the old ``is`` kind)."""
HAS = "part"
"""The kind of a PART predicate (the old ``has`` kind)."""
CAN = "event_type1"
"""The kind of a one-place event-type predicate (the old ``can`` kind)."""
COMPARISON = "comparison"
"""The kind of a scalar pole's predicate: a relative gradable adjective, a comparison of the
subject (or its category's mean) with a comparison class (``ABOVE`` or ``BELOW``)."""
COMPARATIVE = "comparative"
"""The kind of a comparative's predicate: ``GREATER``, the subject's value against the
patient's on one dimension."""
ABOVE = "ABOVE"
BELOW = "BELOW"
GREATER = "GREATER"
OPERATORS = (ABOVE, BELOW, GREATER)
"""The operators of the comparisons, as the propositional rendering writes them."""
HIGH = "HIGH"
LOW = "LOW"
INCREASE = "increase"
DECREASE = "decrease"
CHANGE_DIRECTIONS = (INCREASE, DECREASE)
"""The directions of a numeric change (stage b3b): the value at the next time point is greater
than, or less than, the value at the time point."""
RAISES = "raises"
LOWERS = "lowers"
EFFECT_DIRECTIONS = (RAISES, LOWERS)
"""The directions of a numeric effect statement (stage b3b): the event type's effect adds to the
fluent, or subtracts from it."""
DIRECTIONS = CHANGE_DIRECTIONS + EFFECT_DIRECTIONS
MEMBER = "member"
PROJECTION = "patient_capacity"
"""The kind of a patient-capacity predicate (the old ``projection`` kind)."""
VERB = "event_type2"
"""The kind of a two-place event-type predicate (the old ``verb`` kind)."""
STATE_KIND = "state"
"""The kind of a fluent predicate: a state (``HOLDS``) or a change (``BECOME``)."""
EFFECT = "effect"
"""The kind of the predicate of an effect statement: after every event of the subject's event
type, the participant in the subject's role has the fluent's value (``AFTER``)."""
PRECONDITION = "precondition"
"""The kind of the predicate of a precondition statement: before every event of the subject's
event type, the participant in the subject's role has the fluent's value (``BEFORE``)."""
PAIR_STATE = "pair_state"
"""The kind of a pair fluent's predicate (stage c4b, ``docs/specs/WORLD_PHASE_C.md``, "Instance
level"): a pair state between two entities, or from an entity to a place, at a time point of a
scene, with the pair fluent as its ``label`` and the second argument as its ``patient``, as the
timed comparative carries its patient: ``HOLDS(SCENE.8, TIME.2, PAST, PAIRFL.2(REF.1, REF.2))``;
with ``become`` a change, ``BECOME(SCENE.8, TIME.2, PAST, NOT PAIRFL.5(REF.1, REF.3))``."""
COMPUTED_STATE = "computed_state"
"""The kind of a computed fact's predicate (stage d9a, ``docs/specs/WORLD_PHASE_D.md``, "Instance
level"): a state or a change of a computed fact with a preposition, of form 1 or 3
(``PARTNERS.PAIRFL.k.R``, ``VIA.PAIRFL.k.R``, ``VIAOF.PAIRFL.k.R``), from an entity to an entity
or a place, at a time point of a scene, judged from the replayed state as a pair state is:
``HOLDS(SCENE.8, TIME.2, PAST, VIA.PAIRFL.5.PLACERELATION.ADJACENT(REF.1, REF.3))``, "the owl
was next to the desert"; with ``become`` a change. ``SAME`` stays a ``pair_state`` (stage c4c),
and the chain facts (form 4) wait for stage d11."""
PLACE_RELATION = "place_relation"
"""The kind of the adjacency relation's predicate (stage d9a): a static relation between two
places, ``PLACERELATION.ADJACENT(PLACE.1.2, PLACE.2.1)``, "the desert was next to the meadow",
at the instance level with a place as its subject and another place as its patient, and since
stage d9b at the class level with a category of places as its subject and another as its
patient ("most deserts are next to meadows", ``MOST(PLACECATEGORY.1.2(VAR.1),
PLACERELATION.ADJACENT(VAR.1, PLACECATEGORY.1.3))``), with the extensional quantifiers alone."""
PLACE_EVENT = "place_event_type"
"""The kind of a place event type's predicate (stage c4b): an event of a move or an act at a
place, a transitive verb whose patient is a place, ``EVENT(SCENE.8.EVENTINSTANCE.4, PAST,
SIMPLE, PLACEEVENTTYPE.2(REF.1, REF.3))``. The key is the world's symbol kind."""
PROFILE = "profile"
"""The kind of the predicate of a profile statement (stage c5a, ``WORLD_PHASE_C.md``, "Class
level", ruling 5b): what a pair fluent's symmetry guarantees of every pair, at every time point.
Its ``form`` is ``symmetric`` ("things that things are near are near them", ``NEC(ALL(PAIRFL.2(
VAR.2, VAR.1), PAIRFL.2(VAR.1, VAR.2)))``) or ``asymmetric`` ("things that things are above are
not above them", with ``NOT`` in the scope)."""
LINK = "link"
"""The kind of the predicate of a link statement (stage d9b, ``WORLD_PHASE_D.md``, "Class
level", WM.82): what a link between two pair fluents guarantees of every pair of the first, at
every time point. The subject is a pair term over the first pair fluent's first argument ("things
that are near things"), and the predicate the second symbol's preposition with the bound pronoun:
an inclusion or a scope is positive ("are at the same place as them", ``NEC(ALL(PAIRFL.2(VAR.1,
VAR.2), SAME.PAIRFL.5(VAR.1, VAR.2)))``), and an exclusion negative ("do not chase them", with
``NOT`` in the scope)."""
PART_PROPERTY_KIND = "part_property"
"""The kind of a part property predicate (stage d10, ``WORLD_PHASE_D.md``, "Instance level" and
"Class level", WM.91): a gated feature of the whole, ``PART.5.PARTPROPERTY.2``, "has `PART.5`,
and the part has `PARTPROPERTY.2`", said with the part noun and the shared adjective, "the owl
had long wings", "birds have long wings" (``NEC(ALL(CATEGORY.3(VAR.1), PART.5.PARTPROPERTY.2(
VAR.1)))``). It presupposes the part: no sentence states a part property of a missing part, so
an instance-level one is about an entity with the part, and a class-level one about a category
term whose part is fixed present. The key is the world's symbol kind."""
COUNT_KIND = "count"
"""The kind of a count predicate (stage d10, WM.89 and WM.90): how many parts of a rich kind an
entity has, ``COUNT.PART.3`` with a ``count`` of the operator ``exact``, "the dog had three legs",
"dogs have four legs" (``NEC(ALL(CATEGORY.2(VAR.1), EXACTLY(4, PART.3, VAR.1)))``), ``nec_all``
when the category's typical count and the exception's count agree, else by the proportion. A
count is stated positively, of an entity with the part. The key is the world's symbol kind."""
SYMMETRIC = "symmetric"
ASYMMETRIC = "asymmetric"
PROFILE_FORMS = (SYMMETRIC, ASYMMETRIC)
"""The forms of the symmetry statements (stage c5a)."""
PARTNERS = "partners"
"""The form of a one-partner profile statement (stage d8b, WM.90) about the partners of the
subject as the first argument of its pair fluent: "things hold at most one thing" (a functional
pair fluent, ``count`` at most 1), "things are at only one place" (a total one, exactly 1)."""
BACKWARD_PARTNERS = "backward_partners"
"""The form of a one-partner profile statement about the partners of the subject as the second
argument, said with the backward word: "things are held by at most one thing" (a backward
functional pair fluent, WM.82)."""
COUNT_FORMS = (PARTNERS, BACKWARD_PARTNERS)
ALL_PROFILE_FORMS = PROFILE_FORMS + COUNT_FORMS
EXACT = "exact"
AT_LEAST = "at_least"
AT_MOST = "at_most"
COUNT_OPERATORS = (EXACT, AT_LEAST, AT_MOST)
"""The operators of a counting determiner (stage d8b, WM.90): a bare number word says ``exact``
or ``at_least`` by ``quantifiers.numbers.expresses``, ``AT_LEAST`` and ``AT_MOST`` with a number
say theirs, and ``ONLY`` with ``ONE`` says exactly one. The logical form always records the
operator."""
VACUOUS_SKIP, VACUOUS_STATE = VACUOUS
VACUOUS_FIXED_FLUENT = "fixed_fluent"
"""A state or change about a Boolean fluent one of whose values can never hold, by the
reachability analysis (stage d8a, WM.92): a negative about a fact that can never hold, a
positive about one that can never end, or a change to a value the fluent cannot reach."""
VACUOUS_PAIR = "pair_never_holds"
"""A pair state or change, or a profile statement, about a pair fluent (or ``SAME`` on one) of
which no pair can ever hold: the special cases of Jon's rulings 2 of WM.75 and 3 of WM.76."""
VACUOUS_EVENT_TYPE = "never_performable"
"""An ``able_now`` negative, or a causal statement, about an event type that no binding can
ever perform."""
VACUOUS_COUNT = "count_unmet"
"""A count predicate (stage d10, the third case of WM.92) whose number no entity of the world
has of the kind of part: "owls have three wings" is false of every entity, and its negative true
of every one, by the world's counts alone."""
VACUOUS_KINDS = (VACUOUS_FIXED_FLUENT, VACUOUS_PAIR, VACUOUS_EVENT_TYPE, VACUOUS_COUNT)
VACUOUS_INDIVIDUAL_KINDS = (VACUOUS_FIXED_FLUENT, VACUOUS_PAIR, VACUOUS_EVENT_TYPE)
"""The kinds the rule by individual can find (Jon's rulings WM.183, stage d8b, and WM.187, its
follow-up: an ``able_now`` negative about an individual that can never perform the event
type)."""
SOME_PREFIX = "SOME."
SOMEOF_PREFIX = "SOMEOF."
"""The prefix of the label of a ``SOMEOF`` literal in a causal statement (stage d8b, WM.80):
``SOMEOF.PAIRFL.2(VAR.1)`` says that the role stands second in some pair, which only the backward
word can say, "things that drink are below some things before"."""
"""The prefix of the label of a ``SOME`` literal in a causal statement (stage c5a, WM.55):
``SOME.PAIRFL.2`` in ``BEFORE(EVENTVAR.1, NOT SOME.PAIRFL.2(VAR.1))``, "are near no things
before". The word is the pair fluent's preposition, with a quantified object."""
CAUSAL_KINDS = (EFFECT, PRECONDITION)
COMPARISON_KINDS = (COMPARISON, COMPARATIVE)
"""The kinds judged by the world's comparisons of scalars."""
EVENT_KINDS = (CAN, VERB, PLACE_EVENT)
"""The kinds whose predicate is an event type with events: a one-place event type, a two-place
event type or a category of them, and (stage c4b) a place event type."""
ARRANGEMENT = "arrangement"
"""The predicate kind of an arrangement noun (stage d10b, WM.87 and WM.91): "the stick was a
spear", "the stick became a spear". Its label is the arrangement fact, a derived fluent that
reads the attachment pair fluent (``World.arrangement_facts``), and its word is the fact's noun
(``BOOLFL.4.NOUN``, stage d8a). The logical form is the fact's atom, as the adjective's is:
the noun and the adjective are two wordings of one fact, and the record keeps the kind."""


def stated_fact(proposition: Proposition) -> Proposition:
    """The fact a sentence states, its wording set aside: an arrangement noun (stage d10b) and
    the fact's adjective state one fact, so the proposition with the kind ``arrangement`` is
    read as the fluent's state, which the propositional rendering gives for both wordings.
    Every other proposition is returned as it is."""
    if proposition.predicate.kind != ARRANGEMENT:
        return proposition
    return dataclasses.replace(
        proposition, predicate=dataclasses.replace(proposition.predicate, kind=STATE_KIND)
    )


KINDS = (
    IS,
    HAS,
    CAN,
    COMPARISON,
    COMPARATIVE,
    MEMBER,
    PROJECTION,
    VERB,
    STATE_KIND,
    EFFECT,
    PRECONDITION,
    PAIR_STATE,
    PLACE_EVENT,
    PROFILE,
    COMPUTED_STATE,
    PLACE_RELATION,
    LINK,
    PART_PROPERTY_KIND,
    COUNT_KIND,
    ARRANGEMENT,
)
PART_KINDS = (PART_PROPERTY_KIND, COUNT_KIND)
"""The kinds of the predicates about parts (stage d10): a part property and a count."""
PREPOSITIONAL_STATE_KINDS = (PAIR_STATE, COMPUTED_STATE)
BLOCKING_REASONS = ("adjacency", "carrier", "move", "profile", "pair", "fluent")
"""What can block a move (stage d9a, :meth:`Truth.blocking_reasons`), by the origin of the
failing precondition literal: a move's literal to a neighbor or up or down, the carry literal,
the compiled move literal, a profile's or the acyclic literal, another pair literal, or a literal
on a fluent. A link's or a scope's literal is not among them (the stage d9a follow-up, WM.198):
the links compile their literals onto the adds of pair fluents between entities, and a move adds
a location, so no move carries one."""
"""The kinds of a prepositional predicate about a time point (stage d9a): a pair state and a
computed state, which the planner, the test sets, and the grammar treat alike."""
FEATURE_KINDS = (IS, HAS, CAN)
"""The kinds whose predicate is a feature of the world's feature table: a PROPERTY feature, a
PART feature, or a one-place event type (the capacity to be its agent)."""
NEC_KINDS = FEATURE_KINDS + (MEMBER,) + PART_KINDS
"""The kinds that the ``nec`` quantifiers apply to: the features, membership, and (stage d10)
the part properties and the counts, judged by the fixed test."""


PAST = "past"
PRESENT = "present"
TENSES = (PAST, PRESENT)
SIMPLE = "simple"
PROGRESSIVE = "progressive"
ASPECTS = (SIMPLE, PROGRESSIVE)

# How a proposition's truth was decided: the ``test`` of its grounding.
EXACT = "exact"
"""The fixed test, by enumerating the cone: exact."""
LOCAL = "local"
"""The fixed test, by the local test of the taxonomy generator: never wrongly fixed, but it can
miss a fixed feature."""
OBSERVED = "observed"
"""A proportion over the instances of the subject set, or over pairs of instances."""
TREE = "tree"
"""Membership, read from the tree."""
MEAN = "mean"
"""A class-level comparison: the subject category's mean against its comparison class, or
against another category's mean."""
VALUE = "value"
"""An instance's own value."""
OCCURRED = "event"
"""An event-level proposition: whether such an event occurred in the scene."""
DEFINITION = "definition"
"""A causal statement: judged by the definition's entries for the event types."""

LABEL_KEY = "label"
"""The key under which every predicate and clause of the JSON logical form names its symbol,
the state predicate's fluent included (Jon's ruling of October 9, 2026, on the stage a7a
question 4: the specification's ``fluent`` key becomes ``label``, like every other kind)."""
_JSON_KEY = dict.fromkeys(KINDS, LABEL_KEY)
COUNT_MARK = "COUNT."
"""The prefix of a count of a kind of part (``COUNT.PART.3``, stage d5a), as a count literal's
``feature`` names it (stage d8b)."""
HISTORY = "history"
"""A state, a change, or an ``able_now`` proposition: judged by replaying the scene."""
AGENT = "agent"
PATIENT = "patient"
ROLES = (AGENT, PATIENT)
EVENT_VARIABLE = "EVENTVAR.1"
"""The event variable of a causal statement, which binds the events of the subject's event
type. A statement has one event, so the variable is always the first."""
_LITERAL_ORDER = {
    PROPERTY_PREFIX: 0,
    PART_PREFIX: 1,
    SCALAR_PREFIX: 2,
    FLUENT_PREFIX: 3,
    NUMERIC_PREFIX: 4,
    # the place features (stage c4b), in the same order: a place's restriction holds place
    # properties, place parts, then place scalar poles
    PLACE_PROPERTY_PREFIX: 0,
    PLACE_PART_PREFIX: 1,
    PLACE_SCALAR_PREFIX: 2,
}


def is_part_feature(label: str) -> bool:
    """Whether a label is a PART feature of entities or (stage c4b) a place part: the literals
    said with a with-phrase or a without-phrase."""
    return label.startswith(PART_PREFIX) or label.startswith(PLACE_PART_PREFIX)


def is_property_feature(label: str) -> bool:
    """Whether a label is a PROPERTY feature of entities or (stage c4b) a place property."""
    return label.startswith(PROPERTY_PREFIX) or label.startswith(PLACE_PROPERTY_PREFIX)


def is_scalar_pole(label: str) -> bool:
    """Whether a label is a pole of a scalar dimension of entities or (stage c4b) of places:
    a relative adjective, a comparison with a comparison class."""
    return label.startswith(SCALAR_PREFIX) or label.startswith(PLACE_SCALAR_PREFIX)


def _number(value: float) -> float:
    """A real number as it is written to the output files: 6 decimal places."""
    return round(float(value), 6)


# ---------------------------------------------------------------------------------------------
# Logical forms
# ---------------------------------------------------------------------------------------------


def is_pair_label(label: str) -> bool:
    """Whether a label is a pair fluent's (``PAIRFL.2``)."""
    return label.startswith(PAIR_PREFIX)


def is_same_label(label: str) -> bool:
    """Whether a label is a ``SAME`` literal's (``SAME.PAIRFL.5``)."""
    return label.startswith(SAME_PREFIX)


def is_some_label(label: str) -> bool:
    """Whether a label is a ``SOME`` literal's (``SOME.PAIRFL.2``, stage c5a); since stage d11a
    never a form-2 fact's (``SOME.PAIRFL.2.WITH.PART.2``), which :func:`is_with_label` tells."""
    return label.startswith(SOME_PREFIX) and WITH_INFIX not in label


def is_someof_label(label: str) -> bool:
    """Whether a label is a ``SOMEOF`` literal's (``SOMEOF.PAIRFL.2``, stage d8b); since stage
    d11a never a form-2 fact's (``SOMEOF.PAIRFL.2.WITH.PART.2``)."""
    return label.startswith(SOMEOF_PREFIX) and WITH_INFIX not in label


def is_with_label(label: str) -> bool:
    """Whether a label is a form-2 computed fact's (stage d11a, WM.213): ``SOME.PAIRFL.k.WITH.F``
    (some partner of the argument, read forward, has the static feature ``F``) or
    ``SOMEOF.PAIRFL.k.WITH.F`` (read backward). A causal statement says it with the pair
    fluent's preposition, or its backward word, and a quantified generic noun that carries the
    feature as a modifier: "are near no things with wings before"."""
    return label.startswith((SOME_PREFIX, SOMEOF_PREFIX)) and WITH_INFIX in label


def with_parts(label: str) -> tuple[str, bool, str]:
    """A form-2 fact's label taken apart (stage d11a): its pair fluent, whether it reads the
    column (``SOMEOF``), and its feature."""
    parsed = parse_label(label)
    if parsed is None or parsed.feature is None:
        raise ValueError(f"{label!r} is not a form-2 computed fact's label")
    return parsed.pair_fluent, label.startswith(SOMEOF_PREFIX), parsed.feature


def is_chain_label(label: str) -> bool:
    """Whether a label is a chain fact's (``CHAIN.PAIRFL.2``, stage d6; in the corpus since stage
    d11a)."""
    return label.startswith(CHAIN_PREFIX)


COMPUTED_PAIR_PREFIXES = (PARTNERS_PREFIX, VIA_PREFIX, VIAOF_PREFIX, CHAIN_PREFIX)
PLACE_RELATION_PREFIX = "PLACERELATION."


def is_computed_pair_label(label: str) -> bool:
    """Whether a label is a two-argument computed fact's other than ``SAME`` (stage d9a):
    ``PARTNERS.PAIRFL.k.R``, ``VIA.PAIRFL.k.R``, ``VIAOF.PAIRFL.k.R``, or ``CHAIN.PAIRFL.k``, the
    concepts of the computed prepositions."""
    return label.startswith(COMPUTED_PAIR_PREFIXES)


def is_place_relation_label(label: str) -> bool:
    """Whether a label is the adjacency relation's (``PLACERELATION.ADJACENT``, stage d9a)."""
    return label.startswith(PLACE_RELATION_PREFIX)


def is_pair_literal_label(label: str) -> bool:
    """Whether a label is one a pair literal of a causal statement has (stage c5a): a pair
    fluent, ``SAME`` on one, ``SOME`` on one, (stage d8b) ``SOMEOF`` on one, or (stage d9b) a
    two-argument computed fact other than ``SAME`` (``PARTNERS``, ``VIA``, ``VIAOF``, or a chain
    fact), read by a computed literal."""
    return (
        is_pair_label(label)
        or is_same_label(label)
        or is_some_label(label)
        or is_someof_label(label)
        or is_with_label(label)
        or is_computed_pair_label(label)
    )


def pair_fluent_of_label(label: str) -> str:
    """The pair fluent that a pair literal's label reads: ``PAIRFL.2`` of ``PAIRFL.2``,
    ``SAME.PAIRFL.2``, ``SOME.PAIRFL.2``, ``SOMEOF.PAIRFL.2``, and (stage d11a) of the form-2
    labels ``SOME.PAIRFL.2.WITH.F`` and ``SOMEOF.PAIRFL.2.WITH.F``, and of the chain fact
    ``CHAIN.PAIRFL.2``."""
    for prefix in (SAME_PREFIX, SOMEOF_PREFIX, SOME_PREFIX, CHAIN_PREFIX):
        if label.startswith(prefix):
            return label[len(prefix) :].split(WITH_INFIX, 1)[0]
    return label


def other_role(role: str) -> str:
    """The other role of a two-place event type."""
    return PATIENT if role == AGENT else AGENT


def backward_concept(pair_fluent: str) -> str:
    """The concept of a pair fluent's backward word, "below" for "above" (stage d8b, WM.80),
    as the lexicon names it: ``PAIRFL.3.BACKWARD``."""
    return f"{pair_fluent}{BACKWARD_SUFFIX}"


def count_word_concepts(count: Count) -> list[str]:
    """The function words that say a counting determiner (stage d8b, WM.90), as the lexicon's
    concepts: the number word, and ``ONLY`` for exactly one, ``AT_LEAST``, or ``AT_MOST``. A
    bare number word says exactly, or at least, by ``quantifiers.numbers.expresses``: an exact
    count above one needs no count word, and the grammar refuses it when the setting says at
    least."""
    if count.number > len(NUMBER_WORDS):
        raise ValueError(f"no number word says {count.number}")
    labels = [NUMBER_WORDS[count.number - 1].upper()]
    if count.operator == EXACT and count.number == 1:
        labels.append("ONLY")
    elif count.operator == AT_LEAST:
        labels.append("AT_LEAST")
    elif count.operator == AT_MOST:
        labels.append("AT_MOST")
    return labels


@dataclass(frozen=True)
class Count:
    """A counting determiner's meaning (stage d8b, WM.90): an operator and a number, "at most
    one", "at least two", "exactly three". In the JSON logical form it is ``{"operator":
    "at_most", "number": 1}``."""

    operator: str
    number: int

    def __post_init__(self) -> None:
        if self.operator not in COUNT_OPERATORS:
            raise ValueError(f"unknown count operator {self.operator!r}")
        if self.number < 1:
            raise ValueError("a count is of one or more")

    def holds(self, n: int) -> bool:
        """Whether a number of partners, or of parts, satisfies the count."""
        if self.operator == EXACT:
            return n == self.number
        if self.operator == AT_LEAST:
            return n >= self.number
        return n <= self.number

    @property
    def symbol(self) -> str:
        return {EXACT: "==", AT_LEAST: ">=", AT_MOST: "<="}[self.operator]

    def to_json(self) -> dict[str, Any]:
        return {"operator": self.operator, "number": self.number}

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> Count:
        return cls(data["operator"], int(data["number"]))

    @classmethod
    def from_symbol(cls, symbol: str, number: int) -> Count:
        operator = {"==": EXACT, ">=": AT_LEAST, "<=": AT_MOST}[symbol]
        return cls(operator, number)


_COUNT_LITERAL = re.compile(r"^(COUNT\.PART\.\d+) (==|>=|<=) (\d+)$")


@dataclass(frozen=True)
class Literal:
    """One literal of a restriction: a PROPERTY or PART feature, positive or negative, or a
    scalar pole (``SCALARDIM.1.HIGH``), which is always positive, or (stage d8b, WM.90) a count
    of a kind of part with a counting determiner, "with at least two wings", whose ``feature`` is
    the count (``COUNT.PART.3``) and whose ``count`` is the determiner's meaning; it is always
    positive, and its string form is ``COUNT.PART.3 >= 2``."""

    feature: str
    positive: bool = True
    count: Count | None = None

    @property
    def pole(self) -> bool:
        """Whether the literal is a scalar pole, of entities or (stage c4b) of places."""
        return is_scalar_pole(self.feature)

    @property
    def sort_key(self) -> tuple:
        feature = self.feature.removeprefix(COUNT_MARK)
        prefix, _, rest = feature.partition(".")
        number, _, pole = rest.partition(".")
        return (
            _LITERAL_ORDER.get(prefix + ".", 3),
            int(number) if number.isdecimal() else 0,
            pole,
            "" if self.count is None else str(self.count.to_json()),
        )

    @property
    def counted(self) -> bool:
        """Whether the literal counts a kind of part (stage d8b)."""
        return self.count is not None

    @property
    def part(self) -> str:
        """The kind of part a count literal counts (``PART.3`` of ``COUNT.PART.3``)."""
        return self.feature.removeprefix(COUNT_MARK)

    def __str__(self) -> str:
        if self.count is not None:
            return f"{self.feature} {self.count.symbol} {self.count.number}"
        return self.feature if self.positive else f"not {self.feature}"

    @classmethod
    def parse(cls, text: str) -> Literal:
        match = _COUNT_LITERAL.match(text)
        if match is not None:
            return cls(match.group(1), True, Count.from_symbol(match.group(2), int(match.group(3))))
        if text.startswith("not "):
            return cls(text[4:], False)
        return cls(text)


@dataclass(frozen=True)
class Clause:
    """A relative clause that restricts a category term. It keeps the members that are able to
    be the agent of a one-place event type ("penguins that can swim"), the members able to be
    the agent of a two-place event type with at least one member of another category as its
    patient ("owls that eat mice", with ``patient``), or the patient with at least one member
    of another category as its agent ("mice that owls eat", with ``agent``)."""

    kind: str
    """``event_type1`` or ``event_type2``."""
    label: str
    patient: CategoryTerm | None = None
    """A two-place event type in a subject relative: the other category, which the head acts
    on."""
    agent: CategoryTerm | None = None
    """A two-place event type in an object relative: the other category, which acts on the
    head."""

    @property
    def other(self) -> CategoryTerm | None:
        return self.patient if self.patient is not None else self.agent

    def to_json(self) -> dict[str, Any]:
        data: dict[str, Any] = {"kind": self.kind, _JSON_KEY[self.kind]: self.label}
        if self.patient is not None:
            data["patient"] = self.patient.to_json()
        if self.agent is not None:
            data["agent"] = self.agent.to_json()
        return data

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> Clause:
        kind = data["kind"]
        patient, agent = data.get("patient"), data.get("agent")
        return cls(
            kind,
            data[_JSON_KEY[kind]],
            None if patient is None else CategoryTerm.from_json(patient),
            None if agent is None else CategoryTerm.from_json(agent),
        )


@dataclass(frozen=True)
class CategoryTerm:
    """A category with a restriction: the subject of a class-level proposition, or the patient
    of a class-level relation. The category is a category label or ``THING``. The restriction is
    a set, kept in one order: PROPERTY literals, PART literals, then scalar poles, each by index.
    The relative clauses restrict the category further, and are kept in the order given."""

    category: str
    restriction: tuple[Literal, ...] = ()
    clauses: tuple[Clause, ...] = ()

    def __post_init__(self) -> None:
        ordered = tuple(sorted(set(self.restriction), key=lambda x: x.sort_key))
        object.__setattr__(self, "restriction", ordered)
        object.__setattr__(self, "clauses", tuple(self.clauses))

    @property
    def plain(self) -> CategoryTerm:
        """The term without its relative clauses."""
        return CategoryTerm(self.category, self.restriction) if self.clauses else self

    def concepts(self) -> list[str]:
        """The concepts that the term needs words for, its clauses' included."""
        labels = [self.category]
        for literal in self.restriction:
            if literal.count is not None:
                # a counted part noun (stage d8b): the part's noun and the count's words
                labels.append(literal.part)
                labels += count_word_concepts(literal.count)
            elif is_part_property(literal.feature):
                # a part noun with the shared adjective (stage d10), "with long wings"
                labels += part_and_property(literal.feature)
            else:
                labels.append(literal.feature)
        for clause in self.clauses:
            labels.append(clause.label)
            if clause.other is not None:
                labels += clause.other.concepts()
        return labels

    def to_json(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "category": self.category,
            "restriction": [str(x) for x in self.restriction],
        }
        if self.clauses:
            data["clauses"] = [clause.to_json() for clause in self.clauses]
        return data

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> CategoryTerm:
        return cls(
            data["category"],
            tuple(Literal.parse(x) for x in data.get("restriction", ())),
            tuple(Clause.from_json(x) for x in data.get("clauses", ())),
        )


@dataclass(frozen=True)
class Condition:
    """One literal of the condition of a conditional causal statement (stage b3b): a static
    feature (PROPERTY or PART) or a Boolean fluent (base or derived) of one role of the event,
    with the value it must have at the event's time point, or (WM.35, October 15, 2026) a
    numeric pole, ``NUMFL.1.HIGH``, always positive: the world's numeric threshold literal
    whose threshold is the language's cut for that adjective (``> cut_high`` for the high
    pole, ``<= cut_low`` for the low one). In the JSON logical form it is ``{"role":
    "patient", "label": "PROPERTY.4", "value": true}``; a numeric literal records its ``cut``
    after its value, as a numeric pole predicate does."""

    role: str
    label: str
    value: bool = True

    @property
    def fluent(self) -> bool:
        """Whether the literal names a Boolean fluent, which the sentence says with ``before``
        ("that are asleep before"); a static feature is a modifier."""
        return self.label.startswith(FLUENT_PREFIX)

    @property
    def numeric(self) -> bool:
        """Whether the literal is a numeric pole (``NUMFL.1.HIGH``), said with ``before`` as a
        Boolean fluent is ("that are hungry before"; WM.35)."""
        return self.label.startswith(NUMERIC_PREFIX)

    @property
    def timed(self) -> bool:
        """Whether the literal is about the state at the event's time point, a Boolean fluent
        or a numeric pole, so that the sentence says it with ``before``; a static feature is a
        modifier."""
        return self.fluent or self.numeric

    @property
    def sort_key(self) -> tuple:
        prefix, _, rest = self.label.partition(".")
        number = rest.split(".")[0]
        return (
            ROLES.index(self.role),
            _LITERAL_ORDER.get(prefix + ".", 5),
            int(number) if number.isdecimal() else 0,
            self.label,
            not self.value,
        )

    def to_json(self) -> dict[str, Any]:
        return {"role": self.role, "label": self.label, "value": self.value}

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> Condition:
        return cls(data["role"], data["label"], bool(data["value"]))


@dataclass(frozen=True)
class EventTerm:
    """The subject of a causal statement: the things that take a role in the events of an
    event type, "things that catch things" (the agent) or "things that things catch" (the
    patient). The head is the generic noun, and the event type is a one-place event type, a
    two-place event type, or a category of two-place event types. In the JSON logical form it
    is ``{"head": "THING", "event": "EVENTTYPE2.1.2", "role": "patient"}``. A conditional
    statement (stage b3b) adds the condition of its effect, ``"condition": [{"role":
    "patient", "label": "PROPERTY.4", "value": true}]``: the events of the event type whose
    participants satisfied the condition at the event's time point."""

    event_type: str
    role: str = AGENT
    """``agent`` or ``patient``."""
    condition: tuple[Condition, ...] = ()
    """The condition of a conditional effect statement, in one order; empty otherwise."""

    def __post_init__(self) -> None:
        ordered = tuple(sorted(set(self.condition), key=lambda c: c.sort_key))
        object.__setattr__(self, "condition", ordered)

    @property
    def category(self) -> str:
        """The head noun's category: the generic noun."""
        return THING

    @property
    def conditional(self) -> bool:
        return bool(self.condition)

    def place_event(self, world: World) -> bool:
        """Whether the event type is a place event type (stage c5a), by its signature (stage
        d1): its other participant is a place, named by the generic noun ``SOMEPLACE`` ("things
        that go to places")."""
        return world.event_kind(self.event_type) == PLACE_EVENT

    def other_noun(self, world: World) -> str:
        """The generic noun of the other participant, by the sort of its argument (stage d1):
        ``SOMEPLACE`` for a place event type, and ``THING`` otherwise."""
        return world.other_noun(self.event_type, self.role)

    @property
    def unconditional(self) -> EventTerm:
        """The same term without its condition."""
        return EventTerm(self.event_type, self.role)

    def concepts(self, world: World) -> list[str]:
        """The concepts that the term needs words for: the generic noun, the event type, the
        generic noun for places when the event type is a place event type (by its signature,
        stage d1), and the features and fluents of its condition."""
        nouns = [THING, SOMEPLACE] if self.place_event(world) else [THING]
        return nouns + [self.event_type] + [c.label for c in self.condition]

    def to_json(self) -> dict[str, Any]:
        data: dict[str, Any] = {"head": THING, "event": self.event_type, "role": self.role}
        if self.condition:
            data["condition"] = [c.to_json() for c in self.condition]
        return data

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> EventTerm:
        return cls(
            data["event"],
            data["role"],
            tuple(Condition.from_json(c) for c in data.get("condition", ())),
        )


FIRST_ARGUMENT = "first"
SECOND_ARGUMENT = "second"
PAIR_ROLES = (FIRST_ARGUMENT, SECOND_ARGUMENT)
"""The role of a pair term (stage d9b): the pairs' first arguments (a link statement's subject)
or their second arguments (a profile statement's)."""


@dataclass(frozen=True)
class PairTerm:
    """The subject of a profile statement (stage c5a): the things that stand second in a pair
    of a pair fluent, "things that things are near". The head is the generic noun, and its
    relative clause has the generic noun as its subject and the pair fluent's preposition as
    its predicate, with the head as the preposition's object. In the JSON logical form it is
    ``{"head": "THING", "pair": "PAIRFL.2", "role": "second"}``. Since stage d9b the subject of
    a link statement too: the things that stand first in a pair of the pair fluent, "things that
    are near things" (``"role": "first"``), whose relative clause has the head as its subject
    and the bare generic noun as the preposition's object."""

    pair_fluent: str
    role: str = SECOND_ARGUMENT

    def __post_init__(self) -> None:
        if self.role not in PAIR_ROLES:
            raise ValueError(f"a pair term's role is first or second, not {self.role!r}")

    @property
    def category(self) -> str:
        """The head noun's category: the generic noun."""
        return THING

    @property
    def first(self) -> bool:
        """Whether the term ranges over the pairs' first arguments (a link statement's)."""
        return self.role == FIRST_ARGUMENT

    def concepts(self) -> list[str]:
        """The concepts that the term needs words for: the generic noun and the pair fluent's
        preposition."""
        return [THING, self.pair_fluent]

    def to_json(self) -> dict[str, Any]:
        return {"head": THING, "pair": self.pair_fluent, "role": self.role}

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> PairTerm:
        return cls(data["pair"], data.get("role", SECOND_ARGUMENT))


def is_event_variable(label: str | None) -> bool:
    """Whether a label is an event variable (``EVENTVAR.<n>``)."""
    return label is not None and label.startswith("EVENTVAR.")


def pole_operator(pole: str) -> str:
    """The comparison operator of a pole concept: ``ABOVE`` for ``SCALARDIM.1.HIGH`` and
    ``BELOW`` for ``SCALARDIM.1.LOW``."""
    return ABOVE if pole.rsplit(".", 1)[1] == HIGH else BELOW


def pole_dimension(pole: str) -> str:
    """The scalar dimension, or the numeric fluent, of a pole concept."""
    return pole.rsplit(".", 1)[0]


def is_numeric(label: str) -> bool:
    """Whether a label is a numeric fluent, or a pole of one (``NUMFL.1``, ``NUMFL.1.HIGH``)."""
    return label.startswith(NUMERIC_PREFIX)


def pole_direction(pole: str, kind: str) -> str:
    """The direction that a numeric pole's comparative form states (stage b3b): the high
    pole's ("hungrier") an ``increase`` of a change (kind ``state``) or a ``raises`` of an
    effect statement (kind ``effect``), the low pole's a ``decrease`` or a ``lowers``."""
    high = pole.rsplit(".", 1)[1] == HIGH
    if kind == EFFECT:
        return RAISES if high else LOWERS
    return INCREASE if high else DECREASE


def direction_pole(fluent: str, direction: str) -> str:
    """The numeric pole whose comparative form says a direction: the high pole for
    ``increase`` and ``raises``, the low pole for ``decrease`` and ``lowers``."""
    return f"{fluent}.{HIGH if direction in (INCREASE, RAISES) else LOW}"


def low_word(predicate: dict[str, Any]) -> bool:
    """Whether a comparative's JSON predicate says the sentence used the low pole's word
    (``"word": "SCALARDIM.1.LOW"``), so that its subject is the lesser argument."""
    word = predicate.get("word")
    return isinstance(word, str) and word.rsplit(".", 1)[-1] == LOW


def comparison_class_of(category: str) -> str:
    """The comparison class a term's category gives its poles: the category itself, or
    ``ENTITY`` for the generic noun."""
    return ENTITY if category == THING else category


@dataclass(frozen=True)
class Predicate:
    kind: str
    """``property``, ``part``, ``event_type1``, ``comparison``, ``comparative``, ``member``,
    ``patient_capacity``, ``event_type2``, ``state``, ``effect``, or ``precondition``; since
    stage d10b ``arrangement``, an arrangement noun, whose label is the arrangement fact."""
    label: str
    """The predicate's concept: a PROPERTY or PART feature, a one-place event type, a scalar
    pole (a comparison), a scalar dimension (a comparative), a category, a patient capacity
    (``CANBE.<event type>``), a two-place event type or a category of them, or a fluent
    (``BOOLFL.3``)."""
    patient: CategoryTerm | str | None = None
    """Two-place event types and comparatives only: the patient category (class level) or the
    patient instance (instance level); for a comparative, the argument the subject exceeds; for
    a pair state (stage c4b), the second argument of the pair, an instance or a place; for a
    place event type, the place."""
    comparison: str | None = None
    """Comparisons only: the comparison class. At the instance level it is the category that
    the subject's noun names ("big for a mouse"); at the class level an ancestor of the
    subject's category, or ``ENTITY`` for a top-level category (CG.3,
    ``scalar_adjectives.class_levels_up``)."""
    value: bool | None = None
    """Effects and preconditions only: the value the fluent is set to (an effect) or must have
    (a precondition)."""
    direction: str | None = None
    """Numeric fluents only (stage b3b): ``increase`` or ``decrease`` for a change of kind
    ``state`` whose label is a numeric fluent, ``raises`` or ``lowers`` for an effect statement
    about one."""
    form: str | None = None
    """Profile statements only (stage c5a): ``symmetric`` or ``asymmetric``, or (stage d8b)
    ``partners`` or ``backward_partners`` for a one-partner profile statement, with a
    ``count``."""
    count: Count | None = None
    """A one-partner profile statement (stage d8b, WM.90): the counting determiner of its
    object, "at most one thing", "only one place"."""

    @property
    def causal(self) -> bool:
        return self.kind in CAUSAL_KINDS

    @property
    def counted_profile(self) -> bool:
        """Whether the predicate is a one-partner profile statement's (stage d8b)."""
        return self.kind == PROFILE and self.form in COUNT_FORMS

    @property
    def pair_literal(self) -> bool:
        """Whether the predicate of a causal statement is a pair literal (stage c5a): a pair
        fluent between the event's two participants, ``SAME`` between them, or ``SOME`` of the
        subject's role."""
        return self.kind in CAUSAL_KINDS and is_pair_literal_label(self.label)

    @property
    def numeric(self) -> bool:
        """Whether the predicate is about a numeric fluent: a numeric pole, a numeric
        comparative, a numeric change, or a numeric effect statement."""
        return is_numeric(self.label)

    @property
    def operator(self) -> str | None:
        """The comparison operator: ``ABOVE`` or ``BELOW`` for a pole, ``GREATER`` for a
        comparative, and None for any other predicate."""
        if self.kind == COMPARISON:
            return pole_operator(self.label)
        if self.kind == COMPARATIVE:
            return GREATER
        return None

    @property
    def dimension(self) -> str | None:
        """The scalar dimension of a comparison or a comparative."""
        if self.kind == COMPARISON:
            return pole_dimension(self.label)
        if self.kind == COMPARATIVE:
            return self.label
        return None

    def to_json(self) -> dict[str, Any]:
        data: dict[str, Any] = {"kind": self.kind, _JSON_KEY[self.kind]: self.label}
        if self.operator is not None:
            data["operator"] = self.operator
        if isinstance(self.patient, CategoryTerm):
            data["patient"] = self.patient.to_json()
        elif self.patient is not None:
            data["patient"] = {"instance": self.patient}
        if self.comparison is not None:
            data["class"] = self.comparison
        if self.value is not None:
            data["value"] = self.value
        if self.direction is not None:
            data["direction"] = self.direction
        if self.form is not None:
            data["form"] = self.form
        if self.count is not None:
            data["count"] = self.count.to_json()
        return data

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> Predicate:
        kind = data["kind"]
        patient = data.get("patient")
        if patient is not None:
            patient = (
                patient["instance"] if "instance" in patient else CategoryTerm.from_json(patient)
            )
        count = data.get("count")
        return cls(
            kind,
            data[_JSON_KEY[kind]],
            patient,
            data.get("class"),
            data.get("value"),
            data.get("direction"),
            data.get("form"),
            None if count is None else Count.from_json(count),
        )


@dataclass(frozen=True)
class Proposition:
    """A logical form. Two propositions are equal when they say the same thing: the label, the
    grounding, and the rule a statement comes from take no part in comparisons."""

    level: str
    subject: CategoryTerm | EventTerm | PairTerm | str
    """A category term (class level), an event term (a causal statement, class level), a pair
    term (a profile statement, class level, stage c5a), or an instance label (the other
    levels)."""
    predicate: Predicate
    polarity: bool = True
    quantifier: str | None = None
    """Class level only. None for a class-level comparison or comparative, which have no
    quantifier."""
    grounding: dict[str, Any] | None = field(default=None, compare=False)
    id: str | None = field(default=None, compare=False)
    rule: tuple[str, int] | None = field(default=None, compare=False)
    """For a rule statement: the determined feature, and the number of the term of its rule's
    minimal DNF, from 1."""
    scene: str | None = None
    """Event, state, change, and able_now levels: the scene."""
    event: str | None = None
    """Event level only: the event that the proposition reports
    (``SCENE.8.EVENTINSTANCE.5``). A test item, true or false, names only its scene, and has
    None: it says that some event of the scene was this one."""
    tense: str | None = None
    """Event, state, change, and able_now levels: ``past`` or ``present``."""
    aspect: str | None = None
    """Event level only: ``simple`` or ``progressive``, the report's choice."""
    time: str | None = None
    """State, change, and able_now levels: the time point of the scene (``TIME.2``). A change
    is from this time point to the next."""

    @property
    def timed(self) -> bool:
        """Whether the proposition is about one time point of a scene."""
        return self.level in TIMED_LEVELS

    @property
    def causal(self) -> bool:
        """Whether the proposition is a causal statement: an effect or a precondition of the
        events of an event type."""
        return isinstance(self.subject, EventTerm)

    @property
    def profile(self) -> bool:
        """Whether the proposition is a profile statement: a symmetry statement, whose subject
        is a pair term (stage c5a), or a one-partner statement (stage d8b), whose subject is the
        bare generic noun and whose predicate carries the count. A link statement (stage d9b)
        has a pair term too, and is not one."""
        return (
            isinstance(self.subject, PairTerm) and self.predicate.kind != LINK
        ) or self.predicate.kind == PROFILE

    @property
    def link(self) -> bool:
        """Whether the proposition is a link statement (stage d9b): a pair term over the first
        arguments of a pair fluent, and the predicate kind ``link``."""
        return self.predicate.kind == LINK

    def causal_record(self) -> dict[str, Any] | None:
        """The definition entry that a causal statement states (the ``causal`` record of
        "Causal statements"): the event type, the role, the fluent, and the value. A pair
        literal (stage c5a) names the pair fluent, ``SAME`` on it, or ``SOME`` on it as its
        ``fluent``, and, for a literal over two roles (a computed fact's included, stage d9b),
        the role of its second argument under ``second``. None for any other proposition."""
        if not isinstance(self.subject, EventTerm):
            return None
        record: dict[str, Any] = {
            "event_type": self.subject.event_type,
            "role": self.subject.role,
            "fluent": self.predicate.label,
        }
        if (
            is_pair_label(self.predicate.label)
            or is_same_label(self.predicate.label)
            or is_computed_pair_label(self.predicate.label)
        ):
            record["second"] = other_role(self.subject.role)
        if self.predicate.direction is not None:
            record["direction"] = self.predicate.direction
        else:
            record["value"] = self.predicate.value
        if self.subject.condition:
            record["condition"] = [c.to_json() for c in self.subject.condition]
        return record

    @property
    def negative(self) -> bool:
        """Whether the proposition denies its predicate: a negative polarity, or ``no``."""
        return not self.polarity or self.quantifier in (NO, NEC_NO)

    @property
    def nec(self) -> bool:
        return self.quantifier in NEC_QUANTIFIERS

    def concepts(self, world: World | None = None) -> tuple[str, ...]:
        """The concepts that a sentence needs words for, apart from function words: the subject
        category, the restrictions, the predicate, and the patient category. An instance's noun
        is chosen when the instance is mentioned, so an instance adds no concept here, apart
        from the comparison class of a scalar pole (a category; ``ENTITY`` and ``RANGE`` need no
        word). A comparative needs the two pole adjectives of its dimension, because the
        language says it with either ("bigger than", or "smaller than" with the arguments the
        other way); a numeric change or effect statement needs the pole adjective whose
        comparative form says its direction ("became hungrier", "become fuller"). ``world``
        tells an event term the sort of its other participant (stage d1); a proposition
        without an event term needs none."""
        labels: list[str] = []
        for term in (self.subject, self.predicate.patient):
            if isinstance(term, EventTerm):
                if world is None:
                    raise ValueError("the concepts of a causal statement need the world")
                labels += term.concepts(world)
            elif isinstance(term, CategoryTerm | PairTerm):
                labels += term.concepts()
        predicate = self.predicate
        if predicate.kind == COMPARATIVE:
            labels += [f"{predicate.label}.{HIGH}", f"{predicate.label}.{LOW}"]
        elif predicate.direction is not None:
            labels.append(direction_pole(predicate.label, predicate.direction))
        elif is_some_label(predicate.label):
            # SOME is said with the pair fluent's preposition and a quantified object
            labels.append(pair_fluent_of_label(predicate.label))
        elif is_someof_label(predicate.label):
            # SOMEOF is said with the backward word and a quantified object (stage d8b, WM.80)
            labels.append(backward_concept(pair_fluent_of_label(predicate.label)))
        elif is_with_label(predicate.label):
            # a form-2 fact (stage d11a, WM.213): the preposition, or the backward word, a
            # quantified generic noun (of places for a location fluent), and the feature's
            # word, a part noun with its shared adjective for a part property
            fluent, backward, feature = with_parts(predicate.label)
            labels.append(backward_concept(fluent) if backward else fluent)
            partner = world.signature(fluent)[0 if backward else 1] if world is not None else None
            if partner == PLACE_SORT:
                labels.append(SOMEPLACE)
            if is_part_property(feature):
                labels += part_and_property(feature)
            else:
                labels.append(feature)
        elif predicate.counted_profile:
            # a one-partner profile statement (stage d8b): the preposition, or the backward
            # word, and the generic noun of its object, a thing or a place
            labels.append(
                backward_concept(predicate.label)
                if predicate.form == BACKWARD_PARTNERS
                else predicate.label
            )
            if world is not None and world.signature(predicate.label)[1] == PLACE_SORT:
                labels.append(SOMEPLACE)
            else:
                labels.append(THING)
            assert predicate.count is not None
            labels += count_word_concepts(predicate.count)
        elif predicate.kind == ARRANGEMENT:
            # the arrangement fact's noun (stage d10b): "was a spear"
            labels.append(arrangement_noun(predicate.label))
        elif predicate.kind == PART_PROPERTY_KIND:
            # the part noun and the shared adjective (stage d10): "had long wings"
            labels += part_and_property(predicate.label)
        elif predicate.kind == COUNT_KIND:
            # the part noun and the number's words (stage d10): "had three legs"
            assert predicate.count is not None
            labels.append(part_of_count(predicate.label))
            labels += count_word_concepts(predicate.count)
        else:
            labels.append(predicate.label)
        if predicate.comparison is not None and predicate.comparison not in (ENTITY, RANGE):
            labels.append(predicate.comparison)
        return tuple(dict.fromkeys(labels))

    def to_json(self) -> dict[str, Any]:
        """The logical form as it is written to ``documents.jsonl``."""
        data: dict[str, Any] = {"id": self.id, "level": self.level}
        if self.level == CLASS:
            assert isinstance(self.subject, CategoryTerm | EventTerm | PairTerm)
            data["quantifier"] = self.quantifier
            data["polarity"] = self.polarity
            data["subject"] = self.subject.to_json()
        else:
            if self.level == EVENT:
                data["scene"] = self.scene
                data["event"] = self.event
                data["tense"] = self.tense
                data["aspect"] = self.aspect
            elif self.level in TIMED_LEVELS:
                data["scene"] = self.scene
                data["time"] = self.time
                data["tense"] = self.tense
            data["polarity"] = self.polarity
            data["subject"] = {"instance": self.subject}
        data["predicate"] = self.predicate.to_json()
        if self.rule is not None:
            data["rule"] = {"feature": self.rule[0], "term": self.rule[1]}
        causal = self.causal_record()
        if causal is not None:
            data["causal"] = causal
        data["grounding"] = self.grounding
        return data

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> Proposition:
        subject = data["subject"]
        rule = data.get("rule")
        predicate = Predicate.from_json(data["predicate"])
        if "instance" in subject:
            read_subject: CategoryTerm | EventTerm | PairTerm | str = subject["instance"]
        elif "pair" in subject:
            read_subject = PairTerm.from_json(subject)
        elif "head" in subject:
            read_subject = EventTerm.from_json(subject)
        else:
            read_subject = CategoryTerm.from_json(subject)
        if predicate.kind == COMPARATIVE and low_word(data["predicate"]):
            # a sentence's form holds its subject and object in the sentence's order: said
            # with the low pole's word ("smaller than"), the greater argument is the patient
            assert predicate.patient is not None
            read_subject, predicate = (
                predicate.patient,
                dataclasses.replace(predicate, patient=read_subject),
            )
        return cls(
            level=data["level"],
            subject=read_subject,
            predicate=predicate,
            polarity=data["polarity"],
            quantifier=data.get("quantifier"),
            grounding=data.get("grounding"),
            id=data.get("id"),
            rule=None if rule is None else (rule["feature"], rule["term"]),
            scene=data.get("scene"),
            event=data.get("event"),
            tense=data.get("tense"),
            aspect=data.get("aspect"),
            time=data.get("time"),
        )


@dataclass(frozen=True)
class Evaluation:
    """What the truth tests say about a logical form."""

    valid: bool
    """Whether the logical form can be judged at all: its labels exist, its quantifier is
    allowed for its predicate, and it is not vacuous."""
    true: bool = False
    felicitous: bool = False
    """True, and usable in a document: its quantifier has a word in the language, "most" is said
    only at or above ``quantifiers.most.usage_min``, and with ``quantifiers.some.exclude_all``
    on, "some" is used only when the language's "all" (for a negative proposition, its "no") is
    false."""
    grounding: dict[str, Any] | None = None
    reason: str = ""
    """Why the logical form is not valid."""


def _invalid(reason: str) -> Evaluation:
    return Evaluation(False, reason=reason)


# ---------------------------------------------------------------------------------------------
# Truth
# ---------------------------------------------------------------------------------------------


def unconditional_effects(record: Any) -> tuple:
    """The Boolean effects of an event-type record without a condition: the entries of the
    unconditional Boolean effect statements (stage b1). A conditional effect guarantees its
    fluent only when its condition held, which only a conditional statement says (stage b3b),
    and a numeric effect is the entry of a ``RAISES`` or ``LOWERS`` statement."""
    return tuple(e for e in record.effects if not e.condition and not e.numeric)


CutPoints = Mapping[str, tuple[float, float]]
"""For each numeric fluent, the points of its range at the language's two cuts, ``(the point
at cut_high, the point at cut_low)``, computed as the runtime computes them (``low + cut *
(high - low)``)."""


def numeric_pole_of(literal: Any, cut_points: CutPoints | None) -> str | None:
    """The numeric pole that says a numeric threshold literal of the world (a condition
    literal), when its threshold is exactly the language's cut for that adjective: ``> t``
    with ``t`` the point at ``cut_high`` is the high pole, and ``<= t`` with ``t`` the point at
    ``cut_low`` the low pole (Jon's ruling WM.35, October 15, 2026). None for every other
    threshold, which no word of the language states (decision 23), and when no cut points are
    given."""
    if cut_points is None or literal.symbol not in cut_points:
        return None
    high_point, low_point = cut_points[literal.symbol]
    if literal.value and literal.threshold == high_point:
        return f"{literal.symbol}.{HIGH}"
    if not literal.value and literal.threshold == low_point:
        return f"{literal.symbol}.{LOW}"
    return None


def condition_of(effect: Any, cut_points: CutPoints | None = None) -> tuple[Condition, ...] | None:
    """The condition of an effect record of the world, as the corpus states it: its literals
    as :class:`Condition` literals, in one order. A numeric threshold literal is the positive
    numeric pole whose cut it is at (:func:`numeric_pole_of`, WM.35); any other numeric
    threshold literal has no :class:`Condition` (decision 23), so an effect with one gives
    None; so does an effect whose condition holds a pair literal (WM.59, stage c4a)."""
    found = []
    for literal in effect.condition:
        if literal.pair:
            # a pair condition literal (stage c2b) makes no statement in phase (c), and its
            # unconditional form is never stated as true (Jon's ruling WM.59, review point 11)
            return None
        if literal.numeric:
            pole = numeric_pole_of(literal, cut_points)
            if pole is None:
                return None
            found.append(Condition(literal.role, pole, True))
        else:
            found.append(Condition(literal.role, literal.symbol, bool(literal.value)))
    return tuple(sorted(set(found), key=lambda c: c.sort_key))


def effect_states(
    effect: Any,
    role: str,
    fluent: str,
    value: bool | None,
    direction: str | None,
    symmetric: frozenset[str] = frozenset(),
    included: Mapping[str, Sequence[str]] | None = None,
) -> bool:
    """Whether an effect record of the world, its condition apart, is what an effect statement
    says: the same role and fluent, and the value (a Boolean effect) or the sign (a numeric
    effect: ``raises`` for an addition, ``lowers`` for a subtraction). A pair effect (stage
    c5a) is the entry of a statement whose ``fluent`` is its pair fluent, about the role of
    its first argument, with the value true for an add and false for a delete; on a symmetric
    pair fluent (``symmetric``) the effect writes both directions, so it is the entry of the
    statement about either role. An automatic ending (stage d9b, WM.82) is the entry of the
    statement ``NOT SOME.PAIRFL.k(role)`` ("become near no things") and, read from the column,
    ``NOT SOMEOF.PAIRFL.k(role)``: it ends every pair of the role's entity on the pair fluent,
    and on every pair fluent included in it, directly or through other inclusions (WM.115;
    ``included`` maps a pair fluent to those); whether the ending guarantees it, when the move
    carries entities along, is :meth:`Truth.ending_guaranteed`'s question."""
    if effect.ending:
        if direction is not None or value is not False or effect.role != role:
            return False
        if not (is_some_label(fluent) or is_someof_label(fluent)):
            return False
        target = pair_fluent_of_label(fluent)
        return target == effect.fluent or target in (included or {}).get(effect.fluent, ())
    if effect.pair:
        if effect.fluent != fluent or direction is not None or value is None:
            return False
        if effect.role != role and fluent not in symmetric:
            return False
        return bool(effect.value) == value
    if effect.role != role or effect.fluent != fluent:
        return False
    if effect.numeric:
        return direction is not None and (effect.amount >= 0) == (direction == RAISES)
    return direction is None and effect.value == value


def effect_matches(
    effect: Any,
    role: str,
    fluent: str,
    value: bool | None,
    direction: str | None,
    condition: tuple[Condition, ...],
    cut_points: CutPoints | None = None,
    symmetric: frozenset[str] = frozenset(),
    included: Mapping[str, Sequence[str]] | None = None,
) -> bool:
    """Whether an effect record of the world is the entry of an effect statement
    (:func:`effect_states`) under the same condition (none for an unconditional statement; a
    numeric threshold literal at the language's cut is its numeric pole, WM.35). An effect
    under any other numeric threshold condition is no entry of any statement, and neither is
    an effect under a pair condition (WM.59): it makes no conditional statement, and its
    unconditional form is never true."""
    if not effect_states(effect, role, fluent, value, direction, symmetric, included):
        return False
    return condition_of(effect, cut_points) == condition


def literal_matches(
    literal: Any,
    role: str,
    fluent: str,
    value: bool | None,
    symmetric: frozenset[str] = frozenset(),
) -> bool:
    """Whether a precondition literal of the world is the entry of a precondition statement:
    a Boolean fluent of the role with the value, or (stage c5a) a pair literal. A pair literal
    ``PAIRFL.k(x, y)`` is the entry of the statement about the role of its first argument
    whose ``fluent`` is ``PAIRFL.k``, and on a symmetric pair fluent of the statement about
    either role, because the literal reads both directions of its pair; ``SAME.PAIRFL.k(x,
    y)`` of the statement about either role whose ``fluent`` is ``SAME.PAIRFL.k``, because two
    things share a partner both ways; ``SOME.PAIRFL.k(x)`` of the statement about ``x`` whose
    ``fluent`` is ``SOME.PAIRFL.k``; since stage d8b (WM.80) ``SOMEOF.PAIRFL.k(x)`` is the
    entry of the statement about ``x`` whose ``fluent`` is ``SOMEOF.PAIRFL.k``, which the
    backward word says. A numeric threshold literal is the entry of no statement (decision
    23). Since stage d9b a computed literal over two roles (``PARTNERS.PAIRFL.k.R(x, y)``,
    ``VIA.PAIRFL.k.R(x, y)``) is the entry of the statement about the role of its first argument
    whose ``fluent`` is the fact's label, and of the statement about either role when the fact
    is declared symmetric (``symmetric`` holds the fact's label then)."""
    if literal.numeric or value is None or bool(literal.value) != value:
        return False
    if not literal.pair:
        return (
            not is_pair_literal_label(fluent)
            and literal.role == role
            and (literal.fluent == fluent)
        )
    if is_computed_pair_label(fluent):
        if literal.fact != fluent or literal.second is None:
            return False
        return literal.first == role or fluent in symmetric
    if is_with_label(fluent):
        # a form-2 literal (stage d11a, WM.213) is the entry of the statement about its one
        # role whose fluent is the fact's label
        return literal.fact == fluent and literal.first == role
    if literal.fact is not None:
        return False  # a computed literal is the entry of a statement about its fact alone
    if literal.pair_fluent != pair_fluent_of_label(fluent):
        return False
    if is_some_label(fluent):
        return literal.kind == "pair_some" and literal.first == role
    if is_someof_label(fluent):
        return literal.kind == "pair_someof" and literal.first == role
    if is_same_label(fluent):
        return literal.kind == "pair_same"
    if not is_pair_label(fluent) or literal.kind != "pair":
        return False
    return literal.first == role or fluent in symmetric


class Truth:
    """The truth tests of one world, under one corpus configuration."""

    def __init__(
        self, config: Config, world: World, cone_limit: int = CONE_ENUMERATION_LIMIT
    ) -> None:
        self.world = world
        self.quantifiers = config.quantifiers
        self.event_tense = config.propositions.event_tense
        self.z = config.scalar_z
        """The language's threshold for its pole adjectives, in standard deviations of the
        comparison class (``scalar_adjectives.z``)."""
        self.cuts = {HIGH: config.cut_high, LOW: config.cut_low}
        """The language's cuts for the two absolute adjectives of a numeric fluent, as
        fractions of its range (``numeric_adjectives``, stage b3b)."""
        self.cut_points: CutPoints = {
            fluent: (low + config.cut_high * (high - low), low + config.cut_low * (high - low))
            for fluent, (low, high) in world.definition.numeric_ranges.items()
        }
        """For each numeric fluent, the points of its range at the two cuts, in the runtime's
        arithmetic: a numeric condition literal of the world whose threshold is exactly one of
        them is stated with the numeric adjective (WM.35)."""
        self.cone_limit = cone_limit
        self.vacuous_setting = config.propositions.vacuous
        """``skip`` or ``state`` (stage d8a, WM.92): whether :meth:`grounded` and the test
        sets leave out a proposition whose truth follows from the reachability analysis."""
        self._vacuous_seen: dict[str, set[tuple[Any, ...]]] = {k: set() for k in VACUOUS_KINDS}
        self._vacuous_seen_individual: dict[str, set[tuple[Any, ...]]] = {
            k: set() for k in VACUOUS_INDIVIDUAL_KINDS
        }
        self._never_for_individual: dict[tuple[str, str], set[bool]] | None = None
        self._never_able: dict[str, frozenset[str]] | None = None
        self._link_closure: dict[tuple[str, str], tuple[str, tuple[str, ...]]] | None = None
        self.symmetric_pairs: frozenset[str] = frozenset(
            label for label in world.pair_fluents if world.symmetric(label)
        )
        """The symmetric pair fluents (stage c5a): a pair effect or a pair literal on one
        holds in both directions, so it is the entry of the statement about either role."""
        self.included_pairs: dict[str, tuple[str, ...]] = {
            label: tuple(world.definition.links.included_in(label)) for label in world.pair_fluents
        }
        """The pair fluents included in each pair fluent, directly or through other inclusions
        (stage d9b): an automatic ending on a pair fluent ends the pairs of those too (WM.115),
        as the runtime's cascade does."""
        self._masks: dict[tuple[str, str], tuple[np.ndarray, float, float]] = {}
        self.count = world.count
        self.instance_index = world.instance_index
        self.paths = world.paths
        self.categories = world.category
        self.scenes: dict[str, History] = {}
        """The scenes that event-level propositions are judged against, by label."""
        self._events: dict[str, tuple[SceneEvent, ...]] = {}
        self._events_by_type: dict[str, tuple[tuple[str, SceneEvent], ...]] | None = None
        """Every known event by its event type, with its scene, built on first use; the causal
        sets ask ``observed`` about thousands of candidates, and each needs the events of a few
        event types only."""
        self._states: dict[str, list[State]] = {}
        self._closures: dict[tuple[str, int, str], np.ndarray] = {}
        """The chain closures by scene, time point, and pair fluent (stage d11a)."""
        self._derived: dict[tuple[str, int], dict[str, np.ndarray]] = {}
        self._legal: dict[tuple[str, int], dict[str, set[tuple[int, ...]]]] = {}
        self._members: dict[CategoryTerm, np.ndarray] = {}
        self._fixed: dict[tuple[CategoryTerm, str], tuple[int | None, str]] = {}
        universal = self.quantifiers.universal_words
        self.sayable: frozenset[str] = frozenset(
            (MOST, SOME)
            + ((NEC_ALL, NEC_NO) if universal in ("nec", "either") else ())
            + ((ALL, NO) if universal in ("extensional", "either") else ())
        )
        """The quantifiers that the language has words for."""

    # The language's words --------------------------------------------------------------------

    def universal(self, negative: bool) -> str:
        """The strongest quantifier that the language's "all" (or "no") can express."""
        if self.quantifiers.universal_words == "extensional":
            return NO if negative else ALL
        return NEC_NO if negative else NEC_ALL

    def statable(self, proposition: Proposition) -> bool:
        """Whether the language can state a class-level proposition's quantifier: with a word,
        or with a bare plural."""
        return proposition.quantifier in self.sayable or self.bare_plural_expresses(proposition)

    def bare_plural_expresses(self, proposition: Proposition) -> bool:
        """Whether a bare plural can state a class-level proposition: its quantifier (or, for a
        negative fact, its positive counterpart) is in ``quantifiers.bare_plural.expresses``, or
        the proposition is a membership fact or a rule statement with a ``nec`` quantifier."""
        quantifier = proposition.quantifier
        if quantifier is None:
            return True  # a class-level comparison or comparative takes no quantifier word
        if quantifier in NEC_QUANTIFIERS and (
            proposition.predicate.kind == MEMBER
            or proposition.rule is not None
            or proposition.causal
            or proposition.profile
        ):
            return True
        positive = COUNTERPART[quantifier] if quantifier in (NO, NEC_NO) else quantifier
        return positive in self.quantifiers.bare_plural_expresses

    # Sets of instances -----------------------------------------------------------------------

    def symmetric(self, label: str) -> bool:
        """Whether a pair state's or pair literal's label holds both ways, by the declared
        profile of its symbol (stage d1, WM.79): a symmetric pair fluent, or ``SAME``."""
        return self.world.symmetric(label)

    def is_place_term(self, term: Any) -> bool:
        """Whether a term is a category of places (stage c5b, ``WORLD_PHASE_C.md``, "Places in
        documents"), by the declared category prefixes of the sorts (stage d1), or (stage d8a,
        WM.78) the generic noun for places, ``SOMEPLACE``, the subject of a rule statement
        about places: the subject of a class-level fact about places, or the patient of a
        relation fact about a place event type."""
        return (
            isinstance(term, CategoryTerm) and self.world.sort_of_class(term.category) == PLACE_SORT
        )

    def class_sort(self, term: CategoryTerm) -> str:
        """The sort a category term ranges over (stage d1): its category's, or its generic
        noun's."""
        found = self.world.sort_of_class(term.category)
        if found is None:
            raise WorldError(f"{term.category} is not a category or a generic noun of any sort")
        return found

    def members(self, term: CategoryTerm) -> np.ndarray:
        """The subject set of a category term: the indices of the instances below its category
        that satisfy its restriction and its relative clauses. A scalar pole in the restriction
        is relative to the category: "big penguins" are big for a penguin. A relative clause
        about another category keeps the members related to at least one member of it."""
        if term not in self._members:
            world = self.world
            if self.is_place_term(term):
                # a category of places (stage c5b): the indices of the places below it that
                # satisfy its place feature literals and its place poles; no relative clause
                below = world.place_below(term.category)
                keep = np.ones(len(below), dtype=bool)
                for literal in term.restriction:
                    if literal.pole:
                        keep &= self.place_pole_mask(literal.feature, term.category)[0][below]
                    else:
                        keep &= world.place_column(literal.feature)[below] == int(literal.positive)
                self._members[term] = below[keep]
                return self._members[term]
            below = world.below(term.category)
            keep = np.ones(len(below), dtype=bool)
            for literal in term.restriction:
                if literal.count is not None:
                    # a counted part noun (stage d8b, WM.90): the entities whose count of the
                    # kind of part satisfies the determiner
                    counts = world.count_column(literal.feature)[below]
                    keep &= np.array([literal.count.holds(int(n)) for n in counts], dtype=bool)
                elif literal.pole:
                    keep &= self.pole_mask(literal.feature, term.category)[0][below]
                else:
                    keep &= world.column(literal.feature)[below] == int(literal.positive)
            for clause in term.clauses:
                if clause.kind == CAN:
                    keep &= world.column(clause.label)[below] == 1
                elif clause.patient is not None:
                    others = self.members(clause.patient)
                    keep &= self.matrix(clause.label)[np.ix_(below, others)].any(axis=1)
                else:
                    assert clause.agent is not None
                    others = self.members(clause.agent)
                    keep &= self.matrix(clause.label)[np.ix_(others, below)].any(axis=0)
            self._members[term] = below[keep]
        return self._members[term]

    def comparison_class(self, category: str, scalar: str) -> tuple[int, float, float]:
        """A comparison class as the world holds it: the number of instances below the category
        (every entity for ``ENTITY``, and for the generic noun), the mean of the scalar over
        them, and its population standard deviation, from the runtime's ``comparison_classes``
        (the figures of ``derived/comparison_classes.csv``). The corpus computes none of its
        own (stage b3a)."""
        return comparison_classes(self.world.definition)[(comparison_class_of(category), scalar)]

    def pole_mask(self, pole: str, comparison: str) -> tuple[np.ndarray, float, float]:
        """Which instances count as a scalar pole against a comparison class (a category, or
        ``ENTITY``), with the class's mean and standard deviation, at the language's ``z``. The
        mask is the runtime's ``above`` (``HIGH``) or ``below`` (``LOW``) judged for every
        instance at once, from the same class statistics: an instance is ``HIGH`` when its value
        is at least ``z`` standard deviations above the class's mean, ``LOW`` when at least that
        far below, and a class with no spread has no poles. Cached per pole and class."""
        key = (pole, comparison)
        if key not in self._masks:
            scalar, side = self.world.pole_parts(pole)
            column = self.world.scalar_column(scalar)
            _, mean, sd = self.comparison_class(comparison, scalar)
            if sd == 0:
                mask = np.zeros(self.count, dtype=bool)
            elif side == HIGH:
                mask = column >= mean + self.z * sd
            else:
                mask = column <= mean - self.z * sd
            self._masks[key] = (mask, mean, sd)
        return self._masks[key]

    def place_pole_mask(self, pole: str, comparison: str) -> tuple[np.ndarray, float, float]:
        """Which places count as a place pole against a category of places (or ``EVERYPLACE``)
        at the language's ``z`` (stage c4c, Jon's ruling 2 of WM.73), as :meth:`pole_mask` does
        for entities, from the runtime's comparison classes of places (stage c1)."""
        key = (pole, comparison)
        if key not in self._masks:
            scalar, side = self.world.pole_parts(pole)
            column = self.world.place_scalar_column(scalar)
            _, mean, sd = self.comparison_class(comparison, scalar)
            if sd == 0:
                mask = np.zeros(len(self.world.places), dtype=bool)
            elif side == HIGH:
                mask = column >= mean + self.z * sd
            else:
                mask = column <= mean - self.z * sd
            self._masks[key] = (mask, mean, sd)
        return self._masks[key]

    def cut(self, pole: str) -> float:
        """The language's cut for a numeric pole: ``cut_high`` for the high adjective and
        ``cut_low`` for the low one."""
        return self.cuts[pole.rsplit(".", 1)[1]]

    def condition_of(self, effect: Any) -> tuple[Condition, ...] | None:
        """The condition of an effect record as the corpus states it (:func:`condition_of`
        with this language's cut points): None when a numeric threshold literal of the
        condition is not at a cut."""
        return condition_of(effect, self.cut_points)

    def compare(
        self,
        operator: str,
        dimension: str,
        x: int | Mean,
        y: int | Mean | None = None,
        standard: str | None = None,
        state: State | None = None,
        threshold: float | None = None,
    ) -> bool:
        """One comparison, judged by the world's runtime: ``GREATER`` of ``x`` over ``y``, or
        ``ABOVE`` or ``BELOW`` of ``x`` against the comparison class ``standard`` at the
        language's ``z``. The arguments are entity indices or category means. A comparison of a
        numeric fluent (stage b3b) takes the state at the time point, ``RANGE`` as its
        standard, and the language's cut as its ``threshold``."""
        definition = self.world.definition
        if operator == GREATER:
            assert y is not None
            return greater(definition, dimension, x, y, state)
        assert standard is not None
        judge = above if operator == ABOVE else below
        if standard == RANGE:
            assert threshold is not None
            return judge(definition, dimension, x, RANGE, threshold, state)
        return judge(definition, dimension, x, comparison_class_of(standard), self.z)

    def is_pole(self, label: str) -> bool:
        return self.world.is_pole(label)

    def matrix(self, event_type: str) -> np.ndarray:
        """A two-place event type's requirement, or a category's base relation, over every
        ordered pair of instances, with a false diagonal."""
        return self.world.able(event_type)

    def projection(self, label: str) -> np.ndarray:
        """A patient capacity (``CANBE.<event type>``) for every instance."""
        return self.world.capacity(label)

    def ancestors(self, category: str) -> tuple[str, ...]:
        """The labels of a category's strict ancestors, from the top: of a category of
        entities, or (stage c5b) of a category of places in the place tree."""
        info = self.categories.get(category) or self.world.place_category[category]
        return info.ancestors

    def disjoint(self, a: str, b: str) -> bool:
        """Whether two categories share no instance: neither is the other or above it."""
        return a != b and a not in self.ancestors(b) and b not in self.ancestors(a)

    # The fixed test --------------------------------------------------------------------------

    def fixed(self, term: CategoryTerm, feature: str) -> tuple[int | None, str]:
        """Whether a PROPERTY feature, a PART feature, a one-place capacity, or (stage d10) a
        part property feature is fixed for a category term, and by which test: ``(1, test)`` or
        ``(0, test)`` when every possible member has that value, and ``(None, test)``
        otherwise. A scalar pole in the restriction holds nothing, because no rule reads a
        pole."""
        key = (term.plain, feature)
        if key not in self._fixed:
            test = self.world.place_fixed if self.is_place_term(term) else self.world.fixed
            self._fixed[key] = test(
                term.category, _restriction_keys(term), feature, self.cone_limit
            )
        return self._fixed[key]

    def fixed_count(self, term: CategoryTerm, label: str, number: int) -> tuple[int | None, str]:
        """Whether every possible member of a category term has exactly ``number`` parts of a
        rich kind (stage d10): the taxonomy's rule for counts (``World.fixed_count``)."""
        key = (term.plain, label, number)
        if key not in self._fixed:
            self._fixed[key] = self.world.fixed_count(
                term.category, _restriction_keys(term), label, number, self.cone_limit
            )
        return self._fixed[key]

    def part_present(self, term: CategoryTerm, part: str) -> bool:
        """Whether a part is present in every possible member of a category term (stage d10):
        the presupposition of a class-level part property or count predicate. Fixed present by
        the fixed test for a term without relative clauses; with one, present in every member
        of the subject set."""
        if term.clauses:
            members = self.members(term)
            return bool(self.world.column(part)[members].all())
        return self.fixed(term, part)[0] == 1

    # Evaluation ------------------------------------------------------------------------------

    def evaluate(self, proposition: Proposition) -> Evaluation:
        """Judge a logical form against the world."""
        if proposition.level == CLASS:
            if proposition.link:
                return self._evaluate_link(proposition)
            if proposition.profile or proposition.predicate.kind == PROFILE:
                return self._evaluate_profile(proposition)
            if proposition.causal or proposition.predicate.causal:
                return self._evaluate_causal(proposition)
            return self._evaluate_class(proposition)
        if proposition.level == INSTANCE:
            return self._evaluate_instance(proposition)
        if proposition.level == EVENT:
            return self._evaluate_event(proposition)
        if proposition.level in TIMED_LEVELS:
            return self._evaluate_timed(proposition)
        return _invalid(f"unknown level {proposition.level!r}")

    def is_true(self, proposition: Proposition) -> bool:
        evaluation = self.evaluate(proposition)
        return evaluation.valid and evaluation.true

    def grounded(self, proposition: Proposition) -> Proposition | None:
        """The proposition with its grounding, when it is true and usable in a document, and
        (stage d8a, WM.92) not empty: see :meth:`empty`."""
        if self.empty(proposition):
            return None
        evaluation = self.evaluate(proposition)
        if not (evaluation.valid and evaluation.felicitous):
            return None
        return dataclasses.replace(proposition, grounding=evaluation.grounding)

    # Empty truths (stage d8a, WM.92) ---------------------------------------------------------

    @property
    def skips_vacuous(self) -> bool:
        """Whether the corpus leaves out the propositions whose truth follows from the
        reachability analysis alone (``propositions.vacuous: skip``, the default)."""
        return self.vacuous_setting == VACUOUS_SKIP

    def vacuous(self, proposition: Proposition) -> str | None:
        """The kind of emptiness of a proposition whose truth, or falsity, follows from the
        world's reachability analysis alone (``docs/specs/WORLD_PHASE_D.md``, "Empty truths",
        Jon's ruling WM.92), or None: by symbol (:meth:`vacuous_by_symbol`), and where the
        world runs the analysis by individual, by individual too (:meth:`vacuous_by_individual`,
        Jon's ruling WM.183, stage d8b)."""
        found = self._vacuous(proposition)
        return None if found is None else found[0]

    def _vacuous(self, proposition: Proposition) -> tuple[str, bool] | None:
        """The kind of emptiness, and whether the rule by individual found it."""
        kind = self.vacuous_by_symbol(proposition)
        if kind is not None:
            return kind, False
        kind = self.vacuous_by_individual(proposition)
        return None if kind is None else (kind, True)

    def vacuous_by_symbol(self, proposition: Proposition) -> str | None:
        """The rule by symbol (stage d8a): a state or a change about a
        Boolean fluent is empty when the fluent's other value, or the value the change reaches,
        can never hold (``VACUOUS_FIXED_FLUENT``); a pair state or change, or a profile
        statement, when no pair of its pair fluent can ever hold (``VACUOUS_PAIR``, the rule of
        WM.75 (2) and WM.76 (3)); an ``able_now`` negative, or a causal statement, when no
        binding can ever perform the event type (``VACUOUS_EVENT_TYPE``); and, since the stage
        d11b follow-up (Jon's ruling WM.227), a causal statement whose literal is about a pair
        fluent or computed fact that can never hold (``VACUOUS_PAIR``: "things that are chased
        are not near the chaser" teaches nothing where no pair of the pair fluent ever holds).
        A count threshold that no entity meets (the third case of the ruling) waits for the
        sentences about counts of stage d10. The analysis over-approximates what can hold, so
        no proposition about a fact the world reaches is called empty."""
        reachability = self.world.reachability
        predicate, level = proposition.predicate, proposition.level
        if level == CLASS:
            if proposition.profile:
                # a chain fact's statement (stage d11a) is empty when no chain can ever hold
                return None if self.symbol_can_hold(predicate.label) else VACUOUS_PAIR
            if proposition.link:
                # a link statement (stage d9b) about a pair fluent that never holds is true
                # of no pair, as a profile statement about one is; and a negative one whose
                # predicate's symbol never holds follows from the analysis alone
                assert isinstance(proposition.subject, PairTerm)
                if not self.can_hold(proposition.subject.pair_fluent):
                    return VACUOUS_PAIR
                if not proposition.polarity and not self.symbol_can_hold(predicate.label):
                    return VACUOUS_PAIR
                return None
            if proposition.causal:
                assert isinstance(proposition.subject, EventTerm)
                event_type = proposition.subject.event_type
                if event_type in reachability.depths and reachability.depths[event_type] is None:
                    return VACUOUS_EVENT_TYPE
                if predicate.pair_literal and not self.causal_symbol_can_hold(predicate.label):
                    return VACUOUS_PAIR
            return None
        if level == ABLE_NOW:
            label = predicate.label
            if (
                not proposition.polarity
                and label in reachability.depths
                and reachability.depths[label] is None
            ):
                return VACUOUS_EVENT_TYPE
            return None
        if predicate.kind == COUNT_KIND and predicate.count is not None:
            # a count that no entity has of the kind of part (stage d10, the third case of
            # WM.92): false of every entity, by the world's counts alone
            counts = self.world.count_column(predicate.label)
            if not bool((counts == predicate.count.number).any()):
                return VACUOUS_COUNT
            return None
        if predicate.kind in PREPOSITIONAL_STATE_KINDS:
            # a pair state, or (stage d9a) a computed state, about a fact that can never hold
            label = predicate.label
            if label in reachability and not reachability.can_true(label):
                return VACUOUS_PAIR
            return None
        if predicate.kind == COUNT_KIND and predicate.count is not None:
            counts = self.world.count_column(predicate.label)
            if not bool((counts == predicate.count.number).any()):
                return VACUOUS_COUNT
            return None
        if (
            predicate.kind in (STATE_KIND, ARRANGEMENT)
            and not predicate.numeric
            and level in (STATE, CHANGE)
        ):
            label = predicate.label
            if label not in reachability:
                return None
            if level == STATE:
                # the opposite value can never hold: the statement is true of every time point
                return (
                    None
                    if reachability.fact(label).can(not proposition.polarity)
                    else VACUOUS_FIXED_FLUENT
                )
            fact = reachability.fact(label)
            if not (fact.can_true and fact.can_false):
                return VACUOUS_FIXED_FLUENT
        return None

    @property
    def never_for_individual(self) -> dict[tuple[str, str], set[bool]]:
        """With the analysis by individual (``analysis.reachability: individual``): the values
        that a fact can never take for an individual, or for an ordered pair of individuals
        (``"INSTANCE.1.1, INSTANCE.2.1"``, as the analysis writes it), from the analysis's
        exceptions. Empty at the symbol level."""
        if self._never_for_individual is None:
            never: dict[tuple[str, str], set[bool]] = {}
            reachability = self.world.reachability
            if reachability.level == "individual":
                for exception in reachability.exceptions:
                    value = exception["value"]
                    if isinstance(value, str):
                        value = value.lower() == "true"
                    key = (str(exception["fact"]), str(exception["individual"]))
                    never.setdefault(key, set()).add(bool(value))
            self._never_for_individual = never
        return self._never_for_individual

    @property
    def never_able(self) -> dict[str, frozenset[str]]:
        """With the analysis by individual: for each event type, the individuals its
        requirement admits that can never perform it (Jon's ruling WM.187), as the analysis
        records them. Empty at the symbol level."""
        if self._never_able is None:
            reachability = self.world.reachability
            self._never_able = (
                {label: frozenset(found) for label, found in reachability.never_able.items()}
                if reachability.level == "individual"
                else {}
            )
        return self._never_able

    def vacuous_by_individual(self, proposition: Proposition) -> str | None:
        """The rule by individual (Jon's ruling WM.183, stage d8b), where the world runs the
        analysis by individual: a state about a Boolean fluent is empty when its subject could
        never have had the other value (``VACUOUS_FIXED_FLUENT``), a change when its subject
        can never have both values, and a pair state or change when its pair can never hold
        (``VACUOUS_PAIR``); and, since the stage's follow-up (Jon's ruling WM.187), an
        ``able_now`` negative when its subject can never perform the event type
        (``VACUOUS_EVENT_TYPE``): "could not ... now" is said only where it could have been
        otherwise for that individual. None at the symbol level."""
        predicate, level = proposition.predicate, proposition.level
        if not isinstance(proposition.subject, str):
            return None
        subject = proposition.subject
        if level == ABLE_NOW:
            if proposition.polarity:
                return None
            never_able = self.never_able.get(predicate.label)
            return VACUOUS_EVENT_TYPE if never_able and subject in never_able else None
        never = self.never_for_individual
        if not never or level not in (STATE, CHANGE):
            return None
        if predicate.kind in PREPOSITIONAL_STATE_KINDS:
            key = (predicate.label, f"{subject}, {predicate.patient}")
            return VACUOUS_PAIR if True in never.get(key, ()) else None
        if predicate.kind in (STATE_KIND, ARRANGEMENT) and not predicate.numeric:
            values = never.get((predicate.label, subject))
            if not values:
                return None
            if level == STATE:
                return VACUOUS_FIXED_FLUENT if (not proposition.polarity) in values else None
            return VACUOUS_FIXED_FLUENT
        return None

    def empty(self, proposition: Proposition) -> bool:
        """Whether the corpus leaves the proposition out as empty (WM.92): it is
        :meth:`vacuous`, and the setting skips such propositions. A skipped proposition is
        counted once by kind for the statistics (:meth:`vacuous_report`), and those the rule
        by individual found apart."""
        if not self.skips_vacuous:
            return False
        found = self._vacuous(proposition)
        if found is None:
            return False
        kind, by_individual = found
        subject = proposition.subject
        key = (
            proposition.level,
            subject if isinstance(subject, str) else repr(subject),
            proposition.predicate.label,
            proposition.predicate.patient
            if isinstance(proposition.predicate.patient, str)
            else repr(proposition.predicate.patient),
            proposition.polarity,
            proposition.scene,
            proposition.time,
        )
        self._vacuous_seen[kind].add(key)
        if by_individual:
            self._vacuous_seen_individual[kind].add(key)
        return True

    def vacuous_report(self) -> dict[str, Any]:
        """The ``vacuous`` block of ``stats.yaml``: the setting, the distinct propositions left
        out as empty, by kind, and, with the analysis by individual, those among them that the
        rule by individual found (``by_individual``, WM.183 and WM.187)."""
        report: dict[str, Any] = {
            "setting": self.vacuous_setting,
            "skipped": {kind: len(seen) for kind, seen in self._vacuous_seen.items()},
        }
        if self.world.reachability.level == "individual":
            report["by_individual"] = {
                kind: len(seen) for kind, seen in self._vacuous_seen_individual.items()
            }
        return report

    def _term_problem(self, term: Any, what: str) -> str:
        world = self.world
        if not isinstance(term, CategoryTerm):
            return f"the {what} of a class-level proposition is a category term"
        if self.is_place_term(term):
            # a category of places (stage c5b), or the generic noun for places (stage d8a):
            # restricted by place features and place poles, and never by a relative clause
            for literal in term.restriction:
                if literal.pole:
                    if not world.is_place_pole(literal.feature):
                        return f"{literal.feature!r} is not a pole of a place scalar"
                    if not literal.positive:
                        return "a scalar pole in a restriction is never negated"
                elif literal.feature not in world.place_feature_kind:
                    return (
                        f"{literal.feature!r} is not a place property or part: a category of "
                        "places is restricted by place features"
                    )
            if term.clauses:
                return "a category of places takes no relative clause"
            return ""
        if term.category != THING and term.category not in self.categories:
            return f"unknown category {term.category!r}"
        for literal in term.restriction:
            if literal.pole:
                if not self.is_pole(literal.feature):
                    return f"unknown scalar pole {literal.feature!r}"
                if not literal.positive:
                    return "a scalar pole in a restriction is never negated"
            elif literal.count is not None:
                # a counted part noun (stage d8b, stated since stage d10): the count of a rich
                # kind of part, with a counting determiner
                if not world.is_count(literal.feature):
                    return f"{literal.feature!r} is not a count of a kind of part"
            elif world.is_part_property(literal.feature):
                # a part noun with an adjective (stage d10): a positive literal, "with long
                # wings"; "without long wings" would presuppose the wings
                if not literal.positive:
                    return "a part property in a restriction is never negated"
            elif world.feature_kind.get(literal.feature) not in (IS, HAS):
                return f"{literal.feature!r} is not a PROPERTY or PART feature"
        for clause in term.clauses:
            if clause.kind == CAN:
                if world.feature_kind.get(clause.label) != CAN:
                    return f"{clause.label!r} is not a one-place event type"
                if clause.other is not None:
                    return "a one-place event type in a relative clause has no other category"
            elif clause.kind == VERB:
                if clause.label not in world.binary:
                    return f"unknown two-place event type {clause.label!r}"
                if (clause.patient is None) == (clause.agent is None):
                    return (
                        "a two-place event type in a relative clause has a patient category or "
                        "an agent category"
                    )
                problem = self._term_problem(clause.other, "category of a relative clause")
                if problem:
                    return problem
                if clause.other.category == THING:
                    return "a relative clause is about a category, not about the generic noun"
            else:
                return (
                    "a class-level relative clause holds a one-place or a two-place event type, "
                    f"not {clause.kind!r}"
                )
        return ""

    def _predicate_problem(self, predicate: Predicate) -> str:
        world = self.world
        kind, label = predicate.kind, predicate.label
        if kind == PART_PROPERTY_KIND:
            if not world.is_part_property(label):
                return f"{label!r} is not a part property feature"
            return ""
        if kind == COUNT_KIND:
            # a count predicate (stage d10): the exact count, one or more
            if not world.is_count(label):
                return f"{label!r} is not a count of a kind of part"
            if predicate.count is None or predicate.count.operator != EXACT:
                return "a count predicate says the exact number of parts"
            return ""
        if kind in FEATURE_KINDS:
            # a place property or part (stage c4c) is a feature of a place
            kind_of = world.feature_kind.get(label) or world.place_feature_kind.get(label)
            if kind_of != kind:
                what = {
                    IS: "a PROPERTY feature",
                    HAS: "a PART feature",
                    CAN: "a one-place event type",
                }
                return f"{label!r} is not {what[kind]}"
        elif kind == COMPARISON:
            comparison = predicate.comparison
            if world.is_numeric_pole(label):
                if comparison != RANGE:
                    return f"a numeric pole ({label}) compares with RANGE, the ends of its range"
            elif world.is_place_pole(label):
                # a place pole (stage c4c) compares with a category of places, or EVERYPLACE
                if comparison is None:
                    return "a comparison names its comparison class"
                if comparison != EVERYPLACE and comparison not in world.place_category:
                    return (
                        f"unknown comparison class {comparison!r} for a place pole: a category "
                        "of places, or EVERYPLACE"
                    )
            elif not self.is_pole(label):
                return f"unknown scalar pole {label!r}"
            elif comparison is None:
                return "a comparison names its comparison class"
            elif comparison != ENTITY and comparison not in self.categories:
                return f"unknown comparison class {comparison!r}: a category, or ENTITY"
        elif kind == COMPARATIVE:
            if (
                label not in world.scalars
                and label not in world.numeric_fluents
                and label not in world.place_scalars
            ):
                return (
                    f"{label!r} is not a scalar dimension, a numeric fluent, or a place scalar: "
                    "a comparative is about one"
                )
            if predicate.patient is None:
                return "a comparative has a patient: the argument the subject exceeds"
            if predicate.comparison is not None:
                return "a comparative has no comparison class: it compares two values"
        elif kind == MEMBER:
            if label not in self.categories and label not in world.place_category:
                return f"unknown category {label!r}"
        elif kind == PROJECTION:
            if (
                label not in world.patient_capacities
                and label not in world.place_patient_capacities
            ):
                return f"unknown patient capacity {label!r}"
        elif kind == VERB:
            if label not in world.binary:
                return f"unknown two-place event type {label!r}"
        elif kind == STATE_KIND:
            if label in world.numeric_fluents:
                if predicate.direction not in CHANGE_DIRECTIONS:
                    return (
                        f"a change of the numeric fluent {label} has a direction, increase or "
                        "decrease; a numeric fluent is never a state, its poles are"
                    )
            elif label not in world.fluents:
                return f"unknown fluent {label!r}"
            elif predicate.direction is not None:
                return f"the Boolean fluent {label} has no direction"
        elif kind == ARRANGEMENT:
            # an arrangement noun (stage d10b, WM.87): the arrangement fact it names
            if label not in world.arrangement_facts:
                return (
                    f"{label!r} is not an arrangement fact: a derived fluent that reads the "
                    "attachment pair fluent"
                )
            if predicate.direction is not None:
                return "an arrangement fact has no direction"
        elif kind == PAIR_STATE:
            # a pair state (stage c4b): a pair fluent, or (stage c4c, WM.73) SAME on a
            # functional one, with the second argument as its patient
            if not world.is_pair_fluent(label) and world.is_same_literal(label) is None:
                return f"unknown pair fluent {label!r}: a pair fluent, or SAME on a functional one"
            if predicate.patient is None:
                return "a pair state has a patient: the second argument of the pair"
        elif kind == COMPUTED_STATE:
            # a computed state (stage d9a): a two-argument computed fact other than SAME, of
            # form 1 or 3, or (stage d11a) a chain fact, with the second argument as its patient
            if not world.is_computed_pair(label):
                return (
                    f"unknown computed fact {label!r}: a computed state is about a fact of form "
                    "1, 3, or 4 (PARTNERS, VIA, VIAOF, or CHAIN) with two arguments"
                )
            if predicate.patient is None:
                return "a computed state has a patient: the second argument of the fact"
        elif kind == PLACE_RELATION:
            if label != world.place_relation:
                return f"{label!r} is not the adjacency relation between places"
            if predicate.patient is None:
                return "a place relation has a patient: the other place"
        elif kind == PLACE_EVENT:
            if not world.is_place_event_type(label):
                return f"unknown place event type {label!r}"
            if not world.event_names(label):
                return f"{label} has no dynamics: no event is a move or an act of it"
            if predicate.patient is None:
                return "an event of a place event type has a patient: the place"
        elif kind == PROFILE:
            if world.is_chain_fact(label):
                # the asymmetric statement of a chain fact (stage d11a, WM.81): "things that
                # things are above are not above them"; its symmetric form is a statement
                # too, false wherever a chain holds (the form change's false item); a chain
                # fact has no one-partner statement, since it has no count and no backward word
                if predicate.form not in PROFILE_FORMS or predicate.count is not None:
                    return f"{label} is a chain fact: it has no one-partner statement"
            elif not world.is_pair_fluent(label):
                return f"{label!r} is not a pair fluent: a profile statement is about one"
            elif predicate.form in COUNT_FORMS:
                # a one-partner statement (stage d8b): a count, and the backward form on a pair
                # fluent that is not symmetric and not a location fluent (a place is never a
                # subject)
                if predicate.count is None:
                    return "a one-partner profile statement has a count"
                if predicate.form == BACKWARD_PARTNERS and (
                    world.symmetric(label) or world.is_location_fluent(label)
                ):
                    return (
                        f"{label} has no backward one-partner statement: a symmetric pair "
                        "fluent's partners are the same both ways, and a place is never a subject"
                    )
            elif world.is_location_fluent(label):
                return (
                    f"{label!r} is not a pair fluent between entities: a symmetry statement is "
                    "about one"
                )
            elif predicate.form not in PROFILE_FORMS:
                return "a profile statement has a form, symmetric or asymmetric"
            elif predicate.count is not None:
                return "a symmetry statement has no count"
        elif kind == LINK:
            # a link statement (stage d9b): the second symbol of a link, a pair fluent between
            # entities, SAME on a location fluent (a scope), or a computed fact between
            # entities (an inclusion in one); the first is in the subject
            problem = self._link_symbol_problem(label)
            if problem:
                return problem
            if predicate.value is not None or predicate.form is not None:
                return "a link statement's polarity says the kind of link: no value, no form"
        elif kind in CAUSAL_KINDS and is_with_label(label):
            # a form-2 literal (stage d11a, WM.213): a declared computed fact of one argument,
            # said of an entity, read by a precondition and written by no effect; the
            # statement is said with the pair fluent's preposition, or its backward word, and
            # a quantified generic noun that carries the feature ("near no things with wings")
            if not world.definition.is_computed(label):
                return f"{label!r} is not a computed fact of the world"
            fluent, backward, feature = with_parts(label)
            if not world.is_pair_fluent(fluent):
                return f"unknown pair fluent {fluent!r}"
            if world.signature(label)[0] != ENTITY_SORT:
                return f"{label} is said of a place, which is never a subject"
            if kind == EFFECT:
                return f"{label} is computed from the pairs, never written: no effect sets it"
            if predicate.direction is not None:
                return f"the computed literal {label} has a value, not a direction"
            if not isinstance(predicate.value, bool):
                return f"an {kind} statement has a value, true or false"
        elif kind in CAUSAL_KINDS and is_computed_pair_label(label):
            # a computed literal (stage d9b): a declared computed fact of form 1 or 3 with two
            # arguments, or (stage d11a) a chain fact, said of an entity, read by a
            # precondition and written by no effect
            if not world.is_computed_pair(label):
                return (
                    f"{label!r} is not a computed fact with two arguments said of an entity: a "
                    "causal statement reads PARTNERS, VIA, VIAOF, or CHAIN between the "
                    "participants"
                )
            if kind == EFFECT:
                return f"{label} is computed from the pairs, never written: no effect sets it"
            if predicate.direction is not None:
                return f"the computed literal {label} has a value, not a direction"
            if not isinstance(predicate.value, bool):
                return f"an {kind} statement has a value, true or false"
        elif kind in CAUSAL_KINDS and is_pair_literal_label(label):
            # a pair literal (stage c5a): a pair fluent, SAME on a functional one, or SOME of
            # the subject's role on a pair fluent between entities
            fluent = pair_fluent_of_label(label)
            if not world.is_pair_fluent(fluent):
                return f"unknown pair fluent {fluent!r}"
            if is_same_label(label):
                if world.is_same_literal(label) is None:
                    return f"{label} needs a functional pair fluent"
                if kind == EFFECT:
                    return f"{label} is read, never written: no effect sets SAME"
            elif is_some_label(label):
                if world.is_location_fluent(fluent):
                    return f"{label} is constant: every entity is at a place"
                if kind == EFFECT and predicate.value is not False:
                    # the automatic ending (stage d9b) is the one effect on SOME: a move ends
                    # every pair of the mover, so "become near no things"
                    return f"an effect on {label} is an automatic ending, whose value is false"
            elif is_someof_label(label):
                if world.is_location_fluent(fluent):
                    return f"{label} is about a place, which is never a subject"
                if world.symmetric(fluent):
                    return f"{label} on a symmetric pair fluent is SOME: the statement says it"
                if kind == EFFECT and predicate.value is not False:
                    return f"an effect on {label} is an automatic ending, whose value is false"
            if predicate.direction is not None:
                return f"the pair literal {label} has a value, not a direction"
            if not isinstance(predicate.value, bool):
                return f"an {kind} statement has a value, true or false"
        elif kind in CAUSAL_KINDS:
            if label in world.numeric_fluents:
                if kind == PRECONDITION:
                    return (
                        f"a precondition on the numeric fluent {label} is a threshold, which no "
                        "word of the language states (decision 23)"
                    )
                if predicate.direction not in EFFECT_DIRECTIONS:
                    return f"an effect statement about {label} has a direction, raises or lowers"
                if predicate.value is not None:
                    return "a numeric effect statement has a direction, not a value"
            elif label not in world.base_fluents:
                return (
                    f"{label!r} is not a base fluent: a causal statement is about a base "
                    "fluent, because the definition guarantees nothing about a derived one"
                )
            elif predicate.direction is not None:
                return f"the Boolean fluent {label} has a value, not a direction"
            elif not isinstance(predicate.value, bool):
                return f"an {kind} statement has a value, true or false"
        else:
            return f"unknown predicate kind {kind!r}"
        if kind not in CAUSAL_KINDS and predicate.value is not None:
            return "only an effect or a precondition has a value"
        if predicate.direction is not None and kind not in (STATE_KIND, EFFECT):
            return "only a numeric change or a numeric effect statement has a direction"
        if predicate.direction is not None and not predicate.numeric:
            return "only a predicate about a numeric fluent has a direction"
        if (kind == PROFILE) != (predicate.form is not None):
            return "a profile statement, and only one, has a form"
        if (
            kind in (VERB, COMPARATIVE, PAIR_STATE, PLACE_EVENT, COMPUTED_STATE, PLACE_RELATION)
        ) != (predicate.patient is not None):
            return (
                "a two-place event type, a comparative, a pair state, a computed state, a place "
                "relation, or a place event type, and only one, has a patient"
            )
        if kind == LINK and predicate.comparison is not None:
            return "a link statement has no comparison class"
        if kind != COMPARISON and predicate.comparison is not None:
            return "only a comparison (a scalar pole) has a comparison class"
        return ""

    def _evaluate_class(self, proposition: Proposition) -> Evaluation:
        subject, predicate = proposition.subject, proposition.predicate
        quantifier, polarity = proposition.quantifier, proposition.polarity
        kind = predicate.kind
        problem = self._term_problem(subject, "subject") or self._predicate_problem(predicate)
        if problem:
            return _invalid(problem)
        assert isinstance(subject, CategoryTerm)
        problem = self._class_sort_problem(subject, predicate)
        if problem:
            return _invalid(problem)
        place = self.is_place_term(subject)
        if kind in COMPARISON_KINDS:
            if quantifier is not None:
                return _invalid(f"a class-level {kind} has no quantifier")
        elif quantifier not in QUANTIFIERS:
            return _invalid(f"unknown quantifier {quantifier!r}")
        if quantifier in UNIVERSALS and not polarity:
            return _invalid(f"{quantifier} never has a negative polarity")
        if quantifier in NEC_QUANTIFIERS:
            if kind not in NEC_KINDS:
                return _invalid(
                    f"{quantifier} applies to one-place predicates only: relation facts and "
                    f"patient capacities take the extensional quantifiers"
                )
            if subject.clauses:
                return _invalid(
                    f"{quantifier} needs a fixed test, and a subject with a relative clause has "
                    f"none: it takes the extensional quantifiers"
                )
        if kind in PART_KINDS:
            # a part property or a count (stage d10) presupposes the part: the subject's part
            # is fixed present, so that no sentence states a part property of a missing part
            part = (
                part_and_property(predicate.label)[0]
                if kind == PART_PROPERTY_KIND
                else part_of_count(predicate.label)
            )
            if not self.part_present(subject, part):
                return _invalid(
                    f"{predicate.label} presupposes {part}, which is not fixed present for "
                    f"{subject}"
                )
            if kind == COUNT_KIND and not polarity:
                return _invalid("a count is stated positively: the number the members have")
        members = self.members(subject)
        if len(members) == 0:
            return _invalid("the subject set is empty")

        if kind in COMPARISON_KINDS:
            if predicate.numeric:
                return _invalid(
                    "a numeric fluent is compared at a time point of a scene, never at the "
                    "class level"
                )
            if subject.restriction or subject.clauses:
                return _invalid(
                    f"a class-level {kind} is a statement about the category's mean, not about "
                    "a restricted set"
                )
            if kind == COMPARISON:
                return self._class_comparison(subject, members, predicate, polarity)
            return self._class_comparative(subject, members, predicate, polarity)
        if kind == MEMBER:
            if quantifier not in UNIVERSALS:
                return _invalid("a membership sentence takes all, nec_all, no, or nec_no")
            return self._class_member(subject, members, predicate.label, quantifier, polarity)

        grounding: dict[str, Any]
        fixed_value: int | None = None
        fixed_test = EXACT
        if kind in (VERB, PLACE_EVENT, PLACE_RELATION):
            # a relation fact: a two-place event type with a patient category, or (stage c5b)
            # a place event type with a category of places as its patient, over the bindings
            # of an entity and a place; or (stage d9b, WM.83) the adjacency of two categories
            # of places, over the pairs of distinct places, from the relation's matrix
            patient = predicate.patient
            problem = self._term_problem(patient, "patient")
            if problem:
                return _invalid(problem)
            assert isinstance(patient, CategoryTerm)
            if kind != VERB and patient.category == SOMEPLACE:
                return _invalid("a relation fact is about a category of places")
            patients = self.members(patient)
            pairs = len(members) * len(patients)
            if kind != PLACE_EVENT:
                pairs -= len(np.intersect1d(members, patients))
            if pairs == 0:
                return _invalid("there is no pair of distinct instances")
            if kind == PLACE_RELATION:
                relation = relation_matrix(self.world.definition, predicate.label)
                count = int(relation[np.ix_(members, patients)].sum())
            else:
                count = int(self.matrix(predicate.label)[np.ix_(members, patients)].sum())
            total = pairs
            grounding = {"proportion": _number(count / total), "pairs": total, "test": OBSERVED}
        else:
            if kind == PROJECTION and place:
                column = self.world.place_capacity(predicate.label)[members]
            elif kind == PROJECTION:
                column = self.projection(predicate.label)[members]
            elif kind == COUNT_KIND:
                # the members with exactly the number of parts (stage d10)
                assert predicate.count is not None
                counts = self.world.count_column(predicate.label)[members]
                column = (counts == predicate.count.number).astype(np.int64)
            elif place:
                column = self.world.place_column(predicate.label)[members]
            else:
                column = self.world.column(predicate.label)[members]
            count, total = int(column.sum()), len(members)
            grounding = {"proportion": _number(count / total), "instances": total}
            if kind == COUNT_KIND and not subject.clauses:
                assert predicate.count is not None
                fixed_value, fixed_test = self.fixed_count(
                    subject, predicate.label, predicate.count.number
                )
                grounding["fixed"] = fixed_value is not None
            elif kind in (*FEATURE_KINDS, PART_PROPERTY_KIND) and not subject.clauses:
                fixed_value, fixed_test = self.fixed(subject, predicate.label)
                grounding["fixed"] = fixed_value is not None
            grounding["test"] = OBSERVED

        asserted = count if polarity else total - count
        if quantifier in NEC_QUANTIFIERS:
            true = fixed_value == (1 if quantifier == NEC_ALL else 0)
            grounding["test"] = fixed_test
        elif quantifier in (ALL, NO):
            true = asserted == total if quantifier == ALL else count == 0
        elif quantifier == MOST:
            true = asserted > total / 2
        else:
            true = asserted > 0
        felicitous = true and self.statable(proposition)
        if quantifier == MOST:
            felicitous = felicitous and asserted >= self.quantifiers.most_usage_min * total - 1e-9
        if quantifier == SOME and self.quantifiers.some_exclude_all and felicitous:
            # the implicature: "some" is left out when the language's "all" (or "no") is true
            universal = self.universal(not polarity)
            if universal in NEC_QUANTIFIERS:
                universal_true = kind in NEC_KINDS and fixed_value == (1 if polarity else 0)
            else:
                universal_true = asserted == total
            felicitous = not universal_true
        return Evaluation(True, true, felicitous, grounding)

    def _class_comparison(
        self, subject: CategoryTerm, members: np.ndarray, predicate: Predicate, polarity: bool
    ) -> Evaluation:
        """A class-level pole: the category's mean against its comparison class, an ancestor
        of the category or ``ENTITY``, judged by the runtime's ``above`` or ``below``."""
        category = subject.category
        if category == THING:
            return _invalid("the generic noun has no comparison class")
        comparison = predicate.comparison
        assert comparison is not None and predicate.operator is not None
        place = self.is_place_term(subject)
        top = self.world.sorts[self.class_sort(subject)].comparison_root
        if comparison != top and comparison not in self.ancestors(category):
            return _invalid(
                f"the comparison class of {category} is one of its ancestors, or {top}, not "
                f"{comparison!r}"
            )
        scalar = pole_dimension(predicate.label)
        has_pole = self.compare(predicate.operator, scalar, Mean(category), standard=comparison)
        _, mean, sd = self.comparison_class(comparison, scalar)
        column = (
            self.world.place_scalar_column(scalar) if place else self.world.scalar_column(scalar)
        )
        grounding = {
            "value": _number(column[members].mean()),
            "comparison": comparison,
            "mean": _number(mean),
            "sd": _number(sd),
            "instances": len(members),
            "z": self.z,
            "test": MEAN,
        }
        true = has_pole == polarity
        return Evaluation(True, true, true, grounding)

    def _class_comparative(
        self, subject: CategoryTerm, members: np.ndarray, predicate: Predicate, polarity: bool
    ) -> Evaluation:
        """A class-level comparative: the subject category's mean exceeds the patient
        category's, by the runtime's ``greater``. Never negated."""
        if not polarity:
            return _invalid("a comparative is never negated: say it the other way round")
        patient = predicate.patient
        problem = self._term_problem(patient, "patient")
        if problem:
            return _invalid(problem)
        assert isinstance(patient, CategoryTerm)
        if THING in (subject.category, patient.category):
            return _invalid("a comparative compares the means of two categories, not of things")
        if patient.restriction or patient.clauses:
            return _invalid("a class-level comparative compares the means of plain categories")
        if patient.category == subject.category:
            return _invalid("a category is not compared with itself")
        others = self.members(patient)
        scalar = predicate.label
        true = self.compare(GREATER, scalar, Mean(subject.category), Mean(patient.category))
        if self.is_place_term(subject):
            column = self.world.place_scalar_column(scalar)
        else:
            column = self.world.scalar_column(scalar)
        grounding = {
            "value": _number(column[members].mean()),
            "other": _number(column[others].mean()),
            "instances": len(members),
            "other_instances": len(others),
            "test": MEAN,
        }
        return Evaluation(True, true, true, grounding)

    def _class_member(
        self,
        subject: CategoryTerm,
        members: np.ndarray,
        category: str,
        quantifier: str,
        polarity: bool,
    ) -> Evaluation:
        if subject.category == THING:
            return _invalid("the generic noun is not below any category")
        if subject.category == category:
            return _invalid("a category is not said to be a member of itself")
        above = category in self.ancestors(subject.category)
        apart = self.disjoint(subject.category, category)
        true = apart if quantifier in (NO, NEC_NO) else above
        if self.is_place_term(subject):
            share = np.isin(members, self.world.place_below(category)).mean()
        else:
            share = np.isin(members, self.world.below(category)).mean()
        grounding = {"proportion": _number(share), "instances": len(members), "test": TREE}
        felicitous = true and self.statable(
            Proposition(CLASS, subject, Predicate(MEMBER, category), polarity, quantifier)
        )
        return Evaluation(True, true, felicitous, grounding)

    def _evaluate_instance(self, proposition: Proposition) -> Evaluation:
        subject, predicate = proposition.subject, proposition.predicate
        world = self.world
        if proposition.quantifier is not None:
            return _invalid("an instance-level proposition has no quantifier")
        if proposition.scene is not None or proposition.event is not None:
            return _invalid("only an event-level proposition has a scene and an event")
        if proposition.time is not None:
            return _invalid("only a state, a change, or an able_now proposition has a time point")
        if isinstance(subject, str) and world.is_place(subject):
            return self._evaluate_place(proposition)
        if not isinstance(subject, str) or subject not in self.instance_index:
            return _invalid(f"unknown instance {subject!r}")
        problem = self._predicate_problem(predicate)
        if problem:
            return _invalid(problem)
        if predicate.kind in (STATE_KIND, ARRANGEMENT, PAIR_STATE) or predicate.numeric:
            return _invalid("a fluent is stated at a time point of a scene, never timelessly")
        if predicate.kind == PLACE_EVENT:
            return _invalid("an event of a place event type is reported in a scene")
        if self._about_a_place(predicate):
            return _invalid(f"{predicate.label} is said of a place, and {subject} is an entity")
        index = self.instance_index[subject]
        kind, label = predicate.kind, predicate.label
        grounding: dict[str, Any]
        if kind in FEATURE_KINDS:
            value = bool(world.column(label)[index])
            grounding = {"value": int(value), "test": VALUE}
        elif kind == PART_PROPERTY_KIND:
            # a part property (stage d10) presupposes the part: no sentence states a part
            # property of a missing part
            part = part_and_property(label)[0]
            if not world.column(part)[index]:
                return _invalid(f"{subject} has no {part}: {label} presupposes it")
            value = bool(world.column(label)[index])
            grounding = {"value": int(value), "test": VALUE}
        elif kind == COUNT_KIND:
            # a count (stage d10): the exact number of parts, stated positively of an entity
            # with the part
            if not proposition.polarity:
                return _invalid("a count is stated positively: the number the entity has")
            assert predicate.count is not None
            number = int(world.count_column(label)[index])
            if number == 0:
                return _invalid(f"{subject} has no {part_of_count(label)}: a count presupposes it")
            value = number == predicate.count.number
            grounding = {"value": number, "test": VALUE}
        elif kind == PROJECTION:
            value = bool(self.projection(label)[index])
            grounding = {"value": int(value), "test": VALUE}
        elif kind == MEMBER:
            value = label in self.paths[index]
            grounding = {"value": int(value), "test": TREE}
        elif kind == COMPARISON:
            comparison = predicate.comparison
            assert comparison is not None and predicate.operator is not None
            if comparison not in self.paths[index]:
                return _invalid(f"{subject} is not below the comparison class {comparison!r}")
            scalar = pole_dimension(label)
            value = self.compare(predicate.operator, scalar, index, standard=comparison)
            _, mean, sd = self.comparison_class(comparison, scalar)
            grounding = {
                "value": _number(world.scalar_column(scalar)[index]),
                "mean": _number(mean),
                "sd": _number(sd),
                "z": self.z,
                "test": VALUE,
            }
        elif kind == COMPARATIVE:
            if not proposition.polarity:
                return _invalid("a comparative is never negated: say it the other way round")
            patient = predicate.patient
            if not isinstance(patient, str) or patient not in self.instance_index:
                return _invalid(f"unknown patient instance {patient!r}")
            if patient == subject:
                return _invalid("an instance is never compared with itself")
            other = self.instance_index[patient]
            value = self.compare(GREATER, label, index, other)
            column = world.scalar_column(label)
            grounding = {
                "value": _number(column[index]),
                "other": _number(column[other]),
                "test": VALUE,
            }
        else:
            patient = predicate.patient
            if not isinstance(patient, str) or patient not in self.instance_index:
                return _invalid(f"unknown patient instance {patient!r}")
            if patient == subject:
                return _invalid("an instance is never related to itself")
            value = bool(self.matrix(label)[index, self.instance_index[patient]])
            grounding = {"value": int(value), "test": VALUE}
        true = value == proposition.polarity
        return Evaluation(True, true, true, grounding)

    def _about_a_place(self, predicate: Predicate) -> bool:
        """Whether a predicate is said of a place (stage c4c), by the signatures (stage d1): a
        place property or part, a category of places, a place pole, a comparative on a place
        scalar, or a place patient capacity."""
        return self.world.sort_said_of(predicate.label) == PLACE_SORT

    def _class_sort_problem(self, subject: CategoryTerm, predicate: Predicate) -> str:
        """Why a class-level predicate cannot be said of its subject's kind of thing (stage
        c5b), or an empty string. A category of places takes place properties and parts, place
        patient capacities, place poles, comparatives on a place scalar with a category of
        places, and membership in a category of places; a category of entities takes none of
        them. The agent of an event type is a category of entities, the patient of a two-place
        event type too, and the patient of a place event type a category of places."""
        place = self.is_place_term(subject)
        kind, label = predicate.kind, predicate.label
        if kind in (CAN, VERB, PLACE_EVENT):
            # the roles by the event type's signature (stage d1)
            signature = self.world.signature(label)
            if self.class_sort(subject) != signature[0]:
                if place:
                    return (
                        f"a category of places is never the agent of {label}: a place does nothing"
                    )
                return f"a category of {self.class_sort(subject)}s is never the agent of {label}"
            if len(signature) == 1:
                return ""
            patient_is_place = self.is_place_term(predicate.patient)
            if signature[1] == PLACE_SORT and not patient_is_place:
                return f"the patient of the place event type {label} is a category of places"
            if signature[1] != PLACE_SORT and patient_is_place:
                return f"the patient of {label} is a category of entities, not of places"
            return ""
        if kind == PLACE_RELATION:
            # the adjacency of two categories of places (stage d9b)
            if not place:
                return (
                    f"{label} relates two places, and {subject.category} is a category of entities"
                )
            if not self.is_place_term(predicate.patient):
                return f"the patient of {label} is a category of places"
            return ""
        if place != self._about_a_place(predicate):
            said_of, subject_is = ("a place", "entities") if not place else ("an entity", "places")
            return (
                f"{label} is said of {said_of}, and {subject.category} is a category of "
                f"{subject_is}"
            )
        if kind == COMPARATIVE and place != self.is_place_term(predicate.patient):
            return "a comparative compares two categories of entities, or two of places"
        return ""

    def _evaluate_place(self, proposition: Proposition) -> Evaluation:
        """An instance-level proposition about a place (stage c4c, Jon's ruling 3 of WM.73): a
        place property or part, read from the places' static facts; membership in a category of
        places, from the place tree; a place pole, judged by the runtime against a category of
        places the place is below (or ``EVERYPLACE``) at the language's ``z``; or a comparative
        with another place on a place scalar."""
        subject, predicate = proposition.subject, proposition.predicate
        world = self.world
        assert isinstance(subject, str)
        problem = self._predicate_problem(predicate)
        if problem:
            return _invalid(problem)
        if predicate.kind not in (IS, HAS, MEMBER, COMPARISON, COMPARATIVE, PLACE_RELATION):
            return _invalid(
                "a place has features, categories, scalars, and neighbors, and nothing else"
            )
        if not self._about_a_place(predicate):
            return _invalid(f"{predicate.label} is said of an entity, and {subject} is a place")
        index = world.place_index[subject]
        kind, label = predicate.kind, predicate.label
        path = world.place_path(subject)
        grounding: dict[str, Any]
        if kind == PLACE_RELATION:
            # a neighbor (stage d9a): the adjacency relation between two places of the world,
            # from the places' coordinates and the world's distance, as the runtime reads it
            patient = predicate.patient
            if not isinstance(patient, str) or not world.is_place(patient):
                return _invalid(f"{patient!r} is not a place: a place is next to a place")
            if patient == subject:
                return _invalid("a place is never next to itself")
            other = world.place_index[patient]
            value = bool(relation_matrix(world.definition, label)[index, other])
            grounding = {"value": int(value), "test": DEFINITION}
        elif kind in (IS, HAS):
            value = bool(world.place_column(label)[index])
            grounding = {"value": int(value), "test": VALUE}
        elif kind == MEMBER:
            value = label in path
            grounding = {"value": int(value), "test": TREE}
        elif kind == COMPARISON:
            comparison = predicate.comparison
            assert comparison is not None and predicate.operator is not None
            if comparison != EVERYPLACE and comparison not in path:
                return _invalid(f"{subject} is not below the comparison class {comparison!r}")
            scalar = pole_dimension(label)
            value = self.compare(predicate.operator, scalar, index, standard=comparison)
            _, mean, sd = self.comparison_class(comparison, scalar)
            grounding = {
                "value": _number(world.place_scalar_column(scalar)[index]),
                "mean": _number(mean),
                "sd": _number(sd),
                "z": self.z,
                "test": VALUE,
            }
        else:
            if not proposition.polarity:
                return _invalid("a comparative is never negated: say it the other way round")
            patient = predicate.patient
            if not isinstance(patient, str) or not world.is_place(patient):
                return _invalid(f"{patient!r} is not a place: a place is compared with a place")
            if patient == subject:
                return _invalid("a place is never compared with itself")
            other = world.place_index[patient]
            value = self.compare(GREATER, label, index, other)
            column = world.place_scalar_column(label)
            grounding = {
                "value": _number(column[index]),
                "other": _number(column[other]),
                "test": VALUE,
            }
        true = value == proposition.polarity
        return Evaluation(True, true, true, grounding)

    # Causal statements -----------------------------------------------------------------------

    def has_entry(
        self,
        event_type: str,
        kind: str,
        role: str,
        fluent: str,
        value: bool | None,
        direction: str | None = None,
        condition: tuple[Condition, ...] = (),
    ) -> bool:
        """Whether an event type's definition has the effect (``kind`` ``effect``) or the
        precondition literal (``precondition``) that sets, or requires, the fluent of the role
        to the value; for a numeric effect (stage b3b), the effect of the ``direction``'s sign;
        for a conditional effect statement, the effect under exactly that ``condition`` (a
        numeric threshold literal at the language's cut being its numeric pole, WM.35); for a
        pair literal (stage c5a), the pair effect or the pair literal (:func:`effect_states`,
        :func:`literal_matches`), compiled literals included; for an automatic ending (stage
        d9b), the ending that guarantees the statement (:meth:`ending_guaranteed`). A category
        of event types has it when every event type below it does. An unconditional statement
        needs an unconditional effect (stage b1): an effect with a condition guarantees nothing
        after every event."""
        definition = self.world.definition
        symmetric = self.symmetric_pairs
        for label in self.world.event_types_below(event_type):
            record = definition.event_type(label)
            if kind == EFFECT:
                found = any(
                    effect_matches(
                        e,
                        role,
                        fluent,
                        value,
                        direction,
                        condition,
                        self.cut_points,
                        symmetric,
                        self.included_pairs,
                    )
                    and (not e.ending or self.ending_guaranteed(record, e, fluent))
                    for e in record.effects
                )
            else:
                found = any(
                    literal_matches(lit, role, fluent, value, symmetric)
                    for lit in record.precondition
                )
            if not found:
                return False
        return True

    def ending_guaranteed(self, record: Any, effect: Any, fluent: str) -> bool:
        """Whether a move's automatic ending guarantees the statement ``NOT SOME.PAIRFL.k(agent)``
        (``fluent`` ``SOME.PAIRFL.k``, the mover's row) or ``NOT SOMEOF.PAIRFL.k(agent)`` (its
        column) after every event of the move (stage d9b). The ending ends every pair of the
        mover on a scoped pair fluent whose link no longer holds after the step's named
        effects: a scope is an inclusion in ``SAME`` on the location fluent, the mover's place
        changed and no partner's did, so every pair ends, unless the move carries the partner
        along (stage d3b): the pairs between the mover and the members of its carry group are
        kept, on every pair fluent. So the statement is guaranteed when the move has no carry
        effect; and when it has, only on the carrying pair fluent itself, on the side opposite
        the carrier (the row when the second argument carries, the column when the first does),
        because a partner there would be a carrier of the mover, and the mover's own carried
        entity, which the acyclic profile of every carrying pair fluent rules out (stage d6).
        The statement's pair fluent is the ending's or one included in it (WM.115). An ending
        by a link other than a scope (an inclusion in a computed fact over the location fluent)
        ends only the pairs whose fact fails after the move, and guarantees nothing."""
        definition = self.world.definition
        link = definition.link(effect.link) if effect.link is not None else None
        if link is None or link.kind != SCOPE_LINK:
            return False
        carried = [e for e in record.effects if e.carry]
        if not carried:
            return True
        target = pair_fluent_of_label(fluent)
        if len(carried) > 1 or carried[0].fluent != target:
            return False
        info = self.world.pair_fluent_info[target]
        carrier_second = info.carrier == SECOND_ARGUMENT
        return carrier_second if is_some_label(fluent) else not carrier_second

    def roles_of(self, event_type: str) -> tuple[str, ...]:
        """The roles of an event type: the agent, and the patient of a two-place event type, a
        category of them, or a place event type (whose patient is a place)."""
        if self.world.is_place_event_type(event_type):
            return ROLES
        return ROLES[: self.world.event_types[event_type].arity]

    def _pair_literal_problem(
        self, subject: EventTerm, predicate: Predicate, roles: tuple[str, ...]
    ) -> str:
        """Why a causal statement's pair literal (stage c5a) cannot be about its event type, or
        an empty string: a pair or ``SAME`` needs two participants; a place event type reads
        and writes its location fluent toward the place, and an event type between entities a
        pair fluent between entities, or ``SAME`` on any functional one."""
        label = predicate.label
        if not predicate.pair_literal or is_some_label(label) or is_someof_label(label):
            return ""
        if is_with_label(label):
            return ""  # about one role's partners (stage d11a), as SOME is
        if len(roles) < 2:
            return f"{subject.event_type} has one participant, and {label} relates two"
        # the signatures must agree (stage d1): the pair symbol's (SAME's own, a computed
        # fact's since stage d9b, or the pair fluent's) and the event type's
        event_sorts = self.world.signature(subject.event_type)
        computed = is_computed_pair_label(label)
        pair_label = label if is_same_label(label) or computed else pair_fluent_of_label(label)
        pair_sorts = self.world.signature(pair_label)
        place = event_sorts[1] == PLACE_SORT
        location = pair_sorts[1] == PLACE_SORT
        if is_same_label(label):
            return "SAME relates two entities, never an entity and a place" if place else ""
        if computed:
            # the statement's role is the fact's first argument, an entity, and the other
            # participant its second, an entity or a place by the fact's signature
            if subject.role == PATIENT and place:
                return f"{label} is said of an entity, and the patient of a move is a place"
            if event_sorts != pair_sorts:
                return (
                    f"{label} relates {'an entity and a place' if location else 'two entities'}, "
                    f"and the participants of {subject.event_type} are "
                    f"{'an entity and a place' if place else 'two entities'}"
                )
            return ""
        if event_sorts != pair_sorts:
            return (
                f"{label} relates {'two entities' if not location else 'an entity and a place'}, "
                f"and the participants of {subject.event_type} are "
                f"{'an entity and a place' if place else 'two entities'}"
            )
        return ""

    def _condition_problem(self, subject: EventTerm, roles: tuple[str, ...]) -> str:
        """Why a conditional statement's condition cannot be judged, or an empty string."""
        world = self.world
        if subject.condition and world.is_place_event_type(subject.event_type):
            for literal in subject.condition:
                if literal.role != AGENT:
                    return "a condition of a place event type is about its agent"
        for literal in subject.condition:
            if literal.role not in roles:
                return f"{subject.event_type} has no {literal.role} for the condition to be about"
            if literal.label in world.fluents:
                continue
            if world.feature_kind.get(literal.label) in (IS, HAS):
                continue
            if world.is_numeric_pole(literal.label) and literal.value:
                continue  # the numeric adjective, at the language's cut (WM.35)
            if is_numeric(literal.label):
                return (
                    f"a condition on the numeric fluent {literal.label} is a threshold, which the "
                    "language states only at its cut, as the positive numeric adjective (decision "
                    "23 and WM.35)"
                )
            return f"{literal.label!r} is not a PROPERTY or PART feature or a Boolean fluent"
        return ""

    def _evaluate_causal(self, proposition: Proposition) -> Evaluation:
        subject, predicate = proposition.subject, proposition.predicate
        world = self.world
        if not isinstance(subject, EventTerm):
            return _invalid("the subject of a causal statement is an event term")
        if not predicate.causal:
            return _invalid("a causal statement states an effect or a precondition")
        if proposition.quantifier != NEC_ALL:
            return _invalid("a causal statement is nec_all: the definition guarantees it")
        if not proposition.polarity:
            return _invalid("a causal statement is never negated: its value is in its predicate")
        place = world.is_place_event_type(subject.event_type)
        if place and not world.event_names(subject.event_type):
            return _invalid(f"{subject.event_type} has no dynamics: it has no events")
        if not place and subject.event_type not in world.event_types:
            return _invalid(f"unknown event type {subject.event_type!r}")
        roles = self.roles_of(subject.event_type)
        if subject.role not in roles:
            return _invalid(
                f"{subject.event_type} has no {subject.role}: its roles are {', '.join(roles)}"
            )
        if place and subject.role != AGENT:
            return _invalid(
                "a causal statement about a place event type is about its agent: a place has "
                "no fluent, and stands first in no pair"
            )
        problem = self._predicate_problem(predicate)
        if problem:
            return _invalid(problem)
        if predicate.patient is not None:
            return _invalid("a causal statement has no patient: the roles are in its subject")
        problem = self._pair_literal_problem(subject, predicate, roles)
        if problem:
            return _invalid(problem)
        problem = self._condition_problem(subject, roles)
        if problem:
            return _invalid(problem)
        if subject.condition and predicate.kind != EFFECT:
            return _invalid("only an effect statement has a condition: a precondition has none")
        below = world.event_types_below(subject.event_type)
        able = int(world.able(subject.event_type).sum())
        if able == 0:
            return _invalid(
                f"no binding is able for {subject.event_type}: the statement is about no event"
            )
        holding = sum(
            self.has_entry(
                label,
                predicate.kind,
                subject.role,
                predicate.label,
                predicate.value,
                predicate.direction,
                subject.condition,
            )
            for label in below
        )
        true = holding == len(below)
        grounding = {
            "event_types": len(below),
            "with_entry": holding,
            "able_bindings": able,
            "test": DEFINITION,
        }
        felicitous = true and self.statable(proposition)
        return Evaluation(True, true, felicitous, grounding)

    def can_ever_hold(self, label: str) -> bool:
        """Whether a fact of a pair symbol, a pair fluent or a computed fact, can ever be true
        by the reachability analysis (stage d9a): true for a symbol the analysis does not
        cover."""
        reachability = self.world.reachability
        return label not in reachability or reachability.can_true(label)

    def can_hold(self, pair_fluent: str) -> bool:
        """Whether a pair of a pair fluent can ever hold, by the world's reachability analysis
        (stage d2, WM.92): a pair fluent with initial pairs (a positive initial rate, or a
        location fluent, whose pairs are the habitats), or one some possible event adds a
        pair of. Rulings 2 of WM.75 and 3 of WM.76 read it."""
        return self.world.reachability.can_true(pair_fluent)

    def causal_symbol_can_hold(self, label: str) -> bool:
        """Whether the symbol of a causal statement's pair literal can ever hold (the stage
        d11b follow-up, Jon's ruling WM.227): a fact the reachability analysis covers (a pair
        fluent, ``SOME`` or ``SOMEOF`` of one, a form-2 fact, or a chain fact) by the analysis,
        and ``SAME`` on a pair fluent, which the analysis does not cover, when a pair of the
        pair fluent can hold. A statement whose literal can never hold is true of no event, in
        either value, and is left out under ``propositions.vacuous: skip``."""
        reachability = self.world.reachability
        if label in reachability:
            return reachability.can_true(label)
        pair_fluent = pair_fluent_of_label(label)
        if self.world.is_pair_fluent(pair_fluent):
            return self.can_hold(pair_fluent)
        return True

    def symbol_can_hold(self, label: str) -> bool:
        """Whether a symbol a link relates (stage d9b) can ever hold: a pair fluent by
        :meth:`can_hold`, ``SAME`` on a location fluent always (two entities can share a
        place), and a computed fact by :meth:`can_ever_hold`."""
        if self.world.is_pair_fluent(label):
            return self.can_hold(label)
        if self.world.is_same_literal(label) is not None:
            return True
        return self.can_ever_hold(label)

    def _link_symbol_problem(self, label: str) -> str:
        """Why a label cannot be a symbol of a link statement (stage d9b), or an empty string:
        the symbols a link relates are pair fluents between entities, ``SAME`` on a location
        fluent (the second symbol of a scope), and computed facts with two arguments between
        entities (the second symbol of an inclusion in one)."""
        world = self.world
        if world.is_pair_fluent(label):
            if world.is_location_fluent(label):
                return f"{label} is a location fluent: a link relates pair fluents between entities"
            return ""
        if world.is_same_literal(label) is not None:
            if not world.is_location_fluent(world.is_same_literal(label) or ""):
                return f"{label} is not SAME on a location fluent: a scope is an inclusion in one"
            return ""
        if (
            world.is_computed_pair(label)
            and world.signature(label) == (ENTITY_SORT, ENTITY_SORT)
            and world.definition.computed_fact(label).relation is not None
        ):
            # a computed fact of form 1 or 3 between entities; the chain facts (form 4) wait
            # for stage d11
            return ""
        return (
            f"{label!r} is no symbol a link relates: a pair fluent between entities, SAME on a "
            "location fluent, or a computed fact of form 1 or 3 between entities"
        )

    def link_between(self, first: str, second: str) -> tuple[str, tuple[str, ...]] | None:
        """The link that a link statement about ``first`` (the subject's pair fluent) and
        ``second`` (the predicate's symbol) re-reads from the definition (stage d9b, WM.82), as
        its kind and the labels of the declared links it follows from, or None. A declared
        inclusion or scope from the first symbol to the second, or an exclusion between the two,
        either way round, because the exclusion's literal stands on both sides (WM.116); or a
        link the declared ones entail, which the runtime keeps as it keeps them: an inclusion
        through other inclusions (``A ⊆ B`` and ``B ⊆ C`` give ``A ⊆ C``; a pair fluent included
        in a scoped one is scoped, WM.115), and an exclusion of anything included in an excluded
        pair fluent (``A ⊆ B`` and ``B`` excluded from ``C`` give ``A`` excluded from ``C``)."""
        return self.link_closure.get((first, second))

    @property
    def link_closure(self) -> dict[tuple[str, str], tuple[str, tuple[str, ...]]]:
        """Every link statement the definition's links make true (:meth:`link_between`), keyed by
        its two symbols: the declared links and the ones they entail."""
        if self._link_closure is None:
            found: dict[tuple[str, str], tuple[str, tuple[str, ...]]] = {}
            positive: dict[str, dict[str, tuple[str, ...]]] = {}  # first -> second -> labels
            for link in self.world.definition.links:
                if link.kind != EXCLUSION_LINK:
                    positive.setdefault(link.first, {})[link.second] = (link.label,)
            # the inclusions through other inclusions, to a fixed point
            changed = True
            while changed:
                changed = False
                for first, seconds in list(positive.items()):
                    for second, labels in list(seconds.items()):
                        for third, more in positive.get(second, {}).items():
                            if third != first and third not in seconds:
                                seconds[third] = labels + more
                                changed = True
            for first, seconds in positive.items():
                for second, labels in seconds.items():
                    kind = SCOPE_LINK if self.world.is_same_literal(second) else INCLUSION_LINK
                    found[first, second] = (kind, labels)
            below = {b: [a for a, s in positive.items() if b in s] for b in self.world.pair_fluents}
            for link in self.world.definition.links:
                if link.kind != EXCLUSION_LINK:
                    continue
                sides = []
                for side in (link.first, link.second):
                    sides.append(
                        [(side, (link.label,))]
                        + [(a, (link.label,) + positive[a][side]) for a in below.get(side, [])]
                    )
                for a, labels_a in sides[0]:
                    for b, labels_b in sides[1]:
                        labels = labels_a + tuple(x for x in labels_b if x not in labels_a)
                        found.setdefault((a, b), (EXCLUSION_LINK, labels))
                        found.setdefault((b, a), (EXCLUSION_LINK, labels))
            self._link_closure = found
        return self._link_closure

    def _evaluate_link(self, proposition: Proposition) -> Evaluation:
        """A link statement (stage d9b, ``WORLD_PHASE_D.md``, "Class level", WM.82): "things
        that are near things are at the same place as them" is true exactly when the
        definition's ``links`` block holds an inclusion or a scope from the subject's pair
        fluent to the predicate's symbol, and the negative "things that hold things do not chase
        them" exactly when it holds an exclusion between the two; the runtime keeps every link
        as an invariant, so the statement holds of every pair at every time point. The
        grounding records the link, its kind, and whether a pair of the subject's pair fluent
        can ever hold (``can_hold``), as a profile statement's does."""
        subject, predicate = proposition.subject, proposition.predicate
        if predicate.kind != LINK:
            return _invalid("a link statement states a link")
        if proposition.quantifier != NEC_ALL:
            return _invalid("a link statement is nec_all: the definition guarantees it")
        if not isinstance(subject, PairTerm) or not subject.first:
            return _invalid(
                "the subject of a link statement is a pair term over the pairs' first arguments"
            )
        problem = self._predicate_problem(predicate)
        if problem:
            return _invalid(problem)
        if predicate.patient is not None:
            return _invalid("a link statement has no patient: the bound pronoun is its object")
        first, second = subject.pair_fluent, predicate.label
        problem = self._link_symbol_problem(first)
        if problem:
            return _invalid(problem)
        if self.world.is_location_fluent(first):
            return _invalid("a location fluent is linked to nothing: it is the scope of others")
        if first == second:
            return _invalid("a link relates two symbols")
        link = self.link_between(first, second)
        if link is not None and (link[0] == EXCLUSION_LINK) == proposition.polarity:
            link = None  # the link of the other kind: the statement is false
        true = link is not None
        grounding = {
            "pair_fluent": first,
            "link": None if link is None else list(link[1]),
            "kind": None if link is None else link[0],
            "can_hold": self.can_hold(first),
            "test": DEFINITION,
        }
        felicitous = true and self.statable(proposition)
        return Evaluation(True, true, felicitous, grounding)

    def _evaluate_profile(self, proposition: Proposition) -> Evaluation:
        """A profile statement (stage c5a, ruling 5b): true exactly when the pair fluent's
        symmetry, as the definition records it, is the statement's form. The symmetric form
        says that the pair holds the other way round too, and the asymmetric form that it does
        not, at every time point: the runtime keeps both as invariants. The grounding records
        whether a pair of the fluent can ever hold (``can_hold``): the statement about a pair
        fluent that never holds is true of no pair."""
        subject, predicate = proposition.subject, proposition.predicate
        if predicate.kind != PROFILE:
            return _invalid("a profile statement states a profile")
        if proposition.quantifier != NEC_ALL:
            return _invalid("a profile statement is nec_all: the definition guarantees it")
        if not proposition.polarity:
            return _invalid("a profile statement is never negated: its form is in its predicate")
        problem = self._predicate_problem(predicate)
        if problem:
            return _invalid(problem)
        if predicate.patient is not None:
            return _invalid("a profile statement has no patient: both arguments are in its form")
        if predicate.counted_profile:
            return self._evaluate_counted_profile(proposition)
        if not isinstance(subject, PairTerm):
            return _invalid("the subject of a symmetry statement is a pair term")
        if subject.pair_fluent != predicate.label:
            return _invalid("a profile statement is about one pair fluent")
        symmetry = self.world.symmetry(predicate.label)
        true = symmetry == predicate.form
        grounding = {
            "pair_fluent": predicate.label,
            "symmetry": symmetry,
            # a chain fact (stage d11a) can hold when the analysis finds its value reachable
            "can_hold": self.symbol_can_hold(predicate.label),
            "test": DEFINITION,
        }
        felicitous = true and self.statable(proposition)
        return Evaluation(True, true, felicitous, grounding)

    def partner_bound(self, pair_fluent: str, form: str) -> Count | None:
        """What the declared profile of a pair fluent guarantees of the number of partners of
        every entity (stage d8b, WM.90): as the first argument (``partners``), at most one on a
        functional pair fluent and exactly one on a total one; as the second argument
        (``backward_partners``), at most one on a backward functional pair fluent (WM.82), or
        on a symmetric functional one, whose columns are its rows. None when the profile
        guarantees nothing."""
        info = self.world.pair_fluent_info[pair_fluent]
        if form == PARTNERS:
            if info.total:
                return Count(EXACT, 1)
            return Count(AT_MOST, 1) if info.functional else None
        if info.backward_functional or (info.symmetric and info.functional):
            return Count(AT_MOST, 1)
        return None

    def _evaluate_counted_profile(self, proposition: Proposition) -> Evaluation:
        """A one-partner profile statement (stage d8b, WM.90): "things hold at most one thing"
        is true exactly when the declared profile guarantees the count of every entity's
        partners at every time point, as the runtime keeps it as an invariant: the bound of
        :meth:`partner_bound` entails the statement's count (at most one entails at most two;
        exactly one entails at least one and at most one). A count that no profile guarantees
        is false as a law, whatever the scenes show."""
        subject, predicate = proposition.subject, proposition.predicate
        if subject != CategoryTerm(THING):
            return _invalid(
                "the subject of a one-partner profile statement is the bare generic noun"
            )
        assert predicate.count is not None
        bound = self.partner_bound(predicate.label, predicate.form or PARTNERS)
        true = bound is not None and all(
            predicate.count.holds(n) for n in range(0, bound.number + 1) if bound.holds(n)
        )
        grounding = {
            "pair_fluent": predicate.label,
            "profile": None if bound is None else bound.to_json(),
            "can_hold": self.can_hold(predicate.label),
            "test": DEFINITION,
        }
        felicitous = true and self.statable(proposition)
        return Evaluation(True, true, felicitous, grounding)

    def observed(self, proposition: Proposition, scenes: list[str] | None = None) -> bool:
        """Whether a causal statement held of every event of its type in the known scenes (or
        in ``scenes``): the participant in the statement's role had the fluent's value at the
        time point after the event's step (an effect) or at the event's time point (a
        precondition), and at least one such event occurred. A false statement that is
        observed is law-like: no observation contradicts it."""
        subject, predicate = proposition.subject, proposition.predicate
        assert isinstance(subject, EventTerm)
        offset = 1 if predicate.kind == EFFECT else 0
        wanted = None if scenes is None else set(scenes)
        seen = False
        for event_type in self.world.event_types_below(subject.event_type):
            for scene, event in self._events_of_type(event_type):
                if wanted is not None and scene not in wanted:
                    continue
                entity = event.agent if subject.role == AGENT else event.patient
                if entity is None:
                    continue
                if not self.condition_held(scene, event, subject.condition):
                    continue  # a conditional statement is about the events under its condition
                seen = True
                if predicate.numeric:
                    # a numeric statement is about the effect: the event's own recorded change
                    # of the fluent, in the direction's sign (stage b3b)
                    if not self.recorded_direction(scene, event, entity, predicate):
                        return False
                    continue
                if predicate.pair_literal:
                    # a pair literal (stage c5b): the pair, SAME, or SOME of the participant
                    # in the statement's role, from the replayed pairs
                    other = event.patient if subject.role == AGENT else event.agent
                    held = self.pair_literal_held(
                        scene, event.step + offset, predicate.label, entity, other
                    )
                    if held != predicate.value:
                        return False
                    continue
                value = self.fluent_value(scene, event.step + offset, entity, predicate.label)
                if value != predicate.value:
                    return False
        return seen

    def pair_literal_held(
        self, scene: str, time: int, label: str, first: str, second: str | None
    ) -> bool:
        """Whether a causal statement's pair literal held at ``TIME.<time>`` of a scene (stage
        c5b), from the replayed pairs: ``PAIRFL.k`` or ``SAME.PAIRFL.k`` between the
        participant in the statement's role and the other participant (an entity, or the place
        of a place event), ``SOME.PAIRFL.k`` of the participant, true when its row holds a
        pair, or ``SOMEOF.PAIRFL.k`` (stage d8b), true when its column holds one."""
        if is_some_label(label) or is_someof_label(label):
            fluent = pair_fluent_of_label(label)
            matrix = self.states_of(scene)[time - 1].pairs[self.world.definition.pair_index(fluent)]
            if is_someof_label(label):
                # SOMEOF (stage d8b): the participant is the second argument of some pair
                return bool(matrix[:, self.instance_index[first]].any())
            return bool(matrix[self.instance_index[first]].any())
        if is_with_label(label):
            return self.with_holds_at(scene, time, label, first)
        if second is None:
            return False
        return self.pair_holds_at(scene, time, label, first, second)

    def with_holds_at(self, scene: str, time: int, label: str, entity: str) -> bool:
        """Whether a form-2 fact held of an entity at ``TIME.<time>`` (stage d11a, WM.213), as
        the runtime evaluates the literal: some partner in the entity's row of the pair fluent
        (``SOME``), or its column (``SOMEOF``), has the static feature, an entity's or a
        place's by the partner's sort."""
        fluent, backward, feature = with_parts(label)
        definition = self.world.definition
        matrix = np.asarray(self.states_of(scene)[time - 1].pairs[definition.pair_index(fluent)])
        index = self.instance_index[entity]
        row = matrix[:, index] if backward else matrix[index]
        partner_sort = self.world.signature(fluent)[0 if backward else 1]
        column = (
            self.world.place_column(feature)
            if partner_sort == PLACE_SORT
            else self.world.column(feature)
        )
        return bool((row.astype(bool) & np.asarray(column, dtype=bool)).any())

    def profile_observed(self, proposition: Proposition, scenes: list[str] | None = None) -> bool:
        """Whether a profile statement held of every pair at every time point of the known
        scenes (or of ``scenes``), and at least one time point held a pair of its pair fluent
        (stage c5b, ``WORLD_PHASE_C.md``, "Test sets"): for each pair ``(y, x)``, the pair
        ``(x, y)`` held too (the symmetric form) or did not (the asymmetric form). A false
        profile statement that is observed is law-like: no scene contradicts it."""
        predicate = proposition.predicate
        chain = self.world.is_chain_fact(predicate.label)
        k = self.world.definition.pair_index(pair_fluent_of_label(predicate.label))
        symmetric = predicate.form == SYMMETRIC
        count = predicate.count
        seen = False
        for scene in self.scenes if scenes is None else scenes:
            for time, state in enumerate(self.states_of(scene), start=1):
                matrix = state.pairs[k]
                if chain:
                    # a chain fact's statement (stage d11a) is about the closure's pairs
                    fluent = pair_fluent_of_label(predicate.label)
                    matrix = self.chain_closure_at(scene, time, fluent)
                if not matrix.any():
                    continue
                seen = True
                if count is not None:
                    # a one-partner statement (stage d8b): the count of every entity's
                    # partners, as the first argument (the rows) or the second (the columns)
                    partners = matrix.sum(axis=1 if predicate.form == PARTNERS else 0)
                    if not all(count.holds(int(n)) for n in partners):
                        return False
                    continue
                mutual = matrix & matrix.T
                if symmetric and not np.array_equal(mutual, matrix):
                    return False
                if not symmetric and mutual.any():
                    return False
        return seen

    def link_observed(self, proposition: Proposition, scenes: list[str] | None = None) -> bool:
        """Whether a link statement held of every pair at every time point of the known scenes
        (or of ``scenes``), and at least one time point held a pair of its pair fluent (stage
        d9b, ``WORLD_PHASE_D.md``, "Test sets"): for each pair ``(x, y)`` of the subject's pair
        fluent, the predicate's symbol held of ``(x, y)`` too (a positive statement) or did not
        (an exclusion), the symbol being a pair fluent, ``SAME`` on a location fluent, or a
        computed fact, read as a pair state is (:meth:`pair_holds_at`). A false link statement
        that is observed is law-like: no scene contradicts it."""
        subject, predicate = proposition.subject, proposition.predicate
        assert isinstance(subject, PairTerm)
        k = self.world.definition.pair_index(subject.pair_fluent)
        labels = self.world.instances
        seen = False
        for scene in self.scenes if scenes is None else scenes:
            for time, state in enumerate(self.states_of(scene), start=1):
                matrix = state.pairs[k]
                if not matrix.any():
                    continue
                seen = True
                for i, j in zip(*np.nonzero(matrix), strict=True):
                    held = self.pair_holds_at(
                        scene, time, predicate.label, labels[int(i)], labels[int(j)]
                    )
                    if held != proposition.polarity:
                        return False
        return seen

    def condition_held(
        self, scene: str, event: SceneEvent, condition: tuple[Condition, ...]
    ) -> bool:
        """Whether the condition of a conditional statement held of an event's participants at
        the event's time point: a static feature by the entity's value, a Boolean fluent by the
        replayed state, a numeric pole by the replayed value against the range at the
        language's cut (WM.35)."""
        for literal in condition:
            entity = event.agent if literal.role == AGENT else event.patient
            if entity is None:
                return False
            if literal.numeric:
                held = self.compare(
                    pole_operator(literal.label),
                    pole_dimension(literal.label),
                    self.instance_index[entity],
                    standard=RANGE,
                    state=self.states_of(scene)[event.step - 1],
                    threshold=self.cut(literal.label),
                )
            elif literal.fluent:
                held = self.fluent_value(scene, event.step, entity, literal.label)
            else:
                held = bool(self.world.column(literal.label)[self.instance_index[entity]])
            if held != literal.value:
                return False
        return True

    def recorded_direction(
        self, scene: str, event: SceneEvent, entity: str, predicate: Predicate
    ) -> bool:
        """Whether an event's own recorded changes move a participant's numeric fluent in the
        direction of a numeric effect statement (``raises``: the value after the effect exceeds
        the value before it)."""
        recorded = self._history_event(scene, event.label)
        if recorded is None:
            return False
        return any(
            c.numeric
            and c.entity == entity
            and c.fluent == predicate.label
            and (float(c.to) > float(c.from_)) == (predicate.direction == RAISES)
            for c in recorded.changes
        )

    def _history_event(self, scene: str, label: str):
        history = self.scenes[scene]
        for step in history.steps:
            for recorded in step.events:
                if recorded.label == label:
                    return recorded
        return None

    def _events_of_type(self, event_type: str) -> tuple[tuple[str, SceneEvent], ...]:
        """The known events of one event type, each with its scene, in scene order."""
        if self._events_by_type is None:
            by_type: dict[str, list[tuple[str, SceneEvent]]] = {}
            for scene, events in self._events.items():
                for event in events:
                    by_type.setdefault(event.type, []).append((scene, event))
            self._events_by_type = {label: tuple(found) for label, found in by_type.items()}
        return self._events_by_type.get(event_type, ())

    # Events ----------------------------------------------------------------------------------

    def add_scene(self, history: History) -> None:
        """Make a scene known, so that event-level propositions about it can be judged."""
        self.scenes[history.label] = history
        self._events[history.label] = scene_events(history)
        self._events_by_type = None
        self._states.pop(history.label, None)
        for key in [k for k in self._closures if k[0] == history.label]:
            del self._closures[key]
        for key in [k for k in self._derived if k[0] == history.label]:
            del self._derived[key]
        for key in [k for k in self._legal if k[0] == history.label]:
            del self._legal[key]

    def events_of(self, scene: str) -> tuple[SceneEvent, ...]:
        return self._events[scene]

    def verb_names(self, event_type: str) -> tuple[str, ...]:
        """The labels that can name an event of an event type: the event type, then the
        categories above it, from the nearest. A one-place event type has only its own label."""
        return self.world.event_names(event_type)

    def allows(self, label: str, agent: str, patient: str | None) -> bool:
        """Whether the binding is able: the requirement of the event type (or the base relation
        of the category) holds for the agent, or for the agent and the patient, or (stage c4b)
        for the agent and the place of a place event type."""
        row = self.instance_index[agent]
        if patient is None:
            return bool(self.world.able(label)[row])
        return bool(self.world.able(label)[row, self._patient_index(label, patient)])

    def _patient_index(self, label: str, patient: str) -> int:
        """The column of a patient in the able table of an event type: a place's index for a
        place event type, an entity's otherwise."""
        if self.world.is_place_event_type(label):
            return self.world.place_index[patient]
        return self.instance_index[patient]

    def _binding(self, label: str, agent: str, patient: str | None) -> tuple[int, ...]:
        if patient is None:
            return (self.instance_index[agent],)
        return (self.instance_index[agent], self._patient_index(label, patient))

    def states_of(self, scene: str) -> list[State]:
        """The state at every time point of a scene, by replaying its history."""
        if scene not in self._states:
            self._states[scene] = replay(self.world.definition, self.scenes[scene])
        return self._states[scene]

    def legal_in(self, scene: str, label: str, agent: str, patient: str | None) -> bool:
        """Whether the binding was legal at some time point of the scene for the event type, or
        for some event type below the category."""
        world = self.world
        binding = self._binding(label, agent, patient)
        if not self.allows(label, agent, patient):
            return False
        for event_type in world.event_types_below(label):
            if not self.allows(event_type, agent, patient):
                continue
            for state in self.states_of(scene):
                if legal(world.definition, state, event_type, [binding])[0]:
                    return True
        return False

    def _evaluate_event(self, proposition: Proposition) -> Evaluation:
        subject, predicate = proposition.subject, proposition.predicate
        if proposition.quantifier is not None:
            return _invalid("an event-level proposition has no quantifier")
        if proposition.time is not None:
            return _invalid("an event-level proposition has no time point")
        if not proposition.polarity:
            return _invalid("an event-level proposition is never negated")
        if proposition.tense != self.event_tense:
            return _invalid(
                f"events are in the {self.event_tense} tense (propositions.events.tense), and "
                f"the proposition has {proposition.tense!r}"
            )
        if proposition.aspect not in ASPECTS:
            return _invalid(f"a report is simple or progressive, not {proposition.aspect!r}")
        scene = self.scenes.get(proposition.scene)
        if scene is None:
            return _invalid(f"unknown scene {proposition.scene!r}")
        if predicate.kind not in EVENT_KINDS:
            return _invalid(
                "an event is a one-place event type, a two-place event type with a patient "
                "instance, or a place event type with a place"
            )
        problem = self._predicate_problem(predicate)
        if problem:
            return _invalid(problem)
        patient = predicate.patient
        if predicate.kind in (VERB, PLACE_EVENT) and not isinstance(patient, str):
            return _invalid("the patient of an event is an instance, or a place")
        if subject not in scene.participants:
            return _invalid(f"{subject!r} takes no part in the scene {scene.label}")
        if predicate.kind == PLACE_EVENT:
            # the patient of a move or an act (stage c4b) is a place of the scene
            if patient not in (scene.places or ()):
                return _invalid(f"{patient!r} is not a place of the scene {scene.label}")
        elif patient is not None and patient not in scene.participants:
            return _invalid(f"{patient!r} takes no part in the scene {scene.label}")
        if patient == subject:
            return _invalid("an instance is never related to itself")
        assert isinstance(subject, str)
        if proposition.event is not None and scene_of(proposition.event) != scene.label:
            return _invalid(f"the event {proposition.event} is not in the scene {scene.label}")
        matching = [
            event
            for event in self.events_of(scene.label)
            if event.agent == subject
            and event.patient == patient
            and predicate.label in self.verb_names(event.type)
            and proposition.event in (None, event.label)
        ]
        grounding: dict[str, Any] = {"scene": scene.label}
        if matching:
            grounding["step"] = matching[0].step
        grounding["able"] = self.allows(predicate.label, subject, patient)
        grounding["legal"] = bool(matching) or self.legal_in(
            scene.label, predicate.label, subject, patient
        )
        grounding["test"] = OCCURRED
        return Evaluation(True, bool(matching), bool(matching), grounding)

    # States, changes, and what was possible at a time point -----------------------------------

    def fluent_value(self, scene: str, time: int, entity: str, fluent: str) -> bool:
        """The value of a fluent, base or derived, of a participant at ``TIME.<time>`` of a
        scene, from the replayed history."""
        world = self.world
        row = self.instance_index[entity]
        state = self.states_of(scene)[time - 1]
        definition = world.definition
        if definition.is_base_fluent(fluent):
            return bool(state.values[row, definition.base_fluent_index(fluent)])
        key = (scene, time)
        if key not in self._derived:
            participants = [self.instance_index[p] for p in self.scenes[scene].participants]
            facts = derive(definition, state, participants)
            self._derived[key] = {
                label: facts.fluent[:, j] for j, label in enumerate(facts.fluent_labels)
            }
            self._derived[key]["__rows__"] = np.asarray(participants)
        rows = self._derived[key]["__rows__"]
        position = int(np.flatnonzero(rows == row)[0])
        return bool(self._derived[key][fluent][position])

    def predicate_holds(self, scene: str, time: int, entity: str, predicate: Predicate) -> bool:
        """Whether a state predicate holds of a participant at ``TIME.<time>``: a Boolean
        fluent's value, or, for a numeric pole (stage b3b), the comparison with the range at the
        language's cut."""
        if predicate.kind == COMPARISON:
            assert predicate.operator is not None
            return self.compare(
                predicate.operator,
                pole_dimension(predicate.label),
                self.instance_index[entity],
                standard=RANGE,
                state=self.states_of(scene)[time - 1],
                threshold=self.cut(predicate.label),
            )
        if predicate.kind in PREPOSITIONAL_STATE_KINDS:
            # a pair state (stage c4c): the pair, or SAME, from the entity to the patient; or
            # (stage d9a) a computed state
            assert isinstance(predicate.patient, str)
            return self.pair_holds_at(scene, time, predicate.label, entity, predicate.patient)
        return self.fluent_value(scene, time, entity, predicate.label)

    def numeric_value(self, scene: str, time: int, entity: str, fluent: str) -> float:
        """The value of a numeric fluent of a participant at ``TIME.<time>`` of a scene, from
        the replayed history (stage b3b)."""
        state = self.states_of(scene)[time - 1]
        return float(self.world.numeric_column(state, fluent)[self.instance_index[entity]])

    def numeric_caused_by(
        self, scene: str, time: int, entity: str, fluent: str, direction: str
    ) -> str | None:
        """The event of step ``time`` whose own effect moved a participant's numeric fluent in
        the direction (``increase``: its recorded change raised the value), or None when no
        event's effect did: the drift alone moved it."""
        history = self.scenes[scene]
        step = next((s for s in history.steps if s.step == time), None)
        if step is None:
            return None
        for event in step.events:
            for change in event.changes:
                if change.numeric and change.entity == entity and change.fluent == fluent:
                    if (float(change.to) > float(change.from_)) == (direction == INCREASE):
                        return event.label
        return None

    def legal_at(self, scene: str, time: int, label: str, agent: str, patient: str | None) -> bool:
        """Whether a binding was legal at ``TIME.<time>`` of a scene, for the event type or for
        some event type below the category; for a place event type (stage c4b), the binding of
        the agent and a place of the scene."""
        world = self.world
        binding = self._binding(label, agent, patient)
        table = self.legal_table(scene, time)
        return any(binding in table[event_type] for event_type in world.event_types_below(label))

    def legal_table(self, scene: str, time: int) -> dict[str, set[tuple[int, ...]]]:
        """The legal bindings of every event type among the participants of a scene at
        ``TIME.<time>``, as sets of entity-index tuples (the agent and a place index for a place
        event type, over the scene's places, stage c4b), computed once per time point."""
        key = (scene, time)
        if key not in self._legal:
            world = self.world
            history = self.scenes[scene]
            state = self.states_of(scene)[time - 1]
            participants = [self.instance_index[p] for p in history.participants]
            table = {
                label: set(legal_bindings(world.definition, state, label, participants))
                for label in world.binary_leaves + world.unary
            }
            if history.places is not None:
                places = [world.place_index[q] for q in history.places]
                for label in world.place_event_types:
                    if world.event_names(label):
                        table[label] = set(
                            legal_bindings(world.definition, state, label, participants, places)
                        )
            self._legal[key] = table
        return self._legal[key]

    def pair_value(self, scene: str, time: int, fluent: str, first: str, second: str) -> bool:
        """Whether a pair holds at ``TIME.<time>`` of a scene (stage c4b): the pair of a pair
        fluent between two participants, or of a location fluent from a participant to a place,
        from the replayed history."""
        definition = self.world.definition
        state = self.states_of(scene)[time - 1]
        k = definition.pair_index(fluent)
        j = self._pair_target(fluent, second)
        return bool(state.pairs[k][self.instance_index[first], j])

    def pair_holds_at(self, scene: str, time: int, label: str, first: str, second: str) -> bool:
        """Whether a pair state's label holds between two arguments at ``TIME.<time>`` (stage
        c4c): the pair of a pair fluent (:meth:`pair_value`), or ``SAME`` on a functional pair
        fluent, true when the two entities have the same partner (the same place, on a location
        fluent), from the replayed pairs; or (stage d9a) a computed fact of form 1 or 3
        (:meth:`computed_holds_at`)."""
        if self.world.is_computed_pair(label):
            return self.computed_holds_at(scene, time, label, first, second)
        fluent = self.world.is_same_literal(label)
        if fluent is None:
            return self.pair_value(scene, time, label, first, second)
        matrix = self.states_of(scene)[time - 1].pairs[self.world.definition.pair_index(fluent)]
        rows = self.instance_index
        return bool((matrix[rows[first]] & matrix[rows[second]]).any())

    def computed_holds_at(self, scene: str, time: int, label: str, first: str, second: str) -> bool:
        """Whether a computed fact of form 1 or 3 holds between two arguments at ``TIME.<time>``
        (stage d9a), evaluated over the replayed pairs as the runtime evaluates a computed
        literal (``computed_literal_holds``): ``VIA.PAIRFL.k.R(x, y)`` when some partner in the
        row of ``x`` on the pair fluent stands in ``R`` to ``y`` (``VIAOF``: in its column);
        ``PARTNERS.PAIRFL.k.R(x, y)`` when some partner of ``x`` stands in ``R`` to some partner
        of ``y``, both read forward. ``R`` is a static relation of the world: ``LOWER`` or
        ``HIGHER`` on a scalar, or the adjacency between places."""
        definition = self.world.definition
        if not self.world.is_computed_pair(label):
            raise CorpusError(
                f"unknown computed fact {label!r}: a computed state is about a fact of form 1, "
                "3, or 4 (PARTNERS, VIA, VIAOF, or CHAIN) with two arguments, said of an entity"
            )
        fact = definition.computed_fact(label)
        if fact.form == CHAIN:
            # a chain fact (stage d11a): the transitive closure of the pair fluent's matrix in
            # the state, as the runtime computes it once per state (stage d6)
            closure = self.chain_closure_at(scene, time, fact.pair_fluent)
            return bool(closure[self.instance_index[first], self.instance_index[second]])
        assert fact.relation is not None
        state = self.states_of(scene)[time - 1]
        matrix = np.asarray(state.pairs[definition.pair_index(fact.pair_fluent)], dtype=bool)
        read = matrix.T if fact.direction == "backward" else matrix
        row = read[self.instance_index[first]]
        j = self._pair_target(label, second)
        relation = np.asarray(relation_matrix(definition, fact.relation), dtype=bool)
        if fact.form == PARTNER_RELATED_TO:
            return bool((row & relation[:, j]).any())
        assert fact.form == PARTNERS_RELATED
        related = row.astype(np.int64) @ relation.astype(np.int64) > 0
        return bool((related & matrix[j]).any())

    def chain_closure_at(self, scene: str, time: int, pair_fluent: str) -> np.ndarray:
        """The transitive closure of a pair fluent's matrix at ``TIME.<time>`` of a scene (stage
        d11a), the chain fact's values, computed once per state and kept."""
        key = (scene, time, pair_fluent)
        if key not in self._closures:
            state = self.states_of(scene)[time - 1]
            matrix = state.pairs[self.world.definition.pair_index(pair_fluent)]
            self._closures[key] = transitive_closure(np.asarray(matrix, dtype=bool))
        return self._closures[key]

    def computed_caused_by(
        self, scene: str, time: int, label: str, first: str, second: str
    ) -> str | None:
        """The event of step ``time`` that changed a computed fact between two arguments from
        ``TIME.<time>`` to the next time point (stage d9a): the event of the step that records a
        pair change on the fact's pair fluent whose first argument is ``first`` (``VIA``), or
        ``first`` or ``second`` (``PARTNERS``, which reads both rows), a carried change or an
        automatic ending included, since the move records them; for a chain fact (stage d11a)
        any pair change on the pair fluent, since a link anywhere on the chain changes it. None
        when no event of the step records one."""
        definition = self.world.definition
        fact = definition.computed_fact(label)
        history = self.scenes[scene]
        step = next((s for s in history.steps if s.step == time), None)
        if step is None:
            return None
        if fact.form == CHAIN:
            firsts: set[str] | None = None
        else:
            firsts = {first} if fact.form == PARTNER_RELATED_TO else {first, second}
        for event in step.events:
            for change in event.changes:
                if (
                    change.pair
                    and change.pair_fluent == fact.pair_fluent
                    and (firsts is None or change.first in firsts)
                ):
                    return event.label
        return None

    def pair_change_cause(
        self, scene: str, time: int, fluent: str, first: str, second: str
    ) -> str | None:
        """The cause the history records for a pair change from ``TIME.<time>`` to the next
        time point (stage d9a, for the statistics): ``own`` for a change of the event's own
        effect, ``carried`` for a carried change (stage d3b), ``scope`` or ``link`` for an
        automatic ending (stage d3a); None when no event of the step records the change."""
        history = self.scenes[scene]
        step = next((s for s in history.steps if s.step == time), None)
        if step is None:
            return None
        symmetric = self.world.symmetric(fluent)
        for event in step.events:
            for change in event.changes:
                if not change.pair or change.pair_fluent != fluent:
                    continue
                if (change.first, change.second) == (first, second) or (
                    symmetric and (change.first, change.second) == (second, first)
                ):
                    return change.cause or "own"
        return None

    def carried_before(self, scene: str, time: int, entity: str) -> bool:
        """Whether a participant was carried at some step before ``TIME.<time>`` of a scene
        (stage d9a): some event of an earlier step records a pair change of the participant
        with the cause ``carried``."""
        history = self.scenes[scene]
        return any(
            change.pair and change.first == entity and change.cause == "carried"
            for step in history.steps
            if step.step < time
            for event in step.events
            for change in event.changes
        )

    def blocking_reasons(
        self, scene: str, time: int, label: str, agent: str, patient: str | None
    ) -> tuple[str, ...]:
        """What blocked a binding of an event type at ``TIME.<time>`` of a scene (stage d9a, for
        the statistics): the origins of the precondition literals that fail for the binding in
        the replayed state, sorted and without repeats: ``adjacency`` for a move's literal to a
        neighbor or up or down (origins ``adjacent`` and ``vertical``), ``carrier`` for the
        carry literal, ``move`` for the compiled move literal, ``profile`` for a profile's or
        the acyclic literal, ``pair`` for another pair literal, and ``fluent`` for a literal on
        a fluent; ``link`` for a link's or a scope's literal, which an add on a pair fluent
        between entities can carry and a move never does (WM.198). Empty when the binding is
        legal, or its requirement fails."""
        world = self.world
        definition = world.definition
        state = self.states_of(scene)[time - 1]
        binding = self._binding(label, agent, patient)
        found: set[str] = set()
        for event_type in world.event_types_below(label):
            record = definition.event_type(event_type)
            values = precondition_literal_values(
                definition, state, record, np.asarray([binding], dtype=np.intp)
            )
            for lit, held in zip(record.precondition, values, strict=True):
                if held[0]:
                    continue
                if not lit.pair:
                    found.add("fluent")
                elif lit.origin in ("adjacent", "vertical"):
                    found.add("adjacency")
                elif lit.origin == "carry":
                    found.add("carrier")
                elif lit.origin in ("link", "scope"):
                    found.add("link")
                elif lit.origin == "move":
                    found.add("move")
                elif lit.origin in ("profile", "acyclic"):
                    found.add("profile")
                else:
                    found.add("pair")
        return tuple(sorted(found))

    def place_at(self, scene: str, time: int, entity: str, fluent: str) -> str:
        """The place of a participant on a location fluent at ``TIME.<time>`` (stage c4c)."""
        matrix = self.states_of(scene)[time - 1].pairs[self.world.definition.pair_index(fluent)]
        (column,) = np.flatnonzero(matrix[self.instance_index[entity]])
        return self.world.places[int(column)]

    def at_the_place(self, scene: str, time: int, move: str, agent: str, place: str) -> bool:
        """Whether the agent of a move is at the place at ``TIME.<time>`` on the move's location
        fluent (stage c4c, WM.53): the compiled ``move`` literal then blocks the move, and a
        blocked sentence never says that the agent could not go where it is."""
        return self.place_at(scene, time, agent, self.world.move_location(move)) == place

    def _pair_target(self, label: str, second: str) -> int:
        """The index of a pair state's second argument: a place's for a location fluent or a
        computed fact toward places (by the signature, stage d1), an entity's otherwise."""
        if self.world.signature(label)[1] == PLACE_SORT:
            return self.world.place_index[second]
        return self.instance_index[second]

    def pair_caused_by(
        self, scene: str, time: int, fluent: str, first: str, second: str
    ) -> str | None:
        """The event of step ``time`` whose own effect changed the pair from ``TIME.<time>`` to
        the next time point (stage c4b): the event that records the pair change, in either
        direction for a symmetric pair fluent; a move records the old place's deletion and the
        new place's add. None when no event of the step records it."""
        history = self.scenes[scene]
        step = next((s for s in history.steps if s.step == time), None)
        if step is None:
            return None
        symmetric = self.world.symmetric(fluent)
        for event in step.events:
            for change in event.changes:
                if not change.pair or change.pair_fluent != fluent:
                    continue
                if (change.first, change.second) == (first, second) or (
                    symmetric and (change.first, change.second) == (second, first)
                ):
                    return event.label
        return None

    def made_by(self, scene: str, time: int, entity: str, fluent: str, event: str) -> bool:
        """Whether the event's own effect made the change of a participant's fluent from
        ``TIME.<time>`` to the next time point: for a base fluent, the event records the
        change; for a derived fluent, the event's own changes, applied alone to the state at
        ``TIME.<time>``, already change it."""
        definition = self.world.definition
        history = self.scenes[scene]
        step = next((s for s in history.steps if s.step == time), None)
        if step is None:
            return False
        recorded = next((e for e in step.events if e.label == event), None)
        if recorded is None:
            return False
        if definition.is_base_fluent(fluent):
            return any(
                not c.pair and c.entity == entity and c.fluent == fluent for c in recorded.changes
            )
        if not recorded.changes:
            return False
        before = self.states_of(scene)[time - 1]
        row = self.instance_index[entity]
        j = definition.derived_fluent_index(fluent)
        was = bool(derive(definition, before, [row]).fluent[0, j])
        values = np.array(before.values, dtype=np.uint8, copy=True)
        numeric = np.array(before.numeric, dtype=np.float64, copy=True)
        pairs = [np.array(matrix, dtype=bool, copy=True) for matrix in before.pairs]
        for change in recorded.changes:
            if change.pair:
                # a pair change of the event (stage c4a) is applied as recorded, both
                # directions of a symmetric pair; a move records the old place's deletion and
                # the new place's add, so the row of the location fluent follows; a derived
                # fluent whose rule reads SOME or SOMEOF then reads the pairs after the event
                k = definition.pair_index(change.pair_fluent)
                pair_fluent = definition.pair_fluent(change.pair_fluent)
                i = self.instance_index[change.first]
                second = (
                    definition.index_of(pair_fluent.targets_sort, change.second)  # by sort (d1)
                )
                pairs[k][i, second] = bool(change.to)
                if pair_fluent.symmetric:
                    pairs[k][second, i] = bool(change.to)
                continue
            # a numeric change of the event (stage b2) is applied as recorded: the value after
            # the effect and before the drift
            if change.numeric:
                numeric[
                    self.instance_index[change.entity], definition.numeric_index(change.fluent)
                ] = float(change.to)
                continue
            values[
                self.instance_index[change.entity], definition.base_fluent_index(change.fluent)
            ] = int(change.to)
        after = State(values, numeric, tuple(pairs))
        return bool(derive(definition, after, [row]).fluent[0, j]) != was

    def caused_by(self, scene: str, time: int, entity: str, fluent: str) -> str | None:
        """The event of step ``time`` of a scene whose own effect changed a participant's
        fluent from ``TIME.<time>`` to the next time point: for a base fluent, the event that
        records the change; for a derived fluent, the first event of the step whose own
        changes, applied alone to the state at ``TIME.<time>``, already change it. None when
        no event of the step made the change on its own."""
        history = self.scenes[scene]
        step = next((s for s in history.steps if s.step == time), None)
        if step is None:
            return None
        for event in step.events:
            if self.made_by(scene, time, entity, fluent, event.label):
                return event.label
        return None

    def _evaluate_timed(self, proposition: Proposition) -> Evaluation:
        subject, predicate = proposition.subject, proposition.predicate
        level = proposition.level
        if proposition.quantifier is not None:
            return _invalid(f"a {level} proposition has no quantifier")
        if proposition.event is not None or proposition.aspect is not None:
            return _invalid(f"a {level} proposition reports no event and has no aspect")
        if proposition.tense != self.event_tense:
            return _invalid(
                f"states and changes take the scene's tense, the {self.event_tense} "
                f"(propositions.events.tense), and the proposition has {proposition.tense!r}"
            )
        scene = self.scenes.get(proposition.scene)
        if scene is None:
            return _invalid(f"unknown scene {proposition.scene!r}")
        try:
            time = time_index(proposition.time or "")
        except ValueError:
            return _invalid(f"{proposition.time!r} is not a time point (TIME.<k>)")
        final = time_index(scene.final)
        last = final - 1 if level == CHANGE else final
        if not 1 <= time <= last:
            what = "a change is from a time point before the last" if level == CHANGE else ""
            return _invalid(
                f"{proposition.time} is not a time point of {scene.label}, which runs from "
                f"{time_label(1)} to {scene.final}" + (f": {what}" if what else "")
            )
        problem = self._predicate_problem(predicate)
        if problem:
            return _invalid(problem)
        patient = predicate.patient
        if level == ABLE_NOW:
            if predicate.kind not in EVENT_KINDS:
                return _invalid(
                    "an able_now proposition is about a one-place event type, a two-place "
                    "event type with a patient instance, or a place event type with a place"
                )
            if predicate.kind in (VERB, PLACE_EVENT) and not isinstance(patient, str):
                return _invalid("the patient of an able_now proposition is an instance or a place")
        elif predicate.kind in PREPOSITIONAL_STATE_KINDS:
            # a pair state or a pair change (stage c4b), a SAME state (stage c4c, WM.73), or
            # (stage d9a) a computed state or change
            if not isinstance(patient, str):
                return _invalid("the second argument of a pair state is an instance or a place")
            if level == CHANGE and predicate.numeric:
                return _invalid("a pair change has a value, not a direction")
            if level == CHANGE and self.world.is_same_literal(predicate.label) is not None:
                return _invalid(
                    "SAME is stated at a time point and never as a change: no one event records "
                    "a change of it"
                )
        elif level == STATE and predicate.kind in COMPARISON_KINDS:
            # a numeric pole, or a numeric comparative, at a time point (stage b3b)
            if not predicate.numeric:
                return _invalid(
                    "a comparison of a scalar is timeless: only a numeric fluent is compared at "
                    "a time point"
                )
            if predicate.kind == COMPARATIVE and not isinstance(patient, str):
                return _invalid("the patient of a numeric comparative is an instance")
            if predicate.kind == COMPARATIVE and not proposition.polarity:
                return _invalid("a comparative is never negated: say it the other way round")
        elif predicate.kind not in (STATE_KIND, ARRANGEMENT):
            return _invalid(f"a {level} proposition is about a fluent")
        elif level == STATE and predicate.numeric:
            return _invalid("a numeric fluent is stated through its poles: ABOVE or BELOW")
        elif level == CHANGE and predicate.numeric and not proposition.polarity:
            return _invalid("a numeric change is never negated: its direction says it")
        if subject not in scene.participants:
            return _invalid(f"{subject!r} takes no part in the scene {scene.label}")
        toward_place = predicate.kind == PLACE_EVENT or (
            predicate.kind in PREPOSITIONAL_STATE_KINDS
            and self.world.signature(predicate.label)[1] == PLACE_SORT
        )
        if patient is not None and toward_place:
            # the second argument of a location, or the patient of a move or an act (stage
            # c4b), is a place of the scene
            if patient not in (scene.places or ()):
                return _invalid(f"{patient!r} is not a place of the scene {scene.label}")
        elif patient is not None and patient not in scene.participants:
            return _invalid(f"{patient!r} takes no part in the scene {scene.label}")
        if patient == subject:
            return _invalid("an instance is never related to itself")
        assert isinstance(subject, str)
        grounding: dict[str, Any] = {"scene": scene.label, "time": proposition.time}
        if level == ABLE_NOW:
            able = self.allows(predicate.label, subject, patient)
            legal_now = self.legal_at(scene.label, time, predicate.label, subject, patient)
            grounding.update({"able": able, "legal": legal_now, "test": HISTORY})
            return Evaluation(True, legal_now == proposition.polarity, True, grounding)
        if predicate.kind in PREPOSITIONAL_STATE_KINDS:
            return self._evaluate_pair_state(proposition, scene, time, grounding)
        fluent = predicate.label
        if predicate.kind in COMPARISON_KINDS:
            return self._evaluate_numeric_comparison(proposition, scene, time, grounding)
        if predicate.numeric:
            assert isinstance(predicate.direction, str)
            before = self.numeric_value(scene.label, time, subject, fluent)
            after = self.numeric_value(scene.label, time + 1, subject, fluent)
            true = after > before if predicate.direction == INCREASE else after < before
            grounding.update(
                {
                    "from": _number(before),
                    "to": _number(after),
                    "caused_by": self.numeric_caused_by(
                        scene.label, time, subject, fluent, predicate.direction
                    )
                    if true
                    else None,
                    "test": HISTORY,
                }
            )
            return Evaluation(True, true, true, grounding)
        value = self.fluent_value(scene.label, time, subject, fluent)
        initial = self.fluent_value(scene.label, 1, subject, fluent)
        if level == STATE:
            grounding.update(
                {
                    "value": int(value),
                    "initial": int(initial),
                    "changed": value != initial,
                    "test": HISTORY,
                }
            )
            return Evaluation(True, value == proposition.polarity, True, grounding)
        after = self.fluent_value(scene.label, time + 1, subject, fluent)
        true = value != proposition.polarity and after == proposition.polarity
        grounding.update(
            {
                "from": int(value),
                "to": int(after),
                "caused_by": self.caused_by(scene.label, time, subject, fluent)
                if value != after
                else None,
                "test": HISTORY,
            }
        )
        return Evaluation(True, true, True, grounding)

    def _evaluate_pair_state(
        self, proposition: Proposition, scene: History, time: int, grounding: dict[str, Any]
    ) -> Evaluation:
        """A pair state (``HOLDS`` around ``PAIRFL.k(REF.a, REF.b)``) or a pair change
        (``BECOME``) at a time point of a scene (stage c4b), judged on the replayed pairs as a
        Boolean fluent is judged on the replayed values: a state holds when the pair holds at
        the time point; a change when the pair lacks the stated value at the time point and has
        it at the next, its grounding naming the event of the step that recorded the change. A
        computed state or change (stage d9a) is judged the same way on the computed fact,
        evaluated over the replayed pairs (:meth:`computed_holds_at`); its change's grounding
        names the event of the step that changed a pair of the fact's pair fluent at one of the
        two arguments (:meth:`computed_caused_by`)."""
        subject, predicate = proposition.subject, proposition.predicate
        assert isinstance(subject, str) and isinstance(predicate.patient, str)
        fluent, patient = predicate.label, predicate.patient
        caused_by = (
            self.computed_caused_by if predicate.kind == COMPUTED_STATE else self.pair_caused_by
        )
        value = self.pair_holds_at(scene.label, time, fluent, subject, patient)
        if proposition.level == STATE:
            initial = self.pair_holds_at(scene.label, 1, fluent, subject, patient)
            grounding.update(
                {
                    "value": int(value),
                    "initial": int(initial),
                    "changed": value != initial,
                    "test": HISTORY,
                }
            )
            return Evaluation(True, value == proposition.polarity, True, grounding)
        after = self.pair_holds_at(scene.label, time + 1, fluent, subject, patient)
        true = value != proposition.polarity and after == proposition.polarity
        grounding.update(
            {
                "from": int(value),
                "to": int(after),
                "caused_by": caused_by(scene.label, time, fluent, subject, patient)
                if value != after
                else None,
                "test": HISTORY,
            }
        )
        return Evaluation(True, true, True, grounding)

    def _evaluate_numeric_comparison(
        self, proposition: Proposition, scene: History, time: int, grounding: dict[str, Any]
    ) -> Evaluation:
        """A numeric pole (``HOLDS`` around ``ABOVE`` or ``BELOW`` against ``RANGE`` at the
        language's cut) or a numeric comparative (``HOLDS`` around ``GREATER``) at a time point
        of a scene, judged on the replayed numeric values (stage b3b)."""
        subject, predicate = proposition.subject, proposition.predicate
        assert isinstance(subject, str) and predicate.operator is not None
        row = self.instance_index[subject]
        state = self.states_of(scene.label)[time - 1]
        if predicate.kind == COMPARISON:
            fluent = pole_dimension(predicate.label)
            cut = self.cut(predicate.label)
            has_pole = self.compare(
                predicate.operator, fluent, row, standard=RANGE, state=state, threshold=cut
            )
            initial_pole = self.compare(
                predicate.operator,
                fluent,
                row,
                standard=RANGE,
                state=self.states_of(scene.label)[0],
                threshold=cut,
            )
            grounding.update(
                {
                    "value": _number(self.numeric_value(scene.label, time, subject, fluent)),
                    "cut": cut,
                    "initial": _number(self.numeric_value(scene.label, 1, subject, fluent)),
                    "changed": has_pole != initial_pole,
                    "test": HISTORY,
                }
            )
            true = has_pole == proposition.polarity
            return Evaluation(True, true, true, grounding)
        patient = predicate.patient
        assert isinstance(patient, str)
        other = self.instance_index[patient]
        true = self.compare(GREATER, predicate.label, row, other, state=state)
        grounding.update(
            {
                "value": _number(self.numeric_value(scene.label, time, subject, predicate.label)),
                "other": _number(self.numeric_value(scene.label, time, patient, predicate.label)),
                "test": HISTORY,
            }
        )
        return Evaluation(True, true, true, grounding)


def _restriction_keys(term: CategoryTerm) -> tuple[tuple[str, bool], ...]:
    """A term's restriction as the fixed test reads it: the feature literals as ``(label,
    value)``, a counted part noun (stage d10) as count threshold keys (``COUNT.PART.3>=2``,
    :func:`count_key`): "exactly k" as at least k and not at least k + 1, "at least k" as at
    least k, "at most k" as not at least k + 1; a scalar pole holds nothing."""
    keys: list[tuple[str, bool]] = []
    for literal in term.restriction:
        if literal.pole:
            continue
        if literal.count is None:
            keys.append((literal.feature, literal.positive))
            continue
        count = literal.count
        if count.operator in (EXACT, AT_LEAST):
            keys.append((count_key(literal.feature, count.number), True))
        if count.operator in (EXACT, AT_MOST):
            keys.append((count_key(literal.feature, count.number + 1), False))
    return tuple(keys)


__all__ = [
    "ABLE_NOW",
    "ABOVE",
    "AGENT",
    "ALL",
    "ASPECTS",
    "BELOW",
    "CAN",
    "CAUSAL_KINDS",
    "CHANGE",
    "CHANGE_DIRECTIONS",
    "CLASS",
    "COMPARATIVE",
    "COMPARISON",
    "COMPARISON_KINDS",
    "COUNTERPART",
    "COUNT_KIND",
    "PART_KINDS",
    "PART_PROPERTY_KIND",
    "VACUOUS_COUNT",
    "DECREASE",
    "DEFINITION",
    "DIRECTIONS",
    "EFFECT",
    "EFFECT_DIRECTIONS",
    "EVENT",
    "EVENT_KINDS",
    "EVENT_VARIABLE",
    "EXACT",
    "FEATURE_KINDS",
    "GREATER",
    "HAS",
    "HIGH",
    "HISTORY",
    "INCREASE",
    "INSTANCE",
    "IS",
    "KINDS",
    "LEVELS",
    "LOCAL",
    "LOW",
    "LOWERS",
    "MEAN",
    "MEMBER",
    "MOST",
    "NEC_ALL",
    "NEC_KINDS",
    "NEC_NO",
    "NEC_QUANTIFIERS",
    "NEGATIVE_ORDER",
    "NO",
    "OBSERVED",
    "OCCURRED",
    "OPERATORS",
    "PAIR_STATE",
    "PAST",
    "PATIENT",
    "PLACE_EVENT",
    "POSITIVE_ORDER",
    "PRECONDITION",
    "PRESENT",
    "PROGRESSIVE",
    "PROJECTION",
    "QUANTIFIERS",
    "RAISES",
    "ROLES",
    "SIMPLE",
    "SOME",
    "STATE",
    "STATE_KIND",
    "ARRANGEMENT",
    "stated_fact",
    "TENSES",
    "TIMED_LEVELS",
    "TREE",
    "UNIVERSALS",
    "VALUE",
    "VERB",
    "CategoryTerm",
    "Clause",
    "Condition",
    "Evaluation",
    "EventTerm",
    "Literal",
    "Predicate",
    "Proposition",
    "Truth",
    "comparison_class_of",
    "condition_of",
    "direction_pole",
    "effect_matches",
    "event_of",
    "is_event_variable",
    "is_numeric",
    "is_part_feature",
    "is_property_feature",
    "is_scalar_pole",
    "low_word",
    "pole_dimension",
    "pole_direction",
    "pole_operator",
    "scene_of",
    "unconditional_effects",
]
