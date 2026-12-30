"""Layer 4: what a sentence says, in the form the grammar realizes.

A :class:`SentencePlan` is the logical form of one sentence: a subject noun phrase and a
predication. It holds everything that the planner decides, and nothing that the grammar decides:

- a :class:`NounPhrase` names a referent. A class-level noun phrase names a category, with a
  quantifier word or bare. An instance-level noun phrase names an instance, with the category
  its noun names, the determiner ``a`` or ``the``, or as a pronoun. Either can carry a
  restriction (adjectives, with-phrases, and negated PROPERTY literals) and one relative clause;
- a :class:`Predication` is the content of one verb phrase: a predicate, a polarity, an object
  noun phrase for a verb, and, at the event level, the event it reports with its tense and
  aspect. At the state, change, and able_now levels it holds the time point it is about
  (``SCENE.8.TIME.2``) and the tense, and a change says ``become``. A comparative ("bigger
  than") is a predication whose label is the pole adjective the sentence uses and whose object
  is the standard of comparison; a class-level pole holds its comparison class (``standard``),
  which the words do not say (stage b3a);
- a :class:`RelativeClause` is a subject relative, with one or more predications about the head
  joined by "and", or an object relative, with the clause's own subject (``agent``) and one verb.

A **causal statement** ("things that things catch become caught") is a class-level plan whose
subject is the generic noun with a relative clause that names an event: its one predication is a
verb whose ``event`` is the event variable ``EVENTVAR.1``, in the present tense, with the bare
generic noun as its other participant. Its predication is an ``effect`` (``become`` with the
state adjective) or a ``precondition`` (the copula with the state adjective, and the function
word ``before``), whose polarity is the fluent's value, and its quantifier is ``nec_all``.

The grammar turns a plan into words and a tree (``realize``), and a tree back into the plan
(``interpret``). Word order, morphology, adjective order, the choice between synonyms, and the
optional ``can`` of a positive capacity are the grammar's own, and are not in the plan. The
tense and the aspect of a report are part of the plan: the morphology only decides whether and
how they are marked. So is the quantifier of a class-level sentence: the plan holds the
proposition's quantifier (``nec_all``, ``all``, ``most``, ``some``, ``no``, ``nec_no``, or none
for a scalar pole) apart from the subject's determiner word ("all", "most", "some", "no", or
none for a bare plural), because what a word expresses is a setting of the language.

A relative clause on a class-level noun phrase is restrictive, and holds one-place and two-place
event types only: "penguins that can swim", "owls that eat mice", and "mice that owls eat". It is
part of the category term that the truth tests judge (:func:`term_of`).

**A comparative** ("the owl is bigger than the mouse") is the copula with the comparative form of
a pole adjective and the function word ``than`` before (or after) the object. Its proposition is
``GREATER`` over the dimension, with the subject first for the high pole's adjective ("bigger")
and the object first for the low pole's ("smaller"): the language chooses the word, and the
proposition stays one form. A comparative is never negated and never in a relative clause.

**Numeric fluents** (stage b3b). A numeric pole adjective (``NUMFL.1.HIGH``) is stated at a
time point like a Boolean fluent: a predication of kind ``comparison`` with a ``time`` ("the owl
was hungry"), whose comparison class is the fluent's range. Its comparative form with ``become``
is a change (kind ``state``, the pole as its label, ``become``: "the owl became hungrier", an
``increase`` for the high pole and a ``decrease`` for the low one), with the copula and ``than``
a comparative at a time point (kind ``comparative`` with a ``time``: "the owl was hungrier than
the mouse"), and with a category as the subject an effect statement ("things that eat things
become fuller", kind ``effect`` with the pole as its label: ``raises`` for the high pole and
``lowers`` for the low one).

**Conditional causal statements** (stage b3b). The condition of a conditional effect is
realized on the subject noun phrase: a static literal of the subject's role as a modifier ("red
things that things strike", "things with wings that strike things"), a negated PROPERTY literal
in the subject relative ("things that are not red and strike things"), a fluent literal of the
subject's role as a predication of kind ``precondition`` joined to the subject relative ("things
that strike things and are awake before"), and a literal of the other role on the bare "things"
inside the relative clause, as a modifier or as a relative clause of its own ("things that strike
red things", "things that strike things that are asleep before"). An object relative holds one
verb, so a negated PROPERTY literal or a fluent literal of the patient's role has no place in a
statement about the patient, and such a statement is not made.

**Pair literals and profiles at the class level** (stage c5a). A causal statement about a
pair literal has a prepositional predicate: an ``effect`` or a ``precondition`` whose label is
a pair fluent's preposition (or a ``SAME`` preposition) and whose object is the **bound
pronoun** ``them``, a class-level noun phrase without a noun that refers back to the other
participant of the subject's relative clause ("things that approach things become near them"),
or, for ``SOME``, a **quantified object**, the generic noun with ``some`` or ``no`` ("are near
no things before"), whose determiner carries the value, so the verb phrase is never negated.
The subject of a statement about a place event type has the generic noun for places as its
other participant ("things that go to places become at them"). A **profile statement** has the
generic noun as its subject, with an object relative whose predicate is the pair fluent's
preposition and whose gap is the preposition's object ("things that things are near"), and a
predication of kind ``profile``: the same preposition with the bound pronoun, negated for the
asymmetric form ("are not above them"). The limits stay: one relative clause per noun phrase,
and an object relative, prepositional or not, with one predicate.

How a restriction is realized is fixed, so that a tree has one reading:

- a positive IS literal and a scalar pole are adjectives;
- a HAS literal is a with-phrase or a without-phrase;
- the negated PROPERTY literals share one relative clause, joined with "and" ("that are not
  red and not big"), and the predications of a subject relative join the same clause.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass

from semantic_world.corpus.errors import CorpusError
from semantic_world.corpus.histories import split_time_key
from semantic_world.corpus.propositions import (
    ABLE_NOW,
    AGENT,
    ALL,
    ARRANGEMENT,
    ASPECTS,
    ASYMMETRIC,
    AT_LEAST,
    AT_MOST,
    BACKWARD_PARTNERS,
    CAN,
    CAUSAL_KINDS,
    CHANGE,
    CLASS,
    COMPARATIVE,
    COMPARISON,
    COMPARISON_KINDS,
    COMPUTED_STATE,
    COUNT_KIND,
    EFFECT,
    EVENT,
    EVENT_KINDS,
    EVENT_VARIABLE,
    EXACT,
    FIRST_ARGUMENT,
    HAS,
    HIGH,
    INSTANCE,
    IS,
    LINK,
    LOW,
    MEMBER,
    MOST,
    NEC_ALL,
    NEC_NO,
    NO,
    PAIR_STATE,
    PART_KINDS,
    PART_PROPERTY_KIND,
    PARTNERS,
    PATIENT,
    PLACE_EVENT,
    PLACE_RELATION,
    PRECONDITION,
    PREPOSITIONAL_STATE_KINDS,
    PRESENT,
    PROFILE,
    PROJECTION,
    QUANTIFIERS,
    SOME,
    SOME_PREFIX,
    SOMEOF_PREFIX,
    STATE,
    STATE_KIND,
    SYMMETRIC,
    TENSES,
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
    event_of,
    is_computed_pair_label,
    is_event_variable,
    is_numeric,
    is_part_feature,
    is_place_relation_label,
    is_property_feature,
    is_same_label,
    other_role,
    pole_dimension,
    pole_direction,
    scene_of,
)
from semantic_world.corpus.world import (
    FLUENT_PREFIX,
    PAIR_PREFIX,
    PROPERTY_PREFIX,
    SAME_PREFIX,
    SOMEPLACE,
    THING,
    World,
    is_part_property,
)
from semantic_world.world.computed import BACKWARD as COMPUTED_BACKWARD
from semantic_world.world.computed import FORWARD as COMPUTED_FORWARD
from semantic_world.world.computed import with_label
from semantic_world.world.runtime import RANGE
from semantic_world.world.sorts import PLACE_SORT, Sorts

CLASS_NP = "class"
INSTANCE_NP = "instance"
INSTANCE_DETERMINERS = ("a", "the")
QUANTIFIER_WORDS = ("all", "most", "some", "no")
"""The determiner words of a class-level subject. Which quantifiers "all" and "no" express is
a language setting; "most" and "some" express ``most`` and ``some``."""
WORD_OF = {NEC_ALL: "all", ALL: "all", MOST: "most", SOME: "some", NO: "no", NEC_NO: "no"}
"""The determiner word that states each quantifier."""
OBJECT_QUANTIFIERS = ("some", "no")
FORWARD = "forward"
BACKWARD = "backward"
FRAMES = (FORWARD, BACKWARD)
"""The frames of a prepositional predicate (stage d8b, WM.80): ``forward`` says the pair with
the pair fluent's own preposition, its first argument as the subject ("the owl is above the
mouse"); ``backward`` says the same pair with the backward word, its second argument as the
subject ("the mouse is below the owl"). The logical form is the same in both."""
COUNT_WORDS = {EXACT: "only", AT_LEAST: "at_least", AT_MOST: "at_most"}
"""The function word that says a counting determiner's operator (stage d8b, WM.90): "only"
with "one" for exactly one, "at least" and "at most" with a number word; a bare number word
says ``quantifiers.numbers.expresses``."""
"""The determiner words of a quantified object of a preposition (stage c5a, WM.55): "near some
things" says ``SOME`` of the pair fluent, and "near no things" its negation."""
CLAUSE_KINDS = (CAN, VERB, PLACE_EVENT, PROJECTION, MEMBER)
"""The predicates a relative clause can hold, apart from the negated PROPERTY literals of the
restriction. A positive PROPERTY literal, a scalar pole, and a PART literal are never in a
relative clause: they are adjectives and with-phrases. A pair state (stage c4b) is never in one
either: a pair fluent or a location would need a time point, so it is never a modifier of a
mention (``WORLD_PHASE_C.md``, "Grammar"); an event of a place event type can be reported in an
event-level relative clause ("the owl that went to the dry place")."""


class GrammarError(CorpusError):
    """A sentence plan that the grammar cannot realize, or a tree that it cannot read."""


@dataclass(frozen=True)
class NounPhrase:
    kind: str
    """``class`` or ``instance``."""
    referent: str
    """A category label or ``THING`` (class), or an instance label (instance)."""
    noun: str | None = None
    """The category whose noun heads the phrase. For a class-level phrase it is the referent.
    None for a pronoun."""
    determiner: str | None = None
    """``a`` or ``the`` (instance), a quantifier word (class), or None: a bare noun (a bare
    plural), or a pronoun."""
    restriction: tuple[Literal, ...] = ()
    clause: RelativeClause | None = None
    count: Count | None = None
    """A counting determiner on a class-level noun phrase (stage d8b, WM.90): the object of
    the preposition of a one-partner profile statement, "at most one thing", "only one
    place". None for every other phrase; a count on a part noun is in its literal."""

    def __post_init__(self) -> None:
        ordered = tuple(sorted(set(self.restriction), key=lambda x: x.sort_key))
        object.__setattr__(self, "restriction", ordered)

    @property
    def counted(self) -> bool:
        """Whether the phrase carries a counting determiner (stage d8b)."""
        return self.count is not None

    @property
    def pronoun(self) -> bool:
        return self.kind == INSTANCE_NP and self.noun is None

    @property
    def bound_pronoun(self) -> bool:
        """Whether the phrase is the bound pronoun ``them`` (stage c5a): a class-level noun
        phrase without a noun, which refers back to the other participant of a class-level
        statement's restrictor ("things that approach things become near them"). Its referent
        is that participant's generic noun, ``THING`` or ``SOMEPLACE``."""
        return self.kind == CLASS_NP and self.noun is None

    def sort(self, sorts: Sorts) -> str | None:
        """The sort of what the phrase refers to (stage d1), by the declared prefixes and
        generic nouns of the sorts: an instance's by its instance prefix, a class-level
        phrase's by its category prefix or its generic noun; None for a label of no sort."""
        if self.kind == INSTANCE_NP:
            return sorts.instance_sort(self.referent)
        found = sorts.sort_of_generic_noun(self.referent)
        return found if found is not None else sorts.category_sort(self.referent)

    def is_place(self, sorts: Sorts) -> bool:
        """Whether the phrase mentions a place (stage c4b): a referent of the kind ``instance``
        of the place sort. A place is introduced with ``a`` and mentioned later with ``the``,
        named by a category of places, told apart by place features, and never a pronoun; it
        takes no relative clause."""
        return self.kind == INSTANCE_NP and self.sort(sorts) == PLACE_SORT

    def is_place_category(self, sorts: Sorts) -> bool:
        """Whether the phrase is a class-level noun phrase about a category of places (stage
        c5b), by the declared category prefix of the place sort, or (stage d8a, WM.78) the
        generic noun for places, ``SOMEPLACE``, the subject of a rule statement about places:
        the subject of a class-level fact about places, or the object of a place event type in
        a relation fact ("owls can go to deserts"). It takes place features as its modifiers,
        and no relative clause."""
        return self.kind == CLASS_NP and (
            sorts.category_sort(self.referent) == PLACE_SORT
            or sorts.sort_of_generic_noun(self.referent) == PLACE_SORT
        )

    @property
    def negated(self) -> tuple[Literal, ...]:
        """The negated PROPERTY literals (of entities, or of places), which go into the
        relative clause."""
        return tuple(
            x for x in self.restriction if not x.positive and is_property_feature(x.feature)
        )

    @property
    def adjectives(self) -> tuple[Literal, ...]:
        """The positive PROPERTY literals and the scalar poles."""
        return tuple(
            x
            for x in self.restriction
            if x.positive
            and x.count is None
            and not is_part_feature(x.feature)
            and not is_part_property(x.feature)
        )

    @property
    def with_phrases(self) -> tuple[Literal, ...]:
        """The PART literals, the counted part nouns (stage d8b), and the part properties (stage
        d10, "with long wings"), said with "with" or "without"."""
        return tuple(
            x
            for x in self.restriction
            if x.count is not None or is_part_feature(x.feature) or is_part_property(x.feature)
        )


@dataclass(frozen=True)
class Predication:
    kind: str
    """``property``, ``part``, ``event_type1``, ``comparison``, ``comparative``, ``member``,
    ``patient_capacity``, ``event_type2``, ``state``, ``effect``, ``precondition``, or (stage
    c4b) ``pair_state`` (a prepositional predicate: the copula or ``become`` with the pair
    fluent's preposition and its object) and ``place_event_type`` (a move or an act, a transitive
    verb with a place as its object)."""
    label: str
    """The predicate word's concept. For a comparative, the pole adjective the sentence uses
    (``SCALARDIM.1.HIGH`` for "bigger than", ``SCALARDIM.1.LOW`` for "smaller than"); for a
    numeric change or a numeric effect statement, the numeric pole whose comparative form says
    the direction (``NUMFL.1.HIGH`` for "became hungrier" and "become hungrier"); for a pair
    state, the pair fluent, whose word is a preposition."""
    polarity: bool = True
    """For an effect or a precondition, the fluent's value."""
    object: NounPhrase | None = None
    """Verbs, comparatives, and pair states only: the patient, the standard of a comparison
    ("than the mouse"), or the object of the preposition ("near the mouse", "at the dry place").
    None in an object relative, where the head noun is the patient."""
    event: str | None = None
    """Event level only: the label of the event that the verb phrase reports
    (``SCENE.8.EVENTINSTANCE.5``). In a test item it is the label of the scene (``SCENE.8``):
    some event of the scene. In the relative clause of a causal statement it is the event
    variable (``EVENTVAR.1``): the events of the event type."""
    tense: str | None = None
    """Event, state, change, and able_now levels: ``past`` or ``present``."""
    aspect: str | None = None
    """Event level only: ``simple`` or ``progressive``."""
    time: str | None = None
    """State, change, and able_now levels: the time point the verb phrase is about, qualified
    by its scene (``SCENE.8.TIME.2``)."""
    frame: str = FORWARD
    """A prepositional predicate's frame (stage d8b, WM.80): ``forward`` for the pair fluent's
    own preposition, ``backward`` for its backward word, under which the subject is the pair's
    second argument. Every other predicate is ``forward``."""

    @property
    def backward(self) -> bool:
        return self.frame == BACKWARD

    become: bool = False
    """A change: the fluent came to have the value at the time point (``become``), rather than
    held it (the copula)."""
    standard: str | None = None
    """A class-level pole only: its comparison class, an ancestor of the subject's category or
    ``ENTITY``, which the words do not say ("owls are big" compares owls with their parent
    category, or with every entity)."""
    count: Count | None = None
    """A count predicate only (stage d10, ``count``): the exact number of parts of the kind the
    label counts, "has three legs", said with the number's words before the part noun."""

    @property
    def timed(self) -> bool:
        return self.time is not None

    @property
    def prepositional(self) -> bool:
        """Whether the predicate word is a preposition: the word of a pair fluent, or of
        ``SAME`` on one (stage c4b), or (stage d9a) of a computed fact of form 1 or 3 or of the
        adjacency relation between places. An effect, a precondition, or a profile with one is
        a prepositional predicate with an object (stage c5a)."""
        return (
            self.label.startswith((PAIR_PREFIX, SAME_PREFIX))
            or is_computed_pair_label(self.label)
            or is_place_relation_label(self.label)
        )

    @property
    def low(self) -> bool:
        """For a comparative: whether the sentence uses the low pole's adjective ("smaller
        than"), so that the object is the greater argument."""
        return self.kind == COMPARATIVE and self.label.rsplit(".", 1)[1] == LOW

    @property
    def numeric(self) -> bool:
        """Whether the predicate word is about a numeric fluent (stage b3b)."""
        return is_numeric(self.label)

    @property
    def comparative_form(self) -> bool:
        """Whether the predicate word takes its comparative form: a comparative, a numeric
        change ("became hungrier"), or a numeric effect statement ("become hungrier")."""
        return self.kind == COMPARATIVE or (
            self.numeric and (self.kind == EFFECT or (self.kind == STATE_KIND and self.become))
        )

    @property
    def direction(self) -> str | None:
        """The direction of a numeric change or effect statement, from the pole adjective."""
        if self.numeric and self.kind == EFFECT:
            return pole_direction(self.label, EFFECT)
        if self.numeric and self.kind == STATE_KIND and self.become:
            return pole_direction(self.label, STATE_KIND)
        return None

    @property
    def bound(self) -> bool:
        """Whether the verb phrase names the events of an event type, bound to an event
        variable: the relative clause of a causal statement."""
        return is_event_variable(self.event)

    @property
    def timed_level(self) -> str | None:
        """``able_now``, ``change``, or ``state`` for a predication about a time point."""
        if self.time is None:
            return None
        if self.kind in EVENT_KINDS:
            return ABLE_NOW
        return CHANGE if self.become else STATE


@dataclass(frozen=True)
class RelativeClause:
    predications: tuple[Predication, ...]
    agent: NounPhrase | None = None
    """An object relative ("the mouse that the owl chased"): the clause's own subject. The
    clause then has one predication, a verb whose patient is the head noun."""

    @property
    def object_relative(self) -> bool:
        return self.agent is not None


@dataclass(frozen=True)
class SentencePlan:
    subject: NounPhrase
    predication: Predication
    quantifier: str | None = None
    """Class level only: the proposition's quantifier. None for a class-level comparison or
    comparative, and for a sentence about instances. The subject's determiner is the word that
    states it, or None for a bare plural."""

    @property
    def level(self) -> str:
        if self.subject.kind == CLASS_NP:
            return CLASS
        if self.predication.event is not None:
            return EVENT
        timed = self.predication.timed_level
        return INSTANCE if timed is None else timed

    @property
    def bare_plural(self) -> bool:
        return self.subject.kind == CLASS_NP and self.subject.determiner is None

    @property
    def causal(self) -> bool:
        """Whether the plan is a causal statement: an effect or a precondition."""
        return self.predication.kind in CAUSAL_KINDS

    @property
    def profile(self) -> bool:
        """Whether the plan is a profile statement (stage c5a)."""
        return self.predication.kind == PROFILE

    @property
    def link(self) -> bool:
        """Whether the plan is a link statement (stage d9b)."""
        return self.predication.kind == LINK

    def proposition(self) -> Proposition:
        """The proposition of the main clause, as the truth tests judge it: the subject, the
        predicate, the quantifier, and the polarity, without the mentions and the relative
        clauses."""
        predication = self.predication
        target = predication.object
        if self.link:
            # a link statement (stage d9b): the forward fact, over the pairs' first arguments,
            # whatever the frame; the polarity says the kind of link
            term = pair_term_of(self.subject)
            return Proposition(
                CLASS,
                PairTerm(term.pair_fluent, FIRST_ARGUMENT),
                Predicate(LINK, predication.label),
                predication.polarity,
                NEC_ALL,
            )
        if self.profile:
            if target is not None and target.counted:
                # a one-partner profile statement (stage d8b, WM.90): the bare generic noun,
                # the preposition or the backward word, and a counted generic noun
                form = BACKWARD_PARTNERS if predication.backward else PARTNERS
                return Proposition(
                    CLASS,
                    CategoryTerm(THING),
                    Predicate(PROFILE, predication.label, form=form, count=target.count),
                    True,
                    NEC_ALL,
                )
            form = SYMMETRIC if predication.polarity else ASYMMETRIC
            return Proposition(
                CLASS,
                pair_term_of(self.subject),
                Predicate(PROFILE, predication.label, form=form),
                True,
                NEC_ALL,
            )
        if self.causal:
            subject_term = event_term_of(self.subject)
            if predication.prepositional:
                # a pair literal (stage c5a): with the bound pronoun, the pair or SAME between
                # the two participants; with a quantified generic noun, SOME of the subject's
                # role, its value in the determiner. In the backward frame (stage d8b, WM.80)
                # the subject is the pair's second argument: with the bound pronoun the literal
                # is the forward one about the other role, and with a quantified generic noun
                # it is SOMEOF of the subject's role, which only the backward word says
                if target is None:
                    raise GrammarError("a preposition has an object")
                if target.bound_pronoun:
                    predicate = Predicate(
                        predication.kind, predication.label, value=predication.polarity
                    )
                    if predication.backward:
                        subject_term = dataclasses.replace(
                            subject_term, role=other_role(subject_term.role)
                        )
                elif target.restriction:
                    # a form-2 computed fact (stage d11a, WM.213): the modifier on the
                    # quantified noun is the fact's feature
                    with_fact = with_fact_of(predication)
                    if with_fact is None:
                        raise GrammarError("the modifier states no computed fact")
                    predicate = Predicate(
                        predication.kind, with_fact, value=target.determiner == "some"
                    )
                else:
                    prefix = SOMEOF_PREFIX if predication.backward else SOME_PREFIX
                    predicate = Predicate(
                        predication.kind,
                        f"{prefix}{predication.label}",
                        value=target.determiner == "some",
                    )
            elif predication.numeric:
                predicate = Predicate(
                    EFFECT, pole_dimension(predication.label), direction=predication.direction
                )
            else:
                predicate = Predicate(
                    predication.kind, predication.label, value=predication.polarity
                )
            return Proposition(CLASS, subject_term, predicate, True, NEC_ALL)
        if predication.kind == COMPARATIVE:
            return self._comparative()
        if self.subject.kind == CLASS_NP:
            patient = None if target is None else term_of(target)
            comparison = predication.standard if predication.kind == COMPARISON else None
            return Proposition(
                CLASS,
                term_of(self.subject),
                Predicate(
                    predication.kind,
                    predication.label,
                    patient,
                    comparison,
                    count=predication.count,
                ),
                predication.polarity,
                self.quantifier,
            )
        patient = None if target is None else target.referent
        if predication.event is not None:
            return Proposition(
                EVENT,
                self.subject.referent,
                Predicate(predication.kind, predication.label, patient),
                scene=scene_of(predication.event),
                event=event_of(predication.event),
                tense=predication.tense,
                aspect=predication.aspect,
            )
        if predication.time is not None:
            scene, time = split_time_key(predication.time)
            if predication.kind == COMPARISON:
                # a numeric pole at a time point: its class is the fluent's range
                predicate = Predicate(COMPARISON, predication.label, comparison=RANGE)
            elif predication.direction is not None:
                predicate = Predicate(
                    STATE_KIND, pole_dimension(predication.label), direction=predication.direction
                )
            else:
                predicate = Predicate(predication.kind, predication.label, patient)
            subject_label = self.subject.referent
            if predication.backward:
                # the backward frame of a pair state (stage d8b, WM.80): the subject is the
                # pair's second argument, so the logical form is the forward one, swapped
                assert patient is not None
                predicate = dataclasses.replace(predicate, patient=subject_label)
                subject_label = patient
            return Proposition(
                self.level,
                subject_label,
                predicate,
                predication.polarity,
                scene=scene,
                time=time,
                tense=predication.tense,
            )
        comparison = self.subject.noun if predication.kind == COMPARISON else None
        return Proposition(
            INSTANCE,
            self.subject.referent,
            Predicate(
                predication.kind, predication.label, patient, comparison, count=predication.count
            ),
            predication.polarity,
        )

    def _comparative(self) -> Proposition:
        """The proposition of a comparative: ``GREATER`` over the dimension, with the subject
        first for the high pole's word and the object first for the low pole's."""
        predication = self.predication
        target = predication.object
        if target is None:
            raise GrammarError("a comparative has an object: the standard of comparison")
        dimension = pole_dimension(predication.label)
        if self.subject.kind == CLASS_NP:
            first: CategoryTerm | str = term_of(self.subject)
            second: CategoryTerm | str = term_of(target)
        else:
            first, second = self.subject.referent, target.referent
        if predication.low:
            first, second = second, first
        if predication.time is not None:
            # a numeric comparative at a time point (stage b3b): a state of the scene
            scene, time = split_time_key(predication.time)
            return Proposition(
                STATE,
                first,
                Predicate(COMPARATIVE, dimension, second),
                True,
                scene=scene,
                time=time,
                tense=predication.tense,
            )
        level = CLASS if self.subject.kind == CLASS_NP else INSTANCE
        return Proposition(level, first, Predicate(COMPARATIVE, dimension, second), True, None)

    def noun_phrases(self) -> list[NounPhrase]:
        """Every noun phrase of the sentence, relative clauses included."""
        found: list[NounPhrase] = []

        def visit(phrase: NounPhrase | None) -> None:
            if phrase is None:
                return
            found.append(phrase)
            if phrase.clause is not None:
                visit(phrase.clause.agent)
                for predication in phrase.clause.predications:
                    visit(predication.object)

        visit(self.subject)
        visit(self.predication.object)
        return found

    def depth(self) -> int:
        """The deepest nesting of relative clauses: 0 without one, 1 for a relative clause on a
        noun phrase of the main clause, 2 when a noun phrase inside it has one, and so on. The
        negated IS literals of a restriction make a relative clause too."""
        return max(_depth(self.subject), _depth(self.predication.object))


def term_of(phrase: NounPhrase) -> CategoryTerm:
    """The category term of a class-level noun phrase: its category, its restriction, and its
    relative clause as restrictive clauses."""
    clauses: tuple[Clause, ...] = ()
    clause = phrase.clause
    if clause is not None and clause.agent is not None:
        clauses = (Clause(VERB, clause.predications[0].label, agent=term_of(clause.agent)),)
    elif clause is not None:
        clauses = tuple(
            Clause(p.kind, p.label, patient=None if p.object is None else term_of(p.object))
            for p in clause.predications
        )
    return CategoryTerm(phrase.referent, phrase.restriction, clauses)


def bound_predication(clause: RelativeClause) -> Predication:
    """The one predication of the relative clause of a causal statement's subject that is bound
    to the event variable."""
    bound = [p for p in clause.predications if p.bound]
    if len(bound) != 1:
        raise GrammarError(
            "the relative clause of a causal statement has one verb, bound to the event variable"
        )
    return bound[0]


def _conditions_of(phrase: NounPhrase, role: str) -> list[Condition]:
    """The condition literals that a noun phrase of a causal statement's subject says of one
    role (stage b3b): its static modifiers and negated PROPERTY literals, and the ``before``
    predications of its relative clause."""
    found = [Condition(role, x.feature, x.positive) for x in phrase.restriction]
    if phrase.clause is not None:
        for predication in phrase.clause.predications:
            if predication.kind == PRECONDITION:
                found.append(Condition(role, predication.label, predication.polarity))
    return found


def event_term_of(phrase: NounPhrase) -> EventTerm:
    """The event term of the subject of a causal statement: the event type that its relative
    clause names, the head's role, the patient in an object relative and the agent otherwise,
    and the condition of a conditional statement (stage b3b): the literals said of the head
    and of the other participant."""
    clause = phrase.clause
    if phrase.kind != CLASS_NP or phrase.referent != THING or clause is None:
        raise GrammarError(
            "the subject of a causal statement is the generic noun with a relative clause that "
            "names the event"
        )
    bound = bound_predication(clause)
    role = PATIENT if clause.object_relative else AGENT
    other_role = AGENT if clause.object_relative else PATIENT
    other = clause.agent if clause.object_relative else bound.object
    condition = _conditions_of(phrase, role)
    if other is not None:
        condition += _conditions_of(other, other_role)
    return EventTerm(bound.label, role, tuple(condition))


def bare_things() -> NounPhrase:
    """The bare generic noun, "things": the other participant in the relative clause of a
    causal statement."""
    return NounPhrase(CLASS_NP, THING, THING)


def them(referent: str = THING) -> NounPhrase:
    """The bound pronoun (stage c5a): the other participant of the restrictor, a thing or
    (``SOMEPLACE``) a place."""
    return NounPhrase(CLASS_NP, referent)


def quantified_things(some: bool) -> NounPhrase:
    """The quantified object of a preposition (stage c5a, WM.55): "some things" for ``SOME``
    of a pair fluent, and "no things" for its negation."""
    return NounPhrase(CLASS_NP, THING, THING, "some" if some else "no")


def counted_things(count: Count, noun: str = THING) -> NounPhrase:
    """The counted object of the preposition of a one-partner profile statement (stage d8b,
    WM.90): "at most one thing", "only one place" (``noun`` is ``SOMEPLACE``)."""
    return NounPhrase(CLASS_NP, noun, noun, None, count=count)


def partner_plan(
    pair_fluent: str, form: str, count: Count, noun: str = THING, determiner: str | None = None
) -> SentencePlan:
    """The plan of a one-partner profile statement (stage d8b, WM.90): the bare generic noun
    (or "all things"), the copula with the pair fluent's preposition (``partners``) or its
    backward word (``backward_partners``), and the counted generic noun as the preposition's
    object: "things hold at most one thing", "things are held by at most one thing", "things
    are at only one place"."""
    frame = BACKWARD if form == BACKWARD_PARTNERS else FORWARD
    subject = NounPhrase(CLASS_NP, THING, THING, determiner)
    predication = Predication(PROFILE, pair_fluent, True, counted_things(count, noun), frame=frame)
    return SentencePlan(subject, predication, NEC_ALL)


def event_kind(world: World, event_type: str) -> str:
    """The predicate kind of the verb that names the events of an event type, by its signature
    (stage d1): a one-place event type, a place event type (stage c5a), or a two-place event
    type or category."""
    return world.event_kind(event_type)


def pair_phrase_of(term: PairTerm, determiner: str | None = None) -> NounPhrase:
    """The subject noun phrase of a profile statement (stage c5a): the generic noun with an
    object relative whose subject is the bare generic noun and whose predicate is the copula
    with the pair fluent's preposition, the head being the preposition's object: "things that
    things are near". For a pair term over the pairs' first arguments (a link statement's,
    stage d9b) a subject relative, the copula with the preposition and the bare generic noun as
    its object: "things that are near things"."""
    if term.first:
        clause = RelativeClause((Predication(PAIR_STATE, term.pair_fluent, True, bare_things()),))
    else:
        clause = RelativeClause((Predication(PAIR_STATE, term.pair_fluent),), bare_things())
    return NounPhrase(CLASS_NP, THING, THING, determiner, (), clause)


def pair_term_of(phrase: NounPhrase) -> PairTerm:
    """The pair term of the subject of a profile statement, or (stage d9b) of a link
    statement: over the pairs' second arguments for an object relative, over their first for a
    subject relative whose object is the bare generic noun."""
    clause = phrase.clause
    if (
        phrase.kind != CLASS_NP
        or phrase.referent != THING
        or clause is None
        or len(clause.predications) != 1
        or clause.predications[0].kind != PAIR_STATE
    ):
        raise GrammarError(
            "the subject of a profile or link statement is the generic noun with a relative "
            "clause whose predicate is a pair fluent's preposition"
        )
    if not clause.object_relative:
        said = clause.predications[0]
        if said.object != bare_things() or not said.polarity or said.backward:
            raise GrammarError(
                "the subject of a link statement is the generic noun with a relative clause "
                "whose predicate is a pair fluent's preposition over the bare generic noun"
            )
        return PairTerm(said.label, FIRST_ARGUMENT)
    return PairTerm(clause.predications[0].label)


def _things_under(condition: tuple[Condition, ...], role: str, noun: str = THING) -> NounPhrase:
    """The bare generic noun with the condition literals of one role on it (stage b3b): the
    static literals as its restriction, and the timed literals, Boolean fluents and numeric
    poles (WM.35), as ``before`` predications of a relative clause. ``noun`` is the generic
    noun: ``SOMEPLACE`` for the place of a place event type (stage c5a)."""
    literals = tuple(Literal(c.label, c.value) for c in condition if c.role == role and not c.timed)
    before = tuple(
        Predication(PRECONDITION, c.label, c.value) for c in condition if c.role == role and c.timed
    )
    clause = RelativeClause(before) if before else None
    return NounPhrase(CLASS_NP, noun, noun, None, literals, clause)


def event_phrase_of(world: World, term: EventTerm, determiner: str | None = None) -> NounPhrase:
    """The subject noun phrase of a causal statement: the generic noun with "all" or bare, and
    a relative clause naming the events of the term's event type, in which the head is the
    agent (a subject relative: "things that catch things", "things that sleep") or the patient
    (an object relative: "things that things catch"). The condition of a conditional statement
    (stage b3b) goes on the head (its static literals as modifiers, its fluent literals as
    ``before`` predications joined to the subject relative) and on the other participant."""
    kind = event_kind(world, term.event_type)
    head = _things_under(term.condition, term.role)
    other_role = AGENT if term.role == PATIENT else PATIENT
    if term.role == PATIENT:
        bound = Predication(VERB, term.event_type, True, None, EVENT_VARIABLE, PRESENT)
        if head.clause is not None:
            raise GrammarError(
                "an object relative holds one verb: a fluent or numeric condition of the patient "
                "has no place in a statement about the patient"
            )
        clause = RelativeClause((bound,), _things_under(term.condition, other_role))
    else:
        target = (
            _things_under(term.condition, other_role, term.other_noun(world))
            if kind != CAN
            else None
        )
        bound = Predication(kind, term.event_type, True, target, EVENT_VARIABLE, PRESENT)
        before = head.clause.predications if head.clause is not None else ()
        clause = RelativeClause((bound, *before))
    return NounPhrase(CLASS_NP, THING, THING, determiner, head.restriction, clause)


def realizable_condition(term: EventTerm) -> bool:
    """Whether the grammar can realize a causal statement's condition (stage b3b): a statement
    about the patient is an object relative, which holds one verb and joins no negated
    PROPERTY literal, so a fluent literal, a numeric pole literal (WM.35), or a negated
    PROPERTY literal of the patient's role has no place in it. Every other condition has a
    place."""
    if term.role != PATIENT:
        return True
    return not any(
        c.role == PATIENT and (c.timed or (not c.value and c.label.startswith(PROPERTY_PREFIX)))
        for c in term.condition
    )


def condition_adjective(label: str) -> bool:
    """Whether a label is one a ``before`` predication of a condition may state: a Boolean
    fluent, or a numeric pole (``NUMFL.1.HIGH``, WM.35)."""
    return label.startswith(FLUENT_PREFIX) or (
        is_numeric(label) and label.rsplit(".", 1)[1] in (HIGH, LOW)
    )


def phrase_of(
    term: CategoryTerm | EventTerm, determiner: str | None = None, world: World | None = None
) -> NounPhrase:
    """The class-level noun phrase of a category term. Its clauses make one relative clause: an
    object relative for a clause with an agent category, and a subject relative otherwise. An
    event term gives the subject of a causal statement, and needs ``world`` for the sort of its
    other participant (stage d1)."""
    if isinstance(term, EventTerm):
        if world is None:
            raise GrammarError("the phrase of an event term needs the world: its signatures")
        return event_phrase_of(world, term, determiner)
    if isinstance(term, PairTerm):
        return pair_phrase_of(term, determiner)
    clause: RelativeClause | None = None
    if any(c.agent is not None for c in term.clauses):
        if len(term.clauses) != 1:
            raise GrammarError("an object relative is the only relative clause of its noun phrase")
        only = term.clauses[0]
        assert only.agent is not None
        clause = RelativeClause((Predication(VERB, only.label),), phrase_of(only.agent))
    elif term.clauses:
        clause = RelativeClause(
            tuple(
                Predication(
                    c.kind, c.label, True, None if c.patient is None else phrase_of(c.patient)
                )
                for c in term.clauses
            )
        )
    return NounPhrase(CLASS_NP, term.category, term.category, determiner, term.restriction, clause)


def _depth(phrase: NounPhrase | None) -> int:
    if phrase is None:
        return 0
    if phrase.clause is None:
        return 1 if phrase.negated else 0
    inner = [_depth(phrase.clause.agent)] + [_depth(p.object) for p in phrase.clause.predications]
    return 1 + max(inner)


# ---------------------------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------------------------


def check_plan(plan: SentencePlan, world: World) -> None:
    """Stop with a :class:`GrammarError` when a plan is not one the grammar realizes. The
    planner makes only plans that pass. ``world`` supplies the sorts and signatures (stage d1),
    which tell a place from an entity and a place event type from an event type."""
    subject, predication = plan.subject, plan.predication
    if subject.kind == CLASS_NP and predication.event is not None:
        raise GrammarError("an event is about an instance, not about a category")
    if plan.causal:
        _check_causal(plan, world)
        _check_phrase(subject, CLASS, world, top=True, causal=True)
        return
    if plan.profile:
        _check_profile(plan, world)
        return
    if plan.link:
        _check_link(plan, world)
        return
    if subject.kind == CLASS_NP:
        quantifier = plan.quantifier
        if predication.kind in COMPARISON_KINDS:
            if predication.numeric:
                raise GrammarError(
                    "a numeric fluent is compared at a time point of a scene, never of a category"
                )
            if quantifier is not None or subject.determiner is not None:
                raise GrammarError(f"a class-level {predication.kind} takes no quantifier")
            if predication.kind == COMPARISON and predication.standard is None:
                raise GrammarError("a class-level pole names its comparison class (standard)")
        elif quantifier not in QUANTIFIERS:
            raise GrammarError(f"a class-level sentence has a quantifier, not {quantifier!r}")
        elif subject.determiner is not None and subject.determiner != WORD_OF[quantifier]:
            raise GrammarError(
                f"the word {subject.determiner!r} does not state the quantifier {quantifier}"
            )
    elif plan.quantifier is not None:
        raise GrammarError("only a class-level sentence has a quantifier")
    _check_phrase(subject, plan.level, world, top=True)
    _check_place_subject(plan, world)
    _check_predication(predication, subject, plan.level, world, in_clause=False)
    if predication.kind == MEMBER and predication.label == subject.noun:
        raise GrammarError(
            f"the subject is already named as a {subject.noun}: name it by another category"
        )
    if predication.kind == COMPARISON and subject.pronoun and not predication.numeric:
        raise GrammarError(
            "a pronoun names no category, so a scalar pole has no comparison class: mention the "
            "subject with a noun"
        )
    if predication.kind == COMPARISON and subject.kind == INSTANCE_NP and predication.standard:
        raise GrammarError("an instance-level pole takes its comparison class from the noun")
    if predication.kind == COMPARISON and predication.numeric and predication.time is None:
        raise GrammarError("a numeric pole is stated at a time point of a scene")
    if predication.kind == COMPARATIVE:
        _check_comparative(plan, world)


def _check_place_subject(plan: SentencePlan, world: World) -> None:
    """A place is the subject of an instance-level sentence about its own static features alone
    (stage c4c, Jon's ruling 3 of WM.73): a place property or part, membership in a category of
    places, a place pole, or a comparative with another place on a place scalar. It is never the
    subject of an event, of a sentence about a time point, of a pair state, or of a class-level
    sentence; and a place feature is said of a place, never of an entity."""
    subject, predication = plan.subject, plan.predication
    label = predication.label
    sorts = world.sorts
    # what the predicate is said of, by the signatures (stage d1); a pair state's first
    # argument is an entity, so a pair state is never about a place here
    about_a_place = world.sort_said_of(label) == PLACE_SORT
    capacity = predication.kind == PROJECTION and about_a_place
    if subject.is_place_category(sorts):
        # a category of places (stage c5b) is the subject of a class-level sentence about the
        # features of places alone: a place property or part, a place patient capacity,
        # membership in a category of places, a place pole, or a comparative with another
        # category of places; a place does nothing, so it is the agent of no event type
        if predication.kind == PLACE_RELATION:
            # the adjacency of two categories of places (stage d9b, WM.83)
            target = predication.object
            if target is None or not target.is_place_category(sorts):
                raise GrammarError("a category of places is next to a category of places")
            return
        if predication.kind not in (IS, HAS, MEMBER, COMPARISON, COMPARATIVE, PROJECTION) or not (
            about_a_place or capacity
        ):
            raise GrammarError(
                "a category of places is described by a place property or part, a place "
                "patient capacity, a category of places, a place pole, a comparative on a "
                "place scalar, or (stage d9b) its adjacency to a category of places"
            )
        target = predication.object
        if predication.kind == COMPARATIVE and (
            target is None or not target.is_place_category(sorts)
        ):
            raise GrammarError("a category of places is compared with a category of places")
        return
    if not subject.is_place(sorts):
        if about_a_place:
            raise GrammarError(f"{label} is said of a place, and the subject is an entity")
        return
    if plan.level != INSTANCE or predication.time is not None or predication.event is not None:
        raise GrammarError(
            "a place is the subject of an instance-level sentence about its own features, and "
            "of nothing about a time point or an event"
        )
    if (
        predication.kind not in (IS, HAS, MEMBER, COMPARISON, COMPARATIVE, PLACE_RELATION)
        or not about_a_place
    ):
        raise GrammarError(
            "a place is described by a place property or part, a category of places, a place "
            "pole, a comparative on a place scalar, or (stage d9a) its adjacency to another place"
        )
    target = predication.object
    if predication.kind == COMPARATIVE and (target is None or not target.is_place(sorts)):
        raise GrammarError("a place is compared with another place")


def _check_comparative(plan: SentencePlan, world: World) -> None:
    """A comparative: the comparative form of a pole adjective, a positive polarity, an object
    of the subject's kind (an instance with an instance, a plain category with a plain
    category), and no time point; a numeric comparative (stage b3b) compares two instances at
    a time point."""
    subject, predication = plan.subject, plan.predication
    target = predication.object
    label = predication.label
    # a scalar pole of any sort (stage c4c: a place pole for a comparative of places; stage
    # d1: by the sorts), or a numeric pole
    scalar = world.is_scalar_pole(label) or is_numeric(label)
    if not scalar or label.rsplit(".", 1)[1] not in (HIGH, LOW):
        raise GrammarError("a comparative is the comparative form of a pole adjective")
    if not predication.polarity:
        raise GrammarError("a comparative is never negated: say it the other way round")
    if target is None or target.kind != subject.kind:
        raise GrammarError(
            "a comparative compares an instance with an instance, or a category with a category"
        )
    if predication.numeric:
        if predication.time is None or subject.kind != INSTANCE_NP:
            raise GrammarError(
                "a numeric comparative compares two instances at a time point of a scene"
            )
        if predication.event is not None or predication.standard:
            raise GrammarError("a numeric comparative reports no event and has no class")
    elif predication.time is not None or predication.event is not None or predication.standard:
        raise GrammarError("a comparative is timeless and has no comparison class")
    if target.kind == CLASS_NP and (
        target.restriction
        or target.clause is not None
        or subject.restriction
        or subject.clause is not None
    ):
        raise GrammarError("a class-level comparative compares the means of plain categories")

    if target.referent == subject.referent:
        raise GrammarError("a thing is not compared with itself")


def _check_causal(plan: SentencePlan, world: World) -> None:
    """A causal statement: the generic noun with one event-bound relative clause, ``nec_all``,
    said with "all" or bare, and an effect or a precondition with no object, no event, and no
    time point. The subject's modifiers and ``before`` predications, and those of the other
    participant, are the condition of a conditional effect statement (stage b3b)."""
    subject, predication = plan.subject, plan.predication
    if plan.quantifier != NEC_ALL:
        raise GrammarError("a causal statement is nec_all: the definition guarantees it")
    if subject.determiner not in (WORD_OF[NEC_ALL], None):
        raise GrammarError("a causal statement says all, or uses the bare plural")
    if (
        (predication.object is not None) != predication.prepositional
        or predication.time is not None
        or predication.tense is not None
        or predication.aspect is not None
        or predication.become
    ):
        raise GrammarError(
            "an effect or a precondition has no event, no time point, and no tense: a causal "
            "statement is timeless; and it has an object exactly when its predicate is a pair "
            "fluent's preposition"
        )
    if predication.numeric and predication.kind != EFFECT:
        raise GrammarError(
            "a precondition on a numeric fluent is a threshold, which no word states: only an "
            "effect statement is about a numeric fluent"
        )
    if predication.numeric and predication.label.rsplit(".", 1)[1] not in (HIGH, LOW):
        raise GrammarError("a numeric effect statement is said with a numeric pole adjective")
    term = event_term_of(subject)  # the shape of the subject
    clause = subject.clause
    assert clause is not None
    bound = bound_predication(clause)
    kind = event_kind(world, term.event_type)
    if bound.kind != kind or bound.event != EVENT_VARIABLE:
        raise GrammarError(
            "the relative clause of a causal statement names the events of a one-place, a "
            f"two-place, or a place event type, bound to {EVENT_VARIABLE}"
        )
    if bound.tense != PRESENT or bound.aspect is not None or not bound.polarity:
        raise GrammarError(
            "the relative clause of a causal statement is in the present tense, has no aspect, "
            "and is never negated"
        )
    other = clause.agent if clause.object_relative else bound.object
    if kind == CAN:
        if other is not None or clause.object_relative:
            raise GrammarError("a one-place event type has an agent only")
    elif other is None or other.kind != CLASS_NP or other.referent != term.other_noun(world):
        raise GrammarError(
            "the other participant of the event of a causal statement is the generic noun, of "
            "places for a place event type"
        )
    if kind == PLACE_EVENT and clause.object_relative:
        raise GrammarError("a causal statement about a place event type is about its agent")
    if predication.prepositional:
        _check_pair_literal(predication, other, world)
    if predication.kind == PRECONDITION and term.condition:
        raise GrammarError("a precondition statement has no condition: only an effect does")
    for phrase in (subject, other):
        if phrase is None:
            continue
        for literal in phrase.restriction:
            if literal.pole or is_numeric(literal.feature):
                raise GrammarError(
                    "a condition literal is a PROPERTY or PART feature or a Boolean fluent, not "
                    f"{literal.feature}"
                )
        if phrase.clause is not None:
            for part in phrase.clause.predications:
                if part is bound or (part.kind == PRECONDITION and condition_adjective(part.label)):
                    continue
                raise GrammarError(
                    "the relative clause of a causal statement holds the bound verb and the "
                    "before predications of its fluent or numeric condition"
                )
    if subject != event_phrase_of(world, term, subject.determiner):
        raise GrammarError(
            "the condition of a causal statement is said in one way: static literals as "
            "modifiers, fluent and numeric literals with before, each on its role's noun phrase"
        )


def _check_pair_literal(predication: Predication, other: NounPhrase | None, world: World) -> None:
    """The prepositional predicate of a causal statement (stage c5a): the pair fluent's
    preposition, or a ``SAME`` preposition, with the bound pronoun for the other participant
    ("become near them", "are at them before"), or the pair fluent's preposition with a
    quantified generic noun ("are near no things before": ``SOME`` of the subject's role,
    never negated, because the determiner carries the value). In the backward frame (stage
    d8b, WM.80) the backward word stands in the preposition's place, on a pair fluent that is
    not symmetric ("become below them", "are below no things before": ``SOMEOF``). Since stage
    d9b a computed fact's preposition with the bound pronoun is a precondition ("are next to
    them before"), in the forward frame alone, and "become near no things" states the automatic
    ending of a move, the one effect with a quantified object."""
    target = predication.object
    assert target is not None
    if target.kind != CLASS_NP or target.clause is not None:
        raise GrammarError(
            "the object of the preposition of a causal statement is the bound pronoun or a "
            "quantified generic noun"
        )
    with_fact = with_fact_of(predication, world) if target.restriction else None
    if target.restriction and with_fact is None:
        raise GrammarError(
            "the object of the preposition of a causal statement takes one modifier, which "
            "states a form-2 computed fact of the world (stage d11a): some things with wings"
        )
    if target.counted:
        raise GrammarError("a counting determiner is the object of a one-partner statement")
    if predication.backward and (
        is_same_label(predication.label) or world.symmetric(predication.label)
    ):
        raise GrammarError(
            "the backward frame is for a pair fluent that is not symmetric: SAME and a "
            "symmetric pair fluent have no backward word"
        )
    if predication.backward and world.is_location_fluent(predication.label):
        raise GrammarError("a place is never the subject of a pair: no backward frame on at")
    computed = is_computed_pair_label(predication.label)
    if computed and predication.backward:
        raise GrammarError("a computed fact has no backward word (stage d9b)")
    if computed and predication.kind != PRECONDITION:
        raise GrammarError("a computed fact is read by a precondition: no effect sets it")
    if target.bound_pronoun:
        if target.determiner is not None:
            raise GrammarError("the bound pronoun takes no determiner")
        if other is None:
            raise GrammarError(
                "the bound pronoun refers back to the other participant, and a one-place "
                "event type has none"
            )
        if target.referent != other.referent:
            raise GrammarError(
                "the bound pronoun refers back to the other participant of the restrictor"
            )
        if is_same_label(predication.label) and predication.kind != PRECONDITION:
            raise GrammarError("SAME is a precondition: no effect sets it")
        return
    wanted = THING
    if with_fact is not None:
        partner = world.signature(predication.label)[0 if predication.backward else 1]
        wanted = SOMEPLACE if partner == PLACE_SORT else THING
    if (
        target.referent != wanted
        or target.noun != wanted
        or target.determiner not in OBJECT_QUANTIFIERS
    ):
        raise GrammarError(
            "a quantified object of a preposition is some things or no things (some places or "
            "no places with a modifier, on a location fluent)"
        )
    if is_same_label(predication.label) or computed:
        raise GrammarError("a quantified object states SOME of a pair fluent")
    if with_fact is not None and predication.kind != PRECONDITION:
        raise GrammarError("a form-2 computed fact is read by a precondition: no effect sets it")
    if predication.kind == EFFECT and target.determiner != "no":
        # the automatic ending (stage d9b, WM.82): the one effect with a quantified object,
        # "become near no things"
        raise GrammarError(
            "an effect with a quantified object is an automatic ending, said with no things"
        )
    if not predication.polarity:
        raise GrammarError(
            "a preposition with a quantified object is never negated: no things says it"
        )


def with_fact_of(predication: Predication, world: World | None = None) -> str | None:
    """The form-2 computed fact that a prepositional predication with a quantified, modified
    generic noun states (stage d11a, WM.213): ``SOME.PAIRFL.k.WITH.F`` for the pair fluent's
    preposition and ``SOMEOF.PAIRFL.k.WITH.F`` for its backward word, where ``F`` is the one
    positive literal of the object's restriction ("near some things with wings"); None when
    the object has no restriction, more than one literal, a negative or counted literal, or,
    with a world given, the world declares no such fact."""
    target = predication.object
    if target is None or len(target.restriction) != 1:
        return None
    (literal,) = target.restriction
    if not literal.positive or literal.count is not None:
        return None
    if world is not None and not world.is_pair_fluent(predication.label):
        return None
    direction = COMPUTED_BACKWARD if predication.backward else COMPUTED_FORWARD
    label = with_label(predication.label, direction, literal.feature)
    if world is not None and not world.definition.is_computed(label):
        return None
    return label


def _check_profile(plan: SentencePlan, world: World) -> None:
    """A profile statement (stage c5a): the generic noun with an object relative whose
    predicate is a pair fluent's preposition ("things that things are near"), ``nec_all``,
    said with "all" or bare, and the same preposition with the bound pronoun as its object,
    negated for the asymmetric form ("are not above them"); timeless. A one-partner statement
    (stage d8b, WM.90) has the bare generic noun as its subject, the preposition or the
    backward word, and a counted generic noun as its object ("things hold at most one thing",
    "things are at only one place"); never negated, and the backward word only on a pair
    fluent that is not symmetric."""
    subject, predication = plan.subject, plan.predication
    if plan.quantifier != NEC_ALL:
        raise GrammarError("a profile statement is nec_all: the definition guarantees it")
    if subject.determiner not in (WORD_OF[NEC_ALL], None):
        raise GrammarError("a profile statement says all, or uses the bare plural")
    _check_timeless(predication)
    target = predication.object
    if target is not None and target.counted:
        if subject != NounPhrase(CLASS_NP, THING, THING, subject.determiner):
            raise GrammarError(
                "the subject of a one-partner profile statement is the bare generic noun"
            )
        if not predication.label.startswith(PAIR_PREFIX) or not world.is_pair_fluent(
            predication.label
        ):
            raise GrammarError("a one-partner profile statement is about one pair fluent")
        if not predication.polarity:
            raise GrammarError(
                "a one-partner profile statement is never negated: the count says it"
            )
        wanted = SOMEPLACE if world.signature(predication.label)[1] == PLACE_SORT else THING
        if (
            target.kind != CLASS_NP
            or target.referent != wanted
            or target.noun != wanted
            or target.determiner is not None
            or target.restriction
            or target.clause is not None
        ):
            raise GrammarError(
                "the object of a one-partner profile statement is the counted generic noun of "
                "the pair fluent's second argument, a thing or a place"
            )
        if predication.backward and (
            world.symmetric(predication.label) or world.is_location_fluent(predication.label)
        ):
            raise GrammarError(
                "the backward word is for a pair fluent that is not symmetric, between entities"
            )
        return
    if predication.backward:
        raise GrammarError("a symmetry statement is said in the forward frame")
    term = pair_term_of(subject)
    if subject != pair_phrase_of(term, subject.determiner):
        raise GrammarError(
            "the subject of a profile statement is the generic noun, and its relative clause "
            "has the bare generic noun as its subject"
        )
    about_pair = predication.label.startswith(PAIR_PREFIX) or world.is_chain_fact(
        predication.label
    )  # a chain fact's asymmetric statement (stage d11a, WM.81)
    if not about_pair or predication.label != term.pair_fluent:
        raise GrammarError("a profile statement is about one pair fluent, or one chain fact")
    target = predication.object
    if (
        target is None
        or not target.bound_pronoun
        or target.referent != THING
        or target.determiner is not None
        or target.restriction
        or target.clause is not None
    ):
        raise GrammarError("the object of a profile statement's preposition is the bound pronoun")


def _check_link(plan: SentencePlan, world: World) -> None:
    """A link statement (stage d9b, WM.82): the generic noun with a subject relative whose
    predicate is a pair fluent's preposition over the bare generic noun ("things that are near
    things"), ``nec_all``, said with "all" or bare, and another symbol's preposition with the
    bound pronoun as its object, negated for an exclusion ("do not chase them"); timeless. In
    the backward frame (WM.80) the subject is the object relative of a profile statement
    ("things that things hold") and the predicate the backward word of a pair fluent that is
    not symmetric ("are carried by them")."""
    subject, predication = plan.subject, plan.predication
    if plan.quantifier != NEC_ALL:
        raise GrammarError("a link statement is nec_all: the definition guarantees it")
    if subject.determiner not in (WORD_OF[NEC_ALL], None):
        raise GrammarError("a link statement says all, or uses the bare plural")
    _check_timeless(predication)
    term = pair_term_of(subject)
    if subject != pair_phrase_of(term, subject.determiner):
        raise GrammarError(
            "the subject of a link statement is the generic noun with a relative clause whose "
            "predicate is a pair fluent's preposition"
        )
    if not world.is_pair_fluent(term.pair_fluent) or world.is_location_fluent(term.pair_fluent):
        raise GrammarError("a link statement is about a pair fluent between entities")
    if term.first == predication.backward:
        raise GrammarError(
            "a link statement in the forward frame is about the pairs' first arguments, and in "
            "the backward frame about their second"
        )
    label = predication.label
    if predication.backward and (
        not world.is_pair_fluent(label) or world.symmetric(label) or world.is_location_fluent(label)
    ):
        raise GrammarError(
            "the backward word is for a pair fluent that is not symmetric, between entities"
        )
    if label == term.pair_fluent:
        raise GrammarError(
            "a link relates two symbols: the same preposition is a profile statement"
        )
    target = predication.object
    if (
        target is None
        or not target.bound_pronoun
        or target.referent != THING
        or target.determiner is not None
        or target.restriction
        or target.clause is not None
    ):
        raise GrammarError("the object of a link statement's preposition is the bound pronoun")


def _check_timeless(predication: Predication) -> None:
    if (
        predication.time is not None
        or predication.event is not None
        or predication.tense is not None
        or predication.aspect is not None
        or predication.become
        or predication.standard is not None
    ):
        raise GrammarError("a profile statement is timeless")


def _check_phrase(
    phrase: NounPhrase, level: str, world: World, top: bool = False, causal: bool = False
) -> None:
    """``causal`` says the phrase is in a causal statement, whose class-level relative clauses
    may hold ``before`` predications (a fluent condition, stage b3b). ``world`` tells the sort
    of the phrase's referent and of its modifiers (stage d1)."""
    sorts = world.sorts
    if phrase.kind not in (CLASS_NP, INSTANCE_NP):
        raise GrammarError(f"unknown kind of noun phrase {phrase.kind!r}")
    if (phrase.kind == CLASS_NP) != (level == CLASS):
        raise GrammarError(
            "a class-level sentence is about categories, and the other levels about instances"
        )
    if phrase.counted:
        raise GrammarError(
            "a counting determiner is the object of the preposition of a one-partner profile "
            "statement, and of nothing else"
        )
    if phrase.kind == CLASS_NP:
        if phrase.bound_pronoun:
            raise GrammarError(
                "the bound pronoun is the object of the preposition of a causal or a profile "
                "statement, and of nothing else"
            )
        if phrase.noun != phrase.referent:
            raise GrammarError("the noun of a class-level noun phrase names its own category")
        allowed: tuple = QUANTIFIER_WORDS + (None,) if top else (None,)
        if phrase.determiner not in allowed:
            raise GrammarError(
                f"{phrase.determiner!r} is not a determiner for this class-level noun phrase: "
                "only the subject takes a quantifier"
            )
    elif phrase.pronoun:
        if phrase.determiner is not None or phrase.restriction or phrase.clause is not None:
            raise GrammarError("a pronoun takes no determiner, modifier, or relative clause")
    elif phrase.determiner not in INSTANCE_DETERMINERS:
        raise GrammarError(f"an instance is mentioned with a or the, not {phrase.determiner!r}")
    if phrase.is_place(sorts):
        # a mention of a place (stage c4b): named by a category of places, told apart by place
        # features, never a pronoun, and without a relative clause
        if phrase.noun is None or sorts.category_sort(phrase.noun) != PLACE_SORT:
            raise GrammarError("a place is mentioned by a category of places, never by a pronoun")
        if phrase.clause is not None:
            raise GrammarError("a place takes no relative clause in phase (c)")
        for literal in phrase.restriction:
            if world.sort_said_of(literal.feature) != PLACE_SORT:
                raise GrammarError(
                    f"{literal.feature} is not a place feature: a place is told apart by its "
                    "own features"
                )
    elif phrase.is_place_category(sorts):
        # a category of places (stage c5b): restricted by place features, and never by a
        # relative clause
        if phrase.clause is not None:
            raise GrammarError("a category of places takes no relative clause")
        for literal in phrase.restriction:
            if world.sort_said_of(literal.feature) != PLACE_SORT:
                raise GrammarError(
                    f"{literal.feature} is not a place feature: a category of places is "
                    "restricted by place features"
                )
    elif phrase.kind == INSTANCE_NP or phrase.referent != SOMEPLACE:
        for literal in phrase.restriction:
            if world.sort_said_of(literal.feature) == PLACE_SORT:
                raise GrammarError(
                    f"{literal.feature} is a place feature: an entity, or a category of "
                    "entities, is described by its own features"
                )
    for literal in phrase.restriction:
        if literal.pole and not literal.positive:
            raise GrammarError("a scalar pole in a restriction is never negated")
        if world.is_part_property(literal.feature) and not literal.positive:
            # a part noun with an adjective (stage d10), "with long wings": positive, since
            # "without long wings" would presuppose the wings
            raise GrammarError("a part property in a with-phrase is never negated")
        if literal.counted:
            # a count on a part noun (stage d8b, WM.90), "with at least two wings": the count
            # of a rich kind of part, up to the largest typical count, which the number words
            # reach; whether the language has the words is the realizer's check
            if not world.is_count(literal.feature):
                raise GrammarError(f"{literal.feature} is not a count of a kind of part")
            if literal.count is not None and literal.count.number > world.largest_count:
                raise GrammarError(
                    f"no number word says {literal.count.number}: the words go to the largest "
                    f"typical count, {world.largest_count}"
                )
        if literal.feature.startswith("PAIRFL.") or literal.feature.startswith("SAME."):
            raise GrammarError(
                "a pair fluent or a location is never a modifier of a mention: it would need a "
                "time point"
            )
    clause = phrase.clause
    if clause is None:
        return
    if not clause.predications:
        raise GrammarError("a relative clause says something about its head")
    if clause.object_relative:
        assert clause.agent is not None
        if phrase.negated:
            raise GrammarError(
                "an object relative cannot join the negated IS literals: a noun phrase has one "
                "relative clause"
            )
        predication = clause.predications[0]
        if (
            len(clause.predications) != 1
            or predication.kind != VERB
            or predication.object is not None
        ):
            raise GrammarError("an object relative has one verb, whose patient is the head noun")
        _check_phrase(clause.agent, level, world, causal=causal)
        _check_predication(
            predication, clause.agent, level, world, in_clause=True, gap=True, causal=causal
        )
        return
    for predication in clause.predications:
        _check_predication(predication, phrase, level, world, in_clause=True, causal=causal)


def _check_predication(
    predication: Predication,
    subject: NounPhrase,
    level: str,
    world: World,
    in_clause: bool,
    gap: bool = False,
    causal: bool = False,
) -> None:
    kind = predication.kind
    sorts = world.sorts
    if in_clause and causal and predication.bound:
        # the verb of a causal statement's subject, checked by _check_causal; its object is the
        # other participant, which may carry a condition (stage b3b)
        if predication.object is not None:
            _check_phrase(predication.object, level, world, causal=True)
        return
    if in_clause and causal and kind == PRECONDITION:
        # a fluent or numeric condition of a conditional causal statement, "that are asleep
        # before", "that are hungry before" (WM.35)
        if (
            predication.object is not None
            or predication.time is not None
            or predication.event is not None
            or predication.become
            or not condition_adjective(predication.label)
        ):
            raise GrammarError(
                "a before predication of a condition is a bare state or numeric adjective"
            )
        return
    if in_clause and kind not in CLAUSE_KINDS:
        raise GrammarError(
            f"a relative clause does not hold a predicate of kind {kind!r}: an IS literal, a "
            "scalar pole, and a HAS literal belong in the restriction"
        )
    if kind not in (
        IS,
        HAS,
        CAN,
        COMPARISON,
        COMPARATIVE,
        MEMBER,
        PROJECTION,
        VERB,
        STATE_KIND,
        ARRANGEMENT,
        PAIR_STATE,
        COMPUTED_STATE,
        PLACE_RELATION,
        PLACE_EVENT,
        *PART_KINDS,
        *CAUSAL_KINDS,
    ):
        raise GrammarError(f"unknown predicate kind {kind!r}")
    if kind in CAUSAL_KINDS:
        raise GrammarError("an effect or a precondition is the predicate of a causal statement")
    if (predication.count is not None) != (kind == COUNT_KIND):
        raise GrammarError("a count predicate, and no other, says the number of parts")
    if kind in PART_KINDS:
        # a part property or a count (stage d10): "has long wings", "has three legs", with the
        # part noun as the predicate noun phrase and no object
        if predication.object is not None:
            raise GrammarError("a part property or a count has no object: the part is its noun")
        if kind == PART_PROPERTY_KIND and not world.is_part_property(predication.label):
            raise GrammarError(f"{predication.label} is not a part property feature")
        if kind == COUNT_KIND:
            assert predication.count is not None
            if not world.is_count(predication.label):
                raise GrammarError(f"{predication.label} is not a count of a kind of part")
            if predication.count.operator != EXACT or not predication.polarity:
                raise GrammarError("a count predicate says the exact number of parts, positively")
            if predication.count.number > world.largest_count:
                raise GrammarError(
                    f"no number word says {predication.count.number}: the words go to the "
                    f"largest typical count, {world.largest_count}"
                )
    if predication.bound:
        raise GrammarError(
            "a verb bound to an event variable names the event of a causal statement, in the "
            "relative clause of its subject"
        )
    if in_clause and predication.time is not None:
        raise GrammarError("a relative clause is never about a time point")
    timed_kinds = (STATE_KIND, ARRANGEMENT, *PREPOSITIONAL_STATE_KINDS) + (
        (COMPARISON, COMPARATIVE) if predication.numeric else ()
    )
    if (kind in timed_kinds) != (predication.time is not None and kind not in EVENT_KINDS):
        raise GrammarError(
            "a fluent is stated at a time point of a scene (a state or a change), and a time "
            "point belongs to a fluent, a pair fluent, a numeric pole or comparative, or to what "
            "was possible then (able_now)"
        )
    if predication.become and kind not in (STATE_KIND, ARRANGEMENT, *PREPOSITIONAL_STATE_KINDS):
        raise GrammarError(
            "only a change of a fluent, of an arrangement, of a pair, or of a computed fact "
            "says become"
        )
    if kind == ARRANGEMENT:
        # an arrangement noun (stage d10b, WM.87): the copula or become and the noun of an
        # arrangement fact, "the stick was a spear", with no object
        if predication.object is not None:
            raise GrammarError("an arrangement noun takes no object")
        if predication.label not in world.arrangement_facts:
            raise GrammarError(f"{predication.label} is not an arrangement fact")
    if predication.backward and kind != PAIR_STATE:
        raise GrammarError(
            "only a pair fluent's preposition has a backward frame: a computed fact and the "
            "adjacency relation have no backward word"
        )
    if kind == PLACE_RELATION:
        # a neighbor (stage d9a): the copula, the adjacency preposition, and another place as
        # the object; the subject is a place, which _check_place_subject checks
        target = predication.object
        if target is None or not (target.is_place(sorts) or target.is_place_category(sorts)):
            raise GrammarError("a place relation has an object: another place, or a category")
        if target.kind == INSTANCE_NP and target.referent == subject.referent:
            raise GrammarError("a place is never next to itself")
        if predication.become or predication.time is not None:
            raise GrammarError("the adjacency between places is static: no time point, no become")
    if kind in PREPOSITIONAL_STATE_KINDS:
        # a prepositional predicate (stage c4b): the copula or become, the pair fluent's
        # preposition (or, stage d9a, a computed fact's), and an object, an entity or a place,
        # never a category
        target = predication.object
        if target is None or target.kind != INSTANCE_NP:
            raise GrammarError("a pair state has an object: an instance or a place")
        if subject.is_place(sorts):
            raise GrammarError("the first argument of a pair state is an entity")
        if target.referent == subject.referent:
            raise GrammarError("a thing is never in a pair with itself")
        if predication.backward:
            # the backward frame (stage d8b, WM.80): the subject is the pair's second argument
            # and the object its first, on a pair fluent between entities that is not symmetric
            if (
                world.is_same_literal(predication.label) is not None
                or world.symmetric(predication.label)
                or world.is_location_fluent(predication.label)
            ):
                raise GrammarError(
                    "the backward frame is for a pair fluent between entities that is not symmetric"
                )
            if target.is_place(sorts):
                raise GrammarError("the object of a backward word is an entity")
        # the object's sort is the pair symbol's second argument (stage d1): an entity for a
        # pair fluent between entities and for SAME (stage c4c, WM.73), a place for a location
        wanted = world.signature(predication.label)[1]
        if not predication.backward and target.sort(sorts) != wanted:
            if wanted != PLACE_SORT and world.is_same_literal(predication.label) is not None:
                raise GrammarError("the object of a SAME preposition is an entity")
            raise GrammarError(
                f"the object of {predication.label} is "
                f"{'an' if wanted[0] in 'aeiou' else 'a'} {wanted}"
            )
    if kind == PLACE_EVENT:
        target = predication.object
        if not gap and (
            target is None or not (target.is_place(sorts) or target.is_place_category(sorts))
        ):
            raise GrammarError(
                "the object of a place event type is a place, or a category of places"
            )
        if subject.is_place(sorts) or subject.is_place_category(sorts):
            raise GrammarError("the agent of a place event type is an entity")
    if kind == STATE_KIND and is_numeric(predication.label):
        if not predication.become:
            raise GrammarError(
                "a numeric fluent is stated through its pole adjectives (a comparison), and "
                "changes with become and the comparative form"
            )
        if predication.label.rsplit(".", 1)[1] not in (HIGH, LOW) or not predication.polarity:
            raise GrammarError(
                "a numeric change is said with a numeric pole adjective's comparative form, and "
                "is never negated"
            )
    if predication.time is not None:
        if level not in (STATE, CHANGE, ABLE_NOW) or subject.kind != INSTANCE_NP:
            raise GrammarError("a sentence about a time point is about an instance")
        if predication.event is not None or predication.aspect is not None:
            raise GrammarError("a sentence about a time point reports no event and has no aspect")
        if predication.tense not in TENSES:
            raise GrammarError("a sentence about a time point has a tense (past or present)")
        try:
            split_time_key(predication.time)
        except ValueError as error:
            raise GrammarError(str(error)) from None
    if in_clause and level == CLASS and (kind not in (CAN, VERB) or not predication.polarity):
        raise GrammarError(
            "a class-level relative clause holds a one-place or a two-place event type, and is "
            "never negated"
        )
    if (kind in (VERB, COMPARATIVE, PAIR_STATE, COMPUTED_STATE, PLACE_RELATION, PLACE_EVENT)) != (
        predication.object is not None or gap
    ):
        raise GrammarError(
            "a verb, a comparative, a pair state, a computed state, a place relation, or a place "
            "event type, and only one, has an object"
        )
    if (predication.event is not None) != (level == EVENT):
        raise GrammarError(
            "every verb phrase of an event-level sentence reports an event, and no other does"
        )
    if predication.event is not None:
        if kind not in EVENT_KINDS:
            raise GrammarError(
                "an event is a one-place event type, a two-place event type with a patient, or "
                "a place event type with a place"
            )
        if not predication.polarity:
            raise GrammarError("an event-level proposition is never negated")
        if predication.tense not in TENSES or predication.aspect not in ASPECTS:
            raise GrammarError(
                "a report has a tense (past or present) and an aspect (simple or progressive)"
            )
    elif predication.time is None and (
        predication.tense is not None or predication.aspect is not None
    ):
        raise GrammarError(
            "only a report of an event, or a sentence about a time point, has a tense"
        )
    if predication.object is not None:
        _check_phrase(predication.object, level, world, causal=causal)
    if kind != COMPARISON and predication.standard is not None:
        raise GrammarError("only a class-level pole names a comparison class")
