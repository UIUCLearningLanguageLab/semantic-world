"""Mentions: how a proposition's referents become noun phrases.

The planner decides everything that changes what a sentence says. This module holds the mention
decisions: the sentence plan of a proposition, relative clauses, and, for the instances of a
document, the noun's level, first and later mentions, pronouns, and modifiers.

**The plan of a proposition.** A class-level proposition names its categories with their own
nouns, and its subject's determiner is the word that states its quantifier ("all", "most",
"some", "no"), or none for a bare plural; the plan keeps the quantifier itself. An instance is
mentioned by default with the noun of its leaf and the determiner ``the``, and a caller can give
any other mention. The subject of an instance-level scalar pole is named by its comparison
class, because "the mouse is big" means big for a mouse. The subject of "is a penguin" is named
by the category above the leaf ("the bird is a penguin"), or by a pronoun when the leaf has none
above it.

**Relative clauses on instances.** A noun phrase takes a relative clause at
``mention.relative_clauses.rate``. The clause is an object relative with probability
``object_share``, and a subject relative otherwise. It expresses a true proposition of the same
level as its sentence, about the same referent:

- in an event-level sentence, another event of the same scene that the referent takes part in:
  as its agent (a subject relative, "the dog that chased the cat") or as its patient (an object
  relative, "the cat that the dog chased"), with the aspect the document gives the report;
- in an instance-level sentence, a capacity of the referent: a one-place event type it is able
  to be the agent of, or a two-place event type with another instance of the document, as agent
  ("the owl that can eat the mouse") or as patient ("the mouse that the owl can eat").

When the drawn kind has no true proposition, the other kind is used, and when neither has one
the noun phrase takes no relative clause. The noun phrases inside a relative clause can take
relative clauses of their own, up to ``max_depth``. A class-level relative clause restricts its
category, so it changes the truth of the sentence: it is drawn with the proposition
(``facts.draw_clause``), and not here.

**Mentions in a document** (:class:`Mentions`). Each mention of an instance draws the level of
its noun by ``mention.level_weights``, among the instance's leaf and the categories above it. A
first mention takes ``a``, and a later mention takes ``the``, or becomes ``it`` at
``mention.pronoun_rate`` when the referent was mentioned in the sentence before and was the only
referent there, or its subject. When the noun of a definite mention fits other participants of
the document's scenes, the mention adds adjectives and with-phrases until it picks out its
referent, by the incremental algorithm of Dale and Reiter (1995): the attributes are tried in
one preference order, fixed for the language, and an attribute is added when it rules out a
participant that is still left. When the modifiers cannot tell the referent apart, the noun of
the leaf is tried, and then the mention is kept as it is. Other modifiers are added at
``mention.modifier_rate``, in the documents that ask for them.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np

from semantic_world.corpus.config import Config
from semantic_world.corpus.facts import Facts
from semantic_world.corpus.grammar import (
    BACKWARD,
    CLASS_NP,
    FORWARD,
    INSTANCE_NP,
    WORD_OF,
    NounPhrase,
    Predication,
    RelativeClause,
    SentencePlan,
    partner_plan,
    phrase_of,
    quantified_things,
    realizable_condition,
    them,
)
from semantic_world.corpus.histories import SceneEvent, event_of, scene_of, time_key
from semantic_world.corpus.propositions import (
    CAN,
    CHANGE,
    CLASS,
    COMPARATIVE,
    COMPARISON,
    EFFECT,
    EVENT,
    EXACT,
    HAS,
    HIGH,
    IS,
    LINK,
    LOW,
    MEMBER,
    PLACE_EVENT,
    PRECONDITION,
    PROFILE,
    SECOND_ARGUMENT,
    SIMPLE,
    STATE_KIND,
    SYMMETRIC,
    VERB,
    CategoryTerm,
    Count,
    EventTerm,
    Literal,
    PairTerm,
    Predicate,
    Proposition,
    direction_pole,
    is_computed_pair_label,
    is_part_feature,
    is_property_feature,
    is_same_label,
    is_some_label,
    is_someof_label,
    is_with_label,
    other_role,
    pair_fluent_of_label,
    with_parts,
)
from semantic_world.corpus.streams import Streams
from semantic_world.corpus.world import (
    SOMEPLACE,
    THING,
    World,
    is_part_property,
    part_and_property,
    part_of_count,
)
from semantic_world.corpus.world import leaf_of as world_leaf_of
from semantic_world.world.runtime import RANGE
from semantic_world.world.sorts import PLACE_SORT

REFERENT_PREFIX = "REF."


def leaf_of(facts: Facts, instance: str) -> str:
    """The leaf category of an instance, or (stage c4b) of a place."""
    return world_leaf_of(facts.world, instance)


def mention(
    facts: Facts, instance: str, noun: str | None = None, determiner: str = "the"
) -> NounPhrase:
    """A plain mention of an instance: the noun of its leaf, or of a given category, and a
    determiner."""
    return NounPhrase(INSTANCE_NP, instance, noun or leaf_of(facts, instance), determiner)


def class_phrase(
    term: CategoryTerm | EventTerm | PairTerm,
    determiner: str | None = None,
    world: World | None = None,
) -> NounPhrase:
    """The noun phrase of a category term, with its relative clauses, of the event term of a
    causal statement (which needs ``world``, stage d1), or (stage c5a) of the pair term of a
    profile statement."""
    return phrase_of(term, determiner, world)


def comparative_label(dimension: str, low: bool = False) -> str:
    """The pole adjective whose comparative form says a comparative on a dimension: the high
    pole's ("bigger than"), or with ``low`` the low pole's ("smaller than")."""
    return f"{dimension}.{LOW if low else HIGH}"


def comparative_plan(
    greater: NounPhrase,
    lesser: NounPhrase,
    dimension: str,
    low: bool = False,
    time: str | None = None,
    tense: str | None = None,
) -> SentencePlan:
    """The plan of ``GREATER(dimension, greater, lesser)``: "the greater is bigger than the
    lesser", or with ``low`` "the lesser is smaller than the greater". The language chooses the
    word; the proposition is the one form (CG.66). A comparative of a numeric fluent (stage b3b)
    is about a time point of a scene, ``time`` (``SCENE.8.TIME.2``) with the scene's tense."""
    subject, target = (lesser, greater) if low else (greater, lesser)
    return SentencePlan(
        subject,
        Predication(
            COMPARATIVE, comparative_label(dimension, low), True, target, tense=tense, time=time
        ),
    )


def plan_for(
    facts: Facts,
    proposition: Proposition,
    mentions: Mapping[str, NounPhrase] | None = None,
    bare: bool = False,
    low: bool = False,
    frame: str = FORWARD,
) -> SentencePlan:
    """The sentence plan of a proposition. ``mentions`` gives the noun phrase of an instance;
    an instance without one is mentioned by the noun of its leaf, with ``the``. ``bare`` says a
    class-level subject with a bare plural in place of its quantifier word. ``low`` says a
    comparative with the low pole's word ("smaller than"), whose subject is the lesser
    argument. ``frame`` (stage d8b, WM.80) says the frame of a causal statement with a pair
    literal: ``backward`` puts the pair's second argument, the other role, in the subject with
    the backward word ("things that things approach become below them"); a ``SOMEOF``
    statement is always backward, and a ``SOME`` or ``SAME`` statement always forward."""
    mentions = mentions or {}
    predicate = proposition.predicate

    def phrase(instance: str, noun: str | None = None) -> NounPhrase:
        return mentions.get(instance) or mention(facts, instance, noun)

    if proposition.level == CLASS:
        assert isinstance(proposition.subject, CategoryTerm | EventTerm | PairTerm)
        quantifier = proposition.quantifier
        determiner = None if bare or quantifier is None else WORD_OF[quantifier]
        subject = class_phrase(proposition.subject, determiner, facts.world)
        if proposition.link:
            # a link statement (stage d9b, WM.82): the pairs' first arguments as the subject
            # ("things that are near things") and the second symbol's preposition with the
            # bound pronoun; in the backward frame (WM.80) the pairs' second arguments ("things
            # that things hold") and the backward word ("are carried by them")
            term = proposition.subject
            assert isinstance(term, PairTerm)
            if frame == BACKWARD:
                term = PairTerm(term.pair_fluent, SECOND_ARGUMENT)
                subject = class_phrase(term, determiner, facts.world)
            return SentencePlan(
                subject,
                Predication(LINK, predicate.label, proposition.polarity, them(), frame=frame),
                quantifier,
            )
        if proposition.profile and predicate.counted_profile:
            # a one-partner profile statement (stage d8b, WM.90): the bare generic noun, the
            # preposition or the backward word, and the counted generic noun of the pair
            # fluent's second argument ("things are at only one place")
            assert predicate.form is not None and predicate.count is not None
            place = facts.world.signature(predicate.label)[1] == PLACE_SORT
            return partner_plan(
                predicate.label,
                predicate.form,
                predicate.count,
                SOMEPLACE if place else THING,
                determiner,
            )
        if proposition.profile:
            # a profile statement (stage c5a): the preposition with the bound pronoun, negated
            # for the asymmetric form ("are not above them")
            return SentencePlan(
                subject,
                Predication(PROFILE, predicate.label, predicate.form == SYMMETRIC, them()),
                quantifier,
            )
        if proposition.causal and predicate.pair_literal:
            # a pair literal (stage c5a): SOME with a quantified object, whose determiner
            # carries the value ("near no things"); a pair or SAME with the bound pronoun for
            # the other participant, a thing or a place; SOMEOF (stage d8b) with the backward
            # word and a quantified object ("below no things before")
            term = proposition.subject
            assert isinstance(term, EventTerm) and predicate.value is not None
            if is_some_label(predicate.label) or is_someof_label(predicate.label):
                said = Predication(
                    predicate.kind,
                    pair_fluent_of_label(predicate.label),
                    True,
                    quantified_things(predicate.value),
                    frame=BACKWARD if is_someof_label(predicate.label) else FORWARD,
                )
            elif is_with_label(predicate.label):
                # a form-2 computed fact (stage d11a, WM.213): the preposition, or the
                # backward word, with a quantified generic noun that carries the feature as a
                # modifier ("are near no things with wings before", "are at some wet place
                # before"); the noun is of the partner's sort
                fluent, backward, feature = with_parts(predicate.label)
                partner = facts.world.signature(fluent)[0 if backward else 1]
                noun = SOMEPLACE if partner == PLACE_SORT else THING
                said = Predication(
                    predicate.kind,
                    fluent,
                    True,
                    NounPhrase(
                        CLASS_NP,
                        noun,
                        noun,
                        "some" if predicate.value else "no",
                        (Literal(feature, True),),
                    ),
                    frame=BACKWARD if backward else FORWARD,
                )
            else:
                if (
                    frame == BACKWARD
                    and not is_same_label(predicate.label)
                    and not is_computed_pair_label(predicate.label)
                ):
                    # the backward frame: the other role is the subject, and the statement is
                    # about the same pair, read from its second argument
                    swapped = dataclasses.replace(term, role=other_role(term.role))
                    if realizable_condition(swapped):
                        term = swapped
                        subject = class_phrase(term, determiner, facts.world)
                    else:
                        frame = FORWARD
                else:
                    frame = FORWARD
                said = Predication(
                    predicate.kind,
                    predicate.label,
                    predicate.value,
                    them(term.other_noun(facts.world)),
                    frame=frame,
                )
            return SentencePlan(subject, said, quantifier)
        if proposition.causal:
            if predicate.direction is not None:
                # a numeric effect statement (stage b3b): the pole whose comparative form
                # says the direction, "become hungrier"
                pole = direction_pole(predicate.label, predicate.direction)
                return SentencePlan(subject, Predication(EFFECT, pole, True), quantifier)
            # the value of an effect or a precondition is the polarity of its predication
            assert predicate.value is not None
            return SentencePlan(
                subject, Predication(predicate.kind, predicate.label, predicate.value), quantifier
            )
        if predicate.kind == COMPARATIVE:
            assert isinstance(predicate.patient, CategoryTerm)
            return comparative_plan(subject, class_phrase(predicate.patient), predicate.label, low)
        target = None
        if isinstance(predicate.patient, CategoryTerm):
            target = class_phrase(predicate.patient)
        standard = predicate.comparison if predicate.kind == COMPARISON else None
        return SentencePlan(
            subject,
            Predication(
                predicate.kind,
                predicate.label,
                proposition.polarity,
                target,
                standard=standard,
                count=predicate.count,  # a count predicate's number (stage d10)
            ),
            quantifier,
        )
    assert isinstance(proposition.subject, str)
    if predicate.kind == COMPARATIVE:
        assert isinstance(predicate.patient, str)
        time = None
        if proposition.timed:
            assert proposition.scene is not None and proposition.time is not None
            time = time_key(proposition.scene, proposition.time)
        return comparative_plan(
            phrase(proposition.subject),
            phrase(predicate.patient),
            predicate.label,
            low,
            time,
            proposition.tense if proposition.timed else None,
        )
    noun = predicate.comparison if predicate.comparison != RANGE else None
    if predicate.kind == MEMBER and predicate.label == leaf_of(facts, proposition.subject):
        # "the penguin is a penguin" says nothing: name the instance by the category above
        path = facts.truth.paths[facts.truth.instance_index[proposition.subject]]
        noun = path[-2] if len(path) > 1 else None
        if noun is None and proposition.subject not in mentions:
            mentions = {
                **mentions,
                proposition.subject: NounPhrase(INSTANCE_NP, proposition.subject),
            }
    subject = phrase(proposition.subject, noun)
    target = None if predicate.patient is None else phrase(str(predicate.patient))
    if proposition.timed:
        assert proposition.scene is not None and proposition.time is not None
        return SentencePlan(subject, timed_predication(proposition, target))
    if proposition.level != EVENT:
        return SentencePlan(
            subject,
            Predication(
                predicate.kind, predicate.label, proposition.polarity, target, count=predicate.count
            ),
        )
    return SentencePlan(
        subject,
        Predication(
            predicate.kind,
            predicate.label,
            True,
            target,
            proposition.event,
            proposition.tense,
            proposition.aspect,
        ),
    )


def timed_predication(proposition: Proposition, target: NounPhrase | None) -> Predication:
    """The predication of a state, a change, or an ``able_now`` proposition: its predicate at
    the time point, with ``become`` for a change. A numeric change (stage b3b) is said with the
    pole adjective whose comparative form states its direction."""
    predicate = proposition.predicate
    label = predicate.label
    if predicate.kind == STATE_KIND and predicate.direction is not None:
        label = direction_pole(label, predicate.direction)
    assert proposition.scene is not None and proposition.time is not None
    return Predication(
        predicate.kind,
        label,
        proposition.polarity,
        target,
        tense=proposition.tense,
        time=time_key(proposition.scene, proposition.time),
        become=proposition.level == CHANGE,
    )


@dataclass
class ClauseContext:
    """What the relative clauses of one sentence are drawn from."""

    level: str
    others: Sequence[str] = ()
    """Instance level: the instances that a clause can relate the referent to."""
    events: Sequence[SceneEvent] = ()
    """Event level: the events that a clause can report."""
    mention: Callable[[str], NounPhrase] | None = None
    """The noun phrase of an instance that a clause brings in."""
    aspect: Callable[[SceneEvent], str] | None = None
    """Event level: the aspect of a report of an event (``simple`` by default)."""
    used: set = field(default_factory=set)
    """What the sentence already says, so that no clause says it again. An event is held twice:
    by its label, and by what happened (:func:`happened`), because the same event can occur
    again at a later step."""


def happened(event: SceneEvent) -> tuple:
    """What an event reports, apart from when: its event type, its agent, and its patient. A
    clause never reports an event with the same three as its sentence's own event, or as the
    event of another clause of the sentence: "the dog chased the cat that the dog chased"."""
    return ("happened", *event.key)


class RelativeClauses:
    """Drawing relative clauses for the instance noun phrases of a sentence plan."""

    def __init__(self, config: Config, facts: Facts) -> None:
        self.settings = config.mention.relative_clauses
        self.tense = config.propositions.event_tense
        self.facts = facts

    @property
    def enabled(self) -> bool:
        return self.settings.max_depth > 0 and self.settings.rate > 0

    def context(
        self,
        plan: SentencePlan,
        others: Sequence[str] = (),
        mention: Callable[[str], NounPhrase] | None = None,
        events: Sequence[SceneEvent] | None = None,
        aspect: Callable[[SceneEvent], str] | None = None,
    ) -> ClauseContext:
        """The context of a sentence's relative clauses. ``others`` are the instances that an
        instance-level clause can relate the referent to: the other referents of the document.
        ``events`` are the events that an event-level clause can report: by default, every event
        of the sentence's own scene. ``aspect`` gives the aspect of a report."""
        if plan.level == EVENT and events is None:
            assert plan.predication.event is not None
            events = self.facts.truth.events_of(scene_of(plan.predication.event))
        used = {self._key(plan.predication, plan.subject.referent)}
        own = plan.predication.event
        used |= {happened(event) for event in events or () if event.label == own}
        return ClauseContext(plan.level, others, events or (), mention, aspect, used)

    def attach(
        self,
        rng: np.random.Generator,
        plan: SentencePlan,
        others: Sequence[str] = (),
        mention: Callable[[str], NounPhrase] | None = None,
        events: Sequence[SceneEvent] | None = None,
        aspect: Callable[[SceneEvent], str] | None = None,
    ) -> SentencePlan:
        """The plan with relative clauses drawn for its noun phrases: the subject first, then
        the object."""
        if plan.level == CLASS or not self.enabled:
            return plan
        context = self.context(plan, others, mention, events, aspect)
        subject = self.extend(rng, plan.subject, context)
        predication = plan.predication
        if predication.object is not None:
            target = self.extend(rng, predication.object, context)
            predication = dataclasses.replace(predication, object=target)
        return SentencePlan(subject, predication)

    @staticmethod
    def _key(predication: Predication, subject: str, patient: str | None = None) -> tuple:
        """What a predication says, to keep a sentence from saying the same thing twice."""
        if predication.event is not None:
            return ("event", predication.event)
        target = patient if predication.object is None else predication.object.referent
        return (predication.label, subject, target)

    def extend(
        self, rng: np.random.Generator, phrase: NounPhrase, context: ClauseContext, depth: int = 1
    ) -> NounPhrase:
        """A noun phrase with a relative clause drawn for it, at the rate. A pronoun, a noun
        phrase that already has a clause, and one past the depth limit are left as they are."""
        if (
            depth > self.settings.max_depth
            or phrase.kind != INSTANCE_NP
            or phrase.pronoun
            or phrase.is_place(self.facts.world.sorts)  # a place takes no relative clause (c4b)
            or phrase.clause is not None
            or rng.random() >= self.settings.rate
        ):
            return phrase
        referent = phrase.referent
        used = context.used
        mention_of = context.mention or (lambda instance: mention(self.facts, instance))
        as_object = rng.random() < self.settings.object_share
        if phrase.negated:
            as_object = False  # the negated PROPERTY literals need a subject relative to join
        for object_relative in (as_object, not as_object):
            if object_relative and phrase.negated:
                continue
            options = self._options(referent, context, object_relative)
            if not options:
                continue
            predication, other = options[int(rng.integers(len(options)))]
            if context.aspect is not None and predication.event is not None:
                event = next(e for e in context.events if e.label == predication.event)
                predication = dataclasses.replace(predication, aspect=context.aspect(event))
            used.add(self._key(predication, other or referent, referent if other else None))
            used |= {happened(e) for e in context.events if e.label == predication.event}
            if object_relative:
                assert other is not None
                agent = self.extend(rng, mention_of(other), context, depth + 1)
                return dataclasses.replace(phrase, clause=RelativeClause((predication,), agent))
            if predication.object is not None:
                target = mention_of(predication.object.referent)
                target = self.extend(rng, target, context, depth + 1)
                predication = dataclasses.replace(predication, object=target)
            return dataclasses.replace(phrase, clause=RelativeClause((predication,)))
        return phrase

    def _options(
        self, referent: str, context: ClauseContext, object_relative: bool
    ) -> list[tuple[Predication, str | None]]:
        """The true propositions that a relative clause about a referent can express, as a
        predication and, for an object relative, the clause's own subject. The object of a
        subject relative is a plain mention, which the caller replaces."""
        facts = self.facts
        used = context.used
        options: list[tuple[Predication, str | None]] = []
        if context.level == EVENT:
            for event in context.events:
                if ("event", event.label) in used or happened(event) in used:
                    continue
                names = facts.event_names(event)
                if not names:
                    continue
                if event.place:
                    kind = PLACE_EVENT  # a move or an act at a place (stage c4b)
                else:
                    kind = VERB if event.transitive else CAN
                report = (event.label, self.tense, SIMPLE)  # the aspect is drawn once chosen
                if object_relative and event.patient == referent:
                    options.append((Predication(kind, names[0], True, None, *report), event.agent))
                elif not object_relative and event.agent == referent:
                    target = None if event.patient is None else mention(facts, event.patient)
                    options.append((Predication(kind, names[0], True, target, *report), None))
            return options
        truth = facts.truth
        others = context.others
        if object_relative:
            for verb in facts.verbs:
                for other in others:
                    if other != referent and (verb, other, referent) not in used:
                        if truth.allows(verb, other, referent):
                            options.append((Predication(VERB, verb), other))
            return options
        for feature in facts.features[CAN]:
            if (feature, referent, None) not in used and truth.allows(feature, referent, None):
                options.append((Predication(CAN, feature), None))
        for verb in facts.verbs:
            for other in others:
                if other != referent and (verb, referent, other) not in used:
                    if truth.allows(verb, referent, other):
                        target = mention(facts, other)
                        options.append((Predication(VERB, verb, True, target), None))
        return options


def clause_propositions(plan: SentencePlan) -> list[Proposition]:
    """The proposition that every relative clause of a plan expresses about its head, for the
    truth tests: each is of the same level as the sentence."""
    found: list[Proposition] = []
    level = plan.level

    def proposition(predication: Predication, subject: str, patient: str | None) -> Proposition:
        predicate = Predicate(predication.kind, predication.label, patient)
        if predication.event is not None:
            return Proposition(
                EVENT,
                subject,
                predicate,
                scene=scene_of(predication.event),
                event=event_of(predication.event),
                tense=predication.tense,
                aspect=predication.aspect,
            )
        return Proposition(level, subject, predicate, predication.polarity)

    def visit(phrase: NounPhrase | None) -> None:
        if phrase is None or phrase.clause is None:
            return
        clause = phrase.clause
        if clause.agent is not None:
            found.append(
                proposition(clause.predications[0], clause.agent.referent, phrase.referent)
            )
            visit(clause.agent)
            return
        for predication in clause.predications:
            target = predication.object
            if predication.kind in (COMPARISON, PRECONDITION) or predication.bound:
                continue
            found.append(
                proposition(
                    predication, phrase.referent, None if target is None else target.referent
                )
            )
            visit(target)

    visit(plan.subject)
    visit(plan.predication.object)
    return found


# ---------------------------------------------------------------------------------------------
# Mentions in a document
# ---------------------------------------------------------------------------------------------


class MentionRules:
    """The mention rules of one language: the settings, and the preference order of the
    attributes that tell referents apart, drawn once."""

    def __init__(self, config: Config, facts: Facts, streams: Streams) -> None:
        self.settings = config.mention
        self.facts = facts
        self.truth = facts.truth
        self.world = facts.world
        scalars = tuple(dict.fromkeys(pole.rsplit(".", 1)[0] for pole in facts.poles))
        attributes = facts.features[IS] + facts.features[HAS] + scalars
        if self.settings.part_modifiers:
            attributes += facts.counts + facts.part_properties
        self.preference: tuple[str, ...] = ranked_attributes(streams, "preference", attributes)
        """PROPERTY features, PART features, and scalar dimensions, in the order they are
        tried; since stage d10, at ``mention.part_modifiers``, the part properties and the
        counts too ("the owl with long wings", "the dog with three legs"). Since stage d10b
        (Jon's ruling WM.210) every attribute's place is a rank keyed to its label, so that the
        order of the others is the same with the part modifiers on and off; the attributes of
        one kind of part still make one with-phrase ("with three long legs"), since the
        with-phrases are merged by part when the modifiers are chosen, not by adjacency."""
        # The preference order of the places' attributes (stage c4b): place properties and
        # place parts, keyed in the same way under a name of their own, so that the entities'
        # order is what it is without places.
        # Since stage c4c (Jon's ruling 2 of WM.73) the place scalars too, whose poles tell a
        # place apart as an entity's poles do, relative to the noun's category of places.
        place_attributes = (
            facts.place_features[IS] + facts.place_features[HAS] + facts.place_scalars
        )
        self.place_preference: tuple[str, ...] = ranked_attributes(
            streams, "place_preference", place_attributes
        )
        """Place properties, place parts, and place scalars, in the order they are tried to tell
        a place apart from the other places of a document's scenes."""

    def is_place(self, label: str) -> bool:
        return self.world.is_place(label)

    def row(self, instance: str) -> int:
        """The row of an entity in the entities table, or of a place in the places table."""
        if self.is_place(instance):
            return self.world.place_index[instance]
        return self.truth.instance_index[instance]

    def path(self, instance: str) -> tuple[str, ...]:
        """The categories an instance is below, from the top to its leaf; the categories of
        places for a place (stage c4b)."""
        if self.is_place(instance):
            return self.world.place_path(instance)
        return self.truth.paths[self.truth.instance_index[instance]]

    def nouns(self, instance: str, exclude: str | None = None) -> tuple[list[str], np.ndarray]:
        """The categories whose noun can name an instance, and their weights: its leaf and the
        categories above it that have a word, by ``mention.level_weights``; for a place (stage
        c4b), the categories of places by ``mention.place_level_weights``."""
        named = [c for c in self.path(instance) if c in self.facts.named and c != exclude]
        if self.is_place(instance):
            weights = np.array(
                [self.settings.place_level_weights[self.facts.place_level[c] - 1] for c in named],
                dtype=float,
            )
        else:
            weights = np.array(
                [self.settings.level_weights[self.facts.level[c] - 1] for c in named], dtype=float
            )
        return named, weights

    def value(self, instance: str, attribute: str, noun: str) -> Literal | None:
        """The literal that states an instance's value on an attribute, in a noun phrase headed
        by ``noun``: an adjective for a PROPERTY feature it has, a with-phrase or a
        without-phrase for a PART feature, and a pole adjective for a scalar on which it is at a
        pole of the noun's category. None when no adjective or with-phrase states the value.
        For a place (stage c4b), the attribute is a place property or a place part."""
        row = self.row(instance)
        if self.world.is_scalar(attribute):
            for side in ("HIGH", "LOW"):
                pole = f"{attribute}.{side}"
                if pole in self.facts.named and self.fits(row, Literal(pole), noun):
                    return Literal(pole)
            return None
        if self.world.is_count(attribute):
            # a count (stage d10): the exact number of the instance's parts of the kind, when
            # it has the part and the language has a word for the number
            number = int(self.world.count_column(attribute)[row])
            if number >= 1 and number in self.facts.count_numbers:
                return Literal(attribute, True, Count(EXACT, number))
            return None
        if is_part_property(attribute):
            # a part property (stage d10): stated only of an instance whose part has it
            return Literal(attribute) if self.part_property_holds(row, attribute) else None
        # the table of the attribute's sort (stage d1): the places' for a place feature
        column = (
            self.world.place_column(attribute)
            if self.world.sort_said_of(attribute) == PLACE_SORT
            else self.world.column(attribute)
        )
        value = bool(column[row])
        if is_property_feature(attribute):
            return Literal(attribute) if value else None
        return Literal(attribute, value)

    def fits(self, row: int, literal: Literal, noun: str) -> bool:
        """Whether an instance satisfies a literal of a noun phrase headed by ``noun``. A pole
        is relative to the noun's category. A place literal (stage c4b) is read from the places
        table, ``row`` being the place's row."""
        if literal.counted:
            assert literal.count is not None
            return literal.count.holds(int(self.world.count_column(literal.feature)[row]))
        if is_part_property(literal.feature):
            return self.part_property_holds(row, literal.feature) == literal.positive
        place = self.world.sort_said_of(literal.feature) == PLACE_SORT  # by signature (d1)
        if literal.pole and place:
            # a place pole (stage c4c), relative to the noun's category of places
            return bool(self.truth.place_pole_mask(literal.feature, noun)[0][row])
        if literal.pole:
            return bool(self.truth.pole_mask(literal.feature, noun)[0][row])
        if place:
            return bool(self.world.place_column(literal.feature)[row]) == literal.positive
        value = bool(self.world.column(literal.feature)[row])
        return value == literal.positive

    def part_property_holds(self, row: int, feature: str) -> bool:
        """Whether an entity's part has a part property (stage d10): the feature's bit, gated by
        the part."""
        part = part_and_property(feature)[0]
        return bool(self.world.column(feature)[row]) and bool(self.world.column(part)[row])

    def matches(self, phrase: NounPhrase, cast: Sequence[str]) -> list[str]:
        """The instances among ``cast`` that the noun and the modifiers of a noun phrase fit;
        for a mention of a place, the places among ``cast``."""
        assert phrase.noun is not None
        found = []
        for instance in cast:
            if phrase.noun not in self.path(instance):
                continue
            row = self.row(instance)
            if all(self.fits(row, literal, phrase.noun) for literal in phrase.restriction):
                found.append(instance)
        return found

    def distinguish(
        self, instance: str, noun: str, cast: Sequence[str], avoid: Sequence[str] = ()
    ) -> tuple[tuple[Literal, ...], bool]:
        """The modifiers that tell an instance apart from the other instances among ``cast``
        that the noun fits, by the incremental algorithm, and whether they pick out the
        instance alone. The limits on adjectives and with-phrases hold. ``avoid`` are the
        features that the sentence itself states, which no modifier says again. A place (stage
        c4b) is told apart from the other places by its place properties and parts, in their
        own preference order."""
        left = [self.row(other) for other in cast if other != instance and noun in self.path(other)]
        chosen: list[Literal] = []
        adjectives = 0
        preference = self.place_preference if self.is_place(instance) else self.preference
        for attribute in preference:
            if not left:
                break
            literal = self.value(instance, attribute, noun)
            if literal is None or literal.feature in avoid or redundant_part(literal, chosen):
                continue
            is_with = is_with_phrase(literal)
            if is_with and with_phrase_count(chosen + [literal]) > self.settings.max_with_phrases:
                continue
            if not is_with and adjectives >= self.settings.max_adjectives:
                continue
            kept = [row for row in left if self.fits(row, literal, noun)]
            if len(kept) == len(left):
                continue  # the attribute rules out no one
            left = kept
            chosen.append(literal)
            adjectives += not is_with
        return tuple(chosen), not left


class Mentions:
    """The mentions of one document: which instances were mentioned, and how each next mention
    is made."""

    def __init__(
        self,
        rules: MentionRules,
        cast: Sequence[str] = (),
        modifiers: bool = False,
        places: Sequence[str] = (),
    ) -> None:
        self.rules = rules
        self.cast = tuple(cast)
        """The participants of the document's scenes: the instances a mention could be taken
        for."""
        self.places = tuple(places)
        """The places of the document's scenes (stage c4b): the places a mention of a place
        could be taken for, as the participants are for an entity (CG.E54)."""
        self.modifiers = modifiers
        """Whether mentions take modifiers at ``mention.modifier_rate``, beside the modifiers
        that tell referents apart."""
        self.referents: dict[str, str] = {}
        """The referent label (``REF.<n>``) of every instance mentioned so far, in the order of
        first mention."""
        self._previous: tuple[str | None, frozenset[str]] | None = None
        self._current: list[str] = []
        self.skipped_comparisons: list[str] = []
        """The comparisons the document's planner did not make because nothing told their two
        mentions apart (Jon's ruling WM.74), by kind: ``participants`` or ``places``. Since
        stage c5b a comparison is skipped only when no dimension of its pair allows it (Jon's
        ruling 3 of WM.75)."""
        self.other_scalar_comparisons: list[str] = []
        """The comparisons the document's planner made on another dimension than the one first
        drawn, because nothing told the two mentions apart on the first (Jon's ruling 3 of
        WM.75, stage c5b), by kind."""

    def label(self, instance: str) -> str:
        return self.referents[instance]

    def pronoun_allowed(self, instance: str) -> bool:
        """Whether a mention can be ``it``: the referent was mentioned in the sentence before,
        and was the only referent there, or its subject."""
        if self._previous is None or instance in self._current:
            return False
        subject, mentioned = self._previous
        return instance in mentioned and (mentioned == {instance} or subject == instance)

    def noun_phrase(
        self,
        rng: np.random.Generator,
        instance: str,
        *,
        noun: str | None = None,
        exclude: str | None = None,
        pronoun: bool = True,
        avoid: Sequence[str] = (),
    ) -> NounPhrase:
        """The next mention of an instance. ``noun`` fixes the category that the noun names (the
        comparison class of a scalar pole). ``exclude`` is a category the noun must not name
        (the predicate of "is a penguin"). ``pronoun`` says whether the mention can be ``it``.
        ``avoid`` are the features that a modifier must not state: what the sentence says."""
        rules, settings = self.rules, self.rules.settings
        if rules.is_place(instance):
            return self.place_phrase(rng, instance, noun=noun, exclude=exclude, avoid=avoid)
        first = instance not in self.referents
        if first:
            self.referents[instance] = f"{REFERENT_PREFIX}{len(self.referents) + 1}"
        can_be_pronoun = pronoun and noun is None and not first and self.pronoun_allowed(instance)
        self._current.append(instance)
        if can_be_pronoun and rng.random() < settings.pronoun_rate:
            return NounPhrase(INSTANCE_NP, instance)
        fixed = noun is not None
        if noun is None:
            named, weights = rules.nouns(instance, exclude)
            if not named:
                return NounPhrase(INSTANCE_NP, instance)  # no noun can name it here
            if weights.sum() == 0:
                weights = np.ones(len(named))
            noun = named[int(rng.choice(len(named), p=weights / weights.sum()))]
        if first:
            literals: tuple[Literal, ...] = ()
        else:
            literals, alone = rules.distinguish(instance, noun, self.cast, avoid)
            leaf = rules.path(instance)[-1]
            if not alone and not fixed and noun != leaf and leaf != exclude:
                if leaf in rules.facts.named:
                    # a more specific noun fits fewer of the participants
                    noun = leaf
                    literals, alone = rules.distinguish(instance, noun, self.cast, avoid)
        if self.modifiers and rng.random() < settings.modifier_rate:
            literals = self._modifier(rng, instance, noun, literals, avoid)
        return NounPhrase(INSTANCE_NP, instance, noun, "a" if first else "the", literals)

    def nameable(self, place: str) -> bool:
        """Whether a place can be mentioned: some category of places above it has a noun (stage
        c4b). A place without one is never mentioned, and no sentence names it."""
        named, _ = self.rules.nouns(place)
        return bool(named)

    def place_phrase(
        self,
        rng: np.random.Generator,
        place: str,
        *,
        noun: str | None = None,
        exclude: str | None = None,
        avoid: Sequence[str] = (),
    ) -> NounPhrase:
        """The next mention of a place (stage c4b, ``WORLD_PHASE_C.md``, "Places as
        referents"): the place is introduced with ``a`` and mentioned later with ``the``, named
        at a level of the place tree by ``mention.place_level_weights``, told apart from the
        other places of the document's scenes by place properties and parts and (stage c4c)
        place poles, never a pronoun, and numbered among the referents with the entities.
        ``noun``, ``exclude``, and ``avoid`` are as for an entity's mention: the comparison
        class of a place pole, the category of "is a", and the features the sentence states
        (a description of a place, stage c4c)."""
        rules = self.rules
        first = place not in self.referents
        if first:
            self.referents[place] = f"{REFERENT_PREFIX}{len(self.referents) + 1}"
        self._current.append(place)
        fixed = noun is not None
        if noun is None:
            named, weights = rules.nouns(place, exclude)
            if not named:
                # no noun can name it: the grammar refuses the phrase, and a caller skips it
                return NounPhrase(INSTANCE_NP, place)
            if weights.sum() == 0:
                weights = np.ones(len(named))
            noun = named[int(rng.choice(len(named), p=weights / weights.sum()))]
        literals: tuple[Literal, ...] = ()
        if not first:
            literals, alone = rules.distinguish(place, noun, self.places, avoid)
            leaf = rules.path(place)[-1]
            if not alone and not fixed and noun != leaf and leaf != exclude:
                if leaf in rules.facts.named:
                    noun = leaf
                    literals, alone = rules.distinguish(place, noun, self.places, avoid)
        return NounPhrase(INSTANCE_NP, place, noun, "a" if first else "the", literals)

    def _modifier(
        self,
        rng: np.random.Generator,
        instance: str,
        noun: str,
        literals: tuple[Literal, ...],
        avoid: Sequence[str],
    ) -> tuple[Literal, ...]:
        """The literals with one more modifier, chosen from the features true of the referent:
        an adjective for a PROPERTY feature or a pole, or a with-phrase for a PART feature."""
        rules, settings = self.rules, self.rules.settings
        stated = {literal.feature for literal in literals} | set(avoid)
        adjectives = sum(not is_with_phrase(x) for x in literals)
        options = []
        for attribute in rules.preference:
            literal = rules.value(instance, attribute, noun)
            if literal is None or not literal.positive or literal.feature in stated:
                continue
            if redundant_part(literal, literals):
                continue
            is_with = is_with_phrase(literal)
            if is_with:
                if with_phrase_count([*literals, literal]) > settings.max_with_phrases:
                    continue
            elif adjectives >= settings.max_adjectives:
                continue
            options.append(literal)
        if not options:
            return literals
        options.sort(key=lambda x: x.sort_key)
        return literals + (options[int(rng.integers(len(options)))],)

    def comparison_phrases(
        self,
        rng: np.random.Generator,
        first: str,
        second: str,
        dimension: str | None = None,
    ) -> tuple[NounPhrase, NounPhrase, bool]:
        """The mentions of the two arguments of a comparative, of participants or of places,
        under Jon's ruling WM.74 (stage c5a), and whether something tells the two apart.

        ``dimension`` is the compared scalar, whose poles could be modifiers (a numeric fluent
        has none). Both mentions are first made with the compared scalar's poles left out,
        because within one comparison class "the hot meadow is hotter than the cold meadow"
        says the comparison twice. When the two nouns name different categories, the poles are
        relative to different comparison classes and the sentence does not follow from its own
        words ("the cold desert is hotter than the hot meadow"): each definite mention is then
        told apart as any other mention is, with the compared poles allowed.

        The two mentions are told apart when the noun and the modifiers of one of them do not
        fit the other's referent; a pronoun is told apart by the rule that allowed it. A
        comparison whose mentions nothing tells apart is not made: the caller drops the
        sentence."""
        avoid = () if dimension is None else (f"{dimension}.{HIGH}", f"{dimension}.{LOW}")
        phrases = [
            self.noun_phrase(rng, first, avoid=avoid),
            self.noun_phrase(rng, second, avoid=avoid),
        ]
        nouns = [phrase.noun for phrase in phrases]
        if avoid and None not in nouns and nouns[0] != nouns[1]:
            phrases = [self._with_compared_poles(phrase, avoid) for phrase in phrases]
        return phrases[0], phrases[1], self.told_apart(phrases[0], phrases[1])

    def _with_compared_poles(self, phrase: NounPhrase, avoid: Sequence[str]) -> NounPhrase:
        """A definite mention of a comparison across comparison classes, told apart again with
        the compared scalar's poles allowed (WM.74). The modifiers that the first pass added
        beyond those that told the referent apart (a modifier at ``mention.modifier_rate``) are
        kept while the limits on adjectives and with-phrases hold."""
        if phrase.determiner != "the" or phrase.noun is None:
            return phrase
        rules, settings = self.rules, self.rules.settings
        pool = self.places if phrase.is_place(self.rules.world.sorts) else self.cast
        before, _ = rules.distinguish(phrase.referent, phrase.noun, pool, avoid)
        literals, _ = rules.distinguish(phrase.referent, phrase.noun, pool)
        chosen = list(literals)
        stated = {literal.feature for literal in chosen}
        for extra in phrase.restriction:
            if extra in before or extra.feature in stated or redundant_part(extra, chosen):
                continue
            if is_with_phrase(extra):
                if with_phrase_count([*chosen, extra]) > settings.max_with_phrases:
                    continue
            elif sum(not is_with_phrase(x) for x in chosen) >= settings.max_adjectives:
                continue
            chosen.append(extra)
            stated.add(extra.feature)
        return dataclasses.replace(phrase, restriction=tuple(chosen))

    def told_apart(self, first: NounPhrase, second: NounPhrase) -> bool:
        """Whether something tells two mentions apart (WM.74): the noun and the modifiers of
        one of them do not fit the other's referent. A pronoun is told apart by the rule that
        allowed it (the referent was the subject, or the only referent, of the sentence
        before)."""
        if first.noun is None or second.noun is None:
            return True
        rules = self.rules
        return not (
            rules.matches(first, [second.referent]) and rules.matches(second, [first.referent])
        )

    def distinguished(self, phrase: NounPhrase) -> bool | None:
        """For a definite mention with a noun: whether the noun and the modifiers pick out its
        referent alone among the participants of the document's scenes. None for any other
        noun phrase."""
        if phrase.kind != INSTANCE_NP or phrase.pronoun or phrase.determiner != "the":
            return None
        pool = self.places if phrase.is_place(self.rules.world.sorts) else self.cast
        cast = pool if phrase.referent in pool else pool + (phrase.referent,)
        return self.rules.matches(phrase, cast) == [phrase.referent]

    def end_sentence(self, subject: str | None) -> None:
        """Close a sentence: what it mentioned decides the pronouns of the next one."""
        self._previous = (subject, frozenset(self._current))
        self._current = []

    def drop_sentence(self, referents: Mapping[str, str]) -> None:
        """Forget a sentence that was planned and not kept: its mentions never happened."""
        self.referents = dict(referents)
        self._current = []


def is_with_phrase(literal: Literal) -> bool:
    """Whether a modifier is said as a with-phrase (or a without-phrase): a PART feature, and
    (stage d10) a count or a part property, which name the kind of part."""
    return literal.counted or is_part_feature(literal.feature) or is_part_property(literal.feature)


def part_of_modifier(literal: Literal) -> str | None:
    """The kind of part a with-phrase names, or None for an adjective."""
    if literal.counted:
        return part_of_count(literal.feature)
    if is_part_property(literal.feature):
        return part_and_property(literal.feature)[0]
    if is_part_feature(literal.feature):
        return literal.feature
    return None


def ranked_attributes(streams: Streams, name: str, attributes: Sequence[str]) -> tuple[str, ...]:
    """The attributes in the order of a rank drawn once for each from the ``mentions`` stream
    under ``<name>:<label>`` (stage d10b, Jon's ruling WM.210, as WM.184 keyed the adjectives'
    order to their labels): an attribute keeps its place whatever the other attributes are, so
    that a setting that adds attributes to the order, such as ``mention.part_modifiers``,
    leaves the order of the others as it was."""
    ranks = {
        a: float(streams.substream("mentions", f"{name}:{a}").uniform(0, 1)) for a in attributes
    }
    return tuple(sorted(attributes, key=lambda a: (ranks[a], a)))


def with_phrase_count(literals: Sequence[Literal]) -> int:
    """How many with-phrases a set of modifiers makes (stage d10): the count and the part
    properties on one kind of part are said in one phrase, "with three long legs"."""
    return len({part_of_modifier(x) for x in literals if part_of_modifier(x) is not None})


def redundant_part(literal: Literal, chosen: Sequence[Literal]) -> bool:
    """Whether a with-phrase says nothing new beside the modifiers chosen (stage d10): a plain
    part literal beside a count or a part property on the same kind of part, or the reverse,
    since "with three legs" and "with long legs" already say "with legs"."""
    part = part_of_modifier(literal)
    if part is None:
        return False
    plain = is_plain_part(literal)
    return any(
        part_of_modifier(other) == part and (plain or is_plain_part(other)) for other in chosen
    )


def is_plain_part(literal: Literal) -> bool:
    """Whether a with-phrase names a kind of part alone, "with legs": not a count, and not a
    part property, whose label begins with the part's."""
    return (
        not literal.counted
        and not is_part_property(literal.feature)
        and is_part_feature(literal.feature)
    )
