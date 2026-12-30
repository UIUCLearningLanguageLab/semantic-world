"""False propositions, and the test sets.

A false proposition is made from a true one by one minimal change:

- **predicate:** another predicate of the same kind that makes the proposition false;
- **subject:** another category or instance of the same level for which it is false;
- **quantifier:** another quantifier that makes it false ("all" for a "most" fact), among the
  quantifiers the language can state;
- **role** (two-place event types only): agent and patient exchanged, when the reversed
  requirement does not hold;
- **polarity** (causal statements only): the opposite value of the effect or the literal;
- **event** (causal statements only): another event type, or category at the same level, that
  lacks the effect or the literal;
- **condition** (conditional effect statements only, stage b3b): the statement without its
  condition, which the definition does not guarantee.

Every false item is checked false by the same truth tests that ground the true propositions. A
false item is never vacuous: its subject set has at least one instance.

**Test sets.** A test set holds matched pairs: a true item, and the false item made from it. There
is one test set for each proposition level and change, with ``test_sets.size`` pairs, and three
kinds of item have test sets of their own:

- ``class_<change>`` and ``class_<change>_lawlike``. A false ``nec_all`` or ``nec_no`` item
  whose extensional twin (``all`` or ``no``) is true is *law-like* (CG.59): every penguin in the
  world swims, but nothing fixes it. The ordinary sets hold only items that observing the
  instances could decide;
- ``instance_<change>``;
- ``instance_comparison_predicate`` and ``instance_comparison_role`` (stage b3a). An instance
  comparison item continues a narrative document and compares two of its referents on a scalar,
  ``GREATER(SCALARDIM.1, REF.1, REF.2)``. The false item swaps the scalar for one on which the
  comparison is false (``predicate``) or swaps the two arguments (``role``). The class-level
  comparison facts (two categories' means) join ``class_predicate`` and ``class_role`` with the
  same two changes;
- ``event_<change>_possible``, ``event_<change>_blocked``, and ``event_<change>_impossible``.
  A false event is one of three kinds: its binding was legal at some time point of the scene and
  the event did not happen (``possible``), its binding is able and was never legal in the scene
  (``blocked``), or its binding is not able (``impossible``);
- ``state_<change>_changed`` and ``state_<change>_unchanged``. A state item continues a
  situational narrative and states a fluent of one of its participants at the scene's final time
  point, or (stage b3b) a numeric pole of one, ``HOLDS(SCENE.8, TIME.6, PAST, ABOVE(NUMFL.1,
  REF.1, RANGE, 0.75))``. Each item is marked ``changed`` when the fluent's value at the final
  time point differs from its value at ``TIME.1`` (for a numeric pole, when the pole holds at
  one time point and not at the other); a pair whose true item or false item changed goes into
  the ``_changed`` set, because only tracking what the events did can answer it, and a pair with
  neither into ``_unchanged``;
- ``state_comparison_role`` (stage b3b). A numeric comparative between two participants of a
  situational narrative at the scene's final time point, ``HOLDS(SCENE.8, TIME.6, PAST,
  GREATER(NUMFL.1, REF.1, REF.2))``; the false item swaps the two participants;
- ``able_now_<change>_blocked`` and ``able_now_<change>_impossible``. An ``able_now`` item
  continues a situational narrative and says that a participant could do something at the
  scene's final time point. A false item's binding is able and not legal then (``blocked``), or
  not able (``impossible``);
- ``causal_effect_<change>`` and ``causal_precondition_<change>``, with their ``_lawlike``
  twins. A causal item states an effect or a precondition of an event type, and every false
  item is false under ``NEC``: the definition lacks the entry. A false item that held after (an
  effect) or before (a precondition) every event of its type in the corpus's scenes, of which
  there was at least one, is marked ``observed`` and goes into the ``_lawlike`` twin, as CG.59
  puts a false ``nec`` item whose extensional twin is true. The changes are a predicate swap
  (another fluent), a polarity swap (the opposite value), an event swap (another event type, or
  category at the same level), and a role swap (the other role, for two-place event types). The
  polarity swap has no ``_lawlike`` twin: the true effect or literal guarantees the opposite
  value, so a polarity swap is never observed. Since stage b3b the effect sets hold the numeric
  effect statements too (``RAISES`` and ``LOWERS``, whose predicate swap is another numeric
  fluent and whose polarity swap is the other direction; a numeric statement is observed when
  every event of its type recorded a change of the fluent in its direction) and the
  conditional statements, with one more change, ``condition``: the statement without its
  condition, which goes into the ``_lawlike`` twin when it held after every event of the type
  in the scenes. The causal sets are not drawn: every true causal
  statement of the world is paired with every valid false item of the set's change, and a set
  with more than ``test_sets.size`` pairs keeps a uniform draw of them. Both items of a pair
  record the true statement they test (``statement``: its propositional rendering), so that an
  analysis can group the pairs of a set by statement.

A state pair records which of its items changed (``changed_item``: ``true_item``,
``false_item``, ``both``, or null for a pair of the ``_unchanged`` set), beside each item's
``changed`` mark.

**Context.** An instance-level or event-level item names a narrative document, and is a
continuation of it: its noun phrases are definite mentions of referents that the document has
already mentioned. A subject swap brings in another referent of the document.

**Events.** A true event item is an event that its document reports, in a main clause or in a
relative clause. An event item, true or false, names only its scene: it says that some event of
the scene was this one. A false event item is stricter than the truth test asks: no event with
its event type, its agent, and its patient happened in any scene of its document. When the item
names its event type with a category, no event of any event type below the category matches
either. The test sentence names neither its scene nor, in most languages, its aspect, so a
weaker rule would give false items whose words are true of the document. An item's aspect is a
choice of the report (CG.64), drawn from a part of ``corpus:grammar`` named by its level and
change; both items of a pair share it.

**Model-facing fields and metadata.** An item has two parts. ``input`` holds what a model may be
given: the document, the sentence, its renderings, its tree, and its logical form. ``meta`` holds
the answer and the bookkeeping: the truth label, the grounding, whether the item's proposition
appears in a training document (``seen``; a report's aspect does not count, because both aspects
state the same event), and the marks ``law_like`` and ``possible`` (``able``). The two items of
a pair never differ in the format of their ``input``: every field that the true item has, the
false item has too, in the same notation (:func:`format_differences`). The metadata differ by
design.

**Streams.** The items are chosen from ``corpus:tests``, each level and change from its own
part. The mentions and the grammar's choices of an item come from parts of ``corpus:mentions``
and ``corpus:grammar`` named by its set and its pair, so a grammar setting never changes what an
item says, and the two items of a pair mention an instance in the same way.
"""

from __future__ import annotations

import dataclasses
import re
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from semantic_world.corpus.errors import CorpusError
from semantic_world.corpus.facts import Facts
from semantic_world.corpus.grammar import (
    BACKWARD,
    FORWARD,
    NounPhrase,
    Predication,
    SentencePlan,
    realizable_condition,
)
from semantic_world.corpus.histories import (
    SceneEvent,
    is_event_label,
    is_scene_label,
    is_time_key,
    time_index,
    time_key,
)
from semantic_world.corpus.lexicon import THING
from semantic_world.corpus.logical import is_descriptive, logical_form, with_cut
from semantic_world.corpus.mentions import (
    Mentions,
    clause_propositions,
    comparative_label,
    plan_for,
    timed_predication,
)
from semantic_world.corpus.planner import (
    COMPARISON_KIND,
    CONTENT_KINDS,
    INITIAL_STATE,
    RELATION,
    SITUATIONAL,
    SUBCATEGORY,
    TOPIC,
    Document,
    Planner,
)
from semantic_world.corpus.propositions import (
    ABLE_NOW,
    AGENT,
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
    COMPUTED_STATE,
    COUNT_KIND,
    EFFECT,
    EVENT,
    EXACT,
    FEATURE_KINDS,
    FIRST_ARGUMENT,
    HAS,
    INSTANCE,
    IS,
    LINK,
    LOWERS,
    MEMBER,
    MOST,
    NEC_KINDS,
    NEC_QUANTIFIERS,
    PAIR_STATE,
    PART_KINDS,
    PART_PROPERTY_KIND,
    PATIENT,
    PLACE_EVENT,
    PLACE_RELATION,
    PRECONDITION,
    PREPOSITIONAL_STATE_KINDS,
    PROFILE,
    PROGRESSIVE,
    PROJECTION,
    QUANTIFIERS,
    RAISES,
    SIMPLE,
    SOME,
    SOME_PREFIX,
    SOMEOF_PREFIX,
    STATE,
    STATE_KIND,
    SYMMETRIC,
    TIMED_LEVELS,
    VERB,
    CategoryTerm,
    Count,
    EventTerm,
    Literal,
    PairTerm,
    Predicate,
    Proposition,
    Truth,
    count_word_concepts,
    is_computed_pair_label,
    is_property_feature,
    is_same_label,
    is_some_label,
    is_someof_label,
    is_with_label,
    pair_fluent_of_label,
    with_parts,
)
from semantic_world.corpus.readings import readings
from semantic_world.corpus.realize import as_json
from semantic_world.corpus.renderings import TIMED_OPERATORS, propositional
from semantic_world.corpus.world import (
    SOMEPLACE,
    World,
    is_part_property,
    part_and_property,
    part_of_count,
)
from semantic_world.world.history import History
from semantic_world.world.runtime import RANGE
from semantic_world.world.sorts import PLACE_SORT

PREDICATE = "predicate"
SUBJECT = "subject"
QUANTIFIER = "quantifier"
ROLE = "role"
POLARITY = "polarity"
EVENT_SWAP = "event"
"""The event swap of the causal sets (``test_sets.changes`` writes it ``event``)."""
CONDITION = "condition"
"""The condition change of the conditional effect statements (stage b3b): the condition
dropped."""
OBJECT = "object"
"""The object change (stage c4c, WM.56): the second argument of a pair, location, or ``SAME``
state swapped for another referent of the document or another place of the scene, or the place
of an event of a place event type swapped for another place of the scene; a swap keeps the kind
of the second argument."""
FORM = "form"
"""The change of the profile sets alone (stage c5b): the other form of a profile statement, the
asymmetric statement for a symmetric pair fluent, and the reverse."""
FRAME = "frame"
"""The frame change of the state sets (stage d8b, WM.80): a pair state on a pair fluent between
entities with a backward word, restated in the backward frame, against the backward word with
the forward fact's arguments ("the owl was below the mouse" after "the owl was above the
mouse"), which is the role swap said backward. Both items of a pair are said in the backward
frame; the role change tests the forward frame."""
NUMBER = "number"
"""The number change of the profile sets (stage d8b, WM.90): another count on a one-partner
profile statement ("things hold at most two things" for "at most one")."""
PARAPHRASE = "paraphrase"
"""The backward-paraphrase change of the state sets (stage d9a, WM.80 and WM.189): the true
item restates a pair state that its document stated, in the other frame than the document's
("the mouse was below the owl" after the document's "the owl was above the mouse"); the false
item is the role swap said in that same frame ("the owl was below the mouse"), the word with
the arguments of the document's fact. The frame sets (``frame``) test how the backward word
binds its participants; this set tests whether the backward word is known to be the converse
of the forward one, so that each set measures one thing (WM.189)."""
PARAPHRASE_UNSEEN = "paraphrase_unseen"
"""The unseen backward-paraphrase change of the state sets (the stage d9a follow-up, Jon's
ruling WM.192): the true item is a pair state on a pair fluent between entities with a backward
word that is not symmetric, which holds at the scene's final time point and which the document
did not state, in any frame, at any time point, as a state or as a change; it is said in the
backward frame, against the role swap in that frame, as the frame sets say theirs. The
``paraphrase`` sets restate a sentence of the document, so they test the converse together with
memory for the sentence; this set tests the converse apart from memory."""
PART_PROPERTY = "part_property"
"""The part-property change of the class and instance sets (stage d10, ``WORLD_PHASE_D.md``,
"Test sets"): the true item says a part property of a category or a referent ("owls have long
wings"), and the false item another property of the same kind of part ("owls have short
wings"). The true items are drawn among the part-property facts alone."""
CHAIN_INFERENCE = "chain"
"""The chain-inference change of the state sets (stage d11a, Jon's ruling 5 of WM.81): the true
item states a chain fact ("the cup was above the table") that its document never stated but
that the pairs the document stated entail, two or more of them in a row on the chain's acyclic
pair fluent at one time point; the false item reverses the chain or names an entity off it.
Both items are judged against the actual transitive closure of the replayed pairs."""
PART_KIND = "part_kind"
"""The kind-of-part change of the class and instance sets (stage d10): the true item says a part
property or a count of a kind of part ("owls have long wings", "dogs have four legs"), and the
false item the same property or number of another kind of part the subject has ("owls have long
legs", "dogs have four ears"). The true items are drawn among the part facts alone."""
CHANGES = (
    PREDICATE,
    SUBJECT,
    QUANTIFIER,
    POLARITY,
    EVENT_SWAP,
    ROLE,
    CONDITION,
    OBJECT,
    FORM,
    FRAME,
    NUMBER,
    PARAPHRASE,
    PARAPHRASE_UNSEEN,
    PART_PROPERTY,
    PART_KIND,
    CHAIN_INFERENCE,
)
PART_CHANGES = (PART_PROPERTY, PART_KIND)

LAWLIKE = "lawlike"
POSSIBLE = "possible"
BLOCKED = "blocked"
IMPOSSIBLE = "impossible"
CHANGED = "changed"
UNCHANGED = "unchanged"
_ORDINARY = ""
CAUSAL_EFFECT = "causal_effect"
CAUSAL_PRECONDITION = "causal_precondition"
CAUSAL_LEVELS = (CAUSAL_EFFECT, CAUSAL_PRECONDITION)
"""The two causal "levels" of the test sets: their items are class-level propositions, and the
sets are named by the kind of statement."""
_CAUSAL_KIND = {CAUSAL_EFFECT: EFFECT, CAUSAL_PRECONDITION: PRECONDITION}
LINK_LEVEL = "link"
"""The builder's level of the link sets (stage d9b, ``WORLD_PHASE_D.md``, "Test sets"): the link
statements of the world, class-level propositions, enumerated as the profile statements are.
``link_predicate`` says the statement with another symbol as its predicate, ``link_subject``
about another pair fluent, and ``link_form`` with the other kind of link (an inclusion for an
exclusion, and the reverse: the polarity flipped)."""
PROFILE_LEVEL = "profile"
"""The builder's level of the profile sets (stage c5b, ``WORLD_PHASE_C.md``, "Test sets"): the
profile statements of the world, class-level propositions, enumerated as the causal statements
are. ``profile_predicate`` says the same form of another pair fluent, which lacks the profile,
and ``profile_form`` the other form of the same pair fluent."""
INSTANCE_COMPARISON = "instance_comparison"
"""The "level" of the instance comparison sets (stage b3a): their items are instance-level
comparatives between two referents of a narrative document."""
STATE_COMPARISON = "state_comparison"
"""The "level" of the set ``state_comparison_role`` (stage b3b): its items are numeric
comparatives between two participants of a situational narrative at the scene's final time
point, state-level propositions."""
ITEM_LEVELS = (
    CLASS,
    INSTANCE,
    INSTANCE_COMPARISON,
    EVENT,
    STATE,
    STATE_COMPARISON,
    ABLE_NOW,
    CAUSAL_EFFECT,
    CAUSAL_PRECONDITION,
    PROFILE_LEVEL,
    LINK_LEVEL,
)
"""The levels that have test sets, in file order (a change is stated in documents only)."""
TRUE_ITEM = "true_item"
FALSE_ITEM = "false_item"
BOTH_ITEMS = "both"
NEITHER_ITEM = "neither"
CHANGED_ITEMS = (TRUE_ITEM, FALSE_ITEM, BOTH_ITEMS, NEITHER_ITEM)
"""Which item of a state pair changed, as ``changed_item`` records it (``neither`` is written
null in the metadata)."""
ITEM_KINDS = (
    "boolean",
    "numeric",
    "pair",
    "location",
    "same",
    "computed",
    "arrangement",
    "chain",
)
"""The kinds of state item (stage c4c), as ``pairs_by_item_kind`` counts them: a Boolean
fluent, a numeric pole, a pair between entities, a location, ``SAME``, (stage d9a) a
computed fact with a preposition, (stage d10b) an arrangement fact said with its noun, or
(stage d11a) a chain fact."""


def item_kind(world: World, proposition: Proposition) -> str:
    """The kind of a state item's proposition, one of ``ITEM_KINDS``: a ``SAME`` state by its
    computed fact, a location by the pair symbol's signature (stage d1)."""
    predicate = proposition.predicate
    if predicate.kind == COMPUTED_STATE:
        return "chain" if world.is_chain_fact(predicate.label) else "computed"
    if predicate.kind == ARRANGEMENT:
        return "arrangement"
    if predicate.kind != PAIR_STATE:
        return "numeric" if predicate.numeric else "boolean"
    label = predicate.label
    if world.is_same_literal(label) is not None:
        return "same"
    if world.signature(label)[1] == PLACE_SORT:
        return "location"
    return "pair"


_DRAWS_PER_PAIR = 60
_DRAWS = 300
_PATIENCE_PER_PAIR = 6
"""The draws of true items for the test sets of one level and change: at most 60 for each pair
of one set and 300 more, and no more than 6 for each pair and 300 more without a new pair."""

LEVEL_CHANGES = {
    CLASS: (PREDICATE, SUBJECT, QUANTIFIER, ROLE, PART_PROPERTY, PART_KIND),
    INSTANCE: (PREDICATE, SUBJECT, ROLE, PART_PROPERTY, PART_KIND),
    INSTANCE_COMPARISON: (PREDICATE, ROLE),
    EVENT: (PREDICATE, SUBJECT, ROLE, OBJECT),
    STATE: (
        PREDICATE,
        SUBJECT,
        ROLE,
        OBJECT,
        FRAME,
        PARAPHRASE,
        PARAPHRASE_UNSEEN,
        CHAIN_INFERENCE,
    ),
    STATE_COMPARISON: (ROLE,),
    ABLE_NOW: (PREDICATE, SUBJECT),
    CAUSAL_EFFECT: (PREDICATE, POLARITY, EVENT_SWAP, ROLE, CONDITION),
    CAUSAL_PRECONDITION: (PREDICATE, POLARITY, EVENT_SWAP, ROLE),
    PROFILE_LEVEL: (PREDICATE, FORM, NUMBER),
    LINK_LEVEL: (PREDICATE, SUBJECT, FORM),
}
"""The changes that can apply at each level: only a class-level proposition has a quantifier,
the ``able_now`` sets take a predicate swap and a subject swap, the state sets those and (stage
c4c) the role swap of a pair state on a pair fluent between entities that is not symmetric and
the object swap of a pair, location, or ``SAME`` state, the event sets the role swap of a
two-place event type and (stage c4c) the object swap of a place event type, the instance
comparison sets a predicate swap (the scalar) and a role swap (the arguments), the state
comparison set a role swap, and the causal sets the predicate, polarity, event, and role swaps,
with the condition change for the effect statements. Stage d8b adds the frame change of the
state sets (WM.80) and the number change of the profile sets (WM.90), stage d9a the
backward-paraphrase change of the state sets (WM.189), and its follow-up the unseen
backward-paraphrase change (WM.192)."""

SAYABLE_COUNTS = (
    Count(EXACT, 1),
    Count(AT_MOST, 1),
    Count(AT_LEAST, 1),
    Count(EXACT, 2),
    Count(AT_MOST, 2),
    Count(AT_LEAST, 2),
)
"""The counts that a one-partner profile statement, true or false, can carry (stage d8b): the
bounds the profiles guarantee, and the neighbors that the number change swaps in, as far as the
language's number words reach."""

INPUT_FIELDS = (
    "document",
    "tokens",
    "words",
    "text",
    "formal",
    "conceptual",
    "propositional",
    "tree",
    "logical_form",
    "referents",
    "events",
    "coreference",
    "distinguished",
    "readings",
)
"""The model-facing fields of a test item, in order."""


# ---------------------------------------------------------------------------------------------
# False propositions
# ---------------------------------------------------------------------------------------------


def candidates(
    facts: Facts,
    proposition: Proposition,
    change: str,
    instances: Sequence[str] | None = None,
    places: Sequence[str] | None = None,
) -> list[Proposition]:
    """Every proposition that differs from ``proposition`` by one change of the given kind,
    true or false, in a fixed order. ``instances`` are the instances that a subject swap, or an
    object swap of a pair between entities or of ``SAME``, can bring in: the referents of a
    document. Without them, a subject swap brings in any instance of the world, or, for an
    event, any participant of its scene. ``places`` are the places that an object swap of a
    location or of a place event can bring in (stage c4c): the places among a document's
    referents; without them, any place of the scene."""
    if change not in CHANGES:
        raise ValueError(f"unknown change {change!r}; the changes are {', '.join(CHANGES)}")
    predicate = proposition.predicate
    subject = proposition.subject
    truth = facts.truth

    def with_predicate(labels: Sequence[str]) -> list[Proposition]:
        return [
            dataclasses.replace(proposition, predicate=dataclasses.replace(predicate, label=label))
            for label in labels
            if label != predicate.label
        ]

    if isinstance(subject, EventTerm):
        return _causal_candidates(facts, proposition, change)
    if predicate.kind == LINK:
        return _link_candidates(facts, proposition, change)
    if isinstance(subject, PairTerm) or predicate.kind == PROFILE:
        return _profile_candidates(facts, proposition, change)
    world = facts.world

    def pool_of(instances: Sequence[str] | None) -> Sequence[str]:
        """The instances a subject or object swap can bring in: the referents given, or the
        participants of the proposition's scene, or every instance of the world."""
        if instances is not None:
            return instances
        if proposition.level == EVENT or proposition.timed:
            scene = truth.scenes.get(proposition.scene)
            return () if scene is None else scene.participants
        return truth.world.instances

    if change == CHAIN_INFERENCE:
        # the chain-inference set (stage d11a, WM.81): the chain reversed, or another referent
        # of the document as its end; the truth tests keep the false ones, judged against the
        # actual closure, so a referent on the chain gives no item
        if predicate.kind != COMPUTED_STATE or not world.is_chain_fact(predicate.label):
            return []
        assert isinstance(predicate.patient, str) and isinstance(subject, str)
        reversed_chain = dataclasses.replace(
            proposition,
            subject=predicate.patient,
            predicate=dataclasses.replace(predicate, patient=subject),
        )
        return [reversed_chain] + [
            dataclasses.replace(
                proposition, predicate=dataclasses.replace(predicate, patient=other)
            )
            for other in pool_of(instances)
            if other != predicate.patient and other != subject and not world.is_place(other)
        ]

    if change == OBJECT:
        # the second argument swapped (stage c4c, WM.56): another place of the scene for a
        # location state or an event of a place event type, another referent for a pair state
        # between entities or a SAME state; the kind of the second argument is kept
        if predicate.kind not in (*PREPOSITIONAL_STATE_KINDS, PLACE_EVENT) or not isinstance(
            predicate.patient, str
        ):
            return []
        if world.is_place(predicate.patient):
            scene = truth.scenes.get(proposition.scene)
            others: Sequence[str] = (
                places if places is not None else () if scene is None else (scene.places or ())
            )
        else:
            others = pool_of(instances)
        return [
            dataclasses.replace(
                proposition, predicate=dataclasses.replace(predicate, patient=other)
            )
            for other in others
            if other != predicate.patient and other != subject
        ]

    if change == PREDICATE:
        if predicate.kind == PART_PROPERTY_KIND:
            # another property of the same kind of part (stage d10): "short wings" for "long
            # wings"
            return with_predicate(_same_part_properties(facts, predicate.label))
        if predicate.kind == COUNT_KIND:
            # another number of the same kind of part (stage d10): "four legs" for "three legs"
            assert predicate.count is not None
            return [
                dataclasses.replace(
                    proposition, predicate=dataclasses.replace(predicate, count=Count(EXACT, n))
                )
                for n in facts.count_numbers
                if n != predicate.count.number
            ]
        if predicate.kind == PLACE_EVENT:
            return with_predicate(facts.place_verbs)  # another move or act (stage c4c)
        if predicate.kind == PLACE_RELATION:
            return []  # the one adjacency relation (stage d9b) has no other to swap with
        if predicate.kind == COMPUTED_STATE:
            # another computed fact with a preposition toward the same sort of second argument
            # (stage d9a): a fact toward places for a fact toward places, between entities for
            # one between entities; never a fact that can never hold (WM.92)
            sort = world.signature(predicate.label)[1]
            return with_predicate(
                [f for f in facts.state_computed_prepositions if world.signature(f)[1] == sort]
            )
        if predicate.kind == PAIR_STATE:
            # another pair fluent of the same kind (stage c4c): a location fluent, a pair fluent
            # between entities, or SAME; never a pair fluent that can never hold (Jon's ruling
            # 3 of WM.76), which no state item names, true or false
            label = predicate.label
            if world.is_same_literal(label) is not None:
                return with_predicate(facts.same_prepositions)
            if world.is_location_fluent(label):
                return with_predicate(facts.location_prepositions)
            return with_predicate(facts.state_pair_prepositions)
        if proposition.level in (EVENT, ABLE_NOW):
            # an event is a two-place event type with a patient, or a one-place one: the kind
            # is kept
            return with_predicate(facts.verbs if predicate.kind == VERB else facts.features[CAN])
        if predicate.kind == ARRANGEMENT:
            return with_predicate(facts.arrangement_facts)  # another arrangement noun
        if predicate.kind == STATE_KIND:
            if predicate.numeric:
                return with_predicate(facts.numeric_fluents)  # another numeric fluent
            return with_predicate(facts.fluents)
        # a predicate about places keeps to the places' words (stage c5b): another place
        # property or part, place patient capacity, place pole, place scalar, or category of
        # places
        if predicate.kind in (IS, HAS) and predicate.label in world.place_feature_kind:
            return with_predicate(facts.place_features[predicate.kind])
        if predicate.kind in FEATURE_KINDS:
            return with_predicate(facts.features[predicate.kind])
        if predicate.kind == PROJECTION:
            if predicate.label in world.place_patient_capacities:
                return with_predicate(facts.place_projections)
            return with_predicate(facts.projections)
        if predicate.kind == COMPARISON:
            if predicate.numeric:
                return with_predicate(facts.numeric_poles)  # another numeric pole
            if world.is_place_pole(predicate.label):
                return with_predicate(facts.place_poles)
            return with_predicate(facts.poles)
        if predicate.kind == COMPARATIVE:
            if predicate.numeric:
                return with_predicate(facts.numeric_fluents)
            if predicate.label in world.place_scalars:
                return with_predicate(facts.place_scalars)
            return with_predicate(facts.scalars)  # another scalar dimension
        if predicate.kind == VERB:
            return with_predicate(facts.verbs)
        level = facts.level_of(predicate.label)
        return with_predicate(
            [c for c in facts.categories_like(predicate.label) if facts.level_of(c) == level]
        )

    if change == SUBJECT:
        if predicate.kind == COMPARATIVE:
            return []  # a comparison fact takes the predicate and role swaps alone
        if isinstance(subject, CategoryTerm):
            if subject.category in (THING, SOMEPLACE):
                # a generic noun (a rule statement's, THING or, stage d8a, SOMEPLACE) has no
                # sibling to swap with
                return []
            # another category of the subject's own tree at its level: of entities, or (stage
            # c5b) of places
            level = facts.level_of(subject.category)
            return [
                dataclasses.replace(proposition, subject=dataclasses.replace(subject, category=c))
                for c in facts.categories_like(subject.category)
                if c != subject.category and facts.level_of(c) == level
            ]
        return [
            dataclasses.replace(proposition, subject=other)
            for other in pool_of(instances)
            if other != subject and other != predicate.patient
        ]

    if change == PART_PROPERTY:
        # the part-property change (stage d10): another property of the same kind of part
        if predicate.kind != PART_PROPERTY_KIND:
            return []
        return with_predicate(_same_part_properties(facts, predicate.label))

    if change == PART_KIND:
        # the kind-of-part change (stage d10): the same property, or the same number, of
        # another kind of part
        if predicate.kind == PART_PROPERTY_KIND:
            adjective = part_and_property(predicate.label)[1]
            return with_predicate(
                [f for f in facts.part_properties if part_and_property(f)[1] == adjective]
            )
        if predicate.kind == COUNT_KIND:
            return with_predicate(facts.counts)
        return []

    if change == QUANTIFIER:
        if proposition.level != CLASS or proposition.quantifier is None:
            return []
        options = QUANTIFIERS if proposition.polarity else (MOST, SOME)
        return [
            dataclasses.replace(proposition, quantifier=quantifier)
            for quantifier in options
            if quantifier != proposition.quantifier
        ]

    if change in (FRAME, PARAPHRASE, PARAPHRASE_UNSEEN):
        # the backward word with the forward fact's arguments (stage d8b, WM.80): the role
        # swap, said in the backward frame, of a pair state on a pair fluent with a backward
        # word; a location, SAME, and a symmetric pair fluent have no frame. The paraphrase
        # changes (stage d9a and its follow-up) are the same swap, said in the frame of their
        # true item
        if predicate.kind != PAIR_STATE or not _frame_swappable(facts, predicate):
            return []
    elif predicate.kind in PREPOSITIONAL_STATE_KINDS:
        # the arguments of a pair state exchanged (stage c4c): a pair fluent between entities
        # that is not symmetric; never SAME or a location, whose second argument is a place;
        # since stage d9a a computed state between entities whose fact is not symmetric
        if not _role_swappable(facts, predicate):
            return []
    elif predicate.kind not in (VERB, COMPARATIVE):
        return []
    swapped = dataclasses.replace(predicate, patient=subject)
    return [dataclasses.replace(proposition, subject=predicate.patient, predicate=swapped)]


def _document_states_pair(document: Document, subject: str, predicate: Predicate) -> bool:
    """Whether a document says, in some sentence's main clause, that the pair holds (the stage
    d9a follow-up, WM.192): a state or a change with the pair state's label and arguments and
    the polarity true, at any time point, in either frame (the proposition is the forward fact
    whatever the frame)."""
    return any(
        s.proposition.level in (STATE, CHANGE)
        and s.proposition.polarity
        and s.proposition.subject == subject
        and s.proposition.predicate.kind == predicate.kind
        and s.proposition.predicate.label == predicate.label
        and s.proposition.predicate.patient == predicate.patient
        for s in document.sentences
    )


def _frame_swappable(facts: Facts, predicate: Predicate) -> bool:
    """Whether a pair state has a frame (stage d8b, WM.80): its pair fluent is between entities,
    is not symmetric, and has a backward word. A computed state (stage d9a) has none."""
    return (
        predicate.kind == PAIR_STATE
        and _role_swappable(facts, predicate)
        and predicate.label in facts.backward_prepositions
    )


def _role_swappable(facts: Facts, predicate: Predicate) -> bool:
    """Whether a pair state's arguments can be exchanged for a false item (stage c4c): its label
    is a pair fluent between entities that is not symmetric (a symmetric pair holds both ways, a
    location's second argument is a place, and SAME is symmetric by its meaning); or (stage
    d9a) a computed fact between entities whose declared symmetry is not symmetric."""
    world = facts.world
    label = predicate.label
    signature = world.signature(label)
    # the two arguments are of one sort (never a location, whose second argument is a place),
    # and the declared profile is not symmetric (never SAME, declared symmetric: stage d1)
    return signature[0] == signature[1] and not world.symmetric(label)


def _causal_candidates(facts: Facts, proposition: Proposition, change: str) -> list[Proposition]:
    """The candidates of a causal statement: another base fluent with a word (``predicate``; for
    a numeric statement, another numeric fluent with words), the opposite value or, for a
    numeric statement, the other direction (``polarity``), another event type or category at
    the same level with a word (``event``), the other role of a two-place event type
    (``role``), or the statement without its condition (``condition``, stage b3b)."""
    subject, predicate = proposition.subject, proposition.predicate
    assert isinstance(subject, EventTerm)
    world = facts.world
    if change == PREDICATE:
        if predicate.pair_literal:
            # a pair literal keeps its kind (stage c5b): another pair fluent with a
            # preposition, another SAME preposition, SOME of another pair fluent between
            # entities, or SOMEOF of another with a backward word; the truth tests drop a pair
            # fluent the event type cannot have
            if is_same_label(predicate.label):
                fluents: Sequence[str] = facts.same_prepositions
            elif is_computed_pair_label(predicate.label):
                # a computed literal (stage d9b) swaps with another computed fact with a
                # preposition whose second argument has the same sort, so that both items read
                # the same role
                second = world.signature(predicate.label)[1]
                fluents = tuple(
                    f for f in facts.computed_prepositions if world.signature(f)[1] == second
                )
            elif is_some_label(predicate.label):
                fluents = tuple(f"{SOME_PREFIX}{f}" for f in facts.entity_pair_prepositions)
            elif is_someof_label(predicate.label):
                # SOMEOF of another pair fluent with a backward word (stage d8b, WM.80)
                fluents = tuple(f"{SOMEOF_PREFIX}{f}" for f in facts.backward_prepositions)
            elif is_with_label(predicate.label):
                # a form-2 literal (stage d11a, WM.213) swaps with another statable form-2
                # fact of the same direction and notation (a property for a property, a part
                # for a part), so that both items read the same frame and are written alike
                backward = with_parts(predicate.label)[1]
                fluents = tuple(
                    f
                    for f in facts.with_statable
                    if with_parts(f)[1] == backward and notation(f) == notation(predicate.label)
                )
            else:
                fluents = facts.pair_prepositions
        else:
            fluents = facts.numeric_fluents if predicate.numeric else facts.base_fluents
        return [
            dataclasses.replace(proposition, predicate=dataclasses.replace(predicate, label=f))
            for f in fluents
            if f != predicate.label
        ]
    if change == POLARITY:
        if predicate.direction is not None:
            other = LOWERS if predicate.direction == RAISES else RAISES
            flipped = dataclasses.replace(predicate, direction=other)
        else:
            flipped = dataclasses.replace(predicate, value=not predicate.value)
        return [dataclasses.replace(proposition, predicate=flipped)]
    if change == CONDITION:
        if not subject.condition:
            return []
        return [dataclasses.replace(proposition, subject=subject.unconditional)]
    if change == EVENT_SWAP:
        if subject.place_event(world):
            # another place event type with a verb (stage c5b): the place event types are flat
            return [
                dataclasses.replace(proposition, subject=dataclasses.replace(subject, event_type=e))
                for e in facts.place_verbs
                if e != subject.event_type
            ]
        info = world.event_types[subject.event_type]
        return [
            dataclasses.replace(proposition, subject=dataclasses.replace(subject, event_type=e))
            for e in facts.event_type_labels
            if e != subject.event_type
            and world.event_types[e].arity == info.arity
            and world.event_types[e].level == info.level
        ]
    if change == ROLE:
        if subject.place_event(world):
            return []  # a statement about a place event type is about its agent alone
        if world.event_types[subject.event_type].arity < 2:
            return []
        if facts.mirror(PATIENT, predicate.label):
            # a pair on a symmetric pair fluent, or SAME (stage c5b, WM.41 and WM.75): the
            # statement about the other role is the mirror, which the symmetric meaning makes
            # true, so the role swap gives no item
            return []
        other = PATIENT if subject.role == AGENT else AGENT
        swapped = dataclasses.replace(subject, role=other)
        if not realizable_condition(swapped):
            return []  # the condition has no place in a statement about the other role
        return [dataclasses.replace(proposition, subject=swapped)]
    return []


def _profile_candidates(facts: Facts, proposition: Proposition, change: str) -> list[Proposition]:
    """The candidates of a profile statement (stage c5b): the same form about another pair
    fluent between entities with a preposition (``predicate``), or the other form about the
    same pair fluent (``form``). A one-partner statement (stage d8b, WM.90) takes the same count
    about another pair fluent of the same kind, a location fluent's partners among the
    location fluents and an entity pair fluent's among the entity pair fluents with a backward
    word for the backward form (``predicate``), or another count that the language can say
    about the same pair fluent (``number``); its form has no other."""
    predicate = proposition.predicate
    if predicate.counted_profile:
        if change == PREDICATE:
            if facts.world.is_location_fluent(predicate.label):
                fluents: Sequence[str] = facts.location_prepositions
            elif predicate.form == BACKWARD_PARTNERS:
                fluents = tuple(
                    f for f in facts.backward_prepositions if not facts.world.symmetric(f)
                )
            else:
                fluents = facts.entity_pair_prepositions
            return [
                dataclasses.replace(proposition, predicate=dataclasses.replace(predicate, label=f))
                for f in fluents
                if f != predicate.label
            ]
        if change == NUMBER:
            return [
                dataclasses.replace(proposition, predicate=dataclasses.replace(predicate, count=c))
                for c in SAYABLE_COUNTS
                if c != predicate.count
                and all(label in facts.named for label in count_word_concepts(c))
            ]
        return []
    if change == NUMBER:
        return []
    if change == PREDICATE:
        # another pair fluent between entities, or, for a chain fact's statement (stage d11a),
        # another chain fact, so that the two items are written alike; the truth tests keep
        # the false ones
        chain = facts.world.is_chain_fact(predicate.label)
        pool = facts.chain_prepositions if chain else facts.entity_pair_prepositions
        return [
            dataclasses.replace(
                proposition,
                subject=PairTerm(fluent),
                predicate=dataclasses.replace(predicate, label=fluent),
            )
            for fluent in pool
            if fluent != predicate.label
        ]
    if change == FORM:
        other = ASYMMETRIC if predicate.form == SYMMETRIC else SYMMETRIC
        return [
            dataclasses.replace(proposition, predicate=dataclasses.replace(predicate, form=other))
        ]
    return []


def _link_candidates(facts: Facts, proposition: Proposition, change: str) -> list[Proposition]:
    """The candidates of a link statement (stage d9b): another symbol with a word as the
    predicate (``predicate``), another pair fluent between entities with a preposition as the
    subject (``subject``), or the other kind of link, the polarity flipped (``form``)."""
    subject, predicate = proposition.subject, proposition.predicate
    assert isinstance(subject, PairTerm)
    if change == PREDICATE:
        # another symbol of the same notation (a pair fluent, SAME, or a computed fact), so
        # that the two items of a pair are written alike
        return [
            dataclasses.replace(proposition, predicate=dataclasses.replace(predicate, label=label))
            for label in facts.link_symbols
            if label != predicate.label
            and label != subject.pair_fluent
            and notation(label) == notation(predicate.label)
        ]
    if change == SUBJECT:
        return [
            dataclasses.replace(proposition, subject=PairTerm(fluent, FIRST_ARGUMENT))
            for fluent in facts.entity_pair_prepositions
            if fluent != subject.pair_fluent and fluent != predicate.label
        ]
    if change == FORM:
        return [dataclasses.replace(proposition, polarity=not proposition.polarity)]
    return []


def falsify(
    facts: Facts,
    proposition: Proposition,
    change: str,
    rng: np.random.Generator,
    *,
    instances: Sequence[str] | None = None,
    places: Sequence[str] | None = None,
    accept: Callable[[Proposition], bool] | None = None,
) -> Proposition | None:
    """A false proposition made from a true one by one minimal change, drawn at random from the
    changes that give a false, expressible, non-vacuous proposition that the language can state.
    None when there is none. The false item carries the grounding that shows it false. A false
    event names no event. ``instances`` limits a subject swap and ``places`` an object swap of a
    place (see :func:`candidates`), and ``accept`` is one more condition on the false item."""
    options = candidates(facts, proposition, change, instances, places)
    for index in rng.permutation(len(options)):
        candidate = _valid_false(facts, options[int(index)])
        if candidate is not None and (accept is None or accept(candidate)):
            return candidate
    return None


def false_items(facts: Facts, proposition: Proposition, change: str) -> list[Proposition]:
    """Every false proposition that one change of a true one gives, in the order of
    :func:`candidates`: the candidates that are expressible, that the language can state, and
    that the truth tests judge false, each with the grounding that shows it false. The causal
    sets pair a true statement with every one of them."""
    valid = (_valid_false(facts, option) for option in candidates(facts, proposition, change))
    return [candidate for candidate in valid if candidate is not None]


def _valid_false(facts: Facts, option: Proposition) -> Proposition | None:
    """``option`` as a false item, with its grounding, or None when the language cannot express
    or state it, or the truth tests do not judge it false."""
    candidate = dataclasses.replace(option, grounding=None, id=None, rule=None, event=None)
    if not facts.expressible(candidate):
        return None
    if candidate.level == CLASS and not facts.truth.statable(candidate):
        return None
    if facts.truth.empty(candidate):
        # a false item whose falsity follows from the reachability analysis alone (stage d8a,
        # WM.92) teaches nothing about the documents
        return None
    evaluation = facts.truth.evaluate(candidate)
    if not evaluation.valid or evaluation.true:
        return None
    return dataclasses.replace(candidate, grounding=evaluation.grounding)


def changes_for(proposition: Proposition, facts: Facts | None = None) -> tuple[str, ...]:
    """The kinds of change that can apply to a proposition at all. ``facts`` tells whether a
    pair state's arguments can be exchanged (stage c4c); without it a pair state takes no role
    swap."""
    if proposition.predicate.kind == LINK:
        return (PREDICATE, SUBJECT, FORM)  # a link statement (stage d9b)
    if isinstance(proposition.subject, PairTerm):
        return (PREDICATE, FORM)
    if proposition.predicate.kind == PLACE_EVENT and proposition.level == CLASS:
        # a relation fact about a place event type (stage c5b): a place is never an agent, so
        # it takes no role swap
        return (PREDICATE, SUBJECT, QUANTIFIER)
    if proposition.predicate.kind == PLACE_EVENT:
        return (PREDICATE, SUBJECT, OBJECT)
    if proposition.predicate.kind in PREPOSITIONAL_STATE_KINDS:
        changes = [PREDICATE, SUBJECT]
        if facts is not None and _role_swappable(facts, proposition.predicate):
            changes.append(ROLE)
        return (*changes, OBJECT)
    if isinstance(proposition.subject, EventTerm):
        if facts is None:
            raise ValueError("the changes of a causal statement need the facts (the world)")
        changes = [PREDICATE, POLARITY, EVENT_SWAP]
        if facts.world.event_kind(proposition.subject.event_type) == VERB:
            # a role swap needs two participants of one sort (stage d1): never a one-place
            # event type, and never a place event type, whose patient is a place
            changes.append(ROLE)
        if proposition.subject.condition:
            changes.append(CONDITION)
        return tuple(changes)
    if proposition.predicate.kind == COMPARATIVE:
        return (PREDICATE, ROLE)
    if proposition.predicate.kind in PART_KINDS:
        # a part property or a count (stage d10): the property or the number swapped (the
        # predicate change), the subject, the quantifier at the class level, the property
        # again as its own change, and the kind of part
        changes = [PREDICATE, SUBJECT]
        if proposition.level == CLASS:
            changes.append(QUANTIFIER)
        if proposition.predicate.kind == PART_PROPERTY_KIND:
            changes.append(PART_PROPERTY)
        return (*changes, PART_KIND)
    changes = [PREDICATE, SUBJECT]
    if proposition.level == CLASS:
        changes.append(QUANTIFIER)
    if proposition.predicate.kind == VERB:
        changes.append(ROLE)
    return tuple(changes)


def law_like(truth: Truth, proposition: Proposition) -> bool:
    """Whether a false class-level proposition is law-like (CG.59): its quantifier is
    ``nec_all`` or ``nec_no``, and its extensional twin (``all`` or ``no``) is true. Every
    member of its subject set has the value it claims, but nothing fixes that value."""
    if proposition.level != CLASS or proposition.quantifier not in NEC_QUANTIFIERS:
        return False
    twin = dataclasses.replace(
        proposition, quantifier=COUNTERPART_EXTENSIONAL[proposition.quantifier]
    )
    evaluation = truth.evaluate(twin)
    return evaluation.valid and evaluation.true


COUNTERPART_EXTENSIONAL = {"nec_all": "all", "nec_no": "no"}


def _can_be_law_like(truth: Truth, true: Proposition, change: str) -> bool:
    """Whether a change of a true proposition could give a law-like false one: the false item
    takes a ``nec`` quantifier. Only a quantifier swap changes the quantifier, and only a
    one-place predicate takes ``nec``."""
    if true.predicate.kind not in NEC_KINDS or change == ROLE:
        return False
    if change == QUANTIFIER:
        return True
    return true.quantifier in NEC_QUANTIFIERS


def happened(truth: Truth, scenes: Sequence[History], proposition: Proposition) -> bool:
    """Whether some event of the given scenes has an event-level proposition's event type,
    agent, and patient, whatever the aspect. A category names every event type below it."""
    predicate = proposition.predicate
    return any(
        event.agent == proposition.subject
        and event.patient == predicate.patient
        and predicate.label in truth.verb_names(event.type)
        for scene in scenes
        for event in truth.events_of(scene.label)
    )


# ---------------------------------------------------------------------------------------------
# What the documents state
# ---------------------------------------------------------------------------------------------


def stated_propositions(
    documents: Sequence[Document], descriptions: bool = True
) -> set[Proposition]:
    """Every proposition that the documents state, for the ``seen`` mark of a test item:

    - the proposition of every main clause;
    - in a sentence about instances, the proposition of every relative clause, and what every
      noun phrase says of its referent: its noun (membership), and its modifiers.

    With ``descriptions`` false (``test_sets.seen.descriptions``), a description counts for
    nothing: a definite mention's noun, modifiers, and relative clause identify the referent
    and assert nothing (CG.63), so only the indefinite mentions' nouns and modifiers, their
    relative clauses, and the main clauses count. An event-level proposition is kept without
    its event label, as a test item writes it, and without its aspect, which is the report's
    choice. The restriction of a class-level subject asserts nothing, and adds nothing here."""
    stated: set[Proposition] = set()

    def add(proposition: Proposition) -> None:
        if proposition.level == EVENT:
            proposition = dataclasses.replace(proposition, event=None, aspect=SIMPLE)
        stated.add(proposition)

    def counts(phrase: NounPhrase) -> bool:
        return descriptions or not is_descriptive(phrase)

    for document in documents:
        for sentence in document.sentences:
            add(sentence.proposition)
            if sentence.proposition.level == CLASS:
                continue
            for phrase, proposition in phrase_clause_propositions(sentence.plan):
                if counts(phrase):
                    add(proposition)
            for phrase in sentence.plan.noun_phrases():
                if phrase.noun is None or not counts(phrase):
                    continue
                # a mention of a place (stage c4b) states its category and its place features
                # the same way; no test item of this stage names a place, so the entries are
                # never looked up
                instance = phrase.referent
                add(Proposition(INSTANCE, instance, Predicate(MEMBER, phrase.noun)))
                for literal in phrase.restriction:
                    if literal.pole:
                        predicate = Predicate(COMPARISON, literal.feature, comparison=phrase.noun)
                        add(Proposition(INSTANCE, instance, predicate))
                    elif literal.counted:
                        # a counted with-phrase (stage d10): the exact count states the count
                        # fact; "at least" and "at most" state no item's fact
                        assert literal.count is not None
                        if literal.count.operator == EXACT:
                            predicate = Predicate(COUNT_KIND, literal.feature, count=literal.count)
                            add(Proposition(INSTANCE, instance, predicate))
                    elif is_part_property(literal.feature):
                        # a part property in a with-phrase (stage d10), always positive
                        add(
                            Proposition(
                                INSTANCE, instance, Predicate(PART_PROPERTY_KIND, literal.feature)
                            )
                        )
                    else:
                        kind = IS if is_property_feature(literal.feature) else HAS
                        predicate = Predicate(kind, literal.feature)
                        add(Proposition(INSTANCE, instance, predicate, literal.positive))
    return stated


def stated_combinations(documents: Sequence[Document]) -> set[tuple[str, str | int]]:
    """Every combination of a kind of part with a part property, or with an exact number, that
    the documents state (stage d10, ``WORLD_PHASE_D.md``, "Test sets"): in a main clause ("owls
    have long wings", "the dog had three legs") or in a with-phrase of any noun phrase ("the owl
    with long wings", "things with three legs"), at either level. A test item about a part
    carries ``combination_seen``: whether its own combination is among them."""
    found: set[tuple[str, str | int]] = set()
    for document in documents:
        for sentence in document.sentences:
            predicate = sentence.proposition.predicate
            if predicate.kind in PART_KINDS:
                found.add(_combination(predicate))
            for phrase in sentence.plan.noun_phrases():
                for literal in phrase.restriction:
                    combination = _literal_combination(literal)
                    if combination is not None:
                        found.add(combination)
    return found


def _combination(predicate: Predicate) -> tuple[str, str | int]:
    """A part predicate's kind of part with its property, or with its number."""
    if predicate.kind == COUNT_KIND:
        assert predicate.count is not None
        return (part_of_count(predicate.label), predicate.count.number)
    part, adjective = part_and_property(predicate.label)
    return (part, adjective)


def _literal_combination(literal: Literal) -> tuple[str, str | int] | None:
    """A with-phrase's kind of part with its property or its exact number, or None."""
    if literal.counted:
        assert literal.count is not None
        if literal.count.operator != EXACT:
            return None
        return (part_of_count(literal.feature), literal.count.number)
    if is_part_property(literal.feature):
        part, adjective = part_and_property(literal.feature)
        return (part, adjective)
    return None


def _same_part_properties(facts: Facts, label: str) -> list[str]:
    """The part properties of the kind of part a part property is about (stage d10), its own
    among them, in the world's order."""
    part = part_and_property(label)[0]
    return [f for f in facts.part_properties if part_and_property(f)[0] == part]


def phrase_clause_propositions(plan: SentencePlan) -> list[tuple[NounPhrase, Proposition]]:
    """The proposition of every relative clause of a plan, each with the noun phrase whose
    clause it is: :func:`clause_propositions` with the heads, in the same order."""
    propositions = clause_propositions(plan)
    heads: list[NounPhrase] = []

    def visit(phrase: NounPhrase | None) -> None:
        if phrase is None or phrase.clause is None:
            return
        clause = phrase.clause
        if clause.agent is not None:
            heads.append(phrase)
            visit(clause.agent)
            return
        for predication in clause.predications:
            if predication.kind != COMPARISON:
                heads.append(phrase)
            visit(predication.object)

    visit(plan.subject)
    visit(plan.predication.object)
    return list(zip(heads, propositions, strict=True))


# ---------------------------------------------------------------------------------------------
# The format of an item
# ---------------------------------------------------------------------------------------------

_FREE_TEXT = ("formal", "conceptual", "propositional", "text")
"""Fields whose text is made from other fields of the item (the tokens, the logical form), so
their notation follows from those fields."""
_OPTIONAL = "clauses"
"""The field that the logical form leaves out when it is empty."""
_OPTIONAL_KEYS = (_OPTIONAL, "z", "condition")
"""The fields that a logical form holds only when there is something to hold: the relative
clauses of a term or a mention, the threshold ``z`` of a form with a pole adjective (a
mention's modifier can be a pole in one item of a pair and not in the other), and the
``condition`` of a conditional causal statement (stage b3b), which the condition change drops."""
_CONDITION_LABEL = ".condition[].label"
"""The label of a condition literal, a static feature or a Boolean fluent by the world's design:
the literals of one condition are not in one notation."""
_CONDITION = ".condition"
"""The condition of a conditional causal statement, whose literals are not of one shape either:
a numeric pole literal records its ``cut`` (WM.35), and a feature or fluent literal does not.
The two items of a pair must hold literals of the same shapes."""
_INDICES = re.compile(r"\d+(\.\d+)*")
_EVENT_LABEL = re.compile(r"\bSCENE\.\d+\.EVENTINSTANCE\.\d+\b")
_SCENE_LABEL = re.compile(r"SCENE\.\d+")


def notation(value: str) -> str | None:
    """The notation of a label: the label with its indices taken out, so that ``CATEGORY.1.3``
    and ``CATEGORY.1.3.2`` are written alike. A scene (``SCENE.8``) and an event
    (``SCENE.8.EVENTINSTANCE.5``) are not written alike. None for a word without an index, which
    is a value and not a notation."""
    if not any(character.isdigit() for character in value):
        return None
    if is_computed_pair_label(value):
        # a computed fact's label names its form and its relation (stage d9a), which are its
        # content, as a pole's side is: every computed fact is written alike
        return "COMPUTED.PAIRFL.#"
    return re.sub(r"\.(HIGH|LOW)$", ".POLE", _INDICES.sub("#", value))


def _count(value: Any, key: str) -> int:
    """How many times a field appears in a JSON value, at any depth."""
    if isinstance(value, dict):
        return sum((k == key) + _count(v, key) for k, v in value.items())
    if isinstance(value, list):
        return sum(_count(v, key) for v in value)
    return 0


def format_differences(a: Any, b: Any, path: str = "input") -> list[str]:
    """The differences of format between the model-facing fields of two test items: a field that
    one has and the other lacks, a field that is null in one only, a value of another type, or a
    label in another notation. Lists can differ in length, and the words of a rendering can
    differ: only their fields and types are compared. An empty list means the same format."""
    if isinstance(a, dict) and isinstance(b, dict):
        # a category term leaves ``clauses`` out when it has none, and a role swap moves the
        # clause with its category: the two forms must hold as many, wherever they stand
        fields_a = [key for key in a if key not in _OPTIONAL_KEYS]
        fields_b = [key for key in b if key not in _OPTIONAL_KEYS]
        if fields_a != fields_b:
            return [f"{path}: the fields {list(a)} and {list(b)} differ"]
        found: list[str] = []
        if path.endswith(".logical_form") and _count(a, _OPTIONAL) != _count(b, _OPTIONAL):
            found.append(f"{path}: the forms do not hold as many relative clauses")
        for key in a:
            if key == "tree" or (key in _FREE_TEXT and type(a[key]) is type(b[key])):
                continue
            if key in _OPTIONAL_KEYS and key not in b:
                continue
            found += format_differences(a[key], b[key], f"{path}.{key}")
        return found
    if type(a) is not type(b):
        return [f"{path}: {a!r} and {b!r} are not of one type"]
    if isinstance(a, list) and path.endswith(_CONDITION):
        # the literals of a condition mix features, fluents, and numeric poles by the world's
        # design: the two items hold literals of the same shapes, whatever their order
        shapes_a = sorted(tuple(sorted(x)) for x in a if isinstance(x, dict))
        shapes_b = sorted(tuple(sorted(x)) for x in b if isinstance(x, dict))
        if shapes_a != shapes_b:
            return [f"{path}: the condition literals {a!r} and {b!r} are not of one shape"]
        return []
    if isinstance(a, list):
        found = []
        if len(a) == len(b):
            # two lists of one length are compared entry by entry (stage c4c): the referents of
            # a location or place event item name an entity and then a place, and the two
            # items of a pair must name the same kinds in the same positions
            for x, y in zip(a, b, strict=True):
                if isinstance(x, dict) and isinstance(y, dict):
                    found += format_differences(x, y, f"{path}[]")
                elif (x is None) != (y is None) or type(x) is not type(y):
                    found.append(f"{path}: {x!r} and {y!r} are not of one type")
            return found
        entries = [x for x in a + b if isinstance(x, dict)]
        for entry in entries[1:]:
            found += format_differences(entries[0], entry, f"{path}[]")
        return found
    if isinstance(a, str) and notation(a) != notation(b) and not path.endswith(_CONDITION_LABEL):
        return [f"{path}: {a!r} and {b!r} are not in one notation"]
    return []


def input_problems(item: dict[str, Any]) -> list[str]:
    """What is wrong with the model-facing fields of one test item, true or false: a missing or
    extra field, an event named by its label, or a part of the answer in the logical form. An
    empty list means nothing is wrong."""
    problems: list[str] = []
    if list(item) != list(INPUT_FIELDS):
        problems.append(f"the fields are {list(item)}, not {list(INPUT_FIELDS)}")
        return problems
    form = item["logical_form"]
    for key in ("id", "grounding", "rule", "causal"):
        if key in form:
            problems.append(f"the logical form holds {key!r}, which is metadata")
    if _EVENT_LABEL.search(item["propositional"]) or _EVENT_LABEL.search(str(form)):
        problems.append("the item names an event: a test item names only its scene")
    if form["level"] == EVENT:
        if form["event"] is not None:
            problems.append("the logical form names an event")
        if f"EVENT({form['scene']}, " not in item["propositional"]:
            problems.append("the propositional rendering does not name the scene")
    elif form["level"] in TIMED_LEVELS:
        operator = TIMED_OPERATORS[form["level"]]
        if f"{operator}({form['scene']}, {form['time']}, " not in item["propositional"]:
            problems.append("the propositional rendering does not name the scene and the time")
    for label in item["events"]:
        if label is not None and not (is_scene_label(label) or is_time_key(label)):
            problems.append(
                f"the verb phrase names {label!r}, which is not a scene or a time point"
            )
    if (item["document"] is None) != (form["level"] == CLASS):
        problems.append("an instance-level or event-level item, and no other, names a document")
    return problems


# ---------------------------------------------------------------------------------------------
# Test sets
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Item:
    """One test item."""

    input: dict[str, Any]
    """The model-facing fields: the document that the item continues (null at the class level),
    and the sentence as ``documents.jsonl`` holds one, with its renderings, its tree, and its
    logical form, without its label."""
    meta: dict[str, Any]
    """The answer and the bookkeeping: the set, the pair, the truth label, the grounding, and
    the marks."""
    proposition: Proposition

    @property
    def truth(self) -> bool:
        return self.meta["truth"]

    def to_json(self) -> dict[str, Any]:
        return {"input": self.input, "meta": self.meta}


@dataclass(frozen=True)
class ItemSet:
    """One test set: matched pairs, each a true item and the false item made from it."""

    name: str
    level: str
    change: str
    kind: str
    """``lawlike``, ``possible``, ``impossible``, or empty for an ordinary set."""
    pairs: tuple[tuple[Item, Item], ...]

    @property
    def items(self) -> tuple[Item, ...]:
        """The items in file order: each true item, then its false item."""
        return tuple(item for pair in self.pairs for item in pair)

    def stats(self, world: World) -> dict[str, Any]:
        """The set's figures for ``stats.yaml``; ``world`` tells a state item's kind by the
        sorts (stage d1)."""
        seen = sum(true.meta["seen"] for true, _ in self.pairs)
        record = {
            "pairs": len(self.pairs),
            "true_items_seen": seen,
            "true_items_seen_share": round(seen / len(self.pairs), 6) if self.pairs else None,
        }
        if self.level == STATE:
            changed = sum(item.meta["changed"] for item in self.items)
            record["items_changed"] = changed
            record["items_changed_share"] = (
                round(changed / len(self.items), 6) if self.items else None
            )
            by_item = Counter(true.meta["changed_item"] or NEITHER_ITEM for true, _ in self.pairs)
            record["pairs_by_changed_item"] = {kind: by_item[kind] for kind in CHANGED_ITEMS}
            # the pairs by the kind of their true item (stage c4c): a Boolean fluent, a numeric
            # pole, a pair between entities, a location, or SAME
            by_kind = Counter(item_kind(world, true.proposition) for true, _ in self.pairs)
            record["pairs_by_item_kind"] = {kind: by_kind[kind] for kind in ITEM_KINDS}
            # the items whose subject was carried before the time point (stage d9a)
            record["items_carried"] = sum(bool(item.meta.get("carried")) for item in self.items)
        if self.level in (EVENT, ABLE_NOW):
            record["place_event_pairs"] = sum(
                true.proposition.predicate.kind == PLACE_EVENT for true, _ in self.pairs
            )
        if self.level in (CLASS, INSTANCE):
            # the pairs about a part property or a count (stage d10), and the items among them
            # whose combination of a kind of part and a property or a number the documents
            # stated
            part_items = [item for item in self.items if "combination_seen" in item.meta]
            record["part_pairs"] = len(part_items) // 2
            record["part_items_combination_seen"] = sum(
                item.meta["combination_seen"] for item in part_items
            )
        if self.level in CAUSAL_LEVELS or self.level in (PROFILE_LEVEL, LINK_LEVEL):
            record["true_statements"] = len({true.meta["statement"] for true, _ in self.pairs})
        return record


def set_names(changes: Sequence[str]) -> tuple[tuple[str, str, str, str], ...]:
    """The test sets of a run, as ``(name, level, change, kind)``, in file order."""
    names: list[tuple[str, str, str, str]] = []
    for level in ITEM_LEVELS:
        for change in changes:
            if change not in LEVEL_CHANGES[level]:
                continue
            for kind in _kinds(level, change):
                names.append((_set_name(level, change, kind), level, change, kind))
    return tuple(names)


def _kinds(level: str, change: str) -> tuple[str, ...]:
    if level == CLASS:
        # a role swap is about a verb, which is never judged by the fixed test
        return (_ORDINARY,) if change == ROLE else (_ORDINARY, LAWLIKE)
    if level == EVENT:
        return (POSSIBLE, BLOCKED, IMPOSSIBLE)
    if level == STATE:
        return (CHANGED, UNCHANGED)
    if level == ABLE_NOW:
        return (BLOCKED, IMPOSSIBLE)
    if level in CAUSAL_LEVELS:
        # a polarity swap is never observed: the true entry guarantees the opposite value (for
        # a numeric statement, the event's own recorded change has the effect's sign)
        return (_ORDINARY,) if change == POLARITY else (_ORDINARY, LAWLIKE)
    if level == PROFILE_LEVEL:
        # the other form is never observed (stage c5b): a pair of a symmetric pair fluent holds
        # both ways, and a pair of an asymmetric one never does, and the mark needs a pair
        return (_ORDINARY,) if change == FORM else (_ORDINARY, LAWLIKE)
    if level == LINK_LEVEL:
        # the other kind of link is never observed (stage d9b): where a pair of the first
        # symbol holds, the second holds (an inclusion) or does not (an exclusion), and the
        # mark needs a pair
        return (_ORDINARY,) if change == FORM else (_ORDINARY, LAWLIKE)
    return (_ORDINARY,)


def _set_name(level: str, change: str, kind: str) -> str:
    return f"{level}_{change}_{kind}" if kind else f"{level}_{change}"


def _stratified(
    rng: np.random.Generator, pairs: Sequence[tuple[Proposition, Proposition]], size: int
) -> list[int]:
    """The indices of ``size`` pairs drawn round-robin over their true statements: each
    statement's pairs in a uniform random order from ``rng`` (one permutation per statement, in
    the order the statements first appear), then one pair from each statement in turn until the
    draw is full. Every statement appears before any appears twice. The indices come back
    sorted, so the kept pairs stay in enumeration order."""
    by_statement: dict[Proposition, list[int]] = {}
    for index, (true, _) in enumerate(pairs):
        by_statement.setdefault(true, []).append(index)
    queues = [
        [indices[int(i)] for i in rng.permutation(len(indices))]
        for indices in by_statement.values()
    ]
    kept: list[int] = []
    while len(kept) < size and any(queues):
        for queue in queues:
            if len(kept) >= size:
                break
            if queue:
                kept.append(queue.pop(0))
    return sorted(kept)


class TestSetBuilder:
    """The test sets of one corpus, made after its documents."""

    __test__ = False  # not a pytest class, whatever its name

    def __init__(self, planner: Planner, documents: Sequence[Document]) -> None:
        self.planner = planner
        self.config = planner.config
        self.facts = planner.facts
        self.truth = planner.truth
        self.streams = planner.streams
        self.size = planner.config.test_sets.size
        self.stated = stated_propositions(documents, self.config.test_sets.seen_descriptions)
        # the combinations of a kind of part with a property or a number the documents state
        # (stage d10), for the combination_seen mark of the part items
        self.combinations = stated_combinations(documents)
        # the subjects of the items are the entities among a document's referents; a place is
        # the second argument of a location or a place event item (stage c4c)
        self.narratives = [d for d in documents if d.scenes and self.entity_referents(d)]
        self._events: dict[str, SceneEvent] = {
            event.label: event
            for d in documents
            for scene in d.scenes
            for event in self.truth.events_of(scene.label)
        }
        self._reports: dict[str, tuple[str, ...]] = {}
        for document in self.narratives:
            # the events the document reports, in a main clause or a relative clause, the moves
            # and the acts at a place among them (stage c4c)
            labels = dict.fromkeys(
                label
                for sentence in document.sentences
                for label in sentence.sentence.event_labels
                if label is not None and is_event_label(label)
            )
            self._reports[document.label] = tuple(labels)
        self.reporting = [d for d in self.narratives if self._reports[d.label]]
        self.situational = [d for d in self.narratives if d.type == SITUATIONAL]
        self._tense = self.config.propositions.event_tense
        self._paraphrased: dict[tuple[str, Proposition], tuple[str, str]] = {}
        self._chain_lengths: dict[tuple[str, Proposition], int] = {}
        """The number of stated pairs each chain-inference item joins (stage d11a)."""
        """For each true item of the paraphrase sets (stage d9a), by its document and
        proposition: the label and the frame of the document's sentence that stated it."""

    def entity_referents(self, document: Document) -> tuple[str, ...]:
        """The referents of a document that are entities, in the order of first mention: what
        an item is about, and what a subject swap can bring in (a place referent is the second
        argument of a location or a place event item, stage c4c, never the subject)."""
        world = self.planner.world
        return tuple(r for r in document.referents.values() if not world.is_place(r))

    def places_of(self, document: Document) -> tuple[str, ...]:
        """The places among a document's referents (stage c4c), in the order of first mention:
        the second arguments of its location and place event items, and what an object swap can
        bring in. An item is a continuation of its document, so it mentions a place the document
        mentioned, with ``the``, as it mentions an entity the document mentioned."""
        world = self.planner.world
        return tuple(r for r in document.referents.values() if world.is_place(r))

    # The sets --------------------------------------------------------------------------------

    def build(self) -> list[ItemSet]:
        """Every test set of the run, in file order."""
        sets: list[ItemSet] = []
        for level in ITEM_LEVELS:
            for change in self.config.test_sets.changes:
                if change in LEVEL_CHANGES[level]:
                    sets += self._group(level, change)
        return sets

    def _group(self, level: str, change: str) -> list[ItemSet]:
        """The test sets of one level and one change. True items are drawn until every set has
        ``test_sets.size`` pairs, or the draws run out. A true item is used once. The causal
        sets are enumerated instead (:meth:`_causal_group`)."""
        if level in CAUSAL_LEVELS or level in (PROFILE_LEVEL, LINK_LEVEL):
            return self._causal_group(level, change)
        rng = self.streams.substream("tests", f"{level}_{change}")
        aspects = self.streams.substream("grammar", f"tests:{level}_{change}:aspect")
        kinds = _kinds(level, change)
        pairs: dict[str, list[tuple[Item, Item]]] = {kind: [] for kind in kinds}
        used: set = set()
        draw = {
            CLASS: self._draw_class,
            INSTANCE: self._draw_instance,
            INSTANCE_COMPARISON: self._draw_instance_comparison,
            EVENT: self._draw_event,
            STATE: self._draw_state,
            STATE_COMPARISON: self._draw_state_comparison,
            ABLE_NOW: self._draw_able_now,
        }
        idle = 0
        for _ in range(_DRAWS_PER_PAIR * self.size + _DRAWS if self.size else 0):
            open_kinds = {kind for kind in kinds if len(pairs[kind]) < self.size}
            if not open_kinds or idle > _PATIENCE_PER_PAIR * self.size + _DRAWS:
                break  # every set is full, or the true items have run out
            idle += 1
            drawn = draw[level](rng, change, aspects)
            if drawn is None:
                continue
            document, true, bare = drawn
            key = (None if document is None else document.label, true)
            if key in used:
                continue
            if (
                open_kinds == {LAWLIKE}
                and level == CLASS
                and not _can_be_law_like(self.truth, true, change)
            ):
                continue

            def accept(
                candidate: Proposition,
                document: Document | None = document,
                true: Proposition = true,
                open_kinds: set[str] = open_kinds,
            ) -> bool:
                return self._kind(level, document, true, candidate) in open_kinds

            referents = None if document is None else self.entity_referents(document)
            places = None if document is None else self.places_of(document)
            false = falsify(
                self.facts, true, change, rng, instances=referents, places=places, accept=accept
            )
            if false is None:
                continue
            kind = self._kind(level, document, true, false)
            assert kind is not None
            name = _set_name(level, change, kind)
            pair = self._pair(
                name, level, change, len(pairs[kind]) + 1, document, true, false, bare
            )
            if pair is None:
                continue
            used.add(key)
            pairs[kind].append(pair)
            idle = 0
        return [
            ItemSet(_set_name(level, change, kind), level, change, kind, tuple(pairs[kind]))
            for kind in kinds
        ]

    def _causal_group(self, level: str, change: str) -> list[ItemSet]:
        """The causal sets of one level and one change: every true causal statement of the
        set's kind, in enumeration order, paired with every valid false item of the change
        (:func:`false_items`), each pair in the ordinary set or the ``_lawlike`` twin by the
        ``observed`` mark of its false item. A set with more than ``test_sets.size`` pairs keeps
        a draw of them stratified by statement (stage b1, Jon's ruling 1 on stage a8): the pairs
        of each statement are put in a uniform random order, from the set's part of
        ``corpus:tests``, and the set takes one pair from each statement in turn, in the
        enumeration order of the statements, round after round, until it is full, so that every
        statement appears before any appears twice; the kept pairs are written in enumeration
        order. The true item of each kept pair takes a bare plural at the generic rate from the
        same part."""
        rng = self.streams.substream("tests", f"{level}_{change}")
        kinds = _kinds(level, change)
        candidates_by_kind: dict[str, list[tuple[Proposition, Proposition]]] = {
            kind: [] for kind in kinds
        }
        # every causal statement of the set's kind, those with pair literals and about place
        # event types among them since stage c5b; the profile sets (stage c5b) are enumerated
        # the same way over the profile statements
        if level == PROFILE_LEVEL:
            pool = self.facts.profile_statements()
        elif level == LINK_LEVEL:
            pool = self.facts.link_statements()
        else:
            pool = self.facts.causal_statements(kind=_CAUSAL_KIND[level])
        for true in pool:
            for false in false_items(self.facts, true, change):
                kind = LAWLIKE if self._observed(false) else _ORDINARY
                if kind not in candidates_by_kind:
                    raise CorpusError(
                        f"a {change} swap of a causal or profile statement was observed in the "
                        f"scenes, which the world's laws rule out: {true} against {false}"
                    )
                candidates_by_kind[kind].append((true, false))
        sets: list[ItemSet] = []
        for kind in kinds:
            name = _set_name(level, change, kind)
            chosen = candidates_by_kind[kind]
            if not self.size:
                chosen = []
            elif len(chosen) > self.size:
                chosen = [chosen[index] for index in _stratified(rng, chosen, self.size)]
            pairs: list[tuple[Item, Item]] = []
            for true, false in chosen:
                bare = self.planner._bare(rng, true)
                pair = self._pair(name, level, change, len(pairs) + 1, None, true, false, bare)
                if pair is not None:
                    pairs.append(pair)
            sets.append(ItemSet(name, level, change, kind, tuple(pairs)))
        return sets

    def _observed(self, proposition: Proposition) -> bool:
        """The ``observed`` mark of a false causal statement or (stage c5b) of a false profile
        statement: it held in every case the corpus's scenes show, and they show at least
        one."""
        if proposition.link:
            return self.truth.link_observed(proposition)
        if proposition.profile:
            return self.truth.profile_observed(proposition)
        return self.truth.observed(proposition)

    def _kind(
        self, level: str, document: Document | None, true: Proposition, false: Proposition
    ) -> str | None:
        """The kind of test set that a pair belongs to, by its false item (and, for a state
        pair, its true item too), or None for a false item that no set takes."""
        if level == CLASS:
            return LAWLIKE if law_like(self.truth, false) else _ORDINARY
        if level in CAUSAL_LEVELS:
            return LAWLIKE if self.truth.observed(false) else _ORDINARY
        if level in (INSTANCE, INSTANCE_COMPARISON, STATE_COMPARISON):
            return _ORDINARY
        assert document is not None and false.grounding is not None
        if level == STATE:
            assert true.grounding is not None
            changed = true.grounding["changed"] or false.grounding["changed"]
            return CHANGED if changed else UNCHANGED
        if level == ABLE_NOW:
            return BLOCKED if false.grounding["able"] else IMPOSSIBLE
        if happened(self.truth, document.scenes, false):
            return None  # the words would be true of another scene
        if false.grounding["legal"]:
            return POSSIBLE
        return BLOCKED if false.grounding["able"] else IMPOSSIBLE

    # True items ------------------------------------------------------------------------------

    def _draw_class(
        self, rng: np.random.Generator, change: str, aspects: np.random.Generator
    ) -> tuple[None, Proposition, bool] | None:
        # only a relation fact and a comparison fact have roles to exchange
        kinds = (RELATION, COMPARISON_KIND) if change == ROLE else CONTENT_KINDS
        predicate_kinds = None
        if change in PART_CHANGES:
            # the part changes (stage d10) are made on the part facts alone: a fact about the
            # topic or a subcategory with a part property or a count as its predicate
            kinds = (TOPIC, SUBCATEGORY)
            predicate_kinds = (PART_PROPERTY_KIND,) if change == PART_PROPERTY else PART_KINDS
        drawn = self.planner.draw_class_fact(rng, kinds, predicate_kinds)
        return None if drawn is None else (None, drawn[0], drawn[1])

    def _draw_instance(
        self, rng: np.random.Generator, change: str, aspects: np.random.Generator
    ) -> tuple[Document, Proposition, bool] | None:
        """A true fact about a referent of a narrative document, drawn as a description is: the
        polarity at the instance-level negation rate, and the patient of a two-place event type
        among the document's other referents."""
        if not self.narratives:
            return None
        document = self.narratives[int(rng.integers(len(self.narratives)))]
        referents = self.entity_referents(document)
        instance = referents[int(rng.integers(len(referents)))]
        others = tuple(r for r in referents if r != instance)
        negative = bool(rng.random() < self.config.propositions.negation_rate[INSTANCE])
        for polarity in (negative, not negative):
            pool = self.facts.instance_facts(instance, polarity, others)
            if change == ROLE:
                pool = tuple(fact for fact in pool if fact.predicate.kind == VERB)
            if change in PART_CHANGES:
                wanted = (PART_PROPERTY_KIND,) if change == PART_PROPERTY else PART_KINDS
                pool = tuple(fact for fact in pool if fact.predicate.kind in wanted)
            if pool:
                return document, pool[int(rng.integers(len(pool)))], False
        return None

    def _draw_instance_comparison(
        self, rng: np.random.Generator, change: str, aspects: np.random.Generator
    ) -> tuple[Document, Proposition, bool] | None:
        """A true comparative between two referents of a narrative document, on a scalar with
        a word where their values differ: the document, the two referents, and the scalar are
        drawn uniformly, and the comparison is oriented so that it is true."""
        if not self.narratives or not self.facts.scalars:
            return None
        document = self.narratives[int(rng.integers(len(self.narratives)))]
        referents = self.entity_referents(document)
        if len(referents) < 2:
            return None
        first, second = (referents[int(i)] for i in rng.choice(len(referents), 2, replace=False))
        scalars = self.facts.scalars
        scalar = scalars[int(rng.integers(len(scalars)))]
        fact = self.facts.instance_comparison(first, second, scalar)
        return None if fact is None else (document, fact, False)

    def _draw_event(
        self, rng: np.random.Generator, change: str, aspects: np.random.Generator
    ) -> tuple[Document, Proposition, bool] | None:
        """An event that a narrative document reports, in a main clause or a relative clause,
        with its event type named at a level drawn by ``mention.event_level_weights``, and an
        aspect drawn from the item's part of ``corpus:grammar``. The item names only the
        scene."""
        if not self.reporting:
            return None
        document = self.reporting[int(rng.integers(len(self.reporting)))]
        labels = self._reports[document.label]
        event = self._events[labels[int(rng.integers(len(labels)))]]
        if change == ROLE and (not event.transitive or event.place):
            return None  # a place cannot fill the agent's role (WM.56)
        if change == OBJECT and not event.place:
            return None  # the object swap is the place event types' (WM.56)
        rate = self.config.documents.progressive_rate
        aspect = PROGRESSIVE if aspects.random() < rate else SIMPLE
        report = self.facts.draw_event(rng, event, aspect)
        if report is None:
            return None
        unnamed = self.truth.grounded(dataclasses.replace(report, event=None, grounding=None))
        return None if unnamed is None else (document, unnamed, False)

    def _draw_state(
        self, rng: np.random.Generator, change: str, aspects: np.random.Generator
    ) -> tuple[Document, Proposition, bool] | None:
        """A fluent with a word, a numeric pole with words (stage b3b), or (stage c4c) a pair
        state with a preposition (a pair with another referent of the document, the location on
        a location fluent toward a place of the scene, or ``SAME`` with another referent), or
        (stage d9a) a computed state with a preposition toward another referent or a place of
        the document, that holds of a participant of a situational narrative at the scene's
        final time point. For the role and object changes the predicate is drawn among the pair
        states they apply to. No item, true or false, names a pair fluent that can never hold
        (Jon's ruling 3 of WM.76). The paraphrase change (stage d9a) takes a pair state the
        document stated instead (:meth:`_draw_paraphrase`)."""
        if not self.situational:
            return None
        document = self.situational[int(rng.integers(len(self.situational)))]
        if change == PARAPHRASE:
            return self._draw_paraphrase(rng, document)
        if change == CHAIN_INFERENCE:
            return self._draw_chain(rng, document)
        scene = document.scenes[0]
        referents = self.entity_referents(document)
        instance = referents[int(rng.integers(len(referents)))]
        final = time_index(scene.final)
        predicates: list[Predicate] = []
        if change not in (ROLE, OBJECT, FRAME, PARAPHRASE_UNSEEN):
            predicates += [Predicate(STATE_KIND, f) for f in self.facts.fluents]
            predicates += self.facts.numeric_pole_predicates()
            predicates += self.facts.arrangement_predicates()  # stage d10b
        others = tuple(r for r in referents if r != instance and r in scene.participants)
        pairs = self.facts.pair_predicates(others, self.places_of(document))
        if self.config.propositions.computed_states:
            pairs += self.facts.computed_predicates(others, self.places_of(document))
        if change == ROLE:
            pairs = [p for p in pairs if _role_swappable(self.facts, p)]
        if change in (FRAME, PARAPHRASE_UNSEEN):
            # a pair state with a frame (stage d8b): a backward word, and no symmetry
            pairs = [p for p in pairs if _frame_swappable(self.facts, p)]
        predicates += pairs
        if not predicates:
            return None
        predicate = predicates[int(rng.integers(len(predicates)))]
        if not self.truth.predicate_holds(scene.label, final, instance, predicate):
            return None
        if change == PARAPHRASE_UNSEEN and _document_states_pair(document, instance, predicate):
            # the unseen paraphrase (WM.192): the pair is known to hold, but the document said
            # nothing of it, in either frame, at any time point, as a state or as a change
            return None
        proposition = self.truth.grounded(
            Proposition(
                STATE,
                instance,
                predicate,
                scene=scene.label,
                time=scene.final,
                tense=self._tense,
            )
        )
        return None if proposition is None else (document, proposition, False)

    def _draw_paraphrase(
        self, rng: np.random.Generator, document: Document
    ) -> tuple[Document, Proposition, bool] | None:
        """A pair state that the document stated in an initial-state sentence, on a pair fluent
        with a backward word (stage d9a, the paraphrase change): the proposition as the document
        grounded it, at its own time point, with the sentence's frame kept for :meth:`_pair`,
        which says the item in the other frame."""
        stated = [
            s
            for s in document.sentences
            if s.section == INITIAL_STATE
            and s.frame is not None
            and s.proposition.level == STATE
            and _frame_swappable(self.facts, s.proposition.predicate)
        ]
        if not stated:
            return None
        sentence = stated[int(rng.integers(len(stated)))]
        self._paraphrased[(document.label, sentence.proposition)] = (sentence.label, sentence.frame)
        return (document, sentence.proposition, False)

    def _draw_chain(
        self, rng: np.random.Generator, document: Document
    ) -> tuple[Document, Proposition, bool] | None:
        """A chain fact that the document's stated pairs entail (stage d11a, the chain-inference
        change, Jon's ruling 5 of WM.81): at one time point of the scene, the pairs the
        document stated as holding on an acyclic pair fluent with a chain preposition (a state
        at the time point, or a change that reached it at the time point before), and the
        chain facts it stated on that pair fluent, which are links of the closure too, are
        closed transitively, and a pair of the closure that is not itself stated, as a pair or
        as a chain, is the true item, "the cup was above the table" after "the cup was on the
        plate" and "the plate was on the table". The item is checked against the actual
        closure of the replayed pairs, which the world's soundness guarantees; a disagreement
        is an error."""
        chains = self.facts.chain_prepositions
        if not chains:
            return None
        scene = document.scenes[0]
        fluents = {pair_fluent_of_label(c): c for c in chains}
        # the stated pairs by pair fluent and time point, and the stated chains
        stated: dict[tuple[str, int], set[tuple[str, str]]] = {}
        stated_chains: set[tuple[str, int, str, str]] = set()
        for sentence in document.sentences:
            p = sentence.proposition
            if p.level not in (STATE, CHANGE) or not p.polarity or p.scene != scene.label:
                continue
            if not isinstance(p.subject, str) or not isinstance(p.predicate.patient, str):
                continue
            assert p.time is not None
            time = time_index(p.time) + (1 if p.level == CHANGE else 0)
            if p.predicate.kind == PAIR_STATE and p.predicate.label in fluents:
                stated.setdefault((p.predicate.label, time), set()).add(
                    (p.subject, p.predicate.patient)
                )
            elif p.predicate.kind == COMPUTED_STATE and p.predicate.label in chains:
                stated_chains.add((p.predicate.label, time, p.subject, p.predicate.patient))
        for chain, time, _a, _b in stated_chains:
            stated.setdefault((pair_fluent_of_label(chain), time), set())
        options: list[tuple[str, int, str, str, int]] = []
        for (fluent, time), pairs in sorted(stated.items()):
            chain = fluents[fluent]
            links = set(pairs) | {
                (a, b) for c, t, a, b in stated_chains if c == chain and t == time
            }
            successors: dict[str, set[str]] = {}
            for a, b in links:
                successors.setdefault(a, set()).add(b)
            for start in sorted(successors):
                # the closure from the start, with the number of stated pairs on the way
                depth = {start: 0}
                frontier = [start]
                while frontier:
                    current = frontier.pop(0)
                    for nxt in sorted(successors.get(current, ())):
                        if nxt not in depth:
                            depth[nxt] = depth[current] + 1
                            frontier.append(nxt)
                for end, length in sorted(depth.items()):
                    if length < 2 or (start, end) in links:
                        continue
                    options.append((chain, time, start, end, length))
        if not options:
            return None
        chain, time, start, end, length = options[int(rng.integers(len(options)))]
        predicate = Predicate(COMPUTED_STATE, chain, end)
        if not self.truth.predicate_holds(scene.label, time, start, predicate):
            raise CorpusError(
                f"the pairs {document.label} states entail {chain}({start}, {end}) at "
                f"TIME.{time}, which the replayed pairs deny: the stated pairs are not sound"
            )
        proposition = self.truth.grounded(
            Proposition(
                STATE,
                start,
                predicate,
                scene=scene.label,
                time=f"TIME.{time}",
                tense=self._tense,
            )
        )
        if proposition is None:
            return None
        self._chain_lengths[(document.label, proposition)] = length
        return (document, proposition, False)

    def _draw_state_comparison(
        self, rng: np.random.Generator, change: str, aspects: np.random.Generator
    ) -> tuple[Document, Proposition, bool] | None:
        """A true numeric comparative between two participants of a situational narrative at the
        scene's final time point (stage b3b): the document, the two referents, and the numeric
        fluent are drawn uniformly, and the comparison is oriented so that it is true."""
        if not self.situational or not self.facts.numeric_fluents:
            return None
        document = self.situational[int(rng.integers(len(self.situational)))]
        scene = document.scenes[0]
        referents = self.entity_referents(document)
        if len(referents) < 2:
            return None
        first, second = (referents[int(i)] for i in rng.choice(len(referents), 2, replace=False))
        fluents = self.facts.numeric_fluents
        fluent = fluents[int(rng.integers(len(fluents)))]
        fact = self.facts.instance_comparison_at(first, second, fluent, scene.label, scene.final)
        return None if fact is None else (document, fact, False)

    def _draw_able_now(
        self, rng: np.random.Generator, change: str, aspects: np.random.Generator
    ) -> tuple[Document, Proposition, bool] | None:
        """Something a participant of a situational narrative could do at the scene's final
        time point: an event type with a word, one-place or two-place with another participant
        as its patient, whose binding is legal then."""
        if not self.situational:
            return None
        document = self.situational[int(rng.integers(len(self.situational)))]
        scene = document.scenes[0]
        referents = self.entity_referents(document)
        agent = referents[int(rng.integers(len(referents)))]
        final = time_index(scene.final)
        facts, truth = self.facts, self.truth
        options: list[tuple[str, str, str | None]] = [
            (CAN, label, None) for label in facts.features[CAN]
        ]
        options += [
            (VERB, label, patient)
            for label in facts.verbs
            for patient in referents  # a definite mention of a referent of the document
            if patient != agent
        ]
        options += [
            (PLACE_EVENT, label, place)  # a move or an act at a place of the scene (stage c4c)
            for label in facts.place_verbs
            for place in self.places_of(document)
        ]
        if not options:
            return None
        kind, label, patient = options[int(rng.integers(len(options)))]
        if not truth.legal_at(scene.label, final, label, agent, patient):
            return None
        proposition = truth.grounded(
            Proposition(
                ABLE_NOW,
                agent,
                Predicate(kind, label, patient),
                scene=scene.label,
                time=scene.final,
                tense=self._tense,
            )
        )
        return None if proposition is None else (document, proposition, False)

    # Items -----------------------------------------------------------------------------------

    def _pair(
        self,
        name: str,
        level: str,
        change: str,
        number: int,
        document: Document | None,
        true: Proposition,
        false: Proposition,
        bare: bool = False,
    ) -> tuple[Item, Item] | None:
        """The two items of a pair, or None when one of them cannot be said. ``bare`` says the
        true item with a bare plural; the false item follows it when its quantifier allows, and
        takes the bare plural when the language has no word for its quantifier."""
        items = []
        changed_item = None
        low = False
        # the frame change says both items in the backward frame (stage d8b, WM.80); every
        # other state item is forward, and a pair item with a backward word notes its frame;
        # the paraphrase change (stage d9a) says both items in the other frame than the
        # document's sentence
        frame = BACKWARD if change in (FRAME, PARAPHRASE_UNSEEN) else FORWARD
        paraphrased: tuple[str, str] | None = None
        if change == PARAPHRASE:
            assert document is not None
            paraphrased = self._paraphrased[(document.label, true)]
            frame = FORWARD if paraphrased[1] == BACKWARD else BACKWARD
        if true.predicate.kind == COMPARATIVE:
            # the word of a comparative item, "bigger" or "smaller", drawn half and half from
            # the pair's part of the tests stream, the same for both items (Jon's ruling 3 on
            # stage b3a)
            low = bool(self.streams.substream("tests", f"{name}.{number}:word").random() < 0.5)
        if level == STATE:
            assert true.grounding is not None and false.grounding is not None
            marks = (true.grounding["changed"], false.grounding["changed"])
            changed_item = {
                (True, True): BOTH_ITEMS,
                (True, False): TRUE_ITEM,
                (False, True): FALSE_ITEM,
                (False, False): None,
            }[marks]
        for proposition, truth in ((true, True), (false, False)):
            if proposition.level == CLASS and proposition.quantifier is not None:
                sayable = proposition.quantifier in self.truth.sayable
                is_bare = not sayable or (bare and self.truth.bare_plural_expresses(proposition))
            else:
                is_bare = proposition.level == CLASS
            record = self._input(name, number, document, proposition, is_bare, low, frame)
            if record is None:
                return None
            assert proposition.grounding is not None
            seen = (
                truth
                and (
                    dataclasses.replace(proposition, event=None, aspect=SIMPLE)
                    if level == EVENT
                    else proposition
                )
                in self.stated
            )
            meta: dict[str, Any] = {
                "set": name,
                "pair": number,
                "truth": truth,
                "level": level,
                "change": change,
                "seen": seen,
            }
            if level == CLASS:
                meta["law_like"] = not truth and law_like(self.truth, proposition)
                rule = proposition.rule
                meta["rule"] = None if rule is None else {"feature": rule[0], "term": rule[1]}
            elif level in CAUSAL_LEVELS:
                meta["observed"] = not truth and self.truth.observed(proposition)
                meta["causal"] = self._causal_record(proposition)
            elif level == PROFILE_LEVEL:
                meta["observed"] = not truth and self.truth.profile_observed(proposition)
            elif level == LINK_LEVEL:
                meta["observed"] = not truth and self.truth.link_observed(proposition)
            elif level in (EVENT, ABLE_NOW):
                meta["possible"] = proposition.grounding["able"]
            elif level == STATE:
                meta["changed"] = proposition.grounding["changed"]
                meta["changed_item"] = changed_item
                if (
                    proposition.predicate.kind == PAIR_STATE
                    and proposition.predicate.label in self.facts.backward_prepositions
                ):
                    meta["frame"] = frame
                # whether the item's subject was carried before the time point (stage d9a):
                # the carried changes are rare (WM.168, WM.174), and the items about a carried
                # entity can be told apart
                assert isinstance(proposition.subject, str)
                assert proposition.scene is not None and proposition.time is not None
                meta["carried"] = self.truth.carried_before(
                    proposition.scene, time_index(proposition.time), proposition.subject
                )
                if paraphrased is not None:
                    meta["paraphrase_of"] = paraphrased[0]
                    meta["document_frame"] = paraphrased[1]
                if change == CHAIN_INFERENCE and truth:
                    # the number of stated pairs that the inference joins (stage d11a)
                    assert document is not None
                    meta["chain_length"] = self._chain_lengths[(document.label, proposition)]
            if proposition.predicate.kind in PART_KINDS:
                # whether the item's combination of a kind of part and a property, or a number,
                # appeared in the documents (stage d10), in a main clause or a with-phrase
                meta["combination_seen"] = _combination(proposition.predicate) in self.combinations
            meta["grounding"] = proposition.grounding
            items.append(Item(record, meta, proposition))
        if level in (PROFILE_LEVEL, LINK_LEVEL):
            # the true profile or link statement that the pair tests, on both items, for grouping
            for item in items:
                item.meta["statement"] = items[0].input["propositional"]
        if level in CAUSAL_LEVELS:
            # the true statement that the pair tests, on both items, for grouping: its
            # propositional rendering, and its causal record with its kind (stage b1, Jon's
            # ruling 2 on stage a8)
            record = self._causal_record(true)
            assert record is not None
            for item in items:
                item.meta["statement"] = items[0].input["propositional"]
                item.meta["statement_record"] = {"kind": true.predicate.kind, **record}
        return self._checked(items, name, number)

    def _causal_record(self, proposition: Proposition) -> dict[str, Any] | None:
        """A causal statement's record as the documents write it: with the language's cut on
        each numeric condition literal (WM.35), as the item's logical form carries it."""
        record = proposition.causal_record()
        if record is None:
            return None
        return with_cut({"causal": record}, self.truth.cuts)["causal"]

    def _checked(self, items: list[Item], name: str, number: int) -> tuple[Item, Item]:
        problems = format_differences(items[0].input, items[1].input)
        for item in items:
            problems += input_problems(item.input)
        if problems:
            raise CorpusError(
                f"the test items of pair {number} of {name} differ in format, or give away "
                f"their answer: {'; '.join(problems)}"
            )
        return items[0], items[1]

    def _input(
        self,
        name: str,
        number: int,
        document: Document | None,
        proposition: Proposition,
        bare: bool = False,
        low: bool = False,
        frame: str = FORWARD,
    ) -> dict[str, Any] | None:
        """The model-facing fields of an item: its sentence, said as a continuation of its
        document. ``low`` says a comparative with the low pole's word, and ``frame`` (stage
        d8b) ``backward`` says a pair state with the backward word, its second argument as the
        sentence's subject. None when a referent has no noun."""
        planner = self.planner
        predicate = proposition.predicate
        referents: dict[str, str] = {}
        mentions: Mentions | None = None
        if document is None:
            plan = plan_for(self.facts, proposition, bare=bare, low=low)
        else:
            referents = {instance: label for label, instance in document.referents.items()}
            cast = tuple(dict.fromkeys(p for scene in document.scenes for p in scene.participants))
            places = tuple(
                dict.fromkeys(q for scene in document.scenes for q in (scene.places or ()))
            )
            mentions = Mentions(planner.rules, cast, places=places)
            mentions.referents = dict(referents)

            def phrase(instance: str, **options: Any) -> NounPhrase:
                # every instance of a pair draws from its own part of the stream, so the two
                # items mention an instance that they share in the same way
                rng = self.streams.substream("mentions", f"tests:{name}.{number}:{instance}")
                assert mentions is not None
                return mentions.noun_phrase(rng, instance, pronoun=False, **options)

            assert isinstance(proposition.subject, str)
            # no modifier on what the sentence states: no pole modifier on the dimension a
            # comparative compares, and (stage d10) no with-phrase on the kind of part a part
            # property or a count is about
            avoid = self.facts.avoided_features(predicate)
            if proposition.level == EVENT:
                subject = phrase(proposition.subject)
            else:
                subject = phrase(
                    proposition.subject,
                    noun=predicate.comparison if predicate.comparison != RANGE else None,
                    exclude=predicate.label if predicate.kind == MEMBER else None,
                    avoid=avoid,
                )
            target = None
            if predicate.patient is not None:
                # the same avoided features as the subject: the two items of a role-swap pair
                # then mention an instance in the same way whichever part it plays
                target = phrase(str(predicate.patient), avoid=avoid)
            if subject.pronoun or (target is not None and target.pronoun):
                return None  # no noun can name the referent, and "it" would not pick it out
            if predicate.kind == COMPARATIVE and low:
                # "smaller than": the lesser argument is the subject
                subject, target = target, subject
            if proposition.level == EVENT:
                assert proposition.scene is not None
                said = Predication(
                    predicate.kind,
                    predicate.label,
                    True,
                    target,
                    proposition.scene,
                    proposition.tense,
                    proposition.aspect,
                )
            elif predicate.kind == COMPARATIVE:
                # the drawn pole's word; with the low pole's, the lesser argument is the subject
                time = None
                if proposition.timed:
                    assert proposition.scene is not None and proposition.time is not None
                    time = time_key(proposition.scene, proposition.time)
                said = Predication(
                    COMPARATIVE,
                    comparative_label(predicate.label, low),
                    True,
                    target,
                    tense=proposition.tense if time else None,
                    time=time,
                )
            elif proposition.timed and frame == BACKWARD:
                if predicate.kind != PAIR_STATE or target is None:
                    raise CorpusError(f"a test item of {name} has no backward frame")
                said = dataclasses.replace(timed_predication(proposition, subject), frame=BACKWARD)
                subject = target
            elif proposition.timed:
                said = timed_predication(proposition, target)
            else:
                said = Predication(
                    predicate.kind,
                    predicate.label,
                    proposition.polarity,
                    target,
                    count=predicate.count,  # a count's number (stage d10)
                )
            plan = SentencePlan(subject, said)
        if plan.proposition() != proposition:
            raise CorpusError(f"the plan of a test item of {name} says another proposition")
        grammar_rng = self.streams.substream("grammar", f"tests:{name}.{number}")
        sentence = planner.realizer.realize(plan, grammar_rng)
        form = logical_form(plan, proposition, referents, self.config.scalar_z, planner.truth.cuts)

        for key in ("id", "grounding", "rule", "causal"):
            form.pop(key, None)
        return {
            "document": None if document is None else document.label,
            "tokens": list(sentence.tokens),
            "words": None,
            "text": None,
            "formal": sentence.formal,
            "conceptual": sentence.conceptual,
            "propositional": propositional(
                form, self.config.propositional_referents, self.config.propositional_descriptions
            ),
            "tree": as_json(sentence.tree),
            "logical_form": form,
            "referents": [
                {"referent": referent, "noun": noun} for referent, noun in sentence.referents
            ],
            "events": list(sentence.event_labels),
            "coreference": [referents.get(r) for r, _ in sentence.referents],
            "distinguished": [
                None if mentions is None else mentions.distinguished(phrase)
                for phrase in sentence.phrases
            ],
            "readings": list(readings(sentence.tree, planner.lexicon, self.config)),
        }


def build_test_sets(planner: Planner, documents: Sequence[Document]) -> list[ItemSet]:
    """The test sets of a corpus: one for each level and change, with sets of their own for the
    law-like items and for the possible and the impossible false events."""
    return TestSetBuilder(planner, documents).build()
