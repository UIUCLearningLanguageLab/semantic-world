"""Layer 3: documents. The discourse planner chooses and orders propositions by document type,
and decides how each referent is mentioned.

There are four document types (``documents.mix``):

- **encyclopedic, about a category.** The topic is a category. Each sentence draws a kind of
  content: a membership fact, a fact about the topic, a fact about one of its subcategories, a
  relation fact with the topic as agent or as patient, or, since stage b3a, a comparison fact:
  the topic compared with a sibling or a thematic partner on one scalar ("owls are bigger than
  mice"; ``Facts.comparison_partners``). By default (``documents.content_kind_weights: equal``)
  each kind has the same chance; with ``proportional`` a kind is drawn in proportion to the
  number of facts of that kind the document can still state, so the mix follows the world. With
  ``documents.relation_fact_share``, a sentence draws a relation fact with that probability
  instead, and the other kinds share the rest. A fact about the topic can be followed by the
  matching fact about a sibling category, at ``documents.sibling_contrast_rate``, when the
  sibling differs;
- **encyclopedic, about a feature.** The topic is a PROPERTY or PART feature, a one-place event
  type, a two-place event type or category, a base fluent, or, since stage b3b, a numeric
  fluent, whose content is the event types that raise and lower it. A sentence states a rule, at
  ``propositions.rule_statement_rate``, or says which categories have the feature and which lack
  it. About an event type, a sentence is first a causal statement, at
  ``propositions.causal_statement_rate``: what its events do and need. About a fluent, every
  sentence is a causal statement, one per sentence without a rate: the event types that set it,
  clear it, and need it, because nothing else can be said of a fluent at the class level; the
  document ends at its drawn length or when it has stated every statement about its fluent;
- **entity narrative.** The topic is one instance. The document narrates the events of
  ``entity.scenes`` scenes that involve the instance, in time order, scene by scene;
- **situational narrative.** One scene. The document narrates its events in time order.

Since stage c4a a scene may hold the events of place event types (moves and acts at a place) and
pair changes. Since stage c4b (``docs/specs/WORLD_PHASE_C.md``, "The corpus") a narrative reports
a move or an act as a transitive verb with the place as its object ("the owl went to the dry
place"), a place being a referent introduced with ``a`` and mentioned later with ``the``, and a
result sentence can state a pair change of the event's own effects, the new place of a move, or
the loss of the old place, with ``become`` and the pair fluent's preposition ("the owl became at
the dry place"; Jon's decision WM.72). Since stage c4c (Jon's rulings WM.73) an initial-state
sentence can state a participant's place, its pair with a referent already mentioned, or ``SAME``
with one ("the owl was with the mouse": at the same place); a blocked sentence can say what a
participant could not do at a place, a move to the agent's own place never among them (WM.53); a
sentence that introduces a second place of the scene can be followed by a comparison of the two
places on a place scalar (``documents.comparative_rate``); and an event sentence that mentions a
place can be followed by a description of the place by its static place features
(``documents.place_description_rate``). A place introduced by an event sentence takes no
initial-state sentence, because a place has no fluent.

In a narrative, an event sentence can be followed by five kinds of sentence, each at its rate,
in this order: an initial-state sentence about each participant the event sentence first
mentioned, stating one of its fluents at the time point before its first reported event
(``documents.initial_state_rate``, negative at ``propositions.negation_rate.state``); a result
sentence, stating one change that the event's own effects made in its step to a participant of
the event, a base fluent or a derived fluent (``documents.result_rate``); a blocked sentence,
saying what a participant of the event could not do at that time point, a binding that is able
and not legal (``documents.blocked_rate``), or, at one minus
``propositions.negation_rate.able_now``, could do and did not; a comparative description of the
two participants of a two-place event, on a scalar where their values differ, or, since stage
b3b, on a numeric fluent where their values differ at the event's time point ("the owl was
hungrier than the mouse"), with the agent as its subject ("the owl is bigger than the mouse", or
"smaller than" when the agent is the lesser; ``documents.comparative_rate``, drawn from the
document's part of ``corpus:comparatives``); and
an instance-level description (``documents.instance_description_rate``): of the topic in an
entity narrative, and of a participant of the event in a situational narrative, a newly
introduced one first. Each report
of an event chooses its aspect at ``documents.progressive_rate`` (CG.64); with
``documents.one_aspect_per_event`` every report of one event in one document uses the aspect of
its first report. Modifiers stay static: a mention never states a fluent.

**Restricted subjects.** The subject of a class-level fact takes a restriction ("red penguins")
at ``propositions.restriction_rate``, and a restrictive relative clause ("penguins that can
swim") at ``mention.relative_clauses.rate``. Both are drawn before the fact, so the fact is true
of the restricted subject.

**Bare plurals.** A class-level fact is stated with its quantifier word, or with a bare plural
at ``quantifiers.generic_rate`` when the bare plural can express its quantifier
(``quantifiers.bare_plural.expresses``, and always ``nec_all`` for membership and rule
statements). A fact whose quantifier the language has no word for is stated with the bare
plural. The choice never changes the proposition.

**Ordering.** An encyclopedic document follows a template: membership, defining facts
(``nec_all``, ``all``, ``no``, and ``nec_no``), characteristic facts (``most``, and scalar
poles), rarer facts (``some``), relation facts, and rule statements. ``documents.shuffle`` moves
from the template (0) to a random order (1). A sibling contrast stays right after its fact. A
narrative follows time.

**Quantifier weights.** A fact is stated with its strongest true quantifier. With
``quantifiers.weights``, a document chooses a fact with a probability proportional to the weight
of that quantifier, so a study can rebalance the mix. Equal weights, the default, change nothing.

**Streams.** Each document draws from its own parts of four streams, named by its label: the
document's type, topic, length, and order from ``corpus:documents``; its facts from
``corpus:propositions``; its mentions and the aspects of its reports from ``corpus:mentions``;
and the grammar's choices from ``corpus:grammar``. Each scene draws from its own part of
``corpus:scenes``. So a grammar setting never changes what a document says, or in what order.
"""

from __future__ import annotations

import dataclasses
from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from semantic_world.corpus.config import DOCUMENT_TYPES, Config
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
    SceneGenerator,
    involving,
    scene_events,
    time_key,
    time_label,
)
from semantic_world.corpus.lexicon import Lexicon, build_lexicon
from semantic_world.corpus.logical import logical_form
from semantic_world.corpus.mentions import (
    ClauseContext,
    MentionRules,
    Mentions,
    RelativeClauses,
    comparative_plan,
    happened,
    part_of_modifier,
    plan_for,
    timed_predication,
)
from semantic_world.corpus.propositions import (
    ABLE_NOW,
    ARRANGEMENT,
    BACKWARD_PARTNERS,
    CAN,
    CHANGE,
    CLASS,
    COMPARATIVE,
    COMPARISON,
    COMPUTED_STATE,
    DECREASE,
    EVENT,
    HAS,
    INCREASE,
    INSTANCE,
    IS,
    MEMBER,
    MOST,
    PAIR_STATE,
    PART_PROPERTY_KIND,
    PLACE_EVENT,
    PLACE_RELATION,
    PROGRESSIVE,
    SIMPLE,
    STATE,
    STATE_KIND,
    UNIVERSALS,
    VERB,
    CategoryTerm,
    EventTerm,
    Literal,
    Predicate,
    Proposition,
    Truth,
    backward_concept,
    is_computed_pair_label,
    is_same_label,
    is_some_label,
    is_someof_label,
    is_with_label,
    other_role,
    with_parts,
)
from semantic_world.corpus.readings import COUNT_READINGS, LEVEL_READINGS, readings
from semantic_world.corpus.realize import Realizer, Sentence, as_json
from semantic_world.corpus.renderings import propositional
from semantic_world.corpus.streams import Streams
from semantic_world.corpus.world import World, is_part_property, load_world, part_and_property
from semantic_world.world.carry import CARRIED_CAUSE
from semantic_world.world.computed import CHAIN, PARTNERS_RELATED
from semantic_world.world.dynamics import LINK_ORIGIN, SCOPE_ORIGIN
from semantic_world.world.history import History, HistoryEvent
from semantic_world.world.sorts import PLACE_SORT

CATEGORY, FEATURE, ENTITY, SITUATIONAL = DOCUMENT_TYPES

DOCUMENT_PREFIX = "DOC."
SENTENCE_INFIX = ".SENT."
PROPOSITION_PREFIX = "PROP."

MEMBERSHIP = "membership"
DEFINING = "defining"
CHARACTERISTIC = "characteristic"
RARER = "rarer"
RELATION = "relation"
RULE = "rule"
CAUSAL = "causal"
PARTICIPANTS = "participants"
PLACES = "places"
"""The two kinds of comparison that Jon's ruling WM.74 counts: of two participants of an event,
and of two places."""
PROFILE_SECTION = "profile"
"""The section of a profile statement (stage c5b), in a document about a pair fluent, before
its causal statements."""
LINK_SECTION = "link"
"""The section of a link statement (stage d9b, WM.82), in a document about a pair fluent, after
its profile statements and before its causal statements."""
TEMPLATE = (
    MEMBERSHIP,
    DEFINING,
    CHARACTERISTIC,
    RARER,
    RELATION,
    RULE,
    PROFILE_SECTION,
    LINK_SECTION,
    CAUSAL,
)
"""The sections of an encyclopedic document, in the order of the template."""
TOPIC = "topic"
SUBCATEGORY = "subcategory"
COMPARISON_KIND = "comparison"
"""A comparison fact: the topic compared with a sibling or a thematic partner on one scalar
(stage b3a)."""
CONTENT_KINDS = (MEMBERSHIP, TOPIC, SUBCATEGORY, RELATION, COMPARISON_KIND, RULE)
"""The kinds of content of a class-level sentence: a membership fact, a fact about the topic, a
fact about one of its subcategories, a relation fact, a comparison fact, and a rule statement."""
CONTRAST = "contrast"
"""A sibling contrast: it stays right after the fact it matches."""
EVENT_SECTION = "event"
DESCRIPTION = "description"
INITIAL_STATE = "initial_state"
RESULT = "result"
BLOCKED = "blocked"
COMPARATIVE_SECTION = "comparative"
"""A comparative description of the two participants of an event (stage b3a)."""
PLACE_COMPARATIVE = "place_comparative"
"""A comparison of a place just introduced with a place mentioned before, on a place scalar
(stage c4c)."""
PLACE_DESCRIPTION = "place_description"
"""An instance-level description of a place by its static place features (stage c4c, Jon's
ruling 3 of WM.73)."""
NARRATIVE_SECTIONS = (
    EVENT_SECTION,
    INITIAL_STATE,
    RESULT,
    BLOCKED,
    COMPARATIVE_SECTION,
    DESCRIPTION,
    PLACE_COMPARATIVE,
    PLACE_DESCRIPTION,
)
"""What a sentence of a narrative does: reports an event, states a participant's initial
state, states a result of an event, says what a participant could or could not do then,
compares the event's two participants, describes a participant, compares two places, or
describes a place."""
POLE = "pole"
"""The strength of a scalar-pole fact, which takes no quantifier word."""
COMPARATIVE_STRENGTH = "comparative"
"""The strength of a comparison fact, which takes no quantifier word either."""

_STRONG = UNIVERSALS + (MOST,)
_MAX_REDRAWS = 100


@dataclass(frozen=True)
class DocumentSentence:
    """One sentence of a document, with everything that is kept about it."""

    label: str
    """``DOC.<n>.SENT.<k>``."""
    section: str
    """What the sentence does in its document: a section of the template, ``contrast``,
    ``event``, or ``description``."""
    proposition: Proposition
    """The proposition of the main clause, with its label and its grounding."""
    sentence: Sentence
    logical_form: dict[str, Any]
    propositional: str
    readings: tuple[str, ...]
    """The kinds of logical form that the sentence's words allow."""
    coreference: tuple[str | None, ...]
    """For each noun phrase, in the order of the tree: the referent it mentions (``REF.<n>``),
    or None for a noun phrase that names a category."""
    distinguished: tuple[bool | None, ...]
    """For each noun phrase, in the same order: for a definite mention with a noun, whether it
    picks out its referent alone among the participants of the document's scenes."""
    strength: str | None = None
    """For a class-level sentence: the quantifier of its fact (``nec_all``, ``all``, ``most``,
    ``some``, ``no``, or ``nec_no``), or ``pole`` for a scalar pole, which takes no quantifier
    word. It is kept for the statistics, and is not written to ``documents.jsonl``."""
    frame: str | None = None
    """The frame of a sentence about a pair fluent that has a backward word (stage d8b, WM.80):
    ``forward`` or ``backward``. None for every other sentence, which ``documents.jsonl`` then
    leaves without the key."""

    @property
    def plan(self) -> SentencePlan:
        return self.sentence.plan

    @property
    def section_kind(self) -> str:
        return self.section

    @property
    def bare_plural(self) -> bool:
        return self.plan.bare_plural

    def to_json(self) -> dict[str, Any]:
        """The sentence as ``documents.jsonl`` holds it. The word forms come with ``render``."""
        sentence = self.sentence
        data: dict[str, Any] = {
            "label": self.label,
            "tokens": list(sentence.tokens),
            "words": None,
            "text": None,
            "formal": sentence.formal,
            "conceptual": sentence.conceptual,
            "propositional": self.propositional,
            "tree": as_json(sentence.tree),
            "logical_form": self.logical_form,
            "referents": [
                {"referent": referent, "noun": noun} for referent, noun in sentence.referents
            ],
            "events": list(sentence.event_labels),
            "coreference": list(self.coreference),
            "distinguished": list(self.distinguished),
            "readings": list(self.readings),
        }
        if self.frame is not None:
            data["frame"] = self.frame
        return data


@dataclass(frozen=True)
class Document:
    label: str
    """``DOC.<n>``."""
    type: str
    topic: str
    """A category, a feature or an event type, an instance, or, for a situational narrative,
    its scene."""
    scenes: tuple[History, ...]
    referents: dict[str, str]
    """The instance of every referent, by referent label, in the order of first mention."""
    sentences: tuple[DocumentSentence, ...]
    drawn_length: int = 0
    """The length that was drawn for the document, in sentences. The document can be shorter. It
    is kept for the statistics, and is not written to ``documents.jsonl``."""

    def to_json(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "type": self.type,
            "topic": self.topic,
            "scenes": [scene.label for scene in self.scenes],
            "referents": dict(self.referents),
            "sentences": [sentence.to_json() for sentence in self.sentences],
        }


@dataclass
class _Item:
    """One planned sentence, before it is realized."""

    section: str
    proposition: Proposition
    plan: SentencePlan | None = None
    follows: bool = False
    """Whether the sentence stays right after the one before it (a sibling contrast)."""
    strength: str | None = None
    """The quantifier of a class-level fact, ``pole``, or ``comparative``."""
    bare: bool = False
    """Whether a class-level fact is said with a bare plural."""
    low: bool = False
    """Whether a comparison fact is said with the low pole's word ("smaller than"): the topic
    is the lesser argument, and stays the subject."""
    frame: str = FORWARD
    """The frame of a causal statement with a pair literal (stage d8b, WM.80): ``backward``
    puts the other role in the subject with the backward word."""


@dataclass
class _Draft:
    type: str
    topic: str
    items: list[_Item]
    scenes: tuple[History, ...] = ()
    mentions: Mentions | None = None
    length: int = 0
    """The drawn length."""


class Aspects:
    """The aspects of the reports of one document: each report draws its aspect at
    ``documents.progressive_rate`` from the document's part of ``corpus:mentions``, and with
    ``documents.one_aspect_per_event`` every report of one event uses the first report's."""

    def __init__(self, config: Config, rng: np.random.Generator) -> None:
        self.rate = config.documents.progressive_rate
        self.one_per_event = config.documents.one_aspect_per_event
        self.rng = rng
        self.chosen: dict[str, str] = {}

    def of(self, event: SceneEvent) -> str:
        if self.one_per_event and event.label in self.chosen:
            return self.chosen[event.label]
        aspect = PROGRESSIVE if self.rng.random() < self.rate else SIMPLE
        self.chosen.setdefault(event.label, aspect)
        return aspect


def content_words(plan: SentencePlan) -> int:
    """The nouns, adjectives, and verbs of a sentence plan: what ``mention.max_content_words``
    limits. Function words are not counted, so the count does not depend on the grammar. A
    part property (stage d10a) is two content words, its adjective and its part noun, as a
    modifier ("with long wings") and as a predicate ("has long wings"); a count is one, the part
    noun, since the number and count words are function words; the count and the properties of
    one kind of part share one part noun in a with-phrase (stage d10b)."""

    def phrase(noun_phrase: NounPhrase | None) -> int:
        if noun_phrase is None:
            return 0
        # a pronoun, "it" or the bound pronoun "them" (stage c5a), is a function word
        pronoun = noun_phrase.pronoun or noun_phrase.bound_pronoun
        count = 0 if pronoun else 1
        # the with-phrases of one kind of part are one phrase with one part noun (stage
        # d10a), "with three long legs": the noun once, and an adjective per part property
        parts = {part_of_modifier(literal) for literal in noun_phrase.restriction}
        count += len(parts - {None})
        count += sum(is_part_property(literal.feature) for literal in noun_phrase.restriction)
        count += sum(part_of_modifier(literal) is None for literal in noun_phrase.restriction)
        if noun_phrase.clause is not None:
            count += phrase(noun_phrase.clause.agent)
            count += sum(predication(p) for p in noun_phrase.clause.predications)
        return count

    def predication(part: Predication) -> int:
        return 1 + (part.kind == PART_PROPERTY_KIND) + phrase(part.object)

    return phrase(plan.subject) + predication(plan.predication)


def reading_counts(documents: Sequence[Document]) -> dict[str, Any]:
    """How often sentences are ambiguous between the levels: the number of sentences, the
    number with more than one level reading, and the count of every set of level readings. The
    quantifier readings of class-level sentences are counted apart, under
    ``quantifier_readings``."""
    sets: dict[str, int] = {}
    quantifier_sets: dict[str, int] = {}
    total = ambiguous = counted = 0
    for document in documents:
        for sentence in document.sentences:
            total += 1
            levels = tuple(r for r in sentence.readings if r in LEVEL_READINGS)
            ambiguous += len(levels) > 1
            key = "+".join(levels)
            sets[key] = sets.get(key, 0) + 1
            counted += any(r in COUNT_READINGS for r in sentence.readings)
            if sentence.proposition.level == CLASS:
                quantifiers = (
                    "+".join(
                        r for r in sentence.readings if r not in levels and r not in COUNT_READINGS
                    )
                    or "none"
                )
                quantifier_sets[quantifiers] = quantifier_sets.get(quantifiers, 0) + 1
    return {
        "sentences": total,
        "ambiguous": ambiguous,
        "ambiguous_share": ambiguous / total if total else 0.0,
        "readings": dict(sorted(sets.items())),
        "quantifier_readings": dict(sorted(quantifier_sets.items())),
        # the sentences with a bare number word (stage d8b), which read exactly and at least
        "count_ambiguous": counted,
    }


class Planner:
    """The documents of one corpus. Documents are made in order, because scenes and propositions
    are numbered across the corpus."""

    def __init__(
        self,
        config: Config,
        world: World | None = None,
        *,
        lexicon: Lexicon | None = None,
    ) -> None:
        self.config = config
        self.world = load_world(config) if world is None else world
        self.streams = Streams(config.seed)
        self.lexicon = lexicon or build_lexicon(config, self.world, self.streams)
        self.truth = Truth(config, self.world)
        self.facts = Facts(config, self.world, self.lexicon, self.truth)
        self.scene_generator = SceneGenerator(config, self.world)
        self.realizer = Realizer(config, self.lexicon, self.streams, self.world)
        self.clauses = RelativeClauses(config, self.facts)
        self.rules = MentionRules(config, self.facts, self.streams)
        self.scenes: list[History] = []
        self.skipped_comparisons = {PARTICIPANTS: 0, PLACES: 0}
        """The comparisons of the documents made so far that were not made because nothing
        told their two mentions apart (Jon's ruling WM.74, stage c5a), of participants and of
        places."""
        self.other_scalar_comparisons = {PARTICIPANTS: 0, PLACES: 0}
        """The comparisons of the documents made so far that were made on another dimension
        than the one first drawn, because nothing told the two mentions apart on the first
        (Jon's ruling 3 of WM.75, stage c5b), of participants and of places."""
        self.redrawn_drafts = 0
        """Drafts with nothing to say that ``next_document`` drew again (stage c4a)."""
        self.frames: Counter[str] = Counter()
        """How the frames of the sentences about pair fluents with a backward word were chosen
        (stage d8b, WM.80): ``forward_by_topic`` and ``backward_by_topic`` (the document's
        topic, or the argument mentioned first, is the subject), ``forward_by_rate`` and
        ``backward_by_rate`` (drawn at ``lexicon.backward_rate``), and ``backward_only``
        (``SOMEOF`` and the backward one-partner statements, which only the backward word
        says)."""
        """Every scene of the documents made so far, in order."""
        self._proposition_ids: dict[Proposition, str] = {}
        self._made = 0
        facts = self.facts
        self._instances = self.world.instances
        self._by_level: dict[int, list[str]] = {}
        for category in facts.categories:
            self._by_level.setdefault(facts.level[category], []).append(category)
        self._children: dict[str, list[str]] = {c: [] for c in facts.categories}
        self._siblings: dict[str, list[str]] = {}
        parents: dict[str | None, list[str]] = {}
        for label, info in self.world.category.items():
            if label not in facts.named:
                continue
            parents.setdefault(info.parent, []).append(label)
            if info.parent in self._children:
                self._children[info.parent].append(label)
        for group in parents.values():
            for category in group:
                self._siblings[category] = [c for c in group if c != category]
        # The categories of places (stage c5b, ``WORLD_PHASE_C.md``, "Places in documents"):
        # topics of category documents, drawn uniformly with the categories of entities of
        # their level, with their own children and siblings in the place tree.
        for category in facts.place_categories:
            self._by_level.setdefault(facts.place_level[category], []).append(category)
            self._children[category] = []
        place_parents: dict[str | None, list[str]] = {}
        for label, info in self.world.place_category.items():
            if label not in facts.named:
                continue
            place_parents.setdefault(info.parent, []).append(label)
            if info.parent in self._children:
                self._children[info.parent].append(label)
        for group in place_parents.values():
            for category in group:
                self._siblings[category] = [c for c in group if c != category]
        # The topics of feature documents: the features, the event types, and the fluents of
        # the entities; then (stage c5b) the place properties and parts, the place event types
        # with a verb, and the pair fluents with a preposition.
        self._feature_topics = (
            facts.features[IS]
            + facts.features[HAS]
            + facts.features[CAN]
            + facts.verbs
            + facts.base_fluents
            + facts.numeric_fluents
            + facts.place_features[IS]
            + facts.place_features[HAS]
            + facts.place_verbs
            + facts.pair_prepositions
            # stage d10 (WM.91): the shared part properties, "long", whose documents say which
            # categories have which kinds of part with the property
            + (facts.part_adjectives if config.propositions.part_class_facts else ())
        )
        self._available: dict[str, dict[str, tuple[tuple, ...]]] = {}
        self._tense = config.propositions.event_tense
        self._derived_fluents = tuple(f for f in facts.fluents if f in self.world.derived_fluents)

    # Documents -------------------------------------------------------------------------------

    def generate(self, count: int | None = None) -> list[Document]:
        """The next ``count`` documents: by default, ``documents.count`` of them."""
        count = self.config.documents.count if count is None else count
        return [self.next_document() for _ in range(count)]

    def __iter__(self) -> Iterator[Document]:
        while True:
            yield self.next_document()

    def next_document(self) -> Document:
        number = self._made + 1
        label = f"{DOCUMENT_PREFIX}{number}"
        rngs = {
            name: self.streams.substream(name, label)
            for name in (
                "documents",
                "propositions",
                "mentions",
                "grammar",
                "comparatives",
                "frames",
                "carried",
            )
        }
        mix = self.config.documents.mix
        weights = np.array([mix[kind] for kind in DOCUMENT_TYPES], dtype=float)
        makers = {
            CATEGORY: self._category_document,
            FEATURE: self._feature_document,
            ENTITY: self._narrative,
            SITUATIONAL: self._narrative,
        }
        for attempt in range(_MAX_REDRAWS):
            kind = DOCUMENT_TYPES[int(rngs["documents"].choice(4, p=weights / weights.sum()))]
            if kind in (ENTITY, SITUATIONAL):
                # a narrative drawn again takes its scenes from a fresh part of the scene
                # stream (stage c4a): a scene is drawn from the part named by its number, so
                # the scene a rejected draft had, one with no event or with nothing a word can
                # report, would come back whatever the new seed, and the redraws would never end
                draft = self._narrative(kind, rngs, attempt)
            else:
                draft = makers[kind](kind, rngs)
            if draft is not None and draft.items:
                break
            self.redrawn_drafts += 1
        else:
            raise CorpusError(
                f"no document with a sentence could be made for {label}: the world, the "
                "lexicon, or the document settings leave nothing to say"
            )
        self._made = number
        self.scenes += draft.scenes
        if draft.mentions is not None:
            for skipped in draft.mentions.skipped_comparisons:
                self.skipped_comparisons[skipped] += 1
            for moved in draft.mentions.other_scalar_comparisons:
                self.other_scalar_comparisons[moved] += 1
        return self._realize(label, draft, rngs["grammar"])

    def _realize(self, label: str, draft: _Draft, rng: np.random.Generator) -> Document:
        mentions = draft.mentions
        referents = {} if mentions is None else mentions.referents
        mode = self.config.propositional_referents
        descriptions = self.config.propositional_descriptions
        sentences = []
        for number, item in enumerate(draft.items, start=1):
            plan = item.plan or plan_for(
                self.facts, item.proposition, bare=item.bare, low=item.low, frame=item.frame
            )
            proposition = item.proposition
            identifier = self._proposition_ids.setdefault(
                proposition, f"{PROPOSITION_PREFIX}{len(self._proposition_ids) + 1}"
            )
            proposition = dataclasses.replace(proposition, id=identifier)
            sentence = self.realizer.realize(plan, rng)
            form = logical_form(plan, proposition, referents, self.config.scalar_z, self.truth.cuts)
            sentences.append(
                DocumentSentence(
                    label=f"{label}{SENTENCE_INFIX}{number}",
                    section=item.section,
                    proposition=proposition,
                    sentence=sentence,
                    logical_form=form,
                    propositional=propositional(form, mode, descriptions),
                    readings=readings(sentence.tree, self.lexicon, self.config),
                    coreference=tuple(referents.get(r) for r, _ in sentence.referents),
                    distinguished=tuple(
                        None if mentions is None else mentions.distinguished(phrase)
                        for phrase in sentence.phrases
                    ),
                    strength=item.strength,
                    frame=self.frame_record(plan),
                )
            )
        return Document(
            label=label,
            type=draft.type,
            topic=draft.topic,
            scenes=draft.scenes,
            referents={r: instance for instance, r in referents.items()},
            sentences=tuple(sentences),
            drawn_length=draft.length,
        )

    def _length(self, kind: str, rng: np.random.Generator) -> int:
        limits = self.config.documents.sentences[kind]
        return int(rng.integers(limits.min, limits.max + 1))

    # Frames (stage d8b, WM.80) ---------------------------------------------------------------

    def has_frames(self, label: str) -> bool:
        """Whether a prepositional predicate's label is a pair fluent between entities with a
        backward word: a sentence about it has a frame, which its record notes."""
        world = self.world
        return (
            world.is_pair_fluent(label)
            and not world.is_location_fluent(label)
            and backward_concept(label) in self.facts.named
        )

    def frame_record(self, plan: SentencePlan) -> str | None:
        """The frame a sentence's record notes: that of its prepositional predicate, when the
        pair fluent has a backward word; None otherwise, so that a corpus without backward words
        writes the records of before."""
        predication = plan.predication
        if predication.prepositional and self.has_frames(predication.label):
            return predication.frame
        return None

    def _frame(
        self,
        frames: np.random.Generator,
        first: str,
        second: str,
        mentions: Mentions,
        topic: str | None,
    ) -> str:
        """The frame of a pair state between two entities (WM.80): the document's topic, or
        the argument mentioned before the other, is the subject; where neither applies, the
        backward frame at ``lexicon.backward_rate`` from the document's part of the frames
        stream."""
        chosen: str | None = None
        if topic == first:
            chosen = FORWARD
        elif topic == second:
            chosen = BACKWARD
        else:
            order = list(mentions.referents)
            if first in order and (second not in order or order.index(first) < order.index(second)):
                chosen = FORWARD
            elif second in order:
                chosen = BACKWARD
        if chosen is not None:
            self.frames[f"{chosen}_by_topic"] += 1
            return chosen
        chosen = BACKWARD if frames.random() < self.config.lexicon.backward_rate else FORWARD
        self.frames[f"{chosen}_by_rate"] += 1
        return chosen

    def _class_frame(self, frames: np.random.Generator, fact: Proposition) -> str:
        """The frame of a class-level sentence (WM.80): a ``SOMEOF`` statement and a backward
        one-partner statement are backward, the only way to say them; a causal statement with
        a pair literal on a pair fluent with a backward word that is not symmetric is backward
        at ``lexicon.backward_rate``, when the other role can be its subject; everything else
        is forward."""
        predicate = fact.predicate
        if fact.profile:
            if predicate.form == BACKWARD_PARTNERS:
                self.frames["backward_only"] += 1
                return BACKWARD
            return FORWARD
        if fact.link:
            # a link statement (stage d9b) is backward at the rate when its predicate's symbol
            # is a pair fluent with a backward word that is not symmetric: "things that things
            # hold are carried by them"
            label = predicate.label
            if not self.has_frames(label) or self.world.symmetric(label):
                return FORWARD
            chosen = BACKWARD if frames.random() < self.config.lexicon.backward_rate else FORWARD
            self.frames[f"{chosen}_by_rate"] += 1
            return chosen
        if not (fact.causal and predicate.pair_literal):
            return FORWARD
        label = predicate.label
        if is_someof_label(label):
            self.frames["backward_only"] += 1
            return BACKWARD
        if is_with_label(label):
            # a form-2 fact (stage d11a): SOMEOF ... WITH only the backward word says
            if with_parts(label)[1]:
                self.frames["backward_only"] += 1
                return BACKWARD
            return FORWARD
        if is_some_label(label) or is_same_label(label) or is_computed_pair_label(label):
            return FORWARD  # a computed fact has no backward word (stage d9b)
        assert isinstance(fact.subject, EventTerm)
        swapped = dataclasses.replace(fact.subject, role=other_role(fact.subject.role))
        if (
            not self.has_frames(label)
            or self.world.symmetric(label)
            or not realizable_condition(swapped)
        ):
            return FORWARD
        chosen = BACKWARD if frames.random() < self.config.lexicon.backward_rate else FORWARD
        self.frames[f"{chosen}_by_rate"] += 1
        return chosen

    # Class-level facts -----------------------------------------------------------------------

    @staticmethod
    def _key(proposition: Proposition) -> tuple:
        """What a proposition says, apart from how strongly: a document says it once."""
        return (proposition.subject, proposition.predicate, proposition.negative)

    def _section(self, fact: Proposition) -> str:
        kind = fact.predicate.kind
        if fact.link:
            return LINK_SECTION
        if fact.profile:
            return PROFILE_SECTION
        if fact.causal:
            return CAUSAL
        if fact.rule is not None:
            return RULE
        if kind == MEMBER:
            return MEMBERSHIP
        if kind in (VERB, PLACE_EVENT, PLACE_RELATION):
            return RELATION
        if kind in (COMPARISON, COMPARATIVE) or fact.quantifier == MOST:
            return CHARACTERISTIC
        return DEFINING if fact.quantifier in UNIVERSALS else RARER

    def _restricted(self, rng: np.random.Generator, term: CategoryTerm) -> CategoryTerm:
        """A category term with a restriction, at ``propositions.restriction_rate``, and a
        relative clause, at ``mention.relative_clauses.rate``."""
        if rng.random() < self.config.propositions.restriction_rate:
            term = self.facts.draw_restriction(rng, term) or term
        if self.clauses.enabled and rng.random() < self.clauses.settings.rate:
            term = self.facts.draw_clause(rng, term) or term
        return term

    def _fits(self, proposition: Proposition) -> bool:
        """Whether a class-level sentence stays within ``mention.max_content_words``, and says
        nothing twice: its predicate is no part of its subject's restriction."""
        subject = proposition.subject
        assert isinstance(subject, CategoryTerm)
        said = [x.feature for x in subject.restriction] + [c.label for c in subject.clauses]
        if proposition.predicate.label in said:
            return False
        limit = self.config.mention.max_content_words
        return content_words(plan_for(self.facts, proposition)) <= limit

    def _bare(self, rng: np.random.Generator, fact: Proposition) -> bool:
        """Whether a class-level fact is said with a bare plural: always when the language has
        no word for its quantifier, and otherwise at the generic rate when the bare plural can
        express it."""
        if fact.quantifier is None or fact.quantifier not in self.truth.sayable:
            return True
        if not self.truth.bare_plural_expresses(fact):
            return False
        return bool(rng.random() < self.config.quantifiers.generic_rate)

    def _stated(
        self,
        rng: np.random.Generator,
        fact: Proposition,
        section: str | None = None,
        follows: bool = False,
        low: bool = False,
    ) -> _Item:
        """The planned sentence of a class-level fact, with its quantifier word or bare. ``low``
        says a comparison fact with the low pole's word."""
        kind = fact.predicate.kind
        strength = {COMPARISON: POLE, COMPARATIVE: COMPARATIVE_STRENGTH}.get(kind, fact.quantifier)
        return _Item(
            section or self._section(fact),
            fact,
            None,
            follows,
            strength,
            self._bare(rng, fact),
            low,
        )

    def _first_fact(
        self,
        rng: np.random.Generator,
        candidates: Sequence[tuple[CategoryTerm, Predicate]],
        negative: bool,
        stated: set,
    ) -> Proposition | None:
        """The fact of the first candidate, in a random order, that has one: the strongest true
        proposition of the wanted polarity that the document has not stated yet. The polarity
        is kept, so that the share of negative sentences stays at the negation rate: when the
        facts of one polarity run out, the document says something else, or ends."""
        facts = self.facts

        def fact_of(index: int) -> Proposition | None:
            subject, predicate = candidates[index]
            fact = facts.class_fact(subject, predicate, negative)
            if fact is not None and self._key(fact) not in stated and self._fits(fact):
                return fact
            return None

        if not self.config.quantifiers.weighted:
            for index in rng.permutation(len(candidates)):
                fact = fact_of(int(index))
                if fact is not None:
                    return fact
            return None
        # With weights, a fact is chosen with a probability proportional to the weight of its
        # quantifier: a candidate is drawn uniformly, and kept at its weight over the largest.
        top = max(self.config.quantifiers.weights.values())
        left = list(range(len(candidates)))
        found: dict[int, Proposition | None] = {}
        while left:
            position = int(rng.integers(len(left)))
            index = left[position]
            if index not in found:
                found[index] = fact_of(index)
            fact = found[index]
            weight = 0.0 if fact is None else self._weight(fact)
            if weight == 0:
                left[position] = left[-1]
                left.pop()
            elif rng.random() < weight / top:
                return fact
        return None

    def _weight(self, fact: Proposition) -> float:
        """The weight of a fact's quantifier (``quantifiers.weights``). A scalar pole takes no
        quantifier word, and has the weight 1."""
        if fact.quantifier is None:
            return 1.0
        return self.config.quantifiers.weights.get(fact.quantifier, 1.0)

    def _weight_allows(
        self, rng: np.random.Generator, fact: Proposition, other: Proposition
    ) -> bool:
        """Whether a chosen fact can give way to another one, which says the same of a narrower
        subject. With quantifier weights, a fact of another quantifier takes its place with a
        probability of the ratio of the two weights, so the weights still hold."""
        if not self.config.quantifiers.weighted or fact.quantifier == other.quantifier:
            return True
        return bool(rng.random() * self._weight(fact) < self._weight(other))

    def _negative(self, rng: np.random.Generator) -> bool:
        return bool(rng.random() < self.config.propositions.negation_rate[CLASS])

    def _feature_predicates(self, term: CategoryTerm) -> list[Predicate]:
        """The one-place predicates that a fact about a category can have, apart from
        membership. A scalar pole is a statement about the category itself, so a restricted
        term takes none."""
        return [
            predicate
            for predicate in self.facts.class_predicates(term.category, patients=())
            if predicate.kind != MEMBER
            and not (predicate.kind == COMPARISON and (term.restriction or term.clauses))
            and not self.facts.restates_part(term, predicate)
        ]

    def _membership_candidates(
        self, topic: str, negative: bool
    ) -> list[tuple[CategoryTerm, Predicate]]:
        facts = self.facts
        if negative:
            # a category of the topic's own tree: of entities, or (stage c5b) of places
            return [
                (CategoryTerm(topic), Predicate(MEMBER, c))
                for c in facts.categories_like(topic)
                if facts.level_of(c) <= facts.level_of(topic) and self.truth.disjoint(topic, c)
            ]
        above = [
            (CategoryTerm(topic), Predicate(MEMBER, a))
            for a in self.truth.ancestors(topic)
            if a in facts.named
        ]
        below = [(CategoryTerm(c), Predicate(MEMBER, topic)) for c in self._children[topic]]
        return above + below

    def _membership_fact(
        self, rng: np.random.Generator, topic: str, negative: bool, stated: set
    ) -> Proposition | None:
        # a positive fact names a category above or below, and a negative one a category apart
        return self._first_fact(rng, self._membership_candidates(topic, negative), negative, stated)

    def _relation_candidates(
        self, topic: CategoryTerm, as_agent: bool
    ) -> list[tuple[CategoryTerm, Predicate]]:
        facts = self.facts
        if facts.is_place_category(topic.category):
            # a category of places (stage c5b) is the patient of the place event types with a
            # verb, with a category of entities as the agent ("owls can go to deserts"), and
            # the agent of nothing; since stage d9b (WM.83) it is next to, and is what another
            # category of places is next to, when the adjacency relation has a preposition
            relation = self._adjacency
            if as_agent:
                if relation is None:
                    return []
                return [
                    (topic, Predicate(PLACE_RELATION, relation, CategoryTerm(other)))
                    for other in facts.place_categories
                ]
            found: list[tuple[CategoryTerm, Predicate]] = [
                (CategoryTerm(other), Predicate(PLACE_EVENT, verb, topic))
                for verb in facts.place_verbs
                for other in facts.categories
            ]
            if relation is not None:
                found += [
                    (CategoryTerm(other), Predicate(PLACE_RELATION, relation, topic))
                    for other in facts.place_categories
                ]
            return found
        pairs = [(verb, other) for verb in facts.verbs for other in facts.categories]
        if as_agent:
            # the facts about the two-place event types ("owls eat mice"), and (Jon's ruling 1
            # of WM.76) the capacity facts about places with the topic as the agent ("owls can
            # go to deserts"): one pool, drawn the same way
            return [
                (topic, Predicate(VERB, verb, CategoryTerm(other))) for verb, other in pairs
            ] + [
                (topic, Predicate(PLACE_EVENT, verb, CategoryTerm(place)))
                for verb in facts.place_verbs
                for place in facts.place_categories
            ]
        return [(CategoryTerm(other), Predicate(VERB, verb, topic)) for verb, other in pairs]

    def _relation_fact(
        self, rng: np.random.Generator, topic: CategoryTerm, negative: bool, stated: set
    ) -> Proposition | None:
        """A relation fact with the topic as agent or as patient, each with the same chance.
        With a category of entities as the agent, the fact is about a two-place event type or
        (Jon's ruling 1 of WM.76) a capacity fact about a category of places."""
        as_agent = bool(rng.random() < 0.5)
        for agent_role in (as_agent, not as_agent):
            candidates = self._relation_candidates(topic, agent_role)
            fact = self._first_fact(rng, candidates, negative, stated)
            if fact is not None:
                return fact
        return None

    def _contrast(
        self, rng: np.random.Generator, topic: str, fact: Proposition, stated: set
    ) -> Proposition | None:
        """The matching fact about a sibling of the topic: the same predicate, with the opposite
        polarity. A fact has a contrast when it is a strong one (a universal, ``most``, or a
        scalar pole) about the plain topic, and the sibling's fact is strong too."""
        subject, predicate = fact.subject, fact.predicate
        plain = CategoryTerm(topic)
        strong = predicate.kind == COMPARISON or fact.quantifier in _STRONG
        if not strong or predicate.kind in (MEMBER, COMPARATIVE):
            return None
        as_subject = subject == plain
        as_patient = predicate.patient == plain
        if not (as_subject or as_patient):
            return None
        siblings = self._siblings.get(topic, [])
        for index in rng.permutation(len(siblings)):
            sibling = CategoryTerm(siblings[int(index)])
            if as_subject:
                other = self.facts.class_fact(sibling, predicate, not fact.negative)
            else:
                other = self.facts.class_fact(
                    subject, dataclasses.replace(predicate, patient=sibling), not fact.negative
                )
            if other is None or self._key(other) in stated or self._weight(other) == 0:
                continue
            if predicate.kind == COMPARISON or other.quantifier in _STRONG:
                return other
        return None

    # Comparison facts ------------------------------------------------------------------------

    def _comparison_candidates(self, topic: str) -> list[tuple[str, str]]:
        """The partner and the scalar of every comparison fact a document about a category
        could state."""
        facts = self.facts
        partners = facts.comparison_partners(topic)
        scalars = facts.place_scalars if facts.is_place_category(topic) else facts.scalars
        return [(partner, scalar) for partner in partners for scalar in scalars]

    def _comparison_fact(
        self, rng: np.random.Generator, topic: str, stated: set
    ) -> tuple[Proposition, bool] | None:
        """A comparison fact about the topic that the document has not stated: a partner and a
        scalar in a random order, the first pair whose means differ. With it, whether the fact
        is said with the low pole's word: the topic stays the subject, so the word follows the
        direction of the comparison."""
        candidates = self._comparison_candidates(topic)
        for index in rng.permutation(len(candidates)):
            partner, scalar = candidates[int(index)]
            fact = self.facts.comparison_fact(topic, partner, scalar)
            if fact is None or self._key(fact) in stated or not self._fits(fact):
                continue
            assert isinstance(fact.subject, CategoryTerm)
            return fact, fact.subject.category != topic
        return None

    def _order(self, rng: np.random.Generator, items: list[_Item]) -> list[_Item]:
        """The sentences of an encyclopedic document in the template order, moved toward a
        random order by ``documents.shuffle``. A sibling contrast stays after its fact."""
        units: list[list[_Item]] = []
        for item in items:
            if item.follows and units:
                units[-1].append(item)
            else:
                units.append([item])
        units.sort(key=lambda unit: TEMPLATE.index(unit[0].section))
        shuffle = self.config.documents.shuffle
        draws = rng.random(len(units))
        keys = [
            (1 - shuffle) * index / len(units) + shuffle * float(draws[index])
            for index in range(len(units))
        ]
        ordered = sorted(range(len(units)), key=lambda index: (keys[index], index))
        return [item for index in ordered for item in units[index]]

    # The kinds of content of a category document ----------------------------------------------

    def _available_facts(self, topic: str) -> dict[str, tuple[tuple, ...]]:
        """The keys of the facts of each kind that a document about a category could state, for
        the plain topic: membership facts, facts about the topic, facts about its subcategories,
        and relation facts in both roles. Computed once per category."""
        if topic not in self._available:
            facts = self.facts
            found: dict[str, list[tuple]] = {kind: [] for kind in CONTENT_KINDS}

            def keys(candidates, negative: bool) -> list[tuple]:
                return [
                    self._key(fact)
                    for subject, predicate in candidates
                    if (fact := facts.class_fact(subject, predicate, negative)) is not None
                    and self._fits(fact)
                ]

            for negative in (False, True):
                found[MEMBERSHIP] += keys(self._membership_candidates(topic, negative), negative)
                term = CategoryTerm(topic)
                found[TOPIC] += keys([(term, p) for p in self._feature_predicates(term)], negative)
                for child in self._children[topic]:
                    child_term = CategoryTerm(child)
                    found[SUBCATEGORY] += keys(
                        [(child_term, p) for p in self._feature_predicates(child_term)], negative
                    )
                for as_agent in (True, False):
                    found[RELATION] += keys(self._relation_candidates(term, as_agent), negative)
            for partner, scalar in self._comparison_candidates(topic):
                fact = facts.comparison_fact(topic, partner, scalar)
                if fact is not None and self._fits(fact):
                    found[COMPARISON_KIND].append(self._key(fact))
            self._available[topic] = {kind: tuple(found[kind]) for kind in CONTENT_KINDS}
        return self._available[topic]

    def _draw_content(
        self, rng: np.random.Generator, topic: str, kinds: list[str], stated: set
    ) -> str | None:
        """The kind of content of the next sentence of a category document: with
        ``documents.relation_fact_share``, a relation fact at that share and the other kinds
        among the rest; otherwise every kind by its weight, proportional to the facts of that
        kind still left to state, or equal. None when no fact is left."""
        settings = self.config.documents
        share = settings.relation_fact_share
        others = [k for k in kinds if k != RELATION]
        if share is not None and RELATION in kinds:
            if rng.random() < share:
                return RELATION
            kinds = others
        if settings.content_kind_weights == "equal":
            return kinds[int(rng.integers(len(kinds)))] if kinds else None
        available = self._available_facts(topic)
        counts = np.array(
            [sum(key not in stated for key in available[kind]) for kind in kinds], dtype=float
        )
        if counts.sum() == 0:
            return None
        return kinds[int(rng.choice(len(kinds), p=counts / counts.sum()))]

    @property
    def _adjacency(self) -> str | None:
        """The adjacency relation between places when a class-level fact can be about it
        (stage d9b, WM.83): it has a preposition, and ``propositions.adjacency_facts`` is on."""
        if not self.config.propositions.adjacency_facts:
            return None
        return self.facts.place_relation

    def _has_relations(self, topic: str) -> bool:
        """Whether a category has relation facts to state at all: for a category of places
        (stage c5b), the place event types with a verb and a category of entities as the agent,
        or (stage d9b) the adjacency relation with a preposition; for a category of entities,
        the two-place event types with a word, or (Jon's ruling 1 of WM.76) the place event
        types with a verb and a category of places as the patient."""
        places = bool(self.facts.place_verbs)
        if self.facts.is_place_category(topic):
            return bool(places and self.facts.categories) or self._adjacency is not None
        return bool(self.facts.verbs or (places and self.facts.place_categories))

    def _category_document(self, kind: str, rngs: dict[str, np.random.Generator]) -> _Draft:
        rng, facts_rng = rngs["documents"], rngs["propositions"]
        weights = np.array(
            [
                weight if level in self._by_level else 0.0
                for level, weight in enumerate(self.config.documents.topic_level_weights, start=1)
            ]
        )
        if weights.sum() == 0:
            return _Draft(kind, "", [])
        level = int(rng.choice(len(weights), p=weights / weights.sum())) + 1
        topic = self._by_level[level][int(rng.integers(len(self._by_level[level])))]
        length = self._length(kind, rng)
        children = self._children[topic]
        kinds = [MEMBERSHIP, TOPIC]
        if children:
            kinds.append(SUBCATEGORY)
        if self._has_relations(topic):
            kinds.append(RELATION)
        if self._comparison_candidates(topic):
            kinds.append(COMPARISON_KIND)
        rate = self.config.documents.sibling_contrast_rate
        items: list[_Item] = []
        stated: set = set()
        for _ in range(4 * length + 20):
            if len(items) >= length:
                break
            content = self._draw_content(facts_rng, topic, kinds, stated)
            if content is None:
                break
            negative = self._negative(facts_rng)
            low = False
            if content == MEMBERSHIP:
                fact = self._membership_fact(facts_rng, topic, negative, stated)
            elif content == RELATION:
                term = self._restricted(facts_rng, CategoryTerm(topic))
                fact = self._relation_fact(facts_rng, term, negative, stated)
            elif content == COMPARISON_KIND:
                compared = self._comparison_fact(facts_rng, topic, stated)
                fact, low = (None, False) if compared is None else compared
            else:
                category = topic
                if content == SUBCATEGORY:
                    category = children[int(facts_rng.integers(len(children)))]
                term = self._restricted(facts_rng, CategoryTerm(category))
                candidates = [(term, p) for p in self._feature_predicates(term)]
                fact = self._first_fact(facts_rng, candidates, negative, stated)
            if fact is None:
                continue
            stated.add(self._key(fact))
            items.append(self._stated(facts_rng, fact, low=low))
            if len(items) < length and facts_rng.random() < rate:
                contrast = self._contrast(facts_rng, topic, fact, stated)
                if contrast is not None:
                    stated.add(self._key(contrast))
                    items.append(self._stated(facts_rng, contrast, CONTRAST, True))
        return _Draft(kind, topic, self._order(rng, items), length=length)

    def _feature_document(self, kind: str, rngs: dict[str, np.random.Generator]) -> _Draft:
        rng, facts_rng = rngs["documents"], rngs["propositions"]
        facts = self.facts
        if not self._feature_topics:
            return _Draft(kind, "", [])
        topic = self._feature_topics[int(rng.integers(len(self._feature_topics)))]
        length = self._length(kind, rng)
        is_verb = topic in facts.verbs
        is_fluent = topic in facts.base_fluents or topic in facts.numeric_fluents
        # stage c5b: a pair fluent with a preposition, a place event type with a verb, and a
        # place property or part are topics too
        is_pair = topic in facts.pair_prepositions
        is_place_verb = topic in facts.place_verbs
        place_kind = next((k for k in (IS, HAS) if topic in facts.place_features[k]), None)
        # stage d10: a shared part property, with the gated features that carry it
        is_part_adjective = topic in facts.part_adjectives
        gated = [f for f in facts.part_properties if part_and_property(f)[1] == topic]
        rules: list[Proposition] = []
        causal: list[Proposition] = []
        profiles: list[Proposition] = []
        links: list[Proposition] = []
        topic_kind = VERB
        if is_pair:
            # a document about a pair fluent (``WORLD_PHASE_C.md``, "Feature documents about a
            # pair fluent"): its profile statement, if it has one, then the causal statements
            # about the event types that add it, delete it, and need it, its SAME and SOME
            # statements among them
            profiles = list(facts.profile_statements(topic))
            links = list(facts.link_statements(topic))
            causal = list(facts.causal_statements(pair_fluent=topic))
        elif is_fluent:
            causal = list(facts.causal_statements(fluent=topic))
        elif is_part_adjective:
            # a document about a shared part property (stage d10, WM.91): the rule statements
            # that read a part property with it, "things with long wings can fly"
            rules = list(dict.fromkeys(r for f in gated for r in facts.rule_statements_reading(f)))
        elif not (is_verb or is_place_verb or place_kind):
            topic_kind = next(k for k in (IS, HAS, CAN) if topic in facts.features[k])
            rules = list(
                dict.fromkeys(facts.rule_statements(topic) + facts.rule_statements_reading(topic))
            )
        elif place_kind:
            # a document about a place feature holds the rule statements about places (stage
            # d8a, WM.78): the terms that make the feature true, and those it is a literal of
            rules = list(
                dict.fromkeys(facts.rule_statements(topic) + facts.rule_statements_reading(topic))
            )
        if is_verb or is_place_verb or topic_kind == CAN:
            causal = list(facts.causal_statements(event_type=topic))
        categories = facts.categories
        statements_only = is_fluent or is_pair
        if statements_only:
            candidates = []
        elif is_verb:
            candidates = [
                (CategoryTerm(agent), Predicate(VERB, topic, CategoryTerm(patient)))
                for agent in categories
                for patient in categories
            ]
        elif is_place_verb:
            # the capacity facts about the places: a category of entities as the agent, a
            # category of places as the patient
            candidates = [
                (CategoryTerm(agent), Predicate(PLACE_EVENT, topic, CategoryTerm(place)))
                for agent in categories
                for place in facts.place_categories
            ]
        elif place_kind:
            # which categories of places have the place feature, and which lack it
            candidates = [
                (CategoryTerm(c), Predicate(place_kind, topic)) for c in facts.place_categories
            ]
        elif is_part_adjective:
            # which categories have which kinds of part with the property (stage d10): "birds
            # have long wings", "dogs do not have long legs"; where the fixed test does not fix
            # the part present for the category, the subject is the members with the part,
            # "dogs with tails have long tails"
            candidates = []
            for c in categories:
                for f in gated:
                    part = part_and_property(f)[0]
                    term = CategoryTerm(c)
                    if not facts.truth.part_present(term, part):
                        term = CategoryTerm(c, (Literal(part),))
                    candidates.append((term, Predicate(PART_PROPERTY_KIND, f)))
        else:
            candidates = [(CategoryTerm(c), Predicate(topic_kind, topic)) for c in categories]
        rule_rate = self.config.propositions.rule_statement_rate
        causal_rate = self.config.propositions.causal_statement_rate
        items: list[_Item] = []
        stated: set = set()
        for _ in range(4 * length + 20):
            if len(items) >= length:
                break
            left = [r for r in rules if self._key(r) not in stated]
            causal_left = [c for c in causal if self._key(c) not in stated]
            profiles_left = [c for c in profiles if self._key(c) not in stated]
            links_left = [c for c in links if self._key(c) not in stated]
            fact: Proposition | None
            if profiles_left:
                # the profile statement of a pair fluent comes first (stage c5b)
                fact = profiles_left[0]
            elif links_left:
                # then its link statements (stage d9b, WM.82), in link order
                fact = links_left[0]
            elif statements_only:
                # a document about a fluent, or about a pair fluent, holds causal statements
                # alone, one per sentence, until it reaches its length or has stated every
                # statement about its topic
                if not causal_left:
                    break
                fact = causal_left[int(facts_rng.integers(len(causal_left)))]
            elif causal_left and facts_rng.random() < causal_rate:
                fact = causal_left[int(facts_rng.integers(len(causal_left)))]
            elif left and facts_rng.random() < rule_rate:
                fact = left[int(facts_rng.integers(len(left)))]
            else:
                negative = self._negative(facts_rng)
                fact = self._first_fact(facts_rng, candidates, negative, stated)
                if fact is not None:
                    # the same fact about a restricted subject, when there is one
                    assert isinstance(fact.subject, CategoryTerm)
                    term = self._restricted(facts_rng, fact.subject)
                    if term != fact.subject:
                        narrowed = facts.class_fact(term, fact.predicate, fact.negative)
                        if (
                            narrowed is not None
                            and self._key(narrowed) not in stated
                            and self._fits(narrowed)
                            and self._weight_allows(facts_rng, fact, narrowed)
                        ):
                            fact = narrowed
            if fact is None:
                continue
            stated.add(self._key(fact))
            item = self._stated(facts_rng, fact)
            item.frame = self._class_frame(rngs["frames"], fact)
            items.append(item)
        return _Draft(kind, topic, self._order(rng, items), length=length)

    # Facts for the test sets -----------------------------------------------------------------

    def draw_class_fact(
        self,
        rng: np.random.Generator,
        kinds: Sequence[str] = CONTENT_KINDS,
        predicate_kinds: Sequence[str] | None = None,
    ) -> tuple[Proposition, bool] | None:
        """One true class-level proposition, drawn the way an encyclopedic document draws a
        sentence, for the test sets, with whether it is said with a bare plural. The topic is a
        category, drawn by ``documents.topic_level_weights``. The kind of content is drawn among
        ``kinds``, each with the same chance: a membership fact, a fact about the topic, a fact
        about a subcategory, a relation fact, a comparison fact, or a rule statement. The
        polarity, the restriction, and the bare plural are drawn at their rates. None when the
        draw gives no fact."""
        weights = np.array(
            [
                weight if level in self._by_level else 0.0
                for level, weight in enumerate(self.config.documents.topic_level_weights, start=1)
            ]
        )
        if weights.sum() == 0:
            return None
        level = int(rng.choice(len(weights), p=weights / weights.sum())) + 1
        topic = self._by_level[level][int(rng.integers(len(self._by_level[level])))]
        content = kinds[int(rng.integers(len(kinds)))]
        negative = self._negative(rng)
        stated: set = set()
        fact: Proposition | None
        if content == RULE:
            rules = self.facts.rule_statements()
            fact = rules[int(rng.integers(len(rules)))] if rules else None
        elif content == MEMBERSHIP:
            fact = self._membership_fact(rng, topic, negative, stated)
        elif content == RELATION:
            if not self._has_relations(topic):
                return None
            term = self._restricted(rng, CategoryTerm(topic))
            fact = self._relation_fact(rng, term, negative, stated)
        elif content == COMPARISON_KIND:
            compared = self._comparison_fact(rng, topic, stated)
            fact = None if compared is None else compared[0]
        else:
            category = topic
            if content == SUBCATEGORY:
                children = self._children[topic]
                if not children:
                    return None
                category = children[int(rng.integers(len(children)))]
            term = self._restricted(rng, CategoryTerm(category))
            candidates = [
                (term, p)
                for p in self._feature_predicates(term)
                if predicate_kinds is None or p.kind in predicate_kinds
            ]
            fact = self._first_fact(rng, candidates, negative, stated)
        return None if fact is None else (fact, self._bare(rng, fact))

    # Narratives ------------------------------------------------------------------------------

    def _narrative(
        self, kind: str, rngs: dict[str, np.random.Generator], attempt: int = 0
    ) -> _Draft:
        rng, facts_rng, mention_rng = rngs["documents"], rngs["propositions"], rngs["mentions"]
        comparative_rng = rngs["comparatives"]
        seed = self._instances[int(rng.integers(len(self._instances)))]
        count = 1
        if kind == ENTITY:
            limits = self.config.entity_scenes
            count = int(rng.integers(limits.min, limits.max + 1))
        first = len(self.scenes) + 1
        scenes = tuple(
            self.scene_generator.scene(self.streams, first + k, seed, attempt) for k in range(count)
        )
        for scene in scenes:
            self.truth.add_scene(scene)
        topic = seed if kind == ENTITY else scenes[0].label
        cast = tuple(dict.fromkeys(p for scene in scenes for p in scene.participants))
        # the places of the document's scenes (stage c4b): the referents a mention of a place
        # is told apart from, as the participants are for an entity
        places = tuple(dict.fromkeys(q for scene in scenes for q in (scene.places or ())))
        mentions = Mentions(self.rules, cast, modifiers=kind == ENTITY, places=places)
        aspects = Aspects(self.config, mention_rng)
        length = self._length(kind, rng)
        rate = self.config.documents.instance_description_rate
        items: list[_Item] = []
        stated: set = set()
        settings = self.config.documents
        settings_propositions = self.config.propositions

        def place_comparatives(known_before: set[str]) -> None:
            # a place the last sentence introduced, compared with a place mentioned before
            # (stage c4c), at documents.comparative_rate, from the comparatives stream
            for place in [q for q in mentions.referents if q not in known_before]:
                if not self.world.is_place(place) or len(items) >= length:
                    continue
                if comparative_rng.random() < settings.comparative_rate:
                    compared = self._place_comparative(
                        comparative_rng, mention_rng, place, mentions, known_before
                    )
                    if compared is not None:
                        items.append(compared)

        for scene in scenes:
            events = involving(scene, seed) if kind == ENTITY else scene_events(scene)
            for event in events:
                if len(items) >= length:
                    break
                if event.place and not mentions.nameable(event.patient or ""):
                    continue  # no noun can name the place of the move or the act
                report = self.facts.draw_event(mention_rng, event, aspects.of(event))
                if report is None:
                    continue  # no word can report the event
                known = set(mentions.referents)
                sentence = self._event_sentence(
                    mention_rng, report, event, scene, mentions, aspects
                )
                items.append(sentence)
                place_comparatives(known)
                # the participants the sentence first mentioned, in the order of first mention
                # (a place introduced by it takes no initial-state sentence: it has no fluent)
                introduced = [
                    p for p in mentions.referents if p not in known and not self.world.is_place(p)
                ]
                for participant in introduced:
                    if len(items) < length and facts_rng.random() < settings.initial_state_rate:
                        assert sentence.plan is not None
                        step = self._first_step(sentence.plan, scene, participant, event)
                        before_state = set(mentions.referents)
                        stated_state = self._initial_state(
                            facts_rng,
                            mention_rng,
                            participant,
                            scene,
                            step,
                            mentions,
                            rngs["frames"],
                            seed if kind == ENTITY else None,
                        )
                        if stated_state is not None:
                            items.append(stated_state)
                            place_comparatives(before_state)
                # a carried change or an automatic ending as the move's result (the stage d9a
                # follow-up, WM.191): at documents.carried_result_rate, from the carried
                # stream, in place of the ordinary result draw, which is skipped when it fires
                carried_stated = False
                if (
                    event.place
                    and settings.carried_result_rate > 0
                    and len(items) < length
                    and self._carried_candidates(event, scene, mentions)
                    and rngs["carried"].random() < settings.carried_result_rate
                ):
                    before_result = set(mentions.referents)
                    result = self._carried_result(
                        rngs["carried"],
                        mention_rng,
                        event,
                        scene,
                        mentions,
                        rngs["frames"],
                        seed if kind == ENTITY else None,
                    )
                    if result is not None:
                        items.append(result)
                        place_comparatives(before_result)
                        carried_stated = True
                if (
                    not carried_stated
                    and len(items) < length
                    and facts_rng.random() < settings.result_rate
                ):
                    before_result = set(mentions.referents)
                    result = self._result(
                        facts_rng,
                        mention_rng,
                        event,
                        scene,
                        mentions,
                        rngs["frames"],
                        seed if kind == ENTITY else None,
                    )
                    if result is not None:
                        items.append(result)
                        place_comparatives(before_result)
                if len(items) < length and facts_rng.random() < settings.blocked_rate:
                    blocked = self._blocked(facts_rng, mention_rng, event, scene, mentions)
                    if blocked is not None:
                        items.append(blocked)
                if (
                    event.patient is not None
                    and not event.place  # a place is compared with no entity (stage c4b)
                    and len(items) < length
                    and comparative_rng.random() < settings.comparative_rate
                ):
                    compared = self._comparative(
                        comparative_rng, mention_rng, event, scene, mentions
                    )
                    if compared is not None:
                        items.append(compared)
                if len(items) < length and facts_rng.random() < rate:
                    if kind == ENTITY:
                        about = seed
                    else:
                        # the participants of the event (a place is described apart, below)
                        taking_part = [event.agent] + (
                            [event.patient] if event.patient and not event.place else []
                        )
                        new = [p for p in taking_part if p not in known]
                        pool = new or taking_part
                        about = pool[int(facts_rng.integers(len(pool)))]
                    described = self._description(facts_rng, mention_rng, about, mentions, stated)
                    if described is not None:
                        items.append(described)
                # a description of a place the event sentence mentioned (stage c4c, Jon's
                # ruling 3 of WM.73), a newly introduced one first, at its own rate
                assert sentence.plan is not None
                mentioned_places = [
                    q
                    for q in dict.fromkeys(x.referent for x in sentence.plan.noun_phrases())
                    if self.world.is_place(q)
                ]
                if (
                    mentioned_places
                    and len(items) < length
                    and facts_rng.random() < settings.place_description_rate
                ):
                    new_places = [q for q in mentioned_places if q not in known]
                    pool = new_places or mentioned_places
                    place = pool[int(facts_rng.integers(len(pool)))]
                    # the other nameable places of the document's scenes (stage d9a): what the
                    # place can be described as a neighbor of, or as no neighbor of
                    others = (
                        [q for q in places if q != place and mentions.nameable(q)]
                        if settings_propositions.neighbor_statements
                        else []
                    )
                    described = self._place_description(
                        facts_rng, mention_rng, place, mentions, stated, others
                    )
                    if described is not None:
                        items.append(described)
        return _Draft(kind, topic, items, scenes, mentions, length)

    def _within_limit(self, plan: SentencePlan) -> bool:
        return content_words(plan) <= self.config.mention.max_content_words

    def _event_sentence(
        self,
        rng: np.random.Generator,
        report: Proposition,
        event: SceneEvent,
        scene: History,
        mentions: Mentions,
        aspects: Aspects,
    ) -> _Item:
        """The sentence that reports an event. A relative clause reports an earlier event of
        the scene."""
        events = self.truth.events_of(scene.label)
        # the earlier events of the scene, moves and acts included (stage c4b), of which a
        # relative clause may report one whose place has a noun
        earlier = [
            e
            for e in events[: events.index(event)]
            if not e.place or mentions.nameable(e.patient or "")
        ]
        known = dict(mentions.referents)
        plan: SentencePlan | None = None
        for with_clauses in (True, False):
            context = ClauseContext(
                EVENT,
                events=earlier,
                mention=lambda instance: mentions.noun_phrase(rng, instance, pronoun=False),
                used={("event", event.label), happened(event)},
                aspect=aspects.of,
            )
            subject = mentions.noun_phrase(rng, event.agent)
            if with_clauses:
                subject = self.clauses.extend(rng, subject, context)
            target = None
            if event.patient is not None:
                target = mentions.noun_phrase(rng, event.patient)
                if with_clauses:
                    target = self.clauses.extend(rng, target, context)
            predicate = report.predicate
            plan = SentencePlan(
                subject,
                Predication(
                    predicate.kind,
                    predicate.label,
                    True,
                    target,
                    event.label,
                    report.tense,
                    report.aspect,
                ),
            )
            if self._within_limit(plan):
                break
            mentions.drop_sentence(known)  # too long: say it again without relative clauses
        assert plan is not None
        mentions.end_sentence(event.agent)
        return _Item(EVENT_SECTION, report, plan)

    # States, changes, and what was possible ------------------------------------------------

    def _history_events(self, scene: History) -> dict[str, HistoryEvent]:
        return {event.label: event for step in scene.steps for event in step.events}

    def _first_step(
        self, plan: SentencePlan, scene: History, participant: str, event: SceneEvent
    ) -> int:
        """The step of the earliest event the sentence reports that the participant takes part
        in: the time point before it is where an initial-state sentence looks."""
        by_label = {e.label: e for e in self.truth.events_of(scene.label)}
        labels = [plan.predication.event]
        for phrase in plan.noun_phrases():
            if phrase.clause is not None:
                labels += [p.event for p in phrase.clause.predications]
        steps = [
            by_label[label].step
            for label in labels
            if label is not None and label in by_label and by_label[label].involves(participant)
        ]
        return min(steps) if steps else event.step

    def _timed(
        self,
        level: str,
        subject: str,
        predicate: Predicate,
        polarity: bool,
        scene: History,
        step: int,
    ) -> Proposition | None:
        candidate = Proposition(
            level,
            subject,
            predicate,
            polarity,
            scene=scene.label,
            time=time_label(step),
            tense=self._tense,
        )
        if self.truth.empty(candidate):
            # an empty truth (stage d8a, WM.92): a state of a fluent whose other value can never
            # hold, or a blocked event type that no binding can ever perform; the document says
            # nothing in its place, and the statistics count it
            return None
        proposition = self.truth.grounded(candidate)
        if proposition is None:
            raise CorpusError(f"a {level} sentence about {scene.label} at step {step} is not true")
        return proposition

    def _timed_plan(
        self,
        rng: np.random.Generator,
        proposition: Proposition,
        mentions: Mentions,
        frames: np.random.Generator | None = None,
        topic: str | None = None,
    ) -> SentencePlan:
        """The plan of a timed proposition: its subject and its patient as the document's next
        mentions, with static modifiers only. A pair state on a pair fluent with a backward
        word (stage d8b, WM.80) takes its frame from :meth:`_frame` when ``frames`` is given:
        in the backward frame the pair's second argument is the subject, mentioned first, and
        the first argument the object of the backward word."""
        assert isinstance(proposition.subject, str)
        predicate = proposition.predicate
        frame = FORWARD
        if (
            frames is not None
            and predicate.kind == PAIR_STATE
            and isinstance(predicate.patient, str)
            and self.has_frames(predicate.label)
        ):
            frame = self._frame(frames, proposition.subject, predicate.patient, mentions, topic)
        if frame == BACKWARD:
            assert isinstance(predicate.patient, str)
            subject = mentions.noun_phrase(rng, predicate.patient)
            target = mentions.noun_phrase(rng, proposition.subject)
            predication = dataclasses.replace(
                timed_predication(proposition, target), frame=BACKWARD
            )
            plan = SentencePlan(subject, predication)
            mentions.end_sentence(predicate.patient)
            return plan
        subject = mentions.noun_phrase(rng, proposition.subject)
        target = None
        if isinstance(predicate.patient, str):
            target = mentions.noun_phrase(rng, predicate.patient)
        assert proposition.scene is not None and proposition.time is not None
        plan = SentencePlan(subject, timed_predication(proposition, target))
        mentions.end_sentence(proposition.subject)
        return plan

    def _initial_state(
        self,
        facts_rng: np.random.Generator,
        rng: np.random.Generator,
        participant: str,
        scene: History,
        step: int,
        mentions: Mentions,
        frames: np.random.Generator | None = None,
        topic: str | None = None,
    ) -> _Item | None:
        """A sentence stating one of a participant's fluents at ``TIME.<step>``, a numeric pole
        (stage b3b), or (stage c4c, ``WORLD_PHASE_C.md``, "Initial states", and Jon's ruling 1
        of WM.73) its place on a location fluent with a preposition, its pair on a pair fluent
        between entities with a preposition toward an entity already mentioned (never a pair
        fluent that can never hold, Jon's ruling 3 of WM.76), or ``SAME`` with an entity
        already mentioned: the polarity at ``propositions.negation_rate.state``, the
        predicate drawn among those that have the value then (the other polarity when none
        has). A positive location state names the participant's own place, mentioned or not; a
        negative one a place of the scene already mentioned."""
        truth, world = self.truth, self.world
        predicates = [Predicate(STATE_KIND, f) for f in self.facts.fluents]
        predicates += self.facts.numeric_pole_predicates()
        # an arrangement noun (stage d10b, WM.87): "the stick was a spear", one candidate per
        # arrangement fact with a noun, beside the fact's adjective
        predicates += self.facts.arrangement_predicates()
        mentioned = list(mentions.referents)
        others = [p for p in mentioned if p in scene.participants and p != participant]
        mentioned_places = [q for q in mentioned if world.is_place(q) and q in (scene.places or ())]
        own_places = [
            truth.place_at(scene.label, step, participant, fluent)
            for fluent in self.facts.location_prepositions
        ]
        predicates += self.facts.pair_predicates(
            others,
            [q for q in dict.fromkeys(own_places + mentioned_places) if mentions.nameable(q)],
        )
        # a computed state (stage d9a, ``WORLD_PHASE_D.md``, "Instance level"): a computed fact
        # with a preposition toward an entity already mentioned, or toward a place of the
        # scene: any nameable place for a positive state ("the owl was next to the desert"),
        # a place already mentioned for a negative one, as a location state does. Each
        # computed fact is one candidate of the draw, whatever the number of its second
        # arguments, since a computed fact toward places holds toward several at once (an
        # entity at a place is next to every neighbor of that place) where a location holds
        # toward one; the second argument is drawn after the fact (WM.E566)
        computed = self.config.propositions.computed_states
        scene_places = [q for q in (scene.places or ()) if mentions.nameable(q)]

        def computed_for(polarity: bool) -> list[list[Predicate]]:
            if not computed or self.config.propositions.computed_state_weight == 0:
                return []
            places = (
                scene_places if polarity else [q for q in mentioned_places if mentions.nameable(q)]
            )
            by_fact: dict[str, list[Predicate]] = {}
            for p in self.facts.computed_predicates(others, places):
                if truth.predicate_holds(scene.label, step, participant, p) == polarity:
                    by_fact.setdefault(p.label, []).append(p)
            return list(by_fact.values())

        if not predicates and not (computed and self.facts.state_computed_prepositions):
            return None
        negative = bool(facts_rng.random() < self.config.propositions.negation_rate[STATE])
        for polarity in (not negative, negative):
            pool = [
                p
                for p in predicates
                if truth.predicate_holds(scene.label, step, participant, p) == polarity
            ]
            groups = computed_for(polarity)
            if pool or groups:
                break
        else:
            return None
        index = self._candidate_index(facts_rng, len(pool), len(groups))
        if index < len(pool):
            predicate = self._arrangement_wording(facts_rng, pool[index], pool)
        else:
            group = groups[index - len(pool)]
            predicate = group[int(facts_rng.integers(len(group)))]
        proposition = self._timed(STATE, participant, predicate, polarity, scene, step)
        if proposition is None:
            return None
        return _Item(
            INITIAL_STATE,
            proposition,
            self._timed_plan(rng, proposition, mentions, frames, topic),
        )

    def _result(
        self,
        facts_rng: np.random.Generator,
        rng: np.random.Generator,
        event: SceneEvent,
        scene: History,
        mentions: Mentions,
        frames: np.random.Generator | None = None,
        topic: str | None = None,
    ) -> _Item | None:
        """A sentence stating one change that the event's own effects made in its step: a base
        fluent the event changed, a derived fluent of a participant of the event that the
        event's own changes alone bring to its new value, or, since stage b3b, a numeric fluent
        with words that the event's own effect moved, when the step's net change (``TIME.k+1``
        against ``TIME.k``, the drift included) has the effect's direction ("became hungrier").
        A change by drift alone is never a result. None when the event changed nothing that has
        a word."""
        truth = self.truth
        named = set(self.facts.fluents)
        numeric_named = set(self.facts.numeric_fluents)
        pair_named = set(self.facts.pair_prepositions)
        recorded = self._history_events(scene)[event.label]
        candidates: list[tuple[str, Predicate, bool]] = [
            (change.entity, Predicate(STATE_KIND, change.fluent), bool(change.to))
            for change in recorded.changes
            if not change.pair and not change.numeric and change.fluent in named
        ]
        # a pair change of the event's own effects (stage c4b, WM.72): a pair between two
        # participants added or deleted, a move's new place, or the loss of the old place,
        # each said with become and the pair fluent's preposition; the second argument must
        # have a noun (a place of the scene always has one when its categories are named)
        for change in recorded.changes:
            if not change.pair or change.pair_fluent not in pair_named:
                continue
            if self.world.is_place(change.second) and not mentions.nameable(change.second):
                continue
            predicate = Predicate(PAIR_STATE, change.pair_fluent, change.second)
            candidates.append((change.first, predicate, bool(change.to)))
        step = event.step
        for change in recorded.changes:
            if change.pair or not change.numeric or change.fluent not in numeric_named:
                continue
            direction = INCREASE if float(change.to) > float(change.from_) else DECREASE
            before = truth.numeric_value(scene.label, step, change.entity, change.fluent)
            after = truth.numeric_value(scene.label, step + 1, change.entity, change.fluent)
            if (after > before and direction == INCREASE) or (
                after < before and direction == DECREASE
            ):
                predicate = Predicate(STATE_KIND, change.fluent, direction=direction)
                candidates.append((change.entity, predicate, True))
        participants = [event.agent]
        if event.patient is not None and not event.place:
            participants.append(event.patient)
        # an arrangement fact (stage d10b, WM.87) is a candidate twice, as its adjective and
        # as its noun ("the stick became a spear"), when its noun has a word and the setting is
        # on; a fact with a noun and no adjective is a candidate as the noun alone
        nouns = {p.label for p in self.facts.arrangement_predicates()}
        for entity in participants:
            for fluent in dict.fromkeys(self._derived_fluents + tuple(sorted(nouns))):
                before = truth.fluent_value(scene.label, step, entity, fluent)
                after = truth.fluent_value(scene.label, step + 1, entity, fluent)
                if before != after and truth.made_by(
                    scene.label, step, entity, fluent, event.label
                ):
                    if fluent in named:
                        candidates.append((entity, Predicate(STATE_KIND, fluent), after))
                    if fluent in nouns:
                        candidates.append((entity, Predicate(ARRANGEMENT, fluent), after))
        # the computed changes (stage d9a): one candidate per changed argument and computed
        # fact, whatever the number of second arguments whose value moved, the second argument
        # drawn after, as in the initial states (WM.E566)
        groups: list[list[tuple[str, Predicate, bool]]] = []
        if (
            self.config.propositions.computed_states
            and self.config.propositions.computed_state_weight > 0
        ):
            groups = self._computed_changes(recorded, scene, step, mentions)
        if not candidates and not groups:
            return None
        index = self._candidate_index(facts_rng, len(candidates), len(groups))
        if index < len(candidates):
            entity, predicate, value = candidates[index]
            predicate = self._arrangement_wording(
                facts_rng, predicate, [p for e, p, v in candidates if e == entity and v == value]
            )
        else:
            group = groups[index - len(candidates)]
            entity, predicate, value = group[int(facts_rng.integers(len(group)))]
        proposition = self._timed(CHANGE, entity, predicate, value, scene, step)
        if proposition is None:
            return None
        return _Item(
            RESULT, proposition, self._timed_plan(rng, proposition, mentions, frames, topic)
        )

    def _arrangement_wording(
        self, facts_rng: np.random.Generator, predicate: Predicate, pool: Sequence[Predicate]
    ) -> Predicate:
        """The wording of a drawn predicate about an arrangement fact (Jon's ruling WM.217,
        stage d11a): the fact's adjective (kind ``state``) or its noun (kind ``arrangement``).
        At ``propositions.arrangement_noun_rate`` 0.5 the draw stands, since the two wordings
        are candidates at equal weight (WM.E600), so that the corpus is the corpus of stage
        d10b; at another rate, when both wordings are in the pool, one more real decides, the
        noun below the rate. A predicate that is not about an arrangement fact, or whose other
        wording is not a candidate, is returned as drawn, so the rate never adds a sentence
        about a fact and never takes one away."""
        rate = self.config.propositions.arrangement_noun_rate
        if rate == 0.5 or predicate.kind not in (STATE_KIND, ARRANGEMENT):
            return predicate
        if predicate.direction is not None or predicate.label not in self.facts.arrangement_facts:
            return predicate
        kinds = {p.kind for p in pool if p.label == predicate.label}
        if not {STATE_KIND, ARRANGEMENT} <= kinds:
            return predicate
        noun = float(facts_rng.random()) < rate
        return dataclasses.replace(predicate, kind=ARRANGEMENT if noun else STATE_KIND)

    def _candidate_index(self, facts_rng: np.random.Generator, candidates: int, groups: int) -> int:
        """The index of the drawn candidate among ``candidates`` ordinary candidates followed by
        ``groups`` computed facts, each fact at ``propositions.computed_state_weight`` relative
        to an ordinary candidate's weight of 1 (the stage d9a follow-up, WM.197). At the weight
        1, or with no computed fact among the candidates, the draw is the uniform draw of stage
        d9a (``integers``), so that the corpus is unchanged; at another weight one uniform real
        is spread over the weighted total."""
        weight = self.config.propositions.computed_state_weight
        if weight == 1 or groups == 0:
            return int(facts_rng.integers(candidates + groups))
        total = candidates + weight * groups
        drawn = float(facts_rng.random()) * total
        if drawn < candidates:
            return int(drawn)
        return candidates + min(groups - 1, int((drawn - candidates) / weight))

    def _carried_candidates(
        self, event: SceneEvent, scene: History, mentions: Mentions
    ) -> list[tuple[str, Predicate, bool]]:
        """The pair changes a move's record holds for others (the stage d9a follow-up, WM.191):
        the carried changes of its carry group (the cause ``carried``, stage d3b) and the pairs
        its automatic endings ended (the causes ``scope`` and ``link``, stage d3a), each as a
        pair change with a preposition whose second argument has a noun, in the record's
        order."""
        pair_named = set(self.facts.pair_prepositions)
        recorded = self._history_events(scene)[event.label]
        found: list[tuple[str, Predicate, bool]] = []
        for change in recorded.changes:
            if not change.pair or change.pair_fluent not in pair_named:
                continue
            if change.cause not in (CARRIED_CAUSE, SCOPE_ORIGIN, LINK_ORIGIN):
                continue
            if self.world.is_place(change.second) and not mentions.nameable(change.second):
                continue
            predicate = Predicate(PAIR_STATE, change.pair_fluent, change.second)
            found.append((change.first, predicate, bool(change.to)))
        return found

    def _carried_result(
        self,
        carried_rng: np.random.Generator,
        rng: np.random.Generator,
        event: SceneEvent,
        scene: History,
        mentions: Mentions,
        frames: np.random.Generator | None = None,
        topic: str | None = None,
    ) -> _Item | None:
        """A result sentence stating one carried change or one ended pair of a move's record,
        drawn uniformly from the carried stream (the stage d9a follow-up, WM.191): "the mouse
        became at the meadow" when the owl that holds it moved, "the owl became not near the
        mouse" when the move ended a scoped pair. None when nothing can be said."""
        candidates = self._carried_candidates(event, scene, mentions)
        if not candidates:
            return None
        entity, predicate, value = candidates[int(carried_rng.integers(len(candidates)))]
        proposition = self._timed(CHANGE, entity, predicate, value, scene, event.step)
        if proposition is None:
            return None
        return _Item(
            RESULT, proposition, self._timed_plan(rng, proposition, mentions, frames, topic)
        )

    def _computed_changes(
        self, recorded: HistoryEvent, scene: History, step: int, mentions: Mentions
    ) -> list[list[tuple[str, Predicate, bool]]]:
        """The computed changes an event's recorded pair changes made in its step (stage d9a):
        for each computed fact with a preposition over the changed pair's pair fluent, each
        argument whose row the change touches (the first argument of a ``VIA`` fact, the second
        of a ``VIAOF`` fact, both of a ``PARTNERS`` fact, and both for a symmetric pair fluent)
        toward each participant of the scene, or each nameable place of the scene, with which
        the fact's value at ``TIME.<step+1>`` differs from its value at ``TIME.<step>``: "the
        owl became next to the desert" after a move. A carried change and an automatic ending
        count, since the move records them. The changes are grouped by argument and fact, one
        group per candidate of the result draw."""
        truth, world = self.truth, self.world
        definition = world.definition
        scene_places = [q for q in (scene.places or ()) if mentions.nameable(q)]
        found: dict[tuple[str, str], list[tuple[str, Predicate, bool]]] = {}
        seen: set[tuple[str, str, str]] = set()
        for change in recorded.changes:
            if not change.pair:
                continue
            for label in self.facts.state_computed_prepositions:
                fact = definition.computed_fact(label)
                if fact.pair_fluent != change.pair_fluent:
                    continue
                if fact.form == CHAIN:
                    # a chain fact (stage d11a): a pair change anywhere on the chain can change
                    # it between any two participants, so every participant's row is read
                    firsts = [p for p in scene.participants if not world.is_place(p)]
                elif fact.form == PARTNERS_RELATED or world.symmetric(change.pair_fluent):
                    firsts = [change.first, change.second]
                elif fact.direction == "backward":
                    firsts = [change.second]
                else:
                    firsts = [change.first]
                toward_places = world.signature(label)[1] == PLACE_SORT
                for first in firsts:
                    if world.is_place(first) or first not in scene.participants:
                        continue
                    targets = (
                        scene_places
                        if toward_places
                        else [p for p in scene.participants if p != first]
                    )
                    for target in targets:
                        if (first, label, target) in seen:
                            continue
                        seen.add((first, label, target))
                        before = truth.pair_holds_at(scene.label, step, label, first, target)
                        after = truth.pair_holds_at(scene.label, step + 1, label, first, target)
                        if before != after:
                            found.setdefault((first, label), []).append(
                                (first, Predicate(COMPUTED_STATE, label, target), after)
                            )
        return list(found.values())

    def _blocked(
        self,
        facts_rng: np.random.Generator,
        rng: np.random.Generator,
        event: SceneEvent,
        scene: History,
        mentions: Mentions,
    ) -> _Item | None:
        """A sentence saying what a participant of the event could not do at the event's time
        point (an event type with a word for which the binding is able and not legal), or, at
        one minus ``propositions.negation_rate.able_now``, could do and did not do in that
        step. The patient of a two-place event type is another participant of the scene."""
        truth, facts, world = self.truth, self.facts, self.world
        step = event.step
        negative = bool(facts_rng.random() < self.config.propositions.negation_rate[ABLE_NOW])
        # the entities of the event (a place event's place is none)
        agents = [event.agent]
        if event.patient is not None and not event.place:
            agents.append(event.patient)
        done = [e for e in truth.events_of(scene.label) if e.step == step]
        places = [q for q in (scene.places or ()) if mentions.nameable(q)]

        def happened(label: str, agent: str, patient: str | None) -> bool:
            return any(
                e.agent == agent and e.patient == patient and label in truth.verb_names(e.type)
                for e in done
            )

        candidates: list[tuple[str, str, str, str | None]] = []
        for agent in agents:
            bindings: list[tuple[str, str, str | None]] = [
                (CAN, label, None) for label in facts.features[CAN]
            ]
            bindings += [
                (VERB, label, patient)
                for label in facts.verbs
                for patient in scene.participants
                if patient != agent
            ]
            # the moves and the acts at the places of the scene (stage c4c, "Blocked events")
            bindings += [
                (PLACE_EVENT, label, place) for label in facts.place_verbs for place in places
            ]
            for kind, label, patient in bindings:
                if not truth.allows(label, agent, patient):
                    continue
                legal_now = truth.legal_at(scene.label, step, label, agent, patient)
                if negative and not legal_now:
                    if (
                        kind == PLACE_EVENT
                        and world.place_event_kind(label) == "move"
                        and patient is not None
                        and truth.at_the_place(scene.label, step, label, agent, patient)
                    ):
                        # the agent is at the place, which the compiled move literal blocks:
                        # "could not go to where it is" is odd (WM.53, review point 5)
                        continue
                    candidates.append((kind, label, agent, patient))
                elif not negative and legal_now and not happened(label, agent, patient):
                    candidates.append((kind, label, agent, patient))
        if not candidates:
            return None
        kind, label, agent, patient = candidates[int(facts_rng.integers(len(candidates)))]
        proposition = self._timed(
            ABLE_NOW, agent, Predicate(kind, label, patient), not negative, scene, step
        )
        if proposition is None:
            return None
        return _Item(BLOCKED, proposition, self._timed_plan(rng, proposition, mentions))

    def _comparative(
        self,
        comparative_rng: np.random.Generator,
        rng: np.random.Generator,
        event: SceneEvent,
        scene: History,
        mentions: Mentions,
    ) -> _Item | None:
        """A comparative description of the two participants of a two-place event, on a scalar
        with a word where their values differ, or (stage b3b) on a numeric fluent with words
        where their values differ at the event's time point, drawn uniformly among such
        dimensions. The agent is the subject: "the owl is bigger than the mouse", or "smaller
        than" when the agent is the lesser; "the owl was hungrier than the mouse" at
        ``TIME.<step>``. None when no dimension tells the two apart."""
        facts = self.facts
        agent, patient = event.agent, event.patient
        assert patient is not None
        time = time_label(event.step)
        options = [
            (scalar, fact)
            for scalar in facts.scalars
            if (fact := facts.instance_comparison(agent, patient, scalar)) is not None
        ]
        options += [
            (fluent, fact)
            for fluent in facts.numeric_fluents
            if (fact := facts.instance_comparison_at(agent, patient, fluent, scene.label, time))
            is not None
        ]
        if not options:
            return None
        # the two mentions under Jon's ruling WM.74 (stage c5a): the compared scalar's poles
        # are modifiers only across comparison classes, and a comparison whose two mentions
        # nothing tells apart is not made (a numeric fluent has no pole among the modifiers);
        # under ruling 3 of WM.75 (stage c5b) the other dimensions are tried first
        made = self._told_apart_comparison(
            comparative_rng,
            rng,
            mentions,
            [(agent, patient, dimension, fact) for dimension, fact in options],
            PARTICIPANTS,
        )
        if made is None:
            return None
        dimension, fact, greater_phrase, lesser_phrase = made
        low = fact.subject != agent
        if low:
            greater_phrase, lesser_phrase = lesser_phrase, greater_phrase
        when = None if fact.time is None else time_key(scene.label, fact.time)
        plan = comparative_plan(
            greater_phrase, lesser_phrase, dimension, low, when, fact.tense if when else None
        )
        mentions.end_sentence(agent)
        return _Item(COMPARATIVE_SECTION, fact, plan)

    def _told_apart_comparison(
        self,
        comparative_rng: np.random.Generator,
        rng: np.random.Generator,
        mentions: Mentions,
        options: list[tuple[str, str, str, Proposition]],
        kind: str,
    ) -> tuple[str, Proposition, NounPhrase, NounPhrase] | None:
        """The comparison that a narrative makes among ``options``, each the two arguments (the
        sentence's subject first), the dimension, and the true comparative: one option is
        drawn uniformly, and its two mentions are made under WM.74. When nothing tells the two
        mentions apart, the other dimensions of the same two arguments are tried, in a random
        order (Jon's ruling 3 of WM.75, stage c5b): on another dimension the poles of the first
        one may be modifiers, and they may tell the two apart. Returns the dimension, the fact,
        and the mentions of the first and the second argument; None when no dimension allows
        the comparison, which is then not made, and counted."""
        facts = self.facts
        known = dict(mentions.referents)
        drawn = options[int(comparative_rng.integers(len(options)))]
        queue = [drawn]
        while queue:
            first, second, dimension, fact = queue.pop(0)
            poles = facts.scalars + facts.place_scalars
            first_phrase, second_phrase, apart = mentions.comparison_phrases(
                rng, first, second, dimension if dimension in poles else None
            )
            if apart:
                if dimension != drawn[2]:
                    mentions.other_scalar_comparisons.append(kind)
                return dimension, fact, first_phrase, second_phrase
            mentions.drop_sentence(known)
            if dimension == drawn[2]:
                others = [o for o in options if o[:2] == drawn[:2] and o[2] != drawn[2]]
                queue = [others[int(i)] for i in comparative_rng.permutation(len(others))]
        mentions.skipped_comparisons.append(kind)
        return None

    def _place_comparative(
        self,
        comparative_rng: np.random.Generator,
        rng: np.random.Generator,
        place: str,
        mentions: Mentions,
        known_before: set[str],
    ) -> _Item | None:
        """A comparison of a place that the last sentence introduced with a place mentioned
        before it, on a place scalar with words where their values differ (stage c4c,
        ``WORLD_PHASE_C.md``, "Comparative descriptions"): the other place and the scalar drawn
        uniformly among the pairs that differ; the new place is the subject, "wider than" or
        "narrower than" as its value stands. None when no pair differs."""
        facts, world = self.facts, self.world
        # the places mentioned before, in the order of first mention (a fixed order, so that
        # the draw does not depend on the iteration order of a set)
        earlier = [
            q for q in mentions.referents if q in known_before and world.is_place(q) and q != place
        ]
        options = [
            (other, scalar, fact)
            for other in earlier
            for scalar in facts.place_scalars
            if (fact := facts.instance_comparison(place, other, scalar)) is not None
        ]
        if not options:
            return None
        # the two mentions under Jon's rulings WM.74 (stage c5a) and WM.75 (stage c5b), as for
        # participants: the other place scalars of the drawn pair of places are tried first
        made = self._told_apart_comparison(
            comparative_rng,
            rng,
            mentions,
            [(place, other, scalar, fact) for other, scalar, fact in options],
            PLACES,
        )
        if made is None:
            return None
        dimension, fact, greater_phrase, lesser_phrase = made
        low = fact.subject != place
        if low:
            greater_phrase, lesser_phrase = lesser_phrase, greater_phrase
        plan = comparative_plan(greater_phrase, lesser_phrase, dimension, low)
        mentions.end_sentence(place)
        return _Item(PLACE_COMPARATIVE, fact, plan)

    def _place_description(
        self,
        facts_rng: np.random.Generator,
        rng: np.random.Generator,
        place: str,
        mentions: Mentions,
        stated: set,
        others: Sequence[str] = (),
    ) -> _Item | None:
        """An instance-level sentence about a place (stage c4c, Jon's ruling 3 of WM.73): a
        fact drawn among its true facts, a place property or part, a place pole against a
        category of places it is below, or membership in a category of places, with the place
        as its subject; or (stage d9a, ``propositions.neighbor_statements``) its adjacency to
        one of ``others``, the other nameable places of the document's scenes ("the desert was
        next to the meadow"), the other place mentioned as the object. None when the document
        has stated it, or no noun can name the place (a membership fact needs another noun than
        its own category)."""
        fact = self.facts.draw_place(facts_rng, place, others)
        if fact is None or self._key(fact) in stated:
            return None
        predicate = fact.predicate
        known = dict(mentions.referents)
        subject = mentions.noun_phrase(
            rng,
            place,
            noun=predicate.comparison,
            exclude=predicate.label if predicate.kind == MEMBER else None,
            avoid=(predicate.label,),
        )
        if subject.pronoun:
            mentions.drop_sentence(known)
            return None
        target = None
        if predicate.kind == PLACE_RELATION:
            assert isinstance(predicate.patient, str)
            target = mentions.noun_phrase(rng, predicate.patient)
            if target.pronoun:
                mentions.drop_sentence(known)
                return None
        plan = SentencePlan(
            subject, Predication(predicate.kind, predicate.label, fact.polarity, target)
        )
        stated.add(self._key(fact))
        mentions.end_sentence(place)
        return _Item(PLACE_DESCRIPTION, fact, plan)

    def _description(
        self,
        facts_rng: np.random.Generator,
        rng: np.random.Generator,
        instance: str,
        mentions: Mentions,
        stated: set,
    ) -> _Item | None:
        """An instance-level sentence about an instance: a fact drawn among its true facts,
        with the other participants of the document's scenes as the patients of its two-place
        event types."""
        others = tuple(p for p in mentions.cast if p != instance)
        fact = self.facts.draw_instance(facts_rng, instance, others)
        if fact is None or self._key(fact) in stated:
            return None
        predicate = fact.predicate
        patient = predicate.patient if isinstance(predicate.patient, str) else None
        known = dict(mentions.referents)
        # the other referents an instance-level clause can relate the instance to: the
        # entities mentioned so far, never a place (stage c4b)
        others_known = tuple(p for p in known if not self.world.is_place(p))
        plan: SentencePlan | None = None
        for with_clauses in (True, False):
            context = ClauseContext(
                INSTANCE,
                others=others_known,
                mention=lambda other: mentions.noun_phrase(rng, other, pronoun=False),
                used={(predicate.label, instance, patient)},
            )
            subject = mentions.noun_phrase(
                rng,
                instance,
                noun=predicate.comparison,
                exclude=predicate.label if predicate.kind == MEMBER else None,
                avoid=self.facts.avoided_features(predicate),
            )
            if with_clauses:
                subject = self.clauses.extend(rng, subject, context)
            target = None
            if patient is not None:
                target = mentions.noun_phrase(rng, patient)
                if with_clauses:
                    target = self.clauses.extend(rng, target, context)
            plan = SentencePlan(
                subject,
                Predication(
                    predicate.kind,
                    predicate.label,
                    fact.polarity,
                    target,
                    count=predicate.count,  # a count's number (stage d10)
                ),
            )
            if self._within_limit(plan):
                break
            mentions.drop_sentence(known)
        assert plan is not None
        stated.add(self._key(fact))
        mentions.end_sentence(instance)
        return _Item(DESCRIPTION, fact, plan)
