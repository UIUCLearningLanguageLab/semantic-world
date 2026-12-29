"""Layer 1: the lexicon. Concepts from the world get words.

A **concept** is something the language can name: a category, a PROPERTY or PART feature, a
fluent (base or derived), a one-place event type, a two-place event type or a category of them,
a patient capacity, a pole of a scalar dimension, the generic head noun, or a function word. Each
concept has a concept label: the world's label (``CATEGORY.1.3.2``, ``PROPERTY.12``,
``BOOLFL.3``, ``EVENTTYPE2.1.2``, ``CANBE.EVENTTYPE2.1.1``). A scalar pole is its dimension's
label with ``HIGH`` or ``LOW`` (``SCALARDIM.1.HIGH``), and so is a pole of a numeric fluent
(``NUMFL.1.HIGH``, an absolute adjective, concept type ``numeric``, stage b3b). The generic head
noun is ``THING`` (and, in a world with places, ``SOMEPLACE`` for places, stage c5a), and a
function word's concept label is its gloss in capitals (``THE``). A
Boolean fluent's word is a **state adjective** (concept type ``state``), which the lexeme tells
from a static adjective: it names a fluent, and a static adjective a PROPERTY feature, a patient
capacity, or a scalar pole.

A **lexeme** is a word of the language, labeled ``LEXEME.<n>``. Every lexeme has exactly one
concept. By default there is one lexeme per named concept. Two knobs add ambiguity:

- a concept with a synonym has two lexemes;
- a homonym is two lexemes, with different concepts, that share one word form. The later lexeme
  of the pair records the earlier one in ``same_form_as``.

Lexeme labels are numbered in this order: the first lexeme of every named content concept, in
concept order; then the second lexemes of concepts with synonyms; then the function words.
Content lexemes therefore keep their labels when the grammar settings change the set of function
words.

Which concepts get words is a language setting: for each concept type,
``lexicon.named_proportion`` gives the proportion of concepts that get a word. A quarter of the
patient capacities get words by default. Word forms are attached later, by the ``render``
command, so ``word`` and ``spelling`` start empty.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import polars as pl

from semantic_world.corpus.config import CONCEPT_TYPES, Config
from semantic_world.corpus.streams import Streams
from semantic_world.corpus.world import (
    EVENT_TYPE1_KIND,
    PART_KIND,
    PROPERTY_KIND,
    SCALAR_POLES,
    SOMEPLACE,
    THING,
    World,
)

NUMERIC = "numeric"
"""The concept type of a numeric fluent's two absolute adjectives (stage b3b)."""

NOUN = "noun"
ADJECTIVE = "adjective"
PART_NOUN = "part_noun"
INTRANSITIVE_VERB = "intransitive_verb"
TRANSITIVE_VERB = "transitive_verb"
PREPOSITION = "preposition"
"""The part of speech of a pair fluent's word and of a ``SAME`` literal's (stage c4b,
``docs/specs/WORLD_PHASE_C.md``, "Lexicon"): a content lexeme, which the word-form pipeline
assigns a word as it does any other, and which takes no affix."""
FUNCTION_WORD = "function_word"
PARTS_OF_SPEECH = (
    NOUN,
    ADJECTIVE,
    PART_NOUN,
    INTRANSITIVE_VERB,
    TRANSITIVE_VERB,
    PREPOSITION,
    FUNCTION_WORD,
)
PAIR = "pair"
"""The concept type of a pair fluent's preposition (stage c4b)."""
SAME = "same"
"""The concept type of a ``SAME`` literal's preposition (stage c4b): made in that stage, used by
no sentence before stage c5a."""
PLACE_CATEGORY = "place_category"
PLACE_IS = "place_is"
PLACE_HAS = "place_has"
PLACE_SCALAR = "place_scalar"
PLACE_EVENT = "place_event"
UNARY_EVENT = "event_unary"
"""The concept type of a one-place event type's verb; a two-place event type's is ``event``
and a category's ``event_category``. The interpreter reads the type to tell the verb's kind
(stage d1)."""
PLACE_PATIENT_PROJECTION = "place_patient_projection"
PLACE_TYPES = (
    PLACE_CATEGORY,
    PLACE_IS,
    PLACE_HAS,
    PLACE_SCALAR,
    PLACE_EVENT,
    PLACE_PATIENT_PROJECTION,
)
"""The concept types of the places' words (stage c4b): the nouns of the categories of places,
the adjectives and part nouns of the place features, the two pole adjectives of each place
scalar, the transitive verbs of the place event types, and the adjectives of the place patient
capacities."""

COMPUTED = "computed"
"""The concept type of the preposition of a computed fact with a pair reading (stage d8a,
``docs/specs/WORLD_PHASE_D.md``, "Lexicon"): ``PARTNERS.PAIRFL.k.R``, ``VIA`` and ``VIAOF``,
and ``CHAIN.PAIRFL.k``, when some literal of the dynamics names it."""
BACKWARD = "backward"
"""The concept type of the backward word of a pair fluent that is not symmetric (stage d8a,
WM.80): the preposition ``PAIRFL.k.BACKWARD``, "below" for "above", which stage d8b's backward
frame uses."""
BACKWARD_SUFFIX = ".BACKWARD"
PLACE_RELATION = "place_relation"
"""The concept type of the preposition of the adjacency relation between places (stage d8a):
``PLACERELATION.ADJACENT``, in a world with places in space (stage d4)."""
PART_PROPERTY = "part_property"
"""The concept type of a shared part property's adjective (stage d8a, WM.87):
``PARTPROPERTY.<m>``, "long" in "long wings"; the kinds of part keep their part nouns."""
ARRANGEMENT = "arrangement"
"""The concept type of an arrangement fact's noun (stage d8a, WM.99): ``BOOLFL.<n>.NOUN``,
"spear" for the stick with a blade attached."""
NOUN_SUFFIX = ".NOUN"
PHASE_D_TYPES = (COMPUTED, BACKWARD, PLACE_RELATION, PART_PROPERTY, ARRANGEMENT)
"""The concept types of phase (d)'s words (stage d8a), in the order of the specification's
table. Their concepts come after every earlier content concept, so that every earlier content
lexeme keeps its label and its word (WM.93)."""

GENERIC = "generic"
"""The concept type of the generic head noun."""
FUNCTION = "function"
"""The concept type of a function word."""
LEXEME_PREFIX = "LEXEME."

FUNCTION_WORDS = (
    "a", "the", "all", "most", "some", "no", "not", "can", "is", "has", "with", "without",
    "and", "that", "it", "become", "before", "than", "them",
)  # fmt: skip
"""The glosses of the function words every language has, in the order of the specification:
the fifteen of the corpus generator, then ``become`` (``docs/specs/WORLD_AND_LANGUAGE.md``,
"States and changes"), ``before`` ("Causal statements"), ``than`` ("Comparatives", stage
b3a), and ``them`` (``docs/specs/WORLD_PHASE_C.md``, "Grammar", stage c5a), each appended so
that the words before it keep their order. The number and count words of phase (d) (stage d8a,
WM.90) follow them, by the world's largest count: see :func:`number_words`."""
NUMBER_WORDS = (
    "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven",
    "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen",
    "twenty",
)  # fmt: skip
"""The glosses of the number words, from one (``docs/specs/WORLD_PHASE_D.md``, "Lexicon")."""
COUNT_WORDS = ("at_least", "at_most", "only")
"""The glosses of the count words of ruling 14 (WM.90), after the number words: ``AT_LEAST``
and ``AT_MOST`` with a number, ``ONLY`` with ``ONE``."""
THEM_WORD = "them"
"""The gloss of the bound pronoun of a class-level statement (stage c5a): it refers back to
the other participant of the restrictor, "things that approach things become near them"."""
BEFORE_WORD = "before"
"""The gloss of the function word of a precondition statement ("things that catch things are
awake before")."""
THAN_WORD = "than"
"""The gloss of the function word that introduces the standard of a comparative ("the owl is
bigger than the mouse")."""
COMPARATIVE_GLOSS = "COMPARATIVE"
"""The gloss of the comparative inflection of a pole adjective: an affix, or a function word
when ``grammar.morphology.comparative.realization`` is ``word``."""
ABLE_NOW_WORD = "can_now"
"""The gloss of the function word that expresses ``ABLE_NOW`` when ``lexicon.can_words`` is
``distinct``; with ``shared``, "can" expresses ``ABLE`` and ``ABLE_NOW`` alike."""
AGREEMENT_WORDS = ("are", "have")
"""The plural forms of ``is`` and ``has``, added when verbs agree with their subjects."""

EVERY_PAIR = "every pair"
NO_PAIR = "no pair"

LEXICON_COLUMNS = ("label", "pos", "concept", "word", "spelling", "gloss", "same_form_as")


@dataclass(frozen=True)
class Concept:
    label: str
    type: str
    """One of the configuration's concept types, or ``generic`` or ``function``."""
    pos: str
    gloss: str
    """What the formal rendering shows for the concept's lexemes: the concept label, or a
    function word's gloss (``the``)."""

    @property
    def content(self) -> bool:
        return self.type != FUNCTION


@dataclass(frozen=True)
class Lexeme:
    label: str
    pos: str
    concept: str
    """The label of the lexeme's one concept."""
    gloss: str
    same_form_as: str | None = None
    """For the later lexeme of a homonym pair: the lexeme whose word form it shares."""
    word: str | None = None
    """The word form's label, once word forms are attached."""
    spelling: str | None = None

    @property
    def content(self) -> bool:
        return self.pos != FUNCTION_WORD


@dataclass(frozen=True)
class Lexicon:
    concepts: tuple[Concept, ...]
    """Every concept that could get a word, named or not, in concept order."""
    lexemes: tuple[Lexeme, ...]
    unnamed: tuple[str, ...]
    """The concepts that the named proportions left without a word."""
    event_types_without_word: dict[str, str]
    """The two-place event types and categories that never get a word, because their
    requirement holds for ``every pair`` of distinct instances or for ``no pair``. They are not
    among ``concepts``."""

    def __post_init__(self) -> None:
        by_concept: dict[str, list[Lexeme]] = {}
        for lexeme in self.lexemes:
            by_concept.setdefault(lexeme.concept, []).append(lexeme)
        object.__setattr__(self, "_concepts", {c.label: c for c in self.concepts})
        object.__setattr__(self, "_lexemes", {x.label: x for x in self.lexemes})
        object.__setattr__(self, "_by_concept", {k: tuple(v) for k, v in by_concept.items()})

    def concept(self, label: str) -> Concept:
        try:
            return self._concepts[label]  # type: ignore[attr-defined]
        except KeyError:
            raise KeyError(f"unknown concept {label!r}") from None

    def lexeme(self, label: str) -> Lexeme:
        try:
            return self._lexemes[label]  # type: ignore[attr-defined]
        except KeyError:
            raise KeyError(f"unknown lexeme {label!r}") from None

    def lexemes_of(self, concept: str) -> tuple[Lexeme, ...]:
        """The lexemes of a concept: none when the concept has no word, two with a synonym."""
        return self._by_concept.get(concept, ())  # type: ignore[attr-defined]

    def is_named(self, concept: str) -> bool:
        return concept in self._by_concept  # type: ignore[attr-defined]

    def function_word(self, gloss: str) -> Lexeme:
        """The lexeme of a function word, by its gloss (``the``, ``PLURAL``)."""
        lexemes = self.lexemes_of(gloss.upper())
        if not lexemes or lexemes[0].pos != FUNCTION_WORD:
            raise KeyError(f"the language has no function word {gloss!r}")
        return lexemes[0]

    @property
    def content_lexemes(self) -> tuple[Lexeme, ...]:
        return tuple(x for x in self.lexemes if x.content)

    @property
    def function_lexemes(self) -> tuple[Lexeme, ...]:
        return tuple(x for x in self.lexemes if not x.content)

    def of_type(self, concept_type: str) -> tuple[Concept, ...]:
        return tuple(c for c in self.concepts if c.type == concept_type)

    def homonym_pairs(self) -> tuple[tuple[Lexeme, Lexeme], ...]:
        """The homonym pairs: the lexeme whose form is shared, then the lexeme that shares it."""
        return tuple(
            (self.lexeme(x.same_form_as), x) for x in self.lexemes if x.same_form_as is not None
        )

    def frame(self) -> pl.DataFrame:
        """``lexicon.csv``: one row per lexeme."""
        data = {column: [getattr(x, column) for x in self.lexemes] for column in LEXICON_COLUMNS}
        return pl.DataFrame(data, schema={column: pl.Utf8 for column in LEXICON_COLUMNS})

    def stats(self) -> dict[str, Any]:
        """The lexicon's block of ``stats.yaml``: counts by concept type and part of speech, the
        realized synonym and homonym rates, and the event types without a word."""
        content_concepts = [c for c in self.concepts if c.content and self.is_named(c.label)]
        content = self.content_lexemes
        pairs = self.homonym_pairs()
        types = CONCEPT_TYPES + (GENERIC, FUNCTION)
        return {
            "concepts": {t: len(self.of_type(t)) for t in types},
            "named_concepts": {
                t: sum(self.is_named(c.label) for c in self.of_type(t)) for t in types
            },
            "lexemes": len(self.lexemes),
            "lexemes_by_pos": {
                pos: sum(x.pos == pos for x in self.lexemes) for pos in PARTS_OF_SPEECH
            },
            "synonym_rate": (
                sum(len(self.lexemes_of(c.label)) > 1 for c in content_concepts)
                / len(content_concepts)
                if content_concepts
                else 0.0
            ),
            "homonym_rate": 2 * len(pairs) / len(content) if content else 0.0,
            "homonym_pairs": len(pairs),
            "homonym_pairs_same_pos": sum(a.pos == b.pos for a, b in pairs),
            "event_types_without_word": dict(self.event_types_without_word),
        }


# ---------------------------------------------------------------------------------------------
# Concepts
# ---------------------------------------------------------------------------------------------


def number_words(config: Config, world: World) -> tuple[str, ...]:
    """The number and count words of the language (stage d8a, WM.90): ``one`` to the world's
    largest typical count of a part (``parts.counts``), at least ``one``, then ``at_least``,
    ``at_most``, and ``only``; none with ``quantifiers.numbers.enabled`` false. A count beyond
    the table of number words is an error."""
    if not config.quantifiers.numbers_enabled:
        return ()
    largest = max(world.largest_count, 1)
    if largest > len(NUMBER_WORDS):
        raise ValueError(
            f"the largest typical count of a part is {largest}, and the language has number "
            f"words up to {len(NUMBER_WORDS)} ({NUMBER_WORDS[-1]})"
        )
    return NUMBER_WORDS[:largest] + COUNT_WORDS


def function_word_glosses(config: Config, world: World) -> tuple[str, ...]:
    """The glosses of the language's function words. The set is fixed by the settings and the
    world: the base words, the number and count words (stage d8a, appended at the end of
    ``FUNCTION_WORDS``), ``can_now`` with distinct words for ``ABLE`` and ``ABLE_NOW``, ``are``
    and ``have`` when verbs agree with their subjects, and one word for each inflection that is
    realized as a separate word (``PLURAL``, ``PAST``, ``PROGRESSIVE``, ``COMPARATIVE``)."""

    morphology = config.grammar.morphology
    glosses = FUNCTION_WORDS + number_words(config, world)
    if config.lexicon.can_words == "distinct":
        glosses += (ABLE_NOW_WORD,)
    if morphology.agreement:
        glosses += AGREEMENT_WORDS
    return glosses + morphology.inflection_words()


def relation_extent(world: World, event_type: str) -> str | None:
    """``every pair`` when a two-place event type's requirement (a category's base relation)
    holds for every ordered pair of distinct instances, ``no pair`` when it holds for none, and
    None otherwise. With fewer than two instances there is no pair. For a place event type
    (stage c4b) the pairs are the bindings of an entity and a place."""
    matrix = world.able(event_type)
    true_pairs = int(matrix.sum())
    if world.is_place_event_type(event_type):
        every = matrix.size
    else:
        n = world.count
        every = n * (n - 1)
    if true_pairs == 0:
        return NO_PAIR
    if true_pairs == every:
        return EVERY_PAIR
    return None


def world_concepts(world: World) -> tuple[Concept, ...]:
    """The content concepts of a world, in the order of the specification's table. The
    two-place event types whose requirement holds for every pair or for no pair are left out:
    :func:`event_types_without_word` lists them."""
    concepts = [Concept(c, "category", NOUN, c) for c in world.categories]
    concepts += [Concept(f, "property", ADJECTIVE, f) for f in world.features[PROPERTY_KIND]]
    concepts += [Concept(f, "part", PART_NOUN, f) for f in world.features[PART_KIND]]
    concepts += [Concept(f, "state", ADJECTIVE, f) for f in world.fluents]
    concepts += [
        Concept(f, UNARY_EVENT, INTRANSITIVE_VERB, f) for f in world.features[EVENT_TYPE1_KIND]
    ]
    for concept_type, leaf in (("event", True), ("event_category", False)):
        for label in world.binary:
            if world.event_types[label].category == leaf:
                continue
            if relation_extent(world, label) is None:
                concepts.append(Concept(label, concept_type, TRANSITIVE_VERB, label))
    concepts += [
        Concept(label, "patient_projection", ADJECTIVE, label) for label in world.patient_capacities
    ]
    for scalar in world.scalars:
        for pole in SCALAR_POLES:
            label = f"{scalar}.{pole}"
            concepts.append(Concept(label, "scalar", ADJECTIVE, label))
    for fluent in world.numeric_fluents:
        # the two absolute adjectives of a numeric fluent (stage b3b), after the scalar poles
        for pole in SCALAR_POLES:
            label = f"{fluent}.{pole}"
            concepts.append(Concept(label, NUMERIC, ADJECTIVE, label))
    concepts.append(Concept(THING, GENERIC, NOUN, THING))
    # The concepts of phase (c) (stage c4b), after the generic noun, so that every content
    # lexeme of a world without them keeps its label: the prepositions of the pair fluents and
    # the SAME literals that some precondition or condition reads, then the places' words in
    # the order of the specification's table.
    concepts += [Concept(f, PAIR, PREPOSITION, f) for f in world.pair_fluents_read()]
    concepts += [Concept(f, SAME, PREPOSITION, f) for f in world.same_read()]
    concepts += [Concept(c, PLACE_CATEGORY, NOUN, c) for c in world.place_categories]
    concepts += [Concept(f, PLACE_IS, ADJECTIVE, f) for f in world.place_features[PROPERTY_KIND]]
    concepts += [Concept(f, PLACE_HAS, PART_NOUN, f) for f in world.place_features[PART_KIND]]
    for scalar in world.place_scalars:
        for pole in SCALAR_POLES:
            label = f"{scalar}.{pole}"
            concepts.append(Concept(label, PLACE_SCALAR, ADJECTIVE, label))
    for label in world.place_event_types:
        # a place event type with dynamics (a move or an act, which has events) and a
        # requirement that holds for some binding and not every binding; one without dynamics
        # has no events, and gets no word (its capacity facts are stage c5b's)
        if world.event_names(label) and relation_extent(world, label) is None:
            concepts.append(Concept(label, PLACE_EVENT, TRANSITIVE_VERB, label))
    concepts += [
        Concept(label, PLACE_PATIENT_PROJECTION, ADJECTIVE, label)
        for label in world.place_patient_capacities
    ]
    if world.place_categories:
        # the generic head noun for places (stage c5a), in a world with places: the last
        # content concept, so that every earlier content lexeme keeps its label
        concepts.append(Concept(SOMEPLACE, GENERIC, NOUN, SOMEPLACE))
    # The prepositions of the pair fluents that the dynamics use and that no literal reads as
    # a pair (Jon's ruling 1 of WM.75, stage c5b): a pair fluent that only SAME, SOME, or
    # SOMEOF literals read, or that only effects write. They are the last content concepts,
    # after SOMEPLACE, so that every earlier content lexeme keeps its label and its word.
    read = set(world.pair_fluents_read())
    concepts += [
        Concept(f, PAIR, PREPOSITION, f) for f in world.pair_fluents_used() if f not in read
    ]
    # The words of phase (d) (stage d8a, ``WORLD_PHASE_D.md``, "Lexicon"), in the order of the
    # specification's table, after every earlier content concept, so that every earlier content
    # lexeme keeps its label and, with the word bank's keyed draws (WM.93), its word: the
    # prepositions of the computed facts with a pair reading that some literal names, the
    # backward words of the pair fluents with a preposition that are not symmetric, the
    # preposition of the adjacency relation, the adjectives of the shared part properties, and
    # the nouns of the arrangement facts.
    concepts += [Concept(f, COMPUTED, PREPOSITION, f) for f in world.computed_read()]
    concepts += [
        Concept(f"{f}{BACKWARD_SUFFIX}", BACKWARD, PREPOSITION, f"{f}{BACKWARD_SUFFIX}")
        for f in world.backward_candidates()
    ]
    if world.place_relation is not None:
        relation = world.place_relation
        concepts.append(Concept(relation, PLACE_RELATION, PREPOSITION, relation))
    concepts += [Concept(f, PART_PROPERTY, ADJECTIVE, f) for f in world.part_property_labels]
    concepts += [
        Concept(f"{f}{NOUN_SUFFIX}", ARRANGEMENT, NOUN, f"{f}{NOUN_SUFFIX}")
        for f in world.arrangement_facts
    ]
    return tuple(concepts)


def backward_of(concept: str) -> str | None:
    """The pair fluent of a backward word's concept (``PAIRFL.3.BACKWARD`` gives ``PAIRFL.3``),
    or None for any other label."""
    return concept[: -len(BACKWARD_SUFFIX)] if concept.endswith(BACKWARD_SUFFIX) else None


def arrangement_noun(fact: str) -> str:
    """The concept of an arrangement fact's noun (``BOOLFL.9`` gives ``BOOLFL.9.NOUN``)."""
    return f"{fact}{NOUN_SUFFIX}"


def arrangement_of(concept: str) -> str | None:
    """The arrangement fact of an arrangement noun's concept (``BOOLFL.9.NOUN`` gives
    ``BOOLFL.9``), or None for any other label."""
    return concept[: -len(NOUN_SUFFIX)] if concept.endswith(NOUN_SUFFIX) else None


def event_types_without_word(world: World) -> dict[str, str]:
    """The two-place event types and categories, and (stage c4b) the place event types with
    dynamics, that never get a word, with the reason, in tree order."""
    found = {}
    for label in world.binary + tuple(
        label for label in world.place_event_types if world.event_names(label)
    ):
        extent = relation_extent(world, label)
        if extent is not None:
            found[label] = extent
    return found


def _round_half_up(x: float) -> int:
    return math.floor(x + 0.5)


def _stochastic_round(x: float, rng: np.random.Generator) -> int:
    """``x`` rounded down or up at random, so that the expected value is ``x``."""
    low = math.floor(x)
    return low + int(rng.random() < x - low)


def _named(config: Config, streams: Streams, concepts: tuple[Concept, ...]) -> set[str]:
    """The content concepts that get a word. For each concept type, the number of named units is
    the proportion times the number of units, rounded half up, and the units are drawn at random
    from the type's own part of the lexicon stream. A unit is one concept, or the two poles of
    one scalar dimension or of one numeric fluent."""
    named = {c.label for c in concepts if c.type == GENERIC}
    for concept_type in CONCEPT_TYPES:
        units: dict[str, list[str]] = {}
        for concept in concepts:
            if concept.type != concept_type:
                continue
            if concept_type == BACKWARD and backward_of(concept.label) not in named:
                # a backward word belongs to a pair fluent with a preposition (stage d8a): the
                # pair fluents are drawn before the backward words, and a pair fluent left
                # without a preposition leaves its backward word out of the draw
                continue
            unit = (
                concept.label.rsplit(".", 1)[0]
                if concept_type in ("scalar", NUMERIC, PLACE_SCALAR)
                else concept.label
            )
            units.setdefault(unit, []).append(concept.label)
        keys = list(units)
        count = _round_half_up(config.lexicon.named_proportion[concept_type] * len(keys))
        if count >= len(keys):
            chosen = range(len(keys))
        else:
            rng = streams.substream("lexicon", f"named:{concept_type}")
            chosen = rng.choice(len(keys), size=count, replace=False)
        for index in chosen:
            named.update(units[keys[int(index)]])
    return named


# ---------------------------------------------------------------------------------------------
# Lexemes
# ---------------------------------------------------------------------------------------------


def _homonym_pairs(
    lexemes: list[Lexeme], rate: float, same_pos: float, rng: np.random.Generator
) -> dict[int, int]:
    """Homonym pairs among the content lexemes, as a mapping from the later lexeme's index to
    the earlier one's. The number of pairs is ``rate`` times the number of lexemes, over 2,
    rounded at random, so the expected share of lexemes that share a word form is ``rate``. The
    first lexeme of a pair is drawn from the unpaired lexemes, and its partner from the unpaired
    lexemes of other concepts: of the same part of speech with probability ``same_pos``, and of
    another part of speech otherwise. When the wanted kind of partner does not exist, the other
    kind is used."""
    pairs: dict[int, int] = {}
    wanted = _stochastic_round(rate * len(lexemes) / 2, rng)
    unpaired = list(range(len(lexemes)))
    while len(pairs) < wanted and len(unpaired) >= 2:
        first = unpaired.pop(int(rng.integers(len(unpaired))))
        others = [i for i in unpaired if lexemes[i].concept != lexemes[first].concept]
        same = [i for i in others if lexemes[i].pos == lexemes[first].pos]
        different = [i for i in others if lexemes[i].pos != lexemes[first].pos]
        want_same = rng.random() < same_pos
        pool = (same or different) if want_same else (different or same)
        if not pool:
            continue  # only the lexeme's own synonym is left
        second = pool[int(rng.integers(len(pool)))]
        unpaired.remove(second)
        pairs[max(first, second)] = min(first, second)
    return pairs


def build_lexicon(config: Config, world: World, streams: Streams) -> Lexicon:
    """The lexicon of a world: its concepts, and the lexemes of the named ones."""
    content = world_concepts(world)
    named = _named(config, streams, content)
    named_concepts = [c for c in content if c.label in named]

    settings = config.lexicon
    # One draw per named concept, so the synonyms at one rate are among those at a higher rate.
    draws = streams.substream("lexicon", "synonyms").random(len(named_concepts))
    with_synonym = [
        c for c, u in zip(named_concepts, draws, strict=True) if u < settings.synonym_rate
    ]

    lexemes = [
        Lexeme(f"{LEXEME_PREFIX}{i}", c.pos, c.label, c.gloss)
        for i, c in enumerate(named_concepts + with_synonym, start=1)
    ]
    pairs = _homonym_pairs(
        lexemes,
        settings.homonym_rate,
        settings.homonym_same_pos,
        streams.substream("lexicon", "homonyms"),
    )
    for later, earlier in pairs.items():
        lexemes[later] = replace(lexemes[later], same_form_as=lexemes[earlier].label)

    function = tuple(
        Concept(gloss.upper(), FUNCTION, FUNCTION_WORD, gloss)
        for gloss in function_word_glosses(config, world)
    )
    lexemes += [
        Lexeme(f"{LEXEME_PREFIX}{i}", c.pos, c.label, c.gloss)
        for i, c in enumerate(function, start=len(lexemes) + 1)
    ]
    return Lexicon(
        concepts=content + function,
        lexemes=tuple(lexemes),
        unnamed=tuple(c.label for c in content if c.label not in named),
        event_types_without_word=event_types_without_word(world),
    )
