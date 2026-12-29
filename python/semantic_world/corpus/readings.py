"""Readings: the kinds of logical form that a sentence's words allow.

The propositional rendering is never ambiguous, and the surface language can be. A sentence has
one of three kinds of logical form, one for each level:

- ``generic``: a class-level sentence, about a category ("penguins swim");
- ``capacity``: an instance-level sentence, about what an instance is, has, or can do ("the
  penguin can swim");
- ``event``: an event-level sentence, about what happened ("the penguin swam");
- ``state``: a sentence about a fluent at a time point ("the mouse was asleep", "the mouse
  became asleep"): the predicate word is a state adjective or a numeric adjective (stage b3b:
  "the owl was hungry", "became hungrier", "was hungrier than the mouse"), or ``become`` stands
  before it;
- ``able_now``: what a participant could do at a time point ("the owl could not eat the
  mouse"). With ``lexicon.can_words: shared``, "can" expresses ``ABLE`` and ``ABLE_NOW`` alike,
  so a sentence about an instance with "can" has both the ``capacity`` and the ``able_now``
  readings; with ``distinct``, "can" allows ``capacity`` only and the word ``can_now`` allows
  ``able_now`` only. A tense marker beside the auxiliary leaves ``able_now`` alone, because a
  capacity has no tense;
- ``causal``: a class-level sentence with ``become`` or with ``before`` ("things that things
  catch become caught"), which states what events do or need. It takes the place of
  ``generic``, and the quantifier readings of its words follow it as for any class-level
  sentence;
- ``profile`` (stage c5a): a class-level sentence whose predicate is the copula with a
  prepositional phrase and no ``before`` ("things that things are near are near them"), which
  states what a pair fluent's symmetry guarantees. It takes the place of ``generic`` too; a
  one-partner statement ("things hold at most one thing", stage d8b) reads ``profile`` as well.

A sentence with a bare number word (stage d8b, WM.90) has two count readings after its other
readings: ``count_exact`` and ``count_at_least``, the one ``quantifiers.numbers.expresses``
gives first, then the other. A number word with "only", "at least", or "at most" is not
ambiguous, and adds no count reading. A sentence with a backward word (WM.80) reads as its
forward twin: the frame is a choice of words, and adds no reading.

A noun phrase shows whether it names a category or an instance, so a class-level sentence has the
one level reading ``generic``, followed by its quantifier readings: the quantifiers that its
words allow. A bare plural allows every quantifier in ``quantifiers.bare_plural.expresses``,
and ``nec_all``, because membership and rule statements use the bare plural for ``nec_all``.
"All" allows ``nec_all``, ``all``, or both, and "no" allows ``nec_no``, ``no``, or both, by
``quantifiers.universal_words``; "most" and "some" allow ``most`` and ``some``. A class-level
scalar pole ("penguins are big") is a bare plural with no quantifier reading. A sentence about
instances can be ambiguous between ``capacity`` and ``event``: with ``grammar.can_rate.instance``
below 1 a capacity can drop ``can``, and with the tense and the aspect unmarked an event has a
bare verb too. "The penguin swim" then has both readings.

The readings are worked out from the tree and the lexemes of its leaves alone. Nothing of the
sentence's record is used: not the events its verb phrases report, and not its logical form. The
tree itself carries no information about the reading, because a capacity without ``can`` and an
unmarked event have the same words and the same tree. Lexemes, not word forms, are read, so a
homonym adds no reading.

Every verb phrase of a sentence has the sentence's level, so the readings of a sentence are those
that every one of its verb phrases allows:

- a verb phrase with ``can`` or ``not``, and one whose predicate word is not a verb ("is red",
  "has fins", "is a bird"), states a capacity. A relative clause "that is not red" belongs to its
  noun phrase's restriction, and allows both readings;
- a verb marked for tense or aspect reports an event;
- a bare verb states a capacity when the language lets a capacity drop ``can``, and reports an
  event when the language has events that no marker shows: the tense is the present or is not
  marked, and the simple aspect occurs or the aspect is not marked.
"""

from __future__ import annotations

from semantic_world.corpus.config import Config
from semantic_world.corpus.lexicon import ABLE_NOW_WORD, BEFORE_WORD, Lexicon, arrangement_of
from semantic_world.corpus.propositions import (
    ALL,
    COUNTERPART,
    MOST,
    NEC_ALL,
    NEC_NO,
    NO,
    SOME,
    is_place_relation_label,
    is_property_feature,
)
from semantic_world.corpus.realize import Tree, token_parts
from semantic_world.corpus.world import (
    CATEGORY_PREFIX,
    FLUENT_PREFIX,
    NUMERIC_PREFIX,
    PLACE_CATEGORY_PREFIX,
    PLACE_SCALAR_PREFIX,
    SCALAR_PREFIX,
)

GENERIC = "generic"
CAPACITY = "capacity"
EVENT = "event"
STATE = "state"
ABLE_NOW = "able_now"
CAUSAL = "causal"
PROFILE = "profile"
READINGS = (GENERIC, CAPACITY, EVENT, STATE, ABLE_NOW, CAUSAL, PROFILE)
COUNT_EXACT = "count_exact"
COUNT_AT_LEAST = "count_at_least"
COUNT_READINGS = (COUNT_EXACT, COUNT_AT_LEAST)
"""The count readings of a bare number word (stage d8b): exactly, or at least."""
_COUNT_READING_OF = {"exact": COUNT_EXACT, "at_least": COUNT_AT_LEAST}
_COUNT_WORDS = ("only", "at_least", "at_most")
LEVEL_READINGS = READINGS
"""The readings that name a level, in the order they are listed."""
QUANTIFIER_READINGS = (NEC_ALL, ALL, MOST, SOME, NO, NEC_NO)
"""The quantifier readings of a class-level sentence, in the order they are listed."""

_INSTANCE_DETERMINERS = ("a", "the")
_EVENT_MARKS = {"PAST", "PROGRESSIVE"}


def readings(tree: Tree, lexicon: Lexicon, config: Config) -> tuple[str, ...]:
    """The readings that a sentence's tree and lexemes allow, in the order ``generic``,
    ``capacity``, ``event``, then the quantifier readings of a class-level sentence."""
    return _Reader(lexicon, config).sentence(tree)


class _Reader:
    def __init__(self, lexicon: Lexicon, config: Config) -> None:
        self.lexicon = lexicon
        morphology = config.grammar.morphology
        events = config.propositions
        expresses = _COUNT_READING_OF[config.quantifiers.numbers_expresses]
        self.count_readings: tuple[str, ...] = (
            expresses,
            *(r for r in COUNT_READINGS if r != expresses),
        )
        """The count readings of a bare number word: what the language says it means, then
        the other (stage d8b)."""
        self.bare_capacity = config.grammar.can_rate["instance"] < 1
        """Whether an instance's capacity can be said without ``can``."""
        shared = config.lexicon.can_words == "shared"
        self.auxiliary_readings: dict[str, set[str]] = {
            "can": {CAPACITY, ABLE_NOW} if shared else {CAPACITY},
            ABLE_NOW_WORD: {ABLE_NOW},
        }
        """The readings that "can" and ``can_now`` allow before a verb."""
        self.bare_event = (not morphology.tense.enabled or events.event_tense == "present") and (
            not morphology.aspect.enabled or config.documents.progressive_rate < 1
        )
        """Whether an event can be said with no marker on its verb."""
        quantifiers = config.quantifiers
        universal = quantifiers.universal_words
        self.word_quantifiers: dict[str, tuple[str, ...]] = {
            "all": {"nec": (NEC_ALL,), "extensional": (ALL,), "either": (NEC_ALL, ALL)}[universal],
            "no": {"nec": (NEC_NO,), "extensional": (NO,), "either": (NEC_NO, NO)}[universal],
            "most": (MOST,),
            "some": (SOME,),
        }
        """The quantifiers that each determiner word allows."""
        self.bare_quantifiers: tuple[str, ...] = tuple(
            q for q in QUANTIFIER_READINGS if q == NEC_ALL or q in quantifiers.bare_plural_expresses
        )
        """The quantifiers that a bare plural allows, and, when the sentence is negated, their
        counterparts (``nec_no`` for a negative membership fact, and the negative counterpart of
        each quantifier the bare plural expresses)."""
        self.negated_bare_quantifiers: tuple[str, ...] = tuple(
            q
            for q in QUANTIFIER_READINGS
            if q in {COUNTERPART[b] for b in self.bare_quantifiers if b != NEC_ALL}
        )
        """The quantifiers that a negated bare plural allows; a membership fact adds ``nec_no``
        (a bare plural states ``nec_no`` for membership facts only)."""

    def gloss(self, node: Tree) -> str:
        return self.lexicon.lexeme(token_parts(self.token(node))[0]).gloss

    def token(self, node: Tree) -> str:
        for child in node[1:]:
            if isinstance(child, str):
                return child
            if child[0] == node[0]:
                return self.token(child)
        raise ValueError(f"the node {node[0]} holds no word")

    def marks(self, node: Tree) -> set[str]:
        """The inflections of a word node: its affix, and the markers that stand beside it."""
        found: set[str] = set()
        for child in node[1:]:
            if isinstance(child, str):
                affix = token_parts(child)[1]
                if affix is not None:
                    found.add(affix)
            elif child[0] == node[0]:
                found |= self.marks(child)
            else:
                found.add(child[0])
        return found

    @staticmethod
    def child(node: Tree, label: str) -> Tree | None:
        return next((c for c in node[1:] if not isinstance(c, str) and c[0] == label), None)

    def names_an_instance(self, phrase: Tree) -> bool:
        if self.child(phrase, "Pro") is not None:
            return True
        determiner = self.child(phrase, "Det")
        return determiner is not None and self.gloss(determiner) in _INSTANCE_DETERMINERS

    def sentence(self, tree: Tree) -> tuple[str, ...]:
        subject = self.child(tree, "NP-SBJ")
        if subject is None:
            raise ValueError("a sentence has a subject")
        counts = self.count_readings if self.bare_number(tree) else ()
        if not self.names_an_instance(subject):
            if self.causal(tree):
                level = CAUSAL
            else:
                level = PROFILE if self.profile(tree) else GENERIC
            return (level, *self.quantifier_readings(tree, subject), *counts)
        allowed = self.walk(tree)
        return (*(reading for reading in READINGS if reading in allowed), *counts)

    def bare_number(self, node: Tree) -> bool:
        """Whether a number word stands anywhere below a node without "only", "at least", or
        "at most" beside it (stage d8b): its count is what ``quantifiers.numbers.expresses``
        says, and the sentence has the other count reading too."""
        children = [c for c in node[1:] if not isinstance(c, str)]
        if any(c[0] == "Num" for c in children):
            determiner = self.child(node, "Det")
            if determiner is None or self.gloss(determiner) not in _COUNT_WORDS:
                return True
        return any(self.bare_number(c) for c in children)

    def quantifier_readings(self, tree: Tree, subject: Tree) -> tuple[str, ...]:
        """The quantifiers that a class-level sentence's words allow: those of its determiner
        word, or of the bare plural. A scalar pole as the predicate word has none."""
        verb_phrase = self.child(tree, "VP")
        adjective = None if verb_phrase is None else self.child(verb_phrase, "A")
        if adjective is not None:
            concept = self.lexicon.lexeme(token_parts(self.token(adjective))[0]).concept
            if concept.startswith((SCALAR_PREFIX, PLACE_SCALAR_PREFIX)):
                # a pole of a scalar, or (stage c5b) of a place scalar of a category of places
                return ()
        determiner = self.child(subject, "Det")
        if determiner is None:
            # the "not" of a causal statement gives the fluent's value, and negates nothing; the
            # "not" of a profile statement gives its form (stage c5a)
            if (
                verb_phrase is None
                or not self.negated(verb_phrase)
                or self.causal(tree)
                or self.profile(tree)
            ):
                return self.bare_quantifiers
            readings = self.negated_bare_quantifiers
            if self.names_a_category(verb_phrase) and NEC_ALL in self.bare_quantifiers:
                readings = tuple(q for q in QUANTIFIER_READINGS if q == NEC_NO or q in readings)
            return readings
        return self.word_quantifiers.get(self.gloss(determiner), ())

    def causal(self, tree: Tree) -> bool:
        """Whether a class-level sentence is a causal statement: its verb phrase has ``become``
        or ``before``."""
        verb_phrase = self.child(tree, "VP")
        if verb_phrase is None:
            return False
        auxiliary = self.child(verb_phrase, "AUX")
        adverb = self.child(verb_phrase, "Adv")
        return (auxiliary is not None and self.gloss(auxiliary) == "become") or (
            adverb is not None and self.gloss(adverb) == BEFORE_WORD
        )

    def profile(self, tree: Tree) -> bool:
        """Whether a class-level sentence that is no causal statement is a profile statement
        (stage c5a), or (stage d9b) a link statement, which reads the same way: its verb phrase
        has no predicate word of its own, so its predicate is the copula with a prepositional
        phrase; the adjacency between two categories of places (stage d9b) is a generic
        sentence with its quantifier word."""
        verb_phrase = self.child(tree, "VP")
        if verb_phrase is None or self.causal(tree):
            return False
        if self.place_relation(verb_phrase):
            # the adjacency of two categories of places (stage d9b) is a generic sentence
            return False
        return all(self.child(verb_phrase, label) is None for label in ("V", "A", "NP-PRD"))

    def place_relation(self, verb_phrase: Tree) -> bool:
        """Whether a verb phrase's prepositional phrase holds the adjacency preposition between
        places (stage d9a), whose sentence is a static fact about two places."""
        for phrase in verb_phrase[1:]:
            if isinstance(phrase, str) or phrase[0] != "PP":
                continue
            adposition = self.child(phrase, "P")
            if adposition is None:
                continue
            concept = self.lexicon.lexeme(token_parts(self.token(adposition))[0]).concept
            if is_place_relation_label(concept):
                return True
        return False

    def negated(self, verb_phrase: Tree) -> bool:
        """Whether a verb phrase is negated: by ``not``, or by ``no`` on its predicate noun."""
        if self.child(verb_phrase, "Neg") is not None:
            return True
        nominal = self.child(verb_phrase, "NP-PRD")
        determiner = None if nominal is None else self.child(nominal, "Det")
        return determiner is not None and self.gloss(determiner) == "no"

    def names_a_category(self, verb_phrase: Tree) -> bool:
        """Whether the verb phrase's predicate is a membership predicate: a predicate noun whose
        concept is a category, of entities or (stage c5b) of places."""
        nominal = self.child(verb_phrase, "NP-PRD")
        noun = None if nominal is None else self.child(nominal, "N")
        if noun is None:
            return False
        concept = self.lexicon.lexeme(token_parts(self.token(noun))[0]).concept
        return concept.startswith((CATEGORY_PREFIX, PLACE_CATEGORY_PREFIX))

    def names_an_arrangement(self, verb_phrase: Tree) -> bool:
        """Whether the verb phrase's predicate noun is the noun of an arrangement fact (stage
        d10b), ``BOOLFL.<n>.NOUN``."""
        nominal = self.child(verb_phrase, "NP-PRD")
        noun = None if nominal is None else self.child(nominal, "N")
        if noun is None:
            return False
        concept = self.lexicon.lexeme(token_parts(self.token(noun))[0]).concept
        return arrangement_of(concept) is not None

    def walk(self, node: Tree) -> set[str]:
        """The readings that every verb phrase below a node allows."""
        allowed = {CAPACITY, EVENT, STATE, ABLE_NOW}
        previous: str | None = None
        for child in node[1:]:
            if isinstance(child, str):
                continue
            if child[0] == "VP":
                allowed &= self.verb_phrase(child, node[0] == "RC", previous)
                auxiliary = self.child(child, "AUX")
                previous = previous if auxiliary is None else self.gloss(auxiliary)
            allowed &= self.walk(child)
        return allowed

    def verb_phrase(self, node: Tree, in_clause: bool, previous: str | None) -> set[str]:
        """The readings that one verb phrase of a sentence about instances allows. ``previous``
        is the auxiliary of the verb phrases before it in a joined relative clause, which a verb
        phrase can leave out."""
        verb = self.child(node, "V")
        negated = self.child(node, "Neg") is not None
        auxiliary = self.child(node, "AUX")
        auxiliary_gloss = None if auxiliary is None else self.gloss(auxiliary)
        if auxiliary_gloss is None and previous is not None:
            auxiliary_gloss = previous
        if verb is None:
            adjective = self.child(node, "A")
            if self.names_an_arrangement(node):
                # the noun of an arrangement fact after the copula or become (stage d10b),
                # "it was a spear": a fluent's value at a time point, as its adjective is
                return {STATE}
            if adjective is None and self.child(node, "NP-PRD") is None:
                # a verb phrase with no predicate word of its own: the copula or become with a
                # prepositional phrase, a pair state at a time point (stage c4b), or (stage
                # d9a) the adjacency preposition between two places, a static fact
                if self.place_relation(node):
                    return {CAPACITY}
                return {STATE}
            if adjective is not None:
                concept = self.lexicon.lexeme(token_parts(self.token(adjective))[0]).concept
                if (
                    concept.startswith(FLUENT_PREFIX)
                    or concept.startswith(NUMERIC_PREFIX)
                    or auxiliary_gloss == "become"
                ):
                    return {STATE}
                if in_clause and negated and is_property_feature(concept):
                    # "that is not red" restricts its noun phrase, at any level
                    return {CAPACITY, EVENT, STATE, ABLE_NOW}
            return {CAPACITY}
        if auxiliary_gloss in self.auxiliary_readings:
            allowed = set(self.auxiliary_readings[auxiliary_gloss])
            if auxiliary is not None and self.marks(auxiliary) & _EVENT_MARKS:
                allowed.discard(CAPACITY)  # a capacity has no tense
            return allowed
        if negated or auxiliary is not None:
            return {CAPACITY}
        if self.marks(verb) & _EVENT_MARKS:
            return {EVENT}
        allowed = set()
        if self.bare_capacity or previous == "can":
            allowed.add(CAPACITY)
        if self.bare_event:
            allowed.add(EVENT)
        return allowed
