"""Layer 4: realization. A sentence plan becomes words and a parse tree.

The tree is a nested list of the form ``[label, child, ...]``, and its leaves are the sentence's
tokens. A token is a lexeme label, joined to the gloss of its affix when it has one
(``L.57-PLURAL``). The node labels are:

- ``S``, the sentence; ``NP-SBJ`` and ``NP-OBJ``, the subject and the object; ``VP``, the verb
  phrase; ``NP-PRD``, the noun of a "has" or "is a" predicate; ``AP``, the adjectives; ``PP``, a
  with-phrase; ``RC``, a relative clause;
- ``N``, ``V``, ``A``, ``Det``, ``Pro``, ``P``, ``Conj``, ``Rel``, ``AUX``, ``Neg``, and ``Adv``
  (the function word ``before`` of a precondition statement), the words;
- ``PLURAL``, ``PAST``, and ``PROGRESSIVE``, an inflection realized as a separate word. The word
  it marks is then a node with two children: ``["N", ["N", "L.57"], ["PLURAL", "L.190"]]``.

**The clause.** The subject, the verb phrase, and the object are placed by ``word_order.clause``.
When the verb and the object are neighbors (SVO, SOV, VOS, OVS), the object is inside the verb
phrase. When the subject stands between them (VSO, OSV), the object is a daughter of ``S``.

**The verb phrase.** The auxiliary (``can``, ``is``, ``has``) stands before or after the
predicate word by ``word_order.auxiliary``, and ``not`` stands right after or right before the
auxiliary by ``word_order.negation``.

**The noun phrase.** The noun is built outward: the adjectives, then the determiner, then the
with-phrases, then the relative clause, each placed before or after what is already there.

**The relative clause.** ``that`` comes first. A subject relative is one or more verb phrases
joined by ``and``. A verb phrase with the same auxiliary as the one before it leaves the
auxiliary out ("that are not red and not big"). An object relative is the clause's subject and
its verb, in the order of ``word_order.clause``.

**Number and agreement.** With number on, a class-level noun is plural. A verb with no auxiliary
agrees with its subject: it takes the plural marker when ``number.verb_marks`` names its
subject's number. A verb that carries a tense or aspect marker takes no agreement marker, and a
verb after ``can`` takes none. ``is`` and ``has`` agree by becoming ``are`` and ``have``.

**Tense and aspect.** An event's tense and aspect are in the plan. The morphology marks them or
not: a past event takes the past marker when tense is on, and a progressive event takes the
progressive marker when aspect is on. The present and the simple aspect are never marked.

**``can``.** A negative capacity always says ``can``. A positive capacity says ``can`` at
``grammar.can_rate``, for a category and for an instance. Without ``can``, and without a tense
or aspect marker, an instance's capacity and an event have the same words and the same tree.

**States, changes, and ``able_now``.** A state is the copula with the state adjective ("the
mouse is asleep", "is not asleep"); a change is ``become`` with the state adjective ("the mouse
become asleep", "become not asleep": the ``not`` gives the fluent's new value); an ``able_now``
sentence is "can" (``lexicon.can_words: shared``) or the word ``can_now`` (``distinct``) with
the verb, always with the auxiliary, and ``not`` for a blocked event. The tense of such a
sentence is marked on its auxiliary: as a separate word beside it, or, since stage b3b, as an
affix joined to it (``LEXEME.176-PAST``) when the morphology realizes the tense as an affix, so
that the past of "was", "became", and "could" has a form.

**Numeric fluents** (stage b3b). A numeric pole adjective is said like a state adjective at a
time point ("the owl was hungry": the copula and the adjective); a numeric change is ``become``
with the adjective's comparative form ("the owl became hungrier"); a numeric comparative is the
copula, the comparative form, and ``than`` the object, at a time point ("the owl was hungrier
than the mouse"); and a numeric effect statement is ``become`` with the comparative form and a
category as the subject ("things that eat things become fuller").

**Conditional causal statements** (stage b3b). The condition stands on the subject and on the
other participant: static literals as modifiers ("red things that things strike", "things that
strike things with wings"), and fluent literals as ``before`` predications of a relative clause
("things that strike things and are awake before", "things that strike things that are asleep
before").

**Comparatives** (stage b3a). "The owl is bigger than the mouse" is the copula with the
comparative form of the pole adjective and the standard of comparison: the function word
``than`` and the object noun phrase, as a ``PP`` placed where a verb's object stands. The
comparative form is an affix joined to the adjective (``LEXEME.39-COMPARATIVE``) or a separate
function word before or after it (``grammar.morphology.comparative``), and ``than`` stands
before the object or after it by ``word_order.adposition``.

**Causal statements.** The subject is the generic noun with a relative clause that names the
event ("things that catch things", "things that things catch", "things that sleep"): the verb
is bound to the event variable, in the present tense, so it carries no marker and never
``can``, and the other participant is the bare generic noun. An effect is ``become`` with the
state adjective ("become caught", "become not caught": the ``not`` gives the value), and a
precondition the copula with the state adjective and the function word ``before`` ("are awake
before"), which stands at the end of the verb phrase (``word_order.before: after_predicate``) or
at its start (``before_predicate``).

**Pair literals at the class level** (stage c5a). A causal statement about a pair fluent has a
prepositional predicate: ``become`` (an effect) or the copula with ``before`` (a precondition),
and the pair fluent's preposition with the bound pronoun ``them``, which refers back to the
other participant ("things that approach things become near them", "things that go to places
are not at them before"), or with a quantified generic noun for ``SOME`` ("things that grab
things are near no things before"). The ``PP`` stands where an object stands, and ``before``
stays at the edge of the verb phrase, after the ``PP`` when the ``PP`` is inside it. A profile
statement is the copula with the preposition and ``them``, and its subject's relative clause
has the preposition's object as its gap ("things that things are near are near them"): with
``word_order.stranding: strand`` the preposition stays where the object would stand, alone in
its ``PP``; with ``pied_pipe`` it moves to the front of the clause with the relative word, in
one ``PP``, before or after it by ``word_order.adposition``.

The grammar's own choices are drawn from the generator it is given: a synonym for a concept
with two lexemes, the adjective order when it is not fixed, and the ``can`` of a positive
capacity. The draws are made in one order, whatever the word order, so a word-order setting
never changes them.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from semantic_world.corpus.config import Config
from semantic_world.corpus.grammar import (
    CLASS_NP,
    COUNT_WORDS,
    GrammarError,
    NounPhrase,
    Predication,
    SentencePlan,
    check_plan,
)
from semantic_world.corpus.lexicon import (
    ABLE_NOW_WORD,
    ADJECTIVE,
    BEFORE_WORD,
    NUMBER_WORDS,
    THAN_WORD,
    THEM_WORD,
    Lexeme,
    Lexicon,
    arrangement_noun,
)
from semantic_world.corpus.propositions import (
    ARRANGEMENT,
    AT_LEAST,
    COUNT_KIND,
    EFFECT,
    EVENT_KINDS,
    EXACT,
    HAS,
    IS,
    LINK,
    MEMBER,
    NEC_NO,
    NO,
    PAIR_STATE,
    PART_PROPERTY_KIND,
    PLACE_RELATION,
    PRECONDITION,
    PREPOSITIONAL_STATE_KINDS,
    PROFILE,
    STATE_KIND,
    Count,
    Literal,
    backward_concept,
)
from semantic_world.corpus.propositions import COMPARATIVE as COMPARATIVE_KIND
from semantic_world.corpus.propositions import PAST as PAST_TENSE
from semantic_world.corpus.propositions import PROGRESSIVE as PROGRESSIVE_ASPECT
from semantic_world.corpus.streams import Streams
from semantic_world.corpus.world import World, is_part_property, part_and_property, part_of_count

PLURAL = "PLURAL"
PAST = "PAST"
PROGRESSIVE = "PROGRESSIVE"
COMPARATIVE = "COMPARATIVE"
"""The comparative inflection of a pole adjective (stage b3a): an affix or a word, like the
other markers, and always available."""
MARKERS = (PLURAL, PAST, PROGRESSIVE, COMPARATIVE)
NP_LABELS = ("NP-SBJ", "NP-OBJ")
WORD_LABELS = ("N", "V", "A", "Det", "Pro", "P", "Conj", "Rel", "AUX", "Neg", "Adv", "Num")
"""The labels of the word nodes; ``Num`` (stage d8b, WM.90) is a number word."""

Tree = list


def leaves(tree: Tree) -> list[str]:
    """The tokens of a tree, in order."""
    found: list[str] = []
    for child in tree[1:]:
        if isinstance(child, str):
            found.append(child)
        else:
            found += leaves(child)
    return found


def preorder(tree: Tree) -> list[Tree]:
    """Every node of a tree, a node before its children."""
    nodes = [tree]
    for child in tree[1:]:
        if not isinstance(child, str):
            nodes += preorder(child)
    return nodes


def token_parts(token: str) -> tuple[str, str | None]:
    """A token's lexeme label, and the gloss of its affix or None."""
    label, _, affix = token.partition("-")
    return label, affix or None


@dataclass(frozen=True)
class Sentence:
    """One realized sentence."""

    plan: SentencePlan
    tokens: tuple[str, ...]
    """Lexeme labels, each joined to the gloss of its affix when it has one."""
    tree: Tree
    formal: str
    conceptual: str
    referents: tuple[tuple[str, str | None], ...]
    """For each noun phrase (``NP-SBJ`` and ``NP-OBJ``), a node before its children: the
    instance or category it refers to, and the category its noun names (None for a pronoun)."""
    phrases: tuple[NounPhrase, ...]
    """For each noun phrase, in the same order: its part of the plan."""
    events: tuple[tuple[str, str, str | None] | None, ...]
    """For each verb phrase (``VP``), a node before its children: the event it reports, with
    its tense and its aspect; for a verb phrase about a time point (a state, a change, or what
    was possible then), the qualified time point (``SCENE.8.TIME.2``), the tense, and None;
    or None."""

    @property
    def event_labels(self) -> tuple[str | None, ...]:
        """For each verb phrase, the label of the event it reports, the time point it is
        about, or None."""
        return tuple(None if e is None else e[0] for e in self.events)


class Realizer:
    """The grammar of one language: a lexicon and the grammar settings."""

    def __init__(self, config: Config, lexicon: Lexicon, streams: Streams, world: World) -> None:
        self.settings = config.grammar
        self.order = config.grammar.word_order
        self.morphology = config.grammar.morphology
        self.lexicon = lexicon
        self.world = world
        """The world, for the sorts and signatures the grammar's checks read (stage d1)."""
        self.able_now_word = "can" if config.lexicon.can_words == "shared" else ABLE_NOW_WORD
        """The auxiliary of an ``able_now`` sentence."""
        self._marker = {
            PLURAL: self.morphology.number,
            PAST: self.morphology.tense,
            PROGRESSIVE: self.morphology.aspect,
            COMPARATIVE: self.morphology.comparative,
        }
        # The fixed adjective order (Jon's ruling WM.184, stage d8b): every adjective takes a
        # rank of its own from a part of the grammar stream keyed to its label, so that the
        # order of any two adjectives is the same in every world and corpus that has them, and
        # an adjective added later moves no other (WM.93's pattern for the words). Until stage
        # d8a the ranks were one permutation of the adjectives of phase (c).
        self.adjective_rank: dict[str, float] = {}
        for concept in lexicon.concepts:
            if concept.pos == ADJECTIVE:
                keyed = streams.substream("grammar", f"adjective_order:{concept.label}")
                self.adjective_rank[concept.label] = float(keyed.uniform(0, 1))
        self.expresses = config.quantifiers.numbers_expresses
        """What a bare number word means (``quantifiers.numbers.expresses``, stage d8b)."""

    def realize(self, plan: SentencePlan, rng: np.random.Generator) -> Sentence:
        """The words and the tree of a sentence plan. ``rng`` supplies the grammar's own
        choices."""
        check_plan(plan, self.world)
        return _Builder(self, rng).sentence(plan)

    # Renderings ------------------------------------------------------------------------------

    def formal(self, tokens: tuple[str, ...] | list[str]) -> str:
        """The formal rendering: each word as its gloss and its lexeme label, with the gloss of
        its affix (``C1.3/L.5-PLURAL``)."""
        words = []
        for token in tokens:
            label, affix = token_parts(token)
            word = f"{self.lexicon.lexeme(label).gloss}/{label}"
            words.append(word if affix is None else f"{word}-{affix}")
        return " ".join(words)

    def conceptual(self, tokens: tuple[str, ...] | list[str]) -> str:
        """The conceptual rendering: each word replaced by its concept label, joined to the
        gloss of its affix (``C1.3-PLURAL``)."""
        words = []
        for token in tokens:
            label, affix = token_parts(token)
            concept = self.lexicon.lexeme(label).concept
            words.append(concept if affix is None else f"{concept}-{affix}")
        return " ".join(words)


class _Builder:
    """The build of one sentence. The parts are built in one order (the subject, the verb phrase,
    then the object), so the draws do not depend on the word order."""

    def __init__(self, realizer: Realizer, rng: np.random.Generator) -> None:
        self.realizer = realizer
        self.lexicon = realizer.lexicon
        self.order = realizer.order
        self.morphology = realizer.morphology
        self.rng = rng
        self.referents: dict[int, tuple[str, str | None]] = {}
        self.phrases: dict[int, NounPhrase] = {}
        self.events: dict[int, tuple[str, str, str] | None] = {}
        clause = self.order.clause
        self.subject_first = clause.index("S") < clause.index("V")
        self.verb_first = clause.index("V") < clause.index("O")

    # Words -----------------------------------------------------------------------------------

    def lexeme(self, concept: str) -> Lexeme:
        """A lexeme of a concept: one of the two at random for a concept with a synonym."""
        lexemes = self.lexicon.lexemes_of(concept)
        if not lexemes:
            raise GrammarError(f"the concept {concept} has no word")
        if len(lexemes) == 1:
            return lexemes[0]
        return lexemes[int(self.rng.integers(len(lexemes)))]

    def function(self, label: str, gloss: str, marks: tuple[str, ...] = ()) -> Tree:
        """A function word, with its inflections: an affix joins the token (the tense affix on
        an auxiliary, stage b3b), and an inflection realized as a word stands beside it."""
        try:
            token = self.lexicon.function_word(gloss).label
        except KeyError as error:
            raise GrammarError(str(error.args[0])) from None
        affixes = [m for m in marks if self.realizer._marker[m].realization == "affix"]
        if len(affixes) > 1:
            raise GrammarError(f"a word takes one affix, and {gloss} would take {affixes}")
        if affixes:
            token = f"{token}-{affixes[0]}"
        words = [m for m in marks if self.realizer._marker[m].realization == "word"]
        if not words:
            return [label, token]
        before = [m for m in words if self.realizer._marker[m].position == "before"]
        after = [m for m in words if self.realizer._marker[m].position == "after"]
        return [
            label,
            *(self.function(m, m) for m in before),
            [label, token],
            *(self.function(m, m) for m in after),
        ]

    def word(self, label: str, concept: str, marks: tuple[str, ...] = ()) -> Tree:
        """A content word with its inflections: an affix joins the token, and an inflection
        realized as a word stands right before or right after it."""
        lexeme = self.lexeme(concept)
        affixes = [m for m in marks if self.realizer._marker[m].realization == "affix"]
        if len(affixes) > 1:
            raise GrammarError(f"a word takes one affix, and {concept} would take {affixes}")
        token = lexeme.label if not affixes else f"{lexeme.label}-{affixes[0]}"
        words = [m for m in marks if self.realizer._marker[m].realization == "word"]
        if not words:
            return [label, token]
        before = [m for m in words if self.realizer._marker[m].position == "before"]
        after = [m for m in words if self.realizer._marker[m].position == "after"]
        return [
            label,
            *(self.function(m, m) for m in before),
            [label, token],
            *(self.function(m, m) for m in after),
        ]

    # Noun phrases ----------------------------------------------------------------------------

    def plural(self, phrase: NounPhrase) -> bool:
        """Whether a noun phrase's noun takes the plural: a class-level phrase, unless its
        counting determiner says one (stage d8b, "at most one thing")."""
        if not self.morphology.number.enabled or phrase.kind != CLASS_NP:
            return False
        return phrase.count is None or phrase.count.number != 1

    def count_words(self, count: Count) -> list[Tree]:
        """The words of a counting determiner (stage d8b, WM.90): "only one" for exactly one,
        a bare number word for an exact count above one when ``quantifiers.numbers.expresses``
        is ``exact`` and for an at-least count when it is ``at_least``, and "at least" or "at
        most" with the number word otherwise. The language has number words up to the largest
        typical count of a part."""
        if count.number > len(NUMBER_WORDS):
            raise GrammarError(f"no number word says {count.number}")
        number = self.function("Num", NUMBER_WORDS[count.number - 1])
        if count.operator == EXACT:
            if count.number == 1:
                return [self.function("Det", COUNT_WORDS[EXACT]), number]
            if self.realizer.expresses != EXACT:
                raise GrammarError(
                    f"a bare number word says at least (quantifiers.numbers.expresses), so no "
                    f"words say exactly {count.number}"
                )
            return [number]
        if count.operator == AT_LEAST and self.realizer.expresses == AT_LEAST:
            return [number]
        return [self.function("Det", COUNT_WORDS[count.operator]), number]

    def noun_phrase(self, phrase: NounPhrase, label: str) -> Tree:
        if phrase.pronoun or phrase.bound_pronoun:
            # "it", or the bound pronoun "them" of a class-level statement (stage c5a)
            node = [label, self.function("Pro", "it" if phrase.pronoun else THEM_WORD)]
            self.referents[id(node)] = (phrase.referent, None)
            self.phrases[id(node)] = phrase
            return node
        assert phrase.noun is not None
        plural = self.plural(phrase)
        parts: list[Tree] = [self.word("N", phrase.noun, (PLURAL,) if plural else ())]
        adjectives = [x.feature for x in phrase.adjectives]
        if adjectives:
            if self.realizer.settings.adjective_order_fixed:
                adjectives.sort(key=lambda a: self.realizer.adjective_rank[a])
            else:
                adjectives = [adjectives[int(i)] for i in self.rng.permutation(len(adjectives))]
            group = ["AP", *(self.word("A", a) for a in adjectives)]
            parts = self.place(parts, [group], self.order.adjective)
        if phrase.determiner is not None:
            determiner = self.function("Det", phrase.determiner)
            parts = self.place(parts, [determiner], self.order.determiner)
        if phrase.count is not None:
            # a counting determiner (stage d8b, WM.90), where a determiner stands
            parts = self.place(parts, self.count_words(phrase.count), self.order.determiner)
        phrases: list[Tree] = []
        for part_label, literals in _with_phrase_groups(phrase.with_phrases):
            if phrases:
                phrases.append(self.function("Conj", "and"))
            positive = all(x.positive for x in literals)
            adposition = self.function("P", "with" if positive else "without")
            counts = [x for x in literals if x.count is not None]
            adjectives = [
                part_and_property(x.feature)[1] for x in literals if is_part_property(x.feature)
            ]
            # a with-phrase holds a part noun with an adjective, a number, or both (stage d10),
            # "with three long legs": the count's words (stage d8b) where a determiner stands,
            # the adjectives where an adjective stands, and the part noun in the plural above
            # one when counted
            plural = bool(counts) and counts[0].count.number != 1 and self.morphology.number.enabled  # type: ignore[union-attr]
            inner = [self.word("N", part_label, (PLURAL,) if plural else ())]
            if adjectives:
                if self.realizer.settings.adjective_order_fixed:
                    adjectives.sort(key=lambda a: self.realizer.adjective_rank[a])
                else:
                    adjectives = [adjectives[int(i)] for i in self.rng.permutation(len(adjectives))]
                group = ["AP", *(self.word("A", a) for a in adjectives)]
                inner = self.place(inner, [group], self.order.adjective)
            if counts:
                assert counts[0].count is not None
                inner = self.place(inner, self.count_words(counts[0].count), self.order.determiner)
            preposition = self.order.adposition == "preposition"
            phrases.append(
                ["PP", adposition, *inner] if preposition else ["PP", *inner, adposition]
            )
        if phrases:
            parts = self.place(parts, phrases, self.order.with_phrase)
        clause = self.relative_clause(phrase)
        if clause is not None:
            parts = self.place(parts, [clause], self.order.relative_clause)
        node = [label, *parts]
        self.referents[id(node)] = (phrase.referent, phrase.noun)
        self.phrases[id(node)] = phrase
        return node

    @staticmethod
    def place(parts: list[Tree], added: list[Tree], side: str) -> list[Tree]:
        return added + parts if side == "before" else parts + added

    def standard(self, phrase: NounPhrase) -> Tree:
        """The standard of a comparative: the function word ``than`` and the object noun
        phrase, as a ``PP``, with ``than`` before the noun phrase (``adposition: preposition``)
        or after it (``postposition``)."""
        return self.adpositional(self.function("P", THAN_WORD), phrase)

    def prepositional(self, concept: str, phrase: NounPhrase, backward: bool = False) -> Tree:
        """The prepositional phrase of a pair state (stage c4b): the pair fluent's word, a
        content lexeme, and the object noun phrase (an entity or a place), as a ``PP``, with the
        preposition before or after the noun phrase by ``word_order.adposition``, as ``than`` is
        placed. In the backward frame (stage d8b, WM.80) the word is the pair fluent's backward
        word, "below" for "above"."""
        word = backward_concept(concept) if backward else concept
        return self.adpositional(self.word("P", word), phrase)

    def adpositional(self, adposition: Tree, phrase: NounPhrase) -> Tree:
        target = self.noun_phrase(phrase, "NP-OBJ")
        if self.order.adposition == "preposition":
            return ["PP", adposition, target]
        return ["PP", target, adposition]

    def relative_clause(self, phrase: NounPhrase) -> Tree | None:
        clause = phrase.clause
        negated = [Predication(IS, x.feature, False) for x in phrase.negated]
        if clause is None and not negated:
            return None
        relativizer = self.function("Rel", "that")
        if clause is not None and clause.agent is not None:
            # An object relative: the clause's subject and its verb, with the head as the object.
            agent = self.noun_phrase(clause.agent, "NP-SBJ")
            if clause.predications[0].kind == PAIR_STATE:
                return self.prepositional_clause(
                    relativizer, agent, clause.predications[0], clause.agent
                )
            parts, _, _ = self.verb_phrase(clause.predications[0], clause.agent)
            verb_phrase = self.verb_node(parts, clause.predications[0])
            ordered = [agent, verb_phrase] if self.subject_first else [verb_phrase, agent]
            return ["RC", relativizer, *ordered]
        # A subject relative: verb phrases about the head, joined by "and".
        predications = negated + list(clause.predications if clause is not None else ())
        children: list[Tree] = [relativizer]
        previous: str | None = None
        for predication in predications:
            if len(children) > 1:
                children.append(self.function("Conj", "and"))
            parts, target, previous = self.verb_phrase(predication, phrase, elide=previous)
            if target is not None:
                parts = parts + [target] if self.verb_first else [target] + parts
            children.append(self.verb_node(parts, predication))
        return ["RC", *children]

    def prepositional_clause(
        self, relativizer: Tree, agent: Tree, predication: Predication, subject: NounPhrase
    ) -> Tree:
        """A relative clause whose predicate is the copula and a pair fluent's preposition,
        with the head as the preposition's object (stage c5a, "things that things are near").
        With ``word_order.stranding: strand`` the preposition stays where the object would
        stand, alone in its ``PP``: inside the verb phrase when the verb and the object are
        neighbors, and a daughter of the clause otherwise. With ``pied_pipe`` it moves to the
        front of the clause with the relative word, in one ``PP``: before the relative word
        (``adposition: preposition``) or after it (``postposition``)."""
        copula = "are" if self.plural(subject) and self.morphology.agreement else "is"
        words: list[Tree] = [self.function("AUX", copula)]
        adposition = self.word("P", predication.label)
        clause = self.order.clause
        if self.order.stranding == "pied_pipe":
            preposition = self.order.adposition == "preposition"
            front = (
                ["PP", adposition, relativizer] if preposition else ["PP", relativizer, adposition]
            )
            verb_phrase = self.verb_node(words, predication)
            ordered = [agent, verb_phrase] if self.subject_first else [verb_phrase, agent]
            return ["RC", front, *ordered]
        stranded: Tree = ["PP", adposition]
        if abs(clause.index("V") - clause.index("O")) == 1:
            inside = words + [stranded] if self.verb_first else [stranded] + words
            verb_phrase = self.verb_node(inside, predication)
            ordered = [agent, verb_phrase] if self.subject_first else [verb_phrase, agent]
        else:
            nodes = {"S": agent, "V": self.verb_node(words, predication), "O": stranded}
            ordered = [nodes[letter] for letter in clause]
        return ["RC", relativizer, *ordered]

    def with_object(self, parts: list[Tree], target: Tree) -> list[Tree]:
        """The words of a verb phrase with its object inside it, the object after the words or
        before them by the clause order. The function word ``before`` of a precondition stays
        at the edge of the verb phrase (stage c5a): after the object with ``word_order.before:
        after_predicate`` ("are near them before"), and before everything otherwise."""
        adverbs = [part for part in parts if part[0] == "Adv"]
        words = [part for part in parts if part[0] != "Adv"]
        inside = words + [target] if self.verb_first else [target] + words
        if not adverbs:
            return inside
        after = self.order.before == "after_predicate"
        return inside + adverbs if after else adverbs + inside

    # Verb phrases ----------------------------------------------------------------------------

    def verb_node(self, parts: list[Tree], predication: Predication) -> Tree:
        node = ["VP", *parts]
        if predication.bound:
            # the relative clause of a causal statement reports no event: the words say it
            self.events[id(node)] = None
        elif predication.event is not None:
            assert predication.tense is not None and predication.aspect is not None
            self.events[id(node)] = (predication.event, predication.tense, predication.aspect)
        elif predication.time is not None:
            assert predication.tense is not None
            self.events[id(node)] = (predication.time, predication.tense, None)
        else:
            self.events[id(node)] = None
        return node

    def verb_phrase(
        self,
        predication: Predication,
        subject: NounPhrase,
        elide: str | None = None,
        negate: bool = False,
    ) -> tuple[list[Tree], Tree | None, str | None]:
        """The words of a verb phrase without its object, the object's noun phrase, and the
        gloss of the auxiliary. ``elide`` is the auxiliary of the verb phrase before it in a
        joined relative clause: the same auxiliary is not said again. ``negate`` says the phrase
        is negated although its predication is positive: a bare plural that states ``no`` or
        ``nec_no`` ("penguins are not fish")."""
        morphology = self.morphology
        plural = self.plural(subject)
        agree = morphology.agreement
        kind = predication.kind
        polarity = predication.polarity and not negate
        auxiliary: str | None = None
        negated = False
        target: Tree | None = None
        # the tense of a sentence about a time point, marked on its auxiliary, as a word beside
        # it or as an affix joined to it (stage b3b)
        timed_marks: tuple[str, ...] = ()
        if predication.time is not None:
            if morphology.tense.enabled and predication.tense == PAST_TENSE:
                timed_marks = (PAST,)
        adverb: Tree | None = None
        head: Tree | None
        if kind in PREPOSITIONAL_STATE_KINDS or kind == PLACE_RELATION:
            # a prepositional predicate (stage c4b): the copula, or become for a change, and
            # the preposition with its object as a PP, placed where an object stands; the
            # verb phrase has no predicate word of its own; since stage d9a a computed fact's
            # preposition, and the adjacency preposition between two places
            auxiliary = "become" if predication.become else ("are" if plural and agree else "is")
            negated = not polarity
            head = None
            assert predication.object is not None
            target = self.prepositional(predication.label, predication.object, predication.backward)
        elif kind in (EFFECT, PRECONDITION, PROFILE, LINK) and predication.prepositional:
            # a pair literal at the class level (stage c5a): become (an effect) or the copula
            # (a precondition, with "before", or a profile statement), and the preposition with
            # the bound pronoun or a quantified generic noun as a PP, where an object stands;
            # since stage d8b a counted generic noun (a one-partner profile statement) and the
            # backward word (the backward frame); since stage d9b a link statement, the copula
            # with the second symbol's preposition and the bound pronoun
            auxiliary = "become" if kind == EFFECT else ("are" if plural and agree else "is")
            negated = not polarity
            head = None
            assert predication.object is not None
            target = self.prepositional(predication.label, predication.object, predication.backward)
            if kind == PRECONDITION:
                adverb = self.function("Adv", BEFORE_WORD)
        elif kind == STATE_KIND and predication.comparative_form:
            # a numeric change (stage b3b): become with the comparative form of the pole
            auxiliary = "become"
            head = self.word("A", predication.label, (COMPARATIVE,))
        elif kind == STATE_KIND:
            auxiliary = "become" if predication.become else ("are" if plural and agree else "is")
            negated = not polarity
            head = self.word("A", predication.label)
        elif kind == EFFECT and predication.comparative_form:
            # a numeric effect statement (stage b3b): become with the comparative form
            auxiliary = "become"
            head = self.word("A", predication.label, (COMPARATIVE,))
        elif kind in (EFFECT, PRECONDITION):
            # a causal statement: become, or the copula with "before", and the state adjective
            auxiliary = "become" if kind == EFFECT else ("are" if plural and agree else "is")
            negated = not polarity
            head = self.word("A", predication.label)
            if kind == PRECONDITION:
                adverb = self.function("Adv", BEFORE_WORD)
        elif kind in EVENT_KINDS and predication.time is not None:
            auxiliary, negated = self.realizer.able_now_word, not polarity
            head = self.word("V", predication.label)
            if predication.object is not None:
                target = self.noun_phrase(predication.object, "NP-OBJ")
        elif kind in EVENT_KINDS:
            # a one-place or a two-place event type, or (stage c4b) a place event type, whose
            # object is a place mention
            marks: tuple[str, ...] = ()
            if predication.event is not None:
                if morphology.tense.enabled and predication.tense == PAST_TENSE:
                    marks += (PAST,)
                if morphology.aspect.enabled and predication.aspect == PROGRESSIVE_ASPECT:
                    marks += (PROGRESSIVE,)
            elif not polarity:
                auxiliary, negated = "can", True
            else:
                level = "class" if subject.kind == CLASS_NP else "instance"
                if self.rng.random() < self.realizer.settings.can_rate[level]:
                    auxiliary = "can"
            marked_number = "plural" if plural else "singular"
            if (
                auxiliary is None
                and not marks
                and agree
                and morphology.number.verb_marks == marked_number
            ):
                marks = (PLURAL,)
            head = self.word("V", predication.label, marks)
            if predication.object is not None:
                target = self.noun_phrase(predication.object, "NP-OBJ")
        elif kind == HAS:
            auxiliary = "have" if plural and agree else "has"
            part = [self.word("N", predication.label)]
            if not polarity:
                part = self.place(part, [self.function("Det", "no")], self.order.determiner)
            head = ["NP-PRD", *part]
        elif kind == PART_PROPERTY_KIND:
            # a part property (stage d10): "has long wings", the part noun with the shared
            # adjective as the predicate noun phrase, "has no long wings" when negative
            auxiliary = "have" if plural and agree else "has"
            part_label, adjective = part_and_property(predication.label)
            part = [self.word("N", part_label)]
            group = ["AP", self.word("A", adjective)]
            part = self.place(part, [group], self.order.adjective)
            if not polarity:
                part = self.place(part, [self.function("Det", "no")], self.order.determiner)
            head = ["NP-PRD", *part]
        elif kind == COUNT_KIND:
            # a count (stage d10): "has three legs", the number's words where a determiner
            # stands and the part noun in the plural above one
            assert predication.count is not None
            auxiliary = "have" if plural and agree else "has"
            number_plural = predication.count.number != 1 and self.morphology.number.enabled
            part = [
                self.word("N", part_of_count(predication.label), (PLURAL,) if number_plural else ())
            ]
            part = self.place(part, self.count_words(predication.count), self.order.determiner)
            head = ["NP-PRD", *part]
        elif kind == ARRANGEMENT:
            # an arrangement noun (stage d10b, WM.87): the copula, or become for a change, and
            # the arrangement fact's noun with "a", "the stick became a spear"
            auxiliary = "become" if predication.become else ("are" if plural and agree else "is")
            negated = not polarity
            noun = [
                self.word("N", arrangement_noun(predication.label), (PLURAL,) if plural else ())
            ]
            if not plural:
                noun = self.place(noun, [self.function("Det", "a")], self.order.determiner)
            head = ["NP-PRD", *noun]
        elif kind == MEMBER:
            auxiliary = "are" if plural and agree else "is"
            negated = not polarity
            noun = [self.word("N", predication.label, (PLURAL,) if plural else ())]
            if not plural:
                noun = self.place(noun, [self.function("Det", "a")], self.order.determiner)
            head = ["NP-PRD", *noun]
        elif kind == COMPARATIVE_KIND:
            # the copula, the comparative form of the pole adjective, and "than" the object
            auxiliary = "are" if plural and agree else "is"
            head = self.word("A", predication.label, (COMPARATIVE,))
            assert predication.object is not None
            target = self.standard(predication.object)
        else:  # a property, a scalar or numeric pole, or an exposed patient projection
            auxiliary = "are" if plural and agree else "is"
            negated = not polarity
            head = self.word("A", predication.label)

        negation = self.function("Neg", "not") if negated else None
        before = self.order.auxiliary == "before"
        heads = [] if head is None else [head]
        if auxiliary is not None and auxiliary != elide:
            group = [self.function("AUX", auxiliary, timed_marks)]
            if negation is not None:
                after = self.order.negation == "after_auxiliary"
                group = group + [negation] if after else [negation] + group
            parts = group + heads if before else heads + group
        elif negation is not None:
            # the auxiliary is left out: "not" keeps its side of the predicate word
            parts = [negation, *heads] if before else [*heads, negation]
        else:
            parts = list(heads)
        if adverb is not None:
            parts = parts + [adverb] if self.order.before == "after_predicate" else [adverb] + parts
        return parts, target, auxiliary

    # The sentence ----------------------------------------------------------------------------

    def sentence(self, plan: SentencePlan) -> Sentence:
        subject = self.noun_phrase(plan.subject, "NP-SBJ")
        negate = plan.bare_plural and plan.quantifier in (NO, NEC_NO)
        parts, target, _ = self.verb_phrase(plan.predication, plan.subject, negate=negate)
        clause = self.order.clause
        if target is None:
            verb_phrase = self.verb_node(parts, plan.predication)
            children = [subject, verb_phrase] if self.subject_first else [verb_phrase, subject]
        elif abs(clause.index("V") - clause.index("O")) == 1:
            # the verb and the object are neighbors: the object is inside the verb phrase
            inside = self.with_object(parts, target)
            verb_phrase = self.verb_node(inside, plan.predication)
            children = [subject, verb_phrase] if self.subject_first else [verb_phrase, subject]
        else:
            # the subject stands between them: the object is a daughter of the sentence
            nodes = {"S": subject, "V": self.verb_node(parts, plan.predication), "O": target}
            children = [nodes[letter] for letter in clause]
        tree: Tree = ["S", *children]
        tokens = tuple(leaves(tree))
        nodes_in_order = preorder(tree)
        return Sentence(
            plan=plan,
            tokens=tokens,
            tree=tree,
            formal=self.realizer.formal(tokens),
            conceptual=self.realizer.conceptual(tokens),
            referents=tuple(self.referents[id(n)] for n in nodes_in_order if n[0] in NP_LABELS),
            phrases=tuple(self.phrases[id(n)] for n in nodes_in_order if n[0] in NP_LABELS),
            events=tuple(self.events[id(n)] for n in nodes_in_order if n[0] == "VP"),
        )


def tree_depth(tree: Tree) -> int:
    """The deepest nesting of relative clauses in a tree."""
    inner = max((tree_depth(c) for c in tree[1:] if not isinstance(c, str)), default=0)
    return inner + (1 if tree[0] == "RC" else 0)


def as_json(tree: Any) -> Any:
    """A tree as plain nested lists, for ``documents.jsonl``."""
    return [tree[0], *(c if isinstance(c, str) else as_json(c) for c in tree[1:])]


def _with_phrase_groups(literals: Sequence[Literal]) -> list[tuple[str, list[Literal]]]:
    """The with-phrases of a noun phrase grouped by their kind of part (stage d10), in the
    order of first mention: a count literal and the part property literals on the same part
    are said in one phrase, "with three long legs", and a plain part literal, positive or
    negative, in its own."""
    groups: dict[str, list[Literal]] = {}
    plain: list[tuple[str, list[Literal]]] = []
    for literal in literals:
        if literal.count is not None:
            part = literal.part
        elif is_part_property(literal.feature):
            part = part_and_property(literal.feature)[0]
        else:
            plain.append((literal.feature, [literal]))
            continue
        groups.setdefault(part, []).append(literal)
    return list(groups.items()) + plain
