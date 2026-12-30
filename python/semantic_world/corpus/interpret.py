"""Layer 4, backwards: a parse tree becomes the sentence plan it realizes.

``interpret`` reads a tree by its labels, so it does not need the word-order settings: a subject
is ``NP-SBJ`` wherever it stands. The words give the concepts. What the words cannot give comes
from the sentence's record: which instance each noun phrase refers to (``referents``), and which
event each verb phrase reports, with its tense and aspect (``events``), both in the order of the
tree, a node before its children.

The reading undoes the grammar's fixed choices:

- an adjective is a positive PROPERTY literal or a scalar pole, a with-phrase a positive PART
  literal, and a without-phrase a negative one;
- a verb phrase "is not A" in a relative clause is a negated PROPERTY literal of the
  restriction;
- a noun phrase with ``a`` or ``the``, or a pronoun, names an instance, and any other noun
  phrase names a category;
- a verb states a capacity when its subject is a category, with ``can`` or without. With an
  instance as its subject, a verb with ``can`` states a capacity, and a verb without ``can``
  reports an event or states a capacity. The words cannot tell the two apart when the tense and
  the aspect are not marked, so the record decides: the verb phrase reports the event that the
  record gives, and states a capacity when the record gives none. A verb with ``can`` (or the
  word ``can_now``) whose record gives a time point says what was possible then (``able_now``);
- a state adjective (the word of a fluent) states the fluent at the time point the record
  gives: a state with the copula, and a change with ``become``. With a category as the subject
  it makes a causal statement, an effect with ``become`` and a precondition with the copula and
  ``before``, and the subject's relative clause then names the event: its verb is bound to the
  event variable. Nothing of the record is needed: the words say it;
- a pole adjective is a comparison (stage b3a): with its comparative mark (an affix, or the
  word ``COMPARATIVE`` beside it) and the standard ``than`` + object, it is a comparative; a
  class-level pole takes its comparison class from the record (``standard``), as a class-level
  sentence takes its quantifier, because the words do not say it;
- a numeric pole adjective (stage b3b) states a numeric pole at the time point the record gives
  (the copula), a numeric change (``become`` and the comparative mark), or a numeric comparative
  at the time point (the comparative mark and ``than``); with a category as the subject and
  ``become``, it makes a numeric effect statement;
- in a causal statement, the modifiers of the subject and of the other participant, and the
  ``before`` predications of their relative clauses, are the condition of a conditional effect
  statement (stage b3b);
- a verb phrase without an auxiliary in a joined relative clause takes the auxiliary of the
  verb phrase before it, when that auxiliary fits its predicate word;
- a pair fluent's preposition with a category as the subject (stage c5a) makes a causal
  statement about a pair literal, an effect with ``become`` and a precondition with the copula
  and ``before``, or, with the copula alone, a profile statement; its object is the bound
  pronoun ``them`` or a quantified generic noun ("no things"); in an object relative, with the
  head as its object, it is the restrictor of a profile statement, wherever the preposition
  stands (stranded in its own ``PP``, or at the front of the clause with the relative word).

The quantifier of a class-level sentence is not in the words either: what "all" expresses is a
setting of the language, and a bare plural says nothing of it. The record gives it
(``quantifier``), as it gives the events, and the comparison class of a class-level pole
(``standard``).

The inflections, the adjective order, and the choice between synonyms carry no part of the plan,
and are ignored.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence

from semantic_world.corpus.grammar import (
    BACKWARD,
    CLASS_NP,
    COUNT_WORDS,
    FORWARD,
    INSTANCE_DETERMINERS,
    INSTANCE_NP,
    GrammarError,
    NounPhrase,
    Predication,
    RelativeClause,
    SentencePlan,
    pair_term_of,
)
from semantic_world.corpus.histories import is_time_key
from semantic_world.corpus.lexicon import (
    ABLE_NOW_WORD,
    BEFORE_WORD,
    NUMBER_WORDS,
    PREPOSITION,
    THAN_WORD,
    THEM_WORD,
    UNARY_EVENT,
    Lexicon,
    arrangement_of,
    backward_of,
)
from semantic_world.corpus.lexicon import PLACE_EVENT as PLACE_EVENT_TYPE
from semantic_world.corpus.propositions import (
    ARRANGEMENT,
    CAN,
    CAUSAL_KINDS,
    COMPARATIVE,
    COMPARISON,
    COMPUTED_STATE,
    COUNT_KIND,
    COUNT_MARK,
    EFFECT,
    EVENT_VARIABLE,
    EXACT,
    HAS,
    IS,
    LINK,
    MEMBER,
    NEC_ALL,
    NEC_NO,
    NO,
    PAIR_STATE,
    PART_PROPERTY_KIND,
    PLACE_EVENT,
    PLACE_RELATION,
    PRECONDITION,
    PRESENT,
    PROFILE,
    PROJECTION,
    STATE_KIND,
    VERB,
    Count,
    Literal,
    is_computed_pair_label,
    is_place_relation_label,
)
from semantic_world.corpus.realize import COMPARATIVE as COMPARATIVE_MARK
from semantic_world.corpus.realize import NP_LABELS, Tree, preorder, token_parts
from semantic_world.corpus.world import (
    FLUENT_PREFIX,
    NUMERIC_PREFIX,
    PATIENT_CAPACITY_PREFIX,
    PLACE_PATIENT_CAPACITY_PREFIX,
    PLACE_SCALAR_PREFIX,
    SCALAR_PREFIX,
)

ABLE_NOW_AUXILIARIES = ("can", ABLE_NOW_WORD)


def interpret(
    tree: Tree,
    lexicon: Lexicon,
    referents: Sequence[tuple[str, str | None]] | Sequence[str],
    events: Sequence[tuple[str, str, str | None] | None] = (),
    quantifier: str | None = None,
    standard: str | None = None,
    expresses: str = EXACT,
) -> SentencePlan:
    """The sentence plan that a tree realizes. ``referents`` gives the referent of every noun
    phrase, ``events`` the event of every verb phrase, as its label, its tense, and its aspect,
    or the time point a verb phrase is about (``SCENE.8.TIME.2``), its tense, and None, or
    None, in the order of the tree, ``quantifier`` the quantifier of a class-level sentence,
    ``standard`` the comparison class of a class-level pole, and ``expresses`` what a bare
    number word means (``quantifiers.numbers.expresses``, stage d8b). A backward word (stage
    d8b, WM.80) reads as its pair fluent in the backward frame."""
    return _Reader(tree, lexicon, referents, events, quantifier, standard, expresses).sentence()


COUNT_GLOSSES = {gloss: operator for operator, gloss in COUNT_WORDS.items()}
"""The count operator of each count word's gloss (stage d8b)."""


class _Reader:
    def __init__(
        self,
        tree: Tree,
        lexicon: Lexicon,
        referents: Sequence,
        events: Sequence,
        quantifier: str | None,
        standard: str | None = None,
        expresses: str = EXACT,
    ) -> None:
        self.tree = tree
        self.lexicon = lexicon
        self.quantifier = quantifier
        self.standard = standard
        self.expresses = expresses
        nodes = preorder(tree)
        phrases = [n for n in nodes if n[0] in NP_LABELS]
        verb_phrases = [n for n in nodes if n[0] == "VP"]
        if len(referents) != len(phrases):
            raise GrammarError(
                f"the tree has {len(phrases)} noun phrases, and {len(referents)} referents "
                "were given"
            )
        events = list(events) or [None] * len(verb_phrases)
        if len(events) != len(verb_phrases):
            raise GrammarError(
                f"the tree has {len(verb_phrases)} verb phrases, and {len(events)} events "
                "were given"
            )
        self.referent = {
            id(node): (r if isinstance(r, str) else r[0])
            for node, r in zip(phrases, referents, strict=True)
        }
        self.event = {id(node): e for node, e in zip(verb_phrases, events, strict=True)}

    # Words -----------------------------------------------------------------------------------

    def token(self, node: Tree) -> str:
        """The token of a word node, past any inflection realized as a separate word."""
        for child in node[1:]:
            if isinstance(child, str):
                return child
            if child[0] == node[0]:
                return self.token(child)
        raise GrammarError(f"the node {node[0]} holds no word")

    def marks(self, node: Tree) -> set[str]:
        """The inflections of a word node: its affix, and the markers that stand beside it."""
        found: set[str] = set()
        for child in node[1:]:
            if isinstance(child, str):
                affix = token_parts(child)[1]
            elif child[0] == node[0]:
                found |= self.marks(child)
                continue
            else:
                affix = child[0]
            if affix is not None:
                found.add(affix)
        return found

    def concept(self, node: Tree) -> str:
        return self.lexicon.lexeme(token_parts(self.token(node))[0]).concept

    def gloss(self, node: Tree) -> str:
        return self.lexicon.lexeme(token_parts(self.token(node))[0]).gloss

    @staticmethod
    def children(node: Tree, *labels: str) -> list[Tree]:
        return [c for c in node[1:] if not isinstance(c, str) and c[0] in labels]

    def child(self, node: Tree, *labels: str) -> Tree | None:
        found = self.children(node, *labels)
        if len(found) > 1:
            raise GrammarError(f"{node[0]} has more than one {' or '.join(labels)}")
        return found[0] if found else None

    # The sentence ----------------------------------------------------------------------------

    def sentence(self) -> SentencePlan:
        if self.tree[0] != "S":
            raise GrammarError(f"a sentence is an S, not {self.tree[0]}")
        subject_node = self.child(self.tree, "NP-SBJ")
        verb_phrase = self.child(self.tree, "VP")
        if subject_node is None or verb_phrase is None:
            raise GrammarError("a sentence has a subject and a verb phrase")
        subject = self.noun_phrase(subject_node)
        target = (
            self.child(self.tree, "NP-OBJ")
            or self.child(verb_phrase, "NP-OBJ")
            or self.standard_object(self.tree)
            or self.standard_object(verb_phrase)
        )
        # the preposition of a pair state (stage c4b): a PP whose adposition is a content
        # lexeme, under the sentence or the verb phrase, wherever the word order put it
        preposition = self.pair_preposition(self.tree) or self.pair_preposition(verb_phrase)
        predication, _ = self.predication(verb_phrase, target, subject.kind, None, preposition)
        if predication.kind in CAUSAL_KINDS:
            # a causal statement: the subject's relative clause names the event
            return SentencePlan(self.bound_subject(subject), predication, NEC_ALL)
        if predication.kind == PROFILE and subject.clause is not None:
            # a profile statement (stage c5a), or (stage d9b) a link statement, which has the
            # same shape with another symbol's preposition, or a subject relative: nec_all, as
            # the definition guarantees both
            term = pair_term_of(subject)
            if term.first or predication.label != term.pair_fluent:
                predication = dataclasses.replace(predication, kind=LINK)
            return SentencePlan(subject, predication, NEC_ALL)
        if predication.kind == PROFILE:
            return SentencePlan(subject, predication, NEC_ALL)
        quantifier = self.quantifier if subject.kind == CLASS_NP else None
        if (
            subject.kind == CLASS_NP
            and subject.determiner is None
            and quantifier in (NO, NEC_NO)
            and not predication.polarity
        ):
            # the negation of a bare plural states the quantifier ("penguins are not fish")
            predication = dataclasses.replace(predication, polarity=True)
        return SentencePlan(subject, predication, quantifier)

    def standard_object(self, node: Tree) -> Tree | None:
        """The object of a comparative under a node (the noun phrase of a ``PP`` whose
        adposition is ``than``), or (stage c4b) the object of a pair state's preposition (the
        noun phrase of a ``PP`` whose adposition is a content lexeme)."""
        for phrase in self.children(node, "PP"):
            adposition = self.child(phrase, "P")
            if adposition is not None and (
                self.gloss(adposition) == THAN_WORD or self.is_preposition(adposition)
            ):
                return self.child(phrase, "NP-OBJ")
        return None

    def is_preposition(self, node: Tree) -> bool:
        """Whether a ``P`` node holds a content preposition: the word of a pair fluent (stage
        c4b), as its lexeme's part of speech says."""
        return self.lexicon.lexeme(token_parts(self.token(node))[0]).pos == PREPOSITION

    def pair_preposition(self, node: Tree) -> str | None:
        """The concept of the content preposition of a ``PP`` under a node, or None: a pair
        fluent's own preposition, or (stage d8b) its backward word."""
        for phrase in self.children(node, "PP"):
            adposition = self.child(phrase, "P")
            if adposition is not None and self.is_preposition(adposition):
                return self.concept(adposition)
        return None

    @staticmethod
    def frame_of(preposition: str) -> tuple[str, str]:
        """The pair fluent and the frame that a content preposition's concept states (stage
        d8b, WM.80): the pair fluent itself in the forward frame, or, for a backward word
        (``PAIRFL.3.BACKWARD``), its pair fluent in the backward frame."""
        fluent = backward_of(preposition)
        return (preposition, FORWARD) if fluent is None else (fluent, BACKWARD)

    def count_of(self, word: str | None, number_node: Tree) -> Count:
        """A counting determiner (stage d8b, WM.90): a number word with "only" (exactly one),
        "at least", "at most", or alone, which says ``quantifiers.numbers.expresses``."""
        gloss = self.gloss(number_node)
        if gloss not in NUMBER_WORDS:
            raise GrammarError(f"{gloss!r} is not a number word")
        number = NUMBER_WORDS.index(gloss) + 1
        if word is None:
            return Count(self.expresses, number)
        operator = COUNT_GLOSSES[word]
        if operator == EXACT and number != 1:
            raise GrammarError("only goes with one")
        return Count(operator, number)

    @staticmethod
    def bound_subject(subject: NounPhrase) -> NounPhrase:
        """The subject of a causal statement, with the verb of its relative clause bound to the
        event variable: the clause names the events of the verb's event type. The clause's
        ``before`` predications stay as they are: the fluent condition of a conditional
        statement (stage b3b)."""
        clause = subject.clause
        kinds = (CAN, VERB, PLACE_EVENT)  # a place event type names its events too (stage c5a)
        verbs = [] if clause is None else [p for p in clause.predications if p.kind in kinds]
        if subject.kind != CLASS_NP or clause is None or len(verbs) != 1:
            raise GrammarError(
                "the subject of a causal statement is a category with a relative clause that "
                "names the event"
            )
        predications = tuple(
            dataclasses.replace(p, event=EVENT_VARIABLE, tense=PRESENT, aspect=None)
            if p.kind in kinds
            else p
            for p in clause.predications
        )
        return dataclasses.replace(
            subject, clause=dataclasses.replace(clause, predications=predications)
        )

    def noun_phrase(self, node: Tree) -> NounPhrase:
        referent = self.referent[id(node)]
        pronoun = self.child(node, "Pro")
        if pronoun is not None:
            if self.gloss(pronoun) == THEM_WORD:
                # the bound pronoun of a class-level statement (stage c5a): its referent is the
                # generic noun of the other participant
                return NounPhrase(CLASS_NP, referent)
            return NounPhrase(INSTANCE_NP, referent)
        noun_node = self.child(node, "N")
        if noun_node is None:
            raise GrammarError("a noun phrase has a noun or a pronoun")
        noun = self.concept(noun_node)
        determiner_node = self.child(node, "Det")
        determiner = None if determiner_node is None else self.gloss(determiner_node)
        count: Count | None = None
        number_node = self.child(node, "Num")
        if number_node is not None or determiner in COUNT_GLOSSES:
            # a counting determiner (stage d8b): the count words stand where a determiner does
            if number_node is None:
                raise GrammarError(f"the count word {determiner} goes with a number word")
            count = self.count_of(determiner if determiner in COUNT_GLOSSES else None, number_node)
            determiner = None
        kind = INSTANCE_NP if determiner in INSTANCE_DETERMINERS else CLASS_NP
        if kind == CLASS_NP and referent != noun:
            raise GrammarError(
                f"the noun names the category {noun}, and the referent given is {referent}"
            )
        literals: list[Literal] = []
        adjectives = self.child(node, "AP")
        if adjectives is not None:
            literals += [Literal(self.concept(a)) for a in self.children(adjectives, "A")]
        for phrase in self.children(node, "PP"):
            adposition = self.child(phrase, "P")
            part = self.child(phrase, "N")
            if adposition is None or part is None:
                raise GrammarError("a with-phrase has an adposition and a noun")
            number_node = self.child(phrase, "Num")
            count_node = self.child(phrase, "Det")
            adjectives = self.child(phrase, "AP")
            described = False
            if number_node is not None or count_node is not None:
                # a counted part noun (stage d8b, WM.90), "with at least two wings"
                if number_node is None or self.gloss(adposition) != "with":
                    raise GrammarError("a counted part noun is said with 'with' and a number word")
                word = None if count_node is None else self.gloss(count_node)
                if word is not None and word not in COUNT_GLOSSES:
                    raise GrammarError(f"{word!r} is not a count word")
                part_count = self.count_of(word, number_node)
                literals.append(Literal(f"{COUNT_MARK}{self.concept(part)}", True, part_count))
                described = True
            if adjectives is not None:
                # a part noun with an adjective (stage d10), "with long wings": the part
                # property feature of the whole, positive
                if self.gloss(adposition) != "with":
                    raise GrammarError("a part property is said with 'with'")
                for adjective in self.children(adjectives, "A"):
                    literals.append(Literal(f"{self.concept(part)}.{self.concept(adjective)}"))
                described = True
            if described:
                continue
            literals.append(Literal(self.concept(part), self.gloss(adposition) == "with"))
        clause: RelativeClause | None = None
        clause_node = self.child(node, "RC")
        if clause_node is not None:
            agent_node = self.child(clause_node, "NP-SBJ")
            verb_phrases = self.children(clause_node, "VP")
            if agent_node is not None:
                # an object relative: its own subject, and one verb whose patient is the head
                agent = self.noun_phrase(agent_node)
                if len(verb_phrases) != 1:
                    raise GrammarError("an object relative has one verb phrase")
                # the preposition of a prepositional predicate whose object is the head (stage
                # c5a): stranded in the verb phrase or in the clause, or at the front of the
                # clause with the relative word
                preposition = self.pair_preposition(clause_node) or self.pair_preposition(
                    verb_phrases[0]
                )
                predication, _ = self.predication(
                    verb_phrases[0], None, agent.kind, None, preposition, gap=True
                )
                clause = RelativeClause((predication,), agent)
            else:
                predications = []
                previous: str | None = None
                for verb_phrase in verb_phrases:
                    target = self.child(verb_phrase, "NP-OBJ")
                    # a prepositional predicate in a subject relative (stage d9b): "things that
                    # are near things", the subject of a link statement
                    preposition = self.pair_preposition(verb_phrase)
                    if preposition is not None and target is None:
                        target = self.standard_object(verb_phrase)
                    predication, previous = self.predication(
                        verb_phrase, target, kind, previous, preposition, clause=True
                    )
                    if predication.kind == IS and not predication.polarity:
                        literals.append(Literal(predication.label, False))
                    else:
                        predications.append(predication)
                if predications:
                    clause = RelativeClause(tuple(predications))
        return NounPhrase(kind, referent, noun, determiner, tuple(literals), clause, count)

    def predication(
        self,
        node: Tree,
        target: Tree | None,
        subject_kind: str,
        previous: str | None,
        preposition: str | None = None,
        gap: bool = False,
        clause: bool = False,
    ) -> tuple[Predication, str | None]:
        """The predication of a verb phrase, and the gloss of its auxiliary. ``previous`` is the
        auxiliary of the verb phrase before it in a joined relative clause. ``preposition`` is
        the concept of the pair fluent's preposition when the sentence has a ``PP`` of one
        (stage c4b): the verb phrase is then a pair state, the copula or ``become`` with the
        preposition's object. ``gap`` says the verb phrase is that of an object relative, whose
        head is the object (stage c5a); ``clause`` that it is one of a subject relative (stage
        d9b)."""
        auxiliary_node = self.child(node, "AUX")
        auxiliary = None if auxiliary_node is None else self.gloss(auxiliary_node)
        polarity = self.child(node, "Neg") is None
        verb = self.child(node, "V")
        adjective = self.child(node, "A")
        nominal = self.child(node, "NP-PRD")
        if preposition is not None and verb is None and adjective is None and nominal is None:
            # a prepositional predicate (stage c4b): a pair state at the time point the record
            # gives, with the copula, or a pair change with become; since stage d9a a computed
            # state the same way, and the adjacency between two places, static, with the copula
            if is_place_relation_label(preposition):
                # the adjacency between two places (stage d9a), or (stage d9b) between the
                # places of two categories: static, with the copula
                if target is None:
                    raise GrammarError(f"the preposition {preposition} has no object")
                if auxiliary not in ("is", "are"):
                    raise GrammarError("the adjacency between places is stated with the copula")
                if self.event[id(node)] is not None:
                    raise GrammarError("the adjacency between places is static: no time point")
                return (
                    Predication(PLACE_RELATION, preposition, polarity, self.noun_phrase(target)),
                    auxiliary,
                )
            if subject_kind == CLASS_NP:
                return self.class_preposition(
                    node, preposition, auxiliary, polarity, target, gap, clause
                )
            if target is None:
                raise GrammarError(f"the preposition {preposition} has no object")
            report = self.event[id(node)]
            if report is None or not is_time_key(report[0]):
                raise GrammarError(
                    f"the preposition {preposition} states a pair at a time point, and no time "
                    "point was given for its verb phrase"
                )
            if auxiliary not in ("is", "are", "become"):
                raise GrammarError("a pair is stated with the copula or with become")
            time, tense, _ = report
            patient = self.noun_phrase(target)
            label, frame = self.frame_of(preposition)
            return (
                Predication(
                    COMPUTED_STATE if is_computed_pair_label(label) else PAIR_STATE,
                    label,
                    polarity,
                    patient,
                    tense=tense,
                    time=time,
                    become=auxiliary == "become",
                    frame=frame,
                ),
                auxiliary,
            )
        if auxiliary is None and previous is not None:
            # an auxiliary that is not said again, when it fits the predicate word
            fits = (
                (previous in ABLE_NOW_AUXILIARIES and verb is not None)
                or (previous in ("is", "are") and (adjective is not None or nominal is not None))
                or (previous in ("has", "have") and nominal is not None)
            )
            if fits:
                auxiliary = previous
        if verb is not None:
            concept = self.concept(verb)
            # the verb's kind from its lexeme's concept type (stage d1), which the lexicon took
            # from the world's event types: a one-place event type, a place event type (a move
            # or an act at a place, stage c4b), or a two-place event type or category
            concept_type = self.lexicon.concept(concept).type
            if concept_type == UNARY_EVENT:
                kind = CAN
            elif concept_type == PLACE_EVENT_TYPE:
                kind = PLACE_EVENT
            else:
                kind = VERB
            patient = None if target is None else self.noun_phrase(target)
            report = self.event[id(node)]
            if report is not None and is_time_key(report[0]):
                if auxiliary not in ABLE_NOW_AUXILIARIES or subject_kind != INSTANCE_NP:
                    raise GrammarError(
                        "what was possible at a time point is said with can (or can_now) and an "
                        "instance as its subject"
                    )
                time, tense, _ = report
                return (
                    Predication(kind, concept, polarity, patient, tense=tense, time=time),
                    auxiliary,
                )
            if report is None:
                marks = self.marks(verb) & {"PAST", "PROGRESSIVE"}
                if marks:
                    raise GrammarError(
                        f"the verb is marked {sorted(marks)}, so it reports an event, and no "
                        "event was given for it"
                    )
                return Predication(kind, concept, polarity, patient), auxiliary
            if auxiliary is not None or subject_kind != INSTANCE_NP:
                raise GrammarError(
                    "an event is reported by a verb with no auxiliary and an instance as its "
                    "subject"
                )
            event, tense, aspect = report
            return Predication(kind, concept, polarity, patient, event, tense, aspect), auxiliary
        if adjective is not None:
            concept = self.concept(adjective)
            if concept.startswith(NUMERIC_PREFIX):
                return self.numeric(node, concept, auxiliary, polarity, target, subject_kind)
            if concept.startswith(FLUENT_PREFIX) and subject_kind == CLASS_NP:
                # a causal statement: an effect with become, a precondition with the copula
                # and "before"
                adverb = self.child(node, "Adv")
                before = adverb is not None and self.gloss(adverb) == BEFORE_WORD
                if auxiliary == "become" and not before:
                    return Predication(EFFECT, concept, polarity), auxiliary
                if auxiliary in ("is", "are") and before:
                    return Predication(PRECONDITION, concept, polarity), auxiliary
                raise GrammarError(
                    f"the state adjective {concept} with a category as the subject makes a "
                    "causal statement: an effect with become, or a precondition with the copula "
                    f"and {BEFORE_WORD}"
                )
            if concept.startswith(FLUENT_PREFIX):
                report = self.event[id(node)]
                if report is None or not is_time_key(report[0]):
                    raise GrammarError(
                        f"the state adjective {concept} states a fluent at a time point, and no "
                        "time point was given for its verb phrase"
                    )
                if auxiliary not in ("is", "are", "become"):
                    raise GrammarError("a fluent is stated with the copula or with become")
                time, tense, _ = report
                become = auxiliary == "become"
                return (
                    Predication(
                        STATE_KIND, concept, polarity, tense=tense, time=time, become=become
                    ),
                    auxiliary,
                )
            if self.event[id(node)] is not None:
                raise GrammarError(
                    f"the adjective {concept} is static, and a time point was given for its "
                    "verb phrase"
                )
            if concept.startswith(SCALAR_PREFIX) or concept.startswith(PLACE_SCALAR_PREFIX):
                if COMPARATIVE_MARK in self.marks(adjective):
                    # a comparative: the pole adjective's comparative form, and "than" the object
                    if target is None:
                        raise GrammarError(
                            f"the comparative {concept} has no standard: than and a noun phrase"
                        )
                    patient = self.noun_phrase(target)
                    return Predication(COMPARATIVE, concept, polarity, patient), auxiliary
                standard = self.standard if subject_kind == CLASS_NP else None
                return Predication(COMPARISON, concept, polarity, standard=standard), auxiliary
            if concept.startswith(PATIENT_CAPACITY_PREFIX) or concept.startswith(
                PLACE_PATIENT_CAPACITY_PREFIX
            ):
                kind = PROJECTION
            else:
                kind = IS
            return Predication(kind, concept, polarity), auxiliary

        if nominal is None:
            raise GrammarError("a verb phrase has a verb, an adjective, or a predicate noun")
        return self.nominal(node, nominal, auxiliary, polarity)

    def class_preposition(
        self,
        node: Tree,
        preposition: str,
        auxiliary: str | None,
        polarity: bool,
        target: Tree | None,
        gap: bool,
        clause: bool = False,
    ) -> tuple[Predication, str | None]:
        """A pair fluent's preposition with a category as the subject (stage c5a). In an
        object relative, with the head as its object, it is the restrictor of a profile
        statement ("things that things are near"); in a subject relative, with the bare generic
        noun as its object, the restrictor of a link statement (stage d9b, "things that are
        near things"). In the main clause it is an effect (``become``), a precondition (the
        copula and ``before``), or a profile or link statement (the copula alone), with the
        bound pronoun or a quantified generic noun as its object."""
        label, frame = self.frame_of(preposition)
        if clause:
            if auxiliary not in ("is", "are") or target is None:
                raise GrammarError(
                    f"the preposition {preposition} in a subject relative is said with the "
                    "copula, and has an object"
                )
            return Predication(
                PAIR_STATE, label, polarity, self.noun_phrase(target), frame=frame
            ), (auxiliary)
        if gap:
            if auxiliary not in ("is", "are") or not polarity or target is not None:
                raise GrammarError(
                    f"the preposition {preposition} in an object relative is said with the "
                    "copula, is never negated, and has the head as its object"
                )
            return Predication(PAIR_STATE, label, frame=frame), auxiliary
        if target is None:
            raise GrammarError(f"the preposition {preposition} has no object")
        patient = self.noun_phrase(target)
        adverb = self.child(node, "Adv")
        before = adverb is not None and self.gloss(adverb) == BEFORE_WORD
        if auxiliary == "become" and not before:
            kind = EFFECT
        elif auxiliary in ("is", "are") and before:
            kind = PRECONDITION
        elif auxiliary in ("is", "are"):
            kind = PROFILE
        else:
            raise GrammarError(
                f"the preposition {preposition} with a category as the subject makes an effect "
                f"with become, a precondition with the copula and {BEFORE_WORD}, or a profile "
                "statement with the copula"
            )
        return Predication(kind, label, polarity, patient, frame=frame), auxiliary

    def numeric(
        self,
        node: Tree,
        concept: str,
        auxiliary: str | None,
        polarity: bool,
        target: Tree | None,
        subject_kind: str,
    ) -> tuple[Predication, str | None]:
        """A numeric pole adjective (stage b3b): an effect statement with a category as the
        subject (``become`` with the comparative form), a numeric condition of a conditional
        causal statement with a category as the subject (the copula and ``before``, "that are
        hungry before", WM.35), or, at the time point the record gives, a change (``become``
        and the comparative form), a comparative (the comparative form and ``than``), or a pole
        (the copula)."""
        adjective = self.child(node, "A")
        assert adjective is not None
        comparative = COMPARATIVE_MARK in self.marks(adjective)
        if subject_kind == CLASS_NP:
            adverb = self.child(node, "Adv")
            before = adverb is not None and self.gloss(adverb) == BEFORE_WORD
            if auxiliary in ("is", "are") and before and not comparative and target is None:
                return Predication(PRECONDITION, concept, polarity), auxiliary
            if auxiliary != "become" or not comparative or target is not None or before:
                raise GrammarError(
                    f"the numeric adjective {concept} with a category as the subject makes an "
                    "effect statement, become with the comparative form, or a numeric condition, "
                    f"the copula with {BEFORE_WORD}"
                )
            return Predication(EFFECT, concept, polarity), auxiliary
        report = self.event[id(node)]
        if report is None or not is_time_key(report[0]):
            raise GrammarError(
                f"the numeric adjective {concept} is about a time point, and no time point was "
                "given for its verb phrase"
            )
        time, tense, _ = report
        if comparative and target is not None:
            if auxiliary not in ("is", "are"):
                raise GrammarError("a numeric comparative takes the copula")
            patient = self.noun_phrase(target)
            return (
                Predication(COMPARATIVE, concept, polarity, patient, tense=tense, time=time),
                auxiliary,
            )
        if comparative:
            if auxiliary != "become":
                raise GrammarError("a numeric change is become with the comparative form")
            return (
                Predication(STATE_KIND, concept, polarity, tense=tense, time=time, become=True),
                auxiliary,
            )
        if auxiliary not in ("is", "are"):
            raise GrammarError("a numeric pole is stated with the copula")
        return Predication(COMPARISON, concept, polarity, tense=tense, time=time), auxiliary

    def nominal(
        self, node: Tree, nominal: Tree, auxiliary: str | None, polarity: bool
    ) -> tuple[Predication, str | None]:
        noun = self.child(nominal, "N")
        if noun is None:
            raise GrammarError("a predicate noun phrase has a noun")
        concept = self.concept(noun)
        fact = arrangement_of(concept)
        if fact is not None:
            # an arrangement noun (stage d10b, WM.87): the arrangement fact at the time point
            # of the verb phrase, with the copula (a state) or become (a change)
            report = self.event.get(id(node))
            if report is None or not is_time_key(report[0]):
                raise GrammarError(
                    f"the arrangement noun {concept} states a fact at a time point, and no time "
                    "point was given for its verb phrase"
                )
            if auxiliary not in ("is", "are", "become"):
                raise GrammarError("an arrangement is stated with the copula or with become")
            time, tense, _ = report
            return (
                Predication(
                    ARRANGEMENT,
                    fact,
                    polarity,
                    tense=tense,
                    time=time,
                    become=auxiliary == "become",
                ),
                auxiliary,
            )
        if auxiliary in ("has", "have"):
            determiner = self.child(nominal, "Det")
            word = None if determiner is None else self.gloss(determiner)
            negative = word == "no"
            number_node = self.child(nominal, "Num")
            adjectives = self.child(nominal, "AP")
            if number_node is not None or word in COUNT_GLOSSES:
                # a count (stage d10): "has three legs", the number's words before the part noun
                if number_node is None or negative or adjectives is not None:
                    raise GrammarError("a count predicate is a number's words and a part noun")
                count = self.count_of(word if word in COUNT_GLOSSES else None, number_node)
                return Predication(
                    COUNT_KIND, f"{COUNT_MARK}{concept}", True, count=count
                ), auxiliary
            if adjectives is not None:
                # a part property (stage d10): "has long wings", the part noun with the shared
                # adjective, "has no long wings" when negative
                words = self.children(adjectives, "A")
                if len(words) != 1:
                    raise GrammarError("a part property predicate has one adjective")
                label = f"{concept}.{self.concept(words[0])}"
                return Predication(PART_PROPERTY_KIND, label, not negative), auxiliary
            return Predication(HAS, concept, not negative), auxiliary
        return Predication(MEMBER, concept, polarity), auxiliary
