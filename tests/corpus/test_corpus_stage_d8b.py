"""Stage d8b of phase (d) (``docs/specs/WORLD_PHASE_D.md``, "Grammar", "Class level", "Readings",
and "Test sets"; Jon's decision WM.180 on the split of stage d8): the grammar of the new words.

- **Backward frames (WM.80).** A pair state on a pair fluent with a backward word is said in
  the forward or the backward frame: the document's topic, or the argument mentioned first, is
  the subject, and where neither applies the backward frame is drawn at ``lexicon.backward_rate``
  from the ``frames`` stream. The sentence's record notes its frame; its logical form is the
  forward fact; ``interpret(tree)`` recovers the plan in every clause order. A ``SOMEOF``
  statement and a backward one-partner statement are said backward, the only way to say them.
- **Counting determiners (WM.90).** ``only one``, ``at most one``, and the number words stand on
  the object of a preposition and on a part noun; ``quantifiers.numbers.expresses`` says what a
  bare number word means, and the logical form always records the operator (WM.101). The
  one-partner profile statements say what the functional, total, and backward functional
  profiles guarantee, and they are true by the independent oracle.
- **Test sets.** The ``frame`` change of the state sets restates a pair state in the backward
  frame against the backward word with the forward fact's arguments; the ``number`` change of
  the profile sets puts another count on a one-partner statement.
- **Jon's rulings on stage d8a's questions.** WF.59: the frequent half of the function words is
  counted over the words the corpus uses. WM.182: the place taxonomies read their scalars
  rarely. WM.183: the rule against empty statements reads the analysis by individual where the
  world runs it. (WM.184, the adjective ranks keyed to their labels, is tested in
  ``test_corpus_stage_d8a.py``.)

The fast tier runs the tiny world, the carry example's world (``tiny_carry.yaml``: a backward
functional pair fluent, two pair fluents with backward words, and ``SOMEOF`` in the
preconditions), and the pair example's world (``tiny_pairs.yaml``: three pair fluents with
backward words); the slow tier the default world.
"""

from __future__ import annotations

import dataclasses
import itertools
import json
from collections import Counter

import numpy as np
import pytest
import yaml
from corpus_support import REPO, Case
from test_corpus_pairs_places import LONG_RUN, LONG_SETTINGS, LONG_SITUATIONAL, MANY, scenes_json

from semantic_world.corpus import interpret
from semantic_world.corpus.grammar import (
    BACKWARD,
    CLASS_NP,
    FORWARD,
    FRAMES,
    GrammarError,
    NounPhrase,
    Predication,
    SentencePlan,
    check_plan,
    realizable_condition,
)
from semantic_world.corpus.lexicon import COUNT_WORDS as COUNT_GLOSSES
from semantic_world.corpus.lexicon import NUMBER_WORDS
from semantic_world.corpus.logical import logical_form
from semantic_world.corpus.mentions import plan_for
from semantic_world.corpus.planner import INITIAL_STATE, RESULT
from semantic_world.corpus.propositions import (
    ABLE_NOW,
    AT_LEAST,
    AT_MOST,
    BACKWARD_PARTNERS,
    CAN,
    CHANGE,
    CLASS,
    COUNT_FORMS,
    COUNT_MARK,
    EXACT,
    NEC_ALL,
    PAIR_STATE,
    PARTNERS,
    PROFILE,
    STATE,
    STATE_KIND,
    THING,
    VACUOUS_EVENT_TYPE,
    VACUOUS_FIXED_FLUENT,
    VACUOUS_INDIVIDUAL_KINDS,
    VACUOUS_PAIR,
    CategoryTerm,
    Count,
    Literal,
    Predicate,
    Proposition,
    backward_concept,
    count_word_concepts,
    is_pair_label,
    is_someof_label,
    other_role,
)
from semantic_world.corpus.readings import COUNT_READINGS, readings
from semantic_world.corpus.realize import leaves
from semantic_world.corpus.renderings import (
    RenderingError,
    parse_propositional,
    proposition_of,
    propositional,
    write,
)
from semantic_world.corpus.request import wordform_request
from semantic_world.corpus.testsets import FRAME, NUMBER, SAYABLE_COUNTS, false_items

WORLDS = ("tiny", pytest.param("default", marks=pytest.mark.slow))
RUN_WORLDS = ("tiny_carry", pytest.param("default", marks=pytest.mark.slow))
"""The worlds whose runs the frame tests read: the carry example's world has two pair fluents
with backward words between entities that often pair."""
STATEMENT_WORLDS = (
    "tiny",
    "tiny_pairs",
    "tiny_carry",
    pytest.param("default", marks=pytest.mark.slow),
)
HAND_FILES = {"tiny_pairs": "data/world/tiny_pairs.yaml"}
CLAUSE_ORDERS = ("SVO", "SOV", "VSO", "VOS", "OVS", "OSV")
ADPOSITIONS = ("preposition", "postposition")
EXPRESSES = (EXACT, AT_LEAST)
FRAME_KEYS = {
    "forward_by_topic",
    "backward_by_topic",
    "forward_by_rate",
    "backward_by_rate",
    "backward_only",
}


@pytest.fixture(scope="module")
def worlds(cases, tmp_path_factory: pytest.TempPathFactory):
    """The worlds of the statement tests: those of ``cases``, and the pair example's world."""
    root = tmp_path_factory.mktemp("d8b_worlds")
    made: dict[str, Case] = {}

    def case(name: str) -> Case:
        if name in HAND_FILES:
            if name not in made:
                made[name] = Case(name, str(REPO / HAND_FILES[name]), root / name)
            return made[name]
        return cases(name)

    return case


def word_order(clause: str, adposition: str, **more) -> dict:
    return {"grammar": {"word_order": {"clause": clause, "adposition": adposition}}, **more}


def round_trip(case: Case, plan: SentencePlan, settings: dict, expresses: str = EXACT):
    """The plan realized under the settings and read back by ``interpret``: the sentence."""
    realizer = case.realizer(**settings)
    sentence = realizer.realize(plan, np.random.default_rng(0))
    assert tuple(leaves(sentence.tree)) == sentence.tokens
    read = interpret(
        sentence.tree,
        realizer.lexicon,
        sentence.referents,
        sentence.events,
        plan.quantifier,
        plan.predication.standard,
        expresses,
    )
    assert read == plan, sentence.conceptual
    return sentence


def first_mentions(document, index: int) -> list[str]:
    """The referents the document mentioned before its sentence ``index``, in the order of
    their first mention."""
    order: dict[str, None] = {}
    for sentence in document.sentences[:index]:
        for phrase in sentence.plan.noun_phrases():
            order.setdefault(phrase.referent, None)
    return list(order)


# ---------------------------------------------------------------------------------------------
# Backward frames
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", RUN_WORLDS)
def test_a_sentence_about_a_pair_fluent_with_a_backward_word_notes_its_frame(
    cases, runs, name
) -> None:
    """Every sentence whose prepositional predicate is a pair fluent between entities with a
    backward word notes its frame, and no other sentence does. A backward sentence puts the
    pair's second argument in the subject and the first after the backward word, and its
    logical form is the forward fact, true by the independent oracle. At the instance level the
    frame follows the topic, then the order of first mention; only where neither decides is it
    drawn. The statistics count how the frames were chosen. The default world states a framed
    pair state in about 1 document in 90 (114 in the shipped run of 10,000 documents at stage
    d9a), so its run is the long one."""
    case = cases(name)
    settings = LONG_SETTINGS if name == "default" else MANY
    corpus = runs(name, LONG_RUN if name == "default" else None, **settings)
    planner, facts, world = corpus.planner, corpus.planner.facts, case.world
    oracle = case.oracle(**settings)
    scenes = scenes_json(corpus)
    seen: Counter = Counter()
    for document in corpus.documents:
        for index, sentence in enumerate(document.sentences):
            proposition, plan = sentence.proposition, sentence.plan
            predication = plan.predication
            record = sentence.to_json()
            framed = predication.prepositional and planner.has_frames(predication.label)
            if not framed:
                assert sentence.frame is None and "frame" not in record
                assert not predication.backward
                continue
            label = predication.label
            assert sentence.frame in FRAMES and record["frame"] == sentence.frame
            assert sentence.frame == predication.frame
            assert label in facts.backward_prepositions and not world.symmetric(label)
            tokens = sentence.sentence.conceptual.split()
            if sentence.frame == FORWARD:
                assert not predication.backward and label in tokens
                continue
            seen[proposition.level] += 1
            assert predication.backward and backward_concept(label) in tokens
            if proposition.level == CLASS:
                assert oracle.truth(sentence.logical_form) is True
                continue
            # the instance level: the pair's second argument is the sentence's subject, and
            # the logical form is the forward fact
            first, second = proposition.subject, proposition.predicate.patient
            assert plan.subject.referent == second and predication.object is not None
            assert predication.object.referent == first
            form = sentence.logical_form
            assert form["subject"]["instance"] == first
            assert form["predicate"]["patient"]["instance"] == second
            assert oracle.truth(form, scenes[proposition.scene]) is True
            assert sentence.section in (INITIAL_STATE, RESULT)
            # the topic, or the argument mentioned first, is the subject
            before = first_mentions(document, index)
            if document.topic == first:
                raise AssertionError("the topic is the first argument, and the frame backward")
            if document.topic != second and first in before:
                assert second in before and before.index(second) < before.index(first)
    frames = corpus.stats["states"]["frames"]
    assert set(frames) <= FRAME_KEYS and sum(frames.values()) > 0
    assert seen[STATE] + seen[CHANGE] <= frames.get("backward_by_topic", 0) + frames.get(
        "backward_by_rate", 0
    )
    assert seen[CLASS] <= frames.get("backward_only", 0) + frames.get("backward_by_rate", 0)
    assert corpus.stats["states"]["backward_pair_state_sentences"] == seen[STATE] + seen[CHANGE]


def test_the_frame_by_rate_follows_the_setting(runs) -> None:
    """With ``lexicon.backward_rate`` 0 no frame is drawn backward, and every backward sentence
    at the instance level is backward by the topic or the order of mention; with the rate 1 no
    frame is drawn forward. The frames come from a stream of their own: the propositions of
    the documents are the same at every rate."""
    at_zero = runs("tiny_carry", **MANY, lexicon={"backward_rate": 0.0})
    at_one = runs("tiny_carry", **MANY, lexicon={"backward_rate": 1.0})
    default = runs("tiny_carry", **MANY)
    assert at_zero.stats["states"]["frames"].get("backward_by_rate", 0) == 0
    assert at_one.stats["states"]["frames"].get("forward_by_rate", 0) == 0
    for document in at_zero.documents:
        for index, sentence in enumerate(document.sentences):
            if sentence.frame != BACKWARD or sentence.proposition.level == CLASS:
                continue
            first, second = sentence.proposition.subject, sentence.proposition.predicate.patient
            before = first_mentions(document, index)
            assert document.topic == second or (
                second in before
                and (first not in before or before.index(second) < before.index(first))
            )

    def propositions(corpus):
        return [[s.proposition for s in d.sentences] for d in corpus.documents]

    assert propositions(at_zero) == propositions(default) == propositions(at_one)
    assert any(
        a.frame != b.frame
        for x, y in zip(at_zero.documents, at_one.documents, strict=True)
        for a, b in zip(x.sentences, y.sentences, strict=True)
    ), "the rate changed no frame"


@pytest.mark.parametrize("name", RUN_WORLDS)
def test_backward_sentences_in_the_six_clause_orders(cases, runs, name) -> None:
    """Every backward sentence of a run, at the instance level and at the class level, realizes
    with the backward word in all six clause orders with the adposition before and after its
    noun phrase, and ``interpret(tree)`` recovers its plan, backward frame included, and its
    proposition; a class-level statement's rendering parses back. The default world's run is
    the long one, since it states a backward sentence in about 1 document in 180."""
    case = cases(name)
    settings = LONG_SETTINGS if name == "default" else MANY
    corpus = runs(name, LONG_RUN if name == "default" else None, **settings)
    config = corpus.config
    plans = {}
    for document in corpus.documents:
        for sentence in document.sentences:
            if sentence.frame == BACKWARD:
                plans.setdefault((sentence.proposition.level, sentence.section), sentence)
    assert plans, "no backward sentence"
    for (clause, adposition), sentence in itertools.product(
        itertools.product(CLAUSE_ORDERS, ADPOSITIONS), plans.values()
    ):
        plan, proposition = sentence.plan, sentence.proposition
        realized = round_trip(case, plan, {**MANY, **word_order(clause, adposition)})
        read = interpret(
            realized.tree,
            case.lexicon(**MANY, **word_order(clause, adposition)),
            realized.referents,
            realized.events,
            plan.quantifier,
            plan.predication.standard,
        )
        assert read.predication.backward and read.proposition() == proposition
        assert backward_concept(plan.predication.label) in realized.conceptual.split()
        if proposition.level == CLASS:
            form = logical_form(plan, proposition, {}, config.scalar_z, corpus.planner.truth.cuts)
            text = propositional(json.loads(json.dumps(form)))
            assert proposition_of(parse_propositional(text), case.world) == proposition, text


@pytest.mark.parametrize("name", ("tiny_pairs", "tiny_carry"))
def test_causal_statements_with_a_pair_literal_in_the_backward_frame(worlds, name) -> None:
    """A causal statement with a pair literal on a pair fluent with a backward word that is
    not symmetric can be said in the backward frame when the other role can be its subject:
    the plan puts the other role in the subject and the backward word in the predicate, its
    proposition is the statement, and ``interpret(tree)`` recovers the plan in every clause
    order. A ``SOMEOF`` statement is backward in every plan."""
    case = worlds(name)
    facts, world = case.facts(), case.world
    oracle = case.oracle()
    statements = [
        p
        for p in facts.causal_statements()
        if p.predicate.pair_literal
        and is_pair_label(p.predicate.label)
        and p.predicate.label in facts.backward_prepositions
        and not world.symmetric(p.predicate.label)
        and realizable_condition(dataclasses.replace(p.subject, role=other_role(p.subject.role)))
    ]
    someof = [p for p in facts.causal_statements() if is_someof_label(p.predicate.label)]
    assert statements or someof, "no statement with a frame"
    for statement in someof:
        assert plan_for(facts, statement).predication.backward
        assert plan_for(facts, statement, frame=FORWARD).predication.backward
    for statement in statements:
        assert oracle.truth(statement.to_json()) is True
        forward = plan_for(facts, statement)
        assert not forward.predication.backward
        for clause, adposition in itertools.product(CLAUSE_ORDERS, ADPOSITIONS):
            plan = plan_for(facts, statement, frame=BACKWARD)
            check_plan(plan, world)
            assert plan.predication.backward and plan.proposition() == statement
            assert plan != forward
            sentence = round_trip(case, plan, word_order(clause, adposition))
            assert backward_concept(statement.predicate.label) in sentence.conceptual.split()
            form = logical_form(plan, statement, {}, case.config().scalar_z, facts.truth.cuts)
            text = propositional(json.loads(json.dumps(form)))
            assert proposition_of(parse_propositional(text), world) == statement, text


@pytest.mark.parametrize("name", RUN_WORLDS)
def test_the_frame_sets(cases, runs, name) -> None:
    """The ``frame`` change (WM.80): both items of a pair are said in the backward frame about
    a pair fluent between entities with a backward word that is not symmetric; the false item
    puts the backward word with the forward fact's arguments, the role swap, and is false by
    the independent oracle while the true item is true. The role sets stay forward."""
    case = cases(name)
    # the default world makes a frame item rarely (``UNFILLED_IN_DEFAULT`` of the item-set
    # tests): its long run of situational documents, since the world of the link-draw fix of
    # stage d10a made none in 2,000 documents of the ordinary mix
    settings = LONG_SITUATIONAL if name == "default" else MANY
    corpus = runs(name, LONG_RUN if name == "default" else None, **settings)
    facts, world = corpus.planner.facts, case.world
    oracle = case.oracle(**settings)
    scenes = scenes_json(corpus)
    sets = {s.name: s for s in corpus.test_sets}
    found = 0
    for set_name in ("state_frame_changed", "state_frame_unchanged"):
        test_set = sets[set_name]
        assert test_set.change == FRAME and test_set.level == STATE
        for true, false in test_set.pairs:
            found += 1
            a, b = true.proposition, false.proposition
            label = a.predicate.label
            assert a.predicate.kind == b.predicate.kind == PAIR_STATE and b.predicate.label == label
            assert label in facts.backward_prepositions and not world.symmetric(label)
            assert b.subject == a.predicate.patient and b.predicate.patient == a.subject
            for item in (true, false):
                assert item.meta["frame"] == BACKWARD
                tokens = item.input["conceptual"].split()
                assert backward_concept(label) in tokens and label not in tokens
            assert true.meta["changed"] is (set_name == "state_frame_changed")
            scene = scenes[a.scene]
            assert oracle.truth(true.input["logical_form"], scene) is True
            assert oracle.truth(false.input["logical_form"], scene) is False
            # the logical forms are the forward facts
            assert true.input["logical_form"]["subject"]["instance"] == a.subject
            assert false.input["logical_form"]["subject"]["instance"] == b.subject
    assert found, "no frame item"
    for set_name in ("state_role_changed", "state_role_unchanged"):
        for true, false in sets[set_name].pairs:
            for item in (true, false):
                assert item.meta.get("frame", FORWARD) == FORWARD


# ---------------------------------------------------------------------------------------------
# Counting determiners
# ---------------------------------------------------------------------------------------------


def one_partner_statements(facts) -> list[Proposition]:
    return [p for p in facts.profile_statements() if p.predicate.form in COUNT_FORMS]


@pytest.mark.parametrize("name", STATEMENT_WORLDS)
def test_the_one_partner_statements_are_what_the_profiles_guarantee(worlds, name) -> None:
    """For every pair fluent with a preposition that can hold: "things are P at most one thing"
    when it is functional, "exactly one" when it is total, and, with the backward word, "things
    are P-by at most one thing" when it is backward functional (WM.82) or symmetric and
    functional; nothing when the profile guarantees nothing. Each is a ``nec_all`` statement
    about the bare generic noun, true by the truth and by the independent oracle; its number
    change puts another sayable count on it, false by both; it has no form change."""
    case = worlds(name)
    facts, world = case.facts(), case.world
    truth, oracle = facts.truth, case.oracle()
    expected = set()
    for fluent in facts.pair_prepositions:
        if not truth.can_hold(fluent):
            continue
        info = world.pair_fluent_info[fluent]
        if info.total:
            expected.add((fluent, PARTNERS, Count(EXACT, 1)))
        elif info.functional:
            expected.add((fluent, PARTNERS, Count(AT_MOST, 1)))
        backward = fluent in facts.backward_prepositions and not world.symmetric(fluent)
        if backward and (info.backward_functional or (info.symmetric and info.functional)):
            expected.add((fluent, BACKWARD_PARTNERS, Count(AT_MOST, 1)))
    statements = one_partner_statements(facts)
    found = {(p.predicate.label, p.predicate.form, p.predicate.count) for p in statements}
    assert found == expected
    assert len(statements) == len(expected)
    for statement in statements:
        predicate = statement.predicate
        assert statement.subject == CategoryTerm(THING) and statement.quantifier == NEC_ALL
        assert statement.polarity and predicate.kind == PROFILE and predicate.counted_profile
        assert truth.partner_bound(predicate.label, predicate.form) == predicate.count
        assert truth.is_true(statement) and oracle.truth(statement.to_json()) is True
        assert statement.grounding["profile"] == predicate.count.to_json()
        assert false_items(facts, statement, "form") == []
        others = false_items(facts, statement, NUMBER)
        assert others, "no other count"
        for other in others:
            assert other.predicate.count in SAYABLE_COUNTS
            assert other.predicate.count != predicate.count
            assert dataclasses.replace(other.predicate, count=predicate.count) == predicate
            assert not truth.is_true(other) and oracle.truth(other.to_json()) is False
        for other in false_items(facts, statement, "predicate"):
            assert other.predicate.count == predicate.count
            assert other.predicate.form == predicate.form
            assert other.predicate.label != predicate.label
            assert world.is_location_fluent(other.predicate.label) is world.is_location_fluent(
                predicate.label
            )


def test_a_count_over_a_pair_fluent_names_its_side_and_a_count_of_parts_none(cases) -> None:
    """Jon's ruling WM.186 (the stage d8b follow-up): the propositional rendering of a count
    over a pair fluent writes the argument's side, ``FIRST`` or ``SECOND``, and parses back to
    the one-partner statement of that side; a rendering with no side, or with another word, is
    refused, and so is a side on a count of a kind of part."""
    case = cases("tiny")
    world = case.world
    pair = next(iter(case.facts().pair_prepositions))
    for side, form in (("FIRST", PARTNERS), ("SECOND", BACKWARD_PARTNERS)):
        text = f"NEC(ALL(THING(VAR.1), ATMOST(1, {pair}, VAR.1, {side})))"
        formula = parse_propositional(text)
        assert write(formula) == text
        proposition = proposition_of(formula, world)
        assert proposition.predicate == Predicate(PROFILE, pair, form=form, count=Count(AT_MOST, 1))
    with pytest.raises(RenderingError, match="side"):
        parse_propositional(f"NEC(ALL(THING(VAR.1), ATMOST(1, {pair}, VAR.1)))")
    with pytest.raises(RenderingError, match="FIRST or SECOND"):
        parse_propositional(f"NEC(ALL(THING(VAR.1), ATMOST(1, {pair}, VAR.1, THIRD)))")
    part = world.count_labels[0].removeprefix(COUNT_MARK)
    with pytest.raises(RenderingError, match="side"):
        parse_propositional(f"NEC(ALL(THING(VAR.1), ATLEAST(2, {part}, VAR.1, FIRST)))")
    text = f"NEC(ALL(THING(VAR.1), ATLEAST(2, {part}, VAR.1)))"
    assert write(parse_propositional(text)) == text


@pytest.mark.parametrize("name", STATEMENT_WORLDS)
def test_counted_statements_in_the_six_clause_orders(worlds, name) -> None:
    """Every one-partner statement realizes in all six clause orders, with the adposition
    before and after its noun phrase, under both meanings of a bare number word, with the count
    words on the object of the preposition ("only one thing", "at most one thing");
    ``interpret(tree)`` recovers the plan and the statement; the rendering parses back; the
    reading is ``profile``, and no count reading, since no number word stands bare."""
    case = worlds(name)
    facts = case.facts()
    statements = one_partner_statements(facts)
    if not statements:
        pytest.skip("no one-partner statement")
    for clause, adposition, expresses in itertools.product(CLAUSE_ORDERS, ADPOSITIONS, EXPRESSES):
        settings = word_order(clause, adposition, quantifiers={"numbers": {"expresses": expresses}})
        config = case.config(**settings)
        lexicon = case.lexicon(**settings)
        for statement, bare in itertools.product(statements, (True, False)):
            plan = plan_for(facts, statement, bare=bare)
            check_plan(plan, case.world)
            assert plan.proposition() == statement
            assert plan.predication.object is not None and plan.predication.object.counted
            assert plan.predication.object.count == statement.predicate.count
            assert plan.predication.backward is (statement.predicate.form == BACKWARD_PARTNERS)
            sentence = round_trip(case, plan, settings, expresses)
            tokens = sentence.conceptual.split()
            count = statement.predicate.count
            assert NUMBER_WORDS[count.number - 1].upper() in tokens
            count_word = COUNT_GLOSSES[{EXACT: 2, AT_LEAST: 0, AT_MOST: 1}[count.operator]]
            assert count_word.upper() in tokens
            form = logical_form(plan, statement, {}, config.scalar_z, facts.truth.cuts)
            text = propositional(json.loads(json.dumps(form)))
            assert proposition_of(parse_propositional(text), case.world) == statement, text
            # the side of the counted pair fluent is always written (Jon's ruling WM.186)
            side = "SECOND" if statement.predicate.form == BACKWARD_PARTNERS else "FIRST"
            assert f", {statement.predicate.label}, VAR.1, {side})" in text, text
            found = readings(sentence.tree, lexicon, config)
            assert found[0] == "profile" and not set(found) & set(COUNT_READINGS)


def test_a_counted_part_noun_in_the_six_clause_orders(cases) -> None:
    """A counting determiner on a part noun, "things with at least two wings", in a class-level
    subject: realized in all six clause orders, read back by ``interpret`` under both meanings
    of a bare number word, rendered as ``ATLEAST(2, PART.n, VAR.1)`` and parsed back. A bare
    number word says exactly under ``expresses: exact`` and at least under ``at_least``, with
    the other count said by its count word; the readings of a sentence with a bare number word
    list both count readings, the language's first; exactly two cannot be said under
    ``at_least``, and no number word says a count beyond the language's."""
    case = cases("tiny")
    world, lexicon = case.world, case.lexicon()
    facts = case.facts()
    counts = [c for c in world.count_labels if lexicon.is_named(c.removeprefix(COUNT_MARK))]
    assert counts, "the tiny world has a counted part with a word"
    count_label = counts[0]
    event_type = facts.features["event_type1"][0]

    def plan_with(count: Count) -> SentencePlan:
        subject = NounPhrase(CLASS_NP, THING, THING, None, (Literal(count_label, True, count),))
        return SentencePlan(subject, Predication(CAN, event_type), NEC_ALL)

    for clause, adposition, expresses in itertools.product(CLAUSE_ORDERS, ADPOSITIONS, EXPRESSES):
        settings = word_order(clause, adposition, quantifiers={"numbers": {"expresses": expresses}})
        config = case.config(**settings)
        lexicon = case.lexicon(**settings)
        for count in SAYABLE_COUNTS:
            plan = plan_with(count)
            literal = plan.subject.restriction[0]
            assert str(literal) == f"{count_label} {count.symbol} {count.number}"
            if count.operator == EXACT and count.number > 1 and expresses == AT_LEAST:
                with pytest.raises(GrammarError, match="at least"):
                    case.realizer(**settings).realize(plan, np.random.default_rng(0))
                continue
            sentence = round_trip(case, plan, settings, expresses)
            tokens = sentence.conceptual.split()
            number = NUMBER_WORDS[count.number - 1].upper()
            assert number in tokens
            bare = (count.operator == EXACT and count.number > 1 and expresses == EXACT) or (
                count.operator == AT_LEAST and expresses == AT_LEAST
            )
            glosses = {g.upper() for g in COUNT_GLOSSES}
            assert bool(glosses & set(tokens)) is not bare
            found = readings(sentence.tree, lexicon, config)
            if bare:
                assert found[-2:] == (
                    (COUNT_READINGS[0], COUNT_READINGS[1])
                    if expresses == EXACT
                    else (COUNT_READINGS[1], COUNT_READINGS[0])
                )
            else:
                assert not set(found) & set(COUNT_READINGS)
            proposition = plan.proposition()
            form = logical_form(plan, proposition, {}, config.scalar_z, facts.truth.cuts)
            assert form["subject"]["restriction"] == [str(literal)]
            text = propositional(json.loads(json.dumps(form)))
            operator = {EXACT: "EXACTLY", AT_LEAST: "ATLEAST", AT_MOST: "ATMOST"}[count.operator]
            part = count_label.removeprefix(COUNT_MARK)
            assert f"{operator}({count.number}, {part}, VAR.1)" in text, text
            assert proposition_of(parse_propositional(text), world) == proposition
    with pytest.raises(GrammarError, match="no number word"):
        case.realizer().realize(
            plan_with(Count(AT_LEAST, len(NUMBER_WORDS) + 1)), np.random.default_rng(0)
        )


@pytest.mark.parametrize("name", RUN_WORLDS)
def test_the_number_sets(cases, runs, name) -> None:
    """The ``number`` change (WM.90): the false item of a one-partner statement carries another
    count that the language can say, is false by the independent oracle, and names the same
    pair fluent and form; its law-like twin set holds the pairs whose false count the scenes
    never contradicted."""
    case = cases(name)
    corpus = runs(name, **MANY)
    oracle = case.oracle(**MANY)
    sets = {s.name: s for s in corpus.test_sets}
    found = 0
    for set_name in ("profile_number", "profile_number_lawlike"):
        test_set = sets[set_name]
        assert test_set.change == NUMBER
        for true, false in test_set.pairs:
            found += 1
            a, b = true.proposition, false.proposition
            assert a.predicate.counted_profile and b.predicate.counted_profile
            assert dataclasses.replace(a.predicate, count=b.predicate.count) == b.predicate
            assert a.predicate.count != b.predicate.count and b.predicate.count in SAYABLE_COUNTS
            assert oracle.truth(true.input["logical_form"]) is True
            assert oracle.truth(false.input["logical_form"]) is False
            assert all(
                label in corpus.planner.facts.named
                for label in count_word_concepts(b.predicate.count)
            )
            assert false.meta["observed"] is (set_name == "profile_number_lawlike")
    assert found, "no number item"


# ---------------------------------------------------------------------------------------------
# Jon's rulings on stage d8a's questions
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", WORLDS)
def test_the_request_counts_the_function_words_the_corpus_uses(runs, name) -> None:
    """Jon's ruling WF.59: the word-form request says how many function words have a frequency
    above zero, so that the frequent half, which gets the short forms, is counted over the words
    the corpus uses. The request's function words come in order of frequency, so the used ones
    come first; since stage d10a the default corpus uses every function word, the count words
    in its with-phrases, while the tiny corpus leaves some unused."""
    corpus = runs(name)
    request = wordform_request(corpus)
    frequencies = corpus.stats["lexeme_frequencies"]
    lexicon = corpus.planner.lexicon
    used = request["function_words_used"]
    assert used == sum(frequencies[x.label] > 0 for x in lexicon.function_lexemes)
    assert 0 < used <= len(request["function_words"])
    if name == "tiny":
        assert used < len(request["function_words"])
    by_gloss = {x.gloss: frequencies[x.label] for x in lexicon.function_lexemes}
    counts = [by_gloss[gloss] for gloss in request["function_words"]]
    assert all(c > 0 for c in counts[:used]) and all(c == 0 for c in counts[used:])
    if name == "tiny":
        assert "at_least" in request["function_words"][used:]


def test_the_place_taxonomies_read_their_scalars_rarely() -> None:
    """Jon's ruling WM.182: the place taxonomy files of the tiny and default worlds give their
    scalars a lower weight than the properties and the parts among a place rule's inputs, so
    that a place rule reads a scalar about as rarely as an entity rule does (the value, 0.1,
    was chosen by measurement over seeds 1 to 20; the stage d8 proposal reports it)."""
    for file in ("data/taxonomy/places_tiny.yaml", "data/taxonomy/places_default.yaml"):
        data = yaml.safe_load((REPO / file).read_text(encoding="utf-8"))
        weights = data["rules"]["input_type_weights"]
        assert 0 < weights["scalar"] < min(weights["property"], weights["part"]), file


def test_the_rule_against_empty_statements_reads_the_analysis_by_individual(
    cases, monkeypatch
) -> None:
    """Jon's ruling WM.183: where the world runs the reachability analysis by individual, a
    state about a Boolean fluent is empty when its subject could never have had the other
    value, a change when its subject can never have both values, and a pair state when its
    pair can never hold; and, since the stage's follow-up (Jon's ruling WM.187), an
    ``able_now`` negative when the analysis records its subject among the individuals that can
    never perform the event type. The report counts what the rule by individual found
    apart."""
    case = cases("tiny")
    world = case.world
    assert world.reachability.level == "individual"
    facts = case.facts(propositions={"vacuous": "skip"})  # a truth of its own
    truth = facts.truth
    a, b = world.instances[0], world.instances[1]
    fluent = facts.base_fluents[0]
    held = [f for f in world.pair_fluents if truth.can_hold(f) and not world.is_location_fluent(f)]
    assert held
    pair = held[0]
    exceptions = (
        {"fact": fluent, "individual": a, "value": False},
        {"fact": pair, "individual": f"{a}, {b}", "value": True},
    )
    event_type = facts.features["event_type1"][0]
    patched = dataclasses.replace(
        world.reachability, exceptions=exceptions, never_able={event_type: (a,)}
    )
    monkeypatch.setattr(world, "reachability", patched)
    timed = {"scene": "SCENE.1", "time": "TIME.1"}
    state = Proposition(STATE, a, Predicate(STATE_KIND, fluent), True, **timed)
    assert truth.vacuous(state) == VACUOUS_FIXED_FLUENT  # a could never be otherwise
    assert truth.vacuous(dataclasses.replace(state, polarity=False)) is None
    assert truth.vacuous(dataclasses.replace(state, subject=b)) is None
    change = Proposition(CHANGE, a, Predicate(STATE_KIND, fluent), True, **timed)
    assert truth.vacuous(change) == VACUOUS_FIXED_FLUENT
    assert truth.vacuous(dataclasses.replace(change, subject=b)) is None
    pair_state = Proposition(STATE, a, Predicate(PAIR_STATE, pair, patient=b), True, **timed)
    assert truth.vacuous(pair_state) == VACUOUS_PAIR
    assert truth.vacuous(dataclasses.replace(pair_state, polarity=False)) == VACUOUS_PAIR
    pair_change = Proposition(CHANGE, a, Predicate(PAIR_STATE, pair, patient=b), True, **timed)
    assert truth.vacuous(pair_change) == VACUOUS_PAIR
    other_way = Proposition(STATE, b, Predicate(PAIR_STATE, pair, patient=a), True, **timed)
    assert truth.vacuous(other_way) is None
    able = Proposition(ABLE_NOW, a, Predicate("event_type1", event_type), False, **timed)
    assert truth.vacuous_by_symbol(able) is None  # some binding can perform it
    assert truth.vacuous(able) == VACUOUS_EVENT_TYPE  # a never can (WM.187)
    assert truth.vacuous(dataclasses.replace(able, subject=b)) is None
    assert truth.vacuous(dataclasses.replace(able, polarity=True)) is None
    assert truth.empty(state) and truth.empty(pair_state) and truth.empty(able)
    assert not truth.empty(dataclasses.replace(able, subject=b))
    report = truth.vacuous_report()
    assert set(report["by_individual"]) == set(VACUOUS_INDIVIDUAL_KINDS)
    assert report["by_individual"][VACUOUS_FIXED_FLUENT] >= 1
    assert report["by_individual"][VACUOUS_PAIR] >= 1
    assert report["by_individual"][VACUOUS_EVENT_TYPE] >= 1
    assert report["skipped"][VACUOUS_PAIR] >= report["by_individual"][VACUOUS_PAIR]


@pytest.mark.parametrize("name", WORLDS)
def test_the_runs_report_the_rule_by_individual(cases, runs, name) -> None:
    """The tiny and default worlds run the analysis by individual, so their statistics report
    what the rule by individual left out, and no sentence or item of theirs is empty by it."""
    case = cases(name)
    corpus = runs(name)
    truth = corpus.planner.truth
    assert case.world.reachability.level == "individual"
    report = corpus.stats["vacuous"]
    assert set(report["by_individual"]) == set(VACUOUS_INDIVIDUAL_KINDS)
    assert all(report["skipped"][k] >= report["by_individual"][k] for k in VACUOUS_INDIVIDUAL_KINDS)
    for document in corpus.documents:
        for sentence in document.sentences:
            assert truth.vacuous_by_individual(sentence.proposition) is None
    for item_set in corpus.test_sets:
        for item in item_set.items:
            assert truth.vacuous_by_individual(item.proposition) is None
