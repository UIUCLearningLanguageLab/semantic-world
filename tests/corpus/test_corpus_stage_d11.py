"""Stage d11a of phase (d): the chains in the corpus, the form-2 computed literals in causal
statements, and Jon's rulings on stage d10b's open questions (WM.215 to WM.218).

The chain facts with their preposition as states and changes at the instance level ("the cup
was above the table"), the asymmetric statement of a chain fact at the class level, the
chain-inference set (a chain fact that the document's stated pairs entail but that it never
stated), the causal statements with a form-2 computed literal ("things that wobble are on some
things that are red before", WM.213), the arrangement noun rate (WM.217), and the switches
under which the corpus is the corpus of stage d10b. The stack example's world
(``data/world/tiny_stack.yaml``) is the world whose corpus shows the chain sentences and the
chain-inference items, since no shipped corpus does at seed 1 (WM.198).
"""

from __future__ import annotations

import dataclasses
import itertools
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from test_corpus_pairs_places import MANY, scenes_json
from test_corpus_stage_d8b import ADPOSITIONS, CLAUSE_ORDERS, round_trip, word_order
from test_corpus_stage_d9b import form_of, record_of
from test_corpus_stage_d10b import ARRANGEMENT_COUNTS, MANY_STATES, arrangement_sentences

from semantic_world.corpus import interpret
from semantic_world.corpus.grammar import (
    CLASS_NP,
    GrammarError,
    Literal,
    Predication,
    SentencePlan,
    check_plan,
    with_fact_of,
)
from semantic_world.corpus.histories import time_index
from semantic_world.corpus.mentions import plan_for
from semantic_world.corpus.planner import INITIAL_STATE, PROFILE_SECTION, RESULT
from semantic_world.corpus.propositions import (
    AGENT,
    ARRANGEMENT,
    ASYMMETRIC,
    CHANGE,
    CLASS,
    COMPUTED_STATE,
    EFFECT,
    NEC_ALL,
    PRECONDITION,
    PROFILE,
    STATE,
    STATE_KIND,
    SYMMETRIC,
    PairTerm,
    Proposition,
    is_chain_label,
    is_with_label,
    pair_fluent_of_label,
    with_parts,
)
from semantic_world.corpus.testsets import (
    CHAIN_INFERENCE,
    PREDICATE,
    item_kind,
    notation,
)
from semantic_world.figures import (
    CORPUS_CHAINS_OFF,
    CORPUS_CHAINS_OFF_SETTINGS,
    SNAPSHOT_FILE,
    corpus_hash_settings_off,
    load_snapshot,
)
from semantic_world.world.pair_fluents import transitive_closure

WORLDS = ("tiny", pytest.param("default", marks=pytest.mark.slow))
WITH_WORLDS = ("tiny", "tiny_stack", pytest.param("default", marks=pytest.mark.slow))
"""The worlds whose dynamics read a form-2 computed literal on a pair fluent with a
preposition: the tiny world (two, one on the attachment and one on the location fluent), the
stack example's world (the wobble event's, and the creak event's backward one, which no shipped
world reads), and the default world (four)."""
CHAIN_WORLDS = ("tiny_stack", pytest.param("default", marks=pytest.mark.slow))
"""The worlds with a chain fact that has a preposition: the stack example's world, whose
initial states hold stacks, and the default world, whose attachment's chains are rare."""
STACK = {
    "documents": {
        "initial_state_rate": 1.0,
        "result_rate": 0.9,
        "mix": {
            "encyclopedic_category": 0,
            "encyclopedic_feature": 0,
            "entity": 0,
            "situational": 1,
        },
    },
    "scene": {"size": [6, 9]},
    "test_sets": {"size": 20},
}
"""The run on the stack example's world: situational documents alone, with an initial-state
sentence for every participant and most results stated, about scenes of six to nine of the
twelve entities, so that a document states two pairs of one stack often enough for the
chain-inference set to draw its items (a scene of two to six participants rarely holds three
members of one stack)."""
STACK_COUNT = 200


def chain_sentences(corpus) -> list:
    """The sentences of a run that state a chain fact at the instance level."""
    return [
        (document, sentence)
        for document in corpus.documents
        for sentence in document.sentences
        if sentence.proposition.predicate.kind == COMPUTED_STATE
        and is_chain_label(sentence.proposition.predicate.label)
    ]


def with_statements(facts) -> list[Proposition]:
    """The causal statements of a world with a form-2 computed literal (WM.213)."""
    return [p for p in facts.causal_statements() if is_with_label(p.predicate.label)]


def stated_links(document, chain: str) -> dict[int, set[tuple[str, str]]]:
    """The pairs and chains of a chain fact's pair fluent that a document states as holding,
    by time point: a state at its time point, a change at the time point after."""
    fluent = pair_fluent_of_label(chain)
    links: dict[int, set[tuple[str, str]]] = {}
    for sentence in document.sentences:
        p = sentence.proposition
        if p.level not in (STATE, CHANGE) or not p.polarity:
            continue
        if p.predicate.label not in (fluent, chain) or not isinstance(p.predicate.patient, str):
            continue
        time = time_index(p.time) + (1 if p.level == CHANGE else 0)
        links.setdefault(time, set()).add((p.subject, p.predicate.patient))
    return links


def closure(links: set[tuple[str, str]]) -> dict[tuple[str, str], int]:
    """The transitive closure of a set of links, each pair with the fewest links on a walk."""
    found: dict[tuple[str, str], int] = {}
    for start in {a for a, _ in links}:
        depth = {start: 0}
        frontier = [start]
        while frontier:
            current = frontier.pop(0)
            for a, b in links:
                if a == current and b not in depth:
                    depth[b] = depth[current] + 1
                    frontier.append(b)
        for end, length in depth.items():
            if end != start:
                found[(start, end)] = length
    return found


# ---------------------------------------------------------------------------------------------
# The settings
# ---------------------------------------------------------------------------------------------


def test_the_switches_and_the_rate_are_read(cases) -> None:
    case = cases("tiny")
    config = case.config()
    assert config.propositions.chain_statements and config.propositions.with_statements
    assert config.propositions.arrangement_noun_rate == 0.5
    config = case.config(**CORPUS_CHAINS_OFF_SETTINGS)
    assert not config.propositions.chain_statements
    assert not config.propositions.with_statements
    resolved = config.propositions.resolved()
    assert resolved["chain_statements"] is False and resolved["with_statements"] is False
    config = case.config(propositions={"arrangement_noun_rate": 0.9})
    assert config.propositions.resolved()["arrangement_noun_rate"] == 0.9
    assert "chain" in config.test_sets.changes


@pytest.mark.parametrize("name", WORLDS)
def test_the_corpus_with_the_chain_switches_off_is_the_corpus_of_before(
    name: str, tmp_path: Path
) -> None:
    """With the chain statements and the form-2 statements off, the tiny and default corpora
    are the corpora of stage d10b with Jon's rulings WM.215 to WM.218 built, byte for byte
    (the snapshot's baseline ``corpus_chains_off``). The tiny corpus is unchanged by the
    rulings too, so its baseline is the tiny corpus of stage d10b."""
    baseline = load_snapshot(SNAPSHOT_FILE)["baselines"][CORPUS_CHAINS_OFF][name]
    found = corpus_hash_settings_off(name, tmp_path, CORPUS_CHAINS_OFF_SETTINGS)
    assert found == baseline["documents_sha256"]


def test_the_arrangement_noun_rate(cases, runs) -> None:
    """``propositions.arrangement_noun_rate`` (WM.217) is the share of the sentences about an
    arrangement fact that use the noun: at 0 the documents state every arrangement fact with
    its adjective, at 1 with its noun, and at 0.5, the default, the corpus is the corpus of
    stage d10b (the rate consumes no draw). The test sets keep both wordings at every rate."""
    name, count = "tiny_arrangement", ARRANGEMENT_COUNTS["tiny_arrangement"]
    case = cases(name)
    facts = case.facts(**MANY_STATES)
    nouns = set(facts.arrangement_facts)

    def wordings(corpus) -> Counter:
        found: Counter = Counter()
        for document in corpus.documents:
            for sentence in document.sentences:
                p = sentence.proposition
                if p.level in (STATE, CHANGE) and p.predicate.label in nouns:
                    assert sentence.section in (INITIAL_STATE, RESULT)
                    found[p.predicate.kind] += 1
        return found

    half = runs(name, count, **MANY_STATES)
    same = runs(name, count, **MANY_STATES, propositions={"arrangement_noun_rate": 0.5})
    assert [s.propositional for d in same.documents for s in d.sentences] == [
        s.propositional for d in half.documents for s in d.sentences
    ]
    at_half = wordings(half)
    assert at_half[ARRANGEMENT] > 0 and at_half[STATE_KIND] > 0
    adjectives = runs(name, count, **MANY_STATES, propositions={"arrangement_noun_rate": 0})
    at_zero = wordings(adjectives)
    assert at_zero[ARRANGEMENT] == 0 and at_zero[STATE_KIND] > 0
    assert not arrangement_sentences(adjectives)
    only_nouns = runs(name, count, **MANY_STATES, propositions={"arrangement_noun_rate": 1})
    at_one = wordings(only_nouns)
    assert at_one[STATE_KIND] == 0 and at_one[ARRANGEMENT] > 0
    # the rate changes the wording of a sentence about an arrangement fact, never whether one
    # is made: the three runs state the facts as often
    assert sum(at_zero.values()) == sum(at_half.values()) == sum(at_one.values())
    for corpus in (adjectives, only_nouns):
        kinds = {
            item.proposition.predicate.kind
            for test_set in corpus.test_sets
            for item in test_set.items
            if item.proposition.predicate.label in nouns
        }
        assert {ARRANGEMENT, STATE_KIND} <= kinds, "the test sets keep both wordings"


# ---------------------------------------------------------------------------------------------
# The stack example's world
# ---------------------------------------------------------------------------------------------


def test_the_stack_world_is_as_its_file_gives_it(cases) -> None:
    """The stack example's world (WM.198): one pair fluent between entities, acyclic by the
    file, whose chain fact has a preposition because the stack event's compiled literal reads
    it; the wobble event reads the form-2 literal; and the initial pairs hold stacks of three
    or more things, so that the chain fact holds between the ends of a stack at the start."""
    case = cases("tiny_stack")
    world, facts = case.world, case.facts()
    record = record_of(case)
    pair_fluents = [s for s in record["symbols"] if s["kind"] == "pair_fluent"]
    assert [s["label"] for s in pair_fluents] == ["PAIRFL.1"]
    (on,) = pair_fluents
    assert on["acyclic"] is True and on["functional"] is True and on["symmetry"] == "general"
    chain = "CHAIN.PAIRFL.1"
    assert world.is_chain_fact(chain) and facts.chain_prepositions == (chain,)
    assert facts.with_statable == (
        "SOME.PAIRFL.1.WITH.PROPERTY.2",
        "SOMEOF.PAIRFL.1.WITH.PROPERTY.1",
    )
    stack = next(e for e in record["event_types"] if e["label"] == "EVENTTYPE2.1.1")
    assert any(
        literal.get("kind") == "chain" and literal.get("origin") == "acyclic"
        for literal in stack["precondition"]["literals"]
    )
    rows = (case.folder / "initial_pairs.csv").read_text(encoding="utf-8").splitlines()[1:]
    pairs = {(a, b) for fluent, a, b in (row.split(",") for row in rows) if fluent == "PAIRFL.1"}
    lengths = closure(pairs)
    assert max(lengths.values()) >= 2, "the initial pairs hold a stack of three or more"
    entities = list(world.instances)
    matrix = np.zeros((len(entities), len(entities)), dtype=bool)
    for a, b in pairs:
        matrix[entities.index(a), entities.index(b)] = True
    closed = transitive_closure(matrix)
    for a, b in lengths:
        assert closed[entities.index(a), entities.index(b)]
    assert int(closed.sum()) == len(lengths)


@pytest.mark.parametrize("name", CHAIN_WORLDS)
def test_chain_sentences_are_true_by_the_oracle(cases, runs, name) -> None:
    """Every chain sentence of a run states a chain fact with a preposition of an entity toward
    an entity, as a state in an initial-state sentence or as a change in a result sentence,
    with the predicate kind ``computed_state``; its plan gives its proposition back; it is true
    by the truth test and by the independent oracle, which walks the replayed pairs; the
    statistics count it; and the stack example's run shows a positive state and a change (a
    stack built or taken apart)."""
    case = cases(name)
    settings = STACK if name == "tiny_stack" else MANY
    corpus = runs(name, STACK_COUNT if name == "tiny_stack" else None, **settings)
    facts, world = corpus.planner.facts, case.world
    oracle = case.oracle(**settings)
    scenes = scenes_json(corpus)
    seen: Counter = Counter()
    for _, sentence in chain_sentences(corpus):
        proposition = sentence.proposition
        predicate = proposition.predicate
        assert predicate.label in facts.chain_prepositions
        assert predicate.label in facts.state_computed_prepositions
        assert proposition.level in (STATE, CHANGE) and proposition.timed
        assert sentence.section == (INITIAL_STATE if proposition.level == STATE else RESULT)
        assert isinstance(proposition.subject, str) and not world.is_place(proposition.subject)
        assert isinstance(predicate.patient, str) and not world.is_place(predicate.patient)
        assert sentence.plan.proposition() == proposition
        assert sentence.frame is None, "a chain fact has no backward word and no frame"
        assert corpus.planner.truth.is_true(proposition)
        form = sentence.logical_form
        assert form["predicate"]["kind"] == COMPUTED_STATE
        assert oracle.truth(form, scenes[proposition.scene]) is True, sentence.label
        if proposition.level == CHANGE:
            caused_by = proposition.grounding["caused_by"]
            assert caused_by is not None and caused_by.startswith(proposition.scene)
        seen[(proposition.level, proposition.polarity)] += 1
    states = corpus.stats["states"]
    assert states["chain_state_sentences"] == seen[(STATE, True)] + seen[(STATE, False)]
    assert states["chain_change_sentences"] == seen[(CHANGE, True)] + seen[(CHANGE, False)]
    if name == "tiny_stack":
        assert seen[(STATE, True)] > 0, "no stack stated at the start"
        assert seen[(CHANGE, True)] > 0, "no stack built in the results"


def test_chain_sentences_in_the_six_clause_orders(cases, runs) -> None:
    """One chain sentence of each kind of the stack example's run (a state and a change,
    positive and negative) realizes in all six clause orders with the adposition before and
    after its noun phrase, and ``interpret(tree)`` recovers its plan and its proposition."""
    case = cases("tiny_stack")
    corpus = runs("tiny_stack", STACK_COUNT, **STACK)
    plans = {}
    for _, sentence in chain_sentences(corpus):
        p = sentence.proposition
        plans.setdefault((p.level, p.polarity), sentence)
    assert (STATE, True) in plans and (CHANGE, True) in plans
    for (clause, adposition), sentence in itertools.product(
        itertools.product(CLAUSE_ORDERS, ADPOSITIONS), plans.values()
    ):
        plan, proposition = sentence.plan, sentence.proposition
        settings = {**STACK, **word_order(clause, adposition)}
        realized = round_trip(case, plan, settings)
        read = interpret(
            realized.tree,
            case.lexicon(**settings),
            realized.referents,
            realized.events,
            plan.quantifier,
            plan.predication.standard,
        )
        assert read.proposition() == proposition


def test_the_truth_of_chain_facts_is_the_closure_at_every_time_point(cases, runs) -> None:
    """At every time point of every scene of the stack example's run, the truth test's chain
    fact is the transitive closure of the pair fluent's matrix, and agrees with the oracle's
    walk over the replayed pairs, for every ordered pair of entities."""
    case = cases("tiny_stack")
    corpus = runs("tiny_stack", STACK_COUNT, **STACK)
    truth, world = corpus.planner.truth, case.world
    oracle = case.oracle(**STACK)
    (chain,) = corpus.planner.facts.chain_prepositions
    fluent = pair_fluent_of_label(chain)
    entities = list(world.instances)
    checked = 0
    for scene in corpus.planner.scenes[:40]:
        form = scenes_json(corpus)[scene.label]
        for time in range(1, time_index(scene.final) + 1):
            closed = truth.chain_closure_at(scene.label, time, fluent)
            pairs = set(oracle.pairs_at(form, time)[fluent])
            expected = closure(pairs)
            for i, a in enumerate(entities):
                for j, b in enumerate(entities):
                    holds = bool(closed[i, j])
                    assert holds == ((a, b) in expected)
                    assert holds == truth.computed_holds_at(scene.label, time, chain, a, b)
                    assert holds == oracle.computed_holds(form, time, chain, a, b)
                    checked += holds
    assert checked > 0


# ---------------------------------------------------------------------------------------------
# The chain-inference set
# ---------------------------------------------------------------------------------------------


def test_the_chain_inference_set(cases, runs) -> None:
    """The chain-inference set (Jon's ruling 5 of WM.81): each true item states a chain fact
    at a time point of its document's scene that the document never stated, as a pair or as a
    chain, but that the pairs and chains it stated as holding at that time point entail, over
    two or more links; the item records the number of links; its truth agrees with the
    brute-force closure; the false item reverses the chain or names another referent of the
    document as the object, and is false by the oracle; both sets of the change exist and are
    counted under ``pairs_by_item_kind``."""
    case = cases("tiny_stack")
    corpus = runs("tiny_stack", STACK_COUNT, **STACK)
    oracle = case.oracle(**STACK)
    scenes = scenes_json(corpus)
    documents = {document.label: document for document in corpus.documents}
    world = case.world
    sets = [t for t in corpus.test_sets if t.change == CHAIN_INFERENCE]
    assert {t.name for t in sets} == {"state_chain_changed", "state_chain_unchanged"}
    pairs = [(t, true, false) for t in sets for true, false in t.pairs]
    assert pairs, "no chain-inference item in the stack example's run"
    for test_set, true, false in pairs:
        assert test_set.level == STATE
        proposition = true.proposition
        chain = proposition.predicate.label
        assert is_chain_label(chain) and item_kind(world, proposition) == "chain"
        assert proposition.level == STATE and proposition.polarity
        document = documents[true.input["document"]]
        assert document.scenes[0].label == proposition.scene
        time = time_index(proposition.time)
        links = stated_links(document, chain).get(time, set())
        start, end = proposition.subject, proposition.predicate.patient
        assert (start, end) not in links, "the item was stated"
        lengths = closure(links)
        assert lengths.get((start, end), 0) >= 2, "the stated links do not entail the item"
        assert true.meta["chain_length"] == lengths[(start, end)]
        assert true.meta["truth"] is True and false.meta["truth"] is False
        assert "chain_length" not in false.meta
        assert oracle.truth(true.input["logical_form"], scenes[proposition.scene]) is True
        assert oracle.truth(false.input["logical_form"], scenes[proposition.scene]) is False
        other = false.proposition
        assert other.predicate.label == chain and other.level == STATE and other.polarity
        assert other.scene == proposition.scene and other.time == proposition.time
        reversed_chain = other.subject == end and other.predicate.patient == start
        swapped = other.subject == start and other.predicate.patient not in (start, end)
        assert reversed_chain or swapped
        if swapped:
            assert other.predicate.patient in document.referents.values()
        # the split of the state sets reads either item's change, as every state set does
        changed = true.meta["changed"] or false.meta["changed"]
        assert changed == (test_set.name == "state_chain_changed")
    for test_set in sets:
        record = corpus.stats["test_sets"][test_set.name]
        assert record["pairs_by_item_kind"]["chain"] == len(test_set.pairs)


def test_every_chain_items_truth_agrees_with_the_brute_force_closure(cases, runs) -> None:
    """Every item of the state sets of the stack example's run that states a chain fact, in
    the chain-inference set or in any other state set, is judged as the oracle judges it from
    the replayed pairs: a walk over the pairs of the fluent at the item's time point."""
    case = cases("tiny_stack")
    corpus = runs("tiny_stack", STACK_COUNT, **STACK)
    oracle = case.oracle(**STACK)
    scenes = scenes_json(corpus)
    found = Counter()
    for test_set in corpus.test_sets:
        if test_set.level != STATE:
            continue
        for true, false in test_set.pairs:
            for item in (true, false):
                p = item.proposition
                if not is_chain_label(p.predicate.label):
                    continue
                scene = scenes[p.scene]
                time = time_index(p.time)
                pairs = set(oracle.pairs_at(scene, time)[pair_fluent_of_label(p.predicate.label)])
                entailed = (p.subject, p.predicate.patient) in closure(pairs)
                assert (entailed == p.polarity) == (item is true), item.input["propositional"]
                assert oracle.truth(item.input["logical_form"], scene) is (item is true)
                found[test_set.change] += 1
    assert found[CHAIN_INFERENCE] > 0
    assert sum(found.values()) > found[CHAIN_INFERENCE], "chain items in the other state sets"


# ---------------------------------------------------------------------------------------------
# The class level: the chain fact's profile statement and the form-2 literals
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", CHAIN_WORLDS)
def test_the_chain_facts_asymmetric_statement(cases, runs, name) -> None:
    """For each chain fact with a preposition, the profile statements hold the asymmetric
    statement of the chain fact ("things that are above things are not above them"), nec_all,
    true by the truth test and by the oracle, and its symmetric form is false; it is listed
    with its pair fluent's profile statements, so that a document about the pair fluent states
    it; and its plan realizes and reads back."""
    case = cases(name)
    settings = STACK if name == "tiny_stack" else MANY
    corpus = runs(name, STACK_COUNT if name == "tiny_stack" else None, **settings)
    facts, world = corpus.planner.facts, case.world
    oracle = case.oracle(**settings)
    assert facts.chain_prepositions
    statements = [p for p in facts.profile_statements() if is_chain_label(p.predicate.label)]
    assert [p.predicate.label for p in statements] == list(facts.chain_prepositions)
    assert corpus.stats["causal"]["chain_profile_statements"] == len(statements)
    scenes = list(scenes_json(corpus).values())
    for statement in statements:
        chain = statement.predicate.label
        assert statement.level == CLASS and statement.quantifier == NEC_ALL and statement.polarity
        assert statement.predicate.kind == PROFILE and statement.predicate.form == ASYMMETRIC
        assert statement.subject == PairTerm(chain)
        assert world.is_chain_fact(chain)
        assert statement in facts.profile_statements(pair_fluent_of_label(chain))
        assert facts.truth.is_true(statement)
        form = form_of(statement)
        assert oracle.profile(form) is True and oracle.truth(form) is True
        assert oracle.profile_held(form, scenes)
        symmetric = dataclasses.replace(
            statement, predicate=dataclasses.replace(statement.predicate, form=SYMMETRIC)
        )
        assert facts.truth.evaluate(symmetric).valid and not facts.truth.is_true(symmetric)
        assert oracle.profile(form_of(symmetric)) is False
        plan = plan_for(facts, statement)
        check_plan(plan, world)
        assert plan.proposition() == statement
        round_trip(case, plan, settings)
    stated = [
        s
        for d in corpus.documents
        for s in d.sentences
        if s.proposition in statements and s.section == PROFILE_SECTION
    ]
    fluents = [pair_fluent_of_label(c) for c in facts.chain_prepositions]
    about = [d for d in corpus.documents if d.topic in fluents]
    if about:
        assert stated, "a document about the pair fluent states its chain fact's statement"


@pytest.mark.parametrize("name", WITH_WORLDS)
def test_form2_statements_are_the_definitions_literals(cases, name) -> None:
    """``Facts.causal_statements`` lists, beside the statements of the earlier stages, exactly
    the form-2 computed literals of the definition's preconditions whose fact the language can
    state (WM.213): a precondition statement about the role of the literal's argument, with the
    literal's value, shared by every leaf of the event type. Each is true by the truth test and
    by the oracle; its plan has the pair fluent's preposition (or backward word) with a
    quantified generic noun and one modifier as its object, "on some things that are red"; the
    plan gives the fact and the statement back; and it reads back in the six clause orders."""
    case = cases(name)
    facts, oracle, world = case.facts(), case.oracle(), case.world
    record = record_of(case)
    expected: set[tuple] = set()
    for entry in record["event_types"]:
        label = entry["label"]
        if label not in facts.named or not oracle.able_somewhere(label):
            continue
        shared: set[tuple] | None = None
        for leaf in oracle.leaves_below(label):
            leaf_record = next(e for e in record["event_types"] if e["label"] == leaf)
            found = {
                (literal["role"], literal["fact"], bool(literal["value"]))
                for literal in leaf_record["precondition"]["literals"]
                if literal.get("kind") == "with"
                and literal["fact"] in facts.with_statable
                # a fact that can never hold makes an empty statement (WM.227)
                and (
                    not facts.truth.skips_vacuous
                    or facts.truth.causal_symbol_can_hold(literal["fact"])
                )
            }
            shared = found if shared is None else shared & found
        for role, fact, value in shared or ():
            if entry["kind"] == "place_event_type" and role != AGENT:
                continue
            expected.add((label, role, fact, value))
    listed = {
        (p.subject.event_type, p.subject.role, p.predicate.label, p.predicate.value)
        for p in with_statements(facts)
        if not p.subject.condition
    }
    assert listed == expected and listed, "every world of this test reads a form-2 literal"
    for statement in with_statements(facts):
        assert statement.quantifier == NEC_ALL and statement.polarity
        assert statement.predicate.kind == PRECONDITION
        assert facts.truth.is_true(statement)
        assert oracle.causal(form_of(statement)) is True, statement
        assert oracle.truth(form_of(statement)) is True
        fluent, backward, feature = with_parts(statement.predicate.label)
        plan = plan_for(facts, statement)
        check_plan(plan, world)
        predication = plan.predication
        assert predication.label == fluent and predication.backward == backward
        target = predication.object
        assert target.kind == CLASS_NP and target.determiner == (
            "some" if statement.predicate.value else "no"
        )
        assert target.restriction == (Literal(feature, True),)
        assert with_fact_of(predication, world) == statement.predicate.label
        assert plan.proposition() == statement
        for clause, adposition in itertools.product(CLAUSE_ORDERS, ADPOSITIONS):
            round_trip(case, plan, word_order(clause, adposition))
    directions = {with_parts(p.predicate.label)[1] for p in with_statements(facts)}
    if name == "tiny_stack":
        assert directions == {False, True}, "the stack world states both directions"
    else:
        assert directions == {False}, "no shipped world reads a backward form-2 literal"


def test_the_grammar_refuses_what_a_form2_statement_cannot_be(cases) -> None:
    """The object of a causal statement's preposition takes one positive, uncounted modifier,
    which names a form-2 fact the world declares; the statement is a precondition, never an
    effect; and a modifier on the object of ``SAME`` names no fact."""
    case = cases("tiny")
    facts, world = case.facts(), case.world
    statement = with_statements(facts)[0]
    plan = plan_for(facts, statement)
    target = plan.predication.object
    (literal,) = target.restriction

    def refused(predication: Predication, text: str) -> None:
        with pytest.raises(GrammarError, match=text):
            check_plan(SentencePlan(plan.subject, predication, NEC_ALL), world)

    refused(dataclasses.replace(plan.predication, kind=EFFECT), "precondition")
    two = dataclasses.replace(target, restriction=(literal, Literal("PROPERTY.2", True)))
    refused(dataclasses.replace(plan.predication, object=two), "one modifier")
    negative = dataclasses.replace(target, restriction=(Literal(literal.feature, False),))
    refused(dataclasses.replace(plan.predication, object=negative), "one modifier")
    unknown = dataclasses.replace(target, restriction=(Literal("CATEGORY.1", True),))
    assert with_fact_of(dataclasses.replace(plan.predication, object=unknown)) is not None
    assert with_fact_of(dataclasses.replace(plan.predication, object=unknown), world) is None
    refused(dataclasses.replace(plan.predication, object=unknown), "one modifier")
    same = facts.same_prepositions[0]
    refused(dataclasses.replace(plan.predication, label=same), "one modifier")


def test_the_causal_sets_take_the_form2_statements(cases, runs) -> None:
    """The causal precondition sets hold the form-2 statements: the predicate swap is another
    form-2 fact of the same direction written alike, the polarity swap the other value; every
    false item is false by the oracle."""
    case = cases("tiny")
    corpus = runs("tiny", test_sets={"size": 40})
    oracle = case.oracle(test_sets={"size": 40})
    found = Counter()
    for test_set in corpus.test_sets:
        if test_set.level != "causal_precondition":
            continue
        for true, false in test_set.pairs:
            a, b = true.proposition, false.proposition
            if not is_with_label(a.predicate.label):
                continue
            assert oracle.truth(true.input["logical_form"]) is True
            assert oracle.truth(false.input["logical_form"]) is False
            found[test_set.change] += 1
            if test_set.change == PREDICATE:
                assert is_with_label(b.predicate.label)
                assert with_parts(a.predicate.label)[1] == with_parts(b.predicate.label)[1]
                assert notation(a.predicate.label) == notation(b.predicate.label)
            if test_set.change == "polarity":
                assert b.predicate.value is (not a.predicate.value)
    assert sum(found.values()) > 0, "no form-2 statement in the causal sets"


# ---------------------------------------------------------------------------------------------
# The switches
# ---------------------------------------------------------------------------------------------


def test_without_the_switches_no_chain_or_form2_statement_is_made(cases, runs) -> None:
    """``propositions.chain_statements: false`` gives the chain facts no preposition: no chain
    sentence, no chain item, no asymmetric statement of a chain fact, no chain-inference pair,
    and no causal statement with the chain literal, which has no word to be said with;
    ``with_statements: false`` makes no form-2 statement."""
    corpus = runs("tiny_stack", STACK_COUNT, **STACK, **CORPUS_CHAINS_OFF_SETTINGS)
    facts = corpus.planner.facts
    assert facts.chain_prepositions == () and facts.with_statable == ()
    assert not chain_sentences(corpus) and not with_statements(facts)
    assert not any(is_chain_label(p.predicate.label) for p in facts.profile_statements())
    for test_set in corpus.test_sets:
        for item in test_set.items:
            label = item.proposition.predicate.label
            assert not is_with_label(label)
            assert not (item.proposition.predicate.kind == COMPUTED_STATE and is_chain_label(label))
        if test_set.change == CHAIN_INFERENCE:
            assert not test_set.pairs
    states, causal = corpus.stats["states"], corpus.stats["causal"]
    assert states["chain_state_sentences"] == states["chain_change_sentences"] == 0
    assert causal["chain_profile_statements"] == 0
    assert causal["pair_literal_statements"]["with"] == 0
    assert causal["pair_literal_statements"]["chain"] == 0
