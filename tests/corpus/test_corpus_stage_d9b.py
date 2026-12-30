"""Stage d9b of phase (d) (``docs/specs/WORLD_PHASE_D.md``, "The corpus", "Class level" and
"Test sets"): the class level of the computed facts, the links, the automatic ending, and the
adjacency in the corpus.

- Causal statements with computed literals ("things that go to places are next to them before")
  and with the automatic ending of a move's scoped pairs ("things that go to places become near
  no things"), read from the definition's entries as the pair literals of stage c5a are, with
  the guarantee of the ending judged from the move's carry effects.
- Link statements (WM.82), ``nec_all``, in the documents about pair fluents after the profile
  statements, in both frames: "things that are near things are at the same place as them",
  "things that hold things are near them", "things that hold things do not chase them".
- Category facts about adjacency (WM.83) with the extensional quantifiers: "most deserts are
  next to meadows".
- The causal sets with the new statements, and the link sets ``link_predicate``,
  ``link_subject``, and ``link_form`` with their law-like twins.
- The switches ``propositions.computed_causal_statements``, ``ending_statements``,
  ``link_statements``, and ``adjacency_facts``, under which the corpus is the corpus of the
  stage d9a follow-up (the snapshot's baseline ``corpus_class_off``).

Every new sentence and item is judged by the corpus's truth test and by the independent oracle,
which re-reads ``definition.json``; every new logical form is recovered by ``interpret`` in the
six clause orders. The fast tier runs the tiny world; the default world is in the slow tier.
"""

from __future__ import annotations

import dataclasses
import itertools
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from test_corpus_pairs_places import MANY, scenes_json
from test_corpus_stage_d8b import ADPOSITIONS, CLAUSE_ORDERS, round_trip, word_order

from semantic_world.corpus import interpret, parse_propositional, proposition_of, propositional
from semantic_world.corpus.generate import generate
from semantic_world.corpus.grammar import (
    BACKWARD,
    FORWARD,
    GrammarError,
    Predication,
    SentencePlan,
    check_plan,
    pair_phrase_of,
    quantified_things,
    them,
)
from semantic_world.corpus.mentions import plan_for
from semantic_world.corpus.planner import CAUSAL, LINK_SECTION, PROFILE_SECTION, RELATION
from semantic_world.corpus.propositions import (
    AGENT,
    CLASS,
    EFFECT,
    FIRST_ARGUMENT,
    LINK,
    MOST,
    NEC_ALL,
    NEC_QUANTIFIERS,
    PLACE_RELATION,
    PRECONDITION,
    SECOND_ARGUMENT,
    CategoryTerm,
    EventTerm,
    PairTerm,
    Predicate,
    Proposition,
    is_computed_pair_label,
    is_some_label,
    is_someof_label,
)
from semantic_world.corpus.readings import readings
from semantic_world.corpus.testsets import (
    FORM,
    LAWLIKE,
    LINK_LEVEL,
    PREDICATE,
    QUANTIFIER,
    SUBJECT,
    candidates,
    false_items,
)
from semantic_world.figures import (
    CORPUS_CLASS_OFF,
    CORPUS_CLASS_OFF_SETTINGS,
    SNAPSHOT_FILE,
    corpus_hash_settings_off,
    load_snapshot,
)
from semantic_world.world.links import EXCLUSION, INCLUSION, SCOPE

WORLDS = ("tiny", "tiny_links", pytest.param("default", marks=pytest.mark.slow))
"""The worlds of this file's tests: the tiny world has one scope (its attachment in ``SAME`` on
its location fluent), two computed facts toward places, and one move with an ending that the
carry effect on the same pair fluent leaves guaranteed; the links example's world
(``tiny_links.yaml``) has an inclusion between two pair fluents with backward words, a scope on
a pair fluent that does not carry, and an exclusion whose pair fluents both hold; the default
world has two scopes and, since stage d10's link draw (WM.203), an inclusion between pair
fluents that hold and no exclusion, a computed fact between entities, and three moves whose
endings on the non-carrying scoped pair fluent are not guaranteed."""
OFF = {
    "computed_causal_statements": False,
    "ending_statements": False,
    "link_statements": False,
    "adjacency_facts": False,
}
PLACE_DOCUMENTS = {
    **MANY,
    "documents": {
        **MANY["documents"],
        "mix": {
            "encyclopedic_category": 0.5,
            "encyclopedic_feature": 0.3,
            "entity": 0.1,
            "situational": 0.1,
        },
    },
}
"""Many encyclopedic documents, so that a run states the class-level sentences of this stage."""
LINK_DOCUMENTS = {**PLACE_DOCUMENTS, "lexicon": {"backward_rate": 0.5}}
"""Many encyclopedic documents, and the backward frame at half the draws, so that a run states
link statements in both frames."""


def form_of(proposition: Proposition) -> dict:
    return json.loads(json.dumps(proposition.to_json()))


def new_causal_statements(facts) -> list[Proposition]:
    """The causal statements of this stage: with a computed literal, or an automatic ending."""
    return [p for p in facts.causal_statements() if is_new_causal(p)]


def is_new_causal(proposition: Proposition) -> bool:
    predicate = proposition.predicate
    if not proposition.causal or not predicate.pair_literal:
        return False
    if is_computed_pair_label(predicate.label):
        return True
    ending = is_some_label(predicate.label) or is_someof_label(predicate.label)
    return ending and predicate.kind == EFFECT


def record_of(case) -> dict:
    return json.loads((case.folder / "definition.json").read_text(encoding="utf-8"))


def can_hold(truth, fluent: str) -> bool:
    """Whether a statement's fluent, a computed fact or ``SOME``/``SOMEOF`` of a pair fluent, can
    ever hold by the reachability analysis."""
    if is_some_label(fluent) or is_someof_label(fluent):
        return truth.can_hold(fluent.split(".", 1)[1])
    return truth.can_ever_hold(fluent)


# ---------------------------------------------------------------------------------------------
# Causal statements with computed literals and the automatic ending
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", WORLDS)
def test_computed_literal_and_ending_statements_are_the_definitions_entries(cases, name) -> None:
    """``Facts.causal_statements`` lists, beside the statements of the earlier stages, exactly
    the computed literals of the definition's preconditions whose fact has a preposition (a
    precondition statement about the role of the literal's first argument, or either role on a
    symmetric fact), and exactly the compiled endings that guarantee that the mover stands in no
    pair of a scoped pair fluent after the move (an effect statement on ``SOME`` of the pair
    fluent with a preposition, and on ``SOMEOF`` of one with a backward word). Each is true by
    the truth test and by the oracle, which re-reads ``definition.json``."""
    case = cases(name)
    facts, oracle, world = case.facts(), case.oracle(), case.world
    truth = facts.truth
    record = record_of(case)
    symmetric = {s["label"] for s in record["symbols"] if s.get("symmetry") == "symmetric"}
    carriers = {s["label"]: s.get("carry", {}).get("carrier") for s in record["symbols"]}
    links = {s["label"]: s for s in record["symbols"] if s["kind"] == "link"}
    expected: set[tuple] = set()
    for entry in record["event_types"]:
        label = entry["label"]
        if label not in facts.named or not oracle.able_somewhere(label):
            continue
        shared: set[tuple] | None = None
        for leaf in oracle.leaves_below(label):
            leaf_record = next(e for e in record["event_types"] if e["label"] == leaf)
            found: set[tuple] = set()
            for literal in leaf_record["precondition"]["literals"]:
                fact = literal.get("fact")
                if fact is None or fact not in facts.computed_prepositions:
                    continue
                # about the literal's first argument; on a symmetric fact the one statement
                # is about the agent, and the mirror is left out (WM.75)
                roles = [AGENT if fact in symmetric else literal["first"]]
                for role in roles:
                    found.add((PRECONDITION, role, fact, bool(literal["value"])))
            carried = [e for e in leaf_record["effects"] if e.get("kind") == "carry"]
            for effect in leaf_record["effects"]:
                if effect.get("kind") != "ending":
                    continue
                if links[effect["link"]]["link"] != SCOPE:
                    continue  # an ending by another link guarantees nothing
                # the ending ends the pairs of the pair fluent and of every pair fluent
                # included in it (WM.115)
                ended = [effect["pair_fluent"]]
                for fluent in ended:
                    ended += [
                        link["first"]
                        for link in links.values()
                        if link["link"] == INCLUSION
                        and link["second"] == fluent
                        and link["first"] not in ended
                    ]
                for fluent in ended:
                    sides = []
                    if fluent in facts.entity_pair_prepositions:
                        sides.append(("SOME." + fluent, "pair_some"))
                    if fluent in facts.backward_prepositions:
                        sides.append(("SOMEOF." + fluent, "pair_someof"))
                    for statement, kind in sides:
                        if carried:
                            if len(carried) > 1 or carried[0]["pair_fluent"] != fluent:
                                continue
                            if (carriers[fluent] == "second") != (kind == "pair_some"):
                                continue
                        found.add((EFFECT, effect["role"], statement, False))
            shared = found if shared is None else shared & found
        for kind, role, fluent, value in shared or ():
            if entry["kind"] == "place_event_type" and role != AGENT:
                continue
            expected.add((label, kind, role, fluent, value))
    listed = {
        (
            p.subject.event_type,
            p.predicate.kind,
            p.subject.role,
            p.predicate.label,
            p.predicate.value,
        )
        for p in new_causal_statements(facts)
        if not p.subject.condition
    }
    # the statements about a fact or a pair fluent that can never hold are left out (WM.92)
    expected = {e for e in expected if can_hold(truth, e[3])}
    assert listed == expected
    statements = new_causal_statements(facts)
    assert statements, "every world of this test has a computed literal or an ending with words"
    kinds = Counter()
    for statement in statements:
        assert statement.quantifier == NEC_ALL and statement.polarity
        assert truth.is_true(statement)
        assert oracle.causal(form_of(statement)) is True, statement
        assert oracle.truth(form_of(statement)) is True
        # a chain literal (stage d11a) is counted apart from the other computed literals
        if world.is_chain_fact(statement.predicate.label):
            kinds["chain"] += 1
        elif is_computed_pair_label(statement.predicate.label):
            kinds["computed"] += 1
        else:
            kinds["ending"] += 1
        assert statement.predicate.kind == (
            PRECONDITION if is_computed_pair_label(statement.predicate.label) else EFFECT
        )
        if statement.predicate.kind == EFFECT:
            assert statement.predicate.value is False
            assert world.is_place_event_type(statement.subject.event_type), (
                "every automatic ending is a move's"
            )
    assert kinds["ending"] > 0
    assert (kinds["computed"] + kinds["chain"] > 0) == bool(facts.computed_prepositions)
    # the statistics count them
    corpus = generate(case.config(documents={"count": 10}, test_sets={"size": 5}), world)
    counted = corpus.stats["causal"]["pair_literal_statements"]
    assert counted["computed"] == kinds["computed"] and counted["ending"] == kinds["ending"]
    assert counted["chain"] == kinds["chain"]


@pytest.mark.parametrize("name", WORLDS)
def test_an_ending_statement_is_made_exactly_when_the_ending_is_guaranteed(cases, runs, name):
    """For every compiled ending of a move, the statement on each side with a word exists exactly
    when ``Truth.ending_guaranteed`` says the ending guarantees it: without a carry effect on the
    move, and with one only on the carrying pair fluent, on the side opposite the carrier. The
    stated endings are observed in a run: after every event of the move, the mover stood in no
    pair of the pair fluent on that side, by the replayed pairs, in the corpus's test and in the
    oracle's."""
    case = cases(name)
    corpus = runs(name, **MANY)
    facts, world = corpus.planner.facts, case.world
    truth = facts.truth  # the corpus's truth test, which knows the run's scenes
    oracle = case.oracle(**MANY)
    scenes = list(scenes_json(corpus).values())
    statements = {
        (p.subject.event_type, p.predicate.label)
        for p in new_causal_statements(facts)
        if p.predicate.kind == EFFECT
    }
    endings = 0
    for label in world.place_event_types:
        if not world.event_names(label):
            continue
        record = world.definition.event_type(label)
        for effect in record.effects:
            if not effect.ending:
                continue
            endings += 1
            for prefix, words in (
                ("SOME.", facts.entity_pair_prepositions),
                ("SOMEOF.", facts.backward_prepositions),
            ):
                fluent = prefix + effect.fluent
                if effect.fluent not in words:
                    continue
                guaranteed = truth.ending_guaranteed(record, effect, fluent)
                statement = Proposition(
                    CLASS,
                    EventTerm(label, AGENT),
                    Predicate(EFFECT, fluent, value=False),
                    True,
                    NEC_ALL,
                )
                assert truth.has_entry(label, EFFECT, AGENT, fluent, False) is guaranteed
                assert ((label, fluent) in statements) is (
                    guaranteed and truth.can_hold(effect.fluent)
                )
                assert truth.evaluate(statement).true is guaranteed
                assert oracle.causal(form_of(statement)) is guaranteed
                if guaranteed and truth.can_hold(effect.fluent):
                    # observed, when the move occurred in the run
                    observed = truth.observed(statement)
                    assert oracle.observed(form_of(statement), scenes) is observed
                    occurred = any(
                        event["type"] == label
                        for scene in scenes
                        for step in scene["steps"]
                        for event in step["events"]
                    )
                    assert observed is occurred
    assert endings > 0, "every world of this test has a move with an ending"


# ---------------------------------------------------------------------------------------------
# Link statements
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", WORLDS)
def test_link_statements_are_the_links_of_the_definition(cases, name) -> None:
    """``Facts.link_statements`` lists exactly the links of ``definition.json`` whose symbols have
    words, as ``nec_all`` statements over the first pair fluent's pairs: an inclusion or a scope
    positive, an exclusion negative and from both of its sides (WM.116), and none about a pair
    fluent that can never hold (WM.92). Each is true by the truth test and by the oracle's
    re-reading of the link symbols; each realizes in both frames where the predicate's pair
    fluent has a backward word, reads back by ``interpret``, has the reading ``profile``, and
    writes a formula ``NEC(ALL(A(VAR.1, VAR.2), B(VAR.1, VAR.2)))`` that parses back."""
    case = cases(name)
    facts, oracle, world = case.facts(), case.oracle(), case.world
    truth = facts.truth
    record = record_of(case)
    expected = []
    for symbol in record["symbols"]:
        if symbol["kind"] != "link":
            continue
        sides = [(symbol["first"], symbol["second"])]
        if symbol["link"] == EXCLUSION:
            sides.append((symbol["second"], symbol["first"]))
        for first, second in sides:
            if first not in facts.entity_pair_prepositions or second not in facts.link_symbols:
                continue
            if not truth.can_hold(first):
                continue  # true of no pair (WM.92)
            if symbol["link"] == EXCLUSION and not truth.symbol_can_hold(second):
                continue  # a negative whose truth the reachability analysis alone gives
            expected.append((first, second, symbol["link"] != EXCLUSION))
    statements = facts.link_statements()
    assert [(p.subject.pair_fluent, p.predicate.label, p.polarity) for p in statements] == expected
    assert statements, "every world of this test has a link with words"
    realizer = case.realizer()
    rng = np.random.default_rng(0)
    kinds = Counter()
    for statement in statements:
        assert isinstance(statement.subject, PairTerm) and statement.subject.first
        assert statement.link and not statement.profile and not statement.causal
        assert statement.quantifier == NEC_ALL and statement.predicate.kind == LINK
        assert truth.is_true(statement)
        form = form_of(statement)
        assert oracle.link(form) is True and oracle.truth(form) is True
        kinds[statement.grounding["kind"]] += 1
        assert statement.grounding["can_hold"] is True
        text = propositional(form)
        assert text.startswith("NEC(ALL(")
        assert proposition_of(parse_propositional(text), world) == statement
        label = statement.predicate.label
        frames = [FORWARD]
        if world.is_pair_fluent(label) and not world.symmetric(label):
            if f"{label}.BACKWARD" in facts.named:
                frames.append(BACKWARD)
        for frame in frames:
            plan = plan_for(facts, statement, frame=frame)
            check_plan(plan, world)
            assert plan.link and plan.proposition() == statement
            term = plan.subject.clause
            assert term is not None
            if frame == BACKWARD:
                # the pairs' second arguments as the subject, with the backward word
                assert term.object_relative and plan.predication.backward
            else:
                assert not term.object_relative and not plan.predication.backward
            sentence = realizer.realize(plan, rng)
            read = interpret(
                sentence.tree,
                realizer.lexicon,
                sentence.referents,
                sentence.events,
                plan.quantifier,
                plan.predication.standard,
            )
            assert read == plan
            found_readings = readings(sentence.tree, realizer.lexicon, case.config())
            assert "profile" in found_readings and "causal" not in found_readings
            assert sentence.plan.proposition() == statement
            for clause, adposition in itertools.product(CLAUSE_ORDERS, ADPOSITIONS):
                round_trip(case, plan, word_order(clause, adposition))
    assert kinds[SCOPE] > 0 or kinds[INCLUSION] > 0
    if name == "default":
        # since stage d10 (Jon's ruling WM.203) the inclusion and exclusion draws offer only
        # pair fluents that can hold, so the default world's inclusion is stated; its exclusion
        # failed, because only two of its pair fluents between entities can hold, and an
        # exclusion between them would put the included one on both sides
        assert kinds[SCOPE] > 0 and kinds[INCLUSION] > 0 and kinds[EXCLUSION] == 0, (
            "the default world states its scopes and its inclusion, and has no exclusion"
        )
    if name == "tiny_links":
        assert kinds[SCOPE] > 0 and kinds[INCLUSION] > 0 and kinds[EXCLUSION] > 0


def test_a_link_the_declared_links_entail_is_true_and_never_a_false_item(cases) -> None:
    """The links example's world includes ``PAIRFL.1`` in ``PAIRFL.2`` and scopes ``PAIRFL.2``
    to the location fluent, so every pair of ``PAIRFL.1`` is at one place too, and the runtime
    keeps it so (WM.115). The statement of the entailed scope is true by the truth test and by
    the oracle, grounded in both declared links; the documents state the declared links alone;
    and no link set makes the entailed statement a false item."""
    case = cases("tiny_links")
    facts, oracle = case.facts(), case.oracle()
    truth = facts.truth
    (scope,) = [p for p in facts.link_statements() if p.subject.pair_fluent == "PAIRFL.2"]
    entailed = dataclasses.replace(scope, subject=PairTerm("PAIRFL.1", FIRST_ARGUMENT))
    evaluation = truth.evaluate(entailed)
    assert evaluation.valid and evaluation.true
    assert evaluation.grounding["kind"] == SCOPE and len(evaluation.grounding["link"]) == 2
    assert oracle.link(form_of(entailed)) is True
    assert entailed not in facts.link_statements()
    assert truth.vacuous_by_symbol(entailed) is None
    for change in (PREDICATE, SUBJECT, FORM):
        assert entailed not in false_items(facts, scope, change)
    # the exclusion of a pair fluent extends to what is included in it: nothing is included
    # in the excluded ones here, so the exclusion statements are the declared one, both ways
    exclusions = [p for p in facts.link_statements() if not p.polarity]
    assert {(p.subject.pair_fluent, p.predicate.label) for p in exclusions} == {
        ("PAIRFL.1", "PAIRFL.3"),
        ("PAIRFL.3", "PAIRFL.1"),
    }
    # the exclusion of a pair fluent that never holds is an empty truth: the default world's
    # exclusion is of one, and the positive statement about an excluded pair is false
    for statement in exclusions:
        assert not truth.is_true(dataclasses.replace(statement, polarity=True))
        assert oracle.link(form_of(dataclasses.replace(statement, polarity=True))) is False


@pytest.mark.parametrize("name", WORLDS)
def test_link_statements_hold_in_the_replayed_scenes(cases, runs, name) -> None:
    """Every link statement holds of every pair at every time point of a run's scenes: where a
    pair of the first pair fluent holds, the second symbol holds (an inclusion or a scope) or
    does not (an exclusion), by the corpus's replay and by the oracle's; so every statement
    whose pair fluent held in the run is ``link_observed``."""
    case = cases(name)
    corpus = runs(name, **MANY)
    facts = corpus.planner.facts
    truth = facts.truth
    oracle = case.oracle(**MANY)
    scenes = list(scenes_json(corpus).values())
    statements = facts.link_statements()
    assert statements
    seen = 0
    for statement in statements:
        observed = truth.link_observed(statement)
        assert oracle.link_observed(form_of(statement), scenes) is observed
        held = any(
            pairs[statement.subject.pair_fluent]
            for scene in scenes
            for pairs in oracle.pairs_at(scene)
        )
        assert observed is held
        seen += held
    assert seen > 0, "some link's pair fluent holds in the run"


@pytest.mark.parametrize("name", ("tiny", "tiny_links"))
def test_link_statements_in_the_documents_about_pair_fluents(cases, runs, name) -> None:
    """A document about a pair fluent states its link statements after its profile statements
    and before its causal statements, one per sentence, in the section ``link``, in the frame
    the planner chose; the statistics count them. The tiny world's one link is a scope on its
    attachment, whose document states it; the links example's world states its inclusion in the
    backward frame too ("things that things lead are behind them"), and its exclusion, each
    read back by ``interpret`` and true by the oracle."""
    case = cases(name)
    corpus = runs(name, 200, **LINK_DOCUMENTS)
    facts = corpus.planner.facts
    oracle = case.oracle(**LINK_DOCUMENTS)
    realizer = case.realizer(**LINK_DOCUMENTS)
    found = backward = negative = 0
    for document in corpus.documents:
        if document.topic not in facts.entity_pair_prepositions:
            continue
        links = list(facts.link_statements(document.topic))
        sections = [s.section for s in document.sentences]
        stated = [s for s in document.sentences if s.section == LINK_SECTION]
        for sentence in stated:
            proposition = sentence.proposition
            assert proposition.link and proposition.subject.pair_fluent == document.topic
            assert proposition in links
            assert oracle.truth(json.loads(json.dumps(sentence.logical_form))) is True
            plan = sentence.plan
            assert plan.proposition() == proposition
            read = interpret(
                sentence.sentence.tree,
                realizer.lexicon,
                sentence.sentence.referents,
                sentence.sentence.events,
                plan.quantifier,
                plan.predication.standard,
            )
            assert read == plan
            negative += not proposition.polarity
            # the record notes the frame when the predicate's pair fluent has a backward word
            label = proposition.predicate.label
            frame = sentence.sentence.plan.predication.frame
            assert sentence.frame == (frame if corpus.planner.has_frames(label) else None)
            backward += frame == BACKWARD
            found += 1
        if document.sentences:
            # the planner picks the profile statements first, then the links, then the causal
            # statements, before the document's order is drawn: every link is stated when
            # the document has room after its profile statements
            assert len(stated) == min(
                len(links), len(document.sentences) - sections.count(PROFILE_SECTION)
            )
            assert len(stated) == len({s.proposition for s in stated})
            assert set(sections) <= {PROFILE_SECTION, LINK_SECTION, CAUSAL}
    assert found > 0, "no link statement in the run"
    assert corpus.stats["causal"]["link_sentences"] == found
    assert corpus.stats["causal"]["backward_link_sentences"] == backward
    if name == "tiny_links":
        assert backward > 0, "no link statement in the backward frame"
        assert negative > 0, "no exclusion stated"
    counts = corpus.stats["causal"]["link_statements"]
    statements = facts.link_statements()
    assert counts["inclusion"] == sum(p.polarity for p in statements)
    assert counts["exclusion"] == sum(not p.polarity for p in statements)


# ---------------------------------------------------------------------------------------------
# Category facts about adjacency
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", WORLDS)
def test_adjacency_facts_about_categories_of_places(cases, runs, name) -> None:
    """A document about a category of places can say that its places are next to the places of
    another category, with the extensional quantifiers (never ``nec``), in the relation section:
    "most deserts are next to meadows". Each is true by the truth test and by the oracle, over
    the pairs of distinct places from the places' coordinates; it reads ``generic``; it realizes
    in the six clause orders and reads back; the class sets take it with the subject and the
    quantifier swaps, and the predicate swap gives nothing, since the world has one adjacency
    relation."""
    case = cases(name)
    corpus = runs(name, 200, **PLACE_DOCUMENTS)
    facts = corpus.planner.facts
    truth = facts.truth
    oracle = case.oracle(**PLACE_DOCUMENTS)
    assert facts.place_relation is not None
    found = 0
    checked_orders = set()
    for document in corpus.documents:
        for sentence in document.sentences:
            proposition = sentence.proposition
            predicate = proposition.predicate
            if proposition.level != CLASS or predicate.kind != PLACE_RELATION:
                continue
            found += 1
            assert sentence.section in (RELATION, "contrast")
            assert isinstance(proposition.subject, CategoryTerm)
            assert isinstance(predicate.patient, CategoryTerm)
            assert facts.is_place_category(proposition.subject.category)
            assert facts.is_place_category(predicate.patient.category)
            assert proposition.quantifier not in NEC_QUANTIFIERS
            assert predicate.label == facts.place_relation
            assert truth.is_true(proposition)
            form = json.loads(json.dumps(sentence.logical_form))
            assert oracle.truth(form) is True, sentence.label
            assert sentence.readings[0] == "generic" and "profile" not in sentence.readings
            assert sentence.plan.proposition() == proposition
            key = (proposition.quantifier, proposition.polarity)
            if key not in checked_orders:
                checked_orders.add(key)
                for clause, adposition in itertools.product(CLAUSE_ORDERS, ADPOSITIONS):
                    round_trip(
                        case, sentence.plan, {**PLACE_DOCUMENTS, **word_order(clause, adposition)}
                    )
            assert candidates(facts, proposition, PREDICATE) == []
            assert all(
                c.subject != proposition.subject for c in candidates(facts, proposition, SUBJECT)
            )
            assert candidates(facts, proposition, QUANTIFIER)
    assert found > 0, "no adjacency fact in the run"
    assert corpus.stats["places"]["adjacency_sentences"] == found
    # the truth of every adjacency fact between two categories agrees with the oracle
    agreed = 0
    for subject, other in itertools.product(facts.place_categories, repeat=2):
        for quantifier in (MOST, "all", "some", "no"):
            proposition = Proposition(
                CLASS,
                CategoryTerm(subject),
                Predicate(PLACE_RELATION, facts.place_relation, CategoryTerm(other)),
                True,
                quantifier,
            )
            evaluation = truth.evaluate(proposition)
            if not evaluation.valid:
                assert oracle.truth(form_of(proposition)) is None
                continue
            assert oracle.truth(form_of(proposition)) is evaluation.true, proposition
            agreed += 1
    assert agreed > 0


# ---------------------------------------------------------------------------------------------
# The test sets
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", WORLDS)
def test_the_link_sets_and_their_observed_marks(cases, name) -> None:
    """The link sets pair every link statement with every valid false item: ``link_predicate``
    another symbol of the same notation as the predicate (another pair fluent, another ``SAME``
    preposition, or another computed fact), ``link_subject`` another pair fluent between entities
    as the subject, and ``link_form`` the other kind of link, the polarity flipped. Every false
    item is false by the truth test and by the oracle; a false item is ``observed``, and stands
    in the ``_lawlike`` twin, exactly when the predicate's symbol held (or, negated, failed) of
    every pair of the subject's pair fluent at every time point of every scene of the corpus and
    some time point held a pair; the other kind of link is never observed."""
    case = cases(name)
    settings = {"documents": {"count": 60 if name != "default" else 200}, "test_sets": {"size": 40}}
    corpus = generate(case.config(**settings), case.world)
    oracle = case.oracle(**settings)
    facts, truth = corpus.planner.facts, corpus.planner.truth
    scenes = [json.loads(json.dumps(scene.to_json())) for scene in corpus.planner.scenes]
    sets = {s.name: s for s in corpus.test_sets if s.level == LINK_LEVEL}
    assert list(sets) == [
        "link_predicate",
        "link_predicate_lawlike",
        "link_subject",
        "link_subject_lawlike",
        "link_form",
    ]
    statements = facts.link_statements()
    expected: dict[str, list] = {name: [] for name in sets}
    for change in (PREDICATE, SUBJECT, FORM):
        for true in statements:
            for false in false_items(facts, true, change):
                observed = oracle.link_observed(form_of(false), scenes)
                assert truth.link_observed(false) is observed
                if change == FORM:
                    assert not observed, "a link holds, or fails, of every pair, never both"
                key = f"link_{change}" + ("_lawlike" if observed else "")
                expected[key].append((true, false))
    for set_name, test_set in sets.items():
        made = [(t.proposition, f.proposition) for t, f in test_set.pairs]
        assert made == expected[set_name], set_name
        assert test_set.stats(case.world)["true_statements"] == len({t for t, _ in made})
        for true, false in test_set.pairs:
            assert true.input["document"] is None and false.input["document"] is None
            assert oracle.truth(true.input["logical_form"]) is True
            assert oracle.truth(false.input["logical_form"]) is False
            assert truth.is_true(true.proposition) and not truth.is_true(false.proposition)
            assert false.meta["observed"] is (test_set.kind == LAWLIKE)
            assert true.meta["observed"] is False
            assert true.meta["statement"] == false.meta["statement"]
            assert "profile" in true.input["readings"] and "profile" in false.input["readings"]
            a, b = true.proposition, false.proposition
            assert a.link and b.link and b.subject.first
            if test_set.change == FORM:
                assert a.subject == b.subject and a.predicate == b.predicate
                assert a.polarity is not b.polarity
            elif test_set.change == SUBJECT:
                assert a.predicate == b.predicate and a.polarity is b.polarity
                assert a.subject.pair_fluent != b.subject.pair_fluent
            else:
                assert a.subject == b.subject and a.polarity is b.polarity
                assert a.predicate.label != b.predicate.label
                assert b.predicate.label in facts.link_symbols
    assert sum(len(s.pairs) for s in sets.values()) > 0


@pytest.mark.parametrize("name", WORLDS)
def test_the_causal_sets_take_the_new_statements(cases, name) -> None:
    """The causal sets hold the statements with computed literals and the ending statements with
    the swaps their kinds allow: the predicate swap of a computed literal is another computed
    fact with a preposition toward the same sort of second argument, and of an ending ``SOME``
    (or ``SOMEOF``) of another pair fluent; the polarity swap of an ending is refused by the
    grammar (an effect with a quantified object says "no things"), and of a computed literal is
    the other value. Every false item is false by the oracle."""
    case = cases(name)
    settings = {"documents": {"count": 20}, "test_sets": {"size": 40}}
    corpus = generate(case.config(**settings), case.world)
    oracle = case.oracle(**settings)
    facts = corpus.planner.facts
    statements = new_causal_statements(facts)
    assert statements
    found = Counter()
    for test_set in corpus.test_sets:
        if test_set.level not in ("causal_effect", "causal_precondition"):
            continue
        for true, false in test_set.pairs:
            if not is_new_causal(true.proposition):
                continue
            a, b = true.proposition, false.proposition
            assert oracle.truth(true.input["logical_form"]) is True
            assert oracle.truth(false.input["logical_form"]) is False
            kind = "computed" if is_computed_pair_label(a.predicate.label) else "ending"
            found[kind, test_set.change] += 1
            if test_set.change == PREDICATE:
                if kind == "computed":
                    assert is_computed_pair_label(b.predicate.label)
                    assert (
                        case.world.signature(a.predicate.label)[1]
                        == case.world.signature(b.predicate.label)[1]
                    )
                else:
                    assert b.predicate.kind == EFFECT and b.predicate.value is False
                    assert is_some_label(b.predicate.label) == is_some_label(a.predicate.label)
            if test_set.change == "polarity":
                assert kind == "computed", "an ending has no polarity swap"
    if facts.computed_prepositions:
        assert found["computed", PREDICATE] > 0 or found["computed", "polarity"] > 0
    assert found["ending", "event"] > 0 or found["ending", PREDICATE] > 0


# ---------------------------------------------------------------------------------------------
# What the grammar and the truth tests refuse
# ---------------------------------------------------------------------------------------------


def test_the_grammar_refuses_what_a_link_statement_and_the_new_literals_cannot_be(cases) -> None:
    case = cases("tiny")
    facts, world = case.facts(), case.world
    truth = facts.truth
    (statement,) = facts.link_statements()
    first, second = statement.subject.pair_fluent, statement.predicate.label
    plan = plan_for(facts, statement)

    def refused(plan: SentencePlan, text: str) -> None:
        with pytest.raises(GrammarError, match=text):
            check_plan(plan, world)

    # a link relates two symbols
    refused(
        SentencePlan(plan.subject, Predication(LINK, first, True, them()), NEC_ALL),
        "two symbols",
    )
    # the backward frame needs the pairs' second arguments as the subject
    refused(
        SentencePlan(
            plan.subject, Predication(LINK, second, True, them(), frame=BACKWARD), NEC_ALL
        ),
        "backward",
    )
    # the subject over the second arguments needs the backward frame
    refused(
        SentencePlan(
            pair_phrase_of(PairTerm(first, SECOND_ARGUMENT)),
            Predication(LINK, second, True, them()),
            NEC_ALL,
        ),
        "forward frame",
    )
    # a link statement is nec_all
    refused(SentencePlan(plan.subject, plan.predication, MOST), "nec_all")
    # a computed literal is a precondition, never an effect
    computed = [
        p for p in new_causal_statements(facts) if is_computed_pair_label(p.predicate.label)
    ]
    assert computed
    causal = plan_for(facts, computed[0])
    refused(
        SentencePlan(
            causal.subject,
            Predication(EFFECT, computed[0].predicate.label, True, them()),
            NEC_ALL,
        ),
        "precondition",
    )
    # an effect with a quantified object says "no things": the automatic ending
    ending = [p for p in new_causal_statements(facts) if p.predicate.kind == EFFECT]
    assert ending
    plan = plan_for(facts, ending[0])
    refused(
        SentencePlan(
            plan.subject,
            Predication(EFFECT, plan.predication.label, True, quantified_things(True)),
            NEC_ALL,
        ),
        "no things",
    )
    # the truth tests: a link statement about a location fluent, or over the second arguments
    location = facts.location_prepositions[0]
    assert not truth.evaluate(
        Proposition(
            CLASS, PairTerm(location, FIRST_ARGUMENT), Predicate(LINK, second), True, NEC_ALL
        )
    ).valid
    assert not truth.evaluate(
        Proposition(CLASS, PairTerm(first, SECOND_ARGUMENT), Predicate(LINK, second), True, NEC_ALL)
    ).valid
    assert not truth.evaluate(
        Proposition(CLASS, PairTerm(first, FIRST_ARGUMENT), Predicate(LINK, first), True, NEC_ALL)
    ).valid
    # a link statement with the wrong kind is false, and one about an unlinked pair is false
    assert not truth.is_true(
        Proposition(CLASS, PairTerm(first, FIRST_ARGUMENT), Predicate(LINK, second), False, NEC_ALL)
    )


# ---------------------------------------------------------------------------------------------
# The switches and the corpus of before
# ---------------------------------------------------------------------------------------------


def test_without_the_switches_no_new_statement_is_made(runs) -> None:
    corpus = runs(
        "tiny",
        200,
        **{**PLACE_DOCUMENTS, "propositions": {**PLACE_DOCUMENTS["propositions"], **OFF}},
    )
    facts = corpus.planner.facts
    assert facts.link_statements() == ()
    assert new_causal_statements(facts) == []
    for document in corpus.documents:
        for sentence in document.sentences:
            proposition = sentence.proposition
            assert not proposition.link
            assert not (proposition.level == CLASS and proposition.predicate.kind == PLACE_RELATION)
            assert not is_new_causal(proposition)
    for test_set in corpus.test_sets:
        assert test_set.level != LINK_LEVEL or not test_set.pairs
        for true, _ in test_set.pairs:
            assert not is_new_causal(true.proposition) and not true.proposition.link
    stats = corpus.stats
    assert stats["causal"]["pair_literal_statements"]["computed"] == 0
    assert stats["causal"]["pair_literal_statements"]["ending"] == 0
    assert stats["causal"]["link_sentences"] == 0 and stats["places"]["adjacency_sentences"] == 0


@pytest.mark.parametrize("name", ("tiny", pytest.param("default", marks=pytest.mark.slow)))
def test_the_corpus_with_the_class_switches_off_is_the_corpus_of_the_d9a_follow_up(
    name: str, tmp_path: Path
) -> None:
    baseline = load_snapshot(SNAPSHOT_FILE)["baselines"][CORPUS_CLASS_OFF][name]
    found = corpus_hash_settings_off(name, tmp_path, CORPUS_CLASS_OFF_SETTINGS)
    assert found == baseline["documents_sha256"]
