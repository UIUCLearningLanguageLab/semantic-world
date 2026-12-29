"""Stage d9a of phase (d) (``docs/specs/WORLD_PHASE_D.md``, "Instance level" and "Test sets" of
"The corpus"; Jon's decision WM.190 on the split of stage d9): the instance level of the
computed facts, adjacency, and carrying.

- **Computed states and changes.** A computed fact of form 1 or 3 with a preposition
  (``PARTNERS``, ``VIA``, ``VIAOF``) is stated of a participant at a time point, as a pair state
  is ("the owl was next to the desert"), and as a change with become when an event's recorded
  pair changes moved it ("the owl became below the cliff"). Its truth is read from the replayed
  pairs and the static relation, and the independent oracle agrees at every time point.
- **Neighbors.** A place is described as adjacent, or not adjacent, to another place of the
  scene ("the desert was next to the meadow"), a static fact judged from the coordinates.
- **Carrying and endings.** The result sentences about pair changes are counted by the cause
  the history records (the event's own effect, a carried change, an automatic ending), and the
  blocked moves by the precondition literals that fail (adjacency, a carrier, a link).
- **Test sets.** The state sets take computed items; every state item marks whether its subject
  was carried; and the ``paraphrase`` change (WM.189) restates a pair state of a document in the
  other frame, against the role swap in that frame.
- **The switches.** With ``propositions.computed_states`` and ``neighbor_statements`` false the
  corpus is the corpus of stage d8b, byte for byte.

The fast tier runs the tiny world and the carry example's world (``tiny_carry.yaml``); the slow
tier the default world.
"""

from __future__ import annotations

import itertools
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from test_corpus_pairs_places import LONG_RUN, LONG_SETTINGS, LONG_SITUATIONAL, MANY, scenes_json
from test_corpus_stage_d8b import ADPOSITIONS, CLAUSE_ORDERS, round_trip, word_order

from semantic_world.corpus import interpret
from semantic_world.corpus.grammar import (
    BACKWARD,
    FORWARD,
    INSTANCE_NP,
    GrammarError,
    NounPhrase,
    Predication,
    SentencePlan,
    check_plan,
)
from semantic_world.corpus.planner import BLOCKED, INITIAL_STATE, PLACE_DESCRIPTION, RESULT
from semantic_world.corpus.propositions import (
    BLOCKING_REASONS,
    CHANGE,
    CLASS,
    COMPUTED_STATE,
    INSTANCE,
    PAIR_STATE,
    PLACE_EVENT,
    PLACE_RELATION,
    STATE,
    Predicate,
    Proposition,
    backward_concept,
    is_computed_pair_label,
)
from semantic_world.corpus.testsets import PARAPHRASE, PARAPHRASE_UNSEEN, item_kind
from semantic_world.figures import (
    CORPUS_STATEMENTS_OFF,
    CORPUS_STATEMENTS_OFF_SETTINGS,
    SNAPSHOT_FILE,
    corpus_hash_settings_off,
    load_snapshot,
)
from semantic_world.world.computed import PARTNERS_RELATED
from semantic_world.world.dynamics import PairLiteral
from semantic_world.world.runtime import (
    _precondition_holds,
    precondition_literal_values,
    relation_matrix,
)
from semantic_world.world.sorts import PLACE_SORT

WORLDS = ("tiny", "tiny_carry", pytest.param("default", marks=pytest.mark.slow))
"""The worlds whose runs the tests of carrying and the test sets read: the tiny world, the carry
example's world, which carries, and the default world."""
COMPUTED_WORLDS = ("tiny", pytest.param("default", marks=pytest.mark.slow))
"""The worlds with computed facts that have prepositions and with adjacency: the tiny world has
two computed facts toward places, the default world one between entities too; the carry
example's world (``tiny_carry.yaml``) writes the values of before out and has neither."""
FRAME_WORLDS = ("tiny_carry", pytest.param("default", marks=pytest.mark.slow))
"""The worlds with pair states on pair fluents with backward words (stage d8b's frame tests)."""


def computed_sentences(corpus) -> list[tuple]:
    return [
        (document, sentence)
        for document in corpus.documents
        for sentence in document.sentences
        if sentence.proposition.predicate.kind == COMPUTED_STATE
    ]


# ---------------------------------------------------------------------------------------------
# Computed states and changes
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", COMPUTED_WORLDS)
def test_computed_states_and_changes_are_true_by_the_oracle(cases, runs, name) -> None:
    """Every computed state or change of a run is about a computed fact of form 1 or 3 with a
    preposition that can hold, said of an entity toward an entity or a place as the fact's
    signature says, in an initial-state or a result sentence, true by the independent oracle
    from the replayed pairs; its plan gives its proposition back; and the statistics count
    them."""
    case = cases(name)
    corpus = runs(name, **MANY)
    facts, world = corpus.planner.facts, case.world
    oracle = case.oracle(**MANY)
    scenes = scenes_json(corpus)
    levels: Counter = Counter()
    for _, sentence in computed_sentences(corpus):
        proposition = sentence.proposition
        predicate = proposition.predicate
        label = predicate.label
        assert label in facts.state_computed_prepositions and is_computed_pair_label(label)
        assert world.is_computed_pair(label) and facts.truth.can_ever_hold(label)
        assert proposition.level in (STATE, CHANGE) and proposition.timed
        assert sentence.section == (INITIAL_STATE if proposition.level == STATE else RESULT)
        assert isinstance(proposition.subject, str) and not world.is_place(proposition.subject)
        assert isinstance(predicate.patient, str)
        toward_place = world.signature(label)[1] == PLACE_SORT
        assert world.is_place(predicate.patient) == toward_place
        assert sentence.plan.proposition() == proposition
        assert sentence.frame is None, "a computed fact has no backward word and no frame"
        assert corpus.planner.truth.is_true(proposition)
        form = sentence.logical_form
        assert form["predicate"]["kind"] == COMPUTED_STATE
        assert oracle.truth(form, scenes[proposition.scene]) is True, sentence.label
        assert proposition.grounding is not None
        if proposition.level == CHANGE:
            # a change names the event of its step that moved a pair the fact reads
            caused_by = proposition.grounding["caused_by"]
            assert caused_by is not None and caused_by.startswith(proposition.scene)
        levels[proposition.level] += 1
    assert levels[STATE] > 0, "no computed state in the run"
    states = corpus.stats["states"]
    assert states["computed_state_sentences"] == levels[STATE]
    assert states["computed_change_sentences"] == levels[CHANGE]


@pytest.mark.parametrize("name", COMPUTED_WORLDS)
def test_the_truth_of_computed_facts_agrees_with_the_oracle_at_every_time_point(
    cases, runs, name
) -> None:
    """The corpus's evaluation of a computed fact over the replayed pairs (``Truth``, from the
    runtime's relation matrix) agrees with the independent oracle's (from the definition's
    record, the pair sets, and a recomputation of the relation) for every participant, every
    computed fact with a preposition, every second argument of the fact's sort, and every
    time point of the first scenes of a run."""
    case = cases(name)
    corpus = runs(name)
    truth, facts, world = corpus.planner.truth, corpus.planner.facts, case.world
    oracle = case.oracle()
    scenes = scenes_json(corpus)
    assert facts.computed_prepositions, "the test needs a world with computed facts"
    checked = 0
    for scene in corpus.planner.scenes[:12]:
        record = scenes[scene.label]
        final = int(scene.final.split(".")[1])
        places = list(scene.places or ())
        for label in facts.computed_prepositions:
            targets = places if world.signature(label)[1] == PLACE_SORT else scene.participants
            for first, second, time in itertools.product(
                scene.participants, targets, range(1, final + 1)
            ):
                if first == second:
                    continue
                expected = oracle.computed_holds(record, time, label, first, second)
                assert expected is not None
                assert truth.pair_holds_at(scene.label, time, label, first, second) == expected
                checked += 1
    assert checked > 0


@pytest.mark.parametrize("name", COMPUTED_WORLDS)
def test_computed_sentences_in_the_six_clause_orders(cases, runs, name) -> None:
    """Every kind of computed sentence of a run (a state, a change, by the fact's label)
    realizes in all six clause orders with the adposition before and after its noun phrase,
    and ``interpret(tree)`` recovers its plan and its proposition."""
    case = cases(name)
    corpus = runs(name, **MANY)
    plans = {}
    for _, sentence in computed_sentences(corpus):
        plans.setdefault(
            (sentence.proposition.level, sentence.proposition.predicate.label), sentence
        )
    assert plans, "no computed sentence"
    for (clause, adposition), sentence in itertools.product(
        itertools.product(CLAUSE_ORDERS, ADPOSITIONS), plans.values()
    ):
        plan, proposition = sentence.plan, sentence.proposition
        settings = {**MANY, **word_order(clause, adposition)}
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
        assert read.predication.kind == COMPUTED_STATE and not read.predication.backward
        assert proposition.predicate.label in realized.conceptual.split()


def test_the_grammar_refuses_what_a_computed_state_and_a_neighbor_cannot_be(cases) -> None:
    """A computed state is said of an entity toward an instance of its signature's sort, at a
    time point, never backward, never of a place, never about a chain fact; a neighbor is a
    place next to another place, with no time point and no become."""
    case = cases("tiny")
    facts, world = case.facts(), case.world
    label = next(
        f for f in facts.state_computed_prepositions if world.signature(f)[1] == PLACE_SORT
    )
    relation = facts.place_relation
    assert relation is not None
    entity, other = world.instances[0], world.instances[1]
    place, other_place = world.places[0], world.places[1]
    it = NounPhrase(INSTANCE_NP, entity)
    that = NounPhrase(INSTANCE_NP, other)
    # a place is mentioned by a category of places, never by a pronoun (stage c4b)
    the_place = NounPhrase(INSTANCE_NP, place, world.place_leaf_of(place), "the")
    that_place = NounPhrase(INSTANCE_NP, other_place, world.place_leaf_of(other_place), "the")
    time = "SCENE.1.TIME.1"
    past = {"tense": "past", "time": time}
    good = [
        SentencePlan(it, Predication(COMPUTED_STATE, label, True, the_place, **past)),
        SentencePlan(it, Predication(COMPUTED_STATE, label, False, the_place, become=True, **past)),
        SentencePlan(the_place, Predication(PLACE_RELATION, relation, True, that_place)),
    ]
    for plan in good:
        check_plan(plan, world)
    bad = {
        "has an object": SentencePlan(it, Predication(COMPUTED_STATE, label, True, None, **past)),
        "the object of .* is a place": SentencePlan(
            it, Predication(COMPUTED_STATE, label, True, that, **past)
        ),
        "a place is the subject of an instance-level sentence": SentencePlan(
            the_place, Predication(COMPUTED_STATE, label, True, that_place, **past)
        ),
        "no backward word": SentencePlan(
            it, Predication(COMPUTED_STATE, label, True, the_place, frame=BACKWARD, **past)
        ),
        "a place relation has an object: another place": SentencePlan(
            the_place, Predication(PLACE_RELATION, relation, True, it)
        ),
        "never next to itself": SentencePlan(
            the_place, Predication(PLACE_RELATION, relation, True, the_place)
        ),
        "nothing about a time point": SentencePlan(
            the_place, Predication(PLACE_RELATION, relation, True, that_place, **past)
        ),
    }
    for reason, plan in bad.items():
        with pytest.raises(GrammarError, match=reason):
            check_plan(plan, world)
    # a chain fact is no computed state (stage d11), and the truth refuses it
    record = case.world.result.definition
    record = record.record() if hasattr(record, "record") else record
    chain = next((s["label"] for s in record["symbols"] if s["label"].startswith("CHAIN.")), None)
    if chain is not None:
        proposition = Proposition(
            STATE,
            entity,
            Predicate(COMPUTED_STATE, chain, other),
            scene="SCENE.1",
            time="TIME.1",
            tense="past",
        )
        assert not world.is_computed_pair(chain)
        assert facts.truth.grounded(proposition) is None
        with pytest.raises(Exception, match="unknown computed fact"):
            facts.truth.computed_holds_at("SCENE.1", 1, chain, entity, other)


# ---------------------------------------------------------------------------------------------
# Neighbors
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", COMPUTED_WORLDS)
def test_neighbor_sentences_are_true_and_adjacency_is_symmetric(cases, runs, name) -> None:
    """Every description of a place as a neighbor is an instance-level sentence with a place as
    its subject and another place of the document as its object, about the adjacency relation,
    true by the independent oracle from the coordinates, read back by ``interpret`` in the six
    clause orders; the relation the corpus reads is symmetric and never reflexive; and the
    statistics count the sentences."""
    case = cases(name)
    corpus = runs(name, **MANY)
    facts, world = corpus.planner.facts, case.world
    oracle = case.oracle(**MANY)
    relation = facts.place_relation
    assert relation is not None
    matrix = relation_matrix(world.definition, relation)
    assert np.array_equal(matrix, matrix.T) and not matrix.diagonal().any()
    found = 0
    for document in corpus.documents:
        for sentence in document.sentences:
            proposition = sentence.proposition
            if proposition.predicate.kind != PLACE_RELATION or proposition.level != INSTANCE:
                continue  # the class-level adjacency facts are stage d9b's
            found += 1
            assert sentence.section == PLACE_DESCRIPTION
            assert proposition.level == INSTANCE and not proposition.timed
            assert proposition.predicate.label == relation
            subject, patient = proposition.subject, proposition.predicate.patient
            assert isinstance(subject, str) and isinstance(patient, str)
            assert world.is_place(subject) and world.is_place(patient) and subject != patient
            assert subject in document.referents.values()
            assert patient in document.referents.values()
            assert sentence.plan.proposition() == proposition
            assert oracle.truth(sentence.logical_form) is True, sentence.label
            i, j = world.place_index[subject], world.place_index[patient]
            assert bool(matrix[i, j]) == proposition.polarity
            for clause, adposition in itertools.product(CLAUSE_ORDERS[:2], ADPOSITIONS):
                round_trip(case, sentence.plan, {**MANY, **word_order(clause, adposition)})
    assert found > 0, "no neighbor sentence"
    assert corpus.stats["states"]["neighbor_sentences"] == found


def test_without_the_switches_no_sentence_names_a_computed_fact_or_a_neighbor(runs) -> None:
    off = {"computed_states": False, "neighbor_statements": False}
    corpus = runs("tiny", **{**MANY, "propositions": {**MANY["propositions"], **off}})
    # the class-level adjacency facts (stage d9b) have a switch of their own
    kinds = Counter(
        s.proposition.predicate.kind
        for d in corpus.documents
        for s in d.sentences
        if s.proposition.level != CLASS
    )
    assert kinds[COMPUTED_STATE] == 0 and kinds[PLACE_RELATION] == 0
    for test_set in corpus.test_sets:
        for item in test_set.items:
            assert item.proposition.predicate.kind != COMPUTED_STATE
            if item.proposition.level != CLASS:
                assert item.proposition.predicate.kind != PLACE_RELATION


@pytest.mark.parametrize("name", ("tiny", pytest.param("default", marks=pytest.mark.slow)))
def test_the_corpus_with_the_statement_switches_off_is_the_corpus_of_stage_d8b(
    name: str, tmp_path: Path
) -> None:
    baseline = load_snapshot(SNAPSHOT_FILE)["baselines"][CORPUS_STATEMENTS_OFF][name]
    found = corpus_hash_settings_off(name, tmp_path, CORPUS_STATEMENTS_OFF_SETTINGS)
    assert found == baseline["documents_sha256"]


# ---------------------------------------------------------------------------------------------
# Carrying, endings, and what blocks a move
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", WORLDS)
def test_results_about_pair_changes_are_counted_by_their_cause(cases, runs, name) -> None:
    """Every result sentence about a pair change has a cause the history records for its step
    (the event's own effect, a carried change, or an automatic ending of a scope or a link),
    found in the scene's record; the statistics count the sentences by cause, and the counts
    sum to the sentences."""
    corpus = runs(name, **MANY)
    truth, world = corpus.planner.truth, cases(name).world
    scenes = scenes_json(corpus)
    causes: Counter = Counter()
    for document in corpus.documents:
        for sentence in document.sentences:
            proposition = sentence.proposition
            predicate = proposition.predicate
            if sentence.section != RESULT or predicate.kind != PAIR_STATE:
                continue
            assert proposition.level == CHANGE
            time = int(proposition.time.split(".")[1])
            cause = truth.pair_change_cause(
                proposition.scene, time, predicate.label, proposition.subject, predicate.patient
            )
            assert cause in ("own", "carried", "scope", "link"), sentence.label
            causes[cause] += 1
            # the change is in the scene's record, with that cause, in the sentence's step
            step = next(s for s in scenes[proposition.scene]["steps"] if s["step"] == time)
            recorded = [
                c
                for event in step["events"]
                for c in event["changes"]
                if "pair" in c
                and c["pair"] == predicate.label
                and {c["first"], c["second"]} == {proposition.subject, predicate.patient}
            ]
            assert recorded, sentence.label
            assert any((c.get("cause") or "own") == cause for c in recorded)
            if cause == "carried":
                assert any(c.get("carrier") for c in recorded if c.get("cause") == "carried")
                assert not world.symmetric(predicate.label)
    counted = corpus.stats["states"]["result_pair_changes_by_cause"]
    assert set(counted) == {"own", "carried", "scope", "link", "unrecorded"}
    assert counted["unrecorded"] == 0
    assert {k: v for k, v in counted.items() if v} == dict(causes)


@pytest.mark.parametrize("name", WORLDS)
def test_blocked_moves_name_what_blocks_them(cases, runs, name) -> None:
    """Every blocked sentence that denies a move names at least one reason among the
    precondition literals that fail (adjacency, a carrier, a link, the compiled move literal,
    a profile's literal, another pair literal, or a fluent); the binding is illegal by the
    independent oracle; and the statistics count the sentences and the reasons."""
    case = cases(name)
    corpus = runs(name, **MANY)
    truth, world = corpus.planner.truth, case.world
    oracle = case.oracle(**MANY)
    scenes = scenes_json(corpus)
    reasons: Counter = Counter()
    negatives = 0
    for document in corpus.documents:
        for sentence in document.sentences:
            proposition = sentence.proposition
            predicate = proposition.predicate
            if (
                sentence.section != BLOCKED
                or predicate.kind != PLACE_EVENT
                or world.place_event_kind(predicate.label) != "move"
                or proposition.polarity
            ):
                continue
            negatives += 1
            time = int(proposition.time.split(".")[1])
            found = truth.blocking_reasons(
                proposition.scene, time, predicate.label, proposition.subject, predicate.patient
            )
            assert found and set(found) <= set(BLOCKING_REASONS), sentence.label
            assert found == tuple(sorted(found))
            assert not oracle.legal_at(
                scenes[proposition.scene],
                time,
                predicate.label,
                proposition.subject,
                predicate.patient,
            )
            for reason in found:
                reasons[reason] += 1
            if "adjacency" in found and len(found) == 1:
                # the one failing literal reads the adjacency: the agent's place and the
                # target are not neighbors, or the move's direction is wrong
                fluent = world.location_fluents[0]
                here = truth.place_at(proposition.scene, time, proposition.subject, fluent)
                assert here != predicate.patient
    states = corpus.stats["states"]
    assert states["blocked_move_negative_sentences"] == negatives
    assert states["blocked_moves_by_reason"] == {r: reasons[r] for r in BLOCKING_REASONS}
    # a legal binding has no reason
    scene = corpus.planner.scenes[0]
    for event in truth.events_of(scene.label)[:5]:
        found = truth.blocking_reasons(
            scene.label, event.step, event.type, event.agent, event.patient
        )
        assert found == ()


def test_the_precondition_literal_values_are_what_the_legality_check_ands(cases, runs) -> None:
    """The per-literal values the statistics read (stage d9a) AND to the runtime's
    precondition check, for every event type and every binding of a scene's participants at
    its first time point."""
    case = cases("tiny")
    corpus = runs("tiny")
    corpus_truth = corpus.planner.truth
    scene = corpus.planner.scenes[0]
    definition = case.world.definition
    state = corpus_truth.states_of(scene.label)[0]
    participants = np.array([corpus_truth.instance_index[p] for p in scene.participants])
    for label in case.world.binary_leaves + case.world.unary:
        record = definition.event_type(label)
        if record.place:
            continue
        roles = len(record.roles)
        bindings = np.array(list(itertools.permutations(participants, roles)), dtype=np.intp)
        if not len(bindings):
            continue
        values = precondition_literal_values(definition, state, record, bindings)
        assert len(values) == len(record.precondition)
        expected = _precondition_holds(definition, state, record, bindings)
        assert np.array_equal(
            np.logical_and.reduce(values, axis=0) if values else expected, expected
        )


# ---------------------------------------------------------------------------------------------
# Test sets
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", COMPUTED_WORLDS)
def test_computed_items_of_the_state_sets(cases, runs, name) -> None:
    """The state sets hold computed items: the true item true and the false item false by the
    independent oracle; a predicate swap gives another computed fact toward the same sort of
    second argument; an object swap keeps the sort; a role swap applies to a fact between
    entities that is not symmetric alone; the statistics count the items as ``computed``."""
    case = cases(name)
    corpus = runs(name, **MANY)
    world = case.world
    oracle = case.oracle(**MANY)
    scenes = scenes_json(corpus)
    found: Counter = Counter()
    for test_set in corpus.test_sets:
        if test_set.level != STATE:
            continue
        for true, false in test_set.pairs:
            a, b = true.proposition, false.proposition
            if a.predicate.kind != COMPUTED_STATE:
                assert item_kind(world, a) != "computed"
                continue
            found[test_set.change] += 1
            assert item_kind(world, a) == "computed"
            assert b.predicate.kind == COMPUTED_STATE
            scene = scenes[a.scene]
            assert oracle.truth(true.input["logical_form"], scene) is True
            assert oracle.truth(false.input["logical_form"], scene) is False
            sort = world.signature(a.predicate.label)[1]
            assert world.signature(b.predicate.label)[1] == sort
            assert world.is_place(str(b.predicate.patient)) == (sort == PLACE_SORT)
            if test_set.change == "role":
                assert sort != PLACE_SORT and not world.symmetric(a.predicate.label)
                assert (b.subject, b.predicate.patient) == (a.predicate.patient, a.subject)
            assert "frame" not in true.meta and "frame" not in false.meta
        counted = test_set.stats(world)["pairs_by_item_kind"]
        assert counted["computed"] == sum(
            true.proposition.predicate.kind == COMPUTED_STATE for true, _ in test_set.pairs
        )
    assert sum(found.values()) > 0, "no computed item"


@pytest.mark.parametrize("name", WORLDS)
def test_every_state_item_marks_whether_its_subject_was_carried(cases, runs, name) -> None:
    """Every item of a state set carries ``carried``: whether some event of an earlier step of
    its scene recorded a carried change of its subject, read again from the scene's record; the
    statistics count the items."""
    corpus = runs(name, **MANY)
    scenes = scenes_json(corpus)
    marked: Counter = Counter()
    for test_set in corpus.test_sets:
        if test_set.level != STATE:
            continue
        for item in test_set.items:
            assert isinstance(item.meta["carried"], bool)
            form = item.input["logical_form"]
            time = int(form["time"].split(".")[1])
            expected = any(
                c.get("cause") == "carried" and c["first"] == form["subject"]["instance"]
                for step in scenes[form["scene"]]["steps"]
                if step["step"] < time
                for event in step["events"]
                for c in event["changes"]
            )
            assert item.meta["carried"] == expected
            marked[expected] += 1
        assert test_set.stats(corpus.planner.world)["items_carried"] == sum(
            item.meta["carried"] for item in test_set.items
        )
    for test_set in corpus.test_sets:
        if test_set.level != STATE:
            assert all("carried" not in item.meta for item in test_set.items)
    assert marked[False] > 0


@pytest.mark.parametrize("name", FRAME_WORLDS)
def test_the_paraphrase_sets(cases, runs, name) -> None:
    """The ``paraphrase`` change (WM.189): the true item restates a pair state that its document
    stated in an initial-state sentence, in the other frame than the document's, on a pair
    fluent between entities with a backward word that is not symmetric; the false item is the
    role swap said in that same frame, so that both items use one word; the true item is true
    and the false item false by the independent oracle; and the metadata names the document's
    sentence and its frame."""
    case = cases(name)
    # the default world states a pair fluent with a backward word rarely: its long run, as the
    # frame tests of stage d8b read it
    settings = LONG_SETTINGS if name == "default" else MANY
    corpus = runs(name, LONG_RUN if name == "default" else None, **settings)
    facts, world = corpus.planner.facts, case.world
    oracle = case.oracle(**settings)
    scenes = scenes_json(corpus)
    documents = {d.label: d for d in corpus.documents}
    sets = {s.name: s for s in corpus.test_sets}
    found = 0
    for set_name in ("state_paraphrase_changed", "state_paraphrase_unchanged"):
        test_set = sets[set_name]
        assert test_set.change == PARAPHRASE and test_set.level == STATE
        for true, false in test_set.pairs:
            found += 1
            a, b = true.proposition, false.proposition
            label = a.predicate.label
            assert a.predicate.kind == b.predicate.kind == PAIR_STATE and b.predicate.label == label
            assert label in facts.backward_prepositions and not world.symmetric(label)
            assert (b.subject, b.predicate.patient) == (a.predicate.patient, a.subject)
            document = documents[true.input["document"]]
            stated = next(s for s in document.sentences if s.label == true.meta["paraphrase_of"])
            assert stated.section == INITIAL_STATE and stated.proposition == a
            # the item is about the sentence's own time point, not the scene's final one
            assert true.input["logical_form"]["time"] == a.time == stated.proposition.time
            assert false.input["logical_form"]["time"] == a.time
            assert stated.frame == true.meta["document_frame"] in (FORWARD, BACKWARD)
            other = BACKWARD if stated.frame == FORWARD else FORWARD
            word = backward_concept(label) if other == BACKWARD else label
            for item in (true, false):
                assert item.meta["frame"] == other
                assert item.meta["paraphrase_of"] == stated.label
                assert item.meta["document_frame"] == stated.frame
                tokens = item.input["conceptual"].split()
                assert word in tokens
                assert (backward_concept(label) if other == FORWARD else label) not in tokens
            assert true.meta["seen"] is True
            assert true.meta["changed"] is (set_name == "state_paraphrase_changed") or (
                set_name == "state_paraphrase_changed" and false.meta["changed"]
            )
            scene = scenes[a.scene]
            assert oracle.truth(true.input["logical_form"], scene) is True
            assert oracle.truth(false.input["logical_form"], scene) is False
            # the logical forms are the forward facts, whatever the frame
            assert true.input["logical_form"]["subject"]["instance"] == a.subject
            assert false.input["logical_form"]["subject"]["instance"] == b.subject
    if not found and name == "default":
        pytest.skip("the default run states no pair fluent with a backward word initially")
    assert found, "no paraphrase item"
    # no other set carries the paraphrase metadata
    for test_set in corpus.test_sets:
        if test_set.change != PARAPHRASE:
            assert all("paraphrase_of" not in item.meta for item in test_set.items)


def test_the_paraphrase_set_is_a_setting(runs) -> None:
    """Without ``paraphrase`` among ``test_sets.changes`` the run has no paraphrase set."""
    changes = ["predicate", "subject", "role", "object", "frame"]
    corpus = runs("tiny_carry", test_sets={"size": 30, "changes": changes})
    assert not any(s.change == PARAPHRASE for s in corpus.test_sets)
    assert {s.change for s in corpus.test_sets} == set(changes)


# ---------------------------------------------------------------------------------------------
# The computed changes a result can state
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", COMPUTED_WORLDS)
def test_a_computed_change_follows_a_recorded_pair_change_of_its_fact(cases, runs, name) -> None:
    """Every computed change of a run is made by the event it follows: that event's record has a
    pair change on the fact's pair fluent at one of the change's arguments (the first of a
    ``VIA`` fact, the second of a ``VIAOF`` fact, either of a ``PARTNERS`` fact or on a
    symmetric pair fluent), and the fact's value differs between the two time points."""
    case = cases(name)
    corpus = runs(name, **MANY)
    truth, world = corpus.planner.truth, case.world
    definition = world.definition
    scenes = scenes_json(corpus)
    for _, sentence in computed_sentences(corpus):
        proposition = sentence.proposition
        if proposition.level != CHANGE:
            continue
        predicate = proposition.predicate
        label, first, second = predicate.label, proposition.subject, predicate.patient
        time = int(proposition.time.split(".")[1])
        fact = definition.computed_fact(label)
        before = truth.pair_holds_at(proposition.scene, time, label, first, second)
        after = truth.pair_holds_at(proposition.scene, time + 1, label, first, second)
        assert before != after and after == proposition.polarity
        caused_by = proposition.grounding["caused_by"]
        step = next(s for s in scenes[proposition.scene]["steps"] if s["step"] == time)
        event = next(e for e in step["events"] if e["label"] == caused_by)
        touched = {
            c["first"] for c in event["changes"] if "pair" in c and c["pair"] == fact.pair_fluent
        } | {
            c["second"]
            for c in event["changes"]
            if "pair" in c
            and c["pair"] == fact.pair_fluent
            and (fact.form == PARTNERS_RELATED or world.symmetric(fact.pair_fluent))
        }
        if fact.direction == "backward":
            touched |= {
                c["second"]
                for c in event["changes"]
                if "pair" in c and c["pair"] == fact.pair_fluent
            }
        assert first in touched or (fact.form == PARTNERS_RELATED and second in touched)


# ---------------------------------------------------------------------------------------------
# The follow-up: Jon's rulings WM.191 to WM.198 on the stage's open questions
# ---------------------------------------------------------------------------------------------

CARRIED_SETTINGS = {**MANY, "documents": {**MANY["documents"], "carried_result_rate": 1.0}}
"""Every move whose record holds a carried change or an ending states one of them (WM.191)."""
CARRYING_WORLDS = (
    "tiny_carry",
    "tiny_link_ending",
    pytest.param("default", marks=pytest.mark.slow),
)
"""The worlds whose moves record changes for others: the carry example's world (carried changes
and endings by a scope), the link ending example's world (endings by a link), and the default
world (its attachment is carried always and scoped)."""
OTHER_CAUSES = ("carried", "scope", "link")


@pytest.mark.parametrize("name", CARRYING_WORLDS)
def test_the_carried_result_rate_states_the_moves_changes_for_others(cases, runs, name) -> None:
    """``documents.carried_result_rate`` (WM.191): at the rate 1, every sentence that reports a
    move whose record holds a carried change or an ending that the language can say is
    followed, before the next event sentence and while the document has room, by a result
    sentence stating one of those, and no ordinary result of that move; every such sentence is
    true by the independent oracle and is caused by the move; the statistics count them by
    cause."""
    case = cases(name)
    # the default world's carried changes are rare (about 1.6 per hundred moves in its
    # statistics episodes): its long run of situational documents, shared with the frame sets'
    # test, which states every carried change (``carried_result_rate`` 1)
    settings = LONG_SITUATIONAL if name == "default" else CARRIED_SETTINGS
    corpus = runs(name, LONG_RUN if name == "default" else None, **settings)
    truth, world = corpus.planner.truth, case.world
    oracle = case.oracle(**settings)
    scenes = scenes_json(corpus)
    pair_named = set(corpus.planner.facts.pair_prepositions)
    stated: Counter = Counter()
    checked_moves = 0
    for document in corpus.documents:
        if not document.scenes:
            continue
        histories = {scene.label: scene for scene in document.scenes}
        sentences = list(document.sentences)
        for index, sentence in enumerate(sentences):
            event_label = sentence.proposition.event
            if event_label is None or sentence.section != "event":
                continue
            scene = histories[sentence.proposition.scene]
            event = next(e for e in truth.events_of(scene.label) if e.label == event_label)
            if not event.place or world.place_event_kind(event.type) != "move":
                continue
            record = next(e for step in scene.steps for e in step.events if e.label == event_label)
            sayable = [
                c
                for c in record.changes
                if c.pair and c.cause in OTHER_CAUSES and c.pair_fluent in pair_named
            ]
            if not sayable:
                continue
            # the sentences of the move, up to the next event sentence
            block = []
            for later in sentences[index + 1 :]:
                if later.section == "event":
                    break
                block.append(later)
            results = [b for b in block if b.section == RESULT]
            if not results:
                # the document ran out of room, or no second argument has a noun
                assert block == [] or len(document.sentences) == len(sentences)
                continue
            checked_moves += 1
            assert len(results) == 1, sentence.label
            result = results[0]
            p = result.proposition
            assert p.level == CHANGE and p.predicate.kind == PAIR_STATE
            time = int(p.time.split(".")[1])
            cause = truth.pair_change_cause(
                p.scene, time, p.predicate.label, p.subject, p.predicate.patient
            )
            assert cause in OTHER_CAUSES, result.label
            assert p.grounding is not None and p.grounding["caused_by"] == event_label
            assert oracle.truth(result.logical_form, scenes[p.scene]) is True
            stated[cause] += 1
    assert checked_moves > 0, "no move with a change for others was reported"
    counted = corpus.stats["states"]["result_pair_changes_by_cause"]
    assert all(counted[cause] >= stated[cause] for cause in OTHER_CAUSES), (counted, stated)
    expected = {"tiny_carry": "carried", "tiny_link_ending": "link", "default": "carried"}[name]
    assert stated[expected] > 0, stated


def test_an_ending_by_a_link_is_a_moves_result_in_the_link_ending_world(cases, runs) -> None:
    """The link ending example's world (``tiny_link_ending.yaml``, WM.198): its one pair fluent
    between entities is included in ``PARTNERS.PAIRFL.2.PLACERELATION.ADJACENT``, a computed
    fact over the location fluent, so every move carries an automatic ending of it with the
    origin ``link``, the add of the pair carries the fact's literal with that origin, the
    histories record the ended pairs with the cause ``link``, and the corpus states them as
    result sentences, true by the independent oracle and counted under ``link``: the one
    sentence type of stage d9a that no shipped world makes."""
    case = cases("tiny_link_ending")
    world = case.world
    definition = world.definition
    links = [s for s in definition.record["symbols"] if s.get("kind") == "link"]
    assert [(k["link"], k["first"], k["second"]) for k in links] == [
        ("inclusion", "PAIRFL.1", "PARTNERS.PAIRFL.2.PLACERELATION.ADJACENT")
    ]
    moves = [et for et in definition.event_types if world.place_event_kind(et.label) == "move"]
    assert moves
    for et in moves:
        endings = [e for e in et.effects if e.ending]
        assert [(e.role, e.fluent, e.origin) for e in endings] == [("agent", "PAIRFL.1", "link")]
    adding = definition.event_type("EVENTTYPE2.1.1")
    assert any(isinstance(lit, PairLiteral) and lit.origin == "link" for lit in adding.precondition)
    corpus = runs("tiny_link_ending", **CARRIED_SETTINGS)
    truth = corpus.planner.truth
    oracle = case.oracle(**CARRIED_SETTINGS)
    scenes = scenes_json(corpus)
    recorded = Counter(
        c.get("cause") or "own"
        for scene in scenes.values()
        for step in scene["steps"]
        for event in step["events"]
        for c in event["changes"]
        if "pair" in c
    )
    assert recorded["link"] > 0 and recorded["scope"] == 0 and recorded["carried"] == 0
    found = 0
    for document in corpus.documents:
        for sentence in document.sentences:
            p = sentence.proposition
            if sentence.section != RESULT or p.predicate.kind != PAIR_STATE:
                continue
            time = int(p.time.split(".")[1])
            cause = truth.pair_change_cause(
                p.scene, time, p.predicate.label, p.subject, p.predicate.patient
            )
            if cause != "link":
                continue
            found += 1
            assert p.predicate.label == "PAIRFL.1" and not p.polarity
            assert p.grounding is not None
            mover = next(e for e in truth.events_of(p.scene) if e.label == p.grounding["caused_by"])
            assert mover.place and world.place_event_kind(mover.type) == "move"
            assert oracle.truth(sentence.logical_form, scenes[p.scene]) is True
    assert found > 0, "no result sentence states an ending by a link"
    assert corpus.stats["states"]["result_pair_changes_by_cause"]["link"] == found


@pytest.mark.parametrize("name", WORLDS + ("tiny_assembly", "tiny_link_ending", "tiny_links"))
def test_no_move_carries_a_link_or_scope_literal(cases, name) -> None:
    """No move of any world has a precondition literal of the origin ``link`` or ``scope``
    (WM.198): the links compile their literals onto the adds of pair fluents between entities,
    and a move adds a location. So a move is never blocked by a link, and ``link`` is not among
    the reasons the blocked moves are counted by; the origins a move's literals do have are
    among the reasons."""
    world = cases(name).world
    origins: Counter = Counter()
    moves = 0
    for et in world.definition.event_types:
        if world.place_event_kind(et.label) != "move":
            continue
        moves += 1
        for lit in et.precondition:
            origin = lit.origin if isinstance(lit, PairLiteral) else "fluent"
            origins[origin] += 1
            assert origin not in ("link", "scope"), (et.label, lit)
    assert moves > 0
    assert "link" not in BLOCKING_REASONS
    mapped = {
        "adjacent": "adjacency",
        "vertical": "adjacency",
        "carry": "carrier",
        "move": "move",
        "profile": "profile",
        "acyclic": "profile",
        None: "pair",
        "fluent": "fluent",
    }
    assert all(mapped.get(origin, "pair") in BLOCKING_REASONS for origin in origins)


def weighted(weight: float) -> dict:
    """The settings of ``MANY`` with ``propositions.computed_state_weight`` at ``weight``."""
    return {**MANY, "propositions": {**MANY["propositions"], "computed_state_weight": weight}}


def test_the_computed_state_weight(cases, runs) -> None:
    """``propositions.computed_state_weight`` (WM.197): the draw gives each computed fact the
    weight relative to an ordinary candidate's 1, measured on a seeded stream against the
    configured probability with a sampling margin; at the weight 1 the draw is the uniform draw
    of stage d9a; at 0 no sentence states a computed fact while the state sets keep their
    computed items; and at a weight well above 1 the tiny corpus states computed facts in a
    larger share of its initial states than at 1."""
    corpus = runs("tiny", **MANY)
    draws = 4000
    for weight, candidates, groups in ((3.0, 3, 1), (0.5, 3, 2), (1.0, 2, 2)):
        planner = runs("tiny", **weighted(weight)).planner
        assert planner.config.propositions.computed_state_weight == weight
        rng = np.random.default_rng(7)
        picked = sum(
            planner._candidate_index(rng, candidates, groups) >= candidates for _ in range(draws)
        )
        expected = weight * groups / (candidates + weight * groups)
        margin = 4 * (expected * (1 - expected) / draws) ** 0.5
        assert abs(picked / draws - expected) < margin, (weight, picked / draws, expected)
        if weight == 1.0:
            rng = np.random.default_rng(7)
            uniform = [int(rng.integers(candidates + groups)) for _ in range(20)]
            rng = np.random.default_rng(7)
            assert [planner._candidate_index(rng, candidates, groups) for _ in range(20)] == uniform
    off = runs("tiny", **weighted(0))
    assert not computed_sentences(off)
    assert any(
        item_kind(off.planner.world, true.proposition) == "computed"
        for test_set in off.test_sets
        if test_set.level == STATE
        for true, _ in test_set.pairs
    )
    heavy = runs("tiny", **weighted(20))

    def share(run) -> float:
        states = run.stats["states"]
        return states["computed_state_sentences"] / states["initial_state_sentences"]

    assert share(heavy) > share(corpus) > 0


@pytest.mark.parametrize(
    "name", ("tiny", "tiny_carry", pytest.param("default", marks=pytest.mark.slow))
)
def test_the_paraphrase_unseen_sets(cases, runs, name) -> None:
    """The ``paraphrase_unseen`` change (WM.192): the true item is a pair state on a pair
    fluent between entities with a backward word that is not symmetric, which holds at the
    scene's final time point and which the document did not state in any sentence, in either
    frame, at any time point, as a state or as a change; it is said in the backward frame
    against the role swap in that frame, so that both items use the backward word; the true
    item is true and the false item false by the independent oracle; the true item is unseen;
    and no item carries the metadata of the paraphrase sets."""
    case = cases(name)
    settings = LONG_SETTINGS if name == "default" else MANY
    corpus = runs(name, LONG_RUN if name == "default" else None, **settings)
    facts, world = corpus.planner.facts, case.world
    oracle = case.oracle(**settings)
    scenes = scenes_json(corpus)
    documents = {d.label: d for d in corpus.documents}
    sets = {s.name: s for s in corpus.test_sets}
    found = 0
    for set_name in ("state_paraphrase_unseen_changed", "state_paraphrase_unseen_unchanged"):
        test_set = sets[set_name]
        assert test_set.change == PARAPHRASE_UNSEEN and test_set.level == STATE
        for true, false in test_set.pairs:
            found += 1
            a, b = true.proposition, false.proposition
            label = a.predicate.label
            assert a.predicate.kind == b.predicate.kind == PAIR_STATE and b.predicate.label == label
            assert label in facts.backward_prepositions and not world.symmetric(label)
            assert (b.subject, b.predicate.patient) == (a.predicate.patient, a.subject)
            document = documents[true.input["document"]]
            scene = document.scenes[0]
            assert a.time == b.time == scene.final
            for sentence in document.sentences:
                p = sentence.proposition
                assert not (
                    p.level in (STATE, CHANGE)
                    and p.polarity
                    and p.subject == a.subject
                    and p.predicate.kind == PAIR_STATE
                    and p.predicate.label == label
                    and p.predicate.patient == a.predicate.patient
                ), (sentence.label, true.input["conceptual"])
            for item in (true, false):
                assert item.meta["frame"] == BACKWARD
                assert "paraphrase_of" not in item.meta and "document_frame" not in item.meta
                tokens = item.input["conceptual"].split()
                assert backward_concept(label) in tokens and label not in tokens
            assert true.meta["seen"] is False
            assert oracle.truth(true.input["logical_form"], scenes[a.scene]) is True
            assert oracle.truth(false.input["logical_form"], scenes[a.scene]) is False
            assert true.input["logical_form"]["subject"]["instance"] == a.subject
    if not found and name == "default":
        pytest.skip("the default run has no unseen pair with a backward word at a final time point")
    assert found, "no unseen paraphrase item"


def test_the_paraphrase_unseen_set_is_a_setting(runs) -> None:
    """Without ``paraphrase_unseen`` among ``test_sets.changes`` the run has no such set."""
    changes = ["predicate", "subject", "role", "object", "frame", "paraphrase"]
    corpus = runs("tiny_carry", test_sets={"size": 30, "changes": changes})
    assert not any(s.change == PARAPHRASE_UNSEEN for s in corpus.test_sets)
    assert {s.change for s in corpus.test_sets} == set(changes)
