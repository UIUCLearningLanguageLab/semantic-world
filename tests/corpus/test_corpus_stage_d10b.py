"""Stage d10b of phase (d): the arrangement nouns in the corpus, and Jon's rulings on stage
d10a's open questions (WM.207 to WM.214).

The fixed test with count thresholds held as given (WM.208); the mention preference order
by keyed ranks (WM.210); the rule term whose every literal is skipped (WM.212); the raw bits
of the free part properties read by the oracle from the taxonomy's own table (WM.214); and
the arrangement sentences: "the stick was a spear" and "the stick became a spear", at the
instance level, judged by the oracle.
"""

from __future__ import annotations

import dataclasses
import itertools
from collections import Counter
from pathlib import Path

import pytest
from test_corpus_pairs_places import scenes_json
from test_corpus_stage_d8b import ADPOSITIONS, CLAUSE_ORDERS, round_trip, word_order

from semantic_world.corpus import (
    Streams,
    interpret,
    parse_propositional,
    proposition_of,
    propositional,
)
from semantic_world.corpus.facts import SKIP_EMPTY_RESTRICTION
from semantic_world.corpus.grammar import (
    CLASS_NP,
    INSTANCE_NP,
    GrammarError,
    NounPhrase,
    Predication,
    SentencePlan,
    check_plan,
)
from semantic_world.corpus.lexicon import arrangement_noun
from semantic_world.corpus.mentions import MentionRules, ranked_attributes
from semantic_world.corpus.planner import INITIAL_STATE, RESULT
from semantic_world.corpus.propositions import (
    ARRANGEMENT,
    AT_LEAST,
    AT_MOST,
    CHANGE,
    EXACT,
    HAS,
    IS,
    STATE,
    STATE_KIND,
    THING,
    CategoryTerm,
    Count,
    Literal,
    Predicate,
    Proposition,
    _restriction_keys,
)
from semantic_world.corpus.testsets import item_kind
from semantic_world.corpus.world import EXACT as EXACT_TEST
from semantic_world.corpus.world import LOCAL as LOCAL_TEST
from semantic_world.figures import (
    CORPUS_ARRANGEMENTS_OFF,
    CORPUS_ARRANGEMENTS_OFF_SETTINGS,
    SNAPSHOT_FILE,
    corpus_hash_settings_off,
    load_snapshot,
)
from semantic_world.taxonomy.rules import CONE_ENUMERATION_LIMIT

WORLDS = ("tiny", pytest.param("default", marks=pytest.mark.slow))
ARRANGEMENT_WORLDS = (
    "tiny_arrangement",
    "tiny_assembly",
    pytest.param("default", marks=pytest.mark.slow),
)
"""The worlds with an arrangement fact that has a noun: the arrangement example's world, whose
fact comes to hold in the episodes (WM.198); the assembly example's world, whose fact starts true
for a few hosts and is only ever lost; and the default world, whose one fact never holds in its
scenes, so that its corpus states it negatively alone."""
MANY_STATES = {
    "documents": {"initial_state_rate": 0.6, "result_rate": 0.9, "blocked_rate": 0.5},
    "test_sets": {"size": 60},
}
"""Many initial-state and result sentences, and larger state sets, so that the arrangement
nouns are seen in the documents and among the items."""
ARRANGEMENT_COUNTS = {"tiny_arrangement": 200, "tiny_assembly": 300, "default": 300}
"""The documents of the runs on the arrangement worlds: the assembly example's fact starts true
for a few hosts and is lost within a few steps, so its sentences are rare."""


# ---------------------------------------------------------------------------------------------
# The fixed test with count thresholds held as given (WM.208)
# ---------------------------------------------------------------------------------------------


def _count_restrictions(facts):
    """Every restriction of one count literal: each counted part, each number, exact, at
    least, and at most."""
    for label in facts.counts:
        for number in range(1, facts.world.largest_count + 1):
            for operator in (EXACT, AT_LEAST, AT_MOST):
                yield (Literal(label, True, Count(operator, number)),)


@pytest.mark.parametrize("name", WORLDS)
def test_the_local_fixed_test_agrees_with_the_exact_test_counts_included(cases, name) -> None:
    """On every category, every count restriction, and every determined feature whose cone is
    small enough to enumerate, the corpus's local test (the cone limit -1) agrees with the
    exact test, counts included (WM.208): where the local test fixes a value, the exact test
    fixes the same value. The local test may leave open what the exact test fixes. A
    restriction that no member satisfies is left out, since the exact test's answer for it is
    "open" (nothing is said of an empty subject) while the local test still reads the
    category's held bits. At least one count restriction fixes a feature that the plain
    category leaves open, so that the held thresholds are read."""
    case = cases(name)
    facts = case.facts()
    world = case.world
    oracle = case.oracle()
    assert facts.counts
    targets = [
        label
        for kind in ("IS", "HAS", "CAN")
        for label in facts.world.features.get(kind, ())
        if label not in world.free
    ] + list(facts.part_properties)
    assert targets
    disagreements: list[tuple] = []
    changed_by_count = 0
    compared = 0
    for category in (*facts.categories, THING):
        for restriction in itertools.chain([()], _count_restrictions(facts)):
            term = CategoryTerm(category, restriction)
            if restriction and not oracle.satisfiable(term.to_json()):
                continue
            keys = _restriction_keys(term)
            for feature in targets:
                exact, exact_test = world.fixed(category, keys, feature, CONE_ENUMERATION_LIMIT)
                if exact_test != EXACT_TEST:
                    continue
                local, local_test = world.fixed(category, keys, feature, -1)
                assert local is None or local_test == LOCAL_TEST
                compared += 1
                if local is not None and local != exact:
                    disagreements.append((category, restriction, feature, local, exact))
                if restriction:
                    plain, _ = world.fixed(category, (), feature, CONE_ENUMERATION_LIMIT)
                    changed_by_count += plain != exact
    assert compared > 0
    assert not disagreements, disagreements[:10]
    assert changed_by_count > 0, "no count restriction changed what is fixed"


# ---------------------------------------------------------------------------------------------
# The mention preference order by keyed ranks (WM.210)
# ---------------------------------------------------------------------------------------------


def test_every_attributes_place_in_the_preference_order_is_keyed_to_its_label(cases) -> None:
    """The order of the attributes that tell referents apart is a rank drawn once for each
    attribute, keyed to its label (WM.210, as WM.184 keyed the adjectives): the order of any
    subset of the attributes is the full order with the others left out, so that the part
    modifiers (or any attribute a setting adds) leave the order of the others as it was; the
    entities' and the places' orders are keyed apart; and the mention rules with the part
    modifiers on hold the order with them off, the part attributes taken out."""
    case = cases("tiny")
    config, facts = case.config(), case.facts()
    streams = Streams(config.seed)
    rules = MentionRules(config, facts, streams)
    full = rules.preference
    assert set(facts.part_properties) | set(facts.counts) <= set(full)
    for size in range(1, len(full)):
        for subset in (full[:size], full[-size:], full[::2][:size]):
            ordered = ranked_attributes(Streams(config.seed), "preference", tuple(sorted(subset)))
            assert ordered == tuple(a for a in full if a in subset), subset
    # the places' attributes are ranked under a name of their own
    place_full = rules.place_preference
    assert set(place_full) == set(facts.place_features[IS]) | set(facts.place_features[HAS]) | set(
        facts.place_scalars
    )
    assert place_full == ranked_attributes(
        Streams(config.seed), "place_preference", tuple(sorted(place_full))
    )
    config_off = case.config(mention={"part_modifiers": False})
    facts_off = case.facts(mention={"part_modifiers": False})
    off = MentionRules(config_off, facts_off, Streams(config_off.seed))
    parts = set(facts.part_properties) | set(facts.counts)
    assert tuple(a for a in full if a not in parts) == off.preference
    assert off.place_preference == place_full


# ---------------------------------------------------------------------------------------------
# A rule term whose every literal is skipped (WM.212)
# ---------------------------------------------------------------------------------------------


def test_a_rule_term_with_no_literal_makes_no_statement(cases) -> None:
    """A requirement that is always true gives a rule term with no literal and no count; such a
    term is not stated, since "things can use" restricts nothing (WM.212), and the report counts
    it under ``empty_restriction``. The assembly example's world has one: the file's event
    types require ``TRUE``."""
    case = cases("tiny_assembly")
    facts = case.facts()
    world = facts.world
    empty_terms = [t for t in world.rule_terms() if not t.literals and not t.counts]
    assert empty_terms, "the assembly example's world has a requirement that is always true"
    statements = facts.rule_statements()
    assert statements
    for statement in statements:
        assert isinstance(statement.subject, CategoryTerm)
        assert statement.subject.restriction, statement
    assert facts.rule_report["skipped"][SKIP_EMPTY_RESTRICTION] >= len(empty_terms)
    assert SKIP_EMPTY_RESTRICTION in facts.rule_report["skipped"]
    # the tiny world has no such term, and its report says so
    tiny = cases("tiny").facts()
    tiny.rule_statements()
    assert tiny.rule_report["skipped"][SKIP_EMPTY_RESTRICTION] == sum(
        not t.literals and not t.counts for t in tiny.world.rule_terms()
    )


# ---------------------------------------------------------------------------------------------
# The arrangement nouns
# ---------------------------------------------------------------------------------------------


def arrangement_sentences(corpus) -> list:
    return [
        (document, sentence)
        for document in corpus.documents
        for sentence in document.sentences
        if sentence.proposition.predicate.kind == ARRANGEMENT
    ]


def as_adjective(proposition: Proposition) -> Proposition:
    """The same fact said with the adjective: the proposition with the predicate kind
    ``state``, which the propositional rendering gives back for either wording."""
    return dataclasses.replace(
        proposition, predicate=dataclasses.replace(proposition.predicate, kind=STATE_KIND)
    )


def adjective_form(form: dict) -> dict:
    """A sentence's JSON logical form with the adjective's kind in place of the noun's."""
    return {**form, "predicate": {**form["predicate"], "kind": STATE_KIND}}


@pytest.mark.parametrize("name", ARRANGEMENT_WORLDS)
def test_arrangement_sentences_are_true_by_the_oracle(cases, runs, name) -> None:
    """Every sentence with an arrangement noun states an arrangement fact of an entity at a
    time point, as a state in an initial-state sentence or as a change in a result sentence,
    with the fact's noun as its word; its plan gives its proposition back; its logical form
    keeps the kind ``arrangement`` and is the fact's atom, the same propositional rendering as
    the adjective's, which parses back to the fact; it is true by the truth test and by the
    independent oracle; and the statistics count it. The arrangement example's world shows the
    headline sentence, "the stick became a spear" (WM.198)."""
    case = cases(name)
    corpus = runs(name, ARRANGEMENT_COUNTS[name], **MANY_STATES)
    facts, world = corpus.planner.facts, case.world
    oracle = case.oracle(**MANY_STATES)
    scenes = scenes_json(corpus)
    seen: Counter = Counter()
    assert facts.arrangement_facts and set(facts.arrangement_facts) <= set(world.arrangement_facts)
    for _, sentence in arrangement_sentences(corpus):
        proposition = sentence.proposition
        predicate = proposition.predicate
        assert predicate.label in facts.arrangement_facts
        assert predicate.patient is None and predicate.direction is None
        assert proposition.level in (STATE, CHANGE) and proposition.timed
        assert sentence.section == (INITIAL_STATE if proposition.level == STATE else RESULT)
        assert isinstance(proposition.subject, str) and not world.is_place(proposition.subject)
        assert sentence.plan.proposition() == proposition
        assert sentence.plan.predication.kind == ARRANGEMENT
        assert sentence.frame is None
        assert arrangement_noun(predicate.label) in sentence.sentence.conceptual.split()
        assert corpus.planner.truth.is_true(proposition)
        form = sentence.logical_form
        assert form["predicate"] == {"kind": ARRANGEMENT, "label": predicate.label}
        assert oracle.truth(form, scenes[proposition.scene]) is True, sentence.label
        # one fact, two wordings: the propositional rendering is the adjective's, and parses
        # back to the fact as a state of the fluent
        adjective = as_adjective(proposition)
        assert sentence.propositional == propositional(adjective_form(form))
        referents = {form["subject"]["referent"]: form["subject"]["instance"]}
        parsed = proposition_of(parse_propositional(sentence.propositional), world, referents)
        assert parsed == dataclasses.replace(adjective, grounding=None, id=None)
        if proposition.level == CHANGE:
            assert proposition.grounding is not None
            caused_by = proposition.grounding["caused_by"]
            assert caused_by is not None and caused_by.startswith(proposition.scene)
        seen[(proposition.level, proposition.polarity)] += 1
    states = corpus.stats["states"]
    assert states["arrangement_state_sentences"] == sum(
        n for (level, _), n in seen.items() if level == STATE
    )
    assert states["arrangement_change_sentences"] == sum(
        n for (level, _), n in seen.items() if level == CHANGE
    )
    assert sum(seen.values()) > 0, "no arrangement sentence in the run"
    if name == "tiny_arrangement":
        assert seen[(CHANGE, True)] > 0, "the stick never became a spear"
        assert seen[(STATE, True)] > 0


def test_arrangement_sentences_in_the_six_clause_orders(cases, runs) -> None:
    """Every kind of arrangement sentence of the arrangement example's run (a state and a
    change, positive and negative) realizes in all six clause orders with the adposition before
    and after its noun phrase, and ``interpret(tree)`` recovers its plan, with the kind
    ``arrangement``, and its proposition."""
    case = cases("tiny_arrangement")
    corpus = runs("tiny_arrangement", ARRANGEMENT_COUNTS["tiny_arrangement"], **MANY_STATES)
    plans = {}
    for _, sentence in arrangement_sentences(corpus):
        p = sentence.proposition
        plans.setdefault((p.level, p.polarity), sentence)
    assert (CHANGE, True) in plans and (STATE, True) in plans
    for (clause, adposition), sentence in itertools.product(
        itertools.product(CLAUSE_ORDERS, ADPOSITIONS), plans.values()
    ):
        plan, proposition = sentence.plan, sentence.proposition
        settings = {**MANY_STATES, **word_order(clause, adposition)}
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
        assert read.predication.kind == ARRANGEMENT
        assert arrangement_noun(proposition.predicate.label) in realized.conceptual.split()


def test_the_grammar_refuses_what_an_arrangement_noun_cannot_be(cases) -> None:
    """An arrangement noun is said of an instance at a time point, with the copula or become,
    about an arrangement fact, with no object; never of a category, never of another fluent,
    never timelessly."""
    case = cases("tiny_arrangement")
    facts, world = case.facts(), case.world
    fact = facts.arrangement_facts[0]
    other_fluent = next(f for f in facts.fluents if f not in world.arrangement_facts)
    entity, other = world.instances[0], world.instances[1]
    it = NounPhrase(INSTANCE_NP, entity)
    that = NounPhrase(INSTANCE_NP, other)
    category = NounPhrase(CLASS_NP, facts.categories[0], facts.categories[0])
    past = {"tense": "past", "time": "SCENE.1.TIME.1"}
    for plan in (
        SentencePlan(it, Predication(ARRANGEMENT, fact, True, **past)),
        SentencePlan(it, Predication(ARRANGEMENT, fact, False, **past)),
        SentencePlan(it, Predication(ARRANGEMENT, fact, True, become=True, **past)),
        SentencePlan(it, Predication(ARRANGEMENT, fact, False, become=True, **past)),
    ):
        check_plan(plan, world)
    bad = [
        ("takes no object", SentencePlan(it, Predication(ARRANGEMENT, fact, True, that, **past))),
        (
            "is not an arrangement fact",
            SentencePlan(it, Predication(ARRANGEMENT, other_fluent, True, **past)),
        ),
        ("time point", SentencePlan(it, Predication(ARRANGEMENT, fact, True))),
        (
            "time point",
            SentencePlan(category, Predication(ARRANGEMENT, fact, True, **past), quantifier="all"),
        ),
    ]
    for message, plan in bad:
        with pytest.raises(GrammarError, match=message):
            check_plan(plan, world)
    # the truth test refuses them too, and an arrangement noun of a fluent that is not one
    truth = facts.truth
    timeless = Proposition("instance", entity, Predicate(ARRANGEMENT, fact), True)
    assert not truth.evaluate(timeless).valid
    wrong = Proposition(
        STATE, entity, Predicate(ARRANGEMENT, other_fluent), True, scene="SCENE.1", time="TIME.1"
    )
    assert not truth.evaluate(wrong).valid


@pytest.mark.parametrize("name", ("tiny_arrangement", "tiny_assembly"))
def test_the_truth_test_and_the_oracle_agree_on_arrangement_predicates(cases, runs, name) -> None:
    """Over the scenes of a run, every arrangement predicate of every participant at every
    time point, as a state and as a change, positive and negative, is judged alike by the truth
    test and by the independent oracle, and a noun of a fluent that is not an arrangement fact
    is invalid to both."""
    case = cases(name)
    corpus = runs(name, ARRANGEMENT_COUNTS[name], **MANY_STATES)
    truth, world = corpus.planner.truth, case.world
    oracle = case.oracle(**MANY_STATES)
    scenes = scenes_json(corpus)
    facts = corpus.planner.facts
    other_fluent = next(f for f in facts.fluents if f not in world.arrangement_facts)
    checked = Counter()
    for scene in corpus.planner.scenes[:15]:
        record = scenes[scene.label]
        final = int(scene.final.split(".")[1])
        fluents = (*facts.arrangement_facts, other_fluent)
        for entity, fact, polarity, level in itertools.product(
            scene.participants, fluents, (True, False), (STATE, CHANGE)
        ):
            times = range(1, final + 1) if level == STATE else range(1, final)
            for time in times:
                proposition = Proposition(
                    level,
                    entity,
                    Predicate(ARRANGEMENT, fact),
                    polarity,
                    scene=scene.label,
                    time=f"TIME.{time}",
                    tense="past",
                )
                evaluation = truth.evaluate(proposition)
                expected = oracle.truth(proposition.to_json(), record)
                if fact == other_fluent:
                    assert not evaluation.valid and expected is None
                    continue
                assert evaluation.valid and expected is not None
                assert evaluation.true == expected, proposition.to_json()
                # the noun and the adjective are one fact: the same truth
                assert truth.evaluate(as_adjective(proposition)).true == evaluation.true
                checked[(level, evaluation.true)] += 1
    assert checked[(STATE, True)] > 0 and checked[(STATE, False)] > 0
    if name == "tiny_arrangement":
        assert checked[(CHANGE, True)] > 0


def test_arrangement_items_in_the_state_sets(cases, runs) -> None:
    """The state sets draw arrangement nouns among their true items (the arrangement example's
    world, where the fact holds of some participants at the final time point): each such item
    is of the kind ``arrangement``, true by the oracle, counted under ``pairs_by_item_kind``;
    the predicate change swaps the noun for another arrangement noun, so a world with one
    arrangement fact has no such pair."""
    case = cases("tiny_arrangement")
    corpus = runs("tiny_arrangement", ARRANGEMENT_COUNTS["tiny_arrangement"], **MANY_STATES)
    oracle = case.oracle(**MANY_STATES)
    scenes = scenes_json(corpus)
    world = case.world
    found = Counter()
    for test_set in corpus.test_sets:
        if test_set.level != STATE:
            continue
        record = corpus.stats["test_sets"][test_set.name]
        by_kind = Counter()
        for true, false in test_set.pairs:
            kind = item_kind(world, true.proposition)
            by_kind[kind] += 1
            for item in (true, false):
                if item.proposition.predicate.kind != ARRANGEMENT:
                    continue
                assert item_kind(world, item.proposition) == "arrangement"
                form = item.proposition.to_json()
                expected = oracle.truth(form, scenes[item.proposition.scene])
                assert expected == (item is true), form
                found[(test_set.change, item is true)] += 1
        assert record["pairs_by_item_kind"]["arrangement"] == by_kind["arrangement"]
    assert sum(found.values()) > 0, "no arrangement item in the state sets"
    assert not any(change == "predicate" for change, _ in found), (
        "one arrangement fact has no other noun to swap in"
    )


def test_with_the_switch_off_no_arrangement_noun_is_used(cases, runs) -> None:
    """``propositions.arrangement_statements: false`` draws no arrangement noun in a document
    or a test set, and the facts are stated with their adjectives alone."""
    corpus = runs(
        "tiny_arrangement",
        ARRANGEMENT_COUNTS["tiny_arrangement"],
        **MANY_STATES,
        **CORPUS_ARRANGEMENTS_OFF_SETTINGS,
    )
    assert not arrangement_sentences(corpus)
    assert corpus.planner.facts.arrangement_predicates() == []
    assert corpus.planner.facts.arrangement_facts, "the facts still know the nouns' facts"
    for test_set in corpus.test_sets:
        for item in test_set.items:
            assert item.proposition.predicate.kind != ARRANGEMENT
    states = corpus.stats["states"]
    assert states["arrangement_state_sentences"] == states["arrangement_change_sentences"] == 0
    # the adjective still states the fact
    fact = corpus.planner.facts.arrangement_facts[0]
    assert any(
        s.proposition.predicate.kind == STATE_KIND and s.proposition.predicate.label == fact
        for d in corpus.documents
        for s in d.sentences
    )


@pytest.mark.parametrize("name", WORLDS)
def test_the_corpus_with_the_arrangement_switch_off_is_the_corpus_of_before(
    name: str, tmp_path: Path
) -> None:
    """With the arrangement nouns off, the tiny and default corpora are the corpora of stage
    d10a with Jon's rulings WM.210 and WM.212 built, byte for byte (the snapshot's baseline
    ``corpus_arrangements_off``)."""
    baseline = load_snapshot(SNAPSHOT_FILE)["baselines"][CORPUS_ARRANGEMENTS_OFF][name]
    found = corpus_hash_settings_off(name, tmp_path, CORPUS_ARRANGEMENTS_OFF_SETTINGS)
    assert found == baseline["documents_sha256"]


def test_the_arrangement_switch_is_read(cases) -> None:
    case = cases("tiny")
    assert case.config().propositions.arrangement_statements
    config = case.config(**CORPUS_ARRANGEMENTS_OFF_SETTINGS)
    assert not config.propositions.arrangement_statements
    assert config.propositions.resolved()["arrangement_statements"] is False
