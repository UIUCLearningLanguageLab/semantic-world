"""Stage d10a of phase (d) (``docs/specs/WORLD_PHASE_D.md``, "Parts" and "The corpus"): the
parts in the corpus, Jon's rulings WM.86 to WM.91.

- Descriptions of a participant's part properties and counts ("the owl had long wings", "the dog
  had three legs"), drawn among the true facts as other descriptions are, and never a part
  property of a missing part.
- Part properties and exact counts as with-phrases that tell referents apart ("the owl with red
  wings", "the dog with three legs", "the dog with three long legs").
- Category facts about parts ("birds have long wings", "dogs have four legs"), with the fixed
  test deciding ``nec_all`` and the part presupposed, and rule statements that read parts
  ("things with long wings can fly", "things with at least two wings can fly").
- The shared part properties as topics of feature documents.
- The test sets ``class_part_property``, ``class_part_kind``, ``instance_part_property``, and
  ``instance_part_kind``, and the mark ``combination_seen`` on every item about a part.
- The switches ``propositions.part_descriptions``, ``part_class_facts``, and
  ``part_rule_statements`` and ``mention.part_modifiers``, under which the corpus is the corpus
  of stage d9b (the snapshot's baseline ``corpus_parts_off``).

Every new sentence and item is judged by the corpus's truth test and by the independent oracle,
which re-reads ``definition.json`` and ``entities.csv``; every new logical form is recovered by
``interpret`` in the six clause orders and by the propositional rendering. The fast tier runs
the tiny world, whose entities have one rich kind of part at most, so that the kind-of-part
sets are empty there; the default world is in the slow tier.
"""

from __future__ import annotations

import itertools
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from test_corpus_stage_d8b import ADPOSITIONS, CLAUSE_ORDERS, round_trip, word_order
from test_corpus_truth import agree

from semantic_world.corpus import Streams, parse_propositional, proposition_of, propositional
from semantic_world.corpus.facts import SKIP_NEGATIVE_PART_PROPERTY, SKIP_PARTS
from semantic_world.corpus.grammar import (
    CLASS_NP,
    INSTANCE_NP,
    GrammarError,
    NounPhrase,
    Predication,
    SentencePlan,
    check_plan,
)
from semantic_world.corpus.logical import logical_form
from semantic_world.corpus.mentions import (
    MentionRules,
    Mentions,
    is_with_phrase,
    plan_for,
    redundant_part,
    with_phrase_count,
)
from semantic_world.corpus.propositions import (
    ALL,
    AT_LEAST,
    AT_MOST,
    CAN,
    CLASS,
    COUNT_KIND,
    COUNT_MARK,
    EXACT,
    HAS,
    INSTANCE,
    IS,
    MOST,
    NEC_ALL,
    NEC_NO,
    PART_KINDS,
    PART_PROPERTY_KIND,
    QUANTIFIERS,
    CategoryTerm,
    Count,
    Literal,
    Predicate,
    Proposition,
)
from semantic_world.corpus.testsets import (
    LAWLIKE,
    PART_KIND,
    PART_PROPERTY,
    PREDICATE,
    stated_combinations,
)
from semantic_world.corpus.world import THING, is_part_property, part_and_property, part_of_count
from semantic_world.figures import (
    CORPUS_PARTS_OFF,
    CORPUS_PARTS_OFF_SETTINGS,
    SNAPSHOT_FILE,
    corpus_hash_settings_off,
    load_snapshot,
)

WORLDS = ("tiny", pytest.param("default", marks=pytest.mark.slow))
PART_DOCUMENTS = {
    "documents": {
        "mix": {
            "encyclopedic_category": 0.35,
            "encyclopedic_feature": 0.25,
            "entity": 0.25,
            "situational": 0.15,
        },
        "instance_description_rate": 0.9,
    },
    "mention": {"modifier_rate": 0.8},
}
"""Many encyclopedic documents, descriptions, and modifiers, so that a run states the part
sentences of this stage."""
OFF = {
    "propositions": {
        "part_descriptions": False,
        "part_class_facts": False,
        "part_rule_statements": False,
    },
    "mention": {"part_modifiers": False},
}
PART_SETS = (
    "class_part_property",
    "class_part_kind",
    "instance_part_property",
    "instance_part_kind",
)


def form_of(proposition: Proposition) -> dict:
    return json.loads(json.dumps(proposition.to_json()))


def part_of(predicate: Predicate) -> str:
    if predicate.kind == COUNT_KIND:
        return part_of_count(predicate.label)
    return part_and_property(predicate.label)[0]


def part_literals(phrase: NounPhrase) -> list[Literal]:
    """The with-phrases of a noun phrase that name a part property or a count."""
    return [x for x in phrase.restriction if x.counted or is_part_property(x.feature)]


def merged(*settings: dict) -> dict:
    found: dict = {}
    for setting in settings:
        for key, value in setting.items():
            found[key] = {**found.get(key, {}), **value}
    return found


# ---------------------------------------------------------------------------------------------
# The truth of part predicates, against the oracle
# ---------------------------------------------------------------------------------------------


def part_grid(facts):
    """Class-level propositions with a part predicate: every category and the generic noun,
    unrestricted, and the first categories restricted by a part property, an exact count, at
    least, and at most, under every quantifier and polarity."""
    terms = [CategoryTerm(c) for c in (*facts.categories, THING)]
    for category in facts.categories[:3]:
        for feature in facts.part_properties[:2]:
            terms.append(CategoryTerm(category, (Literal(feature),)))
        for label in facts.counts[:2]:
            for count in (Count(EXACT, 2), Count(AT_LEAST, 2), Count(AT_MOST, 1)):
                terms.append(CategoryTerm(category, (Literal(label, True, count),)))
    for term in terms:
        for predicate in facts.part_predicates():
            for quantifier, polarity in itertools.product(QUANTIFIERS, (True, False)):
                yield Proposition(CLASS, term, predicate, polarity, quantifier)


def instance_part_grid(facts):
    for instance in facts.world.instances[:12]:
        for predicate in facts.part_predicates(instance):
            for polarity in (True, False):
                yield Proposition(INSTANCE, instance, predicate, polarity)


@pytest.mark.parametrize("name", WORLDS)
def test_part_predicates_agree_with_the_oracle(cases, name) -> None:
    """The truth test and the oracle judge every class-level and instance-level proposition
    with a part property or a count alike, the invalid ones included: a part property is said
    of a category whose part is fixed present, and of an instance that has the part; a count is
    said positively, of a category whose part is fixed present or an instance with the part; a
    restriction never negates a part property."""
    case = cases(name)
    facts = case.facts()
    assert facts.part_properties and facts.counts and facts.count_numbers
    valid = agree(case, {}, list(part_grid(facts)) + list(instance_part_grid(facts)))
    assert valid > 0
    truth, oracle = facts.truth, case.oracle()
    # a part property of a category whose part is not fixed present is invalid, whatever the
    # quantifier
    for category in (*facts.categories, THING):
        term = CategoryTerm(category)
        for feature in facts.part_properties:
            part = part_and_property(feature)[0]
            present = truth.fixed(term, part)[0] == 1
            evaluation = truth.evaluate(
                Proposition(CLASS, term, Predicate(PART_PROPERTY_KIND, feature), True, MOST)
            )
            assert evaluation.valid == present, (category, feature)
    # a negated part property in a restriction is invalid for both judges
    feature = facts.part_properties[0]
    term = CategoryTerm(facts.categories[0], (Literal(feature, False),))
    proposition = Proposition(CLASS, term, Predicate(IS, facts.features[IS][0]), True, MOST)
    assert not truth.evaluate(proposition).valid
    assert oracle.truth(form_of(proposition)) is None


@pytest.mark.parametrize("name", WORLDS)
def test_the_fixed_count_agrees_with_the_oracle(cases, name) -> None:
    """``Truth.fixed_count`` (whether every possible member of a term has exactly a number of
    parts of a kind) agrees with the oracle's recomputation from the taxonomy's typical counts
    and the exception rate, for every category, count, and number, unrestricted and under a
    count literal on another count. A restriction that no possible member satisfies says
    nothing: there the oracle answers None, and the corpus's test, which falls back to the
    taxonomy's local test when the cone is too large to enumerate, may answer from the
    category alone."""
    case = cases(name)
    facts, oracle = case.facts(), case.oracle()
    truth = facts.truth
    fixed_somewhere = 0
    for category in (*facts.categories, THING):
        for restriction in ((), (Literal(facts.counts[0], True, Count(AT_LEAST, 2)),)):
            term = CategoryTerm(category, restriction)
            if restriction and not oracle.satisfiable(term.to_json()):
                continue
            for label in facts.counts:
                for number in range(1, case.world.largest_count + 1):
                    found = truth.fixed_count(term, label, number)[0]
                    assert found == oracle.fixed_count(term.to_json(), label, number), (
                        category,
                        restriction,
                        label,
                        number,
                    )
                    fixed_somewhere += found == 1
    assert fixed_somewhere > 0


# ---------------------------------------------------------------------------------------------
# The sentences about parts
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", WORLDS)
def test_part_sentences_are_true_of_their_referents_features(cases, runs, name) -> None:
    """Every sentence whose predicate is a part property or a count is true by the oracle; a
    description states a part property or a count of a referent that has the part, with the
    value of the entities table; a category fact presupposes the part of every member of its
    subject set and takes a quantifier the fixed test allows; no sentence states a part property
    of a missing part."""
    case = cases(name)
    corpus = runs(name, 150, **PART_DOCUMENTS)
    oracle = case.oracle()
    seen: Counter = Counter()
    for document in corpus.documents:
        for sentence in document.sentences:
            proposition = sentence.proposition
            predicate = proposition.predicate
            if predicate.kind not in PART_KINDS:
                continue
            form = json.loads(json.dumps(sentence.logical_form))
            assert oracle.truth(form) is True, form
            part = part_of(predicate)
            seen[(proposition.level, predicate.kind)] += 1
            if proposition.level == INSTANCE:
                assert isinstance(proposition.subject, str)
                row = oracle.row[proposition.subject]
                assert oracle.column[part][row] == 1, "a part property of a missing part"
                if predicate.kind == COUNT_KIND:
                    assert predicate.count is not None and proposition.polarity
                    assert predicate.count.operator == EXACT
                    assert int(oracle.column[predicate.label][row]) == predicate.count.number
                else:
                    value = bool(oracle.gated_column(predicate.label)[row])
                    assert value == proposition.polarity
            else:
                assert proposition.level == CLASS and proposition.rule is None
                assert proposition.quantifier in QUANTIFIERS
                members = oracle.subject_set(form["subject"], None)
                assert members.any() and oracle.column[part][members].all()
                if proposition.quantifier in (NEC_ALL, NEC_NO):
                    assert proposition.grounding is not None and proposition.grounding["fixed"]
                if predicate.kind == COUNT_KIND:
                    assert proposition.polarity
    assert seen, "the run states no part sentence"
    assert seen[(INSTANCE, COUNT_KIND)] > 0 or seen[(INSTANCE, PART_PROPERTY_KIND)] > 0
    assert seen[(CLASS, COUNT_KIND)] > 0 or seen[(CLASS, PART_PROPERTY_KIND)] > 0
    if name == "default":
        # the default world has four part properties and counts on ten rich kinds of part, so
        # both kinds of description and the part property facts are seen in 150 documents; a
        # count fact needs a category whose typical count and exception agree, and is rarer
        assert seen[(INSTANCE, COUNT_KIND)] > 0 and seen[(INSTANCE, PART_PROPERTY_KIND)] > 0
        assert seen[(CLASS, PART_PROPERTY_KIND)] > 0
    stats = corpus.stats["parts"]
    assert stats["descriptions"] == {k: seen[(INSTANCE, k)] for k in PART_KINDS}
    assert stats["class_facts"] == {k: seen[(CLASS, k)] for k in PART_KINDS}


@pytest.mark.parametrize("name", WORLDS)
def test_with_phrases_with_a_part_property_or_a_count(cases, runs, name) -> None:
    """A with-phrase with an adjective or a number holds of its referent by the entities table
    (the part property gated by the part, the count exactly); no plain part literal stands
    beside a count or a property on the same kind of part; the count and the properties of one
    kind of part make one with-phrase, within the limit on with-phrases; a definite mention
    with such a with-phrase still picks out its referent among the participants; and a
    class-level subject's with-phrase is satisfied by some member."""
    case = cases(name)
    corpus = runs(name, 150, **PART_DOCUMENTS)
    world, rules, oracle = case.world, corpus.planner.rules, case.oracle()
    limit = corpus.config.mention.max_with_phrases
    kinds: Counter = Counter()
    for document in corpus.documents:
        cast = tuple(dict.fromkeys(p for scene in document.scenes for p in scene.participants))
        for sentence in document.sentences:
            for phrase in sentence.plan.noun_phrases():
                literals = part_literals(phrase)
                if not literals:
                    continue
                if phrase.kind == INSTANCE_NP:
                    # a rule statement's subject holds every literal of its term
                    assert with_phrase_count(phrase.restriction) <= limit
                for literal in phrase.restriction:
                    others = [x for x in phrase.restriction if x != literal]
                    assert not redundant_part(literal, others), phrase
                    if is_with_phrase(literal):
                        assert literal.positive or not (
                            literal.counted or is_part_property(literal.feature)
                        )
                if phrase.kind == INSTANCE_NP:
                    row = oracle.row[phrase.referent]
                    for literal in literals:
                        if literal.counted:
                            assert literal.count is not None
                            kinds[literal.count.operator] += 1
                            assert literal.count.holds(int(oracle.column[literal.feature][row]))
                        else:
                            kinds["property"] += 1
                            assert oracle.gated_column(literal.feature)[row] == 1
                    parts = {
                        x.part if x.counted else part_and_property(x.feature)[0] for x in literals
                    }
                    if len(parts) < len(literals):
                        kinds["both"] += 1
                    if phrase.determiner == "the" and phrase.noun is not None:
                        assert phrase.referent in rules.matches(phrase, cast)
                else:
                    assert phrase.kind == CLASS_NP and phrase.noun is not None
                    term = CategoryTerm(phrase.noun, phrase.restriction)
                    assert oracle.subject_set(term.to_json(), None).any()
    assert kinds["property"] > 0 and kinds[EXACT] > 0, kinds
    assert kinds[AT_LEAST] == kinds[AT_MOST] == 0  # a mention counts exactly
    stats = corpus.stats["parts"]["with_phrases"]
    assert stats["part_property"] > 0 and stats["exact_count"] > 0
    assert stats["both_on_one_part"] == kinds["both"]
    if name == "default":
        # a count beside a property of the same part, "with three long legs", comes from the
        # extra modifier drawn at the modifier rate, rarely in 150 documents: the draw itself
        # makes it, here over every entity's part properties
        mentions = Mentions(rules, cast=tuple(world.instances), modifiers=True)
        draw = np.random.default_rng(0)
        merged = 0
        for instance in world.instances:
            noun = rules.path(instance)[0]
            for feature in rules.facts.part_properties:
                if not rules.part_property_holds(rules.row(instance), feature):
                    continue
                for _ in range(3):
                    literals = mentions._modifier(draw, instance, noun, (Literal(feature),), ())
                    merged += len(literals) == 2 and literals[1].counted
        assert merged > 0
    # the mention rules' preference order with the part modifiers off is the order of before
    # the stage, with the part attributes taken out of the order with them on
    config_off = case.config(**{"mention": OFF["mention"]})
    facts_off = case.facts(**{"mention": OFF["mention"]})
    off = MentionRules(config_off, facts_off, Streams(config_off.seed))
    parts = set(rules.facts.part_properties) | set(rules.facts.counts)
    assert tuple(a for a in rules.preference if a not in parts) == off.preference
    assert parts <= set(rules.preference)
    assert world.part_properties  # the world has part properties to speak of


@pytest.mark.parametrize("name", WORLDS)
def test_rule_statements_reading_parts(cases, name) -> None:
    """The rule statements whose terms read a part property or a count threshold (WM.90): a
    term is stated when its part properties are positive, its words exist, some instance
    satisfies it, and the truth test confirms it; a count threshold ``k`` becomes "at least k",
    its absence "at most k - 1" (the threshold is at least 2); a term that needs a part property
    false is skipped with its own reason. Every statement is true by the oracle."""
    case = cases(name)
    facts, oracle = case.facts(), case.oracle()
    statements = {s.rule: s for s in facts.rule_statements()}
    report = facts.rule_report
    assert report["skipped"][SKIP_PARTS] == 0
    negative = stated = 0
    for term in case.world.rule_terms():
        if not term.reads_parts:
            continue
        key = (term.output, term.number)
        if any(not value and is_part_property(label) for label, value in term.literals):
            negative += 1
            assert key not in statements
            continue
        if key not in statements:
            continue
        statement = statements[key]
        stated += 1
        literals = list(statement.subject.restriction)
        for label, threshold, value in term.counts:
            # the taxonomy's thresholds leave out its smallest count, so k is at least 2 and
            # "without the part" never arises
            assert threshold >= 2
            if value:
                expected = Literal(label, True, Count(AT_LEAST, threshold))
            else:
                expected = Literal(label, True, Count(AT_MOST, threshold - 1))
            assert expected in literals
        for label, value in term.literals:
            assert Literal(label, value) in literals
            assert value or not is_part_property(label)
        assert statement.quantifier == NEC_ALL and statement.polarity
        assert oracle.truth(form_of(statement)) is True
    assert report["skipped"][SKIP_NEGATIVE_PART_PROPERTY] == negative
    if name == "default":
        assert stated > 0, "the default world states a rule that reads a part"


# ---------------------------------------------------------------------------------------------
# The grammar: the six clause orders, interpret, and the propositional rendering
# ---------------------------------------------------------------------------------------------


def part_plans(case) -> list[tuple[SentencePlan, Proposition]]:
    """Plans of every new sentence shape, made as the planner makes them, with their
    propositions: category facts and descriptions with a part property (both polarities) and a
    count, and subjects with a with-phrase holding an adjective, a number, or both."""
    facts, world = case.facts(), case.world
    feature = facts.part_properties[0]
    part = part_and_property(feature)[0]
    count_label = f"{COUNT_MARK}{part}"
    if count_label not in facts.counts:
        count_label = facts.counts[0]
    category = facts.categories[0]
    instance = world.instances[0]
    noun = facts.truth.paths[facts.truth.instance_index[instance]][0]
    plans = []
    propositions = [
        Proposition(
            CLASS, CategoryTerm(category), Predicate(PART_PROPERTY_KIND, feature), True, NEC_ALL
        ),
        Proposition(
            CLASS, CategoryTerm(category), Predicate(PART_PROPERTY_KIND, feature), False, MOST
        ),
        Proposition(
            CLASS,
            CategoryTerm(category),
            Predicate(COUNT_KIND, count_label, count=Count(EXACT, 2)),
            True,
            ALL,
        ),
        Proposition(INSTANCE, instance, Predicate(PART_PROPERTY_KIND, feature), True),
        Proposition(INSTANCE, instance, Predicate(PART_PROPERTY_KIND, feature), False),
        Proposition(
            INSTANCE, instance, Predicate(COUNT_KIND, count_label, count=Count(EXACT, 3)), True
        ),
    ]
    for proposition in propositions:
        plans.append((plan_for(facts, proposition), proposition))
    event_type = facts.features[CAN][0]
    for restriction in (
        (Literal(feature),),
        (Literal(count_label, True, Count(EXACT, 2)),),
        (Literal(count_label, True, Count(EXACT, 2)), Literal(feature)),
    ):
        proposition = Proposition(
            CLASS, CategoryTerm(THING, restriction), Predicate(CAN, event_type), True, NEC_ALL
        )
        plans.append((plan_for(facts, proposition), proposition))
        mention = NounPhrase(INSTANCE_NP, instance, noun, "the", restriction)
        proposition = Proposition(INSTANCE, instance, Predicate(IS, facts.features[IS][0]), True)
        plans.append((plan_for(facts, proposition, {instance: mention}), proposition))
    return plans


def test_part_sentences_in_the_six_clause_orders(cases) -> None:
    """Every new sentence shape is realized in the six clause orders with both adposition
    orders, read back by ``interpret`` to its plan, and rendered propositionally and parsed back
    to its proposition; the words of the part and of the adjective or the number appear."""
    case = cases("tiny")
    facts, world = case.facts(), case.world
    for plan, proposition in part_plans(case):
        check_plan(plan, world)
        assert plan.proposition() == proposition
        for clause, adposition in itertools.product(CLAUSE_ORDERS, ADPOSITIONS):
            settings = word_order(clause, adposition)
            sentence = round_trip(case, plan, settings)
            tokens = sentence.conceptual.split()
            for phrase in plan.noun_phrases():
                for literal in part_literals(phrase):
                    if literal.counted:
                        assert part_of_count(literal.feature) in tokens
                    else:
                        part, adjective = part_and_property(literal.feature)
                        assert part in tokens and adjective in tokens
            if plan.predication.kind in PART_KINDS:
                assert part_of(proposition.predicate) in tokens
            config = case.config(**settings)
            form = logical_form(plan, proposition, {}, config.scalar_z, facts.truth.cuts)
            text = propositional(json.loads(json.dumps(form)), "instance")
            assert proposition_of(parse_propositional(text), world) == proposition, text
            assert Proposition.from_json(json.loads(json.dumps(form))) == proposition


def test_the_grammar_refuses_what_a_part_sentence_cannot_be(cases) -> None:
    case = cases("tiny")
    facts, world = case.facts(), case.world
    feature = facts.part_properties[0]
    count_label = facts.counts[0]
    category = facts.categories[0]
    subject = NounPhrase(CLASS_NP, category, category, "all")
    plan = SentencePlan(subject, Predication(PART_PROPERTY_KIND, feature, True), NEC_ALL)
    check_plan(plan, world)
    # a count predicate carries its number, and no other predicate does
    with pytest.raises(GrammarError, match="count predicate"):
        check_plan(SentencePlan(subject, Predication(COUNT_KIND, count_label, True), ALL), world)
    with pytest.raises(GrammarError, match="count predicate"):
        check_plan(
            SentencePlan(
                subject, Predication(PART_PROPERTY_KIND, feature, True, count=Count(EXACT, 2)), ALL
            ),
            world,
        )
    # a count is said exactly and positively, up to the largest typical count
    for count, polarity in (
        (Count(AT_LEAST, 2), True),
        (Count(EXACT, 2), False),
        (Count(EXACT, world.largest_count + 1), True),
    ):
        with pytest.raises(GrammarError):
            check_plan(
                SentencePlan(
                    subject, Predication(COUNT_KIND, count_label, polarity, count=count), ALL
                ),
                world,
            )
    # the labels are a part property and a count
    with pytest.raises(GrammarError):
        check_plan(
            SentencePlan(subject, Predication(PART_PROPERTY_KIND, count_label, True), ALL), world
        )
    with pytest.raises(GrammarError):
        check_plan(
            SentencePlan(
                subject, Predication(COUNT_KIND, feature, True, count=Count(EXACT, 1)), ALL
            ),
            world,
        )
    # a part predicate takes no object
    other = NounPhrase(CLASS_NP, category, category, "all")
    with pytest.raises(GrammarError):
        check_plan(
            SentencePlan(subject, Predication(PART_PROPERTY_KIND, feature, True, other), ALL), world
        )
    # a with-phrase never negates a part property
    negated = NounPhrase(CLASS_NP, category, category, "all", (Literal(feature, False),))
    with pytest.raises(GrammarError):
        check_plan(
            SentencePlan(negated, Predication(HAS, facts.features[HAS][0], True), ALL), world
        )


# ---------------------------------------------------------------------------------------------
# Feature documents about a part property
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", WORLDS)
def test_feature_documents_about_a_part_property(cases, runs, name) -> None:
    """A shared part property with an adjective is a topic of feature documents (WM.91): the
    document's sentences are category facts about a kind of part with that property, or rule
    statements that read such a part property."""
    case = cases(name)
    settings = merged(PART_DOCUMENTS, {"documents": {"mix": {"encyclopedic_feature": 0.8}}})
    corpus = runs(name, 150, **settings)
    facts = corpus.planner.facts
    assert facts.part_adjectives
    about = [d for d in corpus.documents if d.topic in facts.part_adjectives]
    assert about, "no feature document is about a part property"
    # the statistics count them under their own topic bucket
    assert corpus.stats["documents"]["by_topic"]["part_property"] == len(about)
    with_sentences = 0
    for document in about:
        assert document.type == "encyclopedic_feature"
        with_sentences += bool(document.sentences)
        for sentence in document.sentences:
            proposition = sentence.proposition
            assert proposition.level == CLASS
            if proposition.rule is not None:
                assert isinstance(proposition.subject, CategoryTerm)
                assert any(
                    is_part_property(x.feature)
                    and part_and_property(x.feature)[1] == document.topic
                    for x in proposition.subject.restriction
                )
            else:
                assert proposition.predicate.kind == PART_PROPERTY_KIND
                assert part_and_property(proposition.predicate.label)[1] == document.topic
    assert with_sentences > 0
    assert case.world.part_properties


# ---------------------------------------------------------------------------------------------
# The test sets
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", WORLDS)
def test_the_part_sets_and_their_combination_marks(cases, runs, name) -> None:
    """The part sets hold pairs about part properties and counts: the part-property change
    swaps the property of the same kind of part, the kind-of-part change the kind of part under
    the same property or number, and the predicate change of a count another number. Every
    false item is false by the oracle. Every item about a part carries ``combination_seen``,
    which agrees with a recount of the combinations the documents state; the statistics count
    the marks."""
    case = cases(name)
    corpus = runs(name, 150, **PART_DOCUMENTS)
    oracle = case.oracle()
    combinations = stated_combinations(corpus.documents)
    sets = {s.name: s for s in corpus.test_sets}
    for base in PART_SETS:
        assert base in sets
        assert base.startswith("instance") or f"{base}_{LAWLIKE}" in sets
    found: Counter = Counter()
    for item_set in corpus.test_sets:
        part_items = 0
        for true, false in item_set.pairs:
            predicate, other = true.proposition.predicate, false.proposition.predicate
            if predicate.kind not in PART_KINDS:
                assert "combination_seen" not in true.meta
                continue
            found[item_set.change] += 1
            part_items += 2
            assert oracle.truth(true.input["logical_form"]) is True
            assert oracle.truth(false.input["logical_form"]) is False
            for item in (true, false):
                part = part_of(item.proposition.predicate)
                if item.proposition.predicate.kind == COUNT_KIND:
                    assert item.proposition.predicate.count is not None
                    key = (part, item.proposition.predicate.count.number)
                else:
                    key = (part, part_and_property(item.proposition.predicate.label)[1])
                assert item.meta["combination_seen"] == (key in combinations), item.meta
            if item_set.change == PART_PROPERTY:
                assert predicate.kind == other.kind == PART_PROPERTY_KIND
                assert part_of(predicate) == part_of(other) and predicate.label != other.label
            elif item_set.change == PART_KIND:
                assert predicate.kind == other.kind and part_of(predicate) != part_of(other)
                if predicate.kind == COUNT_KIND:
                    assert predicate.count == other.count
                else:
                    assert (
                        part_and_property(predicate.label)[1] == part_and_property(other.label)[1]
                    )
            elif item_set.change == PREDICATE and predicate.kind == COUNT_KIND:
                assert other.kind == COUNT_KIND and predicate.label == other.label
                assert predicate.count != other.count
            if item_set.change in (PART_PROPERTY, PART_KIND):
                assert true.proposition.subject == false.proposition.subject
                assert true.proposition.quantifier == false.proposition.quantifier
        stats = corpus.stats["test_sets"][item_set.name]
        if item_set.level in (CLASS, INSTANCE):
            assert stats["part_pairs"] == part_items // 2
            assert stats["part_items_combination_seen"] == sum(
                item.meta["combination_seen"]
                for pair in item_set.pairs
                for item in pair
                if "combination_seen" in item.meta
            )
    assert found[PART_PROPERTY] > 0
    if name == "default":
        # an entity of the default world has several rich kinds of part, so the kind of part
        # can be swapped; no entity of the tiny world has two
        assert found[PART_KIND] > 0 and found[PREDICATE] > 0
    else:
        assert not sets["instance_part_kind"].pairs and not sets["class_part_kind"].pairs


# ---------------------------------------------------------------------------------------------
# The switches
# ---------------------------------------------------------------------------------------------


def test_without_the_switches_no_part_sentence_is_made(runs) -> None:
    corpus = runs("tiny", 150, **merged(PART_DOCUMENTS, OFF))
    facts = corpus.planner.facts
    for document in corpus.documents:
        for sentence in document.sentences:
            assert sentence.proposition.predicate.kind not in PART_KINDS
            for phrase in sentence.plan.noun_phrases():
                assert not part_literals(phrase)
    for test_set in corpus.test_sets:
        assert not test_set.pairs or test_set.change not in (PART_PROPERTY, PART_KIND)
        for true, _ in test_set.pairs:
            assert true.proposition.predicate.kind not in PART_KINDS
    assert facts.rule_report["skipped"][SKIP_PARTS] > 0
    stats = corpus.stats["parts"]
    assert set(stats["descriptions"].values()) == set(stats["class_facts"].values()) == {0}
    assert stats["rule_statements_reading_parts"] == 0
    assert set(stats["with_phrases"].values()) == {0}
    assert set(stats["combinations_stated"].values()) == {0}
    assert all(c not in facts.part_adjectives for c in {d.topic for d in corpus.documents})


@pytest.mark.parametrize("name", ("tiny", pytest.param("default", marks=pytest.mark.slow)))
def test_the_corpus_with_the_part_switches_off_is_the_corpus_of_stage_d9b(
    name: str, tmp_path: Path
) -> None:
    baseline = load_snapshot(SNAPSHOT_FILE)["baselines"][CORPUS_PARTS_OFF][name]
    found = corpus_hash_settings_off(name, tmp_path, CORPUS_PARTS_OFF_SETTINGS)
    assert found == baseline["documents_sha256"]


def test_the_part_switches_are_read(cases) -> None:
    case = cases("tiny")
    config = case.config()
    assert config.propositions.part_descriptions and config.propositions.part_class_facts
    assert config.propositions.part_rule_statements and config.mention.part_modifiers
    off = case.config(**OFF)
    assert not off.propositions.part_descriptions and not off.mention.part_modifiers
    facts_off = case.facts(**OFF)
    assert not any(
        p.kind in PART_KINDS for p in facts_off.class_predicates(facts_off.categories[0])
    )
    assert not any(
        p.kind in PART_KINDS for p in facts_off.instance_predicates(case.world.instances[0])
    )
    assert isinstance(np.random.default_rng(0), np.random.Generator)
