"""Stage d8a of phase (d) (``docs/specs/WORLD_PHASE_D.md``, "Lexicon", "Class level", and
"Empty truths"; Jon's decision WM.180 on the split of stage d8): the words and the rules.

- **The new words.** The lexicon has a preposition for every computed fact with a pair reading
  that some literal of the dynamics names, a backward word for every pair fluent with a
  preposition that is not symmetric, the adjacency preposition, an adjective for every shared
  part property, and a noun for every arrangement fact, each as a concept type of
  ``lexicon.named_proportion``, after every earlier content concept, so that every earlier
  content lexeme keeps its label; and the number and count words at the end of the function
  words (WM.90). No sentence and no test item uses them until stage d8b.
- **The corpus of before.** With the five types unnamed, no number words, and no rule
  statements about places, the documents of the tiny and default corpora are byte-identical to
  those of the stage before, against the hashes in the snapshot.
- **Rule statements about places (WM.78).** Every term of every rule of the place taxonomy is
  stated with ``SOMEPLACE`` or skipped for a reason, as the entities' are; every statement is
  true by the independent oracle, and its sentence is interpreted back in every clause order.
- **Empty truths (WM.92).** A proposition whose truth follows from the reachability analysis
  alone is named by kind, left out of the documents and the test sets by default, and stated
  under ``propositions.vacuous: state``.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from corpus_support import REPO, TINY_WORLD, Case

from semantic_world.common.boolean import TruthTable, minimal_dnf
from semantic_world.corpus import Streams, interpret
from semantic_world.corpus.facts import (
    SKIP_NO_INSTANCE,
    SKIP_REASONS,
    SKIP_THRESHOLD,
)
from semantic_world.corpus.lexicon import (
    ARRANGEMENT,
    BACKWARD,
    COMPUTED,
    COUNT_WORDS,
    FUNCTION_WORDS,
    NUMBER_WORDS,
    PART_PROPERTY,
    PHASE_D_TYPES,
    PLACE_RELATION,
    arrangement_of,
    backward_of,
    number_words,
)
from semantic_world.corpus.mentions import plan_for
from semantic_world.corpus.propositions import (
    ABLE_NOW,
    ALL,
    CHANGE,
    CLASS,
    HAS,
    IS,
    NEC_ALL,
    NO,
    PAIR_STATE,
    PROFILE,
    PROFILE_FORMS,
    STATE,
    STATE_KIND,
    VACUOUS_EVENT_TYPE,
    VACUOUS_FIXED_FLUENT,
    VACUOUS_KINDS,
    VACUOUS_PAIR,
    CategoryTerm,
    EventTerm,
    Literal,
    PairTerm,
    Predicate,
    Proposition,
)
from semantic_world.corpus.realize import token_parts
from semantic_world.corpus.world import SOMEPLACE, THING
from semantic_world.figures import (
    CORPUS_OFF_SETTINGS,
    CORPUS_SETTINGS_OFF,
    SNAPSHOT_FILE,
    corpus_hash_settings_off,
    load_snapshot,
)
from semantic_world.world.planning_graph import FactResult

WORLDS = ("tiny", pytest.param("default", marks=pytest.mark.slow))
ORDERS = ("SVO", "SOV", "VSO", "VOS", "OVS", "OSV")
NUMBER_SETTINGS = {"quantifiers": {"numbers": {"enabled": False}}}
NO_PLACE_RULES = {"propositions": {"rule_statements": {"places": False}}}
STATE_VACUOUS = {"propositions": {"vacuous": "state"}}
KIND_OF = {"PLACEPROPERTY": IS, "PLACEPART": HAS}

# A place taxonomy with rules the tiny corpus can state: no place scalar (whose thresholds no
# word states), and half of six place properties determined, over three places per leaf.
PLACE_RULES_TAXONOMY = """\
name: places_rules
seed: 2
labels: {kind: place}
features:
  property: {count: 6, proportion_determined: 0.5, expected_true_free: 1.5}
  part: {count: 0}
  base_rate_heterogeneity: null
rules:
  arity: {1: 0.3, 2: 0.4, 3: 0.3}
taxonomy:
  superordinates: 2
  depth: 1
instances:
  per_leaf: 3
scalars:
  count: 0
"""


@pytest.fixture(scope="module")
def place_rules_world(tmp_path_factory: pytest.TempPathFactory) -> Case:
    """The tiny world over a place taxonomy whose rules the corpus states (the tiny world's own
    place taxonomy has one rule, whose terms read its scalar or hold of no place)."""
    root = tmp_path_factory.mktemp("place_rules")
    taxonomy = root / "places_rules.yaml"
    taxonomy.write_text(PLACE_RULES_TAXONOMY, encoding="utf-8")
    data = yaml.safe_load((REPO / TINY_WORLD).read_text(encoding="utf-8"))
    data["name"] = "tiny_place_rules"
    data["taxonomy"]["config"] = str(REPO / data["taxonomy"]["config"])
    data["places"]["taxonomy"] = {"config": str(taxonomy)}
    data["places"]["space"] = None
    world = root / "tiny_place_rules.yaml"
    world.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return Case("tiny_place_rules", str(world), root / "run")


# ---------------------------------------------------------------------------------------------
# The new words
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", WORLDS)
def test_the_new_words_are_the_worlds_and_come_after_every_earlier_concept(cases, name) -> None:
    case = cases(name)
    world = case.world
    lexicon = case.lexicon()
    expected = {
        COMPUTED: list(world.computed_read()),
        BACKWARD: [f"{f}.BACKWARD" for f in world.backward_candidates()],
        PLACE_RELATION: [world.place_relation] if world.place_relation else [],
        PART_PROPERTY: list(world.part_property_labels),
        ARRANGEMENT: [f"{f}.NOUN" for f in world.arrangement_facts],
    }
    assert any(expected.values()), "the test needs a world with words of the new kinds"
    for concept_type, labels in expected.items():
        assert [c.label for c in lexicon.of_type(concept_type)] == labels, concept_type
        pos = {PART_PROPERTY: "adjective", ARRANGEMENT: "noun"}.get(concept_type, "preposition")
        assert all(c.pos == pos for c in lexicon.of_type(concept_type)), concept_type
    # the readers: a computed fact with a pair reading that some literal names, other than SAME;
    # a used pair fluent that is not symmetric; the adjacency relation of the world's space; the
    # shared part properties by number; the derived fluents that read the attachment
    definition = world.definition
    for label in world.computed_read():
        fact = definition.computed_by_label[label]
        assert len(world.signature(label)) == 2 and not fact.same
    assert set(world.backward_candidates()) == {
        f for f in world.pair_fluents_used() if not world.symmetric(f)
    }
    assert world.place_relation == (definition.space or {}).get("relation")
    assert world.part_property_labels == tuple(
        sorted(
            {p[p.index("PARTPROPERTY.") :] for p in world.part_properties},
            key=lambda s: int(s.split(".")[1]),
        )
    )
    attachment = world.attachment
    for fluent in world.arrangement_facts:
        rule = next(r for r in definition.entity_rules if r.output == fluent)
        assert any(item.startswith(f"SOMEOF.{attachment}.WITH.") for item in rule.inputs)
    # the new concepts come after every earlier content concept, in the table's order
    types = [c.type for c in lexicon.concepts if c.content]
    first_new = next(i for i, t in enumerate(types) if t in PHASE_D_TYPES)
    assert all(t in PHASE_D_TYPES for t in types[first_new:])
    order = [t for t in dict.fromkeys(types[first_new:])]
    assert order == [t for t in PHASE_D_TYPES if t in order]
    # so every earlier content lexeme keeps its label and its concept with the new words unnamed
    off = case.lexicon(**CORPUS_OFF_SETTINGS)
    on = {x.label: x.concept for x in lexicon.content_lexemes}
    assert all(on[x.label] == x.concept for x in off.content_lexemes)
    assert len(lexicon.content_lexemes) == len(off.content_lexemes) + sum(
        map(len, expected.values())
    )
    assert not any(c.type in PHASE_D_TYPES for c in off.concepts if off.is_named(c.label))
    # the concept helpers
    for label in expected[BACKWARD]:
        assert backward_of(label) in world.backward_candidates()
    for label in expected[ARRANGEMENT]:
        assert arrangement_of(label) in world.arrangement_facts
    assert backward_of("PAIRFL.1") is None and arrangement_of("BOOLFL.1") is None


def test_the_number_and_count_words(cases) -> None:
    case = cases("tiny")
    world = case.world
    largest = world.largest_count
    assert largest == max(world._taxonomy.config.parts.counts) >= 1
    glosses = [x.gloss for x in case.lexicon().function_lexemes]
    numbers = list(NUMBER_WORDS[:largest]) + list(COUNT_WORDS)
    assert glosses[: len(FUNCTION_WORDS)] == list(FUNCTION_WORDS)
    assert glosses[len(FUNCTION_WORDS) : len(FUNCTION_WORDS) + len(numbers)] == numbers
    assert number_words(case.config(), world) == tuple(numbers)
    # without number words the function words are those of before
    assert [x.gloss for x in case.lexicon(**NUMBER_SETTINGS).function_lexemes][
        : len(FUNCTION_WORDS) + 1
    ] == list(FUNCTION_WORDS) + [g for g in glosses[len(FUNCTION_WORDS) + len(numbers) :][:1]]
    assert number_words(case.config(**NUMBER_SETTINGS), world) == ()
    # a world without rich kinds of part still counts to one
    assert number_words(case.config(), SimpleNamespace(largest_count=0)) == ("one", *COUNT_WORDS)
    with pytest.raises(ValueError, match="number words up to"):
        number_words(case.config(), SimpleNamespace(largest_count=len(NUMBER_WORDS) + 1))


def test_a_backward_word_belongs_to_a_pair_fluent_with_a_preposition(cases) -> None:
    case = cases("tiny")
    world = case.world
    for proportion in (1.0, 0.0):
        lexicon = case.lexicon(lexicon={"named_proportion": {"pair": proportion}})
        named = {c.label for c in lexicon.concepts if lexicon.is_named(c.label)}
        for concept in lexicon.of_type(BACKWARD):
            fluent = backward_of(concept.label)
            assert lexicon.is_named(concept.label) == (fluent in named)
        if proportion == 0.0:
            assert not any(
                lexicon.is_named(c.label) and not world.is_location_fluent(backward_of(c.label))
                for c in lexicon.of_type(BACKWARD)
            )


@pytest.mark.parametrize("name", WORLDS)
def test_the_new_words_are_used_by_no_sentence_or_item_yet(cases, runs, name) -> None:
    """Stage d8a makes the words; stage d8b gives them their grammar. Until then no sentence
    and no test item uses a word of the new kinds, and their frequencies are zero."""
    corpus = runs(name)
    lexicon = corpus.planner.lexicon
    new_lexemes = {
        x.label for x in lexicon.lexemes if lexicon.concept(x.concept).type in PHASE_D_TYPES
    }
    numbers = set(NUMBER_WORDS) | set(COUNT_WORDS)
    new_lexemes |= {x.label for x in lexicon.function_lexemes if x.gloss in numbers}
    new_concepts = {x.concept for x in lexicon.lexemes if x.label in new_lexemes}
    assert len(new_lexemes) >= len(COUNT_WORDS) + 1
    for document in corpus.documents:
        for sentence in document.sentences:
            assert not any(token_parts(t)[0] in new_lexemes for t in sentence.sentence.tokens)
    for item_set in corpus.test_sets:
        text = repr(item_set)
        assert not any(concept in text for concept in new_concepts), item_set.name
    frequencies = corpus.stats["lexeme_frequencies"]
    assert all(frequencies.get(label, 0) == 0 for label in new_lexemes)


def test_the_fixed_adjective_order_of_before_holds_with_the_new_adjectives(cases) -> None:
    """The part property adjectives take ranks of their own, keyed to their labels, among the
    ranks of the adjectives of before, so the order of before holds whether or not they have a
    word, and each new adjective's rank is the same in any lexicon."""
    case = cases("tiny")
    on, off = case.realizer(), case.realizer(**CORPUS_OFF_SETTINGS)
    adjectives = [c for c in on.lexicon.concepts if c.pos == "adjective"]
    old_adjectives = [c.label for c in adjectives if c.type not in PHASE_D_TYPES]
    new_adjectives = [c.label for c in adjectives if c.type in PHASE_D_TYPES]
    assert new_adjectives and set(on.adjective_rank) == set(old_adjectives) | set(new_adjectives)
    # the concepts exist whether or not they have a word, and the ranks are the same
    assert on.adjective_rank == off.adjective_rank
    assert all(float(on.adjective_rank[a]).is_integer() for a in old_adjectives)
    assert sorted(on.adjective_rank[a] for a in old_adjectives) == list(range(len(old_adjectives)))
    for label in new_adjectives:
        rank = on.adjective_rank[label]
        assert 0 <= rank < len(old_adjectives) and not float(rank).is_integer()
        # the same rank with another set of words
        other = case.realizer(lexicon={"named_proportion": {"property": 0.5}})
        assert other.adjective_rank[label] == rank


# ---------------------------------------------------------------------------------------------
# The corpus of before
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", WORLDS)
def test_the_corpus_with_the_new_settings_off_is_the_corpus_of_the_stage_before(
    name: str, tmp_path: Path
) -> None:
    baseline = load_snapshot(SNAPSHOT_FILE)["baselines"][CORPUS_SETTINGS_OFF][name]
    assert corpus_hash_settings_off(name, tmp_path) == baseline["documents_sha256"]


# ---------------------------------------------------------------------------------------------
# Rule statements about places
# ---------------------------------------------------------------------------------------------


def place_rules(case: Case) -> list[tuple[str, list[str], str]]:
    rules = yaml.safe_load((case.folder / "places" / "rules.yaml").read_text(encoding="utf-8"))
    return [(r["output"], r["inputs"], r["truth_table"]) for r in rules]


@pytest.mark.parametrize("name", WORLDS)
def test_rule_statements_about_places_are_the_terms_of_the_place_taxonomys_rules(
    cases, name
) -> None:
    """Recount the terms from the place taxonomy's ``rules.yaml``: each term of each rule is
    stated with ``SOMEPLACE``, or skipped once for a threshold (a place scalar's, which no word
    states) or for want of a place that satisfies it."""
    case = cases(name)
    facts = case.facts()
    statements = {s.rule: s for s in facts.rule_statements() if s.subject.category == SOMEPLACE}
    entity_statements = [s for s in facts.rule_statements() if s.subject.category == THING]
    assert len(entity_statements) + len(statements) == len(facts.rule_statements())
    rules = place_rules(case)
    truth = facts.truth
    expected = dict.fromkeys(SKIP_REASONS, 0)
    terms = 0
    for output, inputs, bits in rules:
        for number, term in enumerate(minimal_dnf(TruthTable.from_bit_string(bits)), start=1):
            terms += 1
            used = [(n, bit) for n, bit in zip(inputs, term, strict=True) if bit is not None]
            key = (output, number)
            if any(n.startswith(("PLACESCALARDIM.", "PLACECOORDINATE.")) for n, _ in used):
                expected[SKIP_THRESHOLD] += 1
            else:
                subject = CategoryTerm(SOMEPLACE, tuple(Literal(n, bool(b)) for n, b in used))
                if len(truth.members(subject)) == 0:
                    expected[SKIP_NO_INSTANCE] += 1
                else:
                    statement = statements.pop(key)
                    assert statement.subject == subject
                    assert statement.predicate.label == output
                    assert statement.predicate.kind == KIND_OF[output.split(".")[0]]
                    assert statement.quantifier == NEC_ALL and statement.polarity
                    continue
            assert key not in statements
    assert not statements
    assert facts.rule_report["places"] == {
        "rules": len(rules),
        "terms": terms,
        "stated": terms - sum(expected.values()),
        "skipped": expected,
    }
    # with the setting off nothing is said about the places' rules, and the report has no block
    off = case.facts(**NO_PLACE_RULES)
    assert all(s.subject.category == THING for s in off.rule_statements())
    assert "places" not in off.rule_report
    assert off.rule_statements() == tuple(entity_statements)


def test_rule_statements_about_places_are_true_and_interpreted_back(place_rules_world) -> None:
    """On a world whose place taxonomy's rules the corpus can state: every statement is true as
    a law by the independent oracle, which re-reads the place taxonomy's run, its sentence
    says it with the generic noun for places and its place features, and ``interpret(tree)``
    recovers the plan in every clause order."""
    case = place_rules_world
    facts = case.facts()
    statements = [s for s in facts.rule_statements() if s.subject.category == SOMEPLACE]
    assert statements, facts.rule_report
    assert facts.rule_report["places"]["stated"] == len(statements)
    oracle = case.oracle()
    for statement in statements:
        form = statement.to_json()
        assert oracle.truth(form) is True, form
        assert oracle.truth({**form, "quantifier": ALL}) is True
        assert oracle.fixed(form["subject"], statement.predicate.label) == 1
        assert statement.grounding["fixed"] is True and statement.grounding["proportion"] == 1.0
        assert facts.truth.bare_plural_expresses(statement)
        # a false twin: the same with "no" is false, and the oracle agrees
        twin = dataclasses.replace(statement, quantifier=NO, grounding=None, rule=None)
        evaluation = facts.truth.evaluate(twin)
        assert evaluation.valid and not evaluation.true
        assert oracle.truth(twin.to_json()) is False
    for order in ORDERS:
        sections = {"grammar": {"word_order": {"clause": order}}}
        realizer = case.realizer(**sections)
        lexicon = case.lexicon(**sections)
        rng = Streams(5).grammar
        for statement in statements:
            plan = plan_for(facts, statement)
            sentence = realizer.realize(plan, rng)
            read = interpret(
                sentence.tree,
                lexicon,
                sentence.referents,
                sentence.events,
                plan.quantifier,
                plan.predication.standard,
            )
            assert read == plan
            assert "SOMEPLACE" in sentence.conceptual.split()
    # the statements reach the documents about place features
    corpus_runs = case.config(documents={"count": 40}, test_sets={"size": 10})
    from semantic_world.corpus.generate import generate

    corpus = generate(corpus_runs, case.result)
    stated = [
        s.proposition
        for d in corpus.documents
        for s in d.sentences
        if s.proposition.rule is not None and s.proposition.subject.category == SOMEPLACE
    ]
    assert stated, "no document stated a rule about places"
    assert {s.predicate.label for s in stated} <= {s.predicate.label for s in statements}
    assert corpus.stats["rule_statements"]["places"]["stated"] == len(statements)


# ---------------------------------------------------------------------------------------------
# Empty truths
# ---------------------------------------------------------------------------------------------


def _with_reachability(world, facts: dict[str, FactResult], depths: dict[str, int | None]):
    """The world's reachability analysis with some facts and depths replaced."""
    reachability = world.reachability
    replaced = tuple(facts.get(f.label, f) for f in reachability.facts)
    return dataclasses.replace(
        reachability, facts=replaced, depths={**reachability.depths, **depths}
    )


def test_the_kinds_of_empty_statement(runs, monkeypatch) -> None:
    corpus = runs("tiny")
    planner = corpus.planner
    facts, truth, world = planner.facts, planner.truth, planner.world
    assert truth.skips_vacuous and truth.vacuous_setting == "skip"
    scene = planner.scenes[0]
    a, b = scene.participants[0], scene.participants[1]
    # a pair fluent of which no pair can ever hold: a negative pair state, a pair change, and
    # the profile statement are empty (the rule of WM.75 (2) and WM.76 (3))
    never = [f for f in world.pair_fluents if not truth.can_hold(f)]
    assert never, "the tiny world has a pair fluent that never holds"
    fluent = never[0]
    pair = Predicate(PAIR_STATE, fluent, patient=b)
    for level, polarity in ((STATE, False), (STATE, True), (CHANGE, True)):
        proposition = Proposition(level, a, pair, polarity, scene=scene.label, time="TIME.1")
        assert truth.vacuous(proposition) == VACUOUS_PAIR
        assert truth.empty(proposition) and truth.grounded(proposition) is None
    symmetry = world.pair_fluent_info[fluent].symmetry
    profile = Proposition(
        CLASS, PairTerm(fluent), Predicate(PROFILE, fluent, form=symmetry), True, NEC_ALL
    )
    assert truth.vacuous(profile) == VACUOUS_PAIR
    held = [f for f in world.pair_fluents if truth.can_hold(f)]
    if held:
        state = Proposition(
            STATE,
            a,
            Predicate(PAIR_STATE, held[0], patient=b),
            False,
            scene=scene.label,
            time="TIME.1",
        )
        assert truth.vacuous(state) is None
    # a Boolean fluent one of whose values can never hold, and an event type no binding can
    # perform: made so in the analysis, since the tiny world has none
    fluent_label = facts.base_fluents[0]
    event_type, other = facts.features["event_type1"][:2]
    patched = _with_reachability(
        world, {fluent_label: FactResult(fluent_label, "fluent", 0, None)}, {event_type: None}
    )
    monkeypatch.setattr(world, "reachability", patched)
    timed = {"scene": scene.label, "time": "TIME.1"}
    state_true = Proposition(STATE, a, Predicate(STATE_KIND, fluent_label), True, **timed)
    state_false = dataclasses.replace(state_true, polarity=False)
    change = Proposition(CHANGE, a, Predicate(STATE_KIND, fluent_label), False, **timed)
    assert truth.vacuous(state_true) == VACUOUS_FIXED_FLUENT  # it can never be false
    assert truth.vacuous(state_false) is None  # a false value the analysis does not rule out
    assert truth.vacuous(change) == VACUOUS_FIXED_FLUENT
    able = Proposition(ABLE_NOW, a, Predicate("event_type1", event_type), False, **timed)
    assert truth.vacuous(able) == VACUOUS_EVENT_TYPE
    assert truth.vacuous(dataclasses.replace(able, polarity=True)) is None
    effect = Predicate(STATE_KIND, fluent_label)
    causal = Proposition(CLASS, EventTerm(event_type, "agent"), effect, True, NEC_ALL)
    assert truth.vacuous(causal) == VACUOUS_EVENT_TYPE
    assert truth.vacuous(dataclasses.replace(causal, subject=EventTerm(other, "agent"))) is None
    # the report counts the distinct propositions left out, by kind
    report = truth.vacuous_report()
    assert report["setting"] == "skip" and set(report["skipped"]) == set(VACUOUS_KINDS)
    assert report["skipped"][VACUOUS_PAIR] >= 3
    # a rule statement is never empty by the analysis
    for statement in facts.rule_statements()[:3]:
        assert truth.vacuous(statement) is None


@pytest.mark.parametrize("name", WORLDS)
def test_no_sentence_or_item_is_empty(cases, runs, name) -> None:
    corpus = runs(name)
    truth = corpus.planner.facts.truth
    for document in corpus.documents:
        for sentence in document.sentences:
            assert truth.vacuous(sentence.proposition) is None, sentence.sentence.conceptual
    for item_set in corpus.test_sets:
        for item in item_set.items:
            proposition = Proposition.from_json(item.input["logical_form"])
            assert truth.vacuous(proposition) is None, (item_set.name, proposition)
    report = corpus.stats["vacuous"]
    assert report["setting"] == "skip" and set(report["skipped"]) == set(VACUOUS_KINDS)


def test_with_vacuous_state_the_empty_statements_are_stated(runs) -> None:
    corpus = runs("tiny", **STATE_VACUOUS)
    planner = corpus.planner
    facts, truth, world = planner.facts, planner.truth, planner.world
    assert not truth.skips_vacuous
    assert facts.state_pair_prepositions == facts.entity_pair_prepositions
    never = [f for f in facts.entity_pair_prepositions if not truth.can_hold(f)]
    assert never, "the tiny world has a pair fluent with a preposition that never holds"
    for fluent in never:
        if world.pair_fluent_info[fluent].symmetry in PROFILE_FORMS:
            # the profile statement about it is stated, with a grounding that says no pair of
            # it can ever hold
            (statement,) = facts.profile_statements(fluent)
            assert statement.grounding["can_hold"] is False
    skipping = runs("tiny").planner.facts
    assert all(p.predicate.label not in never for p in skipping.profile_statements())
    assert set(skipping.state_pair_prepositions) == set(facts.entity_pair_prepositions) - set(never)
    scene = planner.scenes[0]
    a, b = scene.participants[0], scene.participants[1]
    proposition = Proposition(
        STATE,
        a,
        Predicate(PAIR_STATE, never[0], patient=b),
        False,
        scene=scene.label,
        time="TIME.1",
        tense=planner.config.propositions.event_tense,
    )
    assert truth.vacuous(proposition) == VACUOUS_PAIR and not truth.empty(proposition)
    assert truth.grounded(proposition) is not None
    assert truth.vacuous_report()["skipped"][VACUOUS_PAIR] == 0
    assert corpus.stats["vacuous"]["setting"] == "state"
