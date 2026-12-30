# ruff: noqa: E501
"""Stage a7b acceptance tests: causal statements, descriptions, and the causal test sets.

Every causal statement is true by an independent re-reading of ``definition.json`` (the oracle,
never the corpus's ``Truth``), a statement about a category only when every event type below the
category has the effect or the literal, and no causal statement names a derived fluent. Every
false causal item is false under ``NEC``, and every ``observed`` mark agrees with the corpus's
scenes, by the oracle's replay. The propositional rendering parses back in both the ``marked``
and the ``omitted`` forms, and ``interpret(tree)`` recovers every logical form, causal
statements and descriptive marks included. Every state pair's record of which item changed
agrees with the history. The settings of the stage are settings.
"""

from __future__ import annotations

import json
from collections import Counter
from types import SimpleNamespace

import pytest

from semantic_world.corpus import (
    Streams,
    build_lexicon,
    interpret,
    parse_propositional,
    proposition_of,
    propositional,
)
from semantic_world.corpus.config import ConfigError
from semantic_world.corpus.grammar import (
    BACKWARD,
    CLASS_NP,
    INSTANCE_NP,
    GrammarError,
    NounPhrase,
    Predication,
    RelativeClause,
    SentencePlan,
    check_plan,
    event_phrase_of,
)
from semantic_world.corpus.lexicon import BEFORE_WORD, FUNCTION_WORDS
from semantic_world.corpus.logical import is_descriptive, logical_form, with_cut
from semantic_world.corpus.mentions import plan_for
from semantic_world.corpus.planner import CAUSAL, TEMPLATE
from semantic_world.corpus.propositions import (
    AGENT,
    CAN,
    CAUSAL_KINDS,
    CLASS,
    EFFECT,
    EVENT_VARIABLE,
    NEC_ALL,
    PATIENT,
    PRECONDITION,
    PRESENT,
    VERB,
    EventTerm,
    Predicate,
    Proposition,
    is_computed_pair_label,
    is_pair_label,
    is_pair_literal_label,
    is_same_label,
    is_some_label,
    pair_fluent_of_label,
    stated_fact,
)
from semantic_world.corpus.readings import readings
from semantic_world.corpus.realize import Realizer, leaves, token_parts
from semantic_world.corpus.renderings import (
    BoundEvent,
    Described,
    Quantified,
    Temporal,
    assertion,
    formula,
    write,
)
from semantic_world.corpus.testsets import (
    BOTH_ITEMS,
    CAUSAL_LEVELS,
    EVENT_SWAP,
    FALSE_ITEM,
    LAWLIKE,
    POLARITY,
    PREDICATE,
    ROLE,
    TRUE_ITEM,
    TestSetBuilder,
    false_items,
    stated_propositions,
)

WORLDS = ("tiny", pytest.param("default", marks=pytest.mark.slow), "deep", "still")
MANY = {"propositions": {"causal_statement_rate": 0.8}}
"""Many causal statements, so that the tests see every kind."""


def scenes_json(corpus) -> dict[str, dict]:
    return {scene.label: json.loads(json.dumps(scene.to_json())) for scene in corpus.planner.scenes}


def causal_sentences(corpus):
    return [
        (document, sentence)
        for document in corpus.documents
        for sentence in document.sentences
        if sentence.proposition.causal
    ]


# ---------------------------------------------------------------------------------------------
# Acceptance: every causal statement is true by the definition
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", WORLDS)
def test_causal_statements_are_true_by_a_rereading_of_the_definition(cases, runs, name) -> None:
    case = cases(name)
    corpus = runs(name, **MANY)
    oracle = case.oracle(**MANY)
    world = corpus.planner.world
    record = json.loads((case.folder / "definition.json").read_text(encoding="utf-8"))
    event_types = {e["label"]: e for e in record["event_types"]}
    kinds: Counter = Counter()
    about_categories = numeric_statements = conditional_statements = 0
    # the causal sentences of the documents, then every causal statement of the world that no
    # document of the run states, with the form the documents would write: which statements a
    # run of a few documents draws depends on its topics (since stage c5b the place features,
    # the place event types, and the pair fluents share them), and the property is about
    # every statement
    facts = corpus.planner.facts
    items = list(causal_sentences(corpus))
    stated = {(s.proposition.subject, s.proposition.predicate) for _, s in items}
    for statement in facts.causal_statements():
        if (statement.subject, statement.predicate) in stated:
            continue
        plan = plan_for(facts, statement, bare=True)
        form = logical_form(plan, statement, {}, corpus.config.scalar_z, facts.truth.cuts)
        items.append(
            (
                None,
                SimpleNamespace(
                    proposition=statement, plan=plan, logical_form=form, label=str(statement)
                ),
            )
        )
    for document, sentence in items:
        proposition = sentence.proposition
        if document is not None:
            assert document.type == "encyclopedic_feature" and sentence.section == CAUSAL
        assert proposition.level == CLASS and proposition.quantifier == NEC_ALL
        assert proposition.polarity is True and isinstance(proposition.subject, EventTerm)
        assert proposition.predicate.kind in CAUSAL_KINDS
        assert sentence.plan.proposition() == proposition
        assert corpus.planner.truth.is_true(proposition), sentence.label
        form = json.loads(json.dumps(sentence.logical_form))
        # by the independent re-reading of definition.json
        assert oracle.causal(form) is True, form
        # no causal statement names a derived fluent
        fluent = proposition.predicate.label
        assert fluent not in world.derived_fluents
        if proposition.predicate.pair_literal:
            # a statement with a pair literal (stage c5a): its JSON form and its entry of the
            # record are checked in test_corpus_class_pairs.py
            continue
        assert fluent in world.base_fluents or fluent in world.numeric_fluents
        # the JSON form: the event term (with the condition of a conditional statement, stage
        # b3b), the predicate with its value (or the direction of a numeric effect statement),
        # and the causal record
        subject = {
            "head": "THING",
            "event": proposition.subject.event_type,
            "role": proposition.subject.role,
        }
        condition = [literal_json(c, corpus.config) for c in proposition.subject.condition]
        if condition:
            subject["condition"] = condition
        assert form["subject"] == subject
        said = {"kind": proposition.predicate.kind, "label": fluent}
        record_entry = {
            "event_type": proposition.subject.event_type,
            "role": proposition.subject.role,
            "fluent": fluent,
        }
        if proposition.predicate.direction is not None:
            said["direction"] = record_entry["direction"] = proposition.predicate.direction
            numeric_statements += 1
        else:
            said["value"] = record_entry["value"] = proposition.predicate.value
        if condition:
            record_entry["condition"] = condition
            conditional_statements += 1
        assert form["predicate"] == said
        assert form["causal"] == record_entry
        assert form["grounding"]["test"] == "definition"
        # a statement about a category holds for every event type below it, by the record
        entry = event_types[proposition.subject.event_type]
        below = oracle.leaves_below(proposition.subject.event_type)
        if entry["kind"] == "event_type_category":
            about_categories += 1
            assert len(below) > 1
        for leaf in below:
            entries = (
                event_types[leaf]["effects"]
                if proposition.predicate.kind == EFFECT
                else event_types[leaf]["precondition"]["literals"]
            )
            # a pair effect or a pair literal (stage c2a) is no entry of a statement (stage c4a)
            entries = [e for e in entries if "pair_fluent" not in e]
            # the entry: the value of a Boolean effect or literal, or the sign of a numeric
            # effect, under the statement's condition (none for an unconditional statement,
            # stage b1; a conditional statement's own since stage b3b)
            assert any(
                e["role"] == proposition.subject.role
                and e["fluent"] == fluent
                and (
                    (e["operator"] == "+=") == (proposition.predicate.direction == "raises")
                    if "amount" in e
                    else e["value"] == proposition.predicate.value
                )
                and sorted(
                    stated_literal(c, record, corpus.config) or ("",)
                    for c in (e.get("condition") or {}).get("literals", [])
                )
                == sorted((c["role"], c["label"], c["value"]) for c in condition)
                for e in entries
            ), (leaf, form)
        kinds[proposition.predicate.kind] += 1
    # a sanity count, not a figure: the tiny world of stage b2 states 5 effect statements and
    # 4 precondition statements, the numeric effects and literals taking the place of some
    # Boolean ones
    assert kinds[EFFECT] > 2 and kinds[PRECONDITION] > 1, kinds
    # the statements about categories the language can state (the default world has some;
    # a run of 200 documents need not state one): each holds of every event type below, by
    # the record (WM.16)
    # (the statements of the stages before c5a: a statement with a pair literal, or about a
    # place event type, is checked against the record in test_corpus_class_pairs.py)
    pool = [
        p
        for p in corpus.planner.facts.causal_statements()
        if not p.predicate.pair_literal and not p.subject.place_event(world)
    ]
    about = [p for p in pool if world.event_types[p.subject.event_type].category]
    if name == "default":
        assert about
    for proposition in about:
        below = oracle.leaves_below(proposition.subject.event_type)
        assert len(below) > 1 and proposition.predicate.kind in CAUSAL_KINDS
        for leaf in below:
            entries = (
                event_types[leaf]["effects"]
                if proposition.predicate.kind == EFFECT
                else event_types[leaf]["precondition"]["literals"]
            )
            assert any(
                e["role"] == proposition.subject.role
                and e["fluent"] == proposition.predicate.label
                and "pair_fluent" not in e
                and (
                    (e["operator"] == "+=") == (proposition.predicate.direction == "raises")
                    if "amount" in e
                    else e["value"] == proposition.predicate.value
                )
                for e in entries
            ), (proposition, leaf)
    if name in ("tiny", "default"):
        # these worlds have numeric fluents and conditional effects (stage b3b); a conditional
        # effect is stated or has a reason not to be (a pair or computed condition, a numeric
        # condition off the cut, a condition on the patient, no word): the tiny world of stage
        # d7b has two at seed 1, both unstated
        assert numeric_statements > 0
        report = corpus.stats["causal"]["conditional_effects"]
        assert report["conditional_effects"] == report["stated"] + sum(report["unstated"].values())
        if report["stated"] > 0:
            assert conditional_statements > 0


@pytest.mark.parametrize("name", WORLDS)
def test_every_true_causal_statement_of_the_world_is_enumerated(cases, runs, name) -> None:
    """``Facts.causal_statements`` lists exactly the definition's entries about event types and
    base fluents with a word, categories included when every leaf below shares the entry. Since
    stage c5a it also lists the statements with pair literals and about place event types,
    which ``test_corpus_class_pairs.py`` enumerates from the record in the same way; this test
    keeps its subject, the Boolean and numeric entries of the event types between entities,
    and checks every statement, the new ones included, by the oracle."""
    case = cases(name)
    corpus = runs(name)
    facts = corpus.planner.facts
    oracle = case.oracle()
    record = json.loads((case.folder / "definition.json").read_text(encoding="utf-8"))
    expected = set()
    for entry in record["event_types"]:
        label = entry["label"]
        if label not in facts.named or entry["kind"] == "place_event_type":
            continue  # the statements about place event types (stage c5a) are enumerated apart
        for kind in CAUSAL_KINDS:
            found = None
            for leaf in oracle.leaves_below(label):
                entries = (
                    record_entries(record, leaf, "effects", corpus.config)
                    if kind == EFFECT
                    else record_entries(record, leaf, "literals", corpus.config)
                )
                keys = {entry_key(e, record, corpus.config) for e in entries}
                found = keys if found is None else found & keys
            for role, fluent, value, condition in found or ():
                named = fluent in facts.base_fluents or fluent in facts.numeric_fluents
                if named and oracle.able_somewhere(label) and realizable(role, condition):
                    expected.add((label, role, fluent, value, condition, kind))
    listed = {
        (
            p.subject.event_type,
            p.subject.role,
            p.predicate.label,
            p.predicate.value if p.predicate.direction is None else p.predicate.direction,
            tuple(sorted((c.role, c.label, c.value) for c in p.subject.condition)),
            p.predicate.kind,
        )
        for p in facts.causal_statements()
        if not p.predicate.pair_literal and not p.subject.place_event(facts.world)
    }
    # a condition whose concept has no word makes no statement
    expected = {key for key in expected if all(label in facts.named for _, label, _ in key[4])}
    assert listed == expected
    assert len(facts.causal_statements(kind=EFFECT)) + len(
        facts.causal_statements(kind=PRECONDITION)
    ) == len(facts.causal_statements())
    assert len(set(facts.causal_statements())) == len(facts.causal_statements())
    for statement in facts.causal_statements():
        # a bare form carries no cut; the documents write it through logical_form (WM.35)
        assert oracle.causal(with_cut(statement.to_json(), corpus.planner.truth.cuts)) is True


def stated_literal(literal: dict, record: dict, config) -> tuple | None:
    """A condition literal of the record as the corpus states it, ``(role, label, value)``: a
    feature or fluent literal as it is, and a numeric threshold literal as the positive numeric
    pole whose cut it is at (``> t`` at the point of the range at ``cut_high`` is the high pole,
    ``<= t`` at ``cut_low`` the low one; Jon's ruling WM.35). None for a numeric threshold
    that is not at a cut, which no word states (decision 23). The points are computed here from
    the record's ranges and the configuration's cuts, apart from the corpus."""
    if literal["kind"] not in ("feature", "fluent", "numeric"):
        return None  # a pair literal (WM.59) or a computed literal (stage d7): no statement
    if literal["kind"] != "numeric":
        return (literal["role"], literal["symbol"], literal["value"])
    low, high = next(s["range"] for s in record["symbols"] if s["label"] == literal["symbol"])
    if literal["operator"] == ">" and literal["threshold"] == low + config.cut_high * (high - low):
        return (literal["role"], literal["symbol"] + ".HIGH", True)
    if literal["operator"] == "<=" and literal["threshold"] == low + config.cut_low * (high - low):
        return (literal["role"], literal["symbol"] + ".LOW", True)
    return None


def literal_json(condition, config) -> dict:
    """A condition literal of a proposition as the JSON form writes it: a numeric pole records
    the language's cut for its side (WM.35)."""
    data = condition.to_json()
    if condition.numeric:
        side = condition.label.rsplit(".", 1)[1]
        data["cut"] = config.cut_high if side == "HIGH" else config.cut_low
    return data


def record_entries(record: dict, label: str, key: str, config) -> list[dict]:
    """The effects, or the Boolean precondition literals, of an event type's record that make
    causal statements: every effect but one under a numeric threshold condition that is not at
    the language's cut (decision 23 and WM.35; since stage b3b a conditional effect makes a
    conditional statement and a numeric effect a ``RAISES`` or ``LOWERS`` statement), and every
    literal but a numeric one."""
    entry = next(e for e in record["event_types"] if e["label"] == label)
    if key == "effects":
        return [
            e
            for e in entry["effects"]
            # a pair effect, and an effect under a pair or a computed condition, make no
            # statement (stage c4a; the pair effects' statements are stage c5a's, WM.59 for the
            # conditions; stage d7 says nothing about computed literals)
            if "pair_fluent" not in e
            and all(
                stated_literal(lit, record, config) is not None
                for lit in (e.get("condition") or {}).get("literals", [])
            )
        ]
    return [
        lit
        for lit in entry["precondition"]["literals"]
        if "threshold" not in lit and "pair_fluent" not in lit
    ]


def entry_key(entry: dict, record: dict, config) -> tuple:
    """What an effect or literal record states: its role, its fluent, its value (the direction
    of a numeric effect), and its condition as sorted literals, as the corpus states them."""
    if "amount" in entry:
        value = "raises" if entry["operator"] == "+=" else "lowers"
    else:
        value = entry["value"]
    literals = (entry.get("condition") or {}).get("literals", [])
    condition = tuple(sorted(stated_literal(lit, record, config) for lit in literals))
    return (entry["role"], entry["fluent"], value, condition)


def realizable(role: str, condition: tuple) -> bool:
    """Whether the grammar can say the condition in a statement about the role: a statement
    about the patient is an object relative, which holds one verb, so a fluent literal, a
    numeric pole literal, or a negated PROPERTY literal of the patient's role has no place in
    it (stage b3b, WM.35)."""
    if role != "patient":
        return True
    return not any(
        r == "patient"
        and (
            label.startswith("BOOLFL.")
            or label.startswith("NUMFL.")
            or (not value and label.startswith("PROPERTY."))
        )
        for r, label, value in condition
    )


@pytest.mark.slow
def test_no_causal_statement_is_true_by_a_conditional_effect(cases, runs) -> None:
    """Stage b1: an effect with a condition guarantees nothing after every event, so the
    statement about it is not enumerated, is judged false by ``Truth``, and is judged false by
    the oracle's independent re-reading of ``definition.json``. The default world has
    conditional effects at the default share."""
    case = cases("default")
    corpus = runs("default")
    facts, truth = corpus.planner.facts, corpus.planner.truth
    oracle = case.oracle()
    record = json.loads((case.folder / "definition.json").read_text(encoding="utf-8"))
    conditional = [
        (entry["label"], effect)
        for entry in record["event_types"]
        for effect in entry["effects"]
        if effect.get("condition")
    ]
    assert conditional, "the default world has conditional effects"
    listed = {
        (p.subject.event_type, p.subject.role, p.predicate.label, p.predicate.value)
        for p in facts.causal_statements(kind=EFFECT)
        if not p.subject.condition  # a conditional statement states its condition (b3b)
    }
    checked = 0
    for label, effect in conditional:
        if label not in facts.named or effect["fluent"] not in facts.base_fluents:
            continue
        key = (label, effect["role"], effect["fluent"], effect["value"])
        assert key not in listed, key
        statement = Proposition(
            CLASS,
            EventTerm(label, effect["role"]),
            Predicate(EFFECT, effect["fluent"], value=effect["value"]),
            True,
            NEC_ALL,
        )
        evaluation = truth.evaluate(statement)
        # the statement is well formed, and false: the entry is conditional
        if not evaluation.valid:
            assert "no binding is able" in evaluation.reason
            continue
        assert evaluation.true is False
        assert evaluation.grounding["with_entry"] < evaluation.grounding["event_types"]
        assert oracle.causal(statement.to_json()) is False
        checked += 1
    assert checked > 0
    # no sentence of the corpus and no true test item states one
    for _, sentence in causal_sentences(corpus):
        form = sentence.logical_form
        assert oracle.causal(form) is True
    for test_set in corpus.test_sets:
        if test_set.level in CAUSAL_LEVELS:
            for true, _ in test_set.pairs:
                assert oracle.causal(true.input["logical_form"]) is True


@pytest.mark.slow
def test_capped_causal_sets_keep_every_statement(runs) -> None:
    """Stage b1 (Jon's ruling 1 on stage a8): a causal set with more pairs than
    ``test_sets.size`` draws its pairs round-robin over its true statements, so every statement
    appears before any appears twice; both items carry the structured statement record."""
    corpus = runs("default")
    facts, truth = corpus.planner.facts, corpus.planner.truth
    size = corpus.config.test_sets.size
    capped = 0
    for test_set in corpus.test_sets:
        if test_set.level not in CAUSAL_LEVELS:
            continue
        kind = EFFECT if test_set.level == "causal_effect" else PRECONDITION
        for true, false in test_set.pairs:
            record = {"kind": kind, **true.meta["causal"]}
            assert true.meta["statement_record"] == record
            assert false.meta["statement_record"] == record
            assert record["event_type"] == true.proposition.subject.event_type
        every: dict = {}
        for true in facts.causal_statements(kind=kind):
            # every statement: those with pair literals and about place event types too (c5b)
            for false in false_items(facts, true, test_set.change):
                group = LAWLIKE if truth.observed(false) else ""
                if group == test_set.kind:
                    every.setdefault(true, []).append(false)
        if sum(len(v) for v in every.values()) <= size:
            continue
        capped += 1
        counts = Counter(true.proposition for true, _ in test_set.pairs)
        assert len(test_set.pairs) == size
        if len(every) <= size:
            assert set(counts) == set(every), test_set.name
        else:
            assert len(counts) == size
        # round after round: a statement whose pairs are all in the set ran out of them, and
        # every other statement has the number of the last full round, or one more when the
        # last, partial round reached it (a set whose pairs barely exceed the size exhausts
        # most statements, so their counts differ by more than one)
        rounds = max(counts.values())
        for statement, pairs in every.items():
            kept = counts.get(statement, 0)
            if kept == len(pairs):
                continue
            assert kept in (rounds - 1, rounds), (test_set.name, kept, rounds, len(pairs))
    assert capped > 0


# ---------------------------------------------------------------------------------------------
# Acceptance: the causal test sets
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", WORLDS)
def test_false_causal_items_are_false_under_nec_and_observed_marks_agree(cases, runs, name):
    case = cases(name)
    corpus = runs(name)
    oracle = case.oracle()
    scenes = list(scenes_json(corpus).values())
    world = corpus.planner.world
    facts = corpus.planner.facts
    kinds: Counter = Counter()
    pair_items = place_items = 0
    for test_set in corpus.test_sets:
        if test_set.level not in CAUSAL_LEVELS:
            continue
        kind = EFFECT if test_set.level == "causal_effect" else PRECONDITION
        for true, false in test_set.pairs:
            for item in (true, false):
                form = item.input["logical_form"]
                assert form["level"] == CLASS and "head" in form["subject"]
                assert form["predicate"]["kind"] == kind
                record_entry = {
                    "event_type": form["subject"]["event"],
                    "role": form["subject"]["role"],
                    "fluent": form["predicate"]["label"],
                }
                if "direction" in form["predicate"]:
                    record_entry["direction"] = form["predicate"]["direction"]
                else:
                    record_entry["value"] = form["predicate"]["value"]
                if "condition" in form["subject"]:
                    record_entry["condition"] = form["subject"]["condition"]
                label = form["predicate"]["label"]
                if is_pair_label(label) or is_same_label(label) or is_computed_pair_label(label):
                    # a pair or SAME (stage c5b), or a computed fact (stage d9b): the role of
                    # the literal's second argument
                    other = PATIENT if form["subject"]["role"] == AGENT else AGENT
                    record_entry["second"] = other
                assert "causal" not in form and item.meta["causal"] == record_entry
                assert item.input["document"] is None
                # a base fluent or a numeric fluent, or (since stage c5b) a pair literal: a
                # pair fluent, SAME on one, or SOME of one, with a preposition
                if is_computed_pair_label(label):
                    # a computed literal (stage d9b): a fact with a preposition
                    assert label in facts.computed_prepositions
                    pair_items += 1
                elif is_pair_literal_label(label):
                    assert pair_fluent_of_label(label) in facts.pair_prepositions
                    pair_items += 1
                else:
                    assert label in world.base_fluents or label in world.numeric_fluents
                place_items += world.is_place_event_type(form["subject"]["event"])
                # true by the definition, or false under NEC: the definition lacks the entry
                assert oracle.causal(form) is item.meta["truth"], form
            assert true.meta["observed"] is False
            # the observed mark, by the oracle's replay of every scene of the corpus
            observed = oracle.observed(false.input["logical_form"], scenes)
            assert false.meta["observed"] is observed
            assert (test_set.kind == LAWLIKE) == observed
            a, b = true.proposition, false.proposition
            if test_set.change == ROLE:
                assert not a.subject.event_type.startswith("EVENTTYPE1.")
                # the role swap never gives an item for a symmetric pair fluent or SAME (WM.41
                # and WM.75), nor for a place event type, whose statements are about the agent
                assert not a.subject.place_event(world)
                label = a.predicate.label
                assert not is_same_label(label)
                if is_pair_label(label):
                    assert not world.pair_fluent_info[label].symmetric
            elif test_set.change == EVENT_SWAP and a.subject.place_event(world):
                # another place event type with a verb (stage c5b)
                assert b.subject.place_event(world) and b.subject.event_type in facts.place_verbs
            elif test_set.change == EVENT_SWAP:
                info_a = world.event_types[a.subject.event_type]
                info_b = world.event_types[b.subject.event_type]
                assert (info_a.arity, info_a.level) == (info_b.arity, info_b.level)
            elif test_set.change == PREDICATE and a.predicate.pair_literal:
                # a pair literal keeps its kind: a pair, SAME, or SOME (stage c5b)
                kinds_of = (is_pair_label, is_same_label, is_some_label)
                assert [f(a.predicate.label) for f in kinds_of] == [
                    f(b.predicate.label) for f in kinds_of
                ]
            kinds[(test_set.level, test_set.change, test_set.kind)] += 1
    # since stage c5b the causal sets hold the statements with pair literals and about place
    # event types
    assert (pair_items > 0) == bool(facts.pair_prepositions)
    assert (place_items > 0) == bool(facts.place_verbs)
    for level in CAUSAL_LEVELS:
        for change in (PREDICATE, POLARITY, EVENT_SWAP):
            assert kinds[(level, change, "")] > 0, (level, change, kinds)
    if name == "default":
        assert kinds[("causal_effect", ROLE, "")] > 0
        assert sum(count for (_, _, kind), count in kinds.items() if kind == LAWLIKE) > 0
    if name in ("tiny", "default"):
        # the condition change: a conditional statement without its condition (stage b3b),
        # whenever the world has a stated conditional effect (the tiny world of stage d7b has
        # none at seed 1: its two conditions are a computed literal and a literal on the patient)
        stated = corpus.stats["causal"]["conditional_effects"]["stated"]
        assert (kinds[("causal_effect", "condition", "")] > 0) == (stated > 0), kinds


@pytest.mark.parametrize("name", WORLDS)
def test_the_causal_sets_pair_every_statement_with_every_valid_false_item(runs, name) -> None:
    """Stage a8 (Jon's ruling 3 on stage a7b): each true causal statement is paired with every
    valid false item of the set's change, the pairs are capped at ``test_sets.size``, both items
    record the statement they test, and the polarity change has no law-like twin."""
    corpus = runs(name)
    facts, truth = corpus.planner.facts, corpus.planner.truth
    size = corpus.config.test_sets.size
    by_group: dict = {}
    for test_set in corpus.test_sets:
        if test_set.level not in CAUSAL_LEVELS:
            continue
        assert len(test_set.pairs) <= size
        if test_set.change == POLARITY:
            assert test_set.kind != LAWLIKE
        kind = EFFECT if test_set.level == "causal_effect" else PRECONDITION
        for true, false in test_set.pairs:
            assert true.proposition.predicate.kind == kind
            assert true.proposition in facts.causal_statements(kind=kind)
            # the statement record is the true item's rendering, on both items
            assert true.meta["statement"] == true.input["propositional"]
            assert false.meta["statement"] == true.input["propositional"]
            assert true.meta["statement"].startswith("NEC(ALL(EVENT(EVENTVAR.1, ")
            by_group.setdefault((test_set.level, test_set.change, test_set.kind), []).append(
                (true.proposition, false.proposition)
            )
        stats = test_set.stats(corpus.planner.world)
        assert stats["true_statements"] == len({t.meta["statement"] for t, _ in test_set.pairs})
    # every pair of a true statement and a valid false item is in a set, when the set is not
    # capped; a capped set holds a subset, in enumeration order
    for level in CAUSAL_LEVELS:
        kind = EFFECT if level == "causal_effect" else PRECONDITION
        for change in (PREDICATE, POLARITY, EVENT_SWAP, ROLE):
            expected: dict = {}
            for true in facts.causal_statements(kind=kind):
                # every statement: since stage c5b those with pair literals and about place
                # event types are in the sets too
                for false in false_items(facts, true, change):
                    group = LAWLIKE if truth.observed(false) else ""
                    expected.setdefault(group, []).append((true, false))
            for group, pairs in expected.items():
                made = by_group.get((level, change, group), [])
                if len(pairs) <= size:
                    assert made == pairs, (level, change, group)
                else:
                    assert len(made) == size
                    positions = [pairs.index(pair) for pair in made]
                    assert positions == sorted(positions) and len(set(positions)) == size
            for group in ("", LAWLIKE):
                if group not in expected:
                    assert by_group.get((level, change, group), []) == []
    # the same configuration and seed give the same pairs
    again = TestSetBuilder(corpus.planner, corpus.documents).build()
    for a, b in zip(corpus.test_sets, again, strict=True):
        if a.level in CAUSAL_LEVELS:
            assert [(t.proposition, f.proposition) for t, f in a.pairs] == [
                (t.proposition, f.proposition) for t, f in b.pairs
            ]
            assert [(t.meta, f.meta) for t, f in a.pairs] == [(t.meta, f.meta) for t, f in b.pairs]


@pytest.mark.slow
def test_the_causal_sets_are_capped_at_the_size(runs) -> None:
    corpus = runs("default", test_sets={"size": 3})
    facts = corpus.planner.facts
    for test_set in corpus.test_sets:
        if test_set.level in CAUSAL_LEVELS:
            assert len(test_set.pairs) <= 3
    # the default world has more effect statements than the test runs' size of 30, so the
    # predicate set is full and, under the stratified draw of stage b1, every kept pair tests
    # another statement; a size above the number of statements lets a statement recur
    full = runs("default")
    size = full.config.test_sets.size
    predicate = next(s for s in full.test_sets if s.name == "causal_effect_predicate")
    assert len(predicate.pairs) == size
    assert len({t.meta["statement"] for t, _ in predicate.pairs}) == len(predicate.pairs)
    statements = len(facts.causal_statements(kind=EFFECT))
    assert statements > size
    wide = runs("default", test_sets={"size": statements + 20})
    predicate = next(s for s in wide.test_sets if s.name == "causal_effect_predicate")
    counts = Counter(t.meta["statement"] for t, _ in predicate.pairs)
    assert len(predicate.pairs) == statements + 20 or len(counts) == len(
        {p for p in facts.causal_statements(kind=EFFECT)}
    )
    assert max(counts.values()) > 1 and max(counts.values()) - min(counts.values()) <= 1


@pytest.mark.slow
def test_an_observed_false_item_held_of_every_event_in_the_scenes(runs) -> None:
    corpus = runs("default")
    truth = corpus.planner.truth
    found = 0
    for test_set in corpus.test_sets:
        if test_set.level not in CAUSAL_LEVELS or test_set.kind != LAWLIKE:
            continue
        for _, false in test_set.pairs:
            subject, predicate = false.proposition.subject, false.proposition.predicate
            below = set(truth.world.event_types_below(subject.event_type))
            offset = 1 if predicate.kind == EFFECT else 0
            events = 0
            for scene in corpus.planner.scenes:
                for event in truth.events_of(scene.label):
                    if event.type not in below:
                        continue
                    entity = event.agent if subject.role == AGENT else event.patient
                    # a conditional item is about the events under its condition (stage b3b)
                    if not truth.condition_held(scene.label, event, subject.condition):
                        continue
                    events += 1
                    if predicate.numeric:
                        # a numeric statement is about the effect: the event's own recorded
                        # change has its direction (stage b3b)
                        assert truth.recorded_direction(scene.label, event, entity, predicate)
                        continue
                    if predicate.pair_literal:
                        # a pair literal (stage c5b), from the replayed pairs
                        other = event.patient if subject.role == AGENT else event.agent
                        held = truth.pair_literal_held(
                            scene.label, event.step + offset, predicate.label, entity, other
                        )
                        assert held == predicate.value
                        continue
                    value = truth.fluent_value(
                        scene.label, event.step + offset, entity, predicate.label
                    )
                    assert value == predicate.value
            assert events > 0  # the mark is never vacuous
            found += 1
    assert found > 0


# ---------------------------------------------------------------------------------------------
# Acceptance: descriptions, and the renderings parse back
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", WORLDS)
def test_descriptions_in_the_logical_form_and_the_rendering(runs, name) -> None:
    corpus = runs(name)
    mode = corpus.config.propositional_referents
    described = plain = 0
    for document in corpus.documents:
        for sentence in document.sentences:
            form = json.loads(json.dumps(sentence.logical_form))
            plan = sentence.plan
            if sentence.proposition.level == CLASS:
                assert "descriptive" not in json.dumps(form)
                continue
            # every mention says whether it describes: a definite mention does, an indefinite
            # one and a pronoun do not
            # in the backward frame (stage d8b, WM.80) the pair's second argument is the
            # subject, while the logical form is the forward fact
            mentions = mentions_of(form, sentence.frame == BACKWARD)
            phrases = plan.noun_phrases()
            assert len(mentions) == len(phrases)
            for mention, phrase in zip(mentions, phrases, strict=True):
                assert mention["descriptive"] is (phrase.determiner == "the")
                assert mention["descriptive"] is is_descriptive(phrase)
                if phrase.pronoun:
                    assert mention["descriptive"] is False
            # the marked rendering parses back to the full logical form, and the omitted one
            # to the logical form with its descriptions removed
            marked = sentence.propositional
            assert marked == propositional(form, mode, "marked")
            parsed = parse_propositional(marked)
            assert parsed == formula(form, mode) and write(parsed) == marked
            omitted = propositional(form, mode, "omitted")
            parsed_omitted = parse_propositional(omitted)
            assert parsed_omitted == assertion(form, mode) == formula(form, mode, "omitted")
            assert write(parsed_omitted) == omitted
            names = document.referents if mode == "local" else None
            assert proposition_of(parsed, corpus.planner.world, names) == stated_fact(
                sentence.proposition
            )
            assert proposition_of(parsed_omitted, corpus.planner.world, names) == stated_fact(
                sentence.proposition
            )
            if isinstance(parsed[0], Described):
                described += 1
                assert marked.startswith("{") and "} " in marked
                assert omitted == marked.split("} ", 1)[1]
                assert parsed[1:] == parsed_omitted
                # the braces hold what the descriptive mentions contribute
                assert all(m["descriptive"] for m in mentions if m["noun"] is not None) or any(
                    not m["descriptive"] for m in mentions
                )
            else:
                plain += 1
                assert "{" not in marked and omitted == marked
                assert parsed == parsed_omitted
            # the tree reads back as the plan, descriptions and all
            record = sentence.sentence
            assert (
                interpret(record.tree, corpus.planner.lexicon, record.referents, record.events)
                == plan
            )
    assert described > 20 and plain > 20


def mentions_of(form: dict, backward: bool = False) -> list[dict]:
    """The mentions of a logical form in the order of the sentence's noun phrases: the subject
    and its clauses' referents, then the patient and its; the other way round for a sentence in
    the backward frame."""
    found: list[dict] = []

    def visit(mention: dict) -> None:
        found.append(mention)
        for clause in mention.get("clauses", ()):
            other = clause.get("agent") or clause.get("patient")
            if other is not None:
                visit(other)

    order = [form["subject"]]
    if "patient" in form["predicate"]:
        order.append(form["predicate"]["patient"])
    for mention in reversed(order) if backward else order:
        visit(mention)
    return found


@pytest.mark.slow
def test_the_descriptions_setting_changes_the_propositional_rendering_only(runs) -> None:
    marked = runs("default", 150)
    omitted = runs("default", 150, renderings={"propositional": {"descriptions": "omitted"}})
    changed = 0
    for a, b in zip(marked.documents, omitted.documents, strict=True):
        assert a.to_json().keys() == b.to_json().keys()
        for x, y in zip(a.sentences, b.sentences, strict=True):
            left, right = x.to_json(), y.to_json()
            assert {k: v for k, v in left.items() if k != "propositional"} == {
                k: v for k, v in right.items() if k != "propositional"
            }
            if left["propositional"] != right["propositional"]:
                changed += 1
                assert left["propositional"].startswith("{")
                assert "{" not in right["propositional"]
                assert right["propositional"] == left["propositional"].split("} ", 1)[1]
    assert changed > 50
    for s, t in zip(marked.test_sets, omitted.test_sets, strict=True):
        assert s.name == t.name and len(s.pairs) == len(t.pairs)
        for x, y in zip(s.items, t.items, strict=True):
            assert x.meta == y.meta
            assert {k: v for k, v in x.input.items() if k != "propositional"} == {
                k: v for k, v in y.input.items() if k != "propositional"
            }
            assert "{" not in y.input["propositional"]
    # test items are definite mentions, so their renderings carry braces when marked
    assert any("{" in item.input["propositional"] for s in marked.test_sets for item in s.items)
    with pytest.raises(ConfigError, match="renderings.propositional.descriptions"):
        runs("tiny", 5, renderings={"propositional": {"descriptions": "braces"}})


@pytest.mark.slow
def test_seen_counts_descriptions_by_default_and_not_with_the_setting(runs) -> None:
    # 600 documents: in the default world of stage b1 (with its conditional effects) the
    # 200-document run has no item seen through a description alone
    counted = runs("default", 600)
    uncounted = runs("default", 600, test_sets={"size": 30, "seen": {"descriptions": False}})
    # the documents are the same; only the seen marks can differ, and only downward
    assert [d.to_json() for d in counted.documents] == [d.to_json() for d in uncounted.documents]
    stated_all = stated_propositions(counted.documents)
    stated_asserted = stated_propositions(counted.documents, descriptions=False)
    assert stated_asserted < stated_all
    fewer = 0
    for s, t in zip(counted.test_sets, uncounted.test_sets, strict=True):
        assert s.name == t.name
        for x, y in zip(s.items, t.items, strict=True):
            assert x.input == y.input and x.proposition == y.proposition
            assert {k: v for k, v in x.meta.items() if k != "seen"} == {
                k: v for k, v in y.meta.items() if k != "seen"
            }
            assert y.meta["seen"] <= x.meta["seen"]
            fewer += x.meta["seen"] and not y.meta["seen"]
            # an item is seen when its proposition is among what the documents state
            assert y.meta["seen"] == (y.truth and stated_form(y.proposition) in stated_asserted)
    assert fewer > 0
    # what a description says of its referent is not stated without the setting
    for document in counted.documents:
        for sentence in document.sentences:
            if sentence.proposition.level == CLASS:
                continue
            for phrase in sentence.plan.noun_phrases():
                if phrase.noun is None:
                    continue
                member = Proposition("instance", phrase.referent, Predicate("member", phrase.noun))
                assert member in stated_all
                if not is_descriptive(phrase):
                    assert member in stated_asserted


def stated_form(proposition: Proposition) -> Proposition:
    import dataclasses

    if proposition.level == "event":
        return dataclasses.replace(proposition, event=None, aspect="simple")
    return proposition


# ---------------------------------------------------------------------------------------------
# Acceptance: which item of a state pair changed
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", WORLDS)
def test_the_record_of_which_state_item_changed_agrees_with_the_history(cases, runs, name):
    corpus = runs(name)
    oracle = cases(name).oracle()
    scenes = scenes_json(corpus)
    seen: Counter = Counter()
    for test_set in corpus.test_sets:
        if test_set.level != "state":
            continue
        counts: Counter = Counter()
        for true, false in test_set.pairs:
            marks = []
            for item in (true, false):
                form = item.input["logical_form"]
                patient = form["predicate"].get("patient")
                changed = oracle.changed(
                    scenes[form["scene"]],
                    form["subject"]["instance"],
                    form["predicate"]["label"],
                    form["predicate"].get("cut"),
                    None if patient is None else patient["instance"],
                )
                assert item.meta["changed"] == changed
                marks.append(changed)
            expected = {
                (True, True): BOTH_ITEMS,
                (True, False): TRUE_ITEM,
                (False, True): FALSE_ITEM,
                (False, False): None,
            }[tuple(marks)]
            assert true.meta["changed_item"] == false.meta["changed_item"] == expected
            assert (expected is None) == (test_set.kind == "unchanged")
            counts[expected or "neither"] += 1
            seen[expected] += 1
        stats = corpus.stats["test_sets"][test_set.name]
        assert stats["pairs_by_changed_item"] == {
            kind: counts[kind] for kind in ("true_item", "false_item", "both", "neither")
        }
        assert sum(stats["pairs_by_changed_item"].values()) == len(test_set.pairs)
    assert seen[TRUE_ITEM] > 0 and seen[FALSE_ITEM] > 0 and seen[None] > 0, seen
    for test_set in corpus.test_sets:
        if test_set.level != "state":
            assert all("changed_item" not in item.meta for item in test_set.items)


# ---------------------------------------------------------------------------------------------
# The documents, the statistics, and the settings
# ---------------------------------------------------------------------------------------------


@pytest.mark.slow
def test_feature_documents_about_event_types_and_fluents(runs) -> None:
    corpus = runs("default", 300, **MANY)
    facts = corpus.planner.facts
    topics: Counter = Counter()
    for document in corpus.documents:
        if document.type != "encyclopedic_feature":
            continue
        topic = document.topic
        causal = [s for s in document.sentences if s.proposition.causal]
        others = [s for s in document.sentences if not s.proposition.causal]
        if topic in facts.base_fluents or topic in facts.numeric_fluents:
            # a document about a fluent: the event types that set it, clear it, and need it
            # (raise it and lower it, for a numeric fluent, stage b3b), one causal statement
            # per sentence, up to its drawn length or the statements about its fluent (stage
            # a8, Jon's ruling 1 on stage a7b)
            topics["fluent"] += 1
            assert causal and not others
            assert all(s.proposition.predicate.label == topic for s in causal)
            statements = facts.causal_statements(fluent=topic)
            assert len(document.sentences) == min(document.drawn_length, len(statements))
        elif topic in facts.verbs or topic in facts.features[CAN] or topic in facts.place_verbs:
            # an event type between entities, or (stage c5b) a place event type
            topics["event_type"] += 1
            assert all(s.proposition.subject.event_type == topic for s in causal)
        elif topic in facts.pair_prepositions:
            # a document about a pair fluent (stage c5b): statements alone, its profile
            # statement and the causal statements whose literal reads it
            topics["pair_fluent"] += 1
            # its profile statements and, since stage d9b, its link statements
            assert all(s.proposition.profile or s.proposition.link for s in others)
            assert all(pair_fluent_of_label(s.proposition.predicate.label) == topic for s in causal)
            statements = facts.causal_statements(pair_fluent=topic)
            profile = facts.profile_statements(topic)
            assert len(document.sentences) == min(
                document.drawn_length, len(statements) + len(profile)
            )
        else:
            topics["feature"] += 1
            assert not causal
        # a document says each causal statement once
        said = [s.proposition for s in causal]
        assert len(set(said)) == len(said)
    assert topics["fluent"] >= 2 and topics["event_type"] > 10 and topics["feature"] > 10, topics


@pytest.mark.slow
def test_the_causal_statement_rate_is_a_setting(runs) -> None:
    def counts(rate: float) -> Counter:
        corpus = runs("default", 200, propositions={"causal_statement_rate": rate})
        found: Counter = Counter()
        for document in corpus.documents:
            if document.type != "encyclopedic_feature":
                continue
            topic = document.topic
            facts = corpus.planner.facts
            statements_only = (
                topic in facts.base_fluents
                or topic in facts.numeric_fluents
                or topic in facts.pair_prepositions
            )
            if statements_only:
                # a document about a fluent, or (stage c5b) about a pair fluent, holds
                # statements alone, whatever the rate
                found["fluent_documents"] += 1
                found["fluent_sentences"] += len(document.sentences)
            else:
                found["sentences"] += len(document.sentences)
                found["causal"] += sum(s.proposition.causal for s in document.sentences)
        return found

    none = counts(0.0)
    assert none["causal"] == 0
    low, high = counts(0.2), counts(0.9)
    assert 0 < low["causal"] < high["causal"]
    assert low["causal"] / low["sentences"] < high["causal"] / high["sentences"]
    # the rate applies to documents about event types and categories only: a document about a
    # fluent holds causal statements alone at any rate, and says the same at every rate
    assert none["fluent_documents"] == low["fluent_documents"] == high["fluent_documents"] > 0
    assert none["fluent_sentences"] == low["fluent_sentences"] == high["fluent_sentences"] > 0
    with pytest.raises(ConfigError, match="propositions.causal_statement_rate"):
        runs("tiny", 5, propositions={"causal_statement_rate": 2})


@pytest.mark.slow
def test_the_statistics_count_causal_sentences(runs) -> None:
    corpus = runs("default", 200, **MANY)
    block = corpus.stats["causal"]
    sentences = [s for d in corpus.documents for s in d.sentences if s.proposition.causal]
    assert block["causal_sentences"] == len(sentences) > 0
    assert block["effect_sentences"] == sum(
        s.proposition.predicate.kind == EFFECT for s in sentences
    )
    assert block["precondition_sentences"] == sum(
        s.proposition.predicate.kind == PRECONDITION for s in sentences
    )
    assert block["effect_sentences"] + block["precondition_sentences"] == block["causal_sentences"]
    assert all(s.section == CAUSAL for s in sentences)
    assert corpus.stats["sentences"]["by_section"][CAUSAL] == len(sentences)
    # a causal sentence is a class-level nec_all sentence in the quantifier mix
    assert corpus.stats["quantifiers"]["stated"]["nec_all"]["count"] >= len(sentences)
    assert corpus.stats["ambiguity"]["readings"]["causal"] == len(sentences)


@pytest.mark.slow
def test_readings_and_renderings_of_causal_sentences(runs) -> None:
    corpus = runs("default", 200, **MANY)
    lexicon = corpus.planner.lexicon
    operators: Counter = Counter()
    for _, sentence in causal_sentences(corpus):
        assert sentence.readings[0] == "causal" and "generic" not in sentence.readings
        # the quantifier readings of the words follow: "all" allows nec_all, the bare plural
        # nec_all and most
        if sentence.plan.bare_plural:
            assert sentence.readings[1:] == ("nec_all", "most")
        else:
            assert sentence.readings[1:] == ("nec_all",)
        text = sentence.propositional
        assert text.startswith("NEC(ALL(EVENT(EVENTVAR.1, ")
        parsed = parse_propositional(text)
        (main,) = parsed
        assert isinstance(main, Quantified) and main.quantifier == NEC_ALL
        assert isinstance(main.restrictor[0], BoundEvent) and isinstance(main.scope, Temporal)
        predicate = sentence.proposition.predicate
        if predicate.direction is not None:
            expected = "RAISES" if predicate.direction == "raises" else "LOWERS"
        else:
            expected = "AFTER" if predicate.kind == EFFECT else "BEFORE"
        assert main.scope.operator == expected
        assert proposition_of(parsed, corpus.planner.world) == sentence.proposition
        assert Proposition.from_json(sentence.logical_form) == sentence.proposition
        operators[main.scope.operator] += 1
        record = sentence.sentence
        assert all(e is None for e in record.events)  # no verb phrase reports an event
        read = interpret(record.tree, lexicon, record.referents, record.events, NEC_ALL)
        assert read == sentence.plan
        assert tuple(leaves(record.tree)) == record.tokens
        # the words: the generic noun, the event's verb, become or the copula with before
        glosses = [lexicon.lexeme(token_parts(t)[0]).gloss for t in record.tokens]
        assert glosses.count("THING") >= 1 and "that" in glosses
        assert "can" not in glosses
        # a fluent or a numeric condition (WM.35) is said with "before"
        fluent_condition = any(c.timed for c in sentence.proposition.subject.condition)
        if sentence.proposition.predicate.kind == EFFECT:
            # "before" stands in the subject's relative clause with a fluent condition (b3b)
            assert "become" in glosses and (BEFORE_WORD in glosses) == fluent_condition
        else:
            assert glosses[-1] == BEFORE_WORD and "is" in glosses and "become" not in glosses
    assert operators["AFTER"] > 5 and operators["BEFORE"] > 2


def test_the_grammar_of_causal_statements(cases) -> None:
    tiny = cases("tiny")
    world = tiny.world
    fluent = world.base_fluents[0]
    unary, binary = world.unary[0], world.binary_leaves[0]

    def say(plan: SentencePlan, **settings) -> tuple[str, list]:
        config = tiny.config(**settings)
        lexicon = build_lexicon(config, world, Streams(config.seed))
        realizer = Realizer(config, lexicon, Streams(config.seed), world)
        check_plan(plan, world)
        sentence = realizer.realize(plan, Streams(7).grammar)
        assert (
            interpret(sentence.tree, lexicon, sentence.referents, sentence.events, NEC_ALL) == plan
        )
        assert sentence.events == (None, None)
        return realizer.conceptual(sentence.tokens), list(readings(sentence.tree, lexicon, config))

    agent = event_phrase_of(world, EventTerm(binary, AGENT), "all")
    patient = event_phrase_of(world, EventTerm(binary, PATIENT))
    sleeper = event_phrase_of(world, EventTerm(unary, AGENT))
    effect = Predication(EFFECT, fluent, True)
    cleared = Predication(EFFECT, fluent, False)
    needs = Predication(PRECONDITION, fluent, True)
    lacks = Predication(PRECONDITION, fluent, False)
    assert say(SentencePlan(agent, effect, NEC_ALL)) == (
        f"ALL THING THAT {binary} THING BECOME {fluent}",
        ["causal", "nec_all"],
    )
    assert say(SentencePlan(patient, cleared, NEC_ALL)) == (
        f"THING THAT THING {binary} BECOME NOT {fluent}",
        ["causal", "nec_all", "most"],
    )
    assert say(SentencePlan(sleeper, needs, NEC_ALL)) == (
        f"THING THAT {unary} IS {fluent} BEFORE",
        ["causal", "nec_all", "most"],
    )
    assert say(SentencePlan(patient, lacks, NEC_ALL)) == (
        f"THING THAT THING {binary} IS NOT {fluent} BEFORE",
        ["causal", "nec_all", "most"],
    )
    # where "before" stands is a word-order setting
    first = {"grammar": {"word_order": {"before": "before_predicate"}}}
    assert say(SentencePlan(sleeper, lacks, NEC_ALL), **first)[0] == (
        f"THING THAT {unary} BEFORE IS NOT {fluent}"
    )
    # with number on, the generic noun is plural and the clause's verb agrees; the tense is the
    # present, so nothing marks it
    number = {"grammar": {"morphology": {"number": {"enabled": True}, "tense": {"enabled": True}}}}
    assert say(SentencePlan(agent, effect, NEC_ALL), **number)[0] == (
        f"ALL THING-PLURAL THAT {binary}-PLURAL THING-PLURAL BECOME {fluent}"
    )
    assert say(SentencePlan(sleeper, needs, NEC_ALL), **number)[0] == (
        f"THING-PLURAL THAT {unary}-PLURAL ARE {fluent} BEFORE"
    )
    # the plan says the proposition
    proposition = SentencePlan(patient, cleared, NEC_ALL).proposition()
    assert proposition == Proposition(
        CLASS, EventTerm(binary, PATIENT), Predicate(EFFECT, fluent, value=False), True, NEC_ALL
    )
    assert proposition.causal and proposition.causal_record() == {
        "event_type": binary,
        "role": PATIENT,
        "fluent": fluent,
        "value": False,
    }
    assert logical_form(SentencePlan(patient, cleared, NEC_ALL), proposition)["subject"] == {
        "head": "THING",
        "event": binary,
        "role": PATIENT,
    }


def test_causal_plans_the_grammar_rejects(cases) -> None:
    world = cases("tiny").world
    fluent, unary, binary = world.base_fluents[0], world.unary[0], world.binary_leaves[0]
    things = NounPhrase(CLASS_NP, "THING", "THING")
    bound = Predication(VERB, binary, True, things, EVENT_VARIABLE, PRESENT)
    subject = NounPhrase(CLASS_NP, "THING", "THING", None, (), RelativeClause((bound,)))
    good = SentencePlan(subject, Predication(EFFECT, fluent), NEC_ALL)
    check_plan(good, world)
    bad = [
        SentencePlan(subject, Predication(EFFECT, fluent)),  # nec_all
        SentencePlan(subject, Predication(EFFECT, fluent), "most"),
        SentencePlan(things, Predication(EFFECT, fluent), NEC_ALL),  # no event clause
        SentencePlan(  # a capacity clause, not an event
            NounPhrase(
                CLASS_NP,
                "THING",
                "THING",
                None,
                (),
                RelativeClause((Predication(VERB, binary, True, things),)),
            ),
            Predication(EFFECT, fluent),
            NEC_ALL,
        ),
        SentencePlan(  # the other participant is the bare generic noun
            NounPhrase(
                CLASS_NP,
                "THING",
                "THING",
                None,
                (),
                RelativeClause(
                    (
                        Predication(
                            VERB,
                            binary,
                            True,
                            NounPhrase(CLASS_NP, "CATEGORY.1", "CATEGORY.1"),
                            EVENT_VARIABLE,
                            PRESENT,
                        ),
                    )
                ),
            ),
            Predication(EFFECT, fluent),
            NEC_ALL,
        ),
        SentencePlan(subject, Predication(EFFECT, fluent, object=things), NEC_ALL),
        SentencePlan(subject, Predication(EFFECT, fluent, tense="past"), NEC_ALL),
        SentencePlan(  # the clause's verb is in the present tense
            NounPhrase(
                CLASS_NP,
                "THING",
                "THING",
                None,
                (),
                RelativeClause((Predication(VERB, binary, True, things, EVENT_VARIABLE, "past"),)),
            ),
            Predication(EFFECT, fluent),
            NEC_ALL,
        ),
        SentencePlan(  # an effect is the predicate of a causal statement, never of a clause
            NounPhrase(INSTANCE_NP, world.instances[0], world.instance_leaf[0], "the"),
            Predication(EFFECT, fluent),
            None,
        ),
    ]
    for plan in bad:
        with pytest.raises(GrammarError):
            check_plan(plan, world)
    # a bound verb outside a causal statement
    with pytest.raises(GrammarError):
        check_plan(SentencePlan(subject, Predication(CAN, unary), NEC_ALL), world)


def test_causal_propositions_the_truth_tests_reject(cases) -> None:
    tiny = cases("tiny")
    truth = tiny.facts().truth
    world = tiny.world
    unary, binary = world.unary[0], world.binary_leaves[0]
    fluent = world.base_fluents[0]

    def judge(**fields):
        base = {
            "level": CLASS,
            "subject": EventTerm(binary, AGENT),
            "predicate": Predicate(EFFECT, fluent, value=True),
            "polarity": True,
            "quantifier": NEC_ALL,
        }
        return truth.evaluate(Proposition(**{**base, **fields}))

    assert judge().valid
    assert judge().grounding["test"] == "definition"
    if world.derived_fluents:
        derived = judge(predicate=Predicate(EFFECT, world.derived_fluents[0], value=True))
        assert not derived.valid and "derived" in derived.reason
    assert not judge(subject=EventTerm(unary, PATIENT)).valid  # a one-place event type
    assert not judge(subject=EventTerm("EVENTTYPE2.9.9", AGENT)).valid
    assert not judge(quantifier="all").valid
    assert not judge(quantifier="most").valid
    assert not judge(polarity=False).valid
    assert not judge(predicate=Predicate(EFFECT, fluent)).valid  # a value is needed
    assert not judge(predicate=Predicate(EFFECT, fluent, patient="CATEGORY.1", value=True)).valid
    assert not judge(
        predicate=Predicate("property", world.features["property"][0], value=True)
    ).valid
    # a numeric effect (stage b2) makes no statement: a numeric fluent is no base fluent of
    # the corpus
    numeric = next(
        (e for et in world.definition.event_types for e in et.effects if e.numeric), None
    )
    if numeric is not None:
        rejected = judge(
            subject=EventTerm(binary, AGENT),
            predicate=Predicate(EFFECT, numeric.fluent, value=True),
        )
        assert not rejected.valid and "has a direction" in rejected.reason
    # the truth: the definition has the entry, or not
    record = world.definition.event_type(binary)
    for effect in record.effects:
        if effect.numeric:
            continue
        found = judge(
            subject=EventTerm(binary, effect.role),
            predicate=Predicate(EFFECT, effect.fluent, value=effect.value),
        )
        assert found.valid and found.true
        flipped = judge(
            subject=EventTerm(binary, effect.role),
            predicate=Predicate(EFFECT, effect.fluent, value=not effect.value),
        )
        assert flipped.valid and not flipped.true


def test_the_function_word_before(cases, runs) -> None:
    corpus = runs("tiny")
    lexicon = corpus.planner.lexicon
    # them (stage c5a) is appended after than, so the words before it keep their order
    assert FUNCTION_WORDS[-4:] == ("become", BEFORE_WORD, "than", "them")

    before = lexicon.function_word(BEFORE_WORD)
    assert before.concept == "BEFORE" and not before.content
    # appended after become: the words before it keep their labels
    glosses = [x.gloss for x in lexicon.function_lexemes]
    assert glosses.index(BEFORE_WORD) == glosses.index("become") + 1
    from semantic_world.corpus.request import wordform_request

    request = wordform_request(corpus)
    assert BEFORE_WORD in request["function_words"]
    assert len(request["function_words"]) == len(lexicon.function_lexemes)


def test_the_renderings_of_the_specification_examples(cases) -> None:
    world = cases("tiny").world
    catch = "NEC(ALL(EVENT(EVENTVAR.1, EVENTTYPE2.1.2(VAR.1, VAR.2)), AFTER(EVENTVAR.1, BOOLFL.3(VAR.2))))"
    parsed = parse_propositional(catch)
    assert write(parsed) == catch
    assert proposition_of(parsed, world) == Proposition(
        CLASS,
        EventTerm("EVENTTYPE2.1.2", PATIENT),
        Predicate(EFFECT, "BOOLFL.3", value=True),
        True,
        NEC_ALL,
    )
    awake = "NEC(ALL(EVENT(EVENTVAR.1, EVENTTYPE2.1.2(VAR.1, VAR.2)), BEFORE(EVENTVAR.1, BOOLFL.1(VAR.1))))"
    assert proposition_of(parse_propositional(awake), world) == Proposition(
        CLASS,
        EventTerm("EVENTTYPE2.1.2", AGENT),
        Predicate(PRECONDITION, "BOOLFL.1", value=True),
        True,
        NEC_ALL,
    )
    cleared = (
        "NEC(ALL(EVENT(EVENTVAR.1, EVENTTYPE1.3(VAR.1)), AFTER(EVENTVAR.1, NOT BOOLFL.3(VAR.1))))"
    )
    proposition = proposition_of(parse_propositional(cleared), world)
    assert proposition.subject == EventTerm("EVENTTYPE1.3", AGENT)
    assert proposition.predicate == Predicate(EFFECT, "BOOLFL.3", value=False)
    assert propositional(proposition.to_json()) == cleared
    # the descriptions of the specification's table
    furry = "{CATEGORY.1.3.2(REF.1) AND PROPERTY.12(REF.1)} PART.4(REF.1)"
    parsed = parse_propositional(furry)
    assert isinstance(parsed[0], Described) and len(parsed) == 2 and write(parsed) == furry
    assert proposition_of(parsed, world, {"REF.1": "INSTANCE.1.3.2.5"}) == Proposition(
        "instance", "INSTANCE.1.3.2.5", Predicate("part", "PART.4")
    )
    legs = parse_propositional("PART.4(REF.1)")
    assert len(legs) == 1 and proposition_of(legs, world) == proposition_of(parsed, world)


def test_the_tiny_corpus_holds_every_new_thing(runs) -> None:
    corpus = runs("tiny", 20)
    assert any(s.proposition.causal for d in corpus.documents for s in d.sentences)
    assert any("{" in s.propositional for d in corpus.documents for s in d.sentences)
    names = [s.name for s in corpus.test_sets]
    # the causal sets: both kinds by the four changes, each with a law-like twin but the
    # polarity swap, which is never observed, and the condition change of the effect
    # statements (stage b3b)
    expected = [
        name
        for level in CAUSAL_LEVELS
        for change in (PREDICATE, POLARITY, EVENT_SWAP, ROLE)
        + (("condition",) if level == "causal_effect" else ())
        for name in (
            [f"{level}_{change}"] + ([] if change == POLARITY else [f"{level}_{change}_{LAWLIKE}"])
        )
    ]
    assert [n for n in names if n.startswith("causal")] == expected
    assert TEMPLATE[-1] == CAUSAL
