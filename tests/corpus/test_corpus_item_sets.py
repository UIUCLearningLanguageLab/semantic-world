"""Stage 6 acceptance tests: the test sets.

Every true item is true and every false item is false, by the engine's truth tests and by the
independent oracle. A false item differs from its true item by exactly one change. The two items
of a pair never differ in the format of their model-facing fields. An event item names only its
scene. An instance-level or event-level item continues a document. The law-like items, the
possible false events, and the impossible false events have test sets of their own.
"""

from __future__ import annotations

import dataclasses
import json
import re
from collections import Counter

import numpy as np
import pytest

from semantic_world.corpus import Streams, parse_propositional, proposition_of, propositional
from semantic_world.corpus.config import CONCEPT_TYPES, ConfigError
from semantic_world.corpus.errors import CorpusError
from semantic_world.corpus.histories import happened_in, scene_events, scene_of
from semantic_world.corpus.planner import Planner
from semantic_world.corpus.propositions import (
    ABLE_NOW,
    CAN,
    CLASS,
    COMPARATIVE,
    COMPUTED_STATE,
    COUNT_KIND,
    EVENT,
    EXACT,
    FEATURE_KINDS,
    INSTANCE,
    NEC_ALL,
    NEC_NO,
    PAIR_STATE,
    PART_KINDS,
    PART_PROPERTY_KIND,
    PLACE_EVENT,
    SIMPLE,
    STATE,
    VERB,
    Count,
    Predicate,
    Proposition,
)
from semantic_world.corpus.realize import leaves, preorder
from semantic_world.corpus.testsets import (
    BLOCKED,
    CAUSAL_LEVELS,
    CHANGES,
    EVENT_SWAP,
    FORM,
    IMPOSSIBLE,
    INPUT_FIELDS,
    INSTANCE_COMPARISON,
    LAWLIKE,
    LINK_LEVEL,
    OBJECT,
    PART_KIND,
    PART_PROPERTY,
    POLARITY,
    POSSIBLE,
    PREDICATE,
    PROFILE_LEVEL,
    QUANTIFIER,
    ROLE,
    STATE_COMPARISON,
    SUBJECT,
    TestSetBuilder,
    build_test_sets,
    candidates,
    falsify,
    format_differences,
    happened,
    input_problems,
    law_like,
    notation,
    set_names,
    stated_propositions,
)
from semantic_world.corpus.world import is_part_property, part_and_property

COUNTED_LITERAL = re.compile(r"^(COUNT\.PART\.\d+) (==|>=|<=) (\d+)$")
"""A counted literal of a mention's restriction as a logical form writes it (stage d10a)."""

WORLDS = ("tiny", pytest.param("default", marks=pytest.mark.slow), "deep", "still")
ALL_SETS = (
    "class_predicate",
    "class_predicate_lawlike",
    "class_subject",
    "class_subject_lawlike",
    "class_quantifier",
    "class_quantifier_lawlike",
    "class_role",
    "class_part_property",  # stage d10a: the part sets
    "class_part_property_lawlike",
    "class_part_kind",
    "class_part_kind_lawlike",
    "instance_predicate",
    "instance_subject",
    "instance_role",
    "instance_part_property",
    "instance_part_kind",
    "instance_comparison_predicate",
    "instance_comparison_role",
    "event_predicate_possible",
    "event_predicate_blocked",
    "event_predicate_impossible",
    "event_subject_possible",
    "event_subject_blocked",
    "event_subject_impossible",
    "event_role_possible",
    "event_role_blocked",
    "event_role_impossible",
    "event_object_possible",
    "event_object_blocked",
    "event_object_impossible",
    "state_predicate_changed",
    "state_predicate_unchanged",
    "state_subject_changed",
    "state_subject_unchanged",
    "state_role_changed",
    "state_role_unchanged",
    "state_object_changed",
    "state_object_unchanged",
    "state_frame_changed",
    "state_frame_unchanged",
    "state_paraphrase_changed",
    "state_paraphrase_unchanged",
    "state_paraphrase_unseen_changed",
    "state_paraphrase_unseen_unchanged",
    "state_chain_changed",
    "state_chain_unchanged",
    "state_comparison_role",
    "able_now_predicate_blocked",
    "able_now_predicate_impossible",
    "able_now_subject_blocked",
    "able_now_subject_impossible",
    "causal_effect_predicate",
    "causal_effect_predicate_lawlike",
    "causal_effect_polarity",
    "causal_effect_event",
    "causal_effect_event_lawlike",
    "causal_effect_role",
    "causal_effect_role_lawlike",
    "causal_effect_condition",
    "causal_effect_condition_lawlike",
    "causal_precondition_predicate",
    "causal_precondition_predicate_lawlike",
    "causal_precondition_polarity",
    "causal_precondition_event",
    "causal_precondition_event_lawlike",
    "causal_precondition_role",
    "causal_precondition_role_lawlike",
    "profile_predicate",
    "profile_predicate_lawlike",
    "profile_form",
    "profile_number",
    "profile_number_lawlike",
    "link_predicate",
    "link_predicate_lawlike",
    "link_subject",
    "link_subject_lawlike",
    "link_form",
)
CAUSAL_SETS = tuple(name for name in ALL_SETS if name.startswith("causal"))
PROFILE_SETS = tuple(name for name in ALL_SETS if name.startswith("profile"))
"""The profile sets (stage c5b): enumerated as the causal sets are, every profile statement of
the world with every valid false item, so they hold what the world gives; the other form is
never observed, so ``profile_form`` has no law-like twin."""
LINK_SETS = tuple(name for name in ALL_SETS if name.startswith("link"))
"""The link sets (stage d9b): enumerated as the profile sets are, every link statement of the
world with every valid false item; the other kind of link is never observed, so ``link_form``
has no law-like twin."""
EMPTY_IN_DEFAULT = (
    "causal_effect_condition_lawlike",
    "profile_predicate_lawlike",
    # the chain-inference sets (stage d11a) need a document that states two pairs of one
    # chain, and the default world's one acyclic pair fluent, the attachment, is added rarely:
    # test_corpus_stage_d11.py tests them on the stack example's world
    "state_chain_changed",
    "state_chain_unchanged",
    # the default world's two stated links are scopes on its one location fluent (stage d9b):
    # the predicate swap has no other SAME symbol, and the subject swap's other pair fluents
    # either carry the same scope (true) or never hold (left out by WM.92), so only link_form
    # holds items
    "link_predicate",
    "link_predicate_lawlike",
    "link_subject",
    "link_subject_lawlike",
)
ENUMERATED = (PROFILE_LEVEL, LINK_LEVEL)
"""The levels whose sets are enumerated as the causal sets are: the profile sets (stage c5b) and
the link sets (stage d9b)."""
UNFILLED_IN_DEFAULT = (
    "state_role_changed",
    "state_role_unchanged",
    "event_object_possible",
    "event_object_blocked",
    "event_object_impossible",
    "state_object_changed",
    # since stage d7b the two-place event types read ``SAME`` on the location fluent, pair
    # literals with a profile, and the chain literal, which a role swap breaks: a possible
    # event with its roles swapped is rare (4 pairs in the slow tier's run of 200 documents,
    # 315 of 500 in the shipped default run)
    "event_role_possible",
    # the frame sets (stage d8b, WM.80) need what the role sets of pair states need, a pair
    # state on the default world's one pair fluent between entities with a backward word
    # that is not symmetric: 46 pairs in the shipped run of 10,000 documents
    "state_frame_changed",
    "state_frame_unchanged",
    # the paraphrase sets (stage d9a, WM.189) need a framed pair state stated in a document,
    # rarer still: none in the shipped default run of 10,000 documents
    "state_paraphrase_changed",
    "state_paraphrase_unchanged",
    # the unseen paraphrase sets (the stage d9a follow-up, WM.192) need a pair state on such a
    # pair fluent that holds at the scene's final time point and that the document did not
    # state: 36 pairs in the shipped default run of 10,000 documents
    "state_paraphrase_unseen_changed",
    "state_paraphrase_unseen_unchanged",
    # a law-like false item of a one-partner statement (stage d8b, WM.90) needs another
    # count that every observed pair set meets, such as exactly one partner wherever the
    # profile allows at most one: none in the shipped default run
    "profile_number_lawlike",
    # a law-like part set (stage d10a, WM.91) needs a part fact with `nec_all` or `nec_no`,
    # about one part fact in a hundred of the shipped default run, and the instance kind-of-part
    # set a described participant with two rich kinds of part: rare in a run of a few hundred
    # documents
    "class_part_property_lawlike",
    "class_part_kind_lawlike",
    "instance_part_kind",
)
"""The sets of stage c4c that the default world may not fill, and may leave empty in a run of
a few hundred documents: a role swap of a pair between entities needs a pair fluent between
entities with a preposition that is not symmetric (two of the default world's five pair
fluents), and one whose pair changed over the scene is rare; the event items of place event
types are the moves and acts the documents report, a tenth of the reported events, and a false
one that was never legal, or is not able, is rare when the moves are able at most places. The
sets hold what the world gives, as the law-like sets do (the full default run fills
`event_object_possible`, `state_role_unchanged`, and the object state sets). Since stage c5b a
run of 200 documents may leave `state_object_changed` short too: an object item whose pair
changed over its scene is one of the rarer kinds, and the documents of the run changed with the
new topics."""
"""The sets that the default world leaves empty: its ten conditional statements (four since
stage b3b, six more with the numeric conditions at the cut, WM.35) have no law-like false item,
because the condition fails for some event of each type."""
"""The causal sets: 14 since stage a8, which dropped the two polarity law-like sets (the
opposite value of an effect or a literal is never observed after, or before, an event of the
type, because the true entry guarantees the value), and 16 since stage b3b, with the condition
change of the effect statements and its law-like twin."""
GRAMMARS = {
    "default": {},
    "marked": {
        "grammar": {
            "word_order": {"clause": "SOV", "adjective": "after", "auxiliary": "after"},
            "morphology": {
                "number": {"enabled": True},
                "tense": {"enabled": True},
                "aspect": {"enabled": True},
            },
        },
    },
    "ambiguous": {
        "grammar": {"can_rate": {"class": 0.2, "instance": 0.5}},
        "renderings": {"propositional": {"referents": "instance"}},
        "lexicon": {"synonym_rate": 0.3},
    },
}
"""Languages for the format tests: the default, one with every inflection marked and another
word order, and one whose surface is ambiguous, with synonyms and with instance labels in the
propositional rendering."""
RICH = {
    "mention": {"relative_clauses": {"rate": 0.3, "max_depth": 2, "object_share": 0.4}},
    "propositions": {"restriction_rate": 0.3},
}


def pairs_of(corpus, *names: str):
    return [
        (test_set, true, false)
        for test_set in corpus.test_sets
        if not names or test_set.name in names
        for true, false in test_set.pairs
    ]


def mentions_of(form: dict) -> list[dict]:
    """The mentions of a test item about instances: its subject, and the patient of its verb."""
    patient = form["predicate"].get("patient")
    return [form["subject"]] if patient is None else [form["subject"], patient]


def scenes_json(corpus) -> dict[str, dict]:
    """The scenes as ``scenes.jsonl`` holds them, by label."""
    return {scene.label: json.loads(json.dumps(scene.to_json())) for scene in corpus.planner.scenes}


def documents_json(corpus) -> dict[str, dict]:
    return {d.label: json.loads(json.dumps(d.to_json())) for d in corpus.documents}


# ---------------------------------------------------------------------------------------------
# The layout
# ---------------------------------------------------------------------------------------------


@pytest.mark.slow
def test_the_layout_of_the_test_sets(runs) -> None:
    corpus = runs("default")
    assert [s.name for s in corpus.test_sets] == list(ALL_SETS)
    assert [name for name, *_ in set_names(CHANGES)] == list(ALL_SETS)
    size = corpus.config.test_sets.size
    for test_set in corpus.test_sets:
        level, change, kind = test_set.level, test_set.change, test_set.kind
        assert test_set.name == "_".join(part for part in (level, change, kind) if part)
        assert len(test_set.pairs) <= size
        assert len(test_set.items) == 2 * len(test_set.pairs)
        for number, (true, false) in enumerate(test_set.pairs, start=1):
            for item, truth in ((true, True), (false, False)):
                meta = item.meta
                assert (meta["set"], meta["pair"], meta["truth"]) == (test_set.name, number, truth)
                assert (meta["level"], meta["change"]) == (level, change)
                assert list(item.to_json()) == ["input", "meta"]
                assert list(item.input) == list(INPUT_FIELDS)
                # a causal item is a class-level proposition; its set is named by its kind
                expected = CLASS if level in CAUSAL_LEVELS or level in ENUMERATED else level
                if level == INSTANCE_COMPARISON:
                    expected = INSTANCE  # an instance-level comparative, in a set of its own
                elif level == STATE_COMPARISON:
                    expected = STATE  # a numeric comparative at the final time point (b3b)
                assert item.proposition.level == expected
    # the default world fills every set but some of the law-like ones (since the retune of
    # stage a7a, the possible and blocked role swaps of events fill too) and some of the causal
    # sets, which hold every pair of a true statement and a valid false item, capped at the size
    sizes = {s.name: len(s.pairs) for s in corpus.test_sets}
    unfilled = {
        name
        for name in ALL_SETS
        if LAWLIKE in name or name in CAUSAL_SETS + PROFILE_SETS + LINK_SETS
    }
    unfilled |= set(UNFILLED_IN_DEFAULT)
    # the chain-inference sets (stage d11a) fill on the stack example's world alone
    unfilled |= {"state_chain_changed", "state_chain_unchanged"}
    assert all(sizes[name] == size for name in ALL_SETS if name not in unfilled), sizes
    # the default world's conditional statements have no law-like false item: the condition
    # fails for some event of each type (stage b3b)
    rare = EMPTY_IN_DEFAULT + UNFILLED_IN_DEFAULT
    assert all(sizes[name] > 0 for name in ALL_SETS if name not in rare), sizes
    # a true item is used once in the sets of one level and change, except in the causal sets,
    # where a true statement is paired with every valid false item
    for level, change in {
        (s.level, s.change)
        for s in corpus.test_sets
        if s.level not in CAUSAL_LEVELS and s.level not in ENUMERATED
    }:
        used = [
            (true.input["document"], true.proposition)
            for test_set, true, _ in pairs_of(corpus)
            if (test_set.level, test_set.change) == (level, change)
        ]
        assert len(used) == len(set(used))


def test_the_changes_and_the_size_are_settings(cases, runs) -> None:
    case = cases("tiny")
    corpus = runs("tiny", test_sets={"size": 5, "changes": ["subject", "quantifier"]})
    assert [s.name for s in corpus.test_sets] == [
        "class_subject",
        "class_subject_lawlike",
        "class_quantifier",
        "class_quantifier_lawlike",
        "instance_subject",
        "event_subject_possible",
        "event_subject_blocked",
        "event_subject_impossible",
        "state_subject_changed",
        "state_subject_unchanged",
        "able_now_subject_blocked",
        "able_now_subject_impossible",
        "link_subject",
        "link_subject_lawlike",
    ]
    assert all(len(s.pairs) <= 5 for s in corpus.test_sets)
    # the condition change makes the effect sets' condition sets alone
    only = runs("tiny", test_sets={"size": 5, "changes": ["condition"]})
    assert [s.name for s in only.test_sets] == [
        "causal_effect_condition",
        "causal_effect_condition_lawlike",
    ]
    empty = runs("tiny", test_sets={"size": 0})
    assert [s.name for s in empty.test_sets] == list(ALL_SETS)
    world = empty.planner.world
    assert all(
        not s.pairs and s.stats(world)["true_items_seen_share"] is None for s in empty.test_sets
    )
    with pytest.raises(ConfigError, match="test_sets.changes"):
        case.config(test_sets={"changes": ["tense"]})


def test_a_corpus_without_narratives_has_class_level_sets_only(runs) -> None:
    mix = {"encyclopedic_category": 1, "encyclopedic_feature": 1, "entity": 0, "situational": 0}
    corpus = runs("tiny", 20, documents={"mix": mix})
    sizes = {s.name: len(s.pairs) for s in corpus.test_sets}
    assert list(sizes) == list(ALL_SETS)
    # the class-level, the causal, the profile, and the link sets need no narrative; the tiny
    # world has few causal statements and one link, so some of its causal and link sets are
    # empty
    # the class part sets (stage d10a) need a part fact stated by a document, which the tiny
    # world's 20 documents about categories may not give, and no tiny entity has two rich kinds
    # of part, so its kind-of-part sets are always empty
    part_sets = tuple(name for name in ALL_SETS if "_part_" in name)
    assert all(
        (count > 0) == name.startswith("class")
        for name, count in sizes.items()
        if name not in CAUSAL_SETS + PROFILE_SETS + LINK_SETS + part_sets
        and not name.endswith("_lawlike")
    ), sizes
    assert all(sizes[name] == 0 for name in part_sets if name.startswith("instance"))
    assert any(sizes[name] > 0 for name in LINK_SETS)
    # a law-like class set needs a rule statement with a false counterpart under its change,
    # which the tiny world's few stated rule terms may not give (stage d7b: the subject change
    # has none at seed 1)
    lawlike = [name for name in sizes if name.startswith("class") and name.endswith("_lawlike")]
    assert lawlike and any(sizes[name] > 0 for name in lawlike)
    assert any(sizes[name] > 0 for name in CAUSAL_SETS)


# ---------------------------------------------------------------------------------------------
# Acceptance: truth, and exactly one change
# ---------------------------------------------------------------------------------------------


def differences(true: Proposition, false: Proposition) -> set[str]:
    a, b = true.to_json(), false.to_json()
    keys = (
        "level",
        "quantifier",
        "polarity",
        "subject",
        "predicate",
        "scene",
        "tense",
        "aspect",
        "time",
    )
    return {key for key in keys if a.get(key) != b.get(key)}


@pytest.mark.parametrize("name", WORLDS)
def test_true_items_are_true_and_false_items_differ_by_one_change(cases, runs, name) -> None:
    case = cases(name)
    corpus = runs(name, **RICH)
    truth, oracle = corpus.planner.truth, case.oracle()
    scenes, documents = scenes_json(corpus), documents_json(corpus)
    made = Counter()
    for test_set, true, false in pairs_of(corpus):
        made[test_set.name] += 1
        for item in (true, false):
            form = item.input["logical_form"]
            evaluation = truth.evaluate(item.proposition)
            assert evaluation.valid and evaluation.true == item.truth
            assert item.meta["grounding"] == evaluation.grounding
            if test_set.level == EVENT:
                assert oracle.event(form, scenes[form["scene"]]) is item.truth
            else:
                assert oracle.truth(form, scenes.get(form.get("scene"))) is item.truth, form
            assert corpus.planner.facts.expressible(item.proposition)
        changed = differences(true.proposition, false.proposition)
        a, b = true.proposition, false.proposition
        if test_set.level == PROFILE_LEVEL:
            # the profile changes (stage c5b): the same form about another pair fluent, which
            # lacks the profile, or the other form about the same pair fluent
            assert a.profile and b.profile
            if test_set.change == PREDICATE and a.predicate.counted_profile:
                # a one-partner statement (stage d8b, WM.90) about another pair fluent of the
                # same kind, with the same form and count, about the bare generic noun
                assert changed == {"predicate"}
                assert b.predicate.form == a.predicate.form
                assert b.predicate.count == a.predicate.count
                assert b.predicate.label != a.predicate.label
            elif test_set.change == PREDICATE:
                assert changed == {"subject", "predicate"}
                assert b.predicate.form == a.predicate.form
                assert b.predicate.label != a.predicate.label
                assert b.subject.pair_fluent == b.predicate.label
                symmetry = corpus.planner.world.pair_fluent_info[b.predicate.label].symmetry
                assert symmetry != b.predicate.form
            elif test_set.change == FORM:
                assert changed == {"predicate"}
                assert dataclasses.replace(b.predicate, form=a.predicate.form) == a.predicate
                assert b.predicate.form != a.predicate.form
            else:
                # another count in a one-partner statement (stage d8b, WM.90)
                assert test_set.change == "number" and changed == {"predicate"}
                assert dataclasses.replace(b.predicate, count=a.predicate.count) == a.predicate
                assert b.predicate.count != a.predicate.count
            assert false.meta["observed"] == oracle.profile_observed(
                false.input["logical_form"], list(scenes.values())
            )
            assert (test_set.kind == LAWLIKE) == false.meta["observed"]
            assert true.meta["observed"] is False
            continue
        if test_set.level == LINK_LEVEL:
            # the link changes (stage d9b): another symbol as the predicate, another pair
            # fluent as the subject, or the other kind of link (the polarity flipped)
            assert a.link and b.link
            if test_set.change == PREDICATE:
                assert changed == {"predicate"} and b.predicate.label != a.predicate.label
            elif test_set.change == SUBJECT:
                assert changed == {"subject"}
                assert b.subject.pair_fluent != a.subject.pair_fluent and b.subject.first
            else:
                assert test_set.change == FORM and changed == {"polarity"}
                assert b.polarity is not a.polarity
            assert false.meta["observed"] == oracle.link_observed(
                false.input["logical_form"], list(scenes.values())
            )
            assert (test_set.kind == LAWLIKE) == false.meta["observed"]
            assert true.meta["observed"] is False
            continue
        if test_set.level in CAUSAL_LEVELS:
            # the causal changes: another fluent, the opposite value, another event type at
            # the same level, or the other role (test_corpus_causal.py checks them further)
            if test_set.change == PREDICATE:
                assert changed == {"predicate"}
                assert dataclasses.replace(b.predicate, label=a.predicate.label) == a.predicate
            elif test_set.change == POLARITY:
                assert changed == {"predicate"}
                if a.predicate.direction is not None:
                    # a numeric statement's polarity swap is the other direction (stage b3b)
                    swapped = dataclasses.replace(b.predicate, direction=a.predicate.direction)
                    assert swapped == a.predicate and b.predicate.direction != a.predicate.direction
                else:
                    assert dataclasses.replace(b.predicate, value=a.predicate.value) == a.predicate
            elif test_set.change == EVENT_SWAP:
                assert changed == {"subject"} and b.subject.role == a.subject.role
                assert b.subject.event_type != a.subject.event_type
                assert b.subject.condition == a.subject.condition
            elif test_set.change == "condition":
                # the conditional statement without its condition (stage b3b)
                assert changed == {"subject"} and b.subject == a.subject.unconditional
                assert a.subject.condition and not b.subject.condition
            else:
                assert test_set.change == ROLE and changed == {"subject"}
                assert b.subject.event_type == a.subject.event_type
                assert b.subject.role != a.subject.role
                assert b.subject.condition == a.subject.condition
            continue
        if test_set.change == PREDICATE:
            assert changed == {"predicate"}
            if a.predicate.kind == COUNT_KIND:
                # stage d10a: the predicate change on a count fact swaps the number
                assert b.predicate.kind == COUNT_KIND and b.predicate.label == a.predicate.label
                assert b.predicate.count != a.predicate.count
                assert dataclasses.replace(b.predicate, count=a.predicate.count) == a.predicate
            else:
                assert dataclasses.replace(b.predicate, label=a.predicate.label) == a.predicate
        elif test_set.change == SUBJECT:
            assert changed == {"subject"}
            if test_set.level == CLASS:
                facts = corpus.planner.facts
                assert b.subject.restriction == a.subject.restriction
                assert b.subject.clauses == a.subject.clauses
                # another category of the same tree, of entities or (stage c5b) of places
                assert facts.level_of(b.subject.category) == facts.level_of(a.subject.category)
                assert facts.is_place_category(b.subject.category) == facts.is_place_category(
                    a.subject.category
                )
            else:
                # the new subject is another referent of the item's document
                referents = documents[true.input["document"]]["referents"].values()
                assert b.subject in referents and b.subject != a.subject
        elif test_set.change == QUANTIFIER:
            assert changed == {"quantifier"} and test_set.level == CLASS
        elif test_set.change == OBJECT:
            # the second argument swapped (stage c4c, WM.56): another referent of the document
            # for a pair between entities or SAME, another place the document mentioned for a
            # location or a place event; the kind of the second argument is kept
            assert changed == {"predicate"}
            assert a.predicate.kind in (PAIR_STATE, PLACE_EVENT, COMPUTED_STATE)
            assert dataclasses.replace(b.predicate, patient=a.predicate.patient) == a.predicate
            assert b.predicate.patient != a.predicate.patient
            referents = documents[true.input["document"]]["referents"].values()
            assert b.predicate.patient in referents
            world = corpus.planner.world
            assert world.is_place(b.predicate.patient) == world.is_place(a.predicate.patient)
        elif test_set.change in (PART_PROPERTY, PART_KIND):
            # stage d10a: another property of the same kind of part, or another kind of part
            # under the same property or number
            assert changed == {"predicate"}
            assert a.predicate.kind == b.predicate.kind and a.predicate.kind in PART_KINDS
            assert b.predicate.label != a.predicate.label
            if test_set.change == PART_PROPERTY:
                assert a.predicate.kind == PART_PROPERTY_KIND
                assert (
                    part_and_property(a.predicate.label)[0]
                    == part_and_property(b.predicate.label)[0]
                )
            elif a.predicate.kind == COUNT_KIND:
                assert b.predicate.count == a.predicate.count
            else:
                assert (
                    part_and_property(a.predicate.label)[1]
                    == part_and_property(b.predicate.label)[1]
                )
        else:
            # the role, frame, and (stage d9a) paraphrase changes: the arguments exchanged
            assert changed == {"subject", "predicate"}
            assert a.predicate.kind in (VERB, COMPARATIVE, PAIR_STATE, COMPUTED_STATE)
            assert (b.subject, b.predicate.patient) == (a.predicate.patient, a.subject)
            assert b.predicate.label == a.predicate.label
            if a.predicate.kind == PAIR_STATE:
                # a pair fluent between entities that is not symmetric (stage c4c)
                world = corpus.planner.world
                assert not world.pair_fluent_info[a.predicate.label].symmetric
            elif a.predicate.kind == COMPUTED_STATE:
                # a computed fact between entities that is not symmetric (stage d9a)
                assert not corpus.planner.world.symmetric(a.predicate.label)
    assert sum(made.values()) > 150, made
    if name == "default":
        rare = EMPTY_IN_DEFAULT + UNFILLED_IN_DEFAULT
        assert all(made[s] > 0 for s in ALL_SETS if s not in rare)


# ---------------------------------------------------------------------------------------------
# Acceptance: the two items of a pair have the same format
# ---------------------------------------------------------------------------------------------

_FREE = ("formal", "conceptual", "propositional", "text", "tree")


def shape(value, key: str = ""):
    """The format of a model-facing value, worked out here and not by the package: the fields
    of every mapping, the type of every value, and the notation of every label. The indices of
    a label are taken out, except those of a scene or an event, which are counted."""
    if isinstance(value, dict):
        # a term holds clauses when it has them, a form holds z when it has a pole, and an
        # event term holds a condition when its statement is conditional (stage b3b)
        return {k: shape(v, k) for k, v in value.items() if k not in ("clauses", "z", "condition")}

    if isinstance(value, list):
        if key in ("tokens", "restriction", "readings", "distinguished") or key in _FREE:
            return "list"
        return ["list", sorted({json.dumps(shape(v, key), sort_keys=True) for v in value})]
    if value is None or isinstance(value, bool):
        return type(value).__name__
    if isinstance(value, int | float):
        return "number"  # the threshold z of a form with a pole adjective
    assert isinstance(value, str)
    if key in _FREE:
        return "text"

    if not re.search(r"\d", value):
        return "word"
    if value.startswith("SCENE."):
        return re.sub(r"\d+", "#", value)
    if value.startswith(("PARTNERS.", "VIA.", "VIAOF.", "CHAIN.")):
        # a computed fact's label names its form and its relation (stage d9a), which are its
        # content, as a pole's side is: every computed fact is written alike, the chain facts
        # (stage d11a) among them
        return "COMPUTED.PAIRFL.#"
    return re.sub(r"\.(HIGH|LOW)$", "", re.sub(r"\d+(\.\d+)*", "#", value))


@pytest.mark.parametrize("language", list(GRAMMARS))
@pytest.mark.parametrize("name", WORLDS)
def test_true_and_false_items_never_differ_in_format(runs, name, language) -> None:
    corpus = runs(name, **GRAMMARS[language], **RICH)
    mode = corpus.config.propositional_referents
    documents = documents_json(corpus)
    checked = Counter()
    for test_set in corpus.test_sets:
        for true, false in test_set.pairs:
            checked[test_set.name] += 1
            # the package's own check, and the same check worked out here
            assert format_differences(true.input, false.input) == []
            assert shape(true.input) == shape(false.input), test_set.name
            assert list(true.input) == list(false.input) == list(INPUT_FIELDS)
            for item in (true, false):
                record = item.input
                assert input_problems(record) == []
                form = record["logical_form"]
                assert "id" not in form and "grounding" not in form and "rule" not in form
                # no item names an event: an event label is never written
                assert not re.search(r"SCENE\.\d+\.EVENTINSTANCE\.\d+", json.dumps(record))
                assert record["words"] is None and record["text"] is None
                assert leaves(record["tree"]) == record["tokens"]
                # the renderings are made from the tokens and from the logical form alone
                assert record["formal"] == corpus.planner.realizer.formal(record["tokens"])
                assert record["conceptual"] == corpus.planner.realizer.conceptual(record["tokens"])
                assert record["propositional"] == propositional(form, mode)
                referents = {}
                if record["document"] is not None:
                    referents = documents[record["document"]]["referents"]
                parsed = proposition_of(
                    parse_propositional(record["propositional"]), corpus.planner.world, referents
                )
                assert parsed == item.proposition
                if test_set.level == EVENT:
                    assert form["event"] is None and record["events"] == [form["scene"]]
                    assert f"EVENT({form['scene']}, " in record["propositional"]
                    assert item.proposition.event is None
                elif test_set.level in (STATE, STATE_COMPARISON, ABLE_NOW):
                    # the verb phrase's record is the scene's final time point
                    assert record["events"] == [f"{form['scene']}.{form['time']}"]
                    operator = "ABLE_NOW" if test_set.level == ABLE_NOW else "HOLDS"
                    assert (
                        f"{operator}({form['scene']}, {form['time']}, " in record["propositional"]
                    )
                else:
                    assert all(event is None for event in record["events"])
    assert sum(checked.values()) > 150
    # every set of the default world is checked
    if name == "default":
        rare = EMPTY_IN_DEFAULT + UNFILLED_IN_DEFAULT
        assert all(checked[s] > 0 for s in ALL_SETS if s not in rare), checked


@pytest.mark.slow
def test_the_format_check_finds_planted_differences(runs) -> None:
    corpus = runs("default")
    _, true, false = pairs_of(corpus, "event_role_possible")[0]
    a, b = json.loads(json.dumps(true.input)), json.loads(json.dumps(false.input))
    assert format_differences(a, b) == [] and input_problems(a) == []

    def planted(change) -> tuple[list[str], list[str]]:
        other = json.loads(json.dumps(a))
        change(other)
        return format_differences(other, b), input_problems(other)

    # an event label where the other item has a scene label
    label = a["logical_form"]["scene"] + ".EVENTINSTANCE.3"
    found, problems = planted(lambda x: x["logical_form"].update(event=label))
    assert any("logical_form.event" in f for f in found) and "names an event" in " ".join(problems)
    found, problems = planted(lambda x: x.update(events=[label]))
    assert "not a scene" in " ".join(problems)
    found, problems = planted(
        lambda x: x.update(
            propositional=x["propositional"].replace("EVENT(SCENE.", "EVENT(SCENE.1.EVENTINSTANCE.")
        )
    )
    assert "names an event" in " ".join(problems)
    # a field of the answer in the model-facing part
    found, problems = planted(lambda x: x["logical_form"].update(grounding={"step": 2}))
    assert found and "'grounding', which is metadata" in " ".join(problems)
    found, problems = planted(lambda x: x["logical_form"].update(id="PROP.7"))
    assert found and "'id', which is metadata" in " ".join(problems)
    # a missing field, a field that is null in one item only, and another notation
    found, _ = planted(lambda x: x["logical_form"]["subject"].pop("noun"))
    assert any("logical_form.subject" in f and "fields" in f for f in found)
    found, _ = planted(lambda x: x["logical_form"]["subject"].update(noun=None))
    assert any("not of one type" in f for f in found)
    found, _ = planted(lambda x: x.update(text="the dog ran"))
    assert any("input.text" in f for f in found)
    found, _ = planted(lambda x: x["logical_form"]["subject"].update(referent="INSTANCE.1.2.3"))
    assert any("not in one notation" in f for f in found)
    found, problems = planted(lambda x: x.pop("readings"))
    assert found and problems
    found, problems = planted(lambda x: x.update(document=None))
    assert found and "names a document" in " ".join(problems)
    # one more relative clause than the other item has
    clause = {"kind": "event_type1", "label": "EVENTTYPE1.1"}
    found, _ = planted(lambda x: x["logical_form"]["subject"].update(clauses=[clause]))
    assert any("relative clauses" in f for f in found)
    assert notation("CATEGORY.1.3") == notation("CATEGORY.1.3.2") == "CATEGORY.#"
    assert notation("most") is None
    assert notation("SCENE.8") != notation("SCENE.8.EVENTINSTANCE.5") and notation(
        "EVENTTYPE2.1"
    ) == notation("EVENTTYPE2.1.2")
    assert notation("SCALARDIM.1.HIGH") == notation("SCALARDIM.2.LOW")


def test_a_pair_that_differs_in_format_stops_the_run(runs, monkeypatch) -> None:
    corpus = runs("tiny")
    builder = TestSetBuilder(corpus.planner, corpus.documents)
    real = builder._input

    def leaky(name, number, document, proposition, bare, low=False, frame="forward"):
        record = real(name, number, document, proposition, bare, low, frame)
        if record is not None and proposition.grounding.get("step") is not None:
            record["logical_form"]["event"] = f"{proposition.scene}.EVENTINSTANCE.1"  # a true item
        return record

    monkeypatch.setattr(builder, "_input", leaky)
    with pytest.raises(CorpusError, match="differ in format, or give away their answer"):
        builder._group(EVENT, PREDICATE)


# ---------------------------------------------------------------------------------------------
# Context: an item continues a document
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", WORLDS)
def test_instance_and_event_items_continue_a_document(runs, name) -> None:
    corpus = runs(name, **RICH)
    documents = documents_json(corpus)
    lexicon = corpus.planner.lexicon
    checked = 0
    for test_set, true, false in pairs_of(corpus):
        if test_set.level in (CLASS, *ENUMERATED) or test_set.level in CAUSAL_LEVELS:
            assert true.input["document"] is None and false.input["document"] is None
            assert all(label is None for label in true.input["coreference"])
            continue
        assert true.input["document"] == false.input["document"]
        document = documents[true.input["document"]]
        assert document["type"] in ("entity", "situational")
        labels = {instance: label for label, instance in document["referents"].items()}
        for item in (true, false):
            checked += 1
            record = item.input
            form = record["logical_form"]
            mentions = mentions_of(form)
            for mention in mentions:
                # a referent that the document has already mentioned, under its own label
                assert labels[mention["instance"]] == mention["referent"]
                assert mention["noun"] is not None and "clauses" not in mention
            if item.meta.get("frame") == "backward":
                # the backward frame (stage d8b): the sentence mentions the pair's second
                # argument first, and the logical form is the forward fact
                mentions = mentions[::-1]
            assert record["coreference"] == [m["referent"] for m in mentions]
            assert [r["referent"] for r in record["referents"]] == [m["instance"] for m in mentions]
            # every noun phrase is a definite mention
            phrases = [n for n in preorder(record["tree"]) if n[0] in ("NP-SBJ", "NP-OBJ")]
            assert len(phrases) == len(mentions)
            for phrase in phrases:
                words = {child[0]: child[1] for child in phrase[1:] if len(child) == 2}
                assert "Pro" not in words and lexicon.lexeme(words["Det"]).gloss == "the"
            assert len(record["distinguished"]) == len(mentions)
            assert all(mark in (True, False) for mark in record["distinguished"])
            if test_set.level == EVENT:
                assert form["scene"] in document["scenes"]
        # the two items mention an instance that they share in the same way, unless the
        # predicate differs: a mention says nothing the sentence states, so the modifiers of
        # the predicate change and of the part changes (stage d10a), which swap the predicate,
        # may differ ("the dog with two legs has long legs" against "the dog with long legs
        # has short legs")
        if test_set.level == EVENT or test_set.change not in (PREDICATE, PART_PROPERTY, PART_KIND):
            shared = {m["instance"]: m for m in mentions_of(true.input["logical_form"])}
            for mention in mentions_of(false.input["logical_form"]):
                assert shared.get(mention["instance"], mention) == mention
    assert checked > 100


def test_an_item_without_a_noun_for_its_referent_is_left_out(cases) -> None:
    # with no word for any category, a referent can only be "it", which picks out no one
    case = cases("tiny")
    proportions = dict.fromkeys(CONCEPT_TYPES, 1.0)
    proportions["category"] = 0.0
    config = case.config(
        lexicon={"named_proportion": proportions}, test_sets={"size": 5}, documents={"count": 30}
    )
    planner = Planner(config, case.result)
    sets = build_test_sets(planner, planner.generate())
    # the class-level, causal, and profile items name categories of places and generic nouns
    assert all(
        not s.pairs
        for s in sets
        if s.level != CLASS and s.level not in CAUSAL_LEVELS and s.level not in ENUMERATED
    )


# ---------------------------------------------------------------------------------------------
# Events
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", WORLDS)
def test_event_items(cases, runs, name) -> None:
    case = cases(name)
    corpus = runs(name, **RICH)
    oracle = case.oracle()
    scenes, documents = scenes_json(corpus), documents_json(corpus)
    kinds = Counter()
    category_names = 0
    for test_set, true, false in pairs_of(corpus):
        if test_set.level != EVENT:
            continue
        document = documents[true.input["document"]]
        document_scenes = [scenes[label] for label in document["scenes"]]
        reported = {
            label
            for sentence in document["sentences"]
            for label in sentence["events"]
            if label is not None
        }
        # the true item is an event that the document reports, in a main clause or a relative
        # clause, with the same aspect
        form = true.input["logical_form"]
        matching = oracle.matching(form, scenes[form["scene"]])
        assert any(event["label"] in reported for event in matching)
        assert true.meta["possible"] is True and "step" in true.meta["grounding"]
        assert true.meta["grounding"]["able"] and true.meta["grounding"]["legal"]
        # the false item did not happen in any scene of the document, under any verb that its
        # label names (the aspect is the report's choice, and does not count)
        other = false.input["logical_form"]
        assert other["scene"] == form["scene"]
        assert (other["tense"], other["aspect"]) == (form["tense"], form["aspect"])
        assert not oracle.happened(other, document_scenes)
        predicate = other["predicate"]
        label = predicate["label"]
        patient = predicate["patient"]["instance"] if "patient" in predicate else None
        able = oracle.able(label, other["subject"]["instance"], patient)
        assert false.meta["possible"] is able is false.meta["grounding"]["able"]
        legal_ever = oracle.legal(
            scenes[other["scene"]], label, other["subject"]["instance"], patient
        )
        assert test_set.kind == (POSSIBLE if legal_ever else (BLOCKED if able else IMPOSSIBLE))
        assert "step" not in false.meta["grounding"]
        assert false.meta["grounding"]["legal"] is legal_ever
        kinds[test_set.kind] += 1
        event_types = corpus.planner.world.event_types
        category_names += label in event_types and event_types[label].category
        # the agent and the patient take part in the scene, or (stage c4c) the patient is a
        # place of the scene, for an event of a place event type
        scene = scenes[other["scene"]]
        assert other["subject"]["instance"] in scene["participants"]
        assert patient is None or patient in scene["participants"] + scene.get("places", [])
    assert kinds[POSSIBLE] > 10 and kinds[IMPOSSIBLE] > 10, kinds
    if name == "default":
        assert kinds[BLOCKED] > 10, kinds
        assert category_names > 0  # some false items name their verb with a verb category


@pytest.mark.slow
def test_a_false_event_did_not_happen_in_any_scene_of_its_document(cases) -> None:
    case = cases("default")
    facts = case.facts(scene={"events_per_step": 4.0})
    generator = case.scenes(scene={"events_per_step": 4.0})
    truth = facts.truth
    streams = Streams(3)
    seed = case.world.instances[0]
    # an event of the second scene that did not happen in the first, with both participants in
    # the first: the truth test calls it false of the first scene, and the test sets do not
    # take it, because the words would be true of the document; the scenes of a pair of numbers
    # need not give one (since stage c4a some events are moves, which no word reports), so the
    # search goes on to the next pair
    moved = None
    for number in range(900, 940, 2):
        first, second = (generator.scene(streams, n, seed) for n in (number, number + 1))
        truth.add_scene(first)
        truth.add_scene(second)
        for event in scene_events(second):
            report = facts.event_fact(event)
            if report is None:
                continue
            claim = dataclasses.replace(report, scene=first.label, event=None, grounding=None)
            evaluation = truth.evaluate(claim)
            if evaluation.valid and not evaluation.true and not happened_in(first, *event.key):
                moved = claim
                break
        if moved is not None:
            break
    assert moved is not None
    assert not happened(truth, [first], moved) and happened(truth, [first, second], moved)
    # an event carries no aspect: a report of it is true in either aspect, and the test sets
    # take neither as a false item
    event = next(e for e in scene_events(first) if facts.event_fact(e) is not None)
    for aspect in ("simple", "progressive"):
        twin = dataclasses.replace(facts.event_fact(event, aspect=aspect), event=None)
        assert truth.is_true(twin) and happened(truth, [first], twin)
    # an event-type category names every event type below it
    transitive = next(e for e in scene_events(first) if e.transitive)
    names = truth.verb_names(transitive.type)
    assert len(names) == 2
    for label in names:
        claim = Proposition(
            EVENT,
            transitive.agent,
            Predicate(VERB, label, transitive.patient),
            scene=first.label,
            tense="past",
            aspect="simple",
        )
        assert happened(truth, [first], claim)


@pytest.mark.slow
def test_candidates_for_events(cases) -> None:
    case = cases("default")
    facts = case.facts()
    generator = case.scenes()
    instances = case.world.instances
    for n in range(1, 60):
        scene = generator.scene(Streams(1), n, instances[n])
        facts.truth.add_scene(scene)
        if len(scene.participants) > 3 and any(
            e.transitive and facts.event_fact(e) for e in scene_events(scene)
        ):
            break
    report = next(
        p for e in scene_events(scene) if e.transitive and (p := facts.event_fact(e)) is not None
    )
    by_predicate = candidates(facts, report, PREDICATE)
    assert {c.predicate.label for c in by_predicate} == set(facts.verbs) - {report.predicate.label}
    assert all(c.predicate.patient == report.predicate.patient for c in by_predicate)
    by_subject = candidates(facts, report, SUBJECT)
    assert {c.subject for c in by_subject} == set(scene.participants) - {
        report.subject,
        report.predicate.patient,
    }
    limited = candidates(facts, report, SUBJECT, instances=scene.participants[:2])
    assert {c.subject for c in limited} <= set(scene.participants[:2])
    (swapped,) = candidates(facts, report, ROLE)
    assert (swapped.subject, swapped.predicate.patient) == (
        report.predicate.patient,
        report.subject,
    )
    assert candidates(facts, report, QUANTIFIER) == []
    intransitive = next(
        p
        for e in scene_events(scene)
        if not e.transitive and (p := facts.event_fact(e)) is not None
    )
    assert candidates(facts, intransitive, ROLE) == []
    labels = {c.predicate.label for c in candidates(facts, intransitive, PREDICATE)}
    assert labels == set(facts.features[CAN]) - {intransitive.predicate.label}
    # a false event names no event, and an accepted candidate passes the extra condition
    rng = np.random.default_rng(0)
    false = falsify(facts, report, SUBJECT, rng)
    if false is not None:
        assert false.event is None and false.scene == report.scene
        assert not facts.truth.is_true(false)
    assert falsify(facts, report, PREDICATE, rng, accept=lambda candidate: False) is None


# ---------------------------------------------------------------------------------------------
# Law-like items
# ---------------------------------------------------------------------------------------------


def claimed_value(form: dict) -> int | None:
    """The value that a form claims for every member of its subject set, when its quantifier is
    ``nec_all`` or ``nec_no``; None for any other form."""
    quantifier = form["quantifier"]
    if quantifier not in (NEC_ALL, NEC_NO):
        return None
    return 0 if (quantifier == NEC_NO) != (not form["polarity"]) else 1


@pytest.mark.parametrize("name", WORLDS)
def test_law_like_items_have_sets_of_their_own(cases, runs, name) -> None:
    """A law-like item is a false nec item whose extensional twin is true: every instance of the
    subject set has the claimed value, and nothing fixes it."""
    case = cases(name)
    corpus = runs(name, **RICH)
    oracle = case.oracle()
    law_like_pairs = decidable = 0
    for test_set, true, false in pairs_of(corpus):
        if test_set.level != CLASS:
            assert "law_like" not in false.meta
            continue
        assert true.meta["law_like"] is False
        form = false.input["logical_form"]
        kind = form["predicate"]["kind"]
        claimed = claimed_value(form)
        uncontradicted = False
        # the part property and count facts (stage d10a) are nec items too; a count is
        # claimed positively, "exactly k"
        if claimed is not None and kind in FEATURE_KINDS + PART_KINDS:
            count, total = oracle._counts(form)
            uncontradicted = count == (total if claimed else 0)
        assert false.meta["law_like"] is uncontradicted
        assert (test_set.kind == LAWLIKE) == uncontradicted
        assert law_like(corpus.planner.truth, false.proposition) is uncontradicted
        if uncontradicted:
            law_like_pairs += 1
            # false by the fixed test alone: nothing fixes the value that every instance has
            label = form["predicate"]["label"]
            if kind == COUNT_KIND:
                number = int(form["predicate"]["count"]["number"])
                assert oracle.fixed_count(form["subject"], label, number) != claimed
            else:
                assert oracle.fixed(form["subject"], label) != claimed
            assert false.meta["grounding"]["test"] in ("exact", "local")
            # the extensional twin is true, by the engine and by the oracle
            twin = {**form, "quantifier": "all" if form["quantifier"] == NEC_ALL else "no"}
            assert oracle.truth(twin) is True
        elif claimed is not None and kind in FEATURE_KINDS + PART_KINDS:
            decidable += 1  # some instance contradicts the item
    assert decidable > 0
    if name in ("default", "deep"):
        assert law_like_pairs > 10


@pytest.mark.slow
def test_law_like_items_are_nec_items(runs) -> None:
    # relation facts and patient capacities are never nec, so they are never law-like, and with
    # the extensional words, "all" and "no" make no nec item apart from membership and rules
    corpus = runs("default", **RICH)
    for test_set, _, false in pairs_of(corpus):
        if test_set.kind == LAWLIKE and test_set.level == CLASS:
            assert false.proposition.quantifier in (NEC_ALL, NEC_NO)
            assert false.proposition.predicate.kind in FEATURE_KINDS + PART_KINDS
    extensional = runs("default", quantifiers={"universal_words": "extensional"})
    for test_set, _, false in pairs_of(extensional):
        if test_set.level == CLASS and false.proposition.quantifier in (NEC_ALL, NEC_NO):
            assert (
                false.proposition.rule is not None or false.proposition.predicate.kind == "member"
            )
    sizes = {s.name: len(s.pairs) for s in extensional.test_sets}
    assert sizes["class_quantifier"] > 0 and sizes["class_predicate"] > 0


# ---------------------------------------------------------------------------------------------
# Seen and unseen items
# ---------------------------------------------------------------------------------------------


def bare(form: dict) -> dict:
    """A logical form of ``documents.jsonl`` without its label, its grounding, its event label,
    and the aspect of its report: what a test item's logical form holds, up to the aspect."""
    kept = {k: v for k, v in form.items() if k not in ("id", "grounding", "rule")}
    if kept["level"] == EVENT:
        kept["event"] = None
        kept["aspect"] = SIMPLE
    return kept


def stated_form(proposition: Proposition) -> Proposition:
    """A proposition as :func:`stated_propositions` holds it."""
    if proposition.level == EVENT:
        return dataclasses.replace(proposition, event=None, aspect=SIMPLE)
    return proposition


def plain(form: dict) -> str:
    """What the main clause of a form says, without the way its referents are mentioned."""
    kept = json.loads(json.dumps(bare(form)))
    predicate = kept["predicate"]
    if predicate.get("kind") == "comparative":
        # "smaller than" says the proposition with its arguments the other way round
        if predicate.pop("word", "").endswith(".LOW"):
            kept["subject"], predicate["patient"] = predicate["patient"], kept["subject"]
    if kept["level"] != CLASS:
        kept["subject"] = kept["subject"]["instance"]
        if "patient" in kept["predicate"]:
            kept["predicate"]["patient"] = kept["predicate"]["patient"]["instance"]
    return json.dumps(kept, sort_keys=True)


@pytest.mark.parametrize("name", WORLDS)
def test_seen_says_whether_a_training_document_states_the_item(runs, name) -> None:
    corpus = runs(name, **RICH)
    main_clauses = {
        plain(sentence["logical_form"])
        for document in documents_json(corpus).values()
        for sentence in document["sentences"]
    }
    stated = stated_propositions(corpus.documents)
    seen = Counter()
    for test_set, true, false in pairs_of(corpus):
        # a false item is never seen: the documents state true propositions only
        assert false.meta["seen"] is False
        assert stated_form(false.proposition) not in stated
        assert plain(false.input["logical_form"]) not in main_clauses
        in_main_clause = plain(true.input["logical_form"]) in main_clauses
        if test_set.level == CLASS:
            assert true.meta["seen"] is in_main_clause
        elif in_main_clause:
            assert true.meta["seen"] is True
        if test_set.change == "paraphrase":
            # a paraphrase item (stage d9a, WM.189) restates a sentence of its document in the
            # other frame, so its true item is always seen; it is counted apart
            assert true.meta["seen"] is True
            continue
        if test_set.change == "paraphrase_unseen":
            # an unseen paraphrase item (the stage d9a follow-up, WM.192) states a pair that
            # its document did not state, in either frame, so its true item is never seen
            assert true.meta["seen"] is False
            continue
        seen[(test_set.level, true.meta["seen"])] += 1
    for test_set in corpus.test_sets:
        stats = test_set.stats(corpus.planner.world)
        count = sum(true.meta["seen"] for true, _ in test_set.pairs)
        assert stats == corpus.stats["test_sets"][test_set.name]
        assert stats["pairs"] == len(test_set.pairs) and stats["true_items_seen"] == count
        if test_set.pairs:
            assert stats["true_items_seen_share"] == round(count / len(test_set.pairs), 6)
    # both kinds occur at every level. An event item is unseen when it names its verb at
    # another level of the verb tree than its document does
    for level in (CLASS, INSTANCE):
        assert seen[(level, True)] > 0 and seen[(level, False)] > 0, seen
    for level in CAUSAL_LEVELS:
        assert seen[(level, True)] > 0, seen
        # the tiny world of stage b2 has so few causal statements that a run states every
        # one; the default world leaves some unseen
        if name == "default":
            assert seen[(level, False)] > 0, seen
    assert seen[(EVENT, True)] > 0
    # a state or able_now item is about the scene's final time point, which no document states
    # (the paraphrase items, which restate a document's sentence, are left out above)
    for level in (STATE, ABLE_NOW):
        assert seen[(level, True)] == 0 and seen[(level, False)] > 0, seen
    if name in ("tiny", "default"):
        assert seen[(EVENT, False)] > 0, seen


@pytest.mark.slow
def test_what_the_documents_state(runs) -> None:
    corpus = runs("default", **RICH)
    stated = stated_propositions(corpus.documents)
    world = corpus.planner.world
    assert all(p.event is None for p in stated)
    assert all(p.aspect == SIMPLE for p in stated if p.level == EVENT)
    relative = modifiers = 0
    for document in corpus.documents:
        for sentence in document.sentences:
            proposition = sentence.proposition
            assert stated_form(proposition) in stated
            if proposition.level == CLASS:
                continue
            form = sentence.logical_form
            mentions = [form["subject"]]
            if "patient" in form["predicate"]:
                mentions.append(form["predicate"]["patient"])
            for mention in mentions:
                instance = mention["instance"]
                if mention["noun"] is not None:
                    # the noun says what the referent is
                    member = Proposition(INSTANCE, instance, Predicate("member", mention["noun"]))
                    assert member in stated
                for literal in mention["restriction"]:
                    modifiers += 1
                    positive = not literal.startswith("not ")
                    feature = literal.removeprefix("not ")
                    counted = COUNTED_LITERAL.match(feature)
                    if counted is not None:
                        # a counted part noun (stage d10a): only the exact count states a fact
                        if counted.group(2) != "==":
                            continue
                        predicate = Predicate(
                            COUNT_KIND, counted.group(1), count=Count(EXACT, int(counted.group(3)))
                        )
                    elif feature.startswith(("SCALARDIM.", "PLACESCALARDIM.")):
                        # a scalar pole, or (stage c4c) a place pole, relative to the noun
                        predicate = Predicate("comparison", feature, comparison=mention["noun"])
                    elif is_part_property(feature):
                        predicate = Predicate(PART_PROPERTY_KIND, feature)  # stage d10a
                    else:
                        kind = world.feature_kind.get(feature) or world.place_feature_kind[feature]
                        predicate = Predicate(kind, feature)
                    assert Proposition(INSTANCE, instance, predicate, positive) in stated
                for clause in mention.get("clauses", ()):
                    relative += 1
                    other = clause.get("patient") or clause.get("agent")
                    label = clause["label"]
                    agent, patient = instance, None if other is None else other["instance"]
                    if "agent" in clause:
                        agent, patient = patient, instance
                    predicate = Predicate(clause["kind"], label, patient)
                    if "event" in clause:
                        expected = Proposition(
                            EVENT,
                            agent,
                            predicate,
                            scene=scene_of(clause["event"]),
                            tense=clause["tense"],
                            aspect=SIMPLE,
                        )
                    else:
                        expected = Proposition(
                            INSTANCE, agent, predicate, clause.get("polarity", True)
                        )
                    assert expected in stated
    assert relative > 20 and modifiers > 100
    # every stated proposition is true, what a mention of a place states (its category, its
    # place features, and since stage c4c its place poles) included: the truth tests judge an
    # instance-level proposition about a place since stage c4c, and the places' own table agrees
    truth = corpus.planner.truth
    places = poles = 0
    for p in stated:
        assert truth.is_true(p), p
        if isinstance(p.subject, str) and world.is_place(p.subject):
            places += 1
            row = world.place_index[p.subject]
            if p.predicate.kind == "member":
                assert p.predicate.label in world.place_path(p.subject)
            elif p.predicate.kind == "comparison":
                poles += 1
                assert world.is_place_pole(p.predicate.label)
                assert p.predicate.comparison in world.place_path(p.subject)
            elif p.predicate.kind == "comparative":
                # a comparison of two places (stage c4c), a main clause
                assert p.predicate.label in world.place_scalars
                assert world.is_place(p.predicate.patient)
            elif p.predicate.kind == "place_relation":
                # a place described as a neighbor (stage d9a), judged true above
                assert world.is_place(p.predicate.patient)
            else:
                assert bool(world.place_column(p.predicate.label)[row]) == p.polarity
    assert places > 0 and poles > 0


# ---------------------------------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------------------------------


@pytest.mark.slow
def test_the_test_sets_are_reproducible(cases) -> None:
    case = cases("default")

    def made(seed: int = 1, **sections) -> list:
        settings = {"documents": {"count": 60}, "test_sets": {"size": 8}, **sections}
        planner = Planner(case.config(**settings, seed=seed), case.result)
        sets = build_test_sets(planner, planner.generate())
        return [item.to_json() for test_set in sets for item in test_set.items]

    base = made()
    assert made() == base
    assert made(seed=2) != base


@pytest.mark.slow
def test_grammar_settings_change_no_test_item(runs) -> None:
    base = runs("default", **RICH)
    other = runs("default", **GRAMMARS["marked"], **RICH)
    assert [s.name for s in other.test_sets] == [s.name for s in base.test_sets]
    different = 0
    for (_, a_true, a_false), (_, b_true, b_false) in zip(
        pairs_of(base), pairs_of(other), strict=True
    ):
        for a, b in ((a_true, b_true), (a_false, b_false)):
            assert a.proposition == b.proposition and a.meta == b.meta
            assert a.input["document"] == b.input["document"]
            assert a.input["logical_form"] == b.input["logical_form"]
            assert a.input["propositional"] == b.input["propositional"]
            different += a.input["tokens"] != b.input["tokens"]
    assert different > 100  # the words do change
