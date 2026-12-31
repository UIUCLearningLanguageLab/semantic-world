"""Stage d11b of phase (d): the end of the phase, with the two forced test runs of Jon's rulings
WM.220 and WM.221 on stage d11a's open questions 1 and 2.

Both runs are on the tiny world with one setting changed in a copy of ``data/world/tiny.yaml``
written for the test, so that no shipped setting changes (WM.220, WM.221): the attachment rate
raised, with ``lexicon.backward_rate`` at 1, so that the tiny world's own structure states
backward sentences; and a chain-forming override (``pair_fluents.fluents.PAIRFL.<n>.acyclic``,
WM.160) that gives the tiny world an acyclic pair fluent beside its attachment, so that the
chain-inference set draws its items on a shipped world's structure. The measurements the
rulings asked for (the lowest attachment rate at which a backward sentence appears, and what it
takes for the chain-inference set to fill) are in the d11 proposal file, "Stage d11b".
"""

from __future__ import annotations

import copy
from collections import Counter
from pathlib import Path

import pytest
import yaml
from corpus_support import REPO, TINY_WORLD, Case
from test_corpus_pairs_places import MANY, scenes_json
from test_corpus_stage_d8a import STATE_VACUOUS
from test_corpus_stage_d9b import record_of
from test_corpus_stage_d11 import chain_sentences, closure, stated_links

from semantic_world.corpus.generate import generate
from semantic_world.corpus.grammar import BACKWARD, FORWARD
from semantic_world.corpus.histories import time_index
from semantic_world.corpus.planner import INITIAL_STATE, RESULT
from semantic_world.corpus.propositions import (
    CAUSAL_KINDS,
    CHANGE,
    CLASS,
    COMPUTED_STATE,
    NEC_ALL,
    PAIR_STATE,
    PRECONDITION,
    SOME_PREFIX,
    SOMEOF_PREFIX,
    STATE,
    VACUOUS_PAIR,
    EventTerm,
    Predicate,
    Proposition,
    backward_concept,
    is_chain_label,
    pair_fluent_of_label,
)
from semantic_world.corpus.testsets import CHAIN_INFERENCE

TINY_CORPUS = "data/corpus/tiny.yaml"

ATTACHMENT_RATE = 1.0
"""The raised attachment rate of the first forced run (WM.220): every component attached at the
start. The lowest rate at which the shipped tiny corpus's 20 documents state a backward
sentence at seed 1 is reported in the proposal file, not pinned here."""

CHAINED = {
    "PAIRFL.1": {"symmetry": "asymmetric", "acyclic": True, "initial_rate": 0.5},
    "PAIRFL.2": {"symmetry": "asymmetric", "acyclic": True, "initial_rate": 0.5},
}
"""The chain-forming override of the second forced run (WM.221). Both of the tiny world's pair
fluents between entities are drawn symmetric at seed 1, and the attachment quota made one of
them the attachment (WM.144); an acyclic override alone is ignored on a symmetric pair fluent,
and a symmetry override on one of them alone only moves the attachment to it. With both drawn
asymmetric and acyclic, one is the attachment and the other a general acyclic pair fluent,
added by an effect, whose chain fact has a preposition."""

FILL = {
    "documents": {
        "count": 2000,
        "initial_state_rate": 1.0,
        "result_rate": 0.9,
        "mix": {
            "encyclopedic_category": 0,
            "encyclopedic_feature": 0,
            "entity": 0,
            "situational": 1,
        },
    },
    "scene": {"size": [9, 12]},
    "propositions": {"negation_rate": {"state": 0.0}},
    "test_sets": {"size": 20},
}
"""What it takes for the chain-inference set to fill on the override world: situational
documents alone, scenes of nine to twelve of the twelve entities, an initial-state sentence for
every participant and none of them negative, and many documents, since each participant gets
one initial-state sentence, drawn among the tiny world's fluents, poles, pairs, and computed
facts, so that a document states two pairs of one chain at one time point only now and then."""


def _merged(base: dict, changes: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in changes.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merged(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


@pytest.fixture(scope="module")
def tiny_variant(tmp_path_factory: pytest.TempPathFactory):
    """A copy of the tiny world's configuration with the given sections changed, defined
    once per variant, as a :class:`Case` with its world run folder."""
    root = tmp_path_factory.mktemp("tiny_variants")
    made: dict[str, Case] = {}

    def variant(name: str, **changes) -> Case:
        if name not in made:
            data = yaml.safe_load((REPO / TINY_WORLD).read_text(encoding="utf-8"))
            data = _merged(data, changes)
            data["name"] = f"tiny_{name}"
            path = root / f"tiny_{name}.yaml"
            path.write_text(yaml.safe_dump(data), encoding="utf-8")
            made[name] = Case(f"tiny_{name}", str(path), root / name)
        return made[name]

    return variant


def tiny_corpus_settings() -> dict:
    """The shipped tiny corpus's own settings (``data/corpus/tiny.yaml``), without its world."""
    data = yaml.safe_load((REPO / TINY_CORPUS).read_text(encoding="utf-8"))
    return {key: value for key, value in data.items() if key not in ("name", "seed", "world")}


# ---------------------------------------------------------------------------------------------
# WM.220: backward sentences on the tiny world with the attachment rate raised
# ---------------------------------------------------------------------------------------------


def _backward_sentences(corpus) -> list:
    return [
        (document, sentence)
        for document in corpus.documents
        for sentence in document.sentences
        if sentence.frame == BACKWARD
    ]


def _check_backward(case: Case, corpus, settings: dict) -> Counter:
    """Every backward sentence of a run is about a pair fluent between entities with a backward
    word that is not symmetric, carries the backward word, and is true by the independent
    oracle; its logical form is the forward fact."""
    facts, world = corpus.planner.facts, case.world
    oracle = case.oracle(**settings)
    scenes = scenes_json(corpus)
    seen: Counter = Counter()
    for _, sentence in _backward_sentences(corpus):
        proposition, predication = sentence.proposition, sentence.plan.predication
        label = predication.label
        assert predication.backward and label in facts.backward_prepositions
        assert not world.symmetric(label)
        assert backward_concept(label) in sentence.sentence.conceptual.split()
        if proposition.level == CLASS:
            assert oracle.truth(sentence.logical_form) is True
        else:
            assert proposition.level in (STATE, CHANGE)
            assert sentence.section in (INITIAL_STATE, RESULT)
            form = sentence.logical_form
            assert form["subject"]["instance"] == proposition.subject
            assert form["predicate"]["patient"]["instance"] == proposition.predicate.patient
            assert oracle.truth(form, scenes[proposition.scene]) is True, sentence.label
        seen[proposition.level] += 1
    return seen


def test_backward_sentences_appear_on_the_tiny_world_with_the_attachment_rate_raised(
    tiny_variant,
) -> None:
    """Jon's ruling WM.220: on the tiny world with the attachment rate raised and
    ``lexicon.backward_rate`` at 1, the shipped tiny corpus's own 20 documents state a backward
    sentence, and every one is true by the oracle; its one pair fluent with a backward word is
    the attachment, whose pairs are common enough to be stated at the raised rate. At the rate
    1 no frame that the draw decides is forward."""
    case = tiny_variant("attached", parts={"attachment_rate": ATTACHMENT_RATE})
    record = record_of(case)
    attachment = next(
        s["label"] for s in record["symbols"] if s["kind"] == "pair_fluent" and s.get("attachment")
    )
    assert (
        next(s for s in record["symbols"] if s["label"] == attachment)["initial_rate"]
        == ATTACHMENT_RATE
    )
    settings = _merged(tiny_corpus_settings(), {"lexicon": {"backward_rate": 1.0}})
    corpus = generate(case.config(**settings), case.world)
    assert corpus.planner.facts.backward_prepositions == (attachment,)
    seen = _check_backward(case, corpus, settings)
    assert sum(seen.values()) > 0, "no backward sentence at the raised rate"
    frames = corpus.stats["states"]["frames"]
    assert frames.get("forward_by_rate", 0) == 0
    assert sum(frames.values()) >= seen[STATE] + seen[CHANGE]
    for _, sentence in _backward_sentences(corpus):
        assert sentence.proposition.predicate.label == attachment


def test_every_backward_sentence_of_a_long_run_at_the_raised_rate_is_true(tiny_variant) -> None:
    """The same world under the settings that make many state, result, and class sentences,
    with 200 documents and every drawn frame backward: backward sentences appear at the
    instance level, every one is true by the oracle, and no drawn frame is forward."""
    case = tiny_variant("attached", parts={"attachment_rate": ATTACHMENT_RATE})
    settings = _merged(MANY, {"lexicon": {"backward_rate": 1.0}, "test_sets": {"size": 20}})
    settings["documents"]["count"] = 200
    corpus = generate(case.config(**settings), case.world)
    seen = _check_backward(case, corpus, settings)
    assert seen[STATE] + seen[CHANGE] > 0, "no backward sentence at the instance level"
    assert corpus.stats["states"]["frames"].get("forward_by_rate", 0) == 0
    assert any(
        sentence.frame == FORWARD
        for document in corpus.documents
        for sentence in document.sentences
    ), "the topic or the order of mention decides some frames forward"


# ---------------------------------------------------------------------------------------------
# WM.221: the chain-inference set on the tiny world with a chain-forming override
# ---------------------------------------------------------------------------------------------


def test_the_override_gives_the_tiny_world_a_general_acyclic_pair_fluent(tiny_variant) -> None:
    """The chain-forming override (WM.160) makes both pair fluents between entities asymmetric
    and acyclic; one is the attachment, carried always, and the other a general acyclic pair
    fluent whose chain fact some literal of the dynamics reads, so that it has a preposition: the
    compiled chain literal of origin ``acyclic`` on every add of the pair fluent, or a drawn
    chain literal (the ``chain`` kind of WM.156, or the quota ``chain_rules`` of WM.163)."""
    case = tiny_variant("chained", pair_fluents={"fluents": CHAINED})
    world, facts = case.world, case.facts()
    record = record_of(case)
    fluents = {s["label"]: s for s in record["symbols"] if s["kind"] == "pair_fluent"}
    between = [s for s in fluents.values() if s["signature"] == ["entity", "entity"]]
    assert len(between) == 2 and all(s["acyclic"] is True for s in between)
    assert all(s["symmetry"] == "asymmetric" for s in between)
    attached = [s["label"] for s in between if s.get("attachment")]
    plain = [s["label"] for s in between if not s.get("attachment")]
    assert len(attached) == 1 and len(plain) == 1
    (plain,) = plain
    assert "carry" not in fluents[plain]
    chain = f"CHAIN.{plain}"
    assert world.is_chain_fact(chain) and chain in facts.chain_prepositions
    readers = [
        (event["label"], literal.get("origin", "drawn"))
        for event in record["event_types"]
        for literal in event["precondition"]["literals"]
        if literal.get("kind") == "chain" and literal.get("fact") == chain
    ]
    assert readers, "no literal of the dynamics reads the chain fact"
    for event in record["event_types"]:
        adds = [
            effect
            for effect in event["effects"]
            if effect.get("pair_fluent") == plain and effect.get("value") is True
        ]
        if adds:
            assert (event["label"], "acyclic") in readers, "an add without the compiled literal"


def test_chain_facts_and_chain_inference_items_appear_under_the_override(tiny_variant) -> None:
    """On the override world, under the settings that fill the set, positive chain facts are
    stated and the chain-inference set draws its items; every chain item, in the chain-inference
    set or in another state set, agrees with the brute-force closure of the replayed pairs and
    with the oracle; and every chain-inference item follows from the pairs and chains its
    document stated, over two or more links, and was not itself stated."""
    case = tiny_variant("chained", pair_fluents={"fluents": CHAINED})
    corpus = generate(case.config(**FILL), case.world)
    oracle = case.oracle(**FILL)
    scenes = scenes_json(corpus)
    documents = {document.label: document for document in corpus.documents}
    positive = [
        s
        for _, s in chain_sentences(corpus)
        if s.proposition.polarity and s.proposition.level == STATE
    ]
    assert positive, "no positive chain state"
    for sentence in positive:
        assert oracle.truth(sentence.logical_form, scenes[sentence.proposition.scene]) is True
    sets = [t for t in corpus.test_sets if t.change == CHAIN_INFERENCE]
    assert {t.name for t in sets} == {"state_chain_changed", "state_chain_unchanged"}
    pairs = [(t, true, false) for t in sets for true, false in t.pairs]
    assert pairs, "no chain-inference item under the override"
    for _, true, false in pairs:
        proposition = true.proposition
        chain = proposition.predicate.label
        assert is_chain_label(chain)
        document = documents[true.input["document"]]
        links = stated_links(document, chain).get(time_index(proposition.time), set())
        start, end = proposition.subject, proposition.predicate.patient
        assert (start, end) not in links
        assert closure(links).get((start, end), 0) >= 2
        assert true.meta["chain_length"] == closure(links)[(start, end)]
        scene = scenes[proposition.scene]
        assert oracle.truth(true.input["logical_form"], scene) is True
        assert oracle.truth(false.input["logical_form"], scene) is False
    found: Counter = Counter()
    for test_set in corpus.test_sets:
        if test_set.level != STATE:
            continue
        for true, false in test_set.pairs:
            for item in (true, false):
                p = item.proposition
                if not is_chain_label(p.predicate.label):
                    continue
                scene = scenes[p.scene]
                fluent = pair_fluent_of_label(p.predicate.label)
                held = set(oracle.pairs_at(scene, time_index(p.time))[fluent])
                entailed = (p.subject, p.predicate.patient) in closure(held)
                assert (entailed == p.polarity) == (item is true), item.input["propositional"]
                found[test_set.change] += 1
    assert found[CHAIN_INFERENCE] == 2 * len(pairs)
    stated = sum(
        1
        for document in corpus.documents
        for sentence in document.sentences
        if sentence.proposition.predicate.kind == PAIR_STATE and sentence.proposition.polarity
    )
    assert stated > 0


__all__ = ["Path", "COMPUTED_STATE"]


# The follow-up of December 30, 2026 (Jon's rulings WM.224 to WM.231) ------------------------
#
# WM.227: the rule against empty statements (WM.92), under ``propositions.vacuous``, extends to
# the causal statements whose literal is about a pair fluent or computed fact that can never
# hold.


def _never_and_held(truth, world) -> tuple[str, list[str]]:
    never = [f for f in world.pair_fluents if not truth.can_hold(f)]
    assert never, "the tiny world has a pair fluent that never holds"
    return never[0], [f for f in world.pair_fluents if truth.can_hold(f)]


def _performable(facts, world) -> str:
    depths = world.reachability.depths
    found = [e for e in facts.causal_event_types if depths.get(e) is not None]
    assert found, "an event type some binding can perform"
    return found[0]


def test_a_causal_statement_about_a_symbol_that_never_holds_is_empty(runs) -> None:
    corpus = runs("tiny")
    planner = corpus.planner
    facts, truth, world = planner.facts, planner.truth, planner.world
    assert truth.skips_vacuous
    fluent, held = _never_and_held(truth, world)
    event_type = _performable(facts, world)
    labels = (fluent, f"{SOME_PREFIX}{fluent}", f"{SOMEOF_PREFIX}{fluent}", f"SAME.{fluent}")
    for label in labels:
        assert not truth.causal_symbol_can_hold(label)
        for kind in CAUSAL_KINDS:
            for value in (True, False):
                predicate = Predicate(kind, label, value=value)
                proposition = Proposition(
                    CLASS, EventTerm(event_type, "agent"), predicate, True, NEC_ALL
                )
                assert truth.vacuous(proposition) == VACUOUS_PAIR, (label, kind, value)
                assert truth.empty(proposition) and truth.grounded(proposition) is None
    # a pair fluent that can hold makes no empty statement by this rule
    for label in held:
        assert truth.causal_symbol_can_hold(label)
        predicate = Predicate(PRECONDITION, label, value=False)
        proposition = Proposition(CLASS, EventTerm(event_type, "agent"), predicate, True, NEC_ALL)
        assert truth.vacuous(proposition) is None
    # every causal statement the corpus can state reads a symbol that can hold
    statements = facts.causal_statements()
    for proposition in statements:
        if proposition.predicate.pair_literal:
            assert truth.causal_symbol_can_hold(proposition.predicate.label)
    # the pair-entry report counts the literals and effects left out for the reason
    unstated = facts.causal_report["pair_entries"]["unstated"]
    assert "never_holds" in unstated and unstated["never_holds"] >= 0
    # no sentence or test item of the corpus is such a statement
    for document in corpus.documents:
        for sentence in document.sentences:
            assert truth.vacuous(sentence.proposition) is None
    for item_set in corpus.test_sets:
        for item in item_set.items:
            assert truth.vacuous(Proposition.from_json(item.input["logical_form"])) is None


def test_with_vacuous_state_the_causal_statements_about_them_are_stated(runs) -> None:
    """Under ``propositions.vacuous: state`` the rule changes nothing: the statements about the
    never-holding pair fluent that the definition makes are in the pool, and the report counts
    none as left out for the reason."""
    corpus = runs("tiny", **STATE_VACUOUS)
    planner = corpus.planner
    facts, truth, world = planner.facts, planner.truth, planner.world
    assert not truth.skips_vacuous
    fluent, _ = _never_and_held(truth, world)
    about = [
        p
        for p in facts.causal_statements()
        if p.predicate.pair_literal and pair_fluent_of_label(p.predicate.label) == fluent
    ]
    assert about, "the tiny world's definition makes a causal statement about the pair fluent"
    for proposition in about:
        assert truth.vacuous(proposition) == VACUOUS_PAIR and not truth.empty(proposition)
    assert facts.causal_report["pair_entries"]["unstated"]["never_holds"] == 0
