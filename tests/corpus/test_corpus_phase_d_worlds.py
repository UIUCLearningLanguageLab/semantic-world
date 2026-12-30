"""The corpus on the worlds with the phase (d) features (stage d7a of
``docs/specs/WORLD_PHASE_D.md``: "the corpus runs on the new worlds, saying nothing new", and
the oracle "learns every new world feature"; since stage d7b those worlds are the tiny and
default worlds themselves, WM.161 and WM.162).

The worlds are ``tiny`` and ``default`` (computed literals, links, places in space, parts, the
attachment pair fluent, chains; the default world in the slow tier), ``tiny_carry`` (carrying
always and conditionally, by hand), and ``tiny_assembly`` (the attachment and an arrangement
fact, by hand). What the tests check, as
properties: no sentence, test item, or lexeme names a symbol of a kind the corpus does not yet
state (a computed fact other than ``SAME``, a link, a coordinate or its poles, a part property,
a count, a chain); the oracle's replay of every scene agrees with ``history.replay`` at every
time point, on every base fluent, every numeric fluent, and every pair, with the endings, the
carried changes, and the adjacency the moves read; and the scenes of a world with adjacency take
the neighbors of the participants' places as their extra places under the corpus's default
(Jon's ruling WM.129), while a world without adjacency keeps phase (c)'s one extra place. The
acceptance tests of every sentence's truth and every false item's falsity run on these worlds in
``test_corpus_documents.py`` and ``test_corpus_testsets.py``.
"""

from __future__ import annotations

import json
import re

import numpy as np
import pytest

from semantic_world.corpus.lexicon import PHASE_D_TYPES
from semantic_world.world.computed import ADJACENT
from semantic_world.world.history import replay
from semantic_world.world.runtime import relation_matrix

WORLDS = ("tiny", pytest.param("default", marks=pytest.mark.slow), "tiny_carry", "tiny_assembly")

NEW_KINDS = {"computed", "link", "place_coordinate", "part_property", "count"}
"""The symbol kinds of phase (d) that the corpus states nothing about until stage d8 and after
(``SAME.PAIRFL.k``, a computed fact since stage d1, is the exception: the corpus stated it in
phase (c))."""
NEW_LABELS = re.compile(r"\b(?<![A-Z]\.)PLACECOORDINATE\.")
"""The labels of those kinds, and the poles of the coordinates (not a coordinate named inside
a computed fact's label, such as ``VIA.PAIRFL.5.HIGHER.PLACECOORDINATE.3``, which stage d9a
states), as they would appear in a
document's logical form, a test item, or a lexeme, that no sentence states yet: since stage d9a
the computed facts of forms 1 and 3 (``PARTNERS``, ``VIA``, ``VIAOF``) are stated
(``test_corpus_stage_d9a.py``), since stage d9b the links (``test_corpus_stage_d9b.py``; a link
statement's grounding names the link symbols it re-reads), since stage d10 the counts and the
part properties (``test_corpus_stage_d10.py``), and since stage d11a the chain facts and the
form-2 facts (``test_corpus_stage_d11.py``); the coordinates alone are never stated (Jon's
ruling WM.128: they stay out of every draw of the world)."""


def _new_symbols(definition) -> set[str]:
    record = definition.record() if hasattr(definition, "record") else definition
    return {
        s["label"]
        for s in record["symbols"]
        if s["kind"] in NEW_KINDS and not s["label"].startswith("SAME.")
    }


@pytest.mark.parametrize("name", WORLDS)
def test_no_sentence_or_item_names_a_new_symbol(cases, runs, name) -> None:
    case = cases(name)
    corpus = runs(name)
    new = _new_symbols(case.world.result.definition)
    assert new, "the test needs a world with symbols of the new kinds"
    # since stage d8a the lexicon has words for some of the new symbols (the computed facts
    # with a pair reading, the adjacency relation, the part properties, the arrangement facts);
    # stage d9a states the computed facts of forms 1 and 3, stage d9b the links, stage d10 the
    # part properties and the counts, stage d11a the chain facts and the form-2 facts, and no
    # sentence or item names a coordinate
    lexicon = corpus.planner.lexicon
    old_lexemes = {
        x.concept for x in lexicon.lexemes if lexicon.concept(x.concept).type not in PHASE_D_TYPES
    }
    assert not old_lexemes & new, old_lexemes & new
    assert not any(NEW_LABELS.search(concept) for concept in old_lexemes)
    for document in corpus.documents:
        text = json.dumps(document.to_json())
        assert not NEW_LABELS.search(text), (document.label, NEW_LABELS.search(text))
    for item_set in corpus.test_sets:
        text = repr(item_set)
        assert not NEW_LABELS.search(text), (item_set.name, NEW_LABELS.search(text))
    # and the sentences do say things: the corpus is not empty on these worlds
    assert sum(len(d.sentences) for d in corpus.documents) > 50


@pytest.mark.parametrize("name", WORLDS)
def test_the_oracles_replay_agrees_with_history_replay_at_every_time_point(
    cases, runs, name
) -> None:
    """The brute-force replay of the oracle (``truth_oracle.states``: every event legal, the
    recorded pair changes exactly the replayed ones) and the runtime's ``history.replay`` give
    the same base fluents, numeric values, and pairs at every time point of every scene."""
    case = cases(name)
    corpus = runs(name)
    oracle = case.oracle()
    definition = case.world.definition
    labels = definition.entity_labels
    base = definition.base_fluents
    numeric = definition.numeric_fluents
    steps = 0
    for scene in corpus.planner.scenes:
        states = replay(definition, scene)
        record = json.loads(json.dumps(scene.to_json()))
        oracle_states = oracle.states(record)
        oracle_numerics = oracle.numerics(record)
        oracle_pairs = oracle.pairs_at(record)
        assert len(states) == len(oracle_states) == len(scene.steps) + 1
        steps += len(scene.steps)
        for time, state in enumerate(states):
            for participant in scene.participants:
                row = definition.entity_index(participant)
                expected = frozenset(f for j, f in enumerate(base) if state.values[row, j])
                assert oracle_states[time][participant] == expected, (scene.label, time)
                for j, fluent in enumerate(numeric):
                    assert oracle_numerics[time][participant][fluent] == pytest.approx(
                        float(state.numeric[row, j]), abs=1e-9
                    ), (scene.label, time, participant, fluent)
            for fluent, matrix in zip(definition.pair_fluents, state.pairs, strict=True):
                targets = definition.place_labels if fluent.total else labels
                expected_pairs = {
                    (labels[int(i)], targets[int(j)])
                    for i, j in zip(*np.nonzero(matrix), strict=True)
                    if labels[int(i)] in scene.participants
                }
                replayed = {
                    (a, b) for a, b in oracle_pairs[time][fluent.label] if a in scene.participants
                }
                assert replayed == expected_pairs, (scene.label, time, fluent.label)
    assert steps > 20


def test_scenes_on_a_world_with_adjacency_take_the_neighbors_by_default(cases, runs) -> None:
    case = cases("tiny")
    corpus = runs("tiny")
    assert case.config().scene.extra_places is None
    assert corpus.config.scene.resolved()["extra_places"] == "world"
    definition = case.world.definition
    assert definition.space is not None
    adjacency = relation_matrix(definition, ADJACENT)
    places = list(definition.place_labels)
    for scene in corpus.planner.scenes:
        assert scene.places is not None and scene.initial_places is not None
        at = {
            places.index(place)
            for places_of in scene.initial_places.values()
            for place in places_of.values()
        }
        expected = set(at)
        for q in at:
            expected |= {int(n) for n in np.flatnonzero(adjacency[q])}
        assert set(scene.places) == {places[q] for q in expected}, scene.label


def test_scenes_on_a_world_without_adjacency_keep_one_extra_place(cases, runs) -> None:
    case = cases("tiny_carry")
    corpus = runs("tiny_carry")
    assert case.config().scene.extra_places is None
    definition = case.world.definition
    assert definition.space is None
    for scene in corpus.planner.scenes:
        assert scene.places is not None and scene.initial_places is not None
        at = {place for places_of in scene.initial_places.values() for place in places_of.values()}
        assert len(scene.places) == min(len(at) + 1, definition.place_count), scene.label
