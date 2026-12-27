"""Stage 1 acceptance tests: the lexicon.

Every concept type gets lexemes in the configured proportions. With both knobs at 0, lexemes and
concepts are one to one. With the knobs on, the realized synonym and homonym rates are within
tolerance of the configured rates.
"""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any

import numpy as np
import polars as pl
import pytest
from corpus_support import DEFAULT_WORLD, TINY_WORLD, corpus_config

from semantic_world.corpus import Lexicon, Streams, build_lexicon, load_world
from semantic_world.corpus.config import CONCEPT_TYPES
from semantic_world.corpus.lexicon import (
    ADJECTIVE,
    AGREEMENT_WORDS,
    EVERY_PAIR,
    FUNCTION,
    FUNCTION_WORD,
    FUNCTION_WORDS,
    GENERIC,
    INTRANSITIVE_VERB,
    LEXICON_COLUMNS,
    NO_PAIR,
    NOUN,
    PART_NOUN,
    PHASE_D_TYPES,
    PLACE_TYPES,
    PREPOSITION,
    THING,
    TRANSITIVE_VERB,
    backward_of,
    event_types_without_word,
    function_word_glosses,
    relation_extent,
    world_concepts,
)
from semantic_world.corpus.world import EVENT_TYPE1_KIND, PART_KIND, PROPERTY_KIND

SEEDS = range(1, 21)


def lexicon_of(world, path: str = DEFAULT_WORLD, seed: int = 1, **sections: Any) -> Lexicon:
    config = corpus_config(path, seed=seed, **sections)
    return build_lexicon(config, world, Streams(config.seed))


def round_half_up(x: float) -> int:
    return math.floor(x + 0.5)


PHASE_C_TYPES = ("pair", "same", *PLACE_TYPES)
"""The concept types of phase (c) (stage c4b), which come after the generic noun."""

# ---------------------------------------------------------------------------------------------
# Concepts
# ---------------------------------------------------------------------------------------------


@pytest.mark.slow
def test_concepts_of_the_default_world(default_world) -> None:
    world = default_world
    lexicon = lexicon_of(world)
    labels = {t: [c.label for c in lexicon.of_type(t)] for t in CONCEPT_TYPES}
    assert labels["category"] == list(world.categories)
    assert labels["property"] == list(world.features[PROPERTY_KIND])
    assert labels["part"] == list(world.features[PART_KIND])
    # one state adjective per fluent, base and derived, in the definition's order
    assert labels["state"] == list(world.fluents)
    assert all(label.startswith("BOOLFL.") for label in labels["state"])
    assert labels["event_unary"] == list(world.features[EVENT_TYPE1_KIND])
    assert labels["event"] == [
        v for v in world.binary_leaves if v not in lexicon.event_types_without_word
    ]
    assert labels["event_category"] == [
        v
        for v in world.binary
        if world.event_types[v].category and v not in lexicon.event_types_without_word
    ]
    # every two-place leaf event type has a patient capacity; the named proportion of the
    # configuration (a quarter by default) get words
    assert labels["patient_projection"] == list(world.patient_capacities)
    assert len(labels["patient_projection"]) == len(world.binary_leaves)
    proportion = corpus_config().lexicon.named_proportion["patient_projection"]
    assert sum(lexicon.is_named(c) for c in labels["patient_projection"]) == round_half_up(
        proportion * len(labels["patient_projection"])
    )
    assert labels["scalar"] == [
        f"{dimension}.{pole}" for dimension in world.scalars for pole in ("HIGH", "LOW")
    ]
    # the generic noun, and since stage c5a the generic noun for places, the last content
    # concept of that stage; since stage c5b (WM.75) only the prepositions of the pair fluents
    # that the dynamics use and no literal reads as a pair follow it
    assert [c.label for c in lexicon.of_type(GENERIC)] == [THING, "SOMEPLACE"]
    read = world.pair_fluents_read()
    later = [f for f in world.pair_fluents_used() if f not in read]
    concepts = [x.concept for x in lexicon.content_lexemes]
    place_noun = concepts.index("SOMEPLACE")
    assert concepts[place_noun + 1 : place_noun + 1 + len(later)] == later
    # and the phase (d) concepts (stage d8a) follow them, the last content lexemes of all
    phase_d = concepts[place_noun + 1 + len(later) :]
    assert phase_d and all(lexicon.concept(c).type in PHASE_D_TYPES for c in phase_d)
    # no agent capacity is a concept: the event type itself is the word
    assert not any(c.label.startswith("CAN.") for c in lexicon.concepts)


@pytest.mark.slow
def test_parts_of_speech(default_world) -> None:
    lexicon = lexicon_of(default_world)
    expected = {
        "category": NOUN,
        "property": ADJECTIVE,
        "part": PART_NOUN,
        "state": ADJECTIVE,
        "event_unary": INTRANSITIVE_VERB,
        "event": TRANSITIVE_VERB,
        "event_category": TRANSITIVE_VERB,
        "patient_projection": ADJECTIVE,
        "scalar": ADJECTIVE,
        "numeric": ADJECTIVE,
        # phase (c) (stage c4b): the prepositions and the places' words
        "pair": PREPOSITION,
        "same": PREPOSITION,
        "place_category": NOUN,
        "place_is": ADJECTIVE,
        "place_has": PART_NOUN,
        "place_scalar": ADJECTIVE,
        "place_event": TRANSITIVE_VERB,
        "place_patient_projection": ADJECTIVE,
        # phase (d) (stage d8a): the prepositions of the computed facts, the backward words,
        # and the adjacency relation, the part property adjectives, and the arrangement noun
        "computed": PREPOSITION,
        "backward": PREPOSITION,
        "place_relation": PREPOSITION,
        "part_property": ADJECTIVE,
        "arrangement": NOUN,
        GENERIC: NOUN,
        FUNCTION: FUNCTION_WORD,
    }
    for concept in lexicon.concepts:
        assert concept.pos == expected[concept.type], concept
    for lexeme in lexicon.lexemes:
        assert lexeme.pos == lexicon.concept(lexeme.concept).pos


@pytest.mark.slow
def test_concept_order_follows_the_specification_table(default_world) -> None:
    lexicon = lexicon_of(default_world)
    types = [c.type for c in lexicon.concepts]
    # the generic noun stands after the entities' concepts and before the phase (c) concepts
    # (stage c4b), so that every content lexeme of a world without them keeps its label; the
    # tiny and default place taxonomies have no place parts, so place_has is empty
    phase_c = [t for t in PHASE_C_TYPES if t != "place_has"]
    # and the generic noun for places (stage c5a) stands after them, followed by the
    # prepositions of the pair fluents that no literal reads as a pair (stage c5b, WM.75: the
    # default world has one) and then by the phase (d) concepts (stage d8a), in the order of
    # the specification's table; the default world has every one of their types
    before = [t for t in CONCEPT_TYPES if t not in PHASE_C_TYPES and t not in PHASE_D_TYPES]
    order = [*before, GENERIC, *phase_c, GENERIC, "pair", *PHASE_D_TYPES, FUNCTION]
    assert [t for i, t in enumerate(types) if i == 0 or types[i - 1] != t] == order


def test_a_world_without_two_place_event_types_or_scalars(world_files) -> None:
    world = load_world(corpus_config(world_files["plain"]))
    lexicon = lexicon_of(world, world_files["plain"])
    for concept_type in ("event", "event_category", "patient_projection", "scalar"):
        assert lexicon.of_type(concept_type) == ()
    assert lexicon.event_types_without_word == {}
    # the plain world has places (the default place taxonomy, stage c1) and no location
    # fluent, so its place event types have no dynamics and no word (stage c4b), while its
    # categories of places, its place features, and its place scalars have words
    place_types = ("place_category", "place_is", "place_has", "place_scalar")
    assert lexicon.of_type("place_event") == () and lexicon.of_type("pair") == ()
    assert len(lexicon.of_type("place_category")) > 0
    assert len(lexicon.content_lexemes) == sum(
        len(lexicon.of_type(t)) for t in ("category", "property", "part", "event_unary")
    ) + 2 + sum(len(lexicon.of_type(t)) for t in place_types) + sum(
        lexicon.is_named(c.label) for c in lexicon.of_type("place_patient_projection")
    )  # and the two generic nouns, of things and (stage c5a) of places
    assert [c.label for c in lexicon.of_type(GENERIC)] == ["THING", "SOMEPLACE"]
    assert lexicon.content_lexemes[-1].concept == "SOMEPLACE"  # last: the others keep their labels
    assert lexicon.stats()["lexemes_by_pos"][TRANSITIVE_VERB] == 0


# ---------------------------------------------------------------------------------------------
# Verbs without a word
# ---------------------------------------------------------------------------------------------


def test_an_event_type_category_that_holds_for_every_pair_gets_no_lexeme(cases) -> None:
    # In the deep world, the base relation of EVENTTYPE2.2 holds for every pair (since stage
    # a5b, every category of the tiny world has a defining constraint).
    case = cases("deep")
    world = case.world
    lexicon = case.lexicon()
    n = world.count
    assert world.able("EVENTTYPE2.2").sum() == n * (n - 1)
    assert lexicon.event_types_without_word == {"EVENTTYPE2.2": EVERY_PAIR}
    assert not lexicon.is_named("EVENTTYPE2.2") and lexicon.lexemes_of("EVENTTYPE2.2") == ()
    assert "EVENTTYPE2.2" not in {c.label for c in lexicon.concepts}
    assert "EVENTTYPE2.2" not in lexicon.unnamed  # left out as a concept, not by the proportion
    assert [c.label for c in lexicon.of_type("event_category")] == ["EVENTTYPE2.1"]
    assert [c.label for c in lexicon.of_type("event")] == [
        "EVENTTYPE2.1.1", "EVENTTYPE2.1.2", "EVENTTYPE2.2.1", "EVENTTYPE2.2.2"
    ]  # fmt: skip
    assert lexicon.stats()["event_types_without_word"] == {"EVENTTYPE2.2": EVERY_PAIR}


@pytest.mark.parametrize(
    "world_name", ["tiny_world", pytest.param("default_world", marks=pytest.mark.slow)]
)
def test_event_types_without_a_word_match_brute_force(world_name: str, request) -> None:
    world = request.getfixturevalue(world_name)
    named = {c.label for c in world_concepts(world)}
    without_word = event_types_without_word(world)
    for label in world.binary:
        holds = world.able(label)[~np.eye(world.count, dtype=bool)]
        if holds.all():
            assert without_word[label] == EVERY_PAIR
        elif not holds.any():
            assert without_word[label] == NO_PAIR
        else:
            assert label not in without_word
        assert (label in named) != (label in without_word)


def test_relation_extent() -> None:
    def world(matrix: np.ndarray):
        return SimpleNamespace(
            count=len(matrix), able=lambda label: matrix, is_place_event_type=lambda label: False
        )

    every = ~np.eye(4, dtype=bool)
    assert relation_extent(world(every), "EVENTTYPE2.1") == EVERY_PAIR
    assert relation_extent(world(np.zeros((4, 4), dtype=bool)), "EVENTTYPE2.1") == NO_PAIR
    some = every.copy()
    some[0, 1] = False
    assert relation_extent(world(some), "EVENTTYPE2.1") is None
    one = np.zeros((4, 4), dtype=bool)
    one[2, 3] = True
    assert relation_extent(world(one), "EVENTTYPE2.1") is None
    # a single instance has no pair
    assert relation_extent(world(np.zeros((1, 1), dtype=bool)), "EVENTTYPE2.1") == NO_PAIR


def test_an_event_type_that_holds_for_no_pair_gets_no_lexeme(tiny_world, monkeypatch) -> None:
    n = tiny_world.count
    tiny_world.able("EVENTTYPE2.2.1")  # fill the table, then blank one event type
    monkeypatch.setitem(tiny_world._able, "EVENTTYPE2.2.1", np.zeros((n, n), dtype=bool))
    lexicon = lexicon_of(tiny_world, TINY_WORLD)
    assert lexicon.event_types_without_word == {"EVENTTYPE2.2.1": NO_PAIR}
    assert [c.label for c in lexicon.of_type("event")] == [
        "EVENTTYPE2.1.1", "EVENTTYPE2.1.2", "EVENTTYPE2.2.2"
    ]  # fmt: skip


# ---------------------------------------------------------------------------------------------
# Named proportions
# ---------------------------------------------------------------------------------------------


def units(lexicon: Lexicon, concept_type: str) -> list[str]:
    """The units a named proportion counts: concepts, or scalar dimensions."""
    labels = [c.label for c in lexicon.of_type(concept_type)]
    if concept_type in ("scalar", "numeric", "place_scalar"):
        return sorted({label.rsplit(".", 1)[0] for label in labels})
    return labels


@pytest.mark.slow
@pytest.mark.parametrize("proportion", [0.0, 0.25, 0.5, 0.8, 1.0])
def test_every_concept_type_gets_lexemes_in_the_configured_proportion(
    default_world, proportion: float
) -> None:
    proportions = dict.fromkeys(CONCEPT_TYPES, proportion)
    for seed in (1, 2, 3):
        lexicon = lexicon_of(default_world, seed=seed, lexicon={"named_proportion": proportions})
        for concept_type in CONCEPT_TYPES:
            all_units = units(lexicon, concept_type)
            named = [u for u in all_units if lexicon.is_named(u) or lexicon.is_named(u + ".HIGH")]
            if concept_type == "backward":
                # a backward word is named only with its preposition (stage d8a): the draw
                # names its share, and those whose pair fluent has no word are left out
                assert len(named) <= round_half_up(proportion * len(all_units))
                assert all(lexicon.is_named(backward_of(u)) for u in named)
                continue
            assert len(named) == round_half_up(proportion * len(all_units)), concept_type
        # the generic noun and the function words always have words
        assert lexicon.is_named(THING)
        assert all(lexicon.is_named(c.label) for c in lexicon.of_type(FUNCTION))
        content = [c.label for c in lexicon.concepts if c.content]
        assert set(lexicon.unnamed) == {label for label in content if not lexicon.is_named(label)}
        assert list(lexicon.unnamed) == [label for label in content if label in lexicon.unnamed]


@pytest.mark.slow
def test_each_type_has_its_own_proportion(default_world) -> None:
    proportions = {
        "category": 0.5,
        "property": 0.1,
        "part": 1.0,
        "event_unary": 0.75,
        "event": 0.4,
        "event_category": 0.0,
        "patient_projection": 0.5,
        "scalar": 0.5,
    }
    lexicon = lexicon_of(default_world, lexicon={"named_proportion": proportions})
    counts = lexicon.stats()
    # the concepts of the world, by type, and the named share of each type rounded half up;
    # a scalar dimension is named with both of its poles
    concepts = {t: len(lexicon.of_type(t)) for t in CONCEPT_TYPES}
    assert concepts["category"] == len(default_world.categories)
    assert concepts["state"] == len(default_world.fluents)
    assert concepts["scalar"] == 2 * len(default_world.scalars)
    # two generic nouns: of things, and (stage c5a) of places; the function words with the
    # number and count words of stage d8a
    function = len(function_word_glosses(corpus_config(DEFAULT_WORLD), default_world))
    assert function > len(FUNCTION_WORDS)
    assert counts["concepts"] == {**concepts, GENERIC: 2, FUNCTION: function}
    # the default proportion of a type the test leaves out is 1.0, and a quarter for the place
    # patient capacities (stage c4b), as for the entities'
    named = {
        t: round_half_up(
            proportions.get(t, 0.25 if t == "place_patient_projection" else 1.0)
            * len(units(lexicon, t))
        )
        * (2 if t in ("scalar", "numeric", "place_scalar") else 1)
        for t in CONCEPT_TYPES
    }
    assert counts["named_concepts"] == {**named, GENERIC: 2, FUNCTION: function}
    assert 0 < named["category"] < concepts["category"] and named["event_category"] == 0


@pytest.mark.slow
def test_the_poles_of_a_scalar_dimension_are_named_together(default_world) -> None:
    seen = set()
    for seed in SEEDS:
        lexicon = lexicon_of(
            default_world, seed=seed, lexicon={"named_proportion": {"scalar": 0.5}}
        )
        named = [c.label for c in lexicon.of_type("scalar") if lexicon.is_named(c.label)]
        assert named in (
            ["SCALARDIM.1.HIGH", "SCALARDIM.1.LOW"],
            ["SCALARDIM.2.HIGH", "SCALARDIM.2.LOW"],
        )
        seen.add(named[0])
    assert len(seen) == 2  # the dimension is drawn at random


@pytest.mark.slow
def test_one_types_proportion_never_changes_another_types_concepts(default_world) -> None:
    def named(lexicon: Lexicon, concept_type: str) -> list[str]:
        return [c.label for c in lexicon.of_type(concept_type) if lexicon.is_named(c.label)]

    half = dict.fromkeys(CONCEPT_TYPES, 0.5)
    base = lexicon_of(default_world, lexicon={"named_proportion": half})
    changed = lexicon_of(default_world, lexicon={"named_proportion": {**half, "property": 0.2}})
    assert named(changed, "property") != named(base, "property")
    for concept_type in CONCEPT_TYPES:
        if concept_type != "property":
            assert named(changed, concept_type) == named(base, concept_type)


@pytest.mark.slow
def test_the_named_concepts_are_drawn_at_random(default_world) -> None:
    half = {"named_proportion": {"category": 0.5}}
    draws = {tuple(lexicon_of(default_world, seed=seed, lexicon=half).unnamed) for seed in SEEDS}
    assert len(draws) == len(SEEDS)
    assert lexicon_of(default_world, seed=3, lexicon=half) == lexicon_of(
        default_world, seed=3, lexicon=half
    )


# ---------------------------------------------------------------------------------------------
# One lexeme per concept
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "world_name", ["tiny_world", pytest.param("default_world", marks=pytest.mark.slow)]
)
@pytest.mark.slow
def test_with_both_knobs_at_zero_lexemes_and_concepts_are_one_to_one(
    world_name: str, request
) -> None:
    world = request.getfixturevalue(world_name)
    path = TINY_WORLD if world_name == "tiny_world" else DEFAULT_WORLD
    every = {"named_proportion": {"patient_projection": 1.0, "place_patient_projection": 1.0}}
    lexicon = lexicon_of(world, path, lexicon=every)
    assert lexicon.unnamed == ()
    assert [x.concept for x in lexicon.lexemes] == [c.label for c in lexicon.concepts]
    for concept in lexicon.concepts:
        (lexeme,) = lexicon.lexemes_of(concept.label)
        assert (lexeme.concept, lexeme.pos, lexeme.gloss) == (
            concept.label,
            concept.pos,
            concept.gloss,
        )
    assert all(x.same_form_as is None for x in lexicon.lexemes)
    assert lexicon.homonym_pairs() == ()
    stats = lexicon.stats()
    assert stats["synonym_rate"] == 0 and stats["homonym_rate"] == 0
    assert stats["lexemes"] == len(lexicon.concepts)


@pytest.mark.slow
def test_lexeme_labels(default_world) -> None:
    lexicon = lexicon_of(default_world)
    total = len(lexicon.lexemes)
    assert [x.label for x in lexicon.lexemes] == [f"LEXEME.{i}" for i in range(1, total + 1)]
    # one lexeme per named content concept, then one per function word
    content = len(lexicon.content_lexemes)
    assert content == sum(c.content and lexicon.is_named(c.label) for c in lexicon.concepts)
    glosses = function_word_glosses(corpus_config(DEFAULT_WORLD), default_world)
    assert len(lexicon.function_lexemes) == len(glosses) == total - content
    base = len(FUNCTION_WORDS)
    # content lexemes come first, then the function words
    assert all(x.content for x in lexicon.lexemes[:content])
    assert lexicon.lexeme("LEXEME.1").concept == "CATEGORY.1"
    # the generic noun stands right before the phase (c) lexemes (stage c4b), which come last
    # among the content lexemes
    phase_c = [
        x for x in lexicon.content_lexemes if lexicon.concept(x.concept).type in PHASE_C_TYPES
    ]
    phase_d = [
        x for x in lexicon.content_lexemes if lexicon.concept(x.concept).type in PHASE_D_TYPES
    ]
    # the generic noun for places (stage c5a) follows the phase (c) lexemes of stage c4b, and
    # the prepositions of WM.75 (stage c5b) follow it: they are phase (c) lexemes too; the
    # phase (d) lexemes (stage d8a) come after them, the last content lexemes of all
    concepts = [x.concept for x in lexicon.content_lexemes]
    place_noun = concepts.index("SOMEPLACE")
    after = lexicon.content_lexemes[place_noun + 1 :]
    assert all(x in phase_c or x in phase_d for x in after)
    assert all(x.pos == "preposition" for x in after if x in phase_c)
    assert phase_d and set(lexicon.content_lexemes[-len(phase_d) :]) == set(phase_d)
    assert phase_c and lexicon.content_lexemes[-len(phase_c) - len(phase_d) - 2].concept == THING
    assert lexicon.lexeme(f"LEXEME.{content - len(phase_c) - len(phase_d) - 1}").concept == THING
    assert lexicon.lexeme(f"LEXEME.{content + 1}").gloss == "a"
    assert lexicon.lexeme(f"LEXEME.{content + base - 3}").gloss == "become"
    assert lexicon.lexeme(f"LEXEME.{content + base - 2}").gloss == "before"
    assert lexicon.lexeme(f"LEXEME.{content + base - 1}").gloss == "than"
    assert lexicon.lexeme(f"LEXEME.{content + base}").gloss == "them"  # the last base word
    # the number and count words of stage d8a follow, at the end of the list, "only" last
    assert [x.gloss for x in lexicon.function_lexemes[base:]] == list(glosses[base:])
    assert lexicon.lexeme(f"LEXEME.{total}").gloss == "only"
    with pytest.raises(KeyError, match="unknown lexeme"):
        lexicon.lexeme(f"LEXEME.{total + 1}")
    with pytest.raises(KeyError, match="unknown concept"):
        lexicon.concept("CATEGORY.99")


@pytest.mark.slow
def test_the_same_seed_gives_the_same_lexicon(default_world) -> None:
    knobs = {
        "synonym_rate": 0.3,
        "homonym_rate": 0.2,
        "named_proportion": dict.fromkeys(CONCEPT_TYPES, 0.7),
    }
    first = lexicon_of(default_world, seed=5, lexicon=knobs)
    assert first == lexicon_of(default_world, seed=5, lexicon=knobs)
    assert first != lexicon_of(default_world, seed=6, lexicon=knobs)
    # with nothing to draw, the corpus seed does not matter (the default proportions draw the
    # named quarter of the patient capacities, so every capacity is named here)
    every = {"named_proportion": {"patient_projection": 1.0, "place_patient_projection": 1.0}}
    assert lexicon_of(default_world, seed=5, lexicon=every) == lexicon_of(
        default_world, seed=6, lexicon=every
    )


# ---------------------------------------------------------------------------------------------
# Function words
# ---------------------------------------------------------------------------------------------


def function_glosses(
    world, can_words: str = "shared", numbers: bool = True, **morphology: Any
) -> list[str]:
    lexicon = lexicon_of(
        world,
        TINY_WORLD,
        grammar={"morphology": morphology},
        lexicon={"can_words": can_words},
        quantifiers={"numbers": {"enabled": numbers}},
    )
    return [x.gloss for x in lexicon.function_lexemes]


def test_function_words(tiny_world) -> None:
    base = [
        "a", "the", "all", "most", "some", "no", "not", "can", "is", "has", "with", "without",
        "and", "that", "it", "become", "before", "than", "them",
    ]  # fmt: skip
    # them, the bound pronoun of stage c5a, is appended last: the words before it keep their order
    assert list(FUNCTION_WORDS) == base and AGREEMENT_WORDS == ("are", "have")
    # the number and count words of stage d8a (WM.90) come after them, one to the largest
    # typical count of a part in the world, and before the words a grammar setting adds
    numbers = ["one", "two", "three", "four", "at_least", "at_most", "only"]
    assert function_glosses(tiny_world) == base + numbers
    assert function_glosses(tiny_world, numbers=False) == base
    base = base + numbers
    # with distinct words for ABLE and ABLE_NOW, the language has can_now too
    assert function_glosses(tiny_world, can_words="distinct") == base + ["can_now"]
    # with agreement on, are and have are the plural forms of is and has
    assert function_glosses(tiny_world, number={"enabled": True}) == base + ["are", "have"]
    assert function_glosses(tiny_world, number={"enabled": True, "agreement": False}) == base
    assert function_glosses(tiny_world, number={"enabled": False, "agreement": True}) == base
    # an inflection realized as a separate word adds a function word, glossed like the affix
    assert function_glosses(tiny_world, number={"enabled": True, "realization": "word"}) == base + [
        "are",
        "have",
        "PLURAL",
    ]
    assert function_glosses(tiny_world, tense={"enabled": True}) == base  # an affix
    assert function_glosses(tiny_world, tense={"enabled": True, "realization": "word"}) == base + [
        "PAST"
    ]
    assert function_glosses(tiny_world, aspect={"enabled": True}) == base + ["PROGRESSIVE"]
    # the comparative is always available: an affix by default, or a word (stage b3a)
    assert function_glosses(tiny_world, comparative={"realization": "word"}) == base + [
        "COMPARATIVE"
    ]
    everything = {
        "number": {"enabled": True, "realization": "word"},
        "tense": {"enabled": True, "realization": "word"},
        "aspect": {"enabled": True, "realization": "word"},
        "comparative": {"realization": "word"},
    }
    assert function_glosses(tiny_world, **everything) == base + [
        "are",
        "have",
        "PLURAL",
        "PAST",
        "PROGRESSIVE",
        "COMPARATIVE",
    ]

    config = corpus_config(grammar={"morphology": everything})
    assert list(function_word_glosses(config, tiny_world)) == function_glosses(
        tiny_world, **everything
    )


def test_function_words_are_ordinary_lexemes(tiny_world) -> None:
    lexicon = lexicon_of(
        tiny_world, TINY_WORLD, grammar={"morphology": {"aspect": {"enabled": True}}}
    )
    the = lexicon.function_word("the")
    assert (the.pos, the.concept, the.gloss) == (FUNCTION_WORD, "THE", "the")
    assert lexicon.concept("THE").type == FUNCTION
    assert lexicon.function_word("no").concept == "NO"
    progressive = lexicon.function_word("PROGRESSIVE")
    assert (progressive.concept, progressive.gloss) == ("PROGRESSIVE", "PROGRESSIVE")
    for gloss in ("are", "PLURAL", "thing", "THING"):
        with pytest.raises(KeyError, match="no function word"):
            lexicon.function_word(gloss)


@pytest.mark.slow
def test_grammar_settings_never_change_a_content_lexeme(default_world) -> None:
    knobs = {"synonym_rate": 0.3, "homonym_rate": 0.2}
    base = lexicon_of(default_world, lexicon=knobs)
    grammar = {
        "word_order": {"clause": "SOV", "adjective": "after"},
        "morphology": {
            "number": {"enabled": True, "realization": "word"},
            "tense": {"enabled": True},
            "aspect": {"enabled": True},
        },
    }
    changed = lexicon_of(default_world, lexicon=knobs, grammar=grammar)
    assert changed.content_lexemes == base.content_lexemes
    assert len(changed.function_lexemes) == len(base.function_lexemes) + 4
    shared = len(base.function_lexemes)
    assert changed.function_lexemes[:shared] == base.function_lexemes


# ---------------------------------------------------------------------------------------------
# Synonyms
# ---------------------------------------------------------------------------------------------


@pytest.mark.slow
def test_the_realized_synonym_rate_is_within_tolerance(default_world) -> None:
    for rate in (0.1, 0.3, 0.6):
        rates = [
            lexicon_of(default_world, seed=seed, lexicon={"synonym_rate": rate}).stats()[
                "synonym_rate"
            ]
            for seed in SEEDS
        ]
        # 199 content concepts and 20 seeds: the standard error of the mean is under 0.01
        assert abs(np.mean(rates) - rate) < 0.03, (rate, np.mean(rates))
        assert all(abs(r - rate) < 0.15 for r in rates)
    assert lexicon_of(default_world, lexicon={"synonym_rate": 1.0}).stats()["synonym_rate"] == 1


@pytest.mark.slow
def test_synonyms(default_world) -> None:
    base = lexicon_of(default_world)
    content = len(base.content_lexemes)
    lexicon = lexicon_of(default_world, lexicon={"synonym_rate": 0.3})
    doubled = [c for c in lexicon.concepts if len(lexicon.lexemes_of(c.label)) == 2]
    assert 0.1 * content < len(doubled) < 0.5 * content  # about 0.3 of the content concepts
    for concept in lexicon.concepts:
        expected = (0,) if concept.label in lexicon.unnamed else (1, 2)
        assert len(lexicon.lexemes_of(concept.label)) in expected
    assert len(lexicon.content_lexemes) == content + len(doubled)
    for concept in doubled:
        first, second = lexicon.lexemes_of(concept.label)
        assert concept.content  # function words never get synonyms
        assert (first.concept, first.pos, first.gloss) == (second.concept, second.pos, second.gloss)
        assert first.label != second.label
    # first lexemes keep their labels, second lexemes follow them, then the function words
    assert lexicon.lexemes[:content] == base.lexemes[:content]
    seconds = lexicon.lexemes[content : content + len(doubled)]
    assert [x.concept for x in seconds] == [c.label for c in doubled]
    assert [x.gloss for x in lexicon.lexemes[content + len(doubled) :]] == [
        x.gloss for x in base.function_lexemes
    ]
    assert [x.label for x in lexicon.lexemes] == [
        f"LEXEME.{i}" for i in range(1, len(lexicon.lexemes) + 1)
    ]


@pytest.mark.slow
def test_the_synonyms_at_one_rate_are_among_those_at_a_higher_rate(default_world) -> None:
    def doubled(rate: float) -> set[str]:
        lexicon = lexicon_of(default_world, lexicon={"synonym_rate": rate})
        return {c.label for c in lexicon.concepts if len(lexicon.lexemes_of(c.label)) == 2}

    assert doubled(0.0) == set()
    assert doubled(0.1) < doubled(0.3) < doubled(0.6)


@pytest.mark.slow
def test_synonyms_only_for_named_concepts(default_world) -> None:
    knobs = {"synonym_rate": 1.0, "named_proportion": {"property": 0.5, "scalar": 0.0}}
    lexicon = lexicon_of(default_world, lexicon=knobs)
    for concept in lexicon.concepts:
        expected = 0 if concept.label in lexicon.unnamed else 2 if concept.content else 1
        assert len(lexicon.lexemes_of(concept.label)) == expected, concept
    assert len(lexicon.lexemes_of(THING)) == 2


# ---------------------------------------------------------------------------------------------
# Homonyms
# ---------------------------------------------------------------------------------------------


@pytest.mark.slow
def test_the_realized_homonym_rate_is_within_tolerance(default_world) -> None:
    content = len(lexicon_of(default_world).content_lexemes)
    for rate in (0.1, 0.2, 0.5):
        for seed in SEEDS:
            lexicon = lexicon_of(default_world, seed=seed, lexicon={"homonym_rate": rate})
            stats = lexicon.stats()
            shared = [x for x in lexicon.content_lexemes if x.same_form_as is not None]
            assert stats["homonym_pairs"] == len(shared)
            assert stats["homonym_rate"] == 2 * len(shared) / content
            # the number of pairs is rate x lexemes / 2, rounded down or up
            assert abs(stats["homonym_rate"] - rate) <= 2 / content
    every = lexicon_of(default_world, lexicon={"homonym_rate": 1.0}).stats()
    assert every["homonym_pairs"] == content // 2  # with an odd count, one is left over


@pytest.mark.slow
def test_the_share_of_same_pos_pairs_is_within_tolerance(default_world) -> None:
    for same_pos in (0.0, 0.5, 0.8, 1.0):
        pairs = same = 0
        for seed in SEEDS:
            knobs = {"homonym_rate": 0.2, "homonym_same_pos": same_pos}
            stats = lexicon_of(default_world, seed=seed, lexicon=knobs).stats()
            pairs += stats["homonym_pairs"]
            same += stats["homonym_pairs_same_pos"]
        assert pairs > 300
        if same_pos in (0.0, 1.0):
            assert same == same_pos * pairs
        else:
            assert abs(same / pairs - same_pos) < 0.08, (same_pos, same / pairs)


@pytest.mark.slow
def test_homonym_pairs(default_world) -> None:
    knobs = {"homonym_rate": 0.3, "synonym_rate": 0.3}
    lexicon = lexicon_of(default_world, lexicon=knobs)
    pairs = lexicon.homonym_pairs()
    assert len(pairs) > 20
    in_a_pair: list[str] = []
    for earlier, later in pairs:
        # two lexemes, each with its one concept, and the concepts differ
        assert earlier.concept != later.concept
        assert earlier.content and later.content  # function words are never homonyms
        assert earlier.same_form_as is None and later.same_form_as == earlier.label
        assert int(earlier.label[7:]) < int(later.label[7:])
        in_a_pair += [earlier.label, later.label]
    assert len(set(in_a_pair)) == len(in_a_pair)  # no lexeme is in two pairs
    assert not any(x.same_form_as for x in lexicon.function_lexemes)
    # homonyms change no lexeme's label, concept, or part of speech
    plain = lexicon_of(default_world, lexicon={"synonym_rate": 0.3})
    assert [(x.label, x.concept, x.pos, x.gloss) for x in lexicon.lexemes] == [
        (x.label, x.concept, x.pos, x.gloss) for x in plain.lexemes
    ]


def test_a_homonym_never_pairs_a_concept_with_its_own_synonym(tiny_world) -> None:
    for seed in SEEDS:
        knobs = {"homonym_rate": 1.0, "synonym_rate": 1.0}
        lexicon = lexicon_of(tiny_world, TINY_WORLD, seed=seed, lexicon=knobs)
        content_concepts = sum(c.content and lexicon.is_named(c.label) for c in lexicon.concepts)
        assert len(lexicon.content_lexemes) == 2 * content_concepts  # each with a synonym
        pairs = lexicon.homonym_pairs()
        # at the rate 1, every lexeme is in a pair but those whose only partner would be their
        # own synonym
        assert len(pairs) >= 0.75 * (len(lexicon.content_lexemes) // 2)
        assert all(a.concept != b.concept for a, b in pairs)


def test_a_missing_kind_of_partner_falls_back_to_the_other_kind(world_files) -> None:
    # A world of categories only has one part of speech: every pair is within it.
    world = load_world(corpus_config(world_files["plain"]))
    only_nouns = {
        # the place adjectives of the plain world's default places (stage c4b) off too, so
        # that its content lexemes are nouns alone: the categories, and the categories of places
        "named_proportion": {
            "property": 0.0,
            "part": 0.0,
            "event_unary": 0.0,
            "place_is": 0.0,
            "place_scalar": 0.0,
            "place_patient_projection": 0.0,
        },
        "homonym_rate": 1.0,
        "homonym_same_pos": 0.0,
    }
    lexicon = lexicon_of(world, world_files["plain"], lexicon=only_nouns)
    assert {x.pos for x in lexicon.content_lexemes} == {NOUN}
    pairs = lexicon.homonym_pairs()
    assert len(pairs) == len(lexicon.content_lexemes) // 2 > 0
    assert all(a.pos == b.pos for a, b in pairs)


# ---------------------------------------------------------------------------------------------
# The lexicon table
# ---------------------------------------------------------------------------------------------


@pytest.mark.slow
def test_lexicon_frame(default_world) -> None:
    lexicon = lexicon_of(default_world, lexicon={"homonym_rate": 0.2, "synonym_rate": 0.2})
    frame = lexicon.frame()
    assert tuple(frame.columns) == LEXICON_COLUMNS
    assert frame.columns == ["label", "pos", "concept", "word", "spelling", "gloss", "same_form_as"]
    assert frame.height == len(lexicon.lexemes)
    assert frame["label"].to_list() == [x.label for x in lexicon.lexemes]
    # one concept per lexeme
    assert frame["concept"].null_count() == 0
    assert not frame["concept"].str.contains(";").any()
    # word forms are attached later
    assert frame["word"].null_count() == frame.height
    assert frame["spelling"].null_count() == frame.height
    shared = frame.filter(pl.col("same_form_as").is_not_null())
    assert shared.height == len(lexicon.homonym_pairs()) > 0
    row = frame.row(by_predicate=pl.col("gloss") == "the", named=True)
    assert (row["pos"], row["concept"]) == ("function_word", "THE")
