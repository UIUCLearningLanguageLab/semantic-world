"""Stage d1 of phase (d): the corpus reads the sorts, the signatures, and the declared profiles
(``docs/specs/WORLD_PHASE_D.md``, "Sorts and signatures (ruling 1)" and "Declared profiles").

The corpus's ``World`` is the one reader of the sorts. Every check that told a place from an
entity by its label, index range, or shape (``is_place``, ``is_place_term``, ``_about_a_place``,
``_class_sort_problem``, ``NounPhrase.place``, the label prefixes) now reads the sorts and the
signatures through it, and every place that asked whether a pair fact holds both ways (the mirror
rule of WM.75, the role swaps of the causal and state sets) reads the declared symmetry, of the
pair fluents and of ``SAME``, through ``World.symmetric``. The tests here check those readers on
the tiny world (pair fluents, a location fluent, places, place event types) against the world's
own tables and the definition record, and the two hand worlds for the asymmetric profiles.
"""

from __future__ import annotations

import pytest
from corpus_support import REPO, Case
from test_corpus_scenes import make

from semantic_world.corpus.grammar import (
    INSTANCE_NP,
    SOMEPLACE,
    THING,
    GrammarError,
    NounPhrase,
    phrase_of,
)
from semantic_world.corpus.histories import scene_events
from semantic_world.corpus.propositions import (
    AGENT,
    PATIENT,
    EventTerm,
    Predicate,
    Proposition,
)
from semantic_world.corpus.testsets import _role_swappable
from semantic_world.corpus.world import (
    EVENT_TYPE1_KIND,
    EVENT_TYPE2_KIND,
    PART_KIND,
    PATIENT_CAPACITY_PREFIX,
    PLACE_EVENT_TYPE_KIND,
    PROPERTY_KIND,
)
from semantic_world.world.places import EVERYPLACE
from semantic_world.world.runtime import ENTITY
from semantic_world.world.sorts import ENTITY_SORT, PLACE_SORT

HAND_FILES = {
    "tiny_pairs": "data/world/tiny_pairs.yaml",
    "tiny_place_chain": "data/world/tiny_place_chain.yaml",
}


@pytest.fixture(scope="module")
def worlds(cases, tmp_path_factory: pytest.TempPathFactory):
    root = tmp_path_factory.mktemp("sorts")
    made: dict[str, Case] = {}

    def world(name: str) -> Case:
        if name not in HAND_FILES:
            return cases(name)
        if name not in made:
            made[name] = Case(name, str(REPO / HAND_FILES[name]), root / name)
        return made[name]

    return world


# ---------------------------------------------------------------------------------------------
# The world as the one reader of the sorts
# ---------------------------------------------------------------------------------------------


def test_the_world_reads_the_sorts_of_individuals_and_classes(cases) -> None:
    world = cases("tiny").world
    sorts = world.sorts
    assert sorts.names == (ENTITY_SORT, PLACE_SORT)
    for instance in world.instances:
        assert world.sort_of_instance(instance) == ENTITY_SORT
        assert not world.is_place(instance)
    for place in world.places:
        assert world.sort_of_instance(place) == PLACE_SORT
        assert world.is_place(place)
    for category in world.categories:
        assert world.sort_of_class(category) == ENTITY_SORT
        assert world.sort_said_of(category) == ENTITY_SORT
    for category in world.place_category:
        assert world.sort_of_class(category) == PLACE_SORT
        assert world.sort_said_of(category) == PLACE_SORT
    assert world.sort_of_class(THING) == world.sort_of_class(ENTITY) == ENTITY_SORT
    assert world.sort_of_class(SOMEPLACE) == world.sort_of_class(EVERYPLACE) == PLACE_SORT
    # an event type, a feature, or an unknown label is no class and no individual
    for label in (world.unary[0], world.binary[0], world.fluents[0], "NOTHING.1"):
        assert world.sort_of_class(label) is None
        assert world.sort_of_instance(label) is None
    assert world.sort_said_of("NOTHING.1") is None


def test_the_world_reads_what_a_concept_is_said_of_by_the_signatures(cases) -> None:
    world = cases("tiny").world
    definition = world.definition
    of_entities = (
        list(world.features[PROPERTY_KIND])
        + list(world.features[PART_KIND])
        + list(world.scalars)
        + list(world.fluents)
        + list(world.numeric_fluents)
        + list(world.unary)
        + list(world.binary)
        + list(world.pair_fluents)
        + list(world.place_event_types)
    )
    assert of_entities
    for label in of_entities:
        assert world.sort_said_of(label) == ENTITY_SORT, label
        assert world.signature(label)[0] == ENTITY_SORT
    for label in list(world.place_features[PROPERTY_KIND]) + list(world.place_scalars):
        assert world.sort_said_of(label) == PLACE_SORT, label
    # the poles of a scalar are said of what the scalar is said of
    for scalar in world.scalars:
        assert world.is_scalar(scalar) and not world.is_scalar_pole(scalar)
        for pole in ("HIGH", "LOW"):
            assert world.is_scalar_pole(f"{scalar}.{pole}")
            assert world.sort_said_of(f"{scalar}.{pole}") == ENTITY_SORT
    for scalar in world.place_scalars:
        assert world.is_scalar(scalar)
        assert world.sort_said_of(f"{scalar}.HIGH") == PLACE_SORT
    # a patient capacity is said of the event type's patient
    for label in world.binary:
        assert world.sort_said_of(f"{PATIENT_CAPACITY_PREFIX}{label}") == ENTITY_SORT
    for label in world.place_event_types:
        assert world.sort_said_of(f"{PATIENT_CAPACITY_PREFIX}{label}") == PLACE_SORT
    # the signatures are the definition's
    for label in of_entities:
        assert world.signature(label) == definition.signature(label)
    # a location fluent is told by its signature, a place event type too
    for label in world.pair_fluents:
        assert world.is_location_fluent(label) == (world.signature(label)[1] == PLACE_SORT)
    assert world.location_fluents
    for label in world.place_event_types:
        assert world.signature(label) == (ENTITY_SORT, PLACE_SORT)
        assert world.is_event_type(label)
        assert definition.event_type(label).place


def test_the_kind_and_the_other_noun_of_an_event_type_come_from_its_signature(cases) -> None:
    world = cases("tiny").world
    for label in world.unary:
        assert world.event_kind(label) == EVENT_TYPE1_KIND
        assert world.is_event_type(label)
    for label in world.binary:
        assert world.event_kind(label) == EVENT_TYPE2_KIND
        assert world.other_noun(label, AGENT) == THING
        assert world.other_noun(label, PATIENT) == THING
    for label in world.place_event_types:
        assert world.event_kind(label) == PLACE_EVENT_TYPE_KIND
        # the other participant of a move or an act seen from the agent is a place
        assert world.other_noun(label, AGENT) == SOMEPLACE
        assert world.other_noun(label, PATIENT) == THING
        term = EventTerm(label, AGENT)
        assert term.place_event(world) and term.other_noun(world) == SOMEPLACE
        assert SOMEPLACE in term.concepts(world)
    term = EventTerm(world.binary[0], AGENT)
    assert not term.place_event(world) and term.other_noun(world) == THING
    # the phrase of an event term, and the concepts of a causal statement, need the world
    with pytest.raises(GrammarError, match="needs the world"):
        phrase_of(term)
    assert phrase_of(term, world=world).kind != INSTANCE_NP
    proposition = Proposition(
        "class", term, Predicate("verb", world.binary[0], THING), quantifier="EVERY"
    )
    with pytest.raises(ValueError, match="need the world"):
        proposition.concepts()
    assert world.binary[0] in proposition.concepts(world)


def test_a_noun_phrase_reads_its_sort_from_the_sorts(cases) -> None:
    world = cases("tiny").world
    sorts = world.sorts
    entity = NounPhrase(INSTANCE_NP, world.instances[0], world.leaves[0], "the")
    place = NounPhrase(INSTANCE_NP, world.places[0], world.place_leaf[0], "the")
    assert entity.sort(sorts) == ENTITY_SORT and not entity.is_place(sorts)
    assert place.sort(sorts) == PLACE_SORT and place.is_place(sorts)
    assert not entity.is_place_category(sorts)
    for category in world.place_category:
        assert NounPhrase("class", category, category, "every").is_place_category(sorts)
    assert not hasattr(entity, "place")  # the by-hand property is gone (stage d1)


# ---------------------------------------------------------------------------------------------
# The declared profiles, read in one place
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["tiny", "tiny_pairs", "tiny_place_chain"])
def test_the_corpus_reads_the_declared_symmetry_of_pairs_and_same(worlds, name) -> None:
    case = worlds(name)
    world = case.world
    record = case.world.result.definition.record()
    # every pair symbol declares its symmetry; a one-place computed fact (stage d2) records none
    declared = {
        s["label"]: s["symmetry"] for s in record["symbols"] if s.get("symmetry") is not None
    }
    assert declared and all(
        world.symmetric(label) == (symmetry == "symmetric") for label, symmetry in declared.items()
    )
    assert all(world.symmetry(label) == symmetry for label, symmetry in declared.items())
    # SAME on every functional pair fluent is a declared computed fact, symmetric
    same = [label for label in declared if label.startswith("SAME.")]
    functional = [f for f in world.pair_fluents if world.pair_fluent_info[f].functional]
    assert same == [f"SAME.{f}" for f in functional]
    for label in same:
        assert world.symmetric(label)
        assert world.is_same_literal(label) == label[len("SAME.") :]
    assert all(world.is_same_literal(f) is None for f in world.pair_fluents)
    # the truth tests read the same declaration
    facts = case.facts()
    truth = facts.truth
    for label, symmetry in declared.items():
        assert truth.symmetric(label) == (symmetry == "symmetric")
    assert truth.symmetric_pairs == {f for f in world.pair_fluents if world.symmetric(f)}
    # the mirror rule (WM.75): a pair or SAME about the patient, when the declaration is
    # symmetric; never about the agent, never for SOME
    for label, symmetry in declared.items():
        assert facts.mirror(PATIENT, label) == (symmetry == "symmetric")
        assert not facts.mirror(AGENT, label)
        assert not facts.mirror(PATIENT, f"SOME.{label}")
    # the role swap of a pair state: two arguments of one sort, and not declared symmetric
    for label, symmetry in declared.items():
        predicate = Predicate("pair_state", label, world.instances[1])
        signature = world.signature(label)
        swappable = signature[0] == signature[1] and symmetry != "symmetric"
        assert _role_swappable(facts, predicate) == swappable, label
    for f in world.location_fluents:
        assert not _role_swappable(facts, Predicate("pair_state", f, world.places[0]))
        assert not _role_swappable(facts, Predicate("pair_state", f"SAME.{f}", world.instances[1]))


def test_the_hand_worlds_have_both_profiles(worlds) -> None:
    pairs = worlds("tiny_pairs").world
    assert {pairs.symmetry(f) for f in pairs.pair_fluents} >= {"symmetric", "asymmetric"}
    chain = worlds("tiny_place_chain").world
    assert chain.location_fluents and all(
        chain.symmetry(f) == "general" and not chain.symmetric(f) for f in chain.location_fluents
    )


# ---------------------------------------------------------------------------------------------
# Scene events: a place event by the episode's places
# ---------------------------------------------------------------------------------------------


def test_a_scene_event_is_a_place_event_by_the_episodes_places(cases) -> None:
    case = cases("tiny")
    world = case.world
    seen = {True: 0, False: 0}
    for scene in make(case.scenes(), 40):
        for event in scene_events(scene):
            expected = event.patient is not None and event.patient in (scene.places or ())
            assert event.place == expected
            # and that agrees with the event type's signature
            assert event.place == (world.event_kind(event.type) == PLACE_EVENT_TYPE_KIND)
            if event.place:
                assert world.is_place(event.patient)
            elif event.patient is not None:
                assert not world.is_place(event.patient)
            seen[event.place] += 1
    assert seen[True] and seen[False]
