"""Stage d1 of phase (d): sorts and signatures (``docs/specs/WORLD_PHASE_D.md``, "Sorts and
signatures (ruling 1)", "Declared profiles", and the d1 entry of "Build stages"; WM.77, WM.79).

The ``sorts`` block of ``definition.json`` declares the sorts a world has, every symbol carries a
signature, the loader checks every argument against the signatures, and ``SAME.PAIRFL.k`` is a
declared computed fact, symmetric, on every functional pair fluent. The tests here check the
block and the signatures on the tiny world (``data/world/tiny.yaml``: pair fluents between
entities, a location fluent toward the places, and place event types), the loader's refusals
(each naming the symbol), and the record of a world without places.
"""

from __future__ import annotations

import json
from pathlib import Path

import polars as pl
import pytest
from world_support import mapping_before_phase_c

from semantic_world.world.computed import same_label
from semantic_world.world.config import config_from_mapping, load_config
from semantic_world.world.definition import runtime_definition
from semantic_world.world.errors import DefinitionError
from semantic_world.world.generate import WorldResult, define
from semantic_world.world.identity import read_json, rule_set_id
from semantic_world.world.pair_fluents import INITIAL_PAIRS_FILE
from semantic_world.world.sorts import (
    ENTITY_SORT,
    PLACE_SORT,
    SIGNATURE_KEY,
    SORTS_KEY,
    Sorts,
    world_sorts,
)

DATA = Path(__file__).resolve().parents[2] / "data" / "world"


@pytest.fixture(scope="module")
def pairs_world() -> WorldResult:
    return define(load_config(DATA / "tiny.yaml"))


@pytest.fixture(scope="module")
def pairs_folder(pairs_world: WorldResult, tmp_path_factory: pytest.TempPathFactory) -> Path:
    folder = tmp_path_factory.mktemp("sorts")
    pairs_world.write(folder)
    return folder


@pytest.fixture(scope="module")
def record(pairs_folder: Path) -> dict:
    return read_json(pairs_folder / "definition.json")


def _rehash(data: dict) -> dict:
    data["rule_set_id"] = rule_set_id(
        data["symbols"], data["literals"], data["rules"], data["event_types"]
    )
    return data


def _load(folder: Path, data: dict):
    return runtime_definition(
        _rehash(data),
        pl.read_csv(folder / "entities.csv"),
        pl.read_csv(folder / "places.csv"),
        pl.read_csv(folder / INITIAL_PAIRS_FILE),
    )


# ---------------------------------------------------------------------------------------------
# The sorts block and the signatures
# ---------------------------------------------------------------------------------------------


def test_the_sorts_block_declares_the_two_sorts_and_is_not_hashed(record: dict) -> None:
    assert list(record)[:3] == ["version", "rule_set_id", SORTS_KEY]
    sorts = Sorts.from_record(record[SORTS_KEY])
    assert sorts.names == (ENTITY_SORT, PLACE_SORT)
    entity, place = sorts[ENTITY_SORT], sorts[PLACE_SORT]
    assert (entity.label, place.label) == ("SORT.ENTITY", "SORT.PLACE")
    assert (entity.source, place.source) == ("taxonomy/", "places/")
    assert entity.prefixes == {
        "category": "CATEGORY",
        "instance": "INSTANCE",
        "property": "PROPERTY",
        "part": "PART",
        "scalar": "SCALARDIM",
        "count": "COUNT",  # the counts of parts (stage d5a), in a world with rich kinds of part
    }
    assert place.prefixes == {
        "category": "PLACECATEGORY",
        "instance": "PLACE",
        "property": "PLACEPROPERTY",
        "part": "PLACEPART",
        "scalar": "PLACESCALARDIM",
        "coordinate": "PLACECOORDINATE",
    }
    assert (entity.comparison_root, place.comparison_root) == ("ENTITY", "EVERYPLACE")
    assert (entity.generic_noun, place.generic_noun) == ("THING", "SOMEPLACE")
    assert entity.fluents and entity.located and entity.roles == ("agent", "patient")
    assert not place.fluents and not place.located and place.roles == ("patient",)
    # the block round-trips, and is the sorts the code knows
    # the tiny taxonomy has rich kinds of part since stage d7b, so the entity sort counts
    assert Sorts.from_record(sorts.record()) == sorts == world_sorts(True, counts=True)
    # the identity hashes the four tables alone: the block is outside it
    assert record["rule_set_id"] == rule_set_id(
        record["symbols"], record["literals"], record["rules"], record["event_types"]
    )
    changed = json.loads(json.dumps(record))
    changed[SORTS_KEY][0]["generic_noun"] = "ANYTHING"
    assert _rehash(changed)["rule_set_id"] == record["rule_set_id"]


def test_every_symbol_has_the_signature_of_its_kind(record: dict, pairs_world: WorldResult) -> None:
    sorts = Sorts.from_record(record[SORTS_KEY])
    expected = {
        "property": [ENTITY_SORT],
        "part": [ENTITY_SORT],
        "part_property": [ENTITY_SORT],
        "count": [ENTITY_SORT],
        "scalar": [ENTITY_SORT],
        "fluent": [ENTITY_SORT],
        "numeric_fluent": [ENTITY_SORT],
        "event_type_category": [ENTITY_SORT, ENTITY_SORT],
        "link": [ENTITY_SORT, ENTITY_SORT],
        "place_property": [PLACE_SORT],
        "place_part": [PLACE_SORT],
        "place_scalar": [PLACE_SORT],
        "place_coordinate": [PLACE_SORT],
        "place_event_type": [ENTITY_SORT, PLACE_SORT],
    }
    seen = set()
    for symbol in record["symbols"]:
        signature = symbol[SIGNATURE_KEY]
        assert len(signature) == symbol["arity"], symbol["label"]
        assert all(sort in sorts for sort in signature), symbol["label"]
        kind = symbol["kind"]
        seen.add(kind)
        if kind == "event_type":
            assert signature == [ENTITY_SORT] * symbol["arity"], symbol["label"]
        elif kind == "pair_fluent":
            wanted = [ENTITY_SORT, PLACE_SORT if symbol["total"] else ENTITY_SORT]
            assert signature == wanted, symbol["label"]
        elif kind == "computed":
            # an entity's partners (SAME, VIA over a location fluent toward a place, CHAIN), or
            # the entity alone (a form-2 fact, stage d2)
            assert signature[0] == ENTITY_SORT, symbol["label"]
            assert signature[1:] in ([], [ENTITY_SORT], [PLACE_SORT]), symbol["label"]
        else:
            assert signature == expected[kind], symbol["label"]
        # the key follows arity, as the specification orders the record
        keys = list(symbol)
        assert keys.index(SIGNATURE_KEY) == keys.index("arity") + 1, symbol["label"]
    assert {"pair_fluent", "place_event_type", "computed", "event_type"} <= seen
    # the runtime reads the same signatures
    runtime = pairs_world.definition.runtime()
    for symbol in record["symbols"]:
        assert list(runtime.signature(symbol["label"])) == symbol[SIGNATURE_KEY]


def test_a_world_without_places_declares_the_entity_sort_alone(tmp_path: Path) -> None:
    # the tiny world with the phase (c) settings off and no places at all
    mapping = mapping_before_phase_c()
    mapping["places"] = None
    mapping["place_event_types"] = None
    world = define(config_from_mapping(mapping, source="<test>"))
    world.write(tmp_path)
    record = read_json(tmp_path / "definition.json")
    sorts = Sorts.from_record(record[SORTS_KEY])
    assert sorts.names == (ENTITY_SORT,) and sorts == world_sorts(False)
    for symbol in record["symbols"]:
        assert symbol[SIGNATURE_KEY] == [ENTITY_SORT] * symbol["arity"], symbol["label"]
    assert not any(symbol["kind"] == "computed" for symbol in record["symbols"])


def test_a_world_with_parts_declares_the_count_prefix(tmp_path: Path) -> None:
    """Stage d5: the entity sort of a world whose taxonomy has rich kinds of part declares the
    prefix of the counts, ``count: COUNT``, after the scalar prefix; a world without them
    declares the five prefixes alone, so that every world of stage d4 reads as before."""
    world = define(load_config(DATA / "tiny.yaml"))
    world.write(tmp_path)
    record = read_json(tmp_path / "definition.json")
    sorts = Sorts.from_record(record[SORTS_KEY])
    entity = sorts[ENTITY_SORT]
    assert list(entity.prefixes) == [
        "category",
        "instance",
        "property",
        "part",
        "scalar",
        "count",
    ]
    assert entity.prefixes["count"] == "COUNT"
    assert "count" not in sorts[PLACE_SORT].prefixes
    assert sorts == world_sorts(True, counts=True) != world_sorts(True)
    for label in world.taxonomy.features.count_labels:
        assert sorts.sort_of_label(label) == ENTITY_SORT
    # the block round-trips through the loader
    runtime_definition(
        record,
        pl.read_csv(tmp_path / "entities.csv"),
        pl.read_csv(tmp_path / "places.csv"),
        pl.read_csv(tmp_path / INITIAL_PAIRS_FILE),
    )


# ---------------------------------------------------------------------------------------------
# The loader's checks: an argument of the wrong sort names the symbol
# ---------------------------------------------------------------------------------------------


def test_a_symbol_of_the_wrong_sort_names_the_symbol(pairs_folder: Path, record: dict) -> None:
    _load(pairs_folder, json.loads(json.dumps(record)))
    cases = [
        # a fluent of a place: places have no fluents, and a fluent of a place has another kind
        ("BOOLFL.1", [PLACE_SORT]),
        # a place property said of an entity
        ("PLACEPROPERTY.1", [ENTITY_SORT]),
        # an entity property said of a place
        ("PROPERTY.1", [PLACE_SORT]),
        # a pair fluent between entities toward a place, against its profile
        ("PAIRFL.1", [ENTITY_SORT, PLACE_SORT]),
        # a pair fluent from a place: a place fills no first argument of a pair fluent
        ("PAIRFL.1", [PLACE_SORT, PLACE_SORT]),
        # an event type between entities with a place as its patient
        ("EVENTTYPE2.1.1", [ENTITY_SORT, PLACE_SORT]),
        # a place event type between entities
        ("PLACEEVENTTYPE.1", [ENTITY_SORT, ENTITY_SORT]),
        # a place as an agent
        ("EVENTTYPE1.1", [PLACE_SORT]),
        # an unknown sort, and a signature of the wrong length
        ("PROPERTY.2", ["thing"]),
        ("PROPERTY.2", [ENTITY_SORT, ENTITY_SORT]),
    ]
    for label, signature in cases:
        named = label.replace(".", r"\.")
        broken = json.loads(json.dumps(record))
        symbol = next(s for s in broken["symbols"] if s["label"] == label)
        symbol[SIGNATURE_KEY] = signature
        with pytest.raises(DefinitionError, match=named):
            _load(pairs_folder, broken)
    # a symbol without a signature
    broken = json.loads(json.dumps(record))
    del next(s for s in broken["symbols"] if s["label"] == "PART.1")[SIGNATURE_KEY]
    with pytest.raises(DefinitionError, match="PART.1"):
        _load(pairs_folder, broken)
    # a record without the sorts block
    broken = json.loads(json.dumps(record))
    del broken[SORTS_KEY]
    with pytest.raises((DefinitionError, KeyError)):
        _load(pairs_folder, broken)


def test_a_literal_or_effect_of_the_wrong_sort_names_the_symbol(
    pairs_folder: Path, record: dict
) -> None:
    pair_symbols = [s for s in record["symbols"] if s["kind"] == "pair_fluent"]
    location = next(s["label"] for s in pair_symbols if s["total"])
    between = next(s["label"] for s in pair_symbols if not s["total"])
    place_event = next(e for e in record["event_types"] if e["kind"] == "place_event_type")
    entity_event = next(
        e for e in record["event_types"] if e["kind"] == "event_type" and e["arity"] == 2
    )
    # a place event type reads a fluent of its patient, a place, which has none
    broken = json.loads(json.dumps(record))
    entry = next(e for e in broken["event_types"] if e["label"] == place_event["label"])
    entry["precondition"]["literals"].append(
        {"role": "patient", "fluent": "BOOLFL.1", "value": True}
    )
    with pytest.raises(DefinitionError, match=f"{place_event['label']}.*patient.*place"):
        _load(pairs_folder, broken)
    # an event type between entities reads the location fluent of its patient, an entity
    broken = json.loads(json.dumps(record))
    entry = next(e for e in broken["event_types"] if e["label"] == entity_event["label"])
    entry["precondition"]["literals"].append(
        {
            "kind": "pair",
            "pair_fluent": location,
            "first": "agent",
            "second": "patient",
            "value": True,
        }
    )
    with pytest.raises(DefinitionError, match=f"{location}.*takes a place there"):
        _load(pairs_folder, broken)
    # a place event type writes a pair fluent between entities toward its patient, a place
    broken = json.loads(json.dumps(record))
    entry = next(e for e in broken["event_types"] if e["label"] == place_event["label"])
    entry["effects"].append(
        {
            "kind": "pair",
            "pair_fluent": between,
            "first": "agent",
            "second": "patient",
            "value": True,
            "expression": f"{between}(agent, patient) := 1",
        }
    )
    with pytest.raises(DefinitionError, match=f"{between}.*takes an entity there"):
        _load(pairs_folder, broken)


# ---------------------------------------------------------------------------------------------
# Declared profiles: SAME as a computed fact
# ---------------------------------------------------------------------------------------------


def test_same_is_a_declared_computed_fact_on_every_functional_pair_fluent(
    record: dict, pairs_world: WorldResult
) -> None:
    pair_symbols = [s for s in record["symbols"] if s["kind"] == "pair_fluent"]
    # the SAME facts among the computed symbols (the others, since stage d2, are the drawn
    # computed facts and the chain facts)
    computed = [
        s
        for s in record["symbols"]
        if s["kind"] == "computed" and s["rule"]["form"] == "partners_related"
    ]
    functional = [s for s in pair_symbols if s["functional"]]
    assert functional
    assert [c["label"] for c in computed] == [same_label(s["label"]) for s in functional]
    for symbol, fluent in zip(computed, functional, strict=True):
        assert symbol == {
            "label": same_label(fluent["label"]),
            "kind": "computed",
            "derived": True,
            "fluent": True,
            "arity": 2,
            SIGNATURE_KEY: [fluent[SIGNATURE_KEY][0], fluent[SIGNATURE_KEY][0]],
            "symmetry": "symmetric",
            "functional": False,
            "total": False,
            "rule": {"form": "partners_related", "pair_fluent": fluent["label"], "relation": None},
        }
    # the computed symbols follow the pair fluents and precede the event types
    kinds = [s["kind"] for s in record["symbols"]]
    assert kinds.index("computed") > kinds.index("pair_fluent")
    assert kinds.index("computed") < kinds.index("event_type")
    # the runtime reads the declared symmetry of a pair fluent and of SAME in one place
    definition = pairs_world.definition.runtime()
    for fluent in functional:
        label = same_label(fluent["label"])
        assert definition.is_computed(label) and definition.symmetric(label)
        assert definition.declared_symmetry(label) == "symmetric"
        fact = definition.computed_fact(label)
        assert fact.same and fact.pair_fluent == fluent["label"]
    for fluent in pair_symbols:
        assert definition.symmetric(fluent["label"]) == (fluent["symmetry"] == "symmetric")


def test_the_loader_checks_the_declared_computed_facts(pairs_folder: Path, record: dict) -> None:
    # a SAME fact: a two-argument fact with a declared symmetry (the one-argument form-2
    # facts of stage d2 declare none)
    label = next(
        s["label"]
        for s in record["symbols"]
        if s["kind"] == "computed" and s["label"].startswith("SAME.")
    )
    for change, message in (
        ({"symmetry": "general"}, "symmetric"),
        ({"functional": True}, "functional"),
        ({SIGNATURE_KEY: [ENTITY_SORT, PLACE_SORT]}, "signature"),
        (
            {"rule": {"form": "partners_related", "pair_fluent": "PAIRFL.99", "relation": None}},
            "PAIRFL.99",
        ),
    ):
        broken = json.loads(json.dumps(record))
        next(s for s in broken["symbols"] if s["label"] == label).update(change)
        with pytest.raises(DefinitionError, match=message):
            _load(pairs_folder, broken)
    # a functional pair fluent without its computed fact
    broken = json.loads(json.dumps(record))
    broken["symbols"] = [s for s in broken["symbols"] if s["label"] != label]
    with pytest.raises(DefinitionError, match=label):
        _load(pairs_folder, broken)
