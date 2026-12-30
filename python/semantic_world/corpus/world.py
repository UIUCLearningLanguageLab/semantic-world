"""The world a corpus is about: defining the world run, and the corpus's view of it.

The corpus generator needs the world's live objects (the definition, the able tables, the
entities, the category tree and the rules for the fixed test), not only its output files. So the
world is always defined in memory:

- from a world configuration file and a seed, with nothing saved on disk;
- or from a world run folder, regenerated from the folder's ``config.yaml``. The regenerated
  world is then checked against the folder's files (the rule-set identity, ``entities.csv``,
  and the derived manifest), and a difference is an error, because the corpus would otherwise
  describe another world than the files do. ``config.yaml`` itself is not compared: it records
  the git commit and the dirty flag.

:class:`World` gives every other corpus module what it needs: the categories with their levels
and paths, the entities with their leaves, the PROPERTY and PART features and the one-place event
types with their columns, the scalars and poles, the event types with their tree, the able tables
of the runtime, the patient capacities, the relatedness, the fixed test and the rule terms over
the world's static rules, and the meanings table of the word-form request. Every label is the
world's own (``docs/specs/WORLD_AND_LANGUAGE.md``, "Labels").

Since stage c4a a world may have pair fluents, places with location fluents, and place event
types (``docs/specs/WORLD_PHASE_C.md``): the corpus runs on it, its scenes carry pair changes and
place events, and its truth tests replay them. Since stage c4b the corpus names them at the
instance level, and this view gives the lexicon and the planner what they need: the pair fluents
with their profiles and the ones that some precondition or condition reads (the prepositions),
the places with their categories, paths, features, and scalars (the referents and their words),
the place patient capacities, and the place event types with dynamics (the moves and the acts,
transitive verbs with a place as the object), beside the entities' side. The class-level
statements about pairs and places are stages c5a and c5b.
"""

from __future__ import annotations

import dataclasses
import hashlib
import itertools
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from semantic_world.common.boolean import minimal_dnf, settings_array
from semantic_world.corpus.config import Config, WorldSource
from semantic_world.corpus.errors import CorpusError
from semantic_world.taxonomy.config import COUNT_PREFIX
from semantic_world.taxonomy.fixed import fixed_by_rule
from semantic_world.taxonomy.io import result_frames
from semantic_world.taxonomy.rules import (
    CONE_ENUMERATION_LIMIT,
    CountThreshold,
    Threshold,
    evaluate_feature,
)
from semantic_world.taxonomy.similarity import similarity_matrix
from semantic_world.taxonomy.tree import Category, Role
from semantic_world.world.computed import CHAIN, PARTNER_WITH
from semantic_world.world.definition import (
    DEFINITION_FILE,
    RuntimeDefinition,
    entities_frame,
    load_definition,
)
from semantic_world.world.derived import DERIVED_DIR, read_manifest
from semantic_world.world.episodes import Relatedness
from semantic_world.world.generate import WorldResult, define
from semantic_world.world.places import EVERYPLACE
from semantic_world.world.planning_graph import Reachability
from semantic_world.world.reachability import analyze
from semantic_world.world.runtime import ENTITY, able_table, place_able_table, place_facts
from semantic_world.world.sorts import ENTITY_SORT, PLACE_SORT, Sorts
from semantic_world.world.unary import EVENT_TYPE1_TYPE

THING = "THING"
"""The generic head noun's concept, and the subject of a rule statement. ``ENTITY`` (imported
from the runtime) is the world's symbol for every entity: the comparison class of a top-level
category (stage b3a), where the old corpus wrote ``THING``."""
ONE_PLACE_PREFIX = "EVENTTYPE1."
TWO_PLACE_PREFIX = "EVENTTYPE2."
PATIENT_CAPACITY_PREFIX = "CANBE."
SCALAR_PREFIX = "SCALARDIM."
PROPERTY_PREFIX = "PROPERTY."
PART_PREFIX = "PART."
CATEGORY_PREFIX = "CATEGORY."
FLUENT_PREFIX = "BOOLFL."
NUMERIC_PREFIX = "NUMFL."
"""The prefix of a numeric fluent's label (stage b3b): the dimension of a numeric pole
(``NUMFL.1.HIGH``), of a numeric comparative, and of a numeric change or effect statement."""
SCALAR_POLES = ("HIGH", "LOW")

PROPERTY_KIND = "property"
PART_KIND = "part"
SOMEPLACE = "SOMEPLACE"
PART_PROPERTY_MARK = "PARTPROPERTY."
"""The start of the shared part property's label inside a gated feature's label
(``PART.5.PARTPROPERTY.2``, stage d5a): the adjective's concept is ``PARTPROPERTY.2``."""
PART_PROPERTY_INFIX = f".{PART_PROPERTY_MARK}"
COUNT_LABEL_PREFIX = f"{COUNT_PREFIX}."
"""The prefix of a count's label (``COUNT.PART.3``, stage d5a)."""


def is_part_property(label: str) -> bool:
    """Whether a label is a gated part property feature of the whole (``PART.5.PARTPROPERTY.2``,
    stage d5a): what a part property predicate or a with-phrase with an adjective states (stage
    d10)."""
    return label.startswith(PART_PREFIX) and PART_PROPERTY_INFIX in label


def part_and_property(label: str) -> tuple[str, str]:
    """The kind of part and the shared part property of a gated feature's label:
    ``PART.5.PARTPROPERTY.2`` is ``("PART.5", "PARTPROPERTY.2")``, the part noun's concept and
    the adjective's."""
    part, _, rest = label.partition(PART_PROPERTY_INFIX)
    return part, f"{PART_PROPERTY_MARK}{rest}"


def is_count_label(label: str) -> bool:
    """Whether a label is the count of a rich kind of part (``COUNT.PART.3``, stage d5a)."""
    return label.startswith(COUNT_LABEL_PREFIX)


def part_of_count(label: str) -> str:
    """The kind of part a count counts: ``PART.3`` of ``COUNT.PART.3``."""
    return label[len(COUNT_LABEL_PREFIX) :]


"""The generic head noun for places (stage c5a, ``WORLD_PHASE_C.md``, WM.49), as ``THING`` is
for things: "things that go to places"."""
PLACE_EVENT_PREFIX = "PLACEEVENTTYPE."
"""The prefix of a place event type's label (stage c3a): a transitive verb with a place as its
object since stage c4b."""
PAIR_PREFIX = "PAIRFL."
"""The prefix of a pair fluent's label (stage c2a): the concept of a preposition since stage
c4b."""
SAME_PREFIX = "SAME."
"""The prefix of the ``SAME`` literal's concept (``SAME.PAIRFL.5``), a preposition of stage c4b
that no sentence uses before stage c5a."""
PLACE_PREFIX = "PLACE."
"""The prefix of a place's label (``PLACE.1.2.1``, stage c1): a referent since stage c4b."""
PLACE_CATEGORY_PREFIX = "PLACECATEGORY."
PLACE_PROPERTY_PREFIX = "PLACEPROPERTY."
PLACE_PART_PREFIX = "PLACEPART."
PLACE_SCALAR_PREFIX = "PLACESCALARDIM."
PLACE_PATIENT_CAPACITY_PREFIX = "CANBE.PLACEEVENTTYPE."
"""The prefix of a place patient capacity (``CANBE.PLACEEVENTTYPE.2``, stage c1), an adjective
of places since stage c4b."""
EVENT_TYPE1_KIND = "event_type1"
EVENT_TYPE2_KIND = "event_type2"
PLACE_EVENT_TYPE_KIND = "place_event_type"
"""The predicate kinds of the three kinds of event type, as the corpus's propositions name them
(``CAN``, ``VERB``, ``PLACE_EVENT`` in ``propositions.py``), told apart by their signatures
since stage d1 (:meth:`World.event_kind`)."""
FEATURE_KINDS = (PROPERTY_KIND, PART_KIND, EVENT_TYPE1_KIND)
"""The kinds of the world's feature table: a PROPERTY feature, a PART feature, and a one-place
event type (whose column is the capacity to be its agent)."""
_KIND_OF_TYPE = {
    "property": PROPERTY_KIND,
    "part": PART_KIND,
    EVENT_TYPE1_TYPE: EVENT_TYPE1_KIND,
}

EXACT = "exact"
"""The fixed test, by enumerating the cone: exact."""
LOCAL = "local"
"""The fixed test, by the local test of the taxonomy generator: never wrongly fixed, but it can
miss a fixed feature."""

MEANINGS_TABLE = "categories_generative.csv"
"""The taxonomy table that holds the categories' meaning vectors."""


# ---------------------------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------------------------


def load_world(config: Config | WorldSource) -> World:
    """Define the world that a corpus configuration names, in memory, and give the corpus's
    view of it. A run folder is checked against the regenerated world."""
    source = config.world if isinstance(config, Config) else config
    result = define(source.config)
    if source.kind == "run":
        check_run_folder(result, source.path)
    return World(result, source)


def check_run_folder(result: WorldResult, folder: str | Path) -> None:
    """Stop with a :class:`CorpusError` when a world run folder differs from ``result``: the
    rule-set identity of ``definition.json``, the bytes of ``entities.csv``, and the derived
    manifest must be those of the regenerated world."""
    folder = Path(folder)

    def problem(what: str) -> CorpusError:
        return CorpusError(
            f"the world run folder {folder} does not match the world regenerated from its "
            f"config.yaml: {what}. The folder was made by another version of the generator, or "
            f"was changed afterwards. Generate the folder again, or name the world "
            f"configuration file instead (world.config)."
        )

    try:
        definition = load_definition(folder)
    except Exception as error:  # noqa: BLE001 - any failure to load is a mismatch
        raise problem(f"{DEFINITION_FILE} cannot be loaded ({error})") from None
    if definition.rule_set_id != result.rule_set_id:
        raise problem(
            f"the rule set of {DEFINITION_FILE} is {definition.rule_set_id}, and the "
            f"regenerated world's is {result.rule_set_id}"
        )
    expected = entities_frame(result.definition).write_csv(None).encode("utf-8")
    entities = folder / "entities.csv"
    if not entities.is_file():
        raise problem("entities.csv is missing from the folder")
    if entities.read_bytes() != expected:
        raise problem("entities.csv differs from the regenerated file")
    manifest = {name: result.rule_set_id for name in result.derived_frames()}
    try:
        found = read_manifest(folder / DERIVED_DIR)
    except Exception as error:  # noqa: BLE001
        raise problem(f"the derived manifest cannot be read ({error})") from None
    if found != manifest:
        raise problem("the derived manifest differs from the regenerated world's")


def world_hash(config: Any) -> str:
    """The world's configuration hash: SHA-256 of its resolved configuration as YAML. The seed
    and the resolved taxonomy configuration are part of it."""
    text = yaml.safe_dump(config.resolved(), sort_keys=False, default_flow_style=None)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def world_identity(source: WorldSource, rule_set_id: str) -> dict[str, Any]:
    """The world run's identity, for the corpus run's ``config.yaml``."""
    return {
        "source": source.kind,
        "path": source.path,
        "name": source.config.name,
        "seed": source.seed,
        "config_hash": world_hash(source.config),
        "rule_set_id": rule_set_id,
    }


# ---------------------------------------------------------------------------------------------
# The corpus's view of a world
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class CategoryInfo:
    label: str
    level: int
    parent: str | None
    leaf: bool
    path: tuple[str, ...]
    """The categories from the top down to this one, this one included."""
    children: tuple[str, ...]

    @property
    def ancestors(self) -> tuple[str, ...]:
        """The strict ancestors, from the top."""
        return self.path[:-1]


@dataclass(frozen=True)
class EventTypeInfo:
    label: str
    arity: int
    level: int
    parent: str | None
    category: bool
    """True for a category of two-place event types, which has no events of its own."""
    path: tuple[str, ...]
    """The event types from the top of the tree down to this one, this one included."""


@dataclass(frozen=True)
class RuleTerm:
    """One term of the minimal DNF of a rule: a sufficient condition for its output."""

    output: str
    kind: str
    """``property``, ``part``, or ``event_type1``: the kind of the output's predicate."""
    number: int
    """The number of the term, from 1."""
    literals: tuple[tuple[str, bool], ...]
    """The feature labels and their values, in input order; since stage d10 the part property
    features among them (``PART.5.PARTPROPERTY.2``, "things with long wings")."""
    threshold: bool
    """Whether the term reads an input that no word of the corpus states: a scalar threshold,
    which no pole adjective states."""
    counts: tuple[tuple[str, int, bool], ...] = ()
    """The count thresholds the term reads (stage d10, WM.90): the count's label, the
    threshold, and the value, ``("COUNT.PART.3", 2, True)`` for "with at least two wings" and
    ``False`` for "with at most one wing"; the threshold is at least 2
    (``features.count_thresholds``)."""
    reads_parts: bool = False
    """Whether the term reads a part property or a count threshold (stage d5a), which the
    corpus states since stage d10 under ``propositions.part_rule_statements``, and skipped
    before."""


class _FixedSide:
    """What the fixed test reads of one taxonomy (stage c5b): the entities' features and rules
    (the one-place requirements included), or the place taxonomy's own."""

    def __init__(self, features: Any, rules: Any, categories: Any, scalars: Any) -> None:
        self.features = features
        self.rules = rules
        self.rules_by_output = {r.output.label: r for r in rules.rules}
        self.free_index = {f.label: i for i, f in enumerate(features.free)}
        self.category_of = {c.label: c for c in categories}
        self.scalars = scalars


class World:
    """The corpus's view of a world run."""

    def __init__(self, result: WorldResult, source: WorldSource | None = None) -> None:
        self.result = result
        self.source = source
        statics = result.statics
        taxonomy = statics.taxonomy
        self._statics = statics
        self._taxonomy = taxonomy
        self.definition: RuntimeDefinition = (
            result.runtime_definition
            if result.runtime_definition is not None
            else result.definition.runtime()
        )
        self.reachability: Reachability = (
            result.reachability
            if result.reachability is not None
            else analyze(self.definition, result.config.analysis.reachability)
        )
        """The reachability analysis of the world (stage d2, WM.92): the one place the corpus
        reads what can ever be true (``Truth.can_hold``)."""
        self.rule_set_id = result.rule_set_id
        self.sorts: Sorts = self.definition.sorts
        """The declared sorts (stage d1, WM.77): the one place the corpus reads which kind of
        individual a label names, through :meth:`sort_of_instance`, :meth:`sort_of_class`,
        :meth:`sort_said_of`, :meth:`event_kind`, and :meth:`is_place`."""

        # Categories and entities.
        self.categories: tuple[str, ...] = tuple(c.label for c in taxonomy.tree.categories)
        infos: dict[str, CategoryInfo] = {}
        children: dict[str, list[str]] = {label: [] for label in self.categories}
        for category in taxonomy.tree.categories:
            label = category.label
            parent = None if category.parent is None else category.parent.label
            if parent is not None:
                children[parent].append(label)
            path = tuple(a.label for a in reversed(category.ancestors())) + (label,)
            infos[label] = CategoryInfo(label, category.level, parent, category.is_leaf, path, ())
        self.category: dict[str, CategoryInfo] = {
            label: dataclasses.replace(info, children=tuple(children[label]))
            for label, info in infos.items()
        }
        self.leaves: tuple[str, ...] = tuple(c for c in self.categories if self.category[c].leaf)
        self.depth = taxonomy.tree.depth
        self.instances: tuple[str, ...] = tuple(self.definition.entity_labels)
        self.instance_index = {label: i for i, label in enumerate(self.instances)}
        self.instance_leaf: tuple[str, ...] = tuple(self.definition.leaves)
        self.paths: tuple[tuple[str, ...], ...] = tuple(
            self.category[leaf].path for leaf in self.instance_leaf
        )
        self.count = len(self.instances)
        every = np.arange(self.count)
        self._below: dict[str, np.ndarray] = {THING: every, ENTITY: every}
        for label in self.categories:
            self._below[label] = np.flatnonzero(
                np.array([label in path for path in self.paths], dtype=bool)
            )

        # Static features, scalars, and poles. The one-place event types stand in the feature
        # table too: their column is the capacity to be their agent, which the able table also
        # gives.
        features = statics.features
        self.features: dict[str, tuple[str, ...]] = {kind: () for kind in FEATURE_KINDS}
        self.part_properties: tuple[str, ...] = ()
        """The part properties (stage d5 of phase (d), ``PART.<n>.PARTPROPERTY.<m>``): features
        of the whole that the corpus reads in the fixed test and in the able table, and states
        nowhere until stage d10 (stage d7: the corpus runs on the new worlds and says nothing
        new). They are in no kind of the feature table, so no description, modifier, rule
        statement, or class-level statement names one."""
        for feature in features.features:
            kind = _KIND_OF_TYPE.get(feature.type)
            if kind is None:
                self.part_properties = self.part_properties + (feature.label,)
                continue
            self.features[kind] = self.features[kind] + (feature.label,)
        self.feature_kind: dict[str, str] = {
            label: kind for kind, labels in self.features.items() for label in labels
        }
        self.free: frozenset[str] = frozenset(f.label for f in features.features if f.free)
        self.position: dict[str, int] = {f.label: f.position for f in features.features}
        self.values: np.ndarray = statics.values
        """Every instance's static features, one-place capacities included, by ``position``."""
        self.scalars: tuple[str, ...] = tuple(features.scalar_labels)
        self.scalar_values: np.ndarray = taxonomy.instances.scalars
        self.poles: tuple[str, ...] = tuple(
            f"{scalar}.{pole}" for scalar in self.scalars for pole in SCALAR_POLES
        )

        # Event types: the one-place ones, and the two-place tree.
        self.event_types: dict[str, EventTypeInfo] = {}
        for et in result.event_types.event_types:
            path = (et.label,)
            parent = et.parent
            while parent is not None:
                path = (parent,) + path
                parent = result.event_types.event_type(parent).parent
            self.event_types[et.label] = EventTypeInfo(
                et.label, et.arity, et.level, et.parent, et.category, path
            )
        self.unary: tuple[str, ...] = tuple(
            label for label, et in self.event_types.items() if et.arity == 1
        )
        self.binary: tuple[str, ...] = tuple(
            label for label, et in self.event_types.items() if et.arity == 2
        )
        """The two-place event types in tree order, categories included."""
        self.binary_leaves: tuple[str, ...] = tuple(
            label for label in self.binary if not self.event_types[label].category
        )
        self.event_depth: int | None = max(
            (et.level for et in self.event_types.values() if et.arity == 2), default=None
        )
        self.place_event_types: tuple[str, ...] = tuple(
            et.label for et in self.definition.event_types if et.place
        )
        """The place event types (stage c1), whose events the scenes may hold since stage c3b:
        the event types whose signature has a place as the patient (stage d1), not among
        ``event_types``, which holds the entity event types' tree. Since stage c4b a place
        event type with dynamics (a move or an act) is a transitive verb with a place as its
        object."""
        self.pair_fluents: tuple[str, ...] = tuple(result.pair_fluents.labels)
        """The pair fluents (stage c2a), the location fluents last: the concepts of the
        prepositions since stage c4b."""
        self.pair_fluent_info: dict[str, Any] = {f.label: f for f in result.pair_fluents.fluents}
        """Each pair fluent's profile (``PairFluent``: ``symmetric``, ``functional``,
        ``total``), by label."""
        self.location_fluents: tuple[str, ...] = tuple(
            f.label for f in result.pair_fluents.fluents if f.location
        )
        """The location fluents (stage c3a): the pair fluents whose signature goes from entities
        to places (stage d1)."""
        self._able: dict[str, np.ndarray] | None = None

        # Places (stage c1), as the corpus reads them since stage c4b: a second tree of
        # categories, the places with their leaves and paths, the place features and scalars,
        # and the place patient capacities. A place is a referent, told apart from other places
        # by its static place features; it is not an entity, and nothing above reads it.
        self.place_categories: tuple[str, ...] = ()
        self.place_category: dict[str, CategoryInfo] = {}
        self.places: tuple[str, ...] = tuple(self.definition.place_labels)
        self.place_index: dict[str, int] = {label: i for i, label in enumerate(self.places)}
        self.place_leaf: tuple[str, ...] = tuple(self.definition.place_leaves)
        self.place_paths: tuple[tuple[str, ...], ...] = ()
        self.place_depth = 0
        self.place_features: dict[str, tuple[str, ...]] = {PROPERTY_KIND: (), PART_KIND: ()}
        self.place_feature_kind: dict[str, str] = {}
        self.place_scalars: tuple[str, ...] = tuple(
            s for s in self.definition.place_scalars if s not in self.definition.place_coordinates
        )
        """The place scalars with poles (``PLACESCALARDIM.<n>``): the place taxonomy's, without
        the coordinates of stage d4 (``PLACECOORDINATE.<n>``), which get no words (stage d7:
        the corpus says nothing about the places in space until stage d9)."""
        self.place_poles: tuple[str, ...] = tuple(
            f"{scalar}.{pole}" for scalar in self.place_scalars for pole in SCALAR_POLES
        )
        self._place_below: dict[str, np.ndarray] = {}
        self.place_patient_capacities: tuple[str, ...] = ()
        self._place_capacity: dict[str, np.ndarray] = {}
        if result.places is not None:
            place_tree = result.places.taxonomy.tree
            self.place_categories = tuple(c.label for c in place_tree.categories)
            place_children: dict[str, list[str]] = {label: [] for label in self.place_categories}
            place_infos: dict[str, CategoryInfo] = {}
            for category in place_tree.categories:
                label = category.label
                parent = None if category.parent is None else category.parent.label
                if parent is not None:
                    place_children[parent].append(label)
                path = tuple(a.label for a in reversed(category.ancestors())) + (label,)
                place_infos[label] = CategoryInfo(
                    label, category.level, parent, category.is_leaf, path, ()
                )
            self.place_category = {
                label: dataclasses.replace(info, children=tuple(place_children[label]))
                for label, info in place_infos.items()
            }
            self.place_paths = tuple(self.place_category[leaf].path for leaf in self.place_leaf)
            self.place_depth = place_tree.depth
            for feature in result.places.taxonomy.features.features:
                kind = _KIND_OF_TYPE[feature.type]
                self.place_features[kind] = self.place_features[kind] + (feature.label,)
            self.place_feature_kind = {
                label: kind for kind, labels in self.place_features.items() for label in labels
            }
            every_place = np.arange(len(self.places))
            # the generic noun for places ranges over every place too (stage d8a: the subject
            # of a rule statement about places, "places that are dry are sandy", WM.78)
            self._place_below = {EVERYPLACE: every_place, SOMEPLACE: every_place}
            for label in self.place_categories:
                self._place_below[label] = np.flatnonzero(
                    np.array([label in path for path in self.place_paths], dtype=bool)
                )
            for i, label in enumerate(result.places.event_type_labels):
                self._place_capacity[f"CANBE.{label}"] = result.places.patient[:, i].astype(bool)
            self.place_patient_capacities = tuple(self._place_capacity)

        # Patient capacities: every two-place leaf event type's, from the patient projections
        # (intensional: some possible agent).
        self.patient_capacities: tuple[str, ...] = ()
        self._capacity: dict[str, np.ndarray] = {}
        projections = statics.projections
        if projections is not None:
            for i, label in enumerate(projections.event_type_labels):
                self._capacity[f"{PATIENT_CAPACITY_PREFIX}{label}"] = projections.patient[
                    :, i
                ].astype(bool)
            self.patient_capacities = tuple(self._capacity)

        # Relatedness: thematic relatedness and taxonomic similarity over the leaves.
        self.relatedness = Relatedness.from_statics(statics, self.definition)
        assert self.relatedness.leaves == self.leaves
        self.entity_leaf: np.ndarray = self.relatedness.entity_leaf
        """Each entity's leaf, as an index into ``leaves``."""
        self.thematic: np.ndarray = self.relatedness.thematic
        leaf_rows = np.array(
            [taxonomy.tree.categories.index(leaf) for leaf in taxonomy.tree.leaves], dtype=np.intp
        )
        analysis = taxonomy.config.analysis
        start = 0 if analysis.similarity_features == "all" else taxonomy.vectors.isa_count
        self.leaf_similarity: np.ndarray = similarity_matrix(
            taxonomy.vectors.generative[leaf_rows][:, start:], analysis.similarity_metric
        )
        """The taxonomic similarity of every pair of leaves, NaN where undefined."""

        self.initial_rates: dict[str, float] = dict(self.definition.initial_rates)

        # Fluents: the base ones, then the derived ones, as the definition orders them. A
        # fluent's value at a time point of a scene comes from the scene's history (``Truth``).
        self.base_fluents: tuple[str, ...] = tuple(self.definition.base_fluents)
        self.derived_fluents: tuple[str, ...] = tuple(self.definition.derived_fluents)
        self.fluents: tuple[str, ...] = self.base_fluents + self.derived_fluents
        """Every Boolean fluent, base then derived: the concepts of the state adjectives."""
        self.numeric_fluents: tuple[str, ...] = tuple(self.definition.numeric_fluents)
        """The numeric fluents (stage b3b): each gives two absolute adjectives, its high and low
        poles, judged against the ends of its range."""
        self.numeric_ranges: dict[str, tuple[float, float]] = {
            f: tuple(self.definition.numeric_ranges[f]) for f in self.numeric_fluents
        }
        self.numeric_poles: tuple[str, ...] = tuple(
            f"{fluent}.{pole}" for fluent in self.numeric_fluents for pole in SCALAR_POLES
        )
        self._rules = statics.rules
        self._rules_by_output = {r.output.label: r for r in statics.rules.rules}
        self._free_index = {f.label: i for i, f in enumerate(features.free)}
        self._category_of = {c.label: c for c in taxonomy.tree.categories}
        self._category_values = statics.unary.category_values
        self._entity_side = _FixedSide(
            features, statics.rules, taxonomy.tree.categories, taxonomy.config.scalars
        )
        # the place taxonomy's side of the fixed test (stage c5b): its own features, rules,
        # tree, and scalar settings, with nothing of the entities'
        self._place_side: _FixedSide | None = None
        if result.places is not None:
            place_taxonomy = result.places.taxonomy
            self._place_side = _FixedSide(
                place_taxonomy.features,
                place_taxonomy.rules,
                place_taxonomy.tree.categories,
                place_taxonomy.config.scalars,
            )

    # Sets of instances -----------------------------------------------------------------------

    def below(self, category: str) -> np.ndarray:
        """The indices of the instances below a category (every instance for ``ENTITY``, and
        for the generic noun ``THING``)."""
        return self._below[category]

    def column(self, feature: str) -> np.ndarray:
        """A static feature's values over every instance (a one-place event type's column is
        its agent capacity)."""
        return self.values[:, self.position[feature]]

    def scalar_column(self, scalar: str) -> np.ndarray:
        return self.scalar_values[:, self.scalars.index(scalar)]

    def is_pole(self, label: str) -> bool:
        """Whether a label is a pole of a scalar dimension (a relative adjective)."""
        scalar, _, side = label.rpartition(".")
        return side in SCALAR_POLES and scalar in self.scalars

    def is_numeric_pole(self, label: str) -> bool:
        """Whether a label is a pole of a numeric fluent (an absolute adjective, stage b3b)."""
        fluent, _, side = label.rpartition(".")
        return side in SCALAR_POLES and fluent in self.numeric_fluents

    def pole_parts(self, pole: str) -> tuple[str, str]:
        scalar, _, side = pole.rpartition(".")
        return scalar, side

    def numeric_column(self, state: Any, fluent: str) -> np.ndarray:
        """A numeric fluent's values over every instance in a runtime state."""
        return state.numeric[:, self.definition.numeric_index(fluent)]

    # Event types -----------------------------------------------------------------------------

    def able(self, event_type: str) -> np.ndarray:
        """An event type's requirement over the entities: a bool vector for a one-place event
        type, a bool matrix over ordered pairs (agent, patient) for a two-place event type or a
        category of them (its base relation), with a false diagonal, and, for a place event
        type (stage c4b), a bool matrix over the bindings of an entity and a place."""
        if self.is_place_event_type(event_type):
            return place_able_table(self.definition)[event_type]
        if self._able is None:
            self._able = able_table(self.definition)
        return self._able[event_type]

    def event_names(self, event_type: str) -> tuple[str, ...]:
        """The labels that can name an event of an event type: the event type, then the
        categories above it, from the nearest. A one-place event type has only its own label,
        and so has a place event type (stage c4b: the place event types are flat, and a move or
        an act is named by its own verb); a place event type without dynamics has no events, and
        no label names one."""
        if self.is_place_event_type(event_type):
            return (event_type,) if self.definition.event_type(event_type).performable else ()
        return tuple(reversed(self.event_types[event_type].path))

    def is_place_event_type(self, label: str) -> bool:
        """Whether a label is a place event type of the world (stage c3a), an event type whose
        patient is a place."""
        return label in self.place_event_types

    def place_event_kind(self, label: str) -> str | None:
        """``move`` or ``act`` for a place event type with dynamics (stage c3b, WM.65), None for
        one without."""
        return self.definition.event_type(label).place_kind

    def move_location(self, label: str) -> str:
        """The location fluent a move writes (stage c4c): the pair fluent of its add."""
        record = self.definition.event_type(label)
        return next(
            e.fluent
            for e in record.effects
            if e.pair and self.is_location_fluent(e.fluent) and e.value
        )

    def event_types_below(self, label: str) -> tuple[str, ...]:
        """The event types that have events and are named by a label: the label itself when it
        is an event type (a place event type included), or the leaves below it when it is a
        category."""
        if self.is_place_event_type(label) or not self.event_types[label].category:
            return (label,)
        return tuple(leaf for leaf in self.binary_leaves if label in self.event_types[leaf].path)

    def capacity(self, label: str) -> np.ndarray:
        """A patient capacity (``CANBE.<event type>``) over every instance."""
        return self._capacity[label]

    # Pair fluents (stage c4b) ----------------------------------------------------------------

    def is_pair_fluent(self, label: str) -> bool:
        return label in self.pair_fluent_info

    def is_location_fluent(self, label: str) -> bool:
        return label in self.location_fluents

    def is_same_literal(self, label: str) -> str | None:
        """The pair fluent of a ``SAME`` concept (``SAME.PAIRFL.5``, stage c4c): a declared
        computed fact of form 1 with identity as its relation (stage d1, WM.79), on a
        functional pair fluent, on which two entities can have the same partner (at the same
        place, for a location fluent). None for any other label."""
        if not self.definition.is_computed(label):
            return None
        fact = self.definition.computed_fact(label)
        return fact.pair_fluent if fact.same else None

    def is_computed_pair(self, label: str) -> bool:
        """Whether a label is a declared computed fact of form 1, 3, or 4 with two arguments,
        other than ``SAME``, said of an entity (stage d9a): ``PARTNERS.PAIRFL.k.R``,
        ``VIA.PAIRFL.k.R``, or ``VIAOF.PAIRFL.k.R`` whose first argument is an entity, or (stage
        d11a) a chain fact ``CHAIN.PAIRFL.k``, the facts a computed state can be about. A fact
        whose first argument is a place (``VIAOF`` on a location fluent) is no computed state,
        since a place is the subject of no sentence about a time point."""
        if not self.definition.is_computed(label):
            return False
        fact = self.definition.computed_fact(label)
        return (
            fact.arity == 2
            and not fact.same
            and (fact.relation is not None or fact.form == CHAIN)
            and self.definition.signature(label)[0] == ENTITY_SORT
        )

    def is_chain_fact(self, label: str) -> bool:
        """Whether a label is a chain fact's (form 4, stage d6): ``CHAIN.PAIRFL.k``, the
        transitive closure of an acyclic pair fluent between entities."""
        if not self.definition.is_computed(label):
            return False
        return self.definition.computed_fact(label).form == CHAIN

    def with_facts_read(self) -> tuple[str, ...]:
        """The form-2 computed facts that the dynamics read (stage d11a, WM.213):
        ``SOME.PAIRFL.k.WITH.F`` and ``SOMEOF.PAIRFL.k.WITH.F`` that some precondition literal
        or condition literal of some event type names, in the definition's order; what a causal
        statement with the pair fluent's preposition and a modifier on its object is about."""
        named = {lit.fact for lit in self._pair_literals() if lit.fact is not None}
        return tuple(
            fact.label
            for fact in self.definition.computed
            if fact.label in named and fact.form == PARTNER_WITH
        )

    def symmetric(self, label: str) -> bool:
        """Whether a pair symbol's declared profile is symmetric (stage d1): a pair fluent's, or
        a computed fact's (``SAME``, declared symmetric, WM.79). The one place the corpus reads
        whether a pair fact holds both ways: the mirror rule (WM.75) and the role swaps of the
        causal and state sets."""
        return self.definition.symmetric(label)

    def symmetry(self, label: str) -> str:
        """A pair symbol's declared symmetry: ``symmetric``, ``asymmetric``, or ``general``."""
        return self.definition.declared_symmetry(label)

    # Sorts (stage d1) ------------------------------------------------------------------------

    def signature(self, label: str) -> tuple[str, ...]:
        """The sorts of a symbol's arguments, as the definition declares them; the adjacency
        relation between places (stage d9a), which is no symbol, is between two places."""
        if label == self.place_relation and label is not None:
            return (PLACE_SORT, PLACE_SORT)
        return self.definition.signature(label)

    def sort_of_instance(self, label: str) -> str | None:
        """The sort of an individual's label by the declared instance prefixes (``entity`` for
        ``INSTANCE.1.2.3``, ``place`` for ``PLACE.1.2``), or None for any other label."""
        return self.sorts.instance_sort(label)

    def sort_of_class(self, label: str) -> str | None:
        """The sort a class-level noun ranges over: a category's by the declared category
        prefixes, a generic noun's (``THING``, ``SOMEPLACE``), or a comparison root's
        (``ENTITY``, ``EVERYPLACE``); None for any other label."""
        found = self.sorts.sort_of_generic_noun(label)
        if found is None:
            found = self.sorts.category_sort(label)
        if found is None and self.sorts.is_comparison_root(label):
            found = self.sorts.sort_of_label(label)
        return found

    def sort_said_of(self, label: str) -> str | None:
        """The sort of the thing a concept is said of, by the signatures: a feature's, scalar's,
        fluent's, pair fluent's, or event type's first argument; a pole's dimension's; a
        patient capacity's (``CANBE.<event type>``) the event type's patient; a category's,
        generic noun's, or comparison root's own sort. None for a label the world has not."""
        found = self.sort_of_class(label)
        if found is not None:
            return found
        if label == self.place_relation and label is not None:
            return PLACE_SORT  # the adjacency relation is said of a place (stage d9a)
        if label.startswith(PATIENT_CAPACITY_PREFIX):
            event_type = label[len(PATIENT_CAPACITY_PREFIX) :]
            if event_type in self.definition.signatures:
                return self.signature(event_type)[-1]
            return None
        if label in self.definition.signatures:
            return self.signature(label)[0]
        dimension = label.rsplit(".", 1)[0]
        if label.endswith(SCALAR_POLES) and dimension in self.definition.signatures:
            return self.signature(dimension)[0]
        return None

    def is_event_type(self, label: str) -> bool:
        """Whether a label is an event type of the world: a one-place one, a two-place one or a
        category of them, or a place event type."""
        return label in self.event_types or label in self.place_event_types

    def event_kind(self, label: str) -> str:
        """The predicate kind of the verb that names an event type's events, by its signature
        (stage d1): ``event_type1`` for one argument, ``place_event_type`` when the patient is
        a place, and ``event_type2`` for an event type or a category between entities."""
        signature = self.signature(label)
        if len(signature) == 1:
            return EVENT_TYPE1_KIND
        if signature[1] == PLACE_SORT:
            return PLACE_EVENT_TYPE_KIND
        return EVENT_TYPE2_KIND

    def other_noun(self, event_type: str, role: str) -> str:
        """The generic noun of the other participant of an event type's events, by the sort of
        the other role's argument: ``THING`` for an entity, ``SOMEPLACE`` for a place."""
        signature = self.signature(event_type)
        other = signature[1] if role == "agent" else signature[0]
        return self.sorts[other].generic_noun

    def is_scalar(self, label: str) -> bool:
        """Whether a label is a static scalar dimension of any sort."""
        return any(label in self.definition.scalars_of(sort.name)[0] for sort in self.sorts)

    def is_scalar_pole(self, label: str) -> bool:
        """Whether a label is a pole of a static scalar of any sort (a relative adjective)."""
        dimension, _, side = label.rpartition(".")
        return side in SCALAR_POLES and any(
            dimension in self.definition.scalars_of(sort.name)[0] for sort in self.sorts
        )

    def pair_fluent_of(self, label: str) -> str:
        """The pair fluent that a pair state's label reads: the label itself, or the fluent of
        a ``SAME`` concept."""
        return self.is_same_literal(label) or label

    def pair_fluents_read(self) -> tuple[str, ...]:
        """The pair fluents that some precondition literal or condition literal of some event
        type reads as a pair (``PAIRFL.k(x, y)``, a compiled literal included), in label order:
        the pair fluents that get a preposition (``WORLD_PHASE_C.md``, "Lexicon")."""
        found = {lit.pair_fluent for lit in self._pair_literals() if lit.kind == "pair"}
        return tuple(f for f in self.pair_fluents if f in found)

    def pair_fluents_used(self) -> tuple[str, ...]:
        """The pair fluents that the dynamics use (Jon's ruling 1 of WM.75, stage c5b), in
        label order: those that some precondition literal or condition literal reads in any
        form (a pair, ``SAME``, ``SOME``, or ``SOMEOF``, compiled literals included) or that
        some effect writes. Every one gets a preposition; a pair fluent that nothing reads or
        writes gets none."""
        found = {lit.pair_fluent for lit in self._pair_literals()}
        found |= {e.fluent for et in self.definition.event_types for e in et.effects if e.pair}
        return tuple(f for f in self.pair_fluents if f in found)

    def same_read(self) -> tuple[str, ...]:
        """The ``SAME`` literals that some precondition or condition reads, as concepts
        (``SAME.PAIRFL.5``), in the order of the pair fluents."""
        found = {lit.pair_fluent for lit in self._pair_literals() if lit.kind == "pair_same"}
        return tuple(f"SAME.{f}" for f in self.pair_fluents if f in found)

    def _pair_literals(self) -> list[Any]:
        found: list[Any] = []
        for et in self.definition.event_types:
            found += [lit for lit in et.precondition if lit.pair]
            found += [lit for effect in et.effects for lit in effect.condition if lit.pair]
        return found

    # The words of phase (d) (stage d8a, ``WORLD_PHASE_D.md``, "Lexicon") -------------------------

    def computed_read(self) -> tuple[str, ...]:
        """The computed facts with a pair reading that get a preposition (stage d8a): the
        declared computed facts of two arguments other than ``SAME`` (form 1 with a relation,
        ``PARTNERS.PAIRFL.k.R``; form 3, ``VIA`` and ``VIAOF``; form 4, ``CHAIN.PAIRFL.k``)
        that some precondition literal or condition literal of some event type names, the
        compiled literals included, in the definition's order. A form-2 fact (``SOME`` or
        ``SOMEOF ... WITH``) is said with its pair fluent's preposition and a modifier, and
        gets no word of its own."""
        named = {lit.fact for lit in self._pair_literals() if lit.fact is not None}
        return tuple(
            fact.label
            for fact in self.definition.computed
            if fact.label in named and len(self.signature(fact.label)) == 2 and not fact.same
        )

    def backward_candidates(self) -> tuple[str, ...]:
        """The pair fluents that get a backward word (stage d8a, WM.80): those the dynamics
        use, so that they have a preposition (ruling 1 of WM.75), and that are not symmetric,
        the location fluents included, in label order. The word's concept is
        ``PAIRFL.k.BACKWARD``."""
        return tuple(f for f in self.pair_fluents_used() if not self.symmetric(f))

    @property
    def place_relation(self) -> str | None:
        """The adjacency relation between places (stage d4, ``PLACERELATION.ADJACENT``), which
        gets a preposition (stage d8a); None in a world without places in space."""
        space = self.definition.space
        return None if space is None else space.get("relation")

    @property
    def part_property_labels(self) -> tuple[str, ...]:
        """The shared part properties ``PARTPROPERTY.<m>`` (stage d5a, WM.87), by number: the
        concepts of the part property adjectives (stage d8a), one for each shared property,
        which every gated feature ``PART.<n>.PARTPROPERTY.<m>`` of a rich kind of part reads."""
        found = {label[label.index(PART_PROPERTY_MARK) :] for label in self.part_properties}
        return tuple(sorted(found, key=lambda label: int(label.rsplit(".", 1)[1])))

    @property
    def attachment(self) -> str | None:
        """The attachment pair fluent (stage d5b, WM.84), or None."""
        return next((f for f, info in self.pair_fluent_info.items() if info.attachment), None)

    @property
    def arrangement_facts(self) -> tuple[str, ...]:
        """The arrangement facts (stage d5b, WM.99): the derived fluents whose rule reads a
        form-2 literal on the attachment pair fluent from the host's side
        (``SOMEOF.<attachment>.WITH.F``), in label order. Each gets a noun (stage d8a), whose
        concept is the fluent's label with ``.NOUN``."""
        attachment = self.attachment
        if attachment is None:
            return ()
        prefix = f"SOMEOF.{attachment}.WITH."
        return tuple(
            rule.output
            for rule in self.definition.entity_rules
            if rule.output in self.definition.derived_fluents
            and any(item.startswith(prefix) for item in rule.inputs)
        )

    @property
    def largest_count(self) -> int:
        """The largest typical count of the taxonomy's parts (``parts.counts``, stage d5a): the
        number words run from one to it (stage d8a, WM.90). 0 in a taxonomy without rich kinds
        of part."""
        parts = self._taxonomy.config.parts
        return max(parts.counts) if parts.on and parts.counts else 0

    @property
    def count_labels(self) -> tuple[str, ...]:
        """The counts of the rich kinds of part (``COUNT.PART.<n>``, stage d5a), in symbol
        order; empty without rich kinds."""
        return tuple(self._taxonomy.features.count_labels)

    def is_count(self, label: str) -> bool:
        """Whether a label is a count of a kind of part (stage d8b): what a counting determiner
        on a part noun counts."""
        return label in self.count_labels

    def count_column(self, label: str) -> np.ndarray:
        """Every entity's count of one rich kind of part (stage d8b, WM.90), in instance
        order."""
        return self._taxonomy.instances.counts[:, self.count_labels.index(label)]

    def typical_count(self, category: str, label: str) -> int | None:
        """A category's typical count of a rich kind of part (stage d5a, ``taxonomy/parts.csv``):
        what its members have with the part, or one fewer at the exception rate. None for the
        generic noun, which has no typical count."""
        if category == THING:
            return None
        node = self._entity_side.category_of[category]
        return int(node.typical[self.count_labels.index(label)])

    @property
    def count_exception_rate(self) -> float:
        """The rate at which an entity has one part fewer than its category's typical count
        (``parts.count_exception_rate``, stage d5a)."""
        return float(self._taxonomy.features.count_exception_rate)

    def is_part_property(self, label: str) -> bool:
        """Whether a label is one of the world's gated part property features (stage d5a):
        ``PART.5.PARTPROPERTY.2``, stated by a part property predicate or a with-phrase with an
        adjective since stage d10."""
        return label in self.part_properties

    def fixed_count(
        self,
        category: str,
        restriction: tuple[tuple[str, bool], ...],
        label: str,
        number: int,
        cone_limit: int = CONE_ENUMERATION_LIMIT,
    ) -> tuple[int | None, str]:
        """Whether every possible member of a restricted category has exactly ``number`` parts
        of a rich kind (stage d10, the count predicate "dogs have four legs"), by the
        taxonomy's rule for count thresholds (``taxonomy.fixed``): ``(1, test)`` when the part
        is fixed present and the category's typical count and the exception's count are both
        ``number``, ``(0, test)`` when the part is fixed absent or neither count is ``number``,
        and ``(None, test)`` otherwise; the generic noun, which has no typical count, is open
        unless its part is fixed absent. A count literal of the restriction on the same count
        narrows the counts a member can have."""
        part = part_of_count(label)
        own = [
            (key, value)
            for key, value in restriction
            if _count_key(key) is not None and _count_key(key)[0] == label  # type: ignore[index]
        ]
        others = tuple((key, value) for key, value in restriction if (key, value) not in own)
        if any(value for _, value in own):
            has: int | None = 1  # a positive count literal says the part is present
        else:
            has, _ = self._fixed_on(self._entity_side, category, others, part, cone_limit)
        if has is None:
            return None, EXACT
        if has == 0:
            return 0, EXACT
        if not self.typical_binding(category, label):
            return None, EXACT  # the members below have counts of their own
        typical = self.typical_count(category, label)
        if typical is None:
            return None, EXACT
        lowest = max(typical - 1, 1) if self.count_exception_rate > 0 else typical
        possible = {typical, lowest}
        for key, value in own:
            threshold = _count_key(key)[1]  # type: ignore[index]
            possible = {n for n in possible if (n >= threshold) == value}
        if not possible:
            return None, EXACT  # no member satisfies the restriction
        if all(n == number for n in possible):
            return 1, EXACT
        if all(n != number for n in possible):
            return 0, EXACT
        return None, EXACT

    # Places (stage c4b) ----------------------------------------------------------------------

    def is_place(self, label: str) -> bool:
        """Whether a label names a place, by the declared instance prefix of the place sort
        (stage d1)."""
        return self.sort_of_instance(label) == PLACE_SORT

    def place_below(self, category: str) -> np.ndarray:
        """The indices of the places below a category of places (every place for
        ``EVERYPLACE``)."""
        return self._place_below[category]

    def place_column(self, feature: str) -> np.ndarray:
        """A place feature's values over every place, free or determined."""
        return np.asarray(place_facts(self.definition).values[feature])

    def place_scalar_column(self, scalar: str) -> np.ndarray:
        assert self.definition.place_scalar_values is not None
        return self.definition.place_scalar_values[:, self.definition.place_scalars.index(scalar)]

    def is_place_pole(self, label: str) -> bool:
        """Whether a label is a pole of a place scalar (``PLACESCALARDIM.1.HIGH``)."""
        scalar, _, side = label.rpartition(".")
        return side in SCALAR_POLES and scalar in self.place_scalars

    def place_capacity(self, label: str) -> np.ndarray:
        """A place patient capacity (``CANBE.PLACEEVENTTYPE.<n>``) over every place."""
        return self._place_capacity[label]

    def place_leaf_of(self, place: str) -> str:
        return self.place_leaf[self.place_index[place]]

    def place_path(self, place: str) -> tuple[str, ...]:
        """The categories of places a place is below, from the top to its leaf."""
        return self.place_paths[self.place_index[place]]

    # The fixed test --------------------------------------------------------------------------

    def fixed(
        self,
        category: str,
        restriction: tuple[tuple[str, bool], ...],
        feature: str,
        cone_limit: int = CONE_ENUMERATION_LIMIT,
    ) -> tuple[int | None, str]:
        """Whether a PROPERTY, PART, or one-place capacity is fixed for a category restricted
        by feature literals, and by which test: ``(1, test)`` or ``(0, test)`` when every
        possible member has that value, and ``(None, test)`` otherwise.

        The test is the fixed-by-rule test of the taxonomy generator, over the world's static
        rules (the taxonomy's rules and the one-place requirements), with the restriction's
        literals added as fixed. The free features that are defining at the category, and the
        restriction's literals on free features, are held. The other free features in the cone
        are enumerated, with the intervals between the thresholds of every scalar that is free
        to vary. A restriction's literal on a determined feature keeps only the settings that
        satisfy it. Above ``2 ** cone_limit`` settings, the local test is used instead.
        """
        return self._fixed_on(self._entity_side, category, restriction, feature, cone_limit)

    def place_fixed(
        self,
        category: str,
        restriction: tuple[tuple[str, bool], ...],
        feature: str,
        cone_limit: int = CONE_ENUMERATION_LIMIT,
    ) -> tuple[int | None, str]:
        """Whether a place property or part is fixed for a category of places restricted by
        place feature literals (stage c5b, ``WORLD_PHASE_C.md``, "Places in documents"): the
        fixed test of :meth:`fixed`, over the place taxonomy's own features, rules, tree, and
        scalar settings."""
        assert self._place_side is not None
        return self._fixed_on(self._place_side, category, restriction, feature, cone_limit)

    def _fixed_on(
        self,
        side: _FixedSide,
        category: str,
        restriction: tuple[tuple[str, bool], ...],
        feature: str,
        cone_limit: int,
    ) -> tuple[int | None, str]:
        """The fixed test over one taxonomy: the entities' (with the one-place requirements)
        or the places'."""
        features = side.features
        target = features[feature]
        node = None if category in (THING, SOMEPLACE) else side.category_of[category]
        n_free = len(features.free)
        if node is None:
            base = np.zeros(n_free, dtype=np.uint8)
            held = np.zeros(n_free, dtype=bool)
        else:
            base = node.free_values.astype(np.uint8).copy()
            held = node.defining_mask().copy()
        filters = []
        own_counts: dict[str, CountThreshold] = {}
        for label, positive in restriction:
            counted = _count_key(label)
            if counted is not None:
                # a count literal of the restriction (stage d10, "things with at least two
                # wings"): the bits of "the count with the part is at least k" filter the
                # settings, as a literal on a determined feature does, and the part's cone is
                # enumerated with the target's
                count_label, threshold = counted
                part = features[part_of_count(count_label)]
                item = CountThreshold(part, features.count_labels.index(count_label), threshold)
                own_counts[item.key] = item
                filters.append((item, int(positive)))
                continue
            restricted = features[label]
            if restricted.free and restricted.gate is None:
                # a free part property (stage d10, "owls with long wings") is a filter, not a
                # held bit: its value is its bit gated by its part, which the filter reads
                index = side.free_index[restricted.label]
                if held[index] and base[index] != int(positive):
                    return None, EXACT  # no member can satisfy the restriction
                base[index] = int(positive)
                held[index] = True
            else:
                filters.append((restricted, int(positive)))
        for item, value in filters:
            if isinstance(item, CountThreshold) and value == 1:
                # a positive count literal of the restriction (stage d10): when the taxonomy's
                # rule fixes its bits false at the category, no possible member satisfies the
                # restriction; otherwise it says the part is present, which settles the part
                # itself without the enumeration, as ``fixed_count`` reads it
                bits = self._count_bits(
                    side, category, restriction, item, node, base, held, cone_limit
                )
                if bits == 0:
                    return None, EXACT
                if target.label == item.part.label:
                    return 1, EXACT

        rules = side.rules
        targets = [target] + [f.part if isinstance(f, CountThreshold) else f for f, _ in filters]
        cone = sorted({side.free_index[f.label] for t in targets for f in rules.cone(t)})
        open_features = [i for i in cone if not held[i]]
        thresholds = {t.key: t for t in targets for t in rules.thresholds_of(t)}
        scalar_config = side.scalars
        scalars_fixed = node is not None and scalar_config.fixed_below(node.level)
        literal_values: dict[str, np.ndarray] = {}
        groups: dict[int, list[Threshold]] = {}
        for threshold in thresholds.values():
            if not scalars_fixed:
                groups.setdefault(threshold.scalar, []).append(threshold)
        open_groups = [sorted(groups[s], key=lambda t: t.threshold) for s in sorted(groups)]
        # the count thresholds in the cone (stage d5 of phase (d), since stage d7): fixed by
        # the taxonomy's rule (``taxonomy.fixed``) when the part is fixed absent, or fixed
        # present with the category's typical count and the exception's count agreeing on the
        # threshold; otherwise open, enumerated by the intervals between the thresholds on one
        # count, as the scalars are
        counts = {c.key: c for t in targets for c in rules.count_thresholds_of(t)}
        counts.update(own_counts)
        held_counts: dict[str, int] = {}
        count_groups_by_column: dict[int, list[CountThreshold]] = {}
        for count in counts.values():
            bits = self._count_bits(
                side, category, restriction, count, node, base, held, cone_limit
            )
            if bits is None:
                count_groups_by_column.setdefault(count.column, []).append(count)
            else:
                held_counts[count.key] = bits
        count_groups = [
            sorted(count_groups_by_column[j], key=lambda c: c.threshold)
            for j in sorted(count_groups_by_column)
        ]
        rows = 2 ** len(open_features)
        for group in open_groups + count_groups:
            rows *= len(group) + 1
        if rows > 2**cone_limit:
            # the restriction's count literals go into the local test as thresholds held as
            # given (stage d10b, Jon's ruling WM.208), so that a fact whose subject counts a
            # part is not judged without the count
            given_counts = {
                item.key: value for item, value in filters if isinstance(item, CountThreshold)
            }
            return self._fixed_local(
                side, node, base, held, target, cone_limit, given_counts=given_counts
            )

        grid = settings_array(len(open_features))
        if open_groups or count_groups:
            intervals = np.array(
                list(
                    itertools.product(
                        *[range(len(g) + 1) for g in open_groups + count_groups]  # type: ignore[arg-type]
                    )
                ),
                dtype=np.intp,
            )
        else:
            intervals = np.zeros((1, 0), dtype=np.intp)
        binary_index = np.repeat(np.arange(grid.shape[0]), intervals.shape[0])
        interval_index = np.tile(np.arange(intervals.shape[0]), grid.shape[0])
        free_values = np.tile(base, (rows, 1))
        free_values[:, open_features] = grid[binary_index]
        if scalars_fixed:
            assert node is not None
            for key, threshold in thresholds.items():
                value = int(node.scalars[threshold.scalar - 1] > threshold.threshold)
                literal_values[key] = np.full(rows, value, dtype=np.uint8)
        for key, bits in held_counts.items():
            literal_values[key] = np.full(rows, bits, dtype=np.uint8)
        for g, group in enumerate(open_groups + count_groups):
            chosen = intervals[interval_index, g]
            for j, literal in enumerate(group):
                # a scalar value (or a count) in interval i makes the first i literals true
                literal_values[literal.key] = (chosen > j).astype(np.uint8)

        cache: dict[str, np.ndarray] = {}

        def column(item) -> np.ndarray:
            return evaluate_feature(
                item, free_values, features, side.rules_by_output, cache, literal_values
            )

        keep = np.ones(rows, dtype=bool)
        for restricted, value in filters:
            if isinstance(restricted, CountThreshold):
                # a count literal holds only of a member that has the part (stage d10): an
                # enumerated threshold says nothing of a setting in which the part is absent,
                # where the count is 0, so the part's own column is read with the bits
                keep &= (column(restricted) & column(restricted.part)) == value
            else:
                keep &= column(restricted) == value
        outputs = column(target)[keep]
        if len(outputs) and outputs.min() == outputs.max():
            return int(outputs[0]), EXACT
        return None, EXACT

    def _count_bits(
        self,
        side: _FixedSide,
        category: str,
        restriction: tuple[tuple[str, bool], ...],
        count: CountThreshold,
        node: Category | None,
        base: np.ndarray,
        held: np.ndarray,
        cone_limit: int,
    ) -> int | None:
        """The bits of "the count with the part is at least k" of a count threshold when the
        threshold is fixed at the restricted category, else None (stage d5, the taxonomy's
        rule in ``taxonomy.fixed.fixed_by_rule``): 0 when the part is fixed absent; when the
        part is fixed present, the category's typical count against the threshold, if the
        exception's count (one fewer, never below 1, when the exception rate is positive)
        agrees; open otherwise, and open for the generic noun, which has no typical count. A
        free part is fixed by the held values; a determined one by this fixed test."""
        part = count.part
        # the restriction's own count literals on this part (stage d10): a positive one says
        # the part is present, and the part's own fixed test leaves them out, so that the test
        # of the part does not come back to this count
        own = [
            (key, value)
            for key, value in restriction
            if (counted := _count_key(key)) is not None and part_of_count(counted[0]) == part.label
        ]
        if part.free:
            index = side.free_index[part.label]
            has: int | None = int(base[index]) if held[index] else None
        elif any(value for _, value in own):
            has = 1
        else:
            others = tuple(item for item in restriction if item not in own)
            has, _ = self._fixed_on(side, category, others, part.label, cone_limit)
        if has is None and any(value for _, value in own):
            has = 1
        if has is None:
            return None
        if has == 0:
            return 0
        if node is None or not self._typical_binding(side, node, count.column, part):
            return None
        typical = int(node.typical[count.column])
        exception_rate = side.features.count_exception_rate
        lowest = max(typical - 1, 1) if exception_rate > 0 else typical
        if (typical >= count.threshold) == (lowest >= count.threshold):
            return int(typical >= count.threshold)
        return None

    def typical_binding(self, category: str, label: str) -> bool:
        """Whether a category's typical count of a rich kind of part is the count every member
        below it has with the part (stage d10): at a leaf; or where the count was drawn at a
        category at which the part is a trait of its kind, this one or an ancestor, and no
        category below has the part as a trait again, since such a category draws a count of
        its own (WM.136, ``taxonomy.tree._settle_typical``). A determined rich kind is a trait
        of no category and has a count of its own at every category, so only its leaves bind.
        The generic noun has no typical count."""
        if category == THING:
            return False
        side = self._entity_side
        node = side.category_of[category]
        part = side.features[part_of_count(label)]
        return self._typical_binding(side, node, self.count_labels.index(label), part)

    @staticmethod
    def _typical_binding(side: _FixedSide, node: Category, column: int, part) -> bool:
        if node.is_leaf:
            return True
        if not bool(node.typical_from_trait[column]):
            return False
        if not part.free:
            return True  # a determined part is a trait of no category: nothing below redraws
        position = side.free_index[part.label]
        below = list(node.children)
        while below:
            child = below.pop()
            if Role(int(child.roles[position])) in (Role.DEFINING_NEW, Role.CHARACTERISTIC):
                return False
            below.extend(child.children)
        return True

    def _fixed_local(
        self,
        side: _FixedSide,
        category: Category | None,
        base: np.ndarray,
        held: np.ndarray,
        feature,
        cone_limit: int,
        given_counts: Mapping[str, int] | None = None,
    ) -> tuple[int | None, str]:
        """The local test, for a cone too large to enumerate: the taxonomy generator's test on a
        copy of the category in which the held features are defining. Literals on determined
        features are left out, which can only miss a fixed feature. The restriction's count
        literals (``given_counts``, by the literal's key, stage d10b, WM.208) are passed to the
        taxonomy's test as thresholds held as given, and a positive one holds its part present
        when the part is free, since a thing with at least two wings has wings."""
        features = side.features
        rules = side.rules
        if feature.free and feature.gate is None:
            index = side.free_index[feature.label]
            return (int(base[index]) if held[index] else None), LOCAL
        # a free part property (a free feature with a gate) falls through to the stand-in,
        # whose test reads its gated value: the raw bit held 1 fixes nothing while the part
        # varies, since the gated value is 0 wherever the part is absent (stage d10b, found by
        # the agreement test of WM.208)
        given_counts = dict(given_counts or {})
        roles_held = held
        # the counts (stage d5): the category's, which ``compute`` gates by the setting's part
        # bits; none for the generic noun, whose count thresholds the local test leaves open
        counts = (
            np.zeros(len(features.count_labels), dtype=np.int64)
            if category is None or category.counts.size == 0
            else category.counts.copy()
        )
        if given_counts:
            # the stand-in's count of each part the restriction counts is one that satisfies
            # every held threshold on it, so that its computed values agree with the bits the
            # taxonomy's test holds; a restriction that no count satisfies has no member
            base = base.copy()
            roles_held = held.copy()
            bounds: dict[int, list[int]] = {}
            for key, value in given_counts.items():
                count_label, _, threshold = key.partition(">=")
                part = features[part_of_count(count_label)]
                column = features.count_labels.index(count_label)
                low, high = bounds.setdefault(column, [1, max(features.count_values)])
                if value:
                    bounds[column] = [max(low, int(threshold)), high]
                    if part.free:
                        index = side.free_index[part.label]
                        base[index] = 1
                        roles_held[index] = True
                else:
                    bounds[column] = [low, min(high, int(threshold) - 1)]
            for column, (low, high) in bounds.items():
                if low > high:
                    return None, LOCAL
                counts[column] = int(min(max(int(counts[column]), low), high))
        roles = np.where(roles_held, Role.DEFINING_NEW, Role.UNDIAGNOSTIC).astype(np.int8)
        scalars = np.zeros(features.scalar_count) if category is None else category.scalars
        values = rules.compute(base[None, :], scalars[None, :], counts[None, :])[0]
        if category is None:
            stand_in = Category(THING, (), 0, None, base, values, roles, scalars=scalars)
            fixed, _ = fixed_by_rule(
                rules, stand_in, cone_limit, scalars=None, held_counts=given_counts
            )
        else:
            stand_in = dataclasses.replace(category, free_values=base, values=values, roles=roles)
            fixed, _ = fixed_by_rule(
                rules, stand_in, cone_limit, side.scalars, held_counts=given_counts
            )
        return (int(values[feature.position]) if fixed[feature.position] else None), LOCAL

    # Rules -----------------------------------------------------------------------------------

    def rule_terms(self) -> tuple[RuleTerm, ...]:
        """Every term of the minimal DNF of every static rule, in rule order and then term
        order: the sufficient conditions of the determined PROPERTY and PART features and of the
        one-place capacities."""
        terms = []
        for rule in self._rules.rules:
            output = rule.output.label
            kind = _KIND_OF_TYPE.get(rule.output.type)
            if kind is None:
                continue  # a determined part property (stage d5): stated by no rule statement
            for number, term in enumerate(minimal_dnf(rule.table), start=1):
                used = [
                    (item, value)
                    for item, value in zip(rule.inputs, term, strict=True)
                    if value is not None
                ]
                # a scalar threshold in the term: an input no word of the corpus states; a
                # count threshold or a part property (stage d5) is stated since stage d10
                threshold = any(isinstance(item, Threshold) for item, _ in used)
                literals = tuple(
                    (item.label, bool(value))
                    for item, value in used
                    if not isinstance(item, Threshold | CountThreshold)
                )
                # a term that needs a part absent and a property of that part present can never
                # fire, since the rule reads the property's gated value (stage d10a): dropped
                absent = {label for label, value in literals if not value}
                if any(
                    value
                    and label in self.part_properties
                    and part_and_property(label)[0] in absent
                    for label, value in literals
                ):
                    continue
                counts = tuple(
                    (item.label, int(item.threshold), bool(value))
                    for item, value in used
                    if isinstance(item, CountThreshold)
                )
                reads_parts = bool(counts) or any(
                    item.label in self.part_properties for item, _ in used
                )
                terms.append(
                    RuleTerm(output, kind, number, literals, threshold, counts, reads_parts)
                )
        return tuple(terms)

    @property
    def rule_count(self) -> int:
        return len(self._rules.rules)

    def place_rule_terms(self) -> tuple[RuleTerm, ...]:
        """Every term of the minimal DNF of every rule of the place taxonomy (stage d8a,
        WM.78), in rule order and then term order: the sufficient conditions of the determined
        place properties and parts, read from the place taxonomy's own rules as
        :meth:`rule_terms` reads the entities'. A term that reads a place scalar's threshold
        (a coordinate's included) is marked, as an entity term's is. None in a world without
        places."""
        if self._place_side is None:
            return ()
        terms = []
        for rule in self._place_side.rules.rules:
            output = rule.output.label
            kind = self.place_feature_kind.get(output)
            if kind is None:
                continue
            for number, term in enumerate(minimal_dnf(rule.table), start=1):
                used = [
                    (item, value)
                    for item, value in zip(rule.inputs, term, strict=True)
                    if value is not None
                ]
                threshold = any(isinstance(item, Threshold | CountThreshold) for item, _ in used)
                literals = tuple(
                    (item.label, bool(value))
                    for item, value in used
                    if not isinstance(item, Threshold | CountThreshold)
                )
                terms.append(RuleTerm(output, kind, number, literals, threshold))
        return tuple(terms)

    @property
    def place_rule_count(self) -> int:
        """The rules of the place taxonomy (stage d8a); 0 in a world without places."""
        return 0 if self._place_side is None else len(self._place_side.rules.rules)

    # Files -----------------------------------------------------------------------------------

    def meanings_csv(self) -> str:
        """The categories' meaning vectors, as the taxonomy generator writes them to
        ``categories_generative.csv``."""
        frame = result_frames(self._taxonomy)[MEANINGS_TABLE]
        return frame.write_csv(None, float_precision=6, null_value="")

    def identity(self) -> dict[str, Any] | None:
        """The world run's identity for ``config.yaml``, when the world came from a source."""
        if self.source is None:
            return None
        return world_identity(self.source, self.rule_set_id)


def leaf_of(world: World, instance: str) -> str:
    """The leaf category of an instance, or (stage c4b) of a place."""
    if world.is_place(instance):
        return world.place_leaf_of(instance)
    return world.instance_leaf[world.instance_index[instance]]


__all__ = [
    "ENTITY",
    "EVENT_TYPE1_KIND",
    "EVERYPLACE",
    "EXACT",
    "FEATURE_KINDS",
    "LOCAL",
    "NUMERIC_PREFIX",
    "PAIR_PREFIX",
    "PART_KIND",
    "PLACE_CATEGORY_PREFIX",
    "PLACE_EVENT_PREFIX",
    "PLACE_PART_PREFIX",
    "PLACE_PATIENT_CAPACITY_PREFIX",
    "PLACE_PREFIX",
    "PLACE_PROPERTY_PREFIX",
    "PLACE_SCALAR_PREFIX",
    "PROPERTY_KIND",
    "SAME_PREFIX",
    "THING",
    "CategoryInfo",
    "EventTypeInfo",
    "RuleTerm",
    "World",
    "check_run_folder",
    "leaf_of",
    "load_world",
    "world_hash",
    "world_identity",
]


def count_key(label: str, threshold: int) -> str:
    """The restriction key of a count threshold literal (stage d10): ``COUNT.PART.3>=2``, the
    form the fixed test reads, as the taxonomy's :class:`CountThreshold` keys it."""
    return f"{label}>={threshold}"


def _count_key(label: str) -> tuple[str, int] | None:
    """The count label and the threshold of a restriction key made by :func:`count_key`, or
    None for a feature label."""
    if not label.startswith(COUNT_LABEL_PREFIX) or ">=" not in label:
        return None
    count_label, _, threshold = label.partition(">=")
    return count_label, int(threshold)
