"""The world configuration: ``data/world/default.yaml`` and its validation.

A world names a taxonomy configuration and a seed, the fluents, and the event-type settings. The
block ``event_types.unary`` holds the settings of the one-place event types (the taxonomy's old
``features.can`` count and ``rules.overrides.can`` sampling overrides), and ``event_types.binary``
the settings of the two-place event types (the taxonomy's old ``verbs`` block, without its
exposure keys). Both are read against the taxonomy configuration the world names, because the
sampling settings of requirements and constraints start from the taxonomy's ``rules`` block and
the comparison family needs its scalars. Validation follows the taxonomy's conventions: unknown
keys are errors, and every error names the file and the field.
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from semantic_world.taxonomy.config import (
    _MISSING,
    COUNT_TYPE,
    PART_PROPERTY_TYPE,
    SEED_MAX,
    ConfigError,
    InheritanceConfig,
    RuleSampling,
    ScalarsConfig,
    SimilarityBound,
    TaxonomyConfig,
    TreeSettings,
    _describe,
    _list_schedule,
    _Node,
    _read_inheritance,
    _read_open_interval,
    _read_sampling,
    _read_similarity_bound,
    _read_taxonomy,
    _resolved_bound,
    _resolved_inheritance,
)
from semantic_world.taxonomy.config import Config as TaxonomyRunConfig
from semantic_world.taxonomy.config import config_from_mapping as taxonomy_from_mapping
from semantic_world.taxonomy.streams import stream_seed
from semantic_world.world.pair_fluents import PAIR_PREFIX, SYMMETRIES

COORDINATE_PREFIX = "PLACECOORDINATE"
"""The label prefix of the places' coordinates (stage d4), as the place sort declares it."""

ROLES = ("agent", "patient")
REMOVED_BINARY_KEYS = ("projections",)
"""Keys of the old ``verbs`` block that the world does not take: exposure is replaced by views."""
CONSTRAINT_FAMILIES = ("agent", "patient", "cross", "key_lock", "comparison")
EVENT_FEATURE_PREFIX = "EVENTFEAT"
TWO_PLACE_PREFIX = "EVENTTYPE2."
DEFAULT_UNARY_COUNT = 20
DEFAULT_PLACES_CONFIG = "data/taxonomy/places_default.yaml"
"""The default place taxonomy (stage c1 of ``docs/specs/WORLD_PHASE_C.md``): the code's default
follows ``data/world/default.yaml``, as the entity taxonomy's does (WM.E41)."""
PLACES_STREAM = "world:places"
"""The stream whose seed the place taxonomy takes when ``places.taxonomy.seed`` is null."""
PLACE_CONSTRAINT_FAMILIES = CONSTRAINT_FAMILIES
DEFAULT_PLACE_CONSTRAINT_FAMILIES = {"agent": 1, "patient": 1, "cross": 1, "key_lock": 1}
DEFAULT_PLACE_DENSITY = (0.05, 0.5)
"""The density band of a drawn place requirement (WM.67), the code's default since stage c4a
(WM.63): a key written ``null`` turns the band off."""
DEFAULT_HABITAT_STRENGTH = 2.0
"""The weight of an entity's capacities at a place in its initial place (WM.39, WM.67), the
code's default since stage c4a (WM.63)."""
DEFAULT_PAIR_COUNT = 4
"""The pair fluents between entities (WM.41), the code's default since stage c4a (WM.63)."""
DEFAULT_LOCATIONS = 1
"""The location fluents of a world with places (WM.41), the code's default since stage c4a
(WM.63); a world with ``places: null`` has none."""
"""The comparison family is off by default for place event types: an entity's scalar and a
place's scalar are different dimensions (WM.45)."""


@dataclass(frozen=True)
class TaxonomySetting:
    config: str
    """The taxonomy configuration file, as written (relative paths are relative to the current
    directory, as the corpus resolves them)."""
    seed: int | None
    """The taxonomy's seed, or None for the world's seed."""


@dataclass(frozen=True)
class FluentsConfig:
    count: int
    derived_proportion: float
    max_chain_depth: int
    initial_rates: tuple[float, ...]

    @property
    def derived_count(self) -> int:
        return math.floor(self.count * self.derived_proportion + 0.5)

    @property
    def base_count(self) -> int:
        return self.count - self.derived_count

    def resolved(self) -> dict[str, Any]:
        return {
            "count": self.count,
            "derived_proportion": self.derived_proportion,
            "max_chain_depth": self.max_chain_depth,
            "initial_rates": list(self.initial_rates),
        }


DEFAULT_NUMERIC_THRESHOLDS = (0.25, 0.5, 0.75)
"""The fractions of a numeric fluent's range from which a numeric threshold literal's point is
drawn (stage b2): the quarter points by default."""
DEFAULT_PAIR_SHARE = 0.2
"""The share of precondition literals, and of the effects of two-place event types, that are
pair literals or pair effects when the world has pair fluents (stage c2b of
``docs/specs/WORLD_PHASE_C.md``, "Preconditions" and "Effects")."""


@dataclass(frozen=True)
class PreconditionsConfig:
    literals: dict[int, float]
    feature_rate: float
    roles: dict[str, float]
    enabled_share: float
    numeric_share: float = 0.3
    """The share of precondition literals that are numeric threshold literals, when the world
    has numeric fluents (stage b2)."""
    numeric_thresholds: tuple[float, ...] = DEFAULT_NUMERIC_THRESHOLDS
    pair_share: float = DEFAULT_PAIR_SHARE
    """The share of precondition literals that are pair literals, when the world has pair
    fluents (stage c2b)."""
    computed_share: float = 0.1
    """The share of drawn precondition literals replaced by a computed literal (stage d2,
    ``docs/specs/WORLD_PHASE_D.md``, "Computed facts"), from ``world:computed``, after every
    other replacement. The specification's default, 0.1, is the code's since stage d7b (until
    then 0, WM.63's pattern, with the held-apart full configurations carrying 0.1); 0 gives
    the world before the stage."""

    def resolved(self) -> dict[str, Any]:
        return {
            "literals": dict(self.literals),
            "feature_rate": self.feature_rate,
            "roles": dict(self.roles),
            "enabled_share": self.enabled_share,
            "numeric_share": self.numeric_share,
            "numeric_thresholds": list(self.numeric_thresholds),
            "pair_share": self.pair_share,
            "computed_share": self.computed_share,
        }


CONDITION_KINDS = ("feature", "fluent", "numeric", "pair", "direction")
"""The kinds of a condition literal: a static feature, a Boolean fluent, a numeric threshold
(stage b2), or a pair literal (stage c2b, F5)."""
DEFAULT_CONDITION_KINDS = {
    "feature": 0.4,
    "fluent": 0.4,
    "numeric": 0.2,
    "pair": 0.2,
    "direction": 0.2,
}
"""The weights of the kinds of a drawn condition literal. ``direction`` (stage d4) is read by
the carry conditions alone, in a world with adjacency: the move's direction toward the target
(``VIA.PAIRFL.loc.PLACERELATION.ADJACENT``, ``LOWER.S``, or ``HIGHER.S`` of the carrier and the
target), drawn as a replacement from the part ``world:coordinates:carry`` at the kind's share of the
weights, so that with space off every carry condition is drawn as before."""
"""The ``pair`` weight (WM.47) is used only when the world has pair fluents, so a world without
them draws its conditions as before."""


@dataclass(frozen=True)
class EffectsConfig:
    count: dict[int, float]
    feature_rate: float
    roles: dict[str, float]
    conditional_share: float = 0.2
    """The share of effects that get a condition (stage b1)."""
    condition_literals: dict[int, float] = None  # type: ignore[assignment]
    """Weights over the number of literals of a condition."""
    condition_kinds: dict[str, float] = None  # type: ignore[assignment]
    """Weights over the kind of a condition literal, ``feature``, ``fluent``, or ``numeric``
    (Jon's ruling 1 on stage b1): a choice of the generator, not a frequency of the world."""
    numeric_share: float = 0.3
    """The share of effects that are numeric (``+=`` or ``-=``), when the world has numeric
    fluents (stage b2)."""
    numeric_amounts: tuple[float, float] = (0.1, 0.5)
    """The interval a numeric effect's constant is drawn from, uniformly."""
    pair_share: float = DEFAULT_PAIR_SHARE
    """The share of the effects of two-place event types that are pair effects, when the world
    has pair fluents between entities (stage c2b)."""
    computed_share: float = 0.1
    """The share of drawn condition literals replaced by a computed literal (stage d3b, Jon's
    ruling WM.108 on stage d2's question 2), from ``world:computed_conditions``, after the other
    draws of the literal; the counterpart of ``preconditions.computed_share``. The
    specification's default, 0.1, is the code's since stage d7b (0 until then, WM.63's
    pattern); at 0 nothing is drawn from the stream and the world is byte-identical to the
    world before stage d3b."""

    def __post_init__(self) -> None:
        if self.condition_literals is None:
            object.__setattr__(self, "condition_literals", {1: 0.7, 2: 0.3})
        if self.condition_kinds is None:
            object.__setattr__(self, "condition_kinds", dict(DEFAULT_CONDITION_KINDS))

    def resolved(self) -> dict[str, Any]:
        return {
            "count": dict(self.count),
            "feature_rate": self.feature_rate,
            "roles": dict(self.roles),
            "conditional_share": self.conditional_share,
            "condition_literals": dict(self.condition_literals),
            "condition_kinds": dict(self.condition_kinds),
            "numeric_share": self.numeric_share,
            "numeric_amounts": list(self.numeric_amounts),
            "pair_share": self.pair_share,
            "computed_share": self.computed_share,
        }


@dataclass(frozen=True)
class NumericFluentSetting:
    """The per-fluent overrides of ``numeric_fluents.fluents.NUMFL.<n>``."""

    range: tuple[float, float] | None
    initial: dict[str, Any] | None
    drift: float | None
    drift_set: bool
    """Whether the entry gives a drift (a number, or null for none), which replaces the draw."""

    def resolved(self) -> dict[str, Any]:
        data: dict[str, Any] = {}
        if self.range is not None:
            data["range"] = list(self.range)
        if self.initial is not None:
            data["initial"] = dict(self.initial)
        if self.drift_set:
            data["drift"] = self.drift
        return data


@dataclass(frozen=True)
class NumericFluentsConfig:
    """The numeric fluents (stage b2): how many, the default range and initial distribution,
    the drift draw, the weight of a numeric threshold literal in a derived fluent's rule, and the
    per-fluent overrides."""

    count: int
    range: tuple[float, float]
    initial: dict[str, Any]
    drift_share: float
    drift_amounts: tuple[float, float]
    rule_weight: float
    fluents: dict[str, NumericFluentSetting]

    def resolved(self) -> dict[str, Any]:
        return {
            "count": self.count,
            "range": list(self.range),
            "initial": dict(self.initial),
            "drift": {"share": self.drift_share, "amounts": list(self.drift_amounts)},
            "rule_weight": self.rule_weight,
            "fluents": {label: setting.resolved() for label, setting in self.fluents.items()},
        }


PAIR_LITERAL_KINDS = ("pair", "same", "some", "partners", "chain")
"""The kinds of a drawn pair literal (``pair_fluents.literal_kinds``): a pair literal, ``SAME``,
``some``, which covers ``SOME`` and ``SOMEOF`` (WM.52), ``partners`` (stage d4), and ``chain``
(stage d7, WM.156)."""
DRAWN_PAIR_LITERAL_KINDS = ("pair", "same", "some")
"""The kinds the pair literal draw itself picks among; ``partners`` and ``chain`` replace a
drawn literal afterwards, each from a stream part of its own, so that their weights leave the
draw as it was."""
DEFAULT_PAIR_SYMMETRY = {"symmetric": 1.0, "asymmetric": 1.0, "general": 1.0}
DEFAULT_PAIR_INITIAL_RATES = (0.0, 0.05, 0.2)
DEFAULT_PAIR_LITERAL_KINDS = {
    "pair": 0.6,
    "same": 0.1,
    "some": 0.3,
    "partners": 0.05,
    "chain": 0.3,
}
"""The kinds of a drawn pair literal. ``partners`` (stage d4, WM.98) is
``PARTNERS.PAIRFL.loc.PLACERELATION.ADJACENT(agent, patient)``, the two at neighboring places, drawn
only in a world with adjacency, as a replacement of a drawn pair literal from the part
``world:coordinates:partners`` at the kind's share of the weights, so that with space off every pair
literal is drawn as before. ``chain`` (stage d7, Jon's ruling WM.156) is ``CHAIN.PAIRFL.k(x, y)`` on
an acyclic pair fluent between entities (stage d6), a chain of its pairs leading from one
participant to the other: a replacement of a drawn pair literal of a two-place event type, in a
precondition from the part ``world:acyclic:chain`` and in a condition from
``world:acyclic:chain_conditions``, at the kind's share of the weights, drawn only in a world with
an acyclic pair fluent; 0.3 by default since stage d7b (0 until then, so that every world without
the weight drew as before), beside the quota ``chain_rules`` of Jon's ruling WM.163."""


@dataclass(frozen=True)
class PairFluentSetting:
    """The per-fluent overrides of ``pair_fluents.fluents.PAIRFL.<n>``: each given key replaces
    the draw of that part of the profile, or the initial rate; the draws are still made."""

    symmetry: str | None
    functional: bool | None
    initial_rate: float | None
    backward_functional: bool | None = None
    """The backward functional profile (stage d2, WM.80)."""
    acyclic: bool | None = None
    """The acyclic profile (stage d6, WM.81); ignored on a symmetric pair fluent."""

    def resolved(self) -> dict[str, Any]:
        data: dict[str, Any] = {}
        if self.symmetry is not None:
            data["symmetry"] = self.symmetry
        if self.functional is not None:
            data["functional"] = self.functional
        if self.initial_rate is not None:
            data["initial_rate"] = self.initial_rate
        if self.backward_functional is not None:
            data["backward_functional"] = self.backward_functional
        if self.acyclic is not None:
            data["acyclic"] = self.acyclic
        return data


@dataclass(frozen=True)
class LinksConfig:
    """The ``pair_fluents.links`` block (stage d3a of ``docs/specs/WORLD_PHASE_D.md``, "Links
    between pair fluents", WM.82): the probability that a pair fluent between entities is
    scoped (``scope_share``), and the numbers of inclusions and exclusions drawn among the pair
    fluents between entities. The specification's defaults, 0.5, 1, and 1, are the code's since
    stage d7b (0 until then, WM.63's pattern); with all three at 0 nothing is drawn from
    ``world:links`` and the world is byte-identical to the world before stage d3a."""

    scope_share: float = 0.5
    inclusions: int = 1
    exclusions: int = 1

    @property
    def on(self) -> bool:
        return self.scope_share > 0 or self.inclusions > 0 or self.exclusions > 0

    def resolved(self) -> dict[str, Any]:
        return {
            "scope_share": self.scope_share,
            "inclusions": self.inclusions,
            "exclusions": self.exclusions,
        }


@dataclass(frozen=True)
class CarryConfig:
    """The ``pair_fluents.carry`` block (stage d3b of ``docs/specs/WORLD_PHASE_D.md``,
    "Carrying", WM.85): the share of the scoped pair fluents between entities, apart from the
    attachment pair fluent of stage d5, that carry conditionally (``conditional_share``); the
    rest carry never. The specification's default, 0.25, is the code's since stage d7b (0
    until then, WM.63's pattern); at 0 nothing is drawn from ``world:carry`` and the world is
    byte-identical to the world of stage d3a."""

    conditional_share: float = 0.25
    conditional_rules: int = 1
    """The quota of conditional carriers (the stage d7b follow-up, Jon's ruling WM.168): where
    fewer scoped pair fluents between entities than the quota carry conditionally after the
    share draws, that many more candidates (scoped, not symmetric, not the attachment pair
    fluent, no event-file entry) get the mode, drawn uniformly without replacement from the
    part ``world:carry:conditional_rules`` in label order, the carrier as the share's draw
    picks it; nothing where no candidate exists, and the shortfall is recorded only where one
    does. The default is 1 in the tiny and default worlds and in the code."""

    @property
    def on(self) -> bool:
        return self.conditional_share > 0 or self.conditional_rules > 0

    def resolved(self) -> dict[str, Any]:
        return {
            "conditional_share": self.conditional_share,
            "conditional_rules": self.conditional_rules,
        }


@dataclass(frozen=True)
class PairFluentsConfig:
    """The ``pair_fluents`` block (stage c2b of ``docs/specs/WORLD_PHASE_C.md``,
    "Configuration"): how many pair fluents between entities (``count``) and location fluents
    (``locations``, stage c3a; they need places, and take the labels after the pair fluents
    between entities, WM.54), the weights of the symmetries, the functional rate, the
    initial rates, the kinds of drawn pair literal, the quotas ``same_rules`` (stage c3b) and
    ``derived_rules``, the weight of ``SOME`` and ``SOMEOF`` in the other derived rules' pool,
    and the per-fluent overrides. The code's defaults follow ``data/world/default.yaml``
    (WM.E41): ``count`` 0 and ``locations`` 0 until stage c4 (Jon's ruling WM.63), the
    specification's values otherwise."""

    count: int
    locations: int
    symmetry: dict[str, float]
    functional_rate: float
    initial_rates: tuple[float, ...]
    literal_kinds: dict[str, float]
    same_rules: int
    derived_rules: int
    rule_weight: float
    fluents: dict[str, PairFluentSetting]
    backward_functional_rate: float = 0.25
    """The rate at which a drawn pair fluent between entities that is not symmetric is backward
    functional (stage d2, WM.80), from ``world:pair_fluents_d``. The specification's default,
    0.25, as ``functional_rate``, is the code's since stage d7b (0 until then, WM.63's
    pattern)."""
    with_share: float = 1.0
    """The share of the derived fluents' rules one input of which is replaced by a form-2
    computed literal (``SOME.PAIRFL.k.WITH.F``, ``SOMEOF.PAIRFL.k.WITH.F``) of the entity
    itself (stage d2, Jon's ruling WM.109 on the stage's question 3): a second draw from
    ``world:with_rules``, after the effects are drawn, over the pair fluents that can hold
    (WM.110), which leaves every other rule as drawn. The specification's default, 1.0, is the
    code's since stage d7b (0 until then)."""
    links: LinksConfig = LinksConfig()
    """The links between pair fluents (stage d3a, WM.82): see :class:`LinksConfig`."""
    carry: CarryConfig = CarryConfig()
    """The carry modes of the scoped pair fluents (stage d3b, WM.85): see :class:`CarryConfig`."""
    adjacent_rules: int = 1
    """The quota of two-place event types that require
    ``PARTNERS.PAIRFL.loc.PLACERELATION.ADJACENT(agent, patient)``, the two at neighboring places
    (stage d4, WM.98), drawn as ``same_rules`` is from the part
    ``world:coordinates:adjacent_rules``; nothing without ``places.space``. The specification's
    default is 1, the tiny world's 0."""
    acyclic_share: float = 0.5
    """The share of the asymmetric and general pair fluents between entities that are acyclic
    (stage d6, WM.81, ``docs/specs/WORLD_PHASE_D.md``, "Chains"): one draw per pair fluent
    between entities that is not symmetric, from ``world:acyclic``, the last of the phase (d)
    streams. An acyclic pair fluent has its chain fact ``CHAIN.PAIRFL.k``, and every add on it
    gains the compiled literal ``NOT CHAIN.PAIRFL.k(second, first)`` (origin ``acyclic``). A
    carrying pair fluent is acyclic whatever the share. The specification's default, 0.5
    (Jon's ruling WM.157), is the code's since stage d7b (0 until then, WM.63's pattern)."""
    chain_rules: int = 1
    """The quota of two-place event types whose precondition must hold a chain literal
    ``CHAIN.PAIRFL.k(x, y)`` on an acyclic pair fluent between entities (stage d7b, Jon's
    ruling WM.163), drawn as ``same_rules`` and ``adjacent_rules`` are, from the part
    ``world:acyclic:chain_rules``, and kept through the redraws of never-legal event types;
    nothing, and a recorded shortfall, in a world without an acyclic pair fluent between
    entities. The specification's default is 1."""

    @property
    def labels(self) -> tuple[str, ...]:
        """The labels of the pair fluents between entities."""
        return tuple(f"{PAIR_PREFIX}.{i}" for i in range(1, self.count + 1))

    @property
    def location_labels(self) -> tuple[str, ...]:
        """The labels of the location fluents (stage c3a): after the pair fluents between
        entities, ``PAIRFL.<count+1>`` and on (WM.54)."""
        return tuple(
            f"{PAIR_PREFIX}.{i}" for i in range(self.count + 1, self.count + self.locations + 1)
        )

    def resolved(self) -> dict[str, Any]:
        return {
            "count": self.count,
            "locations": self.locations,
            "symmetry": dict(self.symmetry),
            "functional_rate": self.functional_rate,
            "initial_rates": list(self.initial_rates),
            "literal_kinds": dict(self.literal_kinds),
            "same_rules": self.same_rules,
            "derived_rules": self.derived_rules,
            "rule_weight": self.rule_weight,
            "fluents": {label: setting.resolved() for label, setting in self.fluents.items()},
            "backward_functional_rate": self.backward_functional_rate,
            "with_share": self.with_share,
            "links": self.links.resolved(),
            "acyclic_share": self.acyclic_share,
            "carry": self.carry.resolved(),
            "adjacent_rules": self.adjacent_rules,
            "chain_rules": self.chain_rules,
        }


REACHABILITY_LEVELS = ("symbol", "individual")


@dataclass(frozen=True)
class AnalysisConfig:
    """The ``analysis`` block (stage d2, ``docs/specs/WORLD_PHASE_D.md``, "The reachability
    analysis"): the level of the reachability analysis, by symbol (the default) or by
    individual, which also writes ``derived/reachability_individual.csv``."""

    reachability: str = "symbol"

    @property
    def by_individual(self) -> bool:
        return self.reachability == "individual"

    def resolved(self) -> dict[str, Any]:
        return {"reachability": self.reachability}


@dataclass(frozen=True)
class UnaryConfig:
    """The one-place event types: how many, and the sampling settings of their requirements
    (the taxonomy's ``rules`` settings with the ``event_types.unary.rules`` overrides)."""

    count: int
    rules: RuleSampling

    @property
    def labels(self) -> tuple[str, ...]:
        return tuple(f"EVENTTYPE1.{i}" for i in range(1, self.count + 1))

    def resolved(self) -> dict[str, Any]:
        return {"count": self.count, "rules": self.rules.resolved()}


@dataclass(frozen=True)
class ComparisonConfig:
    window_probability: float
    cross_dimension_probability: float
    margin_quantiles: tuple[float, float]


@dataclass(frozen=True)
class DensityConfig:
    """The leaf-pair density range of every two-place event type, and how many tries the
    generator spends bringing an event type or a constraint into range. A density of 0 or 1 (a
    requirement that holds for no leaf pair, or for every leaf pair) is always outside the range,
    so the default ``[0, 1]`` redraws only those (REL.15 under "A principle for defaults")."""

    min: float
    max: float
    max_tries: int

    def inside(self, value: float) -> bool:
        return self.min <= value <= self.max and 0.0 < value < 1.0

    def distance(self, value: float) -> float:
        """0 inside the range; the distance to the range outside it, and at least ``1e-9`` for
        a degenerate density."""
        if self.inside(value):
            return 0.0
        if value <= 0.0:
            return max(self.min - value, 1e-9)
        if value >= 1.0:
            return max(value - self.max, 1e-9)
        return self.min - value if value < self.min else value - self.max

    def resolved(self) -> dict[str, Any]:
        return {"min": self.min, "max": self.max, "max_tries": self.max_tries}


@dataclass(frozen=True)
class BinaryConfig:
    """Two-place event types: the event-type features, the event-type tree, and the constraint
    families (Part B of ``docs/specs/TAXONOMY_RELATIONS.md``, with "verb" read as "event type")."""

    feature_count: int
    expected_true: float
    taxonomy: TaxonomyConfig
    similarity_bound: SimilarityBound | None
    inheritance: InheritanceConfig
    own_constraint: bool
    constraint_families: dict[str, float]
    key_lock_pairs: dict[int, float]
    comparison: ComparisonConfig
    rules: RuleSampling
    """The rule-complexity settings for constraints: the taxonomy's ``rules`` settings with the
    ``event_types.binary.rules`` overrides applied."""
    sampled_true: int
    sampled_false: int
    max_exact_pairs: int
    density: DensityConfig | None
    """The event-type density range; None turns the check off."""
    constraint_min_density: float | None
    """The smallest leaf-pair density allowed for any single constraint; None turns it off."""

    @property
    def density_tries(self) -> int:
        return self.density.max_tries if self.density is not None else 200

    @property
    def base_rate(self) -> float | None:
        """The base rate shared by the event-type features, or None without features."""
        return self.expected_true / self.feature_count if self.feature_count else None

    @property
    def feature_labels(self) -> tuple[str, ...]:
        return tuple(f"{EVENT_FEATURE_PREFIX}.{i}" for i in range(1, self.feature_count + 1))

    def tree_settings(self) -> TreeSettings:
        return TreeSettings(
            self.taxonomy, self.inheritance, self.similarity_bound, None, TWO_PLACE_PREFIX
        )

    def resolved(self) -> dict[str, Any]:
        return {
            "features": {"count": self.feature_count, "expected_true": self.expected_true},
            "taxonomy": {
                "superordinates": self.taxonomy.superordinates,
                "depth": self.taxonomy.depth,
                "branching": _list_schedule([r.resolved() for r in self.taxonomy.branching]),
            },
            "superordinates": {"similarity_bound": _resolved_bound(self.similarity_bound)},
            "inheritance": _resolved_inheritance(self.inheritance),
            "own_constraint": self.own_constraint,
            "constraint_families": dict(self.constraint_families),
            "key_lock_pairs": dict(self.key_lock_pairs),
            "comparison": {
                "window_probability": self.comparison.window_probability,
                "cross_dimension_probability": self.comparison.cross_dimension_probability,
                "margin_quantiles": list(self.comparison.margin_quantiles),
            },
            "rules": self.rules.resolved(),
            "pairs": {
                "sampled_true": self.sampled_true,
                "sampled_false": self.sampled_false,
                "max_exact_pairs": self.max_exact_pairs,
            },
            "density": None if self.density is None else self.density.resolved(),
            "constraint_min_density": self.constraint_min_density,
        }


SPACE_DIMENSIONS = (2, 3)
DISTANCE_CONNECT = "connect"
DEFAULT_SPACE = {
    "dimensions": 3,
    "distance": DISTANCE_CONNECT,
    "category_spread": 1.0,
    "place_spread": 0.25,
}
"""The specification's ``places.space`` (stage d4, WM.83, WM.98): the values a ``space`` block
takes for the keys it leaves out, and the code's default since stage d7b when the key is
absent (until then no block, WM.63's pattern). ``space: null`` turns the places in space off:
the world has no coordinates and nothing is drawn from ``world:coordinates``."""


@dataclass(frozen=True)
class SpaceConfig:
    """The ``places.space`` block (stage d4 of ``docs/specs/WORLD_PHASE_D.md``, "Places in
    space"): the coordinates' dimensions (2: east-west and north-south; 3: height too), the
    adjacency distance (``connect``: the smallest distance at which the adjacency graph of the
    world's places is connected, WM.98; or a fixed number), the spread of a superordinate's
    mean about the origin (halved at each level below), and the spread of a place about its
    leaf category's mean."""

    dimensions: int = 3
    distance: str | float = DISTANCE_CONNECT
    category_spread: float = 1.0
    place_spread: float = 0.25

    @property
    def connect(self) -> bool:
        return self.distance == DISTANCE_CONNECT

    @property
    def coordinate_labels(self) -> tuple[str, ...]:
        return tuple(f"{COORDINATE_PREFIX}.{i}" for i in range(1, self.dimensions + 1))

    @property
    def height(self) -> str | None:
        """The height coordinate (``PLACECOORDINATE.3``), or None with two dimensions."""
        return f"{COORDINATE_PREFIX}.3" if self.dimensions == 3 else None

    def resolved(self) -> dict[str, Any]:
        return {
            "dimensions": self.dimensions,
            "distance": self.distance,
            "category_spread": self.category_spread,
            "place_spread": self.place_spread,
        }


@dataclass(frozen=True)
class PlacesConfig:
    """The ``places`` block (stage c1): the place taxonomy, the habitat strength that stage
    c3 uses, and (stage d4) the places' coordinates and adjacency, or None without them."""

    taxonomy: TaxonomySetting
    habitat_strength: float
    taxonomy_run: TaxonomyRunConfig
    """The validated place taxonomy configuration, with its seed resolved."""
    space: SpaceConfig | None = None
    """The coordinates and the adjacency (stage d4); None gives the world without them."""

    @property
    def seed(self) -> int:
        return self.taxonomy_run.seed

    def resolved(self) -> dict[str, Any]:
        return {
            "taxonomy": {
                "config": self.taxonomy.config,
                "seed": self.taxonomy.seed,
                "resolved": self.taxonomy_run.resolved(),
            },
            "habitat_strength": self.habitat_strength,
            "space": None if self.space is None else self.space.resolved(),
        }


@dataclass(frozen=True)
class PlaceEventTypesConfig:
    """The ``place_event_types`` block (stage c1): how many, the move share that stage c3b uses,
    the number of constraints of a requirement, the constraint families, the rule settings of
    the constraints (the taxonomy's ``rules`` settings with the overrides applied), and the
    density band of the requirements (Jon's ruling WM.67 of the stage c3b follow-up)."""

    count: int
    move_share: float
    constraints: dict[int, float]
    constraint_families: dict[str, float]
    rules: RuleSampling
    density: tuple[float, float] | None = None
    """``[low, high]``: a drawn requirement that holds for a share of the world's bindings (an
    entity and a place) outside the band is drawn again, as a degenerate one is; None turns the
    band off, and then only a degenerate requirement is drawn again. The code's default is
    ``DEFAULT_PLACE_DENSITY`` since stage c4a (WM.63, WM.67); the key written ``null`` is the
    band off."""
    adjacent_share: float = 1.0
    """The share of moves that need the target next to the mover's place (stage d4, WM.83):
    the compiled literal ``VIA.PAIRFL.loc.PLACERELATION.ADJACENT(agent, patient)``, drawn from
    ``world:coordinates``; nothing without ``places.space``."""
    vertical_share: float = 0.25
    """The share of moves that need the target higher or lower than the mover's place on a
    place scalar (stage d4, WM.83): ``VIA.PAIRFL.loc.LOWER.S(agent, patient)`` (up) or
    ``HIGHER.S`` (down), with equal chance, ``S`` uniformly among height and the ordinary place
    scalars; nothing without ``places.space``."""
    vertical_rules: int = 1
    """The quota of drawn moves that must go up or down (stage d4 follow-up, Jon's ruling
    WM.131): after the share draws, that many moves without a vertical literal get one, drawn
    uniformly without replacement from the part ``world:coordinates:vertical_rules``, where the
    world has moves and a scalar to climb; the shortfall is recorded. The code's default is 1
    since stage d7b (0 until then, with the full worlds at 1, WM.63's pattern); nothing without
    ``places.space``."""
    act_rules: int = 1
    """The quota of acts among the drawn place event types (the stage d7b follow-up, Jon's
    ruling WM.173): where fewer place event types than the quota are acts after the kind draws
    (the event file's acts counted), that many drawn moves have their dynamics drawn again as
    acts, chosen uniformly without replacement from the part ``world:place_dynamics:act_rules``
    in label order and drawn from the same part; the shortfall is recorded when fewer drawn
    moves exist. The default is 1 in the tiny and default worlds and in the code; nothing is
    drawn without location fluents."""

    @property
    def labels(self) -> tuple[str, ...]:
        return tuple(f"PLACEEVENTTYPE.{i}" for i in range(1, self.count + 1))

    def density_ok(self, value: float) -> bool:
        """Whether a requirement's density keeps it: not degenerate (0 or 1), and inside the
        band when one is set."""
        if not 0.0 < value < 1.0:
            return False
        return self.density is None or self.density[0] <= value <= self.density[1]

    def resolved(self) -> dict[str, Any]:
        return {
            "count": self.count,
            "move_share": self.move_share,
            "constraints": dict(self.constraints),
            "constraint_families": dict(self.constraint_families),
            "rules": self.rules.resolved(),
            "density": None if self.density is None else list(self.density),
            "adjacent_share": self.adjacent_share,
            "vertical_share": self.vertical_share,
            "vertical_rules": self.vertical_rules,
            "act_rules": self.act_rules,
        }


@dataclass(frozen=True)
class EventTypesConfig:
    unary: UnaryConfig
    binary: BinaryConfig | None
    """The two-place event types; None means none."""
    preconditions: PreconditionsConfig
    effects: EffectsConfig
    event_file: str | None

    def resolved(self) -> dict[str, Any]:
        return {
            "unary": self.unary.resolved(),
            "binary": None if self.binary is None else self.binary.resolved(),
            "preconditions": self.preconditions.resolved(),
            "effects": self.effects.resolved(),
            "event_file": self.event_file,
        }


DEFAULT_ATTACHMENT_RATE = 0.6
"""The initial rate of the drawn attachment pair fluent (``parts.attachment_rate``, the stage
d7b follow-up, Jon's ruling WM.168), in place of the rate the pair fluent drew: chosen by
measurement over seeds 1 to 5 of the default world (the stage d7 proposal file, "Stage d7b
follow-up") so that components ride along in the statistics episodes at every seed whose moves
let them. Carried changes occurred at one seed at the drawn rates (about 0.05), at two at 0.2,
at three at 0.5, at four at 0.6 and at 0.75, and at all five at 1.0, where every entity is a
component and seed 3, whose moves are legal in a quarter of a percent of its events, carries
once in 1,000 episodes; 0.6 is the smallest measured rate at which every seed whose moves are
legal more often carries."""
DEFAULT_PART_REQUIREMENT_WEIGHT = 0.1
"""The default weight of a part property, and of a count, in the requirement draws of the
world's event types (Jon's ruling WM.138): lower than the taxonomy's weight of 1 for any
feature, chosen by measurement over seeds 1 to 20 of the default full world so that about a
quarter of its requirements read a part (``docs/proposals/2026-12-24-world-stage-d5-decisions.md``,
"The part weights")."""


@dataclass(frozen=True)
class PartsConfig:
    """The ``parts`` block of a world configuration (stage d5 of ``docs/specs/WORLD_PHASE_D.md``,
    "Parts", WM.88): the quota of event types whose requirement reads a part property or a
    count threshold, drawn from ``world:part_quota``, and the weights of the part properties and
    the counts in the requirement draws (WM.138). The quota's specification default, 2, is the
    code's since stage d7b in a world whose taxonomy has rich kinds of part, and 0 in one
    without (until stage d7b 0 everywhere, WM.63's pattern). The quota needs a taxonomy with
    rich kinds of part; without them it is an error when positive. The weights are the base of the
    ``input_type_weights`` of ``event_types.unary.rules``, ``event_types.binary.rules``, and
    ``place_event_types.rules``, whose own ``part_property`` and ``count`` entries override
    them; the taxonomy's rules keep the taxonomy's weights. Without rich kinds nothing reads
    them. Stage d5b adds the attachment and arrangement quotas (WM.84, WM.99), drawn from parts
    of ``world:part_quota``: ``attachment`` (0 or 1) makes one pair fluent between entities the
    attachment pair fluent, with an event type that attaches and one that detaches;
    ``arrangement_rules`` derived fluents read a form-2 literal on it (the arrangement facts),
    and ``arrangement_preconditions`` event types read an arrangement fact in their
    precondition. The specification's defaults, 1 each, are the code's since stage d7b in a
    world with a pair fluent between entities and a location fluent (the attachment needs
    both), and 0 in one without (until stage d7b 0 everywhere)."""

    requirement_rules: int = 0
    requirement_weights: dict[str, float] = dataclasses.field(
        default_factory=lambda: {
            PART_PROPERTY_TYPE: DEFAULT_PART_REQUIREMENT_WEIGHT,
            COUNT_TYPE: DEFAULT_PART_REQUIREMENT_WEIGHT,
        }
    )
    attachment: int = 0
    arrangement_rules: int = 0
    arrangement_preconditions: int = 0
    attachment_rate: float | None = None
    """The initial rate of the drawn attachment pair fluent (the stage d7b follow-up, Jon's
    ruling WM.168), in place of the rate it drew from ``pair_fluents.initial_rates``, so that
    enough components start attached for the hosts' moves to carry them; ``null`` keeps the
    drawn rate. An event file's attachment pair fluent keeps the file's rate. The code's
    default is ``DEFAULT_ATTACHMENT_RATE`` in a world with the attachment quota."""

    def resolved(self) -> dict[str, Any]:
        return {
            "requirement_rules": self.requirement_rules,
            "requirement_weights": dict(self.requirement_weights),
            "attachment": self.attachment,
            "arrangement_rules": self.arrangement_rules,
            "arrangement_preconditions": self.arrangement_preconditions,
            "attachment_rate": self.attachment_rate,
        }

    @property
    def arrangement_on(self) -> bool:
        """Whether an arrangement quota is positive."""
        return self.arrangement_rules > 0 or self.arrangement_preconditions > 0

    def sampling_base(self, sampling: RuleSampling) -> RuleSampling:
        """The taxonomy's rule sampling with the part weights of this block in place of the
        taxonomy's: the base a requirement sampling block of the world is read against."""
        weights = dict(sampling.input_type_weights)
        weights.update(self.requirement_weights)
        return dataclasses.replace(sampling, input_type_weights=weights)


@dataclass(frozen=True)
class Config:
    """A validated world configuration."""

    name: str
    seed: int
    taxonomy: TaxonomySetting
    fluents: FluentsConfig
    event_types: EventTypesConfig
    source: str
    taxonomy_run: TaxonomyRunConfig
    numeric_fluents: NumericFluentsConfig = None  # type: ignore[assignment]
    """The numeric fluents (stage b2); the code's defaults when the file has no block."""
    places: PlacesConfig | None = None
    """The places (stage c1); None turns them off. ``config_from_mapping`` gives a mapping
    without a ``places`` key the default place taxonomy."""
    place_event_types: PlaceEventTypesConfig | None = None
    """The place event types; None exactly when the world has no places."""
    pair_fluents: PairFluentsConfig = None  # type: ignore[assignment]
    """The pair fluents (stage c2b); the code's defaults (no pair fluent) when the file has no
    block."""
    analysis: AnalysisConfig = AnalysisConfig()
    """The analyses' settings (stage d2): the reachability level."""
    parts: PartsConfig = PartsConfig()
    """The parts block (stage d5): the quota ``requirement_rules``."""

    def __post_init__(self) -> None:
        if self.numeric_fluents is None:
            object.__setattr__(
                self,
                "numeric_fluents",
                _read_numeric_fluents(_Node("<default>", "numeric_fluents", {})),
            )
        if self.pair_fluents is None:
            object.__setattr__(
                self,
                "pair_fluents",
                _read_pair_fluents(
                    _Node("<default>", "pair_fluents", {}), self.fluents, self.places is not None
                ),
            )

    """The validated taxonomy configuration the world generates from."""

    @property
    def taxonomy_seed(self) -> int:
        return self.seed if self.taxonomy.seed is None else self.taxonomy.seed

    def event_file_path(self) -> Path | None:
        """The event file, resolved relative to the configuration file's folder."""
        if self.event_types.event_file is None:
            return None
        path = Path(self.event_types.event_file)
        if path.is_absolute():
            return path
        source = Path(self.source)
        base = source.parent if source.suffix else Path.cwd()
        return base / path

    def taxonomy_config(self) -> TaxonomyRunConfig:
        """The validated taxonomy configuration the world generates from."""
        return self.taxonomy_run

    def resolved(self) -> dict[str, Any]:
        """The configuration as a plain mapping, with the resolved taxonomy configuration under
        ``taxonomy.resolved``. The mapping loads back to an equal configuration."""
        return {
            "name": self.name,
            "seed": self.seed,
            "taxonomy": {
                "config": self.taxonomy.config,
                "seed": self.taxonomy.seed,
                "resolved": self.taxonomy_run.resolved(),
            },
            "fluents": self.fluents.resolved(),
            "numeric_fluents": self.numeric_fluents.resolved(),
            "event_types": self.event_types.resolved(),
            "places": None if self.places is None else self.places.resolved(),
            "place_event_types": (
                None if self.place_event_types is None else self.place_event_types.resolved()
            ),
            "pair_fluents": self.pair_fluents.resolved(),
            "analysis": self.analysis.resolved(),
            "parts": self.parts.resolved(),
        }


def _taxonomy_mapping(source: str, setting: TaxonomySetting, seed: int) -> dict[str, Any]:
    """The taxonomy configuration file as a mapping, with the world's seed for the taxonomy and
    without a run's provenance."""
    path = Path(setting.config)
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as error:
        raise ConfigError(
            source, "taxonomy.config", f"cannot read {path}: {error.strerror}"
        ) from error
    try:
        data = yaml.safe_load(text) or {}
    except yaml.YAMLError as error:
        raise ConfigError(str(path), "<file>", f"invalid YAML: {error}") from error
    if not isinstance(data, dict):
        raise ConfigError(str(path), "<root>", f"expected a mapping, found {_describe(data)}")
    data = dict(data)
    data["seed"] = seed
    data.pop("provenance", None)
    return data


# ---------------------------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------------------------


def _read_taxonomy_setting(node: _Node) -> TaxonomySetting:
    path = node.string("config", "data/taxonomy/relations.yaml")
    seed = (
        node.int("seed", None, min=0, max=SEED_MAX) if node.data.get("seed") is not None else None
    )
    node.seen.add("seed")
    node.get("resolved", None, nullable=True)  # written by a run's config.yaml; ignored
    node.finish()
    return TaxonomySetting(path, seed)


def _read_fluents(node: _Node) -> FluentsConfig:
    count = node.int("count", 8, min=0)
    proportion = node.probability("derived_proportion", 0.25)
    depth = node.int("max_chain_depth", 1, min=0)
    rates = node.get("initial_rates", [0.0, 0.2, 0.8, 1.0])
    if not isinstance(rates, list) or not rates:
        raise node.error("initial_rates", f"expected a non-empty list, found {_describe(rates)}")
    checked = tuple(float(node.check_number("initial_rates", r, min=0, max=1)) for r in rates)
    node.finish()
    config = FluentsConfig(count, proportion, depth, checked)
    if config.derived_count and depth == 0:
        raise node.error("max_chain_depth", "must be at least 1 when some fluent is derived")
    if config.derived_count and config.base_count == 0:
        raise node.error("derived_proportion", "every fluent would be derived; none would be base")
    return config


def _read_pair(node: _Node, key: str, default: list[float]) -> tuple[float, float]:
    """A pair ``[low, high]`` of numbers with ``low < high``."""
    value = node.get(key, default)
    if not isinstance(value, list) or len(value) != 2:
        raise node.error(key, f"expected a pair [low, high], found {_describe(value)}")
    low = float(node.check_number(key, value[0]))
    high = float(node.check_number(key, value[1]))
    if not low < high:
        raise node.error(key, f"expected low < high, found {value!r}")
    return (low, high)


def _read_initial(node: _Node, key: str, default: dict[str, Any] | None) -> dict[str, Any] | None:
    """An initial distribution of a numeric fluent: ``{kind: uniform}``, ``{kind: fixed, value}``,
    or ``{kind: beta, mean, concentration}``, as a validated plain mapping."""
    value = node.get(key, default, nullable=default is None)
    if value is None:
        return None
    if isinstance(value, str):
        value = {"kind": value}
    if not isinstance(value, dict):
        raise node.error(key, f"expected a mapping with a kind, found {_describe(value)}")
    inner = _Node(node.source, node.field(key), value)
    kind = inner.choice("kind", "uniform", ("uniform", "fixed", "beta"))
    result: dict[str, Any] = {"kind": kind}
    if kind == "fixed":
        result["value"] = float(inner.number("value", _MISSING))
    elif kind == "beta":
        result["mean"] = float(inner.number("mean", _MISSING))
        result["concentration"] = float(inner.number("concentration", 2.0, min=0))
        if result["concentration"] <= 0:
            raise inner.error("concentration", "must be above 0")
    inner.finish()
    return result


def _check_initial_in_range(
    node: _Node, key: str, initial: dict[str, Any], low: float, high: float
) -> None:
    for field in ("value", "mean"):
        if field in initial and not low <= initial[field] <= high:
            raise node.error(
                f"{key}.{field}",
                f"must be inside the range [{low}, {high}], found {initial[field]}",
            )
    if initial.get("kind") == "beta" and initial["mean"] in (low, high):
        raise node.error(f"{key}.mean", "a beta distribution's mean is strictly inside the range")


def _read_numeric_fluents(node: _Node) -> NumericFluentsConfig:
    count = node.int("count", 2, min=0)
    default_range = _read_pair(node, "range", [0.0, 1.0])
    initial = _read_initial(node, "initial", {"kind": "uniform"})
    assert initial is not None
    _check_initial_in_range(node, "initial", initial, *default_range)
    drift = node.mapping("drift")
    share = drift.probability("share", 0.5)
    amounts = _read_pair(drift, "amounts", [-0.1, 0.1])
    drift.finish()
    rule_weight = float(node.number("rule_weight", 21.0, min=0))
    fluents: dict[str, NumericFluentSetting] = {}
    entries = node.mapping("fluents")
    for label in list(entries.data):
        prefix, _, number = str(label).partition(".")
        if prefix != "NUMFL" or not number.isdigit() or not 1 <= int(number) <= count:
            raise entries.error(label, f"expected a numeric fluent label NUMFL.1 to NUMFL.{count}")
        entry = entries.mapping(label)
        fluent_range = (
            _read_pair(entry, "range", None) if entry.data.get("range") is not None else None
        )
        entry.seen.add("range")
        fluent_initial = _read_initial(entry, "initial", None)
        drift_set = "drift" in entry.data
        fluent_drift = entry.number("drift", None, nullable=True) if drift_set else None
        entry.finish()
        low, high = fluent_range or default_range
        _check_initial_in_range(entry, "initial", fluent_initial or initial, low, high)
        fluents[str(label)] = NumericFluentSetting(
            fluent_range,
            fluent_initial,
            None if fluent_drift is None else float(fluent_drift),
            drift_set,
        )
    entries.finish()
    node.finish()
    return NumericFluentsConfig(count, default_range, initial, share, amounts, rule_weight, fluents)


def _read_pair_fluents(
    node: _Node, fluents: FluentsConfig, has_places: bool = True
) -> PairFluentsConfig:
    """The ``pair_fluents`` block (stage c2b). ``locations`` (stage c3a) is the number of
    location fluents, which need places: it must be 0 with ``places: null``, and its default is
    then 0; since stage c4a the code's defaults are the specification's, ``count`` 4 and
    ``locations`` 1 (WM.63). The overrides name pair fluents ``PAIRFL.1`` to ``PAIRFL.<count>``,
    the pair fluents between entities (a location fluent's profile is fixed)."""
    count = node.int("count", DEFAULT_PAIR_COUNT, min=0)
    locations = node.int("locations", DEFAULT_LOCATIONS if has_places else 0, min=0)
    if locations != 0 and not has_places:
        raise node.error(
            "locations",
            "location fluents need places; the world has places: null, so locations must be 0",
        )
    symmetry = node.weights("symmetry", dict(DEFAULT_PAIR_SYMMETRY), allowed=SYMMETRIES)
    functional_rate = node.probability("functional_rate", 0.25)
    rates = node.get("initial_rates", list(DEFAULT_PAIR_INITIAL_RATES))
    if not isinstance(rates, list) or not rates:
        raise node.error("initial_rates", f"expected a non-empty list, found {_describe(rates)}")
    initial_rates = tuple(float(node.check_number("initial_rates", r, min=0, max=1)) for r in rates)
    literal_kinds = node.weights(
        "literal_kinds", dict(DEFAULT_PAIR_LITERAL_KINDS), allowed=PAIR_LITERAL_KINDS
    )
    same_rules = node.int("same_rules", 2, min=0)
    derived_rules = node.int("derived_rules", 1, min=0)
    rule_weight = float(node.number("rule_weight", 1.0, min=0))
    backward_functional_rate = node.probability("backward_functional_rate", 0.25)
    with_share = node.probability("with_share", 1.0)
    links_node = node.mapping("links")
    links = LinksConfig(
        links_node.probability("scope_share", 0.5),
        links_node.int("inclusions", 1, min=0),
        links_node.int("exclusions", 1, min=0),
    )
    links_node.finish()
    carry_node = node.mapping("carry")
    carry = CarryConfig(
        carry_node.probability("conditional_share", 0.25),
        carry_node.int("conditional_rules", 1, min=0),
    )
    carry_node.finish()
    adjacent_rules = node.int("adjacent_rules", 1, min=0)
    acyclic_share = node.probability("acyclic_share", 0.5)
    chain_rules = node.int("chain_rules", 1, min=0)
    overrides: dict[str, PairFluentSetting] = {}
    entries = node.mapping("fluents")
    for label in list(entries.data):
        prefix, _, number = str(label).partition(".")
        if prefix != PAIR_PREFIX or not number.isdigit() or not 1 <= int(number) <= count:
            raise entries.error(
                label, f"expected a pair fluent label {PAIR_PREFIX}.1 to {PAIR_PREFIX}.{count}"
            )
        entry = entries.mapping(label)
        setting_symmetry = (
            entry.choice("symmetry", None, SYMMETRIES) if "symmetry" in entry.data else None
        )
        functional = entry.bool("functional", None) if "functional" in entry.data else None
        rate = (
            float(entry.probability("initial_rate", None)) if "initial_rate" in entry.data else None
        )
        backward = (
            entry.bool("backward_functional", None) if "backward_functional" in entry.data else None
        )
        acyclic = entry.bool("acyclic", None) if "acyclic" in entry.data else None
        entry.finish()
        overrides[str(label)] = PairFluentSetting(
            setting_symmetry, functional, rate, backward, acyclic
        )
    entries.finish()
    node.finish()
    # The quota applies to the first derived_rules derived fluents; a world with fewer derived
    # fluents (fluents.count 0, say, the off setting of the fluents) applies it to all of them,
    # so that the quota is a setting of the pair fluents and never a constraint on the fluents.
    return PairFluentsConfig(
        count,
        locations,
        symmetry,
        functional_rate,
        initial_rates,
        literal_kinds,
        same_rules,
        derived_rules,
        rule_weight,
        dict(sorted(overrides.items(), key=lambda item: int(item[0].split(".")[1]))),
        backward_functional_rate,
        with_share,
        links,
        carry,
        adjacent_rules,
        acyclic_share,
        chain_rules,
    )


def _read_analysis(node: _Node) -> AnalysisConfig:
    level = node.choice("reachability", "symbol", REACHABILITY_LEVELS)
    node.finish()
    return AnalysisConfig(level)


def _read_parts(
    node: _Node, taxonomy_run: TaxonomyRunConfig, pair_fluents: PairFluentsConfig
) -> PartsConfig:
    """The ``parts`` block (stage d5): the quota ``requirement_rules``, which needs rich kinds
    of part in the taxonomy, and the part weights ``requirement_weights`` of the requirement
    draws (WM.138); the attachment and arrangement quotas of stage d5b. Since stage d7b the
    defaults are the specification's where the world can take them: ``requirement_rules`` 2
    with rich kinds of part in the taxonomy, ``attachment`` 1 with a pair fluent between
    entities and a location fluent, and the arrangement quotas 1 with the attachment; 0
    otherwise, as every world before the stage had them."""
    quota = node.int("requirement_rules", 2 if taxonomy_run.parts.on else 0, min=0)
    weights = _read_part_weights(node)
    attachment_default = 1 if pair_fluents.count >= 1 and pair_fluents.locations >= 1 else 0
    attachment = node.int("attachment", attachment_default, min=0, max=1)
    arrangement_rules = node.int("arrangement_rules", 1 if attachment > 0 else 0, min=0)
    arrangement_preconditions = node.int(
        "arrangement_preconditions", 1 if attachment > 0 else 0, min=0
    )
    attachment_rate = node.probability(
        "attachment_rate", DEFAULT_ATTACHMENT_RATE if attachment > 0 else None, nullable=True
    )
    node.finish()
    if quota > 0 and not taxonomy_run.parts.on:
        raise node.error(
            "requirement_rules",
            f"is {quota}, but the taxonomy configuration has no rich kind of part "
            f"(parts.rich_kinds); the quota needs part properties or counts to read",
        )
    if quota > 0 and all(w == 0 for w in weights.values()):
        raise node.error(
            "requirement_weights",
            f"are both 0, so no requirement can read a part, but requirement_rules is {quota}",
        )
    return PartsConfig(
        quota, weights, attachment, arrangement_rules, arrangement_preconditions, attachment_rate
    )


def _check_parts_against_pairs(
    root: _Node, parts: PartsConfig, pair_fluents: PairFluentsConfig, has_event_file: bool
) -> None:
    """The attachment quota (stage d5b) needs a pair fluent between entities and a location
    fluent to scope it to; the arrangement quotas need an attachment pair fluent, from the
    quota or from an event file (which the generator checks, since the file is read later)."""
    node = _Node(root.source, root.field("parts"), root.get("parts", {}) or {})
    if parts.attachment > 0 and pair_fluents.count < 1:
        raise node.error(
            "attachment",
            f"is {parts.attachment}, but pair_fluents.count is 0; the attachment pair fluent "
            f"is one of the pair fluents between entities",
        )
    if parts.attachment > 0 and pair_fluents.locations < 1:
        raise node.error(
            "attachment",
            f"is {parts.attachment}, but pair_fluents.locations is 0; the attachment pair "
            f"fluent is scoped to a location fluent and carried by the moves",
        )
    if parts.arrangement_on and parts.attachment == 0 and not has_event_file:
        key = "arrangement_rules" if parts.arrangement_rules > 0 else "arrangement_preconditions"
        raise node.error(
            key,
            "is positive, but parts.attachment is 0 and no event file could mark an "
            "attachment pair fluent; the arrangement facts read the attachment pair fluent",
        )


def _read_part_weights(node: _Node) -> dict[str, float]:
    """``requirement_weights`` (WM.138): the weights ``part_property`` and ``count``,
    non-negative, each the code's default when absent; both may be 0, which keeps every
    requirement from reading a part."""
    key = "requirement_weights"
    allowed = (PART_PROPERTY_TYPE, COUNT_TYPE)
    value = node.get(key, {})
    if not isinstance(value, dict):
        raise node.error(key, f"expected a mapping of weights, found {_describe(value)}")
    inner = _Node(node.source, node.field(key), value)
    for name in value:
        if name not in allowed:
            raise inner.error(name, f"unknown key; valid keys are: {', '.join(allowed)}")
    default = DEFAULT_PART_REQUIREMENT_WEIGHT
    return {
        name: float(inner.check_number(name, value.get(name, default), min=0)) for name in allowed
    }


def _read_roles(node: _Node, key: str, default: dict[str, float]) -> dict[str, float]:
    return node.weights(key, default, allowed=ROLES)


def _count_weights(node: _Node, key: str, default: dict[int, float]) -> dict[int, float]:
    """Weights over counts: a mapping from non-negative integers to non-negative weights, at
    least one positive, returned in count order."""
    value = node.get(key, default)
    if not isinstance(value, dict) or not value:
        raise node.error(key, f"expected a mapping of weights, found {_describe(value)}")
    result: dict[int, float] = {}
    for count, weight in value.items():
        if not isinstance(count, int) or isinstance(count, bool) or count < 0:
            raise node.error(key, f"keys must be non-negative integers, found {count!r}")
        result[count] = float(node.check_number(f"{key}.{count}", weight, min=0))
    if all(w == 0 for w in result.values()):
        raise node.error(key, "at least one weight must be positive")
    return {k: result[k] for k in sorted(result)}


def _read_preconditions(node: _Node) -> PreconditionsConfig:
    literals = _count_weights(node, "literals", {0: 0.3, 1: 0.5, 2: 0.2})
    rate = node.probability("feature_rate", 0.3)
    roles = _read_roles(node, "roles", {"agent": 0.5, "patient": 0.5})
    enabled = node.probability("enabled_share", 0.7)
    numeric_share = node.probability("numeric_share", 0.3)
    thresholds = node.get("numeric_thresholds", list(DEFAULT_NUMERIC_THRESHOLDS))
    if not isinstance(thresholds, list) or not thresholds:
        raise node.error(
            "numeric_thresholds",
            f"expected a non-empty list of fractions, found {_describe(thresholds)}",
        )
    points = tuple(float(node.check_number("numeric_thresholds", v)) for v in thresholds)
    if any(not 0.0 < v < 1.0 for v in points):
        raise node.error("numeric_thresholds", "every fraction is strictly between 0 and 1")
    pair_share = node.probability("pair_share", DEFAULT_PAIR_SHARE)
    computed_share = node.probability("computed_share", 0.1)
    node.finish()
    return PreconditionsConfig(
        literals, rate, roles, enabled, numeric_share, points, pair_share, computed_share
    )


def _read_effects(node: _Node) -> EffectsConfig:
    count = _count_weights(node, "count", {1: 0.7, 2: 0.3})
    rate = node.probability("feature_rate", 0.5)
    roles = _read_roles(node, "roles", {"agent": 0.4, "patient": 0.6})
    conditional_share = node.probability("conditional_share", 0.2)
    condition_literals = _count_weights(node, "condition_literals", {1: 0.7, 2: 0.3})
    if 0 in condition_literals and condition_literals[0] > 0:
        raise node.error("condition_literals", "a condition has at least one literal")
    condition_kinds = node.weights(
        "condition_kinds", dict(DEFAULT_CONDITION_KINDS), allowed=CONDITION_KINDS
    )
    numeric_share = node.probability("numeric_share", 0.3)
    amounts = _read_pair(node, "numeric_amounts", [0.1, 0.5])
    if amounts[0] < 0:
        raise node.error("numeric_amounts", "the constants of numeric effects are positive")
    pair_share = node.probability("pair_share", DEFAULT_PAIR_SHARE)
    computed_share = node.probability("computed_share", 0.1)
    node.finish()
    return EffectsConfig(
        count,
        rate,
        roles,
        conditional_share,
        condition_literals,
        condition_kinds,
        numeric_share,
        amounts,
        pair_share,
        computed_share,
    )


def _read_unary(node: _Node, taxonomy: TaxonomyRunConfig, parts: PartsConfig) -> UnaryConfig:
    count = node.int("count", DEFAULT_UNARY_COUNT, min=0)
    rules_node = node.mapping("rules")
    sampling = _read_sampling(rules_node, parts.sampling_base(taxonomy.rules.sampling))
    rules_node.finish()
    node.finish()
    if count:
        _check_requirement_pool(rules_node, sampling, taxonomy)
    return UnaryConfig(count, sampling)


def _check_requirement_pool(
    node: _Node, sampling: RuleSampling, taxonomy: TaxonomyRunConfig
) -> None:
    """The largest arity with nonzero weight must fit the pool of a one-place requirement:
    every PROPERTY and PART feature of the types with positive weight, and the scalars."""
    types = sampling.input_types
    pool = sum(taxonomy.features.count(t) for t in types)
    what = "PROPERTY or PART features"
    if taxonomy.scalars.count and sampling.scalar_weight > 0:
        pool += taxonomy.scalars.count
        what += f" plus {taxonomy.scalars.count} scalar threshold literals"
    if sampling.max_arity > pool:
        raise node.error(
            "arity",
            f"the largest arity with nonzero weight is {sampling.max_arity}, but a one-place "
            f"requirement can read at most {pool} {what}",
        )


def _read_binary(
    root: _Node, taxonomy: TaxonomyRunConfig, parts: PartsConfig
) -> BinaryConfig | None:
    value = root.get("binary", {}, nullable=True)
    if value is None:
        return None
    if not isinstance(value, dict):
        raise root.error("binary", f"expected a mapping or null, found {_describe(value)}")
    node = _Node(root.source, root.field("binary"), value)
    for key in REMOVED_BINARY_KEYS:
        if key in value:
            raise node.error(
                key,
                "exposure is removed from the world (REL.16): views choose the columns a model "
                "sees; drop this key",
            )
    scalars: ScalarsConfig = taxonomy.scalars
    features = node.mapping("features")
    count = features.int("count", 12, min=0)
    expected_true = features.number("expected_true", 3, min=0)
    features.finish()
    if count and expected_true > count:
        raise features.error(
            "expected_true",
            f"must be at most the number of event-type features ({count}), found {expected_true}",
        )
    shape = _read_taxonomy(node.mapping("taxonomy"), defaults=(3, 2, [2, 3]))
    similarity_bound = _read_similarity_bound(node.mapping("superordinates"), default_on=False)
    inheritance = _read_inheritance(
        node.mapping("inheritance"), shape.depth, defaults=(0.4, 0.4, 0.9)
    )
    own_constraint = node.bool("own_constraint", True)
    families = node.weights(
        "constraint_families",
        {"agent": 1, "patient": 1, "cross": 1, "key_lock": 1, "comparison": 1},
        allowed=CONSTRAINT_FAMILIES,
    )
    usable = [f for f, w in families.items() if w > 0 and (f != "comparison" or scalars.count > 0)]
    if not usable:
        raise node.error(
            "constraint_families",
            "no constraint family with positive weight can be used: the comparison family needs "
            "scalars.count above 0 in the taxonomy configuration",
        )
    key_lock_pairs = node.weights("key_lock_pairs", {1: 0.5, 2: 0.3, 3: 0.2}, int_keys=True)
    comparison_node = node.mapping("comparison")
    comparison = ComparisonConfig(
        comparison_node.probability("window_probability", 0.3),
        comparison_node.probability("cross_dimension_probability", 0.2),
        _read_open_interval(comparison_node, "margin_quantiles", [0.1, 0.9]),
    )
    comparison_node.finish()
    rules_node = node.mapping("rules")
    constraint_rules = _read_sampling(rules_node, parts.sampling_base(taxonomy.rules.sampling))
    rules_node.finish()
    pairs = node.mapping("pairs")
    sampled_true = pairs.int("sampled_true", 1000, min=0)
    sampled_false = pairs.int("sampled_false", 1000, min=0)
    max_exact_pairs = pairs.int("max_exact_pairs", 50_000_000, min=1)
    pairs.finish()
    density_node = node.mapping("density", nullable=True)
    density = None
    if density_node is not None:
        low = density_node.probability("min", 0.0)
        high = density_node.probability("max", 1.0)
        tries = density_node.int("max_tries", 200, min=1)
        density_node.finish()
        if low > high:
            raise density_node.error("min", f"min {low} exceeds max {high}")
        density = DensityConfig(low, high, tries)
    constraint_min_density = node.probability("constraint_min_density", None, nullable=True)
    node.finish()
    return BinaryConfig(
        feature_count=count,
        expected_true=expected_true,
        taxonomy=shape,
        similarity_bound=similarity_bound,
        inheritance=inheritance,
        own_constraint=own_constraint,
        constraint_families=families,
        key_lock_pairs=key_lock_pairs,
        comparison=comparison,
        rules=constraint_rules,
        sampled_true=sampled_true,
        sampled_false=sampled_false,
        max_exact_pairs=max_exact_pairs,
        density=density,
        constraint_min_density=constraint_min_density,
    )


def _read_places(root: _Node, source: str, master_seed: int) -> PlacesConfig | None:
    """The ``places`` block: the default place taxonomy when absent, None when null."""
    value = root.get("places", {}, nullable=True)
    if value is None:
        return None
    if not isinstance(value, dict):
        raise root.error("places", f"expected a mapping or null, found {_describe(value)}")
    node = _Node(root.source, root.field("places"), value)
    setting_node = node.mapping("taxonomy")
    path = setting_node.string("config", DEFAULT_PLACES_CONFIG)
    seed = (
        setting_node.int("seed", None, min=0, max=SEED_MAX)
        if setting_node.data.get("seed") is not None
        else None
    )
    setting_node.seen.add("seed")
    setting_node.get("resolved", None, nullable=True)  # written by a run's config.yaml; ignored
    setting_node.finish()
    strength = float(node.number("habitat_strength", DEFAULT_HABITAT_STRENGTH, min=0))
    space = _read_space(node)
    node.finish()
    setting = TaxonomySetting(path, seed)
    # The seed of the stream world:places, as the taxonomy takes it (its low 64 bits), when the
    # setting gives none, so that the place taxonomy never repeats the entities' draws.
    place_seed = stream_seed(master_seed, PLACES_STREAM) % (SEED_MAX + 1) if seed is None else seed
    run = taxonomy_from_mapping(
        _taxonomy_mapping(source, setting, place_seed), source=setting.config
    )
    if run.labels.kind != "place":
        raise node.error(
            "taxonomy.config",
            f"{path} must set labels.kind: place; a place taxonomy writes the place labels",
        )
    return PlacesConfig(setting, strength, run, space)


_ABSENT = object()
"""The marker of an absent ``places.space`` key, which takes ``DEFAULT_SPACE`` (stage d7b);
``_MISSING`` would make the key required."""


def _read_space(node: _Node) -> SpaceConfig | None:
    """The ``places.space`` block (stage d4): ``DEFAULT_SPACE`` when absent (the code's default
    since stage d7b; until then None, WM.63's pattern), None when null; a mapping takes
    ``DEFAULT_SPACE`` for the keys it leaves out, so that ``space: {}`` is the specification's
    default space."""
    value = node.get("space", _ABSENT, nullable=True)
    if value is _ABSENT:
        value = {}
    if value is None:
        return None
    if not isinstance(value, dict):
        raise node.error("space", f"expected a mapping or null, found {_describe(value)}")
    space = _Node(node.source, node.field("space"), value)
    dimensions = space.int("dimensions", DEFAULT_SPACE["dimensions"], min=2, max=3)
    distance_value = space.get("distance", DEFAULT_SPACE["distance"])
    distance: str | float
    if distance_value == DISTANCE_CONNECT:
        distance = DISTANCE_CONNECT
    elif isinstance(distance_value, (int, float)) and not isinstance(distance_value, bool):
        distance = float(space.check_number("distance", distance_value, min=0))
        if distance <= 0:
            raise space.error("distance", "a fixed distance is positive")
    else:
        found = _describe(distance_value)
        raise space.error(
            "distance", f"expected {DISTANCE_CONNECT!r} or a positive number, found {found}"
        )
    category_spread = float(
        space.number("category_spread", DEFAULT_SPACE["category_spread"], min=0)
    )
    place_spread = float(space.number("place_spread", DEFAULT_SPACE["place_spread"], min=0))
    space.finish()
    return SpaceConfig(dimensions, distance, category_spread, place_spread)


def _read_place_event_types(
    root: _Node, places: PlacesConfig | None, taxonomy: TaxonomyRunConfig, parts: PartsConfig
) -> PlaceEventTypesConfig | None:
    """The ``place_event_types`` block: the defaults when absent and the world has places; an
    error when given without places."""
    value = root.get("place_event_types", {}, nullable=True)
    if places is None:
        if value not in ({}, None):
            raise root.error(
                "place_event_types",
                "needs places; the world has places: null, so leave this block out or null",
            )
        return None
    if value is None:
        value = {"count": 0}
    if not isinstance(value, dict):
        raise root.error(
            "place_event_types", f"expected a mapping or null, found {_describe(value)}"
        )
    node = _Node(root.source, root.field("place_event_types"), value)
    count = node.int("count", 4, min=0)
    move_share = node.probability("move_share", 0.5)
    constraints = _count_weights(node, "constraints", {1: 0.6, 2: 0.4})
    if 0 in constraints and constraints[0] > 0:
        raise node.error("constraints", "a requirement has at least one constraint")
    families = node.weights(
        "constraint_families",
        dict(DEFAULT_PLACE_CONSTRAINT_FAMILIES),
        allowed=PLACE_CONSTRAINT_FAMILIES,
    )
    place_scalars = places.taxonomy_run.scalars.count
    usable = [
        f
        for f, w in families.items()
        if w > 0 and (f != "comparison" or (taxonomy.scalars.count > 0 and place_scalars > 0))
    ]
    if count and not usable:
        raise node.error(
            "constraint_families",
            "no constraint family with positive weight can be used: the comparison family needs "
            "scalars in both the entity and the place taxonomy",
        )
    rules_node = node.mapping("rules")
    sampling = _read_sampling(rules_node, parts.sampling_base(taxonomy.rules.sampling))
    rules_node.finish()
    band = node.get("density", list(DEFAULT_PLACE_DENSITY), nullable=True)
    if band is not None:
        if not isinstance(band, list) or len(band) != 2:
            raise node.error(
                "density", f"expected a pair [low, high] or null, found {_describe(band)}"
            )
        low = float(node.check_number("density", band[0], min=0, max=1))
        high = float(node.check_number("density", band[1], min=0, max=1))
        if low > high:
            raise node.error("density", f"low {low} exceeds high {high}")
        band = (low, high)
    adjacent_share = node.probability("adjacent_share", 1.0)
    vertical_share = node.probability("vertical_share", 0.25)
    vertical_rules = node.int("vertical_rules", 1, min=0)
    act_rules = node.int("act_rules", 1, min=0)
    node.finish()
    return PlaceEventTypesConfig(
        count,
        move_share,
        constraints,
        families,
        sampling,
        band,
        adjacent_share,
        vertical_share,
        vertical_rules,
        act_rules,
    )


def _read_event_types(
    node: _Node, taxonomy: TaxonomyRunConfig, parts: PartsConfig
) -> EventTypesConfig:
    unary = _read_unary(node.mapping("unary"), taxonomy, parts)
    binary = _read_binary(node, taxonomy, parts)
    preconditions = _read_preconditions(node.mapping("preconditions"))
    effects = _read_effects(node.mapping("effects"))
    event_file = node.string("event_file", None, nullable=True)
    node.finish()
    return EventTypesConfig(unary, binary, preconditions, effects, event_file)


def config_from_mapping(data: Any, *, source: str = "<mapping>", seed: int | None = None) -> Config:
    """Build a world configuration from a parsed mapping. ``seed`` overrides the file's."""
    if data is None:
        data = {}
    root = _Node(source, "", data)
    name = root.string("name", "default")
    master_seed = root.int("seed", 1, min=0, max=SEED_MAX)
    if seed is not None:
        master_seed = root.check_int("seed", seed, min=0, max=SEED_MAX)
    prov = root.get("provenance", None, nullable=True)
    if prov is not None and not isinstance(prov, dict):
        raise root.error("provenance", f"expected a mapping, found {_describe(prov)}")
    taxonomy = _read_taxonomy_setting(root.mapping("taxonomy"))
    taxonomy_seed = master_seed if taxonomy.seed is None else taxonomy.seed
    taxonomy_run = taxonomy_from_mapping(
        _taxonomy_mapping(source, taxonomy, taxonomy_seed), source=taxonomy.config
    )
    fluents = _read_fluents(root.mapping("fluents"))
    numeric = _read_numeric_fluents(root.mapping("numeric_fluents"))
    places = _read_places(root, source, master_seed)
    pair_fluents = _read_pair_fluents(root.mapping("pair_fluents"), fluents, places is not None)
    # the parts block is read before the event types, whose requirement samplings take the
    # part weights of WM.138 as their base, and after the pair fluents, whose count and
    # locations decide the attachment quota's default (stage d7b)
    parts = _read_parts(root.mapping("parts"), taxonomy_run, pair_fluents)
    event_types = _read_event_types(root.mapping("event_types"), taxonomy_run, parts)
    place_event_types = _read_place_event_types(root, places, taxonomy_run, parts)
    _check_parts_against_pairs(root, parts, pair_fluents, event_types.event_file is not None)
    analysis = _read_analysis(root.mapping("analysis"))
    root.finish()
    return Config(
        name,
        master_seed,
        taxonomy,
        fluents,
        event_types,
        source,
        taxonomy_run,
        numeric,
        places,
        place_event_types,
        pair_fluents,
        analysis,
        parts,
    )


def load_config(path: str | Path, *, seed: int | None = None) -> Config:
    """Load, validate, and resolve a world configuration file."""
    path = Path(path)
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as error:
        raise ConfigError(str(path), "<file>", f"cannot read the file: {error.strerror}") from error
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as error:
        raise ConfigError(str(path), "<file>", f"invalid YAML: {error}") from error
    return config_from_mapping(data, source=str(path), seed=seed)
