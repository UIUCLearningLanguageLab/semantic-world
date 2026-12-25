"""Configuration for the taxonomy generator.

This module loads the YAML configuration described in ``docs/specs/TAXONOMY_GENERATOR.md``,
fills in every default, validates every field, resolves the depth schedules to per-level
values, and writes the fully resolved configuration back out as YAML.

Unknown keys are errors. Every error is a :class:`ConfigError` whose message names the source
file and the dotted field path, for example ``data/taxonomy/x.yaml: features.is.count: ...``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

SEED_MAX = 2**64 - 1

FEATURE_TYPES = ("property", "part")
"""The binary feature types: ``property`` makes ``PROPERTY.<n>`` features and ``part`` makes
``PART.<n>`` features. Both have free and determined features. The type names followed the
labels in stage a6 of ``docs/specs/WORLD_AND_LANGUAGE.md`` (they were ``is`` and ``has``;
``RENAMED_TYPES`` maps the old names to the new ones). CAN features left the taxonomy in stage
a5b: they are the one-place event types of the world package (``event_types.unary``)."""
FREE_FEATURE_TYPES = FEATURE_TYPES
LABEL_PREFIX = {"property": "PROPERTY", "part": "PART"}
"""The label prefix of each feature type."""
SCALAR_PREFIX = "SCALARDIM"
CATEGORY_PREFIX = "CATEGORY."
INSTANCE_PREFIX = "INSTANCE."
LABEL_KINDS = ("entity", "place")
"""``labels.kind`` (stage c1 of ``docs/specs/WORLD_PHASE_C.md``): ``entity``, the labels above,
or ``place``, the labels of a place taxonomy (``PLACECATEGORY``, ``PLACE``, ``ISA.PLACECATEGORY``,
``PLACEPROPERTY``, ``PLACEPART``, ``PLACESCALARDIM``). Nothing but the labels changes with the
kind."""
MOVED_KEYS = {
    "features.can": "event_types.unary",
    "rules.overrides.can": "event_types.unary.rules",
    "verbs": "event_types.binary",
}
"""Taxonomy keys that moved to the world configuration (``data/world/default.yaml``)."""
RENAMED_TYPES = {"is": "property", "has": "part"}
"""The old type names (keys of ``features``, ``rules.input_type_weights``, and ``rules.overrides``,
values of ``applies_to`` and of the ``type`` column), each with its new name."""
RENAMED_VALUES = {"is_has": "property_part"}
"""Old configuration values that named the types, each with its new form."""
INPUT_TYPES = ("property", "part", "part_property", "count", "scalar")
"""The kinds of input a rule may read, as the keys of ``rules.input_type_weights``: the two
binary feature types, the part property features and the count thresholds of stage d5 of
``docs/specs/WORLD_PHASE_D.md`` (WM.88: ``part_property`` and ``count``, default 1), and the
scalar threshold literals."""
PART_PROPERTY_TYPE = "part_property"
"""The feature type of a part property of a rich kind of part, ``PART.<n>.PARTPROPERTY.<m>``
(stage d5, WM.87): a feature of the whole, false when the whole lacks the part."""
COUNT_TYPE = "count"
"""The type of a count of a rich kind of part, ``COUNT.PART.<n>`` (WM.89): an integer static
feature of the whole, 0 without the part, read by rules at thresholds ``>= k``."""
PART_PROPERTY_PREFIX = "PARTPROPERTY"
COUNT_PREFIX = "COUNT"
OPERATORS = ("AND", "OR", "XOR")
SHJ_TYPES = ("I", "II", "III", "IV", "V", "VI")
ARITY_3_FAMILIES = SHJ_TYPES + ("compositional",)
SIMILARITY_METRICS = ("phi", "cosine", "jaccard")
SIMILARITY_SCOPES = ("free", "property_part", "all")
SIMILARITY_FEATURE_SETS = ("non_isa", "all")
RULE_SOURCES = ("automatic", "file")
SCHEDULE_KINDS = ("linear", "exponential", "list")


class ConfigError(ValueError):
    """A configuration error. The message names the source file and the field."""

    def __init__(self, source: str, field: str, message: str) -> None:
        self.source = source
        self.field = field
        self.message = message
        super().__init__(f"{source}: {field}: {message}")


# ---------------------------------------------------------------------------------------------
# Configuration types
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Labels:
    """The label prefixes a run writes, by ``labels.kind``: ``CATEGORY``, ``INSTANCE``,
    ``PROPERTY``, ``PART``, and ``SCALARDIM`` for entities (the default), and ``PLACECATEGORY``,
    ``PLACE``, ``PLACEPROPERTY``, ``PLACEPART``, and ``PLACESCALARDIM`` for places. The ISA
    labels follow the category labels (``ISA.PLACECATEGORY.1``)."""

    kind: str
    category: str
    instance: str
    property: str
    part: str
    scalar: str

    @classmethod
    def for_kind(cls, kind: str) -> Labels:
        if kind == "entity":
            return cls("entity", "CATEGORY", "INSTANCE", "PROPERTY", "PART", SCALAR_PREFIX)
        if kind == "place":
            return cls(
                "place", "PLACECATEGORY", "PLACE", "PLACEPROPERTY", "PLACEPART", "PLACESCALARDIM"
            )
        raise ValueError(f"unknown label kind {kind!r}; the kinds are {', '.join(LABEL_KINDS)}")

    def feature_prefix(self, feature_type: str) -> str:
        """The label prefix of a binary feature type (``property`` or ``part``)."""
        if feature_type == "property":
            return self.property
        if feature_type == "part":
            return self.part
        raise ValueError(f"{feature_type!r} is not a binary feature type")

    def resolved(self) -> dict[str, Any]:
        return {"kind": self.kind}


ENTITY_LABELS = Labels.for_kind("entity")


@dataclass(frozen=True)
class Range:
    """An inclusive integer range ``[min, max]``. A fixed number is the range ``[n, n]``."""

    min: int
    max: int

    @property
    def fixed(self) -> bool:
        return self.min == self.max

    def resolved(self) -> int | list[int]:
        """The range in configuration form: a number when fixed, else ``[min, max]``."""
        return self.min if self.fixed else [self.min, self.max]


@dataclass(frozen=True)
class FreeFeatureTypeConfig:
    """The settings of one feature type: ``features.is`` (PROPERTY features) and
    ``features.has`` (PART features)."""

    count: int
    proportion_determined: float
    expected_true_free: float

    @property
    def determined_count(self) -> int:
        """``proportion_determined × count``, rounded half up."""
        return _round_half_up(self.proportion_determined * self.count)

    @property
    def free_count(self) -> int:
        return self.count - self.determined_count


@dataclass(frozen=True)
class FeaturesConfig:
    property: FreeFeatureTypeConfig
    part: FreeFeatureTypeConfig
    base_rate_override: float | None
    base_rate_heterogeneity: float | None

    def free_type(self, feature_type: str) -> FreeFeatureTypeConfig:
        if feature_type == "property":
            return self.property
        if feature_type == "part":
            return self.part
        raise ValueError(f"{feature_type!r} is not a free feature type")

    def count(self, feature_type: str) -> int:
        return self.free_type(feature_type).count

    def determined_count(self, feature_type: str) -> int:
        return self.free_type(feature_type).determined_count

    def free_count(self, feature_type: str) -> int:
        return self.free_type(feature_type).free_count

    def base_rate(self, feature_type: str) -> float | None:
        """The base rate shared by the free features of a type (the Beta mean when
        heterogeneity is on), or ``None`` when the type has no free features."""
        free = self.free_count(feature_type)
        if free == 0:
            return None
        if self.base_rate_override is not None:
            return self.base_rate_override
        return self.free_type(feature_type).expected_true_free / free


@dataclass(frozen=True)
class RuleSampling:
    """The complexity parameters that automatic rule sampling draws from."""

    arity: dict[int, float]
    operator_mix: dict[str, float]
    negation_probability: float
    arity_3_families: dict[str, float]
    nesting_depth: dict[int, float]
    input_type_weights: dict[str, float]

    @property
    def max_arity(self) -> int:
        return max(arity for arity, weight in self.arity.items() if weight > 0)

    @property
    def input_types(self) -> tuple[str, ...]:
        """The binary input feature types with nonzero weight, in ``(is, has)`` order."""
        return tuple(t for t in FREE_FEATURE_TYPES if self.input_type_weights[t] > 0)

    @property
    def scalar_weight(self) -> float:
        """The weight of scalar threshold literals in the input pool (no effect without scalars)."""
        return self.input_type_weights.get("scalar", 1.0)

    @property
    def part_property_weight(self) -> float:
        """The weight of part property features in the input pool (stage d5; no effect without
        rich kinds of part)."""
        return self.input_type_weights.get(PART_PROPERTY_TYPE, 1.0)

    @property
    def count_weight(self) -> float:
        """The weight of count thresholds in the input pool (stage d5; no effect without rich
        kinds of part, or with one count value)."""
        return self.input_type_weights.get(COUNT_TYPE, 1.0)

    def resolved(self) -> dict[str, Any]:
        return {
            "arity": dict(self.arity),
            "operator_mix": dict(self.operator_mix),
            "negation_probability": self.negation_probability,
            "arity_3_families": dict(self.arity_3_families),
            "nesting_depth": dict(self.nesting_depth),
            "input_type_weights": dict(self.input_type_weights),
        }


@dataclass(frozen=True)
class RulesConfig:
    source: str
    file: str | None
    max_chain_depth: int
    sampling: RuleSampling
    overrides: dict[str, RuleSampling]
    allow_duplicate_rules: bool
    variance_bound: tuple[float, float] | None

    def sampling_for(self, output_type: str) -> RuleSampling:
        """The effective sampling settings for rules whose output has the given type. A part
        property's rule (stage d5) takes the settings of every type, with no override."""
        if output_type == PART_PROPERTY_TYPE:
            return self.sampling
        if output_type not in FEATURE_TYPES:
            raise ValueError(f"{output_type!r} is not a feature type")
        return self.overrides.get(output_type, self.sampling)


@dataclass(frozen=True)
class TaxonomyConfig:
    superordinates: int
    depth: int
    branching: tuple[Range, ...]
    """The branching range at each level from 1 to ``depth - 1``."""


@dataclass(frozen=True)
class SimilarityBound:
    metric: str
    scope: str
    min: float | None
    max: float | None
    max_tries: int
    local_search: bool


@dataclass(frozen=True)
class InheritanceConfig:
    proportion_defining: tuple[float, ...]
    proportion_characteristic: tuple[float, ...]
    characteristic_probability: tuple[float, ...]
    """Each schedule resolved to one value per level, from level 1 to ``depth``."""
    require_distinct_leaves: bool
    distinct_max_tries: int


@dataclass(frozen=True)
class InstancesConfig:
    per_leaf: Range
    characteristic_probability: float


@dataclass(frozen=True)
class AnalysisConfig:
    similarity_metric: str
    similarity_features: str
    max_pairs: int


@dataclass(frozen=True)
class ScalarsConfig:
    """Scalar dimensions (``docs/specs/TAXONOMY_RELATIONS.md``, Part A)."""

    count: int
    drift: tuple[float, ...]
    """The standard deviation of a child's change from its parent, for parent levels 1 to
    ``depth - 1``."""
    instance_drift: float
    threshold_quantiles: tuple[float, float]
    thermometer_bins: int

    @property
    def labels(self) -> tuple[str, ...]:
        return tuple(f"{SCALAR_PREFIX}.{i}" for i in range(1, self.count + 1))

    def fixed_below(self, level: int) -> bool:
        """Whether a scalar is fixed for the members of a category at ``level``: every drift
        below that level, including the instance drift, is 0."""
        return all(d == 0 for d in self.drift[level - 1 :]) and self.instance_drift == 0

    @property
    def model_std(self) -> float:
        """The standard deviation of the model distribution of an instance's scalar value: a
        standard normal at the superordinate plus every drift down to the instances."""
        return math.sqrt(1.0 + sum(d * d for d in self.drift) + self.instance_drift**2)


@dataclass(frozen=True)
class PartsConfig:
    """The parts block (stage d5 of ``docs/specs/WORLD_PHASE_D.md``, "Parts"): the rich kinds
    of part, the shared part properties, the share of their combinations that rules determine,
    the typical counts, and the exception rate. With ``rich_kinds`` 0 (the code's default) the
    run draws nothing from the part streams and is byte-identical to the run before stage d5."""

    rich_kinds: int
    """How many ``PART.<n>`` features are rich: have part properties and a count (WM.86)."""
    properties: int
    """The shared part properties ``PARTPROPERTY.1`` to ``PARTPROPERTY.<properties>`` (WM.87)."""
    proportion_determined: float
    """The share of the combinations ``PART.<n>.PARTPROPERTY.<m>`` that rules determine."""
    counts: tuple[int, ...]
    """The typical counts a category draws from, with equal weights (WM.89)."""
    count_exception_rate: float
    """The rate at which an entity with the part has one fewer than its category's typical
    count, never below 1."""

    @property
    def on(self) -> bool:
        return self.rich_kinds > 0 and self.properties > 0

    @property
    def combinations(self) -> int:
        return self.rich_kinds * self.properties

    @property
    def thresholds(self) -> tuple[int, ...]:
        """The thresholds ``k`` of the count literals ``COUNT.PART.<n> >= k``: every count value
        above the smallest, so that each literal can be true and false. One count value makes
        no literal."""
        return tuple(sorted(set(self.counts)))[1:]

    def resolved(self) -> dict[str, Any]:
        return {
            "rich_kinds": self.rich_kinds,
            "properties": self.properties,
            "proportion_determined": self.proportion_determined,
            "counts": list(self.counts),
            "count_exception_rate": self.count_exception_rate,
        }


DEFAULT_PARTS = PartsConfig(0, 4, 0.25, (1, 2, 4), 0.05)
"""The code's defaults: no rich kind of part, so that every configuration without a ``parts``
block runs as before; the default world's figures (10 rich kinds of 40, WM.86) live in its
taxonomy configuration."""


@dataclass(frozen=True)
class TreeSettings:
    """What the tree builder needs: the shape, the inheritance schedules, the superordinate
    bound, the scalar settings (None for a tree without scalars), the label prefix, and (stage
    d5) the parts settings, None for a tree without rich kinds of part."""

    taxonomy: TaxonomyConfig
    inheritance: InheritanceConfig
    similarity_bound: SimilarityBound | None
    scalars: ScalarsConfig | None
    prefix: str
    parts: PartsConfig | None = None


@dataclass(frozen=True)
class Config:
    """A fully validated and resolved run configuration."""

    name: str
    seed: int
    features: FeaturesConfig
    rules: RulesConfig
    taxonomy: TaxonomyConfig
    similarity_bound: SimilarityBound | None
    inheritance: InheritanceConfig
    instances: InstancesConfig
    analysis: AnalysisConfig
    scalars: ScalarsConfig
    source: str
    """Where the configuration came from: the file path, or a label for an in-memory mapping."""
    labels: Labels = ENTITY_LABELS
    """The label prefixes the run writes (``labels.kind``, stage c1)."""
    parts: PartsConfig = DEFAULT_PARTS
    """The parts block (stage d5): rich kinds of part, part properties, and counts."""

    def tree_settings(self) -> TreeSettings:
        return TreeSettings(
            self.taxonomy,
            self.inheritance,
            self.similarity_bound,
            self.scalars,
            self.labels.category + ".",
            self.parts if self.parts.on else None,
        )

    def rule_file_path(self) -> Path | None:
        """The rule file, resolved relative to the configuration file's folder."""
        if self.rules.file is None:
            return None
        path = Path(self.rules.file)
        if path.is_absolute():
            return path
        source = Path(self.source)
        base = source.parent if source.suffix else Path.cwd()
        return base / path

    def resolved(self) -> dict[str, Any]:
        """The fully resolved configuration as a plain mapping.

        Every default is filled in and every schedule is written in its ``list`` form with one
        value per level. The mapping loads back through :func:`config_from_mapping` to an equal
        configuration.
        """
        features = self.features
        rules = self.rules
        return {
            "name": self.name,
            "seed": self.seed,
            "labels": self.labels.resolved(),
            "features": {
                "property": _resolved_free_type(features.property),
                "part": _resolved_free_type(features.part),
                "base_rate_override": features.base_rate_override,
                "base_rate_heterogeneity": features.base_rate_heterogeneity,
            },
            "rules": {
                "source": rules.source,
                "file": rules.file,
                "max_chain_depth": rules.max_chain_depth,
                **rules.sampling.resolved(),
                "overrides": {t: s.resolved() for t, s in rules.overrides.items()},
                "allow_duplicate_rules": rules.allow_duplicate_rules,
                "variance_bound": (
                    None if rules.variance_bound is None else list(rules.variance_bound)
                ),
            },
            "taxonomy": {
                "superordinates": self.taxonomy.superordinates,
                "depth": self.taxonomy.depth,
                "branching": _list_schedule([r.resolved() for r in self.taxonomy.branching]),
            },
            "superordinates": {"similarity_bound": _resolved_bound(self.similarity_bound)},
            "inheritance": _resolved_inheritance(self.inheritance),
            "instances": {
                "per_leaf": self.instances.per_leaf.resolved(),
                "characteristic_probability": self.instances.characteristic_probability,
            },
            "analysis": {
                "similarity_metric": self.analysis.similarity_metric,
                "similarity_features": self.analysis.similarity_features,
                "max_pairs": self.analysis.max_pairs,
            },
            "scalars": {
                "count": self.scalars.count,
                "drift": _list_schedule(self.scalars.drift),
                "instance_drift": self.scalars.instance_drift,
                "threshold_quantiles": list(self.scalars.threshold_quantiles),
                "thermometer_bins": self.scalars.thermometer_bins,
            },
            "parts": self.parts.resolved(),
        }

    def to_yaml(self) -> str:
        """The resolved configuration as YAML text, in the order of the specification."""
        return yaml.safe_dump(self.resolved(), sort_keys=False, default_flow_style=None)


def _resolved_free_type(cfg: FreeFeatureTypeConfig) -> dict[str, Any]:
    return {
        "count": cfg.count,
        "proportion_determined": cfg.proportion_determined,
        "expected_true_free": cfg.expected_true_free,
    }


def _list_schedule(values) -> dict[str, Any]:
    return {"schedule": "list", "values": list(values)}


def _resolved_bound(bound: SimilarityBound | None) -> dict[str, Any] | None:
    if bound is None:
        return None
    return {
        "metric": bound.metric,
        "scope": bound.scope,
        "min": bound.min,
        "max": bound.max,
        "max_tries": bound.max_tries,
        "local_search": bound.local_search,
    }


def _resolved_inheritance(inheritance: InheritanceConfig) -> dict[str, Any]:
    return {
        "proportion_defining": _list_schedule(inheritance.proportion_defining),
        "proportion_characteristic": _list_schedule(inheritance.proportion_characteristic),
        "characteristic_probability": _list_schedule(inheritance.characteristic_probability),
        "require_distinct_leaves": inheritance.require_distinct_leaves,
        "distinct_max_tries": inheritance.distinct_max_tries,
    }


def _round_half_up(x: float) -> int:
    return math.floor(x + 0.5)


# ---------------------------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------------------------

DEFAULT_SAMPLING = RuleSampling(
    arity={1: 0.1, 2: 0.3, 3: 0.4, 4: 0.2},
    operator_mix={"AND": 1, "OR": 1, "XOR": 1},
    negation_probability=0.2,
    arity_3_families={"I": 1, "II": 1, "III": 1, "IV": 1, "V": 1, "VI": 1, "compositional": 1},
    nesting_depth={1: 0.5, 2: 0.5},
    input_type_weights={"property": 1, "part": 1, "part_property": 1, "count": 1, "scalar": 1},
)

DEFAULT_SIMILARITY_BOUND = {
    "metric": "phi",
    "scope": "free",
    "min": None,
    "max": 0.3,
    "max_tries": 10000,
    "local_search": True,
}


# ---------------------------------------------------------------------------------------------
# Reading with validation
# ---------------------------------------------------------------------------------------------

_MISSING = object()


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    return _is_int(value) or (isinstance(value, float) and math.isfinite(value))


def _describe(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return f"the boolean {str(value).lower()}"
    if isinstance(value, (int, float)):
        return f"the number {value!r}"
    if isinstance(value, str):
        return f"the string {value!r}"
    if isinstance(value, list):
        return "a list"
    if isinstance(value, dict):
        return "a mapping"
    return f"a value of type {type(value).__name__}"


class _Node:
    """One mapping of the configuration, read field by field with defaults and checks."""

    def __init__(self, source: str, path: str, data: Any) -> None:
        if not isinstance(data, dict):
            raise ConfigError(
                source, path or "<root>", f"expected a mapping, found {_describe(data)}"
            )
        self.source = source
        self.path = path
        self.data = data
        self.seen: set[Any] = set()

    def field(self, key: Any) -> str:
        return f"{self.path}.{key}" if self.path else str(key)

    def error(self, key: Any, message: str) -> ConfigError:
        return ConfigError(self.source, self.field(key), message)

    def get(self, key: str, default: Any = _MISSING, *, nullable: bool = False) -> Any:
        self.seen.add(key)
        if key not in self.data:
            if default is _MISSING:
                raise self.error(key, "is required")
            return default
        value = self.data[key]
        if value is None and not nullable:
            raise self.error(key, "must not be null")
        return value

    def finish(self) -> None:
        """Reject keys that were never read. Call after reading every valid key."""
        for key in self.data:
            if key not in self.seen:
                valid = ", ".join(sorted(str(k) for k in self.seen))
                raise self.error(key, f"unknown key; valid keys are: {valid}")

    # Scalars ---------------------------------------------------------------------------------

    def int(self, key: str, default: Any, *, min: int | None = None, max: int | None = None) -> int:
        value = self.get(key, default)
        return self.check_int(key, value, min=min, max=max)

    def check_int(
        self, key: Any, value: Any, *, min: int | None = None, max: int | None = None
    ) -> int:
        if not _is_int(value):
            raise self.error(key, f"expected an integer, found {_describe(value)}")
        if min is not None and value < min:
            raise self.error(key, f"must be at least {min}, found {value}")
        if max is not None and value > max:
            raise self.error(key, f"must be at most {max}, found {value}")
        return value

    def number(
        self,
        key: str,
        default: Any,
        *,
        min: float | None = None,
        max: float | None = None,
        nullable: bool = False,
    ) -> float | None:
        value = self.get(key, default, nullable=nullable)
        if value is None:
            return None
        return self.check_number(key, value, min=min, max=max)

    def check_number(
        self, key: Any, value: Any, *, min: float | None = None, max: float | None = None
    ) -> float:
        if not _is_number(value):
            raise self.error(key, f"expected a number, found {_describe(value)}")
        if min is not None and value < min:
            raise self.error(key, f"must be at least {min}, found {value}")
        if max is not None and value > max:
            raise self.error(key, f"must be at most {max}, found {value}")
        return value

    def probability(self, key: str, default: Any, *, nullable: bool = False) -> float | None:
        return self.number(key, default, min=0, max=1, nullable=nullable)

    def bool(self, key: str, default: Any) -> bool:
        value = self.get(key, default)
        if not isinstance(value, bool):
            raise self.error(key, f"expected true or false, found {_describe(value)}")
        return value

    def string(self, key: str, default: Any, *, nullable: bool = False) -> str | None:
        value = self.get(key, default, nullable=nullable)
        if value is None:
            return None
        if not isinstance(value, str) or not value:
            raise self.error(key, f"expected a non-empty string, found {_describe(value)}")
        return value

    def choice(self, key: str, default: Any, choices: tuple[str, ...]) -> str:
        value = self.get(key, default)
        if not isinstance(value, str) or value not in choices:
            options = ", ".join(choices)
            raise self.error(key, f"expected one of {options}, found {_describe(value)}")
        return value

    # Compound values -------------------------------------------------------------------------

    def mapping(self, key: str, *, nullable: bool = False) -> _Node | None:
        value = self.get(key, {}, nullable=nullable)
        if value is None:
            return None
        return _Node(self.source, self.field(key), value)

    def weights(
        self,
        key: str,
        default: dict,
        *,
        int_keys: bool = False,
        allowed: tuple[str, ...] | None = None,
    ) -> dict:
        """A mapping from names (or positive integers) to non-negative weights, at least one
        positive. Integer keys come back sorted, and named keys in their allowed order."""
        value = self.get(key, default)
        if not isinstance(value, dict):
            raise self.error(key, f"expected a mapping of weights, found {_describe(value)}")
        node = _Node(self.source, self.field(key), value)
        result: dict = {}
        for name, weight in value.items():
            if int_keys:
                if not _is_int(name) or name < 1:
                    raise node.error(name, "keys must be positive integers")
            elif allowed is not None and name not in allowed:
                raise node.error(name, f"unknown key; valid keys are: {', '.join(allowed)}")
            result[name] = node.check_number(name, weight, min=0)
        if not result:
            raise self.error(key, "must list at least one weight")
        if all(w == 0 for w in result.values()):
            raise self.error(key, "at least one weight must be positive")
        if int_keys:
            return {k: result[k] for k in sorted(result)}
        order = allowed if allowed is not None else tuple(result)
        return {k: result[k] for k in order if k in result}

    def range(
        self, key: str, default: Any, *, min: int = 0, nullable: bool = False
    ) -> Range | None:
        """A fixed number or a two-element list ``[min, max]`` of integers."""
        value = self.get(key, default, nullable=nullable)
        if value is None:
            return None
        return self.check_range(key, value, min=min)

    def check_range(self, key: Any, value: Any, *, min: int = 0) -> Range:
        if _is_int(value):
            self.check_int(key, value, min=min)
            return Range(value, value)
        if isinstance(value, list) and len(value) == 2:
            lo, hi = value
            lo = self.check_int(key, lo, min=min)
            hi = self.check_int(key, hi, min=min)
            if lo > hi:
                raise self.error(key, f"the range minimum {lo} exceeds the maximum {hi}")
            return Range(lo, hi)
        raise self.error(key, f"expected a number or a range [min, max], found {_describe(value)}")

    def unit_interval(self, key: str, default: Any) -> tuple[float, float] | None:
        """A nullable ``[low, high]`` pair of probabilities with ``low <= high``."""
        value = self.get(key, default, nullable=True)
        if value is None:
            return None
        if not isinstance(value, list) or len(value) != 2:
            raise self.error(key, f"expected null or a pair [low, high], found {_describe(value)}")
        low = self.check_number(key, value[0], min=0, max=1)
        high = self.check_number(key, value[1], min=0, max=1)
        if low > high:
            raise self.error(key, f"low {low} exceeds high {high}")
        return (low, high)

    def schedule(self, key: str, default: Any, depth: int) -> tuple[float, ...]:
        """A depth schedule resolved to one value per level. See :func:`resolve_schedule`."""
        value = self.get(key, default)
        return resolve_schedule(value, depth, self.source, self.field(key))


# ---------------------------------------------------------------------------------------------
# Schedules
# ---------------------------------------------------------------------------------------------


def resolve_schedule(value: Any, depth: int, source: str, field: str) -> tuple[float, ...]:
    """Resolve one of the four schedule forms to a value for each level 1 to ``depth``.

    - a bare number: constant at every level;
    - ``{schedule: linear, start: a, end: b}``: ``a`` at level 1, ``b`` at level ``depth``;
    - ``{schedule: exponential, start: a, asymptote: c, rate: r}``:
      ``c + (a - c) * exp(-r * (L - 1))`` at level ``L``;
    - ``{schedule: list, values: [...]}``: one value per level, exactly ``depth`` values.
    """
    if _is_number(value):
        return (float(value),) * depth
    if not isinstance(value, dict):
        raise ConfigError(
            source, field, f"expected a number or a schedule mapping, found {_describe(value)}"
        )
    node = _Node(source, field, value)
    kind = node.choice("schedule", _MISSING, SCHEDULE_KINDS)
    if kind == "linear":
        start = node.number("start", _MISSING)
        end = node.number("end", _MISSING)
        node.finish()
        if depth == 1:
            return (float(start),)
        step = (end - start) / (depth - 1)
        return tuple(float(start + step * level) for level in range(depth))
    if kind == "exponential":
        start = node.number("start", _MISSING)
        asymptote = node.number("asymptote", _MISSING)
        rate = node.number("rate", _MISSING, min=0)
        node.finish()
        return tuple(
            float(asymptote + (start - asymptote) * math.exp(-rate * level))
            for level in range(depth)
        )
    values = node.get("values", _MISSING)
    node.finish()
    if not isinstance(values, list):
        raise node.error("values", f"expected a list, found {_describe(values)}")
    if len(values) != depth:
        raise node.error(
            "values", f"expected exactly {depth} values (one per level), found {len(values)}"
        )
    items = _Node(source, node.field("values"), dict(enumerate(values)))
    return tuple(float(items.check_number(i, v)) for i, v in enumerate(values))


def resolve_branching(value: Any, depth: int, source: str, field: str) -> tuple[Range, ...]:
    """Resolve the branching parameter to one range per level from 1 to ``depth - 1``.

    A bare number or a two-element list ``[min, max]`` applies to every level. The form
    ``{schedule: list, values: [...]}`` gives one number or range per level, with exactly
    ``depth - 1`` values. Every minimum is at least 1, so every leaf is at level ``depth``.
    """
    levels = depth - 1
    parent, _, key = field.rpartition(".")
    node = _Node(source, parent, {})
    if _is_int(value) or isinstance(value, list):
        return (node.check_range(key, value, min=1),) * levels if levels else ()
    if not isinstance(value, dict):
        raise ConfigError(
            source,
            field,
            f"expected a number, a range [min, max], or a list schedule, found {_describe(value)}",
        )
    inner = _Node(source, field, value)
    kind = inner.choice("schedule", _MISSING, ("list",))
    assert kind == "list"
    values = inner.get("values", _MISSING)
    inner.finish()
    if not isinstance(values, list):
        raise inner.error("values", f"expected a list, found {_describe(values)}")
    if len(values) != levels:
        raise inner.error(
            "values",
            f"expected exactly {levels} values (one per level 1..depth-1), found {len(values)}",
        )
    items = _Node(source, inner.field("values"), dict(enumerate(values)))
    return tuple(items.check_range(i, v, min=1) for i, v in enumerate(values))


# ---------------------------------------------------------------------------------------------
# Sections
# ---------------------------------------------------------------------------------------------


def _read_free_type(node: _Node) -> FreeFeatureTypeConfig:
    count = node.int("count", 40, min=0)
    proportion = node.probability("proportion_determined", 0.25)
    expected = node.number("expected_true_free", 6, min=0)
    node.finish()
    return FreeFeatureTypeConfig(count, proportion, expected)


def _moved_key_error(node: _Node, key: str, moved: str) -> ConfigError:
    return node.error(
        key,
        f"this key left the taxonomy in stage a5b of the world model; set {MOVED_KEYS[moved]} "
        f"in the world configuration (data/world/default.yaml) instead",
    )


def _check_renamed_keys(node: _Node) -> None:
    """An old type name used as a key (``is``, ``has``) fails with an error that names the new
    one (``property``, ``part``): the type names followed the labels in stage a6."""
    for old, new in RENAMED_TYPES.items():
        if old in node.data:
            raise node.error(
                old,
                f"this key was renamed in stage a6 of the world model: the type is called {new} "
                f"now (the labels are {LABEL_PREFIX[new]}.<n>); use {new} in its place",
            )


def _read_labels(node: _Node) -> Labels:
    kind = node.choice("kind", "entity", LABEL_KINDS)
    node.finish()
    return Labels.for_kind(kind)


def _read_features(node: _Node) -> FeaturesConfig:
    if "can" in node.data:
        raise _moved_key_error(node, "can", "features.can")
    _check_renamed_keys(node)
    is_node = node.mapping("property")
    has_node = node.mapping("part")
    is_ = _read_free_type(is_node)
    has = _read_free_type(has_node)
    override = node.probability("base_rate_override", None, nullable=True)
    heterogeneity = node.number("base_rate_heterogeneity", 2.0, nullable=True)
    if heterogeneity is not None and heterogeneity <= 0:
        raise node.error(
            "base_rate_heterogeneity",
            f"the Beta concentration must be positive, found {heterogeneity}",
        )
    node.finish()
    if override is None:
        for type_node, cfg in ((is_node, is_), (has_node, has)):  # property, part
            if cfg.free_count > 0 and cfg.expected_true_free > cfg.free_count:
                raise type_node.error(
                    "expected_true_free",
                    f"must be at most the number of free features ({cfg.free_count}), "
                    f"found {cfg.expected_true_free}",
                )
    return FeaturesConfig(is_, has, override, heterogeneity)


def _read_sampling(node: _Node, base: RuleSampling) -> RuleSampling:
    return RuleSampling(
        arity=node.weights("arity", base.arity, int_keys=True),
        operator_mix=node.weights("operator_mix", base.operator_mix, allowed=OPERATORS),
        negation_probability=node.probability("negation_probability", base.negation_probability),
        arity_3_families=node.weights(
            "arity_3_families", base.arity_3_families, allowed=ARITY_3_FAMILIES
        ),
        nesting_depth=node.weights("nesting_depth", base.nesting_depth, int_keys=True),
        input_type_weights=_read_input_type_weights(node, base),
    )


def _read_input_type_weights(node: _Node, base: RuleSampling) -> dict[str, float]:
    """``property`` and ``part`` weights, plus ``part_property``, ``count`` (stage d5), and
    ``scalar`` weights that take the base's value when absent (1 in the taxonomy's defaults;
    the world's part weights of WM.138 in a requirement sampling block of the world)."""
    value = node.data.get("input_type_weights")
    if isinstance(value, dict):
        _check_renamed_keys(node.mapping("input_type_weights"))
    weights = node.weights("input_type_weights", base.input_type_weights, allowed=INPUT_TYPES)
    for name in (PART_PROPERTY_TYPE, COUNT_TYPE, "scalar"):
        weights.setdefault(name, base.input_type_weights.get(name, 1.0))
    return {t: weights[t] for t in INPUT_TYPES}


def _check_arity_pool(
    node: _Node,
    output_type: str,
    sampling: RuleSampling,
    features: FeaturesConfig,
    scalars: ScalarsConfig,
) -> None:
    """The largest arity with nonzero weight must fit the smallest eligible input pool."""
    types = sampling.input_types
    pool = sum(features.free_count(t) for t in types)
    what = "free PROPERTY or PART features (layer 0)"
    if len(types) == 1:
        what = what.replace("PROPERTY or PART", LABEL_PREFIX[types[0]])
    if scalars.count and sampling.scalar_weight > 0:
        pool += scalars.count
        what += f" plus {scalars.count} scalar threshold literals"
    if sampling.max_arity > pool:
        raise node.error(
            "arity",
            f"the largest arity with nonzero weight is {sampling.max_arity}, but a rule for a "
            f"{LABEL_PREFIX[output_type]} feature can read at most {pool} {what}",
        )


def _read_rules(node: _Node, features: FeaturesConfig, scalars: ScalarsConfig) -> RulesConfig:
    source = node.choice("source", "automatic", RULE_SOURCES)
    file = node.string("file", None, nullable=True)
    if source == "file" and file is None:
        raise node.error("file", "a rule file path is required when rules.source is file")
    max_chain_depth = node.int("max_chain_depth", 1, min=0)
    sampling = _read_sampling(node, DEFAULT_SAMPLING)
    overrides_node = node.mapping("overrides")
    if "can" in overrides_node.data:
        raise _moved_key_error(overrides_node, "can", "rules.overrides.can")
    _check_renamed_keys(overrides_node)
    overrides: dict[str, RuleSampling] = {}
    for feature_type in FEATURE_TYPES:
        if feature_type in overrides_node.data:
            type_node = overrides_node.mapping(feature_type)
            overrides[feature_type] = _read_sampling(type_node, sampling)
            type_node.finish()
    overrides_node.finish()
    allow_duplicates = node.bool("allow_duplicate_rules", False)
    variance_bound = node.unit_interval("variance_bound", None)
    node.finish()

    determined = sum(features.determined_count(t) for t in FEATURE_TYPES)
    if determined > 0 and max_chain_depth < 1:
        raise node.error(
            "max_chain_depth",
            f"must be at least 1 when any PROPERTY or PART feature is determined "
            f"({determined} are)",
        )
    binary_inputs_possible = scalars.count > 0
    for owner, effective in [(node, sampling)] + [
        (overrides_node.mapping(t), s) for t, s in overrides.items()
    ]:
        if not effective.input_types and not (
            binary_inputs_possible and effective.scalar_weight > 0
        ):
            raise owner.error(
                "input_type_weights",
                "at least one of property and part must be positive (or scalars must be on with a "
                "positive scalar weight)",
            )
    for feature_type in FEATURE_TYPES:
        if features.determined_count(feature_type) == 0:
            continue
        if feature_type in overrides:
            _check_arity_pool(
                overrides_node.mapping(feature_type),
                feature_type,
                overrides[feature_type],
                features,
                scalars,
            )
        else:
            _check_arity_pool(node, feature_type, sampling, features, scalars)
    return RulesConfig(
        source, file, max_chain_depth, sampling, overrides, allow_duplicates, variance_bound
    )


def _read_taxonomy(node: _Node, defaults: tuple[int, int, Any] = (4, 3, [2, 4])) -> TaxonomyConfig:
    superordinates = node.int("superordinates", defaults[0], min=1)
    depth = node.int("depth", defaults[1], min=1)
    branching = resolve_branching(
        node.get("branching", defaults[2]), depth, node.source, node.field("branching")
    )
    node.finish()
    return TaxonomyConfig(superordinates, depth, branching)


def _read_similarity_bound(node: _Node, default_on: bool = True) -> SimilarityBound | None:
    """The superordinate similarity bound. The noun tree's default is the bound of the
    specification; ``default_on=False`` (the verb tree) defaults to no bound."""
    if not default_on and node.data.get("similarity_bound") is None:
        node.seen.add("similarity_bound")
        node.finish()
        return None
    bound = node.mapping("similarity_bound", nullable=True)
    node.finish()
    if bound is None:
        return None
    d = DEFAULT_SIMILARITY_BOUND
    if bound.data.get("scope") in RENAMED_VALUES:
        old = bound.data["scope"]
        raise bound.error(
            "scope",
            f"the scope {old!r} was renamed in stage a6 of the world model: it is called "
            f"{RENAMED_VALUES[old]} now; use that in its place",
        )
    metric = bound.choice("metric", d["metric"], SIMILARITY_METRICS)
    scope = bound.choice("scope", d["scope"], SIMILARITY_SCOPES)
    low = bound.number("min", d["min"], nullable=True)
    high = bound.number("max", d["max"], nullable=True)
    max_tries = bound.int("max_tries", d["max_tries"], min=1)
    local_search = bound.bool("local_search", d["local_search"])
    bound.finish()
    if low is not None and high is not None and low > high:
        raise bound.error("min", f"min {low} exceeds max {high}")
    return SimilarityBound(metric, scope, low, high, max_tries, local_search)


def _read_inheritance(
    node: _Node, depth: int, defaults: tuple[float, float, float] = (0.1, 0.5, 0.9)
) -> InheritanceConfig:
    defining = node.schedule("proportion_defining", defaults[0], depth)
    characteristic = node.schedule("proportion_characteristic", defaults[1], depth)
    copy_probability = node.schedule("characteristic_probability", defaults[2], depth)
    require_distinct = node.bool("require_distinct_leaves", True)
    max_tries = node.int("distinct_max_tries", 1000, min=1)
    node.finish()
    for key, values in (
        ("proportion_defining", defining),
        ("proportion_characteristic", characteristic),
        ("characteristic_probability", copy_probability),
    ):
        for level, value in enumerate(values, start=1):
            if not 0 <= value <= 1:
                raise node.error(
                    key, f"must be between 0 and 1 at every level; level {level} is {value}"
                )
    for level, (d, c) in enumerate(zip(defining, characteristic, strict=True), start=1):
        if d + c > 1 + 1e-12:
            raise node.error(
                "proportion_characteristic",
                f"proportion_defining + proportion_characteristic must be at most 1 at every "
                f"level; level {level} is {d} + {c} = {d + c}",
            )
    return InheritanceConfig(
        defining, characteristic, copy_probability, require_distinct, max_tries
    )


def _read_instances(node: _Node) -> InstancesConfig:
    per_leaf = node.range("per_leaf", [5, 10], min=0)
    probability = node.probability("characteristic_probability", 0.9)
    node.finish()
    return InstancesConfig(per_leaf, probability)


def _read_scalars(node: _Node, depth: int) -> ScalarsConfig:
    count = node.int("count", 0, min=0)
    drift = node.schedule("drift", 0.5, depth - 1)
    for level, value in enumerate(drift, start=1):
        if value < 0:
            raise node.error(
                "drift", f"must be non-negative at every level; level {level} is {value}"
            )
    instance_drift = node.number("instance_drift", 0.2, min=0)
    quantiles = _read_open_interval(node, "threshold_quantiles", [0.2, 0.8])
    bins = node.int("thermometer_bins", 0, min=0)
    node.finish()
    return ScalarsConfig(count, drift, instance_drift, quantiles, bins)


def _read_parts(node: _Node, features: FeaturesConfig) -> PartsConfig:
    """The ``parts`` block (stage d5). ``rich_kinds`` may not exceed the PART features."""
    rich_kinds = node.int("rich_kinds", DEFAULT_PARTS.rich_kinds, min=0)
    properties = node.int("properties", DEFAULT_PARTS.properties, min=0)
    proportion = node.probability("proportion_determined", DEFAULT_PARTS.proportion_determined)
    counts = node.get("counts", list(DEFAULT_PARTS.counts))
    if not isinstance(counts, list) or not counts:
        raise node.error(
            "counts", f"expected a non-empty list of counts, found {_describe(counts)}"
        )
    checked = tuple(node.check_int("counts", c, min=1) for c in counts)
    if len(set(checked)) != len(checked):
        raise node.error("counts", f"the counts {list(checked)} repeat a value")
    rate = node.probability("count_exception_rate", DEFAULT_PARTS.count_exception_rate)
    node.finish()
    part_count = features.count("part")
    if rich_kinds > part_count:
        raise node.error(
            "rich_kinds",
            f"is {rich_kinds}, but the configuration has {part_count} PART features",
        )
    if rich_kinds > 0 and properties == 0:
        raise node.error("properties", "must be at least 1 when any kind of part is rich")
    return PartsConfig(rich_kinds, properties, proportion, checked, rate)


def _read_open_interval(node: _Node, key: str, default: Any) -> tuple[float, float]:
    """A pair ``[low, high]`` of quantiles inside (0, 1) with ``low < high``."""
    value = node.get(key, default)
    if not isinstance(value, list) or len(value) != 2:
        raise node.error(key, f"expected a pair [low, high], found {_describe(value)}")
    low = node.check_number(key, value[0])
    high = node.check_number(key, value[1])
    if not 0 < low < high < 1:
        raise node.error(key, f"expected 0 < low < high < 1, found [{low}, {high}]")
    return (low, high)


def _read_analysis(node: _Node) -> AnalysisConfig:
    metric = node.choice("similarity_metric", "cosine", SIMILARITY_METRICS)
    feature_set = node.choice("similarity_features", "non_isa", SIMILARITY_FEATURE_SETS)
    max_pairs = node.int("max_pairs", 200000, min=1)
    node.finish()
    return AnalysisConfig(metric, feature_set, max_pairs)


# ---------------------------------------------------------------------------------------------
# Entry points
# ---------------------------------------------------------------------------------------------


def config_from_mapping(data: Any, *, source: str = "<mapping>", seed: int | None = None) -> Config:
    """Build a configuration from an already parsed mapping.

    ``source`` names the origin in error messages. ``seed`` overrides the file's master seed
    (the command line's ``--seed``).
    """
    if data is None:
        data = {}
    root = _Node(source, "", data)
    name = root.string("name", "default")
    master_seed = root.int("seed", 1, min=0, max=SEED_MAX)
    # A run's config.yaml records its provenance (git commit, package version, stream seeds)
    # under this key, so that a run folder's configuration loads back unchanged.
    prov = root.get("provenance", None, nullable=True)
    if prov is not None and not isinstance(prov, dict):
        raise root.error("provenance", f"expected a mapping, found {_describe(prov)}")
    if seed is not None:
        master_seed = root.check_int("seed", seed, min=0, max=SEED_MAX)
    labels = _read_labels(root.mapping("labels"))
    features = _read_features(root.mapping("features"))
    taxonomy = _read_taxonomy(root.mapping("taxonomy"))
    scalars = _read_scalars(root.mapping("scalars"), taxonomy.depth)
    parts = _read_parts(root.mapping("parts"), features)
    rules = _read_rules(root.mapping("rules"), features, scalars)
    if parts.on and parts.proportion_determined > 0 and rules.max_chain_depth < 1:
        raise root.error(
            "parts.proportion_determined",
            "a determined part property needs a layer above its part's, so rules.max_chain_depth "
            "must be at least 1 when the proportion is positive",
        )
    similarity_bound = _read_similarity_bound(root.mapping("superordinates"))
    inheritance = _read_inheritance(root.mapping("inheritance"), taxonomy.depth)
    instances = _read_instances(root.mapping("instances"))
    analysis = _read_analysis(root.mapping("analysis"))
    if "verbs" in root.data:
        raise _moved_key_error(root, "verbs", "verbs")
    root.finish()
    return Config(
        name=name,
        seed=master_seed,
        features=features,
        rules=rules,
        taxonomy=taxonomy,
        similarity_bound=similarity_bound,
        inheritance=inheritance,
        instances=instances,
        analysis=analysis,
        scalars=scalars,
        source=source,
        labels=labels,
        parts=parts,
    )


def load_config(path: str | Path, *, seed: int | None = None) -> Config:
    """Load, validate, and resolve a YAML configuration file."""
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
