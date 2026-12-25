"""The feature layout: labels, free and determined features, layers, and base rates.

Within each type, free features are numbered first, then determined features in layer order.
Determined PROPERTY and PART features are split as evenly as possible across layers 1 to
``max_chain_depth``, lowest layers first, and the assignment of types to layer slots is drawn
from the ``taxonomy:rules`` stream.

The matrix layout used by the generator puts the non-ISA features in the order PROPERTY, PART,
each by index. ISA features are determined by the tree alone and live outside this layout. The
world package appends its one-place event types to this layout when it computes their
requirements (``semantic_world.world.unary``).

Stage d5 of ``docs/specs/WORLD_PHASE_D.md`` ("Parts") appends the part properties of the rich
kinds of part after every existing feature: ``PART.<n>.PARTPROPERTY.<m>`` is a feature of the
whole, "has ``PART.<n>``, and the part has ``PARTPROPERTY.<m>``", false when the whole lacks the
part. A free part property has a base rate and roles at categories like any free feature, and
its value is its drawn bit gated by its part (``gate``); it counts as an input at its part's
layer, since nothing at or below that layer may read it. A determined part property's rule is
``PART.<n> AND g(...)``, at a layer above its part's. Each rich kind of part also has a count,
``COUNT.PART.<n>``, an integer that rules read at thresholds; the counts are not columns of the
feature matrix but a matrix of their own, like the scalars. With ``parts.rich_kinds`` 0 the
layout is the one before stage d5.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from semantic_world.taxonomy.config import (
    COUNT_PREFIX,
    FEATURE_TYPES,
    FREE_FEATURE_TYPES,
    PART_PROPERTY_PREFIX,
    PART_PROPERTY_TYPE,
    SCALAR_PREFIX,
    Config,
)
from semantic_world.taxonomy.streams import Streams

TYPE_RANK = {"property": 0, "part": 1, PART_PROPERTY_TYPE: 2}
"""The order of the feature types within a layer, in evaluation order: the part properties
after the PROPERTY and PART features, so that with parts off the order is the one before."""


@dataclass(frozen=True)
class Feature:
    label: str
    type: str
    """``property`` (a PROPERTY feature), ``part`` (a PART feature), or ``part_property`` (a
    part property of a rich kind of part, stage d5). The world package uses other types for the
    features it appends (``event_type1``)."""
    index: int
    """The 1-based index within the type, as in the label; for a part property, the index of
    the shared part property (``<m>`` in ``PART.<n>.PARTPROPERTY.<m>``)."""
    free: bool
    layer: int
    """0 for free features; 1 and up for determined features. A free part property has the
    layer of its part: the layer at which its gated value is known."""
    base_rate: float | None
    """The base rate of a free feature; None for determined features."""
    position: int
    """The column of the feature in the non-ISA matrix (PROPERTY, PART, each by index, then the
    part properties by rich kind and property)."""
    gate: Feature | None = None
    """For a part property, the PART feature it belongs to (stage d5); None otherwise."""

    @property
    def is_part_property(self) -> bool:
        return self.gate is not None


@dataclass(frozen=True)
class FeatureSet:
    """Every non-ISA feature, in matrix order, with the derived views the generator needs."""

    features: tuple[Feature, ...]
    max_chain_depth: int
    warnings: tuple[str, ...]
    scalar_count: int = 0
    """The number of scalar dimensions ``SCALARDIM.1`` to ``SCALARDIM.<count>``. Scalars are not in
    ``features``: they are always free, have no rules, and live in separate float arrays."""
    scalar_prefix: str = SCALAR_PREFIX
    """The label prefix of the scalars: ``SCALARDIM``, or ``PLACESCALARDIM`` in a place
    taxonomy (``labels.kind``, stage c1)."""
    rich_parts: tuple[Feature, ...] = ()
    """The rich kinds of part (stage d5), by index: the PART features that have part properties
    and a count. The count matrix has one column per rich kind, in this order."""
    part_properties: int = 0
    """The number of shared part properties ``PARTPROPERTY.1`` to ``PARTPROPERTY.<m>``."""
    count_values: tuple[int, ...] = ()
    """The typical counts a category draws from (``parts.counts``)."""
    count_exception_rate: float = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "_by_label", {f.label: f for f in self.features})
        object.__setattr__(self, "_free", tuple(f for f in self.features if f.free))

    def __len__(self) -> int:
        return len(self.features)

    def __getitem__(self, label: str) -> Feature:
        try:
            return self._by_label[label]  # type: ignore[attr-defined]
        except KeyError:
            raise KeyError(f"unknown feature {label!r}") from None

    def __contains__(self, label: object) -> bool:
        return label in self._by_label  # type: ignore[attr-defined]

    @property
    def labels(self) -> tuple[str, ...]:
        return tuple(f.label for f in self.features)

    @property
    def scalar_labels(self) -> tuple[str, ...]:
        return tuple(f"{self.scalar_prefix}.{i}" for i in range(1, self.scalar_count + 1))

    def of_type(self, feature_type: str) -> tuple[Feature, ...]:
        return tuple(f for f in self.features if f.type == feature_type)

    @property
    def free(self) -> tuple[Feature, ...]:
        """The free features, PROPERTY then PART, by index, then the free part properties."""
        return self._free  # type: ignore[attr-defined]

    @property
    def base_free(self) -> tuple[Feature, ...]:
        """The free PROPERTY and PART features alone: what the taxonomy's own streams draw."""
        return tuple(f for f in self.free if f.gate is None)

    @property
    def part_free(self) -> tuple[Feature, ...]:
        """The free part properties (stage d5): what the part streams draw."""
        return tuple(f for f in self.free if f.gate is not None)

    @property
    def free_positions(self) -> np.ndarray:
        return np.array([f.position for f in self.free], dtype=np.intp)

    @property
    def base_rates(self) -> np.ndarray:
        """The base rate of every free feature, in free-feature order."""
        return np.array([f.base_rate for f in self.free], dtype=float)

    @property
    def determined(self) -> tuple[Feature, ...]:
        """The determined features in evaluation order: layer by layer (PROPERTY before PART
        before the part properties within a layer, each by index)."""
        determined = [f for f in self.features if not f.free]
        determined.sort(key=_evaluation_key)
        return tuple(determined)

    @property
    def derived_columns(self) -> tuple[Feature, ...]:
        """The determined features as the derived tables list them: the PROPERTY and PART
        features in evaluation order, then the determined part properties (stage d5), so that
        the columns of a run without parts stay where they were."""
        determined = self.determined
        return tuple(f for f in determined if f.gate is None) + tuple(
            f for f in determined if f.gate is not None
        )

    def layer(self, layer: int) -> tuple[Feature, ...]:
        """The features at a layer (layer 0 is the free features)."""
        return tuple(f for f in self.features if f.layer == layer)

    @property
    def layers(self) -> int:
        """The number of layers with at least one feature, not counting layer 0."""
        return max((f.layer for f in self.features), default=0)

    # Parts (stage d5) --------------------------------------------------------------------------

    @property
    def has_parts(self) -> bool:
        return bool(self.rich_parts)

    @property
    def count_labels(self) -> tuple[str, ...]:
        """``COUNT.PART.<n>`` for every rich kind of part, in rich-kind order."""
        return tuple(count_label(part) for part in self.rich_parts)

    @property
    def rich_positions(self) -> np.ndarray:
        """The matrix columns of the rich kinds of part, in rich-kind order."""
        return np.array([f.position for f in self.rich_parts], dtype=np.intp)

    def count_column(self, part: Feature | str) -> int:
        """The column of a rich kind of part in the count matrix."""
        label = part if isinstance(part, str) else part.label
        for j, rich in enumerate(self.rich_parts):
            if rich.label == label:
                return j
        raise KeyError(f"{label} is not a rich kind of part")

    @property
    def count_thresholds(self) -> tuple[int, ...]:
        """The thresholds ``k`` a count literal may use: every count value above the smallest."""
        return tuple(sorted(set(self.count_values)))[1:]

    def part_properties_of(self, part: Feature | str) -> tuple[Feature, ...]:
        label = part if isinstance(part, str) else part.label
        return tuple(f for f in self.features if f.gate is not None and f.gate.label == label)


def count_label(part: Feature | str) -> str:
    """The label of a rich kind of part's count: ``COUNT.PART.<n>``."""
    return f"{COUNT_PREFIX}.{part if isinstance(part, str) else part.label}"


def _evaluation_key(feature: Feature) -> tuple:
    gate_index = 0 if feature.gate is None else feature.gate.index
    return (feature.layer, TYPE_RANK.get(feature.type, len(TYPE_RANK)), gate_index, feature.index)


def _round_half_up(x: float) -> int:
    return int(np.floor(x + 0.5))


def build_features(config: Config, streams: Streams) -> FeatureSet:
    """Lay out the features of a configuration. Draws the layer assignment from the ``rules``
    stream and, with heterogeneity on, the base rates from the ``base_rates`` stream. The part
    properties of stage d5 are appended by :func:`with_parts`."""
    fc = config.features
    warnings: list[str] = []

    # Layers for the determined features.
    determined_counts = {t: fc.determined_count(t) for t in FREE_FEATURE_TYPES}
    total_determined = sum(determined_counts.values())
    depth = config.rules.max_chain_depth if total_determined else 0
    layer_sizes = _even_split(total_determined, depth)
    slots = [t for t in FREE_FEATURE_TYPES for _ in range(determined_counts[t])]
    order = streams.rules.permutation(len(slots)) if slots else np.array([], dtype=int)
    shuffled = [slots[i] for i in order]
    layers_by_type: dict[str, list[int]] = {t: [] for t in FREE_FEATURE_TYPES}
    start = 0
    for layer, size in enumerate(layer_sizes, start=1):
        for slot_type in shuffled[start : start + size]:
            layers_by_type[slot_type].append(layer)
        start += size
    for t in FREE_FEATURE_TYPES:
        layers_by_type[t].sort()
    empty = [layer for layer, size in enumerate(layer_sizes, start=1) if size == 0]
    if empty:
        warnings.append(
            f"rules.max_chain_depth is {depth} but only {total_determined} PROPERTY and PART "
            f"features are determined, so layers {empty} are empty"
        )

    # Base rates for the free features.
    base_rates: dict[str, list[float]] = {}
    for t in FREE_FEATURE_TYPES:
        free_count = fc.free_count(t)
        mean = fc.base_rate(t)
        if free_count == 0:
            base_rates[t] = []
        elif fc.base_rate_heterogeneity is None or mean in (0.0, 1.0):
            base_rates[t] = [float(mean)] * free_count
        else:
            kappa = fc.base_rate_heterogeneity
            draws = streams.base_rates.beta(mean * kappa, (1 - mean) * kappa, size=free_count)
            base_rates[t] = [float(r) for r in draws]

    features: list[Feature] = []
    position = 0
    for t in FREE_FEATURE_TYPES:
        free_count = fc.free_count(t)
        for index in range(1, free_count + 1):
            features.append(
                Feature(
                    label=f"{config.labels.feature_prefix(t)}.{index}",
                    type=t,
                    index=index,
                    free=True,
                    layer=0,
                    base_rate=base_rates[t][index - 1],
                    position=position,
                )
            )
            position += 1
        for offset, layer in enumerate(layers_by_type[t]):
            index = free_count + offset + 1
            features.append(
                Feature(
                    label=f"{config.labels.feature_prefix(t)}.{index}",
                    type=t,
                    index=index,
                    free=False,
                    layer=layer,
                    base_rate=None,
                    position=position,
                )
            )
            position += 1
    return FeatureSet(
        tuple(features),
        max_chain_depth=depth,
        warnings=tuple(warnings),
        scalar_count=config.scalars.count,
        scalar_prefix=config.labels.scalar,
    )


def with_parts(features: FeatureSet, config: Config, streams: Streams) -> FeatureSet:
    """The feature layout with the part properties of stage d5 appended, drawn from the
    ``parts`` stream: the rich kinds of part uniformly among the PART features (WM.86); the
    combinations that rules determine, ``parts.proportion_determined`` of them rounded half up,
    uniformly among the combinations whose part has a layer above it (a warning names the
    shortfall when there are fewer); each determined combination's layer, uniformly among the
    layers above its part's; and the base rates of the free combinations, at the PROPERTY
    features' mean and heterogeneity (a part property is a property of the part). With
    ``parts.rich_kinds`` 0 the layout is returned unchanged and nothing is drawn."""
    parts = config.parts
    if not parts.on:
        return features
    rng = streams.parts
    part_features = features.of_type("part")
    chosen = sorted(int(i) for i in rng.choice(len(part_features), parts.rich_kinds, replace=False))
    rich = tuple(part_features[i] for i in chosen)
    combos = [(part, m) for part in rich for m in range(1, parts.properties + 1)]
    depth = features.max_chain_depth
    eligible = [i for i, (part, _) in enumerate(combos) if part.layer < depth]
    wanted = _round_half_up(parts.proportion_determined * len(combos))
    warnings = list(features.warnings)
    if wanted > len(eligible):
        warnings.append(
            f"parts.proportion_determined asks for {wanted} determined part properties, but only "
            f"{len(eligible)} combinations have a layer above their part's (rules.max_chain_depth "
            f"is {depth}), so {len(eligible)} are determined"
        )
        wanted = len(eligible)
    determined: set[int] = set()
    if wanted:
        determined = {eligible[int(i)] for i in rng.choice(len(eligible), wanted, replace=False)}
    layers = {i: int(rng.integers(combos[i][0].layer + 1, depth + 1)) for i in sorted(determined)}
    free_combos = [i for i in range(len(combos)) if i not in determined]
    fc = config.features
    mean = fc.base_rate("property")
    if mean is None:
        mean = fc.base_rate("part")
    if mean is None:
        mean = 0.5
    kappa = fc.base_rate_heterogeneity
    if not free_combos:
        rates: list[float] = []
    elif kappa is None or mean in (0.0, 1.0):
        rates = [float(mean)] * len(free_combos)
    else:
        rates = [
            float(r) for r in rng.beta(mean * kappa, (1 - mean) * kappa, size=len(free_combos))
        ]
    rate_of = dict(zip(free_combos, rates, strict=True))
    extra: list[Feature] = []
    position = len(features)
    for i, (part, m) in enumerate(combos):
        is_free = i not in determined
        extra.append(
            Feature(
                label=f"{part.label}.{PART_PROPERTY_PREFIX}.{m}",
                type=PART_PROPERTY_TYPE,
                index=m,
                free=is_free,
                layer=part.layer if is_free else layers[i],
                base_rate=rate_of[i] if is_free else None,
                position=position,
                gate=part,
            )
        )
        position += 1
    return FeatureSet(
        features.features + tuple(extra),
        max_chain_depth=depth,
        warnings=tuple(warnings),
        scalar_count=features.scalar_count,
        scalar_prefix=features.scalar_prefix,
        rich_parts=rich,
        part_properties=parts.properties,
        count_values=parts.counts,
        count_exception_rate=parts.count_exception_rate,
    )


def _even_split(total: int, parts: int) -> list[int]:
    """Split ``total`` items into ``parts`` sizes that differ by at most one, largest first."""
    if parts <= 0:
        return []
    base, extra = divmod(total, parts)
    return [base + (1 if i < extra else 0) for i in range(parts)]


__all__ = [
    "FEATURE_TYPES",
    "TYPE_RANK",
    "Feature",
    "FeatureSet",
    "build_features",
    "count_label",
    "with_parts",
]
