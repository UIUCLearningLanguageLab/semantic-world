"""Rules: sampling the global rule set, rule files, duplicate checks, the variance bound, and
evaluation of the determined features.

The rule set is global: one rule set holds for the whole world. Rules form an acyclic graph.
Free PROPERTY and PART features are layer 0. A rule for a layer-k feature takes inputs from
layers below k, and at least one input comes from layer k−1. No rule reads an ISA feature.
Evaluation order is layer order, so every input is known before a rule runs. The one-place
requirements of the world package (the old CAN rules) are sampled by the same builder over every
layer; see ``semantic_world.world.unary``.

A rule's input can also be a threshold literal on a scalar dimension, ``SCALARDIM.<n> > threshold``,
which acts like a binary layer-0 input (``docs/specs/TAXONOMY_RELATIONS.md``, Part A). One rule
uses at most one literal per scalar. Thresholds are quantiles of the scalar's model distribution,
drawn from the ``rules`` stream and rounded to 4 decimal places.

Every rule is stored as its input list and a truth table, and evaluated by table lookup,
vectorized over all objects with NumPy.

Stage d5 of ``docs/specs/WORLD_PHASE_D.md`` ("Parts") adds two kinds of input: a part property
feature ``PART.<n>.PARTPROPERTY.<m>``, whose free value is its drawn bit gated by its part and
whose rule, when determined, is ``PART.<n> AND g(...)``; and a count threshold literal
``COUNT.PART.<n> >= k``, true when the whole has the part and its count is at least ``k``. Both
are inputs at the part's layer or above. The count values are a matrix of their own, passed to
``compute`` beside the scalars; the part properties' rules are drawn from ``taxonomy:part_rules``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from statistics import NormalDist
from typing import Any

import numpy as np

from semantic_world.common.boolean import (
    TruthTable,
    apply_operator,
    dnf_literal_count,
    minimal_dnf,
    settings_array,
    shj_function,
    shj_type_of,
)
from semantic_world.taxonomy.config import (
    COUNT_TYPE,
    LABEL_PREFIX,
    PART_PROPERTY_TYPE,
    SCALAR_PREFIX,
    Config,
    ConfigError,
    RuleSampling,
    ScalarsConfig,
)
from semantic_world.taxonomy.errors import GenerationError
from semantic_world.taxonomy.expressions import (
    Expr,
    Ge,
    Gt,
    Op,
    Var,
    from_dnf,
    literal,
    random_read_once,
)
from semantic_world.taxonomy.features import (
    Feature,
    FeatureSet,
    build_features,
    count_label,
    with_parts,
)
from semantic_world.taxonomy.rule_files import ExplicitRule, RuleFile, Template, load_rule_file
from semantic_world.taxonomy.streams import Streams

MAX_TRIES = 1000
"""How many times a rule is resampled before the generator gives up on a feature."""

CONE_ENUMERATION_LIMIT = 20
"""Cones of at most this many free features are enumerated exactly; larger ones are sampled."""

MONTE_CARLO_SAMPLES = 1 << 16

RULE_FAMILIES = ("literal", "binary", "shj", "compositional", "fixed", "explicit")


# ---------------------------------------------------------------------------------------------
# Rules and rule sets
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Threshold:
    """A threshold literal ``SCALARDIM.<scalar> > threshold`` used as a rule input. It is a layer-0
    input, always free, of type ``scalar``."""

    scalar: int
    """The 1-based index of the scalar dimension."""
    threshold: float
    quantile: float
    """The threshold's quantile in the scalar's model distribution: the literal is true with
    probability ``1 - quantile`` for an independent instance."""
    prefix: str = SCALAR_PREFIX
    """The scalar's label prefix: ``SCALARDIM``, or ``PLACESCALARDIM`` in a place taxonomy."""

    def __post_init__(self) -> None:
        object.__setattr__(self, "threshold", round(float(self.threshold), 4))

    @property
    def label(self) -> str:
        return f"{self.prefix}.{self.scalar}"

    @property
    def key(self) -> str:
        return f"{self.label}>{self.threshold:.4f}"

    free = True
    layer = 0
    type = "scalar"

    def atom(self) -> Gt:
        return Gt(self.label, self.threshold)

    def values(self, scalar_values: np.ndarray) -> np.ndarray:
        """The literal's value for every row of a scalar matrix."""
        return (np.asarray(scalar_values)[:, self.scalar - 1] > self.threshold).astype(np.uint8)


@dataclass(frozen=True)
class CountThreshold:
    """A count threshold literal ``COUNT.PART.<n> >= k`` used as a rule input (stage d5,
    WM.88): true when the whole has the rich kind of part and its count is at least ``k``. It
    is an input at its part's layer, free (no rule computes it), of type ``count``."""

    part: Feature
    """The rich kind of part whose count the literal reads."""
    column: int
    """The part's column in the count matrix (its index among the rich kinds)."""
    threshold: int

    @property
    def label(self) -> str:
        return count_label(self.part)

    @property
    def key(self) -> str:
        return f"{self.label}>={self.threshold}"

    @property
    def layer(self) -> int:
        return self.part.layer

    free = True
    type = COUNT_TYPE

    def atom(self) -> Ge:
        return Ge(self.label, self.threshold)

    def values(self, counts: np.ndarray, part_values: np.ndarray) -> np.ndarray:
        """The literal's value for every row, from the count matrix (the count an entity would
        have with the part) and the part's column."""
        has = np.asarray(part_values).astype(bool)
        return ((np.asarray(counts)[:, self.column] >= self.threshold) & has).astype(np.uint8)


Input = Feature | Threshold | CountThreshold
Literal = Threshold | CountThreshold
"""The non-feature inputs: the scalar threshold literals and the count threshold literals."""


def input_key(item: Input) -> str:
    """The variable name of an input in expressions and truth tables."""
    return item.key if isinstance(item, Threshold | CountThreshold) else item.label


def input_atom(item: Input) -> Expr:
    return item.atom() if isinstance(item, Threshold | CountThreshold) else Var(item.label)


def input_sort_key(item: Input) -> tuple[int, int, float]:
    """Binary inputs first, by position; then threshold literals, by scalar and threshold; then
    count thresholds, by rich kind and threshold."""
    if isinstance(item, Threshold):
        return (1, item.scalar, item.threshold)
    if isinstance(item, CountThreshold):
        return (2, item.column, float(item.threshold))
    return (0, item.position, 0.0)


@dataclass(frozen=True)
class Rule:
    """One determined feature's rule: its inputs, truth table, and expression."""

    output: Feature
    inputs: tuple[Input, ...]
    table: TruthTable
    expression: Expr
    family: str
    shj_type: str | None
    nesting_depth: int | None
    min_dnf_literals: int

    @property
    def arity(self) -> int:
        return len(self.inputs)

    @property
    def layer(self) -> int:
        return self.output.layer

    @property
    def relevant_inputs(self) -> tuple[Input, ...]:
        return tuple(self.inputs[i] for i in self.table.relevant_inputs())

    @property
    def thresholds(self) -> tuple[Threshold, ...]:
        return tuple(i for i in self.inputs if isinstance(i, Threshold))

    @property
    def count_thresholds(self) -> tuple[CountThreshold, ...]:
        """The count threshold literals among the inputs (stage d5)."""
        return tuple(i for i in self.inputs if isinstance(i, CountThreshold))

    @property
    def input_positions(self) -> np.ndarray:
        """The matrix columns of the binary inputs (threshold literals have no column)."""
        return np.array([f.position for f in self.inputs if isinstance(f, Feature)], dtype=np.intp)

    def input_matrix(
        self,
        values: np.ndarray,
        scalar_values: np.ndarray | None,
        counts: np.ndarray | None = None,
    ) -> np.ndarray:
        """The inputs' columns for every row of a feature matrix (and scalar matrix, and count
        matrix, stage d5)."""
        columns = []
        for item in self.inputs:
            if isinstance(item, Threshold):
                if scalar_values is None:
                    raise ValueError(f"the rule for {self.output.label} needs scalar values")
                columns.append(item.values(scalar_values))
            elif isinstance(item, CountThreshold):
                if counts is None:
                    raise ValueError(f"the rule for {self.output.label} needs count values")
                columns.append(item.values(counts, values[:, item.part.position]))
            else:
                columns.append(values[:, item.position])
        return _stack(columns, values.shape[0])

    def record(
        self, include_thresholds: bool = False, include_counts: bool = False
    ) -> dict[str, Any]:
        """The entry written to ``rules.yaml``. With ``include_thresholds``, the entry lists
        its threshold literals with their thresholds (empty when it has none); with
        ``include_counts`` (a run with rich kinds of part, stage d5), its count thresholds."""
        entry = {
            "output": self.output.label,
            "layer": self.layer,
            "family": self.family,
            "shj_type": self.shj_type,
            "arity": self.arity,
            "nesting_depth": self.nesting_depth,
            "inputs": [f.label for f in self.inputs],
            "relevant_inputs": [f.label for f in self.relevant_inputs],
            "expression": str(self.expression),
            "truth_table": self.table.bit_string(),
            "min_dnf_literals": self.min_dnf_literals,
        }
        if include_thresholds:
            entry["thresholds"] = {t.label: t.threshold for t in self.thresholds}
        if include_counts:
            entry["count_thresholds"] = {c.label: c.threshold for c in self.count_thresholds}
        return entry


def canonical_key(inputs: Sequence[Input], table: TruthTable) -> tuple[tuple, tuple[int, ...]]:
    """The function of the inputs in a form independent of input order: the inputs sorted (binary
    inputs by position, then threshold literals by scalar and threshold), and the truth table
    over that order. Two rules with equal keys are identical columns."""
    order = sorted(range(len(inputs)), key=lambda i: input_sort_key(inputs[i]))
    new_index = {old: new for new, old in enumerate(order)}
    permutation = [new_index[i] for i in range(len(inputs))]
    return (
        tuple(input_sort_key(inputs[i]) for i in order),
        table.permute_inputs(permutation).bits,
    )


@dataclass(frozen=True)
class RuleSet:
    """The global rule set, in evaluation order, over a feature layout."""

    features: FeatureSet
    rules: tuple[Rule, ...]
    warnings: tuple[str, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "_by_output", {r.output.label: r for r in self.rules})

    def rule_for(self, feature: Feature | str) -> Rule:
        label = feature if isinstance(feature, str) else feature.label
        try:
            return self._by_output[label]  # type: ignore[attr-defined]
        except KeyError:
            raise KeyError(f"{label} has no rule") from None

    def compute(
        self,
        free_values: np.ndarray,
        scalar_values: np.ndarray | None = None,
        counts: np.ndarray | None = None,
    ) -> np.ndarray:
        """Compute every non-ISA feature from the free features (and the scalar values, when
        any rule reads a threshold literal, and the counts, when any rule reads a count
        threshold, stage d5).

        ``free_values`` has shape ``(n, free count)`` in free-feature order (the free part
        properties' raw bits last), ``scalar_values`` shape ``(n, scalar count)``, and
        ``counts`` shape ``(n, rich kinds)``: the count each row would have with the part. The
        result has shape ``(n, feature count)`` in matrix order (PROPERTY, PART, the part
        properties), dtype ``uint8``, with every part property gated by its part.
        """
        return compute_features(self.features, self.rules, free_values, scalar_values, counts)

    def cone(self, feature: Feature | str) -> tuple[Feature, ...]:
        """The free binary features a feature depends on, directly or through other determined
        features, in free-feature order."""
        return cone_of(
            feature if isinstance(feature, Feature) else self.features[feature], self._by_output
        )  # type: ignore[attr-defined]

    def thresholds_of(self, feature: Feature | str) -> tuple[Threshold, ...]:
        """The threshold literals a feature depends on, directly or through other determined
        features, by scalar and threshold."""
        return threshold_cone_of(
            feature if isinstance(feature, Feature) else self.features[feature], self._by_output
        )  # type: ignore[attr-defined]

    def count_thresholds_of(self, feature: Feature | str) -> tuple[CountThreshold, ...]:
        """The count threshold literals a feature depends on, directly or through other
        determined features (stage d5), by rich kind and threshold."""
        return count_cone_of(
            feature if isinstance(feature, Feature) else self.features[feature], self._by_output
        )  # type: ignore[attr-defined]

    @property
    def has_thresholds(self) -> bool:
        return any(rule.thresholds for rule in self.rules)

    @property
    def has_count_thresholds(self) -> bool:
        return any(rule.count_thresholds for rule in self.rules)

    def records(self) -> list[dict[str, Any]]:
        """The ``rules.yaml`` entries. Threshold lists are included when the run has scalars,
        count threshold lists when it has rich kinds of part."""
        include = self.features.scalar_count > 0
        counts = self.features.has_parts
        return [
            rule.record(include_thresholds=include, include_counts=counts) for rule in self.rules
        ]

    def expected_true_proportion(self, rule: Rule | str) -> float:
        """See :func:`expected_true_proportion`. Sampling, when needed, uses a fixed seed."""
        if isinstance(rule, str):
            rule = self.rule_for(rule)
        return expected_true_proportion(
            self.features,
            self._by_output,
            rule,
            np.random.default_rng(0),  # type: ignore[attr-defined]
        )


def compute_features(
    features: FeatureSet,
    rules: Sequence[Rule],
    free_values: np.ndarray,
    scalar_values: np.ndarray | None = None,
    counts: np.ndarray | None = None,
) -> np.ndarray:
    """Set the free columns, then evaluate the rules layer by layer; after each layer, gate the
    free part properties whose part is at that layer (stage d5), so that a rule above reads
    the gated value. The rules may come in any order that respects the layers."""
    values = np.asarray(free_values)
    free_positions = features.free_positions
    if values.ndim != 2 or values.shape[1] != len(free_positions):
        raise ValueError(
            f"expected an array of shape (n, {len(free_positions)}), got {values.shape}"
        )
    if scalar_values is not None:
        scalar_values = np.asarray(scalar_values, dtype=float)
        if scalar_values.shape != (values.shape[0], features.scalar_count):
            raise ValueError(
                f"expected scalar values of shape ({values.shape[0]}, {features.scalar_count}), "
                f"got {scalar_values.shape}"
            )
    if counts is not None:
        counts = np.asarray(counts)
        if counts.shape != (values.shape[0], len(features.rich_parts)):
            raise ValueError(
                f"expected counts of shape ({values.shape[0]}, {len(features.rich_parts)}), "
                f"got {counts.shape}"
            )
    out = np.zeros((values.shape[0], len(features)), dtype=np.uint8)
    out[:, free_positions] = values.astype(np.uint8)
    gates = features.part_free
    if not gates:
        for rule in rules:
            out[:, rule.output.position] = rule.table.evaluate(
                rule.input_matrix(out, scalar_values, counts)
            )
        return out

    def gate(layer: int) -> None:
        for feature in gates:
            if feature.layer == layer:
                assert feature.gate is not None
                out[:, feature.position] &= out[:, feature.gate.position]

    gate(0)
    gated_through = 0
    for rule in sorted(rules, key=lambda r: r.layer):
        while gated_through < rule.layer - 1:
            gated_through += 1
            gate(gated_through)
        out[:, rule.output.position] = rule.table.evaluate(
            rule.input_matrix(out, scalar_values, counts)
        )
    for layer in range(gated_through + 1, features.layers + 1):
        gate(layer)
    return out


def _stack(columns: list[np.ndarray], rows: int) -> np.ndarray:
    if not columns:
        return np.zeros((rows, 0), dtype=np.uint8)
    return np.stack(columns, axis=1)


def evaluate_feature(
    feature: Input,
    free_values: np.ndarray,
    features: FeatureSet,
    rules_by_output: Mapping[str, Rule],
    cache: dict[str, np.ndarray],
    literal_values: Mapping[str, np.ndarray] | None = None,
    scalar_values: np.ndarray | None = None,
    counts: np.ndarray | None = None,
) -> np.ndarray:
    """One feature's column from a free-feature matrix, computing only the rules it needs.

    A threshold literal takes its column from ``literal_values`` (by its key) when given, and
    otherwise from ``scalar_values``. A count threshold (stage d5) takes the bits of "the count
    with the part is at least k" from ``literal_values`` when given, and otherwise from
    ``counts``, and gates them by its part's column; a free part property's raw bit is gated by
    its part's column too.
    """
    if isinstance(feature, Threshold):
        if literal_values is not None and feature.key in literal_values:
            return np.asarray(literal_values[feature.key], dtype=np.uint8)
        if scalar_values is None:
            raise ValueError(f"no values for the threshold literal {feature.key}")
        return feature.values(scalar_values)
    if isinstance(feature, CountThreshold):
        has = evaluate_feature(
            feature.part,
            free_values,
            features,
            rules_by_output,
            cache,
            literal_values,
            scalar_values,
            counts,
        )
        if literal_values is not None and feature.key in literal_values:
            enough = np.asarray(literal_values[feature.key], dtype=np.uint8)
        elif counts is not None:
            enough = (np.asarray(counts)[:, feature.column] >= feature.threshold).astype(np.uint8)
        else:
            raise ValueError(f"no values for the count threshold {feature.key}")
        return enough & has
    if feature.free:
        column = free_values[:, features.free.index(feature)]
        if feature.gate is None:
            return column
        if feature.label not in cache:
            gate = evaluate_feature(
                feature.gate,
                free_values,
                features,
                rules_by_output,
                cache,
                literal_values,
                scalar_values,
                counts,
            )
            cache[feature.label] = np.asarray(column, dtype=np.uint8) & gate
        return cache[feature.label]
    if feature.label not in cache:
        rule = rules_by_output[feature.label]
        columns = [
            evaluate_feature(
                f,
                free_values,
                features,
                rules_by_output,
                cache,
                literal_values,
                scalar_values,
                counts,
            )
            for f in rule.inputs
        ]
        cache[feature.label] = rule.table.evaluate(_stack(columns, free_values.shape[0]))
    return cache[feature.label]


def expected_true_proportion(
    features: FeatureSet, rules_by_output: Mapping[str, Rule], rule: Rule, rng: np.random.Generator
) -> float:
    """The probability that the rule's output is 1 when every free feature is drawn
    independently at its base rate, and every threshold literal is an independent input that is
    true with probability ``1 - quantile``.

    The rule's cone (the free features and threshold literals it depends on, directly or through
    other determined features) is enumerated exactly when it has at most
    ``CONE_ENUMERATION_LIMIT`` members, and sampled with ``rng`` otherwise. ``rules_by_output``
    must hold the rules of every determined input.
    """
    cone: dict[int, Feature] = {}
    literals: dict[str, Literal] = {}
    for f in rule.inputs:
        for g in cone_of(f, rules_by_output):
            cone[g.position] = g
        for t in threshold_cone_of(f, rules_by_output):
            literals[t.key] = t
        for c in count_cone_of(f, rules_by_output):
            literals[c.key] = c
    cone_features = [cone[p] for p in sorted(cone)]
    thresholds = sorted(literals.values(), key=input_sort_key)
    # a count threshold's "at least k with the part" is true at the share of the typical counts
    # that reach k (the exceptions left aside); its part is in the cone and gates it
    rates = np.array(
        [f.base_rate for f in cone_features]
        + [
            1.0 - t.quantile
            if isinstance(t, Threshold)
            else _count_rate(features.count_values, t.threshold)
            for t in thresholds
        ],
        dtype=float,
    )
    free = features.free
    columns = [free.index(f) for f in cone_features]
    size = len(cone_features) + len(thresholds)
    if size <= CONE_ENUMERATION_LIMIT:
        grid = settings_array(size)
        weights = np.prod(np.where(grid == 1, rates, 1 - rates), axis=1)
    else:
        grid = (rng.random((MONTE_CARLO_SAMPLES, size)) < rates).astype(np.uint8)
        weights = np.full(grid.shape[0], 1 / grid.shape[0])
    free_values = np.zeros((grid.shape[0], len(free)), dtype=np.uint8)
    free_values[:, columns] = grid[:, : len(cone_features)]
    literal_values = {t.key: grid[:, len(cone_features) + j] for j, t in enumerate(thresholds)}
    cache: dict[str, np.ndarray] = {}
    inputs = _stack(
        [
            evaluate_feature(f, free_values, features, rules_by_output, cache, literal_values)
            for f in rule.inputs
        ],
        grid.shape[0],
    )
    return float(np.sum(weights * rule.table.evaluate(inputs)))


def _count_rate(count_values: Sequence[int], threshold: int) -> float:
    """The share of the typical counts that reach a threshold: the rate at which "at least k
    with the part" holds when the typical count is drawn with equal weights."""
    if not count_values:
        return 0.0
    return sum(1 for c in count_values if c >= threshold) / len(count_values)


def _inputs_reached(feature: Input, rules_by_output: Mapping[str, Rule]) -> list[Input]:
    """Every input a feature depends on, transitively: through the rules of the determined
    features, through the gates of the part properties, and through the parts of the count
    thresholds (stage d5). The feature itself is included."""
    found: list[Input] = []
    stack: list[Input] = [feature]
    seen: set[str] = set()
    while stack:
        current = stack.pop()
        key = input_key(current)
        if key in seen:
            continue
        seen.add(key)
        found.append(current)
        if isinstance(current, Threshold):
            continue
        if isinstance(current, CountThreshold):
            stack.append(current.part)
        elif current.free:
            if current.gate is not None:
                stack.append(current.gate)
        else:
            stack.extend(rules_by_output[current.label].inputs)
    return found


def cone_of(feature: Input, rules_by_output: Mapping[str, Rule]) -> tuple[Feature, ...]:
    """The free binary features a feature depends on, transitively, in free-feature order
    (a free part property's raw bit and its part both count, stage d5)."""
    found = {
        item.position: item
        for item in _inputs_reached(feature, rules_by_output)
        if isinstance(item, Feature) and item.free
    }
    return tuple(found[p] for p in sorted(found))


def threshold_cone_of(feature: Input, rules_by_output: Mapping[str, Rule]) -> tuple[Threshold, ...]:
    """The threshold literals a feature depends on, transitively, by scalar and threshold."""
    found = [
        item for item in _inputs_reached(feature, rules_by_output) if isinstance(item, Threshold)
    ]
    return tuple(sorted(found, key=input_sort_key))


def count_cone_of(
    feature: Input, rules_by_output: Mapping[str, Rule]
) -> tuple[CountThreshold, ...]:
    """The count threshold literals a feature depends on, transitively (stage d5), by rich
    kind and threshold."""
    found = [
        item
        for item in _inputs_reached(feature, rules_by_output)
        if isinstance(item, CountThreshold)
    ]
    return tuple(sorted(found, key=input_sort_key))


def model_quantile_threshold(scalars: ScalarsConfig, quantile: float) -> float:
    """The threshold at a quantile of the scalar model distribution, rounded to 4 decimals."""
    return round(NormalDist(0.0, scalars.model_std).inv_cdf(quantile), 4)


def model_quantile_of(scalars: ScalarsConfig, threshold: float) -> float:
    """The quantile of a threshold in the scalar model distribution."""
    return NormalDist(0.0, scalars.model_std).cdf(threshold)


# ---------------------------------------------------------------------------------------------
# Building
# ---------------------------------------------------------------------------------------------


def generate_rules(config: Config, streams: Streams) -> RuleSet:
    """Lay out the features and build the rule set. Draws from the ``rules`` stream (and the
    ``base_rates`` stream when base-rate heterogeneity is on); with rich kinds of part (stage
    d5), the part properties' layout from ``parts`` and their rules from ``part_rules``."""
    features = with_parts(build_features(config, streams), config, streams)
    return build_rules(config, features, streams)


def build_rules(config: Config, features: FeatureSet, streams: Streams) -> RuleSet:
    rule_file = None
    if config.rules.source == "file":
        path = config.rule_file_path()
        assert path is not None
        rule_file = load_rule_file(path)
    return _Builder(config, features, streams.rules, rule_file, streams.part_rules).build()


@dataclass(frozen=True)
class FunctionDraw:
    """A sampled Boolean function over given atoms: what the rule and constraint samplers share."""

    expression: Expr
    table: TruthTable
    family: str
    shj_type: str | None
    nesting_depth: int | None


def build_function(
    rng: np.random.Generator, sampling: RuleSampling, atoms: Sequence[Expr], keys: Sequence[str]
) -> FunctionDraw:
    """Sample a function of the given atoms by their number: a literal, a binary function with
    an operator from the mix, an SHJ type or a compositional formula for three, and a read-once
    formula for more. Each input is negated with the negation probability."""
    p = sampling.negation_probability
    n = len(atoms)
    if n == 1:
        negated = bool(rng.random() < p)
        return FunctionDraw(
            literal(atoms[0], negated),
            TruthTable.from_function(1, lambda x: x[0] ^ int(negated)),
            "literal",
            None,
            None,
        )
    if n == 2:
        operator = _draw(rng, sampling.operator_mix)
        negated = [bool(v) for v in rng.random(2) < p]
        expression = Op(
            operator, tuple(literal(a, ng) for a, ng in zip(atoms, negated, strict=True))
        )
        table = TruthTable.from_function(
            2,
            lambda x: apply_operator(
                operator, [v ^ int(ng) for v, ng in zip(x, negated, strict=True)]
            ),
        )
        return FunctionDraw(expression, table, "binary", None, None)
    if n == 3:
        family = _draw(rng, sampling.arity_3_families)
        if family != "compositional":
            permutation = [int(i) for i in rng.permutation(3)]
            negations = [bool(v) for v in rng.random(3) < p]
            table = shj_function(family, permutation, negations)
            return FunctionDraw(from_dnf(minimal_dnf(table), atoms), table, "shj", family, None)
    depth = _draw(rng, sampling.nesting_depth)
    expression = random_read_once(atoms, depth, sampling.operator_mix, p, rng)
    return FunctionDraw(
        expression, expression.truth_table(keys), "compositional", None, expression.depth()
    )


@dataclass(frozen=True)
class CountEntry:
    """A rich kind of part's count in an input pool (stage d5): a count threshold is drawn
    from it when it is picked."""

    part: Feature
    column: int

    @property
    def layer(self) -> int:
        return self.part.layer

    type = COUNT_TYPE


PoolEntry = Feature | int | CountEntry


def _entry_layer(entry: PoolEntry) -> int:
    """The layer of a pool entry: a scalar dimension is a layer-0 input."""
    return 0 if isinstance(entry, int) else entry.layer


def entry_weight(entry: PoolEntry, sampling: RuleSampling) -> float:
    """The weight of a pool entry in a draw of inputs: ``scalar`` for a scalar dimension,
    ``count`` for a count, and the feature's type otherwise."""
    if isinstance(entry, int):
        return sampling.scalar_weight
    if isinstance(entry, CountEntry):
        return sampling.count_weight
    if entry.type == PART_PROPERTY_TYPE:
        return sampling.part_property_weight
    return sampling.input_type_weights[entry.type]


def count_entries(features: FeatureSet, sampling: RuleSampling) -> list[CountEntry]:
    """The count entries of a feature set with rich kinds of part, when the count weight is
    positive and some count threshold exists (more than one count value)."""
    if not features.has_parts or sampling.count_weight <= 0 or not features.count_thresholds:
        return []
    return [CountEntry(part, j) for j, part in enumerate(features.rich_parts)]


def part_property_entries(features: FeatureSet, sampling: RuleSampling) -> list[Feature]:
    """The part property features as pool entries, when their weight is positive."""
    if sampling.part_property_weight <= 0:
        return []
    return [f for f in features.features if f.type == PART_PROPERTY_TYPE]


def _draw(rng: np.random.Generator, weights: Mapping[Any, float]) -> Any:
    keys = list(weights)
    values = np.array([weights[k] for k in keys], dtype=float)
    return keys[int(rng.choice(len(keys), p=values / values.sum()))]


class _Builder:
    def __init__(
        self,
        config: Config,
        features: FeatureSet,
        rng: np.random.Generator,
        rule_file: RuleFile | None,
        rng_parts: np.random.Generator | None = None,
    ) -> None:
        self.config = config
        self.features = features
        self.rng = rng
        self.rng_rules = rng
        self.rng_parts = rng_parts
        self.rule_file = rule_file
        self.allow_duplicates = config.rules.allow_duplicate_rules
        self.variance_bound = config.rules.variance_bound
        self.rules: dict[str, Rule] = {}
        self.keys: dict[tuple, str] = {}
        self.warnings: list[str] = list(features.warnings)
        self.scalars = config.scalars

    # Entry point -----------------------------------------------------------------------------

    def build(self) -> RuleSet:
        """The rules in evaluation order: the taxonomy's determined features from the ``rules``
        stream, and the determined part properties (stage d5) from the ``part_rules`` stream,
        each drawn where the layer order reaches it."""
        explicit = self._explicit_rules()
        self._check_templates()
        ordered: list[Rule] = []
        for feature in self.features.determined:
            if feature.gate is not None:
                if feature.label in explicit:
                    assert self.rule_file is not None
                    raise ConfigError(
                        self.rule_file.source,
                        "rules",
                        f"{feature.label} is a part property; a part property's rule is drawn, "
                        f"not given",
                    )
                rule = self._sample_part_property(feature)
            else:
                rule = explicit.get(feature.label) or self._sample(feature)
            self.rules[feature.label] = rule
            ordered.append(rule)
        return RuleSet(self.features, tuple(ordered), tuple(self.warnings))

    # Explicit rules ----------------------------------------------------------------------------

    def _explicit_rules(self) -> dict[str, Rule]:
        if self.rule_file is None:
            return {}
        result: dict[str, Rule] = {}
        for explicit in self.rule_file.explicit:
            rule = self._explicit_rule(explicit)
            key = canonical_key(rule.inputs, rule.table)
            if key in self.keys and not self.allow_duplicates:
                raise ConfigError(
                    self.rule_file.source,
                    f"{explicit.field}.expression",
                    f"is the same function of the same inputs as the rule for {self.keys[key]}; "
                    f"set rules.allow_duplicate_rules to allow duplicate rules",
                )
            self.keys[key] = rule.output.label
            result[rule.output.label] = rule
        return result

    def _explicit_rule(self, explicit: ExplicitRule) -> Rule:
        assert self.rule_file is not None
        source = self.rule_file.source

        def error(key: str, message: str) -> ConfigError:
            return ConfigError(source, f"{explicit.field}.{key}", message)

        if explicit.output not in self.features:
            raise error("output", f"unknown feature {explicit.output}")
        output = self.features[explicit.output]
        if output.free:
            raise error(
                "output", f"{output.label} is a free feature; only determined features have rules"
            )
        inputs: list[Input] = []
        for atom in explicit.expression.atoms():
            if isinstance(atom, Gt):
                inputs.append(self._explicit_threshold(atom, error))
                continue
            if isinstance(atom, Ge):
                inputs.append(self._explicit_count(atom, error))
                continue
            name = atom.name
            if name.startswith("ISA."):
                raise error("expression", f"reads {name}; no rule may read an ISA feature")
            if name.startswith(f"{self.features.scalar_prefix}."):
                raise error(
                    "expression",
                    f"reads the scalar {name} without a threshold; write {name} > x or {name} <= x",
                )
            if name not in self.features:
                raise error("expression", f"reads unknown feature {name}")
            inputs.append(self.features[name])
        scalars_used = [i.scalar for i in inputs if isinstance(i, Threshold)]
        if len(set(scalars_used)) != len(scalars_used):
            raise error("expression", "uses more than one threshold literal on the same scalar")
        counts_used = [i.column for i in inputs if isinstance(i, CountThreshold)]
        if len(set(counts_used)) != len(counts_used):
            raise error("expression", "uses more than one count threshold on the same count")
        above = [f.label for f in inputs if f.layer >= output.layer]
        if above:
            raise error(
                "expression",
                f"{output.label} is at layer {output.layer} but reads {above}, which are not "
                f"below layer {output.layer}",
            )
        if not any(f.layer == output.layer - 1 for f in inputs):
            raise error(
                "expression",
                f"{output.label} is at layer {output.layer} but reads no feature from "
                f"layer {output.layer - 1}",
            )
        labels = [input_key(i) for i in inputs]
        table = explicit.expression.truth_table(labels)
        return Rule(
            output=output,
            inputs=tuple(inputs),
            table=table,
            expression=explicit.expression,
            family="explicit",
            shj_type=shj_type_of(table) if len(inputs) == 3 else None,
            nesting_depth=explicit.expression.depth(),
            min_dnf_literals=dnf_literal_count(table),
        )

    def _explicit_threshold(self, atom: Gt, error) -> Threshold:
        prefix, _, number = atom.scalar.partition(".")
        if (
            prefix != self.features.scalar_prefix
            or not number.isdigit()
            or not 1 <= int(number) <= self.scalars.count
        ):
            raise error(
                "expression",
                f"reads unknown scalar {atom.scalar}; the run has {self.scalars.count} scalars",
            )
        return Threshold(
            int(number),
            atom.threshold,
            model_quantile_of(self.scalars, atom.threshold),
            self.features.scalar_prefix,
        )

    def _explicit_count(self, atom: Ge, error) -> CountThreshold:
        labels = self.features.count_labels
        if atom.count not in labels:
            raise error(
                "expression",
                f"reads unknown count {atom.count}; the run has the counts "
                f"{', '.join(labels) or 'of no rich kind of part'}",
            )
        if atom.threshold not in self.features.count_thresholds:
            raise error(
                "expression",
                f"reads {atom.count} at the threshold {atom.threshold}; the thresholds are "
                f"{list(self.features.count_thresholds)}",
            )
        column = labels.index(atom.count)
        return CountThreshold(self.features.rich_parts[column], column, atom.threshold)

    # Templates -----------------------------------------------------------------------------------

    def _check_templates(self) -> None:
        """Every template's arity must fit the smallest input pool of a type it applies to."""
        if self.rule_file is None:
            return
        for i, template in enumerate(self.rule_file.templates):
            if template.weight == 0:
                continue
            for feature_type in template.applies_to:
                outputs = [f for f in self.features.of_type(feature_type) if not f.free]
                if not outputs:
                    continue
                sampling = self.config.rules.sampling_for(feature_type)
                pool = self._pool(min(outputs, key=lambda f: f.layer), sampling)
                if template.max_arity > len(pool):
                    raise ConfigError(
                        self.rule_file.source,
                        f"templates[{i}].arity",
                        f"the template has arity {template.max_arity}, but a rule for a "
                        f"{LABEL_PREFIX[feature_type]} feature can read at most {len(pool)} "
                        f"features",
                    )

    # Sampling ------------------------------------------------------------------------------------

    def _sample(self, output: Feature) -> Rule:
        sampling = self.config.rules.sampling_for(output.type)
        duplicates = 0
        closest: tuple[float, float] | None = None
        for _ in range(MAX_TRIES):
            if self.rule_file is not None:
                rule = self._from_template(output, sampling)
            else:
                rule = self._automatic(output, sampling)
            key = canonical_key(rule.inputs, rule.table)
            if key in self.keys and not self.allow_duplicates:
                duplicates += 1
                continue
            if self.variance_bound is not None:
                low, high = self.variance_bound
                proportion = self.expected_true_proportion(rule)
                if not low <= proportion <= high:
                    distance = max(low - proportion, proportion - high)
                    if closest is None or distance < closest[0]:
                        closest = (distance, proportion)
                    continue
            self.keys[key] = output.label
            return rule
        reasons = []
        if duplicates:
            reasons.append(
                f"{duplicates} candidates duplicated an existing rule (set "
                f"rules.allow_duplicate_rules, or enlarge the input pool or the arity range)"
            )
        if closest is not None:
            low, high = self.variance_bound  # type: ignore[misc]
            reasons.append(
                f"the closest expected proportion of true outputs was {closest[1]:.4f}, outside "
                f"rules.variance_bound [{low}, {high}] (loosen the bound, or change the base rates "
                f"or the rule complexity)"
            )
        raise GenerationError(
            f"could not sample a rule for {output.label} in {MAX_TRIES} tries: "
            + "; ".join(reasons)
        )

    def _sample_part_property(self, output: Feature) -> Rule:
        """A determined part property's rule (stage d5, WM.87): ``PART.<n> AND g(...)``, with
        ``g`` drawn as any rule is, over the inputs below the output's layer other than the part
        itself, from the ``part_rules`` stream. The duplicate check applies to the whole rule;
        the variance bound applies to ``g``, the proportion of wholes with the part whose part
        has the property, since the part's own rate caps the whole."""
        if self.rng_parts is None:
            raise GenerationError(
                f"the rule for the part property {output.label} needs the part_rules stream"
            )
        gate = output.gate
        assert gate is not None
        sampling = self.config.rules.sampling_for(PART_PROPERTY_TYPE)
        self.rng = self.rng_parts
        try:
            duplicates = 0
            closest: tuple[float, float] | None = None
            for _ in range(MAX_TRIES):
                arity = _draw(self.rng, sampling.arity)
                inputs = self._choose_inputs(
                    output,
                    arity,
                    sampling,
                    exclude=gate,
                    need_previous=gate.layer != output.layer - 1,
                )
                draw = build_function(
                    self.rng,
                    sampling,
                    [input_atom(i) for i in inputs],
                    [input_key(i) for i in inputs],
                )
                g = self._finish(
                    output,
                    inputs,
                    draw.expression,
                    draw.table,
                    draw.family,
                    draw.shj_type,
                    draw.nesting_depth,
                )
                all_inputs: tuple[Input, ...] = (gate, *inputs)
                expression = Op("AND", (Var(gate.label), draw.expression))
                table = expression.truth_table([input_key(i) for i in all_inputs])
                rule = self._finish(
                    output,
                    all_inputs,
                    expression,
                    table,
                    draw.family,
                    draw.shj_type,
                    expression.depth(),
                )
                key = canonical_key(rule.inputs, rule.table)
                if key in self.keys and not self.allow_duplicates:
                    duplicates += 1
                    continue
                if self.variance_bound is not None:
                    low, high = self.variance_bound
                    proportion = self.expected_true_proportion(g)
                    if not low <= proportion <= high:
                        distance = max(low - proportion, proportion - high)
                        if closest is None or distance < closest[0]:
                            closest = (distance, proportion)
                        continue
                self.keys[key] = output.label
                return rule
        finally:
            self.rng = self.rng_rules
        reasons = []
        if duplicates:
            reasons.append(f"{duplicates} candidates duplicated an existing rule")
        if closest is not None:
            low, high = self.variance_bound  # type: ignore[misc]
            reasons.append(
                f"the closest expected proportion of parts with the property was {closest[1]:.4f}, "
                f"outside rules.variance_bound [{low}, {high}]"
            )
        raise GenerationError(
            f"could not sample a rule for the part property {output.label} in {MAX_TRIES} tries: "
            + "; ".join(reasons)
        )

    def _pool(
        self, output: Feature, sampling: RuleSampling, exclude: Feature | None = None
    ) -> list[PoolEntry]:
        """The inputs a rule for ``output`` may read: features of the layers below in feature
        order (the part properties among them, stage d5, at their parts' layers), then the
        scalar dimensions (as indices) when scalars are on with a positive weight, then the
        counts of the rich kinds of part below the output's layer. ``exclude`` leaves one
        feature out (a part property's own part, which its rule reads anyway)."""
        types = sampling.input_types
        pool: list[PoolEntry] = [
            f
            for f in self.features.features
            if f.type in types and f.layer < output.layer and f is not exclude
        ]
        pool.extend(
            f
            for f in part_property_entries(self.features, sampling)
            if f.layer < output.layer and f is not exclude
        )
        if self.scalars.count and sampling.scalar_weight > 0:
            pool.extend(range(1, self.scalars.count + 1))
        pool.extend(e for e in count_entries(self.features, sampling) if e.layer < output.layer)
        return pool

    def _choose_inputs(
        self,
        output: Feature,
        arity: int,
        sampling: RuleSampling,
        exclude: Feature | None = None,
        need_previous: bool = True,
    ) -> tuple[Input, ...]:
        pool = self._pool(output, sampling, exclude)
        if len(pool) < arity:
            raise GenerationError(
                f"a rule for {output.label} needs {arity} inputs but only {len(pool)} inputs are "
                f"eligible; lower the arity or loosen rules.input_type_weights"
            )
        chosen: list[PoolEntry] = []
        if need_previous:
            previous = [c for c in pool if _entry_layer(c) == output.layer - 1]
            if not previous:
                raise GenerationError(
                    f"a rule for {output.label} at layer {output.layer} needs an input from layer "
                    f"{output.layer - 1}, but no eligible feature is at that layer; loosen "
                    f"rules.input_type_weights or lower rules.max_chain_depth"
                )
            chosen.append(self._weighted_pick(previous, sampling, 1)[0])
        remaining = [c for c in pool if c not in chosen]
        chosen.extend(self._weighted_pick(remaining, sampling, arity - len(chosen)))
        return self._inputs_of(chosen)

    def _inputs_of(self, chosen: Sequence[PoolEntry]) -> tuple[Input, ...]:
        """The inputs of chosen pool entries: features by position, then thresholds by scalar,
        then count thresholds by rich kind, with the thresholds drawn in that order."""
        binary = sorted((c for c in chosen if isinstance(c, Feature)), key=lambda f: f.position)
        thresholds = [
            self._draw_threshold(n) for n in sorted(c for c in chosen if isinstance(c, int))
        ]
        counts = [
            self._draw_count(e)
            for e in sorted(
                (c for c in chosen if isinstance(c, CountEntry)), key=lambda e: e.column
            )
        ]
        return tuple(binary) + tuple(thresholds) + tuple(counts)

    def _draw_count(self, entry: CountEntry) -> CountThreshold:
        """A count threshold on a rich kind of part: ``k`` uniformly among the thresholds."""
        thresholds = self.features.count_thresholds
        k = thresholds[int(self.rng.integers(len(thresholds)))]
        return CountThreshold(entry.part, entry.column, k)

    def _draw_threshold(self, scalar: int) -> Threshold:
        low, high = self.scalars.threshold_quantiles
        quantile = float(self.rng.uniform(low, high))
        return Threshold(
            scalar,
            model_quantile_threshold(self.scalars, quantile),
            quantile,
            self.features.scalar_prefix,
        )

    def _weighted_pick(
        self, candidates: list[PoolEntry], sampling: RuleSampling, count: int
    ) -> list[PoolEntry]:
        if count == 0:
            return []
        p = np.array([entry_weight(c, sampling) for c in candidates], dtype=float)
        if not (p > 0).sum() >= count:
            raise GenerationError(
                f"a rule needs {count} inputs but only {int((p > 0).sum())} eligible inputs have "
                f"a positive weight; loosen rules.input_type_weights"
            )
        picks = self.rng.choice(len(candidates), size=count, replace=False, p=p / p.sum())
        return [candidates[int(i)] for i in picks]

    def _automatic(self, output: Feature, sampling: RuleSampling) -> Rule:
        arity = _draw(self.rng, sampling.arity)
        inputs = self._choose_inputs(output, arity, sampling)
        draw = build_function(
            self.rng, sampling, [input_atom(i) for i in inputs], [input_key(i) for i in inputs]
        )
        return self._finish(
            output,
            inputs,
            draw.expression,
            draw.table,
            draw.family,
            draw.shj_type,
            draw.nesting_depth,
        )

    def _from_template(self, output: Feature, sampling: RuleSampling) -> Rule:
        assert self.rule_file is not None
        templates = self.rule_file.templates_for(output.type)
        if not templates or all(t.weight == 0 for t in templates):
            raise ConfigError(
                self.rule_file.source,
                "templates",
                f"no template with positive weight applies to {LABEL_PREFIX[output.type]} "
                f"features, and {output.label} has no explicit rule",
            )
        template: Template = templates[
            _draw(self.rng, {i: t.weight for i, t in enumerate(templates)})
        ]
        p = (
            sampling.negation_probability
            if template.negation_probability is None
            else template.negation_probability
        )
        inputs = self._choose_inputs(output, template.max_arity, sampling)
        if template.family == "literal":
            return self._literal(output, inputs, p)
        if template.family == "shj":
            assert template.shj_type is not None
            return self._shj(output, inputs, template.shj_type, p)
        if template.family == "fixed":
            assert template.operator is not None
            if len(inputs) == 2:
                return self._binary(output, inputs, template.operator, p, "fixed")
            return self._flat(output, inputs, template.operator, p)
        operators = template.operators or sampling.operator_mix
        depth = _draw(self.rng, template.nesting_depth or sampling.nesting_depth)
        return self._compositional(output, inputs, depth, operators, p)

    # Rule constructors ---------------------------------------------------------------------------

    def _finish(
        self,
        output: Feature,
        inputs: tuple[Input, ...],
        expression: Expr,
        table: TruthTable,
        family: str,
        shj_type: str | None,
        nesting_depth: int | None,
    ) -> Rule:
        return Rule(
            output,
            inputs,
            table,
            expression,
            family,
            shj_type,
            nesting_depth,
            dnf_literal_count(table),
        )

    def _literal(self, output: Feature, inputs: tuple[Input, ...], p: float) -> Rule:
        negated = bool(self.rng.random() < p)
        expression = literal(input_atom(inputs[0]), negated)
        table = TruthTable.from_function(1, lambda x: x[0] ^ int(negated))
        return self._finish(output, inputs, expression, table, "literal", None, None)

    def _binary(
        self, output: Feature, inputs: tuple[Input, ...], operator: str, p: float, family: str
    ) -> Rule:
        negated = [bool(v) for v in self.rng.random(2) < p]
        expression = Op(
            operator,
            tuple(literal(input_atom(f), n) for f, n in zip(inputs, negated, strict=True)),
        )
        table = TruthTable.from_function(
            2,
            lambda x: apply_operator(
                operator, [v ^ int(n) for v, n in zip(x, negated, strict=True)]
            ),
        )
        return self._finish(output, inputs, expression, table, family, None, None)

    def _flat(self, output: Feature, inputs: tuple[Input, ...], operator: str, p: float) -> Rule:
        negated = [bool(v) for v in self.rng.random(len(inputs)) < p]
        expression = Op(
            operator,
            tuple(literal(input_atom(f), n) for f, n in zip(inputs, negated, strict=True)),
        )
        table = expression.truth_table([input_key(f) for f in inputs])
        return self._finish(output, inputs, expression, table, "fixed", None, 1)

    def _shj(self, output: Feature, inputs: tuple[Input, ...], shj_type: str, p: float) -> Rule:
        permutation = [int(i) for i in self.rng.permutation(3)]
        negations = [bool(v) for v in self.rng.random(3) < p]
        table = shj_function(shj_type, permutation, negations)
        expression = from_dnf(minimal_dnf(table), [input_atom(f) for f in inputs])
        return self._finish(output, inputs, expression, table, "shj", shj_type, None)

    def _compositional(
        self,
        output: Feature,
        inputs: tuple[Input, ...],
        depth: int,
        operators: Mapping[str, float],
        p: float,
    ) -> Rule:
        atoms = [input_atom(f) for f in inputs]
        expression = random_read_once(atoms, depth, operators, p, self.rng)
        table = expression.truth_table([input_key(f) for f in inputs])
        return self._finish(
            output, inputs, expression, table, "compositional", None, expression.depth()
        )

    # The variance bound ------------------------------------------------------------------------

    def expected_true_proportion(self, rule: Rule) -> float:
        return expected_true_proportion(self.features, self.rules, rule, self.rng)
