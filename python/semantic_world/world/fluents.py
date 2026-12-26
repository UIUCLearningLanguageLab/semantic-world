"""Fluents: Boolean facts that events change (``docs/specs/WORLD_AND_LANGUAGE.md``, "Fluents").

A world has ``fluents.count`` fluents ``BOOLFL.1`` to ``BOOLFL.n``. The first ones are base
fluents, with an initial rate drawn from ``fluents.initial_rates`` and an initial value drawn per
entity at that rate. The last ``fluents.derived_proportion`` of them are derived: each has a rule
that reads at least one fluent of the layer below, and may also read static features, threshold
literals on scalars, and, since stage b2, threshold literals on numeric fluents (``NUMFL.1 >
0.75``, at a point of the fluent's range drawn from the fractions of
``event_types.preconditions.numeric_thresholds``, weighed in the input pool by
``numeric_fluents.rule_weight``). Rule complexity comes from the
taxonomy's rule settings. Rules and rates draw from ``world:fluents``; initial values draw from
``world:initial``. Fluents named in an event file are always base fluents, and take the file's
initial rates. With no numeric fluents the input pool is as it was before stage b2, so every
rule draw is unchanged.

Since stage c2b (``docs/specs/WORLD_PHASE_C.md``, "Derived fluents") a rule may read
``SOME.PAIRFL.k`` and ``SOMEOF.PAIRFL.k`` of its own entity, on the pair fluents between
entities: the first ``pair_fluents.derived_rules`` derived fluents (in layer order) draw their
rules first, each with one such literal drawn uniformly among them beside the fluent of the layer
below (an arity drawn as 1 is raised to 2 for them), and the other derived fluents draw from the
pool, where each ``SOME`` and ``SOMEOF`` literal weighs ``pair_fluents.rule_weight``. With no pair
fluents, or with the weight and the quota both 0, the literals are left out of the pool, so the
pool and the rules are those of the world without pair fluents (review point 3).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from semantic_world.common.boolean import TruthTable, dnf_literal_count
from semantic_world.taxonomy.config import Config as TaxonomyConfig
from semantic_world.taxonomy.config import ConfigError, RuleSampling
from semantic_world.taxonomy.expressions import Expr, Gt, Not, Op, Var, atom_key
from semantic_world.taxonomy.features import Feature
from semantic_world.taxonomy.generate import TaxonomyResult
from semantic_world.taxonomy.rules import MAX_TRIES, _draw, build_function, model_quantile_threshold
from semantic_world.world.computed import FORWARD, ComputedFact, with_fact
from semantic_world.world.config import Config
from semantic_world.world.errors import WorldError
from semantic_world.world.numeric import NumericFluent, NumericFluents, NumericThreshold
from semantic_world.world.pair_fluents import PairFluent, PairFluents
from semantic_world.world.places import Places
from semantic_world.world.sorts import ENTITY_SORT, PLACE_SORT
from semantic_world.world.streams import WorldStreams

FLUENT_PREFIX = "BOOLFL"
FLUENT_WEIGHT = 1.0
"""The weight of a fluent in a derived rule's input pool (features use the taxonomy's
``rules.input_type_weights``)."""


@dataclass(frozen=True)
class Fluent:
    label: str
    index: int
    derived: bool
    layer: int
    """0 for a base fluent, 1 and up for a derived fluent."""
    initial_rate: float | None
    """A base fluent's initial rate; None for a derived fluent."""


@dataclass(frozen=True)
class ThresholdLiteral:
    """A threshold literal on a scalar, in the world's vocabulary: ``SCALARDIM.2 > 0.4127``."""

    scalar: int
    threshold: float
    quantile: float

    @property
    def label(self) -> str:
        return f"SCALARDIM.{self.scalar}"

    @property
    def key(self) -> str:
        return f"{self.label}>{self.threshold:.4f}"

    def atom(self) -> Gt:
        return Gt(self.label, self.threshold)

    def values(self, scalars: np.ndarray) -> np.ndarray:
        return (np.asarray(scalars)[:, self.scalar - 1] > self.threshold).astype(np.uint8)


@dataclass(frozen=True)
class PairRuleInput:
    """A pair literal a derived fluent's rule can read (stage c2b): ``SOME.PAIRFL.k`` (the
    entity's row holds a pair) or ``SOMEOF.PAIRFL.k`` (its column does)."""

    prefix: str
    """``SOME`` or ``SOMEOF``."""
    fluent: PairFluent

    @property
    def key(self) -> str:
        return f"{self.prefix}.{self.fluent.label}"

    @property
    def order(self) -> tuple[int, int]:
        return (0 if self.prefix == "SOME" else 1, self.fluent.index)

    def values(self, matrix: np.ndarray) -> np.ndarray:
        m = np.asarray(matrix, dtype=bool)
        return (m.any(axis=1) if self.prefix == "SOME" else m.any(axis=0)).astype(np.uint8)


@dataclass(frozen=True)
class WithRuleInput:
    """A form-2 computed literal a derived fluent's rule can read (stage d2):
    ``SOME.PAIRFL.k.WITH.F`` (some partner in the entity's row has the static feature ``F``)
    or ``SOMEOF.PAIRFL.k.WITH.F`` (some partner in its column has it)."""

    fact: ComputedFact
    fluent: PairFluent
    feature_values: np.ndarray
    """The feature's values over the partners' sort, as bool."""
    feature_position: int

    @property
    def key(self) -> str:
        return self.fact.label

    @property
    def order(self) -> tuple[int, int, int]:
        return (self.fluent.index, 0 if self.fact.forward else 1, self.feature_position)

    def values(self, matrix: np.ndarray) -> np.ndarray:
        m = np.asarray(matrix, dtype=bool)
        read = m if self.fact.forward else m.T
        return (read & self.feature_values[None, :]).any(axis=1).astype(np.uint8)


def with_rule_inputs(
    pair_fluents: PairFluents | None, taxonomy: TaxonomyResult, places: Places | None
) -> list[WithRuleInput]:
    """Every form-2 computed literal a rule of an entity can read (stage d2), in order of pair
    fluent, direction, and feature: forward on every pair fluent whose first argument is an
    entity (the location fluent included: some entity is at a place with a place feature),
    backward on every pair fluent that is not symmetric whose second argument is an entity;
    the feature a static feature, free or determined, of the partners' sort that some
    individual has and some lacks (a feature all have, or none has, would fix the literal)."""
    if pair_fluents is None:
        return []
    columns: dict[str, list[tuple[str, int, np.ndarray]]] = {
        ENTITY_SORT: [
            (f.label, f.position, np.asarray(taxonomy.instances.values[:, f.position], bool))
            for f in taxonomy.features.features
        ]
    }
    if places is not None:
        columns[PLACE_SORT] = [
            (f.label, f.position, np.asarray(places.taxonomy.instances.values[:, f.position], bool))
            for f in places.taxonomy.features.features
        ]
    found: list[WithRuleInput] = []
    for fluent in pair_fluents.fluents:
        assert fluent.signature is not None
        directions = [(FORWARD, fluent.signature[0], fluent.signature[1])]
        if not fluent.symmetric:
            directions.append(("backward", fluent.signature[1], fluent.signature[0]))
        for direction, read_sort, partner_sort in directions:
            if read_sort != ENTITY_SORT:
                continue
            for label, position, values in columns.get(partner_sort, ()):
                if not values.any() or values.all():
                    continue
                fact = with_fact(fluent, direction, label, partner_sort)
                found.append(WithRuleInput(fact, fluent, values, position))
    found.sort(key=lambda e: e.order)
    return found


def pair_rule_inputs(pair_fluents: PairFluents | None) -> list[PairRuleInput]:
    """Every pair literal a rule can read, ``SOME`` then ``SOMEOF`` of each pair fluent between
    entities, in label order."""
    if pair_fluents is None:
        return []
    return [
        PairRuleInput(prefix, fluent)
        for fluent in pair_fluents.fluents
        if not fluent.total
        for prefix in ("SOME", "SOMEOF")
    ]


@dataclass(frozen=True)
class FluentRule:
    """A derived fluent's rule, over literal keys in the world's vocabulary."""

    output: str
    inputs: tuple[str, ...]
    table: TruthTable
    expression: Expr
    family: str
    nesting_depth: int | None
    thresholds: tuple[ThresholdLiteral, ...]
    numeric_thresholds: tuple[NumericThreshold, ...] = ()
    """The numeric threshold literals the rule reads (stage b2)."""

    @property
    def pair_inputs(self) -> tuple[str, ...]:
        """The ``SOME`` and ``SOMEOF`` literals the rule reads (stage c2b), by key."""
        return tuple(k for k in self.inputs if k.startswith("SOME.") or k.startswith("SOMEOF."))

    @property
    def min_dnf_literals(self) -> int:
        return dnf_literal_count(self.table)

    def record(self) -> dict[str, Any]:
        return {
            "output": self.output,
            "family": self.family,
            "arity": len(self.inputs),
            "nesting_depth": self.nesting_depth,
            "inputs": list(self.inputs),
            "expression": str(self.expression),
            "truth_table": self.table.bit_string(),
            "min_dnf_literals": self.min_dnf_literals,
        }


@dataclass(frozen=True)
class Fluents:
    fluents: tuple[Fluent, ...]
    rules: tuple[FluentRule, ...]
    """One rule per derived fluent, in layer order."""
    initial_values: np.ndarray
    """Shape ``(entities, base fluents)``, uint8: each entity's initial base fluents."""

    def __post_init__(self) -> None:
        object.__setattr__(self, "_by_label", {f.label: f for f in self.fluents})

    def __len__(self) -> int:
        return len(self.fluents)

    def __getitem__(self, label: str) -> Fluent:
        try:
            return self._by_label[label]  # type: ignore[attr-defined]
        except KeyError:
            raise KeyError(f"unknown fluent {label!r}") from None

    def __contains__(self, label: object) -> bool:
        return label in self._by_label  # type: ignore[attr-defined]

    @property
    def labels(self) -> tuple[str, ...]:
        return tuple(f.label for f in self.fluents)

    @property
    def base(self) -> tuple[Fluent, ...]:
        return tuple(f for f in self.fluents if not f.derived)

    @property
    def derived(self) -> tuple[Fluent, ...]:
        return tuple(f for f in self.fluents if f.derived)

    @property
    def base_labels(self) -> tuple[str, ...]:
        return tuple(f.label for f in self.base)

    @property
    def initial_rates(self) -> np.ndarray:
        return np.array([f.initial_rate for f in self.base], dtype=float)

    def rule_for(self, label: str) -> FluentRule:
        for rule in self.rules:
            if rule.output == label:
                return rule
        raise KeyError(f"{label} has no rule")

    def thresholds(self) -> tuple[ThresholdLiteral, ...]:
        """Every distinct threshold literal the rules read, by scalar and threshold."""
        found: dict[str, ThresholdLiteral] = {}
        for rule in self.rules:
            for t in rule.thresholds:
                found.setdefault(t.key, t)
        return tuple(sorted(found.values(), key=lambda t: (t.scalar, t.threshold)))

    def numeric_thresholds(self) -> tuple[NumericThreshold, ...]:
        """Every distinct numeric threshold literal the rules read, by fluent and threshold."""
        found: dict[str, NumericThreshold] = {}
        for rule in self.rules:
            for t in rule.numeric_thresholds:
                found.setdefault(t.key, t)
        return tuple(sorted(found.values(), key=lambda t: (t.fluent, t.threshold)))


def fluent_label(index: int) -> str:
    return f"{FLUENT_PREFIX}.{index}"


def _even_split(total: int, parts: int) -> list[int]:
    if parts <= 0:
        return []
    base, extra = divmod(total, parts)
    return [base + (1 if i < extra else 0) for i in range(parts)]


def generate_fluents(
    config: Config,
    taxonomy: TaxonomyResult,
    streams: WorldStreams,
    explicit_rates: Mapping[str, float] | None = None,
    explicit_source: str | None = None,
    numeric: NumericFluents | None = None,
    pair_fluents: PairFluents | None = None,
) -> Fluents:
    """Draw the fluents of a world. ``explicit_rates`` are the initial rates of fluents named
    in an event file; those fluents are base fluents. ``numeric`` gives the numeric fluents,
    whose threshold literals join the input pool of the derived fluents' rules, and
    ``pair_fluents`` the pair fluents, whose ``SOME`` and ``SOMEOF`` literals join it too
    (stage c2b). The form-2 computed literals of stage d2 never join the pool: a share of the
    rules gets one by a second draw after the effects, :func:`replace_rule_inputs`, so that
    the rules are drawn as before (Jon's ruling WM.109)."""
    settings = config.fluents
    explicit_rates = dict(explicit_rates or {})
    count = settings.count
    explicit_indices: set[int] = set()
    for label in explicit_rates:
        prefix, _, number = label.partition(".")
        if prefix != FLUENT_PREFIX or not number.isdigit() or not 1 <= int(number) <= count:
            raise ConfigError(
                explicit_source or "<event file>",
                f"fluents.{label}",
                f"unknown fluent; the world has fluents {FLUENT_PREFIX}.1 to "
                f"{FLUENT_PREFIX}.{count}",
            )
        explicit_indices.add(int(number))
    derived_count = settings.derived_count
    free_indices = [i for i in range(1, count + 1) if i not in explicit_indices]
    if len(free_indices) < derived_count:
        raise ConfigError(
            explicit_source or "<event file>",
            "fluents",
            f"{len(explicit_indices)} fluents are named in the file and must be base fluents, "
            f"but the world needs {derived_count} derived fluents among {count}",
        )
    derived_indices = set(free_indices[len(free_indices) - derived_count :])
    layer_sizes = _even_split(derived_count, settings.max_chain_depth if derived_count else 0)
    layer_of: dict[int, int] = {}
    ordered_derived = sorted(derived_indices)
    start = 0
    for layer, size in enumerate(layer_sizes, start=1):
        for index in ordered_derived[start : start + size]:
            layer_of[index] = layer
        start += size

    rng = streams.fluents
    rates = list(settings.initial_rates)
    fluents: list[Fluent] = []
    for index in range(1, count + 1):
        label = fluent_label(index)
        if index in derived_indices:
            fluents.append(Fluent(label, index, True, layer_of[index], None))
            continue
        rate = rates[int(rng.integers(len(rates)))]
        if label in explicit_rates:
            rate = float(explicit_rates[label])
        fluents.append(Fluent(label, index, False, 0, float(rate)))

    rules = _draw_rules(fluents, taxonomy, rng, config, numeric, pair_fluents)
    base = [f for f in fluents if not f.derived]
    n = len(taxonomy.instances)
    initial = np.zeros((n, len(base)), dtype=np.uint8)
    if base:
        draws = streams.initial.random((n, len(base)))
        initial = (draws < np.array([f.initial_rate for f in base])[None, :]).astype(np.uint8)
    return Fluents(tuple(fluents), tuple(rules), initial)


def with_explicit_rules(
    fluents: Fluents,
    rules: Mapping[str, tuple[Expr, str]],
    taxonomy: TaxonomyResult,
    pair_fluents: PairFluents | None,
    places: Places | None,
    source: str,
) -> Fluents:
    """The fluents with the rules an event file gives (stage d5b, ``fluents.BOOLFL.<n>.rule``)
    in place of the drawn ones, as an explicit requirement replaces a drawn one, so that no
    other rule's draw changes. Each names a derived fluent of the world and reads Boolean
    fluents of a lower layer, pair literals ``SOME.PAIRFL.k`` and ``SOMEOF.PAIRFL.k`` of pair
    fluents between entities, and form-2 computed literals the world can compute; the inputs
    are the expression's variables in order, the truth table is the expression's, and the
    family is ``explicit``. A broken entry is a :class:`ConfigError` naming the file."""
    if not rules:
        return fluents
    with_inputs = {e.key: e for e in with_rule_inputs(pair_fluents, taxonomy, places)}
    between = (
        {f.label for f in pair_fluents.between_entities} if pair_fluents is not None else set()
    )
    found = list(fluents.rules)
    for label, (expression, _text) in rules.items():
        where = f"fluents.{label}.rule"
        if label not in fluents or not fluents[label].derived:
            raise ConfigError(
                source,
                where,
                f"{label} is not a derived fluent of the world; the derived fluents are "
                f"{', '.join(f.label for f in fluents.derived) or 'none'}",
            )
        output = fluents[label]
        inputs = tuple(expression.variables())
        for key in inputs:
            if key in fluents:
                if fluents[key].layer >= output.layer:
                    raise ConfigError(
                        source,
                        where,
                        f"reads {key}, at layer {fluents[key].layer}, but a rule reads fluents "
                        f"of a lower layer than its own ({output.layer})",
                    )
            elif ".WITH." in key:
                if key not in with_inputs:
                    raise ConfigError(source, where, f"reads {key}, which the world cannot compute")
            else:
                _prefix, _, pair_label = key.partition(".")
                if pair_label not in between:
                    raise ConfigError(
                        source,
                        where,
                        f"reads {key}, but {pair_label} is not a pair fluent between entities of "
                        f"the world",
                    )
        rule = FluentRule(
            label,
            inputs,
            expression.truth_table(inputs),
            expression,
            "explicit",
            expression.depth(),
            (),
            (),
        )
        found = [rule if r.output == label else r for r in found]
    return Fluents(fluents.fluents, tuple(found), fluents.initial_values)


def _draw_rules(
    fluents: Sequence[Fluent],
    taxonomy: TaxonomyResult,
    rng: np.random.Generator,
    world_config: Config | None = None,
    numeric: NumericFluents | None = None,
    pair_fluents: PairFluents | None = None,
) -> list[FluentRule]:
    config: TaxonomyConfig = taxonomy.config
    sampling: RuleSampling = config.rules.sampling
    features = taxonomy.features
    types = sampling.input_types
    static_pool: list[Feature] = [f for f in features.features if f.type in types]
    scalar_pool = (
        list(range(1, config.scalars.count + 1))
        if config.scalars.count and sampling.scalar_weight > 0
        else []
    )
    numeric_pool: list[NumericFluent] = []
    numeric_weight = 0.0
    fractions: tuple[float, ...] = ()
    if numeric is not None and len(numeric) and world_config is not None:
        numeric_weight = world_config.numeric_fluents.rule_weight
        fractions = world_config.event_types.preconditions.numeric_thresholds
        if numeric_weight > 0:
            numeric_pool = list(numeric.fluents)
    # The pair literals (stage c2b): in the pool at rule_weight when it is above 0, and drawn
    # first by the quota; with no pair fluents, or the weight and the quota both 0, left out,
    # so that the pool reads the stream as before.
    pair_literals = pair_rule_inputs(pair_fluents) if world_config is not None else []
    pair_weight = world_config.pair_fluents.rule_weight if world_config is not None else 0.0
    quota = world_config.pair_fluents.derived_rules if world_config is not None else 0
    pair_pool: list[PairRuleInput] = list(pair_literals) if pair_weight > 0 else []
    if not pair_literals:
        quota = 0
    rules: list[FluentRule] = []
    seen: set[tuple] = set()
    for number, output in enumerate(
        sorted((f for f in fluents if f.derived), key=lambda f: (f.layer, f.index))
    ):
        below = [f for f in fluents if f.layer < output.layer]
        previous = [f for f in below if f.layer == output.layer - 1]
        if not previous:
            raise WorldError(
                f"the derived fluent {output.label} at layer {output.layer} has no fluent at "
                f"layer {output.layer - 1} to read"
            )
        quota_rule = number < quota
        pool: list[Fluent | Feature | int | NumericFluent | PairRuleInput] = (
            list(below) + list(static_pool) + list(scalar_pool) + list(numeric_pool)
        )
        if quota_rule:
            pool += [entry for entry in pair_literals if entry not in pair_pool]
        pool += list(pair_pool)
        for _ in range(MAX_TRIES):
            arity = _draw(rng, sampling.arity)
            if quota_rule:
                arity = max(arity, 2)
            if arity > len(pool):
                raise WorldError(
                    f"a rule for {output.label} needs {arity} inputs but only {len(pool)} are "
                    f"eligible; lower rules.arity in the taxonomy configuration"
                )
            first = previous[int(rng.integers(len(previous)))]
            chosen: list[Fluent | Feature | int | NumericFluent | PairRuleInput] = [first]
            if quota_rule:
                chosen.append(pair_literals[int(rng.integers(len(pair_literals)))])
            rest = [entry for entry in pool if entry not in chosen]
            if arity > len(chosen):
                weights = np.array(
                    [_weight(entry, sampling, numeric_weight, pair_weight) for entry in rest],
                    dtype=float,
                )
                picks = rng.choice(
                    len(rest), size=arity - len(chosen), replace=False, p=weights / weights.sum()
                )
                chosen.extend(rest[int(i)] for i in picks)
            inputs, atoms, thresholds, numeric_thresholds = _inputs(chosen, config, rng, fractions)
            keys = [k for k in inputs]
            draw = build_function(rng, sampling, atoms, keys)
            key = (tuple(sorted(inputs)), draw.table.permute_inputs(_sort_permutation(inputs)).bits)
            if key in seen and not config.rules.allow_duplicate_rules:
                continue
            seen.add(key)
            rules.append(
                FluentRule(
                    output.label,
                    tuple(inputs),
                    draw.table,
                    draw.expression,
                    draw.family,
                    draw.nesting_depth,
                    tuple(thresholds),
                    tuple(numeric_thresholds),
                )
            )
            break
        else:
            raise WorldError(f"could not sample a rule for {output.label} in {MAX_TRIES} tries")
    return rules


def replace_rule_inputs(
    fluents: Fluents,
    taxonomy: TaxonomyResult,
    rng: np.random.Generator,
    share: float,
    pair_fluents: PairFluents | None,
    places: Places | None,
    dead_pair_fluents: Iterable[str] = (),
    quota: int = 0,
    fixed: Iterable[str] = (),
) -> tuple[Fluents, dict[str, int]]:
    """The second draw of stage d2's form-2 rule inputs (Jon's rulings WM.109 and WM.110 on
    the stage's questions 3 and 4), from ``world:with_rules``, after the effects are drawn:
    for each derived rule in draw order, a draw against ``share`` decides whether one of its
    inputs is replaced by a form-2 computed literal of the entity itself (``SOME.PAIRFL.k.WITH.F``
    or ``SOMEOF.PAIRFL.k.WITH.F``); the input uniformly among the rule's inputs except one
    fluent of the layer below, which keeps the layering, and, in a rule of the quota
    ``derived_rules``, its pair literals, which keep the quota; the literal uniformly among the
    candidates of :func:`with_rule_inputs` whose pair fluent is not among
    ``dead_pair_fluents`` (the effects-only reading of the analysis: a pair fluent that can
    never hold) and which the rule does not read already. The truth table keeps its bits (the
    new literal takes the old input's place), the expression is rewritten, and a scalar
    threshold the old input carried is dropped. A rule's numeric threshold input (the pattern
    of "hungry" as ``NUMFL.1 > 0.75``, Jon's ruling 4 on stage b2) is never the slot (Jon's
    ruling WM.173 on stage d7b's question 7): the replacement takes a feature or fact input
    instead, so that WM.109's share and the threshold pattern both hold; a rule whose every
    other input is kept has no slot. A replacement that would duplicate another rule is skipped
    when the taxonomy forbids duplicates. A rule an event file gives (``fixed``, stage d5b) is
    never drawn for. Returns the fluents with the rules replaced, and the
    counts ``rules`` (the derived rules), ``drawn`` (the rules the share picked),
    ``replaced``, ``no_candidate`` (no form-2 literal left to read), ``no_slot`` (no input
    that may go), ``duplicate``, and ``threshold_spared`` (the drawn rules with a numeric
    threshold input that the slots left out). With ``share`` 0 nothing is drawn: the caller
    then leaves the stream unread, so that the world is byte-identical to the world without
    the feature."""
    stats = {
        "rules": 0,
        "drawn": 0,
        "replaced": 0,
        "no_candidate": 0,
        "no_slot": 0,
        "duplicate": 0,
        "threshold_spared": 0,
    }
    dead = set(dead_pair_fluents)
    candidates_all = [
        e for e in with_rule_inputs(pair_fluents, taxonomy, places) if e.fluent.label not in dead
    ]
    allow_duplicates = taxonomy.config.rules.allow_duplicate_rules
    rules = list(fluents.rules)
    order = sorted(
        range(len(rules)),
        key=lambda i: (fluents[rules[i].output].layer, fluents[rules[i].output].index),
    )
    fixed = set(fixed)
    for number, i in enumerate(order):
        rule = rules[i]
        stats["rules"] += 1
        if rule.output in fixed:
            continue
        if share <= 0 or rng.random() >= share:
            continue
        stats["drawn"] += 1
        candidates = [e for e in candidates_all if e.key not in rule.inputs]
        if not candidates:
            stats["no_candidate"] += 1
            continue
        output = fluents[rule.output]
        kept = next(
            (k for k in rule.inputs if k in fluents and fluents[k].layer == output.layer - 1),
            None,
        )
        quota_rule = number < quota
        variables = rule.expression.variables()
        slots = rule_slots(rule, kept, quota_rule)
        if any(t.key in variables and t.key != kept for t in rule.numeric_thresholds):
            stats["threshold_spared"] += 1
        if not slots:
            stats["no_slot"] += 1
            continue
        old = slots[int(rng.integers(len(slots)))]
        new = candidates[int(rng.integers(len(candidates)))]
        expression = _substitute(rule.expression, old, Var(new.key))
        if new.key not in expression.variables() or old in expression.variables():
            raise WorldError(
                f"could not replace {old} by {new.key} in the rule for {rule.output}: "
                f"{rule.expression}"
            )
        replaced = FluentRule(
            rule.output,
            tuple(new.key if k == old else k for k in rule.inputs),
            rule.table,
            expression,
            rule.family,
            rule.nesting_depth,
            tuple(t for t in rule.thresholds if t.key != old),
            tuple(t for t in rule.numeric_thresholds if t.key != old),
        )
        if not allow_duplicates:
            key = _canonical(replaced)
            if any(_canonical(r) == key for j, r in enumerate(rules) if j != i):
                stats["duplicate"] += 1
                continue
        rules[i] = replaced
        stats["replaced"] += 1
    return Fluents(fluents.fluents, tuple(rules), fluents.initial_values), stats


def rule_slots(rule: FluentRule, kept: str | None, quota_rule: bool) -> list[str]:
    """The inputs of ``rule`` that a replacement may take: every input but ``kept`` (one
    fluent of the layer below, which keeps the layering), the pair literals of a rule of the
    quota ``derived_rules`` (``quota_rule``), a numeric threshold input (WM.173: the threshold
    pattern of Jon's ruling 4 on stage b2 is kept), and an input the simplified expression no
    longer reads (a dead input of the taxonomy's rule, which the substitution could not
    rewrite, stage d7b). Shared by the form-2 replacement and the arrangement quota."""
    variables = rule.expression.variables()
    thresholds = {t.key for t in rule.numeric_thresholds}
    return [
        k
        for k in rule.inputs
        if k != kept
        and k in variables
        and k not in thresholds
        and not (quota_rule and (k.startswith("SOME.") or k.startswith("SOMEOF.")))
    ]


def _canonical(rule: FluentRule) -> tuple:
    """The key under which two rules are the same function of the same inputs, whatever the
    order of the inputs (as the draw of the rules keys them)."""
    return (
        tuple(sorted(rule.inputs)),
        rule.table.permute_inputs(_sort_permutation(rule.inputs)).bits,
    )


def _substitute(expr: Expr, key: str, replacement: Expr) -> Expr:
    """The expression with every atom keyed ``key`` replaced by ``replacement``."""
    if isinstance(expr, Var | Gt):
        return replacement if atom_key(expr) == key else expr
    if isinstance(expr, Not):
        return Not(_substitute(expr.operand, key, replacement))
    if isinstance(expr, Op):
        return Op(expr.operator, tuple(_substitute(o, key, replacement) for o in expr.operands))
    return expr


def _sort_permutation(inputs: Sequence[str]) -> list[int]:
    order = sorted(range(len(inputs)), key=lambda i: inputs[i])
    new_index = {old: new for new, old in enumerate(order)}
    return [new_index[i] for i in range(len(inputs))]


def _weight(
    entry: Fluent | Feature | int | NumericFluent | PairRuleInput,
    sampling: RuleSampling,
    numeric_weight: float,
    pair_weight: float = 0.0,
) -> float:
    if isinstance(entry, Fluent):
        return FLUENT_WEIGHT
    if isinstance(entry, NumericFluent):
        return numeric_weight
    if isinstance(entry, PairRuleInput):
        # a quota rule's pool holds the pair literals even at weight 0; they weigh at least
        # a fluent there, so that the rest of the rule can still draw one
        return pair_weight if pair_weight > 0 else FLUENT_WEIGHT
    if isinstance(entry, int):
        return sampling.scalar_weight
    return sampling.input_type_weights[entry.type]


def _inputs(
    chosen: Sequence[Fluent | Feature | int | NumericFluent | PairRuleInput],
    config: TaxonomyConfig,
    rng: np.random.Generator,
    fractions: Sequence[float] = (),
) -> tuple[list[str], list[Expr], list[ThresholdLiteral], list[NumericThreshold]]:
    """Inputs in a fixed order: static features by position, fluents by index, threshold
    literals by scalar (drawn in that order), numeric threshold literals by fluent (each at a
    point of the range drawn from the fractions, stage b2), then the pair literals, ``SOME``
    before ``SOMEOF``, by pair fluent (stage c2b)."""
    features = sorted((e for e in chosen if isinstance(e, Feature)), key=lambda f: f.position)
    fluents = sorted((e for e in chosen if isinstance(e, Fluent)), key=lambda f: f.index)
    scalars = sorted(e for e in chosen if isinstance(e, int))
    numeric = sorted((e for e in chosen if isinstance(e, NumericFluent)), key=lambda f: f.index)
    pairs = sorted((e for e in chosen if isinstance(e, PairRuleInput)), key=lambda e: e.order)
    keys: list[str] = []
    atoms: list[Expr] = []
    thresholds: list[ThresholdLiteral] = []
    numeric_thresholds: list[NumericThreshold] = []
    for feature in features:
        keys.append(feature.label)
        atoms.append(Var(feature.label))
    for fluent in fluents:
        keys.append(fluent.label)
        atoms.append(Var(fluent.label))
    low, high = config.scalars.threshold_quantiles
    for scalar in scalars:
        quantile = float(rng.uniform(low, high))
        literal = ThresholdLiteral(
            scalar, model_quantile_threshold(config.scalars, quantile), quantile
        )
        thresholds.append(literal)
        keys.append(literal.key)
        atoms.append(literal.atom())
    for fluent in numeric:
        fraction = fractions[int(rng.integers(len(fractions)))]
        literal = NumericThreshold(fluent.label, fluent.point(fraction))
        numeric_thresholds.append(literal)
        keys.append(literal.key)
        atoms.append(Gt(fluent.label, literal.threshold))
    for pair in pairs:
        keys.append(pair.key)
        atoms.append(Var(pair.key))
    return keys, atoms, thresholds, numeric_thresholds


def derived_initial_values(
    fluents: Fluents,
    taxonomy: TaxonomyResult,
    numeric: NumericFluents | None = None,
    pair_fluents: PairFluents | None = None,
    places: Places | None = None,
) -> dict[str, np.ndarray]:
    """Every derived fluent's value for every entity in the initial state, by truth-table
    lookup in layer order (the reference evaluation; the matrices are checked against it); the
    ``SOME`` and ``SOMEOF`` literals read the initial pairs (stage c2b), and the form-2
    computed literals read them with the static features of the partners (stage d2; a place
    feature needs ``places``)."""
    features = taxonomy.features
    values = taxonomy.instances.values
    scalars = taxonomy.instances.scalars
    columns: dict[str, np.ndarray] = {}
    with_inputs: dict[str, WithRuleInput] | None = None
    for i, fluent in enumerate(fluents.base):
        columns[fluent.label] = fluents.initial_values[:, i]
    for rule in sorted(
        fluents.rules, key=lambda r: (fluents[r.output].layer, fluents[r.output].index)
    ):
        inputs = []
        for key in rule.inputs:
            if key in columns:
                inputs.append(columns[key])
            elif key.startswith("NUMFL."):
                assert numeric is not None
                literal = next(t for t in rule.numeric_thresholds if t.key == key)
                inputs.append(literal.values(numeric.initial_values, numeric.index(literal.fluent)))
            elif ".WITH." in key:
                assert pair_fluents is not None
                if with_inputs is None:
                    with_inputs = {
                        e.key: e for e in with_rule_inputs(pair_fluents, taxonomy, places)
                    }
                if key not in with_inputs:
                    raise WorldError(
                        f"the rule for {rule.output} reads {key}, which the world cannot compute"
                    )
                with_input = with_inputs[key]
                matrix = pair_fluents.initial_pairs[pair_fluents.index(with_input.fluent.label)]
                inputs.append(with_input.values(matrix))
            elif key.startswith("SOME.") or key.startswith("SOMEOF."):
                assert pair_fluents is not None
                prefix, _, label = key.partition(".")
                entry = PairRuleInput(prefix, pair_fluents[label])
                inputs.append(entry.values(pair_fluents.initial_pairs[pair_fluents.index(label)]))
            elif ">" in key:
                literal = next(t for t in rule.thresholds if t.key == key)
                inputs.append(literal.values(scalars))
            else:
                inputs.append(values[:, features[key].position])
        stacked = (
            np.stack(inputs, axis=1) if inputs else np.zeros((values.shape[0], 0), dtype=np.uint8)
        )
        columns[rule.output] = rule.table.evaluate(stacked)
    return {f.label: columns[f.label] for f in fluents.derived}
