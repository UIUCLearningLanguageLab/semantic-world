"""The reachability analysis and the depth measure (stage d2 of phase (d); Jon's rulings WM.92,
WM.94, and WM.102 in ``docs/specs/WORLD_PHASE_D.md``).

For every kind of fact of a world (each Boolean fluent's two values, each numeric fluent's
threshold facts, each pair fluent's pairs and their absence, each ``SOME`` and ``SOMEOF`` fact,
and each computed fact), the analysis says whether it can ever be true and whether it can ever be
false, and the **depth** of each: the round of the analysis in which the value first becomes
possible, which is the least number of events that make it true from the start under the
relaxation. The analysis is the relaxed reachability of a planning graph (Blum and Furst, 1997):
start from the values the world begins with; in each round, add every value that some effect can
produce, when its event type has an able binding and every literal of its precondition (and, for
a conditional effect, of its condition) is already possible; ignore deletions; stop when a round
adds nothing. The analysis is generous: it never checks that an event can actually happen, so a
value it calls possible may still be out of reach, but a value it calls impossible is impossible.

**Levels.** By symbol (``analysis.reachability: symbol``, the default): a fact is a kind,
"can ``PAIRFL.2`` ever hold between any two entities?". By individual (``individual``): the same
analysis over every entity and every pair of individuals, "can this entity ever be near
anything?", at a cost that grows with the square of the world's size. The individual level is
reported as exceptions: the facts of an individual that can never hold although their kind can.

**Outputs.** ``derived/reachability.csv`` (one row per kind of fact: ``fact``, ``can_true``,
``can_false``, ``depth_true``, ``depth_false``), with reachability by individual
``derived/reachability_individual.csv`` (the exceptions) and ``derived/never_able.csv`` (the
individuals that can never perform an event type although its requirement admits them, Jon's
ruling WM.187), ``derived/dependencies.csv`` (each
performable event type's depth, and the edges: which event types' effects enable which event
types' preconditions), and in ``world_stats.yaml`` the summary numbers under ``dependencies``
(the distribution of the depths, the branches, and the shared subgoals) and ``reachability``.

**The rules of phase (c) as special cases.** The rule of WM.70 (an effect that can never change
the state is drawn again), ruling 2 of WM.75 (no profile statement about a pair fluent that can
never hold), and ruling 3 of WM.76 (no pair state about one) are reads of this analysis: in
generation, where the preconditions are still being drawn, over the effects alone (every event
type taken as possible, ``effects_only``); in the finished world and the corpus, over the full
analysis of the definition.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from semantic_world.common.boolean import TruthTable
from semantic_world.world.carry import carrying_fluents
from semantic_world.world.computed import CHAIN, PARTNER_RELATED_TO, PARTNER_WITH, PARTNERS_RELATED
from semantic_world.world.definition import (
    COUNT_THRESHOLD_KIND,
    EventTypeRecord,
    RuntimeDefinition,
)
from semantic_world.world.dynamics import (
    COMPUTED_KINDS,
    COMPUTED_WITH,
    PAIR_KIND,
    PAIR_SAME,
    PAIR_SOME,
    PAIR_SOMEOF,
    ConditionLiteral,
    Effect,
    Literal,
    PairLiteral,
)
from semantic_world.world.errors import WorldError
from semantic_world.world.pair_fluents import transitive_closure
from semantic_world.world.planning_graph import (
    COMPUTED_FACT,
    COUNT_FACT,
    DEPENDENCIES_FILE,
    FACT_KINDS,
    FLUENT_FACT,
    LEVELS,
    NUMERIC_FACT,
    PAIR_FACT,
    REACHABILITY_FILE,
    REACHABILITY_INDIVIDUAL_FILE,
    SOME_FACT,
    SOMEOF_FACT,
    ActionSpec,
    EffectSpec,
    LinkedSpec,
    Problem,
    Reachability,
    RuleSpec,
    effect_text,
    numeric_fact,
    solve,
    some_fact,
    someof_fact,
)
from semantic_world.world.runtime import (
    able_table,
    feature_column,
    place_able_table,
    place_facts,
    relation_matrix,
    static_facts,
)
from semantic_world.world.sorts import ENTITY_SORT, PLACE_SORT

# ---------------------------------------------------------------------------------------------
# The problem of a definition
# ---------------------------------------------------------------------------------------------


def _thresholds(definition: RuntimeDefinition) -> dict[str, list[float]]:
    """Each numeric fluent's thresholds, as the preconditions, the conditions, and the rules
    read them, in increasing order; a fluent no literal reads gets its range's midpoint."""
    found: dict[str, set[float]] = {f: set() for f in definition.numeric_fluents}
    for et in definition.event_types:
        for lit in et.precondition:
            if not lit.pair and lit.numeric:
                found[lit.fluent].add(float(lit.threshold))  # type: ignore[arg-type]
        for effect in et.effects:
            for lit in effect.condition:
                if not lit.pair and lit.numeric:
                    found[lit.symbol].add(float(lit.threshold))  # type: ignore[arg-type]
    for spec in definition.literals:
        reads = spec.reads
        if reads.get("kind") == "numeric_threshold":
            found[reads["fluent"]].add(float(reads["threshold"]))
    result: dict[str, list[float]] = {}
    for fluent in definition.numeric_fluents:
        values = found[fluent]
        if not values:
            low, high = definition.numeric_ranges[fluent]
            values = {(low + high) / 2}
        result[fluent] = sorted(values)
    return result


def _literal_key(definition: RuntimeDefinition, lit: Literal | PairLiteral) -> tuple[str, bool]:
    """The fact value a precondition literal needs."""
    if isinstance(lit, PairLiteral):
        return (_pair_literal_fact(lit), lit.value)
    if lit.numeric:
        return (numeric_fact(lit.fluent, float(lit.threshold)), lit.value)  # type: ignore[arg-type]
    return (lit.fluent, lit.value)


def _pair_literal_fact(lit: PairLiteral) -> str:
    if lit.kind in COMPUTED_KINDS:
        assert lit.fact is not None
        return lit.fact
    if lit.kind == PAIR_KIND:
        return lit.pair_fluent
    if lit.kind == PAIR_SOME:
        return some_fact(lit.pair_fluent)
    if lit.kind == PAIR_SOMEOF:
        return someof_fact(lit.pair_fluent)
    assert lit.kind == PAIR_SAME
    return f"SAME.{lit.pair_fluent}"


def _condition_key(
    definition: RuntimeDefinition, lit: ConditionLiteral | PairLiteral, statics: Mapping
) -> tuple[str, bool] | None:
    """The fact value a condition literal needs, or None for a static condition that some
    individual satisfies (a static condition that no individual satisfies makes the effect
    impossible: the key of a fact that is never possible)."""
    if isinstance(lit, PairLiteral):
        return (_pair_literal_fact(lit), lit.value)
    if lit.numeric:
        return (numeric_fact(lit.symbol, float(lit.threshold)), lit.value)  # type: ignore[arg-type]
    if lit.kind == "fluent":
        return (lit.symbol, lit.value)
    column = statics.get(lit.symbol)
    if column is None or bool((np.asarray(column, dtype=bool) == lit.value).any()):
        return None
    return (_NEVER, True)


_NEVER = "__never__"


def _effect_spec(
    definition: RuntimeDefinition,
    effect: Effect,
    thresholds: Mapping[str, Sequence[float]],
    statics: Mapping,
) -> EffectSpec:
    if effect.carry:
        # a carry effect (stage d3b) puts the carried entities at the move's place, and ends
        # their pairs with those left behind on every pair fluent scoped to the location fluent
        # (the move's endings), and on those included in them
        location = definition.links[effect.link].location  # type: ignore[index]
        assert location is not None
        produces: tuple[tuple[str, bool], ...] = ((location, True),) + tuple(
            (fluent, False)
            for scope in definition.links.scopes_on(location)
            for fluent in (scope.first, *definition.links.included_in(scope.first))
        )
    elif effect.ending:
        # an automatic ending (stage d3a) makes pairs of its pair fluent, and of those
        # included in it, absent
        produces = tuple(
            (fluent, False)
            for fluent in (effect.fluent, *definition.links.included_in(effect.fluent))
        )
    elif effect.pair:
        produces = ((effect.fluent, bool(effect.value)),)
    elif effect.numeric:
        up = float(effect.value) > 0
        produces = tuple(
            (numeric_fact(effect.fluent, t), up) for t in thresholds.get(effect.fluent, ())
        )
    else:
        produces = ((effect.fluent, bool(effect.value)),)
    condition = tuple(
        key
        for key in (_condition_key(definition, lit, statics) for lit in effect.condition)
        if key is not None
    )
    return EffectSpec(effect_text(effect), produces, condition)


def _able_any(definition: RuntimeDefinition, et: EventTypeRecord) -> bool:
    if et.place:
        table = place_able_table(definition).get(et.label)
    else:
        table = able_table(definition).get(et.label)
    return bool(table.any()) if table is not None else False


def count_fact_columns(definition: RuntimeDefinition) -> dict[str, np.ndarray]:
    """The count thresholds the definition's literals read (stage d5), as kinds of fact: the
    fact ``COUNT.PART.<n>>=k`` and, over the entities, whether it holds; in literal order,
    each once whatever the roles that read it."""
    found: dict[str, np.ndarray] = {}
    for spec in definition.literals:
        reads = spec.reads
        if reads["kind"] != COUNT_THRESHOLD_KIND:
            continue
        label = f"{reads['count']}>={reads['threshold']}"
        if label in found:
            continue
        assert definition.count_values is not None
        column = definition.count_values[:, definition.counts.index(reads["count"])]
        found[label] = column >= reads["threshold"]
    return found


def _static_values(definition: RuntimeDefinition) -> dict[str, np.ndarray]:
    values = dict(static_facts(definition).values)
    if definition.has_places:
        values.update(place_facts(definition).values)
    return values


def _static_possible(
    definition: RuntimeDefinition, reads: Mapping[str, Any], statics: Mapping[str, np.ndarray]
) -> frozenset[bool]:
    """The values a static literal of an entity rule takes among the entities."""
    if reads["kind"] == "feature":
        column = np.asarray(statics[reads["feature"]], dtype=bool)
    elif reads["kind"] == COUNT_THRESHOLD_KIND:
        # a count threshold (stage d5): the entities' counts of the part against k
        assert definition.count_values is not None
        values = definition.count_values[:, definition.counts.index(reads["count"])]
        column = values >= reads["threshold"]
    else:
        assert reads["kind"] == "threshold"
        values = definition.scalar_values[:, definition.scalars.index(reads["scalar"])]
        column = values > reads["threshold"]
    found: set[bool] = set()
    if column.size == 0 or column.any():
        found.add(True)
    if column.size == 0 or not column.all():
        found.add(False)
    return frozenset(found)


def _rule_specs(
    definition: RuntimeDefinition, statics: Mapping[str, np.ndarray]
) -> tuple[RuleSpec, ...]:
    """The derived fluents' rules as the analysis reads them, in layer order."""
    specs: list[RuleSpec] = []
    for rule in definition.record["rules"]:
        if rule.get("scope") != "entity" or rule["output"] not in definition.derived_fluents:
            continue
        inputs: list[str | None] = []
        static: list[frozenset[bool]] = []
        for index in rule["inputs"]:
            reads = definition.literals[index].reads
            kind = reads["kind"]
            if kind in ("feature", "threshold", COUNT_THRESHOLD_KIND):
                inputs.append(None)
                static.append(_static_possible(definition, reads, statics))
            elif kind == "fluent":
                inputs.append(reads["fluent"])
                static.append(frozenset())
            elif kind == "numeric_threshold":
                inputs.append(numeric_fact(reads["fluent"], float(reads["threshold"])))
                static.append(frozenset())
            elif kind == PAIR_SOME:
                inputs.append(some_fact(reads["pair_fluent"]))
                static.append(frozenset())
            elif kind == PAIR_SOMEOF:
                inputs.append(someof_fact(reads["pair_fluent"]))
                static.append(frozenset())
            elif kind == COMPUTED_WITH:
                inputs.append(reads["fact"])
                static.append(frozenset())
            else:
                raise WorldError(f"the rule of {rule['output']} reads a literal of kind {kind}")
        specs.append(
            RuleSpec(
                rule["output"],
                tuple(inputs),
                tuple(static),
                TruthTable.from_bit_string(rule["truth_table"]),
            )
        )
    return tuple(specs)


def _relation_sides(definition: RuntimeDefinition, relation: str) -> tuple[bool, bool]:
    """Whether a static relation holds for some pair of its sort, and fails for some pair."""
    matrix = relation_matrix(definition, relation)
    return bool(matrix.any()), bool((~matrix).any()) or matrix.size == 0


def _linked_specs(definition: RuntimeDefinition) -> tuple[LinkedSpec, ...]:
    """``SOME`` and ``SOMEOF`` on every pair fluent, then the computed facts, each linked to
    its pair fluent."""
    specs: list[LinkedSpec] = []
    places = definition.place_count
    entities = definition.entity_count
    for fluent in definition.pair_fluents:
        # a row of a total fluent is never empty; a column of one can be, with two places or
        # more; between entities, a row or a column is empty when its pairs are absent
        specs.append(
            LinkedSpec(
                some_fact(fluent.label), SOME_FACT, fluent.label, True, not fluent.total, True
            )
        )
        specs.append(
            LinkedSpec(
                someof_fact(fluent.label),
                SOMEOF_FACT,
                fluent.label,
                True,
                (places >= 2 or entities == 0) if fluent.total else True,
                not fluent.total,
            )
        )
    for fact in definition.computed:
        fluent = definition.pair_fluent(fact.pair_fluent)
        true_static, false_static = True, True
        if fact.form == PARTNERS_RELATED:
            if fact.relation is not None:
                true_static, false_static = _relation_sides(definition, fact.relation)
            else:
                true_static = entities >= 2
            if fluent.total:
                false_static = false_static and places >= 2
        elif fact.form == PARTNER_WITH:
            assert fact.feature is not None
            partner_sort = fluent.signature[fact.partner_position]
            column = feature_column(definition, partner_sort, fact.feature)
            true_static = bool(column.any())
            false_static = bool((~column).any()) or not fluent.total or column.size == 0
        elif fact.form == PARTNER_RELATED_TO:
            assert fact.relation is not None
            true_static, false_static = _relation_sides(definition, fact.relation)
        elif fact.form == CHAIN:
            # stage d6: a chain holds when some pair does, and fails between two entities when
            # no path of pairs that always hold joins them
            true_static = entities >= 2
        specs.append(
            LinkedSpec(
                fact.label,
                COMPUTED_FACT,
                fact.pair_fluent,
                true_static,
                false_static or not fluent.total,
                not fluent.total,
            )
        )
    return tuple(specs)


def _partner_sort(fluent) -> str:
    return PLACE_SORT if fluent.total else ENTITY_SORT


def problem_of(definition: RuntimeDefinition, effects_only: bool = False) -> Problem:
    """The symbol-level problem of a definition. With ``effects_only`` every performable event
    type is taken as possible from the start, whatever its requirement and precondition: the
    reading of the rules of phase (c), used in generation while the preconditions are still
    being drawn."""
    statics = _static_values(definition)
    thresholds = _thresholds(definition)
    facts: list[tuple[str, str]] = []
    initial: dict[str, tuple[bool, bool]] = {}
    # Boolean fluents: the base ones from their initial rates (and the entities' values), the
    # derived ones from their rules
    for label in definition.base_fluents:
        rate = definition.initial_rates.get(label)
        column = (
            definition.initial_values[:, definition.base_fluent_index(label)]
            if definition.initial_values is not None
            else None
        )
        can_true = (rate is not None and rate > 0) or (column is not None and bool(column.any()))
        can_false = (rate is not None and rate < 1) or (
            column is not None and column.size > 0 and not bool(column.all())
        )
        facts.append((label, FLUENT_FACT))
        initial[label] = (can_true, can_false)
    for label in definition.derived_fluents:
        facts.append((label, FLUENT_FACT))
        initial[label] = (False, False)
    # numeric thresholds
    for fluent in definition.numeric_fluents:
        low, high = definition.numeric_ranges[fluent]
        distribution = definition.numeric_initial[fluent]
        drift = definition.numeric_drift.get(fluent, 0.0)
        column = (
            definition.initial_numeric[:, definition.numeric_index(fluent)]
            if definition.initial_numeric is not None
            else None
        )
        for threshold in thresholds[fluent]:
            label = numeric_fact(fluent, threshold)
            above = (
                (column is not None and bool((column > threshold).any()))
                or distribution.can_exceed(low, high, threshold)
                or (drift > 0 and threshold < high)
            )
            below = (
                (column is not None and bool((column <= threshold).any()))
                or distribution.can_reach_below(low, high, threshold)
                or (drift < 0 and threshold >= low)
            )
            facts.append((label, NUMERIC_FACT))
            initial[label] = (above, below)
    # pair fluents: a pair holds (true) or is absent (false)
    for i, fluent in enumerate(definition.pair_fluents):
        matrix = definition.initial_pairs[i] if definition.initial_pairs is not None else None
        if fluent.total:
            holds = definition.place_count > 0 and definition.entity_count > 0
            absent = definition.place_count >= 2
        else:
            rate = fluent.initial_rate
            holds = (rate is not None and rate > 0) or (matrix is not None and bool(matrix.any()))
            absent = (
                rate is None
                or rate < 1
                or (matrix is not None and matrix.size > 0 and not bool(matrix.all()))
            )
        facts.append((fluent.label, PAIR_FACT))
        initial[fluent.label] = (holds, absent)
    linked = _linked_specs(definition)
    for spec in linked:
        facts.append((spec.output, spec.kind))
        initial[spec.output] = (False, False)
    # the count thresholds the definition reads (stage d5): static kinds of fact, each true or
    # false at the start for the entities it holds of, never produced
    for label, column in count_fact_columns(definition).items():
        facts.append((label, COUNT_FACT))
        initial[label] = (bool(column.any()), bool((~column).any()))
    facts.append((_NEVER, FLUENT_FACT))
    initial[_NEVER] = (False, False)
    rules = _rule_specs(definition, statics)
    actions: list[ActionSpec] = []
    for et in definition.event_types:
        if not et.performable:
            continue
        able = True if effects_only else _able_any(definition, et)
        precondition = (
            () if effects_only else tuple(_literal_key(definition, lit) for lit in et.precondition)
        )
        effects = tuple(_effect_spec(definition, e, thresholds, statics) for e in et.effects)
        if effects_only:
            effects = tuple(EffectSpec(e.text, e.produces, ()) for e in effects)
        actions.append(ActionSpec(et.label, able, precondition, effects))
    visible = tuple(f for f in facts if f[0] != _NEVER)
    problem = Problem(visible, initial, rules, linked, tuple(actions))
    return problem


def analyze(definition: RuntimeDefinition, level: str = "symbol") -> Reachability:
    """The reachability analysis of a definition at a level (``symbol`` or ``individual``)."""
    if level not in LEVELS:
        raise WorldError(f"the reachability level is symbol or individual, not {level!r}")
    problem = problem_of(definition)
    result = _solve_with_never(problem)
    if level == "individual":
        exceptions, depths, never_able = individual_analysis(definition, result)
        result = Reachability(
            result.facts,
            result.depths,
            result.rounds,
            result.edges,
            result.requires,
            "individual",
            tuple(exceptions),
            depths,
            never_able,
        )
    return result


def _solve_with_never(problem: Problem) -> Reachability:
    """Solve with the hidden never-possible fact present (a static condition no individual
    satisfies points at it), then drop it from the facts."""
    facts = problem.facts + ((_NEVER, FLUENT_FACT),)
    full = Problem(facts, problem.initial, problem.rules, problem.linked, problem.actions)
    result = solve(full)
    return Reachability(
        tuple(f for f in result.facts if f.label != _NEVER),
        result.depths,
        result.rounds,
        tuple(e for e in result.edges if e[2] != _NEVER),
        {
            label: tuple(k for k in keys if k[0] != _NEVER)
            for label, keys in result.requires.items()
        },
    )


# ---------------------------------------------------------------------------------------------
# The individual level
# ---------------------------------------------------------------------------------------------


class _Individuals:
    """The relaxed planning graph over every individual: the possible values of every fact of
    every entity, and of every pair of individuals."""

    def __init__(self, definition: RuntimeDefinition) -> None:
        self.definition = definition
        self.n = definition.entity_count
        self.m = definition.place_count
        self.statics = _static_values(definition)
        self.thresholds = _thresholds(definition)
        # the count thresholds (stage d5): static, per entity
        self.count: dict[tuple[str, bool], np.ndarray] = {}
        for label, column in count_fact_columns(definition).items():
            self.count[(label, True)] = column
            self.count[(label, False)] = ~column
        n = self.n
        self.fluent: dict[tuple[str, bool], np.ndarray] = {}
        for label in definition.base_fluents:
            rate = definition.initial_rates.get(label)
            column = (
                definition.initial_values[:, definition.base_fluent_index(label)].astype(bool)
                if definition.initial_values is not None
                else np.zeros(n, dtype=bool)
            )
            true = np.full(n, rate is not None and rate > 0, dtype=bool) | column
            false = np.full(n, rate is not None and rate < 1, dtype=bool) | ~column
            self.fluent[(label, True)] = true
            self.fluent[(label, False)] = false
        for label in definition.derived_fluents:
            self.fluent[(label, True)] = np.zeros(n, dtype=bool)
            self.fluent[(label, False)] = np.zeros(n, dtype=bool)
        self.numeric: dict[tuple[str, bool], np.ndarray] = {}
        for f in definition.numeric_fluents:
            low, high = definition.numeric_ranges[f]
            distribution = definition.numeric_initial[f]
            drift = definition.numeric_drift.get(f, 0.0)
            column = (
                definition.initial_numeric[:, definition.numeric_index(f)]
                if definition.initial_numeric is not None
                else np.full(n, np.nan)
            )
            for t in self.thresholds[f]:
                label = numeric_fact(f, t)
                above = (
                    (column > t) | distribution.can_exceed(low, high, t) | (drift > 0 and t < high)
                )
                below = (
                    (column <= t)
                    | distribution.can_reach_below(low, high, t)
                    | (drift < 0 and t >= low)
                )
                self.numeric[(label, True)] = np.asarray(above, dtype=bool)
                self.numeric[(label, False)] = np.asarray(below, dtype=bool)
        self.pair: dict[tuple[str, bool], np.ndarray] = {}
        for i, fluent in enumerate(definition.pair_fluents):
            matrix = (
                definition.initial_pairs[i].astype(bool)
                if definition.initial_pairs is not None
                else np.zeros((n, self.m if fluent.total else n), dtype=bool)
            )
            if fluent.total:
                # the initial places are the habitats' draw: any place can be an entity's
                # (generous), and with two places or more any pair can be absent
                holds = np.ones_like(matrix)
                absent = np.ones_like(matrix) if self.m >= 2 else np.zeros_like(matrix)
            else:
                rate = fluent.initial_rate or 0.0
                holds = matrix | (rate > 0)
                absent = ~matrix | (rate < 1)
                np.fill_diagonal(holds, False)
            self.pair[(fluent.label, True)] = holds
            self.pair[(fluent.label, False)] = absent
        self.linked = _linked_specs(definition)
        self.rules = _rule_specs(definition, self.statics)
        self.derived: dict[tuple[str, bool], np.ndarray] = {}
        self.depth_fluent: dict[tuple[str, bool], np.ndarray] = {}
        self.settle()

    # Reading --------------------------------------------------------------------------------

    def values(self, key: tuple[str, bool]) -> np.ndarray:
        """The possible array of a fact value: over the entities for a one-place fact, over
        the pairs for a two-place one."""
        if key in self.fluent:
            return self.fluent[key]
        if key in self.numeric:
            return self.numeric[key]
        if key in self.pair:
            return self.pair[key]
        if key in self.count:
            return self.count[key]
        return self.derived[key]

    def settle(self) -> None:
        while True:
            changed = False
            for spec in self.linked:
                for value in (True, False):
                    new = self._linked_values(spec, value)
                    old = self.derived.get((spec.output, value))
                    if old is None or (new & ~old).any():
                        self.derived[(spec.output, value)] = new if old is None else (old | new)
                        changed = changed or old is None or bool((new & ~old).any())
            for rule in self.rules:
                for value in (True, False):
                    new = self._rule_values(rule, value)
                    old = self.fluent[(rule.output, value)]
                    if (new & ~old).any():
                        self.fluent[(rule.output, value)] = old | new
                        changed = True
            if not changed:
                return

    def _linked_values(self, spec: LinkedSpec, value: bool) -> np.ndarray:
        definition = self.definition
        holds = self.pair[(spec.source, True)]
        absent = self.pair[(spec.source, False)]
        fluent = definition.pair_fluent(spec.source)
        if spec.kind == SOME_FACT:
            if value:
                return holds.any(axis=1)
            return absent.all(axis=1) if not fluent.total else np.zeros(self.n, dtype=bool)
        if spec.kind == SOMEOF_FACT:
            if value:
                return holds.any(axis=0)
            return absent.all(axis=0)
        fact = definition.computed_fact(spec.output)
        if fact.form == PARTNERS_RELATED:
            relation = (
                np.eye(holds.shape[1], dtype=bool)
                if fact.relation is None
                else relation_matrix(definition, fact.relation)
            )
            if value:
                reach = (holds.astype(np.int64) @ relation.astype(np.int64)) > 0
                result = (reach.astype(np.int64) @ holds.T.astype(np.int64)) > 0
            else:
                # the two partners can fail to be related when some partner of either can
                # be missing, or two possible partners are unrelated
                unrelated = (holds.astype(np.int64) @ (~relation).astype(np.int64)) > 0
                result = ((unrelated.astype(np.int64) @ holds.T.astype(np.int64)) > 0) | (
                    absent.any(axis=1)[:, None] | absent.any(axis=1)[None, :]
                )
            np.fill_diagonal(result, False)
            return result
        if fact.form == PARTNER_WITH:
            assert fact.feature is not None
            if fact.forward:
                rows, free = holds, absent
                sort = _partner_sort(fluent)
            else:
                rows, free = holds.T, absent.T
                sort = ENTITY_SORT
            column = feature_column(definition, sort, fact.feature)
            if value:
                return (rows & column[None, :]).any(axis=1)
            return (free | ~column[None, :]).all(axis=1) | (
                np.zeros(rows.shape[0], dtype=bool) if fluent.total else (free.any(axis=1))
            )
        if fact.form == CHAIN:
            # stage d6: a chain from x to y is possible when the possible pairs join them; it
            # can fail to hold when no path of pairs that can never be absent joins them
            if value:
                result = transitive_closure(holds)
            else:
                result = ~transitive_closure(holds & ~absent)
            np.fill_diagonal(result, False)
            return result
        assert fact.form == PARTNER_RELATED_TO and fact.relation is not None
        relation = relation_matrix(definition, fact.relation)
        if fact.forward:
            rows = holds
            free = absent
        else:
            rows = holds.T
            free = absent.T
        if value:
            result = (rows.astype(np.int64) @ relation.astype(np.int64)) > 0
        else:
            result = ((rows.astype(np.int64) @ (~relation).astype(np.int64)) > 0) | free.any(
                axis=1
            )[:, None]
        return result

    def _rule_values(self, rule: RuleSpec, value: bool) -> np.ndarray:
        """The entities for which the rule can give ``value``: those for which some row of the
        truth table has every input possible for the entity (a static literal has its exact
        value for the entity)."""
        n = self.n
        record = next(r for r in self.definition.record["rules"] if r["output"] == rule.output)
        columns: list[tuple[np.ndarray, np.ndarray]] = []
        for label, index in zip(rule.inputs, record["inputs"], strict=True):
            if label is not None:
                columns.append((self.values((label, True)), self.values((label, False))))
                continue
            reads = self.definition.literals[index].reads
            if reads["kind"] == "feature":
                column = np.asarray(self.statics[reads["feature"]], dtype=bool)
            else:
                values = self.definition.scalar_values[
                    :, self.definition.scalars.index(reads["scalar"])
                ]
                column = values > reads["threshold"]
            columns.append((column, ~column))
        result = np.zeros(n, dtype=bool)
        arity = rule.table.arity
        for index, bit in enumerate(rule.table.bits):
            if bool(bit) != value:
                continue
            row = np.ones(n, dtype=bool)
            for i in range(arity):
                setting = (index >> (arity - 1 - i)) & 1
                row &= columns[i][0] if setting else columns[i][1]
            result |= row
        return result

    # Actions --------------------------------------------------------------------------------

    def literal_values(
        self, lit: Literal | PairLiteral, agents: np.ndarray, patients: np.ndarray | None
    ) -> np.ndarray:
        """Whether the literal can hold for each binding."""
        roles = {"agent": agents}
        if patients is not None:
            roles["patient"] = patients
        if isinstance(lit, PairLiteral):
            array = self.values((_pair_literal_fact(lit), lit.value))
            if lit.second is None:
                return array[roles[lit.first]]
            return array[roles[lit.first], roles[lit.second]]
        key = _literal_key(self.definition, lit)
        return self.values(key)[roles[lit.role]]

    def condition_values(self, lit, agents: np.ndarray, patients: np.ndarray | None) -> np.ndarray:
        roles = {"agent": agents}
        if patients is not None:
            roles["patient"] = patients
        if isinstance(lit, PairLiteral):
            array = self.values((_pair_literal_fact(lit), lit.value))
            if lit.second is None:
                return array[roles[lit.first]]
            return array[roles[lit.first], roles[lit.second]]
        if lit.numeric:
            return self.values((numeric_fact(lit.symbol, float(lit.threshold)), lit.value))[
                roles[lit.role]
            ]
        if lit.kind == "fluent":
            return self.values((lit.symbol, lit.value))[roles[lit.role]]
        column = np.asarray(self.statics[lit.symbol], dtype=bool)
        return (column == lit.value)[roles[lit.role]]

    def run(self) -> None:
        """The rounds of the relaxed planning graph by individual: in each round, every
        performable event type's bindings whose precondition can hold against the facts
        possible so far are found first (the round in which a binding first can is its
        depth, recorded for the individual of the event type's first role in
        ``event_depth``), then every effect of those bindings whose condition can hold is
        produced, then the derived facts settle. Round 0 reads the initial possibilities, so
        a depth of 0 is an event type the individual can do from the start; the fixed point
        is the same whatever the order (the operators are monotone), and the exceptions read
        it."""
        definition = self.definition
        actions = []
        self.event_depth: dict[str, np.ndarray] = {}
        self.admitted: dict[str, np.ndarray] = {}
        for et in definition.event_types:
            if not et.performable:
                continue
            if et.place:
                table = place_able_table(definition)[et.label]
                agents, patients = np.nonzero(table)
            elif et.arity == 1:
                table = able_table(definition)[et.label]
                agents, patients = np.nonzero(table)[0], None
            else:
                table = able_table(definition)[et.label]
                agents, patients = np.nonzero(table)
            actions.append((et, agents, patients))
            self.event_depth[et.label] = np.full(self.n, -1, dtype=np.int64)
            # the individuals the requirement admits in the first role (WM.187)
            self.admitted[et.label] = np.unique(agents)
        for round_number in range(10_000):
            # the bindings that can act this round, read before anything is produced
            ready = []
            for et, agents, patients in actions:
                if agents.size == 0:
                    continue
                ok = np.ones(agents.size, dtype=bool)
                for lit in et.precondition:
                    ok &= self.literal_values(lit, agents, patients)
                if not ok.any():
                    continue
                a = agents[ok]
                p = patients[ok] if patients is not None else None
                depth = self.event_depth[et.label]
                first = np.unique(a)
                depth[first[depth[first] < 0]] = round_number
                productions = []
                for effect in et.effects:
                    good = np.ones(a.size, dtype=bool)
                    for lit in effect.condition:
                        good &= self.condition_values(lit, a, p)
                    if not good.any():
                        continue
                    roles = {"agent": a[good]}
                    if p is not None:
                        roles["patient"] = p[good]
                    productions.append((effect, roles))
                ready.append(productions)
            changed = False
            for productions in ready:
                for effect, roles in productions:
                    changed |= self._produce(effect, roles)
            if not changed:
                self.rounds = round_number
                return
            self.settle()
        raise WorldError("the reachability analysis by individual did not settle")

    def never_able(self) -> dict[str, tuple[str, ...]]:
        """The individuals that can never perform each performable event type although its
        requirement admits them in its first role (Jon's ruling WM.187), in table order: the
        admitted individuals whose depth is -1 after the rounds."""
        entities = self.definition.entity_labels
        found: dict[str, tuple[str, ...]] = {}
        for label, depth in self.event_depth.items():
            admitted = self.admitted[label]
            never = admitted[depth[admitted] < 0]
            found[label] = tuple(entities[int(i)] for i in never)
        return found

    def depth_summary(self) -> dict[str, Any]:
        """The depth by individual (WM.111): per performable event type, over the individuals
        of its first role, and the totals."""
        by_event_type: dict[str, dict[str, Any]] = {}
        total_two_or_more = 0
        with_two_or_more = 0
        for label, depth in self.event_depth.items():
            can = depth[depth >= 0]
            two_or_more = int((depth >= 2).sum())
            total_two_or_more += two_or_more
            with_two_or_more += 1 if two_or_more else 0
            by_event_type[label] = {
                "median_depth": float(np.median(can)) if can.size else None,
                "two_or_more": two_or_more,
                "never": int((depth < 0).sum()),
                "can": int(can.size),
            }
        return {
            "event_types": by_event_type,
            "two_or_more": total_two_or_more,
            "event_types_with_two_or_more": with_two_or_more,
        }

    def _produce(self, effect: Effect, roles: Mapping[str, np.ndarray]) -> bool:
        if effect.carry:
            return self._produce_carry(effect, roles)
        if effect.ending:
            # an automatic ending (stage d3a): every pair of the role's entity, as first and
            # as second argument, on its pair fluent and on those included in it, can be absent
            changed = False
            rows = roles[effect.role]
            for fluent in (effect.fluent, *self.definition.links.included_in(effect.fluent)):
                array = self.pair[(fluent, False)]
                before = bool(array[rows, :].all() and array[:, rows].all())
                array[rows, :] = True
                array[:, rows] = True
                changed |= not before
            return changed
        if effect.pair:
            assert effect.second is not None
            array = self.pair[(effect.fluent, bool(effect.value))]
            rows, columns = roles[effect.role], roles[effect.second]
            before = array[rows, columns].all()
            array[rows, columns] = True
            return not bool(before)
        changed = False
        if effect.numeric:
            up = float(effect.value) > 0
            for t in self.thresholds.get(effect.fluent, ()):
                array = self.numeric[(numeric_fact(effect.fluent, t), up)]
                before = array[roles[effect.role]].all()
                array[roles[effect.role]] = True
                changed |= not bool(before)
            return changed
        array = self.fluent[(effect.fluent, bool(effect.value))]
        before = array[roles[effect.role]].all()
        array[roles[effect.role]] = True
        return not bool(before)

    def _carried_closure(self, location: str) -> np.ndarray:
        """Which entities each entity may carry, directly or through chains, on the carrying
        pair fluents scoped to the location fluent, whatever the conditions say (a sound
        over-approximation): ``C[x, y]`` from the possible pairs so far, as the reflexive and
        transitive closure of the carrying relation."""
        definition = self.definition
        n = self.n
        direct = np.eye(n, dtype=bool)
        for fluent in carrying_fluents(definition.pair_fluents, definition.links, location):
            possible = self.pair[(fluent.label, True)]
            direct |= possible if fluent.carrier_first else possible.T
        closure = direct
        while True:
            # repeated squaring: the paths of length up to 2^k
            squared = (closure.astype(np.uint8) @ closure.astype(np.uint8)) > 0
            if np.array_equal(squared, closure):
                return closure
            closure = squared

    def _produce_carry(self, effect: Effect, roles: Mapping[str, np.ndarray]) -> bool:
        """A carry effect (stage d3b): every entity the mover may carry can be at the move's
        place, and every pair of such an entity on a pair fluent scoped to the location fluent,
        or included in one, can be absent."""
        definition = self.definition
        location = definition.links[effect.link].location  # type: ignore[index]
        assert location is not None
        closure = self._carried_closure(location)
        movers, places = roles["agent"], roles["patient"]
        targets = np.zeros((self.n, self.m), dtype=bool)
        targets[movers, places] = True
        carried_targets = (closure.T.astype(np.uint8) @ targets.astype(np.uint8)) > 0
        array = self.pair[(location, True)]
        before = bool((array | ~carried_targets).all())
        array |= carried_targets
        changed = not before
        moving = closure[movers].any(axis=0)
        for scope in definition.links.scopes_on(location):
            for fluent in (scope.first, *definition.links.included_in(scope.first)):
                absent = self.pair[(fluent, False)]
                was = bool(absent[moving, :].all() and absent[:, moving].all())
                absent[moving, :] = True
                absent[:, moving] = True
                changed |= not was
        return changed


def individual_analysis(
    definition: RuntimeDefinition, symbol_result: Reachability
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, tuple[str, ...]]]:
    """The analysis over every individual: the exceptions (the facts of an individual, or of
    a pair of individuals, that can never hold although their kind can), the depth by
    individual (WM.111), and the individuals that can never perform each event type although
    its requirement admits them (WM.187)."""
    analysis = _Individuals(definition)
    analysis.run()
    return (
        _exceptions(definition, symbol_result, analysis),
        analysis.depth_summary(),
        analysis.never_able(),
    )


def individual_exceptions(
    definition: RuntimeDefinition, symbol_result: Reachability
) -> list[dict[str, Any]]:
    """The facts of an individual (or of a pair of individuals) that can never hold although
    their kind can, by the analysis over every individual."""
    return individual_analysis(definition, symbol_result)[0]


def _exceptions(
    definition: RuntimeDefinition, symbol_result: Reachability, analysis: _Individuals
) -> list[dict[str, Any]]:
    entities = definition.entity_labels
    places = definition.place_labels
    exceptions: list[dict[str, Any]] = []
    for fact in symbol_result.facts:
        for value in (True, False):
            if not fact.can(value):
                continue
            array = analysis.values((fact.label, value))
            if array.all():
                continue
            if array.ndim == 1:
                for i in np.flatnonzero(~array):
                    exceptions.append(
                        {"fact": fact.label, "individual": entities[int(i)], "value": value}
                    )
            else:
                second = places if array.shape[1] == len(places) and places else entities
                if array.shape[1] == len(entities):
                    second = entities
                rows, columns = np.nonzero(~array)
                for r, c in zip(rows, columns, strict=True):
                    if second is entities and r == c:
                        continue
                    exceptions.append(
                        {
                            "fact": fact.label,
                            "individual": f"{entities[int(r)]}, {second[int(c)]}",
                            "value": value,
                        }
                    )
    return exceptions


__all__ = [
    "DEPENDENCIES_FILE",
    "FACT_KINDS",
    "LEVELS",
    "REACHABILITY_FILE",
    "REACHABILITY_INDIVIDUAL_FILE",
    "Reachability",
    "analyze",
    "individual_analysis",
    "individual_exceptions",
    "problem_of",
]
