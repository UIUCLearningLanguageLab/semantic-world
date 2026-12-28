"""The relaxed planning graph (Blum and Furst, 1997) behind the reachability analysis of stage d2
(``reachability.py``), over an abstract problem: facts with two sides, dependent facts (rules
over truth tables and facts linked to a pair fluent), and actions (an event type's able binding,
precondition, and effects). The generator reads it for the rules of phase (c) over the effects
alone (``dead_values_of_effects``); ``reachability.py`` builds the problem of a definition and adds
the individual level. Kept apart from ``reachability.py`` so that ``event_types.py`` can import it
without a cycle through the definition.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import polars as pl

from semantic_world.common.boolean import TruthTable
from semantic_world.world.dynamics import Effect
from semantic_world.world.errors import WorldError

REACHABILITY_FILE = "reachability.csv"
REACHABILITY_INDIVIDUAL_FILE = "reachability_individual.csv"
NEVER_ABLE_FILE = "never_able.csv"
"""With reachability by individual (Jon's ruling WM.187, the stage d8b follow-up): the
individuals the requirement of an event type admits in its first role that can never perform
it, one row per ``event_type`` and ``individual``."""
DEPENDENCIES_FILE = "dependencies.csv"
LEVELS = ("symbol", "individual")

FLUENT_FACT = "fluent"
NUMERIC_FACT = "numeric"
PAIR_FACT = "pair"
SOME_FACT = "some"
SOMEOF_FACT = "someof"
COMPUTED_FACT = "computed"
COUNT_FACT = "count"
"""A count threshold a requirement or a rule reads (stage d5): ``COUNT.PART.<n>>=k``, static,
true for the entities with at least k of the part, at depth 0 or never."""
FACT_KINDS = (
    FLUENT_FACT,
    NUMERIC_FACT,
    PAIR_FACT,
    SOME_FACT,
    SOMEOF_FACT,
    COMPUTED_FACT,
    COUNT_FACT,
)


def numeric_fact(fluent: str, threshold: float) -> str:
    """The label of a numeric fluent's threshold fact: ``NUMFL.1>0.5`` (``>`` true, ``<=``
    false), written as the threshold literals of the rules are."""
    return f"{fluent}>{threshold:.4f}"


def some_fact(pair_fluent: str) -> str:
    """The label of the fact that an individual's row of a pair fluent holds a pair."""
    return f"SOME.{pair_fluent}"


def someof_fact(pair_fluent: str) -> str:
    """The label of the fact that an individual's column of a pair fluent holds a pair."""
    return f"SOMEOF.{pair_fluent}"


# ---------------------------------------------------------------------------------------------
# The abstract problem: facts, dependent facts, and actions
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class RuleSpec:
    """A derived fact computed by a truth table over other facts: a derived fluent's rule. An
    input with a label of None is a static literal, whose possible values are ``static``."""

    output: str
    inputs: tuple[str | None, ...]
    static: tuple[frozenset[bool], ...]
    """For each input, the values it can take on its own: both for a fact (read from the
    analysis), the values present among the individuals for a static literal."""
    table: TruthTable


@dataclass(frozen=True)
class LinkedSpec:
    """A fact whose truth follows a pair fluent's: ``SOME``, ``SOMEOF``, and the computed facts.
    It can be true when its source's true side is possible and ``true_static`` holds (the
    static side: the feature has a true value among the partners, the relation holds for some
    pair); it can be false when ``false_static`` holds (every world of phase (d) lets a partner
    be missing, or the static side fail, for some individual: the generous reading), and when
    ``false_needs_absence`` only if the source's false side is possible too."""

    output: str
    kind: str
    source: str
    true_static: bool
    false_static: bool
    false_needs_absence: bool


@dataclass(frozen=True)
class EffectSpec:
    """What one effect of an action produces, under its condition."""

    text: str
    produces: tuple[tuple[str, bool], ...]
    condition: tuple[tuple[str, bool], ...] = ()


@dataclass(frozen=True)
class ActionSpec:
    """An event type as the analysis sees it: whether it has an able binding, the fact values
    its precondition needs, and its effects."""

    label: str
    able: bool
    precondition: tuple[tuple[str, bool], ...]
    effects: tuple[EffectSpec, ...]


@dataclass(frozen=True)
class Problem:
    """The symbol-level reachability problem of a world."""

    facts: tuple[tuple[str, str], ...]
    """Every fact as ``(label, kind)``, in output order."""
    initial: Mapping[str, tuple[bool, bool]]
    """For each fact of the start: whether it can be true and whether it can be false before
    any event."""
    rules: tuple[RuleSpec, ...]
    linked: tuple[LinkedSpec, ...]
    actions: tuple[ActionSpec, ...]


@dataclass(frozen=True)
class FactResult:
    label: str
    kind: str
    depth_true: int | None
    depth_false: int | None

    @property
    def can_true(self) -> bool:
        return self.depth_true is not None

    @property
    def can_false(self) -> bool:
        return self.depth_false is not None

    def can(self, value: bool) -> bool:
        return self.can_true if value else self.can_false

    def depth(self, value: bool) -> int | None:
        return self.depth_true if value else self.depth_false


@dataclass(frozen=True)
class Reachability:
    """The result of the symbol-level analysis: every fact's two sides with their depths, every
    performable event type's depth (None when it can never occur), the rounds the analysis
    took, and the dependency edges ``(enabler, enabled, fact, value)``."""

    facts: tuple[FactResult, ...]
    depths: Mapping[str, int | None]
    rounds: int
    edges: tuple[tuple[str, str, str, bool], ...]
    requires: Mapping[str, tuple[tuple[str, bool], ...]]
    """Each performable event type's precondition fact values."""
    level: str = "symbol"
    exceptions: tuple[dict[str, Any], ...] = ()
    """With reachability by individual, the facts of an individual that can never hold although
    their kind can (``fact``, ``individual``, ``value``), in output order."""
    individual_depths: Mapping[str, Any] = field(default_factory=dict)
    """With reachability by individual, the depth by individual (Jon's ruling WM.111 on stage
    d2's question 5, a measurement only): for each performable event type, over the
    individuals of its first role, ``median_depth`` (the median round in which an individual
    can first do the event type, among those that ever can), ``two_or_more`` (the individuals
    that need two rounds or more), ``never`` (the individuals that never can), and ``can``;
    and the totals ``two_or_more`` and ``event_types_with_two_or_more``."""
    never_able: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    """With reachability by individual (Jon's ruling WM.187): for each performable event type,
    the individuals its requirement admits in its first role that can never perform it, in
    table order; the ``never`` count of ``individual_depths`` counts every individual, these
    among them. The corpus's rule against empty statements reads it for ``able_now``
    negatives."""

    def __post_init__(self) -> None:
        object.__setattr__(self, "_by_label", {f.label: f for f in self.facts})

    def fact(self, label: str) -> FactResult:
        try:
            return self._by_label[label]  # type: ignore[attr-defined]
        except KeyError:
            raise WorldError(f"{label} is not a fact of the reachability analysis") from None

    def __contains__(self, label: object) -> bool:
        return label in self._by_label  # type: ignore[attr-defined]

    def can_true(self, label: str) -> bool:
        return self.fact(label).can_true

    def can_false(self, label: str) -> bool:
        return self.fact(label).can_false

    def never(self) -> list[tuple[str, bool]]:
        """The fact values that can never hold, as ``(fact, value)``, in output order."""
        found: list[tuple[str, bool]] = []
        for fact in self.facts:
            if not fact.can_true:
                found.append((fact.label, True))
            if not fact.can_false:
                found.append((fact.label, False))
        return found

    # Tables ---------------------------------------------------------------------------------

    def frame(self) -> pl.DataFrame:
        """``derived/reachability.csv``: one row per kind of fact."""
        return pl.DataFrame(
            {
                "fact": [f.label for f in self.facts],
                "kind": [f.kind for f in self.facts],
                "can_true": [f.can_true for f in self.facts],
                "can_false": [f.can_false for f in self.facts],
                "depth_true": [f.depth_true for f in self.facts],
                "depth_false": [f.depth_false for f in self.facts],
            },
            schema={
                "fact": pl.Utf8,
                "kind": pl.Utf8,
                "can_true": pl.Boolean,
                "can_false": pl.Boolean,
                "depth_true": pl.Int64,
                "depth_false": pl.Int64,
            },
        )

    def individual_frame(self) -> pl.DataFrame:
        """``derived/reachability_individual.csv``: the exceptions of the individual level
        (empty at the symbol level)."""
        return pl.DataFrame(
            {
                "fact": [e["fact"] for e in self.exceptions],
                "individual": [e["individual"] for e in self.exceptions],
                "value": [e["value"] for e in self.exceptions],
            },
            schema={"fact": pl.Utf8, "individual": pl.Utf8, "value": pl.Boolean},
        )

    def never_able_frame(self) -> pl.DataFrame:
        """``derived/never_able.csv``: the individuals that can never perform an event type
        although its requirement admits them (empty at the symbol level)."""
        rows = [
            (label, individual)
            for label, individuals in self.never_able.items()
            for individual in individuals
        ]
        return pl.DataFrame(
            {
                "event_type": [label for label, _ in rows],
                "individual": [individual for _, individual in rows],
            },
            schema={"event_type": pl.Utf8, "individual": pl.Utf8},
        )

    def dependencies_frame(self) -> pl.DataFrame:
        """``derived/dependencies.csv``: one row per performable event type (``event_type``,
        ``depth``, with ``enabler``, ``fact``, and ``value`` empty), then one row per edge (the
        enabled event type, its depth, the enabler, and the fact value the enabler's effect
        produces for the enabled one's precondition)."""
        rows: list[dict[str, Any]] = [
            {"event_type": label, "depth": depth, "enabler": None, "fact": None, "value": None}
            for label, depth in self.depths.items()
        ]
        rows.extend(
            {
                "event_type": enabled,
                "depth": self.depths.get(enabled),
                "enabler": enabler,
                "fact": fact,
                "value": value,
            }
            for enabler, enabled, fact, value in self.edges
        )
        return pl.DataFrame(
            rows,
            schema={
                "event_type": pl.Utf8,
                "depth": pl.Int64,
                "enabler": pl.Utf8,
                "fact": pl.Utf8,
                "value": pl.Boolean,
            },
        )

    def summary(self) -> dict[str, Any]:
        """The ``dependencies`` block of ``world_stats.yaml``: summary numbers only (WM.102).
        ``depths`` counts the event types at each depth (``never`` for those that can never
        occur); ``max_depth`` is the deepest; ``edges`` the number of enabling edges;
        ``branches`` the event types some precondition fact of which more than one event type
        can produce; ``shared_subgoals`` the fact values that the preconditions of more than one
        event type need and some effect produces; ``fact_depths`` counts the fact values at
        each depth."""
        depths: dict[str, int] = {}
        for depth in self.depths.values():
            key = "never" if depth is None else str(depth)
            depths[key] = depths.get(key, 0) + 1
        producers: dict[tuple[str, str, bool], set[str]] = {}
        for enabler, enabled, fact, value in self.edges:
            producers.setdefault((enabled, fact, value), set()).add(enabler)
        branches = {enabled for (enabled, _, _), found in producers.items() if len(found) > 1}
        needed: dict[tuple[str, bool], set[str]] = {}
        for enabled, requirement in self.requires.items():
            for fact, value in requirement:
                needed.setdefault((fact, value), set()).add(enabled)
        produced = {(fact, value) for _, _, fact, value in self.edges}
        shared = [key for key, found in needed.items() if len(found) > 1 and key in produced]
        fact_depths: dict[str, int] = {}
        for fact in self.facts:
            for depth in (fact.depth_true, fact.depth_false):
                key = "never" if depth is None else str(depth)
                fact_depths[key] = fact_depths.get(key, 0) + 1
        finite = [d for d in self.depths.values() if d is not None]
        block: dict[str, Any] = {
            "rounds": self.rounds,
            "event_types": len(self.depths),
            "depths": dict(sorted(depths.items(), key=_depth_key)),
            "max_depth": max(finite) if finite else None,
            "edges": len(self.edges),
            "branches": len(branches),
            "shared_subgoals": len(shared),
            "fact_depths": dict(sorted(fact_depths.items(), key=_depth_key)),
        }
        if self.level == "individual" and self.individual_depths:
            block["by_individual"] = dict(self.individual_depths)
        return block

    def reachability_summary(self) -> dict[str, Any]:
        """The ``reachability`` block of ``world_stats.yaml``: the level, the facts by kind, the
        fact values that can never hold, and with reachability by individual the number of
        exceptions and of individuals that can never perform an event type whose requirement
        admits them (``never_able``, WM.187)."""
        by_kind: dict[str, int] = {}
        for fact in self.facts:
            by_kind[fact.kind] = by_kind.get(fact.kind, 0) + 1
        never = self.never()
        block: dict[str, Any] = {
            "level": self.level,
            "facts": len(self.facts),
            "by_kind": by_kind,
            "never_true": [f for f, v in never if v],
            "never_false": [f for f, v in never if not v],
        }
        if self.level == "individual":
            block["individual_exceptions"] = len(self.exceptions)
            block["never_able"] = sum(len(found) for found in self.never_able.values())
        return block


def _depth_key(item: tuple[str, int]) -> tuple[int, int]:
    key = item[0]
    return (1, 0) if key == "never" else (0, int(key))


# ---------------------------------------------------------------------------------------------
# The symbol-level analysis over a problem
# ---------------------------------------------------------------------------------------------


def solve(problem: Problem) -> Reachability:
    """Run the relaxed planning graph over a problem."""
    labels = [label for label, _ in problem.facts]
    kinds = dict(problem.facts)
    depth: dict[tuple[str, bool], int | None] = {}
    for label in labels:
        can_true, can_false = problem.initial.get(label, (False, False))
        depth[(label, True)] = 0 if can_true else None
        depth[(label, False)] = 0 if can_false else None
    action_depth: dict[str, int | None] = {a.label: None for a in problem.actions}
    _settle(problem, depth, 0)
    round_number = 0
    while True:
        round_number += 1
        changed = False
        for action in problem.actions:
            if not action.able:
                continue
            if not all(depth[key] is not None for key in action.precondition):
                continue
            if action_depth[action.label] is None:
                action_depth[action.label] = round_number - 1
            for effect in action.effects:
                if not all(depth[key] is not None for key in effect.condition):
                    continue
                for key in effect.produces:
                    if depth.get(key) is None:
                        depth[key] = round_number
                        changed = True
        if changed:
            _settle(problem, depth, round_number)
        if not changed:
            break
    facts = tuple(
        FactResult(label, kinds[label], depth[(label, True)], depth[(label, False)])
        for label in labels
    )
    edges = _edges(problem)
    requires = {a.label: a.precondition for a in problem.actions}
    return Reachability(facts, action_depth, round_number - 1, edges, requires)


def _settle(problem: Problem, depth: dict[tuple[str, bool], int | None], round_number: int) -> None:
    """Add the dependent facts (the rules and the linked facts) that the possible values make
    possible, until nothing more follows, at the given depth."""
    while True:
        changed = False
        for linked in problem.linked:
            source_true = depth[(linked.source, True)] is not None
            source_false = depth[(linked.source, False)] is not None
            if linked.true_static and source_true and depth[(linked.output, True)] is None:
                depth[(linked.output, True)] = round_number
                changed = True
            can_false = linked.false_static and (source_false or not linked.false_needs_absence)
            if can_false and depth[(linked.output, False)] is None:
                depth[(linked.output, False)] = round_number
                changed = True
        for rule in problem.rules:
            possible: list[frozenset[bool]] = []
            for label, static in zip(rule.inputs, rule.static, strict=True):
                if label is None:
                    possible.append(static)
                else:
                    values = {v for v in (True, False) if depth[(label, v)] is not None}
                    possible.append(frozenset(values))
            outputs = _rule_outputs(rule.table, possible)
            for value in outputs:
                if depth[(rule.output, value)] is None:
                    depth[(rule.output, value)] = round_number
                    changed = True
        if not changed:
            return


def _rule_outputs(table: TruthTable, possible: Sequence[frozenset[bool]]) -> set[bool]:
    """The output values a truth table can give when each input ranges over its possible
    values (none when some input has no possible value)."""
    if any(not values for values in possible):
        return set()
    found: set[bool] = set()
    arity = table.arity
    for index, bit in enumerate(table.bits):
        setting = [(index >> (arity - 1 - i)) & 1 for i in range(arity)]
        if all(bool(s) in values for s, values in zip(setting, possible, strict=True)):
            found.add(bool(bit))
            if len(found) == 2:
                break
    return found


def _edges(problem: Problem) -> tuple[tuple[str, str, str, bool], ...]:
    """Every edge ``(enabler, enabled, fact, value)``: the enabler has an effect that produces
    a fact value a literal of the enabled one's precondition needs (the able bindings and the
    possibility of the enabler are not checked: the edge says what could enable what)."""
    produced: dict[str, set[tuple[str, bool]]] = {
        a.label: {key for e in a.effects for key in e.produces} for a in problem.actions
    }
    edges: list[tuple[str, str, str, bool]] = []
    for enabled in problem.actions:
        for key in enabled.precondition:
            for enabler in problem.actions:
                if key in produced[enabler.label]:
                    edges.append((enabler.label, enabled.label, key[0], key[1]))
    return tuple(edges)


# ---------------------------------------------------------------------------------------------
# The rules of phase (c) as special cases (the effects-only reading)
# ---------------------------------------------------------------------------------------------


def dead_values_of_effects(
    base_rates: Mapping[str, float | None],
    pair_rates: Mapping[str, float | None],
    effects: Iterable[Effect],
) -> tuple[set[tuple[str, bool]], set[str]]:
    """The effects-only reading of the analysis, in generation: over the base fluents' initial
    rates, the pair fluents' initial rates (None for a location fluent, whose pairs always
    hold), and every effect of the world known so far, each taken as an action without a
    precondition. Returns the Boolean values ``(fluent, v)`` that can never hold (Jon's ruling
    WM.70: an effect ``:= v`` can never change the state when ``not v`` can never hold; the
    caller turns the dead values into the dead effects) and the pair fluents that can never
    hold (Jon's ruling 1 on stage c2b: a delete on one can never change anything)."""
    facts: list[tuple[str, str]] = []
    initial: dict[str, tuple[bool, bool]] = {}
    for label, rate in base_rates.items():
        facts.append((label, FLUENT_FACT))
        initial[label] = (rate is None or rate > 0, rate is None or rate < 1)
    for label, rate in pair_rates.items():
        facts.append((label, PAIR_FACT))
        initial[label] = (rate is None or rate > 0, True)
    known = {label for label, _ in facts}
    specs = []
    for i, effect in enumerate(effects):
        if effect.numeric:
            continue
        key = (effect.fluent, bool(effect.value))
        if key[0] not in known:
            continue
        specs.append(
            ActionSpec(f"effect.{i}", True, (), (EffectSpec(effect_text(effect), (key,)),))
        )
    result = solve(Problem(tuple(facts), initial, (), (), tuple(specs)))
    dead_boolean = {
        (f.label, True) for f in result.facts if f.kind == FLUENT_FACT and not f.can_false
    } | {(f.label, False) for f in result.facts if f.kind == FLUENT_FACT and not f.can_true}
    dead_pairs = {f.label for f in result.facts if f.kind == PAIR_FACT and not f.can_true}
    return dead_boolean, dead_pairs


def effect_text(effect: Effect) -> str:
    if effect.ending or effect.carry:
        return effect.text
    if effect.pair:
        return f"{effect.fluent}({effect.role}, {effect.second}) := {1 if effect.value else 0}"
    if effect.numeric:
        amount = float(effect.value)
        return f"{effect.role}.{effect.fluent} {'+=' if amount > 0 else '-='} {abs(amount)!r}"
    return f"{effect.role}.{effect.fluent} := {1 if effect.value else 0}"


__all__ = [
    "COMPUTED_FACT",
    "DEPENDENCIES_FILE",
    "COUNT_FACT",
    "FACT_KINDS",
    "FLUENT_FACT",
    "LEVELS",
    "NUMERIC_FACT",
    "PAIR_FACT",
    "REACHABILITY_FILE",
    "NEVER_ABLE_FILE",
    "REACHABILITY_INDIVIDUAL_FILE",
    "SOME_FACT",
    "SOMEOF_FACT",
    "ActionSpec",
    "EffectSpec",
    "FactResult",
    "LinkedSpec",
    "Problem",
    "Reachability",
    "RuleSpec",
    "dead_values_of_effects",
    "effect_text",
    "numeric_fact",
    "solve",
    "some_fact",
    "someof_fact",
]
