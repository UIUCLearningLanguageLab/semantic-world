"""Stage d5b of phase (d): the attachment pair fluent and the arrangement facts
(``docs/specs/WORLD_PHASE_D.md``, "Parts", "Components", WM.84 and WM.99).

The quota ``parts.attachment`` (0 or 1) makes one of the pair fluents between entities the
**attachment pair fluent**, ``PAIRFL.k(component, host)``: asymmetric, functional (a component
is attached to at most one host), scoped to a location fluent, and carried always with the host,
the second argument, as the carrier (``carry.py``). It is drawn from the part
``world:part_quota:attachment`` before the links are drawn, uniformly among the pair fluents
between entities that are not symmetric, that no event file gives a carry mode, and whose new
profile breaks none of the event file's links; a general candidate becomes asymmetric and a
non-functional one functional, so that the drawn links respect the profile. After the links are
drawn, an attachment pair fluent the scope draw left unscoped gets a scope link, labeled after
the existing links, to the location fluent (drawn uniformly from the same part when there are
several). Its initial pairs are drawn again under the links by ``constrain_initial_pairs``, as
every linked pair fluent's are, so that they obey the new profile and have no cycle. An event
file marks the attachment pair fluent instead with ``attachment: true`` in its entry, which must
then say ``symmetry: asymmetric``, ``functional: true``, and ``carry: {mode: always, carrier:
second}`` and be scoped by the file's links. When no pair fluent that is not symmetric qualifies
(the tiny world, whose two pair fluents between entities are symmetric), a symmetric one is taken
and its symmetry set to asymmetric with the rest of the profile (Jon's ruling WM.144, the stage
d5b follow-up): symmetry is a draw, not a fact of the world's design. The shortfall is reported,
and nothing drawn, only when no pair fluent between entities qualifies at all.

With the quota on, the world also has an event type that attaches and one that detaches: when
the drawn effects give the attachment pair fluent no add, or no delete, a two-place leaf event
type without explicit effects is drawn from the part ``world:part_quota:attachment_effects``
and gets one, the component's side drawn uniformly, so that the arrangement facts are never
dead (Jon's ruling WM.110: a form-2 literal is offered only on a pair fluent that can hold).

An **arrangement fact** (WM.99) is a derived Boolean fluent whose rule reads a form-2 literal on
the attachment pair fluent from the host's side, ``SOMEOF.PAIRFL.k.WITH.F`` ("has an attached
thing with feature F"). The quota ``parts.arrangement_rules`` makes that many: after the second
draw of the form-2 rule inputs (``replace_rule_inputs``), derived rules that read none are drawn
uniformly without replacement from the part ``world:part_quota:arrangement_rules``, and each
gets one input replaced by such a literal, the input and the feature drawn as
``replace_rule_inputs`` draws them. The quota ``parts.arrangement_preconditions`` makes that many
event types read an arrangement fact in their precondition, drawn from the part
``world:part_quota:arrangement_preconditions`` (``event_types.py``). With every quota at 0 and
no event file marking an attachment nothing is read from the parts, and every world is
byte-identical to the world of stage d5a.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import numpy as np

from semantic_world.taxonomy.config import ConfigError
from semantic_world.taxonomy.expressions import Var
from semantic_world.taxonomy.generate import TaxonomyResult
from semantic_world.world.carry import check_carry
from semantic_world.world.computed import BACKWARD, ComputedFact, same_label
from semantic_world.world.errors import WorldError
from semantic_world.world.fluents import (
    FluentRule,
    Fluents,
    WithRuleInput,
    _canonical,
    _substitute,
    rule_slots,
    with_rule_inputs,
)
from semantic_world.world.links import SCOPE, Link, Links, check_links, link_label
from semantic_world.world.pair_fluents import (
    CARRY_ALWAYS,
    PairFluent,
    PairFluents,
    attachment_of,
    attachment_problem,
)
from semantic_world.world.places import Places

PART_QUOTA_STREAM = "part_quota"
ATTACHMENT_PART = "attachment"
ATTACHMENT_EFFECTS_PART = "attachment_effects"
ARRANGEMENT_RULES_PART = "arrangement_rules"
ARRANGEMENT_PRECONDITIONS_PART = "arrangement_preconditions"
HOST = "second"
"""The carrier of the attachment pair fluent: the host, its second argument."""


# ---------------------------------------------------------------------------------------------
# The attachment pair fluent
# ---------------------------------------------------------------------------------------------


def draw_attachment(
    pair_fluents: PairFluents,
    links: Links,
    facts: Mapping[str, ComputedFact],
    quota: int,
    rng: np.random.Generator | None,
    explicit: Mapping[str, Mapping[str, Any]] | None = None,
    explicit_source: str | None = None,
    rate: float | None = None,
) -> tuple[PairFluents, Links, dict[str, Any]]:
    """The pair fluents with the attachment pair fluent (WM.84), before the links are drawn:
    an event file's marked entry first (``explicit``: the file's pair fluent entries by label;
    the one with ``attachment`` is checked against the file's ``links``, the file named in an
    error), else, with ``quota`` positive, one drawn from ``rng``
    (``world:part_quota:attachment``) as the module docstring says; a drawn attachment pair
    fluent takes ``rate`` (``parts.attachment_rate``, the stage d7b follow-up, WM.168) as its
    initial rate in place of the one it drew, when given. Returns the pair fluents, the links
    as given, and the counts: ``explicit``, ``candidates``, ``drawn``, ``short``,
    ``profile_set``, ``rate_set``, ``scope_added`` (0 here; ``scope_attachment`` sets it), and
    ``label`` (None when there is none). With the quota at 0 and no marked entry nothing is
    drawn and the inputs are returned as they are."""
    stats: dict[str, Any] = {
        "explicit": 0,
        "candidates": 0,
        "drawn": 0,
        "short": 0,
        "profile_set": 0,
        "rate_set": 0,
        "scope_added": 0,
        "symmetric_candidates": 0,
        "label": None,
    }
    explicit = dict(explicit or {})
    marked = [label for label, entry in explicit.items() if entry.get("attachment")]
    source = explicit_source or "<event file>"
    if len(marked) > 1:
        raise ConfigError(
            source,
            f"pair_fluents.{marked[1]}.attachment",
            f"a second attachment pair fluent; {marked[0]} is marked already, and a world has at "
            f"most one",
        )
    fluents = list(pair_fluents)
    by_label = {f.label: f for f in fluents}
    if marked:
        label = marked[0]
        entry = explicit[label]
        where = f"pair_fluents.{label}.attachment"
        if label not in by_label:
            raise ConfigError(source, where, "unknown pair fluent")
        carry = entry.get("carry") or {}
        if carry.get("mode") != CARRY_ALWAYS or carry.get("carrier") != HOST:
            raise ConfigError(
                source,
                where,
                "the attachment pair fluent carries always with the host, its second argument, "
                "as the carrier: say carry: {mode: always, carrier: second}",
            )
        k = fluents.index(by_label[label])
        try:
            candidate = dataclasses.replace(
                fluents[k], carry=CARRY_ALWAYS, carrier=HOST, attachment=False
            )
        except WorldError as error:
            raise ConfigError(source, where, str(error)) from None
        problem = attachment_problem(candidate)
        if problem is not None:
            raise ConfigError(source, where, f"the attachment pair fluent {problem}")
        fluents[k] = dataclasses.replace(candidate, attachment=True)
        try:
            check_carry([fluents[k]], links, source)
        except WorldError as error:
            raise ConfigError(source, where, str(error)) from None
        stats["explicit"] = 1
        stats["label"] = label
        return PairFluents(tuple(fluents), pair_fluents.initial_pairs), links, stats
    if quota <= 0 or rng is None:
        return pair_fluents, links, stats
    if not any(f.location for f in fluents):
        stats["short"] = quota
        return pair_fluents, links, stats

    def qualifying(symmetric: bool) -> list[tuple[int, PairFluent]]:
        found: list[tuple[int, PairFluent]] = []
        for k, fluent in enumerate(fluents):
            if fluent.location or fluent.symmetric != symmetric or fluent.carries:
                continue
            if fluent.label in explicit:
                continue  # the file gives its profile: the file decides, and marks or does not
            new = dataclasses.replace(
                fluent,
                symmetry="asymmetric",
                functional=True,
                carry=CARRY_ALWAYS,
                carrier=HOST,
                attachment=True,
            )
            trial = {**by_label, fluent.label: new}
            try:
                check_links(links, trial, facts)
            except WorldError:
                continue
            found.append((k, new))
        return found

    candidates = qualifying(symmetric=False)
    stats["candidates"] = len(candidates)
    if not candidates:
        # Jon's ruling WM.144 (the stage d5b follow-up): when no pair fluent between entities
        # that is not symmetric qualifies, a symmetric one is taken and its symmetry set too,
        # since symmetry is a draw, not a fact of the world's design
        candidates = qualifying(symmetric=True)
        stats["symmetric_candidates"] = len(candidates)
    if not candidates:
        stats["short"] = quota
        return pair_fluents, links, stats
    k, new = candidates[int(rng.integers(len(candidates)))]
    old = fluents[k]
    if old.symmetry != new.symmetry or old.functional != new.functional:
        stats["profile_set"] = 1
    if rate is not None and new.initial_rate != rate:
        new = dataclasses.replace(new, initial_rate=float(rate))
        stats["rate_set"] = 1
    fluents[k] = new
    stats["drawn"] = 1
    stats["label"] = new.label
    return PairFluents(tuple(fluents), pair_fluents.initial_pairs), links, stats


def scope_attachment(
    pair_fluents: PairFluents, links: Links, rng: np.random.Generator | None
) -> tuple[Links, int]:
    """The links with a scope link for the attachment pair fluent when the link draw left it
    unscoped: ``LINK.<n+1>`` after the existing links, to the location fluent, drawn uniformly
    from ``rng`` (``world:part_quota:attachment``, after the attachment's own draw) when there
    are several. Returns the links and whether one was added. An event file's attachment pair
    fluent is scoped by the file's links, which ``draw_attachment`` checked."""
    attachment = pair_fluents.attachment
    if attachment is None or rng is None:
        return links, 0
    if any(link.kind == SCOPE and link.first == attachment.label for link in links):
        return links, 0
    locations = list(pair_fluents.locations)
    if not locations:
        raise WorldError(
            f"{attachment.label} is the attachment pair fluent, but the world has no location "
            f"fluent to scope it to"
        )
    location = locations[0] if len(locations) == 1 else locations[int(rng.integers(len(locations)))]
    link = Link(link_label(len(links) + 1), SCOPE, attachment.label, same_label(location.label))
    return Links([*links, link]), 1


# ---------------------------------------------------------------------------------------------
# The arrangement facts
# ---------------------------------------------------------------------------------------------


def arrangement_input(key: str, attachment: str) -> bool:
    """Whether a rule's input key is a form-2 literal on the attachment pair fluent from the
    host's side, ``SOMEOF.<attachment>.WITH.<F>`` (WM.99: "has an attached thing with feature
    F")."""
    return key.startswith(f"SOMEOF.{attachment}.WITH.")


def arrangement_facts(fluents: Fluents, attachment: str | None) -> list[str]:
    """The arrangement facts of the world: the derived fluents whose rule reads a form-2
    literal on the attachment pair fluent from the host's side, in label order; none without
    an attachment pair fluent."""
    if attachment is None:
        return []
    found = [
        rule.output
        for rule in fluents.rules
        if any(arrangement_input(k, attachment) for k in rule.inputs)
    ]
    return sorted(found, key=lambda label: int(label.split(".")[1]))


def arrangement_candidates(
    pair_fluents: PairFluents, taxonomy: TaxonomyResult, places: Places | None
) -> list[WithRuleInput]:
    """The form-2 literals an arrangement fact can read: backward on the attachment pair
    fluent, over the features some entity has and some lacks, in feature order."""
    attachment = pair_fluents.attachment
    if attachment is None:
        return []
    return [
        e
        for e in with_rule_inputs(pair_fluents, taxonomy, places)
        if e.fluent.label == attachment.label and e.fact.direction == BACKWARD
    ]


def apply_arrangement_rules(
    fluents: Fluents,
    taxonomy: TaxonomyResult,
    places: Places | None,
    pair_fluents: PairFluents,
    quota: int,
    rng: np.random.Generator,
    dead_pair_fluents: Iterable[str] = (),
    pair_quota: int = 0,
    fixed: Iterable[str] = (),
) -> tuple[Fluents, dict[str, Any]]:
    """The quota ``parts.arrangement_rules`` (WM.99): when fewer derived rules than the quota
    read a form-2 literal on the attachment pair fluent from the host's side, derived rules
    that read none, and that no event file gives (``fixed``), are drawn uniformly without
    replacement from ``rng`` (``world:part_quota:arrangement_rules``) in draw order, and each
    gets one input replaced by such a literal: the input uniformly among the rule's inputs
    except one fluent of the layer below and, in a rule of the quota ``derived_rules`` (the
    first ``pair_quota`` rules), its pair literals, as ``replace_rule_inputs`` chooses; the
    literal uniformly among the candidates the rule does not read already. The truth table
    keeps its bits. Nothing is drawn when the attachment pair fluent can never hold
    (``dead_pair_fluents``, WM.110), when there is none, or when the quota is met; the
    shortfall is reported. Returns the fluents and the counts ``arrangement_rules_added``,
    ``arrangement_rules_short``, ``no_slot``, ``duplicate``, and the ``arrangement_facts``."""
    attachment = pair_fluents.attachment
    stats: dict[str, Any] = {
        "arrangement_rules_added": 0,
        "arrangement_rules_short": 0,
        "no_slot": 0,
        "duplicate": 0,
        "arrangement_facts": arrangement_facts(
            fluents, None if attachment is None else attachment.label
        ),
    }
    if quota <= 0:
        return fluents, stats
    already = len(stats["arrangement_facts"])
    if already >= quota:
        return fluents, stats
    if attachment is None or attachment.label in set(dead_pair_fluents):
        stats["arrangement_rules_short"] = quota - already
        return fluents, stats
    candidates_all = arrangement_candidates(pair_fluents, taxonomy, places)
    if not candidates_all:
        stats["arrangement_rules_short"] = quota - already
        return fluents, stats
    fixed = set(fixed)
    rules = list(fluents.rules)
    order = sorted(
        range(len(rules)),
        key=lambda i: (fluents[rules[i].output].layer, fluents[rules[i].output].index),
    )
    eligible: list[tuple[int, int]] = []
    for number, i in enumerate(order):
        rule = rules[i]
        if rule.output in fixed or any(arrangement_input(k, attachment.label) for k in rule.inputs):
            continue
        if _slots(rule, fluents, number < pair_quota):
            eligible.append((number, i))
    count = min(quota - already, len(eligible))
    stats["arrangement_rules_short"] = quota - already - count
    if count == 0:
        return fluents, stats
    picks = sorted(int(p) for p in rng.choice(len(eligible), size=count, replace=False))
    allow_duplicates = taxonomy.config.rules.allow_duplicate_rules
    for pick in picks:
        number, i = eligible[pick]
        rule = rules[i]
        slots = _slots(rule, fluents, number < pair_quota)
        candidates = [e for e in candidates_all if e.key not in rule.inputs]
        if not candidates or not slots:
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
        stats["arrangement_rules_added"] += 1
    found = Fluents(fluents.fluents, tuple(rules), fluents.initial_values)
    stats["arrangement_facts"] = arrangement_facts(found, attachment.label)
    return found, stats


def _slots(rule: FluentRule, fluents: Fluents, quota_rule: bool) -> list[str]:
    """The inputs of a rule that a replacement may take, as ``replace_rule_inputs`` chooses
    them (``rule_slots``): every input but one fluent of the layer below, a numeric threshold
    input (WM.173), and, in a rule of the pair quota, the pair literals; never an input the
    simplified expression no longer reads (stage d7b)."""
    output = fluents[rule.output]
    kept = next(
        (k for k in rule.inputs if k in fluents and fluents[k].layer == output.layer - 1), None
    )
    return rule_slots(rule, kept, quota_rule)


# ---------------------------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------------------------


def attachment_stats(
    pair_fluents: PairFluents | None,
    links: Links | None,
    draws: Mapping[str, Any] | None,
    dynamics_stats: Mapping[str, Any] | None,
    arrangement_draws: Mapping[str, Any] | None,
    fluents: Fluents | None,
    event_types: Sequence[Any] = (),
) -> dict[str, Any] | None:
    """The ``attachment`` and ``arrangement`` entries of the ``parts`` block of
    ``world_stats.yaml`` (stage d5b), or None when the world has no attachment pair fluent and
    the quota drew for none: the attachment pair fluent's label and scope, the counts of its
    draw, the event types that attach and detach (with the counts of the effects quota, from
    the dynamics' ``parts_stats``), the arrangement facts, and the counts of both arrangement
    quotas."""
    attachment = pair_fluents.attachment if pair_fluents is not None else None
    if attachment is None and not (draws and (draws.get("short") or draws.get("candidates"))):
        return None
    block: dict[str, Any] = {
        "attachment": {
            "label": None if attachment is None else attachment.label,
            "scope": None,
            "draws": dict(draws or {}),
        }
    }
    if attachment is not None and links is not None:
        from semantic_world.world.carry import scope_of

        scope = scope_of(attachment.label, links)
        block["attachment"]["scope"] = None if scope is None else scope.label
    if attachment is not None:
        attaching = sorted(
            et.label
            for et in event_types
            if any(e.pair and e.fluent == attachment.label and e.value for e in et.effects)
        )
        detaching = sorted(
            et.label
            for et in event_types
            if any(e.pair and e.fluent == attachment.label and not e.value for e in et.effects)
        )
        block["attachment"]["attaching"] = attaching
        block["attachment"]["detaching"] = detaching
    dynamics_stats = dict(dynamics_stats or {})
    effects_quota = {k: v for k, v in dynamics_stats.items() if not k.startswith("arrangement_")}
    preconditions_quota = {
        k.removeprefix("arrangement_"): v
        for k, v in dynamics_stats.items()
        if k.startswith("arrangement_")
    }
    if effects_quota:
        block["attachment"]["effects_quota"] = effects_quota
    facts = (
        arrangement_facts(fluents, None if attachment is None else attachment.label)
        if fluents is not None
        else []
    )
    arrangement: dict[str, Any] = {"facts": facts, "count": len(facts)}
    if arrangement_draws:
        arrangement["rules_quota"] = {
            k: v for k, v in arrangement_draws.items() if k != "arrangement_facts"
        }
    if preconditions_quota:
        arrangement["preconditions_quota"] = preconditions_quota
    block["arrangement"] = arrangement
    return block


__all__ = [
    "ARRANGEMENT_PRECONDITIONS_PART",
    "ARRANGEMENT_RULES_PART",
    "ATTACHMENT_EFFECTS_PART",
    "ATTACHMENT_PART",
    "HOST",
    "PART_QUOTA_STREAM",
    "apply_arrangement_rules",
    "arrangement_candidates",
    "arrangement_facts",
    "arrangement_input",
    "attachment_of",
    "attachment_stats",
    "draw_attachment",
    "scope_attachment",
]
