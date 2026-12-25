"""The static side of a world: the taxonomy run, the one-place requirements, the event-type
tree with its constraints, the capacities, and the relation statistics.

``build_statics`` draws, in this order: the one-place requirements (``world:requirements``), the
event-type features' constraints and the event-type tree with each event type's own constraint
(``world:constraints`` and ``world:event_tree``), then replaces the requirements that an event
file gives explicitly, and computes the capacities (the local test samples from
``world:constraints``) and the relation statistics (``world:pairs``). Fluents, preconditions,
and effects are the dynamic side (``semantic_world.world.event_types``).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from semantic_world.taxonomy.config import ConfigError
from semantic_world.taxonomy.features import FeatureSet
from semantic_world.taxonomy.generate import TaxonomyResult
from semantic_world.taxonomy.instances import Instances
from semantic_world.taxonomy.rules import Rule, RuleSet
from semantic_world.world.config import Config
from semantic_world.world.constraints import (
    CATEGORY_REDRAW_PART,
    Constraint,
    Relations,
    constraint_label,
    generate_relations,
    leaf_pair_density,
)
from semantic_world.world.event_file import EventFile
from semantic_world.world.event_tree import EventTree
from semantic_world.world.projections import Projections, compute_projections
from semantic_world.world.relation_stats import RelationStats, compute_relation_stats
from semantic_world.world.requirements import one_place_rule, two_place_constraint
from semantic_world.world.streams import WorldStreams
from semantic_world.world.unary import (
    ONE_PLACE,
    UnaryRequirements,
    assemble_unary,
    extended_features,
    generate_unary,
    requirement_sampler,
    rule_reads_part,
)

PART_QUOTA_STATS = ("requirement_rules_added", "requirement_rules_short")
"""The counts the quota ``parts.requirement_rules`` reports (stage d5): the requirements it
drew again so that they read a part, and its shortfall."""


@dataclass(frozen=True)
class StaticWorld:
    taxonomy: TaxonomyResult
    unary: UnaryRequirements
    event_tree: EventTree | None
    relations: Relations | None
    projections: Projections | None
    relation_stats: RelationStats | None
    warnings: tuple[str, ...]
    part_quota: dict[str, int] | None = None
    """The counts of the quota ``parts.requirement_rules`` (stage d5), None when the quota is
    0."""

    @property
    def features(self) -> FeatureSet:
        """The taxonomy's features followed by the one-place event types."""
        return self.unary.features

    @property
    def rules(self) -> RuleSet:
        """The taxonomy's rules followed by the one-place requirements."""
        return self.unary.rules

    @property
    def instances(self) -> Instances:
        return self.taxonomy.instances

    @property
    def values(self) -> np.ndarray:
        """Every entity's static features and one-place capacities, by feature position."""
        return self.unary.values


def build_statics(
    taxonomy: TaxonomyResult, config: Config, streams: WorldStreams, event_file: EventFile | None
) -> StaticWorld:
    settings = config.event_types
    scalars = taxonomy.config.scalars
    explicit_rules, explicit_constraints = _explicit(taxonomy, settings.unary.count, event_file)
    unary = generate_unary(taxonomy, settings.unary, streams.requirements, explicit_rules)
    event_tree, relations = generate_relations(
        settings.binary,
        scalars,
        taxonomy.rules,
        taxonomy.tree,
        taxonomy.instances,
        streams.constraints,
        streams.event_tree,
        streams.part("constraints", CATEGORY_REDRAW_PART),
    )
    warnings: list[str] = []
    if explicit_constraints and relations is None:
        assert event_file is not None
        label = next(iter(explicit_constraints))
        raise ConfigError(
            event_file.source,
            event_file.event_types[label].field,
            "unknown event type; the world has no two-place event types",
        )
    if event_tree is not None and relations is not None:
        warnings += list(event_tree.tree.warnings) + list(relations.warnings)
        if explicit_constraints:
            assert event_file is not None
            relations = _with_own_constraints(relations, explicit_constraints, taxonomy, event_file)
    # the quota parts.requirement_rules (stage d5, WM.88): event types whose requirement reads a
    # part property or a count threshold, drawn again from world:part_quota, before the
    # capacities, the projections, and the relation statistics read the requirements
    part_quota = None
    if config.parts.requirement_rules > 0:
        unary, relations, part_quota = apply_part_quota(
            taxonomy,
            unary,
            relations,
            config,
            streams.part_quota,
            frozenset(explicit_rules) | frozenset(explicit_constraints),
        )
    projections = None
    relation_stats = None
    if relations is not None and settings.binary is not None:
        projections = compute_projections(
            unary.rules, relations, taxonomy.instances, streams.constraints
        )
        relation_stats = compute_relation_stats(
            settings.binary,
            taxonomy.config.analysis,
            taxonomy.tree,
            taxonomy.instances,
            relations,
            taxonomy.vectors,
            streams.pairs,
        )
    return StaticWorld(
        taxonomy,
        unary,
        event_tree,
        relations,
        projections,
        relation_stats,
        tuple(warnings),
        part_quota,
    )


def requirements_reading_parts(
    unary: UnaryRequirements, relations: Relations | None
) -> dict[str, bool]:
    """Whether each event type's requirement reads a part property or a count threshold (stage
    d5): a one-place event type by its rule, a two-place one by any constraint of its
    relation."""
    reading = {r.output.label: rule_reads_part(r) for r in unary.requirement_rules}
    if relations is not None:
        for event_type in relations.event_tree.event_types:
            reading[event_type.label] = any(
                c.reads_part for c in relations.relation(event_type).constraints
            )
    return reading


def apply_part_quota(
    taxonomy: TaxonomyResult,
    unary: UnaryRequirements,
    relations: Relations | None,
    config: Config,
    rng: np.random.Generator,
    explicit: frozenset[str],
) -> tuple[UnaryRequirements, Relations | None, dict[str, int]]:
    """The quota ``parts.requirement_rules`` (stage d5, WM.88): when fewer event types than the
    quota have a requirement that reads a part property or a count threshold, event types are
    drawn uniformly without replacement, in label order, among those whose requirement reads
    none and that no event file gives, from ``world:part_quota``, and each gets its requirement
    drawn again from the same stream until it reads a part: a one-place event type its rule, a
    two-place one its own constraint (the constraints of its event-type features stay). The
    quota runs before the capacities, the projections, and the relation statistics read the
    requirements, so that everything downstream sees the final requirements; with the quota at
    0 nothing is drawn."""
    quota = config.parts.requirement_rules
    reading = requirements_reading_parts(unary, relations)
    already = sum(1 for v in reading.values() if v)
    stats = {"requirement_rules_added": 0, "requirement_rules_short": 0}
    if already >= quota:
        return unary, relations, stats
    candidates = sorted(
        label for label, reads in reading.items() if not reads and label not in explicit
    )
    count = min(quota - already, len(candidates))
    stats["requirement_rules_short"] = quota - already - count
    if count == 0:
        return unary, relations, stats
    picks = rng.choice(len(candidates), size=count, replace=False)
    chosen = sorted(candidates[int(i)] for i in picks)
    features = unary.features
    settings = config.event_types
    sampler = requirement_sampler(taxonomy, features, settings.unary, rng)
    rules = {r.output.label: r for r in unary.requirement_rules}
    own = dict(relations.own_constraints) if relations is not None else {}
    changed_two_place = False
    for label in chosen:
        if label.startswith(f"{ONE_PLACE}."):
            rules[label] = sampler.sample(features[label], reading_part=True)
        else:
            assert relations is not None and settings.binary is not None
            from semantic_world.world.constraints import _ConstraintSampler

            constraint_sampler = _ConstraintSampler(
                settings.binary, taxonomy.config.scalars, taxonomy.features, rng
            )
            own[label] = constraint_sampler.sample_reading_part(constraint_label(label))
            changed_two_place = True
        stats["requirement_rules_added"] += 1
    new_unary = assemble_unary(
        taxonomy, features, tuple(rules[r.output.label] for r in unary.requirement_rules)
    )
    new_relations = relations
    if changed_two_place:
        assert relations is not None
        density = relations.constraint_density
        if density is not None:
            leaves = taxonomy.tree.leaves
            leaf_values = np.stack([leaf.values for leaf in leaves])
            leaf_scalars = np.stack([leaf.scalars for leaf in leaves])
            leaf_counts = np.stack([leaf.counts for leaf in leaves])
            density = dict(density)
            for label in chosen:
                if label in own and not label.startswith(f"{ONE_PLACE}."):
                    density[own[label].label] = leaf_pair_density(
                        [own[label]], leaf_values, leaf_scalars, leaf_counts
                    )
        new_relations = Relations(
            relations.event_tree,
            relations.feature_constraints,
            own,
            relations.instances,
            constraint_density=density,
            event_type_density=relations.event_type_density,
            event_type_tries=relations.event_type_tries,
            outside_range=relations.outside_range,
            warnings=relations.warnings,
            category_redraws=relations.category_redraws,
            explicit=relations.explicit,
        )
    return new_unary, new_relations, stats


def _explicit(
    taxonomy: TaxonomyResult, count: int, event_file: EventFile | None
) -> tuple[dict[str, Rule], dict[str, Constraint]]:
    """The explicit requirements of an event file: the one-place ones as rules over the extended
    features, the two-place ones as own constraints."""
    rules: dict[str, Rule] = {}
    constraints: dict[str, Constraint] = {}
    if event_file is None:
        return rules, constraints
    features = extended_features(taxonomy, count)
    scalars = taxonomy.config.scalars
    for entry in event_file.event_types.values():
        if entry.requirement is None:
            continue
        if entry.label.startswith(f"{ONE_PLACE}."):
            if entry.label not in features:
                raise ConfigError(
                    event_file.source,
                    entry.field,
                    "unknown event type; the world has none with this label",
                )
            rules[entry.label] = one_place_rule(entry, features, scalars, event_file.source)
        else:
            constraints[entry.label] = two_place_constraint(
                entry, features, scalars, event_file.source
            )
    return rules, constraints


def _with_own_constraints(
    relations: Relations,
    explicit: dict[str, Constraint],
    taxonomy: TaxonomyResult,
    event_file: EventFile,
) -> Relations:
    """The relations with the explicit own constraints in place of the sampled ones. An
    explicit requirement is the whole requirement of its event type apart from the base
    relations of the event type's ancestors (REL.10): the constraints of the features that are
    defining at an ancestor stay, and the constraints of its other true features go with the
    sampled own constraint."""
    event_types = {v.label for v in relations.event_tree.event_types}
    own = dict(relations.own_constraints)
    for label, constraint in explicit.items():
        if label not in event_types:
            raise ConfigError(
                event_file.source,
                event_file.event_types[label].field,
                "unknown event type; the world has none with this label",
            )
        own[label] = constraint
    density = relations.constraint_density
    if density is not None:
        leaf_values = np.stack([leaf.values for leaf in taxonomy.tree.leaves])
        leaf_scalars = np.stack([leaf.scalars for leaf in taxonomy.tree.leaves])
        leaf_counts = np.stack([leaf.counts for leaf in taxonomy.tree.leaves])
        density = dict(density)
        for label in explicit:
            density[own[label].label] = leaf_pair_density(
                [own[label]], leaf_values, leaf_scalars, leaf_counts
            )
    return Relations(
        relations.event_tree,
        relations.feature_constraints,
        own,
        relations.instances,
        constraint_density=density,
        event_type_density=relations.event_type_density,
        event_type_tries=relations.event_type_tries,
        outside_range=relations.outside_range,
        warnings=relations.warnings,
        category_redraws=relations.category_redraws,
        explicit=frozenset(explicit),
    )


def replace_requirements(statics: StaticWorld, rules: dict[str, Rule] | None = None) -> StaticWorld:
    """``statics`` with some one-place requirements replaced (tests use this)."""
    requirement_rules = tuple(
        (rules or {}).get(r.output.label, r) for r in statics.unary.requirement_rules
    )
    unary = assemble_unary(statics.taxonomy, statics.unary.features, requirement_rules)
    return StaticWorld(
        statics.taxonomy,
        unary,
        statics.event_tree,
        statics.relations,
        statics.projections,
        statics.relation_stats,
        statics.warnings,
    )


__all__ = ["StaticWorld", "build_statics", "replace_requirements"]
