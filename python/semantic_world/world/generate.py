"""A whole world run: ``define(config)`` and the ``WorldResult`` it returns, with ``write``."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import yaml

from semantic_world.taxonomy.config import ConfigError
from semantic_world.taxonomy.generate import TaxonomyResult
from semantic_world.taxonomy.generate import generate as generate_taxonomy
from semantic_world.taxonomy.io import STATIC_FEATURES_FILE, provenance, static_features_frame
from semantic_world.taxonomy.streams import Streams as TaxonomyStreams
from semantic_world.world.attachment import (
    ARRANGEMENT_RULES_PART,
    ATTACHMENT_PART,
    PART_QUOTA_STREAM,
    apply_arrangement_rules,
    draw_attachment,
    scope_attachment,
)
from semantic_world.world.capacities import (
    CAPACITIES_FILE,
    CAPACITY_ROLES_FILE,
    capacities_frame,
    capacity_roles_frame,
)
from semantic_world.world.carry import (
    CARRY_PART,
    CARRY_STREAM,
    COMPUTED_CONDITIONS_STREAM,
    CONDITIONAL_RULES_PART,
    PLACES_PART,
    direction_facts,
    draw_carry_conditions,
    draw_carry_modes,
    never_conditional_without_condition,
    with_carries,
)
from semantic_world.world.comparisons import COMPARISON_CLASSES_FILE, comparison_classes_frame
from semantic_world.world.computed import ADJACENT, ComputedFact, parse_relation
from semantic_world.world.computed_literals import ComputedPool, computed_pool
from semantic_world.world.config import Config
from semantic_world.world.constraints import constraint_label, relations_with_own
from semantic_world.world.definition import (
    Definition,
    DefinitionReport,
    RuntimeDefinition,
    build_definition,
    check_definition,
    write_definition,
)
from semantic_world.world.derived import DERIVED_DIR, write_manifest
from semantic_world.world.dynamics import Effect, deleted_pair_fluents
from semantic_world.world.errors import WorldError
from semantic_world.world.event_file import EventFile, load_event_file
from semantic_world.world.event_types import (
    ONE_PLACE,
    EventTypes,
    Replacement,
    RuleReplacement,
    check_dynamics,
    constraint_from_relation,
    constraint_from_rule,
    dead_features,
    generate_event_types,
    link_facts,
    produced_numeric,
    redraw_feature_literals,
    redraw_preconditions,
)
from semantic_world.world.fluents import (
    Fluents,
    derived_initial_values,
    generate_fluents,
    pair_rule_inputs,
    replace_rule_inputs,
    with_explicit_rules,
)
from semantic_world.world.links import (
    EMPTY as NO_LINKS,
)
from semantic_world.world.links import (
    INITIAL_PAIRS_PART,
    LINKS_STREAM,
    Links,
    constrain_initial_pairs,
    draw_inclusions_and_exclusions,
    draw_scopes,
    resolve_event_file_links,
    wants_inclusions_or_exclusions,
)
from semantic_world.world.locations import with_location_fluents
from semantic_world.world.numeric import NumericFluents, generate_numeric_fluents
from semantic_world.world.pair_fluents import PairFluents, generate_pair_fluents
from semantic_world.world.place_dynamics import (
    ACT_RULES_PART,
    apply_place_dynamics,
    check_place_dynamics,
    draw_place_dynamics,
    place_signs,
    redraw_place_preconditions,
    with_endings,
    with_space_literals,
)
from semantic_world.world.places import (
    PLACE_CAPACITIES_FILE,
    PLACES_DIR,
    Places,
    generate_places,
    place_capacities_frame,
    place_proportion_rows,
    place_stat_rows,
)
from semantic_world.world.planning_graph import (
    DEPENDENCIES_FILE,
    NEVER_ABLE_FILE,
    REACHABILITY_FILE,
    REACHABILITY_INDIVIDUAL_FILE,
    Reachability,
)
from semantic_world.world.reachability import analyze
from semantic_world.world.relation_stats import (
    compute_relation_stats,
    event_type_stat_schema,
    proportion_schema,
)
from semantic_world.world.roles import ROLES_FILE, role_rows, roles_frame
from semantic_world.world.sorts import ENTITY_SORT, PLACE_SORT
from semantic_world.world.space import ADJACENCY_FILE, adjacency_frame
from semantic_world.world.statics import StaticWorld, build_statics
from semantic_world.world.stats import episode_stats, move_directions, world_stats
from semantic_world.world.streams import WorldStreams

COORDINATES_STREAM = "coordinates"
VERTICAL_RULES_PART = "vertical_rules"
"""The part of ``world:coordinates`` the quota ``place_event_types.vertical_rules`` draws from
(stage d4 follow-up, WM.131)."""

TAXONOMY_DIR = "taxonomy"
STATS_FILE = "world_stats.yaml"
MAX_REDRAW_ROUNDS = 5
"""How many times the preconditions of an event type that was never legal in the statistics
episodes are drawn again before the world keeps it as it is."""


@dataclass(frozen=True)
class WorldResult:
    config: Config
    taxonomy: TaxonomyResult
    """The taxonomy run the world is built on, written to ``taxonomy/``."""
    statics: StaticWorld
    """The static side: the one-place requirements, the event tree, the relations, the
    capacities, and the relation statistics."""
    event_file: EventFile | None
    fluents: Fluents
    event_types: EventTypes
    definition: Definition
    numeric: NumericFluents
    report: DefinitionReport
    stream_seeds: dict[str, int]
    stats: dict[str, Any]
    warnings: tuple[str, ...]
    places: Places | None = None
    """The places (stage c1): the place taxonomy run, written to ``places/``, the place event
    types, and their capacities; None with ``places: null``."""
    reachability: Reachability | None = None
    """The reachability analysis of the definition (stage d2, WM.92), at the level
    ``analysis.reachability`` names: written to ``derived/reachability.csv`` and
    ``derived/dependencies.csv``, summarized in ``world_stats.yaml``, and read by the corpus."""
    roles: tuple[dict[str, Any], ...] = ()
    """The role analysis (stage d2, WM.84): the rows of ``derived/roles.csv``."""
    runtime_definition: RuntimeDefinition | None = None
    """The definition as the runtime reads it, built once for the analyses; the corpus reads
    the same object."""

    @property
    def rule_set_id(self) -> str:
        return self.definition.rule_set_id

    @property
    def pair_fluents(self) -> PairFluents:
        """The pair fluents and their initial pairs (stage c2a): the pair fluents between
        entities, drawn (stage c2b) or from the event file, then the location fluents (stage
        c3a) with the initial places."""
        return self.definition.pair_fluents

    def derived_frames(self) -> dict[str, pl.DataFrame]:
        """Every table of ``derived/``, keyed by file name. With places, ``capacities.csv``
        holds the entities' ``CAN.PLACEEVENTTYPE`` columns, ``place_capacities.csv`` the
        places' ``CANBE.PLACEEVENTTYPE`` columns, ``comparison_classes.csv`` the place classes,
        and ``relation_proportions.csv`` and ``event_type_stats.csv`` the rows of the place
        event types after the two-place ones (written even without two-place event types)."""
        places = self.places
        place_taxonomy = places.taxonomy if places is not None else None
        frames = {
            STATIC_FEATURES_FILE: static_features_frame(self.taxonomy),
            CAPACITIES_FILE: capacities_frame(self.statics, places),
            CAPACITY_ROLES_FILE: capacity_roles_frame(self.statics),
            COMPARISON_CLASSES_FILE: comparison_classes_frame(
                self.taxonomy,
                place_taxonomy,
                (places.space.labels, places.space.coordinates)
                if places is not None and places.space is not None
                else None,
            ),
        }
        relation_stats = self.statics.relation_stats
        if relation_stats is not None:
            frames.update(relation_stats.frames())
        if places is not None:
            frames[PLACE_CAPACITIES_FILE] = place_capacities_frame(places)
            if places.space is not None:
                # the adjacency relation (stage d4)
                frames[ADJACENCY_FILE] = adjacency_frame(places.space, places.labels)
            with_density = (
                self.statics.relations is not None
                and self.statics.relations.event_type_density is not None
            ) or relation_stats is None
            proportions = pl.DataFrame(
                place_proportion_rows(places, self.taxonomy), schema=proportion_schema()
            )
            stats = pl.DataFrame(
                place_stat_rows(places, with_density),
                schema=event_type_stat_schema(with_density),
            )
            for name, rows in (
                ("relation_proportions.csv", proportions),
                ("event_type_stats.csv", stats),
            ):
                frames[name] = (
                    pl.concat([frames[name], rows], how="vertical") if name in frames else rows
                )
        if self.reachability is not None:
            frames[REACHABILITY_FILE] = self.reachability.frame()
            if self.reachability.level == "individual":
                frames[REACHABILITY_INDIVIDUAL_FILE] = self.reachability.individual_frame()
                frames[NEVER_ABLE_FILE] = self.reachability.never_able_frame()
            frames[DEPENDENCIES_FILE] = self.reachability.dependencies_frame()
            frames[ROLES_FILE] = roles_frame(self.roles)
        return frames

    def write(self, path: str | Path | None = None) -> Path:
        return write_result(self, path)


def default_output_dir(config: Config, base: str | Path = "runs/world") -> Path:
    return Path(base) / f"{config.name}_seed{config.seed}"


def _initial_present(fluents: Fluents, derived_initial: dict[str, np.ndarray]) -> set:
    present: set[tuple[str, bool]] = set()
    for i, fluent in enumerate(fluents.base):
        for value in np.unique(fluents.initial_values[:, i]):
            present.add((fluent.label, bool(value)))
    for label, column in derived_initial.items():
        for value in np.unique(column):
            present.add((label, bool(value)))
    return present


def define(config: Config) -> WorldResult:
    """Generate a world: the taxonomy run, the static side, the fluents, the event types, the
    definition, the agreement test, and the statistics episodes. An event type that is never
    legal in the statistics episodes has its own precondition literals drawn again, from its own
    part of ``world:preconditions``, up to ``MAX_REDRAW_ROUNDS`` times; the redraws and whatever
    is still never legal are reported in ``world_stats.yaml``. A disagreement, or a broken
    invariant of the dynamics, raises :class:`WorldError` and fails the run."""
    taxonomy = generate_taxonomy(config.taxonomy_config())
    event_file = None
    path = config.event_file_path()
    if path is not None:
        event_file = load_event_file(path)
    streams = WorldStreams(config.seed)
    statics = build_statics(taxonomy, config, streams, event_file)
    places = generate_places(config, taxonomy, streams, event_file)
    pair_fluents = generate_pair_fluents(
        len(taxonomy.instances),
        streams,
        explicit=event_file.pair_fluents if event_file is not None else None,
        explicit_source=event_file.source if event_file is not None else None,
        config=config.pair_fluents,
    )
    if config.pair_fluents.locations:
        assert places is not None and config.places is not None  # the configuration checks it
        pair_fluents = with_location_fluents(
            pair_fluents,
            config.pair_fluents.locations,
            places.requirement.values(),
            len(taxonomy.instances),
            places.count,
            config.places.habitat_strength,
            streams.habitats,
        )
    # the links between pair fluents (stage d3a, WM.82): the event file's first, then the
    # drawn ones from world:links, created after every existing stream; the initial pairs of
    # the linked pair fluents are drawn again under the links, from the part
    # world:links:initial_pairs, before the fluents, whose derived initial values read them
    pool = computed_pool(statics, places, pair_fluents)
    explicit_links = _event_file_links(event_file, pair_fluents, pool)
    # the attachment pair fluent (stage d5b, WM.84): the event file's marked entry, or one drawn
    # from the part world:part_quota:attachment among the pair fluents between entities that
    # are not symmetric, before the links, so that the drawn links respect its profile
    # (asymmetric, functional, carrying always with the host as the carrier); it may set a
    # profile, so the pool is built again below when a pair fluent changed
    before_profiles = pair_fluents
    attachment_rng = (
        streams.part(PART_QUOTA_STREAM, ATTACHMENT_PART) if config.parts.attachment > 0 else None
    )
    pair_fluents, explicit_links, attachment_draws = draw_attachment(
        pair_fluents,
        explicit_links,
        link_facts(explicit_links, pool),
        config.parts.attachment,
        attachment_rng,
        explicit=event_file.pair_fluents if event_file is not None else None,
        explicit_source=event_file.source if event_file is not None else None,
        rate=config.parts.attachment_rate,
    )
    # the scopes first; the inclusions and the exclusions are drawn after the effects, by the
    # dynamics' second draws, over the pair fluents the effects-only reading finds can hold
    # (stage d10, Jon's ruling WM.203, as WM.110 reads it for the form-2 rule inputs)
    links, link_draws = draw_scopes(
        pair_fluents, config.pair_fluents.links, streams.links, explicit_links
    )
    # a drawn attachment pair fluent the scope draw left unscoped gets its scope link here
    links, attachment_draws["scope_added"] = scope_attachment(pair_fluents, links, attachment_rng)
    # the carry modes of the scoped pair fluents (stage d3b, WM.85): the event file's entries,
    # then the drawn ones from world:carry, created after every existing stream; a drawn
    # carrier may set a profile, so the pool is built again when a pair fluent changed; the
    # attachment pair fluent, which carries already, is skipped
    pair_fluents, carry_draws = draw_carry_modes(
        pair_fluents,
        links,
        config.pair_fluents.carry,
        streams.carry,
        explicit=_event_file_carries(event_file),
        explicit_source=event_file.source if event_file is not None else None,
        quota_rng=(
            streams.part(CARRY_STREAM, CONDITIONAL_RULES_PART)
            if config.pair_fluents.carry.conditional_rules > 0
            else None
        ),
    )
    if pair_fluents is not before_profiles:
        pool = computed_pool(statics, places, pair_fluents)
    facts = link_facts(links, pool)
    if links:
        pair_fluents = constrain_initial_pairs(
            pair_fluents,
            links,
            facts,
            _link_relations(facts, taxonomy, pair_fluents, places),
            streams.part(LINKS_STREAM, INITIAL_PAIRS_PART),
        )
        pool = computed_pool(statics, places, pair_fluents)
    spatial = event_file.spatial if event_file is not None else None
    numeric = generate_numeric_fluents(
        config,
        taxonomy,
        streams,
        explicit=event_file.numeric if event_file is not None else None,
        explicit_source=event_file.source if event_file is not None else None,
    )
    fluents = generate_fluents(
        config,
        taxonomy,
        streams,
        explicit_rates=event_file.fluents if event_file is not None else None,
        explicit_source=event_file.source if event_file is not None else None,
        numeric=numeric,
        pair_fluents=pair_fluents,
    )
    # the derived rules an event file gives (stage d5b): in place of the drawn ones, so that
    # no other rule's draw changes; never drawn for again
    explicit_rules = event_file.rules if event_file is not None else {}
    if explicit_rules:
        assert event_file is not None
        fluents = with_explicit_rules(
            fluents, explicit_rules, taxonomy, pair_fluents, places, event_file.source
        )
    derived_initial = derived_initial_values(fluents, taxonomy, numeric, pair_fluents, places)
    # what a computed literal can be drawn from, and what resolves an event file's (stage d2)
    explicit_facts = _explicit_computed_facts(event_file, pool)
    # the effects of the event file's place entries are fixed before any draw, so the entity
    # event types' pools of achievable values count them (stage c3b, WM.66)
    explicit_place_effects = (
        [e for entry in event_file.place_event_types.values() for e in (entry.effects or ())]
        if event_file is not None
        else []
    )
    # the form-2 rule inputs (stage d2 follow-up, WM.109 and WM.110): a second draw from
    # world:with_rules, run by the dynamics after the effects are drawn and before the
    # preconditions, over the pair fluents the effects-only reading finds can hold; the
    # fluents and the derived fluents' initial values it returns stand from then on
    replaced: dict[str, Any] = {}
    rule_replacement: RuleReplacement | None = None
    arrangement_draws: dict[str, Any] | None = None
    with_share_on = config.pair_fluents.with_share > 0 and len(pair_fluents)
    # the arrangement facts (stage d5b, WM.99): after the second draw of the form-2 rule inputs,
    # from the part world:part_quota:arrangement_rules, over the same reading of which pair
    # fluents can hold (WM.110); only in a world with an attachment pair fluent
    arrangement_on = config.parts.arrangement_rules > 0 and pair_fluents.attachment is not None
    # the inclusions and the exclusions (stage d10, Jon's ruling WM.203): drawn first among the
    # second draws, from world:links after the scopes, over the pair fluents that can hold;
    # when one is drawn, the linked pair fluents' initial pairs are drawn again under every
    # link, from a fresh generator of the part world:links:initial_pairs, as they were drawn
    # under the scopes above, and the derived fluents' initial values read the new pairs
    links_on = wants_inclusions_or_exclusions(config.pair_fluents.links)
    if with_share_on or arrangement_on or links_on:
        quota = config.pair_fluents.derived_rules if pair_rule_inputs(pair_fluents) else 0

        def rule_replacement(effects: Sequence[Effect], dead: set[str]) -> Replacement:
            nonlocal arrangement_draws
            new_fluents = fluents
            new_pairs = pair_fluents
            new_links = links
            if links_on:
                new_links, draws = draw_inclusions_and_exclusions(
                    pair_fluents, config.pair_fluents.links, streams.links, links, link_draws, dead
                )
                replaced.update(link_draws=draws)
                if len(new_links) > len(links):
                    new_facts = link_facts(new_links, pool)
                    new_pairs = constrain_initial_pairs(
                        pair_fluents,
                        new_links,
                        new_facts,
                        _link_relations(new_facts, taxonomy, pair_fluents, places),
                        streams.part(LINKS_STREAM, INITIAL_PAIRS_PART),
                    )
                    replaced.update(
                        links=new_links,
                        pair_fluents=new_pairs,
                        facts=new_facts,
                        pool=computed_pool(statics, places, new_pairs),
                    )
            if with_share_on:
                new_fluents, counts = replace_rule_inputs(
                    fluents,
                    taxonomy,
                    streams.with_rules,
                    config.pair_fluents.with_share,
                    new_pairs,
                    places,
                    dead,
                    quota,
                    explicit_rules,
                )
                replaced.update(stats=counts)
            if arrangement_on:
                new_fluents, arrangement_draws = apply_arrangement_rules(
                    new_fluents,
                    taxonomy,
                    places,
                    new_pairs,
                    config.parts.arrangement_rules,
                    streams.part(PART_QUOTA_STREAM, ARRANGEMENT_RULES_PART),
                    dead,
                    quota,
                    explicit_rules,
                )
            new_initial = derived_initial_values(new_fluents, taxonomy, numeric, new_pairs, places)
            replaced.update(fluents=new_fluents, derived_initial=new_initial)
            return Replacement(
                new_fluents,
                new_initial,
                new_pairs if new_pairs is not pair_fluents else None,
                new_links if new_links is not links else None,
            )

    event_types = generate_event_types(
        statics,
        fluents,
        config,
        streams,
        event_file,
        derived_initial,
        numeric,
        pair_fluents,
        explicit_place_effects,
        places,
        rule_replacement,
        links,
    )
    if replaced:
        fluents = replaced["fluents"]
        derived_initial = replaced["derived_initial"]
        link_draws = replaced.get("link_draws", link_draws)
        links = replaced.get("links", links)
        pair_fluents = replaced.get("pair_fluents", pair_fluents)
        facts = replaced.get("facts", facts)
        pool = replaced.get("pool", pool)
    # the values present at the start, and (Jon's ruling WM.147, stage d7) the derived
    # fluents' values the reachability analysis over the effects finds reachable
    initial_present = _initial_present(fluents, derived_initial) | set(
        event_types.derived_achievable
    )
    features = tuple(f.label for f in taxonomy.features.features)
    _check(
        event_types,
        fluents,
        initial_present,
        features,
        numeric,
        pair_fluents,
        explicit_place_effects,
        pool,
        links,
    )
    # the moves and acts of the event file's place_event_types entries (stage c3a)
    places = apply_place_dynamics(
        places,
        event_file,
        fluents,
        numeric,
        pair_fluents,
        initial_present,
        [e for et in event_types.event_types for e in et.effects],
        produced_numeric(event_types),
        pool,
    )
    # the drawn dynamics of the other place event types (stage c3b), from world:place_dynamics;
    # the computed literals in their drawn conditions (stage d3b, WM.108) from the part
    # world:computed_conditions:places
    places = draw_place_dynamics(
        places,
        config,
        streams.place_dynamics,
        fluents,
        numeric,
        pair_fluents,
        taxonomy.features,
        taxonomy.instances.values,
        initial_present,
        [e for et in event_types.event_types for e in et.effects],
        pool,
        streams.part(COMPUTED_CONDITIONS_STREAM, PLACES_PART),
        links=links,
        quota_rng=(
            streams.part("place_dynamics", ACT_RULES_PART)
            if config.place_event_types is not None and config.place_event_types.act_rules > 0
            else None
        ),
    )
    # the automatic endings of the moves (stage d3a, WM.82): a move ends the mover's pairs of
    # every pair fluent scoped on its location fluent
    places = with_endings(places, links, facts)
    # the space literals of the moves (stage d4, WM.83): the neighbor literal at adjacent_share
    # and the vertical literal at vertical_share, from world:coordinates after the coordinates
    places = with_space_literals(
        places,
        config,
        pair_fluents,
        streams.coordinates,
        streams.part(COORDINATES_STREAM, VERTICAL_RULES_PART),
    )
    # the carry conditions (stage d3b, WM.85), drawn from world:carry once every effect of the
    # world is known, and the carry effects and literals of the moves
    pair_fluents, carry_condition_draws = _carry_conditions(
        pair_fluents,
        links,
        config,
        streams,
        taxonomy,
        fluents,
        numeric,
        initial_present,
        event_types,
        places,
        pool,
    )
    places = with_carries(places, pair_fluents, links)
    _check(
        event_types,
        fluents,
        initial_present,
        features,
        numeric,
        pair_fluents,
        _place_effects(places),
        pool,
        links,
    )
    _check_places(places, event_types, fluents, initial_present, numeric, pair_fluents, pool, links)
    definition = build_definition(
        statics, fluents, event_types, numeric, places, pair_fluents, spatial, explicit_facts, links
    )
    fixed = set()
    if event_file is not None:
        fixed = {
            label
            for label, entry in event_file.event_types.items()
            if entry.precondition is not None
        }
        # an explicit place entry's further literals are the file's: never drawn again
        fixed |= set(event_file.place_event_types)
    place_labels = set(places.event_type_labels) if places is not None else set()
    redraws: dict[str, int] = {}
    requirement_redraws: dict[str, int] = {}
    parts: dict[str, np.random.Generator] = {}
    numeric_parts: dict[str, np.random.Generator] = {}
    pair_parts: dict[str, np.random.Generator] = {}
    computed_parts: dict[str, np.random.Generator] = {}
    place_parts: dict[str, np.random.Generator] = {}
    explicit_requirements = (
        {label for label, entry in event_file.event_types.items() if entry.requirement is not None}
        if event_file is not None
        else set()
    )
    # The never-able redraw (Jon's rulings WM.152 and WM.153, stage d6): an entity event type
    # that no binding is able to perform, by the able table of the definition and before any
    # statistics episodes run, has its requirement drawn again at once from the part
    # world:requirements:<label>, a one-place one its rule (WM.141) and a two-place one its own
    # constraint (WM.152), keeping whether the requirement reads a part; until some binding is
    # able or MAX_REDRAW_ROUNDS tries are spent (WM.155), with no episodes between the tries
    # (WM.154). The event file's requirements are never drawn again.
    for _ in range(MAX_REDRAW_ROUNDS):
        never_able = [
            label
            for label in never_able_entity_types(definition)
            if label not in explicit_requirements
        ]
        if not never_able:
            break
        statics, event_types = redraw_requirements(
            statics, event_types, never_able, config, streams
        )
        for label in never_able:
            requirement_redraws[label] = requirement_redraws.get(label, 0) + 1
        definition = build_definition(
            statics,
            fluents,
            event_types,
            numeric,
            places,
            pair_fluents,
            spatial,
            explicit_facts,
            links,
        )
    episodes = statistics_episodes(definition, statics, config, redraws, requirement_redraws)
    for _ in range(MAX_REDRAW_ROUNDS):
        never = [
            label
            for label, reason in episodes["never_legal"].items()
            if reason == "preconditions" and label not in fixed
        ]
        if not never:
            break
        never_entities = [label for label in never if label not in place_labels]
        never_places = [label for label in never if label in place_labels]
        for label in never_entities:
            parts.setdefault(label, streams.part("preconditions", label))
            numeric_parts.setdefault(label, streams.part("numeric_preconditions", label))
            if len(pair_fluents):
                pair_parts.setdefault(label, streams.part("pair_preconditions", label))
                if config.event_types.preconditions.computed_share > 0:
                    computed_parts.setdefault(label, streams.part("computed", label))
        for label in never_places:
            place_parts.setdefault(label, streams.part("place_dynamics", label))
        for label in never:
            redraws[label] = redraws.get(label, 0) + 1
        if never_entities:
            event_types = redraw_preconditions(
                event_types,
                never_entities,
                fluents,
                config,
                parts,
                derived_initial,
                numeric,
                numeric_parts,
                pair_fluents,
                pair_parts,
                _place_effects(places),
                computed_parts,
                pool,
                links,
            )
        if never_places:
            assert places is not None
            places = redraw_place_preconditions(
                places,
                never_places,
                config,
                place_parts,
                fluents,
                numeric,
                pair_fluents,
                taxonomy.features,
                taxonomy.instances.values,
                initial_present,
                [e for et in event_types.event_types for e in et.effects],
                pool,
                links=links,
            )
            # a redraw keeps the effects, the carry effects among them, and draws the further
            # literals again: the carry literals are compiled onto the redrawn moves once more
            places = with_carries(places, pair_fluents, links)
        _check(
            event_types,
            fluents,
            initial_present,
            features,
            numeric,
            pair_fluents,
            _place_effects(places),
            pool,
            links,
        )
        _check_places(
            places, event_types, fluents, initial_present, numeric, pair_fluents, pool, links
        )
        definition = build_definition(
            statics,
            fluents,
            event_types,
            numeric,
            places,
            pair_fluents,
            spatial,
            explicit_facts,
            links,
        )
        episodes = statistics_episodes(definition, statics, config, redraws, requirement_redraws)
    # The second stage of the redraws (the stage d5b follow-up): after the planner's rounds,
    # the redraw reads the reason (Jon's ruling WM.146). An event type that some binding can
    # perform but whose precondition never held has its own precondition literals drawn again,
    # as the planner's rounds do, while it has rounds left; and an event-type feature whose
    # literal every inheritor carries into a precondition that stays never legal has that
    # literal drawn again (WM.145 (2)), from parts named after the feature. Up to
    # MAX_REDRAW_ROUNDS rounds, each with 1,000 statistics episodes more; the event file's
    # preconditions are never drawn again. The never-able event types were drawn again before
    # the first episodes (WM.153, above), so a never-able one here has spent its tries.
    feature_redraws: dict[str, int] = {}
    for _ in range(MAX_REDRAW_ROUNDS):
        never_legal = episodes["never_legal"]
        dead = [
            feature
            for feature in dead_features(event_types, never_legal, fixed)
            if feature_redraws.get(feature, 0) < MAX_REDRAW_ROUNDS
        ]
        never = [
            label
            for label, reason in never_legal.items()
            if reason == "preconditions"
            and label not in fixed
            and redraws.get(label, 0) < MAX_REDRAW_ROUNDS
        ]
        if not dead and not never:
            break
        if dead:
            for feature in dead:
                parts.setdefault(feature, streams.part("preconditions", feature))
                numeric_parts.setdefault(feature, streams.part("numeric_preconditions", feature))
                if len(pair_fluents):
                    pair_parts.setdefault(feature, streams.part("pair_preconditions", feature))
                    if config.event_types.preconditions.computed_share > 0:
                        computed_parts.setdefault(feature, streams.part("computed", feature))
                feature_redraws[feature] = feature_redraws.get(feature, 0) + 1
            event_types = redraw_feature_literals(
                event_types,
                dead,
                fluents,
                config,
                parts,
                derived_initial,
                numeric,
                numeric_parts,
                pair_fluents,
                pair_parts,
                _place_effects(places),
                computed_parts,
                pool,
                links,
                fixed,
            )
        never_entities = [label for label in never if label not in place_labels]
        never_places = [label for label in never if label in place_labels]
        for label in never_entities:
            parts.setdefault(label, streams.part("preconditions", label))
            numeric_parts.setdefault(label, streams.part("numeric_preconditions", label))
            if len(pair_fluents):
                pair_parts.setdefault(label, streams.part("pair_preconditions", label))
                if config.event_types.preconditions.computed_share > 0:
                    computed_parts.setdefault(label, streams.part("computed", label))
        for label in never_places:
            place_parts.setdefault(label, streams.part("place_dynamics", label))
        for label in never:
            redraws[label] = redraws.get(label, 0) + 1
        if never_entities:
            event_types = redraw_preconditions(
                event_types,
                never_entities,
                fluents,
                config,
                parts,
                derived_initial,
                numeric,
                numeric_parts,
                pair_fluents,
                pair_parts,
                _place_effects(places),
                computed_parts,
                pool,
                links,
            )
        if never_places:
            assert places is not None
            places = redraw_place_preconditions(
                places,
                never_places,
                config,
                place_parts,
                fluents,
                numeric,
                pair_fluents,
                taxonomy.features,
                taxonomy.instances.values,
                initial_present,
                [e for et in event_types.event_types for e in et.effects],
                pool,
                links=links,
            )
            places = with_carries(places, pair_fluents, links)
        _check(
            event_types,
            fluents,
            initial_present,
            features,
            numeric,
            pair_fluents,
            _place_effects(places),
            pool,
            links,
        )
        _check_places(
            places, event_types, fluents, initial_present, numeric, pair_fluents, pool, links
        )
        definition = build_definition(
            statics,
            fluents,
            event_types,
            numeric,
            places,
            pair_fluents,
            spatial,
            explicit_facts,
            links,
        )
        episodes = statistics_episodes(
            definition, statics, config, redraws, requirement_redraws, feature_redraws
        )
    report = check_definition(definition)
    # the reachability analysis and the role analysis (stage d2), over the definition as the
    # runtime reads it
    runtime = definition.runtime()
    reachability = analyze(runtime, config.analysis.reachability)
    roles = tuple(role_rows(runtime))
    stats = world_stats(
        fluents,
        event_types,
        episodes,
        statics,
        numeric,
        places,
        pair_fluents,
        definition.computed,
        reachability,
        roles,
        replaced.get("stats"),
        links,
        link_draws,
        carry_draws,
        carry_condition_draws,
        attachment_draws,
        arrangement_draws,
    )
    seeds = {**TaxonomyStreams(taxonomy.config.seed).seeds(), **streams.seeds()}
    warnings = tuple(taxonomy.warnings) + tuple(statics.warnings)
    if places is not None:
        warnings += tuple(places.taxonomy.warnings) + tuple(places.warnings)
    return WorldResult(
        config=config,
        taxonomy=taxonomy,
        statics=statics,
        event_file=event_file,
        fluents=fluents,
        event_types=event_types,
        definition=definition,
        numeric=numeric,
        report=report,
        stream_seeds=seeds,
        stats=stats,
        warnings=warnings,
        places=places,
        reachability=reachability,
        roles=roles,
        runtime_definition=runtime,
    )


def _place_effects(places: Places | None) -> list:
    """Every effect of the place event types (stage c3b, WM.66: the pools of achievable values
    count them)."""
    if places is None:
        return []
    return [e for et in places.event_types for e in et.effects]


def _event_file_carries(event_file: EventFile | None) -> dict[str, Any]:
    """The ``carry`` entries of an event file's pair fluents (stage d3b), by label."""
    if event_file is None:
        return {}
    return {
        label: entry["carry"]
        for label, entry in event_file.pair_fluents.items()
        if entry.get("carry") is not None
    }


def _carry_conditions(
    pair_fluents: PairFluents,
    links: Links,
    config: Config,
    streams: WorldStreams,
    taxonomy,
    fluents: Fluents,
    numeric: NumericFluents,
    initial_present: set,
    event_types: EventTypes,
    places: Places | None,
    pool: ComputedPool | None,
) -> tuple[PairFluents, dict[str, int]]:
    """The pair fluents with the conditions of the conditional carrying pair fluents drawn
    (stage d3b, WM.85), from ``world:carry``, over the pools of achievable values that count
    every effect of the world (the entity event types' and the place event types'); a
    conditional pair fluent left without a condition after the draws is a :class:`WorldError`."""
    all_effects = [e for et in event_types.event_types for e in et.effects] + (
        [e for et in places.event_types for e in et.effects] if places is not None else []
    )
    achievable = set(initial_present) | {(e.fluent, e.value) for e in all_effects if e.boolean}
    signs = produced_numeric(event_types) | place_signs(places)
    locations = {f.label for f in pair_fluents.locations}
    adds = {e.fluent for e in all_effects if e.pair and e.value} | locations
    deletes = deleted_pair_fluents(all_effects)
    feature_values = {
        f.label: taxonomy.instances.values[:, f.position].astype(bool)
        for f in taxonomy.features.features
    }
    # the direction literals of stage d4 (WM.85), from the part world:coordinates:carry, in a
    # world with adjacency
    directions = direction_facts(places, pair_fluents)
    found, draws = draw_carry_conditions(
        pair_fluents,
        links,
        config.event_types.effects,
        streams.carry,
        streams.part(COMPUTED_CONDITIONS_STREAM, CARRY_PART),
        feature_values,
        fluents.labels,
        numeric.labels,
        lambda symbol, fraction: numeric[symbol].point(fraction),
        config.event_types.preconditions.numeric_thresholds,
        achievable,
        lambda symbol, above, threshold: numeric.achievable(symbol, above, threshold, signs),
        pool,
        adds,
        deletes,
        streams.part(COORDINATES_STREAM, CARRY_PART) if directions else None,
        directions,
    )
    missing = never_conditional_without_condition(found)
    if missing:
        raise WorldError(
            f"no condition could be drawn for the conditional carrying pair fluent {missing[0]}"
        )
    return found, draws


def _event_file_links(
    event_file: EventFile | None, pair_fluents: PairFluents, pool: ComputedPool | None
) -> Links:
    """The links an event file's ``links`` block gives (stage d3a), checked against the pair
    fluents and, for an inclusion in a computed fact, the fact resolved through the pool; an
    error names the file and the entry."""
    if event_file is None or not event_file.links:
        return NO_LINKS
    facts: dict[str, ComputedFact] = {}
    for label, entry in event_file.links.items():
        second = str(entry["second"])
        if entry["kind"] == "inclusion" and not second.startswith("PAIRFL."):
            if pool is None:
                raise ConfigError(
                    event_file.source,
                    f"links.{label}",
                    f"{second} reads a pair fluent, but the world has none",
                )
            try:
                fact = pool.fact(second)
                problem = pool.static_problem(fact)
            except WorldError as error:
                raise ConfigError(event_file.source, f"links.{label}", str(error)) from None
            if problem is not None:
                raise ConfigError(event_file.source, f"links.{label}", problem)
            facts[second] = fact
    return resolve_event_file_links(event_file.links, event_file.source, pair_fluents, facts)


def _link_relations(
    facts: Mapping[str, ComputedFact],
    taxonomy: TaxonomyResult,
    pair_fluents: PairFluents,
    places: Places | None,
) -> dict[str, np.ndarray]:
    """The matrices of the static relations the links' computed facts read (stage d3a), by
    relation label: from the entities' scalar values for a fact over a pair fluent between
    entities, and (the stage d9a follow-up, WM.198) from the places' adjacency, coordinates, or
    scalar values for a fact over a location fluent, whose partners are places, as the runtime
    reads them (``relation_matrix``)."""
    found: dict[str, np.ndarray] = {}
    labels = list(taxonomy.features.scalar_labels)
    for fact in facts.values():
        if fact.relation is None or fact.relation in found:
            continue
        if pair_fluents[fact.pair_fluent].location:
            assert places is not None
            if fact.relation == ADJACENT:
                assert places.space is not None  # parse_relation refused it otherwise
                found[fact.relation] = np.asarray(places.space.adjacency, dtype=bool)
                continue
            place_labels = list(places.taxonomy.features.scalar_labels)
            scalar_sorts = dict.fromkeys(place_labels, PLACE_SORT)
            if places.space is not None:
                scalar_sorts.update(dict.fromkeys(places.space.labels, PLACE_SORT))
            spec = parse_relation(fact.relation, scalar_sorts)
            assert spec.scalar is not None
            if spec.scalar in place_labels:
                values = places.taxonomy.instances.scalars[:, place_labels.index(spec.scalar)]
            else:
                assert places.space is not None
                values = places.space.coordinates[:, places.space.labels.index(spec.scalar)]
            found[fact.relation] = spec.matrix(values)
            continue
        spec = parse_relation(fact.relation, dict.fromkeys(labels, ENTITY_SORT))
        assert spec.scalar is not None
        found[fact.relation] = spec.matrix(taxonomy.instances.scalars[:, labels.index(spec.scalar)])
    return found


def _explicit_computed_facts(
    event_file: EventFile | None, pool: ComputedPool | None
) -> list[ComputedFact]:
    """The computed facts an event file's ``computed`` block declares (stage d2), resolved
    through the pool; an error names the file and the label."""
    if event_file is None or not event_file.computed:
        return []
    found: list[ComputedFact] = []
    for label in event_file.computed:
        if pool is None:
            raise ConfigError(
                event_file.source,
                "computed",
                f"{label} reads a pair fluent, but the world has none",
            )
        try:
            fact = pool.fact(label)
            problem = pool.static_problem(fact)
        except WorldError as error:
            raise ConfigError(event_file.source, "computed", f"{label}: {error}") from None
        if problem is not None:
            raise ConfigError(event_file.source, "computed", f"{label}: {problem}")
        found.append(fact)
    return found


def _check(
    event_types: EventTypes,
    fluents: Fluents,
    initial_present: set,
    features: tuple[str, ...],
    numeric: NumericFluents | None = None,
    pair_fluents: PairFluents | None = None,
    extra_effects=(),
    pool: ComputedPool | None = None,
    links: Links = NO_LINKS,
) -> None:
    try:
        check_dynamics(
            event_types,
            fluents,
            initial_present,
            features,
            numeric,
            pair_fluents,
            extra_effects,
            pool,
            links,
        )
    except ValueError as error:
        raise WorldError(f"the event types break a rule of the dynamics: {error}") from None


def _check_places(
    places: Places | None,
    event_types: EventTypes,
    fluents: Fluents,
    initial_present: set,
    numeric: NumericFluents | None,
    pair_fluents: PairFluents | None,
    pool: ComputedPool | None = None,
    links: Links = NO_LINKS,
) -> None:
    try:
        check_place_dynamics(
            places,
            fluents,
            initial_present,
            [e for et in event_types.event_types for e in et.effects],
            produced_numeric(event_types) | place_signs(places),
            numeric,
            pair_fluents,
            pool,
            links,
        )
    except ValueError as error:
        raise WorldError(f"the place event types break a rule of the dynamics: {error}") from None


def statistics_episodes(
    definition: Definition,
    statics: StaticWorld,
    config: Config,
    redraws: dict[str, int] | None = None,
    requirement_redraws: dict[str, int] | None = None,
    feature_redraws: dict[str, int] | None = None,
) -> dict[str, Any]:
    """The episode statistics of ``world_stats.yaml``: 1,000 episodes of the default policy with
    the default scene settings, on the ``world:stats`` stream, each from its own part."""
    from semantic_world.world.episodes import (
        STATS_EPISODES,
        STATS_STREAM,
        EpisodeGenerator,
        Relatedness,
    )
    from semantic_world.world.runtime import able_table, place_able_table

    runtime = definition.runtime()
    strength = config.places.habitat_strength if config.places is not None else 1.0
    generator = EpisodeGenerator(
        runtime,
        Relatedness.from_statics(statics, runtime),
        record_legal=True,
        habitat_strength=strength,
    )
    histories = generator.run(config.seed, STATS_EPISODES, STATS_STREAM)
    able = {**place_able_table(runtime), **able_table(runtime)}
    never_able = [label for label in generator.performable if not able[label].any()]
    # the move share, the act share, and the two-place share between entities (stage c3b),
    # only in a world with location fluents
    place_kinds = (
        {et.label: et.place_kind for et in runtime.event_types if et.place and et.performable}
        if runtime.has_location_fluents
        else None
    )
    # the moves' space literals (stage d4): which moves go to a neighbor, up, or down
    move_space = (
        {
            et.label: move_directions(et.precondition)
            for et in runtime.event_types
            if et.place and et.performable and et.place_kind == "move"
        }
        if runtime.space is not None
        else None
    )
    return episode_stats(
        histories,
        generator.performable,
        redraws,
        never_able,
        place_kinds,
        bool(definition.links),
        any(f.carries for f in runtime.pair_fluents),
        move_space,
        requirement_redraws,
        feature_redraws,
        [f.label for f in runtime.pair_fluents if f.acyclic],
    )


def never_able_entity_types(definition: Definition) -> list[str]:
    """The entity event types that no binding is able to perform (stage d6, WM.153): the
    performable one-place and two-place event types whose requirement, by the able table of
    the definition, holds of no binding. A place event type is never drawn again here."""
    from semantic_world.world.runtime import able_table

    runtime = definition.runtime()
    able = able_table(runtime)
    return [
        et.label
        for et in runtime.event_types
        if et.performable and not et.place and not able[et.label].any()
    ]


def redraw_requirements(
    statics: StaticWorld,
    event_types: EventTypes,
    labels: Sequence[str],
    config: Config,
    streams: WorldStreams,
) -> tuple[StaticWorld, EventTypes]:
    """The statics and the event types with the requirements of the named event types drawn
    again (Jon's rulings WM.141, stage d5b, and WM.152, stage d6), each from the part
    ``world:requirements:<label>``, reading a part when the old one did (so that the quota
    ``parts.requirement_rules`` keeps its count): a one-place event type its rule, by the
    requirement sampler, and a two-place one its own constraint, by the constraint sampler (the
    constraints of its event-type features stay, as under the part quota). The one-place
    capacities are computed again, the leaf-pair density of a redrawn constraint too, and when
    a two-place requirement moved the relation statistics are computed again from the part
    ``world:pairs:requirement_redraws``, so that ``world_stats.yaml`` describes the final
    relations, and the projections, which read every constraint of an event type, the own
    constraint included, are computed again from ``world:constraints:requirement_redraws``;
    the event types' constraints are replaced."""
    from dataclasses import replace

    from semantic_world.world.constraints import _ConstraintSampler
    from semantic_world.world.projections import compute_projections
    from semantic_world.world.unary import assemble_unary, requirement_sampler, rule_reads_part

    unary = statics.unary
    taxonomy = statics.taxonomy
    rules = {r.output.label: r for r in unary.requirement_rules}
    one_place = [label for label in labels if label.startswith(f"{ONE_PLACE}.")]
    two_place = [label for label in labels if not label.startswith(f"{ONE_PLACE}.")]
    for label in one_place:
        old = rules[label]
        sampler = requirement_sampler(
            taxonomy,
            unary.features,
            config.event_types.unary,
            streams.part("requirements", label),
        )
        rules[label] = sampler.sample(unary.features[label], reading_part=rule_reads_part(old))
    new_unary = assemble_unary(
        taxonomy,
        unary.features,
        tuple(rules[r.output.label] for r in unary.requirement_rules),
    )
    new_statics = replace(statics, unary=new_unary)
    by_label = {c.label: c for c in event_types.constraints}
    for label in one_place:
        spec = constraint_from_rule(rules[label])
        by_label[spec.label] = spec
    if two_place:
        relations = statics.relations
        settings = config.event_types.binary
        assert relations is not None and settings is not None
        own = dict(relations.own_constraints)
        for label in two_place:
            constraint_sampler = _ConstraintSampler(
                settings,
                taxonomy.config.scalars,
                taxonomy.features,
                streams.part("requirements", label),
            )
            old_constraint = own.get(label)
            if old_constraint is not None and old_constraint.reads_part:
                own[label] = constraint_sampler.sample_reading_part(constraint_label(label))
            else:
                own[label] = constraint_sampler.sample(constraint_label(label))
            by_label[own[label].label] = constraint_from_relation(own[label])
        new_relations = relations_with_own(relations, own, taxonomy.tree, two_place)
        relation_stats = compute_relation_stats(
            settings,
            taxonomy.config.analysis,
            taxonomy.tree,
            taxonomy.instances,
            new_relations,
            taxonomy.vectors,
            streams.part("pairs", "requirement_redraws"),
        )
        projections = compute_projections(
            new_unary.rules,
            new_relations,
            taxonomy.instances,
            streams.part("constraints", "requirement_redraws"),
        )
        new_statics = replace(
            new_statics,
            relations=new_relations,
            relation_stats=relation_stats,
            projections=projections,
        )
    new_event_types = replace(event_types, constraints=tuple(by_label.values()))
    return new_statics, new_event_types


def _yaml(data: Any) -> str:
    return yaml.safe_dump(data, sort_keys=False, default_flow_style=None, allow_unicode=True)


def write_result(result: WorldResult, path: str | Path | None = None) -> Path:
    folder = Path(path) if path is not None else default_output_dir(result.config)
    folder.mkdir(parents=True, exist_ok=True)
    config_data = result.config.resolved()
    config_data["provenance"] = provenance(result.stream_seeds)
    (folder / "config.yaml").write_text(_yaml(config_data), encoding="utf-8")
    result.taxonomy.write(folder / TAXONOMY_DIR)
    if result.places is not None:
        result.places.taxonomy.write(folder / PLACES_DIR)
    write_definition(result.definition, folder)
    derived = folder / DERIVED_DIR
    derived.mkdir(exist_ok=True)
    frames = result.derived_frames()
    for name, frame in frames.items():
        frame.write_csv(derived / name, float_precision=6, null_value="")
    write_manifest(derived, {name: result.rule_set_id for name in frames})
    stats = dict(result.stats)
    stats["warnings"] = list(result.warnings)
    (folder / STATS_FILE).write_text(_yaml(stats), encoding="utf-8")
    return folder


__all__ = [
    "MAX_REDRAW_ROUNDS",
    "STATS_FILE",
    "TAXONOMY_DIR",
    "WorldResult",
    "default_output_dir",
    "define",
    "statistics_episodes",
    "write_result",
]
