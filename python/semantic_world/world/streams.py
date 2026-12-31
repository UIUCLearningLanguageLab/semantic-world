"""Seeded random streams of the world generator.

The scheme is the taxonomy's (``semantic_world.taxonomy.streams``): a stream's seed is SHA-256
of the master seed and the stream's full name. The world's streams are ``world:requirements``
(the one-place requirements), ``world:event_tree`` (the event-type features and tree),
``world:constraints`` (the constraints of two-place event types, and the samples of the
capacities' local test), ``world:pairs`` (the sampled pairs and estimates of the relation
statistics), ``world:fluents`` (fluent rules and initial rates), ``world:initial`` (initial
values), ``world:preconditions``, ``world:effects``, ``world:conditions`` (the conditions of
effects, stage b1: a stream of its own, so that a world with ``conditional_share: 0`` is the same
world as before the stage), the numeric streams of stage b2 (``world:numeric`` for the drift of
the numeric fluents, ``world:numeric_initial`` for their initial values, ``world:numeric_effects``,
``world:numeric_preconditions``, and ``world:numeric_conditions`` for the numeric effects,
precondition literals, and condition literals: each a stream of its own, so that with
``numeric_fluents.count: 0``, or a numeric share of 0, every other draw is unchanged),
``world:stats`` (the statistics episodes), and ``world:episodes`` (``simulate``). An event type
whose preconditions are redrawn draws from its own parts, ``world:preconditions:<label>`` and
``world:numeric_preconditions:<label>``. Stage c1 adds ``world:places`` (the seed of the place
taxonomy run, when the configuration gives none) and ``world:place_event_types`` (the
requirements of the place event types, and the samples of their capacities' local test). Stage
c2a adds ``world:pair_fluents`` (the profiles and initial rates of the pair fluents, drawn in
stage c2b; nothing is drawn from it in c2a, where an event file gives them) and
``world:pair_initial`` (the initial pairs of each pair fluent between entities). Stage c2b adds
``world:pair_preconditions`` (the pair literals that replace precondition literals at
``event_types.preconditions.pair_share``; a never-legal event type's redraw uses its own part,
``world:pair_preconditions:<label>``), ``world:pair_effects`` (the pair effects that replace
effects of two-place event types at ``event_types.effects.pair_share``), and
``world:pair_conditions`` (the pair condition literals of the kind ``pair``). Stage c3a adds
``world:habitats`` (each entity's initial place on each location fluent, drawn with the habitat
weights of WM.39). Stage c3b adds ``world:place_dynamics`` after it (WM.64): the drawn dynamics
of the place event types without an event-file entry (a move or an act, the location fluent, the
further precondition literals and effects on the agent with their conditions), drawn in label
order; a never-legal place event type's redraw uses its own part, ``world:place_dynamics:<label>``.
The quota ``same_rules`` and the ``SAME`` literals on location fluents of stage c3b draw from parts
of ``world:pair_preconditions`` of their own (``world:pair_preconditions:same_rules`` and
``world:pair_preconditions:locations``), so that a world without location fluents reads the stream
as before. Stage d2 of phase (d) adds ``world:pair_fluents_d`` (the backward functional profiles,
one draw per pair fluent that is not symmetric, at ``pair_fluents.backward_functional_rate``) and
``world:computed`` (the computed literals that replace drawn precondition literals at
``event_types.preconditions.computed_share``; the place event types draw from the part
``world:computed:places``), both after every earlier stream, so that with the two settings at 0
every earlier draw stands. The stage's follow-up adds ``world:with_rules`` after them (Jon's
ruling WM.109): the second draw that replaces one input of a share of the derived rules by a
form-2 computed literal, at ``pair_fluents.with_share``, after the effects are drawn; with the
share at 0 the stream is never read, and the derived rules are drawn from ``world:fluents`` as
before. Stage d3a adds ``world:links`` (the links between pair fluents, and from the part
``world:links:initial_pairs`` the initial pairs of the linked pair fluents, drawn again under the
links). Stage d3b adds ``world:carry`` (the carry modes of the scoped pair fluents at
``pair_fluents.carry.conditional_share``, the carrier of a drawn conditional one, and the
conditions of conditional carrying, WM.85) and ``world:computed_conditions`` (the computed
literals that replace drawn condition literals at ``event_types.effects.computed_share``, WM.108;
the place event types draw from the part ``world:computed_conditions:places`` and the carry
conditions from ``world:computed_conditions:carry``), both after every earlier stream, so that
with the share at 0 nothing is read from them. Stage d4 adds ``world:coordinates`` (the places'
coordinates, drawn by the place tree when ``places.space`` is set, WM.83; then, in label order,
each move's draws against ``place_event_types.adjacent_share`` and ``vertical_share`` with the
direction and the scalar of a vertical move), after every earlier stream, with the parts
``world:coordinates:adjacent_rules`` (the quota of two-place event types that require
``PARTNERS.PAIRFL.loc.PLACERELATION.ADJACENT``, WM.98), ``world:coordinates:partners`` (the
``partners`` kind of a drawn pair literal, as a replacement at its share of the kind weights), and
``world:coordinates:carry`` (the ``direction`` kind of a carry condition literal, as a replacement
at its share); without the block nothing is read from any of them. The stage d5a follow-up adds the
part ``world:constraints:categories`` (Jon's ruling WM.135): the constraints drawn again for a
category of two-place event types whose every event type has leaf-pair density 0 after the tuner,
and the tuning of its event types after; a world without such a category reads nothing from it.
Stage d6 adds ``world:acyclic`` (the acyclic profiles, one draw per pair fluent between entities
that is not symmetric, at ``pair_fluents.acyclic_share``, WM.81), the last of the phase (d) streams;
with the share at 0 nothing is drawn from it."""

from __future__ import annotations

import numpy as np

from semantic_world.taxonomy.streams import stream_generator, stream_seed

STREAM_PREFIX = "world:"
STREAM_NAMES = (
    "requirements",
    "event_tree",
    "constraints",
    "pairs",
    "fluents",
    "initial",
    "preconditions",
    "effects",
    "conditions",
    "numeric",
    "numeric_initial",
    "numeric_effects",
    "numeric_preconditions",
    "numeric_conditions",
    "stats",
    "episodes",
    "places",
    "place_event_types",
    "pair_fluents",
    "pair_initial",
    "pair_preconditions",
    "pair_effects",
    "pair_conditions",
    "habitats",
    "place_dynamics",
    "pair_fluents_d",
    "computed",
    "with_rules",
    "links",
    "carry",
    "computed_conditions",
    "coordinates",
    "part_quota",
    "acyclic",
)
"""The order is the order of creation: the two place streams of stage c1 (``world:places``, the
place taxonomy's seed, and ``world:place_event_types``, the requirements of the place event types
and the samples of their capacities' local test) come after every earlier stream, so that with
``places: null`` every earlier draw is unchanged; the two pair streams of stage c2a
(``world:pair_fluents``, ``world:pair_initial``) come after them, so that a world without pair
fluents is byte-identical to the world of stage c1; and the three pair streams of stage c2b
(``world:pair_preconditions``, ``world:pair_effects``, ``world:pair_conditions``) come last, so
that a world whose configuration draws no pair fluent is byte-identical to the world of stage
c2a; and ``world:habitats`` (stage c3a: the initial places) comes last, so that a world without
location fluents, which draws nothing from it, is byte-identical to the world of stage c2b apart
from ``config.yaml``, which lists its seed; and ``world:place_dynamics`` (stage c3b: the drawn
dynamics of the place event types) comes after it (WM.64), so that a world without location
fluents, which draws nothing from it, is byte-identical to the world of stage c3a apart from
``config.yaml``. The streams of phase (d) follow in build order (WM.94): ``world:part_quota``
(stage d5) comes after ``world:coordinates`` (stage d4), so that a world whose quota is 0, which
draws nothing from it, is byte-identical to the world of stage d4 apart from ``config.yaml``;
and ``world:acyclic`` (stage d6) comes last of all."""


class WorldStreams:
    """The named streams of one world run, each a fresh ``numpy.random.Generator``."""

    requirements: np.random.Generator
    event_tree: np.random.Generator
    constraints: np.random.Generator
    pairs: np.random.Generator
    fluents: np.random.Generator
    initial: np.random.Generator
    preconditions: np.random.Generator
    effects: np.random.Generator
    conditions: np.random.Generator
    numeric: np.random.Generator
    numeric_initial: np.random.Generator
    numeric_effects: np.random.Generator
    numeric_preconditions: np.random.Generator
    numeric_conditions: np.random.Generator
    stats: np.random.Generator
    episodes: np.random.Generator
    places: np.random.Generator
    place_event_types: np.random.Generator
    pair_fluents: np.random.Generator
    pair_initial: np.random.Generator
    pair_preconditions: np.random.Generator
    pair_effects: np.random.Generator
    pair_conditions: np.random.Generator
    habitats: np.random.Generator
    place_dynamics: np.random.Generator
    pair_fluents_d: np.random.Generator
    computed: np.random.Generator
    with_rules: np.random.Generator
    links: np.random.Generator
    carry: np.random.Generator
    computed_conditions: np.random.Generator
    coordinates: np.random.Generator
    part_quota: np.random.Generator
    """The quotas of stage d5 (``world:part_quota``): the event types whose requirement reads
    a part property or a count threshold (``parts.requirement_rules``, WM.88), and in stage d5b
    the attachment and arrangement quotas; with the quotas at 0 nothing is drawn from it."""
    acyclic: np.random.Generator
    """The acyclic profiles of stage d6 (``world:acyclic``, WM.81): one draw per pair fluent
    between entities that is not symmetric, at ``pair_fluents.acyclic_share``; with the share
    at 0 nothing is drawn from it."""

    def __init__(self, master_seed: int) -> None:
        self.master_seed = master_seed
        for name in STREAM_NAMES:
            setattr(self, name, stream_generator(master_seed, STREAM_PREFIX + name))

    def seed(self, name: str) -> int:
        if name not in STREAM_NAMES:
            raise ValueError(f"unknown stream {name!r}; the streams are {', '.join(STREAM_NAMES)}")
        return stream_seed(self.master_seed, STREAM_PREFIX + name)

    def seeds(self) -> dict[str, int]:
        return {STREAM_PREFIX + name: self.seed(name) for name in STREAM_NAMES}

    def part(self, name: str, label: str) -> np.random.Generator:
        """A fresh generator for a named part of a stream, ``world:<name>:<label>``."""
        if name not in STREAM_NAMES:
            raise ValueError(f"unknown stream {name!r}; the streams are {', '.join(STREAM_NAMES)}")
        return stream_generator(self.master_seed, f"{STREAM_PREFIX}{name}:{label}")
