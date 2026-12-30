"""Shared helpers for the corpus generator's tests."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import numpy as np

from semantic_world.corpus import Config, config_from_mapping

REPO = Path(__file__).resolve().parents[2]
TINY_WORLD = "data/world/tiny.yaml"
DEFAULT_WORLD = "data/world/default.yaml"
TINY_TAXONOMY = "data/taxonomy/tiny_relations.yaml"
DEFAULT_TAXONOMY = "data/taxonomy/relations.yaml"
PLAIN_TAXONOMY = "data/taxonomy/tiny.yaml"
"""The tiny taxonomy without scalar dimensions and without verbs."""

PHASE_C_OFF = """\
pair_fluents: {count: 0, locations: 0, chain_rules: 0}
places: {space: null}
place_event_types: {density: null, vertical_rules: 0, act_rules: 0}
"""
"""The phase (c) settings off, as the written test worlds state them since stage c4a (when the
code's defaults became the specification's, WM.63): no pair fluent, no location fluent, so no
place event type has dynamics, and no density band of the place requirements, so the place
event types are those of stage c1; and since stage d7b the phase (d) settings that a world
without pair fluents could still take (the places in space and the quotas that read them, which
stage d7b moved into the code's defaults). The written worlds test the static side, the Boolean
and numeric dynamics, and the propositions about them; the corpus on worlds with pairs, places,
and the phase (d) features is tested on ``tiny.yaml`` and ``default.yaml``."""

PLAIN_WORLD = (
    """\
# The tiny taxonomy without scalars, with no two-place event types and no fluents (Boolean or
# numeric): a world of one-place event types only.
name: plain
seed: 1
taxonomy: {config: data/taxonomy/tiny.yaml}
fluents: {count: 0}
numeric_fluents: {count: 0}
event_types:
  unary: {count: 4}
  binary: null
"""
    + PHASE_C_OFF
)

STATIC_WORLD = (
    """\
# The tiny relations taxonomy with no fluents (Boolean or numeric): every able binding is legal
# at every time point, as in the corpus's old scene generator.
name: static
seed: 1
taxonomy: {config: data/taxonomy/tiny_relations.yaml}
fluents: {count: 0}
numeric_fluents: {count: 0}
event_types:
  unary: {count: 4}
  binary:
    features: {count: 4, expected_true: 2}
    taxonomy: {superordinates: 2, depth: 2, branching: 2}
"""
    + PHASE_C_OFF
)


def corpus_config(world: str = TINY_WORLD, seed: int = 1, **sections: Any) -> Config:
    """A corpus configuration over a world configuration file, with the given sections
    changed."""
    data = {"name": "test", "seed": seed, "world": {"config": world}}
    return config_from_mapping({**data, **copy.deepcopy(sections)})


def write_world(folder: Path, name: str, text: str) -> str:
    """Write a world configuration file into a folder and return its path."""
    path = folder / f"{name}.yaml"
    path.write_text(text, encoding="utf-8")
    return str(path)


# ---------------------------------------------------------------------------------------------
# Worlds for the proposition tests
# ---------------------------------------------------------------------------------------------

DEEP_TAXONOMY = """\
# A small taxonomy whose rules chain: some determined features are computed from other
# determined features, and some rules read scalar thresholds. Equal base rates, as before the
# heterogeneous default.
name: deep
seed: 3
features:
  property: {count: 12, proportion_determined: 0.5, expected_true_free: 2.5}
  part: {count: 12, proportion_determined: 0.5, expected_true_free: 2.5}
  base_rate_heterogeneity: null
rules: {max_chain_depth: 2}
taxonomy: {superordinates: 3, depth: 2, branching: [2, 3]}
instances: {per_leaf: [4, 6]}
scalars: {count: 2}
"""

DEEP_EVENT_TYPES = """\
event_types:
  unary: {count: 6}
  binary:
    features: {count: 6, expected_true: 2}
    taxonomy: {superordinates: 2, depth: 2, branching: 2}
"""

STILL_TAXONOMY = """\
# A small taxonomy whose scalar never drifts, so a threshold literal is fixed at every category.
# Equal base rates, as before the heterogeneous default.
name: still
seed: 2
features:
  property: {count: 8, proportion_determined: 0.5, expected_true_free: 2}
  part: {count: 8, proportion_determined: 0.5, expected_true_free: 2}
  base_rate_heterogeneity: null
rules: {input_type_weights: {property: 1, part: 1, scalar: 3}}
taxonomy: {superordinates: 3, depth: 2, branching: 2}
instances: {per_leaf: 4}
scalars: {count: 1, drift: 0, instance_drift: 0}
"""

STILL_EVENT_TYPES = """\
event_types:
  unary: {count: 6}
  binary:
    features: {count: 4, expected_true: 2}
    taxonomy: {superordinates: 3, depth: 1, branching: 2}
"""
"""The still world's event-type tree is flat: three event types and no category. (Two event
types, as before stage a5b, hold for 1% and 7% of the pairs under the new draws, which leaves
the scenes almost without two-place events.)"""

WRITTEN_TAXONOMIES = {"deep": DEEP_TAXONOMY, "still": STILL_TAXONOMY}
WRITTEN_EVENT_TYPES = {"deep": DEEP_EVENT_TYPES, "still": STILL_EVENT_TYPES}
WRITTEN_SEEDS = {"deep": 3, "still": 2}
TINY_CARRY_WORLD = "data/world/tiny_carry.yaml"
TINY_ASSEMBLY_WORLD = "data/world/tiny_assembly.yaml"
TINY_CHAIN_WORLD = "data/world/tiny_chain.yaml"
TINY_LINK_ENDING_WORLD = "data/world/tiny_link_ending.yaml"
TINY_LINKS_WORLD = "data/world/tiny_links.yaml"
TINY_ARRANGEMENT_WORLD = "data/world/tiny_arrangement.yaml"
TINY_STACK_WORLD = "data/world/tiny_stack.yaml"
EXAMPLE_WORLDS = {
    # since stage d7b the tiny and default worlds carry every phase (d) feature: the corpus
    # runs on them and says nothing new, and the oracle replays their computed facts, links,
    # carrying, adjacency, parts, and chains
    "tiny": TINY_WORLD,
    "default": DEFAULT_WORLD,
    # the worlds with carrying and an attachment given by hand (stages d3b and d5b)
    "tiny_carry": TINY_CARRY_WORLD,
    "tiny_assembly": TINY_ASSEMBLY_WORLD,
    # the chain example's world (stage d6), with pair fluents that are not scoped and four
    # place event types that are often legal: the world of the tests that need pairs and
    # moves in the documents (stage d7b, when the tiny world's moves became rare)
    "tiny_chain": TINY_CHAIN_WORLD,
    # the link ending example's world (the stage d9a follow-up, WM.198): an inclusion in a
    # computed fact over the location fluent, so that every move ends pairs with the cause link
    "tiny_link_ending": TINY_LINK_ENDING_WORLD,
    # the links example's world (stage d9b): an inclusion between two pair fluents with backward
    # words and a scope on a pair fluent that does not carry, so that the corpus states a link
    # in the backward frame and the automatic ending of a pair fluent that does not carry
    "tiny_links": TINY_LINKS_WORLD,
    # the arrangement example's world (stage d10b, WM.198): an attachment whose arrangement fact
    # comes to hold in the episodes, so that the corpus states "the stick became a spear"
    "tiny_arrangement": TINY_ARRANGEMENT_WORLD,
    # the stack example's world (stage d11a, WM.198): an acyclic pair fluent whose initial states
    # hold stacks, so that the corpus states chain facts and draws chain-inference items
    "tiny_stack": TINY_STACK_WORLD,
}


def world_over(name: str, taxonomy_path: str, seed: int, event_types: str = "") -> str:
    """A world configuration over a written taxonomy, with the default Boolean fluents, no
    numeric fluents (the written worlds test the static side and the Boolean dynamics; the
    numeric fluents of stage b2 have tests of their own), the phase (c) settings off
    (``PHASE_C_OFF``), and the given ``event_types`` block (the defaults when none is given)."""
    return (
        f"name: {name}\nseed: {seed}\ntaxonomy: {{config: {taxonomy_path}, seed: {seed}}}\n"
        f"numeric_fluents: {{count: 0}}\n" + PHASE_C_OFF + event_types
    )


class Case:
    """One world for the proposition tests: its configuration file, the world run folder, and
    the facts and the independent oracle under any corpus settings."""

    def __init__(self, name: str, world_path: str, folder: Path) -> None:
        from semantic_world.corpus import load_world

        self.name = name
        self.world_path = world_path
        self.world = load_world(self.config())
        self.result = self.world
        """The world, under the name the earlier tests used."""
        self.folder = self.world.result.write(folder)
        self._facts: dict[str, Any] = {}

    def config(self, **sections: Any) -> Config:
        return corpus_config(self.world_path, **sections)

    def facts(self, **sections: Any):
        """The facts of the world, with the lexicon of the same settings. Cached by settings."""
        from semantic_world.corpus import Streams, build_lexicon
        from semantic_world.corpus.facts import Facts

        key = repr(sorted(sections.items()))
        if key not in self._facts:
            config = self.config(**sections)
            lexicon = build_lexicon(config, self.world, Streams(config.seed))
            self._facts[key] = Facts(config, self.world, lexicon)
        return self._facts[key]

    def oracle(self, **sections: Any):
        """The independent oracle over the world run folder, with the same truth settings."""
        config = self.config(**sections)
        return oracle_over(self.folder, z=config.scalar_z)

    def scenes(self, **sections: Any):
        """The scene generator of the same settings."""
        from semantic_world.corpus.histories import SceneGenerator

        return SceneGenerator(self.config(**sections), self.world)

    def lexicon(self, **sections: Any):
        from semantic_world.corpus import Streams, build_lexicon

        config = self.config(**sections)
        return build_lexicon(config, self.world, Streams(config.seed))

    def realizer(self, **sections: Any):
        """The grammar of the same settings: a realizer over the lexicon of those settings."""
        from semantic_world.corpus import Streams
        from semantic_world.corpus.realize import Realizer

        config = self.config(**sections)
        return Realizer(config, self.lexicon(**sections), Streams(config.seed), self.world)


# ---------------------------------------------------------------------------------------------
# The oracle
# ---------------------------------------------------------------------------------------------


def oracle_over(folder: Path, *, z: float):
    """The independent oracle over a world run folder."""
    from truth_oracle import Oracle

    return Oracle(folder, z=z)


# ---------------------------------------------------------------------------------------------
# The old scene generator's participant draw
# ---------------------------------------------------------------------------------------------


def old_scene_participants(world, settings):
    """A reference of the participant draw of the corpus's scene generator before stage a5a
    (``corpus/scenes.py``), over the world's leaves: the weights over the instances, and the
    draw. Thematic relatedness and taxonomic similarity are the world's, undefined and
    negative similarities counting 0, as the old generator computed them from the taxonomy."""
    leaf = world.entity_leaf
    thematic = world.thematic
    similarity = np.clip(np.nan_to_num(world.leaf_similarity, nan=0.0), 0.0, None)
    weights = settings.participant_weights

    def participant_weights(seed: int) -> np.ndarray:
        values = (
            weights["thematic"] * thematic[leaf, leaf[seed]]
            + weights["taxonomic"] * similarity[leaf, leaf[seed]]
            + weights["constant"]
        )
        values[seed] = 0.0
        return values

    def draw(rng: np.random.Generator, seed: int) -> tuple[int, ...]:
        low, high = settings.size
        size = int(rng.integers(low, high + 1))
        values = participant_weights(seed)
        size = min(size, int(np.count_nonzero(values)))
        if size == 0:
            return (seed,)
        drawn = rng.choice(len(values), size=size, replace=False, p=values / values.sum())
        return (seed,) + tuple(int(i) for i in drawn)

    return participant_weights, draw
