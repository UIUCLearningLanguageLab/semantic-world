"""Places in space (stage d4 of ``docs/specs/WORLD_PHASE_D.md``, "Places in space", WM.83,
WM.98): the places' coordinates and their adjacency.

The coordinates ``PLACECOORDINATE.1`` to ``PLACECOORDINATE.<dimensions>`` are drawn from
``world:coordinates`` by the place tree: for each place category, from the root down in
category order, a mean about its parent's mean (the origin for a superordinate) with the spread
``places.space.category_spread`` halved at each level below the superordinates, and for each
place, in place order, a deviation about its leaf category's mean with the spread
``places.space.place_spread``; every value is rounded to 4 decimals when drawn (WM.60). Places of
one kind then lie near each other.

Two different places are adjacent when their coordinates all differ by less than the distance
(a square neighborhood: the Chebyshev distance is below the distance). ``distance: connect``
(the default, WM.98) is the smallest distance at which the adjacency graph of the world's
places is connected: the coordinates have 4 decimals, so every Chebyshev distance between two
places is a multiple of 0.0001, and the smallest such distance that makes the graph connected
is the bottleneck of the graph (the largest edge on the minimum spanning tree under the
Chebyshev metric) plus 0.0001. A number fixes the distance, and the statistics report the
components and the islands (places with no neighbor).

Coordinates are place scalars in every other respect (comparison classes, comparisons,
requirements): they are written after the place scalars in ``places.csv`` and declared as
symbols of the kind ``place_coordinate`` after them, which the loader reads as place scalars.
They are not drawn by the draws that pick among place scalars (the place requirements, the
computed literals' relations, the comparisons of event types), so that a world with
``places.space`` set differs from the same world without it only in what space adds (the
pattern of Jon's rulings WM.109 and WM.127); the stage's proposal file records the choice and
lists it as an open question. The adjacency relation is written to ``derived/adjacency.csv``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import polars as pl

from semantic_world.taxonomy.generate import TaxonomyResult
from semantic_world.world.config import COORDINATE_PREFIX, SpaceConfig
from semantic_world.world.numeric import DECIMALS, drawn

ADJACENCY_FILE = "adjacency.csv"
"""``derived/adjacency.csv``: one row per unordered adjacent pair of places."""
COORDINATE_KIND = "place_coordinate"
"""The symbol kind of a coordinate: a place scalar the loader treats as one, declared apart so
that a reader can tell the coordinates from the place taxonomy's scalars."""
COORDINATE_NAMES = ("east-west", "north-south", "height")
HEIGHT_DIMENSION = 3
STEP = 10.0**-DECIMALS
"""The smallest difference between two drawn reals (WM.60)."""


@dataclass(frozen=True)
class Space:
    """The places in space: the coordinates of every place, the resolved distance, and the
    adjacency relation over the places."""

    config: SpaceConfig
    labels: tuple[str, ...]
    """The coordinate labels, ``PLACECOORDINATE.1`` to ``PLACECOORDINATE.<dimensions>``."""
    coordinates: np.ndarray
    """Shape ``(places, dimensions)``, float, each value at 4 decimals."""
    distance: float
    """The adjacency distance in effect: the configured number, or the connect distance."""
    adjacency: np.ndarray
    """Shape ``(places, places)``, bool, symmetric, false on the diagonal."""
    category_means: dict[str, np.ndarray] = field(default_factory=dict)
    """Each place category's drawn mean, by label (for the statistics)."""

    @property
    def dimensions(self) -> int:
        return len(self.labels)

    @property
    def height(self) -> str | None:
        """The height coordinate's label, or None with two dimensions."""
        return self.labels[HEIGHT_DIMENSION - 1] if self.dimensions >= HEIGHT_DIMENSION else None

    @property
    def connect(self) -> bool:
        return self.config.connect

    @property
    def count(self) -> int:
        return int(self.coordinates.shape[0])

    @property
    def degrees(self) -> np.ndarray:
        return self.adjacency.sum(axis=1)

    @property
    def components(self) -> list[list[int]]:
        """The connected components of the adjacency graph, each a list of place indices in
        place order, the components in order of their first place."""
        return components(self.adjacency)

    @property
    def islands(self) -> list[int]:
        """The places with no neighbor."""
        return [int(i) for i in np.flatnonzero(self.degrees == 0)]

    @property
    def connected(self) -> bool:
        return len(self.components) <= 1

    def record(self) -> dict[str, Any]:
        """The ``space`` block of ``definition.json`` (not hashed, like ``sorts``): what the
        runtime and the evaluator need to recompute the adjacency relation from the places
        table, and the setting it came from."""
        return {
            "dimensions": self.dimensions,
            "coordinates": list(self.labels),
            "distance": self.distance,
            "distance_setting": self.config.distance,
            "relation": "PLACERELATION.ADJACENT",
        }


def coordinate_label(index: int) -> str:
    return f"{COORDINATE_PREFIX}.{index}"


def draw_space(
    place_taxonomy: TaxonomyResult, config: SpaceConfig, rng: np.random.Generator
) -> Space:
    """Draw the coordinates of the places of a place taxonomy run from ``rng``
    (``world:coordinates``), then resolve the distance and compute the adjacency."""
    tree = place_taxonomy.tree
    dims = config.dimensions
    means: dict[str, np.ndarray] = {}
    for category in tree.categories:
        if category.parent is None:
            center = np.zeros(dims)
        else:
            center = means[category.parent.label]
        spread = config.category_spread / 2.0 ** (category.level - 1)
        means[category.label] = np.round(rng.normal(center, spread, size=dims), DECIMALS)
    instances = place_taxonomy.instances
    coordinates = np.zeros((len(instances), dims), dtype=np.float64)
    for i, leaf in enumerate(instances.leaf_labels):
        coordinates[i] = np.round(rng.normal(means[leaf], config.place_spread, size=dims), DECIMALS)
    coordinates = coordinates + 0.0  # no negative zero
    distance = (
        connect_distance(coordinates) if config.connect else float(config.distance)  # type: ignore[arg-type]
    )
    return Space(
        config,
        tuple(coordinate_label(i) for i in range(1, dims + 1)),
        coordinates,
        distance,
        adjacency_matrix(coordinates, distance),
        {label: mean + 0.0 for label, mean in means.items()},
    )


def chebyshev(coordinates: np.ndarray) -> np.ndarray:
    """The Chebyshev distance between every two places, shape ``(places, places)``, rounded to
    4 decimals (the coordinates have 4 decimals, so the exact distances do too)."""
    points = np.asarray(coordinates, dtype=np.float64)
    if points.ndim != 2:
        raise ValueError("the coordinates are a matrix of places by dimensions")
    differences = np.abs(points[:, None, :] - points[None, :, :])
    return (
        np.round(differences.max(axis=2), DECIMALS)
        if points.shape[1]
        else np.zeros((points.shape[0], points.shape[0]))
    )


def adjacency_matrix(coordinates: np.ndarray, distance: float) -> np.ndarray:
    """``PLACERELATION.ADJACENT`` over the places: two different places whose coordinates all
    differ by less than the distance."""
    adjacent = chebyshev(coordinates) < distance
    np.fill_diagonal(adjacent, False)
    return adjacent


def connect_distance(coordinates: np.ndarray) -> float:
    """The smallest distance (at 4 decimals) at which the adjacency graph is connected: the
    largest Chebyshev distance on the minimum spanning tree of the places, plus 0.0001, so
    that every edge of the tree is strictly below the distance (WM.98). One place, or none,
    gives 0.0001: the graph is connected with no edge."""
    n = int(np.asarray(coordinates).shape[0])
    if n <= 1:
        return STEP
    distances = chebyshev(coordinates)
    # Prim's algorithm from the first place: the bottleneck is the largest edge taken.
    in_tree = np.zeros(n, dtype=bool)
    in_tree[0] = True
    best = distances[0].copy()
    bottleneck = 0.0
    for _ in range(n - 1):
        best_masked = np.where(in_tree, np.inf, best)
        j = int(np.argmin(best_masked))
        bottleneck = max(bottleneck, float(best_masked[j]))
        in_tree[j] = True
        best = np.minimum(best, distances[j])
    return drawn(bottleneck + STEP)


def components(adjacency: np.ndarray) -> list[list[int]]:
    """The connected components of a symmetric Boolean adjacency matrix, each in index order,
    the components in order of their first index."""
    n = int(adjacency.shape[0])
    seen = np.zeros(n, dtype=bool)
    found: list[list[int]] = []
    for start in range(n):
        if seen[start]:
            continue
        component = [start]
        seen[start] = True
        queue = [start]
        while queue:
            node = queue.pop()
            for neighbor in np.flatnonzero(adjacency[node]):
                if not seen[neighbor]:
                    seen[neighbor] = True
                    component.append(int(neighbor))
                    queue.append(int(neighbor))
        found.append(sorted(component))
    return found


def adjacency_frame(space: Space, labels: tuple[str, ...] | list[str]) -> pl.DataFrame:
    """``derived/adjacency.csv``: one row per unordered adjacent pair, ``first`` before
    ``second`` in place order, with the Chebyshev distance between them."""
    distances = chebyshev(space.coordinates)
    rows_first: list[str] = []
    rows_second: list[str] = []
    rows_distance: list[float] = []
    for i in range(space.count):
        for j in range(i + 1, space.count):
            if space.adjacency[i, j]:
                rows_first.append(labels[i])
                rows_second.append(labels[j])
                rows_distance.append(float(distances[i, j]))
    return pl.DataFrame(
        {"first": rows_first, "second": rows_second, "distance": rows_distance},
        schema={"first": pl.Utf8, "second": pl.Utf8, "distance": pl.Float64},
    )


def expected_norm_factor(dimensions: int) -> float:
    """``E|Z|`` for a standard normal vector of the dimensions: the expected Euclidean length,
    ``sqrt(2) * Gamma((d + 1) / 2) / Gamma(d / 2)``."""
    return math.sqrt(2.0) * math.gamma((dimensions + 1) / 2.0) / math.gamma(dimensions / 2.0)


def expected_distances(place_taxonomy: TaxonomyResult, config: SpaceConfig) -> dict[str, float]:
    """The expected Euclidean distance between the coordinates of two places, computed from the
    configured spreads (the stage's acceptance test): within one leaf category, where only the
    place deviations differ (``sqrt(2) * place_spread`` per coordinate), and across two
    superordinates, where every level's draw differs too (averaged over the pairs of places in
    different superordinates, since leaves may sit at different depths); NaN for an average
    over no pair."""
    factor = expected_norm_factor(config.dimensions)
    within = math.sqrt(2.0) * config.place_spread * factor
    tree = place_taxonomy.tree
    chain_variance: dict[str, float] = {}
    for category in tree.categories:
        own = (config.category_spread / 2.0 ** (category.level - 1)) ** 2
        parent = chain_variance[category.parent.label] if category.parent is not None else 0.0
        chain_variance[category.label] = parent + own
    instances = place_taxonomy.instances
    leaves = list(instances.leaf_labels)
    superordinates = [tree.ancestor_label(tree[leaf], 1) for leaf in leaves]
    total, pairs = 0.0, 0
    for i in range(len(leaves)):
        for j in range(i + 1, len(leaves)):
            if superordinates[i] == superordinates[j]:
                continue
            variance = (
                chain_variance[leaves[i]] + chain_variance[leaves[j]] + 2.0 * config.place_spread**2
            )
            total += math.sqrt(variance) * factor
            pairs += 1
    across = total / pairs if pairs else math.nan
    return {"within_leaf": within, "across_superordinates": across}


def mean_distances(space: Space, place_taxonomy: TaxonomyResult) -> dict[str, float]:
    """The mean Euclidean distance between the drawn coordinates of two places within one leaf
    and across superordinates (NaN over no pair), beside the expectations."""
    instances = place_taxonomy.instances
    tree = place_taxonomy.tree
    leaves = list(instances.leaf_labels)
    superordinates = [tree.ancestor_label(tree[leaf], 1) for leaf in leaves]
    points = space.coordinates
    within: list[float] = []
    across: list[float] = []
    for i in range(space.count):
        for j in range(i + 1, space.count):
            d = float(np.linalg.norm(points[i] - points[j]))
            if leaves[i] == leaves[j]:
                within.append(d)
            elif superordinates[i] != superordinates[j]:
                across.append(d)
    return {
        "within_leaf": float(np.mean(within)) if within else math.nan,
        "across_superordinates": float(np.mean(across)) if across else math.nan,
    }


__all__ = [
    "ADJACENCY_FILE",
    "COORDINATE_KIND",
    "COORDINATE_NAMES",
    "HEIGHT_DIMENSION",
    "Space",
    "adjacency_frame",
    "adjacency_matrix",
    "chebyshev",
    "components",
    "connect_distance",
    "coordinate_label",
    "draw_space",
    "expected_distances",
    "mean_distances",
]
