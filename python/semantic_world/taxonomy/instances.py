"""Instances: the individual objects at the leaves.

Each leaf gets a number of instances drawn from ``instances.per_leaf``. Instances receive no
roles of their own. Each instance follows the roles assigned at its leaf: a defining feature is
copied, a characteristic feature is copied with ``instances.characteristic_probability`` and
flipped otherwise, and an undiagnostic feature is drawn from its base rate. The determined
features are then computed from the rules. Everything here draws from the ``taxonomy:instances``
stream, so changing the instance count never changes the rules or the tree.

With rich kinds of part (stage d5 of ``docs/specs/WORLD_PHASE_D.md``), the free part properties'
bits and the count exceptions draw from ``taxonomy:part_instances``: an instance with the part
has its leaf's typical count, except at ``parts.count_exception_rate``, where it has one fewer,
never below 1 (WM.89); an instance without the part has 0.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from semantic_world.taxonomy.config import Config
from semantic_world.taxonomy.features import FeatureSet
from semantic_world.taxonomy.rules import RuleSet
from semantic_world.taxonomy.streams import Streams
from semantic_world.taxonomy.tree import Category, Role, Tree


@dataclass(frozen=True)
class Instances:
    labels: tuple[str, ...]
    """``INSTANCE.<leaf indices>.<k>``, in leaf order then index order."""
    leaf_labels: tuple[str, ...]
    """The leaf of each instance."""
    leaf_index: np.ndarray
    """The index of each instance's leaf in ``tree.categories``."""
    values: np.ndarray
    """The feature matrix over the non-ISA features, shape ``(instances, features)``, uint8."""
    scalars: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))
    """The scalar values, shape ``(instances, scalars)``, float."""
    counts: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), dtype=np.int64))
    """The counts of the rich kinds of part (stage d5), shape ``(instances, rich kinds)``,
    integer: 0 where the instance lacks the part."""

    def __len__(self) -> int:
        return len(self.labels)

    def free_values(self, features: FeatureSet) -> np.ndarray:
        return self.values[:, features.free_positions]

    def below(self, category: Category, tree: Tree) -> np.ndarray:
        """The indices of the instances below a category, in instance order."""
        leaves = {tree.categories.index(leaf) for leaf in category.leaves()}
        return np.flatnonzero(np.isin(self.leaf_index, sorted(leaves)))

    def isa_matrix(self, tree: Tree) -> np.ndarray:
        """The ISA features of every instance: one column per category, in category order."""
        category_isa = tree.isa_matrix()
        return category_isa[self.leaf_index]

    def full_matrix(self, tree: Tree) -> np.ndarray:
        """ISA features (category order) followed by the non-ISA features (matrix order)."""
        return np.hstack([self.isa_matrix(tree), self.values])


def generate_instances(config: Config, rules: RuleSet, tree: Tree, streams: Streams) -> Instances:
    """Generate the instances of every leaf, in category order."""
    rng = streams.instances
    scalar_rng = streams.scalar_instances
    part_rng = streams.part_instances
    features = rules.features
    n_scalars = features.scalar_count
    n_base = len(features.base_free)
    n_rich = len(features.rich_parts)
    exception_rate = features.count_exception_rate
    instance_drift = config.scalars.instance_drift
    base_rates = features.base_rates
    copy_probability = config.instances.characteristic_probability
    per_leaf = config.instances.per_leaf
    labels: list[str] = []
    leaf_labels: list[str] = []
    leaf_index: list[int] = []
    free_rows: list[np.ndarray] = []
    scalar_rows: list[np.ndarray] = []
    count_rows: list[np.ndarray] = []
    for index, category in enumerate(tree.categories):
        if not category.is_leaf:
            continue
        count = int(rng.integers(per_leaf.min, per_leaf.max + 1))
        for k in range(1, count + 1):
            labels.append(
                f"{config.labels.instance}." + ".".join(str(i) for i in category.indices) + f".{k}"
            )
            leaf_labels.append(category.label)
            leaf_index.append(index)
            free_rows.append(
                instance_free_values(category, copy_probability, base_rates, rng, part_rng, n_base)
            )
            if n_scalars:
                scalar_rows.append(
                    category.scalars + scalar_rng.normal(0.0, instance_drift, size=n_scalars)
                )
            if n_rich:
                # the count with the part: the typical count, or one fewer at the exception
                # rate, never below 1 (WM.89)
                exception = part_rng.random(n_rich) < exception_rate
                count_rows.append(
                    np.where(exception, np.maximum(category.typical - 1, 1), category.typical)
                )
    free_matrix = (
        np.stack(free_rows) if free_rows else np.zeros((0, len(base_rates)), dtype=np.uint8)
    )
    scalar_matrix = (
        np.stack(scalar_rows) if scalar_rows else np.zeros((len(labels), n_scalars), dtype=float)
    )
    count_matrix = (
        np.stack(count_rows).astype(np.int64)
        if count_rows
        else np.zeros((len(labels), n_rich), dtype=np.int64)
    )
    values = rules.compute(
        free_matrix,
        scalar_matrix if n_scalars else None,
        count_matrix if n_rich else None,
    )
    counts = (
        count_matrix * values[:, features.rich_positions].astype(np.int64)
        if n_rich
        else count_matrix
    )
    return Instances(
        tuple(labels),
        tuple(leaf_labels),
        np.array(leaf_index, dtype=np.intp),
        values,
        scalar_matrix,
        counts,
    )


def instance_free_values(
    leaf: Category,
    copy_probability: float,
    base_rates: np.ndarray,
    rng: np.random.Generator,
    part_rng: np.random.Generator | None = None,
    n_base: int | None = None,
) -> np.ndarray:
    """One instance's free features from its leaf's generative vector and roles. One uniform
    draw per free feature decides the flip of a characteristic feature or the value of an
    undiagnostic one. The free part properties' draws (stage d5, the features after the first
    ``n_base``) come from ``part_rng``."""
    n_total = len(base_rates)
    if part_rng is None or n_base is None or n_base == n_total:
        u = rng.random(n_total)
    else:
        u = np.concatenate([rng.random(n_base), part_rng.random(n_total - n_base)])
    values = leaf.free_values.copy()
    characteristic = leaf.roles == Role.CHARACTERISTIC
    values[characteristic] ^= (u[characteristic] >= copy_probability).astype(np.uint8)
    undiagnostic = leaf.roles == Role.UNDIAGNOSTIC
    values[undiagnostic] = (u[undiagnostic] < base_rates[undiagnostic]).astype(np.uint8)
    return values
