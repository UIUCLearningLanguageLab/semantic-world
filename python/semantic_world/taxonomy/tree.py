"""The tree: superordinates with the similarity bound, roles, children, and distinct leaves.

Superordinates are generated in index order from the ``taxonomy:superordinates`` stream. Roles,
branching counts, children, and distinct-leaf redraws come from the ``taxonomy:tree`` stream.
Categories are visited depth first, in category order (``CATEGORY.1``, ``CATEGORY.1.1``,
``CATEGORY.1.1.1``, ...): a
category's roles are assigned, its children's free features are generated from its generative
vector according to those roles, and then each child is visited in turn.

With rich kinds of part (stage d5 of ``docs/specs/WORLD_PHASE_D.md``), the free part properties
ride along: their roles and their bits are drawn beside the PROPERTY and PART features', with the
same proportions and probabilities, but from the ``taxonomy:part_tree`` stream, so that the
existing streams draw exactly what they drew before. Each category also carries a typical count
for every rich kind of part (WM.89, Jon's ruling WM.136): the roles decide. A category at which
the part is a trait of its kind (defining or characteristic) draws its own typical count, from
``parts.counts`` with equal weights; its subcategories inherit it, and a lower category at which
the part is again a trait replaces it; a category whose chain never had the part as a trait, a
leaf included, draws its own. The typical count is the count the category's members have with
the part. The similarity bound is judged on the PROPERTY and PART features alone.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum

import numpy as np

from semantic_world.taxonomy.config import Config, SimilarityBound, TreeSettings
from semantic_world.taxonomy.errors import GenerationError
from semantic_world.taxonomy.rules import RuleSet
from semantic_world.taxonomy.similarity import cross_similarity
from semantic_world.taxonomy.streams import Streams


class Role(IntEnum):
    """The role of a free feature at a category, for that category's members."""

    UNDIAGNOSTIC = 0
    CHARACTERISTIC = 1
    DEFINING_NEW = 2
    DEFINING_INHERITED = 3

    @property
    def defining(self) -> bool:
        return self in (Role.DEFINING_NEW, Role.DEFINING_INHERITED)

    @property
    def csv_name(self) -> str:
        return self.name.lower()


@dataclass(eq=False)
class Category:
    label: str
    indices: tuple[int, ...]
    level: int
    parent: Category | None
    free_values: np.ndarray
    """The generative vector over the free features (free-feature order)."""
    values: np.ndarray
    """The generative vector over every non-ISA feature (matrix order)."""
    roles: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int8))
    """The role of every free feature at this category, as :class:`Role` values."""
    children: list[Category] = field(default_factory=list)
    scalars: np.ndarray = field(default_factory=lambda: np.zeros(0))
    """The category's value on every scalar dimension."""
    typical: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    """The typical count of every rich kind of part (stage d5), in rich-kind order: the count a
    member has with the part."""
    typical_from_trait: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=bool))
    """Whether each typical count was drawn at a category at which the part is a trait of its
    kind, this one or an ancestor (WM.136): such a count is inherited by the subcategories; a
    count drawn at a category whose chain never had the part as a trait is not."""
    counts: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    """The category's counts: the typical count where its generative vector has the part, 0
    elsewhere."""

    @property
    def is_leaf(self) -> bool:
        return not self.children

    @property
    def is_superordinate(self) -> bool:
        return self.parent is None

    def ancestors(self) -> list[Category]:
        """The parent, the grandparent, and so on up to the superordinate."""
        result = []
        node = self.parent
        while node is not None:
            result.append(node)
            node = node.parent
        return result

    def descendants(self) -> list[Category]:
        """Every strict descendant, in category order."""
        result: list[Category] = []
        for child in self.children:
            result.append(child)
            result.extend(child.descendants())
        return result

    def leaves(self) -> list[Category]:
        return (
            [self] if self.is_leaf else [leaf for child in self.children for leaf in child.leaves()]
        )

    def defining_mask(self) -> np.ndarray:
        return (self.roles == Role.DEFINING_NEW) | (self.roles == Role.DEFINING_INHERITED)


@dataclass
class Tree:
    categories: tuple[Category, ...]
    """Every category in category order (depth first by index tuple)."""
    depth: int
    superordinate_tries: int
    """The total number of candidates drawn for the superordinates."""
    superordinate_similarity: tuple[float, float] | None
    """The smallest and largest pairwise similarity among the accepted superordinates on the
    configured scope and metric, or None when there is no bound or fewer than two superordinates."""
    warnings: tuple[str, ...]

    def __post_init__(self) -> None:
        self._by_label = {c.label: c for c in self.categories}
        self._by_indices = {c.indices: c for c in self.categories}

    def ancestor_label(self, category: Category, level: int) -> str:
        """The label of a category's ancestor at a level (the category itself at its own
        level)."""
        return self._by_indices[category.indices[:level]].label

    def __getitem__(self, label: str) -> Category:
        try:
            return self._by_label[label]
        except KeyError:
            raise KeyError(f"unknown category {label!r}") from None

    @property
    def superordinates(self) -> tuple[Category, ...]:
        return tuple(c for c in self.categories if c.level == 1)

    @property
    def leaves(self) -> tuple[Category, ...]:
        return tuple(c for c in self.categories if c.is_leaf)

    def at_level(self, level: int) -> tuple[Category, ...]:
        return tuple(c for c in self.categories if c.level == level)

    def generative_matrix(self) -> np.ndarray:
        """One row per category: the generative vector over the non-ISA features."""
        return np.stack([c.values for c in self.categories])

    def free_matrix(self) -> np.ndarray:
        return np.stack([c.free_values for c in self.categories])

    def scalar_matrix(self) -> np.ndarray:
        """One row per category: its scalar values, shape ``(categories, scalars)``."""
        return np.stack([c.scalars for c in self.categories])

    def typical_matrix(self) -> np.ndarray:
        """One row per category: its typical counts (stage d5), ``(categories, rich kinds)``."""
        return np.stack([c.typical for c in self.categories])

    def counts_matrix(self) -> np.ndarray:
        """One row per category: its gated counts (stage d5), ``(categories, rich kinds)``."""
        return np.stack([c.counts for c in self.categories])

    def isa_vector(self, category: Category) -> np.ndarray:
        """The ISA features of a category, in category order: 1 for the category and its
        ancestors, 0 otherwise."""
        on = {category.label} | {a.label for a in category.ancestors()}
        return np.array([1 if c.label in on else 0 for c in self.categories], dtype=np.uint8)

    def isa_matrix(self) -> np.ndarray:
        return np.stack([self.isa_vector(c) for c in self.categories])


# ---------------------------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------------------------


def generate_tree(config: Config, rules: RuleSet, streams: Streams) -> Tree:
    """Generate the noun categories: superordinates, roles, children, and leaves."""
    return build_tree(
        config.tree_settings(),
        rules,
        streams.superordinates,
        streams.tree,
        streams.scalars,
        streams.part_tree,
    )


def build_tree(
    settings: TreeSettings,
    rules: RuleSet,
    rng_superordinates: np.random.Generator,
    rng_tree: np.random.Generator,
    rng_scalars: np.random.Generator | None = None,
    rng_parts: np.random.Generator | None = None,
) -> Tree:
    """Generate a tree from explicit settings and streams. The world's event-type tree uses this
    with its own settings, an empty rule set over the event-type features, and the
    ``world:event_tree`` stream. ``rng_parts`` (``taxonomy:part_tree``) is needed when the
    features have rich kinds of part (stage d5)."""
    return _TreeBuilder(
        settings, rules, rng_superordinates, rng_tree, rng_scalars, rng_parts
    ).build()


def stochastic_round(x: float, rng: np.random.Generator) -> int:
    """Round up with probability equal to the fractional part, so the expectation is ``x``."""
    whole = int(np.floor(x))
    return whole + (1 if rng.random() < x - whole else 0)


class _TreeBuilder:
    def __init__(
        self,
        settings: TreeSettings,
        rules: RuleSet,
        rng_superordinates: np.random.Generator,
        rng_tree: np.random.Generator,
        rng_scalars: np.random.Generator | None,
        rng_parts: np.random.Generator | None = None,
    ) -> None:
        self.settings = settings
        self.rules = rules
        self.features = rules.features
        self.rng_superordinates = rng_superordinates
        self.rng_tree = rng_tree
        self.rng_scalars = rng_scalars
        self.rng_parts = rng_parts
        self.base_rates = self.features.base_rates
        self.n_free = len(self.base_rates)
        # the part properties (stage d5) come after the PROPERTY and PART features among the
        # free features and draw from the part stream
        self.n_base = len(self.features.base_free)
        self.n_part = self.n_free - self.n_base
        self.n_rich = len(self.features.rich_parts)
        self.rich_positions = self.features.rich_positions
        # the free-feature index of each rich kind of part, -1 for a determined one (WM.136)
        free_index = {f.label: i for i, f in enumerate(self.features.free)}
        self.rich_free_index = np.array(
            [free_index.get(f.label, -1) for f in self.features.rich_parts], dtype=np.intp
        )
        self.count_values = np.array(self.features.count_values, dtype=np.int64)
        if (self.n_part or self.n_rich) and rng_parts is None:
            raise GenerationError("the tree of a taxonomy with rich kinds of part needs rng_parts")
        self.n_scalars = 0 if settings.scalars is None else settings.scalars.count
        self.depth = settings.taxonomy.depth
        self.warnings: list[str] = []
        self.categories: list[Category] = []
        self.leaf_vectors: dict[bytes, str] = {}
        self.tries = 0
        self.similarity_range: tuple[float, float] | None = None
        bound = settings.similarity_bound
        self.scope_columns = self._scope_columns(bound.scope) if bound is not None else None

    def _scope_columns(self, scope: str) -> np.ndarray:
        """The columns the similarity bound is judged on: the free PROPERTY and PART features,
        or all PROPERTY and PART features; never the part properties (stage d5), which the
        bound's settings do not describe."""
        if scope == "free":
            return np.array([f.position for f in self.features.base_free], dtype=np.intp)
        # ``is_has`` and ``all`` are the same scope now that the taxonomy has no CAN features.
        return np.array(
            [f.position for f in self.features.features if f.gate is None], dtype=np.intp
        )

    def build(self) -> Tree:
        superordinates = self._superordinates()
        for category in superordinates:
            self._visit(category)
        return Tree(
            tuple(self.categories),
            self.depth,
            self.tries,
            self.similarity_range,
            tuple(self.warnings),
        )

    def _compute(
        self,
        free_values: np.ndarray,
        scalars: np.ndarray | None = None,
        typical: np.ndarray | None = None,
    ) -> np.ndarray:
        scalar_rows = None if scalars is None or self.n_scalars == 0 else scalars[None, :]
        count_rows = None if typical is None or self.n_rich == 0 else typical[None, :]
        return self.rules.compute(free_values[None, :], scalar_rows, count_rows)[0]

    def _counts(self, values: np.ndarray, typical: np.ndarray) -> np.ndarray:
        """A category's gated counts: the typical count where it has the part, 0 elsewhere."""
        if self.n_rich == 0:
            return np.zeros(0, dtype=np.int64)
        return typical * values[self.rich_positions].astype(np.int64)

    # Parts (stage d5) ---------------------------------------------------------------------------

    def _random_free(self, rng: np.random.Generator) -> np.ndarray:
        """Free values at the base rates: the PROPERTY and PART features from ``rng``, the part
        properties' bits from the part stream."""
        u = rng.random(self.n_base)
        if self.n_part:
            assert self.rng_parts is not None
            u = np.concatenate([u, self.rng_parts.random(self.n_part)])
        return (u < self.base_rates).astype(np.uint8)

    def _uniform_free(self, rng: np.random.Generator) -> np.ndarray:
        """One uniform draw per free feature: the base features' from ``rng``, the part
        properties' from the part stream."""
        u = rng.random(self.n_base)
        if self.n_part:
            assert self.rng_parts is not None
            u = np.concatenate([u, self.rng_parts.random(self.n_part)])
        return u

    def _typical_draw(self) -> np.ndarray:
        """A typical count for every rich kind of part, from ``parts.counts`` with equal
        weights, from the part stream."""
        if self.n_rich == 0:
            return np.zeros(0, dtype=np.int64)
        assert self.rng_parts is not None
        picks = self.rng_parts.integers(len(self.count_values), size=self.n_rich)
        return self.count_values[picks]

    def _child_typical(self, parent: Category) -> np.ndarray:
        """A child's candidate typical counts: one draw per rich kind, made when the child is
        created, so that the part stream is read in a fixed order. Whether the child keeps a
        candidate or inherits the parent's count is decided once its roles are known
        (:meth:`_settle_typical`)."""
        return self._typical_draw()

    def _trait_mask(self, category: Category) -> np.ndarray:
        """Whether each rich kind of part is a trait of the category's kind (WM.89, WM.136): its
        PART feature is defining or characteristic at this category itself. A determined rich
        kind has no role, so it is a trait of no category."""
        trait = np.zeros(self.n_rich, dtype=bool)
        for j, position in enumerate(self.rich_free_index):
            if position >= 0:
                trait[j] = category.roles[position] in (Role.DEFINING_NEW, Role.CHARACTERISTIC)
        return trait

    def _settle_typical(self, category: Category) -> None:
        """Decide the category's typical counts once its roles are assigned (WM.136): where the
        part is a trait of this category's kind, the candidate draw stands and the subcategories
        inherit it; where an ancestor's chain had the part as a trait and this category does
        not, the parent's count is inherited; elsewhere the candidate draw stands as the
        category's own. The generative vector and the counts are computed again, since a rule
        may read a count threshold."""
        if self.n_rich == 0:
            return
        trait = self._trait_mask(category)
        parent = category.parent
        if parent is None:
            category.typical_from_trait = trait
        else:
            inherit = parent.typical_from_trait & ~trait
            category.typical = np.where(inherit, parent.typical, category.typical)
            category.typical_from_trait = trait | parent.typical_from_trait
        category.values = self._compute(category.free_values, category.scalars, category.typical)
        category.counts = self._counts(category.values, category.typical)

    # Superordinates ------------------------------------------------------------------------------

    def _superordinates(self) -> list[Category]:
        rng = self.rng_superordinates
        bound = self.settings.similarity_bound
        accepted: list[Category] = []
        accepted_scope: list[np.ndarray] = []
        for index in range(1, self.settings.taxonomy.superordinates + 1):
            label = f"{self.settings.prefix}{index}"
            scalars = self._superordinate_scalars()
            typical = self._typical_draw()
            if bound is None:
                free_values = self._random_free(rng)
                values = self._compute(free_values, scalars, typical)
                self.tries += 1
            else:
                free_values, values = self._bounded_superordinate(
                    label, bound, accepted_scope, rng, scalars, typical
                )
                accepted_scope.append(values[self.scope_columns])
            accepted.append(
                Category(
                    label,
                    (index,),
                    1,
                    None,
                    free_values,
                    values,
                    scalars=scalars,
                    typical=typical,
                    counts=self._counts(values, typical),
                )
            )
        if bound is not None and len(accepted_scope) >= 2:
            sims = cross_similarity(
                np.stack(accepted_scope), np.stack(accepted_scope), bound.metric
            )
            upper = sims[np.triu_indices(len(accepted_scope), k=1)]
            self.similarity_range = (float(np.nanmin(upper)), float(np.nanmax(upper)))
        return accepted

    def _violation(
        self, scope_values: np.ndarray, accepted_scope: list[np.ndarray], bound: SimilarityBound
    ) -> tuple[float, float]:
        """The largest violation of the bound against the accepted superordinates, and the
        similarity that produced it. An undefined similarity is an infinite violation."""
        if not accepted_scope:
            return 0.0, float("nan")
        sims = cross_similarity(scope_values[None, :], np.stack(accepted_scope), bound.metric)[0]
        if np.isnan(sims).any():
            return float("inf"), float("nan")
        excess = np.zeros_like(sims)
        if bound.max is not None:
            excess = np.maximum(excess, sims - bound.max)
        if bound.min is not None:
            excess = np.maximum(excess, bound.min - sims)
        worst = int(np.argmax(excess))
        return float(excess[worst]), float(sims[worst])

    def _bounded_superordinate(
        self,
        label: str,
        bound: SimilarityBound,
        accepted_scope: list[np.ndarray],
        rng: np.random.Generator,
        scalars: np.ndarray | None = None,
        typical: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        assert self.scope_columns is not None
        closest: tuple[float, float] = (float("inf"), float("nan"))
        best_candidate: np.ndarray | None = None
        for _ in range(bound.max_tries):
            self.tries += 1
            free_values = self._random_free(rng)
            values = self._compute(free_values, scalars, typical)
            violation, similarity = self._violation(
                values[self.scope_columns], accepted_scope, bound
            )
            if violation == 0.0:
                return free_values, values
            if violation < closest[0]:
                closest = (violation, similarity)
                best_candidate = free_values
        if bound.local_search and best_candidate is not None:
            free_values, values, closest = self._local_search(
                best_candidate, closest, accepted_scope, bound, scalars, typical
            )
            if closest[0] == 0.0:
                return free_values, values
        search = " and a local search" if bound.local_search else ""
        raise GenerationError(
            f"could not place superordinate {label} within the similarity bound after "
            f"{bound.max_tries} tries{search}: the closest {bound.metric} similarity reached was "
            f"{closest[1]:.4f} against the bound [{bound.min}, {bound.max}] on the {bound.scope} "
            f"features; loosen superordinates.similarity_bound.min or max, raise max_tries, turn "
            f"on local_search, or add free features"
        )

    def _local_search(
        self,
        start: np.ndarray,
        closest: tuple[float, float],
        accepted_scope: list[np.ndarray],
        bound: SimilarityBound,
        scalars: np.ndarray | None = None,
        typical: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, tuple[float, float]]:
        """Flip one free feature at a time (a PROPERTY or PART feature, never a part property),
        always the flip that most reduces the largest violation, until the bound holds or no
        flip helps."""
        assert self.scope_columns is not None
        current = start.copy()
        current_values = self._compute(current, scalars, typical)
        current_violation = closest
        for _ in range(10 * max(self.n_base, 1)):
            if current_violation[0] == 0.0:
                break
            best: tuple[float, float] | None = None
            best_index = -1
            best_values: np.ndarray | None = None
            for i in range(self.n_base):
                candidate = current.copy()
                candidate[i] ^= 1
                values = self._compute(candidate, scalars, typical)
                violation = self._violation(values[self.scope_columns], accepted_scope, bound)
                if best is None or violation[0] < best[0]:
                    best, best_index, best_values = violation, i, values
            if best is None or best[0] >= current_violation[0]:
                break
            current[best_index] ^= 1
            current_values = best_values  # type: ignore[assignment]
            current_violation = best
        return current, current_values, current_violation

    # Roles and children ------------------------------------------------------------------------

    def _visit(self, category: Category) -> None:
        self.categories.append(category)
        rng = self.rng_tree
        level = category.level
        inheritance = self.settings.inheritance
        category.roles = self._assign_roles(category, level, rng)
        self._settle_typical(category)
        if level == self.depth:
            self._check_leaf(category, rng)
            return
        branching = self.settings.taxonomy.branching[level - 1]
        count = int(rng.integers(branching.min, branching.max + 1))
        copy_probability = inheritance.characteristic_probability[level - 1]
        children = []
        for j in range(1, count + 1):
            free_values = self._child_free_values(category, copy_probability, rng)
            scalars = self._child_scalars(category)
            typical = self._child_typical(category)
            values = self._compute(free_values, scalars, typical)
            child = Category(
                f"{category.label}.{j}",
                category.indices + (j,),
                level + 1,
                category,
                free_values,
                values,
                scalars=scalars,
                typical=typical,
                counts=self._counts(values, typical),
            )
            children.append(child)
        category.children = children
        for child in children:
            self._visit(child)

    def _assign_roles(self, category: Category, level: int, rng: np.random.Generator) -> np.ndarray:
        """The roles of the free features at a category: the PROPERTY and PART features' from
        ``rng``, and the free part properties' (stage d5) from the part stream, with the same
        proportions."""
        roles = np.full(self.n_free, Role.UNDIAGNOSTIC, dtype=np.int8)
        if category.parent is not None:
            roles[category.parent.defining_mask()] = Role.DEFINING_INHERITED
        self._draw_roles(roles, level, rng, 0, self.n_base)
        if self.n_part:
            assert self.rng_parts is not None
            self._draw_roles(roles, level, self.rng_parts, self.n_base, self.n_free)
        return roles

    def _draw_roles(
        self, roles: np.ndarray, level: int, rng: np.random.Generator, start: int, stop: int
    ) -> None:
        inheritance = self.settings.inheritance
        available = start + np.flatnonzero(roles[start:stop] == Role.UNDIAGNOSTIC)
        size = len(available)
        n_defining = stochastic_round(inheritance.proportion_defining[level - 1] * size, rng)
        n_characteristic = stochastic_round(
            inheritance.proportion_characteristic[level - 1] * size, rng
        )
        n_characteristic = min(n_characteristic, size - n_defining)
        if size and n_defining + n_characteristic:
            chosen = rng.choice(available, size=n_defining + n_characteristic, replace=False)
            roles[chosen[:n_defining]] = Role.DEFINING_NEW
            roles[chosen[n_defining:]] = Role.CHARACTERISTIC

    def _child_free_values(
        self, parent: Category, copy_probability: float, rng: np.random.Generator
    ) -> np.ndarray:
        """A child's free features from the parent's generative vector and roles. One uniform
        draw per free feature decides the flip of a characteristic feature or the value of an
        undiagnostic one (the part properties' draws from the part stream)."""
        u = self._uniform_free(rng)
        values = parent.free_values.copy()
        characteristic = parent.roles == Role.CHARACTERISTIC
        values[characteristic] ^= (u[characteristic] >= copy_probability).astype(np.uint8)
        undiagnostic = parent.roles == Role.UNDIAGNOSTIC
        values[undiagnostic] = (u[undiagnostic] < self.base_rates[undiagnostic]).astype(np.uint8)
        return values

    # Scalars ------------------------------------------------------------------------------------

    def _superordinate_scalars(self) -> np.ndarray:
        """Standard normal draws from the ``scalars`` stream, one per dimension."""
        if self.n_scalars == 0 or self.rng_scalars is None:
            return np.zeros(0)
        return self.rng_scalars.normal(size=self.n_scalars)

    def _child_scalars(self, parent: Category) -> np.ndarray:
        """The parent's values plus normal noise with the drift of the parent's level."""
        if self.n_scalars == 0 or self.rng_scalars is None or self.settings.scalars is None:
            return np.zeros(0)
        drift = self.settings.scalars.drift[parent.level - 1]
        return parent.scalars + self.rng_scalars.normal(0.0, drift, size=self.n_scalars)

    def _check_leaf(self, leaf: Category, rng: np.random.Generator) -> None:
        inheritance = self.settings.inheritance
        if not inheritance.require_distinct_leaves:
            return
        parent = leaf.parent
        for attempt in range(inheritance.distinct_max_tries + 1):
            key = leaf.values.tobytes()
            if key not in self.leaf_vectors:
                self.leaf_vectors[key] = leaf.label
                return
            if parent is None or attempt == inheritance.distinct_max_tries:
                break
            copy_probability = inheritance.characteristic_probability[parent.level - 1]
            leaf.free_values = self._child_free_values(parent, copy_probability, rng)
            leaf.values = self._compute(leaf.free_values, leaf.scalars, leaf.typical)
            leaf.counts = self._counts(leaf.values, leaf.typical)
        other = self.leaf_vectors[leaf.values.tobytes()]
        raise GenerationError(
            f"leaf {leaf.label} duplicates leaf {other} on every feature after "
            f"{inheritance.distinct_max_tries} redraws; turn off "
            f"inheritance.require_distinct_leaves, lower the defining proportions, or add free "
            f"features"
        )
