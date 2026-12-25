"""Sorts and signatures (stage d1 of ``docs/specs/WORLD_PHASE_D.md``, "Sorts and signatures").

A sort is a basic kind of individual, one level above the categories: ``entity`` and ``place`` in
phase (d). The sorts are declared once, in the ``sorts`` block of ``definition.json``, one entry
per sort in the order ``entity``, ``place``: its label (``SORT.ENTITY``, ``SORT.PLACE``), its name,
by which the signatures name it, its source (the taxonomy run that makes its individuals), its
label prefixes (what the labels of its categories, individuals, features, and scalars start
with), its comparison-class root (``ENTITY``, ``EVERYPLACE``), its generic noun (``THING``,
``SOMEPLACE``), and its capabilities: whether its individuals have fluents, whether they are
located, and the roles they may fill. Every symbol of the definition carries a ``signature``, the
list of the sorts of its arguments. Every program reads the sorts and the signatures in place of
its own checks for places (WM.77): a label's sort is read off the declared prefixes, a symbol's
arguments' sorts off its signature, and the binding spaces, the shapes of the state's matrices,
and the comparison roots follow from them. A world without places declares the entity sort
alone. The block is written after the rule-set identity and is not hashed: the signatures on the
symbols are, and the block adds nothing to them that the symbols do not already fix.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from semantic_world.world.errors import DefinitionError

ENTITY_SORT = "entity"
PLACE_SORT = "place"
SORT_LABEL_PREFIX = "SORT."
SORT_NAMES = (ENTITY_SORT, PLACE_SORT)
"""The sorts of phase (d), in the order the block declares them."""
PREFIX_KEYS = ("category", "instance", "property", "part", "scalar", "coordinate", "count")
"""What a sort's label prefixes label, in the order of the record (``coordinate`` is written for
the sorts that have coordinates: the places, since stage d4)."""
ROLE_NAMES = ("agent", "patient")
SIGNATURE_KEY = "signature"
"""The key of a symbol's signature in ``definition.json``."""
SORTS_KEY = "sorts"
"""The key of the sorts block in ``definition.json``."""


@dataclass(frozen=True)
class Sort:
    """One sort, as the ``sorts`` block declares it."""

    name: str
    label: str
    source: str
    """The taxonomy run that makes the sort's individuals, as a folder of the world run:
    ``taxonomy/`` for entities, ``places/`` for places."""
    prefixes: dict[str, str]
    """The label prefixes of the sort, by what they label (``PREFIX_KEYS``): the prefix of a
    label is its first dotted segment."""
    comparison_root: str
    """The comparison class of every individual of the sort: ``ENTITY``, ``EVERYPLACE``."""
    generic_noun: str
    """The generic noun of the sort: ``THING``, ``SOMEPLACE``."""
    fluents: bool
    """Whether the sort's individuals have fluents."""
    located: bool
    """Whether the sort's individuals are somewhere: the first argument of a location fluent."""
    roles: tuple[str, ...]
    """The roles of an event type the sort's individuals may fill."""

    def __post_init__(self) -> None:
        if not self.label.startswith(SORT_LABEL_PREFIX):
            raise DefinitionError(f"the sort {self.name} has the label {self.label!r}")
        for key in self.prefixes:
            if key not in PREFIX_KEYS:
                raise DefinitionError(f"the sort {self.name} has a prefix for {key!r}")
        for role in self.roles:
            if role not in ROLE_NAMES:
                raise DefinitionError(f"the sort {self.name} may fill the role {role!r}")

    @property
    def category_prefix(self) -> str:
        return self.prefixes["category"]

    @property
    def instance_prefix(self) -> str:
        return self.prefixes["instance"]

    def record(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "name": self.name,
            "source": self.source,
            "prefixes": dict(self.prefixes),
            "comparison_root": self.comparison_root,
            "generic_noun": self.generic_noun,
            "capabilities": {
                "fluents": self.fluents,
                "located": self.located,
                "roles": list(self.roles),
            },
        }

    @classmethod
    def from_record(cls, data: Mapping[str, Any]) -> Sort:
        try:
            capabilities = data["capabilities"]
            return cls(
                str(data["name"]),
                str(data["label"]),
                str(data["source"]),
                {str(k): str(v) for k, v in data["prefixes"].items()},
                str(data["comparison_root"]),
                str(data["generic_noun"]),
                bool(capabilities["fluents"]),
                bool(capabilities["located"]),
                tuple(str(r) for r in capabilities["roles"]),
            )
        except (KeyError, TypeError, AttributeError) as error:
            raise DefinitionError(f"a sort of the sorts block is malformed: {error!r}") from None


ENTITY = Sort(
    ENTITY_SORT,
    "SORT.ENTITY",
    "taxonomy/",
    {
        "category": "CATEGORY",
        "instance": "INSTANCE",
        "property": "PROPERTY",
        "part": "PART",
        "scalar": "SCALARDIM",
    },
    "ENTITY",
    "THING",
    fluents=True,
    located=True,
    roles=("agent", "patient"),
)
"""The entity sort: the taxonomy's categories, instances, features, and scalars."""

PLACE = Sort(
    PLACE_SORT,
    "SORT.PLACE",
    "places/",
    {
        "category": "PLACECATEGORY",
        "instance": "PLACE",
        "property": "PLACEPROPERTY",
        "part": "PLACEPART",
        "scalar": "PLACESCALARDIM",
        "coordinate": "PLACECOORDINATE",
    },
    "EVERYPLACE",
    "SOMEPLACE",
    fluents=False,
    located=False,
    roles=("patient",),
)
"""The place sort (``WORLD_PHASE_C.md``): the place taxonomy's categories, places, place
features, and place scalars; a place has no fluent, is nowhere, and is the patient of a place
event type alone."""

KNOWN_SORTS = {ENTITY_SORT: ENTITY, PLACE_SORT: PLACE}


@dataclass(frozen=True)
class Sorts:
    """The sorts of a world, as its ``sorts`` block declares them."""

    sorts: tuple[Sort, ...]

    def __post_init__(self) -> None:
        names = [s.name for s in self.sorts]
        if not names or names[0] != ENTITY_SORT:
            raise DefinitionError("the sorts block declares the entity sort first")
        if len(set(names)) != len(names):
            raise DefinitionError("the sorts block declares a sort twice")
        for name in names:
            if name not in SORT_NAMES:
                raise DefinitionError(f"the sorts block declares the unknown sort {name!r}")
        if names != [n for n in SORT_NAMES if n in names]:
            raise DefinitionError(
                f"the sorts block declares the sorts in the order {names}; the order is "
                f"{list(SORT_NAMES)}"
            )
        by_prefix: dict[str, str] = {}
        for sort in self.sorts:
            for prefix in sort.prefixes.values():
                if prefix in by_prefix:
                    raise DefinitionError(
                        f"the prefix {prefix} belongs to the sorts {by_prefix[prefix]} and "
                        f"{sort.name}"
                    )
                by_prefix[prefix] = sort.name
        object.__setattr__(self, "_by_name", {s.name: s for s in self.sorts})
        object.__setattr__(self, "_by_prefix", by_prefix)
        object.__setattr__(self, "_by_root", {s.comparison_root: s.name for s in self.sorts})
        object.__setattr__(self, "_by_generic", {s.generic_noun: s.name for s in self.sorts})

    def __iter__(self) -> Iterator[Sort]:
        return iter(self.sorts)

    def __len__(self) -> int:
        return len(self.sorts)

    def __contains__(self, name: object) -> bool:
        return name in self._by_name  # type: ignore[attr-defined]

    def __getitem__(self, name: str) -> Sort:
        try:
            return self._by_name[name]  # type: ignore[attr-defined]
        except KeyError:
            raise DefinitionError(f"{name!r} is not a sort of the definition") from None

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(s.name for s in self.sorts)

    def sort_of_label(self, label: str) -> str | None:
        """The sort whose declared prefix a label starts with (its first dotted segment:
        ``PLACE.1.2`` is a place, ``PLACEPROPERTY.3`` a place feature, ``SCALARDIM.1.HIGH`` an
        entity pole), or whose comparison root the label is; None for any other label."""
        found = self._by_root.get(label)  # type: ignore[attr-defined]
        if found is not None:
            return found
        return self._by_prefix.get(label.partition(".")[0])  # type: ignore[attr-defined]

    def instance_sort(self, label: str) -> str | None:
        """The sort whose declared instance prefix a label carries (``INSTANCE.1.2.3`` an
        entity, ``PLACE.1.2`` a place), or None."""
        prefix, dot, _ = label.partition(".")
        if not dot:
            return None
        for sort in self.sorts:
            if sort.instance_prefix == prefix:
                return sort.name
        return None

    def category_sort(self, label: str) -> str | None:
        """The sort whose declared category prefix a label carries (``CATEGORY.1`` of
        entities, ``PLACECATEGORY.1`` of places), or None."""
        prefix, dot, _ = label.partition(".")
        if not dot:
            return None
        for sort in self.sorts:
            if sort.category_prefix == prefix:
                return sort.name
        return None

    def sort_of_generic_noun(self, noun: str) -> str | None:
        """The sort whose generic noun a label is (``THING``, ``SOMEPLACE``), or None."""
        return self._by_generic.get(noun)  # type: ignore[attr-defined]

    def is_generic_noun(self, label: str) -> bool:
        return label in self._by_generic  # type: ignore[attr-defined]

    def is_comparison_root(self, label: str) -> bool:
        return label in self._by_root  # type: ignore[attr-defined]

    def sort_of_prefix(self, prefix: str) -> str | None:
        return self._by_prefix.get(prefix)  # type: ignore[attr-defined]

    def with_roles(self, role: str) -> tuple[str, ...]:
        """The sorts whose individuals may fill a role."""
        return tuple(s.name for s in self.sorts if role in s.roles)

    def check_signature(
        self, label: str, signature: Any, arity: int | None = None
    ) -> tuple[str, ...]:
        """A symbol's signature as the record writes it, checked: a list of declared sort
        names, of the symbol's arity when given."""
        if not isinstance(signature, (list, tuple)) or not all(
            isinstance(s, str) for s in signature
        ):
            raise DefinitionError(f"the symbol {label} has no signature: a list of sort names")
        for name in signature:
            if name not in self:
                raise DefinitionError(
                    f"the signature of {label} names the sort {name!r}, which the sorts block "
                    f"does not declare"
                )
        if arity is not None and len(signature) != arity:
            raise DefinitionError(
                f"the symbol {label} has arity {arity} and a signature of {len(signature)} sorts"
            )
        return tuple(signature)

    def record(self) -> list[dict[str, Any]]:
        return [s.record() for s in self.sorts]

    @classmethod
    def from_record(cls, data: Any) -> Sorts:
        if not isinstance(data, Sequence) or isinstance(data, str):
            raise DefinitionError("the sorts block is a list of sorts")
        sorts = tuple(Sort.from_record(entry) for entry in data)
        for sort in sorts:
            known = KNOWN_SORTS.get(sort.name)
            if known is not None and sort != known and sort != with_counts(known):
                raise DefinitionError(
                    f"the sort {sort.name} is declared otherwise than the world package defines "
                    f"it: {sort.record()} against {known.record()}"
                )
        return cls(sorts)


COUNT_PREFIX = "COUNT"
"""The prefix of the counts of parts, ``COUNT.PART.<n>`` (stage d5); the entity sort declares it
only in a world whose taxonomy has rich kinds of part, so that every other world's sorts block
is the one before."""


def with_counts(sort: Sort) -> Sort:
    """The sort with the ``count`` prefix declared (stage d5): the entity sort of a world whose
    taxonomy has rich kinds of part."""
    return dataclasses.replace(sort, prefixes={**sort.prefixes, "count": COUNT_PREFIX})


def world_sorts(places: bool, counts: bool = False) -> Sorts:
    """The sorts of a generated world: the entity sort, and the place sort when the world has
    places. With ``counts`` (stage d5) the entity sort declares the ``count`` prefix too."""
    entity = with_counts(ENTITY) if counts else ENTITY
    return Sorts((entity, PLACE) if places else (entity,))


def signature(*sorts: str) -> list[str]:
    """A signature as a symbol record writes it."""
    return list(sorts)


__all__ = [
    "COUNT_PREFIX",
    "with_counts",
    "ENTITY",
    "ENTITY_SORT",
    "PLACE",
    "PLACE_SORT",
    "PREFIX_KEYS",
    "SIGNATURE_KEY",
    "SORTS_KEY",
    "SORT_NAMES",
    "Sort",
    "Sorts",
    "signature",
    "world_sorts",
]
