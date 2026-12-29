"""Links between pair fluents (stage d3a of ``docs/specs/WORLD_PHASE_D.md``, "Links between
pair fluents", Jon's ruling WM.82).

A link ``LINK.<n>`` relates two pair symbols of the signature ``(entity, entity)``:

- an **inclusion** ``A ⊆ B``: ``A(x, y)`` holds only when ``B(x, y)`` holds, where ``A`` is a
  base pair fluent between entities and ``B`` a base pair fluent between entities or a computed
  fact of the same signature;
- an **exclusion** ``A ∩ B = ∅`` between two base pair fluents between entities: never both
  ``A(x, y)`` and ``B(x, y)``;
- a **scope**: the inclusion of a pair fluent between entities in ``SAME`` on a location fluent:
  the pair holds only between entities at the same place.

Every link is kept as the profiles are (WM.46): the generator compiles it into the event types,
and the runtime checks it after every step. An add of ``A(x, y)`` gains the precondition literal
``B(x, y)`` (inclusion; ``SAME.PAIRFL.loc(x, y)`` for a scope, with the origin ``scope``) or
``NOT B(x, y)`` (exclusion, and the same for an add of ``B``), over every ordered pair the add
writes (both directions of a symmetric pair fluent). An effect that ends ``B(x, y)`` gains the
effect that ends ``A(x, y)`` (inclusion in a base pair fluent). When ``B`` is computed (a scope,
or an inclusion in a computed fact), the events that write what ``B`` reads gain an **automatic
ending**: an effect of a new kind that ends every pair of the role's individual on ``A``, as
first and as second argument, whose ``B`` no longer holds after the step's named effects. A move
carries one for every scope on its location fluent. The ending writes the individual's row and
column of ``A`` (and of every pair fluent included in ``A``), so the event interferes with every
event that reads or writes them.

The initial pairs obey the links: a scoped pair is drawn only between entities at the same
initial place, an included pair only where the including pair holds, and an excluded pair never
where the other holds; the linked pair fluents are drawn again, in dependency order, from the
part ``world:links:initial_pairs``, and the unlinked ones keep their draws from
``world:pair_initial``. The links themselves are drawn from ``world:links``, a stream created
after every existing stream: with ``pair_fluents.links`` at its zero defaults nothing is drawn,
and the world is byte-identical to the world before the stage.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from semantic_world.taxonomy.config import ConfigError
from semantic_world.taxonomy.rules import MAX_TRIES
from semantic_world.world.computed import (
    PARTNER_RELATED_TO,
    PARTNERS_RELATED,
    SAME_PREFIX,
    ComputedFact,
    same_label,
)
from semantic_world.world.dynamics import (
    COMPUTED_PARTNERS,
    COMPUTED_VIA,
    LINK_ORIGIN,
    PAIR_KIND,
    PAIR_SAME,
    SCOPE_ORIGIN,
    AnyLiteral,
    Effect,
    PairLiteral,
)
from semantic_world.world.errors import WorldError
from semantic_world.world.pair_fluents import PairFluent, PairFluents, is_pair_label
from semantic_world.world.sorts import ENTITY_SORT, SIGNATURE_KEY

LINK_PREFIX = "LINK"
LINK_KIND = "link"
"""The kind of a link's symbol in ``definition.json``."""
INCLUSION = "inclusion"
EXCLUSION = "exclusion"
SCOPE = "scope"
LINK_KINDS = (INCLUSION, EXCLUSION, SCOPE)
LINKS_STREAM = "links"
INITIAL_PAIRS_PART = "initial_pairs"
"""The part of ``world:links`` the linked pair fluents' initial pairs are drawn from."""


def link_label(index: int) -> str:
    return f"{LINK_PREFIX}.{index}"


def is_link_label(label: str) -> bool:
    prefix, _, number = label.partition(".")
    return prefix == LINK_PREFIX and number.isdigit()


@dataclass(frozen=True)
class Link:
    """One link. ``first`` is ``A``, a base pair fluent between entities; ``second`` is ``B``: a
    base pair fluent between entities (an exclusion, or an inclusion in a base pair fluent),
    the label of a computed fact of the signature ``(entity, entity)`` (an inclusion in a
    computed fact), or ``SAME.PAIRFL.<loc>`` on a location fluent (a scope)."""

    label: str
    kind: str
    first: str
    second: str

    def __post_init__(self) -> None:
        if not is_link_label(self.label):
            raise WorldError(f"{self.label} is not a link label {LINK_PREFIX}.<n>")
        if self.kind not in LINK_KINDS:
            raise WorldError(f"{self.label}: unknown kind of link {self.kind!r}")
        if self.first == self.second:
            raise WorldError(f"{self.label} links {self.first} with itself")
        if not is_pair_label(self.first):
            raise WorldError(f"{self.label}: the first symbol {self.first} is not a pair fluent")
        if self.kind == EXCLUSION and not is_pair_label(self.second):
            raise WorldError(
                f"{self.label}: an exclusion is between two base pair fluents, not {self.second}"
            )
        if self.kind == SCOPE and not self.second.startswith(SAME_PREFIX):
            raise WorldError(
                f"{self.label}: a scope is an inclusion in SAME on a location fluent, not in "
                f"{self.second}"
            )

    @property
    def index(self) -> int:
        return int(self.label.split(".")[1])

    @property
    def inclusion(self) -> bool:
        """An inclusion, a scope included."""
        return self.kind != EXCLUSION

    @property
    def computed(self) -> bool:
        """Whether ``B`` is a computed fact (every scope's is)."""
        return not is_pair_label(self.second)

    @property
    def location(self) -> str | None:
        """The location fluent of a scope, or None."""
        if self.kind != SCOPE:
            return None
        return self.second[len(SAME_PREFIX) :]

    @property
    def origin(self) -> str:
        """The origin of what the link compiles: ``scope`` for a scope, ``link`` otherwise."""
        return SCOPE_ORIGIN if self.kind == SCOPE else LINK_ORIGIN

    @property
    def fluents(self) -> tuple[str, ...]:
        """The base pair fluents the link constrains: ``A`` of an inclusion or a scope, both of
        an exclusion."""
        return (self.first, self.second) if self.kind == EXCLUSION else (self.first,)

    def other(self, fluent: str) -> str:
        """The other side of an exclusion."""
        return self.second if fluent == self.first else self.first

    @property
    def text(self) -> str:
        if self.kind == EXCLUSION:
            return f"{self.first} DISJOINT {self.second}"
        if self.kind == SCOPE:
            return f"{self.first} WITHIN {self.second}"
        return f"{self.first} SUBSET {self.second}"

    def symbol_record(self) -> dict[str, Any]:
        """The symbol of ``definition.json``, hashed into the rule-set identity: a link is
        neither a fluent nor derived, and its arguments are the two entities of a pair."""
        return {
            "label": self.label,
            "kind": LINK_KIND,
            "derived": False,
            "fluent": False,
            "arity": 2,
            SIGNATURE_KEY: [ENTITY_SORT, ENTITY_SORT],
            "link": self.kind,
            "first": self.first,
            "second": self.second,
        }

    @classmethod
    def from_record(cls, data: Mapping[str, Any]) -> Link:
        return cls(str(data["label"]), str(data["link"]), str(data["first"]), str(data["second"]))


class Links(Sequence[Link]):
    """The links of a world, in label order, with the questions the generator and the runtime
    ask of them."""

    def __init__(self, links: Iterable[Link] = ()) -> None:
        self._links = tuple(links)
        self._by_label = {link.label: link for link in self._links}

    def __len__(self) -> int:
        return len(self._links)

    def __getitem__(self, item):  # type: ignore[override]
        if isinstance(item, str):
            return self._by_label[item]
        return self._links[item]

    def __iter__(self):
        return iter(self._links)

    def __contains__(self, item: object) -> bool:
        return item in self._by_label

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Links) and self._links == other._links

    def __hash__(self) -> int:
        return hash(self._links)

    def __repr__(self) -> str:
        return f"Links({list(self._links)!r})"

    @property
    def labels(self) -> tuple[str, ...]:
        return tuple(link.label for link in self._links)

    def of_fluent(self, fluent: str) -> list[Link]:
        """The links an add on the pair fluent must respect: those it is ``A`` of, and the
        exclusions it is either side of."""
        return [link for link in self._links if fluent in link.fluents]

    def including(self, fluent: str) -> list[Link]:
        """The inclusions whose ``B`` is the base pair fluent."""
        return [
            link
            for link in self._links
            if link.kind == INCLUSION and not link.computed and link.second == fluent
        ]

    def included_in(self, fluent: str) -> list[str]:
        """The base pair fluents included, transitively, in the pair fluent, in link order,
        the pair fluent itself left out."""
        found: list[str] = []
        queue = [fluent]
        while queue:
            current = queue.pop(0)
            for link in self.including(current):
                if link.first not in found and link.first != fluent:
                    found.append(link.first)
                    queue.append(link.first)
        return found

    def scopes_on(self, location: str) -> list[Link]:
        return [link for link in self._links if link.kind == SCOPE and link.location == location]

    @property
    def computed_inclusions(self) -> list[Link]:
        """The scopes and the inclusions in a computed fact: the links an automatic ending
        keeps."""
        return [link for link in self._links if link.inclusion and link.computed]

    @property
    def exclusions(self) -> list[Link]:
        return [link for link in self._links if link.kind == EXCLUSION]

    def reads(self, link: Link, facts: Mapping[str, ComputedFact]) -> str:
        """The base pair fluent ``B`` reads: ``B`` itself when base, the location fluent of a
        scope, the computed fact's pair fluent otherwise."""
        if not link.computed:
            return link.second
        if link.kind == SCOPE:
            assert link.location is not None
            return link.location
        return facts[link.second].pair_fluent

    def symbol_records(self) -> list[dict[str, Any]]:
        return [link.symbol_record() for link in self._links]

    def record(self) -> list[dict[str, Any]]:
        """The ``links`` block of ``world_stats.yaml``."""
        return [
            {"label": link.label, "kind": link.kind, "first": link.first, "second": link.second}
            for link in self._links
        ]


EMPTY = Links()


# ---------------------------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------------------------


def check_links(
    links: Links, pair_fluents: Mapping[str, PairFluent], facts: Mapping[str, ComputedFact]
) -> None:
    """The structural rules of a set of links, raising :class:`WorldError` naming the link:
    the labels are ``LINK.1`` to ``LINK.<n>`` in order; ``A`` is a pair fluent between entities;
    ``B`` is a pair fluent between entities (an exclusion), a pair fluent between entities or a
    declared computed fact of the signature ``(entity, entity)`` (an inclusion), or ``SAME`` on a
    location fluent (a scope); a symmetric ``A`` is never included in an asymmetric ``B``, which
    could never hold; a computed ``B`` never reads ``A``; no link is given twice; the inclusions
    are acyclic; and no base pair fluent is included (itself counted) in both sides of an
    exclusion, which could never hold."""
    expected = [link_label(i) for i in range(1, len(links) + 1)]
    if list(links.labels) != expected:
        raise WorldError(
            f"the links are {', '.join(links.labels) or 'none'}, not {LINK_PREFIX}.1 to "
            f"{LINK_PREFIX}.{len(links)} in order"
        )
    seen: set[tuple] = set()
    for link in links:
        first = pair_fluents.get(link.first)
        if first is None or first.location:
            raise WorldError(
                f"{link.label}: {link.first} is not a pair fluent between entities of the world"
            )
        if link.kind == EXCLUSION:
            second = pair_fluents.get(link.second)
            if second is None or second.location:
                raise WorldError(
                    f"{link.label}: {link.second} is not a pair fluent between entities of the "
                    f"world"
                )
            key: tuple = (EXCLUSION, frozenset((link.first, link.second)))
        elif link.kind == SCOPE:
            location = pair_fluents.get(link.location or "")
            if location is None or not location.location:
                raise WorldError(
                    f"{link.label}: {link.second} is not SAME on a location fluent of the world"
                )
            key = (INCLUSION, link.first, link.second)
        elif not link.computed:
            second = pair_fluents.get(link.second)
            if second is None or second.location:
                raise WorldError(
                    f"{link.label}: {link.second} is not a pair fluent between entities of the "
                    f"world"
                )
            if first.symmetric and second.asymmetric:
                raise WorldError(
                    f"{link.label}: the symmetric pair fluent {link.first} can never be included "
                    f"in the asymmetric pair fluent {link.second}"
                )
            key = (INCLUSION, link.first, link.second)
        else:
            fact = facts.get(link.second)
            if fact is None:
                raise WorldError(
                    f"{link.label}: {link.second} is not a declared computed fact of the world"
                )
            if tuple(fact.signature) != (ENTITY_SORT, ENTITY_SORT):
                raise WorldError(
                    f"{link.label}: {link.second} has the signature {list(fact.signature)}, not "
                    f"[{ENTITY_SORT}, {ENTITY_SORT}]"
                )
            if fact.pair_fluent == link.first:
                raise WorldError(
                    f"{link.label}: {link.second} reads {link.first}, which it would include"
                )
            if fact.same and pair_fluents[fact.pair_fluent].location:
                raise WorldError(
                    f"{link.label}: an inclusion in {link.second} is a scope; say kind scope"
                )
            if first.symmetric and fact.symmetry == "asymmetric":
                raise WorldError(
                    f"{link.label}: the symmetric pair fluent {link.first} can never be included "
                    f"in the asymmetric fact {link.second}"
                )
            key = (INCLUSION, link.first, link.second)
        if key in seen:
            raise WorldError(f"{link.label} repeats an earlier link ({link.text})")
        seen.add(key)
    for link in links:
        if (
            link.kind == INCLUSION
            and not link.computed
            and link.first in links.included_in(link.second)
            and link.second in links.included_in(link.first)
        ):
            raise WorldError(f"{link.label}: the inclusions form a cycle through {link.text}")
    for link in links.exclusions:
        shared = (set(links.included_in(link.first)) | {link.first}) & (
            set(links.included_in(link.second)) | {link.second}
        )
        if shared:
            fluent = sorted(shared, key=lambda f: int(f.split(".")[1]))[0]
            raise WorldError(
                f"{link.label}: {fluent} is included in both sides of the exclusion {link.text}, "
                f"so it could never hold"
            )


def links_from_symbols(symbols: Iterable[Mapping[str, Any]]) -> Links:
    """The links of a definition record's symbol table, in table order."""
    return Links(Link.from_record(s) for s in symbols if s.get("kind") == LINK_KIND)


# ---------------------------------------------------------------------------------------------
# Compiled literals and effects
# ---------------------------------------------------------------------------------------------


def _written_pairs(effect: Effect, fluent: PairFluent) -> list[tuple[str, str]]:
    """The ordered pairs of roles a pair effect writes: the pair, and its reverse for a
    symmetric pair fluent."""
    assert effect.second is not None
    pairs = [(effect.role, effect.second)]
    if fluent.symmetric:
        pairs.append((effect.second, effect.role))
    return pairs


def computed_literal_of(
    fact: ComputedFact, first: str, second: str, value: bool, origin: str
) -> PairLiteral:
    """The literal of a two-argument computed fact over two roles: ``SAME`` keeps its phase
    (c) kind and names no fact; ``PARTNERS`` and ``VIA`` name theirs (stage d2)."""
    if fact.same:
        return PairLiteral(PAIR_SAME, fact.pair_fluent, first, second, value, origin)
    if fact.form == PARTNERS_RELATED:
        kind = COMPUTED_PARTNERS
    elif fact.form == PARTNER_RELATED_TO:
        kind = COMPUTED_VIA
    else:
        raise WorldError(f"{fact.label} is not a two-argument fact over entities")
    return PairLiteral(kind, fact.pair_fluent, first, second, value, origin, fact.label)


def link_literals(
    effect: Effect,
    fluent: PairFluent,
    links: Links,
    facts: Mapping[str, ComputedFact] | None = None,
) -> list[PairLiteral]:
    """The compiled literals the links add to an add on a pair fluent between entities, in
    link order: ``B(u, v)`` for an inclusion in a base pair fluent, the fact's literal for an
    inclusion in a computed fact, ``SAME.PAIRFL.loc(u, v)`` for a scope (origin ``scope``), and
    ``NOT B(u, v)`` for an exclusion (origin ``link``), over every ordered pair the add writes.
    None for a delete, an ending, or a location fluent."""
    if not effect.pair or not effect.value or fluent.location or not links:
        return []
    pairs = _written_pairs(effect, fluent)
    found: list[PairLiteral] = []
    for link in links.of_fluent(fluent.label):
        if link.kind == EXCLUSION:
            other = link.other(fluent.label)
            for u, v in pairs:
                found.append(PairLiteral(PAIR_KIND, other, u, v, False, LINK_ORIGIN))
        elif link.kind == SCOPE:
            assert link.location is not None and effect.second is not None
            found.append(
                PairLiteral(
                    PAIR_SAME, link.location, effect.role, effect.second, True, SCOPE_ORIGIN
                )
            )
        elif not link.computed:
            for u, v in pairs:
                found.append(PairLiteral(PAIR_KIND, link.second, u, v, True, LINK_ORIGIN))
        else:
            if facts is None or link.second not in facts:
                raise WorldError(
                    f"{link.label} includes {link.first} in the unknown fact {link.second}"
                )
            for u, v in pairs:
                found.append(computed_literal_of(facts[link.second], u, v, True, LINK_ORIGIN))
    return found


def link_effects(
    effects: Sequence[Effect],
    precondition: Sequence[AnyLiteral],
    pair_fluents: PairFluents,
    links: Links,
) -> list[Effect]:
    """The compiled effects the inclusions add to an event type (WM.82): for every delete of
    ``B(u, v)``, named or compiled, the delete of ``A(u, v)`` for every base pair fluent ``A``
    directly included in ``B``, over every ordered pair the delete removes, with the same
    condition and the origin ``link``, in effect order and then link order; none where the event
    type already writes the pair or its precondition requires the pair's absence (nothing to
    end)."""
    if not links:
        return []
    from semantic_world.world.event_types import pair_effect_key, pair_literal_key

    present = {pair_effect_key(e, pair_fluents[e.fluent]) for e in effects if e.pair}
    absent = {
        pair_literal_key(lit, pair_fluents[lit.pair_fluent])
        for lit in precondition
        if isinstance(lit, PairLiteral) and lit.kind == PAIR_KIND and not lit.value
    }
    found: list[Effect] = []
    queue = [e for e in effects if e.pair and not e.value]
    while queue:
        effect = queue.pop(0)
        b = pair_fluents[effect.fluent]
        for link in links.including(b.label):
            a = pair_fluents[link.first]
            for u, v in _written_pairs(effect, b):
                new = Effect(u, a.label, False, effect.condition, v, False, LINK_ORIGIN, link.label)
                key = pair_effect_key(new, a)
                if key in present or key in absent:
                    continue
                present.add(key)
                found.append(new)
                queue.append(new)
    return found


def ending_effects(
    effects: Sequence[Effect],
    links: Links,
    facts: Mapping[str, ComputedFact],
    role_sorts: Mapping[str, str],
) -> list[Effect]:
    """The automatic endings an event type's effects compile (WM.82): for every scope or
    inclusion in a computed fact whose ``B`` reads a pair fluent the event type writes, an
    ending of ``A`` for each entity role of the writing effect (a move: the agent), once per
    link and role, in link order; none the event type already carries."""
    if not links.computed_inclusions:
        return []
    carried = {(e.link, e.role) for e in effects if e.ending}
    found: list[Effect] = []
    for link in links.computed_inclusions:
        read = links.reads(link, facts)
        for effect in effects:
            if effect.ending or not effect.pair or effect.fluent != read:
                continue
            for role in effect.roles:
                if role_sorts.get(role) != ENTITY_SORT or (link.label, role) in carried:
                    continue
                carried.add((link.label, role))
                found.append(
                    Effect(role, link.first, False, (), None, True, link.origin, link.label)
                )
    return found


# ---------------------------------------------------------------------------------------------
# Evaluation over matrices (the initial pairs and the runtime's checks)
# ---------------------------------------------------------------------------------------------


def same_matrix(matrix: np.ndarray) -> np.ndarray:
    """``SAME`` over a pair fluent's matrix: ``(x, y)`` when the rows of ``x`` and ``y`` share a
    column (on a location fluent, when the two are at the same place)."""
    held = np.asarray(matrix, dtype=np.int64)
    return (held @ held.T) > 0


def fact_matrix(fact: ComputedFact, matrix: np.ndarray, relation: np.ndarray | None) -> np.ndarray:
    """A two-argument computed fact over entities as a Boolean matrix, from the matrix of the
    pair fluent it reads and the relation's matrix over the partners' sort (None for ``SAME``):
    ``SAME`` by the shared column; ``PARTNERS.R`` when some partner of ``x`` stands in ``R`` to
    some partner of ``y``; ``VIA.R`` when some partner in the row of ``x`` (``VIAOF``: its
    column) stands in ``R`` to ``y``."""
    if fact.same:
        return same_matrix(matrix)
    assert relation is not None
    read = np.asarray(matrix if fact.forward else matrix.T, dtype=np.int64)
    related = (
        read @ np.asarray(relation, dtype=np.int64)
    ) > 0  # (x, z2): a partner of x in R to z2
    if fact.form == PARTNERS_RELATED:
        return (related.astype(np.int64) @ read.T) > 0
    if fact.form == PARTNER_RELATED_TO:
        return related
    raise WorldError(f"{fact.label} is not a two-argument fact over entities")


def link_matrix(
    link: Link,
    matrices: Mapping[str, np.ndarray],
    facts: Mapping[str, ComputedFact],
    relations: Mapping[str, np.ndarray],
) -> np.ndarray:
    """``B`` over every ordered pair of entities, from the pair fluents' matrices by label, the
    declared facts, and the relations' matrices by label."""
    if not link.computed:
        return np.asarray(matrices[link.second], dtype=bool)
    if link.kind == SCOPE:
        assert link.location is not None
        return same_matrix(matrices[link.location])
    fact = facts[link.second]
    return fact_matrix(fact, matrices[fact.pair_fluent], relations.get(fact.relation or ""))


def link_violations(
    links: Links,
    matrices: Mapping[str, np.ndarray],
    facts: Mapping[str, ComputedFact],
    relations: Mapping[str, np.ndarray],
    only: Iterable[str] | None = None,
) -> list[tuple[Link, np.ndarray]]:
    """Every link that does not hold, with the matrix of the pairs that break it: an included
    pair without its including pair, or a pair of both sides of an exclusion. With ``only``
    (labels of the pair fluents a step wrote), the links no written pair fluent touches are
    skipped: they held before the step and hold after."""
    written = None if only is None else set(only)
    found: list[tuple[Link, np.ndarray]] = []
    for link in links:
        touched = {link.first, links.reads(link, facts)}
        if written is not None and not touched & written:
            continue
        a = np.asarray(matrices[link.first], dtype=bool)
        b = link_matrix(link, matrices, facts, relations)
        bad = (a & b) if link.kind == EXCLUSION else (a & ~b)
        if bad.any():
            found.append((link, bad))
    return found


def allowed_matrix(
    fluent: str,
    links: Links,
    matrices: Mapping[str, np.ndarray],
    facts: Mapping[str, ComputedFact],
    relations: Mapping[str, np.ndarray],
    drawn: Iterable[str],
) -> np.ndarray | None:
    """The ordered pairs an initial pair of the pair fluent may take under the links, or None
    when nothing constrains it: where every including ``B`` holds, and where no excluded pair
    fluent already drawn (``drawn``) holds. An exclusion constrains the side drawn second."""
    drawn = set(drawn)
    allowed: np.ndarray | None = None
    for link in links.of_fluent(fluent):
        if link.kind == EXCLUSION:
            other = link.other(fluent)
            if other not in drawn:
                continue
            mask = ~np.asarray(matrices[other], dtype=bool)
        else:
            mask = link_matrix(link, matrices, facts, relations)
        allowed = mask if allowed is None else allowed & mask
    return allowed


def dependency_order(fluents: Sequence[PairFluent], links: Links) -> list[str]:
    """The pair fluents between entities whose initial pairs the links constrain, in the order
    they are drawn: a pair fluent after every pair fluent it is included in (the inclusions are
    acyclic), ties by label."""
    constrained = [f.label for f in fluents if not f.location and links.of_fluent(f.label)]
    order: list[str] = []
    remaining = list(constrained)
    while remaining:
        progressed = False
        for label in list(remaining):
            parents = [
                link.second
                for link in links.of_fluent(label)
                if link.kind == INCLUSION and not link.computed
            ]
            if all(p not in remaining for p in parents):
                order.append(label)
                remaining.remove(label)
                progressed = True
        if not progressed:  # a cycle: refused by check_links, so never reached
            raise WorldError(f"the inclusions among {', '.join(remaining)} form a cycle")
    return order


def constrain_initial_pairs(
    pair_fluents: PairFluents,
    links: Links,
    facts: Mapping[str, ComputedFact],
    relations: Mapping[str, np.ndarray],
    rng: np.random.Generator,
) -> PairFluents:
    """The pair fluents with the initial pairs of every linked pair fluent between entities drawn
    again from ``rng`` (the part ``world:links:initial_pairs``) under the links, in dependency
    order, by the procedure of the initial pairs over the allowed pairs alone; every other pair
    fluent keeps its initial pairs. Without links nothing is drawn."""
    if not links:
        return pair_fluents
    fluents = list(pair_fluents)
    matrices = {f.label: m for f, m in zip(fluents, pair_fluents.initial_pairs, strict=True)}
    matrices.update(draw_pairs_under_links(fluents, matrices, links, facts, relations, rng))
    initial = tuple(matrices[f.label] for f in fluents)
    broken = link_violations(links, matrices, facts, relations)
    if broken:
        link, bad = broken[0]
        x, y = (int(i) for i in np.argwhere(bad)[0])
        raise WorldError(
            f"the initial pairs break {link.label} ({link.text}) at the pair ({x}, {y})"
        )
    return PairFluents(tuple(fluents), initial)


def draw_pairs_under_links(
    fluents: Sequence[PairFluent],
    matrices: Mapping[str, np.ndarray],
    links: Links,
    facts: Mapping[str, ComputedFact],
    relations: Mapping[str, np.ndarray],
    rng: np.random.Generator,
    rows: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """The matrices of the linked pair fluents between entities drawn from ``rng`` under the
    links, in dependency order, by the procedure of the initial pairs over the allowed pairs
    alone (``allowed_matrix``, read off the matrices drawn so far and the unlinked ones given);
    with ``rows`` (an episode's participants, in entity order) the pairs among those entities
    alone, every other pair absent. Each drawn matrix keeps its profile."""
    from semantic_world.world.pair_fluents import draw_initial_pairs, profile_violations

    by_label = {f.label: f for f in fluents}
    current = dict(matrices)
    found: dict[str, np.ndarray] = {}
    drawn: list[str] = []
    n = next(iter(current.values())).shape[0] if current else 0
    for label in dependency_order(fluents, links):
        fluent = by_label[label]
        allowed = allowed_matrix(label, links, current, facts, relations, drawn)
        if rows is None:
            matrix = draw_initial_pairs(fluent, n, rng, allowed)
        else:
            local = draw_initial_pairs(
                fluent, rows.size, rng, None if allowed is None else allowed[np.ix_(rows, rows)]
            )
            matrix = np.zeros((n, n), dtype=bool)
            matrix[np.ix_(rows, rows)] = local
        violations = profile_violations(fluent, matrix)
        if violations:
            raise WorldError(f"the initial pairs break a profile: {violations[0]}")
        current[label] = found[label] = matrix
        drawn.append(label)
    return found


# ---------------------------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------------------------


def draw_links(
    pair_fluents: PairFluents,
    config: Any,
    rng: np.random.Generator,
    explicit: Links = EMPTY,
    dead: Iterable[str] = (),
) -> tuple[Links, dict[str, int]]:
    """The links of a world (WM.82), from ``world:links``, in one go: the scopes
    (:func:`draw_scopes`), then the inclusions and the exclusions
    (:func:`draw_inclusions_and_exclusions`) over the pair fluents between entities other than
    ``dead``. The generator draws the two halves apart, around the effects (Jon's ruling
    WM.203); this function is the two halves together, for a draw with nothing between them.
    Returns the links and the counts of the draws (``scopes``, ``inclusions``, ``exclusions``,
    ``inclusions_redrawn``, ``exclusions_redrawn``, ``inclusions_failed``, ``exclusions_failed``,
    and ``dead_excluded``, the candidates the effects-only reading left out). With every
    setting at 0 nothing is drawn."""
    links, stats = draw_scopes(pair_fluents, config, rng, explicit)
    return draw_inclusions_and_exclusions(pair_fluents, config, rng, links, stats, dead)


def draw_scopes(
    pair_fluents: PairFluents,
    config: Any,
    rng: np.random.Generator,
    explicit: Links = EMPTY,
) -> tuple[Links, dict[str, int]]:
    """The first half of the link draw (WM.82), from ``world:links``: after the event file's
    links (``explicit``, labeled first), each pair fluent between entities is scoped with
    probability ``scope_share`` (one draw per pair fluent in label order, when the world has a
    location fluent; the location fluent uniformly when there are several). Returns the links
    and the counts of the draws, with the inclusion and exclusion counts at 0 for
    :func:`draw_inclusions_and_exclusions` to fill."""
    stats = {
        "scopes": 0,
        "inclusions": 0,
        "exclusions": 0,
        "inclusions_redrawn": 0,
        "exclusions_redrawn": 0,
        "inclusions_failed": 0,
        "exclusions_failed": 0,
        "dead_excluded": 0,
    }
    between = [f for f in pair_fluents if not f.location]
    locations = [f for f in pair_fluents if f.location]
    found = list(explicit)
    by_label = {f.label: f for f in pair_fluents}
    facts: dict[str, ComputedFact] = {}
    share = float(getattr(config, "scope_share", 0.0))
    if share > 0 and locations:
        for fluent in between:
            if rng.random() >= share:
                continue
            location = (
                locations[0]
                if len(locations) == 1
                else locations[int(rng.integers(len(locations)))]
            )
            candidate = Link(
                link_label(len(found) + 1), SCOPE, fluent.label, same_label(location.label)
            )
            try:
                check_links(Links([*found, candidate]), by_label, facts)
            except WorldError:
                continue  # the file scoped it already
            found.append(candidate)
            stats["scopes"] += 1
    return Links(found), stats


def wants_inclusions_or_exclusions(config: Any) -> bool:
    """Whether the link settings ask for an inclusion or an exclusion, so that the second half
    of the link draw runs (after the effects, WM.203)."""
    return int(getattr(config, "inclusions", 0)) > 0 or int(getattr(config, "exclusions", 0)) > 0


def draw_inclusions_and_exclusions(
    pair_fluents: PairFluents,
    config: Any,
    rng: np.random.Generator,
    links: Links,
    stats: Mapping[str, int],
    dead: Iterable[str] = (),
) -> tuple[Links, dict[str, int]]:
    """The second half of the link draw (WM.82), from ``world:links`` after the scopes:
    ``inclusions`` inclusions and ``exclusions`` exclusions are drawn among the pair fluents
    between entities that the effects-only reading of the reachability analysis finds can hold
    (every one but ``dead``, Jon's ruling WM.203, as WM.110 reads it for the form-2 rule
    inputs), two uniform draws each, the first and the second, each drawn again when the
    profiles or the earlier links refuse it (a symmetric pair fluent in an asymmetric one, a
    link given already, a cycle, a pair fluent on both sides of an exclusion), or when an
    inclusion's including pair fluent has the initial rate 0 (the included pair fluent would
    start with no pairs), up to ``MAX_TRIES``; with fewer than two candidates none is drawn.
    Returns the links, after ``links``, and the counts of the draws added to ``stats``
    (``dead_excluded`` counts the pair fluents between entities left out). With both counts at
    0 nothing is drawn and the generator is untouched."""
    stats = dict(stats)
    dead = set(dead)
    between = [f for f in pair_fluents if not f.location]
    candidates = [f for f in between if f.label not in dead]
    found = list(links)
    by_label = {f.label: f for f in pair_fluents}
    facts: dict[str, ComputedFact] = {}
    if wants_inclusions_or_exclusions(config):
        stats["dead_excluded"] = len(between) - len(candidates)
    for kind, count_key in ((INCLUSION, "inclusions"), (EXCLUSION, "exclusions")):
        wanted = int(getattr(config, count_key, 0))
        if wanted <= 0 or len(candidates) < 2:
            if wanted > 0:
                stats[f"{count_key}_failed"] += wanted
            continue
        for _ in range(wanted):
            for _attempt in range(MAX_TRIES):
                first = candidates[int(rng.integers(len(candidates)))]
                second = candidates[int(rng.integers(len(candidates)))]
                if first.label == second.label:
                    stats[f"{count_key}_redrawn"] += 1
                    continue
                if kind == INCLUSION and not second.rate:
                    # an inclusion in a pair fluent that holds nowhere at the start would
                    # empty the included pair fluent's initial pairs: drawn again
                    stats[f"{count_key}_redrawn"] += 1
                    continue
                candidate = Link(link_label(len(found) + 1), kind, first.label, second.label)
                try:
                    check_links(Links([*found, candidate]), by_label, facts)
                except WorldError:
                    stats[f"{count_key}_redrawn"] += 1
                    continue
                found.append(candidate)
                stats[count_key] += 1
                break
            else:
                stats[f"{count_key}_failed"] += 1
    return Links(found), stats


def resolve_event_file_links(
    entries: Mapping[str, Mapping[str, Any]],
    source: str,
    pair_fluents: PairFluents,
    facts: Mapping[str, ComputedFact],
) -> Links:
    """The links an event file's ``links`` block gives (``LINK.<n>: {kind, first, second}``),
    checked against the world; a scope's ``second`` may name the location fluent or ``SAME`` on
    it. An entry that breaks a rule is a :class:`ConfigError` naming the file and the entry."""
    found: list[Link] = []
    for label, entry in entries.items():
        kind = str(entry["kind"])
        second = str(entry["second"])
        if kind == SCOPE and is_pair_label(second):
            second = same_label(second)
        try:
            found.append(Link(str(label), kind, str(entry["first"]), second))
        except WorldError as error:
            raise ConfigError(source, f"links.{label}", str(error)) from None
    links = Links(found)
    try:
        check_links(links, {f.label: f for f in pair_fluents}, facts)
    except WorldError as error:
        raise ConfigError(source, "links", str(error)) from None
    return links


__all__ = [
    "EMPTY",
    "EXCLUSION",
    "INCLUSION",
    "INITIAL_PAIRS_PART",
    "LINKS_STREAM",
    "draw_inclusions_and_exclusions",
    "draw_scopes",
    "wants_inclusions_or_exclusions",
    "LINK_KIND",
    "LINK_KINDS",
    "LINK_PREFIX",
    "SCOPE",
    "Link",
    "Links",
    "allowed_matrix",
    "check_links",
    "computed_literal_of",
    "constrain_initial_pairs",
    "dependency_order",
    "draw_links",
    "draw_pairs_under_links",
    "ending_effects",
    "fact_matrix",
    "is_link_label",
    "link_effects",
    "link_label",
    "link_literals",
    "link_matrix",
    "link_violations",
    "links_from_symbols",
    "resolve_event_file_links",
    "same_matrix",
]
