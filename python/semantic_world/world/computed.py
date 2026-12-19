"""Computed facts (``docs/specs/WORLD_PHASE_D.md``, "Computed facts"): symbols of
``definition.json`` with the kind ``computed``, a label, a signature, a declared profile, and a
rule of one of four forms. Stage d1 carries form 1 alone, for ``SAME``: ``SAME.PAIRFL.k(x, y)``
holds when ``x`` and ``y`` have a common partner on the functional pair fluent ``PAIRFL.k``
(the rule's relation between the partners is identity, written ``null``). The runtime computes
it in ``derive`` as it did in phase (c); what stage d1 adds is the declaration: its signature
(two arguments of the pair fluent's first sort) and its profile (``symmetric``), which the
corpus reads in one place (WM.79). The other forms, and the direction, come in stage d2.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from semantic_world.world.errors import WorldError
from semantic_world.world.pair_fluents import SYMMETRIES, PairFluent
from semantic_world.world.sorts import SIGNATURE_KEY

COMPUTED_KIND = "computed"
PARTNERS_RELATED = "partners_related"
"""Form 1: partners related. ``SAME.PAIRFL.k`` when the relation is ``null`` (the partners are
one individual), ``PARTNERS.PAIRFL.k.R`` (stage d2) when it is a static relation ``R``."""
FORMS = (PARTNERS_RELATED,)
SAME_PREFIX = "SAME."


@dataclass(frozen=True)
class ComputedFact:
    """One computed fact as ``definition.json`` declares it."""

    label: str
    signature: tuple[str, ...]
    symmetry: str
    functional: bool
    total: bool
    form: str
    pair_fluent: str
    """The pair fluent the rule reads."""
    relation: str | None = None
    """Form 1: the static relation between the two partners, or None for identity (``SAME``)."""

    def __post_init__(self) -> None:
        if self.form not in FORMS:
            raise WorldError(f"{self.label}: unknown form {self.form!r} of a computed fact")
        if self.symmetry not in SYMMETRIES:
            raise WorldError(f"{self.label}: unknown symmetry {self.symmetry!r}")
        if len(self.signature) != 2:
            raise WorldError(f"{self.label}: a computed fact of form 1 has two arguments")
        object.__setattr__(self, "signature", tuple(self.signature))

    @property
    def symmetric(self) -> bool:
        return self.symmetry == "symmetric"

    @property
    def same(self) -> bool:
        """``SAME.PAIRFL.k``: form 1 with identity as the relation."""
        return self.form == PARTNERS_RELATED and self.relation is None

    def symbol_record(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "kind": COMPUTED_KIND,
            "derived": True,
            "fluent": True,
            "arity": len(self.signature),
            SIGNATURE_KEY: list(self.signature),
            "symmetry": self.symmetry,
            "functional": self.functional,
            "total": self.total,
            "rule": {
                "form": self.form,
                "pair_fluent": self.pair_fluent,
                "relation": self.relation,
            },
        }

    @classmethod
    def from_record(cls, data: Mapping[str, Any]) -> ComputedFact:
        rule = data["rule"]
        relation = rule.get("relation")
        return cls(
            str(data["label"]),
            tuple(str(s) for s in data[SIGNATURE_KEY]),
            str(data["symmetry"]),
            bool(data["functional"]),
            bool(data["total"]),
            str(rule["form"]),
            str(rule["pair_fluent"]),
            None if relation is None else str(relation),
        )


def same_label(pair_fluent: str) -> str:
    return f"{SAME_PREFIX}{pair_fluent}"


def same_fact(fluent: PairFluent) -> ComputedFact:
    """The declaration of ``SAME.PAIRFL.k`` for a functional pair fluent: two arguments of the
    pair fluent's first sort, symmetric, neither functional nor total."""
    if not fluent.functional:
        raise WorldError(f"SAME needs a functional pair fluent, and {fluent.label} is not")
    assert fluent.signature is not None
    first = fluent.signature[0]
    return ComputedFact(
        same_label(fluent.label),
        (first, first),
        "symmetric",
        False,
        False,
        PARTNERS_RELATED,
        fluent.label,
        None,
    )


def same_facts(fluents: Iterable[PairFluent]) -> list[ComputedFact]:
    """``SAME`` on every functional pair fluent, in pair-fluent order."""
    return [same_fact(f) for f in fluents if f.functional]


__all__ = [
    "COMPUTED_KIND",
    "FORMS",
    "PARTNERS_RELATED",
    "SAME_PREFIX",
    "ComputedFact",
    "same_fact",
    "same_facts",
    "same_label",
]
