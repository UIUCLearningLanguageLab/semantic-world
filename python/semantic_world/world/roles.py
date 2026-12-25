"""The role analysis (stage d2 of phase (d); Jon's ruling WM.84 in ``docs/specs/WORLD_PHASE_D.md``,
"The role analysis").

For each role of each performable event type, its character, computed from the definition and
never stated in it (Dowty, 1991): ``patient`` when some effect the event type names, conditional
or not, changes a fluent of the role's individual (a Boolean or numeric effect on the role, or a
pair effect between entities in which the role is an argument: the pair is a state of both);
``theme`` when some effect changes its location (a move's add on a location fluent, whose first
argument is the mover) or, from stage d3, an attachment; ``patient and theme`` with both kinds
of effect; and ``neither``. The place of a move or an act is ``neither``: nothing of the place
changes. A compiled effect of a link (stage d3a; the automatic ending and the delete of an
included pair, origins ``scope`` and ``link``) makes no patient (Jon's ruling WM.119): losing
"near the mouse" follows from changing place, which ``theme`` records, so a mover is a theme
alone unless an effect the move names changes it.
``derived/roles.csv`` holds one row per role with the effects that make it so, and
``world_stats.yaml`` counts the characters under ``roles``.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import polars as pl

from semantic_world.world.definition import EventTypeRecord, RuntimeDefinition
from semantic_world.world.dynamics import Effect
from semantic_world.world.sorts import ENTITY_SORT

ROLES_FILE = "roles.csv"
PATIENT = "patient"
THEME = "theme"
BOTH = "patient and theme"
NEITHER = "neither"
CHARACTERS = (PATIENT, THEME, BOTH, NEITHER)


CARRIED = "carried"
"""The role of the entities a move carries (stage d3b, WM.85): not a role of the event type's
binding, but a row of the role analysis, a theme (its place changes by the move) and never a
patient (a carried change is a compiled effect, WM.119)."""


def _effect_text(effect: Effect) -> str:
    if effect.ending or effect.carry:
        return effect.text
    if effect.pair:
        return f"{effect.fluent}({effect.role}, {effect.second}) := {1 if effect.value else 0}"
    if effect.numeric:
        amount = float(effect.value)
        return f"{effect.role}.{effect.fluent} {'+=' if amount > 0 else '-='} {abs(amount)!r}"
    return f"{effect.role}.{effect.fluent} := {1 if effect.value else 0}"


def role_rows(definition: RuntimeDefinition) -> list[dict[str, Any]]:
    """One row per role of each performable event type, in event type order: ``event_type``,
    ``event_kind`` (``one_place``, ``two_place``, ``move``, ``act``), ``role``, ``sort``,
    ``character``, ``patient_effects``, and ``theme_effects`` (the effects' expressions,
    separated by ``; ``). A move with carry effects (stage d3b) has one more row, the role
    ``carried``: the entities it carries, themes whose theme effects are the carry effects."""
    locations = {f.label for f in definition.pair_fluents if f.total}
    # the attachment pair fluent (stage d5b): an add or a delete on it attaches or detaches its
    # first argument, the component, which is a theme for it, while the host, its second
    # argument, is a patient, as for any pair between entities
    attachments = {f.label for f in definition.pair_fluents if f.attachment}
    rows: list[dict[str, Any]] = []
    for et in definition.event_types:
        if not et.performable:
            continue
        for role, sort in zip(et.roles, et.signature, strict=True):
            patient_effects = [
                _effect_text(e)
                for e in et.effects
                if _changes_state(e, role, locations, attachments)
            ]
            theme_effects = [
                _effect_text(e)
                for e in et.effects
                if _changes_location(e, role, locations, attachments)
            ]
            if patient_effects and theme_effects:
                character = BOTH
            elif patient_effects:
                character = PATIENT
            elif theme_effects:
                character = THEME
            else:
                character = NEITHER
            rows.append(
                {
                    "event_type": et.label,
                    "event_kind": _event_kind(et),
                    "role": role,
                    "sort": sort,
                    "character": character,
                    "patient_effects": "; ".join(patient_effects),
                    "theme_effects": "; ".join(theme_effects),
                }
            )
        carries = [_effect_text(e) for e in et.effects if e.carry]
        if carries:
            rows.append(
                {
                    "event_type": et.label,
                    "event_kind": _event_kind(et),
                    "role": CARRIED,
                    "sort": ENTITY_SORT,
                    "character": THEME,
                    "patient_effects": "",
                    "theme_effects": "; ".join(carries),
                }
            )
    return rows


def _event_kind(et: EventTypeRecord) -> str:
    if et.place:
        return et.place_kind or "place"
    return "one_place" if et.arity == 1 else "two_place"


def _changes_state(
    effect: Effect, role: str, locations: set[str], attachments: set[str] = frozenset()
) -> bool:
    """Whether the effect changes a fluent of the role's individual: a Boolean or numeric
    effect on the role, or a pair effect between entities with the role as an argument. A
    compiled effect of a link (an automatic ending or the delete of an included pair, stage
    d3a) does not count (WM.119), and an effect on the attachment pair fluent (stage d5b) counts
    for the host, its second argument, alone: the component is its theme."""
    if effect.compiled:
        return False
    if effect.pair:
        if effect.fluent in locations:
            return False
        if effect.fluent in attachments and effect.role == role:
            return False
        return role in effect.roles
    return effect.role == role


def _changes_location(
    effect: Effect, role: str, locations: set[str], attachments: set[str] = frozenset()
) -> bool:
    """Whether the effect changes the role's location: an add or a delete on a location fluent
    whose first argument is the role; since stage d5b also an add or a delete on the attachment
    pair fluent whose first argument is the role (the component attached or detached)."""
    return effect.pair and effect.fluent in locations | attachments and effect.role == role


def roles_frame(rows: Sequence[dict[str, Any]]) -> pl.DataFrame:
    """``derived/roles.csv`` from the rows of :func:`role_rows`."""
    return pl.DataFrame(
        list(rows),
        schema={
            "event_type": pl.Utf8,
            "event_kind": pl.Utf8,
            "role": pl.Utf8,
            "sort": pl.Utf8,
            "character": pl.Utf8,
            "patient_effects": pl.Utf8,
            "theme_effects": pl.Utf8,
        },
    )


def roles_summary(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """The ``roles`` block of ``world_stats.yaml``: the roles by character, and by kind of event
    type and role."""
    by_character = dict.fromkeys(CHARACTERS, 0)
    by_kind: dict[str, dict[str, int]] = {}
    for row in rows:
        by_character[row["character"]] += 1
        key = f"{row['event_kind']}.{row['role']}"
        block = by_kind.setdefault(key, dict.fromkeys(CHARACTERS, 0))
        block[row["character"]] += 1
    return {"roles": len(rows), "by_character": by_character, "by_kind": by_kind}


__all__ = [
    "BOTH",
    "CARRIED",
    "CHARACTERS",
    "NEITHER",
    "PATIENT",
    "ROLES_FILE",
    "THEME",
    "role_rows",
    "roles_frame",
    "roles_summary",
]
