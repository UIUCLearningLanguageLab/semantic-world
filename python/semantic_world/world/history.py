"""Histories: the record of an episode (``docs/specs/WORLD_AND_LANGUAGE.md``, "Histories").

A history is one JSON object per episode: its label, seed instance, participants, policy, and
rule-set identity; the base fluents true at ``TIME.1``; each step's events with the base fluents
each event changed; the last time point; and whether the episode ended in quiescence. The
corpus writes histories to ``scenes.jsonl`` and ``simulate`` to ``episodes.jsonl``, with the same
schema, which the 3D engine will write too. Phase (a) records Boolean changes (``to: true`` or
``false``). Since stage b2 an event's ``changes`` also hold the numeric changes its effects made
(``from``, ``to``, and ``cause``, the event's label), judged after the effect and before the
drift, and each step records the drift's changes apart under ``drift`` (``"cause": "drift"``),
so that every numeric change of a step is recorded with its cause; a history's ``initial_numeric``
holds each participant's numeric values at ``TIME.1``. A world without numeric fluents writes
none of these keys, so its histories are as before. Since stage c2a a world with pair fluents
(``docs/specs/WORLD_PHASE_C.md``, "Histories") writes ``initial_pairs`` after ``initial_numeric``
(every ordered pair that holds among the participants at ``TIME.1``, as ``[pair fluent, first,
second]`` triples, both directions of a symmetric pair) and records a pair change as ``{"pair",
"first", "second", "to"}``, a symmetric pair once, in the direction the effect names; a world
without pair fluents writes neither. Since stage c3a a world with location fluents writes
``places`` after ``participants`` (the episode's places) and ``initial_places`` after
``initial_numeric`` (each participant's place on each location fluent at ``TIME.1``), and a
move records the deletion of the old place and the add of the new one as two pair changes of
its event, the second argument a place; a world without location fluents writes neither.

``replay`` runs a history's events through the runtime from its initial state and checks that
every step is legal and free of interference, that the recorded Boolean changes are exactly the
base fluents that changed, that every recorded numeric value is reproduced exactly, by the
same operations in the same order (``clamp(clamp(v + e) + d)``, in float64), and that the
recorded pair changes are exactly the pairs the events changed, both directions of a symmetric
pair written from one recorded change.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from semantic_world.world.carry import CARRIED_CAUSE
from semantic_world.world.definition import RuntimeDefinition
from semantic_world.world.errors import WorldError
from semantic_world.world.pair_fluents import profile_violations
from semantic_world.world.runtime import (
    Event,
    State,
    apply_step,
    carry_group_of,
    link_violations_of,
)

EPISODES_FILE = "episodes.jsonl"
DRIFT = "drift"
"""The cause of a numeric change by drift alone."""


class HistoryError(WorldError):
    """A history does not replay: an event is illegal or interferes, or the recorded changes are
    not what the runtime computes."""


@dataclass(frozen=True)
class Change:
    """One base fluent of one entity that changed: a Boolean fluent an event set (``to`` is the
    new value), or a numeric fluent an event's effect or the drift moved (``from_`` and ``to``
    are the values before and after, and ``cause`` the event's label or ``drift``)."""

    entity: str
    fluent: str
    to: bool | float
    from_: float | None = None
    cause: str | None = None

    @property
    def numeric(self) -> bool:
        return self.from_ is not None

    @property
    def pair(self) -> bool:
        return False

    def to_json(self) -> dict[str, Any]:
        if self.numeric:
            return {
                "entity": self.entity,
                "fluent": self.fluent,
                "from": float(self.from_),  # type: ignore[arg-type]
                "to": float(self.to),
                "cause": self.cause,
            }
        return {"entity": self.entity, "fluent": self.fluent, "to": bool(self.to)}

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> Change:
        if "from" in data:
            return cls(
                str(data["entity"]),
                str(data["fluent"]),
                float(data["to"]),
                float(data["from"]),
                None if data.get("cause") is None else str(data["cause"]),
            )
        return cls(str(data["entity"]), str(data["fluent"]), bool(data["to"]))


@dataclass(frozen=True)
class PairChange:
    """One pair an event added or deleted (stage c2a): the pair fluent, its two arguments in
    the direction the effect names, and the new value. A symmetric pair is recorded once;
    replay writes both directions."""

    pair_fluent: str
    first: str
    second: str
    to: bool
    cause: str | None = None
    """None for a pair the event's own effect wrote; ``scope`` for a pair an automatic ending
    of a scope ended, ``link`` for one a compiled effect of an inclusion ended (stage d3a,
    WM.82): the origin of the effect that wrote it; ``carried`` for a carried entity's change
    of place (stage d3b, WM.85)."""
    carrier: str | None = None
    """The entity that carried the first argument, for a change with the cause ``carried``
    (its direct carrier, through a chain); None otherwise."""

    @property
    def numeric(self) -> bool:
        return False

    @property
    def pair(self) -> bool:
        return True

    def to_json(self) -> dict[str, Any]:
        found = {
            "pair": self.pair_fluent,
            "first": self.first,
            "second": self.second,
            "to": bool(self.to),
        }
        if self.cause is not None:
            found["cause"] = self.cause
        if self.carrier is not None:
            found["carrier"] = self.carrier
        return found

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> PairChange:
        cause = data.get("cause")
        carrier = data.get("carrier")
        return cls(
            str(data["pair"]),
            str(data["first"]),
            str(data["second"]),
            bool(data["to"]),
            None if cause is None else str(cause),
            None if carrier is None else str(carrier),
        )


AnyChange = Change | PairChange


def change_from_json(data: Mapping[str, Any]) -> AnyChange:
    if "pair" in data:
        return PairChange.from_json(data)
    return Change.from_json(data)


PairTriple = tuple[str, str, str]
"""``(pair fluent, first, second)``: one ordered pair that holds, by labels."""


@dataclass(frozen=True)
class HistoryEvent:
    label: str
    """``SCENE.<n>.EVENTINSTANCE.<k>``: event k of its episode, in time order."""
    type: str
    agent: str
    patient: str | None = None
    changes: tuple[AnyChange, ...] = ()

    @property
    def binding(self) -> dict[str, str]:
        roles = {"agent": self.agent}
        if self.patient is not None:
            roles["patient"] = self.patient
        return roles

    def to_json(self) -> dict[str, Any]:
        data: dict[str, Any] = {"label": self.label, "type": self.type, "agent": self.agent}
        if self.patient is not None:
            data["patient"] = self.patient
        data["changes"] = [change.to_json() for change in self.changes]
        return data

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> HistoryEvent:
        return cls(
            str(data["label"]),
            str(data["type"]),
            str(data["agent"]),
            None if data.get("patient") is None else str(data["patient"]),
            tuple(change_from_json(c) for c in data.get("changes", [])),
        )


@dataclass(frozen=True)
class Step:
    step: int
    """Counted from 1: step k takes ``TIME.k`` to ``TIME.k+1``."""
    events: tuple[HistoryEvent, ...]
    legal: dict[str, int] | None = None
    """With ``--legal``: the number of legal bindings of each event type among the participants
    in the state before the step."""
    drift: tuple[Change, ...] = ()
    """The numeric changes the drift made to the participants in the step, after the effects
    (stage b2); written only when there are any."""
    carrier_blocks: dict[str, int] | None = None
    """With the legal counts, in a world where a move carries a carry literal (the stage d11b
    follow-up, Jon's ruling WM.225): over the bindings of the moves with a carry literal, a
    participant and a place of the episode, whose requirement holds in the state before the
    step, ``bindings``, how many the carry literal fails for (``blocked``) and how many it
    alone fails for (``blocked_only``). Summed into the ``carry`` block of the world's
    statistics; written beside ``legal`` when present."""

    def to_json(self) -> dict[str, Any]:
        data: dict[str, Any] = {"step": self.step, "events": [e.to_json() for e in self.events]}
        if self.legal is not None:
            data["legal"] = dict(self.legal)
        if self.drift:
            data["drift"] = [change.to_json() for change in self.drift]
        if self.carrier_blocks is not None:
            data["carrier_blocks"] = dict(self.carrier_blocks)
        return data

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> Step:
        legal = data.get("legal")
        blocks = data.get("carrier_blocks")
        return cls(
            int(data["step"]),
            tuple(HistoryEvent.from_json(e) for e in data["events"]),
            None if legal is None else {str(k): int(v) for k, v in legal.items()},
            tuple(Change.from_json(c) for c in data.get("drift", ())),
            None if blocks is None else {str(k): int(v) for k, v in blocks.items()},
        )


@dataclass(frozen=True)
class History:
    label: str
    """``SCENE.<n>``."""
    seed: str
    participants: tuple[str, ...]
    """The seed instance, then the other participants in the order they were drawn."""
    policy: str
    rule_set_id: str
    initial: dict[str, tuple[str, ...]] = field(default_factory=dict)
    """For each participant, the base fluents true at ``TIME.1``."""
    steps: tuple[Step, ...] = ()
    final: str = "TIME.1"
    """The last time point."""
    quiescent: bool = False
    initial_numeric: dict[str, dict[str, float]] = field(default_factory=dict)
    """For each participant, its numeric fluents at ``TIME.1`` (stage b2); empty in a world
    without numeric fluents, and then not written."""
    initial_pairs: tuple[PairTriple, ...] | None = None
    """Every ordered pair of a pair fluent between entities that holds among the participants
    at ``TIME.1`` (stage c2a), as ``(pair fluent, first, second)``; None in a world without
    pair fluents, and then not written (an empty tuple is written, as ``[]``)."""
    places: tuple[str, ...] | None = None
    """The episode's places (stage c3a), in place order; None in a world without location
    fluents, and then not written."""
    initial_places: dict[str, dict[str, str]] | None = None
    """For each participant, its place on each location fluent at ``TIME.1`` (stage c3a);
    None in a world without location fluents, and then not written."""

    @property
    def events(self) -> tuple[HistoryEvent, ...]:
        return tuple(e for step in self.steps for e in step.events)

    @property
    def pair_changes(self) -> tuple[PairChange, ...]:
        """Every pair change of the history, in time order."""
        return tuple(
            c
            for step in self.steps
            for e in step.events
            for c in e.changes
            if isinstance(c, PairChange)
        )

    @property
    def numeric_changes(self) -> tuple[Change, ...]:
        """Every numeric change of the history, the effects' and the drift's, in time order."""
        return tuple(
            change
            for step in self.steps
            for change in [c for e in step.events for c in e.changes if c.numeric]
            + list(step.drift)
        )

    def to_json(self) -> dict[str, Any]:
        data = {
            "label": self.label,
            "seed": self.seed,
            "participants": list(self.participants),
        }
        if self.places is not None:
            data["places"] = list(self.places)
        data["policy"] = self.policy
        data["rule_set_id"] = self.rule_set_id
        data["initial"] = {p: list(self.initial[p]) for p in self.participants}
        if self.initial_numeric:
            data["initial_numeric"] = {
                p: {f: float(v) for f, v in self.initial_numeric[p].items()}
                for p in self.participants
            }
        if self.initial_places is not None:
            data["initial_places"] = {p: dict(self.initial_places[p]) for p in self.participants}
        if self.initial_pairs is not None:
            data["initial_pairs"] = [list(triple) for triple in self.initial_pairs]
        data["steps"] = [step.to_json() for step in self.steps]
        data["final"] = self.final
        data["quiescent"] = self.quiescent
        return data

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> History:
        return cls(
            str(data["label"]),
            str(data["seed"]),
            tuple(str(p) for p in data["participants"]),
            str(data["policy"]),
            str(data["rule_set_id"]),
            {str(p): tuple(str(f) for f in fluents) for p, fluents in data["initial"].items()},
            tuple(Step.from_json(s) for s in data["steps"]),
            str(data["final"]),
            bool(data["quiescent"]),
            {
                str(p): {str(f): float(v) for f, v in values.items()}
                for p, values in (data.get("initial_numeric") or {}).items()
            },
            None
            if data.get("initial_pairs") is None
            else tuple((str(a), str(b), str(c)) for a, b, c in data["initial_pairs"]),
            None if data.get("places") is None else tuple(str(q) for q in data["places"]),
            None
            if data.get("initial_places") is None
            else {
                str(p): {str(f): str(q) for f, q in at.items()}
                for p, at in data["initial_places"].items()
            },
        )


def write_histories(path: str | Path, histories: Iterable[History]) -> Path:
    """Write histories as JSON lines, one episode per line."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for history in histories:
            handle.write(json.dumps(history.to_json(), ensure_ascii=True) + "\n")
    return path


def read_histories(path: str | Path) -> list[History]:
    with Path(path).open(encoding="utf-8") as handle:
        return [History.from_json(json.loads(line)) for line in handle if line.strip()]


# ---------------------------------------------------------------------------------------------
# Replay
# ---------------------------------------------------------------------------------------------


def initial_state_of(definition: RuntimeDefinition, history: History) -> State:
    """The state at ``TIME.1`` of a history over every entity of the definition: the history's
    initial fluents for its participants, and the definition's initial values for the rest (all
    false when the definition carries none)."""
    from semantic_world.world.runtime import initial_state

    if definition.initial_values is None:
        true: dict[str, list[str]] = {label: [] for label in definition.entity_labels}
        numeric = np.zeros((definition.entity_count, len(definition.numeric_fluents)))
    else:
        start = initial_state(definition)
        true = start.true_fluents(definition)
        numeric = np.array(start.numeric, copy=True)
    for participant, fluents in history.initial.items():
        true[participant] = list(fluents)
    for participant, values in history.initial_numeric.items():
        row = definition.entity_index(participant)
        for fluent, value in values.items():
            numeric[row, definition.numeric_index(fluent)] = float(value)
    # The pairs (stage c2a): a history of a world with pair fluents lists every pair that holds
    # among its participants, and an episode keeps no other pair (WM.38), so the history's
    # initial pairs are the whole pair part of the state.
    pairs: list = []
    if definition.pair_fluents:
        if history.initial_pairs is None:
            raise HistoryError(
                f"{history.label} lists no initial pairs, but the definition has pair fluents"
            )
        pairs = [list(triple) for triple in history.initial_pairs]
    elif history.initial_pairs:
        raise HistoryError(
            f"{history.label} lists initial pairs, but the definition has no pair fluents"
        )
    # The places (stage c3a): the participants' initial places; every other entity keeps its
    # place of the entities table.
    places = None
    if definition.has_location_fluents:
        if history.initial_places is None or history.places is None:
            raise HistoryError(
                f"{history.label} lists no places, but the definition has location fluents"
            )
        places = history.initial_places
    elif history.initial_places or history.places:
        raise HistoryError(
            f"{history.label} lists places, but the definition has no location fluents"
        )
    try:
        state = State.from_true(definition, true, {}, pairs, places)
    except WorldError as error:
        raise HistoryError(f"{history.label}: {error}") from None
    return State(state.values, numeric, state.pairs)


def changes_of(
    definition: RuntimeDefinition, before: State, after: State, entities: Sequence[int]
) -> list[Change]:
    """The base Boolean fluents of the given entities whose value differs between two states,
    in entity and then fluent order."""
    found = []
    for entity in entities:
        for j, fluent in enumerate(definition.base_fluents):
            if before.values[entity, j] != after.values[entity, j]:
                found.append(
                    Change(definition.entity_labels[entity], fluent, bool(after.values[entity, j]))
                )
    return found


def numeric_changes_of(
    definition: RuntimeDefinition,
    before: np.ndarray,
    after: np.ndarray,
    entities: Sequence[int],
    cause: str,
    fluents: Sequence[str] | None = None,
) -> list[Change]:
    """The numeric fluents (all, or the given ones) of the given entities whose value differs
    between two value matrices, each with the cause, in entity and then fluent order."""
    found = []
    wanted = definition.numeric_fluents if fluents is None else tuple(fluents)
    for entity in entities:
        for fluent in wanted:
            j = definition.numeric_index(fluent)
            if before[entity, j] != after[entity, j]:
                found.append(
                    Change(
                        definition.entity_labels[entity],
                        fluent,
                        float(after[entity, j]),
                        float(before[entity, j]),
                        cause,
                    )
                )
    return found


def pair_changes_of(
    definition: RuntimeDefinition, before: State, after: State, event: Event
) -> list[PairChange]:
    """The pairs the event's pair effects changed between two states, each in the direction the
    effect names (a symmetric pair once), in effect order. A move (stage c3a) records the
    deletion of the agent's old place and the add of the new one, the second argument a
    place. A compiled effect (stage d3a) records its pair with the link's origin as the cause,
    and an automatic ending records every pair it ended, on its pair fluent and on the pair
    fluents included in it, the ended entity first and then its former partners in entity
    order (a symmetric pair once, by the direction with the ended entity first; a pair of a
    general or an asymmetric pair fluent in each direction it held). A move with a carry group
    (stage d3b, WM.85) records, after its own change of place, each carried member's old place
    deleted and new place added with the cause ``carried`` and the member's direct carrier, in
    the group's order, and its endings record every member's ended pairs, member by member in
    the group's order; a carry effect itself records nothing."""
    et = definition.event_type(event.event_type)
    found: list[PairChange] = []
    labels = definition.entity_labels
    group = carry_group_of(definition, before, event, et)
    members = list(group) if group else None
    for effect in et.effects:
        if effect.carry:
            continue
        if effect.ending:
            seen: set[tuple] = set()
            for i in members or [event.binding[et.roles.index(effect.role)]]:
                for label in (effect.fluent, *definition.links.included_in(effect.fluent)):
                    k = definition.pair_index(label)
                    fluent = definition.pair_fluents[k]
                    gone_row = before.pairs[k][i] & ~after.pairs[k][i]
                    gone_column = before.pairs[k][:, i] & ~after.pairs[k][:, i]
                    for j in np.flatnonzero(gone_row):
                        if (label, i, int(j)) in seen:
                            continue
                        seen.add((label, i, int(j)))
                        if fluent.symmetric:
                            seen.add((label, int(j), i))
                        found.append(
                            PairChange(label, labels[i], labels[int(j)], False, effect.origin)
                        )
                    if fluent.symmetric:
                        continue
                    for j in np.flatnonzero(gone_column):
                        if (label, int(j), i) in seen:
                            continue
                        seen.add((label, int(j), i))
                        found.append(
                            PairChange(label, labels[int(j)], labels[i], False, effect.origin)
                        )
            continue
        if not effect.pair:
            continue
        assert effect.second is not None
        k = definition.pair_index(effect.fluent)
        i = event.binding[et.roles.index(effect.role)]
        j = event.binding[et.roles.index(effect.second)]
        fluent = definition.pair_fluents[k]
        targets = definition.labels_of(fluent.targets_sort)  # the second argument's sort (d1)
        if fluent.total:
            # the total functional replacement (stage c3a): the old pair of the row goes too
            if before.pairs[k][i, j] == after.pairs[k][i, j]:
                continue
            for old in np.flatnonzero(before.pairs[k][i] & ~after.pairs[k][i]):
                found.append(PairChange(effect.fluent, labels[i], targets[int(old)], False))
            found.append(PairChange(effect.fluent, labels[i], targets[j], True))
            # the carried changes (stage d3b): the members of the carry group follow the mover
            for member, carrier in (group or {}).items():
                if carrier is None or before.pairs[k][member, j]:
                    continue
                for old in np.flatnonzero(before.pairs[k][member] & ~after.pairs[k][member]):
                    found.append(
                        PairChange(
                            effect.fluent,
                            labels[member],
                            targets[int(old)],
                            False,
                            CARRIED_CAUSE,
                            labels[carrier],
                        )
                    )
                found.append(
                    PairChange(
                        effect.fluent,
                        labels[member],
                        targets[j],
                        True,
                        CARRIED_CAUSE,
                        labels[carrier],
                    )
                )
            continue
        if before.pairs[k][i, j] != after.pairs[k][i, j]:
            found.append(
                PairChange(
                    effect.fluent, labels[i], targets[j], bool(after.pairs[k][i, j]), effect.origin
                )
            )
    return found


def _touched_entities(definition: RuntimeDefinition, events: Sequence[Event]) -> list[int]:
    """The entities the events bind: the roles whose sort has fluents (stage d1), which leaves
    out the patient of a place event (stage c3a), a place."""
    found: set[int] = set()
    for event in events:
        et = definition.event_type(event.event_type)
        for role, index in zip(et.roles, event.binding, strict=True):
            if definition.sorts[et.sort_of(role)].fluents:
                found.add(int(index))
    return sorted(found)


def replay(definition: RuntimeDefinition, history: History) -> list[State]:
    """Run the history's events through ``apply`` from its initial state. Returns the state at
    every time point. Raises :class:`HistoryError` when a step does not apply, or when an
    event's recorded changes are not exactly what its effects changed."""
    if history.rule_set_id != definition.rule_set_id:
        raise HistoryError(
            f"{history.label} was made with rule set {history.rule_set_id}, but the definition "
            f"is {definition.rule_set_id}"
        )
    state = initial_state_of(definition, history)
    if link_violations_of(definition, state.pairs):
        link, _ = link_violations_of(definition, state.pairs)[0]
        raise HistoryError(
            f"{history.label}: the initial pairs break the link {link.label} ({link.text})"
        )
    states = [state]
    participants = sorted(definition.entity_index(p) for p in history.participants)
    for step in history.steps:
        events = [Event.from_labels(definition, e.type, e.binding) for e in step.events]
        try:
            result = apply_step(definition, state, events)
        except WorldError as error:
            raise HistoryError(f"{history.label}, step {step.step}: {error}") from None
        after = result.state
        recorded = [c for e in step.events for c in e.changes if not c.numeric and not c.pair]
        found = changes_of(definition, state, after, _touched_entities(definition, events))
        if sorted(recorded, key=_change_key) != sorted(found, key=_change_key):
            raise HistoryError(
                f"{history.label}, step {step.step}: the recorded changes are {recorded}, but "
                f"the events change {found}"
            )
        for recorded_event, event in zip(step.events, events, strict=True):
            et = definition.event_type(event.event_type)
            written = {
                (definition.entity_labels[event.binding[et.roles.index(e.role)]], e.fluent)
                for e in et.effects
                if not e.pair
            }
            for change in recorded_event.changes:
                if change.pair:
                    continue
                if (change.entity, change.fluent) not in written:
                    raise HistoryError(
                        f"{history.label}, step {step.step}: {recorded_event.label} records a "
                        f"change to {change.fluent} of {change.entity}, which it does not write"
                    )
            # The pair changes of the event (stage c2a): exactly the pairs its pair effects
            # changed, each in the effect's direction.
            expected_pairs = pair_changes_of(definition, state, after, event)
            got_pairs = [c for c in recorded_event.changes if c.pair]
            if sorted(got_pairs, key=_pair_key) != sorted(expected_pairs, key=_pair_key):
                raise HistoryError(
                    f"{history.label}, step {step.step}: {recorded_event.label} records the "
                    f"pair changes {got_pairs}, but its effects make {expected_pairs}"
                )
            # The numeric changes of the event: its numeric effects, judged after the effect
            # and before the drift, reproduced exactly.
            expected = numeric_changes_of(
                definition,
                state.numeric,
                result.after_effects,
                _touched_entities(definition, [event]),
                recorded_event.label,
                [e.fluent for e in et.effects if e.numeric],
            )
            expected = [c for c in expected if (c.entity, c.fluent) in written]
            got = [c for c in recorded_event.changes if c.numeric]
            if sorted(got, key=_numeric_key) != sorted(expected, key=_numeric_key):
                raise HistoryError(
                    f"{history.label}, step {step.step}: {recorded_event.label} records the "
                    f"numeric changes {got}, but its effects make {expected}"
                )
        drift = numeric_changes_of(
            definition, result.after_effects, after.numeric, participants, DRIFT
        )
        if sorted(step.drift, key=_numeric_key) != sorted(drift, key=_numeric_key):
            raise HistoryError(
                f"{history.label}, step {step.step}: the recorded drift is {list(step.drift)}, "
                f"but the drift makes {drift}"
            )
        # every profile at every time point (stage c3a: every entity at exactly one place)
        for fluent, matrix in zip(definition.pair_fluents, after.pairs, strict=True):
            violations = profile_violations(fluent, matrix)
            if violations:
                raise HistoryError(
                    f"{history.label}, step {step.step}: a profile is broken: {violations[0]}"
                )
        # every link at every time point (stage d3a)
        for link, bad in link_violations_of(definition, after.pairs):
            raise HistoryError(
                f"{history.label}, step {step.step}: the link {link.label} ({link.text}) is "
                f"broken by {int(bad.sum())} pair(s) of {link.first}"
            )
        state = after
        states.append(state)
    if history.final != f"TIME.{len(history.steps) + 1}":
        raise HistoryError(
            f"{history.label} has {len(history.steps)} steps but ends at {history.final}"
        )
    return states


def _change_key(change: Change) -> tuple[str, str, bool]:
    return (change.entity, change.fluent, bool(change.to))


def _pair_key(change: PairChange) -> tuple[str, str, str, bool, str, str]:
    return (
        change.pair_fluent,
        change.first,
        change.second,
        bool(change.to),
        change.cause or "",
        change.carrier or "",
    )


def _numeric_key(change: Change) -> tuple[str, str, float, float, str]:
    return (
        change.entity,
        change.fluent,
        float(change.from_ or 0.0),
        float(change.to),
        change.cause or "",
    )


__all__ = [
    "DRIFT",
    "EPISODES_FILE",
    "Change",
    "History",
    "HistoryError",
    "HistoryEvent",
    "PairChange",
    "Step",
    "change_from_json",
    "changes_of",
    "pair_changes_of",
    "initial_state_of",
    "numeric_changes_of",
    "read_histories",
    "replay",
    "write_histories",
]
