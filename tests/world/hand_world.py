"""The hand world and the hand-written conformance fixtures (``tests/fixtures/world/hand_*``).

The hand world has three entities (``INSTANCE.1.1.1``, ``INSTANCE.1.1.2``, ``INSTANCE.1.2.1``),
a free feature ``PROPERTY.1`` and a derived one ``PROPERTY.2 = NOT PROPERTY.1``, a scalar
``SCALARDIM.1``, the base fluents ``BOOLFL.1`` and ``BOOLFL.2`` and the derived ``BOOLFL.3 =
BOOLFL.1 AND BOOLFL.2`` (the base fluents carry the initial rate 0.5 in their symbols, which no
hand case uses: every case gives its initial state), and four event types: ``EVENTTYPE1.1``
(requires ``agent.PROPERTY.1``, needs ``NOT agent.BOOLFL.1``, sets ``agent.BOOLFL.1``),
``EVENTTYPE1.2`` (requires
``agent.PROPERTY.2``, needs ``agent.BOOLFL.3``, clears ``agent.BOOLFL.2``), ``EVENTTYPE1.3``
(always able and legal, clears ``agent.BOOLFL.1``), ``EVENTTYPE2.1`` (requires
``agent.PROPERTY.1 AND NOT patient.PROPERTY.1`` and the agent's scalar above the patient's, needs
``agent.BOOLFL.1``, sets ``patient.BOOLFL.2``), and, since stage b1, two event types with
conditional effects, always able and legal: ``EVENTTYPE1.4`` (``when agent.PROPERTY.1 then
agent.BOOLFL.2 := 1``, a static condition) and ``EVENTTYPE1.5`` (``when agent.BOOLFL.3 then
agent.BOOLFL.2 := 0``, a condition on the derived fluent, whose cone is ``BOOLFL.1`` and
``BOOLFL.2``).

Since stage b2 the hand world has two numeric fluents with the range ``[0, 1]``: ``NUMFL.1``,
which does not drift, and ``NUMFL.2``, which drifts by 0.25 at every step (both with the fixed
initial distribution 0, which no case uses: every case gives its initial values); and three more
event types, always able: ``EVENTTYPE1.6`` (always legal, ``agent.NUMFL.1 += 0.5``),
``EVENTTYPE1.7`` (needs ``agent.NUMFL.1 > 0.5``, ``agent.NUMFL.2 -= 0.5``), and ``EVENTTYPE1.8``
(always legal, ``when agent.NUMFL.1 > 0.5 then agent.BOOLFL.2 := 1``, a numeric condition). The
amounts and the drift are multiples of a quarter, so every value a case computes is exact in
float64 and can be typed by hand. In the cases of phases (a) and (b1), every entity starts with
both numeric fluents at 0, so ``EVENTTYPE1.7`` is never legal there, ``NUMFL.1`` stays 0, and
``NUMFL.2`` is 0.25, 0.5, and 0.75 after the first, second, and third step (the drift).
``hand_18`` to ``hand_20`` are the comparison fixtures (ties, ``ENTITY``, a category mean), with
their arithmetic in their descriptions; ``hand_21`` to ``hand_27`` are the numeric fixtures, and
``hand_28`` the ``RANGE`` comparisons at the cut itself (``ABOVE`` strict, ``BELOW`` inclusive).

Since stage c2a the hand world has three pair fluents between entities, every one with the
initial rate 0 (every case gives its initial pairs): ``PAIRFL.1`` (symmetric, not functional:
say, near), ``PAIRFL.2`` (asymmetric, not functional: say, above), and ``PAIRFL.3`` (symmetric
and functional: say, paired with); a derived fluent ``BOOLFL.4 = SOME.PAIRFL.1`` (near
something); and five two-place event types, every one able for every ordered pair:
``EVENTTYPE2.2`` (always legal, ``PAIRFL.1(agent, patient) := 1``, a symmetric add),
``EVENTTYPE2.3`` (needs ``PAIRFL.1(agent, patient)``, deletes it), ``EVENTTYPE2.4`` (adds
``PAIRFL.2(agent, patient)``, with the compiled precondition literal ``NOT PAIRFL.2(patient,
agent)`` of origin ``profile``), ``EVENTTYPE2.5`` (adds ``PAIRFL.3(agent, patient)``, with the
compiled literals ``NOT SOME.PAIRFL.3(agent)`` and ``NOT SOME.PAIRFL.3(patient)``), and
``EVENTTYPE2.6`` (always legal, ``when PAIRFL.1(agent, patient) then patient.BOOLFL.2 := 1``, a
pair condition). ``hand_29`` to ``hand_37`` are the pair fixtures of ``docs/specs/WORLD_PHASE_C.md``
("Conformance fixtures", items 1 to 4, 10, 12 to 14, and 16). In the cases of phases (a) and
(b) no pair holds at any time point, so ``BOOLFL.4`` is false everywhere and the pairs after
every step are none.

Since stage c3a the hand world has two places, ``PLACE.1.1`` (of ``PLACECATEGORY.1``, with the
free place property ``PLACEPROPERTY.1``) and ``PLACE.2.1`` (of ``PLACECATEGORY.2``, without it);
a location fluent ``PAIRFL.10`` (``PAIRFL.8`` in stage d3a; general, functional, and total, from
entities to places, with no initial rate: every case gives its initial places); three place event
types, every one able for every entity: ``PLACEEVENTTYPE.1`` (say, go: a move, able at every
place, with the compiled literal ``NOT PAIRFL.10(agent, patient)`` of origin ``move`` and the
effect ``PAIRFL.10(agent, patient) := 1``), ``PLACEEVENTTYPE.2`` (say, rest: an act, able at the
places with
``PLACEPROPERTY.1`` only, with the literal ``PAIRFL.10(agent, patient)`` of origin ``act``, which
clears ``agent.BOOLFL.1``), and ``PLACEEVENTTYPE.3`` (say, join: a move to a place where someone
is, ``SOMEOF.PAIRFL.10(patient)`` beside the compiled literal); and one more two-place event type,
``EVENTTYPE2.7`` (say, meet: needs ``SAME.PAIRFL.10(agent, patient)``, the two at the same place,
and sets ``patient.BOOLFL.2``). ``hand_38`` to ``hand_44`` are the location fixtures of
``docs/specs/WORLD_PHASE_C.md`` ("Conformance fixtures", items 5 to 9, 11, and 15). In every
earlier case every entity starts at ``PLACE.1.1`` and nothing moves, so the location pairs after
every step are the three initial ones, go is legal for every entity toward ``PLACE.2.1``, rest for
every entity at ``PLACE.1.1``, join for nobody (``PLACE.2.1`` is empty), and meet for every ordered
pair; no state, event, or earlier legality verdict of those cases changed when the places were
added (the proposal file of stage c3a records the check).

Since stage d2 of phase (d) the hand world has a third place, ``PLACE.2.2`` (of
``PLACECATEGORY.2``, without the property), a place scalar ``PLACESCALARDIM.1`` (say, height: 0.5
at ``PLACE.1.1``, 1.0 at ``PLACE.2.1``, 0.25 at ``PLACE.2.2``), and a fourth pair fluent between
entities, ``PAIRFL.4`` (general, backward functional: say, holds), so the location fluent was
``PAIRFL.5`` until stage d3a renumbered it ``PAIRFL.8`` and stage d3b ``PAIRFL.10``; three computed
facts (WM.79):
``SOME.PAIRFL.1.WITH.PROPERTY.1`` (form 2, near something with ``PROPERTY.1``),
``PARTNERS.PAIRFL.10.LOWER.PLACESCALARDIM.1`` (form 1, at a lower place than), and
``VIA.PAIRFL.10.LOWER.PLACESCALARDIM.1`` (form 3, at a place lower than the
place); a derived fluent ``BOOLFL.5`` that reads the form-2 fact of its own entity; and four more
event types, every one able for every binding: ``EVENTTYPE1.9`` (needs
``SOME.PAIRFL.1.WITH.PROPERTY.1(agent)``, sets ``agent.BOOLFL.2``), ``EVENTTYPE2.8`` (adds
``PAIRFL.4(agent, patient)``, with the compiled literal ``NOT SOMEOF.PAIRFL.4(patient)`` of origin
``profile``, WM.80), ``EVENTTYPE2.9`` (say, look up to: needs
``PARTNERS.PAIRFL.10.LOWER.PLACESCALARDIM.1(agent, patient)``, sets ``patient.BOOLFL.2``), and
``PLACEEVENTTYPE.4`` (say, climb: a move that needs ``VIA.PAIRFL.10.LOWER.PLACESCALARDIM.1(agent,
patient)`` beside the compiled literal of a move). ``hand_45`` to ``hand_48`` are the stage d2
fixtures of ``docs/specs/WORLD_PHASE_D.md`` ("Conformance fixtures", items 1, 13, and 3, and one of
``PARTNERS`` with a ``LOWER`` relation; item 2 needs adjacency and is ``hand_57`` of stage d4). The
third
place added bindings to go, join, and climb in the location cases, which the helpers compute from
the places; in the pair cases where ``INSTANCE.1.1.1`` is near ``INSTANCE.1.1.2``, ``BOOLFL.5`` is
true of ``INSTANCE.1.1.2`` alone (its partner has the property) and ``EVENTTYPE1.9`` is legal for it
alone; no other expected value of an earlier case changed.

Since stage d3a of phase (d) the hand world has three more pair fluents between entities, every
one general, not functional, with the initial rate 0, and three links (WM.82): ``PAIRFL.5``
(say, talks to), scoped to the location fluent by ``LINK.1`` (a scope: ``PAIRFL.5`` is included
in ``SAME.PAIRFL.10``, the two at the same place); ``PAIRFL.6`` (say, whispers to), included in
``PAIRFL.5`` by ``LINK.2``; and ``PAIRFL.7`` (say, shouts at), excluded from ``PAIRFL.6`` by
``LINK.3``. The location fluent, the last pair fluent of the symbol table, was renumbered from
``PAIRFL.5`` to ``PAIRFL.8`` for them, with its computed facts; every earlier case keeps its
meaning. Four more two-place event types, every one able for every ordered pair: ``EVENTTYPE2.10``
(talk: adds ``PAIRFL.5(agent, patient)``, with the compiled literal ``SAME.PAIRFL.10(agent,
patient)`` of origin ``scope``), ``EVENTTYPE2.11`` (whisper: adds ``PAIRFL.6(agent, patient)``,
with the compiled literal ``PAIRFL.5(agent, patient)`` of origin ``link``), ``EVENTTYPE2.12``
(shout: adds ``PAIRFL.7(agent, patient)``, with the compiled literal ``NOT PAIRFL.6(agent,
patient)`` of origin ``link``), and ``EVENTTYPE2.13`` (hush: needs ``PAIRFL.5(agent, patient)``
and deletes it, with the compiled effect ``PAIRFL.6(agent, patient) := 0`` of origin ``link``).
Every move (``PLACEEVENTTYPE.1``, ``PLACEEVENTTYPE.3``, and ``PLACEEVENTTYPE.4``) carries the
automatic ending ``END PAIRFL.5(agent)`` of origin ``scope``, which ends every pair of the mover
on ``PAIRFL.5``, as first and as second argument, and on ``PAIRFL.6``, which ``PAIRFL.5``
includes, after every named effect of the step. ``hand_49`` to ``hand_52`` are the stage d3a
fixtures of ``docs/specs/WORLD_PHASE_D.md`` ("Conformance fixtures", items 4 to 7). In every
earlier case no pair of the three holds and the endings end nothing, so no expected value of an
earlier case changed; talk is legal for every ordered pair at one place, shout for every ordered
pair, whisper and hush for none.

Since stage d3b of phase (d) the hand world has two carrying pair fluents between entities
(WM.85), every one general, with the initial rate 0, scoped to the location fluent: ``PAIRFL.8``
(say, holds up: backward functional, carrying ``always`` with the first argument as the carrier,
scoped by ``LINK.4``) and ``PAIRFL.9`` (say, follows: functional, carrying ``conditional`` with
the second argument as the carrier and the condition ``carried.BOOLFL.1``, the follower awake,
scoped by ``LINK.5``). The location fluent was renumbered once more, from ``PAIRFL.8`` to
``PAIRFL.10``, with its computed facts (Jon's ruling WM.113 allows the hand world's relabeling);
every earlier case keeps its meaning. Two more two-place event types, every one able for every
ordered pair: ``EVENTTYPE2.14`` (lift: adds ``PAIRFL.8(agent, patient)``, with the compiled
literals ``NOT SOMEOF.PAIRFL.8(patient)`` of origin ``profile``, since stage d6 ``NOT
CHAIN.PAIRFL.8(patient, agent)`` of origin ``acyclic``, and ``SAME.PAIRFL.10(agent, patient)``
of origin ``scope``) and ``EVENTTYPE2.15`` (follow: adds ``PAIRFL.9(agent, patient)``, with
``NOT SOME.PAIRFL.9(agent)``, ``NOT CHAIN.PAIRFL.9(patient, agent)``, and ``SAME.PAIRFL.10(agent,
patient)``). Every move carries,
after its own literals, the carry literal ``NOT SOMEOF.PAIRFL.8(agent)`` of origin ``carry`` (an
entity held up cannot move by itself; a conditional carrying pair fluent compiles no literal),
the automatic endings ``END PAIRFL.8(agent)`` and ``END PAIRFL.9(agent)`` after ``END
PAIRFL.5(agent)``, and then the carry effects ``CARRY PAIRFL.8(agent)`` and ``CARRY
PAIRFL.9(agent)``: the mover's carry group (every entity it holds up, through chains, and every
follower that is awake, found breadth first) goes to the mover's new place after the named
effects, and the endings end every member's scoped pairs but those between two members.
``hand_53`` to ``hand_56`` are the stage d3b fixtures of ``docs/specs/WORLD_PHASE_D.md``
("Conformance fixtures", items 8, 9, 10, and 14). In every earlier case no pair of the two holds,
so the carry literal holds, the carry groups are the mover alone, and no expected value of an
earlier case changed; lift and follow are legal for every ordered pair at one place.

Since stage d4 of phase (d) the hand world's places lie in space (WM.83): two coordinates,
``PLACECOORDINATE.1`` and ``PLACECOORDINATE.2`` (place scalars in every other respect, after
``PLACESCALARDIM.1`` in the symbol table), put the three places in a line at 0.0, 0.5, and 1.0 on
the first coordinate, and the definition's ``space`` block fixes the distance 0.6, so that
``PLACE.2.1`` is next to both other places and ``PLACE.1.1`` and ``PLACE.2.2`` are not neighbors.
Two computed facts read the symmetric relation ``PLACERELATION.ADJACENT`` over the location
fluent: ``PARTNERS.PAIRFL.10.PLACERELATION.ADJACENT`` (the two entities' places are neighbors;
symmetric, so its literal's key is unordered, WM.112) and ``VIA.PAIRFL.10.PLACERELATION.ADJACENT``
(the entity's place is next to the place). Two more event types: ``PLACEEVENTTYPE.5`` (say, step:
a move with the neighbor literal ``VIA.PAIRFL.10.PLACERELATION.ADJACENT(agent, patient)`` of
origin ``adjacent`` after its compiled literal, then the carry literal, the endings, and the
carry effects of every move) and ``EVENTTYPE2.16`` (say, wave to: needs
``PARTNERS.PAIRFL.10.PLACERELATION.ADJACENT(agent, patient)`` and sets ``BOOLFL.2`` of the
patient). Nothing was renumbered. ``hand_57`` is the stage d4 fixture of
``docs/specs/WORLD_PHASE_D.md`` ("Conformance fixtures", item 2), and ``hand_58`` shows the
symmetric fact holding in both orders and failing after a move. In every earlier case step is
legal toward each neighbor of the agent's place (``PLACE.2.1`` for everyone at ``PLACE.1.1``) and
wave for the ordered pairs at neighboring places (nobody when all share a place), and no other
expected value of an earlier case changed.

Since stage d6 ``PAIRFL.2`` (say, above) is acyclic (``acyclic: true`` in its symbol, WM.81): it
has the chain fact ``CHAIN.PAIRFL.2`` (form 4, asymmetric; say, over), and ``EVENTTYPE2.4`` carries
the compiled literal ``NOT CHAIN.PAIRFL.2(patient, agent)`` of origin ``acyclic`` after its
profile literal, so that no add closes a loop. Two more two-place event types, able for every
ordered pair: ``EVENTTYPE2.17`` (say, tower over: needs ``CHAIN.PAIRFL.2(agent, patient)``, sets
``patient.BOOLFL.2``) and ``EVENTTYPE2.18`` (say, lower: needs ``PAIRFL.2(agent, patient)``,
deletes it). ``hand_59`` to ``hand_61`` are the stage d6 fixtures of ``docs/specs/WORLD_PHASE_D.md``
("Conformance fixtures", items 11, 12, and 15). The carrying pair fluents ``PAIRFL.8`` and
``PAIRFL.9`` are acyclic too, with the chain facts ``CHAIN.PAIRFL.8`` and ``CHAIN.PAIRFL.9`` and
the compiled literal on lift and follow, which closes the gap of WM.120: in ``hand_53``,
``hand_54``, ``hand_55``, and ``hand_56`` nobody can lift, or follow, an entity that holds them
up or follows them, directly or through a chain, and their legal bindings changed so; no other
expected value changed. ``hand_31`` keeps its legal bindings: the pair it starts with blocks the
same add by both literals. Nothing was renumbered.

Every expected value in ``CASES`` (the legal bindings before each step, and the state, the
derived fluents, and the numeric values after it) is typed in by hand, never computed by the
runtime or the brute-force evaluator. This module only assembles the JSON files and fills in the
rule-set identity, which cannot be computed by hand. Run it as ``python tests/world/hand_world.py``
to rewrite the files; ``test_world_fixtures.py`` checks that the committed files are what it
writes.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from semantic_world.world.fixtures import fixture_record, write_fixture
from semantic_world.world.sorts import world_sorts

FOLDER = Path("tests/fixtures/world")

A, B, C = "INSTANCE.1.1.1", "INSTANCE.1.1.2", "INSTANCE.1.2.1"


def signature_of(kind, arity):
    """The signature of a symbol (stage d1): a place for the place features and scalars, an
    entity and a place for a place event type, entities otherwise."""
    if kind in ("place_property", "place_part", "place_scalar", "place_coordinate"):
        return ["place"]
    if kind == "place_event_type":
        return ["entity", "place"]
    return ["entity"] * arity


def sym(label, kind, derived=False, fluent=False, arity=1, rate=None):
    record = {
        "label": label,
        "kind": kind,
        "derived": derived,
        "fluent": fluent,
        "arity": arity,
        "signature": signature_of(kind, arity),
    }
    if fluent:
        record["initial_rate"] = rate
    return record


def numsym(label, drift):
    """A numeric fluent's symbol: the range [0, 1], the fixed initial value 0, and a drift."""
    return {
        "label": label,
        "kind": "numeric_fluent",
        "derived": False,
        "fluent": True,
        "arity": 1,
        "signature": ["entity"],
        "range": [0.0, 1.0],
        "initial": {"kind": "fixed", "value": 0.0},
        "drift": drift,
    }


def pairsym(
    label, symmetry, functional, total=False, backward_functional=False, carry=None, acyclic=False
):
    """A pair fluent's symbol (stage c2a): its profile and the initial rate 0; a location
    fluent (stage c3a) is total, general, and functional, with no initial rate; a backward
    functional pair fluent (stage d2, WM.80) carries ``backward_functional`` true after
    ``functional``, and a pair fluent without the profile has no such key; a carrying pair
    fluent (stage d3b, WM.85) carries its ``carry`` entry (the mode, the carrier, and, for a
    conditional one, the condition) before ``total``; an acyclic one (stage d6, WM.81) carries
    ``acyclic`` true after it."""
    record = {
        "label": label,
        "kind": "pair_fluent",
        "derived": False,
        "fluent": True,
        "arity": 2,
        "signature": ["entity", "place" if total else "entity"],
        "symmetry": symmetry,
        "functional": functional,
    }
    if backward_functional:
        record["backward_functional"] = True
    if carry is not None:
        record["carry"] = carry
    if acyclic:
        record["acyclic"] = True
    record["total"] = total
    record["initial_rate"] = None if total else 0.0
    return record


def carry_entry(mode, carrier, condition=None):
    """The ``carry`` entry of a carrying pair fluent's symbol (stage d3b): ``condition`` is a
    list of ``(role, kind, symbol, value)`` tuples over the roles ``carrier`` and ``carried``."""
    entry = {"mode": mode, "carrier": carrier}
    if condition:
        literals, texts = zip(*(_condition_literal(item) for item in condition), strict=True)
        entry["condition"] = {"literals": list(literals), "expression": " AND ".join(texts)}
    return entry


def samesym(pair_fluent):
    """``SAME`` on a functional pair fluent as a declared computed fact (stage d1, WM.79): form
    1 (partners related) with identity as the relation, two entities, symmetric."""
    return {
        "label": f"SAME.{pair_fluent}",
        "kind": "computed",
        "derived": True,
        "fluent": True,
        "arity": 2,
        "signature": ["entity", "entity"],
        "symmetry": "symmetric",
        "functional": False,
        "total": False,
        "rule": {"form": "partners_related", "pair_fluent": pair_fluent, "relation": None},
    }


def linksym(label, kind, first, second):
    """A link between pair fluents (stage d3a, WM.82): neither a fluent nor derived, over two
    entities; ``link`` is its kind (``scope``, ``inclusion``, or ``exclusion``), ``first`` the
    pair fluent it constrains, ``second`` the pair fluent or computed fact it reads."""
    return {
        "label": label,
        "kind": "link",
        "derived": False,
        "fluent": False,
        "arity": 2,
        "signature": ["entity", "entity"],
        "link": kind,
        "first": first,
        "second": second,
    }


def ending(fluent, role, link):
    """An automatic ending's record (stage d3a): a move ends every pair of the role's entity
    on the scoped pair fluent, as first and as second argument, after every named effect."""
    return {
        "kind": "ending",
        "pair_fluent": fluent,
        "role": role,
        "link": link,
        "origin": "scope",
        "expression": f"END {fluent}({role})",
    }


def carry_effect(fluent, link):
    """A carry effect's record (stage d3b): a move takes the agent's carry group on the
    carrying pair fluent along, after the named effects and before the endings."""
    return {
        "kind": "carry",
        "pair_fluent": fluent,
        "role": "agent",
        "link": link,
        "origin": "carry",
        "expression": f"CARRY {fluent}(agent)",
    }


def computedsym(label, signature, symmetry, rule):
    """A computed fact of forms 1 to 3 (stage d2, WM.79): a derived fluent symbol of the
    label's arity, with its declared profile (never functional or total) and its ``rule``,
    whose keys are the form's: ``relation`` for forms 1 and 3, ``direction`` for forms 2 and
    3, ``feature`` for form 2."""
    return {
        "label": label,
        "kind": "computed",
        "derived": True,
        "fluent": True,
        "arity": len(signature),
        "signature": list(signature),
        "symmetry": symmetry,
        "functional": False,
        "total": False,
        "rule": rule,
    }


WITH_FACT = "SOME.PAIRFL.1.WITH.PROPERTY.1"
"""Form 2: near something with PROPERTY.1 (the row of PAIRFL.1 holds a partner with it)."""
LOWER = "LOWER.PLACESCALARDIM.1"
"""The static relation between places that the hand world's forms 1 and 3 read."""
PARTNERS_FACT = f"PARTNERS.PAIRFL.10.{LOWER}"
"""Form 1: the first entity's place is lower than the second's (say, below)."""
VIA_FACT = f"VIA.PAIRFL.10.{LOWER}"
"""Form 3: the entity's place is lower than the place (say, beneath)."""
ADJACENT = "PLACERELATION.ADJACENT"
"""The symmetric static relation between places of stage d4 (WM.83): two different places
whose coordinates all differ by less than the distance."""
ADJACENT_VIA_FACT = f"VIA.PAIRFL.10.{ADJACENT}"
"""Form 3 over adjacency: the entity's place is next to the place (the neighbor literal of a
move, origin ``adjacent``)."""
ADJACENT_PARTNERS_FACT = f"PARTNERS.PAIRFL.10.{ADJACENT}"
"""Form 1 over adjacency: the two entities' places are next to each other; symmetric, as the
relation is, so its literal's key is unordered (WM.112)."""
CHAIN_FACT = "CHAIN.PAIRFL.2"
"""Form 4 (stage d6, WM.81): one or more pairs of PAIRFL.2 lead from the first entity to the
second (say, over); asymmetric, declared for the acyclic pair fluent."""
SPACE = {
    "dimensions": 2,
    "coordinates": ["PLACECOORDINATE.1", "PLACECOORDINATE.2"],
    "distance": 0.6,
    "distance_setting": 0.6,
    "relation": ADJACENT,
}
"""The hand world's space block (stage d4): two coordinates and a fixed distance of 0.6, under
which PLACE.1.1 (at 0.0, 0.0) and PLACE.2.1 (at 0.5, 0.0) are neighbors, and so are PLACE.2.1
and PLACE.2.2 (at 1.0, 0.0), while PLACE.1.1 and PLACE.2.2 are not."""


CARRY_TEXT = "NOT SOMEOF.PAIRFL.8(agent)"
"""The carry literal of every move (stage d3b): an entity held up cannot move by itself."""


def pairlit(kind, fluent, first, second, value, origin=None, fact=None):
    """A pair literal's record (stage c2a), in a precondition or a condition: ``kind`` is
    ``pair``, ``pair_some``, ``pair_someof``, or ``pair_same``, or (stage d2) ``with``,
    ``partners``, or ``via``, which name their computed ``fact`` after the kind; a one-argument
    kind names its ``role`` (``first``) and a two-argument kind ``first`` and ``second``; a
    compiled literal carries its ``origin``."""
    record = {"kind": kind}
    if fact is not None:
        record["fact"] = fact
    record["pair_fluent"] = fluent
    if second is None:
        record["role"] = first
    else:
        record["first"] = first
        record["second"] = second
    record["value"] = value
    if origin is not None:
        record["origin"] = origin
    return record


def pairtext(kind, fluent, first, second, value, fact=None):
    prefix = {"pair": "", "pair_some": "SOME.", "pair_someof": "SOMEOF.", "pair_same": "SAME."}
    inside = first if second is None else f"{first}, {second}"
    text = f"{prefix[kind]}{fluent}({inside})" if fact is None else f"{fact}({inside})"
    return text if value else f"NOT {text}"


def complit(kind, fact, fluent, first, second, value):
    """A computed literal (stage d2) and its text: ``SOME.PAIRFL.1.WITH.PROPERTY.1(agent)``,
    ``PARTNERS.PAIRFL.10.LOWER.PLACESCALARDIM.1(agent, patient)``."""
    return pairlit(kind, fluent, first, second, value, None, fact), pairtext(
        kind, fluent, first, second, value, fact
    )


def paireff(fluent, first, second, value, condition=None, link=None):
    """A pair effect's record: ``PAIRFL.1(agent, patient) := 1``; a compiled effect of a link
    (stage d3a) carries the origin ``link`` and the link's label after its expression."""
    record = {
        "kind": "pair",
        "pair_fluent": fluent,
        "first": first,
        "second": second,
        "value": value,
        "expression": f"{fluent}({first}, {second}) := {int(value)}",
    }
    if link is not None:
        record["origin"] = "link"
        record["link"] = link
    return _with_condition(record, condition)


CARRY_LITERAL = pairlit("pair_someof", "PAIRFL.8", "agent", None, False, "carry")
MOVE_TAIL = [
    ending("PAIRFL.5", "agent", "LINK.1"),
    ending("PAIRFL.8", "agent", "LINK.4"),
    ending("PAIRFL.9", "agent", "LINK.5"),
    carry_effect("PAIRFL.8", "LINK.4"),
    carry_effect("PAIRFL.9", "LINK.5"),
]
"""What follows a move's own effect since stages d3a and d3b: the automatic endings of the
three scoped pair fluents, in link order, then the carry effects of the two carrying ones."""


def feat(i, key, role, feature):
    return {"index": i, "key": key, "kind": "feature", "role": role, "feature": feature}


def con(i, label):
    return {"index": i, "key": label, "kind": "constraint", "role": "binding", "constraint": label}


def rule(output, scope, family, inputs, table, expression):
    return {
        "output": output,
        "scope": scope,
        "family": family,
        "inputs": inputs,
        "truth_table": table,
        "expression": expression,
    }


def term(literals, complemented):
    return {"literals": literals, "complemented": complemented, "threshold": len(literals)}


def out(output, terms):
    return {"output": output, "terms": terms, "threshold": 1}


def lit(role, fluent, value):
    return {"role": role, "fluent": fluent, "value": value}


def _condition_literal(item):
    """A condition literal's record and text, from ``(role, kind, symbol, value)``, for a
    numeric literal ``(role, "numeric", symbol, operator, threshold)``, or, for a pair literal
    (stage c2a), ``("pair", kind, fluent, first, second, value)``."""
    if item[0] == "pair":
        _, kind, fluent, first, second, value = item
        return pairlit(kind, fluent, first, second, value), pairtext(
            kind, fluent, first, second, value
        )
    if item[1] == "numeric":
        r, _, sym, op, threshold = item
        return {
            "role": r,
            "kind": "numeric",
            "symbol": sym,
            "operator": op,
            "threshold": threshold,
        }, f"{r}.{sym} {op} {threshold!r}"
    r, k, sym, v = item
    return {"role": r, "kind": k, "symbol": sym, "value": v}, (
        f"{r}.{sym}" if v else f"NOT {r}.{sym}"
    )


def eff(role, fluent, value, condition=None):
    """An effect's record; ``condition`` is a list of ``(role, kind, symbol, value)`` tuples, or
    ``(role, "numeric", symbol, operator, threshold)`` for a numeric literal."""
    record = {
        "role": role,
        "fluent": fluent,
        "value": value,
        "expression": f"{role}.{fluent} := {int(value)}",
    }
    return _with_condition(record, condition)


def numeff(role, fluent, operator, amount, condition=None):
    """A numeric effect's record: ``agent.NUMFL.1 += 0.5``."""
    record = {
        "role": role,
        "fluent": fluent,
        "operator": operator,
        "amount": amount,
        "expression": f"{role}.{fluent} {operator} {amount!r}",
    }
    return _with_condition(record, condition)


def _with_condition(record, condition):
    if condition:
        literals, texts = zip(*(_condition_literal(item) for item in condition), strict=True)
        text = " AND ".join(texts)
        record["expression"] = f"when {text} then {record['expression']}"
        record["condition"] = {"literals": list(literals), "expression": text}
    return record


def numlit(role, fluent, operator, threshold):
    """A numeric precondition literal's record."""
    return {"role": role, "fluent": fluent, "operator": operator, "threshold": threshold}


def et(
    label, arity, constraints, pre_literals, pre_text, effects, kind="event_type", place_kind=None
):
    record = {"label": label, "kind": kind}
    if place_kind is not None:
        record["place_kind"] = place_kind  # stage c3b, WM.65: a place event type with dynamics
    record.update(
        arity=arity,
        roles=["agent", "patient"][:arity],
        parent=None,
        level=1,
        features=[],
        explicit=True,
        requirement={
            "constraints": constraints,
            "output": f"REQUIREMENT.{label}",
            "expression": " AND ".join(constraints) or "TRUE",
        },
        precondition={"literals": pre_literals, "expression": pre_text},
        effects=effects,
    )
    return record


DEFINITION = {
    "version": 1,
    "rule_set_id": "",
    "sorts": world_sorts(True).record(),
    "space": dict(SPACE),
    "symbols": [
        sym("PROPERTY.1", "property"),
        sym("PROPERTY.2", "property", derived=True),
        sym("SCALARDIM.1", "scalar"),
        sym("BOOLFL.1", "fluent", fluent=True, rate=0.5),
        sym("BOOLFL.2", "fluent", fluent=True, rate=0.5),
        sym("BOOLFL.3", "fluent", derived=True, fluent=True),
        sym("EVENTTYPE1.1", "event_type"),
        sym("EVENTTYPE1.2", "event_type"),
        sym("EVENTTYPE1.3", "event_type"),
        sym("EVENTTYPE2.1", "event_type", arity=2),
        sym("EVENTTYPE1.4", "event_type"),
        sym("EVENTTYPE1.5", "event_type"),
        numsym("NUMFL.1", 0.0),
        numsym("NUMFL.2", 0.25),
        sym("EVENTTYPE1.6", "event_type"),
        sym("EVENTTYPE1.7", "event_type"),
        sym("EVENTTYPE1.8", "event_type"),
        pairsym("PAIRFL.1", "symmetric", False),
        pairsym("PAIRFL.2", "asymmetric", False, acyclic=True),
        pairsym("PAIRFL.3", "symmetric", True),
        samesym("PAIRFL.3"),
        pairsym("PAIRFL.4", "general", False, backward_functional=True),
        sym("BOOLFL.4", "fluent", derived=True, fluent=True),
        computedsym(
            WITH_FACT,
            ["entity"],
            None,
            {
                "form": "partner_with",
                "pair_fluent": "PAIRFL.1",
                "direction": "forward",
                "feature": "PROPERTY.1",
            },
        ),
        sym("BOOLFL.5", "fluent", derived=True, fluent=True),
        sym("EVENTTYPE2.2", "event_type", arity=2),
        sym("EVENTTYPE2.3", "event_type", arity=2),
        sym("EVENTTYPE2.4", "event_type", arity=2),
        sym("EVENTTYPE2.5", "event_type", arity=2),
        sym("EVENTTYPE2.6", "event_type", arity=2),
        # stage d3a: three linked pair fluents between entities, before the location fluent
        pairsym("PAIRFL.5", "general", False),
        pairsym("PAIRFL.6", "general", False),
        pairsym("PAIRFL.7", "general", False),
        # stage d3b: two carrying pair fluents between entities, before the location fluent
        pairsym(
            "PAIRFL.8",
            "general",
            False,
            backward_functional=True,
            carry=carry_entry("always", "first"),
            acyclic=True,
        ),
        pairsym(
            "PAIRFL.9",
            "general",
            True,
            carry=carry_entry("conditional", "second", [("carried", "fluent", "BOOLFL.1", True)]),
            acyclic=True,
        ),
        samesym("PAIRFL.9"),
        pairsym("PAIRFL.10", "general", True, total=True),
        samesym("PAIRFL.10"),
        linksym("LINK.1", "scope", "PAIRFL.5", "SAME.PAIRFL.10"),
        linksym("LINK.2", "inclusion", "PAIRFL.6", "PAIRFL.5"),
        linksym("LINK.3", "exclusion", "PAIRFL.7", "PAIRFL.6"),
        linksym("LINK.4", "scope", "PAIRFL.8", "SAME.PAIRFL.10"),
        linksym("LINK.5", "scope", "PAIRFL.9", "SAME.PAIRFL.10"),
        sym("EVENTTYPE2.7", "event_type", arity=2),
        sym("PLACEPROPERTY.1", "place_property"),
        sym("PLACEEVENTTYPE.1", "place_event_type", arity=2),
        sym("PLACEEVENTTYPE.2", "place_event_type", arity=2),
        sym("PLACEEVENTTYPE.3", "place_event_type", arity=2),
        # stage d2: a place scalar, the computed facts over the location fluent that read the
        # comparison LOWER on it, and four more event types
        sym("PLACESCALARDIM.1", "place_scalar"),
        # stage d4: the two coordinates, place scalars in every other respect
        sym("PLACECOORDINATE.1", "place_coordinate"),
        sym("PLACECOORDINATE.2", "place_coordinate"),
        computedsym(
            PARTNERS_FACT,
            ["entity", "entity"],
            "asymmetric",
            {"form": "partners_related", "pair_fluent": "PAIRFL.10", "relation": LOWER},
        ),
        computedsym(
            VIA_FACT,
            ["entity", "place"],
            "general",
            {
                "form": "partner_related_to",
                "pair_fluent": "PAIRFL.10",
                "relation": LOWER,
                "direction": "forward",
            },
        ),
        # stage d4: the computed facts over adjacency
        computedsym(
            ADJACENT_PARTNERS_FACT,
            ["entity", "entity"],
            "symmetric",
            {"form": "partners_related", "pair_fluent": "PAIRFL.10", "relation": ADJACENT},
        ),
        computedsym(
            ADJACENT_VIA_FACT,
            ["entity", "place"],
            "general",
            {
                "form": "partner_related_to",
                "pair_fluent": "PAIRFL.10",
                "relation": ADJACENT,
                "direction": "forward",
            },
        ),
        sym("EVENTTYPE1.9", "event_type"),
        sym("EVENTTYPE2.8", "event_type", arity=2),
        sym("EVENTTYPE2.9", "event_type", arity=2),
        sym("PLACEEVENTTYPE.4", "place_event_type", arity=2),
        # stage d3a
        sym("EVENTTYPE2.10", "event_type", arity=2),
        sym("EVENTTYPE2.11", "event_type", arity=2),
        sym("EVENTTYPE2.12", "event_type", arity=2),
        sym("EVENTTYPE2.13", "event_type", arity=2),
        # stage d3b
        sym("EVENTTYPE2.14", "event_type", arity=2),
        sym("EVENTTYPE2.15", "event_type", arity=2),
        # stage d4
        sym("PLACEEVENTTYPE.5", "place_event_type", arity=2),
        sym("EVENTTYPE2.16", "event_type", arity=2),
        # stage d6: the chain facts of the acyclic pair fluents (the carrying ones included)
        computedsym(
            CHAIN_FACT,
            ["entity", "entity"],
            "asymmetric",
            {"form": "chain", "pair_fluent": "PAIRFL.2"},
        ),
        computedsym(
            "CHAIN.PAIRFL.8",
            ["entity", "entity"],
            "asymmetric",
            {"form": "chain", "pair_fluent": "PAIRFL.8"},
        ),
        computedsym(
            "CHAIN.PAIRFL.9",
            ["entity", "entity"],
            "asymmetric",
            {"form": "chain", "pair_fluent": "PAIRFL.9"},
        ),
        sym("EVENTTYPE2.17", "event_type", arity=2),
        sym("EVENTTYPE2.18", "event_type", arity=2),
    ],
    "literals": [
        feat(0, "PROPERTY.1", None, "PROPERTY.1"),
        {"index": 1, "key": "BOOLFL.1", "kind": "fluent", "role": None, "fluent": "BOOLFL.1"},
        {"index": 2, "key": "BOOLFL.2", "kind": "fluent", "role": None, "fluent": "BOOLFL.2"},
        feat(3, "agent.PROPERTY.1", "agent", "PROPERTY.1"),
        feat(4, "agent.PROPERTY.2", "agent", "PROPERTY.2"),
        feat(5, "patient.PROPERTY.1", "patient", "PROPERTY.1"),
        {
            "index": 6,
            "key": "agent.SCALARDIM.1-patient.SCALARDIM.1>0.0000",
            "kind": "comparison",
            "role": "binding",
            "agent_scalar": "SCALARDIM.1",
            "patient_scalar": "SCALARDIM.1",
            "operator": ">",
            "low": 0.0,
            "high": None,
        },
        con(7, "CONSTRAINT.EVENTTYPE1.1"),
        con(8, "CONSTRAINT.EVENTTYPE1.2"),
        con(9, "CONSTRAINT.EVENTTYPE2.1"),
        {
            "index": 10,
            "key": "SOME.PAIRFL.1",
            "kind": "pair_some",
            "role": None,
            "pair_fluent": "PAIRFL.1",
        },
        feat(11, "patient.PLACEPROPERTY.1", "patient", "PLACEPROPERTY.1"),
        con(12, "CONSTRAINT.PLACEEVENTTYPE.2.1"),
        {
            "index": 13,
            "key": WITH_FACT,
            "kind": "with",
            "role": None,
            "fact": WITH_FACT,
            "pair_fluent": "PAIRFL.1",
        },
    ],
    "rules": [
        rule("PROPERTY.2", "entity", "hand", [0], "10", "NOT PROPERTY.1"),
        rule("BOOLFL.3", "entity", "hand", [1, 2], "0001", "BOOLFL.1 AND BOOLFL.2"),
        rule("CONSTRAINT.EVENTTYPE1.1", "binding", "hand", [3], "01", "agent.PROPERTY.1"),
        rule("CONSTRAINT.EVENTTYPE1.2", "binding", "hand", [4], "01", "agent.PROPERTY.2"),
        rule(
            "CONSTRAINT.EVENTTYPE2.1",
            "binding",
            "hand",
            [3, 5, 6],
            "00000100",
            "agent.PROPERTY.1 AND NOT patient.PROPERTY.1 AND agent.SCALARDIM.1 - "
            "patient.SCALARDIM.1 > 0.0",
        ),
        rule(
            "REQUIREMENT.EVENTTYPE1.1",
            "binding",
            "requirement",
            [7],
            "01",
            "CONSTRAINT.EVENTTYPE1.1",
        ),
        rule(
            "REQUIREMENT.EVENTTYPE1.2",
            "binding",
            "requirement",
            [8],
            "01",
            "CONSTRAINT.EVENTTYPE1.2",
        ),
        rule("REQUIREMENT.EVENTTYPE1.3", "binding", "requirement", [], "1", "TRUE"),
        rule(
            "REQUIREMENT.EVENTTYPE2.1",
            "binding",
            "requirement",
            [9],
            "01",
            "CONSTRAINT.EVENTTYPE2.1",
        ),
        rule("REQUIREMENT.EVENTTYPE1.4", "binding", "requirement", [], "1", "TRUE"),
        rule("REQUIREMENT.EVENTTYPE1.5", "binding", "requirement", [], "1", "TRUE"),
        rule("REQUIREMENT.EVENTTYPE1.6", "binding", "requirement", [], "1", "TRUE"),
        rule("REQUIREMENT.EVENTTYPE1.7", "binding", "requirement", [], "1", "TRUE"),
        rule("REQUIREMENT.EVENTTYPE1.8", "binding", "requirement", [], "1", "TRUE"),
        rule("BOOLFL.4", "entity", "hand", [10], "01", "SOME.PAIRFL.1"),
        rule("REQUIREMENT.EVENTTYPE2.2", "binding", "requirement", [], "1", "TRUE"),
        rule("REQUIREMENT.EVENTTYPE2.3", "binding", "requirement", [], "1", "TRUE"),
        rule("REQUIREMENT.EVENTTYPE2.4", "binding", "requirement", [], "1", "TRUE"),
        rule("REQUIREMENT.EVENTTYPE2.5", "binding", "requirement", [], "1", "TRUE"),
        rule("REQUIREMENT.EVENTTYPE2.6", "binding", "requirement", [], "1", "TRUE"),
        rule("REQUIREMENT.EVENTTYPE2.7", "binding", "requirement", [], "1", "TRUE"),
        rule(
            "CONSTRAINT.PLACEEVENTTYPE.2.1",
            "place_binding",
            "hand",
            [11],
            "01",
            "patient.PLACEPROPERTY.1",
        ),
        rule("REQUIREMENT.PLACEEVENTTYPE.1", "place_binding", "requirement", [], "1", "TRUE"),
        rule(
            "REQUIREMENT.PLACEEVENTTYPE.2",
            "place_binding",
            "requirement",
            [12],
            "01",
            "CONSTRAINT.PLACEEVENTTYPE.2.1",
        ),
        rule("REQUIREMENT.PLACEEVENTTYPE.3", "place_binding", "requirement", [], "1", "TRUE"),
        rule("BOOLFL.5", "entity", "hand", [13], "01", WITH_FACT),
        rule("REQUIREMENT.EVENTTYPE1.9", "binding", "requirement", [], "1", "TRUE"),
        rule("REQUIREMENT.EVENTTYPE2.8", "binding", "requirement", [], "1", "TRUE"),
        rule("REQUIREMENT.EVENTTYPE2.9", "binding", "requirement", [], "1", "TRUE"),
        rule("REQUIREMENT.PLACEEVENTTYPE.4", "place_binding", "requirement", [], "1", "TRUE"),
        rule("REQUIREMENT.EVENTTYPE2.10", "binding", "requirement", [], "1", "TRUE"),
        rule("REQUIREMENT.EVENTTYPE2.11", "binding", "requirement", [], "1", "TRUE"),
        rule("REQUIREMENT.EVENTTYPE2.12", "binding", "requirement", [], "1", "TRUE"),
        rule("REQUIREMENT.EVENTTYPE2.13", "binding", "requirement", [], "1", "TRUE"),
        rule("REQUIREMENT.EVENTTYPE2.14", "binding", "requirement", [], "1", "TRUE"),
        rule("REQUIREMENT.EVENTTYPE2.15", "binding", "requirement", [], "1", "TRUE"),
        rule("REQUIREMENT.PLACEEVENTTYPE.5", "place_binding", "requirement", [], "1", "TRUE"),
        rule("REQUIREMENT.EVENTTYPE2.16", "binding", "requirement", [], "1", "TRUE"),
        rule("REQUIREMENT.EVENTTYPE2.17", "binding", "requirement", [], "1", "TRUE"),
        rule("REQUIREMENT.EVENTTYPE2.18", "binding", "requirement", [], "1", "TRUE"),
    ],
    "layers": [
        {
            "scope": "entity",
            "layer": 1,
            "terms": [
                term([0], [True]),
                term([1, 2], [False, False]),
                term([10], [False]),
                term([13], [False]),
            ],
            "outputs": [
                out("PROPERTY.2", [0]),
                out("BOOLFL.3", [1]),
                out("BOOLFL.4", [2]),
                out("BOOLFL.5", [3]),
            ],
        },
        {
            "scope": "binding",
            "layer": 1,
            "terms": [
                term([3], [False]),
                term([4], [False]),
                term([3, 5, 6], [False, True, False]),
                term([], []),
                term([], []),
                term([], []),
                term([], []),
                term([], []),
                term([], []),
                term([], []),
                term([], []),
                term([], []),
                term([], []),
                term([], []),
                term([], []),
                term([], []),
                term([], []),
                term([], []),
                term([], []),
                term([], []),
                term([], []),
                term([], []),
                term([], []),
                term([], []),
                term([], []),
                term([], []),
                term([], []),
            ],
            "outputs": [
                out("CONSTRAINT.EVENTTYPE1.1", [0]),
                out("CONSTRAINT.EVENTTYPE1.2", [1]),
                out("CONSTRAINT.EVENTTYPE2.1", [2]),
                out("REQUIREMENT.EVENTTYPE1.3", [3]),
                out("REQUIREMENT.EVENTTYPE1.4", [4]),
                out("REQUIREMENT.EVENTTYPE1.5", [5]),
                out("REQUIREMENT.EVENTTYPE1.6", [6]),
                out("REQUIREMENT.EVENTTYPE1.7", [7]),
                out("REQUIREMENT.EVENTTYPE1.8", [8]),
                out("REQUIREMENT.EVENTTYPE2.2", [9]),
                out("REQUIREMENT.EVENTTYPE2.3", [10]),
                out("REQUIREMENT.EVENTTYPE2.4", [11]),
                out("REQUIREMENT.EVENTTYPE2.5", [12]),
                out("REQUIREMENT.EVENTTYPE2.6", [13]),
                out("REQUIREMENT.EVENTTYPE2.7", [14]),
                out("REQUIREMENT.EVENTTYPE1.9", [15]),
                out("REQUIREMENT.EVENTTYPE2.8", [16]),
                out("REQUIREMENT.EVENTTYPE2.9", [17]),
                out("REQUIREMENT.EVENTTYPE2.10", [18]),
                out("REQUIREMENT.EVENTTYPE2.11", [19]),
                out("REQUIREMENT.EVENTTYPE2.12", [20]),
                out("REQUIREMENT.EVENTTYPE2.13", [21]),
                out("REQUIREMENT.EVENTTYPE2.14", [22]),
                out("REQUIREMENT.EVENTTYPE2.15", [23]),
                out("REQUIREMENT.EVENTTYPE2.16", [24]),
                out("REQUIREMENT.EVENTTYPE2.17", [25]),
                out("REQUIREMENT.EVENTTYPE2.18", [26]),
            ],
        },
        {
            "scope": "binding",
            "layer": 2,
            "terms": [term([7], [False]), term([8], [False]), term([9], [False])],
            "outputs": [
                out("REQUIREMENT.EVENTTYPE1.1", [0]),
                out("REQUIREMENT.EVENTTYPE1.2", [1]),
                out("REQUIREMENT.EVENTTYPE2.1", [2]),
            ],
        },
        {
            "scope": "place_binding",
            "layer": 1,
            "terms": [
                term([11], [False]),
                term([], []),
                term([], []),
                term([], []),
                term([], []),
            ],
            "outputs": [
                out("CONSTRAINT.PLACEEVENTTYPE.2.1", [0]),
                out("REQUIREMENT.PLACEEVENTTYPE.1", [1]),
                out("REQUIREMENT.PLACEEVENTTYPE.3", [2]),
                out("REQUIREMENT.PLACEEVENTTYPE.4", [3]),
                out("REQUIREMENT.PLACEEVENTTYPE.5", [4]),
            ],
        },
        {
            "scope": "place_binding",
            "layer": 2,
            "terms": [term([12], [False])],
            "outputs": [out("REQUIREMENT.PLACEEVENTTYPE.2", [0])],
        },
    ],
    "event_types": [
        et(
            "EVENTTYPE1.1",
            1,
            ["CONSTRAINT.EVENTTYPE1.1"],
            [lit("agent", "BOOLFL.1", False)],
            "NOT agent.BOOLFL.1",
            [eff("agent", "BOOLFL.1", True)],
        ),
        et(
            "EVENTTYPE1.2",
            1,
            ["CONSTRAINT.EVENTTYPE1.2"],
            [lit("agent", "BOOLFL.3", True)],
            "agent.BOOLFL.3",
            [eff("agent", "BOOLFL.2", False)],
        ),
        et("EVENTTYPE1.3", 1, [], [], "TRUE", [eff("agent", "BOOLFL.1", False)]),
        et(
            "EVENTTYPE2.1",
            2,
            ["CONSTRAINT.EVENTTYPE2.1"],
            [lit("agent", "BOOLFL.1", True)],
            "agent.BOOLFL.1",
            [eff("patient", "BOOLFL.2", True)],
        ),
        et(
            "EVENTTYPE1.4",
            1,
            [],
            [],
            "TRUE",
            [eff("agent", "BOOLFL.2", True, [("agent", "feature", "PROPERTY.1", True)])],
        ),
        et(
            "EVENTTYPE1.5",
            1,
            [],
            [],
            "TRUE",
            [eff("agent", "BOOLFL.2", False, [("agent", "fluent", "BOOLFL.3", True)])],
        ),
        et("EVENTTYPE1.6", 1, [], [], "TRUE", [numeff("agent", "NUMFL.1", "+=", 0.5)]),
        et(
            "EVENTTYPE1.7",
            1,
            [],
            [numlit("agent", "NUMFL.1", ">", 0.5)],
            "agent.NUMFL.1 > 0.5",
            [numeff("agent", "NUMFL.2", "-=", 0.5)],
        ),
        et(
            "EVENTTYPE1.8",
            1,
            [],
            [],
            "TRUE",
            [eff("agent", "BOOLFL.2", True, [("agent", "numeric", "NUMFL.1", ">", 0.5)])],
        ),
        et("EVENTTYPE2.2", 2, [], [], "TRUE", [paireff("PAIRFL.1", "agent", "patient", True)]),
        et(
            "EVENTTYPE2.3",
            2,
            [],
            [pairlit("pair", "PAIRFL.1", "agent", "patient", True)],
            "PAIRFL.1(agent, patient)",
            [paireff("PAIRFL.1", "agent", "patient", False)],
        ),
        et(
            "EVENTTYPE2.4",
            2,
            [],
            [
                pairlit("pair", "PAIRFL.2", "patient", "agent", False, "profile"),
                # stage d6: the acyclic profile's compiled literal, after the profile literal
                pairlit("chain", "PAIRFL.2", "patient", "agent", False, "acyclic", CHAIN_FACT),
            ],
            "NOT PAIRFL.2(patient, agent) AND NOT CHAIN.PAIRFL.2(patient, agent)",
            [paireff("PAIRFL.2", "agent", "patient", True)],
        ),
        et(
            "EVENTTYPE2.5",
            2,
            [],
            [
                pairlit("pair_some", "PAIRFL.3", "agent", None, False, "profile"),
                pairlit("pair_some", "PAIRFL.3", "patient", None, False, "profile"),
            ],
            "NOT SOME.PAIRFL.3(agent) AND NOT SOME.PAIRFL.3(patient)",
            [paireff("PAIRFL.3", "agent", "patient", True)],
        ),
        et(
            "EVENTTYPE2.6",
            2,
            [],
            [],
            "TRUE",
            [
                eff(
                    "patient",
                    "BOOLFL.2",
                    True,
                    [("pair", "pair", "PAIRFL.1", "agent", "patient", True)],
                )
            ],
        ),
        et(
            "EVENTTYPE2.7",
            2,
            [],
            [pairlit("pair_same", "PAIRFL.10", "agent", "patient", True)],
            "SAME.PAIRFL.10(agent, patient)",
            [eff("patient", "BOOLFL.2", True)],
        ),
        et(
            "PLACEEVENTTYPE.1",
            2,
            [],
            [pairlit("pair", "PAIRFL.10", "agent", "patient", False, "move"), CARRY_LITERAL],
            "NOT PAIRFL.10(agent, patient) AND " + CARRY_TEXT,
            [paireff("PAIRFL.10", "agent", "patient", True), *MOVE_TAIL],
            kind="place_event_type",
            place_kind="move",
        ),
        et(
            "PLACEEVENTTYPE.2",
            2,
            ["CONSTRAINT.PLACEEVENTTYPE.2.1"],
            [pairlit("pair", "PAIRFL.10", "agent", "patient", True, "act")],
            "PAIRFL.10(agent, patient)",
            [eff("agent", "BOOLFL.1", False)],
            kind="place_event_type",
            place_kind="act",
        ),
        et(
            "PLACEEVENTTYPE.3",
            2,
            [],
            [
                pairlit("pair_someof", "PAIRFL.10", "patient", None, True),
                pairlit("pair", "PAIRFL.10", "agent", "patient", False, "move"),
                CARRY_LITERAL,
            ],
            "SOMEOF.PAIRFL.10(patient) AND NOT PAIRFL.10(agent, patient) AND " + CARRY_TEXT,
            [paireff("PAIRFL.10", "agent", "patient", True), *MOVE_TAIL],
            kind="place_event_type",
            place_kind="move",
        ),
        # stage d2
        et(
            "EVENTTYPE1.9",
            1,
            [],
            [complit("with", WITH_FACT, "PAIRFL.1", "agent", None, True)[0]],
            complit("with", WITH_FACT, "PAIRFL.1", "agent", None, True)[1],
            [eff("agent", "BOOLFL.2", True)],
        ),
        et(
            "EVENTTYPE2.8",
            2,
            [],
            [pairlit("pair_someof", "PAIRFL.4", "patient", None, False, "profile")],
            "NOT SOMEOF.PAIRFL.4(patient)",
            [paireff("PAIRFL.4", "agent", "patient", True)],
        ),
        et(
            "EVENTTYPE2.9",
            2,
            [],
            [complit("partners", PARTNERS_FACT, "PAIRFL.10", "agent", "patient", True)[0]],
            complit("partners", PARTNERS_FACT, "PAIRFL.10", "agent", "patient", True)[1],
            [eff("patient", "BOOLFL.2", True)],
        ),
        et(
            "PLACEEVENTTYPE.4",
            2,
            [],
            [
                complit("via", VIA_FACT, "PAIRFL.10", "agent", "patient", True)[0],
                pairlit("pair", "PAIRFL.10", "agent", "patient", False, "move"),
                CARRY_LITERAL,
            ],
            complit("via", VIA_FACT, "PAIRFL.10", "agent", "patient", True)[1]
            + " AND NOT PAIRFL.10(agent, patient) AND "
            + CARRY_TEXT,
            [paireff("PAIRFL.10", "agent", "patient", True), *MOVE_TAIL],
            kind="place_event_type",
            place_kind="move",
        ),
        # stage d3a
        et(
            "EVENTTYPE2.10",
            2,
            [],
            [pairlit("pair_same", "PAIRFL.10", "agent", "patient", True, "scope")],
            "SAME.PAIRFL.10(agent, patient)",
            [paireff("PAIRFL.5", "agent", "patient", True)],
        ),
        et(
            "EVENTTYPE2.11",
            2,
            [],
            [pairlit("pair", "PAIRFL.5", "agent", "patient", True, "link")],
            "PAIRFL.5(agent, patient)",
            [paireff("PAIRFL.6", "agent", "patient", True)],
        ),
        et(
            "EVENTTYPE2.12",
            2,
            [],
            [pairlit("pair", "PAIRFL.6", "agent", "patient", False, "link")],
            "NOT PAIRFL.6(agent, patient)",
            [paireff("PAIRFL.7", "agent", "patient", True)],
        ),
        et(
            "EVENTTYPE2.13",
            2,
            [],
            [pairlit("pair", "PAIRFL.5", "agent", "patient", True)],
            "PAIRFL.5(agent, patient)",
            [
                paireff("PAIRFL.5", "agent", "patient", False),
                paireff("PAIRFL.6", "agent", "patient", False, link="LINK.2"),
            ],
        ),
        # stage d3b
        et(
            "EVENTTYPE2.14",
            2,
            [],
            [
                pairlit("pair_someof", "PAIRFL.8", "patient", None, False, "profile"),
                pairlit(
                    "chain", "PAIRFL.8", "patient", "agent", False, "acyclic", "CHAIN.PAIRFL.8"
                ),
                pairlit("pair_same", "PAIRFL.10", "agent", "patient", True, "scope"),
            ],
            "NOT SOMEOF.PAIRFL.8(patient) AND NOT CHAIN.PAIRFL.8(patient, agent) AND "
            "SAME.PAIRFL.10(agent, patient)",
            [paireff("PAIRFL.8", "agent", "patient", True)],
        ),
        et(
            "EVENTTYPE2.15",
            2,
            [],
            [
                pairlit("pair_some", "PAIRFL.9", "agent", None, False, "profile"),
                pairlit(
                    "chain", "PAIRFL.9", "patient", "agent", False, "acyclic", "CHAIN.PAIRFL.9"
                ),
                pairlit("pair_same", "PAIRFL.10", "agent", "patient", True, "scope"),
            ],
            "NOT SOME.PAIRFL.9(agent) AND NOT CHAIN.PAIRFL.9(patient, agent) AND "
            "SAME.PAIRFL.10(agent, patient)",
            [paireff("PAIRFL.9", "agent", "patient", True)],
        ),
        # stage d4: a move to a neighboring place, and an event type between entities at
        # neighboring places
        et(
            "PLACEEVENTTYPE.5",
            2,
            [],
            [
                pairlit("pair", "PAIRFL.10", "agent", "patient", False, "move"),
                pairlit(
                    "via", "PAIRFL.10", "agent", "patient", True, "adjacent", ADJACENT_VIA_FACT
                ),
                CARRY_LITERAL,
            ],
            "NOT PAIRFL.10(agent, patient) AND "
            + pairtext("via", "PAIRFL.10", "agent", "patient", True, ADJACENT_VIA_FACT)
            + " AND "
            + CARRY_TEXT,
            [paireff("PAIRFL.10", "agent", "patient", True), *MOVE_TAIL],
            kind="place_event_type",
            place_kind="move",
        ),
        et(
            "EVENTTYPE2.16",
            2,
            [],
            [complit("partners", ADJACENT_PARTNERS_FACT, "PAIRFL.10", "agent", "patient", True)[0]],
            complit("partners", ADJACENT_PARTNERS_FACT, "PAIRFL.10", "agent", "patient", True)[1],
            [eff("patient", "BOOLFL.2", True)],
        ),
        # stage d6: tower over (reads the chain fact) and lower (deletes a pair of PAIRFL.2)
        et(
            "EVENTTYPE2.17",
            2,
            [],
            [complit("chain", CHAIN_FACT, "PAIRFL.2", "agent", "patient", True)[0]],
            complit("chain", CHAIN_FACT, "PAIRFL.2", "agent", "patient", True)[1],
            [eff("patient", "BOOLFL.2", True)],
        ),
        et(
            "EVENTTYPE2.18",
            2,
            [],
            [pairlit("pair", "PAIRFL.2", "agent", "patient", True)],
            "PAIRFL.2(agent, patient)",
            [paireff("PAIRFL.2", "agent", "patient", False)],
        ),
    ],
}

ENTITIES = [
    {"label": A, "leaf": "CATEGORY.1.1", "PROPERTY.1": 1, "SCALARDIM.1": 1.0},
    {"label": B, "leaf": "CATEGORY.1.1", "PROPERTY.1": 0, "SCALARDIM.1": 0.5},
    {"label": C, "leaf": "CATEGORY.1.2", "PROPERTY.1": 1, "SCALARDIM.1": 0.25},
]

P, Q, R = "PLACE.1.1", "PLACE.2.1", "PLACE.2.2"
PLACES = [
    {
        "label": P,
        "leaf": "PLACECATEGORY.1",
        "PLACEPROPERTY.1": 1,
        "PLACESCALARDIM.1": 0.5,
        "PLACECOORDINATE.1": 0.0,
        "PLACECOORDINATE.2": 0.0,
    },
    {
        "label": Q,
        "leaf": "PLACECATEGORY.2",
        "PLACEPROPERTY.1": 0,
        "PLACESCALARDIM.1": 1.0,
        "PLACECOORDINATE.1": 0.5,
        "PLACECOORDINATE.2": 0.0,
    },
    {
        "label": R,
        "leaf": "PLACECATEGORY.2",
        "PLACEPROPERTY.1": 0,
        "PLACESCALARDIM.1": 0.25,
        "PLACECOORDINATE.1": 1.0,
        "PLACECOORDINATE.2": 0.0,
    },
]
HEIGHT = {P: 0.5, Q: 1.0, R: 0.25}
"""Each place's PLACESCALARDIM.1 (say, height): PLACE.2.1 is the highest, PLACE.2.2 the lowest."""
NEIGHBORS = {P: (Q,), Q: (P, R), R: (Q,)}
"""Each place's neighbors (stage d4): the places in a line at 0.0, 0.5, and 1.0 with the
distance 0.6, so PLACE.2.1 is next to both others and they are not next to each other."""

B1, B2, B3, B4, B5 = "BOOLFL.1", "BOOLFL.2", "BOOLFL.3", "BOOLFL.4", "BOOLFL.5"
N1, N2 = "NUMFL.1", "NUMFL.2"
P1, P2, P3, P4, P10 = "PAIRFL.1", "PAIRFL.2", "PAIRFL.3", "PAIRFL.4", "PAIRFL.10"
P5, P6, P7 = "PAIRFL.5", "PAIRFL.6", "PAIRFL.7"
"""The linked pair fluents of stage d3a: talks to (scoped), whispers to (included in talks to),
and shouts at (excluded from whispers to)."""
P8, P9 = "PAIRFL.8", "PAIRFL.9"
"""The carrying pair fluents of stage d3b: holds up (always, the first argument carries) and
follows (conditional on the follower being awake, the second argument carries)."""
ALL = [{"agent": A}, {"agent": B}, {"agent": C}]
AB = [{"agent": A, "patient": B}]
PAIRS = [(A, B), (A, C), (B, A), (B, C), (C, A), (C, B)]
"""Every ordered pair of distinct entities, by agent then patient, in entity order."""
ALL6 = [{"agent": x, "patient": y} for x, y in PAIRS]


def at(a, b, c):
    """The initial places of the three entities on the location fluent (stage c3a)."""
    return {A: {P10: a}, B: {P10: b}, C: {P10: c}}


def located(a, b, c):
    """The location pairs of the three entities, as a fixture lists them after a step: after
    the pairs of the pair fluents between entities, in entity order."""
    return [[P10, A, a], [P10, B, b], [P10, C, c]]


ALL_AT_P = at(P, P, P)
AT_P = located(P, P, P)
GO_FROM_P = [{"agent": x, "patient": q} for x in (A, B, C) for q in (Q, R)]
"""Go (PLACEEVENTTYPE.1) with everyone at PLACE.1.1: each entity can go to either other place
(stage d2 added PLACE.2.2)."""
REST_AT_P = [{"agent": x, "patient": P} for x in (A, B, C)]
"""Rest (PLACEEVENTTYPE.2) with everyone at PLACE.1.1: legal at the place, which has the
property; never at PLACE.2.1 or PLACE.2.2, which lack it."""
CLIMB_FROM_P = [{"agent": x, "patient": Q} for x in (A, B, C)]
"""Climb (PLACEEVENTTYPE.4, stage d2) with everyone at PLACE.1.1: each entity can climb to
PLACE.2.1, the one higher place, and not to PLACE.2.2, which is lower."""
STEP_FROM_P = [{"agent": x, "patient": Q} for x in (A, B, C)]
"""Step (PLACEEVENTTYPE.5, stage d4) with everyone at PLACE.1.1: each entity can step to
PLACE.2.1, the one neighbor of PLACE.1.1, and not to PLACE.2.2."""


def bindings(pairs):
    return [{"agent": x, "patient": y} for x, y in pairs]


def ev(label, agent, patient=None):
    binding = {"agent": agent} if patient is None else {"agent": agent, "patient": patient}
    return {"event_type": label, "binding": binding}


def legal(
    e11,
    e12,
    e21,
    e17=(),
    e23=(),
    e24=PAIRS,
    e25=PAIRS,
    go=GO_FROM_P,
    rest=REST_AT_P,
    join=(),
    meet=ALL6,
    e19=(),
    e28=PAIRS,
    e29=(),
    climb=CLIMB_FROM_P,
    talk=ALL6,
    whisper=(),
    shout=PAIRS,
    hush=(),
    lift=ALL6,
    follow=ALL6,
    step=STEP_FROM_P,
    wave=(),
    tower=(),
    lower=(),
):
    """The legal bindings before a step. EVENTTYPE1.3, EVENTTYPE1.4, EVENTTYPE1.5, EVENTTYPE1.6,
    and EVENTTYPE1.8 are always able and have no precondition, so every entity is a legal agent
    of each; a condition never bears on legality. EVENTTYPE1.7 is legal for the entities whose
    NUMFL.1 is above 0.5, strictly (``e17``). The pair event types (stage c2a) are able for every
    ordered pair: EVENTTYPE2.2 and EVENTTYPE2.6 have no precondition, so every ordered pair is
    legal; EVENTTYPE2.3 is legal where the agent is near the patient (``e23``); EVENTTYPE2.4
    where the patient is not above the agent (``e24``); and EVENTTYPE2.5 where neither has a
    partner (``e25``). With no pair at all, every ordered pair is legal for the last two. The
    location event types (stage c3a) default to everyone at PLACE.1.1: go (``go``) to the other
    place for everyone, rest (``rest``) at PLACE.1.1 for everyone, join (``join``) for nobody,
    because PLACE.2.1 and PLACE.2.2 are empty, and meet (``meet``) for every ordered pair,
    because all share a place. The event types of stage d2: EVENTTYPE1.9 is legal for the
    entities near one with PROPERTY.1 (``e19``: nobody without a pair of PAIRFL.1), EVENTTYPE2.8
    where the patient's column of PAIRFL.4 is empty (``e28``: every ordered pair without a pair
    of PAIRFL.4), EVENTTYPE2.9 where the agent's place is lower than the patient's (``e29``:
    nobody when all share a place), and climb (``climb``) toward a higher place. The event
    types of stage d3a: talk (``talk``, EVENTTYPE2.10) is legal for the ordered pairs at one
    place, its scope's compiled literal (every ordered pair when all share a place); whisper
    (``whisper``, EVENTTYPE2.11) where the agent talks to the patient, its inclusion's compiled
    literal (nobody without a pair of PAIRFL.5); shout (``shout``, EVENTTYPE2.12) where the agent
    does not whisper to the patient, its exclusion's compiled literal (every ordered pair without
    a pair of PAIRFL.6); and hush (``hush``, EVENTTYPE2.13) where the agent talks to the
    patient. The event types of stage d3b: lift (``lift``, EVENTTYPE2.14) is legal for the
    ordered pairs at one place whose patient nobody holds up, and follow (``follow``,
    EVENTTYPE2.15) for those at one place whose agent follows nobody (every ordered pair when
    all share a place and no pair holds). The event types of stage d4: step (``step``,
    PLACEEVENTTYPE.5) is legal toward a neighbor of the agent's place (PLACE.2.1 for everyone at
    PLACE.1.1), and wave (``wave``, EVENTTYPE2.16) for the ordered pairs at neighboring places
    (nobody when all share a place). The event types of stage d6: tower over (``tower``,
    EVENTTYPE2.17) is legal where a chain of PAIRFL.2 leads from the agent to the patient, and
    lower (``lower``, EVENTTYPE2.18) where the agent is above the patient (nobody without a pair
    of PAIRFL.2); EVENTTYPE2.4 (``e24``) is also blocked where a chain leads from the patient to
    the agent."""
    return {
        "EVENTTYPE1.1": [{"agent": x} for x in e11],
        "EVENTTYPE1.2": [{"agent": x} for x in e12],
        "EVENTTYPE1.3": ALL,
        "EVENTTYPE2.1": AB if e21 else [],
        "EVENTTYPE1.4": ALL,
        "EVENTTYPE1.5": ALL,
        "EVENTTYPE1.6": ALL,
        "EVENTTYPE1.7": [{"agent": x} for x in e17],
        "EVENTTYPE1.8": ALL,
        "EVENTTYPE2.2": ALL6,
        "EVENTTYPE2.3": bindings(e23),
        "EVENTTYPE2.4": bindings(e24),
        "EVENTTYPE2.5": bindings(e25),
        "EVENTTYPE2.6": ALL6,
        "EVENTTYPE2.7": list(meet),
        "PLACEEVENTTYPE.1": list(go),
        "PLACEEVENTTYPE.2": list(rest),
        "PLACEEVENTTYPE.3": list(join),
        "EVENTTYPE1.9": [{"agent": x} for x in e19],
        "EVENTTYPE2.8": bindings(e28),
        "EVENTTYPE2.9": bindings(e29),
        "PLACEEVENTTYPE.4": list(climb),
        "EVENTTYPE2.10": list(talk),
        "EVENTTYPE2.11": bindings(whisper),
        "EVENTTYPE2.12": bindings(shout),
        "EVENTTYPE2.13": bindings(hush),
        "EVENTTYPE2.14": list(lift),
        "EVENTTYPE2.15": list(follow),
        "PLACEEVENTTYPE.5": list(step),
        "EVENTTYPE2.16": bindings(wave),
        "EVENTTYPE2.17": bindings(tower),
        "EVENTTYPE2.18": bindings(lower),
    }


def state(a, b, c):
    return {A: a, B: b, C: c}


def numeric(a, b, c):
    """The numeric values of the three entities, each ``(NUMFL.1, NUMFL.2)``."""
    return {A: {N1: a[0], N2: a[1]}, B: {N1: b[0], N2: b[1]}, C: {N1: c[0], N2: c[1]}}


ZERO = numeric((0.0, 0.0), (0.0, 0.0), (0.0, 0.0))


def drifted(k):
    """The numeric values after step k of a case of phases (a) and (b1): every entity started
    at 0 on both fluents, NUMFL.1 does not drift, and NUMFL.2 rose by 0.25 at each step."""
    return numeric((0.0, 0.25 * k), (0.0, 0.25 * k), (0.0, 0.25 * k))


CASES = [
    (
        "hand_01_no_event",
        "A fluent with no event: a step with no events leaves every base fluent as it was; "
        "derived fluents are recomputed and nothing changes.",
        state([B2], [B1, B2], [B1]),
        [
            {
                "events": [],
                "legal": legal([A], [B], False),
                "derived": state([], [B3], []),
                "state": state([B2], [B1, B2], [B1]),
            }
        ],
        None,
    ),
    (
        "hand_02_effect_sets",
        "An effect sets a fluent: EVENTTYPE1.1 sets BOOLFL.1 of INSTANCE.1.1.1 from 0 to 1.",
        state([], [B1], [B1]),
        [
            {
                "events": [ev("EVENTTYPE1.1", A)],
                "legal": legal([A], [], False),
                "derived": state([], [], []),
                "state": state([B1], [B1], [B1]),
            }
        ],
        None,
    ),
    (
        "hand_03_effect_clears",
        "An effect clears a fluent: EVENTTYPE1.2 sets BOOLFL.2 of INSTANCE.1.1.2 from 1 to 0, so "
        "its derived BOOLFL.3 goes false too.",
        state([], [B1, B2], []),
        [
            {
                "events": [ev("EVENTTYPE1.2", B)],
                "legal": legal([A, C], [B], False),
                "derived": state([], [], []),
                "state": state([], [B1], []),
            }
        ],
        None,
    ),
    (
        "hand_04_effect_no_change",
        "An effect sets a fluent that is already true: EVENTTYPE2.1 sets BOOLFL.2 of "
        "INSTANCE.1.1.2, which is 1 already; the state does not change.",
        state([B1], [B2], []),
        [
            {
                "events": [ev("EVENTTYPE2.1", A, B)],
                "legal": legal([C], [], True),
                "derived": state([], [], []),
                "state": state([B1], [B2], []),
            }
        ],
        None,
    ),
    (
        "hand_05_derived_changes",
        "A derived fluent changes because a base fluent changed: BOOLFL.3 is BOOLFL.1 AND "
        "BOOLFL.2. Step 1 sets BOOLFL.1 of INSTANCE.1.1.1, so its BOOLFL.3 becomes true; step 2 "
        "clears BOOLFL.2 of INSTANCE.1.1.2, so its BOOLFL.3 becomes false.",
        state([B2], [B1, B2], []),
        [
            {
                "events": [ev("EVENTTYPE1.1", A)],
                "legal": legal([A, C], [B], False),
                "derived": state([B3], [B3], []),
                "state": state([B1, B2], [B1, B2], []),
            },
            {
                "events": [ev("EVENTTYPE1.2", B)],
                "legal": legal([C], [B], True),
                "derived": state([B3], [], []),
                "state": state([B1, B2], [B1], []),
            },
        ],
        None,
    ),
    (
        "hand_06_precondition_blocks",
        "A precondition blocks an event: EVENTTYPE1.1 needs NOT agent.BOOLFL.1, but BOOLFL.1 of "
        "INSTANCE.1.1.1 is 1. The binding is not legal, and applying the event is an "
        "illegal-event error.",
        state([B1], [], []),
        [{"events": [ev("EVENTTYPE1.1", A)], "legal": legal([C], [], True)}],
        {"step": 1, "kind": "illegal"},
    ),
    (
        "hand_07_two_events_independent",
        "Three events in one step that do not interfere: EVENTTYPE2.1 (INSTANCE.1.1.1, "
        "INSTANCE.1.1.2) writes BOOLFL.2 of the patient and reads BOOLFL.1 of the agent; "
        "EVENTTYPE1.3 (INSTANCE.1.1.2) writes BOOLFL.1 of the same patient entity, a different "
        "fluent, and reads nothing; EVENTTYPE1.1 (INSTANCE.1.2.1) touches a third entity.",
        state([B1], [], []),
        [
            {
                "events": [ev("EVENTTYPE2.1", A, B), ev("EVENTTYPE1.3", B), ev("EVENTTYPE1.1", C)],
                "legal": legal([C], [], True),
                "derived": state([], [], []),
                "state": state([B1], [B2], [B1]),
            }
        ],
        None,
    ),
    (
        "hand_08_two_events_interfere",
        "Two events in one step that interfere: EVENTTYPE1.3 (INSTANCE.1.1.1) writes BOOLFL.1 of "
        "INSTANCE.1.1.1, which the precondition of EVENTTYPE2.1 (INSTANCE.1.1.1, INSTANCE.1.1.2) "
        "reads. Both are legal; applying them together is an interference error.",
        state([B1], [], []),
        [
            {
                "events": [ev("EVENTTYPE2.1", A, B), ev("EVENTTYPE1.3", A)],
                "legal": legal([C], [], True),
            }
        ],
        {"step": 1, "kind": "interference"},
    ),
    (
        "hand_09_interfere_same_fluent",
        "Two events that both write the same fluent of the same entity: EVENTTYPE1.1 sets and "
        "EVENTTYPE1.3 clears BOOLFL.1 of INSTANCE.1.1.1.",
        state([], [], []),
        [
            {
                "events": [ev("EVENTTYPE1.1", A), ev("EVENTTYPE1.3", A)],
                "legal": legal([A, C], [], False),
            }
        ],
        {"step": 1, "kind": "interference"},
    ),
    (
        "hand_10_interfere_through_cone",
        "Interference through the cone of a derived fluent: EVENTTYPE1.2 (INSTANCE.1.1.2) reads "
        "the derived BOOLFL.3, whose cone is BOOLFL.1 and BOOLFL.2, and EVENTTYPE1.3 "
        "(INSTANCE.1.1.2) writes BOOLFL.1. The two write different fluents, so only the cone "
        "makes them interfere.",
        state([], [B1, B2], []),
        [
            {
                "events": [ev("EVENTTYPE1.2", B), ev("EVENTTYPE1.3", B)],
                "legal": legal([A, C], [B], False),
            }
        ],
        {"step": 1, "kind": "interference"},
    ),
    (
        "hand_11_requirement_blocks",
        "A requirement blocks an event: EVENTTYPE1.1 needs agent.PROPERTY.1, and INSTANCE.1.1.2 "
        "lacks it. The entity is not able, so the event is illegal in every state.",
        state([], [], []),
        [{"events": [ev("EVENTTYPE1.1", B)], "legal": legal([A, C], [], False)}],
        {"step": 1, "kind": "illegal"},
    ),
    (
        "hand_12_duplicate_event",
        "The same event twice in one step: EVENTTYPE1.3 (INSTANCE.1.1.1) listed twice is an "
        "interference error.",
        state([], [], []),
        [
            {
                "events": [ev("EVENTTYPE1.3", A), ev("EVENTTYPE1.3", A)],
                "legal": legal([A, C], [], False),
            }
        ],
        {"step": 1, "kind": "interference"},
    ),
    (
        "hand_13_condition_holds",
        "A static condition that holds (stage b1): EVENTTYPE1.4 sets agent.BOOLFL.2 when "
        "agent.PROPERTY.1, and INSTANCE.1.1.1 has PROPERTY.1, so BOOLFL.2 of INSTANCE.1.1.1 goes "
        "from 0 to 1. The event is legal whatever the condition.",
        state([], [], []),
        [
            {
                "events": [ev("EVENTTYPE1.4", A)],
                "legal": legal([A, C], [], False),
                "derived": state([], [], []),
                "state": state([B2], [], []),
            }
        ],
        None,
    ),
    (
        "hand_14_condition_fails",
        "A static condition that fails (stage b1): EVENTTYPE1.4 on INSTANCE.1.1.2, which lacks "
        "PROPERTY.1, is legal but its effect does nothing, so the state does not change and a "
        "history would record no change.",
        state([], [], []),
        [
            {
                "events": [ev("EVENTTYPE1.4", B)],
                "legal": legal([A, C], [], False),
                "derived": state([], [], []),
                "state": state([], [], []),
            }
        ],
        None,
    ),
    (
        "hand_15_fluent_condition_holds",
        "A fluent condition that holds (stage b1): EVENTTYPE1.5 clears agent.BOOLFL.2 when the "
        "derived agent.BOOLFL.3 (BOOLFL.1 AND BOOLFL.2) holds. INSTANCE.1.1.1 has both base "
        "fluents, so BOOLFL.2 is cleared and BOOLFL.3 goes false with it. In the same step "
        "EVENTTYPE1.1 on INSTANCE.1.2.1 touches another entity and does not interfere.",
        state([B1, B2], [], []),
        [
            {
                "events": [ev("EVENTTYPE1.5", A), ev("EVENTTYPE1.1", C)],
                "legal": legal([C], [], True),
                "derived": state([], [], []),
                "state": state([B1], [], [B1]),
            }
        ],
        None,
    ),
    (
        "hand_16_fluent_condition_fails",
        "A fluent condition that fails, judged in the step's starting state (stage b1): "
        "EVENTTYPE1.5 on INSTANCE.1.1.1, which has BOOLFL.2 but not BOOLFL.1, so BOOLFL.3 is "
        "false and the effect does nothing; in the same step EVENTTYPE1.1 on INSTANCE.1.2.1 sets "
        "BOOLFL.1 of another entity. In step 2 EVENTTYPE1.1 sets BOOLFL.1 of INSTANCE.1.1.1, so "
        "BOOLFL.3 becomes true; in step 3 EVENTTYPE1.5 fires and clears BOOLFL.2.",
        state([B2], [], []),
        [
            {
                "events": [ev("EVENTTYPE1.5", A), ev("EVENTTYPE1.1", C)],
                "legal": legal([A, C], [], False),
                "derived": state([], [], []),
                "state": state([B2], [], [B1]),
            },
            {
                "events": [ev("EVENTTYPE1.1", A)],
                "legal": legal([A], [], False),
                "derived": state([B3], [], []),
                "state": state([B1, B2], [], [B1]),
            },
            {
                "events": [ev("EVENTTYPE1.5", A)],
                "legal": legal([], [], True),
                "derived": state([], [], []),
                "state": state([B1], [], [B1]),
            },
        ],
        None,
    ),
    (
        "hand_17_condition_read_by_another_event",
        "Interference through a condition (stage b1): EVENTTYPE1.5 (INSTANCE.1.1.1) reads the "
        "derived BOOLFL.3, whose cone is BOOLFL.1 and BOOLFL.2, and EVENTTYPE1.3 (INSTANCE.1.1.1) "
        "writes BOOLFL.1. Both are legal, and EVENTTYPE1.5 has no precondition: only its "
        "condition makes the two interfere.",
        state([B1, B2], [], []),
        [
            {
                "events": [ev("EVENTTYPE1.5", A), ev("EVENTTYPE1.3", A)],
                "legal": legal([C], [], True),
            }
        ],
        {"step": 1, "kind": "interference"},
    ),
]
"""The cases of phases (a) and (b1): every entity starts at 0 on both numeric fluents, and each
step's numeric values are the drift alone (``drifted``), added by ``hand_fixtures``."""

S = "SCALARDIM.1"
C11, C12, C1 = "CATEGORY.1.1", "CATEGORY.1.2", "CATEGORY.1"


def mean(category):
    return {"mean": category}


def greater(dimension, x, y, expected, time=None):
    entry = {"kind": "greater", "dimension": dimension, "x": x, "y": y, "expected": expected}
    if time is not None:
        entry["time"] = time
    return entry


def against(kind, dimension, x, klass, z, expected, time=None):
    entry = {
        "kind": kind,
        "dimension": dimension,
        "x": x,
        "class": klass,
        "z": z,
        "expected": expected,
    }
    if time is not None:
        entry["time"] = time
    return entry


def change(kind, fluent, x, time, expected):
    return {"kind": kind, "dimension": fluent, "x": x, "time": time, "expected": expected}


def quiet_step(k, e17=()):
    """A step with no events in a world at rest: nothing but the drift changes."""
    return {
        "events": [],
        "legal": legal([A, C], [], False, e17),
        "derived": state([], [], []),
        "state": state([], [], []),
        "numeric": drifted(k),
    }


NUMERIC_CASES = [
    # (name, description, initial Boolean state, initial numeric values, steps, error, comparisons)
    (
        "hand_18_comparison_ties",
        "Ties (stage b2): a comparison is strict, so two equal values give false both ways. The "
        "scalar of INSTANCE.1.2.1 is 0.25, and the mean of CATEGORY.1.2 (its only instance) is "
        "0.25: neither GREATER holds. At TIME.1 every entity has NUMFL.1 at 0, so no entity is "
        "GREATER than another on it either way.",
        state([], [], []),
        ZERO,
        [quiet_step(1)],
        None,
        [
            greater(S, C, mean(C12), False),
            greater(S, mean(C12), C, False),
            greater(N1, A, B, False, time=1),
            greater(N1, B, A, False, time=1),
            greater(S, A, B, True),
            greater(S, B, A, False),
        ],
    ),
    (
        "hand_19_comparison_entity",
        "ENTITY as the comparison class (stage b2), the class of every entity: the scalars are "
        "1.0, 0.5, and 0.25, with the mean 0.583333... and the population standard deviation "
        "0.311805... (the squared deviations 0.173611, 0.006944, and 0.111111 sum to 0.291667, "
        "a third of which is 0.097222). ABOVE at z = 1 needs at least 0.895138: INSTANCE.1.1.1 "
        "(1.0) is above, INSTANCE.1.1.2 (0.5) is not. BELOW at z = 1 needs at most 0.271528: "
        "INSTANCE.1.2.1 (0.25) is below; at z = 1.5 the bound is 0.115625, and it is not; at z = "
        "0.5 the bound is 0.427431, and INSTANCE.1.1.2 (0.5) is not below. Within "
        "CATEGORY.1.1 (1.0 and 0.5: mean 0.75, standard deviation 0.25), INSTANCE.1.1.1 is exactly "
        "one standard deviation above the mean, which counts (at least z), and INSTANCE.1.1.2 "
        "exactly one below. CATEGORY.1.2 has one instance and no spread, so nothing is above or "
        "below in it.",
        state([], [], []),
        ZERO,
        [quiet_step(1)],
        None,
        [
            against("above", S, A, "ENTITY", 1.0, True),
            against("above", S, B, "ENTITY", 1.0, False),
            against("below", S, C, "ENTITY", 1.0, True),
            against("below", S, C, "ENTITY", 1.5, False),
            against("below", S, B, "ENTITY", 0.5, False),
            against("above", S, A, C11, 1.0, True),
            against("below", S, B, C11, 1.0, True),
            against("above", S, C, C12, 1.0, False),
            against("below", S, C, C12, 1.0, False),
        ],
    ),
    (
        "hand_20_comparison_category_mean",
        "A category mean as an argument (stage b2): CATEGORY.1.1 holds INSTANCE.1.1.1 (1.0) and "
        "INSTANCE.1.1.2 (0.5), so its mean is 0.75; CATEGORY.1 holds all three entities, mean "
        "0.583333...; CATEGORY.1.2 holds INSTANCE.1.2.1 alone, mean 0.25. The mean of CATEGORY.1.1 "
        "is greater than INSTANCE.1.2.1 and than the mean of CATEGORY.1.2, and the mean of "
        "CATEGORY.1 is greater than the mean of CATEGORY.1.2. Against ENTITY (mean 0.583333..., "
        "standard deviation 0.311805...), the mean of CATEGORY.1.1 is above at z = 0.5 (bound "
        "0.739236) and not at z = 1 (bound 0.895138).",
        state([], [], []),
        ZERO,
        [quiet_step(1)],
        None,
        [
            greater(S, mean(C11), C, True),
            greater(S, C, mean(C11), False),
            greater(S, mean(C11), mean(C12), True),
            greater(S, mean(C1), mean(C12), True),
            greater(S, A, mean("ENTITY"), True),
            against("above", S, mean(C11), "ENTITY", 0.5, True),
            against("above", S, mean(C11), "ENTITY", 1.0, False),
        ],
    ),
    (
        "hand_21_numeric_effect",
        "A numeric effect (stage b2): EVENTTYPE1.6 adds 0.5 to NUMFL.1 of INSTANCE.1.1.1, which "
        "starts at 0.25, so it is 0.75 after the step; NUMFL.1 does not drift. NUMFL.2 of every "
        "entity rises from 0 to 0.25 by the drift. EVENTTYPE1.7 is legal for nobody before the "
        "step (no NUMFL.1 is above 0.5) and for INSTANCE.1.1.1 after it. The history would "
        "record the effect's change (0.25 to 0.75, caused by the event) and three drift changes. "
        "INSTANCE.1.1.1 is GREATER than INSTANCE.1.1.2 on NUMFL.1 at both time points (0.25 and "
        "0.75 against 0), and INSTANCE.1.1.2 and INSTANCE.1.2.1 tie at 0.",
        state([], [], []),
        numeric((0.25, 0.0), (0.0, 0.0), (0.0, 0.0)),
        [
            {
                "events": [ev("EVENTTYPE1.6", A)],
                "legal": legal([A, C], [], False),
                "derived": state([], [], []),
                "state": state([], [], []),
                "numeric": numeric((0.75, 0.25), (0.0, 0.25), (0.0, 0.25)),
            },
            quiet_step(2, e17=[A]) | {"numeric": numeric((0.75, 0.5), (0.0, 0.5), (0.0, 0.5))},
        ],
        None,
        [
            change("increase", N1, A, 1, True),
            change("increase", N1, B, 1, False),
            change("decrease", N1, A, 1, False),
            change("increase", N2, B, 1, True),
            greater(N1, A, B, True, time=2),
            greater(N1, A, B, True, time=1),
            greater(N1, B, C, False, time=1),
            greater(N1, C, B, False, time=1),
        ],
    ),
    (
        "hand_22_numeric_drift",
        "Drift (stage b2): with no event at all, NUMFL.2 of every entity rises by 0.25 at each "
        "step, 0.25 after the first and 0.5 after the second, and NUMFL.1 stays at 0. Against "
        "RANGE, a value is ABOVE at a fraction q when it is strictly more than q of the way "
        "through [0, 1], and BELOW when at most (WM.35): after the first step NUMFL.2 (0.25) is "
        "below at 0.25 and not above at 0.5; after the second (0.5) it is not above at 0.5 either, "
        "being exactly there, and no longer below at 0.25.",
        state([], [], []),
        ZERO,
        [quiet_step(1), quiet_step(2)],
        None,
        [
            against("below", N2, A, "RANGE", 0.25, True, time=2),
            against("above", N2, A, "RANGE", 0.5, False, time=2),
            against("above", N2, A, "RANGE", 0.5, False, time=3),
            against("below", N2, A, "RANGE", 0.25, False, time=3),
            change("increase", N2, C, 1, True),
            change("increase", N1, C, 1, False),
        ],
    ),
    (
        "hand_28_comparison_at_the_cut",
        "A RANGE comparison at its own point (WM.35, October 15, 2026): ABOVE at a fraction q is "
        "strict (the value is more than q of the way through the range) and BELOW inclusive (at "
        "most), as the numeric literals > t and <= t are. With no event, the drift takes NUMFL.2 "
        "of every entity to 0.25 after the first step, 0.5 after the second, and 0.75 after the "
        "third, in exact float64 arithmetic. At 0.25 the value is not ABOVE at 0.25 and is BELOW "
        "at 0.25; at 0.75 it is not ABOVE at 0.75 and is BELOW at 0.75; at 0.5 it is ABOVE at "
        "0.25 and not BELOW at 0.25, and BELOW at 0.75 and not ABOVE at 0.75.",
        state([], [], []),
        ZERO,
        [quiet_step(1), quiet_step(2), quiet_step(3)],
        None,
        [
            against("above", N2, A, "RANGE", 0.25, False, time=2),
            against("below", N2, A, "RANGE", 0.25, True, time=2),
            against("above", N2, B, "RANGE", 0.25, True, time=3),
            against("below", N2, B, "RANGE", 0.25, False, time=3),
            against("above", N2, B, "RANGE", 0.75, False, time=3),
            against("below", N2, B, "RANGE", 0.75, True, time=3),
            against("above", N2, C, "RANGE", 0.75, False, time=4),
            against("below", N2, C, "RANGE", 0.75, True, time=4),
            against("above", N2, C, "RANGE", 0.5, True, time=4),
        ],
    ),
    (
        "hand_23_numeric_clamp_both_ends",
        "Clamping at both ends of the range (stage b2): EVENTTYPE1.6 adds 0.5 to NUMFL.1 of "
        "INSTANCE.1.1.1, which starts at 0.75, so the sum 1.25 is clamped to 1.0; EVENTTYPE1.7 "
        "subtracts 0.5 from NUMFL.2 of INSTANCE.1.1.2, which starts at 0.25, so the difference "
        "-0.25 is clamped to 0.0, and the drift then brings it to 0.25. NUMFL.2 of INSTANCE.1.2.1 "
        "starts at 1.0, the top of the range, and the drift leaves it there (a history records no "
        "change for it). Both EVENTTYPE1.7 agents have NUMFL.1 at 0.75, above 0.5.",
        state([], [], []),
        numeric((0.75, 0.0), (0.75, 0.25), (0.0, 1.0)),
        [
            {
                "events": [ev("EVENTTYPE1.6", A), ev("EVENTTYPE1.7", B)],
                "legal": legal([A, C], [], False, e17=[A, B]),
                "derived": state([], [], []),
                "state": state([], [], []),
                "numeric": numeric((1.0, 0.25), (0.75, 0.25), (0.0, 1.0)),
            }
        ],
        None,
        [
            change("increase", N2, C, 1, False),
            change("decrease", N2, B, 1, False),
            change("increase", N1, A, 1, True),
        ],
    ),
    (
        "hand_24_numeric_effect_and_drift",
        "An effect and the drift in one step, in that order (stage b2): NUMFL.2 of INSTANCE.1.1.1 "
        "starts at 1.0; EVENTTYPE1.7 subtracts 0.5, which gives 0.5, and the drift then adds 0.25, "
        "which gives 0.75. With the drift first, the value would have been clamped at 1.0 and "
        "ended at 0.5. In the same step EVENTTYPE1.6 adds 0.5 to NUMFL.1 of INSTANCE.1.1.2 (0 to "
        "0.5), whose NUMFL.2 drifts from 0 to 0.25. Only INSTANCE.1.1.1 (NUMFL.1 at 1.0) can be "
        "the agent of EVENTTYPE1.7 before the step; after it INSTANCE.1.1.2 (0.5, not above 0.5) "
        "still cannot.",
        state([], [], []),
        numeric((1.0, 1.0), (0.0, 0.0), (0.0, 0.0)),
        [
            {
                "events": [ev("EVENTTYPE1.7", A), ev("EVENTTYPE1.6", B)],
                "legal": legal([A, C], [], False, e17=[A]),
                "derived": state([], [], []),
                "state": state([], [], []),
                "numeric": numeric((1.0, 0.75), (0.5, 0.25), (0.0, 0.25)),
            },
            {
                "events": [],
                "legal": legal([A, C], [], False, e17=[A]),
                "derived": state([], [], []),
                "state": state([], [], []),
                "numeric": numeric((1.0, 1.0), (0.5, 0.5), (0.0, 0.5)),
            },
        ],
        None,
        [change("decrease", N2, A, 1, True), change("increase", N2, A, 2, True)],
    ),
    (
        "hand_25_numeric_precondition_at_threshold",
        "A numeric precondition at its threshold (stage b2): EVENTTYPE1.7 needs agent.NUMFL.1 > "
        "0.5, strictly. INSTANCE.1.1.1 has exactly 0.5, so it is not a legal agent, and applying "
        "the event is an illegal-event error; INSTANCE.1.1.2 has 0.75 and is.",
        state([], [], []),
        numeric((0.5, 0.0), (0.75, 0.0), (0.0, 0.0)),
        [{"events": [ev("EVENTTYPE1.7", A)], "legal": legal([A, C], [], False, e17=[B])}],
        {"step": 1, "kind": "illegal"},
        [],
    ),
    (
        "hand_26_numeric_condition",
        "A numeric condition (stage b2, deferred from stage b1): EVENTTYPE1.8 sets agent.BOOLFL.2 "
        "when agent.NUMFL.1 > 0.5. INSTANCE.1.1.1 has 0.75, so its BOOLFL.2 is set; INSTANCE.1.1.2 "
        "has exactly 0.5, so its effect does nothing. Both events are legal, and both are in the "
        "same step on different entities.",
        state([], [], []),
        numeric((0.75, 0.0), (0.5, 0.0), (0.0, 0.0)),
        [
            {
                "events": [ev("EVENTTYPE1.8", A), ev("EVENTTYPE1.8", B)],
                "legal": legal([A, C], [], False, e17=[A]),
                "derived": state([], [], []),
                "state": state([B2], [], []),
                "numeric": numeric((0.75, 0.25), (0.5, 0.25), (0.0, 0.25)),
            }
        ],
        None,
        [],
    ),
    (
        "hand_27_numeric_read_by_another_event",
        "Interference through a numeric fluent (stage b2): EVENTTYPE1.6 (INSTANCE.1.1.1) writes "
        "NUMFL.1 of INSTANCE.1.1.1, which the condition of EVENTTYPE1.8 (INSTANCE.1.1.1) reads. "
        "Both are legal, and applying them together is an interference error.",
        state([], [], []),
        numeric((0.75, 0.0), (0.0, 0.0), (0.0, 0.0)),
        [
            {
                "events": [ev("EVENTTYPE1.6", A), ev("EVENTTYPE1.8", A)],
                "legal": legal([A, C], [], False, e17=[A]),
            }
        ],
        {"step": 1, "kind": "interference"},
        [],
    ),
]


def pairs(*triples):
    """Pairs as a fixture lists them: ``(fluent, first, second)`` triples."""
    return [list(t) for t in triples]


def pair_step(events, legal_before, derived_after, pairs_after, state_after=None):
    return {
        "events": events,
        "legal": legal_before,
        "derived": derived_after,
        "state": state([], [], []) if state_after is None else state_after,
        "pairs": pairs_after,
    }


NEAR_AB = pairs((P1, A, B), (P1, B, A))
"""INSTANCE.1.1.1 and INSTANCE.1.1.2 near each other: both directions of the symmetric pair."""

PAIR_CASES = [
    # (name, description, initial pairs, steps, error); every entity starts with no Boolean
    # fluent and both numeric fluents at 0
    (
        "hand_29_symmetric_add_writes_both_directions",
        "A symmetric add writes both directions (stage c2a, fixture 1): EVENTTYPE2.2 "
        "(INSTANCE.1.1.1, INSTANCE.1.1.2) adds PAIRFL.1(agent, patient), and PAIRFL.1 is "
        "symmetric, so after the step both (INSTANCE.1.1.1, INSTANCE.1.1.2) and (INSTANCE.1.1.2, "
        "INSTANCE.1.1.1) hold. The derived BOOLFL.4 (SOME.PAIRFL.1) becomes true of both, because "
        "each has a pair in its row. EVENTTYPE2.3, which needs the pair, is then legal for both "
        "orderings. Since stage d2 the derived BOOLFL.5 (SOME.PAIRFL.1.WITH.PROPERTY.1, near "
        "something with PROPERTY.1) becomes true of INSTANCE.1.1.2 alone, whose partner has the "
        "property, and EVENTTYPE1.9, which needs that fact, is legal for it alone.",
        [],
        [
            pair_step(
                [ev("EVENTTYPE2.2", A, B)],
                legal([A, C], [], False),
                state([B4], [B4, B5], []),
                NEAR_AB,
            ),
            pair_step(
                [],
                legal([A, C], [], False, e23=[(A, B), (B, A)], e19=[B]),
                state([B4], [B4, B5], []),
                NEAR_AB,
            ),
        ],
        None,
    ),
    (
        "hand_30_symmetric_delete_clears_both_directions",
        "A symmetric delete clears both directions (stage c2a, fixture 2): INSTANCE.1.1.1 and "
        "INSTANCE.1.1.2 start near each other, both directions held. EVENTTYPE2.3 "
        "(INSTANCE.1.1.2, INSTANCE.1.1.1) deletes PAIRFL.1(agent, patient), named in the "
        "direction from INSTANCE.1.1.2, and both directions go; BOOLFL.4 goes false of both. "
        "Before the step EVENTTYPE1.9 (stage d2) is legal for INSTANCE.1.1.2, whose partner has "
        "PROPERTY.1, and for nobody else.",
        NEAR_AB,
        [
            pair_step(
                [ev("EVENTTYPE2.3", B, A)],
                legal([A, C], [], False, e23=[(A, B), (B, A)], e19=[B]),
                state([], [], []),
                [],
            )
        ],
        None,
    ),
    (
        "hand_31_asymmetric_add_blocked_by_compiled_literal",
        "An asymmetric add blocked by its compiled literal (stage c2a, fixture 3): PAIRFL.2 is "
        "asymmetric, and INSTANCE.1.1.2 is above INSTANCE.1.1.1. EVENTTYPE2.4 adds "
        "PAIRFL.2(agent, patient) with the compiled precondition literal NOT PAIRFL.2(patient, "
        "agent) of origin profile, so (INSTANCE.1.1.1, INSTANCE.1.1.2) is not a legal binding, "
        "while every other ordered pair is; applying it is an illegal-event error.",
        pairs((P2, B, A)),
        [
            {
                "events": [ev("EVENTTYPE2.4", A, B)],
                "legal": legal(
                    [A, C],
                    [],
                    False,
                    e24=[(A, C), (B, A), (B, C), (C, A), (C, B)],
                    tower=[(B, A)],
                    lower=[(B, A)],
                ),
            }
        ],
        {"step": 1, "kind": "illegal"},
    ),
    (
        "hand_32_functional_add_blocked_by_full_row",
        "A functional add blocked because the row already holds a pair (stage c2a, fixture 4): "
        "PAIRFL.3 is symmetric and functional, and INSTANCE.1.1.1 is paired with INSTANCE.1.2.1. "
        "EVENTTYPE2.5 adds PAIRFL.3(agent, patient) with the compiled literals NOT "
        "SOME.PAIRFL.3(agent) and NOT SOME.PAIRFL.3(patient): no ordered pair is legal, because "
        "INSTANCE.1.1.1 and INSTANCE.1.2.1 have partners and INSTANCE.1.1.2 has no free partner. "
        "Applying EVENTTYPE2.5 (INSTANCE.1.1.1, INSTANCE.1.1.2) is an illegal-event error.",
        pairs((P3, A, C), (P3, C, A)),
        [{"events": [ev("EVENTTYPE2.5", A, B)], "legal": legal([A, C], [], False, e25=[])}],
        {"step": 1, "kind": "illegal"},
    ),
    (
        "hand_33_derived_over_some_changes",
        "A derived fluent over SOME changes when a pair is added (stage c2a, fixture 10): "
        "BOOLFL.4 is SOME.PAIRFL.1. Step 1 adds PAIRFL.1 between INSTANCE.1.1.1 and "
        "INSTANCE.1.1.2, so BOOLFL.4 becomes true of both and of nobody else; step 2 deletes the "
        "pair from the other direction, and BOOLFL.4 goes false again. BOOLFL.5 (stage d2) "
        "follows the same pair for INSTANCE.1.1.2 alone, because its partner has PROPERTY.1 and "
        "INSTANCE.1.1.1's partner lacks it.",
        [],
        [
            pair_step(
                [ev("EVENTTYPE2.2", A, B)],
                legal([A, C], [], False),
                state([B4], [B4, B5], []),
                NEAR_AB,
            ),
            pair_step(
                [ev("EVENTTYPE2.3", B, A)],
                legal([A, C], [], False, e23=[(A, B), (B, A)], e19=[B]),
                state([], [], []),
                [],
            ),
        ],
        None,
    ),
    (
        "hand_34_interference_same_pair",
        "Interference: two events add the same pair (stage c2a, fixture 12): EVENTTYPE2.2 "
        "(INSTANCE.1.1.1, INSTANCE.1.1.2) and EVENTTYPE2.2 (INSTANCE.1.1.2, INSTANCE.1.1.1) both "
        "add PAIRFL.1 between the two, and PAIRFL.1 is symmetric, so each writes both directions "
        "of the one pair. Both are legal; applying them together is an interference error.",
        [],
        [
            {
                "events": [ev("EVENTTYPE2.2", A, B), ev("EVENTTYPE2.2", B, A)],
                "legal": legal([A, C], [], False),
            }
        ],
        {"step": 1, "kind": "interference"},
    ),
    (
        "hand_35_interference_functional_row",
        "Interference: two events add pairs to one functional row (stage c2a, fixture 13): "
        "EVENTTYPE2.5 (INSTANCE.1.1.1, INSTANCE.1.1.2) and EVENTTYPE2.5 (INSTANCE.1.1.1, "
        "INSTANCE.1.2.1) write different pairs of PAIRFL.3, but each reads the whole row of "
        "INSTANCE.1.1.1 through its compiled literal NOT SOME.PAIRFL.3(agent), and the other "
        "writes a pair of that row. Both are legal in the empty state; applying them together is "
        "an interference error, so the functional profile can never be broken in one step.",
        [],
        [
            {
                "events": [ev("EVENTTYPE2.5", A, B), ev("EVENTTYPE2.5", A, C)],
                "legal": legal([A, C], [], False),
            }
        ],
        {"step": 1, "kind": "interference"},
    ),
    (
        "hand_36_interference_asymmetric_both_directions",
        "Interference: (a, p) and (p, a) added together to an asymmetric pair fluent (stage c2a, "
        "fixture 14): EVENTTYPE2.4 (INSTANCE.1.1.1, INSTANCE.1.1.2) writes PAIRFL.2 from "
        "INSTANCE.1.1.1 to INSTANCE.1.1.2 and reads the reverse pair through its compiled literal "
        "NOT PAIRFL.2(patient, agent); EVENTTYPE2.4 (INSTANCE.1.1.2, INSTANCE.1.1.1) writes that "
        "reverse pair. Both are legal in the empty state; applying them together is an "
        "interference error, so the asymmetric profile can never be broken in one step.",
        [],
        [
            {
                "events": [ev("EVENTTYPE2.4", A, B), ev("EVENTTYPE2.4", B, A)],
                "legal": legal([A, C], [], False),
            }
        ],
        {"step": 1, "kind": "interference"},
    ),
    (
        "hand_37_pair_condition",
        "A conditional effect whose pair condition holds, and one whose condition fails (stage "
        "c2a, fixture 16): EVENTTYPE2.6 sets patient.BOOLFL.2 when PAIRFL.1(agent, patient). "
        "INSTANCE.1.1.1 is near INSTANCE.1.1.2, so EVENTTYPE2.6 (INSTANCE.1.1.1, INSTANCE.1.1.2) "
        "sets BOOLFL.2 of INSTANCE.1.1.2; EVENTTYPE2.6 (INSTANCE.1.1.1, INSTANCE.1.2.1) is legal "
        "too, but its condition fails and it changes nothing. The two write different entities "
        "and read different pairs, so they do not interfere. No pair changes. EVENTTYPE1.9 "
        "(stage d2) is legal for INSTANCE.1.1.2 throughout, whose partner has PROPERTY.1.",
        NEAR_AB,
        [
            pair_step(
                [ev("EVENTTYPE2.6", A, B), ev("EVENTTYPE2.6", A, C)],
                legal([A, C], [], False, e23=[(A, B), (B, A)], e19=[B]),
                state([B4], [B4, B5], []),
                NEAR_AB,
                state([], [B2], []),
            )
        ],
        None,
    ),
    (
        "hand_45_with_literal_holds_and_fails_after_partner_changes",
        "A form-2 literal holds when the partner has the feature, and fails after the partner "
        "changes (stage d2, fixture 1): EVENTTYPE1.9 needs SOME.PAIRFL.1.WITH.PROPERTY.1(agent), "
        "some partner of the agent on PAIRFL.1 with PROPERTY.1, which INSTANCE.1.1.1 and "
        "INSTANCE.1.2.1 have and INSTANCE.1.1.2 lacks; the derived BOOLFL.5 reads the same "
        "fact of its own entity. INSTANCE.1.1.1 starts near INSTANCE.1.2.1, so the literal holds "
        "for both, and BOOLFL.5 is true of both. Step 1 deletes that pair (EVENTTYPE2.3) and "
        "adds one between INSTANCE.1.1.1 and INSTANCE.1.1.2 (EVENTTYPE2.2), which write "
        "different pairs and do not interfere. After it INSTANCE.1.1.1's partner is "
        "INSTANCE.1.1.2, without the property: the literal fails for INSTANCE.1.1.1 and BOOLFL.5 "
        "is false of it, while both hold for INSTANCE.1.1.2, whose partner has the property.",
        pairs((P1, A, C), (P1, C, A)),
        [
            pair_step(
                [ev("EVENTTYPE2.3", A, C), ev("EVENTTYPE2.2", A, B)],
                legal([A, C], [], False, e23=[(A, C), (C, A)], e19=[A, C]),
                state([B4], [B4, B5], []),
                NEAR_AB,
            ),
            pair_step(
                [],
                legal([A, C], [], False, e23=[(A, B), (B, A)], e19=[B]),
                state([B4], [B4, B5], []),
                NEAR_AB,
            ),
        ],
        None,
    ),
    (
        "hand_46_backward_functional_add_blocked_by_full_column",
        "Backward functional: a second pair into one column is blocked (stage d2, fixture 13): "
        "PAIRFL.4 is general and backward functional (each entity is the second argument of at "
        "most one pair), and INSTANCE.1.1.1 holds a pair to INSTANCE.1.2.1. EVENTTYPE2.8 adds "
        "PAIRFL.4(agent, patient) with the compiled literal NOT SOMEOF.PAIRFL.4(patient) of "
        "origin profile, so no ordered pair whose patient is INSTANCE.1.2.1 is legal, while every "
        "other ordered pair is (a row may hold several pairs). Applying EVENTTYPE2.8 "
        "(INSTANCE.1.1.2, INSTANCE.1.2.1) is an illegal-event error.",
        pairs((P4, A, C)),
        [
            {
                "events": [ev("EVENTTYPE2.8", B, C)],
                "legal": legal([A, C], [], False, e28=[(A, B), (B, A), (C, A), (C, B)]),
            }
        ],
        {"step": 1, "kind": "illegal"},
    ),
]


def move(label, agent, place):
    """A place event: the patient is a place."""
    return {"event_type": label, "binding": {"agent": agent, "patient": place}}


def go_legal(a, b, c):
    """Go: each entity to each place it is not at, in place order."""
    return [
        {"agent": x, "patient": q}
        for x, where in ((A, a), (B, b), (C, c))
        for q in (P, Q, R)
        if q != where
    ]


def rest_legal(a, b, c):
    """Rest: the entities at PLACE.1.1, which has the property, there."""
    return [{"agent": x, "patient": P} for x, where in ((A, a), (B, b), (C, c)) if where == P]


def join_legal(a, b, c):
    """Join: each entity to each other place where someone is."""
    where = {A: a, B: b, C: c}
    return [
        {"agent": x, "patient": other}
        for x in (A, B, C)
        for other in (P, Q, R)
        if other != where[x] and any(where[y] == other for y in (A, B, C) if y != x)
    ]


def climb_legal(a, b, c):
    """Climb (stage d2): each entity to each place higher than its own, in place order."""
    where = {A: a, B: b, C: c}
    return [
        {"agent": x, "patient": q}
        for x in (A, B, C)
        for q in (P, Q, R)
        if HEIGHT[q] > HEIGHT[where[x]]
    ]


def below_legal(a, b, c):
    """EVENTTYPE2.9 (stage d2, say, look up to): the ordered pairs whose agent's place is
    lower than the patient's."""
    where = {A: a, B: b, C: c}
    return [(x, y) for x, y in PAIRS if HEIGHT[where[x]] < HEIGHT[where[y]]]


def step_legal(a, b, c):
    """Step (stage d4): each entity to each neighbor of its own place, in place order."""
    where = {A: a, B: b, C: c}
    return [
        {"agent": x, "patient": q} for x in (A, B, C) for q in (P, Q, R) if q in NEIGHBORS[where[x]]
    ]


def wave_legal(a, b, c):
    """EVENTTYPE2.16 (stage d4, say, wave to): the ordered pairs whose places are neighbors."""
    where = {A: a, B: b, C: c}
    return [(x, y) for x, y in PAIRS if where[y] in NEIGHBORS[where[x]]]


def meet_legal(a, b, c):
    """Meet: the ordered pairs of entities at the same place."""
    where = {A: a, B: b, C: c}
    return [{"agent": x, "patient": y} for x, y in PAIRS if where[x] == where[y]]


def loc_legal(a, b, c, **more):
    """The legal bindings with the entities at the given places, no Boolean fluent true, and
    the numeric fluents at 0 (so EVENTTYPE1.1 is legal for A and C, EVENTTYPE1.2 and EVENTTYPE2.1
    for nobody)."""
    return legal(
        [A, C],
        [],
        False,
        go=more.pop("go", go_legal(a, b, c)),
        rest=rest_legal(a, b, c),
        join=more.pop("join", join_legal(a, b, c)),
        meet=meet_legal(a, b, c),
        e29=below_legal(a, b, c),
        climb=more.pop("climb", climb_legal(a, b, c)),
        talk=meet_legal(a, b, c),
        lift=more.pop("lift", meet_legal(a, b, c)),
        follow=more.pop("follow", meet_legal(a, b, c)),
        step=more.pop("step", step_legal(a, b, c)),
        wave=wave_legal(a, b, c),
        **more,
    )


def loc_step(events, legal_before, a, b, c, state_after=None, derived_after=None):
    return {
        "events": events,
        "legal": legal_before,
        "derived": state([], [], []) if derived_after is None else derived_after,
        "state": state([], [], []) if state_after is None else state_after,
        "pairs": located(a, b, c),
    }


LOCATION_CASES = [
    # (name, description, initial places, initial Boolean state, steps, error); every entity
    # starts with both numeric fluents at 0 and no pair between entities
    (
        "hand_38_move_replaces_old_place",
        "A move replaces the old place (stage c3a, fixture 5): everyone starts at PLACE.1.1. "
        "PLACEEVENTTYPE.1 (INSTANCE.1.1.1, PLACE.2.1) adds PAIRFL.10(agent, patient), and "
        "PAIRFL.10 is "
        "total and functional, so the add deletes the old pair (INSTANCE.1.1.1, PLACE.1.1) in the "
        "same step: after it INSTANCE.1.1.1 is at PLACE.2.1 and at no other place, and the others "
        "stay. A history records the two changes. Then go is legal for INSTANCE.1.1.1 toward "
        "PLACE.1.1 only, rest (which needs the place's property) for the two at PLACE.1.1, join "
        "for "
        "everyone (each other place holds someone), and meet for the two at PLACE.1.1 alone.",
        ALL_AT_P,
        state([], [], []),
        [
            loc_step([move("PLACEEVENTTYPE.1", A, Q)], loc_legal(P, P, P), Q, P, P),
            loc_step([], loc_legal(Q, P, P), Q, P, P),
        ],
        None,
    ),
    (
        "hand_39_move_to_own_place_blocked",
        "A move to the agent's own place blocked by its compiled literal (stage c3a, fixture 6): "
        "INSTANCE.1.1.1 is at PLACE.1.1, and PLACEEVENTTYPE.1 (INSTANCE.1.1.1, PLACE.1.1) fails "
        "NOT "
        "PAIRFL.10(agent, patient), the compiled literal of origin move; the binding is not legal, "
        "and applying the event is an illegal-event error.",
        ALL_AT_P,
        state([], [], []),
        [{"events": [move("PLACEEVENTTYPE.1", A, P)], "legal": loc_legal(P, P, P)}],
        {"step": 1, "kind": "illegal"},
    ),
    (
        "hand_40_act_at_the_place_and_not_elsewhere",
        "An act at a place legal at the place and not elsewhere (stage c3a, fixture 7): "
        "PLACEEVENTTYPE.2 is able at PLACE.1.1, which has PLACEPROPERTY.1, and needs the agent "
        "there (PAIRFL.10(agent, patient), origin act). INSTANCE.1.1.1 is at PLACE.2.1 and the "
        "others "
        "at PLACE.1.1: rest is legal for INSTANCE.1.1.2 and INSTANCE.1.2.1 at PLACE.1.1, not for "
        "INSTANCE.1.1.1 there (it is elsewhere) nor for anyone at PLACE.2.1 (not able). Step 1: "
        "INSTANCE.1.1.2 rests and loses BOOLFL.1. Step 2: INSTANCE.1.1.1 rests at PLACE.2.1, where "
        "it is but which is not able, an illegal-event error.",
        at(Q, P, P),
        state([], [B1], []),
        [
            loc_step(
                [move("PLACEEVENTTYPE.2", B, P)],
                loc_legal(Q, P, P),
                Q,
                P,
                P,
            ),
            {"events": [move("PLACEEVENTTYPE.2", A, Q)], "legal": loc_legal(Q, P, P)},
        ],
        {"step": 2, "kind": "illegal"},
    ),
    (
        "hand_41_same_holds_event_legal",
        "SAME holds, and the event is legal (stage c3a, fixture 8): INSTANCE.1.1.1 and "
        "INSTANCE.1.1.2 are at PLACE.1.1, INSTANCE.1.2.1 at PLACE.2.1. EVENTTYPE2.7 needs "
        "SAME.PAIRFL.10(agent, patient), so it is legal for the two at PLACE.1.1 in both orders "
        "and "
        "for no pair with INSTANCE.1.2.1; EVENTTYPE2.7 (INSTANCE.1.1.1, INSTANCE.1.1.2) sets "
        "BOOLFL.2 "
        "of INSTANCE.1.1.2, and no place changes.",
        at(P, P, Q),
        state([], [], []),
        [
            loc_step(
                [ev("EVENTTYPE2.7", A, B)],
                loc_legal(P, P, Q),
                P,
                P,
                Q,
                state([], [B2], []),
            )
        ],
        None,
    ),
    (
        "hand_42_same_fails_after_move",
        "SAME fails after a move, and the event is not legal (stage c3a, fixture 9): "
        "INSTANCE.1.1.1 and INSTANCE.1.1.2 start at PLACE.1.1, where EVENTTYPE2.7 is legal between "
        "them. Step 1 moves INSTANCE.1.1.1 to PLACE.2.1; in step 2 EVENTTYPE2.7 (INSTANCE.1.1.1, "
        "INSTANCE.1.1.2) fails SAME.PAIRFL.10(agent, patient), and applying it is an illegal-event "
        "error.",
        ALL_AT_P,
        state([], [], []),
        [
            loc_step([move("PLACEEVENTTYPE.1", A, Q)], loc_legal(P, P, P), Q, P, P),
            {"events": [ev("EVENTTYPE2.7", A, B)], "legal": loc_legal(Q, P, P)},
        ],
        {"step": 2, "kind": "illegal"},
    ),
    (
        "hand_43_someof_of_a_place_in_a_precondition",
        "SOMEOF of a place in a precondition (stage c3a, fixture 11): PLACEEVENTTYPE.3 (join) "
        "needs SOMEOF.PAIRFL.10(patient), someone at the place, beside its compiled literal. With "
        "everyone at PLACE.1.1 nobody can join PLACE.2.1, which is empty. Step 1 moves "
        "INSTANCE.1.1.1 to PLACE.2.1 by PLACEEVENTTYPE.1; then INSTANCE.1.1.2 and INSTANCE.1.2.1 "
        "can "
        "join PLACE.2.1, and INSTANCE.1.1.1 can join PLACE.1.1. Step 2: INSTANCE.1.1.2 joins "
        "PLACE.2.1, and its old place goes.",
        ALL_AT_P,
        state([], [], []),
        [
            loc_step([move("PLACEEVENTTYPE.1", A, Q)], loc_legal(P, P, P), Q, P, P),
            loc_step([move("PLACEEVENTTYPE.3", B, Q)], loc_legal(Q, P, P), Q, Q, P),
            loc_step([], loc_legal(Q, Q, P), Q, Q, P),
        ],
        None,
    ),
    (
        "hand_44_interference_move_and_same",
        "Interference: a move and an event whose precondition reads the mover's place through "
        "SAME (stage c3a, fixture 15): PLACEEVENTTYPE.1 (INSTANCE.1.1.1, PLACE.2.1) writes the "
        "whole row of INSTANCE.1.1.1 on PAIRFL.10 (the old place goes with the new one), and "
        "EVENTTYPE2.7 (INSTANCE.1.1.2, INSTANCE.1.1.1) reads the rows of both through "
        "SAME.PAIRFL.10(agent, patient). Both are legal with everyone at PLACE.1.1; applying them "
        "together is an interference error.",
        ALL_AT_P,
        state([], [], []),
        [
            {
                "events": [move("PLACEEVENTTYPE.1", A, Q), ev("EVENTTYPE2.7", B, A)],
                "legal": loc_legal(P, P, P),
            }
        ],
        {"step": 1, "kind": "interference"},
    ),
    (
        "hand_47_up_move_toward_higher_place_only",
        "An up move is legal toward a higher place and not toward a lower one (stage d2, "
        "fixture 3): PLACEEVENTTYPE.4 (say, climb) is a move that needs "
        "VIA.PAIRFL.10.LOWER.PLACESCALARDIM.1(agent, patient), the agent's place lower than the "
        "place, beside the compiled literal of every move. PLACESCALARDIM.1 is 0.5 at PLACE.1.1, "
        "1.0 at PLACE.2.1, and 0.25 at PLACE.2.2. INSTANCE.1.1.1 starts at PLACE.1.1, "
        "INSTANCE.1.1.2 at PLACE.2.1, and INSTANCE.1.2.1 at PLACE.2.2: INSTANCE.1.1.1 can climb to "
        "PLACE.2.1 alone, INSTANCE.1.1.2 nowhere, and INSTANCE.1.2.1 to either other place. Step 1 "
        "moves INSTANCE.1.1.1 up to PLACE.2.1; step 2 tries to climb from there to PLACE.2.2, "
        "which is lower, an illegal-event error.",
        at(P, Q, R),
        state([], [], []),
        [
            loc_step([move("PLACEEVENTTYPE.4", A, Q)], loc_legal(P, Q, R), Q, Q, R),
            {"events": [move("PLACEEVENTTYPE.4", A, R)], "legal": loc_legal(Q, Q, R)},
        ],
        {"step": 2, "kind": "illegal"},
    ),
    (
        "hand_48_partners_lower_holds_and_fails_after_move",
        "PARTNERS with a LOWER relation holds, and fails after a move (stage d2): EVENTTYPE2.9 "
        "(say, look up to) needs PARTNERS.PAIRFL.10.LOWER.PLACESCALARDIM.1(agent, patient), the "
        "agent's place lower than the patient's on PLACESCALARDIM.1 (0.5 at PLACE.1.1, 1.0 at "
        "PLACE.2.1, 0.25 at PLACE.2.2). With INSTANCE.1.1.1 at PLACE.1.1, INSTANCE.1.1.2 at "
        "PLACE.2.1, and INSTANCE.1.2.1 at PLACE.2.2 it is legal for (INSTANCE.1.1.1, "
        "INSTANCE.1.1.2), (INSTANCE.1.2.1, INSTANCE.1.1.1), and (INSTANCE.1.2.1, INSTANCE.1.1.2). "
        "Step 1: INSTANCE.1.1.1 looks up to INSTANCE.1.1.2, which gains BOOLFL.2. Step 2: "
        "INSTANCE.1.1.2 goes to PLACE.2.2, the lowest place, which it now shares with "
        "INSTANCE.1.2.1; the fact holds for (INSTANCE.1.1.2, INSTANCE.1.1.1) and (INSTANCE.1.2.1, "
        "INSTANCE.1.1.1) alone, two at one place being neither lower nor higher. Step 3: "
        "EVENTTYPE2.9 (INSTANCE.1.1.1, INSTANCE.1.1.2) fails the fact, an illegal-event error.",
        at(P, Q, R),
        state([], [], []),
        [
            loc_step([ev("EVENTTYPE2.9", A, B)], loc_legal(P, Q, R), P, Q, R, state([], [B2], [])),
            loc_step(
                [move("PLACEEVENTTYPE.1", B, R)],
                loc_legal(P, Q, R),
                P,
                R,
                R,
                state([], [B2], []),
            ),
            {"events": [ev("EVENTTYPE2.9", A, B)], "legal": loc_legal(P, R, R)},
        ],
        {"step": 3, "kind": "illegal"},
    ),
    (
        "hand_57_move_to_neighboring_place_only",
        "A move to a neighboring place is legal, and one to a place that is not a neighbor is "
        "not (stage d4, fixture 2): PLACEEVENTTYPE.5 (say, step) is a move that needs "
        "VIA.PAIRFL.10.PLACERELATION.ADJACENT(agent, patient), the agent's place next to the "
        "place, of origin adjacent, after the compiled literal of every move. The places lie in a "
        "line on PLACECOORDINATE.1 (0.0 at PLACE.1.1, 0.5 at PLACE.2.1, 1.0 at PLACE.2.2) with "
        "the distance 0.6, so PLACE.2.1 is next to both others and PLACE.1.1 and PLACE.2.2 are "
        "not neighbors. Everyone starts at PLACE.1.1, so step is legal toward PLACE.2.1 alone. "
        "Step 1: INSTANCE.1.1.1 steps to PLACE.2.1; from there step is legal toward both other "
        "places. Step 2: INSTANCE.1.1.2 tries to step from PLACE.1.1 to PLACE.2.2, which is not "
        "a neighbor, an illegal-event error.",
        ALL_AT_P,
        state([], [], []),
        [
            loc_step([move("PLACEEVENTTYPE.5", A, Q)], loc_legal(P, P, P), Q, P, P),
            {"events": [move("PLACEEVENTTYPE.5", B, R)], "legal": loc_legal(Q, P, P)},
        ],
        {"step": 2, "kind": "illegal"},
    ),
    (
        "hand_58_partners_adjacent_holds_both_ways_and_fails_after_move",
        "PARTNERS over the symmetric relation PLACERELATION.ADJACENT holds in both orders, and "
        "fails after a move (stage d4, WM.112; the specification's fixture 16 on the relation "
        "side): EVENTTYPE2.16 (say, wave to) needs "
        "PARTNERS.PAIRFL.10.PLACERELATION.ADJACENT(agent, patient), the two entities' places "
        "next to each other. With INSTANCE.1.1.1 at PLACE.1.1, INSTANCE.1.1.2 at PLACE.2.1, and "
        "INSTANCE.1.2.1 at PLACE.2.2 it is legal for (INSTANCE.1.1.1, INSTANCE.1.1.2) and "
        "(INSTANCE.1.1.2, INSTANCE.1.2.1) and for each pair the other way round. Step 1: "
        "INSTANCE.1.1.1 waves to INSTANCE.1.1.2, which gains BOOLFL.2. Step 2: INSTANCE.1.1.2 "
        "goes to PLACE.2.2 (PLACEEVENTTYPE.1, a move without the neighbor literal), which it now "
        "shares with INSTANCE.1.2.1: no two entities are at neighboring places (two at one place "
        "are not neighbors, and PLACE.1.1 and PLACE.2.2 are not), so wave is legal for nobody. "
        "Step 3: EVENTTYPE2.16 (INSTANCE.1.1.1, INSTANCE.1.1.2) fails the fact, an illegal-event "
        "error.",
        at(P, Q, R),
        state([], [], []),
        [
            loc_step([ev("EVENTTYPE2.16", A, B)], loc_legal(P, Q, R), P, Q, R, state([], [B2], [])),
            loc_step(
                [move("PLACEEVENTTYPE.1", B, R)],
                loc_legal(P, Q, R),
                P,
                R,
                R,
                state([], [B2], []),
            ),
            {"events": [ev("EVENTTYPE2.16", A, B)], "legal": loc_legal(P, R, R)},
        ],
        {"step": 3, "kind": "illegal"},
    ),
]


def link_step(events, legal_before, between, a, b, c):
    """A step of a link case (stage d3a): no Boolean fluent true after it, the pairs between
    entities ``between`` (as ``pairs`` lists them) followed by the location pairs."""
    return {
        "events": events,
        "legal": legal_before,
        "derived": state([], [], []),
        "state": state([], [], []),
        "pairs": between + located(a, b, c),
    }


def except_pairs(*excluded):
    """Every ordered pair but the given ones, in PAIRS order."""
    return [p for p in PAIRS if p not in excluded]


LINK_CASES = [
    # (name, description, initial pairs between entities, steps, error); every entity starts
    # at PLACE.1.1 with no Boolean fluent true and both numeric fluents at 0
    (
        "hand_49_inclusion_blocks_add_without_including_pair",
        "An inclusion blocks an add whose including pair is absent (stage d3a, fixture 4): "
        "LINK.2 includes PAIRFL.6 (say, whispers to) in PAIRFL.5 (say, talks to), so EVENTTYPE2.11 "
        "(whisper), which adds PAIRFL.6(agent, patient), carries the compiled literal "
        "PAIRFL.5(agent, patient) of origin link. With no pair it is legal for nobody. Step 1: "
        "EVENTTYPE2.10 (talk; INSTANCE.1.1.1, INSTANCE.1.1.2), legal for every ordered pair while "
        "everyone is at PLACE.1.1, adds PAIRFL.5(INSTANCE.1.1.1, INSTANCE.1.1.2). Then whisper is "
        "legal for that ordered pair alone (PAIRFL.5 is general, so the reverse does not hold), "
        "and so is hush (EVENTTYPE2.13). Step 2: INSTANCE.1.1.1 whispers to INSTANCE.1.1.2, and "
        "shout (EVENTTYPE2.12), whose exclusion's literal is NOT PAIRFL.6(agent, patient), is no "
        "longer legal for that pair. Step 3: EVENTTYPE2.11 (INSTANCE.1.1.2, INSTANCE.1.1.1) "
        "fails its compiled literal, an illegal-event error.",
        [],
        [
            link_step([ev("EVENTTYPE2.10", A, B)], loc_legal(P, P, P), pairs((P5, A, B)), P, P, P),
            link_step(
                [ev("EVENTTYPE2.11", A, B)],
                loc_legal(P, P, P, whisper=[(A, B)], hush=[(A, B)]),
                pairs((P5, A, B), (P6, A, B)),
                P,
                P,
                P,
            ),
            {
                "events": [ev("EVENTTYPE2.11", B, A)],
                "legal": loc_legal(
                    P, P, P, whisper=[(A, B)], hush=[(A, B)], shout=except_pairs((A, B))
                ),
            },
        ],
        {"step": 3, "kind": "illegal"},
    ),
    (
        "hand_50_exclusion_blocks_add_when_excluded_pair_holds",
        "An exclusion blocks an add whose excluded pair holds (stage d3a, fixture 5): LINK.3 "
        "excludes PAIRFL.7 (say, shouts at) from PAIRFL.6 (say, whispers to), so EVENTTYPE2.12 "
        "(shout), which adds PAIRFL.7(agent, patient), carries the compiled literal NOT "
        "PAIRFL.6(agent, patient) of origin link. INSTANCE.1.1.1 starts talking and whispering to "
        "INSTANCE.1.1.2 (PAIRFL.5 and PAIRFL.6, as LINK.2 requires), so shout is legal for every "
        "ordered pair but that one. Step 1: INSTANCE.1.1.2 shouts at INSTANCE.1.1.1, a pair of "
        "PAIRFL.7 that breaks no link (PAIRFL.6 does not hold in that direction). Step 2: "
        "EVENTTYPE2.12 (INSTANCE.1.1.1, INSTANCE.1.1.2) fails its compiled literal, an "
        "illegal-event error.",
        pairs((P5, A, B), (P6, A, B)),
        [
            link_step(
                [ev("EVENTTYPE2.12", B, A)],
                loc_legal(P, P, P, whisper=[(A, B)], hush=[(A, B)], shout=except_pairs((A, B))),
                pairs((P5, A, B), (P6, A, B), (P7, B, A)),
                P,
                P,
                P,
            ),
            {
                "events": [ev("EVENTTYPE2.12", A, B)],
                "legal": loc_legal(
                    P, P, P, whisper=[(A, B)], hush=[(A, B)], shout=except_pairs((A, B))
                ),
            },
        ],
        {"step": 2, "kind": "illegal"},
    ),
    (
        "hand_51_move_ends_scoped_pairs_as_first_and_second_argument",
        "The automatic ending: a move ends the mover's scoped pairs, as first and as second "
        "argument (stage d3a, fixture 6): LINK.1 scopes PAIRFL.5 (say, talks to) to the location "
        "fluent, so every move carries the ending END PAIRFL.5(agent). Everyone starts at "
        "PLACE.1.1, INSTANCE.1.1.1 talking to INSTANCE.1.1.2, INSTANCE.1.2.1 to INSTANCE.1.1.1, "
        "and INSTANCE.1.1.2 to INSTANCE.1.2.1. Step 1: INSTANCE.1.1.1 goes to PLACE.2.1 "
        "(PLACEEVENTTYPE.1); after every named effect the ending clears its row and its column "
        "on PAIRFL.5, so (INSTANCE.1.1.1, INSTANCE.1.1.2) and (INSTANCE.1.2.1, INSTANCE.1.1.1) "
        "go, and (INSTANCE.1.1.2, INSTANCE.1.2.1), between the two who stayed, holds on. A "
        "history records the two endings with the cause scope. Then talk (EVENTTYPE2.10), whose "
        "scope's compiled literal is SAME.PAIRFL.10(agent, patient), is legal for the two at "
        "PLACE.1.1 alone, in both orders, and whisper and hush for (INSTANCE.1.1.2, "
        "INSTANCE.1.2.1) alone.",
        pairs((P5, A, B), (P5, B, C), (P5, C, A)),
        [
            link_step(
                [move("PLACEEVENTTYPE.1", A, Q)],
                loc_legal(
                    P,
                    P,
                    P,
                    whisper=[(A, B), (B, C), (C, A)],
                    hush=[(A, B), (B, C), (C, A)],
                ),
                pairs((P5, B, C)),
                Q,
                P,
                P,
            ),
            link_step(
                [],
                loc_legal(Q, P, P, whisper=[(B, C)], hush=[(B, C)]),
                pairs((P5, B, C)),
                Q,
                P,
                P,
            ),
        ],
        None,
    ),
    (
        "hand_52_inclusions_ending",
        "An inclusion's ending: ending the including pair ends the included one (stage d3a, "
        "fixture 7): LINK.2 includes PAIRFL.6 (say, whispers to) in PAIRFL.5 (say, talks to). "
        "Everyone starts at PLACE.1.1, INSTANCE.1.1.1 talking and whispering to INSTANCE.1.1.2 "
        "and to INSTANCE.1.2.1. Step 1: EVENTTYPE2.13 (hush; INSTANCE.1.1.1, INSTANCE.1.1.2) "
        "deletes PAIRFL.5(agent, patient), and its compiled effect PAIRFL.6(agent, patient) := 0 "
        "of origin link deletes the included pair in the same step; the pairs toward "
        "INSTANCE.1.2.1 stay. Step 2: INSTANCE.1.2.1 goes to PLACE.2.1, and the move's ending "
        "END PAIRFL.5(agent) clears its column on PAIRFL.5 and, because PAIRFL.5 includes "
        "PAIRFL.6, on PAIRFL.6 too: no pair between entities is left. Step 3: nothing happens; "
        "talk is legal for the two at PLACE.1.1 in both orders, shout for every ordered pair, "
        "whisper and hush for nobody.",
        pairs((P5, A, B), (P5, A, C), (P6, A, B), (P6, A, C)),
        [
            link_step(
                [ev("EVENTTYPE2.13", A, B)],
                loc_legal(
                    P,
                    P,
                    P,
                    whisper=[(A, B), (A, C)],
                    hush=[(A, B), (A, C)],
                    shout=except_pairs((A, B), (A, C)),
                ),
                pairs((P5, A, C), (P6, A, C)),
                P,
                P,
                P,
            ),
            link_step(
                [move("PLACEEVENTTYPE.1", C, Q)],
                loc_legal(P, P, P, whisper=[(A, C)], hush=[(A, C)], shout=except_pairs((A, C))),
                [],
                P,
                P,
                Q,
            ),
            link_step([], loc_legal(P, P, Q), [], P, P, Q),
        ],
        None,
    ),
]


def carry_legal(a, b, c, held=(), chain=(), **more):
    """The legal bindings with the entities at the given places and ``held`` the entities
    someone holds up (PAIRFL.8, carrying always): a held entity cannot move by itself, so go,
    join, and climb leave it out, and nobody can lift it (its column is full); a follower
    (PAIRFL.9, carrying conditionally) can move and be lifted, and ``follow`` is given apart
    when someone follows. Since stage d6 ``chain`` lists the ordered pairs ``(x, y)`` with
    ``CHAIN.PAIRFL.8(x, y)``, and nobody lifts an entity that holds them up, directly or through
    a chain (the compiled literal ``NOT CHAIN.PAIRFL.8(patient, agent)``)."""
    free = lambda rows: [r for r in rows if r["agent"] not in held]  # noqa: E731
    return loc_legal(
        a,
        b,
        c,
        go=free(go_legal(a, b, c)),
        join=free(join_legal(a, b, c)),
        climb=free(climb_legal(a, b, c)),
        step=free(step_legal(a, b, c)),
        lift=[
            r
            for r in meet_legal(a, b, c)
            if r["patient"] not in held and (r["patient"], r["agent"]) not in chain
        ],
        **more,
    )


def carry_step(events, legal_before, between, a, b, c, state_after=None):
    """A step of a carry case (stage d3b): the pairs between entities ``between`` followed by
    the location pairs, and the Boolean state after it (none true by default)."""
    return {
        "events": events,
        "legal": legal_before,
        "derived": state([], [], []),
        "state": state([], [], []) if state_after is None else state_after,
        "pairs": between + located(a, b, c),
    }


def FOLLOW_UNDER_B_FOLLOWS_A(a, b, c):  # noqa: N802
    """Follow's legal bindings while INSTANCE.1.1.2 follows INSTANCE.1.1.1: not for the
    follower as agent (its row is full), and not for INSTANCE.1.1.1 toward its follower, which
    would close a loop (stage d6)."""
    return [
        r for r in meet_legal(a, b, c) if r["agent"] != B and (r["agent"], r["patient"]) != (A, B)
    ]


CARRY_CASES = [
    # (name, description, initial Boolean state, initial pairs between entities, steps, error);
    # every entity starts at PLACE.1.1 with both numeric fluents at 0
    (
        "hand_53_carrying_always_through_a_chain_of_two",
        "Carrying, always: the host moves, and its component moves with it, through a chain of "
        "two (stage d3b, fixture 8): PAIRFL.8 (say, holds up) carries always, with the first "
        "argument as the carrier, and LINK.4 scopes it to the location fluent. Everyone starts "
        "at PLACE.1.1, INSTANCE.1.1.1 holding up INSTANCE.1.1.2 and INSTANCE.1.1.2 holding up "
        "INSTANCE.1.2.1. The held-up two cannot move by themselves (the carry literal NOT "
        "SOMEOF.PAIRFL.8(agent) of origin carry on every move), and nobody can lift them (their "
        "columns are full), so go and climb are legal for INSTANCE.1.1.1 alone, join for nobody, "
        "and lift for nobody either, since stage d6: INSTANCE.1.1.1 holds up both others, "
        "directly or through the chain, so lifting it would close a loop (the compiled literal "
        "NOT CHAIN.PAIRFL.8(patient, agent) of origin acyclic). Step 1: INSTANCE.1.1.1 goes to "
        "PLACE.2.1 (PLACEEVENTTYPE.1); its carry group is all three, through the chain, so after "
        "the named effect the carry effect CARRY PAIRFL.8(agent) puts INSTANCE.1.1.2 and "
        "INSTANCE.1.2.1 at PLACE.2.1 too, and the endings spare the pairs between members: both "
        "pairs of PAIRFL.8 hold on. A history records the two carried changes of place with the "
        "cause carried and each one's direct carrier. Step 2: nothing happens; everyone is at "
        "PLACE.2.1, so rest is legal for nobody and go for INSTANCE.1.1.1 toward the two other "
        "places.",
        state([], [], []),
        pairs((P8, A, B), (P8, B, C)),
        [
            carry_step(
                [move("PLACEEVENTTYPE.1", A, Q)],
                carry_legal(P, P, P, held=(B, C), chain=[(A, B), (B, C), (A, C)]),
                pairs((P8, A, B), (P8, B, C)),
                Q,
                Q,
                Q,
            ),
            carry_step(
                [],
                carry_legal(Q, Q, Q, held=(B, C), chain=[(A, B), (B, C), (A, C)]),
                pairs((P8, A, B), (P8, B, C)),
                Q,
                Q,
                Q,
            ),
        ],
        None,
    ),
    (
        "hand_54_carried_entity_cannot_move_by_itself",
        "Carrying, always: a carried entity cannot move by itself (stage d3b, fixture 9): "
        "INSTANCE.1.1.1 holds up INSTANCE.1.1.2 (PAIRFL.8), everyone at PLACE.1.1. Every move "
        "carries the compiled literal NOT SOMEOF.PAIRFL.8(agent) of origin carry, so go, join, "
        "and climb are legal for INSTANCE.1.1.1 and INSTANCE.1.2.1 alone; lift is legal for the "
        "ordered pairs toward INSTANCE.1.1.1 or INSTANCE.1.2.1 but (INSTANCE.1.1.2, "
        "INSTANCE.1.1.1), which would close a loop (stage d6). Step 1: "
        "PLACEEVENTTYPE.1 (INSTANCE.1.1.2, PLACE.2.1) fails the carry literal, an illegal-event "
        "error.",
        state([], [], []),
        pairs((P8, A, B)),
        [
            {
                "events": [move("PLACEEVENTTYPE.1", B, Q)],
                "legal": carry_legal(P, P, P, held=(B,), chain=[(A, B)]),
            },
        ],
        {"step": 1, "kind": "illegal"},
    ),
    (
        "hand_55_carrying_conditional_comes_along_or_stays",
        "Carrying, conditional: the partner comes along when the condition holds, and stays, "
        "with the pair ended, when it fails (stage d3b, fixture 10): PAIRFL.9 (say, follows) "
        "carries conditionally, with the second argument as the carrier and the condition "
        "carried.BOOLFL.1 (the follower is awake), scoped by LINK.5. Everyone starts at "
        "PLACE.1.1, INSTANCE.1.1.2 following INSTANCE.1.1.1 and awake (BOOLFL.1). A follower can "
        "move by itself (a conditional carrying pair fluent compiles no carry literal), so go is "
        "legal for everyone; follow (EVENTTYPE2.15) is legal for the ordered pairs at one place "
        "whose agent follows nobody, so not for INSTANCE.1.1.2, and (since stage d6) whose "
        "patient does not follow the agent, directly or through a chain, so not for "
        "(INSTANCE.1.1.1, INSTANCE.1.1.2) either. Step 1: INSTANCE.1.1.1 goes to "
        "PLACE.2.1; the condition holds, so INSTANCE.1.1.2 comes along (the carry effect CARRY "
        "PAIRFL.9(agent)), and the pair holds on; a history records the carried change with its "
        "carrier. Step 2: EVENTTYPE1.3 (INSTANCE.1.1.2) clears its BOOLFL.1. Step 3: "
        "INSTANCE.1.1.1 goes back to PLACE.1.1; the condition fails, so INSTANCE.1.1.2 stays at "
        "PLACE.2.1 and the move's ending END PAIRFL.9(agent) ends the pair (the two no longer "
        "share a place). Step 4: nothing happens; follow is legal for the two at PLACE.1.1 in "
        "both orders.",
        state([], [B1], []),
        pairs((P9, B, A)),
        [
            carry_step(
                [move("PLACEEVENTTYPE.1", A, Q)],
                carry_legal(P, P, P, follow=FOLLOW_UNDER_B_FOLLOWS_A(P, P, P)),
                pairs((P9, B, A)),
                Q,
                Q,
                P,
                state_after=state([], [B1], []),
            ),
            carry_step(
                [ev("EVENTTYPE1.3", B)],
                carry_legal(Q, Q, P, follow=FOLLOW_UNDER_B_FOLLOWS_A(Q, Q, P)),
                pairs((P9, B, A)),
                Q,
                Q,
                P,
            ),
            carry_step(
                [move("PLACEEVENTTYPE.1", A, P)],
                carry_legal(Q, Q, P, follow=FOLLOW_UNDER_B_FOLLOWS_A(Q, Q, P)),
                [],
                P,
                Q,
                P,
            ),
            carry_step([], carry_legal(P, Q, P), [], P, Q, P),
        ],
        None,
    ),
    (
        "hand_56_interference_move_with_carried_entity_and_reader_of_its_place",
        "Interference: a move with a carried entity and an event that reads the carried "
        "entity's place (stage d3b, fixture 14): INSTANCE.1.1.1 holds up INSTANCE.1.1.2 "
        "(PAIRFL.8, carrying always), everyone at PLACE.1.1. Step 1: PLACEEVENTTYPE.1 "
        "(INSTANCE.1.1.1, PLACE.2.1) writes the location row of every member of its carry "
        "group, INSTANCE.1.1.2's among them, and EVENTTYPE2.7 (meet; INSTANCE.1.2.1, "
        "INSTANCE.1.1.2) reads both rows through SAME.PAIRFL.10(agent, patient): the two "
        "together is an interference error.",
        state([], [], []),
        pairs((P8, A, B)),
        [
            {
                "events": [move("PLACEEVENTTYPE.1", A, Q), ev("EVENTTYPE2.7", C, B)],
                "legal": carry_legal(P, P, P, held=(B,), chain=[(A, B)]),
            },
        ],
        {"step": 1, "kind": "interference"},
    ),
]


CHAIN_CASES = [
    # (name, description, initial pairs, steps, error); every entity starts with no Boolean
    # fluent, both numeric fluents at 0, and at PLACE.1.1
    (
        "hand_59_acyclic_add_blocked_by_closing_a_loop",
        "Acyclic: an add that would close a loop is blocked (stage d6, fixture 11): PAIRFL.2 "
        "(say, above) is acyclic, INSTANCE.1.1.1 is above INSTANCE.1.1.2, and INSTANCE.1.1.2 is "
        "above INSTANCE.1.2.1. EVENTTYPE2.4 adds PAIRFL.2(agent, patient) with the compiled "
        "literals NOT PAIRFL.2(patient, agent) of origin profile and NOT CHAIN.PAIRFL.2(patient, "
        "agent) of origin acyclic. No pair leads directly from INSTANCE.1.1.1 to INSTANCE.1.2.1, "
        "so the profile literal alone would let EVENTTYPE2.4 (INSTANCE.1.2.1, INSTANCE.1.1.1) "
        "through, but the chain INSTANCE.1.1.1, INSTANCE.1.1.2, INSTANCE.1.2.1 makes "
        "CHAIN.PAIRFL.2(INSTANCE.1.1.1, INSTANCE.1.2.1) true, so the add that would close the "
        "loop is not legal; the two reverse pairs are blocked by both literals, and the three "
        "ordered pairs along the chain are legal. Tower over (EVENTTYPE2.17) is legal for the "
        "three ordered pairs the chain reaches, lower (EVENTTYPE2.18) for the two pairs that "
        "hold. Applying the blocked add is an illegal-event error.",
        pairs((P2, A, B), (P2, B, C)),
        [
            {
                "events": [ev("EVENTTYPE2.4", C, A)],
                "legal": legal(
                    [A, C],
                    [],
                    False,
                    e24=[(A, B), (A, C), (B, C)],
                    tower=[(A, B), (A, C), (B, C)],
                    lower=[(A, B), (B, C)],
                ),
            }
        ],
        {"step": 1, "kind": "illegal"},
    ),
    (
        "hand_60_chain_holds_through_two_links_and_fails_when_a_link_ends",
        "A chain fact holds through two links, and fails when a link ends (stage d6, fixture "
        "12): INSTANCE.1.1.1 is above INSTANCE.1.1.2, which is above INSTANCE.1.2.1, so "
        "CHAIN.PAIRFL.2(INSTANCE.1.1.1, INSTANCE.1.2.1) holds through the two pairs though no "
        "pair joins the two directly. Step 1: tower over (EVENTTYPE2.17, INSTANCE.1.1.1, "
        "INSTANCE.1.2.1) is legal and sets BOOLFL.2 of INSTANCE.1.2.1; no pair changes. Step 2: "
        "lower (EVENTTYPE2.18, INSTANCE.1.1.2, INSTANCE.1.2.1) deletes the second pair, so the "
        "chain from INSTANCE.1.1.1 reaches INSTANCE.1.1.2 alone, and BOOLFL.2 of INSTANCE.1.2.1 "
        "holds on by inertia. Step 3: tower over (INSTANCE.1.1.1, INSTANCE.1.2.1) is no longer "
        "legal, an illegal-event error.",
        pairs((P2, A, B), (P2, B, C)),
        [
            pair_step(
                [ev("EVENTTYPE2.17", A, C)],
                legal(
                    [A, C],
                    [],
                    False,
                    e24=[(A, B), (A, C), (B, C)],
                    tower=[(A, B), (A, C), (B, C)],
                    lower=[(A, B), (B, C)],
                ),
                state([], [], []),
                pairs((P2, A, B), (P2, B, C)),
                state([], [], [B2]),
            ),
            pair_step(
                [ev("EVENTTYPE2.18", B, C)],
                legal(
                    [A, C],
                    [],
                    False,
                    e24=[(A, B), (A, C), (B, C)],
                    tower=[(A, B), (A, C), (B, C)],
                    lower=[(A, B), (B, C)],
                ),
                state([], [], []),
                pairs((P2, A, B)),
                state([], [], [B2]),
            ),
            {
                "events": [ev("EVENTTYPE2.17", A, C)],
                "legal": legal(
                    [A, C],
                    [],
                    False,
                    e24=[(A, B), (A, C), (B, C), (C, A), (C, B)],
                    tower=[(A, B)],
                    lower=[(A, B)],
                ),
            },
        ],
        {"step": 3, "kind": "illegal"},
    ),
    (
        "hand_61_interference_chain_reader_and_adder_of_the_same_pair_fluent",
        "Interference: an event that reads a chain and an event that adds a link of the same "
        "pair fluent (stage d6, fixture 15): INSTANCE.1.1.1 is above INSTANCE.1.1.2. Tower over "
        "(EVENTTYPE2.17, INSTANCE.1.1.1, INSTANCE.1.1.2) reads CHAIN.PAIRFL.2(agent, patient), "
        "which reads every pair of PAIRFL.2; EVENTTYPE2.4 (INSTANCE.1.1.2, INSTANCE.1.2.1) "
        "writes the pair from INSTANCE.1.1.2 to INSTANCE.1.2.1, which no literal of the first "
        "event names. Both are legal; applying them together is an interference error, so an "
        "event never reads a chain that another event of its step is lengthening.",
        pairs((P2, A, B)),
        [
            {
                "events": [ev("EVENTTYPE2.17", A, B), ev("EVENTTYPE2.4", B, C)],
                "legal": legal(
                    [A, C],
                    [],
                    False,
                    e24=[(A, B), (A, C), (B, C), (C, A), (C, B)],
                    tower=[(A, B)],
                    lower=[(A, B)],
                ),
            }
        ],
        {"step": 1, "kind": "interference"},
    ),
]


def hand_fixtures() -> list[dict[str, Any]]:
    """Every hand-written fixture, assembled from the hand world and the cases. The cases of
    phases (a) and (b) start with no pair and no event of theirs writes one, so their pairs
    after every step are none between entities; since stage c3a every entity of the earlier
    cases starts at PLACE.1.1 and nothing moves, so the location pairs after every step are the
    initial ones."""
    fixtures = []
    for name, description, initial, steps, error in CASES:
        with_numeric = [
            dict(step, numeric=drifted(k), pairs=AT_P) if "state" in step else dict(step)
            for k, step in enumerate(steps, start=1)
        ]
        fixtures.append(
            fixture_record(
                name,
                description,
                DEFINITION,
                ENTITIES,
                initial,
                with_numeric,
                error,
                ZERO,
                places=PLACES,
                initial_pairs=[],
                initial_places=ALL_AT_P,
            )
        )
    for name, description, initial, numbers, steps, error, comparisons in NUMERIC_CASES:
        with_pairs = [dict(step, pairs=AT_P) if "state" in step else dict(step) for step in steps]
        fixtures.append(
            fixture_record(
                name,
                description,
                DEFINITION,
                ENTITIES,
                initial,
                with_pairs,
                error,
                numbers,
                comparisons,
                places=PLACES,
                initial_pairs=[],
                initial_places=ALL_AT_P,
            )
        )
    for name, description, initial_pairs, steps, error in PAIR_CASES:
        with_numeric = [
            dict(step, numeric=drifted(k), pairs=step["pairs"] + AT_P)
            if "state" in step
            else dict(step)
            for k, step in enumerate(steps, start=1)
        ]
        fixtures.append(
            fixture_record(
                name,
                description,
                DEFINITION,
                ENTITIES,
                state([], [], []),
                with_numeric,
                error,
                ZERO,
                places=PLACES,
                initial_pairs=initial_pairs,
                initial_places=ALL_AT_P,
            )
        )
    for name, description, initial_places, initial, steps, error in LOCATION_CASES:
        with_numeric = [
            dict(step, numeric=drifted(k)) if "state" in step else dict(step)
            for k, step in enumerate(steps, start=1)
        ]
        fixtures.append(
            fixture_record(
                name,
                description,
                DEFINITION,
                ENTITIES,
                initial,
                with_numeric,
                error,
                ZERO,
                places=PLACES,
                initial_pairs=[],
                initial_places=initial_places,
            )
        )
    for name, description, initial_pairs, steps, error in LINK_CASES:
        with_numeric = [
            dict(step, numeric=drifted(k)) if "state" in step else dict(step)
            for k, step in enumerate(steps, start=1)
        ]
        fixtures.append(
            fixture_record(
                name,
                description,
                DEFINITION,
                ENTITIES,
                state([], [], []),
                with_numeric,
                error,
                ZERO,
                places=PLACES,
                initial_pairs=initial_pairs,
                initial_places=ALL_AT_P,
            )
        )
    for name, description, initial, initial_pairs, steps, error in CARRY_CASES:
        with_numeric = [
            dict(step, numeric=drifted(k)) if "state" in step else dict(step)
            for k, step in enumerate(steps, start=1)
        ]
        fixtures.append(
            fixture_record(
                name,
                description,
                DEFINITION,
                ENTITIES,
                initial,
                with_numeric,
                error,
                ZERO,
                places=PLACES,
                initial_pairs=initial_pairs,
                initial_places=ALL_AT_P,
            )
        )
    for name, description, initial_pairs, steps, error in CHAIN_CASES:
        with_numeric = [
            dict(step, numeric=drifted(k), pairs=step["pairs"] + AT_P)
            if "state" in step
            else dict(step)
            for k, step in enumerate(steps, start=1)
        ]
        fixtures.append(
            fixture_record(
                name,
                description,
                DEFINITION,
                ENTITIES,
                state([], [], []),
                with_numeric,
                error,
                ZERO,
                places=PLACES,
                initial_pairs=initial_pairs,
                initial_places=ALL_AT_P,
            )
        )
    return fixtures


def main(folder: Path = FOLDER) -> None:
    for fixture in hand_fixtures():
        print(write_fixture(folder / f"{fixture['name']}.json", fixture))


if __name__ == "__main__":
    main()
