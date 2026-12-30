"""The figures of the default and tiny runs: one snapshot for the tests, and the guides' figures.

python -m semantic_world.figures snapshot [--runs runs] [--snapshot tests/figures/snapshot.yaml]
python -m semantic_world.figures guides [--runs runs] [--snapshot ...] [--check]

A figure is a number, a label, or a short text that a run's files hold: ``config.yaml``,
``world_stats.yaml``, ``definition.json``, and ``derived/`` of a world run, and ``config.yaml``
and ``stats.yaml`` of a corpus run. ``world_figures`` and ``corpus_figures`` read them into one
mapping each. The snapshot (``tests/figures/snapshot.yaml``) holds the figures of the tiny and
default worlds and corpora (with the phase (c) settings since stage c4a, Jon's ruling WM.63),
of the ``tiny_pairs`` world (stage c2a's world from an event file, whose identity must not move),
and of the ``tiny_place_chain`` world (stage c3a's), and the baselines of the settings that turn
a feature off (the rule-set identity of each world without an event file with the feature off,
and the hash of the tiny corpus's ``documents.jsonl`` without conditional effects). One test
compares a regenerated run with the snapshot; ``snapshot`` rewrites the file on purpose and
prints what moved.

The guides quote figures between marker comments, ``<!--figure:KEY|FORMAT-->TEXT<!--/figure-->``,
where ``KEY`` is a dotted path into the figures (``default.corpus.sentences``,
``tiny.world.rule_set_short``, ``baselines.conditional_effects_off.default.rule_set_short``) and
``FORMAT`` an optional Python format specification (``,`` for a thousands separator, ``d`` for a
plain integer, ``.3f``, ``.0%``). A figure that is a whole fenced block (a quick start's output)
has its markers on lines of their own around the block, because a Markdown line that opens an
HTML comment is an HTML block to its end. ``guides`` rewrites every marked figure from the runs and
prints what moved; ``--check`` prints without writing. Prose around a figure stays hand-written,
and a figure from another run, or a run time, is hand-written with the date of its run.

The guides' examples of the tiny corpus are figures too (Jon's ruling 5 of WM.76), under
``tiny.examples``: a sentence in its four renderings, rule statements, comparisons, the first
sentences of a category document and of a situational narrative, a parse tree, and a pair of a
test set. ``corpus_examples`` reads them from the rendered tiny run (``documents.jsonl`` and
``tests/``). Each example is chosen by a stated property (``EXAMPLES``), never by its words or
its label, and is written with its label; ``guides`` fails, as for a missing figure, when no
sentence of the run has the property. The prose beside an example describes the form the
property guarantees, because the script cannot rewrite prose. The examples are not part of the
snapshot: they are texts of one run, and the spelled rendering needs the word forms.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml

REPO = Path(__file__).resolve().parents[2]
SNAPSHOT_FILE = REPO / "tests" / "figures" / "snapshot.yaml"
RUNS = REPO / "runs"
CONSTRAINT_FAMILIES = ("agent", "patient", "cross", "key_lock", "comparison")
"""The families of a constraint (``config.CONSTRAINT_FAMILIES``), in the figures' order."""


def _every_family(counted: Mapping[str, int]) -> dict[str, int]:
    """The constraint-family counts of a statistics block with every family present: the
    world's statistics count only the families drawn, and a guide's figure of a family no
    constraint of the run belongs to is 0, not missing (stage d7b, when the default world drew
    no key-lock constraint); a count under another key (``explicit``, the constraints an event
    file gives) is kept after them."""
    filled = {family: int(counted.get(family, 0)) for family in CONSTRAINT_FAMILIES}
    filled.update({key: int(value) for key, value in counted.items() if key not in filled})
    return filled


WORLD_CONFIGS = {
    "tiny": "data/world/tiny.yaml",
    "default": "data/world/default.yaml",
    "tiny_pairs": "data/world/tiny_pairs.yaml",
    "tiny_place_chain": "data/world/tiny_place_chain.yaml",
    "tiny_carry": "data/world/tiny_carry.yaml",
    "tiny_assembly": "data/world/tiny_assembly.yaml",
    "tiny_link_ending": "data/world/tiny_link_ending.yaml",
    "tiny_links": "data/world/tiny_links.yaml",
    "tiny_arrangement": "data/world/tiny_arrangement.yaml",
    "tiny_stack": "data/world/tiny_stack.yaml",
}
"""The worlds of the snapshot. ``tiny`` and ``default`` carry the phase (c) settings since stage
c4a (WM.63; until then they lived in ``tiny_full.yaml`` and ``default_full.yaml``, which stage
c4a removed) and the phase (d) settings since stage d7b (WM.161 and WM.162; until then they lived
in a second ``tiny_full.yaml`` and ``default_full.yaml``, from stage d2 on, which stage d7b
removed), ``tiny_pairs`` is stage c2a's world from an event file, kept so that its identity
is tested, and ``tiny_place_chain`` is stage c3a's world with a location fluent and the place
chain example's moves and acts, ``tiny_carry`` is stage d3b's world with the carry example's
two carrying pair fluents, ``tiny_assembly`` is stage d5b's world with the assembly example's
attachment pair fluent and arrangement fact, and ``tiny_link_ending`` is the stage d9a
follow-up's world (WM.198) with the link ending example's inclusion in a computed fact over the
location fluent, and ``tiny_links`` is stage d9b's world with the links example's inclusion
between two pair fluents with backward words and its scope on a pair fluent that does not carry,
and ``tiny_arrangement`` is stage d10b's world (WM.198) with the arrangement example's attachment
whose arrangement fact comes to hold in the episodes, and ``tiny_stack`` is stage d11a's world
(WM.198) with the stack example's acyclic pair fluent, whose chains the corpus states. The eight
example worlds write the phase (d) settings out at the values they had before stage d7b, and build
on the tiny taxonomy, which carries the parts since then."""
CORPUS_CONFIGS = {"tiny": "data/corpus/tiny.yaml", "default": "data/corpus/default.yaml"}
"""The corpora of the snapshot, on the tiny and default worlds (with pair fluents and places
since stage c4a)."""
BASELINE_NAMES = ("tiny", "default")
"""The worlds whose off-setting baselines the snapshot holds: every world of the snapshot
without an event file (``tiny_pairs``, ``tiny_place_chain``, ``tiny_carry``,
``tiny_assembly``, ``tiny_link_ending``, ``tiny_links``, ``tiny_arrangement``, and ``tiny_stack``
define pair fluents, place event types, carry modes, an attachment, a link, or an acyclic profile
in a file, which the off settings would refuse)."""
GUIDES = (
    "README.md",
    "docs/guides/README.md",
    "docs/guides/WORLD.md",
    "docs/guides/CORPUS.md",
    "docs/guides/WORDFORMS.md",
)
TAXONOMY_WITHOUT_PARTS_MARK = "without_parts"
"""The value of ``taxonomy`` in an off setting that swaps the world's taxonomy file for a copy
with ``parts.rich_kinds`` 0 (stage d5), by ``taxonomy_without_parts``. Until stage d7b the
swap was to the file the full configuration's taxonomy file was built on; since the parts live
in ``tiny_relations.yaml`` and ``relations.yaml`` themselves, the copy is written to a
temporary folder, and its run is byte-identical to the run without the block (the parts draw
from streams of their own, created after the taxonomy's)."""
_TAXONOMIES_WITHOUT_PARTS: dict[str, str] = {}


def taxonomy_without_parts(config: str) -> str:
    """The path of a copy of the taxonomy configuration ``config`` (relative to the repository)
    with ``parts.rich_kinds`` 0, written once per process to a temporary folder; ``config``
    itself when it has no ``parts`` block."""
    import tempfile

    path = REPO / config
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data.get("parts"), dict):
        return config
    found = _TAXONOMIES_WITHOUT_PARTS.get(config)
    if found is None:
        data["parts"] = {**data["parts"], "rich_kinds": 0}
        folder = Path(tempfile.mkdtemp(prefix="taxonomy_without_parts_"))
        copy = folder / path.name
        copy.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
        found = _TAXONOMIES_WITHOUT_PARTS[config] = str(copy)
    return found


PARTS_OFF = {
    "requirement_rules": 0,
    "attachment": 0,
    "arrangement_rules": 0,
    "arrangement_preconditions": 0,
}
ATTACHMENT_OFF = {"attachment": 0, "arrangement_rules": 0, "arrangement_preconditions": 0}
"""The three quotas of stage d5b at 0: the attachment pair fluent and the arrangement facts."""
"""The ``parts`` block with every quota of stages d5a and d5b at 0."""
LITERAL_KINDS_WITHOUT_CHAIN = {
    "pair": 0.6,
    "same": 0.1,
    "some": 0.3,
    "partners": 0.05,
    "chain": 0.0,
}
"""The kind weights of the pair literal draw with the ``chain`` kind of stage d7a at 0: the
weights of every world before the stage (the override is merged key by key into the
configuration's weights, so the chain's weight must be written, not left out). Since stage d7b
the chain is also placed by the quota ``chain_rules``, which ``chain_rules_off`` turns off."""

OFF_SETTINGS: dict[str, dict[str, Any]] = {
    "conditional_effects_off": {"event_types": {"effects": {"conditional_share": 0}}},
    "fluents_off": {"fluents": {"count": 0}},
    "two_place_off": {"event_types": {"binary": None}},
    "numeric_fluents_off": {"numeric_fluents": {"count": 0}},
    # places off turns the location fluents off with them (stage c3b; the tiny and default worlds
    # have one since stage c4a)
    # since stage d5b the quotas of the attachment pair fluent, which needs a location fluent and
    # a pair fluent between entities, go off with them (the configuration refuses them otherwise)
    "places_off": {
        "places": None,
        "place_event_types": None,
        "pair_fluents": {"locations": 0},
        "parts": ATTACHMENT_OFF,
    },
    "pair_fluents_off": {"pair_fluents": {"count": 0, "locations": 0}, "parts": ATTACHMENT_OFF},
    "locations_off": {"pair_fluents": {"locations": 0}, "parts": ATTACHMENT_OFF},
    "pair_dynamics_off": {
        "pair_fluents": {"rule_weight": 0, "derived_rules": 0, "same_rules": 0},
        "event_types": {
            "preconditions": {"pair_share": 0},
            "effects": {
                "pair_share": 0,
                "condition_kinds": {"feature": 0.4, "fluent": 0.4, "numeric": 0.2, "pair": 0},
            },
        },
    },
    # the three settings of stage d2 of phase (d), on in the held-apart tiny_full and default_full
    # alone until stage d7b (WM.63's pattern), in tiny and default since: each draws from a stream
    # created after every existing stream
    "backward_functional_off": {"pair_fluents": {"backward_functional_rate": 0}},
    "computed_literals_off": {"event_types": {"preconditions": {"computed_share": 0}}},
    "with_rules_off": {"pair_fluents": {"with_share": 0}},
    # stage d3a: the links between pair fluents, on in tiny_full and default_full alone until
    # stage d7; they draw from world:links, created after every existing stream; the attachment
    # pair fluent of stage d5b needs a scope link and carries always, so the worlds without links
    # and without carrying are also without it (the stage d5b follow-up, as places_off above)
    "links_off": {
        "pair_fluents": {"links": {"scope_share": 0, "inclusions": 0, "exclusions": 0}},
        "parts": ATTACHMENT_OFF,
    },
    # stage d3b: the carry modes (world:carry) and the computed literals in drawn conditions
    # (world:computed_conditions, WM.108), on in tiny_full and default_full alone until stage d7
    # (the d7b follow-up adds the quota conditional_rules, WM.168, from the part
    # world:carry:conditional_rules: off with the share)
    "carry_off": {
        "pair_fluents": {"carry": {"conditional_share": 0, "conditional_rules": 0}},
        "parts": ATTACHMENT_OFF,
    },
    "computed_conditions_off": {"event_types": {"effects": {"computed_share": 0}}},
    # stage d4: the places in space (world:coordinates), on in tiny_full and default_full alone
    # until stage d7; with places.space null no coordinate is drawn, no move gets a space
    # literal, and the partners kind, the adjacent_rules quota, and the direction kind read
    # nothing
    "space_off": {"places": {"space": None}},
    # stage d5: the parts (the taxonomy's rich kinds of part, part properties, and counts, from
    # the taxonomy's part streams, and the quota parts.requirement_rules from world:part_quota),
    # on in tiny_full and default_full alone until stage d7; the taxonomy without parts is the
    # file the full configuration's taxonomy file is built on (TAXONOMY_WITHOUT_PARTS)
    "parts_off": {"taxonomy": TAXONOMY_WITHOUT_PARTS_MARK, "parts": PARTS_OFF},
    # stage d5b: the attachment pair fluent and the arrangement quotas (the parts
    # world:part_quota:attachment, attachment_effects, arrangement_rules, and
    # arrangement_preconditions), on in tiny_full and default_full alone until stage d7; with
    # the three quotas at 0 nothing is read from those parts
    "attachment_off": {"parts": ATTACHMENT_OFF},
    # stage d6: the acyclic profiles (world:acyclic, the last of the phase (d) streams), on in
    # tiny_full and default_full alone until stage d7; with the share at 0 nothing is drawn from
    # it, and the acyclic pair fluents are the carrying ones alone
    "acyclic_off": {"pair_fluents": {"acyclic_share": 0}},
    # stage d7a: the chain kind (the parts world:acyclic:chain and chain_conditions, WM.156), on
    # in tiny_full and default_full alone until stage d7b; with the weight at 0 nothing is read
    # from the parts, and every pair literal is drawn as before
    "chain_literals_off": {"pair_fluents": {"literal_kinds": LITERAL_KINDS_WITHOUT_CHAIN}},
    # stage d7b: the quota chain_rules (the part world:acyclic:chain_rules, WM.163); with the
    # quota at 0 nothing is read from the part, and the chain literals are the kind's alone
    "chain_rules_off": {"pair_fluents": {"chain_rules": 0}},
    # the d7b follow-up: the quota act_rules (the part world:place_dynamics:act_rules, WM.173);
    # with the quota at 0 nothing is read from the part, and the kinds are the share's draws
    "act_rules_off": {"place_event_types": {"act_rules": 0}},
    # every phase (d) setting off: since stage d7b the world of the tag pre-d7, identity for
    # identity (the quota vertical_rules reads nothing without places in space, and the level
    # of the reachability analysis touches no identity); the d7b follow-up's quotas
    # conditional_rules and act_rules and the attachment's rate (off with the attachment) too
    "phase_d_off": {
        "taxonomy": TAXONOMY_WITHOUT_PARTS_MARK,
        "parts": PARTS_OFF,
        "places": {"space": None},
        "place_event_types": {"vertical_rules": 0, "act_rules": 0},
        "pair_fluents": {
            "backward_functional_rate": 0,
            "with_share": 0,
            "links": {"scope_share": 0, "inclusions": 0, "exclusions": 0},
            "carry": {"conditional_share": 0, "conditional_rules": 0},
            "acyclic_share": 0,
            "literal_kinds": LITERAL_KINDS_WITHOUT_CHAIN,
            "chain_rules": 0,
        },
        "event_types": {
            "preconditions": {"computed_share": 0},
            "effects": {"computed_share": 0},
        },
    },
}
"""The features of the world with an off setting, and the setting: conditional effects (stage
b1, promised byte-identical to the world without them), fluents (the static side is promised
unchanged), two-place event types (the taxonomy and the one-place side are promised unchanged),
numeric fluents (stage b2, promised byte-identical to the b1 world), places (stage c1, promised
byte-identical to the world before places, after the rounding of drawn reals), pair fluents
(stage c2b: with ``count`` 0 and ``locations`` 0 the world draws nothing from the pair streams;
since stage c4a the tiny and default worlds keep the density band of the place requirements
(WM.67) with the pair fluents off, so the baseline is the world of stage c2a with the band's
place requirements, not the world of stage c2a), and the pair dynamics (stage c2b: with the pair
shares, the pair condition weight, the rule weight, and the quotas ``derived_rules`` and, since
stage c3b, ``same_rules`` at 0, the pair fluents exist with their initial pairs but no entity
event type reads or writes them, and in a world without location fluents the event types and
the derived rules are promised to be those of the world without pair fluents; with location
fluents the place event types keep their drawn dynamics, which are location dynamics), and the
location fluents (stage c3b: with ``locations`` 0 no draw of stage c3b happens, so the baseline
is the world of stage c2b with the band's place requirements, which the band keeps with
``locations`` 0). Since stage c4a the Boolean rule of WM.70 runs in every world, so a baseline
is the earlier world with its dead Boolean effects redrawn where it had any. Stage d2 of phase
(d) adds the backward functional profile (``backward_functional_off``), the computed literals in
preconditions (``computed_literals_off``), the form-2 rule inputs (``with_rules_off``), and the
three together (``phase_d_off``, under which ``tiny_full`` and ``default_full`` are the ``tiny``
and ``default`` worlds of stage d1, identity for identity); in ``tiny`` and ``default`` the three
are off already, so their baselines there are the worlds themselves. Stage d3a adds the links
between pair fluents (``links_off``: with the scope share and both counts at 0 nothing is drawn
from ``world:links``, so ``tiny_full`` and ``default_full`` are the worlds of stage d2) and puts
them in ``phase_d_off`` too. Stage d3b adds the carry modes (``carry_off``: with the conditional
share at 0 nothing is drawn from ``world:carry``) and the computed literals in drawn conditions
(``computed_conditions_off``: with the effects' computed share at 0 nothing is drawn from
``world:computed_conditions``), each of which alone off gives the world of stage d3a with the
other on, and both in ``phase_d_off``. Stage d4 adds the places in space (``space_off``: with
``places.space`` null nothing is drawn from ``world:coordinates``, so ``tiny_full`` and
``default_full`` were the worlds of stage d3b; since the stage's follow-up of December 23,
2026, they are those worlds with the quotas placed before the replacement draws, WM.132, which
moved ``default_full``'s and left ``tiny_full``'s as it was) and puts it in ``phase_d_off``
too. Stage d5a adds the parts (``parts_off``: the taxonomy without parts and the quota
``requirement_rules`` at 0), and stage d5b the attachment pair fluent and the arrangement quotas
(``attachment_off``: the three quotas of ``parts`` at 0, under which nothing is read from their
parts of ``world:part_quota``, so ``tiny_full`` and ``default_full`` are the worlds of the stage
d5a follow-up); ``parts_off`` and ``phase_d_off`` turn those quotas off too. Stage d6 adds the
acyclic profiles (``acyclic_off``: with ``acyclic_share`` at 0 nothing is drawn from
``world:acyclic``, and the acyclic pair fluents are the carrying ones alone; those keep their
chain facts and their compiled ``NOT CHAIN`` literals, which no setting turns off, since they
close the gap of WM.120, so the baselines of every world with a carrying pair fluent moved once
at the stage) and puts it in ``phase_d_off`` too. Stage d7a adds the ``chain`` kind of the pair
literal draw (``chain_literals_off``: the kind weights without it, under which nothing is read
from the parts ``world:acyclic:chain`` and ``world:acyclic:chain_conditions``, WM.156) and puts
it in ``phase_d_off`` too. The d7b follow-up adds the quotas ``conditional_rules`` (``carry_off``
turns it off with the share, WM.168) and ``act_rules`` (``act_rules_off``: with the quota at 0
nothing is read from the part ``world:place_dynamics:act_rules``, WM.173), both in
``phase_d_off`` too; the attachment's rate (``parts.attachment_rate``, WM.168) goes off with the
attachment quota, which it reads nothing without."""

_MARKER = re.compile(
    r"<!--figure:(?P<key>[A-Za-z0-9_.]+)(?:\|(?P<format>[^>]*?))?-->(?P<text>.*?)<!--/figure-->",
    re.DOTALL,
)


# ---------------------------------------------------------------------------------------------
# Reading a world run
# ---------------------------------------------------------------------------------------------


def _yaml(path: Path) -> Any:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _rate(values: Sequence[float]) -> dict[str, float]:
    return {
        "mean": round(sum(values) / len(values), 6),
        "min": round(min(values), 6),
        "max": round(max(values), 6),
    }


def _csv_rows(path: Path) -> list[dict[str, str]]:
    import csv

    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def world_figures(folder: str | Path) -> dict[str, Any]:
    """The figures of a world run folder."""
    folder = Path(folder)
    config = _yaml(folder / "config.yaml")
    stats = _yaml(folder / "world_stats.yaml")
    definition = json.loads((folder / "definition.json").read_text(encoding="utf-8"))
    entities = sum(1 for _ in (folder / "entities.csv").open(encoding="utf-8")) - 1
    categories = (
        sum(1 for _ in (folder / "taxonomy" / "categories_generative.csv").open(encoding="utf-8"))
        - 1
    )
    event_types = {e["label"]: e for e in definition["event_types"]}
    leaves = [e for e in definition["event_types"] if e["kind"] == "event_type"]
    conditional_effects = [
        (e["label"], effect) for e in leaves for effect in e["effects"] if effect.get("condition")
    ]
    # An inherited effect is one conditional effect shared by several event types; its holders
    # are counted. An effect that one event type alone carries is its own.
    by_effect: dict[str, list[str]] = {}
    for label, effect in conditional_effects:
        by_effect.setdefault(effect["expression"], []).append(label)
    inherited = [
        {"expression": expression, "code": f"`{expression}`", "holders": len(labels)}
        for expression, labels in by_effect.items()
        if len(labels) > 1
    ]
    own = [
        {"expression": expression, "code": f"`{expression}`", "event_type": labels[0]}
        for expression, labels in by_effect.items()
        if len(labels) == 1
    ]
    capacities = _csv_rows(folder / "derived" / "capacities.csv")
    one_place_labels = (
        [column for column in capacities[0] if column.startswith("CAN.EVENTTYPE1.")]
        if capacities
        else []
    )
    one_place_rates = [
        sum(int(row[column]) for row in capacities) / len(capacities) for column in one_place_labels
    ]
    relation_rows = (
        _csv_rows(folder / "derived" / "event_type_stats.csv")
        if (folder / "derived" / "event_type_stats.csv").is_file()
        else []
    )
    # the place event types' rows (stage c1) are densities over entity and place bindings,
    # reported under ``places``; the two-place figure stays over ordered pairs of entities. A
    # place event type is told by its signature (stage d1): its patient is a place
    place_event_types = {
        s["label"]
        for s in definition["symbols"]
        if len(s["signature"]) == 2 and s["signature"][1] == "place"
    }
    two_place_rates = [
        float(row["proportion_true"])
        for row in relation_rows
        if row["event_type"] not in place_event_types
    ]
    episodes = stats["episodes"]
    relations = stats.get("relations") or {}
    effects = stats["effects"]
    conditional = effects["conditional"]
    numeric = stats.get("numeric_fluents") or {}
    places = stats.get("places") or {}
    place_densities = list((places.get("density") or {}).values())
    pair_block = stats.get("pair_fluents")
    figures: dict[str, Any] = {
        "name": config["name"],
        "seed": config["seed"],
        "rule_set_id": definition["rule_set_id"],
        "rule_set_short": definition["rule_set_id"][:12],
        "rule_set_code": f"`{definition['rule_set_id'][:12]}...`",
        "entities": entities,
        "categories": categories,
        "fluents": dict(stats["fluents"]),
        "fluents_total": stats["fluents"]["base"] + stats["fluents"]["derived"],
        "event_types": {
            **stats["event_types"],
            "leaves": stats["event_types"]["one_place"] + stats["event_types"]["two_place"],
        },
        "constraints": relations.get("constraints", 0) + stats["event_types"]["one_place"],
        "constraints_two_place": relations.get("constraints", 0),
        "event_type_features": relations.get("event_type_features", 0),
        "constraint_families": _every_family(relations.get("constraint_families", {})),
        "precondition_literals": json.loads(json.dumps(stats["precondition_literals"])),
        "effects": {
            key: json.loads(json.dumps(effects[key]))
            for key in ("total", "by_kind", "by_role", "from_features")
        },
        "conditional": {
            "total": conditional["total"],
            "by_kind": dict(conditional["by_kind"]),
            "share_of_drawn": conditional.get("share_of_drawn"),
            "share_of_all": conditional.get("share_of_all"),
            "literals": json.loads(json.dumps(effects["condition_literals"])),
            "inherited": inherited,
            "inherited_count": len(inherited),
            "own": own,
            "own_count": len(own),
            "expressions": [
                f"`{effect['expression']}`, on `{label}`" for label, effect in conditional_effects
            ],
        },
        "numeric": {
            "count": numeric.get("count", 0),
            "drifting": numeric.get("drifting", 0),
            "fluents": {
                label: {**row, "drift": round(row["drift"], 6)}
                for label, row in numeric.get("fluents", {}).items()
            },
            # the drifts as a list, so that a guide can name one by index (a label with a
            # period cannot be a step of a dotted key); rounded to six decimals, as a figure
            "drifts": [round(row["drift"], 6) for row in numeric.get("fluents", {}).values()],
            "effects": json.loads(json.dumps(numeric.get("effects", {}))),
            "precondition_literals": json.loads(
                json.dumps(numeric.get("precondition_literals", {}))
            ),
            "condition_literals": json.loads(json.dumps(numeric.get("condition_literals", {}))),
            "rules_reading_a_threshold": numeric.get("rules_reading_a_threshold", 0),
            "changes_per_event": episodes.get("numeric_changes_per_event"),
            "drift_changes_per_step": episodes.get("drift_changes_per_step"),
        },
        "places": {
            "on": bool(places),
            "places": places.get("places", 0),
            "categories": places.get("categories", 0),
            "features": json.loads(json.dumps(places.get("features", {}))),
            "place_event_types": places.get("place_event_types", 0),
            "constraints": places.get("constraints", 0),
            "constraint_families": _every_family(places.get("constraint_families", {})),
            "density": _rate(place_densities) if place_densities else None,
            "approximate_capacities": places.get("approximate_capacities"),
            # the density band of the requirements (WM.67), only in a world that sets one, so
            # that the figures of every other world do not move
            **(
                {
                    "density_band": list(places["density_band"]),
                    "outside_density": places["outside_density"],
                }
                if "density_band" in places
                else {}
            ),
            # the location figures (stage c3b), only in a world with location fluents, so
            # that the figures of every other world do not move
            **(
                {
                    "by_kind": dict(places["place_event_types_by_kind"]),
                    "dynamics": dict(places.get("dynamics", {})),
                    "habitats": json.loads(json.dumps(places.get("habitats", {}))),
                    # the first location fluent's habitats, reachable by a dotted key (a
                    # label with a period cannot be a step of one)
                    "habitat": json.loads(
                        json.dumps(next(iter(places.get("habitats", {}).values()), {}))
                    ),
                }
                if "place_event_types_by_kind" in places
                else {}
            ),
        },
        "fix_ups": dict(stats["fix_ups"]),
        "enabling_graph": dict(stats["enabling_graph"]),
        "absorbing_fluents": list(stats["absorbing_fluents"]),
        "absorbing_code": ", ".join(f"`{f}`" for f in stats["absorbing_fluents"]) or "none",
        "requirements": {
            "one_place": _rate(one_place_rates) if one_place_rates else None,
            "two_place": _rate(two_place_rates) if two_place_rates else None,
        },
        "episodes": {
            key: json.loads(json.dumps(episodes[key]))
            for key in (
                "count",
                "steps",
                "events",
                "two_place_share",
                "mean_changes_per_event",
                "quiescent_share",
                "precondition_redraws",
                "never_legal",
                # the redraws of stage d5b and its follow-up, only where any ran
                *(key for key in ("requirement_redraws", "feature_redraws") if key in episodes),
                # the shares of stage c3b, only with location fluents
                *(
                    ("move_share", "act_share", "two_place_share_entities")
                    if "move_share" in episodes
                    else ()
                ),
                # the endings of stage d3a, only with links
                *(
                    ("ending_changes_per_move", "caused_pair_changes")
                    if "ending_changes_per_move" in episodes
                    else ()
                ),
                # the carried changes of stage d3b, only with a carrying pair fluent (read by
                # the guide since stage d5b)
                *(
                    ("carried_changes_per_move", "moves_carrying_share")
                    if "carried_changes_per_move" in episodes
                    else ()
                ),
            )
        },
    }
    # the counts the guide reads (the stage d5b follow-up): the event types never legal, and
    # the event types and features whose requirement or literal was drawn again, where any was
    figures["episodes"]["never_legal_count"] = len(episodes["never_legal"])
    if "longest_chain" in episodes:
        # stage d6: the longest chain of each acyclic pair fluent at any time point
        figures["episodes"]["longest_chain"] = dict(episodes["longest_chain"])
    for key in ("requirement_redraws", "feature_redraws"):
        if key in episodes:
            figures["episodes"][f"{key}_count"] = len(episodes[key])
    if pair_block:
        # the pair figures (stage c2b), only in a world with pair fluents, so that the figures
        # of every other world do not move
        figures["pair_fluents"] = {
            "count": pair_block["count"],
            "by_symmetry": dict(pair_block["by_symmetry"]),
            "functional": pair_block["functional"],
            "fluents": json.loads(json.dumps(pair_block["fluents"])),
            "initial_pairs": pair_block["initial_pairs"],
            "precondition_literals": json.loads(json.dumps(pair_block["precondition_literals"])),
            "compiled_literals": json.loads(json.dumps(pair_block["compiled_literals"])),
            "effects": json.loads(json.dumps(pair_block["effects"])),
            "condition_literals": json.loads(json.dumps(pair_block["condition_literals"])),
            "rules_reading_a_pair_literal": pair_block["rules_reading_a_pair_literal"],
            "fix_ups": dict(pair_block["fix_ups"]),
            "changes_per_event": pair_block["pair_changes_per_event"],
            # the location counts (stage c3b), only with location fluents
            **(
                {
                    "between_entities": pair_block["between_entities"],
                    "locations": pair_block["locations"],
                    "place_event_types": json.loads(
                        json.dumps(pair_block.get("place_event_types", {}))
                    ),
                }
                if "locations" in pair_block
                else {}
            ),
            "profiles": ", ".join(
                f"`{label}` (the location fluent: general, functional, and total)"
                if row["initial_rate"] is None
                else f"`{label}` ({row['symmetry']}{', functional' if row['functional'] else ''}"
                f"{', backward functional' if row.get('backward_functional') else ''}"
                f"{', carries ' + row['carry'] if row.get('carry') else ''}, "
                f"rate {row['initial_rate']})"
                for label, row in pair_block["fluents"].items()
            ),
            # the profile counts of stage d6 (``profiles`` in the stats; the key ``profiles``
            # above is the prose list of the guides), only in a world that has the block
            **(
                {"profile_counts": json.loads(json.dumps(pair_block["profiles"]))}
                if "profiles" in pair_block
                else {}
            ),
        }
    if stats.get("computed"):
        # the computed facts of stage d2, only in a world with pair fluents
        figures["computed"] = json.loads(json.dumps(stats["computed"]))
    if stats.get("links"):
        # the links of stage d3a, only in a world with links: the summary numbers, not the list
        figures["links"] = json.loads(
            json.dumps({k: v for k, v in stats["links"].items() if k != "links"})
        )
    if stats.get("carry"):
        # the carrying of stage d3b, only in a world where a pair fluent carries: the summary
        # numbers, not the pair fluents' entries
        figures["carry"] = json.loads(
            json.dumps({k: v for k, v in stats["carry"].items() if k != "fluents"})
        )
    if stats.get("space"):
        # the places in space of stage d4, only in a world with coordinates: the summary
        # numbers, not the label lists
        figures["space"] = json.loads(
            json.dumps({k: v for k, v in stats["space"].items() if not k.endswith("labels")})
        )
    if stats.get("parts"):
        # the parts of stage d5a, only in a world whose taxonomy has rich kinds of part: the
        # summary numbers, not the label lists of the requirements and rules that read a part
        figures["parts"] = json.loads(
            json.dumps(
                {
                    key: (
                        {k: v for k, v in value.items() if k != "labels"}
                        if isinstance(value, dict)
                        else value
                    )
                    for key, value in stats["parts"].items()
                }
            )
        )
    # the reachability, dependency, and role analyses of stage d2 run in every world
    figures["reachability"] = json.loads(json.dumps(stats["reachability"]))
    figures["dependencies"] = json.loads(json.dumps(stats["dependencies"]))
    figures["roles"] = json.loads(json.dumps(stats["roles"]))
    figures["categories_with_word"] = sum(
        1 for e in definition["event_types"] if e["kind"] == "event_type_category"
    )
    place_text = (
        f", {figures['places']['places']} places and "
        f"{figures['places']['place_event_types']} place event types"
        if figures["places"]["on"]
        else ""
    )
    if pair_block:
        place_text += f", {pair_block['count']} pair fluents"
        if pair_block.get("locations"):
            place_text += (
                f" ({pair_block['between_entities']} between entities, "
                f"{pair_block['locations']} location fluent"
                f"{'s' if pair_block['locations'] != 1 else ''})"
            )
    figures["wrote_line"] = (
        f"{entities} entities, {figures['fluents_total']} fluents "
        f"({figures['fluents']['derived']} derived), {figures['numeric']['count']} numeric "
        f"fluents, {figures['event_types']['one_place']} "
        f"one-place and {figures['event_types']['two_place']} two-place event types, "
        f"{figures['constraints']} constraints{place_text}; rule set {figures['rule_set_short']}"
    )
    figures["redraw_notes"] = "\n".join(
        [
            f"note: the preconditions of {label} were drawn again {count} time(s)"
            for label, count in episodes["precondition_redraws"].items()
        ]
        + [
            f"note: the requirement of {label} was drawn again {count} time(s)"
            for label, count in episodes.get("requirement_redraws", {}).items()
        ]
        + [
            f"note: the literal of the event-type feature {label} was drawn again {count} time(s)"
            for label, count in episodes.get("feature_redraws", {}).items()
        ]
    )
    output = f"runs/world/{config['name']}_seed{config['seed']}"
    lines = [f"wrote {output}: {figures['wrote_line']}"]
    if figures["redraw_notes"]:
        lines.append(figures["redraw_notes"])
    figures["quick_start_block"] = "\n```\n" + "\n".join(lines) + "\n```\n"
    del event_types
    return figures


# ---------------------------------------------------------------------------------------------
# Reading a corpus run
# ---------------------------------------------------------------------------------------------

_CONTEXT_LEVELS = ("class", "instance", "event")


def corpus_figures(folder: str | Path) -> dict[str, Any]:
    """The figures of a corpus run folder."""
    folder = Path(folder)
    config = _yaml(folder / "config.yaml")
    stats = _yaml(folder / "stats.yaml")
    lexicon = stats["lexicon"]
    function = lexicon["concepts"]["function"]
    sets = stats["test_sets"]
    pairs = sum(s["pairs"] for s in sets.values())
    seen = {
        name: s["true_items_seen_share"]
        for name, s in sets.items()
        if s["true_items_seen_share"] is not None
        and any(name.startswith(level + "_") for level in _CONTEXT_LEVELS)
    }
    by_type = stats["documents"]["by_type"]
    cooccurrence = stats["cooccurrence"]["by_document_type"]
    figures: dict[str, Any] = {
        "name": config["name"],
        "seed": config["seed"],
        "world": config["provenance"]["world"]["rule_set_id"][:12],
        "documents": stats["documents"]["count"],
        "sentences": stats["sentences"]["count"],
        "by_level": dict(stats["sentences"]["by_level"]),
        "tokens": stats["tokens"]["count"],
        "scenes": stats["scenes"]["count"],
        "events": stats["scenes"]["events"],
        "lexemes": {
            "total": lexicon["lexemes"],
            "content": lexicon["lexemes"] - function,
            "function": function,
            "without_word": dict(lexicon["event_types_without_word"]),
        },
        "test_sets": {
            "count": len(sets),
            "pairs": pairs,
            "items": 2 * pairs,
            "by_set": {
                name: {
                    key: value
                    for key, value in s.items()
                    if key in ("pairs", "true_statements", "true_items_seen_share")
                }
                for name, s in sets.items()
            },
        },
        "seen": {
            "min_share": min(seen.values()) if seen else None,
            "min_set": min(seen, key=seen.get) if seen else None,
            "max_share": max(seen.values()) if seen else None,
            "max_set": max(seen, key=seen.get) if seen else None,
        },
        "rule_statements": {
            **{key: stats["rule_statements"][key] for key in ("rules", "terms", "stated")},
            # the place taxonomy's rules (stage d8a, WM.78), in a world whose place taxonomy
            # has a rule
            "places": {
                key: stats["rule_statements"].get("places", {}).get(key)
                for key in ("rules", "terms", "stated")
            },
        },
        "causal": dict(stats["causal"]),
        "comparisons": json.loads(json.dumps(stats.get("comparisons", {}))),
        "effect_statements": sets.get("causal_effect_polarity", {}).get("true_statements"),
        "precondition_statements": sets.get("causal_precondition_polarity", {}).get(
            "true_statements"
        ),
        "states": {
            "events_with_result_share": stats["states"]["events_with_result_share"],
            "result_sentences": stats["states"]["result_sentences"],
            "numeric_state_sentences": stats["states"].get("numeric_state_sentences"),
            "numeric_change_sentences": stats["states"].get("numeric_change_sentences"),
        },
        # the sentences about pairs and places (stage c4b, Jon's ruling 3 of WM.72), the place
        # events and the pair changes of the scenes, and the mentions of places
        "pairs_places": {
            **{
                key: stats["states"].get(key)
                for key in (
                    "pair_state_sentences",
                    "pair_change_sentences",
                    "location_sentences",
                    "move_sentences",
                    "act_sentences",
                    # stage c4c: the SAME states, the blocked place events, and the place
                    # descriptions
                    "same_state_sentences",
                    "blocked_place_sentences",
                    "blocked_move_sentences",
                    "place_description_sentences",
                    # stage d8b: the sentences about pair fluents with a backward word, and
                    # the backward ones among them
                    "framed_pair_state_sentences",
                    "backward_pair_state_sentences",
                    # stage d9a: the computed states and changes, the neighbors, and the
                    # blocked moves said negatively
                    "computed_state_sentences",
                    "computed_change_sentences",
                    "neighbor_sentences",
                    "blocked_move_negative_sentences",
                    # stage d10b: the arrangement nouns
                    "arrangement_state_sentences",
                    "arrangement_change_sentences",
                    # stage d11a: the chain facts as states and changes
                    "chain_state_sentences",
                    "chain_change_sentences",
                )
            },
            # stage d9a: the result sentences about pair changes by their recorded cause, and
            # the blocked moves by what blocks them
            "result_pair_changes_by_cause": dict(
                stats["states"].get("result_pair_changes_by_cause", {})
            ),
            "blocked_moves_by_reason": dict(stats["states"].get("blocked_moves_by_reason", {})),
            "place_comparative_sentences": stats["comparisons"].get("place_comparative_sentences"),
            **{
                key: stats["scenes"].get(key)
                for key in ("place_events", "moves", "acts", "pair_changes", "move_share")
            },
            "place_mentions": stats["mentions"].get("place_mentions"),
            "place_definite_not_distinguished_share": stats["mentions"].get(
                "place_definite_not_distinguished_share"
            ),
            "prepositions": lexicon["lexemes_by_pos"].get("preposition", 0),
            # the test items of stage c4c: the pair, location, and SAME items of the state sets
            # and the place event items of the event and able_now sets, summed over the sets
            "state_items_by_kind": {
                kind: sum(s.get("pairs_by_item_kind", {}).get(kind, 0) for s in sets.values())
                for kind in (
                    "boolean",
                    "numeric",
                    "pair",
                    "location",
                    "same",
                    "computed",
                    "chain",
                )
            },
            # stage d9a: the state items whose subject was carried, and the paraphrase pairs
            "state_items_carried": sum(s.get("items_carried", 0) for s in sets.values()),
            "paraphrase_pairs": sum(
                s["pairs"]
                for name, s in sets.items()
                if "_paraphrase_" in name and "unseen" not in name
            ),
            # the stage d9a follow-up (WM.192): the unseen paraphrase pairs
            "paraphrase_unseen_pairs": sum(
                s["pairs"] for name, s in sets.items() if "_paraphrase_unseen_" in name
            ),
            "place_event_pairs": sum(s.get("place_event_pairs", 0) for s in sets.values()),
        },
        # stage c5b: the documents about places and about pair fluents, the class-level
        # sentences about places, and the profile sets
        "class_places": {
            "documents_about_places": stats["documents"].get("by_topic", {}).get("about_places"),
            "documents_about_pair_fluents": stats["documents"]
            .get("by_topic", {})
            .get("about_pair_fluents"),
            "by_topic": dict(stats["documents"].get("by_topic", {})),
            **dict(stats.get("places", {})),
            # Jon's ruling 1 of WM.76: the relation facts of the documents about categories of
            # entities, by kind, with the share of the capacity facts about places
            "entity_relation_facts": dict(
                stats["documents"].get("entity_category_relation_facts", {})
            ),
            "profile_pairs": sum(
                s["pairs"] for name, s in sets.items() if name.startswith("profile")
            ),
        },
        # stage d10a: the sentences about parts, and the part test sets with their marks
        "parts": {
            **dict(stats.get("parts", {})),
            "part_pairs": sum(s.get("part_pairs", 0) for s in sets.values()),
            "part_items_combination_seen": sum(
                s.get("part_items_combination_seen", 0) for s in sets.values()
            ),
            "part_set_pairs": sum(s["pairs"] for name, s in sets.items() if "_part_" in name),
        },
        "narratives_short": {
            kind: by_type[kind]["shorter_than_drawn_share"] for kind in ("entity", "situational")
        },
        "cooccurrence": {
            "pairs": stats["cooccurrence"]["pairs"],
            "words": {
                kind: {
                    "thematic": cooccurrence[kind]["words"]["thematic"]["pearson"],
                    "taxonomic": cooccurrence[kind]["words"]["taxonomic"]["pearson"],
                }
                for kind in (
                    "entity",
                    "situational",
                    "encyclopedic_category",
                    "encyclopedic_feature",
                )
            },
            "check": json.loads(json.dumps(stats["cooccurrence"]["check"])),
        },
        "ambiguity": {
            "ambiguous": stats["ambiguity"]["ambiguous"],
            "share": stats["ambiguity"]["ambiguous_share"],
        },
        "changed_items_share": {
            name: s["items_changed_share"]
            for name, s in sets.items()
            if "items_changed_share" in s and name.endswith("_changed")
        },
    }
    figures["wrote_line"] = (
        f"{figures['documents']} documents, {figures['sentences']} sentences, "
        f"{figures['tokens']} tokens, {figures['scenes']} scenes, "
        f"{figures['test_sets']['count']} test sets with {pairs} pairs"
    )
    figures["wrote_code"] = f"`{figures['wrote_line']}`"
    output = f"runs/corpus/{config['name']}_seed{config['seed']}"
    figures["quick_start_block"] = f"\n```\nwrote {output}: {figures['wrote_line']}\n```\n"
    figures["seen"]["min_set_code"] = f"`{figures['seen']['min_set']}`"
    figures["seen"]["max_set_code"] = f"`{figures['seen']['max_set']}`"
    return figures


def documents_hash(folder: str | Path) -> str:
    """The SHA-256 of a corpus run's ``documents.jsonl``."""
    return hashlib.sha256((Path(folder) / "documents.jsonl").read_bytes()).hexdigest()


# ---------------------------------------------------------------------------------------------
# The baselines of the off settings
# ---------------------------------------------------------------------------------------------


def world_config_off(name: str, feature: str):
    """The world configuration of ``name`` with ``feature`` turned off."""
    from semantic_world.world.config import config_from_mapping

    path = REPO / WORLD_CONFIGS[name]
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    for key, value in OFF_SETTINGS[feature].items():
        if key == "taxonomy" and value == TAXONOMY_WITHOUT_PARTS_MARK:
            # stage d5: the taxonomy without its parts block, for a world whose taxonomy has
            # one; a world on a taxonomy without parts keeps its file
            config = data["taxonomy"]["config"]
            data["taxonomy"] = {**data["taxonomy"], "config": taxonomy_without_parts(config)}
        elif isinstance(value, dict) and isinstance(data.get(key), dict):
            for inner, setting in value.items():
                if isinstance(setting, dict) and isinstance(data[key].get(inner), dict):
                    data[key][inner] = {**data[key][inner], **setting}
                else:
                    data[key][inner] = setting
        else:
            data[key] = value
    return config_from_mapping(data, source=str(path))


def baseline_identity(name: str, feature: str) -> str:
    """The rule-set identity of the world ``name`` with ``feature`` off, defined in memory."""
    from semantic_world.world.generate import define

    return define(world_config_off(name, feature)).rule_set_id


CORPUS_SETTINGS_OFF = "corpus_settings_off"
"""The baseline of the corpus's own language settings off (stage d8a of phase (d)): the hash of
``documents.jsonl`` of the tiny and default corpora with every new concept type of the stage
unnamed, no number words, and no rule statements about places (:func:`corpus_config_off`), which
is the corpus of the stage before. A corpus feature makes no promise of identity in general
(``CLAUDE.md``, "Random streams for new features"); the words of the stage do, because they
are appended after every earlier concept and used by no sentence until stage d8b."""
CORPUS_OFF_SETTINGS: dict[str, Any] = {
    "lexicon": {
        "named_proportion": {
            "computed": 0,
            "backward": 0,
            "place_relation": 0,
            "part_property": 0,
            "arrangement": 0,
        },
        "backward_rate": 0,
    },
    "quantifiers": {"numbers": {"enabled": False}},
    "propositions": {"rule_statements": {"places": False}},
}


CORPUS_STATEMENTS_OFF = "corpus_statements_off"
"""The baseline of the statement switches of stage d9a off: the hash of ``documents.jsonl`` of
the tiny and default corpora with ``propositions.computed_states`` and
``propositions.neighbor_statements`` false (:data:`CORPUS_STATEMENTS_OFF_SETTINGS`), which is
the corpus of stage d8b: the switches add predicates to the pools the documents draw from, and
no draw is made when they are off."""
CORPUS_STATEMENTS_OFF_SETTINGS: dict[str, Any] = {
    "propositions": {"computed_states": False, "neighbor_statements": False},
}
CORPUS_CLASS_OFF = "corpus_class_off"
"""The baseline of the statement switches of stage d9b off: the hash of ``documents.jsonl`` of
the tiny and default corpora with ``propositions.computed_causal_statements``,
``ending_statements``, ``link_statements``, and ``adjacency_facts`` false
(:data:`CORPUS_CLASS_OFF_SETTINGS`), which is the corpus of the stage d9a follow-up: the
switches add statements to the pools the documents and the test sets draw from, and nothing is
drawn when they are off."""
CORPUS_CLASS_OFF_SETTINGS: dict[str, Any] = {
    "propositions": {
        "computed_causal_statements": False,
        "ending_statements": False,
        "link_statements": False,
        "adjacency_facts": False,
    },
}
CORPUS_PARTS_OFF = "corpus_parts_off"
"""The baseline of the part switches of stage d10 off: the hash of ``documents.jsonl`` of the
tiny and default corpora with ``propositions.part_descriptions``, ``part_class_facts``, and
``part_rule_statements`` and ``mention.part_modifiers`` false (:data:`CORPUS_PARTS_OFF_SETTINGS`),
which is the corpus of stage d9b on the worlds of the link draw of WM.203: the switches add the
part predicates to the pools the documents and the test sets draw from, the part terms to the
rule statements, and the part attributes to the mentions' preference order, and nothing is
drawn from them when they are off."""
CORPUS_PARTS_OFF_SETTINGS: dict[str, Any] = {
    "propositions": {
        "part_descriptions": False,
        "part_class_facts": False,
        "part_rule_statements": False,
    },
    "mention": {"part_modifiers": False},
}

CORPUS_ARRANGEMENTS_OFF = "corpus_arrangements_off"
"""The baseline of the arrangement nouns of stage d10b off: the hash of ``documents.jsonl`` of
the tiny and default corpora with ``propositions.arrangement_statements`` false
(:data:`CORPUS_ARRANGEMENTS_OFF_SETTINGS`), which is the corpus of stage d10a with Jon's
rulings WM.210 and WM.212 built (the keyed mention ranks and the empty rule terms skipped):
the switch adds the arrangement nouns to the pools the initial states, the results, and the
state sets draw from, and nothing is drawn from them when it is off."""
CORPUS_ARRANGEMENTS_OFF_SETTINGS: dict[str, Any] = {
    "propositions": {"arrangement_statements": False},
}

CORPUS_CHAINS_OFF = "corpus_chains_off"
"""The baseline of the statements of stage d11a off: the hash of ``documents.jsonl`` of the
tiny and default corpora with ``propositions.chain_statements`` and
``propositions.with_statements`` false (:data:`CORPUS_CHAINS_OFF_SETTINGS`), which is the
corpus of stage d10b with Jon's rulings WM.215 to WM.218 built (none of which changes a
sentence at the default ``arrangement_noun_rate`` of 0.5): the two switches add the chain
facts and the form-2 literals to the pools the documents draw from, and nothing is drawn from
them when they are off."""
CORPUS_CHAINS_OFF_SETTINGS: dict[str, Any] = {
    "propositions": {"chain_statements": False, "with_statements": False},
}


def corpus_config_off(name: str, settings: dict[str, Any] = CORPUS_OFF_SETTINGS) -> dict[str, Any]:
    """The corpus configuration of ``name`` with the given off settings (by default the corpus
    settings of stages d8a and d8b, :data:`CORPUS_OFF_SETTINGS`) merged into the file's, as a
    mapping."""
    data = yaml.safe_load((REPO / CORPUS_CONFIGS[name]).read_text(encoding="utf-8"))
    for key, value in settings.items():
        section = dict(data.get(key) or {})
        for inner, setting in value.items():
            if isinstance(setting, dict):
                section[inner] = {**(section.get(inner) or {}), **setting}
            else:
                section[inner] = setting
        data[key] = section
    return data


def corpus_hash_settings_off(
    name: str, folder: str | Path, settings: dict[str, Any] = CORPUS_OFF_SETTINGS
) -> str:
    """The hash of ``documents.jsonl`` of the corpus ``name`` with the given off settings (by
    default the corpus settings of stages d8a and d8b), generated into ``folder``."""
    from semantic_world.corpus import config_from_mapping, generate

    corpus = generate(config_from_mapping(corpus_config_off(name, settings)))
    return documents_hash(corpus.write(Path(folder) / "corpus"))


def baselines(names: Sequence[str] = BASELINE_NAMES) -> dict[str, Any]:
    """The baselines of every off setting for the given worlds: the rule-set identities, for
    conditional effects the hash of the tiny corpus's ``documents.jsonl``, and under
    :data:`CORPUS_SETTINGS_OFF` the hashes of the tiny and default corpora with the corpus
    settings of stage d8a off."""
    import tempfile

    found: dict[str, Any] = {}
    for feature in OFF_SETTINGS:
        found[feature] = {}
        for name in names:
            identity = baseline_identity(name, feature)
            entry: dict[str, Any] = {
                "rule_set_id": identity,
                "rule_set_short": identity[:12],
                "rule_set_code": f"`{identity[:12]}...`",
            }
            if feature == "conditional_effects_off" and name == "tiny":
                entry["documents_sha256"] = tiny_corpus_hash_off(feature, tempfile.mkdtemp())
            found[feature][name] = entry
    found[CORPUS_SETTINGS_OFF] = {
        name: {"documents_sha256": corpus_hash_settings_off(name, tempfile.mkdtemp())}
        for name in names
        if name in CORPUS_CONFIGS
    }
    found[CORPUS_STATEMENTS_OFF] = {
        name: {
            "documents_sha256": corpus_hash_settings_off(
                name, tempfile.mkdtemp(), CORPUS_STATEMENTS_OFF_SETTINGS
            )
        }
        for name in names
        if name in CORPUS_CONFIGS
    }
    found[CORPUS_CLASS_OFF] = {
        name: {
            "documents_sha256": corpus_hash_settings_off(
                name, tempfile.mkdtemp(), CORPUS_CLASS_OFF_SETTINGS
            )
        }
        for name in names
        if name in CORPUS_CONFIGS
    }
    found[CORPUS_PARTS_OFF] = {
        name: {
            "documents_sha256": corpus_hash_settings_off(
                name, tempfile.mkdtemp(), CORPUS_PARTS_OFF_SETTINGS
            )
        }
        for name in names
        if name in CORPUS_CONFIGS
    }
    found[CORPUS_ARRANGEMENTS_OFF] = {
        name: {
            "documents_sha256": corpus_hash_settings_off(
                name, tempfile.mkdtemp(), CORPUS_ARRANGEMENTS_OFF_SETTINGS
            )
        }
        for name in names
        if name in CORPUS_CONFIGS
    }
    found[CORPUS_CHAINS_OFF] = {
        name: {
            "documents_sha256": corpus_hash_settings_off(
                name, tempfile.mkdtemp(), CORPUS_CHAINS_OFF_SETTINGS
            )
        }
        for name in names
        if name in CORPUS_CONFIGS
    }
    return found


def tiny_corpus_hash_off(feature: str, folder: str | Path) -> str:
    """The hash of ``documents.jsonl`` of the tiny corpus over the tiny world with ``feature``
    off, generated into ``folder``."""
    from semantic_world.corpus import config_from_mapping, generate

    folder = Path(folder)
    world_path = folder / "world.yaml"
    world_path.write_text(
        yaml.safe_dump(world_config_off("tiny", feature).resolved(), sort_keys=False),
        encoding="utf-8",
    )
    data = yaml.safe_load((REPO / CORPUS_CONFIGS["tiny"]).read_text(encoding="utf-8"))
    data["world"] = {"config": str(world_path), "seed": data["world"].get("seed", 1)}
    corpus = generate(config_from_mapping(data))
    return documents_hash(corpus.write(folder / "corpus"))


# ---------------------------------------------------------------------------------------------
# The guides' examples of the tiny corpus
# ---------------------------------------------------------------------------------------------

EXAMPLE_CORPUS = "tiny"
"""The corpus whose run gives the guides' examples."""
EXAMPLE_SENTENCES = 6
"""The sentences of a document that an example of a document shows: its first six."""
EXAMPLES: dict[str, str] = {
    "renderings": (
        "the first sentence of a narrative that reports an event and whose subject is a "
        "definite mention with a relative clause that reports an event or, when no narrative "
        "holds one, with two or more modifiers, in a rendered run (`corpus render` fills the "
        "spelled rendering)"
    ),
    "rule_statements": (
        "the first rule statement said with a quantifier word, and the first rule statement "
        "said with a bare plural, each among the documents' sentences or, when they hold "
        "none, among the true items of the class test sets"
    ),
    "comparisons": (
        "the first instance-level comparative of two entities on a scalar, and the first "
        "class-level comparative of two categories of entities on a scalar, each among the "
        "documents' sentences or, when they hold none, among the true items of the test sets"
    ),
    "category_document": (
        "the first category document about a category of entities whose first "
        f"{EXAMPLE_SENTENCES} sentences hold a membership fact and a fact said with the word "
        "for nec_all"
    ),
    "narrative": (
        f"the first situational narrative whose first {EXAMPLE_SENTENCES} sentences hold a "
        "state sentence, a change sentence, and a definite mention with a modifier"
    ),
    "tree": (
        "the first sentence of a narrative that reports an event of a two-place event type "
        "and whose two mentions are a determiner and a noun"
    ),
    "lawlike_pair": (
        "the first pair of class_quantifier_lawlike whose false item's quantifier is nec_all"
    ),
}
"""The guides' examples and the property each is chosen by. An example is the first sentence,
document, or pair of the run with its property, in the run's order: the documents' sentences,
and, for an example of one sentence that the documents may not hold, the true items of the test
sets after them, the sets in the order of their names."""

_NARRATIVES = ("entity", "situational")


def _jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _code(text: str) -> str:
    return f"`{text}`"


def _block(lines: Sequence[str]) -> str:
    """A fenced block, as a figure whose markers stand on lines of their own."""
    return "\n```\n" + "\n".join(lines) + "\n```\n"


def _labeled(sentences: Sequence[Mapping[str, Any]]) -> str:
    """A fenced block of sentences in the conceptual rendering, each after its label."""
    width = max(len(s["label"]) for s in sentences)
    return _block([f"{s['label']:<{width}}  {s['conceptual']}" for s in sentences])


def _children(tree: Any, label: str) -> list[Any]:
    """The children of a tree node that have a label."""
    return [c for c in tree[1:] if isinstance(c, list) and c and c[0] == label]


def _subject_phrase(sentence: Mapping[str, Any]) -> list[Any]:
    found = _children(sentence["tree"], "NP-SBJ")
    return found[0] if found else []


def _said_with_quantifier_word(sentence: Mapping[str, Any]) -> bool:
    """Whether a class-level sentence's subject has a determiner: a quantifier word, where a
    bare plural has none."""
    return bool(_children(_subject_phrase(sentence), "Det"))


def _restricted(term: Any) -> bool:
    return isinstance(term, Mapping) and bool(term.get("restriction") or term.get("clauses"))


def _first(sentences: Sequence[Mapping[str, Any]], test) -> Mapping[str, Any] | None:
    return next((s for s in sentences if test(s)), None)


def _is_entity_category(label: Any) -> bool:
    return isinstance(label, str) and label.startswith("CATEGORY.")


def _renderings_example(documents: Sequence[Mapping[str, Any]]) -> dict[str, Any] | None:
    """An event report of a narrative whose subject is a definite description: with a relative
    clause that reports an event where some narrative has one, else (the tiny corpus of stage
    d7b, at its seed, has none, while the corpora of other seeds have several) with two or more
    modifiers."""

    def event_report(sentence: Mapping[str, Any]) -> bool:
        form = sentence["logical_form"]
        return (
            form["level"] == "event"
            and bool(form["subject"].get("descriptive"))
            and bool(sentence.get("text"))
        )

    def with_clause(sentence: Mapping[str, Any]) -> bool:
        clauses = sentence["logical_form"]["subject"].get("clauses", ())
        return event_report(sentence) and any(clause.get("event") for clause in clauses)

    def with_modifiers(sentence: Mapping[str, Any]) -> bool:
        restriction = sentence["logical_form"]["subject"].get("restriction", ())
        return event_report(sentence) and len(restriction) >= 2

    for fits in (with_clause, with_modifiers):
        for document in documents:
            if document["type"] not in _NARRATIVES:
                continue
            sentence = _first(document["sentences"], fits)
            if sentence is not None:
                return {
                    "label": _code(sentence["label"]),
                    "conceptual": _code(sentence["conceptual"]),
                    "formal": _code(sentence["formal"]),
                    "propositional": _code(sentence["propositional"]),
                    "spelled": _code(sentence["text"]),
                }
    return None


def _item_pool(folder: Path, prefixes: Sequence[str]) -> list[dict[str, Any]]:
    """The true items of the test sets whose names start with one of ``prefixes``, as
    sentences: the sets in the order of their names, each item with the label ``<set> pair
    <n>`` and its ``rule`` from its metadata."""
    found: list[dict[str, Any]] = []
    tests = folder / "tests"
    if not tests.is_dir():
        return found
    for path in sorted(tests.glob("*.jsonl")):
        if not any(path.stem.startswith(prefix) for prefix in prefixes):
            continue
        for item in _jsonl(path):
            if item["meta"]["truth"]:
                found.append(
                    {
                        **item["input"],
                        "label": f"{path.stem} pair {item['meta']['pair']}",
                        "rule": item["meta"].get("rule"),
                    }
                )
    return found


def _document_pool(documents: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """The documents' sentences, each with its ``rule`` beside its logical form."""
    return [{**s, "rule": s["logical_form"].get("rule")} for d in documents for s in d["sentences"]]


def _rule_statements_example(
    documents: Sequence[Mapping[str, Any]], folder: Path
) -> dict[str, Any] | None:
    pool = _document_pool(documents) + _item_pool(folder, ("class_",))
    rules = [s for s in pool if s["rule"] is not None]
    worded = _first(rules, _said_with_quantifier_word)
    bare = _first(rules, lambda s: not _said_with_quantifier_word(s))
    if worded is None or bare is None:
        return None
    return {"block": _labeled([worded, bare])}


def _comparisons_example(
    documents: Sequence[Mapping[str, Any]], folder: Path
) -> dict[str, Any] | None:
    def comparative(level: str):
        def fits(sentence: Mapping[str, Any]) -> bool:
            form = sentence["logical_form"]
            predicate = form["predicate"]
            return (
                form["level"] == level
                and predicate["kind"] == "comparative"
                and predicate["label"].startswith("SCALARDIM.")
            )

        return fits

    sentences = _document_pool(documents)
    instance = _first(sentences + _item_pool(folder, ("instance_",)), comparative("instance"))
    category = _first(sentences + _item_pool(folder, ("class_",)), comparative("class"))
    if instance is None or category is None:
        return None
    return {"block": _labeled([instance, category])}


def _category_document_example(
    documents: Sequence[Mapping[str, Any]],
) -> dict[str, Any] | None:
    def membership(sentence: Mapping[str, Any]) -> bool:
        return sentence["logical_form"]["predicate"]["kind"] == "member"

    def worded_law(sentence: Mapping[str, Any]) -> bool:
        form = sentence["logical_form"]
        return form.get("quantifier") == "nec_all" and _said_with_quantifier_word(sentence)

    for document in documents:
        if document["type"] != "encyclopedic_category":
            continue
        if not _is_entity_category(document["topic"]):
            continue
        first = document["sentences"][:EXAMPLE_SENTENCES]
        if all(_first(first, test) is not None for test in (membership, worded_law)):
            return {
                "label": _code(document["label"]),
                "topic": _code(document["topic"]),
                "block": _block([s["conceptual"] for s in first]),
            }
    return None


def _narrative_example(documents: Sequence[Mapping[str, Any]]) -> dict[str, Any] | None:
    def level(name: str):
        return lambda sentence: sentence["logical_form"]["level"] == name

    def modified_definite(sentence: Mapping[str, Any]) -> bool:
        form = sentence["logical_form"]
        mentions = [form["subject"], form["predicate"].get("patient")]
        return any(
            isinstance(m, Mapping) and m.get("descriptive") and _restricted(m) for m in mentions
        )

    for document in documents:
        if document["type"] != "situational":
            continue
        first = document["sentences"][:EXAMPLE_SENTENCES]
        tests = (level("state"), level("change"), modified_definite)
        if all(_first(first, test) is not None for test in tests):
            return {
                "label": _code(document["label"]),
                "block": _block([s["conceptual"] for s in first]),
            }
    return None


def _tree_example(documents: Sequence[Mapping[str, Any]]) -> dict[str, Any] | None:
    def plain(phrase: Sequence[Any]) -> bool:
        return [c[0] for c in phrase[1:]] in (["Det", "N"], ["N", "Det"])

    def fits(sentence: Mapping[str, Any]) -> bool:
        form = sentence["logical_form"]
        if form["level"] != "event" or form["predicate"]["kind"] != "event_type2":
            return False
        verb_phrase = _children(sentence["tree"], "VP")
        objects = _children(verb_phrase[0], "NP-OBJ") if verb_phrase else []
        return bool(objects) and plain(_subject_phrase(sentence)) and plain(objects[0])

    for document in documents:
        if document["type"] not in _NARRATIVES:
            continue
        sentence = _first(document["sentences"], fits)
        if sentence is not None:
            return {
                "label": _code(sentence["label"]),
                "conceptual": _code(sentence["conceptual"]),
                "tree": _code(json.dumps(sentence["tree"])),
            }
    return None


def _lawlike_pair_example(folder: Path) -> dict[str, Any] | None:
    path = folder / "tests" / "class_quantifier_lawlike.jsonl"
    if not path.is_file():
        return None
    pairs: dict[int, dict[bool, Mapping[str, Any]]] = {}
    for item in _jsonl(path):
        pairs.setdefault(item["meta"]["pair"], {})[bool(item["meta"]["truth"])] = item["input"]
    for number, pair in pairs.items():
        if set(pair) != {True, False}:
            continue
        if pair[False]["logical_form"].get("quantifier") != "nec_all":
            continue
        return {
            "pair": number,
            "block": _block(
                [f"true:   {pair[True]['conceptual']}", f"false:  {pair[False]['conceptual']}"]
            ),
        }
    return None


def corpus_examples(folder: str | Path) -> dict[str, Any]:
    """The guides' examples of a corpus run folder: for each name of ``EXAMPLES`` whose
    property some sentence, document, or pair of the run has, the example's texts as the guides
    write them (a label, renderings as code, or a fenced block). An example that the run does
    not hold is left out, and ``guides`` fails on its key."""
    folder = Path(folder)
    documents = _jsonl(folder / "documents.jsonl")
    found = {
        "renderings": _renderings_example(documents),
        "rule_statements": _rule_statements_example(documents, folder),
        "comparisons": _comparisons_example(documents, folder),
        "category_document": _category_document_example(documents),
        "narrative": _narrative_example(documents),
        "tree": _tree_example(documents),
        "lawlike_pair": _lawlike_pair_example(folder),
    }
    return {name: example for name, example in found.items() if example is not None}


def add_examples(figures: dict[str, Any], runs: str | Path = RUNS) -> dict[str, Any]:
    """The figures with the guides' examples of the tiny corpus under ``tiny.examples``, read
    from its run under ``runs`` (nothing is added when the run is not there)."""
    folder = run_folders(runs)[EXAMPLE_CORPUS]["corpus"]
    if (folder / "documents.jsonl").is_file():
        figures.setdefault(EXAMPLE_CORPUS, {})["examples"] = corpus_examples(folder)
    return figures


def missing_example(key: str) -> str | None:
    """The property of the example a figure key names, when the key is an example's."""
    parts = key.split(".")
    if len(parts) >= 3 and parts[0] == EXAMPLE_CORPUS and parts[1] == "examples":
        return EXAMPLES.get(parts[2])
    return None


# ---------------------------------------------------------------------------------------------
# The snapshot
# ---------------------------------------------------------------------------------------------


def run_folders(runs: str | Path = RUNS) -> dict[str, dict[str, Path]]:
    """The run folders under ``runs``, by the configurations' names and seeds: a world for
    every entry of ``WORLD_CONFIGS``, and a corpus for every entry of ``CORPUS_CONFIGS``."""
    from semantic_world.corpus import load_config as load_corpus_config
    from semantic_world.world.config import load_config as load_world_config

    runs = Path(runs)
    found: dict[str, dict[str, Path]] = {}
    for name in WORLD_CONFIGS:
        world = load_world_config(REPO / WORLD_CONFIGS[name])
        found[name] = {"world": runs / "world" / f"{world.name}_seed{world.seed}"}
        if name in CORPUS_CONFIGS:
            corpus = load_corpus_config(REPO / CORPUS_CONFIGS[name])
            found[name]["corpus"] = runs / "corpus" / f"{corpus.name}_seed{corpus.seed}"
    return found


def figures_of_runs(runs: str | Path = RUNS) -> dict[str, Any]:
    """The figures of the default and tiny runs under ``runs``."""
    found: dict[str, Any] = {}
    for name, folders in run_folders(runs).items():
        found[name] = {}
        if (folders["world"] / "world_stats.yaml").is_file():
            found[name]["world"] = world_figures(folders["world"])
        if "corpus" in folders and (folders["corpus"] / "stats.yaml").is_file():
            found[name]["corpus"] = corpus_figures(folders["corpus"])
    return found


def load_snapshot(path: str | Path = SNAPSHOT_FILE) -> dict[str, Any]:
    return _yaml(Path(path))


def flatten(mapping: Any, prefix: str = "") -> dict[str, Any]:
    """Every leaf of a nested mapping, by its dotted path; lists stay whole."""
    if not isinstance(mapping, Mapping):
        return {prefix: mapping}
    found: dict[str, Any] = {}
    for key, value in mapping.items():
        found.update(flatten(value, f"{prefix}.{key}" if prefix else str(key)))
    return found


def moves(old: Mapping[str, Any], new: Mapping[str, Any]) -> list[tuple[str, Any, Any]]:
    """The figures that differ between two snapshots, as (key, old value, new value)."""
    before, after = flatten(old), flatten(new)
    found = []
    for key in sorted(set(before) | set(after)):
        if before.get(key, "<absent>") != after.get(key, "<absent>"):
            found.append((key, before.get(key, "<absent>"), after.get(key, "<absent>")))
    return found


def write_snapshot(
    runs: str | Path = RUNS, path: str | Path = SNAPSHOT_FILE, with_baselines: bool = True
) -> list[tuple[str, Any, Any]]:
    """Rewrite the snapshot from the runs (and the baselines, defined in memory); return what
    moved."""
    path = Path(path)
    old = load_snapshot(path) if path.is_file() else {}
    new = figures_of_runs(runs)
    new["baselines"] = baselines() if with_baselines else old.get("baselines", {})
    changed = moves(old, new)
    header = (
        "# The figures of the default and tiny runs (and of the tiny_pairs, tiny_place_chain,\n"
        "# tiny_carry, tiny_assembly, tiny_link_ending, tiny_links, tiny_arrangement, and\n"
        "# tiny_stack worlds),\n"
        "# and the baselines\n"
        "# of the off settings.\n"
        "# Written by `python -m semantic_world.figures snapshot` from the runs in runs/;\n"
        "# compared by tests/figures/test_figures.py against runs regenerated in memory. Never\n"
        "# edited by hand: rewrite it on purpose after a change that alters a run, and say what\n"
        "# moved.\n"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        header + yaml.safe_dump(new, sort_keys=False, default_flow_style=None, width=100),
        encoding="utf-8",
    )
    return changed


# ---------------------------------------------------------------------------------------------
# The guides
# ---------------------------------------------------------------------------------------------


def lookup(figures: Mapping[str, Any], key: str) -> Any:
    value: Any = figures
    for part in key.split("."):
        if isinstance(value, Mapping) and part in value:
            value = value[part]
        elif isinstance(value, list) and part.isdigit() and int(part) < len(value):
            value = value[int(part)]
        else:
            raise KeyError(key)
    return value


def format_figure(value: Any, spec: str | None) -> str:
    """A figure as the guides write it: an integer with a thousands separator unless the
    specification says otherwise, a float as given, a list joined by commas."""
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, list):
        return ", ".join(str(v) for v in value) or "none"
    if isinstance(value, Mapping):
        return ", ".join(f"`{k}` ({v})" for k, v in value.items()) or "none"
    if value is None:
        return "none"
    if spec:
        return format(value, spec)
    if isinstance(value, int):
        return f"{value:,}"
    return str(value)


def fill_guides(
    figures: Mapping[str, Any], root: str | Path = REPO, check: bool = False
) -> list[tuple[str, str, str, str]]:
    """Rewrite every marked figure of the guides; return (file, key, old text, new text) for
    each figure that moved. With ``check``, write nothing."""
    changed: list[tuple[str, str, str, str]] = []
    for name in GUIDES:
        path = Path(root) / name
        text = path.read_text(encoding="utf-8")
        rewritten = _MARKER.sub(lambda m, name=name: _replace(m, figures, name, changed), text)
        if rewritten != text and not check:
            path.write_text(rewritten, encoding="utf-8")
    return changed


def _replace(
    match: re.Match[str],
    figures: Mapping[str, Any],
    name: str,
    changed: list[tuple[str, str, str, str]],
) -> str:
    key, spec, old = match.group("key"), match.group("format"), match.group("text")
    new = format_figure(lookup(figures, key), spec)
    if new != old:
        changed.append((name, key, old, new))
    return f"<!--figure:{key}{'|' + spec if spec else ''}-->{new}<!--/figure-->"


def guide_keys(root: str | Path = REPO) -> dict[str, list[str]]:
    """Every figure key a guide quotes, by guide."""
    found: dict[str, list[str]] = {}
    for name in GUIDES:
        text = (Path(root) / name).read_text(encoding="utf-8")
        found[name] = [m.group("key") for m in _MARKER.finditer(text)]
    return found


# ---------------------------------------------------------------------------------------------
# The command line
# ---------------------------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m semantic_world.figures",
        description="Rewrite the snapshot of the runs' figures, or the guides' figures.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    snapshot = commands.add_parser(
        "snapshot", help="rewrite tests/figures/snapshot.yaml from runs/ and print what moved"
    )
    snapshot.add_argument("--runs", default=str(RUNS), help="the runs folder (default: runs)")
    snapshot.add_argument("--snapshot", default=str(SNAPSHOT_FILE), help="the snapshot file")
    snapshot.add_argument(
        "--no-baselines",
        action="store_true",
        help="keep the recorded baselines instead of defining the worlds with each feature off",
    )
    guides = commands.add_parser(
        "guides", help="write the guides' figures from runs/ between their marker comments"
    )
    guides.add_argument("--runs", default=str(RUNS), help="the runs folder (default: runs)")
    guides.add_argument("--snapshot", default=str(SNAPSHOT_FILE), help="the snapshot file")
    guides.add_argument(
        "--check", action="store_true", help="report what would move; write nothing"
    )
    args = parser.parse_args(argv)
    if args.command == "snapshot":
        changed = write_snapshot(args.runs, args.snapshot, with_baselines=not args.no_baselines)
        for key, old, new in changed:
            print(f"{key}: {old} -> {new}")
        print(f"wrote {args.snapshot}: {len(changed)} figure(s) moved")
        return 0
    figures = add_examples(figures_of_runs(args.runs), args.runs)
    snapshot_path = Path(args.snapshot)
    figures["baselines"] = (
        load_snapshot(snapshot_path).get("baselines", {}) if snapshot_path.is_file() else {}
    )
    try:
        changed = fill_guides(figures, REPO, check=args.check)
    except KeyError as error:
        print(f"error: no figure {error} in the runs under {args.runs}", file=sys.stderr)
        wanted = missing_example(str(error.args[0]))
        if wanted:
            print(
                f"the {EXAMPLE_CORPUS} run holds no example with the property: {wanted}",
                file=sys.stderr,
            )
        return 1
    for name, key, old, new in changed:
        print(f"{name}: {key}: {old!r} -> {new!r}")
    verb = "would move" if args.check else "moved"
    print(f"{len(changed)} figure(s) {verb} in {len(GUIDES)} guides")
    return 1 if args.check and changed else 0


if __name__ == "__main__":
    sys.exit(main())
