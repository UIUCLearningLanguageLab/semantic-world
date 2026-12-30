"""An independent recomputation of truth, from a world run folder.

The oracle reads the files a world run writes (``definition.json``, ``entities.csv``,
``derived/capacities.csv``, the taxonomy's ``tree.csv``, ``roles.csv``,
``categories_generative.csv``, ``categories_defining.csv``, and ``config.yaml`` under
``taxonomy/``) and judges a logical form given as JSON. It shares no code with
``semantic_world.corpus``: subject sets are filtered rows of ``entities.csv``, derived features
and requirements are evaluated by the brute-force evaluator of ``semantic_world.world.fixtures``
(truth-table lookups over the definition record, never the runtime), the fixed test is a
brute-force enumeration over the rules' truth tables, and nothing translates a label.

A relative clause in a category term is restrictive: it keeps the rows that are able to be the
agent of the one-place event type, or that are related to at least one row of the other
category. The oracle finds those rows with plain loops over the pairs.

``truth`` returns True or False, or None for a logical form that cannot be judged: a vacuous
one (an empty subject set), or a quantifier that its predicate does not take.

Events are judged against scenes as ``scenes.jsonl`` holds them (histories): ``event`` and
``happened``; ``able`` says whether a binding's requirement holds, and ``legal`` whether it was
legal at some time point of a scene, by replaying the history with the brute-force evaluator. A
category of event types names the event types below it.

States, changes, and what was possible at a time point (stage a7a) are judged on the replayed
states too: ``state`` (the fluent's value at the time point), ``change`` (its value at the time
point and at the next), ``able_now`` (legality at the time point), ``changed`` (the value at
the scene's final time point against ``TIME.1``), and ``made_by`` (whether one event's own
recorded changes, applied alone to the state at the time point, change the fluent).

Causal statements (stage a7b) are judged by re-reading the ``event_types`` block of
``definition.json``: ``causal`` says whether every event type below the statement's event type
has the effect (an unconditional one: since stage b1 an effect with a ``condition`` key is no
entry, and since stage b2 an effect with an ``amount``, a numeric effect, is none either), or
the precondition literal, that the statement names; ``observed`` says whether the statement
held after (or before) every event of its type in the given scenes, with at least one such
event, on the replayed states.

Since stage b2 the replay carries the numeric fluents (``NUMFL`` columns of ``entities.csv``,
the history's ``initial_numeric``), so that a derived fluent that reads a numeric threshold is
judged on the right values; the brute-force evaluator applies the numeric effects and the
drift. Since stage b3b the corpus states them, and the oracle judges every such form on the
replayed values and the ``range`` of the fluent's symbol record: a numeric pole at a time point
(``ABOVE`` or ``BELOW`` against ``RANGE`` at the ``cut`` the form records), a numeric change
(``INCREASE`` or ``DECREASE``: the value at the next time point against the value at the time
point, whatever moved it), a numeric comparative at a time point, and the numeric effect
statements ``RAISES`` and ``LOWERS`` (an unconditional numeric effect of the sign on the role).
A conditional causal statement (stage b3b) is true when every event type below its event type
has the effect under exactly the condition the form's subject records, and ``observed`` counts
only the events whose participants satisfied the condition; a numeric statement is observed
when every event of its type recorded a change of the fluent in its direction. A numeric
condition literal of a form (``NUMFL.1.HIGH`` with its ``cut``, WM.35) matches the record's
numeric threshold literal ``> t`` (the high pole) or ``<= t`` (the low pole) whose threshold
is exactly the point of the range at the form's cut, and its ``observed`` judges the
participant's replayed value against that point as ``pole_at`` does.

Since stage c4a the replay carries the pair fluents and the places (``docs/specs/WORLD_PHASE_C.md``,
the c4a entry of "Build stages"): the pair part of the state is a set of ordered label pairs per
pair fluent, started from the history's ``initial_pairs`` (the whole pair part among the
participants, WM.38) and, for a location fluent, from the location column of ``entities.csv``
with the history's ``initial_places`` written over it, so that every entity is at one place; the
brute-force evaluator reads the places table (``places.csv``) for the place event types' bindings
and requirements, replays every pair effect (both directions of a symmetric pair) and every move
(the total functional replacement: the old place goes with the new one), judges legality with the
pairs (``SAME`` on a location fluent, ``SOME`` and ``SOMEOF``, the compiled literals), and reads a
derived fluent whose rule reads ``SOME`` or ``SOMEOF`` from the replayed pairs; the recorded pair
changes of every event are checked against the replayed pairs, as ``history.replay`` checks them.
``pairs_at``, ``place_at``, and ``pair_holds`` read the replayed pairs; ``able`` and ``legal``
take a place as the patient of a place event type. The corpus states nothing about them in stage
c4a: the readers are for the tests of this stage and of c4b.

Comparisons of scalars (stage b3a) are recomputed from the ``SCALARDIM`` columns of
``entities.csv`` alone: a pole (kind ``comparison``) against the mean and the population standard
deviation of its comparison class, the rows below the class's category or every row for
``ENTITY``, at the threshold the form records under ``z``; a class-level pole compares the mean
of the subject set the same way; a comparative (kind ``comparative``) compares two rows' values,
or two categories' means, strictly. The oracle shares no class statistics with the corpus or the
world package.
"""

from __future__ import annotations

import itertools
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import yaml

from semantic_world.world.fixtures import BruteEvent, BruteForce, BrutePairs
from semantic_world.world.sorts import ENTITY_SORT, PLACE_SORT, Sorts

THING = "THING"
SOMEPLACE = "SOMEPLACE"
GENERIC_NOUNS = (THING, SOMEPLACE)
"""The generic nouns, the subjects of the rule statements about entities and (stage d8a, WM.78)
about places: each ranges over every individual of its sort and holds no feature of its own."""
PART_PROPERTY = "part_property"
PART_PROPERTY_INFIX = ".PARTPROPERTY."
COUNT = "count"
COUNT_PREFIX = "COUNT."
COUNT_THRESHOLD = "count_threshold"
_COUNTED_LITERAL = re.compile(r"^(COUNT\.PART\.\d+) (==|>=|<=) (\d+)$")
"""A counted literal of a restriction as a logical form writes it (stage d8b): ``COUNT.PART.3 >=
2``, ``COUNT.PART.3 == 3`` (stage d10), ``COUNT.PART.3 <= 1``."""
PLACE_EVENT_TYPE = "place_event_type"
EVENT_TYPE_KINDS = ("event_type", PLACE_EVENT_TYPE)
"""The kinds of event-type record that name events: an entity event type, and (stage c3a) a
place event type with dynamics."""
ENTITY = "ENTITY"
EVERYPLACE = "EVERYPLACE"
NEC_ALL, ALL, MOST, SOME, NO, NEC_NO = "nec_all", "all", "most", "some", "no", "nec_no"


class Oracle:
    def __init__(self, folder: Path, *, z: float = 1.0) -> None:
        self.z = z
        folder = Path(folder)
        self.record = json.loads((folder / "definition.json").read_text(encoding="utf-8"))
        entities = pl.read_csv(folder / "entities.csv", infer_schema_length=None)
        self.rows = entities.to_dicts()
        # the places (stage c1), for the place event types' bindings and requirements
        places_file = folder / "places.csv"
        self.place_rows = (
            pl.read_csv(places_file, infer_schema_length=None).to_dicts()
            if places_file.is_file()
            else []
        )
        self.place_labels = [str(row["label"]) for row in self.place_rows]
        self.brute = BruteForce(self.record, self.rows, self.place_rows)
        self.labels = entities["label"].to_list()
        self.row = {label: i for i, label in enumerate(self.labels)}
        self.n = len(self.labels)
        self.symbols = {s["label"]: s for s in self.record["symbols"]}
        # the sorts and the signatures (stage d1): the one reading of what is a place and what
        # an entity, in place of the oracle's own tables
        self.sorts = Sorts.from_record(self.record["sorts"])
        self.signatures = {label: tuple(s["signature"]) for label, s in self.symbols.items()}
        self.rules = {r["output"]: r for r in self.record["rules"]}
        # the arrangement facts (stage d10b, WM.87): the derived fluents whose rule reads a
        # form-2 literal on the attachment pair fluent, from the host's side; what an
        # arrangement noun states ("the stick was a spear")
        attachment = [
            s["label"]
            for s in self.record["symbols"]
            if s["kind"] == "pair_fluent" and s.get("attachment")
        ]
        self.arrangement_facts = {
            r["output"]
            for r in self.record["rules"]
            if attachment
            and any(
                self.record["literals"][i]["kind"] == "with"
                and str(self.record["literals"][i]["fact"]).startswith(
                    f"SOMEOF.{attachment[0]}.WITH."
                )
                for i in r["inputs"]
            )
        }
        self.literals = self.record["literals"]
        self.event_types = {e["label"]: e for e in self.record["event_types"]}
        self.base_fluents = [
            s["label"] for s in self.record["symbols"] if s["kind"] == "fluent" and not s["derived"]
        ]
        self.numeric_fluents = [
            s["label"] for s in self.record["symbols"] if s["kind"] == "numeric_fluent"
        ]
        self.ranges = {
            s["label"]: (float(s["range"][0]), float(s["range"][1]))
            for s in self.record["symbols"]
            if s["kind"] == "numeric_fluent"
        }
        self.free = {
            s["label"]
            for s in self.record["symbols"]
            if s["kind"] in ("property", "part", PART_PROPERTY) and not s["derived"]
        }
        # The parts of stage d5 of phase (d) (``docs/specs/WORLD_PHASE_D.md``, "Parts"): a
        # part property ``PART.<n>.PARTPROPERTY.<m>`` is a feature of the whole gated by its
        # part (free: its bit and the part; determined: its rule, which reads the part), and a
        # count ``COUNT.PART.<n>`` is an integer of the entity that rules read at thresholds,
        # ``COUNT.PART.<n> >= k``; an entity has its category's typical count with the part, or
        # one fewer at the exception rate (``taxonomy/parts.csv``, ``taxonomy/config.yaml``).
        # The corpus states neither (stage d7); the oracle reads them in the fixed test and,
        # through the brute-force evaluator, in the requirements.
        self.gate = {
            s["label"]: s["label"].split(PART_PROPERTY_INFIX, 1)[0]
            for s in self.record["symbols"]
            if s["kind"] == PART_PROPERTY
        }
        self.count_part = {
            s["label"]: s["label"][len(COUNT_PREFIX) :]
            for s in self.record["symbols"]
            if s["kind"] == COUNT
        }
        self._fixing: set[tuple] = set()  # the fixed tests of determined parts under way
        self.derived = {
            s["label"]
            for s in self.record["symbols"]
            if s["kind"] in ("property", "part", PART_PROPERTY) and s["derived"]
        }
        self.scalars = [s["label"] for s in self.record["symbols"] if s["kind"] == "scalar"]
        # The pair fluents (stage c2a) and the location fluents among them (stage c3a), whose
        # initial places are the location columns of entities.csv, named by the fluent
        pair_symbols = [s for s in self.record["symbols"] if s["kind"] == "pair_fluent"]
        self.pair_fluents = [s["label"] for s in pair_symbols]
        # the declared symmetry (stage d1): of the pair fluents and of the computed SAME facts
        self.symmetric = {
            s["label"]
            for s in self.record["symbols"]
            if s["kind"] in ("pair_fluent", "computed") and s["symmetry"] == "symmetric"
        }
        self.location_fluents = [
            s["label"] for s in pair_symbols if self.signatures[s["label"]][1] == PLACE_SORT
        ]
        self.place_event_types = [
            e["label"]
            for e in self.record["event_types"]
            if len(self.signatures[e["label"]]) == 2
            and self.signatures[e["label"]][1] == PLACE_SORT
        ]
        # Columns: free features and scalars from entities.csv; derived features and one-place
        # capacities by the brute-force evaluator; patient capacities from capacities.csv.
        self.column: dict[str, np.ndarray] = {}
        for name in entities.columns[2:]:
            self.column[name] = entities[name].to_numpy()
        for label in self.derived:
            self.column[label] = np.array(
                [self.brute.feature(label, e) for e in self.labels], dtype=np.int64
            )
        for label, et in self.event_types.items():
            if et["arity"] == 1:
                self.column[label] = np.array(
                    [int(self.brute.able(BruteEvent(label, {"agent": e}))) for e in self.labels],
                    dtype=np.int64,
                )
        capacities = pl.read_csv(folder / "derived" / "capacities.csv", infer_schema_length=None)
        assert capacities["label"].to_list() == self.labels
        for name in capacities.columns:
            if name.startswith("CANBE."):
                self.column[name] = capacities[name].to_numpy()
        # The tree, and the leaf of every entity.
        tree = pl.read_csv(folder / "taxonomy" / "tree.csv", infer_schema_length=None)
        self.parent = {
            label: parent
            for label, parent in zip(tree["label"].to_list(), tree["parent"].to_list(), strict=True)
        }
        self.level = {
            label: level
            for label, level in zip(tree["label"].to_list(), tree["level"].to_list(), strict=True)
        }
        self.leaf = entities["leaf"].to_list()
        self.path = {
            label: [leaf] + self.ancestors(leaf)
            for label, leaf in zip(self.labels, self.leaf, strict=True)
        }
        roles = pl.read_csv(folder / "taxonomy" / "roles.csv", infer_schema_length=None)
        self.defining: dict[str, list[str]] = {c: [] for c in self.parent}
        # the kinds of part that are a trait of a category's kind (stage d10, WM.136): defining
        # there for the first time, or characteristic; such a category draws its own typical
        # count, and the categories below inherit it until one has the part as a trait again
        self.trait: dict[str, set[str]] = {c: set() for c in self.parent}
        for category, feature, role in zip(
            roles["category"].to_list(),
            roles["feature"].to_list(),
            roles["role"].to_list(),
            strict=True,
        ):
            if role.startswith("defining"):
                self.defining[category].append(feature)
            if role in ("defining_new", "characteristic"):
                self.trait[category].add(feature)
        self.children: dict[str, list[str]] = {c: [] for c in self.parent}
        for label, parent in self.parent.items():
            if parent in self.children:
                self.children[parent].append(label)
        generative = pl.read_csv(
            folder / "taxonomy" / "categories_generative.csv", infer_schema_length=None
        )
        self.generative = {
            row["label"]: dict(row.items()) for row in generative.iter_rows(named=True)
        }
        # the raw bits of the free part properties (``part_bits.csv``, stage d10b, WM.214):
        # the generative file carries their gated values, which hide the bit of a category
        # without the part, so the taxonomy writes the bits in a table of their own, one row
        # per category; a taxonomy without free part properties writes none
        self.part_bits: dict[str, dict[str, int]] = {}
        part_bits_file = folder / "taxonomy" / "part_bits.csv"
        if part_bits_file.is_file():
            for row in pl.read_csv(part_bits_file, infer_schema_length=None).iter_rows(named=True):
                self.part_bits[str(row["label"])] = {
                    str(k): int(v) for k, v in row.items() if k != "label"
                }
        config = yaml.safe_load((folder / "taxonomy" / "config.yaml").read_text(encoding="utf-8"))
        self.drift = config["scalars"]["drift"]["values"]
        self.instance_drift = config["scalars"]["instance_drift"]
        # the typical counts of every category (stage d5), by category and count label, and
        # the exception rate; a taxonomy without rich kinds of part writes no parts.csv
        self.typical: dict[str, dict[str, int]] = {}
        self.count_exception_rate = 0.0
        parts_file = folder / "taxonomy" / "parts.csv"
        if parts_file.is_file():
            for row in pl.read_csv(parts_file, infer_schema_length=None).iter_rows(named=True):
                self.typical[str(row["label"])] = {
                    str(k): int(v) for k, v in row.items() if k != "label"
                }
            self.count_exception_rate = float(config["parts"]["count_exception_rate"])
        # The place taxonomy (stage c5b), read from the place run the world wrote to places/:
        # its tree, its defining features, its generative values, and its scalar settings, for
        # the class-level facts about categories of places and their fixed test. The labels of
        # the two taxonomies never meet, so the tables are shared.
        self.place_free = {
            s["label"]
            for s in self.record["symbols"]
            if s["kind"] in ("place_property", "place_part") and not s["derived"]
        }
        self.free |= self.place_free
        self.place_parent: dict[str, Any] = {}
        self.place_drift: list[float] = []
        self.place_instance_drift = 0.0
        self.place_capacity: dict[str, np.ndarray] = {}
        places_folder = folder / "places"
        if places_folder.is_dir():
            place_tree = pl.read_csv(places_folder / "tree.csv", infer_schema_length=None)
            for label, parent, level in zip(
                place_tree["label"].to_list(),
                place_tree["parent"].to_list(),
                place_tree["level"].to_list(),
                strict=True,
            ):
                self.place_parent[label] = parent
                self.parent[label] = parent
                self.level[label] = level
                self.defining[label] = []
            place_roles = pl.read_csv(places_folder / "roles.csv", infer_schema_length=None)
            for category, feature, role in zip(
                place_roles["category"].to_list(),
                place_roles["feature"].to_list(),
                place_roles["role"].to_list(),
                strict=True,
            ):
                if role.startswith("defining"):
                    self.defining[category].append(feature)
            place_generative = pl.read_csv(
                places_folder / "categories_generative.csv", infer_schema_length=None
            )
            for row in place_generative.iter_rows(named=True):
                self.generative[row["label"]] = dict(row.items())
            place_config = yaml.safe_load(
                (places_folder / "config.yaml").read_text(encoding="utf-8")
            )
            self.place_drift = place_config["scalars"]["drift"]["values"]
            self.place_instance_drift = place_config["scalars"]["instance_drift"]
            place_capacities = pl.read_csv(
                folder / "derived" / "place_capacities.csv", infer_schema_length=None
            )
            assert place_capacities["label"].to_list() == self.place_labels
            for name in place_capacities.columns:
                if name.startswith("CANBE."):
                    self.place_capacity[name] = place_capacities[name].to_numpy()
        self._matrices: dict[str, np.ndarray] = {}
        self._place_matrices: dict[str, np.ndarray] = {}
        self._states: dict[str, list[dict[str, frozenset[str]]]] = {}
        self._numerics: dict[str, list[dict[str, dict[str, float]]]] = {}
        self._pairs: dict[str, list[BrutePairs]] = {}

    # Sets of rows ----------------------------------------------------------------------------

    def class_sort(self, category: str) -> str:
        """The sort a class-level term ranges over (stage d1): by the declared category
        prefixes of the sorts, their generic nouns, and their comparison roots."""
        found = self.sorts.sort_of_generic_noun(category)
        if found is None and self.sorts.is_comparison_root(category):
            found = self.sorts.sort_of_label(category)
        if found is None:
            found = self.sorts.category_sort(category)
        if found is None:
            raise ValueError(f"{category} is not a category of any sort")
        return found

    def is_place_category(self, category: str) -> bool:
        """Whether a label is a category of places (stage c5b), by the declared category prefix
        of the place sort (stage d1), or the generic noun for places (stage d8a)."""
        return self.class_sort(category) == PLACE_SORT

    def is_place(self, instance: str) -> bool:
        """Whether an instance label is a place's, by the declared instance prefix (stage d1)."""
        return self.sorts.instance_sort(instance) == PLACE_SORT

    def sort_said_of(self, label: str) -> str:
        """The sort a predicate's label is said of (stage d1): a patient capacity's event type's
        patient, a symbol's first argument, a pole's dimension's, or a category's sort."""
        if label.startswith("CANBE."):
            return self.signatures[label[len("CANBE.") :]][-1]
        if label in self.signatures:
            return self.signatures[label][0]
        dimension = label.rsplit(".", 1)[0]
        if dimension in self.signatures:
            return self.signatures[dimension][0]
        return self.class_sort(label)

    def _is_pole(self, name: str) -> bool:
        """Whether a restriction literal is a scalar pole of any sort (``SCALARDIM.1.HIGH``,
        ``PLACESCALARDIM.2.LOW``)."""
        dimension, _, side = name.rpartition(".")
        return side in ("HIGH", "LOW") and self.symbols.get(dimension, {}).get("kind") in (
            "scalar",
            "place_scalar",
        )

    def below(self, category: str) -> np.ndarray:
        sort = self.class_sort(category)
        root = self.sorts.is_generic_noun(category) or self.sorts.is_comparison_root(category)
        if sort == PLACE_SORT:
            # a mask over the places (stage c5b)
            return np.array(
                [root or category in self.place_path(q) for q in self.place_labels], dtype=bool
            )
        if root:
            return np.ones(self.n, dtype=bool)
        return np.array([category in self.path[label] for label in self.labels], dtype=bool)

    def place_pole(self, pole: str, comparison: np.ndarray, z: float | None = None) -> np.ndarray:
        """Which places are at a place pole against a comparison class (a mask of places), as
        :meth:`pole` judges entities."""
        z = self.z if z is None else z
        scalar, side = pole.rsplit(".", 1)
        values = self.place_column(scalar).astype(float)
        mean, sd = values[comparison].mean(), values[comparison].std()
        if sd == 0:
            return np.zeros(len(self.place_labels), dtype=bool)
        return values >= mean + z * sd if side == "HIGH" else values <= mean - z * sd

    def pole(self, pole: str, comparison: np.ndarray, z: float | None = None) -> np.ndarray:
        """Which rows are at a pole against a comparison class (a mask of rows), at ``z``
        standard deviations of the class (the oracle's default when none is given): ``HIGH`` at
        least ``z`` above the class's mean, ``LOW`` at least ``z`` below; none when the class
        has no spread."""
        z = self.z if z is None else z
        scalar, side = pole.rsplit(".", 1)
        values = self.column[scalar].astype(float)
        mean, sd = values[comparison].mean(), values[comparison].std()
        if sd == 0:
            return np.zeros(self.n, dtype=bool)
        return values >= mean + z * sd if side == "HIGH" else values <= mean - z * sd

    def subject_set(self, term: dict[str, Any], z: float | None = None) -> np.ndarray:
        below = self.below(term["category"])
        keep = below.copy()
        if self.is_place_category(term["category"]):
            # a category of places (stage c5b): a mask over the places, restricted by place
            # features and place poles, with no relative clause
            assert not term.get("clauses")
            for literal in term["restriction"]:
                positive = not literal.startswith("not ")
                name = literal.removeprefix("not ")
                if self._is_pole(name):
                    keep &= self.place_pole(name, below, z)
                else:
                    keep &= self.place_column(name) == int(positive)
            return keep
        for literal in term["restriction"]:
            counted = _count_filters(literal)
            if counted is not None:
                # a counted part noun (stage d8b; stated since stage d10): the count column
                for count, threshold, value in counted:
                    keep &= (self.column[count] >= threshold) == bool(value)
                continue
            positive = not literal.startswith("not ")
            name = literal.removeprefix("not ")
            if self._is_pole(name):
                keep &= self.pole(name, below, z)
            else:
                keep &= self.gated_column(name) == int(positive)
        for clause in term.get("clauses", ()):
            if clause["kind"] == "event_type1":
                keep &= self.column[clause["label"]] == 1
                continue
            holds = self.matrix(clause["label"])
            as_agent = "patient" in clause
            others = np.flatnonzero(self.subject_set(clause["patient" if as_agent else "agent"]))
            for row in np.flatnonzero(keep):
                related = any(
                    holds[row, other] if as_agent else holds[other, row]
                    for other in others
                    if other != row
                )
                if not related:
                    keep[row] = False
        return keep

    def _restriction_valid(self, term: dict[str, Any]) -> bool:
        """Whether a category term's restriction is one the language states (stage d10): a part
        property is never negated in a with-phrase, since the gated feature is false both of a
        thing without the part and of a thing whose part lacks the property."""
        return not any(
            literal.startswith("not ") and PART_PROPERTY_INFIX in literal
            for literal in term["restriction"]
        )

    def gated_column(self, label: str) -> np.ndarray:
        """A feature's column over the entities: a free part property's bit gated by its part
        (stage d5; the corpus states part properties since stage d10), every other column as
        it is."""
        column = self.column[label]
        if label in self.gate and label in self.free:
            return column & self.column[self.gate[label]]
        return column

    def ancestors(self, category: str) -> list[str]:
        found = []
        parent = self.parent[category]
        while parent is not None:
            found.append(parent)
            parent = self.parent[parent]
        return found

    # The fixed test, by brute force ----------------------------------------------------------

    def _rule_of(self, feature: str) -> dict[str, Any]:
        """The rule that computes a derived feature, or the requirement of a one-place event
        type (a binding rule over the agent's features)."""
        if feature in self.event_types:
            return self.rules[self.event_types[feature]["requirement"]["output"]]
        return self.rules[feature]

    def _inputs(self, feature: str) -> list[tuple]:
        """A rule's inputs: ``("feature", label)``, ``("threshold", scalar, threshold)``,
        ``("count", count, threshold)`` (a count threshold, stage d5), or
        ``("constraint", output)``."""
        found = []
        for index in self._rule_of(feature)["inputs"]:
            literal = self.literals[index]
            if literal["kind"] == "feature":
                found.append(("feature", literal["feature"]))
            elif literal["kind"] == "threshold":
                found.append(("threshold", literal["scalar"], literal["threshold"]))
            elif literal["kind"] == COUNT_THRESHOLD:
                found.append(("count", literal["count"], int(literal["threshold"])))
            elif literal["kind"] == "constraint":
                found.append(("constraint", literal["constraint"]))
            else:
                raise AssertionError(f"a static rule reads {literal['kind']}")
        return found

    def _cone(
        self,
        feature: str,
        free: set[str],
        thresholds: set[tuple[str, float]],
        counts: set[tuple[str, int]] | None = None,
    ) -> None:
        """The free features, the scalar thresholds, and (stage d5) the count thresholds a
        feature depends on; a free part property's bit and its part both count, and a count
        threshold's part does too."""
        counts = set() if counts is None else counts
        if feature in self.free:
            free.add(feature)
            if feature in self.gate:
                self._cone(self.gate[feature], free, thresholds, counts)
            return
        for item in self._inputs(feature):
            if item[0] == "feature":
                self._cone(item[1], free, thresholds, counts)
            elif item[0] == "threshold":
                thresholds.add((item[1], item[2]))
            elif item[0] == "count":
                counts.add((item[1], item[2]))
                self._cone(self.count_part[item[1]], free, thresholds, counts)
            else:
                self._cone_rule(item[1], free, thresholds, counts)

    def _cone_rule(
        self,
        output: str,
        free: set[str],
        thresholds: set[tuple[str, float]],
        counts: set[tuple[str, int]],
    ) -> None:
        for index in self.rules[output]["inputs"]:
            literal = self.literals[index]
            if literal["kind"] == "feature":
                self._cone(literal["feature"], free, thresholds, counts)
            elif literal["kind"] == "threshold":
                thresholds.add((literal["scalar"], literal["threshold"]))
            elif literal["kind"] == COUNT_THRESHOLD:
                counts.add((literal["count"], int(literal["threshold"])))
                self._cone(self.count_part[literal["count"]], free, thresholds, counts)
            else:
                self._cone_rule(literal["constraint"], free, thresholds, counts)

    def _value(self, feature: str, setting: dict[str, int], literals: dict) -> int:
        if feature in setting:
            if feature in self.gate:
                # a free part property (stage d5): its bit gated by its part
                return setting[feature] & self._value(self.gate[feature], setting, literals)
            return setting[feature]
        return self._rule_value(self._rule_of(feature), setting, literals)

    def _rule_value(self, rule: dict[str, Any], setting: dict[str, int], literals: dict) -> int:
        index = 0
        for i in rule["inputs"]:
            literal = self.literals[i]
            if literal["kind"] == "feature":
                bit = self._value(literal["feature"], setting, literals)
            elif literal["kind"] == "threshold":
                bit = literals[(literal["scalar"], literal["threshold"])]
            elif literal["kind"] == COUNT_THRESHOLD:
                # a count threshold (stage d5): "at least k" of the count, and the part
                bit = literals[(literal["count"], int(literal["threshold"]))] & self._value(
                    self.count_part[literal["count"]], setting, literals
                )
            else:
                bit = self._rule_value(self.rules[literal["constraint"]], setting, literals)
            index = 2 * index + bit
        return int(rule["truth_table"][index])

    def _count_bits(
        self, term: dict[str, Any], count: str, threshold: int, held: dict[str, int]
    ) -> int | None:
        """The bits of "the count is at least k" of a count threshold when it is fixed for a
        category term, else None (the taxonomy's rule, ``taxonomy.fixed``): 0 when the part is
        fixed absent; when the part is fixed present, the category's typical count against
        the threshold, if the exception's count (one fewer, never below 1, at a positive
        exception rate) agrees; open otherwise, and open for the generic noun, which has no
        typical count. A free part is fixed by the held values (the category's defining values
        and the restriction's literals on it), as the taxonomy's test reads it; a determined
        part by this oracle's own fixed test, guarded against the cone of the term's
        restriction leading back to this count (stage d7b)."""
        part = self.count_part[count]
        if part in self.free:
            has: int | None = held.get(part)
        else:
            key = (term["category"], tuple(term["restriction"]), part)
            if key in self._fixing:
                return None
            self._fixing.add(key)
            try:
                has = self.fixed(term, part)
            finally:
                self._fixing.discard(key)
        if has is None and any(
            c == count and value
            for literal in term["restriction"]
            for c, _, value in (_count_filters(literal) or ())
        ):
            has = 1  # a positive count literal of the restriction says the part is present
        if has is None:
            return None
        if has == 0:
            return 0
        typical_counts = self.typical.get(term["category"])
        if typical_counts is None or not self.typical_binding(term["category"], count):
            return None
        typical = typical_counts[count]
        lowest = max(typical - 1, 1) if self.count_exception_rate > 0 else typical
        if (typical >= threshold) == (lowest >= threshold):
            return int(typical >= threshold)
        return None

    def typical_binding(self, category: str, count: str) -> bool:
        """Whether a category's typical count is the count every member below it has with the
        part (stage d10): at a leaf; or where the count was drawn at a category at which the
        part is a trait of its kind, this one or an ancestor, and no category below has the
        part as a trait again, since such a category draws a count of its own (WM.136). A
        determined kind of part is a trait of no category, so only its leaves bind."""
        part = self.count_part[count]
        if not self.children.get(category):
            return True
        node: str | None = category
        from_trait = False
        while node is not None and node in self.trait:
            if part in self.trait[node]:
                from_trait = True
                break
            node = self.parent.get(node)
        if not from_trait:
            return False
        below = list(self.children[category])
        while below:
            child = below.pop()
            if part in self.trait.get(child, ()):
                return False
            below.extend(self.children.get(child, []))
        return True

    def fixed(self, term: dict[str, Any], feature: str) -> int | None:
        """The value that every possible member of a category term has on a feature, or None
        when the feature varies, or when no setting satisfies the restriction. Every setting of
        the free features that are not held, and every position of every scalar among its
        thresholds, is tried."""
        seen = self._fixed_values(term, feature)
        return seen.pop() if len(seen) == 1 else None

    def satisfiable(self, term: dict[str, Any]) -> bool:
        """Whether some setting of the free features, the scalars, and the counts satisfies a
        category term's restriction (stage d10): a term that none does has no possible member,
        and the fixed test says nothing of it."""
        return bool(self._fixed_values(term, None))

    def _fixed_values(self, term: dict[str, Any], feature: str | None) -> set[int]:
        """The values a feature takes over the settings that satisfy a term's restriction; with
        no feature, ``{1}`` when some setting satisfies it."""
        category = term["category"]
        place = self.is_place_category(category)
        drift = self.place_drift if place else self.drift
        instance_drift = self.place_instance_drift if place else self.instance_drift
        held: dict[str, int] = {}
        if category not in GENERIC_NOUNS:
            for f in self.defining[category]:
                if f in self.gate:
                    # a free part property (stage d5) whose raw bit the roles file marks as
                    # defining: the generative file carries its gated value, so the bit is
                    # read from the taxonomy's own table of raw bits (stage d10b, WM.214);
                    # ``_value`` gates the held bit by the part's value
                    held[f] = self.part_bits[category][f]
                    continue
                held[f] = int(self.generative[category][f])
        filters: list[tuple[str, int]] = []
        count_filters: list[tuple[str, int, int]] = []
        for literal in term["restriction"]:
            counted = _count_filters(literal)
            if counted is not None:
                # a counted part noun (stage d10): "the count with the part is at least k" is
                # a filter on the settings, with its part's cone enumerated
                count_filters += counted
                continue
            value = int(not literal.startswith("not "))
            name = literal.removeprefix("not ")
            if name.startswith(("SCALARDIM.", "PLACESCALARDIM.")):
                continue  # a pole fixes no binary feature
            if name in self.free and name not in self.gate:
                if held.get(name, value) != value:
                    return None
                held[name] = value
            else:
                # a determined feature, or (stage d10) a free part property, whose value is its
                # bit gated by its part: a filter, read by _value
                filters.append((name, value))
        free: set[str] = set()
        thresholds: set[tuple[str, float]] = set()
        counts: set[tuple[str, int]] = set()
        for name in ([feature] if feature is not None else []) + [f for f, _ in filters]:
            self._cone(name, free, thresholds, counts)
        for count, threshold, _ in count_filters:
            counts.add((count, threshold))
            self._cone(self.count_part[count], free, thresholds, counts)
        open_features = sorted(free - set(held))
        scalars_fixed = (
            category not in GENERIC_NOUNS
            and all(d == 0 for d in drift[self.level[category] - 1 :])
            and instance_drift == 0
        )
        groups: dict[str, list[float]] = {}
        for scalar, threshold in thresholds:
            groups.setdefault(scalar, []).append(threshold)
        scalars = sorted(groups)
        if scalars_fixed:
            positions = [
                [sum(float(self.generative[category][s]) > t for t in groups[s])] for s in scalars
            ]
        else:
            positions = [list(range(len(groups[s]) + 1)) for s in scalars]
        # the count thresholds (stage d5): fixed ones hold their bits, open ones are enumerated
        # by the intervals between the thresholds on one count, as the scalars are
        held_counts: dict[tuple[str, int], int] = {}
        count_groups: dict[str, list[int]] = {}
        for count, threshold in sorted(counts):
            bits = self._count_bits(term, count, threshold, held)
            if bits is None:
                count_groups.setdefault(count, []).append(threshold)
            else:
                held_counts[(count, threshold)] = bits
        count_labels = sorted(count_groups)
        positions += [list(range(len(count_groups[c]) + 1)) for c in count_labels]
        seen: set[int] = set()
        for bits in itertools.product((0, 1), repeat=len(open_features)):
            setting = {**held, **dict(zip(open_features, bits, strict=True))}
            for chosen in itertools.product(*positions):
                literals: dict[tuple, int] = dict(held_counts)
                for scalar, position in zip(scalars, chosen[: len(scalars)], strict=True):
                    # a value above `position` of the sorted thresholds makes those literals true
                    for rank, threshold in enumerate(sorted(groups[scalar])):
                        literals[(scalar, threshold)] = int(rank < position)
                for count, position in zip(count_labels, chosen[len(scalars) :], strict=True):
                    for rank, threshold in enumerate(sorted(count_groups[count])):
                        literals[(count, threshold)] = int(rank < position)
                memo = dict(setting)
                if all(self._value(f, memo, literals) == v for f, v in filters) and all(
                    (literals[(c, k)] & self._value(self.count_part[c], memo, literals)) == v
                    for c, k, v in count_filters
                ):
                    seen.add(self._value(feature, memo, literals) if feature is not None else 1)
        return seen

    def fixed_count(self, term: dict[str, Any], count: str, number: int) -> int | None:
        """Whether every possible member of a category term has exactly ``number`` parts of the
        kind a count counts (stage d10): 0 when the part is fixed absent or no possible count is
        the number, 1 when the part is fixed present and every possible count is the number,
        None otherwise. The possible counts are the category's typical count and, at a positive
        exception rate, one fewer (at least one), narrowed by the term's own literals on the
        count; the generic noun has no typical count."""
        part = self.count_part[count]
        own = [
            (threshold, value)
            for literal in term["restriction"]
            for c, threshold, value in (_count_filters(literal) or ())
            if c == count
        ]
        if any(value for _, value in own):
            has: int | None = 1
        else:
            others = {
                **term,
                "restriction": [
                    literal
                    for literal in term["restriction"]
                    if not any(c == count for c, _, _ in (_count_filters(literal) or ()))
                ],
            }
            has = self.fixed(others, part)
        if has is None:
            return None
        if has == 0:
            return 0
        typical_counts = self.typical.get(term["category"])
        if typical_counts is None or not self.typical_binding(term["category"], count):
            return None
        typical = typical_counts[count]
        lowest = max(typical - 1, 1) if self.count_exception_rate > 0 else typical
        possible = {typical, lowest}
        for threshold, value in own:
            possible = {n for n in possible if (n >= threshold) == bool(value)}
        if not possible:
            return None
        if all(n == number for n in possible):
            return 1
        if all(n != number for n in possible):
            return 0
        return None

    # Requirements ----------------------------------------------------------------------------

    def matrix(self, event_type: str) -> np.ndarray:
        """A two-place event type's requirement (a category's base relation) over every ordered
        pair of rows (agent, patient), false on the diagonal, by the brute-force evaluator."""
        if event_type not in self._matrices:
            holds = np.zeros((self.n, self.n), dtype=bool)
            for a, agent in enumerate(self.labels):
                for p, patient in enumerate(self.labels):
                    if a != p:
                        event = BruteEvent(event_type, {"agent": agent, "patient": patient})
                        holds[a, p] = self.brute.able(event)
            self._matrices[event_type] = holds
        return self._matrices[event_type]

    def place_matrix(self, event_type: str) -> np.ndarray:
        """A place event type's requirement (stage c1) over every binding of an entity (rows)
        and a place (columns), by the brute-force evaluator."""
        if event_type not in self._place_matrices:
            holds = np.zeros((self.n, len(self.place_labels)), dtype=bool)
            for a, agent in enumerate(self.labels):
                for p, place in enumerate(self.place_labels):
                    event = BruteEvent(event_type, {"agent": agent, "patient": place})
                    holds[a, p] = self.brute.able(event)
            self._place_matrices[event_type] = holds
        return self._place_matrices[event_type]

    def is_place_event_type(self, label: str) -> bool:
        return label in self.place_event_types

    def able(self, label: str, agent: str, patient: str | None) -> bool:
        """Whether a binding's requirement holds: the one-place event type's for the agent, the
        two-place event type's (or category's) for the agent and the patient, or (stage c3a) the
        place event type's for the agent and the place."""
        if patient is None:
            return bool(self.column[label][self.row[agent]] == 1)
        if self.is_place_event_type(label):
            return bool(self.place_matrix(label)[self.row[agent], self.place_labels.index(patient)])
        return bool(self.matrix(label)[self.row[agent], self.row[patient]])

    allows = able

    def able_somewhere(self, label: str) -> bool:
        """Whether the requirement of an event type (or the base relation of a category) holds
        for some entity, some ordered pair of entities, or some entity at some place."""
        if self.event_types[label]["arity"] == 1:
            return bool((self.column[label] == 1).any())
        if self.is_place_event_type(label):
            return bool(self.place_matrix(label).any())
        return bool(self.matrix(label).any())

    # Events ----------------------------------------------------------------------------------

    def names(self, event_type: str) -> list[str]:
        """The labels that name an event of an event type: the event type, and the categories
        above it."""
        found = [event_type]
        while self.event_types[found[-1]]["parent"] is not None:
            found.append(self.event_types[found[-1]]["parent"])
        return found

    def leaves_below(self, label: str) -> list[str]:
        if self.event_types[label]["kind"] in EVENT_TYPE_KINDS:
            return [label]
        return [
            e
            for e, record in self.event_types.items()
            if record["kind"] in EVENT_TYPE_KINDS and label in self.names(e)
        ]

    def initial_pairs(self, scene: dict[str, Any]) -> BrutePairs:
        """The pair part of a scene's state at ``TIME.1`` (stage c4a): the history's
        ``initial_pairs`` (every pair between entities that holds among the participants, and no
        other, WM.38), and on each location fluent every entity's place of ``entities.csv`` with
        the history's ``initial_places`` written over the participants'."""
        pairs: dict[str, set[tuple[str, str]]] = {f: set() for f in self.pair_fluents}
        for fluent, first, second in scene.get("initial_pairs") or []:
            pairs[str(fluent)].add((str(first), str(second)))
        for fluent in self.location_fluents:
            for label, row in zip(self.labels, self.rows, strict=True):
                pairs[fluent].add((label, str(row[fluent])))
        for participant, at in (scene.get("initial_places") or {}).items():
            for fluent, place in at.items():
                pairs[str(fluent)] = {p for p in pairs[str(fluent)] if p[0] != participant}
                pairs[str(fluent)].add((str(participant), str(place)))
        return {f: frozenset(v) for f, v in pairs.items()}

    def _recorded_pair_changes(self, event: dict[str, Any]) -> set[tuple[str, str, str, bool]]:
        """An event's recorded pair changes, both directions of a symmetric pair, as
        ``(pair fluent, first, second, to)``."""
        found: set[tuple[str, str, str, bool]] = set()
        for change in event["changes"]:
            if "pair" not in change:
                continue
            fluent, first, second, to = (
                str(change["pair"]),
                str(change["first"]),
                str(change["second"]),
                bool(change["to"]),
            )
            found.add((fluent, first, second, to))
            if fluent in self.symmetric:
                found.add((fluent, second, first, to))
        return found

    def states(self, scene: dict[str, Any]) -> list[dict[str, frozenset[str]]]:
        """The state at every time point of a scene, replayed with the brute-force evaluator
        from the entities' initial fluents and the history's initial fluents (the numeric values
        beside them, in ``numerics``, and since stage c4a the pairs, in ``pairs_at``). Every
        event must be legal in the replayed state, and every step's recorded pair changes must
        be exactly the pairs the replay changed, as ``history.replay`` checks."""
        if scene["label"] not in self._states:
            state = {
                label: frozenset(f for f in self.base_fluents if row[f])
                for label, row in zip(self.labels, self.rows, strict=True)
            }
            for participant, fluents in scene["initial"].items():
                state[participant] = frozenset(fluents)
            numeric = self.brute.initial_numeric()
            for participant, values in (scene.get("initial_numeric") or {}).items():
                numeric[participant] = {f: float(v) for f, v in values.items()}
            pairs = self.initial_pairs(scene)
            states = [state]
            numerics = [numeric]
            pair_states = [pairs]
            for step in scene["steps"]:
                events = [
                    BruteEvent(
                        e["type"],
                        {
                            "agent": e["agent"],
                            **({"patient": e["patient"]} if "patient" in e else {}),
                        },
                    )
                    for e in step["events"]
                ]
                for event in events:
                    assert self.brute.legal(event, state, numeric, pairs), (
                        scene["label"],
                        step["step"],
                        event,
                    )
                state, numeric, _ = self.brute.step(state, numeric, events, pairs)
                after = self.brute.pairs_after
                changed = {
                    (fluent, a, b, (a, b) in after[fluent])
                    for fluent in self.pair_fluents
                    for a, b in pairs[fluent] ^ after[fluent]
                }
                recorded = set().union(*(self._recorded_pair_changes(e) for e in step["events"]))
                assert changed == recorded, (scene["label"], step["step"], changed ^ recorded)
                pairs = after
                states.append(state)
                numerics.append(numeric)
                pair_states.append(pairs)
            self._states[scene["label"]] = states
            self._numerics[scene["label"]] = numerics
            self._pairs[scene["label"]] = pair_states
        return self._states[scene["label"]]

    def numerics(self, scene: dict[str, Any]) -> list[dict[str, dict[str, float]]]:
        """The numeric values at every time point of a scene, replayed with ``states``."""
        self.states(scene)
        return self._numerics[scene["label"]]

    def pairs_at(self, scene: dict[str, Any], time: int | None = None) -> Any:
        """The pair part of the state at ``TIME.<time>`` of a scene (stage c4a), or the list
        of them at every time point when no time is given: for each pair fluent, the ordered
        label pairs that hold, a place second for a location fluent."""
        self.states(scene)
        pair_states = self._pairs[scene["label"]]
        return pair_states if time is None else pair_states[time - 1]

    def place_at(self, scene: dict[str, Any], time: int, entity: str, fluent: str) -> str:
        """The place of an entity on a location fluent at ``TIME.<time>`` (stage c4a)."""
        (place,) = [b for a, b in self.pairs_at(scene, time)[fluent] if a == entity]
        return place

    def pair_holds(
        self, scene: dict[str, Any], time: int, fluent: str, first: str, second: str
    ) -> bool:
        """Whether a pair holds at ``TIME.<time>`` (stage c4a)."""
        return (first, second) in self.pairs_at(scene, time)[fluent]

    def _at(self, scene: dict[str, Any], time: int) -> BruteForce:
        """The brute-force evaluator set to the numeric values and the pairs at ``TIME.<time>``."""
        return self.brute.with_numeric(self.numerics(scene)[time - 1]).with_pairs(
            self.pairs_at(scene, time)
        )

    def legal_at(
        self, scene: dict[str, Any], time: int, label: str, agent: str, patient: str | None
    ) -> bool:
        """Whether the binding was legal at ``TIME.<time>`` of the scene (with the pairs and
        the places of the time point since stage c4a: ``SAME`` on a location fluent, ``SOME``,
        ``SOMEOF``, the compiled literals, and a move's or an act's location literal)."""
        binding = {"agent": agent, **({"patient": patient} if patient is not None else {})}
        state = self.states(scene)[time - 1]
        numeric = self.numerics(scene)[time - 1]
        pairs = self.pairs_at(scene, time)
        return any(
            self.brute.legal(BruteEvent(event_type, binding), state, numeric, pairs)
            for event_type in self.leaves_below(label)
        )

    def fluent_at(self, scene: dict[str, Any], time: int, entity: str, fluent: str) -> bool:
        """A fluent's value, base or derived, of a participant at ``TIME.<time>`` (a derived
        fluent whose rule reads ``SOME`` or ``SOMEOF`` of a pair fluent from the replayed
        pairs, stage c4a)."""
        return bool(self._at(scene, time).fluent(fluent, entity, self.states(scene)[time - 1]))

    def changed(
        self,
        scene: dict[str, Any],
        entity: str,
        fluent: str,
        cut: float | None = None,
        second: str | None = None,
    ) -> bool:
        """Whether the fluent's value at the scene's final time point differs from its value
        at ``TIME.1``; for a numeric pole (``NUMFL.1.HIGH``, with the form's ``cut``), whether
        the pole holds at one of the two time points and not at the other; for a pair state
        (stage c4c: a pair fluent or ``SAME`` on one, toward ``second``) or a computed state
        (stage d9a), whether it holds at one of the two time points and not at the other."""
        final = int(scene["final"].split(".")[1])
        if fluent.startswith(("PAIRFL.", "SAME.", "PARTNERS.", "VIA.", "VIAOF.", "CHAIN.")):
            assert second is not None
            # a pair state, or (stage d9a) a computed state of form 1 or 3
            kind = "pair_state" if fluent.startswith(("PAIRFL.", "SAME.")) else "computed_state"
            predicate = {"kind": kind, "label": fluent, "patient": {"instance": second}}
            form = {"predicate": predicate, "subject": {"instance": entity}, "polarity": True}
            at_final = self.state({**form, "time": scene["final"]}, scene)
            at_start = self.state({**form, "time": "TIME.1"}, scene)
            return at_final != at_start
        if fluent.startswith("NUMFL."):
            assert cut is not None
            return self.pole_at(scene, final, entity, fluent, cut) != self.pole_at(
                scene, 1, entity, fluent, cut
            )
        return self.fluent_at(scene, final, entity, fluent) != self.fluent_at(
            scene, 1, entity, fluent
        )

    def numeric_at(self, scene: dict[str, Any], time: int, entity: str, fluent: str) -> float:
        """A numeric fluent's value of a participant at ``TIME.<time>``."""
        return float(self.numerics(scene)[time - 1][entity][fluent])

    def pole_at(self, scene: dict[str, Any], time: int, entity: str, pole: str, cut: float) -> bool:
        """Whether a numeric pole holds of a participant at ``TIME.<time>``: ``HIGH`` when the
        value is strictly greater than the point at the fraction ``cut`` of the way through the
        range, ``LOW`` when at most that point (WM.35: the high word is the world's literal
        ``> t`` and the low word its negation ``<= t``)."""
        fluent, side = pole.rsplit(".", 1)
        low, high = self.ranges[fluent]
        value = self.numeric_at(scene, time, entity, fluent)
        point = low + cut * (high - low)
        return value > point if side == "HIGH" else value <= point

    def made_by(
        self,
        scene: dict[str, Any],
        time: int,
        entity: str,
        fluent: str,
        event_label: str,
        direction: str | None = None,
        second: str | None = None,
    ) -> bool:
        """Whether the event's own recorded changes, applied alone to the state at
        ``TIME.<time>``, change the fluent of the participant; for a numeric fluent, whether the
        event recorded a change of it in the ``direction`` (``increase`` or ``decrease``); for a
        pair fluent (stage c4b), whether the event recorded the pair from the participant to
        ``second``, an entity or a place."""
        step = next(s for s in scene["steps"] if s["step"] == time)
        event = next((e for e in step["events"] if e["label"] == event_label), None)
        if event is None:
            return False
        if fluent in self.numeric_fluents:
            return any(
                "pair" not in c
                and c["entity"] == entity
                and c["fluent"] == fluent
                and "from" in c
                and (
                    direction is None
                    or (float(c["to"]) > float(c["from"])) == (direction == "increase")
                )
                for c in event["changes"]
            )
        if fluent in self.pair_fluents:
            # a pair change (stage c4b): the event records the pair, in either direction for a
            # symmetric pair fluent
            assert second is not None
            return any(
                (f, a, b) in {(fluent, entity, second), (fluent, second, entity)}
                if fluent in self.symmetric
                else (f, a, b) == (fluent, entity, second)
                for f, a, b, _ in self._recorded_pair_changes(event)
            )
        if not self.symbols[fluent]["derived"]:
            return any(
                "pair" not in c and c["entity"] == entity and c["fluent"] == fluent
                for c in event["changes"]
            )
        before = self.states(scene)[time - 1]
        numeric_before = self.numerics(scene)[time - 1]
        pairs_before = self.pairs_at(scene, time)
        after = {e: set(v) for e, v in before.items()}
        numeric_after = {e: dict(v) for e, v in numeric_before.items()}
        pairs_after = {f: set(v) for f, v in pairs_before.items()}
        for change in event["changes"]:
            if "pair" in change:
                # a pair change (stage c4a): both directions of a symmetric pair; a move's two
                # changes delete the old place and add the new one
                for fluent_label, first, second, to in self._recorded_pair_changes(
                    {"changes": [change]}
                ):
                    if to:
                        pairs_after[fluent_label].add((first, second))
                    else:
                        pairs_after[fluent_label].discard((first, second))
            elif "from" in change:
                numeric_after[change["entity"]][change["fluent"]] = float(change["to"])
            elif change["to"]:
                after[change["entity"]].add(change["fluent"])
            else:
                after[change["entity"]].discard(change["fluent"])
        after_state = {e: frozenset(v) for e, v in after.items()}
        self.brute.with_numeric(numeric_before).with_pairs(pairs_before)
        was = self.brute.fluent(fluent, entity, before)
        self.brute.with_numeric(numeric_after).with_pairs(
            {f: frozenset(v) for f, v in pairs_after.items()}
        )
        return was != self.brute.fluent(fluent, entity, after_state)

    def state(self, form: dict[str, Any], scene: dict[str, Any]) -> bool:
        """Whether a state form (``HOLDS``) is true of the scene: a Boolean fluent's value, a
        numeric pole against the range at the form's ``cut``, a numeric comparative at the
        time point (with the sentence's word deciding which argument is the greater), or (stage
        c4b) a pair state, the pair of the pair fluent from the subject to the patient, an
        entity or a place, among the replayed pairs."""
        time = int(form["time"].split(".")[1])
        predicate = form["predicate"]
        entity = form["subject"]["instance"]
        if predicate["kind"] == "arrangement":
            # an arrangement noun (stage d10b): the arrangement fact's value, as its adjective
            # states it; a noun of anything else is invalid
            if predicate["label"] not in self.arrangement_facts:
                return None  # type: ignore[return-value]
            return self.fluent_at(scene, time, entity, predicate["label"]) == form["polarity"]
        if predicate["kind"] == "computed_state":
            # a computed state (stage d9a): the computed fact of form 1 or 3, evaluated over
            # the replayed pairs and the static relation, from the definition's record
            other = predicate["patient"]["instance"]
            if other == entity:
                return None  # type: ignore[return-value]
            held = self.computed_holds(scene, time, predicate["label"], entity, other)
            return None if held is None else held == form["polarity"]  # type: ignore[return-value]
        if predicate["kind"] == "pair_state":
            other = predicate["patient"]["instance"]
            label = predicate["label"]
            if label.startswith("SAME."):
                # a SAME state (stage c4c, WM.73): the two entities have the same partner on
                # the functional pair fluent, the same place on a location fluent
                fluent = label[len("SAME.") :]
                if other == entity or fluent not in self.pair_fluents:
                    return None  # type: ignore[return-value]
                pairs = self.pairs_at(scene, time)[fluent]
                partners = {b for a, b in pairs if a == entity}
                held = any(b in partners for a, b in pairs if a == other)
                return held == form["polarity"]
            if other == entity or label not in self.pair_fluents:
                return None  # type: ignore[return-value]
            held = self.pair_holds(scene, time, label, entity, other)
            return held == form["polarity"]
        if predicate["kind"] == "comparison":
            if predicate["class"] != "RANGE":
                return None  # type: ignore[return-value]
            held = self.pole_at(scene, time, entity, predicate["label"], float(predicate["cut"]))
            return held == form["polarity"]
        if predicate["kind"] == "comparative":
            other = predicate["patient"]["instance"]
            if other == entity or not form["polarity"]:
                return None  # type: ignore[return-value]
            first = self.numeric_at(scene, time, entity, predicate["label"])
            second = self.numeric_at(scene, time, other, predicate["label"])
            if self._low_word(predicate):
                first, second = second, first
            return first > second
        value = self.fluent_at(scene, time, entity, predicate["label"])
        return value == form["polarity"]

    def change(self, form: dict[str, Any], scene: dict[str, Any]) -> bool:
        """Whether a change form (``BECOME``, or ``INCREASE`` and ``DECREASE`` for a numeric
        fluent) is true of the scene: the fluent had the other value at the time point and the
        stated value at the next; the numeric value at the next time point is greater, or less,
        than at the time point."""
        time = int(form["time"].split(".")[1])
        entity, fluent = form["subject"]["instance"], form["predicate"]["label"]
        direction = form["predicate"].get("direction")
        if form["predicate"]["kind"] == "arrangement" and fluent not in self.arrangement_facts:
            return None  # type: ignore[return-value]
        if form["predicate"]["kind"] == "computed_state":
            # a computed change (stage d9a): the fact lacked the stated value at the time point
            # and has it at the next, whatever changed the pairs it reads
            other = form["predicate"]["patient"]["instance"]
            if other == entity:
                return None  # type: ignore[return-value]
            before = self.computed_holds(scene, time, fluent, entity, other)
            after = self.computed_holds(scene, time + 1, fluent, entity, other)
            if before is None or after is None:
                return None  # type: ignore[return-value]
            return before != form["polarity"] and after == form["polarity"]
        if form["predicate"]["kind"] == "pair_state":
            # a pair change (stage c4b): the pair lacked the stated value at the time point
            # and has it at the next, a move's new place or lost place included
            other = form["predicate"]["patient"]["instance"]
            if other == entity or fluent not in self.pair_fluents:
                return None  # type: ignore[return-value]
            before = self.pair_holds(scene, time, fluent, entity, other)
            after = self.pair_holds(scene, time + 1, fluent, entity, other)
            return before != form["polarity"] and after == form["polarity"]
        if direction is not None:
            before = self.numeric_at(scene, time, entity, fluent)
            after = self.numeric_at(scene, time + 1, entity, fluent)
            return after > before if direction == "increase" else after < before
        before = self.fluent_at(scene, time, entity, fluent)
        after = self.fluent_at(scene, time + 1, entity, fluent)
        return before != form["polarity"] and after == form["polarity"]

    def computed_holds(
        self, scene: dict[str, Any], time: int, label: str, first: str, second: str
    ) -> bool | None:
        """Whether a computed fact of form 1 or 3 holds between two individuals at
        ``TIME.<time>`` (stage d9a), from the definition's record of the fact and the replayed
        pairs, by the brute-force evaluator's partner sets and static relations: a ``VIA`` fact
        when some partner of the first (in its row; ``VIAOF``: in its column) stands in the
        relation to the second; a ``PARTNERS`` fact when some partner of the first stands in
        the relation to some partner of the second, both read forward. None for a fact of
        another form."""
        rule = self.brute.computed_fact(label)["rule"]
        fluent, relation = str(rule["pair_fluent"]), rule.get("relation")
        if rule["form"] == "chain":
            # a chain fact (stage d11a): a walk over the replayed pairs from the first to the
            # second, by the brute-force evaluator
            return self._at(scene, time).chain_holds(fluent, first, second)
        if relation is None:
            return None
        brute = self._at(scene, time)
        partners = brute.partners(fluent, first, rule.get("direction") != "backward")
        if rule["form"] == "partner_related_to":
            return any(brute.relation_holds(str(relation), z, second) for z in partners)
        if rule["form"] == "partners_related":
            others = brute.partners(fluent, second, True)
            return any(
                brute.relation_holds(str(relation), z1, z2) for z1 in partners for z2 in others
            )
        return None

    def able_now(self, form: dict[str, Any], scene: dict[str, Any]) -> bool:
        """Whether an able_now form is true of the scene: the binding was legal at the time
        point (positive) or was not (negative)."""
        time = int(form["time"].split(".")[1])
        predicate = form["predicate"]
        patient = predicate["patient"]["instance"] if "patient" in predicate else None
        legal_now = self.legal_at(
            scene, time, predicate["label"], form["subject"]["instance"], patient
        )
        return legal_now == form["polarity"]

    def legal(self, scene: dict[str, Any], label: str, agent: str, patient: str | None) -> bool:
        """Whether the binding was legal at some time point of the scene, for the event type or
        for some event type below the category."""
        binding = {"agent": agent, **({"patient": patient} if patient is not None else {})}
        return any(
            self.brute.legal(BruteEvent(event_type, binding), state, numeric, pairs)
            for event_type in self.leaves_below(label)
            for state, numeric, pairs in zip(
                self.states(scene), self.numerics(scene), self.pairs_at(scene), strict=True
            )
        )

    def matching(self, form: dict[str, Any], scene: dict[str, Any]) -> list[dict]:
        """The events of a scene, as ``scenes.jsonl`` holds it, that an event-level form could
        report: the same agent and patient, and an event type that the form's label names."""
        predicate = form["predicate"]
        label = predicate["label"]
        patient = predicate["patient"]["instance"] if "patient" in predicate else None
        return [
            event
            for step in scene["steps"]
            for event in step["events"]
            if event["agent"] == form["subject"]["instance"]
            and event.get("patient") == patient
            and label in self.names(event["type"])
        ]

    def event(self, form: dict[str, Any], scene: dict[str, Any]) -> bool:
        """Whether an event-level form that names no event is true of its scene: such an event
        is among the scene's events, whatever the aspect."""
        assert form["scene"] == scene["label"]
        return bool(self.matching(form, scene))

    def happened(self, form: dict[str, Any], scenes: list[dict[str, Any]]) -> bool:
        """Whether some event of the scenes has the form's event type, agent, and patient."""
        return any(self.matching(form, scene) for scene in scenes)

    # Causal statements -----------------------------------------------------------------------

    def entries(self, event_type: str, kind: str) -> list[dict[str, Any]]:
        """The effects (``effect``) or the precondition literals (``precondition``) of an event
        type, as ``definition.json`` records them. An effect with a ``condition`` key is left
        out (stage b1): it holds only when its condition held, so it makes no unconditional
        causal statement true. A numeric effect (an ``amount``) and a numeric threshold literal
        (a ``threshold``) are left out too (stage b2): no unconditional Boolean statement is
        about them. Since stage c5a the pair effects and the pair literals are entries: a pair
        effect is ``{"kind": "pair", "pair_fluent", "first", "second", "value"}`` and a pair
        literal has one of the kinds ``pair``, ``pair_same``, ``pair_some``, and
        ``pair_someof`` (the last the entry of no statement, WM.55)."""
        record = self.event_types[event_type]
        if kind == "effect":
            return [e for e in record["effects"] if not e.get("condition") and "amount" not in e]
        return [lit for lit in record["precondition"]["literals"] if "threshold" not in lit]

    def computed_pair(self, label: str) -> bool:
        """Whether a label is a computed fact of form 1 or 3 with two arguments, a relation,
        and an entity as its first argument (stage d9a): the facts a computed state or (stage
        d9b) a computed literal statement can be about."""
        symbol = self.symbols.get(label)
        if symbol is None or symbol["kind"] != "computed" or symbol["arity"] != 2:
            return False
        rule = symbol["rule"]
        if rule["form"] == "chain":
            return symbol["signature"][0] == ENTITY_SORT  # a chain fact (stage d11a)
        return (
            rule["form"] in ("partners_related", "partner_related_to")
            and rule.get("relation") is not None
            and symbol["signature"][0] == ENTITY_SORT
        )

    def computed_with(self, label: str) -> bool:
        """Whether a label is a form-2 computed fact (stage d11a, WM.213): ``SOME.PAIRFL.k.WITH.F``
        or ``SOMEOF.PAIRFL.k.WITH.F``, one argument, an entity."""
        symbol = self.symbols.get(label)
        if symbol is None or symbol["kind"] != "computed" or symbol["arity"] != 1:
            return False
        return symbol["rule"]["form"] == "partner_with" and symbol["signature"][0] == ENTITY_SORT

    def _pair_statement(self, fluent: str) -> tuple[str, str] | None:
        """The kind of pair literal that a causal statement's ``fluent`` names (stage c5a), and
        its pair fluent: ``PAIRFL.2`` is a ``pair``, ``SAME.PAIRFL.2`` a ``pair_same``, and
        ``SOME.PAIRFL.2`` a ``pair_some``; since stage d9b a computed fact's label
        (``VIA.PAIRFL.5.PLACERELATION.ADJACENT``) is a ``computed`` literal, with its own label
        as the second member. None for a Boolean or a numeric fluent."""
        if self.computed_pair(fluent):
            return "computed", fluent
        if self.computed_with(fluent):
            return "with", fluent  # a form-2 literal (stage d11a), with its own label
        for prefix, kind in (
            ("SAME.", "pair_same"),
            ("SOMEOF.", "pair_someof"),
            ("SOME.", "pair_some"),
            ("", "pair"),
        ):
            if fluent.startswith(prefix + "PAIRFL."):
                return kind, fluent[len(prefix) :]
        return None

    def _pair_entry_matches(
        self, entry: dict[str, Any], role: str, kind: str, pair_fluent: str, value: bool
    ) -> bool:
        """Whether a pair effect or a pair literal of ``definition.json`` is the entry of a
        statement about a role (stage c5a): the same kind, pair fluent, and value, and the
        role as its first argument; on a symmetric pair fluent, and for ``SAME``, either role,
        because the pair holds, and the partner is shared, both ways."""
        if kind == "computed":
            # a computed literal (stage d9b): the record's literal of the kinds partners, via,
            # viaof, and (stage d11a) chain names its fact; the role is its first argument, or
            # either on a fact declared symmetric
            if entry.get("fact") != pair_fluent or bool(entry["value"]) != value:
                return False
            if pair_fluent in self.symmetric:
                return role in (entry["first"], entry["second"])
            return entry["first"] == role
        if kind == "with":
            # a form-2 literal (stage d11a): the record's literal of the kind with names its
            # fact and its one role
            return (
                entry.get("kind") == "with"
                and entry.get("fact") == pair_fluent
                and entry.get("role") == role
                and bool(entry["value"]) == value
            )
        if entry.get("kind") != kind or entry.get("pair_fluent") != pair_fluent:
            return False
        if bool(entry["value"]) != value:
            return False
        if kind in ("pair_some", "pair_someof"):
            return entry["role"] == role
        # the declared symmetry (stage d1): the pair fluent's, or the SAME fact's own
        label = f"SAME.{pair_fluent}" if kind == "pair_same" else pair_fluent
        if label in self.symmetric:
            return role in (entry["first"], entry["second"])
        return entry["first"] == role

    def causal(self, form: dict[str, Any]) -> bool | None:
        """Whether a causal statement is true: every event type below its event type (itself,
        for an event type) has the entry: the Boolean effect or literal with the value, the
        numeric effect of the ``direction``'s sign (``raises``: ``+=``), under exactly the
        ``condition`` the form's subject records (none for an unconditional statement; a
        numeric condition literal with its ``cut`` matches the record's threshold literal at
        exactly that point, WM.35, and any other numeric threshold condition is no entry); or,
        since stage c5a, the pair effect or the pair literal that the statement's ``fluent``
        names (``PAIRFL.2``, ``SAME.PAIRFL.2``, ``SOME.PAIRFL.2``), compiled literals
        included. An effect under a pair condition is the entry of no statement (WM.59). None
        for a statement about a derived fluent, about a role the event type lacks, about the
        place of a place event type, or about a pair literal that its event type cannot have
        (a pair or ``SAME`` of a one-place event type, ``SAME`` or ``SOME`` as an effect, a
        location fluent between two entities)."""
        subject, predicate = form["subject"], form["predicate"]
        event_type, role = subject["event"], subject["role"]
        fluent, value = predicate["label"], predicate.get("value")
        direction = predicate.get("direction")
        condition = {self._literal_key(c) for c in subject.get("condition", ())}
        if form["quantifier"] != NEC_ALL or not form["polarity"]:
            return None
        record = self.event_types[event_type]
        if role not in record["roles"]:
            return None
        place = record["kind"] == "place_event_type"
        if place and role != "agent":
            return None
        pair = self._pair_statement(fluent)
        if pair is not None:
            kind, pair_fluent = pair
            if kind not in ("computed", "with") and pair_fluent not in self.pair_fluents:
                return None
            if direction is not None:
                return None
            if not isinstance(value, bool):
                return None
            location = pair_fluent in self.location_fluents
            one_role = kind in ("pair_some", "pair_someof", "with")
            ending = (
                kind != "with" and one_role and predicate["kind"] == "effect" and value is False
            )
            if kind != "pair" and predicate["kind"] != "precondition" and not ending:
                # the one effect on SOME is the automatic ending (stage d9b)
                return None
            if one_role and location:
                return None
            if not one_role and len(record["roles"]) < 2:
                return None
            if kind == "pair" and place != location:
                return None
            if kind == "pair_same" and place:
                return None
            if kind == "computed":
                # a computed literal (stage d9b): between the two participants, the second
                # a place exactly when the fact's second argument is one
                if self.signatures[fluent] != (ENTITY_SORT, PLACE_SORT if place else ENTITY_SORT):
                    return None
        elif fluent in self.numeric_fluents:
            if predicate["kind"] != "effect" or direction not in ("raises", "lowers"):
                return None
        elif fluent not in self.base_fluents or direction is not None:
            return None
        if condition and predicate["kind"] != "effect":
            return None
        for label in self.leaves_below(event_type):
            record = self.event_types[label]
            if predicate["kind"] == "precondition" and pair is not None:
                found = any(
                    self._pair_entry_matches(lit, role, pair[0], pair[1], value)
                    for lit in record["precondition"]["literals"]
                )
            elif pair is not None and pair[0] in ("pair_some", "pair_someof"):
                # the automatic ending (stage d9b): a compiled ending on the pair fluent, of
                # the role, that guarantees the statement after every event of the move
                found = any(
                    e.get("kind") == "ending"
                    and e["role"] == role
                    and pair[1] in self._ended_by(e["pair_fluent"])
                    and self._ending_guaranteed(record, e, pair[0], pair[1])
                    for e in record["effects"]
                )
            elif predicate["kind"] == "precondition":
                found = any(
                    "pair_fluent" not in lit
                    and lit["role"] == role
                    and lit["fluent"] == fluent
                    and "threshold" not in lit
                    and lit["value"] == value
                    for lit in record["precondition"]["literals"]
                )
            else:
                found = any(
                    self._effect_matches(e, role, fluent, value, direction, condition)
                    for e in record["effects"]
                )
            if not found:
                return False
        return True

    def _ended_by(self, pair_fluent: str) -> list[str]:
        """The pair fluents whose pairs an ending on ``pair_fluent`` ends (WM.115): the pair
        fluent, and every pair fluent included in it, directly or through other inclusions,
        read from the link symbols."""
        found = [pair_fluent]
        for fluent in found:
            for symbol in self.record["symbols"]:
                if (
                    symbol["kind"] == "link"
                    and symbol["link"] == "inclusion"
                    and symbol["second"] == fluent
                    and symbol["first"] not in found
                ):
                    found.append(symbol["first"])
        return found

    def _ending_guaranteed(
        self, record: dict[str, Any], effect: dict[str, Any], kind: str, pair_fluent: str
    ) -> bool:
        """Whether a move's compiled ending guarantees that the mover stands first in no pair
        (``pair_some``) or second in none (``pair_someof``) of the statement's pair fluent (the
        ending's, or one included in it) after every event (stage d9b): the ending's link is a
        scope (an inclusion in ``SAME`` on the location fluent, which the move breaks for
        every partner that stays), and the move carries no entity along; or it carries on the
        statement's pair fluent alone, and the statement is about the side opposite the
        carrier, where the mover's partner would be its own carrier, which could not have let
        it move."""
        link = self.symbols.get(effect.get("link") or "")
        if link is None or link.get("link") != "scope":
            return False
        carried = [e for e in record["effects"] if e.get("kind") == "carry"]
        if not carried:
            return True
        if len(carried) > 1 or carried[0]["pair_fluent"] != pair_fluent:
            return False
        carrier = self.symbols[pair_fluent]["carry"]["carrier"]
        return (carrier == "second") == (kind == "pair_some")

    def link(self, form: dict[str, Any]) -> bool | None:
        """Whether a link statement (stage d9b, WM.82) is true, from the link symbols of
        ``definition.json`` alone: a positive statement when a link of the kind inclusion or
        scope has the subject's pair fluent as its first symbol and the predicate's as its
        second, or when a chain of such links leads from the first to the second; a negative
        one when an exclusion has the two as its symbols, either way round, or excludes a
        symbol that includes one of them (whatever is included in an excluded pair fluent is
        excluded too). None for a subject that is not a pair fluent between entities, or over
        the pairs' second arguments, or for a predicate that no link could relate."""
        subject, predicate = form["subject"], form["predicate"]
        first, second = subject.get("pair"), predicate["label"]
        if form["quantifier"] != NEC_ALL or subject.get("role") != "first":
            return None
        if first not in self.pair_fluents or first in self.location_fluents or first == second:
            return None
        if not self._link_symbol(second):
            return None
        if second in self._reachable_by_inclusion(first):
            return bool(form["polarity"])
        for symbol in self.record["symbols"]:
            if symbol["kind"] == "link" and symbol["link"] == "exclusion":
                a = {symbol["first"], *self._ended_by(symbol["first"])}
                b = {symbol["second"], *self._ended_by(symbol["second"])}
                if (first in a and second in b) or (first in b and second in a):
                    return not form["polarity"]
        return False

    def _reachable_by_inclusion(self, pair_fluent: str) -> set[str]:
        """The symbols that chains of inclusions and scopes lead to from a pair fluent."""
        found: set[str] = set()
        queue = [pair_fluent]
        while queue:
            current = queue.pop()
            for symbol in self.record["symbols"]:
                if (
                    symbol["kind"] == "link"
                    and symbol["link"] != "exclusion"
                    and symbol["first"] == current
                    and symbol["second"] not in found
                ):
                    found.add(symbol["second"])
                    queue.append(symbol["second"])
        return found

    def _link_symbol(self, label: str) -> bool:
        """Whether a label is a symbol a link can relate (stage d9b): a pair fluent between
        entities, ``SAME`` on a location fluent, or a computed fact of form 1 or 3 between
        entities."""
        if label in self.pair_fluents:
            return label not in self.location_fluents
        if label.startswith("SAME."):
            return label[len("SAME.") :] in self.location_fluents
        return self.computed_pair(label) and tuple(self.signatures[label]) == (
            ENTITY_SORT,
            ENTITY_SORT,
        )

    def link_observed(self, form: dict[str, Any], scenes: list[dict[str, Any]]) -> bool:
        """The ``observed`` mark of a false link item (stage d9b): for each pair ``(x, y)`` of
        the subject's pair fluent at every time point of the scenes, the predicate's symbol
        held of ``(x, y)`` (a positive statement) or did not (an exclusion), and at least one
        time point held a pair of the pair fluent."""
        subject, predicate = form["subject"], form["predicate"]
        first, second = subject["pair"], predicate["label"]
        pair = self._pair_statement(second)
        assert pair is not None
        seen = False
        for scene in scenes:
            for time, pairs in enumerate(self.pairs_at(scene), start=1):
                for x, y in pairs[first]:
                    seen = True
                    if pair[0] == "computed":
                        held = self.computed_holds(scene, time, second, x, y)
                    else:
                        held = self._pair_literal_held(scene, time, pair, x, y)
                    if held != form["polarity"]:
                        return False
        return seen

    def profile(self, form: dict[str, Any]) -> bool | None:
        """Whether a profile statement (stage c5a) is true: the pair fluent's symmetry, as
        ``definition.json`` records it in its symbol, is the statement's form. None for a
        statement that is not about one pair fluent between entities, or has no form."""
        subject, predicate = form["subject"], form["predicate"]
        label = predicate["label"]
        if form["quantifier"] != NEC_ALL or not form["polarity"]:
            return None
        if predicate.get("form") in ("partners", "backward_partners"):
            return self._counted_profile(form)
        if subject.get("pair") != label or predicate.get("form") not in (
            "symmetric",
            "asymmetric",
        ):
            return None
        chain = self.symbols.get(label, {}).get("rule", {}).get("form") == "chain"
        if not chain and (label not in self.pair_fluents or label in self.location_fluents):
            return None  # a pair fluent between entities, or (stage d11a) a chain fact
        (symbol,) = [s for s in self.record["symbols"] if s["label"] == label]
        return symbol["symmetry"] == predicate["form"]

    def partner_bound(self, label: str, form: str) -> tuple[str, int] | None:
        """The bound on an individual's partners that a pair fluent's declared profile
        guarantees (stage d8b, WM.90), as an operator and a number: as the first argument
        (``partners``), exactly one for a total pair fluent and at most one for a functional
        one; as the second (``backward_partners``), at most one for a backward functional pair
        fluent, and for a symmetric functional one, whose pairs hold both ways. None when the
        profile guarantees nothing."""
        symbol = self.symbols[label]
        if form == "partners":
            if symbol.get("total"):
                return "==", 1
            if symbol.get("functional"):
                return "<=", 1
            return None
        if symbol.get("backward_functional") or (
            label in self.symmetric and symbol.get("functional")
        ):
            return "<=", 1
        return None

    @staticmethod
    def count_holds(operator: str, number: int, n: int) -> bool:
        return {"==": n == number, ">=": n >= number, "<=": n <= number}[operator]

    def _counted_profile(self, form: dict[str, Any]) -> bool | None:
        """Whether a one-partner profile statement (stage d8b, WM.90) is true: every count of
        partners that the declared profile allows satisfies the statement's count. None for a
        statement about anything but every thing's partners in one pair fluent."""
        subject, predicate = form["subject"], form["predicate"]
        label = predicate["label"]
        if subject.get("category") != THING or subject.get("restriction") or subject.get("clauses"):
            return None
        if label not in self.pair_fluents or "count" not in predicate:
            return None
        if predicate["form"] == "backward_partners" and (
            label in self.location_fluents or label in self.symmetric
        ):
            return None
        bound = self.partner_bound(label, predicate["form"])
        if bound is None:
            return False
        operator, number = predicate["count"]["operator"], int(predicate["count"]["number"])
        said = {"exact": "==", "at_least": ">=", "at_most": "<="}[operator]
        allowed = [n for n in range(0, bound[1] + 1) if self.count_holds(bound[0], bound[1], n)]
        return all(self.count_holds(said, number, n) for n in allowed)

    def profile_held(self, form: dict[str, Any], scenes: list[dict[str, Any]]) -> bool:
        """Whether a profile statement held of every pair at every time point of the scenes,
        by the replayed pairs (stage c5a): for each pair ``(y, x)`` of the pair fluent, the
        pair ``(x, y)`` held too (the symmetric form) or did not (the asymmetric form)."""
        label = form["predicate"]["label"]
        predicate = form["predicate"]
        if "count" in predicate:
            # a one-partner statement (stage d8b): every entity's partners, as the first or the
            # second argument, satisfy the count at every time point
            operator, number = predicate["count"]["operator"], int(predicate["count"]["number"])
            said = {"exact": "==", "at_least": ">=", "at_most": "<="}[operator]
            position = 1 if predicate["form"] == "backward_partners" else 0
            for scene in scenes:
                for pairs in self.pairs_at(scene):
                    counts = {entity: 0 for entity in self.labels}
                    for pair in pairs[label]:
                        counts[pair[position]] = counts.get(pair[position], 0) + 1
                    if not all(self.count_holds(said, number, n) for n in counts.values()):
                        return False
            return True
        symmetric = predicate["form"] == "symmetric"
        for scene in scenes:
            for time, pairs in enumerate(self.pairs_at(scene), start=1):
                held = self._profile_pairs(scene, time, pairs, label)
                for first, second in held:
                    if ((second, first) in held) != symmetric:
                        return False
        return True

    def _profile_pairs(
        self, scene: dict[str, Any], time: int, pairs: dict[str, Any], label: str
    ) -> set[tuple[str, str]]:
        """The pairs a profile statement is about at a time point: the pair fluent's, or, for a
        chain fact (stage d11a), the pairs of the closure, found by walks over the pair set."""
        rule = self.symbols.get(label, {}).get("rule")
        if rule is None or rule.get("form") != "chain":
            return set(pairs[label])
        fluent = str(rule["pair_fluent"])
        brute = self._at(scene, time)
        starts = {a for a, _ in pairs[fluent]}
        return {
            (a, b)
            for a in starts
            for b in self.labels
            if a != b and brute.chain_holds(fluent, a, b)
        }

    def _literal_key(self, literal: dict[str, Any]) -> tuple:
        """What a form's condition literal says, in the record's terms: a Boolean literal as
        ``(role, symbol, value)``, a numeric pole with its ``cut`` (WM.35) as ``(role, fluent,
        operator, threshold)`` with ``>`` for the high pole and ``<=`` for the low one and the
        threshold the point of the range at the cut. A numeric pole without a cut, or a negated
        one, matches nothing."""
        label = literal["label"]
        if not label.startswith("NUMFL."):
            return (literal["role"], label, bool(literal["value"]))
        fluent, side = label.rsplit(".", 1)
        if "cut" not in literal or not literal["value"]:
            return (literal["role"], label, None)
        low, high = self.ranges[fluent]
        point = low + float(literal["cut"]) * (high - low)
        return (literal["role"], fluent, ">" if side == "HIGH" else "<=", point)

    @staticmethod
    def _record_literal_key(literal: dict[str, Any]) -> tuple:
        """What a record's condition literal says, in the same terms."""
        if literal["kind"] == "numeric":
            return (literal["role"], literal["symbol"], literal["operator"], literal["threshold"])
        return (literal["role"], literal["symbol"], bool(literal["value"]))

    def _effect_matches(
        self,
        effect: dict[str, Any],
        role: str,
        fluent: str,
        value: bool | None,
        direction: str | None,
        condition: set[tuple],
    ) -> bool:
        if effect.get("kind") in ("ending", "carry"):
            return False  # a compiled ending or carry effect (stage d3) makes no statement
        literals = (effect.get("condition") or {}).get("literals", [])
        if any(lit["kind"] not in ("feature", "fluent", "numeric") for lit in literals):
            # a pair literal (WM.59) or a computed literal (stage d7, nothing new is said) in
            # the condition makes no statement
            return False
        if effect.get("kind") == "pair":
            # a pair effect (stage c5a): the entry of a statement about its pair fluent
            pair = self._pair_statement(fluent)
            if pair is None or pair[0] != "pair" or direction is not None:
                return False
            if not self._pair_entry_matches(effect, role, "pair", pair[1], bool(value)):
                return False
            return {self._record_literal_key(lit) for lit in literals} == condition
        if effect["role"] != role or effect["fluent"] != fluent:
            return False
        if "amount" in effect:
            if direction is None or (effect["operator"] == "+=") != (direction == "raises"):
                return False
        elif direction is not None or effect["value"] != value:
            return False
        return {self._record_literal_key(lit) for lit in literals} == condition

    def condition_held(self, scene: dict[str, Any], event: dict[str, Any], condition) -> bool:
        """Whether a conditional statement's condition held of an event's participants at the
        event's time point (``step``)."""
        for literal in condition:
            entity = event.get(literal["role"])
            if entity is None:
                return False
            if literal["label"].startswith("BOOLFL."):
                held = self.fluent_at(scene, event["step"], entity, literal["label"])
            elif literal["label"].startswith("NUMFL."):
                # a numeric pole at the form's cut (WM.35)
                held = self.pole_at(
                    scene, event["step"], entity, literal["label"], float(literal["cut"])
                )
            else:
                held = bool(self.column[literal["label"]][self.row[entity]] == 1)
            if held != bool(literal["value"]):
                return False
        return True

    def observed(self, form: dict[str, Any], scenes: list[dict[str, Any]]) -> bool:
        """Whether a causal statement held of every event of its type in the scenes, and at
        least one occurred: the participant in its role had the fluent's value at the time
        point after the event's step (an effect) or at the event's time point (a
        precondition)."""
        subject, predicate = form["subject"], form["predicate"]
        below = set(self.leaves_below(subject["event"]))
        offset = 1 if predicate["kind"] == "effect" else 0
        condition = subject.get("condition", ())
        direction = predicate.get("direction")
        seen = False
        for scene in scenes:
            for step in scene["steps"]:
                for event in step["events"]:
                    if event["type"] not in below:
                        continue
                    entity = event.get(subject["role"])
                    if entity is None:
                        continue
                    if not self.condition_held(scene, {**event, "step": step["step"]}, condition):
                        continue
                    seen = True
                    if direction is not None:
                        recorded = any(
                            "pair" not in c
                            and c["entity"] == entity
                            and c["fluent"] == predicate["label"]
                            and "from" in c
                            and ((float(c["to"]) > float(c["from"])) == (direction == "raises"))
                            for c in event["changes"]
                        )
                        if not recorded:
                            return False
                        continue
                    pair = self._pair_statement(predicate["label"])
                    if pair is not None:
                        # a pair literal (stage c5b), from the replayed pairs: the pair or
                        # SAME between the participant in the role and the other one (the
                        # place, for a place event), or SOME of the participant; a computed
                        # literal (stage d9b) from the fact's rule over the replayed pairs
                        other = event.get("patient" if subject["role"] == "agent" else "agent")
                        if pair[0] == "computed":
                            held = self.computed_holds(
                                scene, step["step"] + offset, pair[1], entity, other
                            )
                        else:
                            held = self._pair_literal_held(
                                scene, step["step"] + offset, pair, entity, other
                            )
                        if held != predicate["value"]:
                            return False
                        continue
                    value = self.fluent_at(scene, step["step"] + offset, entity, predicate["label"])
                    if value != predicate["value"]:
                        return False
        return seen

    def _pair_literal_held(
        self,
        scene: dict[str, Any],
        time: int,
        pair: tuple[str, str],
        first: str,
        second: str | None,
    ) -> bool:
        """Whether a pair literal held at ``TIME.<time>`` (stage c5b), from the pair sets the
        oracle replays: a pair by membership, counting both directions of a symmetric pair
        fluent as the replay writes them; ``SAME`` when the two have a partner in common; and
        ``SOME`` when the first stands first in some pair."""
        kind, fluent = pair
        if kind == "with":
            # a form-2 literal (stage d11a): some partner of the role's individual, in its row
            # or its column by the fact's direction, has the fact's feature
            return self._at(scene, time).computed_literal(
                {"kind": "with", "fact": fluent}, {}, first
            )
        if kind == "computed":
            return second is not None and bool(
                self.computed_holds(scene, time, fluent, first, second)
            )
        held = self.pairs_at(scene, time)[fluent]
        if kind == "pair_some":
            return any(a == first for a, _ in held)
        if kind == "pair_someof":
            return any(b == first for _, b in held)  # the role stands second (stage d8b)
        if second is None:
            return False
        if kind == "pair_same":
            partners = {b for a, b in held if a == first}
            return any(a == second and b in partners for a, b in held)
        return (first, second) in held

    def profile_observed(self, form: dict[str, Any], scenes: list[dict[str, Any]]) -> bool:
        """The ``observed`` mark of a false profile item (stage c5b): the form held of every
        pair at every time point of the scenes (:meth:`profile_held`), and at least one time
        point of one scene held a pair of the pair fluent."""
        label = form["predicate"]["label"]
        seen = any(
            self._profile_pairs(scene, time, pairs, label)
            for scene in scenes
            for time, pairs in enumerate(self.pairs_at(scene), start=1)
        )
        return seen and self.profile_held(form, scenes)

    # Truth -----------------------------------------------------------------------------------

    def truth(self, form: dict[str, Any], scene: dict[str, Any] | None = None) -> bool | None:
        if form["level"] == "class" and form["predicate"]["kind"] == "profile":
            return self.profile(form)
        if form["level"] == "class" and form["predicate"]["kind"] == "link":
            return self.link(form)
        if form["level"] == "class" and "head" in form["subject"]:
            return self.causal(form)
        if form["level"] == "class":
            if form["predicate"]["kind"] in ("comparison", "comparative"):
                return self._class_comparison(form)
            return self._class(form)
        if form["level"] in ("state", "change", "able_now"):
            assert scene is not None and scene["label"] == form["scene"]
            judge = {"state": self.state, "change": self.change, "able_now": self.able_now}
            return judge[form["level"]](form, scene)
        return self._instance(form)

    def _counts(self, form: dict[str, Any]) -> tuple[int, int]:
        """How many members of the subject set (or pairs) satisfy the predicate, and how many
        there are."""
        predicate = form["predicate"]
        z = form.get("z")
        members = self.subject_set(form["subject"], z)
        kind = predicate["kind"]
        if kind == "event_type2":
            patients = self.subject_set(predicate["patient"], z)
            block = self.matrix(predicate["label"])[np.ix_(members, patients)]
            return int(block.sum()), int(
                members.sum() * patients.sum() - (members & patients).sum()
            )
        if kind == "place_event_type":
            # a relation fact about a place event type (stage c5b): the bindings of a member
            # of the subject category and a place of the patient category
            patients = self.subject_set(predicate["patient"], z)
            block = self.place_matrix(predicate["label"])[np.ix_(members, patients)]
            return int(block.sum()), int(members.sum() * patients.sum())
        if kind == "place_relation":
            # the adjacency of two categories of places (stage d9b, WM.83): the pairs of
            # distinct places, a member of each category, from the places' coordinates
            patients = self.subject_set(predicate["patient"], z)
            count = sum(
                self.brute.relation_holds(predicate["label"], a, b)
                for a in np.array(self.place_labels)[members]
                for b in np.array(self.place_labels)[patients]
                if a != b
            )
            return int(count), int(members.sum() * patients.sum() - (members & patients).sum())
        if self.is_place_category(form["subject"]["category"]):
            if kind == "patient_capacity":
                column = self.place_capacity[predicate["label"]]
            else:
                column = self.place_column(predicate["label"])
            return int(column[members].sum()), int(members.sum())
        if kind == COUNT:
            # a count fact (stage d10a): the members with exactly the number of parts
            number = int(predicate["count"]["number"])
            column = self.column[predicate["label"]][members] == number
            return int(column.sum()), int(members.sum())
        return int(self.gated_column(predicate["label"])[members].sum()), int(members.sum())

    def _sorts_agree(self, form: dict[str, Any]) -> bool:
        """Whether a class-level form says a predicate of the kind of thing its subject is
        (stage c5b): a place feature, place capacity, place pole, place scalar, or category of
        places of a category of places, and none of them of a category of entities; the
        patient of a place event type is a category of places, and of a two-place event type a
        category of entities; a category of places is the agent of nothing."""
        subject, predicate = form["subject"], form["predicate"]
        kind, label = predicate["kind"], predicate["label"]
        subject_sort = self.class_sort(subject["category"])
        if kind in ("event_type1", "event_type2", "place_event_type"):
            # the roles by the event type's signature (stage d1)
            signature = self.signatures[label]
            if subject_sort != signature[0]:
                return False
            if len(signature) == 1:
                return True
            return self.class_sort(predicate["patient"]["category"]) == signature[1]
        if kind == "place_relation":
            # the adjacency of two categories of places (stage d9b): the relation is said of
            # places, and is no category of any sort
            patient = predicate["patient"]["category"]
            return subject_sort == PLACE_SORT and self.is_place_category(patient)
        said_of = self.sort_said_of(label)
        if kind == "comparative":
            return subject_sort == said_of == self.class_sort(predicate["patient"]["category"])
        return subject_sort == said_of

    def _class_comparison(self, form: dict[str, Any]) -> bool | None:
        """A class-level comparison (a pole of the category's mean against its comparison class,
        an ancestor or ``ENTITY``, at the form's ``z``) or comparative (the category's mean
        against another category's, strictly), from the scalar columns alone."""
        subject, predicate = form["subject"], form["predicate"]
        quantifier, polarity, kind = form["quantifier"], form["polarity"], predicate["kind"]
        category = subject["category"]
        if quantifier is not None or category in GENERIC_NOUNS:
            return None
        if subject["restriction"] or subject.get("clauses"):
            return None  # a statement about the category, not about a restricted set
        if not self._sorts_agree(form):
            return None
        place = self.is_place_category(category)
        members = self.subject_set(subject)
        if kind == "comparison":
            scalar, side = predicate["label"].rsplit(".", 1)
            comparison = predicate["class"]
            top = self.sorts[self.class_sort(category)].comparison_root
            if comparison != top and comparison not in self.ancestors(category):
                return None
            z = form.get("z", self.z)  # a form without a recorded z is judged at the oracle's
            values = (self.place_column(scalar) if place else self.column[scalar]).astype(float)
            rows = self.below(comparison)
            mean, sd = values[rows].mean(), values[rows].std()
            value = values[members].mean()
            if sd == 0:
                has_pole = False
            elif side == "HIGH":
                has_pole = value >= mean + z * sd
            else:
                has_pole = value <= mean - z * sd
            return bool(has_pole) == polarity
        other = predicate["patient"]
        if not polarity or "clauses" in other or other["restriction"]:
            return None
        if other["category"] in (THING, category):
            return None
        values = (
            self.place_column(predicate["label"]) if place else self.column[predicate["label"]]
        ).astype(float)
        first, second = values[members].mean(), values[self.subject_set(other)].mean()
        if self._low_word(predicate):
            first, second = second, first  # "smaller than": the sentence's object is the greater
        return bool(first > second)

    @staticmethod
    def _low_word(predicate: dict[str, Any]) -> bool:
        """Whether a comparative's form says the sentence used the low pole's word, so that its
        subject is the lesser argument (the form holds the sentence's subject and object)."""
        return str(predicate.get("word", "")).endswith(".LOW")

    def _class(self, form: dict[str, Any]) -> bool | None:
        subject, predicate = form["subject"], form["predicate"]
        quantifier, polarity, kind = form["quantifier"], form["polarity"], predicate["kind"]
        category = subject["category"]
        if not self._restriction_valid(subject):
            return None
        if quantifier not in (NEC_ALL, ALL, MOST, SOME, NO, NEC_NO):
            return None
        if quantifier in (NEC_ALL, ALL, NO, NEC_NO) and not polarity:
            return None
        if not self._restriction_valid(subject):
            return None
        if quantifier in (NEC_ALL, NEC_NO):
            if kind not in (
                "property",
                "part",
                "event_type1",
                "member",
                PART_PROPERTY,
                COUNT,
            ) or subject.get("clauses"):
                return None
        if category != THING and not self._sorts_agree(form):
            return None
        members = self.subject_set(subject, form.get("z"))
        if not members.any():
            return None
        if kind in (PART_PROPERTY, COUNT):
            # a part property or a count (stage d10) presupposes the part: fixed present for
            # the term, or present in every member of a term with a relative clause; a count
            # is stated positively
            label = predicate["label"]
            part = self.gate[label] if kind == PART_PROPERTY else self.count_part[label]
            if self.is_place_category(category):
                return None
            if subject.get("clauses"):
                if not self.column[part][members].all():
                    return None
            elif self.fixed(subject, part) != 1:
                return None
            if kind == COUNT and not polarity:
                return None
            if kind == COUNT:
                number = int(predicate["count"]["number"])
                column = (self.column[label][members] == number).astype(int)
                count, total = int(column.sum()), int(members.sum())
                asserted = count
                if quantifier == NEC_ALL:
                    return self.fixed_count(subject, label, number) == 1
                if quantifier == NEC_NO:
                    return self.fixed_count(subject, label, number) == 0
                if quantifier == ALL:
                    return count == total
                if quantifier == NO:
                    return count == 0
                if quantifier == MOST:
                    return asserted > total / 2
                return asserted > 0
        if kind == "member":
            other = predicate["label"]
            if quantifier in (MOST, SOME) or category in (THING, other):
                return None
            if quantifier in (NO, NEC_NO):
                return other not in self.ancestors(category) and category not in self.ancestors(
                    other
                )
            return other in self.ancestors(category)
        count, total = self._counts(form)
        if total == 0:
            return None
        asserted = count if polarity else total - count
        if quantifier == NEC_ALL:
            return self.fixed(subject, predicate["label"]) == 1
        if quantifier == NEC_NO:
            return self.fixed(subject, predicate["label"]) == 0
        if quantifier == ALL:
            return count == total
        if quantifier == NO:
            return count == 0
        if quantifier == MOST:
            return asserted > total / 2
        return asserted > 0

    def place_path(self, place: str) -> list[str]:
        """The categories of places a place is below, from its label (``PLACE.1.2.1`` is below
        ``PLACECATEGORY.1.2`` and ``PLACECATEGORY.1``), independently of the world's tables; the
        prefix is the place sort's declared category prefix (stage d1)."""
        numbers = place.split(".")[1:-1]
        prefix = self.sorts[PLACE_SORT].category_prefix
        return [f"{prefix}." + ".".join(numbers[: k + 1]) for k in range(len(numbers))]

    def place_column(self, label: str) -> np.ndarray:
        """A place feature's or a place scalar's values over the places, from ``places.csv`` and
        the brute-force evaluator for a determined place feature."""
        if label in self.place_rows[0]:
            return np.array([row[label] for row in self.place_rows])
        return np.array(
            [self.brute.feature(label, place) for place in self.place_labels], dtype=np.int64
        )

    def _place(self, form: dict[str, Any]) -> bool | None:
        """An instance-level form about a place (stage c4c, Jon's ruling 3 of WM.73): a place
        property or part, membership in a category of places, a place pole against a category of
        places (or ``EVERYPLACE``) at the form's ``z``, or a comparative with another place on a
        place scalar, from the places' table alone."""
        subject, predicate = form["subject"]["instance"], form["predicate"]
        kind = predicate["kind"]
        row = self.place_labels.index(subject)
        path = self.place_path(subject)
        if kind in ("property", "part"):
            value = self.place_column(predicate["label"])[row] == 1
        elif kind == "member":
            value = predicate["label"] in path
        elif kind == "comparison":
            comparison = predicate["class"]
            root = self.sorts[PLACE_SORT].comparison_root  # EVERYPLACE, by the sorts (d1)
            if comparison != root and comparison not in path:
                return None
            scalar, side = predicate["label"].rsplit(".", 1)
            values = self.place_column(scalar).astype(float)
            rows = np.array(
                [comparison == root or comparison in self.place_path(q) for q in self.place_labels]
            )
            mean, sd = values[rows].mean(), values[rows].std()
            z = form.get("z", self.z)
            if sd == 0:
                value = False
            elif side == "HIGH":
                value = values[row] >= mean + z * sd
            else:
                value = values[row] <= mean - z * sd
        elif kind == "comparative":
            other = predicate["patient"]["instance"]
            if other == subject or not form["polarity"] or not self.is_place(other):
                return None
            values = self.place_column(predicate["label"]).astype(float)
            first, second = values[row], values[self.place_labels.index(other)]
            if self._low_word(predicate):
                first, second = second, first
            return bool(first > second)
        elif kind == "place_relation":
            # a neighbor (stage d9a): the adjacency relation from the places' coordinates and
            # the space block's distance, by the brute-force evaluator
            other = predicate["patient"]["instance"]
            if other == subject or not self.is_place(other):
                return None
            value = self.brute.relation_holds(predicate["label"], subject, other)
        else:
            return None
        return bool(value) == form["polarity"]

    def _instance(self, form: dict[str, Any]) -> bool | None:
        subject, predicate = form["subject"]["instance"], form["predicate"]
        if self.is_place(subject):
            return self._place(form)
        row, kind = self.row[subject], predicate["kind"]
        path = self.path[subject]
        if kind in ("property", "part", "event_type1", "patient_capacity"):
            value = self.column[predicate["label"]][row] == 1
        elif kind == PART_PROPERTY:
            # a part property (stage d10) presupposes the part
            label = predicate["label"]
            if self.column[self.gate[label]][row] != 1:
                return None
            value = self.gated_column(label)[row] == 1
        elif kind == COUNT:
            # a count (stage d10): the exact number, said positively of an entity with the part
            if not form["polarity"]:
                return None
            number = int(self.column[predicate["label"]][row])
            if number == 0:
                return None
            value = number == int(predicate["count"]["number"])
        elif kind == "member":
            value = predicate["label"] in path
        elif kind == "comparison":
            if predicate["class"] not in path:
                return None
            rows = self.below(predicate["class"])
            value = self.pole(predicate["label"], rows, form.get("z", self.z))[row]

        elif kind == "comparative":
            other = predicate["patient"]["instance"]
            if other == subject or not form["polarity"]:
                return None
            values = self.column[predicate["label"]].astype(float)
            first, second = values[row], values[self.row[other]]
            if self._low_word(predicate):
                first, second = second, first
            return bool(first > second)

        else:
            patient = predicate["patient"]["instance"]
            if patient == subject:
                return None
            value = self.matrix(predicate["label"])[row, self.row[patient]]
        return bool(value) == form["polarity"]


def _count_filters(literal: str) -> list[tuple[str, int, int]] | None:
    """A counted literal of a restriction as filters on "the count is at least k" (stage d10):
    ``COUNT.PART.3 == 2`` is at least 2 and not at least 3, ``>= 2`` at least 2, ``<= 1`` not at
    least 2; None for a feature literal."""
    match = _COUNTED_LITERAL.match(literal)
    if match is None:
        return None
    count, symbol, number = match.group(1), match.group(2), int(match.group(3))
    if symbol == "==":
        return [(count, number, 1), (count, number + 1, 0)]
    if symbol == ">=":
        return [(count, number, 1)]
    return [(count, number + 1, 0)]
