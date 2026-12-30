"""The statistics of a corpus: ``stats.yaml``.

The statistics describe the documents, never the test items, apart from the block ``test_sets``.
They hold:

- ``documents``: for each document type, the number of documents, and their achieved length
  beside their drawn length. A document can be shorter than its drawn length: a narrative ends
  when its events run out, and an encyclopedic document when it has nothing more to say;
- ``sentences``: counts by proposition level and by what a sentence does in its document, the
  share of negative sentences, the share of progressive reports among the event sentences, the
  lengths, and the depths of the relative clauses;
- ``states``: the initial-state, result, and blocked sentences of the narratives, the share of
  event sentences followed by a result sentence, the share of blocked sentences that are
  negative, and (stage b3b) the numeric state and numeric change sentences among them;
- ``causal``: the causal statements of the feature documents, by kind (effect and
  precondition), and (stage b3b) the ``raises``, ``lowers``, and conditional statements among
  them, with the conditional effects of the world that make no statement, by reason;
- ``comparisons`` (stage b3a): the sentences whose main clause is a comparison (a scalar pole)
  or a comparative, by level, the pole adjectives used as modifiers of mentions and as
  restrictions of class-level subjects, and (stage b3b) the numeric comparatives at a time
  point;
- ``quantifiers``: the quantifier mix of the class-level sentences, by the quantifier of each
  fact (the strongest true one the language can state, which ``quantifiers.weights``
  reweights), and how many are said with a bare plural;
- ``tokens``: the number of tokens, by part of speech, and ``lexeme_frequencies``;
- ``ambiguity``: how often sentences are ambiguous, by their readings;
- ``mentions``: the mentions of instances, and how many definite mentions could not be told
  apart;
- ``scenes`` (the histories: steps, events, changes, quiescence), ``propositions``,
  ``lexicon`` (with the event types that get no word), ``rule_statements`` (with the rule
  terms that were skipped, and why, and since stage d8a the place taxonomy's under
  ``places``), and ``vacuous`` (stage d8a, WM.92: the setting, and the propositions left out
  because their truth follows from the reachability analysis alone, by kind);
- ``places`` (stage c5b): the class-level sentences about categories of places, by the kind
  of their predicate, and the relation facts about place event types; ``documents.by_topic``
  counts the encyclopedic documents by the kind of their topic, with those about places and
  about pair fluents; and ``documents.entity_category_relation_facts`` (Jon's ruling 1 of
  WM.76) counts the relation facts of the documents about categories of entities by kind, a
  two-place event type or a place event type, with the share of the place facts;
- ``cooccurrence``: the co-occurrence check;
- ``test_sets``: for each test set, the number of pairs, the share of its true items whose
  logical form appears in a document, and, for a state set, the share of its items marked
  ``changed`` and the counts of pairs by which item changed.

**The co-occurrence check.** Over the unordered pairs of leaves, we correlate within-document
co-occurrence with thematic relatedness and with taxonomic similarity, separately for each
document type. A pair's co-occurrence is the number of documents in which both leaves occur. A
leaf occurs in a document in one of two ways, and both are reported:

- ``words``: the leaf's own noun appears in the document;
- ``referents``: a noun phrase of the document refers to an instance of the leaf, whatever its
  noun ("the bird", "it"), or to the leaf category itself.

The correlations are Pearson's and Spearman's. The check confirms that the document mix works as
a lever: situational documents should correlate more with thematic relatedness than encyclopedic
documents do, and less with taxonomic similarity.

**Separating the two signals.** Thematic relatedness and taxonomic similarity are themselves
correlated in a world, so a correlation with one carries some of the other. The check therefore
also reports:

- ``world``: the correlation between thematic relatedness and taxonomic similarity over the
  pairs of leaves, in the world itself;
- ``partial``, for each group of documents and each measure: the correlation of co-occurrence
  with thematic relatedness controlling for taxonomic similarity, and the reverse.

A partial correlation is computed from the three pairwise correlations, over the pairs with a
defined taxonomic similarity. Spearman's partial correlation is the same formula on the ranks.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from typing import Any

import numpy as np
import polars as pl

from semantic_world.corpus.config import DOCUMENT_TYPES
from semantic_world.corpus.grammar import BACKWARD, INSTANCE_NP
from semantic_world.corpus.histories import time_index
from semantic_world.corpus.planner import (
    BLOCKED,
    CAUSAL,
    COMPARATIVE_SECTION,
    COMPARATIVE_STRENGTH,
    EVENT_SECTION,
    INITIAL_STATE,
    LINK_SECTION,
    PARTICIPANTS,
    PLACE_COMPARATIVE,
    PLACE_DESCRIPTION,
    PLACES,
    POLE,
    PROFILE_SECTION,
    RESULT,
    Document,
    Planner,
    reading_counts,
)
from semantic_world.corpus.propositions import (
    ABLE_NOW,
    ALL_PROFILE_FORMS,
    ARRANGEMENT,
    AT_LEAST,
    AT_MOST,
    BLOCKING_REASONS,
    CAN,
    CHANGE,
    CLASS,
    COMPARATIVE,
    COMPARISON,
    COMPUTED_STATE,
    EFFECT,
    EVENT,
    EXACT,
    HAS,
    INSTANCE,
    IS,
    LEVELS,
    LOWERS,
    MEMBER,
    NEC_QUANTIFIERS,
    PAIR_STATE,
    PART_KINDS,
    PART_PROPERTY_KIND,
    PLACE_EVENT,
    PLACE_RELATION,
    PRECONDITION,
    PROGRESSIVE,
    PROJECTION,
    QUANTIFIERS,
    RAISES,
    STATE,
    VERB,
    CategoryTerm,
    EventTerm,
    is_chain_label,
    is_computed_pair_label,
    is_pair_label,
    is_same_label,
    is_some_label,
    is_someof_label,
    is_with_label,
    pole_dimension,
)
from semantic_world.corpus.realize import token_parts
from semantic_world.corpus.testsets import ItemSet, stated_combinations
from semantic_world.corpus.world import is_part_property, part_and_property, part_of_count

ENCYCLOPEDIC = "encyclopedic"
NARRATIVE = "narrative"
EVERY = "all"
GROUPS = {
    **{kind: (kind,) for kind in DOCUMENT_TYPES},
    ENCYCLOPEDIC: DOCUMENT_TYPES[:2],
    NARRATIVE: DOCUMENT_TYPES[2:],
    EVERY: DOCUMENT_TYPES,
}
"""The groups of documents that the co-occurrence check reports: each document type, the two
encyclopedic types together, the two narrative types together, and every document."""
WORDS = "words"
REFERENTS = "referents"
MEASURES = (WORDS, REFERENTS)


def _number(value: float) -> float:
    """A real number as it is written to the output files: 6 decimal places."""
    return round(float(value), 6)


def _share(count: int, total: int) -> float | None:
    return _number(count / total) if total else None


def _summary(values: Sequence[int]) -> dict[str, Any]:
    if not values:
        return {"mean": None, "min": None, "max": None}
    return {"mean": _number(np.mean(values)), "min": int(min(values)), "max": int(max(values))}


def _histogram(values: Sequence[int]) -> dict[int, int]:
    return {int(value): count for value, count in sorted(Counter(values).items())}


# ---------------------------------------------------------------------------------------------
# Co-occurrence
# ---------------------------------------------------------------------------------------------


def correlation(x: np.ndarray, y: np.ndarray) -> dict[str, float | None]:
    """Pearson's and Spearman's correlations of two variables. Null when one does not vary."""

    def pearson(a: np.ndarray, b: np.ndarray) -> float | None:
        if len(a) < 2 or a.std() == 0 or b.std() == 0:
            return None
        return _number(np.corrcoef(a, b)[0, 1])

    def ranks(a: np.ndarray) -> np.ndarray:
        return pl.Series(a).rank("average").to_numpy()

    return {"pearson": pearson(x, y), "spearman": pearson(ranks(x), ranks(y))}


def partial_correlation(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> dict[str, float | None]:
    """Pearson's and Spearman's partial correlations of ``x`` and ``y`` controlling for ``z``:
    ``(r_xy - r_xz r_yz) / sqrt((1 - r_xz^2) (1 - r_yz^2))``, on the values and on their ranks.
    Null when a variable does not vary, or when ``z`` determines ``x`` or ``y``."""

    def ranks(a: np.ndarray) -> np.ndarray:
        return pl.Series(a).rank("average").to_numpy()

    def partial(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float | None:
        if len(a) < 3 or a.std() == 0 or b.std() == 0 or c.std() == 0:
            return None
        r = np.corrcoef(np.stack([a, b, c]))
        rest = (1 - r[0, 2] ** 2) * (1 - r[1, 2] ** 2)
        if rest <= 1e-12:
            return None
        return _number((r[0, 1] - r[0, 2] * r[1, 2]) / np.sqrt(rest))

    return {"pearson": partial(x, y, z), "spearman": partial(ranks(x), ranks(y), ranks(z))}


def occurrences(planner: Planner, documents: Sequence[Document]) -> dict[str, np.ndarray]:
    """For each measure, which leaves occur in which documents: a matrix with one row for each
    document and one column for each leaf."""
    world = planner.world
    leaf_of_label = {leaf: i for i, leaf in enumerate(world.leaves)}
    leaf_of_instance = {
        label: int(world.entity_leaf[row]) for row, label in enumerate(world.instances)
    }
    concept = {lexeme.label: lexeme.concept for lexeme in planner.lexicon.lexemes}
    shape = (len(documents), len(leaf_of_label))
    found = {measure: np.zeros(shape, dtype=np.int64) for measure in MEASURES}
    for row, document in enumerate(documents):
        for sentence in document.sentences:
            for token in sentence.sentence.tokens:
                leaf = leaf_of_label.get(concept[token_parts(token)[0]])
                if leaf is not None:
                    found[WORDS][row, leaf] = 1
            for referent, _ in sentence.sentence.referents:
                leaf = leaf_of_instance.get(referent, leaf_of_label.get(referent))
                if leaf is not None:
                    found[REFERENTS][row, leaf] = 1
    return found


def cooccurrence(planner: Planner, documents: Sequence[Document]) -> dict[str, Any]:
    """The co-occurrence check (see the module's description)."""
    world = planner.world
    leaves = len(world.leaves)
    upper = np.triu_indices(leaves, 1)
    thematic = world.thematic[upper]
    taxonomic = world.leaf_similarity[upper]
    defined = ~np.isnan(taxonomic)
    found = occurrences(planner, documents)
    types = np.array([document.type for document in documents])
    groups: dict[str, Any] = {}
    for group, kinds in GROUPS.items():
        rows = np.isin(types, kinds)
        record: dict[str, Any] = {"documents": int(rows.sum())}
        for measure in MEASURES:
            matrix = found[measure][rows]
            counts = (matrix.T @ matrix)[upper].astype(float)
            record[measure] = {
                "thematic": correlation(counts, thematic),
                "taxonomic": correlation(counts[defined], taxonomic[defined]),
                "partial": {
                    "thematic_given_taxonomic": partial_correlation(
                        counts[defined], thematic[defined], taxonomic[defined]
                    ),
                    "taxonomic_given_thematic": partial_correlation(
                        counts[defined], taxonomic[defined], thematic[defined]
                    ),
                },
            }
        groups[group] = record

    def above(a: float | None, b: float | None) -> bool | None:
        return None if a is None or b is None else bool(a > b)

    check: dict[str, Any] = {}
    situational, encyclopedic = groups[DOCUMENT_TYPES[3]], groups[ENCYCLOPEDIC]
    for measure in MEASURES:
        check[measure] = {
            "thematic_situational_above_encyclopedic": {
                kind: above(
                    situational[measure]["thematic"][kind], encyclopedic[measure]["thematic"][kind]
                )
                for kind in ("pearson", "spearman")
            },
            "taxonomic_situational_below_encyclopedic": {
                kind: above(
                    encyclopedic[measure]["taxonomic"][kind],
                    situational[measure]["taxonomic"][kind],
                )
                for kind in ("pearson", "spearman")
            },
        }
    return {
        "leaves": leaves,
        "pairs": len(thematic),
        "pairs_with_taxonomic_similarity": int(defined.sum()),
        "world": {"thematic_taxonomic": correlation(thematic[defined], taxonomic[defined])},
        "by_document_type": groups,
        "check": check,
    }


# ---------------------------------------------------------------------------------------------
# The statistics
# ---------------------------------------------------------------------------------------------


def _documents(planner: Planner, documents: Sequence[Document]) -> dict[str, Any]:
    by_type: dict[str, Any] = {}
    for kind in DOCUMENT_TYPES:
        made = [d for d in documents if d.type == kind]
        lengths = [len(d.sentences) for d in made]
        drawn = [d.drawn_length for d in made]
        short = sum(a < b for a, b in zip(lengths, drawn, strict=True))
        by_type[kind] = {
            "count": len(made),
            "sentences": int(sum(lengths)),
            "drawn_length": _summary(drawn),
            "achieved_length": _summary(lengths),
            "shorter_than_drawn": short,
            "shorter_than_drawn_share": _share(short, len(made)),
        }
    # the drafts with nothing to say that were drawn again (stage c4a)
    return {
        "count": len(documents),
        "redrawn_drafts": planner.redrawn_drafts,
        "by_type": by_type,
        "by_topic": _topics(planner, documents),
        "entity_category_relation_facts": _entity_relation_facts(planner, documents),
    }


def _entity_relation_facts(planner: Planner, documents: Sequence[Document]) -> dict[str, Any]:
    """The relation facts of the documents about a category of entities, by kind (Jon's ruling
    1 of WM.76): those about a two-place event type ("owls eat mice", the topic as agent or as
    patient) and those about a place event type (the capacity facts about a category of places,
    "owls can go to deserts", the topic as agent), with the share the place facts take. A
    sibling contrast of a relation fact is counted with it."""
    entities = set(planner.facts.categories)
    kinds = Counter(
        s.proposition.predicate.kind
        for d in documents
        if d.type == DOCUMENT_TYPES[0] and d.topic in entities
        for s in d.sentences
        if s.proposition.level == CLASS and s.proposition.predicate.kind in (VERB, PLACE_EVENT)
    )
    return {
        "event_type": kinds[VERB],
        "place_event_type": kinds[PLACE_EVENT],
        "place_share": _share(kinds[PLACE_EVENT], kinds[VERB] + kinds[PLACE_EVENT]),
    }


TOPIC_KINDS = (
    "category",
    "place_category",
    "property",
    "part",
    "event_unary",
    "event",
    "fluent",
    "numeric_fluent",
    "place_property",
    "place_part",
    "place_event",
    "pair_fluent",
    "part_property",  # a shared part property (stage d10a, WM.91)
)
"""The kinds of topic of an encyclopedic document: a category of entities or (stage c5b) of
places for a category document; for a feature document, a PROPERTY or PART feature, a one-place
event type, a two-place event type or category of them, a Boolean fluent, a numeric fluent,
and (stage c5b) a place property or part, a place event type, or a pair fluent."""


def _topics(planner: Planner, documents: Sequence[Document]) -> dict[str, Any]:
    """The encyclopedic documents by the kind of their topic (stage c5b), with the documents
    about places (a category of places, a place property or part, or a place event type) and
    about pair fluents summed apart."""
    facts = planner.facts
    kind_of: dict[str, str] = {}
    for kind, labels in (
        ("category", facts.categories),
        ("place_category", facts.place_categories),
        ("property", facts.features[IS]),
        ("part", facts.features[HAS]),
        ("event_unary", facts.features[CAN]),
        ("event", facts.verbs),
        ("fluent", facts.base_fluents),
        ("numeric_fluent", facts.numeric_fluents),
        ("place_property", facts.place_features[IS]),
        ("place_part", facts.place_features[HAS]),
        ("place_event", facts.place_verbs),
        ("pair_fluent", facts.pair_prepositions),
        # stage d10a (WM.91): a shared part property, the topic of a feature document whose
        # facts say which categories have which kinds of part with the property
        ("part_property", facts.part_adjectives),
    ):
        kind_of.update(dict.fromkeys(labels, kind))
    counts = Counter(
        kind_of[d.topic] for d in documents if d.type in DOCUMENT_TYPES[:2] and d.topic in kind_of
    )
    by_kind = {kind: counts[kind] for kind in TOPIC_KINDS}
    places = ("place_category", "place_property", "place_part", "place_event")
    return {
        **by_kind,
        "about_places": sum(by_kind[kind] for kind in places),
        "about_pair_fluents": by_kind["pair_fluent"],
    }


def _places(planner: Planner, documents: Sequence[Document]) -> dict[str, Any]:
    """The class-level sentences about places (stage c5b, ``WORLD_PHASE_C.md``, "Places in
    documents"): those whose subject is a category of places, by the kind of their predicate
    (a place property or part, a place patient capacity, a place pole, a comparison with
    another category of places, or membership), with the ``NEC`` ones among them; and the
    relation facts about a place event type, whose patient is a category of places."""
    truth = planner.truth
    sentences = [s for d in documents for s in d.sentences if s.proposition.level == CLASS]
    about = [s for s in sentences if truth.is_place_term(s.proposition.subject)]
    kinds = Counter(s.proposition.predicate.kind for s in about)
    relations = [
        s
        for s in sentences
        if s.proposition.predicate.kind == PLACE_EVENT
        and isinstance(s.proposition.subject, CategoryTerm)
    ]
    return {
        "class_sentences": len(about),
        "feature_sentences": kinds[IS] + kinds[HAS],
        "capacity_sentences": kinds[PROJECTION],
        "pole_sentences": kinds[COMPARISON],
        "comparison_fact_sentences": kinds[COMPARATIVE],
        "membership_sentences": kinds[MEMBER],
        "nec_sentences": sum(s.proposition.quantifier in NEC_QUANTIFIERS for s in about),
        "relation_sentences": len(relations),
        # the adjacency of two categories of places (stage d9b, WM.83)
        "adjacency_sentences": kinds[PLACE_RELATION],
    }


def _sentences(documents: Sequence[Document]) -> dict[str, Any]:
    sentences = [s for d in documents for s in d.sentences]
    levels = Counter(s.proposition.level for s in sentences)
    negative = Counter(s.proposition.level for s in sentences if s.proposition.negative)
    lengths = [len(s.sentence.tokens) for s in sentences]
    reports = [s for s in sentences if s.proposition.level == EVENT]
    progressive = sum(s.proposition.aspect == PROGRESSIVE for s in reports)
    return {
        "count": len(sentences),
        "by_level": {level: levels[level] for level in LEVELS},
        "by_section": dict(sorted(Counter(s.section for s in sentences).items())),
        "negative_share": {
            level: _share(negative[level], levels[level])
            for level in (CLASS, INSTANCE, STATE, ABLE_NOW)
        },
        "progressive_share": _share(progressive, len(reports)),
        "length_in_tokens": {**_summary(lengths), "histogram": _histogram(lengths)},
        "relative_clause_depth": _histogram([s.plan.depth() for s in sentences]),
    }


def _parts(planner: Planner, documents: Sequence[Document]) -> dict[str, Any]:
    """The sentences about parts (stage d10, ``WORLD_PHASE_D.md``, "Parts"): the descriptions
    and the class facts with a part property or a count as their predicate, the rule statements
    whose terms read a part property or a count threshold, the with-phrases that name a part
    property or an exact count, and the combinations of a kind of part with a property or a
    number that the documents state."""
    sentences = [s for d in documents for s in d.sentences]
    propositions = [s.proposition for s in sentences]
    descriptions = Counter(
        p.predicate.kind
        for p in propositions
        if p.level == INSTANCE and p.predicate.kind in PART_KINDS
    )
    class_facts = Counter(
        p.predicate.kind
        for p in propositions
        if p.level == CLASS and p.rule is None and p.predicate.kind in PART_KINDS
    )
    class_quantifiers = Counter(
        p.quantifier
        for p in propositions
        if p.level == CLASS and p.rule is None and p.predicate.kind in PART_KINDS
    )
    rules = [p for p in propositions if p.level == CLASS and p.rule is not None]
    rule_literals: Counter[str] = Counter()
    rules_reading_parts = 0
    for rule in rules:
        assert isinstance(rule.subject, CategoryTerm)
        kinds = set()
        for literal in rule.subject.restriction:
            if literal.counted:
                assert literal.count is not None
                kinds.add(literal.count.operator)
            elif is_part_property(literal.feature):
                kinds.add(PART_PROPERTY_KIND)
        rules_reading_parts += bool(kinds)
        rule_literals.update(kinds)
    with_property = with_count = with_both = 0
    for sentence in sentences:
        for phrase in sentence.plan.noun_phrases():
            parts_with_property = {
                part_and_property(x.feature)[0]
                for x in phrase.restriction
                if is_part_property(x.feature)
            }
            parts_with_count = {
                part_of_count(x.feature)
                for x in phrase.restriction
                if x.counted and x.count is not None and x.count.operator == EXACT
            }
            with_property += bool(parts_with_property)
            with_count += bool(parts_with_count)
            with_both += bool(parts_with_property & parts_with_count)
    combinations = stated_combinations(documents)
    return {
        "descriptions": {kind: descriptions[kind] for kind in PART_KINDS},
        "class_facts": {kind: class_facts[kind] for kind in PART_KINDS},
        "class_fact_quantifiers": {q: class_quantifiers[q] for q in QUANTIFIERS},
        "rule_statements_reading_parts": rules_reading_parts,
        "rule_statement_literals": {
            "part_property": rule_literals[PART_PROPERTY_KIND],
            "at_least": rule_literals[AT_LEAST],
            "at_most": rule_literals[AT_MOST],
        },
        "with_phrases": {
            "part_property": with_property,
            "exact_count": with_count,
            "both_on_one_part": with_both,
        },
        "combinations_stated": {
            "part_property": sum(isinstance(c[1], str) for c in combinations),
            "count": sum(isinstance(c[1], int) for c in combinations),
        },
    }


def _states(planner: Planner, documents: Sequence[Document]) -> dict[str, Any]:
    """The state, change, and blocked sentences of the narratives, with (stage c4b) the pair
    states and changes, the location sentences, and the narrated moves and acts."""
    sentences = [s for d in documents for s in d.sentences]
    sections = Counter(s.section for s in sentences)
    blocked = [s for s in sentences if s.section == BLOCKED]
    negative = sum(not s.proposition.polarity for s in blocked)
    numeric_states = sum(
        s.proposition.level == STATE and s.proposition.predicate.kind == COMPARISON
        for s in sentences
    )
    numeric_changes = sum(
        s.proposition.level == CHANGE and s.proposition.predicate.numeric for s in sentences
    )
    # the pair states and changes (stage c4b, Jon's ruling 3 of WM.72): a pair fluent between
    # entities or a location fluent, at a time point (HOLDS) or as a change with become
    # (BECOME), and the location sentences among them; and the narrated moves and acts
    world = planner.world
    pairs = [s for s in sentences if s.proposition.predicate.kind == PAIR_STATE]
    pair_states = sum(s.proposition.level == STATE for s in pairs)
    pair_changes = sum(s.proposition.level == CHANGE for s in pairs)
    locations = [s for s in pairs if world.is_location_fluent(s.proposition.predicate.label)]
    place_events = [
        s
        for s in sentences
        if s.section == EVENT_SECTION and s.proposition.predicate.kind == PLACE_EVENT
    ]
    kinds = Counter(world.place_event_kind(s.proposition.predicate.label) for s in place_events)
    # stage c4c: the SAME states among the pair states, the blocked sentences about place event
    # types (and the moves among them), and the descriptions of places
    same_states = sum(
        s.proposition.level == STATE
        and world.is_same_literal(s.proposition.predicate.label) is not None
        for s in pairs
    )
    blocked_place = [s for s in blocked if s.proposition.predicate.kind == PLACE_EVENT]
    blocked_moves = sum(
        world.place_event_kind(s.proposition.predicate.label) == "move" for s in blocked_place
    )
    # stage d9a: the computed states and changes, the descriptions of places as neighbors, the
    # result sentences about pair changes by the cause the history records (the event's own
    # effect, a carried change, or an automatic ending of a scope or a link), and the blocked
    # moves by the precondition literals that fail (adjacency, a carrier, a link, the compiled
    # move literal, a profile's literal, another pair literal, or a fluent)
    truth = planner.truth
    computed = [s for s in sentences if s.proposition.predicate.kind == COMPUTED_STATE]
    chains = [s for s in computed if is_chain_label(s.proposition.predicate.label)]
    arrangements = [s for s in sentences if s.proposition.predicate.kind == ARRANGEMENT]
    # the neighbor descriptions (stage d9a), not the class-level adjacency facts of stage d9b
    neighbors = sum(
        s.proposition.predicate.kind == PLACE_RELATION and s.proposition.level == INSTANCE
        for s in sentences
    )
    causes: Counter[str] = Counter()
    for s in sentences:
        p = s.proposition
        if s.section != RESULT or p.level != CHANGE or p.predicate.kind != PAIR_STATE:
            continue
        assert isinstance(p.subject, str) and isinstance(p.predicate.patient, str)
        assert p.scene is not None and p.time is not None
        cause = truth.pair_change_cause(
            p.scene, time_index(p.time), p.predicate.label, p.subject, p.predicate.patient
        )
        causes[cause or "unrecorded"] += 1
    reasons: Counter[str] = Counter()
    blocked_move_negatives = 0
    for s in blocked_place:
        p = s.proposition
        if world.place_event_kind(p.predicate.label) != "move" or p.polarity:
            continue
        assert isinstance(p.subject, str) and isinstance(p.predicate.patient, str)
        assert p.scene is not None and p.time is not None
        blocked_move_negatives += 1
        for reason in truth.blocking_reasons(
            p.scene, time_index(p.time), p.predicate.label, p.subject, p.predicate.patient
        ):
            reasons[reason] += 1
    return {
        "initial_state_sentences": sections[INITIAL_STATE],
        "result_sentences": sections[RESULT],
        "blocked_sentences": sections[BLOCKED],
        "blocked_place_sentences": len(blocked_place),
        "blocked_move_sentences": blocked_moves,
        "place_description_sentences": sections[PLACE_DESCRIPTION],
        "event_sentences": sections[EVENT_SECTION],
        "events_with_result_share": _share(sections[RESULT], sections[EVENT_SECTION]),
        "blocked_negative_share": _share(negative, len(blocked)),
        "numeric_state_sentences": numeric_states,
        "numeric_change_sentences": numeric_changes,
        "pair_state_sentences": pair_states,
        "pair_change_sentences": pair_changes,
        "same_state_sentences": same_states,
        "location_sentences": len(locations),
        "location_state_sentences": sum(s.proposition.level == STATE for s in locations),
        "location_change_sentences": sum(s.proposition.level == CHANGE for s in locations),
        "move_sentences": kinds["move"],
        "act_sentences": kinds["act"],
        # the frames of the pair states on pair fluents with a backward word (stage d8b,
        # WM.80): how many sentences are backward, and how every frame was chosen (by the
        # topic or the first mention, by the rate, or because only the backward word says it)
        "backward_pair_state_sentences": sum(s.frame == BACKWARD for s in pairs),
        "framed_pair_state_sentences": sum(s.frame is not None for s in pairs),
        "frames": {key: planner.frames[key] for key in sorted(planner.frames)},
        "computed_state_sentences": sum(s.proposition.level == STATE for s in computed),
        "computed_change_sentences": sum(s.proposition.level == CHANGE for s in computed),
        # the chain facts among them (stage d11a, WM.81): "the cup was above the table"
        "chain_state_sentences": sum(s.proposition.level == STATE for s in chains),
        "chain_change_sentences": sum(s.proposition.level == CHANGE for s in chains),
        # the arrangement nouns (stage d10b): "was a spear", "became a spear"
        "arrangement_state_sentences": sum(s.proposition.level == STATE for s in arrangements),
        "arrangement_change_sentences": sum(s.proposition.level == CHANGE for s in arrangements),
        "neighbor_sentences": neighbors,
        "result_pair_changes_by_cause": {
            cause: causes[cause] for cause in ("own", "carried", "scope", "link", "unrecorded")
        },
        "blocked_move_negative_sentences": blocked_move_negatives,
        "blocked_moves_by_reason": {reason: reasons[reason] for reason in BLOCKING_REASONS},
    }


def _causal(planner: Planner, documents: Sequence[Document]) -> dict[str, Any]:
    """The causal statements of the feature documents, by kind, with the numeric and the
    conditional statements among them (stage b3b)."""
    sentences = [s for d in documents for s in d.sentences if s.section == CAUSAL]
    kinds = Counter(s.proposition.predicate.kind for s in sentences)
    directions = Counter(s.proposition.predicate.direction for s in sentences)
    conditional = sum(
        isinstance(s.proposition.subject, EventTerm) and bool(s.proposition.subject.condition)
        for s in sentences
    )
    statements = planner.facts.causal_statements()  # the reports are made with them
    report = dict(planner.facts.causal_report)
    pair_entries = report.pop("pair_entries", {})
    # the statements with pair literals and about place event types (stage c5a), among the
    # statements the language can make and among the sentences of the documents
    pair_sentences = [s for s in sentences if s.proposition.predicate.pair_literal]
    labels = Counter(
        "same" if is_same_label(p.predicate.label)
        else "chain" if is_chain_label(p.predicate.label)
        else "computed" if is_computed_pair_label(p.predicate.label)
        else "with" if is_with_label(p.predicate.label)
        else "ending" if p.predicate.kind == EFFECT
        else "some" if is_some_label(p.predicate.label)
        else "someof" if is_someof_label(p.predicate.label)
        else "pair"
        for p in statements
        if p.predicate.pair_literal
        and (p.predicate.kind != EFFECT or not is_pair_label(p.predicate.label))
    )  # fmt: skip
    labels["pair"] += sum(
        p.predicate.pair_literal and p.predicate.kind == EFFECT and is_pair_label(p.predicate.label)
        for p in statements
    )
    link_statements = planner.facts.link_statements()
    return {
        "causal_sentences": len(sentences),
        "effect_sentences": kinds[EFFECT],
        "precondition_sentences": kinds[PRECONDITION],
        "raises_sentences": directions[RAISES],
        "lowers_sentences": directions[LOWERS],
        "conditional_sentences": conditional,
        "conditional_effects": report,
        "statements": len(statements),
        "pair_literal_statements": {
            "pair": labels["pair"],
            "same": labels["same"],
            "some": labels["some"],
            "someof": labels["someof"],
            # the computed literals and the automatic endings (stage d9b)
            "computed": labels["computed"],
            "ending": labels["ending"],
            # the chain literals and the form-2 literals (stage d11a, WM.81 and WM.213)
            "chain": labels["chain"],
            "with": labels["with"],
        },
        "place_event_statements": sum(p.subject.place_event(planner.world) for p in statements),
        "pair_literal_sentences": len(pair_sentences),
        "place_event_sentences": sum(
            isinstance(s.proposition.subject, EventTerm)
            and s.proposition.subject.place_event(planner.world)
            for s in sentences
        ),
        "pair_entries": pair_entries,
        "profile_statements": {
            form: sum(p.predicate.form == form for p in planner.facts.profile_statements())
            for form in ALL_PROFILE_FORMS
        },
        # the asymmetric statements of the chain facts among them (stage d11a, WM.81)
        "chain_profile_statements": sum(
            is_chain_label(p.predicate.label) for p in planner.facts.profile_statements()
        ),
        # the causal sentences in the backward frame (stage d8b, WM.80): SOMEOF statements and
        # pair literal statements about the other role
        "backward_causal_sentences": sum(s.frame == BACKWARD for s in sentences),
        # the profile statements that the documents about pair fluents state (stage c5b)
        "profile_sentences": sum(
            s.section == PROFILE_SECTION for d in documents for s in d.sentences
        ),
        # the link statements (stage d9b, WM.82): those the language can make, by the kind of
        # link they state, and the sentences of the documents about pair fluents
        "link_statements": {
            "inclusion": sum(p.polarity for p in link_statements),
            "exclusion": sum(not p.polarity for p in link_statements),
        },
        "link_sentences": sum(s.section == LINK_SECTION for d in documents for s in d.sentences),
        "backward_link_sentences": sum(
            s.section == LINK_SECTION and s.frame == BACKWARD
            for d in documents
            for s in d.sentences
        ),
    }


def _compared_poles(sentence: Any) -> bool:
    """Whether a comparative between two instances, or two places, uses a pole of the compared
    scalar as a modifier of one of its two mentions (Jon's ruling WM.74, stage c5a), which the
    planner allows only when the two nouns name different comparison classes."""
    predication = sentence.plan.predication
    if predication.kind != COMPARATIVE or predication.object is None:
        return False
    dimension = pole_dimension(predication.label)
    return any(
        literal.pole and pole_dimension(literal.feature) == dimension
        for phrase in (sentence.plan.subject, predication.object)
        if phrase.kind == INSTANCE_NP
        for literal in phrase.restriction
    )


def _comparisons(planner: Planner, documents: Sequence[Document]) -> dict[str, Any]:
    """The comparison and comparative sentences, by level, and the pole adjectives used as
    modifiers of mentions and as restrictions of class-level subjects; and, under Jon's ruling
    WM.74 (stage c5a), the comparisons of participants and of places that use the compared
    scalar's poles across comparison classes, and the comparisons that were not made because
    nothing told their two mentions apart."""
    sentences = [s for d in documents for s in d.sentences]
    across = Counter(
        PLACES if s.section == PLACE_COMPARATIVE else PARTICIPANTS
        for s in sentences
        if _compared_poles(s)
    )
    comparison = Counter(
        s.proposition.level for s in sentences if s.proposition.predicate.kind == COMPARISON
    )
    comparative = Counter(
        s.proposition.level for s in sentences if s.proposition.predicate.kind == COMPARATIVE
    )
    numeric_comparatives = comparative[STATE]
    modifiers = sum(
        1
        for s in sentences
        for phrase in s.plan.noun_phrases()
        if phrase.kind == INSTANCE_NP and any(literal.pole for literal in phrase.restriction)
    )
    restrictions = sum(
        1
        for s in sentences
        if isinstance(s.proposition.subject, CategoryTerm)
        and any(literal.pole for literal in s.proposition.subject.restriction)
    )
    return {
        "comparison_sentences": {CLASS: comparison[CLASS], INSTANCE: comparison[INSTANCE]},
        "comparative_sentences": {CLASS: comparative[CLASS], INSTANCE: comparative[INSTANCE]},
        "comparative_descriptions": sum(s.section == COMPARATIVE_SECTION for s in sentences),
        "place_comparative_sentences": sum(s.section == PLACE_COMPARATIVE for s in sentences),
        "numeric_comparative_sentences": numeric_comparatives,
        "pole_modifiers": modifiers,
        "pole_restrictions": restrictions,
        "compared_poles_across_classes": {
            PARTICIPANTS: across[PARTICIPANTS],
            PLACES: across[PLACES],
        },
        # Jon's ruling 3 of WM.75 (stage c5b): the comparisons made on another dimension than
        # the one first drawn, and those no dimension allowed
        "made_on_another_scalar": dict(planner.other_scalar_comparisons),
        "skipped_not_told_apart": dict(planner.skipped_comparisons),
    }


def _quantifiers(documents: Sequence[Document]) -> dict[str, Any]:
    sentences = [s for d in documents for s in d.sentences if s.proposition.level == CLASS]
    stated = Counter(str(s.strength) for s in sentences)
    bare = sum(s.bare_plural for s in sentences)
    return {
        "class_level_sentences": len(sentences),
        "stated": {
            key: {"count": stated[key], "share": _share(stated[key], len(sentences))}
            for key in (*QUANTIFIERS, POLE, COMPARATIVE_STRENGTH)
        },
        "bare_plural": {"count": bare, "share": _share(bare, len(sentences))},
    }


def _tokens(planner: Planner, documents: Sequence[Document]) -> tuple[dict[str, Any], dict]:
    counts: Counter = Counter()
    for document in documents:
        for sentence in document.sentences:
            counts.update(token_parts(token)[0] for token in sentence.sentence.tokens)
    by_pos: Counter = Counter()
    for lexeme in planner.lexicon.lexemes:
        by_pos[lexeme.pos] += counts[lexeme.label]
    frequencies = {lexeme.label: counts[lexeme.label] for lexeme in planner.lexicon.lexemes}
    return {"count": int(sum(counts.values())), "by_pos": dict(by_pos)}, frequencies


def _mentions(planner: Planner, documents: Sequence[Document]) -> dict[str, Any]:
    kinds: Counter = Counter()
    place_kinds: Counter = Counter()
    undistinguished = place_undistinguished = 0
    for document in documents:
        for sentence in document.sentences:
            for phrase, mark in zip(sentence.sentence.phrases, sentence.distinguished, strict=True):
                if phrase.kind != INSTANCE_NP:
                    continue
                if phrase.is_place(planner.world.sorts):
                    # a mention of a place (stage c4b), never a pronoun
                    place_kinds[str(phrase.determiner)] += 1
                    place_undistinguished += mark is False
                    continue
                kinds["pronoun" if phrase.pronoun else str(phrase.determiner)] += 1
                undistinguished += mark is False
    definite = kinds["the"]
    # the bound pronouns of the class-level statements about pair literals (stage c5a), which
    # refer back to the other participant of the restrictor and mention no instance
    bound = sum(
        phrase.bound_pronoun
        for document in documents
        for sentence in document.sentences
        for phrase in sentence.sentence.phrases
    )
    return {
        "instance_mentions": int(sum(kinds.values())),
        "indefinite": kinds["a"],
        "definite": definite,
        "pronouns": kinds["pronoun"],
        "bound_pronouns": int(bound),
        "definite_not_distinguished": undistinguished,
        "definite_not_distinguished_share": _share(undistinguished, definite),
        "place_mentions": int(sum(place_kinds.values())),
        "place_indefinite": place_kinds["a"],
        "place_definite": place_kinds["the"],
        "place_definite_not_distinguished": place_undistinguished,
        "place_definite_not_distinguished_share": _share(place_undistinguished, place_kinds["the"]),
    }


def _scenes(planner: Planner) -> dict[str, Any]:
    world = planner.world
    scenes = planner.scenes
    steps = [step for scene in scenes for step in scene.steps]
    events = [event for step in steps for event in step.events]
    changes = sum(1 for event in events for c in event.changes if not c.numeric and not c.pair)
    numeric_changes = sum(1 for event in events for c in event.changes if c.numeric)
    drift_changes = sum(len(step.drift) for step in steps)
    quiescent = sum(scene.quiescent for scene in scenes)
    # the place events and the pair changes (stage c4b, Jon's ruling 3 of WM.72): the moves and
    # the acts at a place among the events, and the pair changes, a move's two changes (the old
    # place deleted, the new one added) counted as one move
    kinds = Counter(
        world.place_event_kind(event.type)
        for event in events
        if world.is_place_event_type(event.type)
    )
    pair_changes = sum(
        1
        for event in events
        for c in event.changes
        if c.pair and not world.is_location_fluent(c.pair_fluent)
    )
    return {
        "count": len(scenes),
        "steps": len(steps),
        "events": len(events),
        "mean_changes_per_event": _share(changes, len(events)),
        "numeric_changes_per_event": _share(numeric_changes, len(events)),
        "drift_changes_per_step": _share(drift_changes, len(steps)),
        "quiescent_share": _share(quiescent, len(scenes)),
        "place_events": kinds["move"] + kinds["act"],
        "moves": kinds["move"],
        "acts": kinds["act"],
        "move_share": _share(kinds["move"], len(events)),
        "act_share": _share(kinds["act"], len(events)),
        "pair_changes": pair_changes + kinds["move"],
        "pair_changes_between_entities": pair_changes,
        "pair_changes_per_event": _share(pair_changes + kinds["move"], len(events)),
    }


def corpus_stats(
    planner: Planner, documents: Sequence[Document], test_sets: Sequence[ItemSet] = ()
) -> dict[str, Any]:
    """``stats.yaml``: the statistics of a corpus, as a plain mapping."""
    tokens, frequencies = _tokens(planner, documents)
    ambiguity = reading_counts(documents)
    ambiguity["ambiguous_share"] = _number(ambiguity["ambiguous_share"])
    propositions = {s.proposition for d in documents for s in d.sentences}
    planner.facts.rule_statements()  # the report on the rule terms is made with the statements
    return {
        "documents": _documents(planner, documents),
        "sentences": _sentences(documents),
        "states": _states(planner, documents),
        "causal": _causal(planner, documents),
        "places": _places(planner, documents),
        "parts": _parts(planner, documents),
        "comparisons": _comparisons(planner, documents),
        "quantifiers": _quantifiers(documents),
        "tokens": tokens,
        "ambiguity": ambiguity,
        "mentions": _mentions(planner, documents),
        "scenes": _scenes(planner),
        "propositions": {"distinct": len(propositions)},
        "lexicon": planner.lexicon.stats(),
        "rule_statements": dict(planner.facts.rule_report),
        "vacuous": planner.facts.truth.vacuous_report(),
        "cooccurrence": cooccurrence(planner, documents),
        "test_sets": {test_set.name: test_set.stats(planner.world) for test_set in test_sets},
        "lexeme_frequencies": frequencies,
    }
