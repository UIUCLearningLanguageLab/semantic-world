"""True propositions about a world: the facts a document can state.

:class:`Facts` enumerates the true class-level and instance-level propositions that the lexicon
can express, each with its grounding, and the rule statements of the world. The discourse
planner chooses among them.

For a class-level subject and a predicate, the *strongest* true proposition that the language
can state is stated: ``nec_all`` before ``all`` before ``most`` before ``some``, and for a
negative fact ``nec_no`` before ``no`` before ``most ... not`` before ``some ... not``, among the
quantifiers the language has words for (``quantifiers.universal_words``) or can say with a bare
plural, and that its usage rules allow (``quantifiers.most.usage_min``,
``quantifiers.some.exclude_all``). A fact whose strongest true quantifier the language cannot
say falls to the next quantifier down. Whether a fact is then said with a quantifier word or
with a bare plural is the planner's choice, and never changes the proposition.

A rule statement takes one term of the minimal DNF of a determined feature's rule: the generic
noun as its head, the term's literals as its restriction, and the determined feature as its
predicate ("things with wings and with feathers can fly"). All of a term's negated PROPERTY
literals go into one relative clause, joined with "and". A term is skipped, and counted, when it
reads a scalar threshold, when it has more literals than
``propositions.rule_statements.max_literals``, when one of its concepts has no word, or when no
instance satisfies it. A rule statement is always ``nec_all`` (CG.61).

A class-level subject can be restricted, in the proposition layer, where the truth of the
sentence is grounded. A restriction is one literal ("red penguins"), and a relative clause is
restrictive ("penguins that can swim", "owls that eat mice", "mice that owls eat"). Both are drawn
among those that some members of the category satisfy, and not all, so the restriction does work.

A causal statement (``docs/specs/WORLD_AND_LANGUAGE.md``, "Causal statements") states one entry
of the definition: an effect or a precondition literal of an event type with a word, about a base
fluent with a word, as ``nec_all`` ("things that things catch become caught"). A category of
event types with a word states the entries that every event type below it has. The statements
are enumerated from the definition (:meth:`Facts.causal_statements`) and grounded by the truth
tests, in the order of the event types, then the roles, the fluents, and the values.

An event is reported by an event-level proposition. Its event type is named at a level of the
event-type tree, as a noun names a category at a level of the category tree: the event type
itself, or a category above it ("chase" or "hunt"), drawn by ``mention.event_level_weights``.
Each report chooses its aspect (CG.64).

**Comparisons** (stage b3a). A scalar pole is a comparison with its class: at the instance level
the category the noun names, at the class level the ancestor ``scalar_adjectives.class_levels_up``
levels above the subject's category, or ``ENTITY`` when the tree runs out (CG.3). A comparison
fact (CG.66, decision 24) compares two categories' means on one scalar, ``GREATER`` one way or
the other, never when they are equal; a category document compares its topic with one of its
*comparison partners*: by default its siblings with a word (``documents.comparison_partners:
siblings``, Jon's ruling 2 on stage b3a); ``thematic`` gives as many thematic partners, the
other named categories of its level whose leaves are most related to the topic's leaves by the
world's thematic relatedness, and ``both`` gives both. An instance comparison compares two
instances' values the same way.

**Numeric fluents** (stage b3b). A numeric fluent with words (``numeric_fluents``) gives a
comparative between two participants at a time point of a scene (``instance_comparison_at``),
and two numeric poles, stated at a time point as a Boolean fluent is. The causal statements
gain the numeric effect statements (``RAISES`` and ``LOWERS``, one for each unconditional
numeric effect) and the conditional statements, one for each conditional effect, Boolean or
numeric, whose condition the grammar can realize; ``causal_report`` counts the conditional
effects that make no statement, and why.

**Pair literals and profiles** (stage c5a, ``docs/specs/WORLD_PHASE_C.md``, "Class level"). The
causal statements gain the entries with pair literals: an effect that adds or deletes a pair of
a pair fluent with a preposition, and a precondition literal that requires a pair, its absence,
``SAME``, or ``SOME`` of a role, compiled literals included; each is about the role of the
literal's first argument, and on a symmetric pair fluent, and for ``SAME``, about the agent
alone (no mirror statement, Jon's ruling 4 of WM.75, stage c5b).
The place event types with a verb join the event types of the causal statements, about their
agent. A ``SOMEOF`` literal makes no statement (WM.55), and neither does a conditional effect
whose condition holds a pair literal, in either form (WM.59). The profile statements
(:meth:`Facts.profile_statements`) state the symmetry of each symmetric or asymmetric pair
fluent between entities that has a preposition and can ever hold (ruling 2 of WM.75).

**Places at the class level** (stage c5b, "Places in documents"). A category of places is a
category term: its predicates are the place properties and parts, the place patient
capacities, the place poles against its parent in the place tree or ``EVERYPLACE``, and
membership in a category of places; it is compared with its siblings on the place scalars, and
it is the patient of the capacity facts about the place event types with a verb ("owls can go
to deserts"), whose agent is a category of entities.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from semantic_world.corpus.config import Config
from semantic_world.corpus.grammar import realizable_condition
from semantic_world.corpus.histories import SceneEvent
from semantic_world.corpus.lexicon import (
    Lexicon,
    arrangement_of,
    function_word_glosses,
    world_concepts,
)
from semantic_world.corpus.propositions import (
    AGENT,
    ALL,
    ARRANGEMENT,
    ASYMMETRIC,
    AT_LEAST,
    AT_MOST,
    BACKWARD_PARTNERS,
    CAN,
    CAUSAL_KINDS,
    CLASS,
    COMPARATIVE,
    COMPARISON,
    COMPUTED_STATE,
    COUNT_FORMS,
    COUNT_KIND,
    COUNT_MARK,
    EFFECT,
    EFFECT_DIRECTIONS,
    EVENT,
    EXACT,
    FIRST_ARGUMENT,
    HAS,
    HIGH,
    INSTANCE,
    IS,
    LINK,
    LOW,
    MEMBER,
    NEC_ALL,
    NEC_NO,
    NEGATIVE_ORDER,
    NO,
    PAIR_STATE,
    PART_PROPERTY_KIND,
    PLACE_EVENT,
    PLACE_RELATION,
    POSITIVE_ORDER,
    PRECONDITION,
    PROFILE,
    PROFILE_FORMS,
    PROJECTION,
    SIMPLE,
    SOME_PREFIX,
    SOMEOF_PREFIX,
    STATE,
    STATE_KIND,
    VERB,
    CategoryTerm,
    Clause,
    Condition,
    Count,
    EventTerm,
    Literal,
    PairTerm,
    Predicate,
    Proposition,
    Truth,
    backward_concept,
    count_word_concepts,
    effect_states,
    is_pair_literal_label,
    is_some_label,
    is_someof_label,
    is_with_label,
    pair_fluent_of_label,
    pole_dimension,
    with_parts,
)
from semantic_world.corpus.world import (
    ENTITY,
    EVERYPLACE,
    PROPERTY_PREFIX,
    SOMEPLACE,
    THING,
    RuleTerm,
    World,
    is_part_property,
    part_and_property,
    part_of_count,
)
from semantic_world.world.links import EXCLUSION as EXCLUSION_LINK
from semantic_world.world.runtime import RANGE
from semantic_world.world.sorts import ENTITY_SORT, PLACE_SORT

SKIP_THRESHOLD = "threshold"
"""The term reads a scalar threshold, which no pole adjective states."""
SKIP_MAX_LITERALS = "max_literals"
SKIP_NO_WORD = "no_word"
SKIP_NO_INSTANCE = "no_instance"
"""No instance satisfies the term, so the statement would be vacuous."""
SKIP_UNCONFIRMED = "unconfirmed"
"""The cone is too large to enumerate, and the local test does not confirm the statement."""
SKIP_PARTS = "parts"
"""The term reads a part property or a count threshold, and ``propositions.part_rule_statements``
is off (stage d10); before the stage such a term was skipped as a threshold."""
SKIP_NEGATIVE_PART_PROPERTY = "negative_part_property"
"""The term needs a part property to be false (stage d10): the gated feature is false of a thing
without the part and of a thing whose part lacks the property, and the language has no phrase
for that disjunction (a with-phrase states a part property only positively)."""
SKIP_EMPTY_RESTRICTION = "empty_restriction"
"""The term has no literal left to state (stage d10b, Jon's ruling WM.212): a requirement that
is always true ("things can X"), or a term whose every literal was taken out, makes no rule
statement, since a rule statement restricts the generic noun."""
SKIP_REASONS = (
    SKIP_THRESHOLD,
    SKIP_EMPTY_RESTRICTION,
    SKIP_NEGATIVE_PART_PROPERTY,
    SKIP_MAX_LITERALS,
    SKIP_NO_WORD,
    SKIP_NO_INSTANCE,
    SKIP_UNCONFIRMED,
    SKIP_PARTS,
)

_POSITIVE_OPTIONS = tuple((q, True) for q in POSITIVE_ORDER)
_NEGATIVE_OPTIONS = tuple((q, q in (NEC_NO, NO)) for q in NEGATIVE_ORDER)
CONCEPT_KIND = {
    "property": IS,
    "part": HAS,
    "state": STATE_KIND,
    "event_unary": CAN,
    "event": VERB,
    "event_category": VERB,
}


class Facts:
    """The true, expressible propositions of one world. With a lexicon, only concepts that have
    a word take part. Without one, every concept of the world does."""

    def __init__(
        self,
        config: Config,
        world: World,
        lexicon: Lexicon | None = None,
        truth: Truth | None = None,
    ) -> None:
        self.config = config
        self.world = world
        self.truth = truth or Truth(config, world)
        concepts = world_concepts(world)
        if lexicon is not None:
            concepts = tuple(c for c in concepts if lexicon.is_named(c.label))
        # the function words' concepts (stage d8b): a counted statement needs its number and
        # count words, which ``quantifiers.numbers.enabled`` gives or withholds
        function_words = tuple(g.upper() for g in function_word_glosses(config, world))
        if lexicon is not None:
            function_words = tuple(g for g in function_words if lexicon.is_named(g))
        self.named = frozenset(c.label for c in concepts) | frozenset(function_words)

        def of_type(*types: str) -> tuple[str, ...]:
            return tuple(c.label for c in concepts if c.type in types)

        self.categories = of_type("category")
        self.features = {
            IS: of_type("property"),
            HAS: of_type("part"),
            CAN: of_type("event_unary"),
        }
        self.projections = of_type("patient_projection")
        self.poles = of_type("scalar")
        self.scalars: tuple[str, ...] = tuple(dict.fromkeys(pole_dimension(p) for p in self.poles))
        """The scalar dimensions whose poles have words: what a comparative can be about (the
        two poles of a dimension are named together)."""
        self.fluents = of_type("state")
        """The Boolean fluents that have a state adjective, base then derived."""
        self.arrangement_facts: tuple[str, ...] = tuple(
            fact for fact in (arrangement_of(c) for c in of_type("arrangement")) if fact is not None
        )
        """The arrangement facts whose noun has a word (stage d10b, WM.87): the derived fluents
        over the attachment that an arrangement noun states, "the stick was a spear"."""
        self.numeric_poles = of_type("numeric")
        """The poles of the numeric fluents that have words (stage b3b), the two of a fluent
        together: ``NUMFL.1.HIGH``, ``NUMFL.1.LOW``."""
        self.numeric_fluents: tuple[str, ...] = tuple(
            dict.fromkeys(pole_dimension(p) for p in self.numeric_poles)
        )
        """The numeric fluents that have words: what a numeric comparative, a numeric change,
        and a numeric effect statement can be about."""
        self.base_fluents = tuple(f for f in self.fluents if f in world.base_fluents)
        """The base fluents that have a state adjective: what a causal statement is about."""
        self.verbs = of_type("event", "event_category")
        """The two-place event types and categories of them that have a word, in tree order."""
        # Phase (c) (stage c4b): the prepositions of the pair fluents and of the SAME literals,
        # and the places' words. The statements about them at the instance level are the pair
        # states and changes and the events of the place event types; the SAME prepositions,
        # the place poles, and the place patient capacities have words and no sentence yet.
        self.pair_prepositions = of_type("pair")
        """The pair fluents that have a preposition: what a pair state can be about."""
        self.same_prepositions = of_type("same")
        self.place_categories = of_type("place_category")
        self.place_features = {IS: of_type("place_is"), HAS: of_type("place_has")}
        self.place_poles = of_type("place_scalar")
        self.place_scalars: tuple[str, ...] = tuple(
            dict.fromkeys(pole_dimension(p) for p in self.place_poles)
        )
        """The place scalars whose poles have words (stage c4c): what tells places apart, what
        a place is described by, and what two places are compared on."""
        self.location_prepositions = tuple(
            f for f in self.pair_prepositions if world.is_location_fluent(f)
        )
        self.entity_pair_prepositions = tuple(
            f for f in self.pair_prepositions if not world.is_location_fluent(f)
        )
        self.backward_prepositions = tuple(
            f for f in self.entity_pair_prepositions if backward_concept(f) in self.named
        )
        """The pair fluents between entities that have a backward word (stage d8b, WM.80): a
        sentence about one has a frame, and ``SOMEOF`` of one can be said."""
        self.state_pair_prepositions = tuple(
            f
            for f in self.entity_pair_prepositions
            if self.truth.can_hold(f) or not self.truth.skips_vacuous
        )
        """The pair fluents between entities with a preposition that a pair state can be about
        (Jon's ruling 3 of WM.76): those of which a pair can ever hold. Of a pair fluent with no
        initial pair and no add anywhere in the world, "the owl was not near the mouse" is
        always true and teaches nothing, so no initial-state sentence and no state item, true
        or false, names it. The pair fluent keeps its preposition and its causal statements."""
        # Phase (d) (stage d9a): the computed facts with a preposition that a computed state
        # can be about, and the adjacency relation between places
        self.computed_prepositions = tuple(
            f
            for f in of_type("computed")
            if world.is_computed_pair(f)
            and (config.propositions.chain_statements or not world.is_chain_fact(f))
        )
        """The computed facts of form 1, 3, or 4 with two arguments that have a preposition
        (stage d9a): ``PARTNERS``, ``VIA``, and ``VIAOF`` facts, never ``SAME`` (a ``same``
        concept), and since stage d11a the chain facts (``CHAIN``), at
        ``propositions.chain_statements``."""
        self.chain_prepositions = tuple(
            f for f in self.computed_prepositions if world.is_chain_fact(f)
        )
        """The chain facts with a preposition that the corpus states (stage d11a, WM.81): as
        computed states and changes, as the asymmetric profile statement, in causal
        statements, and in the chain-inference set."""
        self.with_statable: tuple[str, ...] = tuple(
            label
            for label in world.with_facts_read()
            if config.propositions.with_statements and self._with_expressible(label)
        )
        """The form-2 computed facts that a causal statement can state (stage d11a, WM.213):
        those the dynamics read whose pair fluent has a preposition (its backward word for a
        ``SOMEOF`` fact), whose argument is an entity, and whose feature has a word, at
        ``propositions.with_statements``."""
        self.state_computed_prepositions = tuple(
            f
            for f in self.computed_prepositions
            if not self.truth.skips_vacuous or self.truth.can_ever_hold(f)
        )
        """The computed facts with a preposition that a computed state can be about: those that
        can ever hold by the reachability analysis, under the rule against empty statements
        (WM.92, as Jon's ruling 3 of WM.76 reads it for the pair fluents)."""
        relations = of_type("place_relation")
        self.place_relation: str | None = relations[0] if relations else None
        """The adjacency relation between places, when it has a preposition (stage d9a): what a
        description of a place as a neighbor is about."""
        self.link_symbols: tuple[str, ...] = tuple(
            label
            for label in (
                *self.entity_pair_prepositions,
                *self.same_prepositions,
                *of_type("computed"),
            )
            if self.truth._link_symbol_problem(label) == ""
        )
        """The symbols with a word that a link statement can relate (stage d9b, WM.82): the pair
        fluents between entities with a preposition, the ``SAME`` prepositions on a location
        fluent, and the computed facts between entities with a preposition, in that order; the
        subject's pair fluent is one of the first, the predicate's symbol any of them."""
        self._links: tuple[Proposition, ...] | None = None
        self.place_verbs = of_type("place_event")
        """The place event types that have a word: the moves and the acts a narrative can
        report. Kept apart from ``verbs``, which the relation facts, the causal statements, the
        blocked sentences, and the test sets draw from."""
        self.place_projections = of_type("place_patient_projection")
        # Stage d10: the parts. The shared part properties' adjectives with a word, the gated
        # part property features whose part has a noun and whose adjective has a word, and the
        # counts of the rich kinds of part whose part has a noun; the numbers a count can state
        # are those the language's words say exactly ("only one" always, the bare number word
        # when ``quantifiers.numbers.expresses`` is ``exact``).
        self.part_adjectives = of_type("part_property")
        """The shared part properties (``PARTPROPERTY.<m>``) that have an adjective: the topics
        of the feature documents about parts."""
        self.part_properties = tuple(
            f
            for f in world.part_properties
            if part_and_property(f)[0] in self.features[HAS]
            and part_and_property(f)[1] in self.part_adjectives
        )
        """The gated part property features (``PART.<n>.PARTPROPERTY.<m>``) that the language
        can state: a part property predicate, or a with-phrase with an adjective."""
        self.counts = tuple(
            label for label in world.count_labels if part_of_count(label) in self.features[HAS]
        )
        """The counts (``COUNT.PART.<n>``) whose part has a noun: what a count predicate, or a
        counted with-phrase, is about."""
        numbers = range(1, world.largest_count + 1)
        if config.quantifiers.numbers_expresses != EXACT:
            numbers = range(1, min(1, world.largest_count) + 1)  # "only one" alone says exactly
        self.count_numbers: tuple[int, ...] = tuple(
            n for n in numbers if all(c in self.named for c in count_word_concepts(Count(EXACT, n)))
        )
        """The numbers an exact count can state with the language's words."""
        self.level = {label: info.level for label, info in world.category.items()}
        self.place_level = {label: info.level for label, info in world.place_category.items()}
        self._class_facts: dict[tuple, tuple[Proposition, ...]] = {}
        self._restrictions: dict[CategoryTerm, tuple[Literal, ...]] = {}
        self._clauses: dict[tuple[CategoryTerm, bool], tuple[Clause, ...]] = {}
        self._rules: tuple[Proposition, ...] | None = None
        self.rule_report: dict[str, Any] = {}
        self._causal: tuple[Proposition, ...] | None = None
        self._profiles: tuple[Proposition, ...] | None = None
        self.causal_report: dict[str, Any] = {}
        """The conditional effects of the world's event types, and how many make no conditional
        statement, by reason (stage b3b): ``numeric_condition`` (a numeric threshold literal,
        decision 23), ``patient_relative`` (a fluent or a negated PROPERTY literal of the
        patient's role in a statement about the patient, which an object relative cannot hold),
        ``no_word`` (a literal, an event type, or a pair fluent whose concept has no word), and,
        since stage c4a, ``pair_condition`` (a pair literal in the condition, WM.59). A
        conditional pair effect is stated like any other since stage c5a. The report also
        counts the pair entries of the definition and those that make a statement
        (``pair_entries``)."""
        self._partners: dict[str, tuple[str, ...]] = {}

    # Categories of entities and of places (stage c5b) -------------------------------------------

    def is_place_category(self, category: str) -> bool:
        """Whether a label is a category of places, by the declared category prefixes of the
        sorts (stage d1): a topic of category documents and the subject of class-level facts
        since stage c5b."""
        return self.world.sorts.category_sort(category) == PLACE_SORT

    def categories_like(self, category: str) -> tuple[str, ...]:
        """The named categories of the tree a category belongs to: the categories of places for
        a category of places, the categories of entities otherwise."""
        return self.place_categories if self.is_place_category(category) else self.categories

    def level_of(self, category: str) -> int:
        """A category's level in its own tree."""
        if self.is_place_category(category):
            return self.place_level[category]
        return self.level[category]

    def expressible(self, proposition: Proposition) -> bool:
        """Whether every concept the proposition needs has a word."""
        return all(label in self.named for label in proposition.concepts(self.world))

    def restates_part(self, term: CategoryTerm, predicate: Predicate) -> bool:
        """Whether a class-level fact about a term would say again, or contradict, what the
        term's restriction says of a kind of part (stage d10): the kind of part itself after a
        with-phrase about a property or a count of it ("birds with long wings have wings"), the
        same part property ("birds with long wings have long wings"), or a count of a kind of
        part the restriction counts ("birds with two wings have two wings"). A with-phrase that
        names the part, or counts it, before a property of it ("dogs with tails have long
        tails", "birds with two wings have long wings") states something, and so does a count
        after a property. A plain part literal is left as it was before this stage ("birds with
        wings have wings" was a candidate, and the corpus with the part settings off is the
        corpus of before)."""
        for literal in term.restriction:
            if literal.counted:
                if predicate.kind == COUNT_KIND and predicate.label == literal.feature:
                    return True
                named = part_of_count(literal.feature)
            elif is_part_property(literal.feature):
                if predicate.kind == PART_PROPERTY_KIND and predicate.label == literal.feature:
                    return True
                named = part_and_property(literal.feature)[0]
            else:
                continue
            if predicate.kind == HAS and predicate.label == named:
                return True
        return False

    def avoided_features(self, predicate: Predicate) -> tuple[str, ...]:
        """The features a mention of a sentence's subject must not state as a modifier, because
        the sentence says them: the predicate's own label; for a comparative, the poles of its
        dimension; and (stage d10) for a part property or a count, its kind of part ("the owl
        with wings had long wings"), and for a kind of part, its count and its part properties
        ("the dog with three legs had legs")."""
        label = predicate.label
        if predicate.kind == COMPARATIVE:
            return (f"{label}.{HIGH}", f"{label}.{LOW}")
        if predicate.kind == COUNT_KIND:
            return (label, part_of_count(label))
        if predicate.kind == PART_PROPERTY_KIND:
            return (label, part_and_property(label)[0])
        if predicate.kind == HAS:
            properties = tuple(p for p in self.part_properties if part_and_property(p)[0] == label)
            return (label, f"{COUNT_MARK}{label}", *properties)
        return (label,)

    # Class level -----------------------------------------------------------------------------

    def class_predicates(
        self, category: str, patients: tuple[str, ...] | None = None
    ) -> list[Predicate]:
        """Every predicate that a sentence about a category could have: features, one-place
        capacities, patient capacities, scalar poles, membership in a category at the same level
        or above, and a two-place event type with a patient category (every named category, or
        ``patients``)."""
        if self.is_place_category(category):
            # a category of places (stage c5b, ``WORLD_PHASE_C.md``, "Places in documents"):
            # its place properties and parts, the place patient capacities, the place poles
            # against its comparison class, and membership in a category of places at the same
            # level or above; a place is the agent of no event type
            predicates = [
                Predicate(kind, f) for kind in (IS, HAS) for f in self.place_features[kind]
            ]
            predicates += [Predicate(PROJECTION, p) for p in self.place_projections]
            comparison = self.comparison_class(category)
            predicates += [
                Predicate(COMPARISON, p, comparison=comparison) for p in self.place_poles
            ]
            level = self.place_level[category]
            predicates += [
                Predicate(MEMBER, c)
                for c in self.place_categories
                if c != category and self.place_level[c] <= level
            ]
            return predicates
        predicates = [Predicate(kind, f) for kind in (IS, HAS, CAN) for f in self.features[kind]]
        if self.config.propositions.part_class_facts:
            predicates += self.part_predicates()
        predicates += [Predicate(PROJECTION, p) for p in self.projections]
        if category != THING:
            comparison = self.comparison_class(category)
            predicates += [Predicate(COMPARISON, p, comparison=comparison) for p in self.poles]
            level = self.level[category]
            predicates += [
                Predicate(MEMBER, c)
                for c in self.categories
                if c != category and self.level[c] <= level
            ]
        for verb in self.verbs:
            for patient in self.categories if patients is None else patients:
                predicates.append(Predicate(VERB, verb, CategoryTerm(patient)))
        return predicates

    def _with_expressible(self, label: str) -> bool:
        """Whether a form-2 fact has the words of its statement (stage d11a): the pair fluent's
        preposition (or backward word), the generic noun of the partner's sort, and the
        feature's word (a part noun and its shared adjective for a part property)."""
        world = self.world
        if world.signature(label)[0] != ENTITY_SORT:
            return False  # said of a place, which is never a subject
        fluent, backward, feature = with_parts(label)
        if backward:
            if fluent not in self.backward_prepositions:
                return False
        elif fluent not in self.pair_prepositions:
            return False
        needed = list(part_and_property(feature)) if is_part_property(feature) else [feature]
        if world.signature(fluent)[0 if backward else 1] == PLACE_SORT:
            needed.append(SOMEPLACE)
        return all(c in self.named for c in needed)

    def arrangement_predicates(self) -> list[Predicate]:
        """The arrangement nouns as predicates (stage d10b, WM.87): one for each arrangement
        fact with a noun, at ``propositions.arrangement_statements``; off, none, and the
        corpus says the facts with their adjectives alone."""
        if not self.config.propositions.arrangement_statements:
            return []
        return [Predicate(ARRANGEMENT, fact) for fact in self.arrangement_facts]

    def part_predicates(self, instance: str | None = None) -> list[Predicate]:
        """The predicates about parts (stage d10): a part property predicate for every gated
        part property the language can state, and a count predicate for every count and every
        number the words say exactly; for an instance, the one count it has of each kind of
        part, when it has the part at all."""
        predicates = [Predicate(PART_PROPERTY_KIND, f) for f in self.part_properties]
        for label in self.counts:
            if instance is None:
                numbers: tuple[int, ...] = self.count_numbers
            else:
                index = self.truth.instance_index[instance]
                number = int(self.world.count_column(label)[index])
                numbers = (number,) if number in self.count_numbers else ()
            predicates += [Predicate(COUNT_KIND, label, count=Count(EXACT, n)) for n in numbers]
        return predicates

    def class_fact(
        self, subject: CategoryTerm, predicate: Predicate, negative: bool = False
    ) -> Proposition | None:
        """The strongest true proposition that the language can state, asserting a predicate of
        a subject, or denying it with ``negative``; None when there is none. A scalar pole takes
        no quantifier; membership takes a universal; a count (stage d10) is never negated."""
        if predicate.kind == COMPARISON:
            options: tuple[tuple[str | None, bool], ...] = ((None, not negative),)
        elif predicate.kind == COMPARATIVE:
            if negative:
                return None  # a comparative is never negated: it is said the other way round
            options = ((None, True),)
        elif predicate.kind == COUNT_KIND:
            if negative:
                return None  # a count says the number the members have
            options = _POSITIVE_OPTIONS
        elif predicate.kind == MEMBER:
            options = ((NEC_NO, True), (NO, True)) if negative else ((NEC_ALL, True), (ALL, True))
        else:
            options = _NEGATIVE_OPTIONS if negative else _POSITIVE_OPTIONS
        for quantifier, polarity in options:
            candidate = Proposition(CLASS, subject, predicate, polarity, quantifier)
            if not self.expressible(candidate):
                return None
            grounded = self.truth.grounded(candidate)
            if grounded is not None:
                return grounded
        return None

    def class_facts(
        self,
        subject: CategoryTerm | str,
        negative: bool = False,
        patients: tuple[str, ...] | None = None,
    ) -> tuple[Proposition, ...]:
        """The strongest true proposition for every predicate, about a category or a category
        term, in the order of :meth:`class_predicates`."""
        term = CategoryTerm(subject) if isinstance(subject, str) else subject
        key = (term, negative, patients)
        if key not in self._class_facts:
            facts = [
                self.class_fact(term, predicate, negative)
                for predicate in self.class_predicates(term.category, patients)
            ]
            self._class_facts[key] = tuple(f for f in facts if f is not None)
        return self._class_facts[key]

    def patient_facts(
        self, category: str, negative: bool = False, agents: tuple[str, ...] | None = None
    ) -> tuple[Proposition, ...]:
        """The strongest true relation facts with a category as the patient, for every two-place
        event type and every agent category (every named category, or ``agents``)."""
        patient = CategoryTerm(category)
        facts = []
        for verb in self.verbs:
            for agent in self.categories if agents is None else agents:
                fact = self.class_fact(
                    CategoryTerm(agent), Predicate(VERB, verb, patient), negative
                )
                if fact is not None:
                    facts.append(fact)
        return tuple(facts)

    # Instance level --------------------------------------------------------------------------

    def instance_predicates(
        self, instance: str, patients: tuple[str, ...] | None = None
    ) -> list[Predicate]:
        """Every predicate that a sentence about an instance could have: features, one-place
        capacities, patient capacities, scalar poles against every named category the instance
        is below, membership in a category, and a two-place event type with a patient instance
        (every other instance, or ``patients``)."""
        index = self.truth.instance_index[instance]
        predicates = [Predicate(kind, f) for kind in (IS, HAS, CAN) for f in self.features[kind]]
        if self.config.propositions.part_descriptions:
            predicates += self.part_predicates(instance)
        predicates += [Predicate(PROJECTION, p) for p in self.projections]
        path = [c for c in self.truth.paths[index] if c in self.named]
        predicates += [Predicate(COMPARISON, p, comparison=c) for p in self.poles for c in path]
        predicates += [Predicate(MEMBER, c) for c in self.categories]
        others = self.world.instances if patients is None else patients
        for verb in self.verbs:
            predicates += [Predicate(VERB, verb, other) for other in others if other != instance]
        return predicates

    def instance_fact(
        self, instance: str, predicate: Predicate, negative: bool = False
    ) -> Proposition | None:
        """The true proposition that asserts a predicate of an instance, or denies it with
        ``negative``; None when it is false."""
        candidate = Proposition(INSTANCE, instance, predicate, not negative)
        if not self.expressible(candidate):
            return None
        return self.truth.grounded(candidate)

    def instance_facts(
        self, instance: str, negative: bool = False, patients: tuple[str, ...] | None = None
    ) -> tuple[Proposition, ...]:
        """Every true proposition about an instance, in the order of
        :meth:`instance_predicates`."""
        facts = [
            self.instance_fact(instance, predicate, negative)
            for predicate in self.instance_predicates(instance, patients)
        ]
        return tuple(f for f in facts if f is not None)

    # Places, and pairs at a time point (stage c4c) ----------------------------------------------

    def place_predicates(self, place: str, others: Sequence[str] = ()) -> list[Predicate]:
        """Every predicate that a description of a place could have (Jon's ruling 3 of WM.73):
        its place properties and parts, a place pole against every named category of places it
        is below, and membership in a category of places; and (stage d9a) its adjacency to each
        of ``others``, other places of the scene, when the adjacency relation has a
        preposition."""
        predicates = [Predicate(IS, f) for f in self.place_features[IS]]
        predicates += [Predicate(HAS, f) for f in self.place_features[HAS]]
        path = [c for c in self.world.place_path(place) if c in self.named]
        predicates += [
            Predicate(COMPARISON, p, comparison=c) for p in self.place_poles for c in path
        ]
        predicates += [Predicate(MEMBER, c) for c in self.place_categories]
        if self.place_relation is not None:
            predicates += [
                Predicate(PLACE_RELATION, self.place_relation, other)
                for other in others
                if other != place
            ]
        return predicates

    def place_facts(
        self, place: str, negative: bool = False, others: Sequence[str] = ()
    ) -> tuple[Proposition, ...]:
        """Every true proposition about a place, in the order of :meth:`place_predicates`."""
        facts = [
            self.instance_fact(place, predicate, negative)
            for predicate in self.place_predicates(place, others)
        ]
        return tuple(f for f in facts if f is not None)

    def draw_place(
        self, rng: np.random.Generator, place: str, others: Sequence[str] = ()
    ) -> Proposition | None:
        """One true instance-level proposition about a place, negative at the instance-level
        negation rate, as :meth:`draw_instance` draws one about an entity. With ``others``
        (stage d9a, ``propositions.neighbor_statements``), the place's adjacency to each of them
        is in the pool, true for a neighbor and false for another place."""
        negative = rng.random() < self.config.propositions.negation_rate[INSTANCE]
        pool = self.place_facts(place, negative, others) or self.place_facts(
            place, not negative, others
        )
        if not pool:
            return None
        return pool[int(rng.integers(len(pool)))]

    def computed_predicates(self, others: Sequence[str], places: Sequence[str]) -> list[Predicate]:
        """The computed-state predicates a sentence about a participant could have (stage d9a):
        each computed fact with a preposition (:attr:`state_computed_prepositions`) toward each
        of ``others`` when its second argument is an entity, or toward each of ``places`` when
        it is a place, by the signature."""
        world = self.world
        predicates: list[Predicate] = []
        for label in self.state_computed_prepositions:
            targets = places if world.signature(label)[1] == PLACE_SORT else others
            predicates += [Predicate(COMPUTED_STATE, label, target) for target in targets]
        return predicates

    def pair_predicates(self, others: Sequence[str], places: Sequence[str]) -> list[Predicate]:
        """The pair-state predicates a sentence about a participant could have (stage c4c): a
        pair fluent between entities with a preposition toward each of ``others``, a location
        fluent with a preposition toward each of ``places``, and ``SAME`` with a preposition
        toward each of ``others``; in that order. A pair fluent between entities that can never
        hold gives none (Jon's ruling 3 of WM.76)."""
        predicates = [
            Predicate(PAIR_STATE, fluent, other)
            for fluent in self.state_pair_prepositions
            for other in others
        ]
        predicates += [
            Predicate(PAIR_STATE, fluent, place)
            for fluent in self.location_prepositions
            for place in places
        ]
        predicates += [
            Predicate(PAIR_STATE, same, other)
            for same in self.same_prepositions
            for other in others
        ]
        return predicates

    # Restricted subjects ---------------------------------------------------------------------

    def restriction_options(self, term: CategoryTerm) -> tuple[Literal, ...]:
        """The literals that can restrict a category term further: the PROPERTY and PART
        literals, positive and negative, and the scalar poles, that some members satisfy and not
        all."""
        if term not in self._restrictions:
            truth, world = self.truth, self.world
            members = truth.members(term)
            stated = {literal.feature for literal in term.restriction}
            options: list[Literal] = []
            if self.is_place_category(term.category):
                # a category of places (stage c5b): its place properties and parts, positive
                # and negative, and its place poles, that some of its places satisfy and not all
                for feature in self.place_features[IS] + self.place_features[HAS]:
                    if feature in stated:
                        continue
                    count = int(world.place_column(feature)[members].sum())
                    if 0 < count < len(members):
                        options += [Literal(feature), Literal(feature, False)]
                for pole in self.place_poles:
                    if pole in stated:
                        continue
                    mask = truth.place_pole_mask(pole, term.category)[0]
                    if 0 < int(mask[members].sum()) < len(members):
                        options.append(Literal(pole))
                self._restrictions[term] = tuple(options)
                return self._restrictions[term]
            for feature in self.features[IS] + self.features[HAS]:
                if feature in stated:
                    continue
                count = int(world.column(feature)[members].sum())
                if 0 < count < len(members):
                    options += [Literal(feature), Literal(feature, False)]
            if self.config.propositions.part_class_facts:
                # the part literals (stage d10): a part property, positive, "owls with long
                # wings", and an exact count, "dogs with three legs", that some members satisfy
                # and not all
                for feature in self.part_properties:
                    if feature in stated:
                        continue
                    count = int(world.column(feature)[members].sum())
                    if 0 < count < len(members):
                        options.append(Literal(feature))
                for label in self.counts:
                    if label in stated:
                        continue
                    counts = world.count_column(label)[members]
                    for number in self.count_numbers:
                        count = int((counts == number).sum())
                        if 0 < count < len(members):
                            options.append(Literal(label, True, Count(EXACT, number)))
            for pole in self.poles:
                if pole in stated:
                    continue
                mask = truth.pole_mask(pole, term.category)[0]
                if 0 < int(mask[members].sum()) < len(members):
                    options.append(Literal(pole))
            self._restrictions[term] = tuple(options)
        return self._restrictions[term]

    def draw_restriction(self, rng: np.random.Generator, term: CategoryTerm) -> CategoryTerm | None:
        """The term with one more literal in its restriction ("red penguins"): negative at the
        class-level negation rate, and drawn among the literals that some members satisfy and
        not all. None when there is none."""
        options = self.restriction_options(term)
        if not options:
            return None
        negative = rng.random() < self.config.propositions.negation_rate[CLASS]
        pool = [x for x in options if x.positive != negative] or list(options)
        literal = pool[int(rng.integers(len(pool)))]
        return CategoryTerm(term.category, term.restriction + (literal,), term.clauses)

    def clause_options(self, term: CategoryTerm, object_relative: bool) -> tuple[Clause, ...]:
        """The relative clauses that can restrict a category term: those that some members
        satisfy and not all. A subject relative holds a one-place event type ("that can swim")
        or a two-place event type with a patient category ("that eat mice"). An object relative
        holds a two-place event type with an agent category ("that owls eat")."""
        key = (term, object_relative)
        if key not in self._clauses:
            truth, world = self.truth, self.world
            members = truth.members(term)
            total = len(members)
            options: list[Clause] = []
            if not object_relative:
                for feature in self.features[CAN]:
                    count = int(world.column(feature)[members].sum())
                    if 0 < count < total:
                        options.append(Clause(CAN, feature))
            for verb in self.verbs:
                matrix = truth.matrix(verb)
                block = matrix[:, members].T if object_relative else matrix[members]
                for category in self.categories:
                    others = truth.members(CategoryTerm(category))
                    count = int(block[:, others].any(axis=1).sum())
                    if 0 < count < total:
                        other = CategoryTerm(category)
                        if object_relative:
                            options.append(Clause(VERB, verb, agent=other))
                        else:
                            options.append(Clause(VERB, verb, patient=other))
            self._clauses[key] = tuple(options)
        return self._clauses[key]

    def draw_clause(
        self, rng: np.random.Generator, term: CategoryTerm, depth: int = 1
    ) -> CategoryTerm | None:
        """The term with a restrictive relative clause. The clause is an object relative with
        probability ``mention.relative_clauses.object_share``, and a subject relative otherwise:
        a one-place event type or a two-place one, each kind with the same chance. When the
        drawn kind has no clause, the other kind is used. The other category of a two-place
        event type can take a relative clause of its own, at the rate, up to ``max_depth``.
        None when the term has a clause already, or when no clause restricts it."""
        settings = self.config.mention.relative_clauses
        if term.clauses or depth > settings.max_depth:
            return None
        if self.is_place_category(term.category):
            return None  # a category of places takes no relative clause (stage c5b)
        negated = any(
            not x.positive and x.feature.startswith(PROPERTY_PREFIX) for x in term.restriction
        )
        as_object = rng.random() < settings.object_share and not negated
        total = len(self.truth.members(term))
        for object_relative in (as_object, not as_object):
            if object_relative and negated:
                continue  # the negated PROPERTY literals need a subject relative to join
            options = self.clause_options(term, object_relative)
            if not options:
                continue
            groups = [
                [c for c in options if c.kind == CAN],
                [c for c in options if c.kind == VERB],
            ]
            groups = [group for group in groups if group]
            group = groups[int(rng.integers(len(groups)))]
            clause = group[int(rng.integers(len(group)))]
            if clause.other is not None and rng.random() < settings.rate:
                inner = self.draw_clause(rng, clause.other, depth + 1)
                if inner is not None:
                    deeper = (
                        Clause(VERB, clause.label, agent=inner)
                        if object_relative
                        else Clause(VERB, clause.label, patient=inner)
                    )
                    candidate = CategoryTerm(term.category, term.restriction, (deeper,))
                    if 0 < len(self.truth.members(candidate)) < total:
                        clause = deeper
            return CategoryTerm(term.category, term.restriction, (clause,))
        return None

    # Comparisons -----------------------------------------------------------------------------

    def comparison_class(self, category: str) -> str:
        """The comparison class of a class-level pole of a category (CG.3): the ancestor
        ``scalar_adjectives.class_levels_up`` levels above it, or ``ENTITY`` when the tree runs
        out (a top-level category, at the default of 1)."""
        up = self.config.class_levels_up
        if self.is_place_category(category):
            # a category of places (stage c5b): its ancestor in the place tree, or EVERYPLACE
            path = self.world.place_category[category].path
            return path[-1 - up] if len(path) > up else EVERYPLACE
        path = self.world.category[category].path
        return path[-1 - up] if len(path) > up else ENTITY

    def comparison_fact(self, a: str, b: str, dimension: str) -> Proposition | None:
        """The true comparison fact between two categories on a scalar: ``GREATER`` of the
        mean of ``a`` over the mean of ``b``, or the other way round; None when the means are
        equal, or when the language cannot state it."""
        for first, second in ((a, b), (b, a)):
            candidate = Proposition(
                CLASS, CategoryTerm(first), Predicate(COMPARATIVE, dimension, CategoryTerm(second))
            )
            if not self.expressible(candidate):
                return None
            grounded = self.truth.grounded(candidate)
            if grounded is not None:
                return grounded
        return None

    def instance_comparison(self, x: str, y: str, dimension: str) -> Proposition | None:
        """The true comparative between two instances on a scalar, or (stage c4c) between two
        places on a place scalar: ``GREATER`` of ``x`` over ``y``, or the other way round; None
        when the values are equal, or when the language cannot state it."""
        for first, second in ((x, y), (y, x)):
            candidate = Proposition(INSTANCE, first, Predicate(COMPARATIVE, dimension, second))
            if not self.expressible(candidate):
                return None
            grounded = self.truth.grounded(candidate)
            if grounded is not None:
                return grounded
        return None

    def instance_comparison_at(
        self, x: str, y: str, fluent: str, scene: str, time: str
    ) -> Proposition | None:
        """The true comparative between two participants of a scene on a numeric fluent at a
        time point (stage b3b): ``GREATER`` of ``x`` over ``y``, or the other way round, under
        ``HOLDS``; None when the values are equal, or when the language cannot state it."""
        tense = self.config.propositions.event_tense
        for first, second in ((x, y), (y, x)):
            candidate = Proposition(
                STATE,
                first,
                Predicate(COMPARATIVE, fluent, second),
                scene=scene,
                time=time,
                tense=tense,
            )
            if not self.expressible(candidate):
                return None
            grounded = self.truth.grounded(candidate)
            if grounded is not None:
                return grounded
        return None

    def numeric_pole_predicates(self) -> list[Predicate]:
        """The predicates of the numeric poles with words, against the range (stage b3b)."""
        return [Predicate(COMPARISON, pole, comparison=RANGE) for pole in self.numeric_poles]

    def comparison_partners(self, topic: str) -> tuple[str, ...]:
        """The categories a document about ``topic`` compares it with
        (``documents.comparison_partners``): its siblings with a word (``siblings``, the
        default), as many thematic partners, at least one (``thematic``: the other named
        categories of the topic's level that are not its siblings, in order of the mean thematic
        relatedness of their leaves to the topic's leaves, ties in tree order), or both
        (``both``, the pool of stage b3a). Empty when no other category of the level has a
        word."""
        if topic not in self._partners and self.is_place_category(topic):
            # a category of places (stage c5b) is compared with its siblings with a word,
            # whatever the setting: thematic relatedness is a relation between entity leaves
            parent = self.world.place_category[topic].parent
            self._partners[topic] = tuple(
                c
                for c in self.place_categories
                if c != topic
                and parent is not None
                and self.world.place_category[c].parent == parent
            )
        if topic not in self._partners:
            world = self.world
            info = world.category[topic]
            siblings = [
                c
                for c in self.categories
                if c != topic
                and info.parent is not None
                and world.category[c].parent == info.parent
            ]
            others = [
                c
                for c in self.categories
                if c != topic and c not in siblings and self.level[c] == info.level
            ]
            leaf_index = {leaf: i for i, leaf in enumerate(world.leaves)}

            def leaves_below(category: str) -> list[int]:
                return [
                    leaf_index[leaf]
                    for leaf in world.leaves
                    if category in world.category[leaf].path
                ]

            own = leaves_below(topic)

            def relatedness(category: str) -> float:
                rows = leaves_below(category)
                if not own or not rows:
                    return 0.0
                return float(world.thematic[np.ix_(own, rows)].mean())

            ranked = sorted(others, key=lambda c: -relatedness(c))
            wanted = max(1, len(siblings))
            setting = self.config.documents.comparison_partners
            partners = siblings if setting != "thematic" else []
            if setting != "siblings":
                partners = partners + ranked[:wanted]
            self._partners[topic] = tuple(partners)
        return self._partners[topic]

    # Rule statements -------------------------------------------------------------------------

    def rule_statements(self, feature: str | None = None) -> tuple[Proposition, ...]:
        """The world's rule statements, in rule order and then term order, or those whose
        predicate is ``feature``: the sufficient conditions for it."""
        if self._rules is None:
            self._rules = self._build_rule_statements()
        if feature is None:
            return self._rules
        return tuple(p for p in self._rules if p.predicate.label == feature)

    def rule_statements_reading(self, feature: str) -> tuple[Proposition, ...]:
        """The rule statements in which a feature appears in the restriction: what the feature
        makes possible. For a kind of part (stage d10), the statements that read its count or
        one of its part properties too ("things with at least two wings can fly")."""
        return tuple(
            p
            for p in self.rule_statements()
            if isinstance(p.subject, CategoryTerm)
            and any(_reads(literal, feature) for literal in p.subject.restriction)
        )

    def _build_rule_statements(self) -> tuple[Proposition, ...]:
        """The rule statements of the entities' rules, with ``THING``, and (stage d8a, Jon's
        ruling WM.78, under ``propositions.rule_statements.places``) those of the place
        taxonomy's rules, with the generic noun for places, ``SOMEPLACE``: "places that are dry
        and not cold are sandy". Each term of a rule's minimal DNF is one statement, a
        sufficient condition for the determined feature, ``nec_all``; the report counts the
        terms skipped by reason, for the entities' rules and for the places' apart."""
        terms = self.world.rule_terms()
        skipped = dict.fromkeys(SKIP_REASONS, 0)
        statements = [
            statement
            for term in terms
            if (statement := self._rule_statement(term, THING, skipped)) is not None
        ]
        self.rule_report = {
            "rules": self.world.rule_count,
            "terms": len(terms),
            "stated": len(statements),
            "skipped": skipped,
        }
        if self.config.propositions.place_rule_statements and self.world.place_rule_count:
            place_terms = self.world.place_rule_terms()
            place_skipped = dict.fromkeys(SKIP_REASONS, 0)
            place_statements = [
                statement
                for term in place_terms
                if (statement := self._rule_statement(term, SOMEPLACE, place_skipped)) is not None
            ]
            self.rule_report["places"] = {
                "rules": self.world.place_rule_count,
                "terms": len(place_terms),
                "stated": len(place_statements),
                "skipped": place_skipped,
            }
            statements += place_statements
        return tuple(statements)

    def _rule_statement(
        self, term: RuleTerm, head: str, skipped: dict[str, int]
    ) -> Proposition | None:
        """The rule statement of one term of a rule's minimal DNF, with ``head`` (``THING`` or
        ``SOMEPLACE``) as its subject's generic noun, or None when the term is skipped, with the
        reason counted in ``skipped``."""
        cap = self.config.propositions.rule_max_literals
        if term.threshold:
            skipped[SKIP_THRESHOLD] += 1
            return None
        if term.reads_parts and not self.config.propositions.part_rule_statements:
            skipped[SKIP_PARTS] += 1
            return None
        if any(not value and is_part_property(label) for label, value in term.literals):
            skipped[SKIP_NEGATIVE_PART_PROPERTY] += 1
            return None
        literals = tuple(Literal(label, value) for label, value in term.literals)
        # a count threshold (stage d10, WM.90): "at least k" when the term needs it, "at most
        # k - 1" when the term needs its absence; k is at least 2, since the taxonomy's
        # thresholds leave out its smallest count (features.count_thresholds)
        for label, threshold, value in term.counts:
            assert threshold >= 2, (label, threshold)
            if value:
                literals += (Literal(label, True, Count(AT_LEAST, threshold)),)
            else:
                literals += (Literal(label, True, Count(AT_MOST, threshold - 1)),)
        if not literals:
            skipped[SKIP_EMPTY_RESTRICTION] += 1
            return None
        if cap is not None and len(literals) > cap:
            skipped[SKIP_MAX_LITERALS] += 1
            return None
        statement = Proposition(
            CLASS,
            CategoryTerm(head, literals),
            Predicate(term.kind, term.output),
            True,
            NEC_ALL,
            rule=(term.output, term.number),
        )
        if not self.expressible(statement):
            skipped[SKIP_NO_WORD] += 1
            return None
        if len(self.truth.members(statement.subject)) == 0:
            skipped[SKIP_NO_INSTANCE] += 1
            return None
        grounded = self.truth.grounded(statement)
        if grounded is None:
            # The term is a sufficient condition, so the statement is true. The truth test
            # fails to confirm it only when the cone is too large to enumerate.
            skipped[SKIP_UNCONFIRMED] += 1
            return None
        return grounded

    # Causal statements -----------------------------------------------------------------------

    @property
    def event_type_labels(self) -> tuple[str, ...]:
        """The event types between entities with a word that a causal statement can be about:
        the one-place event types, then the two-place event types and categories in tree
        order. The causal test sets swap event types among them."""
        return self.features[CAN] + self.verbs

    @property
    def causal_event_types(self) -> tuple[str, ...]:
        """Every event type with a word that a causal statement can be about (stage c5a):
        :attr:`event_type_labels`, then the place event types with a verb."""
        return self.event_type_labels + self.place_verbs

    def causal_statements(
        self,
        event_type: str | None = None,
        fluent: str | None = None,
        kind: str | None = None,
        pair_fluent: str | None = None,
    ) -> tuple[Proposition, ...]:
        """Every true causal statement that the language can state, or those about an event
        type (or category), about a fluent, or of one kind (``effect`` or ``precondition``):
        for each event type with a word, each role, each base fluent with a word, and each
        value, the effect statement and the precondition statement that the definition makes
        true; then the numeric effect statements; then (stage c5a) the statements with pair
        literals. ``pair_fluent`` gives the statements about a pair fluent (stage c5b): those
        whose literal is a pair of it, ``SAME`` on it, or ``SOME`` of it, the content of a
        document about the pair fluent."""
        if self._causal is None:
            self._causal = self._build_causal_statements()
        return tuple(
            p
            for p in self._causal
            if (event_type is None or p.subject.event_type == event_type)
            and (fluent is None or p.predicate.label == fluent)
            and (kind is None or p.predicate.kind == kind)
            and (
                pair_fluent is None
                or (
                    p.predicate.pair_literal
                    and pair_fluent_of_label(p.predicate.label) == pair_fluent
                )
            )
        )

    def _conditions(
        self, records: list[Any], role: str, fluent: str, value: bool | None, direction: str | None
    ) -> list[tuple[Condition, ...]]:
        """The distinct conditions under which the effects of the given event-type records set
        the fluent of the role to the value (or move it in the direction, or, stage c5a, add
        or delete the pair), the empty condition first when some effect is unconditional, then
        in one order. An effect under a numeric threshold condition gives none (decision 23),
        unless the threshold is the language's cut, when the condition is the numeric pole
        (WM.35); an effect under a pair condition gives none (WM.59)."""
        found: list[tuple[Condition, ...]] = []
        symmetric, included = self.truth.symmetric_pairs, self.truth.included_pairs
        for record in records:
            for effect in record.effects:
                if not effect_states(effect, role, fluent, value, direction, symmetric, included):
                    continue
                condition = self.truth.condition_of(effect)
                if condition is not None and condition not in found:
                    found.append(condition)
        return sorted(found, key=lambda c: (len(c), [x.sort_key for x in c]))

    def _causal_entries(self, arity: int) -> list[tuple[str, str, bool | None, str | None]]:
        """The entries a causal statement about one role could state, as ``(kind, fluent,
        value, direction)``, in the order of the statements: the base fluents with a word, each
        value, an effect and a precondition; the numeric fluents with words, each direction;
        then (stage c5a) the pair literals: each pair fluent with a preposition, each value, an
        effect and a precondition (two participants); each ``SAME`` preposition, each value, a
        precondition (two participants); and ``SOME`` of each pair fluent between entities with
        a preposition, each value, a precondition. Since stage d9b (WM.79, WM.82), at their
        switches: each computed fact with a preposition, each value, a precondition (two
        participants); and the automatic ending, an effect with the value false on ``SOME`` of
        each pair fluent between entities with a preposition and on ``SOMEOF`` of each with a
        backward word."""
        entries: list[tuple[str, str, bool | None, str | None]] = []
        for fluent in self.base_fluents:
            for value in (True, False):
                entries += [(kind, fluent, value, None) for kind in CAUSAL_KINDS]
        for fluent in self.numeric_fluents:
            entries += [(EFFECT, fluent, None, d) for d in EFFECT_DIRECTIONS]
        if arity > 1:
            for fluent in self.pair_prepositions:
                for value in (True, False):
                    entries += [(kind, fluent, value, None) for kind in CAUSAL_KINDS]
            for same in self.same_prepositions:
                entries += [(PRECONDITION, same, value, None) for value in (True, False)]
        for fluent in self.entity_pair_prepositions:
            entries += [
                (PRECONDITION, f"{SOME_PREFIX}{fluent}", value, None) for value in (True, False)
            ]
        # SOMEOF of each pair fluent between entities with a backward word, each value, a
        # precondition (stage d8b, WM.80): "things that drink are below some things before"
        for fluent in self.backward_prepositions:
            entries += [
                (PRECONDITION, f"{SOMEOF_PREFIX}{fluent}", value, None) for value in (True, False)
            ]
        settings = self.config.propositions
        if arity > 1 and settings.computed_causal_statements:
            # the computed facts with a preposition (stage d9b, WM.79), each value, a
            # precondition between the two participants: "things that go to places are next to
            # them before"; no effect writes a computed fact; since stage d11a the chain facts
            # among them ("things that things pick up are not above them before")
            for fact in self.computed_prepositions:
                entries += [(PRECONDITION, fact, value, None) for value in (True, False)]
        # the form-2 facts the dynamics read (stage d11a, WM.213), each value, a precondition
        # about one role: "things that chase things are near no things with wings before"
        for fact in self.with_statable:
            entries += [(PRECONDITION, fact, value, None) for value in (True, False)]
        if settings.ending_statements:
            # the automatic ending (stage d9b, WM.82): an effect, the value false, on SOME of
            # each pair fluent between entities with a preposition ("become near no things"),
            # and on SOMEOF of each with a backward word ("become held by no things")
            for fluent in self.entity_pair_prepositions:
                entries.append((EFFECT, f"{SOME_PREFIX}{fluent}", False, None))
            for fluent in self.backward_prepositions:
                entries.append((EFFECT, f"{SOMEOF_PREFIX}{fluent}", False, None))
        return entries

    def _build_causal_statements(self) -> tuple[Proposition, ...]:
        truth, world = self.truth, self.world
        definition = world.definition
        statements: list[Proposition] = []
        for label in self.causal_event_types:
            records = [definition.event_type(leaf) for leaf in world.event_types_below(label)]
            roles = truth.roles_of(label)
            if world.is_place_event_type(label):
                roles = roles[:1]  # a statement about a place event type is about its agent
            for role in roles:
                for kind, fluent, value, direction in self._causal_entries(
                    len(truth.roles_of(label))
                ):
                    if self.mirror(role, fluent):
                        continue  # the statement about the agent says it (WM.75)
                    if kind == PRECONDITION:
                        conditions: list[tuple[Condition, ...]] = [()]
                    else:
                        conditions = self._conditions(records, role, fluent, value, direction)
                    for condition in conditions:
                        term = EventTerm(label, role, condition)
                        if not realizable_condition(term):
                            continue
                        if not truth.has_entry(
                            label, kind, role, fluent, value, direction, condition
                        ):
                            continue
                        candidate = Proposition(
                            CLASS,
                            term,
                            Predicate(kind, fluent, value=value, direction=direction),
                            True,
                            NEC_ALL,
                        )
                        if not self.expressible(candidate):
                            continue
                        grounded = truth.grounded(candidate)
                        if grounded is not None:
                            statements.append(grounded)
        self.causal_report = self._conditional_report(statements)
        self.causal_report["pair_entries"] = self._pair_entry_report(statements)
        return tuple(statements)

    def mirror(self, role: str, label: str) -> bool:
        """Whether the causal statement about a role's pair literal is a mirror statement
        (Jon's ruling 4 of WM.75, stage c5b): a pair on a symmetric pair fluent, or ``SAME``,
        said about the patient. The symmetric meaning already carries it, so the statement is
        made in one direction only, with the agent as its subject; the mirror stays true by the
        truth test, and is not enumerated or stated."""
        if role == AGENT or not is_pair_literal_label(label):
            return False
        if is_some_label(label) or is_someof_label(label) or is_with_label(label):
            return False  # about one role's partners: no mirror
        return self.truth.symmetric(label)  # the declared symmetry, SAME's included (stage d1)

    def _stated_role(self, role: str, label: str) -> str:
        """The role that the statement of a pair entry is about: the entry's first argument,
        or the agent for a symmetric pair or ``SAME``, whose one statement is about the agent
        (WM.75)."""
        return AGENT if self.mirror(role, label) else role

    def _event_types_with_events(self) -> tuple[str, ...]:
        """The event types that have events: the two-place leaves, the one-place event types,
        and (stage c5a) the place event types with dynamics."""
        world = self.world
        return (
            world.binary_leaves
            + world.unary
            + tuple(label for label in world.place_event_types if world.event_names(label))
        )

    def _conditional_report(self, statements: list[Proposition]) -> dict[str, Any]:
        """The conditional effects of the event types that have events, and those that make no
        conditional statement about their own event type, by reason."""
        definition = self.world.definition
        stated = {
            (p.subject.event_type, p.subject.role, p.predicate.label, p.subject.condition)
            for p in statements
            if isinstance(p.subject, EventTerm) and p.subject.condition
        }
        reasons = {
            "numeric_condition": 0,
            "patient_relative": 0,
            "no_word": 0,
            "pair_condition": 0,
        }
        total = made = 0
        for label in self._event_types_with_events():
            for effect in definition.event_type(label).effects:
                if not effect.condition:
                    continue
                total += 1
                if any(lit.pair for lit in effect.condition):
                    reasons["pair_condition"] += 1  # a pair literal in the condition (WM.59)
                    continue
                condition = self.truth.condition_of(effect)
                if condition is None:
                    reasons["numeric_condition"] += 1  # a threshold not at a cut (WM.35)
                    continue
                term = EventTerm(label, effect.role, condition)
                if not realizable_condition(term):
                    reasons["patient_relative"] += 1
                    continue
                if (label, effect.role, effect.fluent, condition) in stated:
                    made += 1
                else:
                    reasons["no_word"] += 1
        return {"conditional_effects": total, "stated": made, "unstated": reasons}

    def _pair_entry_report(self, statements: list[Proposition]) -> dict[str, Any]:
        """The pair entries of the event types that have events (stage c5a): their pair
        effects and pair precondition literals, compiled literals included, and how many make
        a statement about their own event type, with the others by reason: ``someof`` (a
        ``SOMEOF`` literal on a pair fluent without a backward word, WM.55 and WM.80),
        ``computed`` (a computed literal of a fact without a preposition, or a form-2 or chain
        literal, stage d2; since stage d9b a computed literal of a fact with a preposition is
        stated, at ``propositions.computed_causal_statements``), ``ending`` (an automatic
        ending that guarantees no statement, stage d9b: one on a pair fluent whose partner the
        move may carry along, or by a link other than a scope; the endings that guarantee one
        are stated at ``propositions.ending_statements``), ``pair_condition`` (an effect under a
        pair condition,
        WM.59), ``numeric_condition`` and ``patient_relative`` (as for any conditional effect),
        ``never_holds`` (the stage d11b follow-up, Jon's ruling WM.227: the literal's symbol can
        never hold, so that the statement is empty under ``propositions.vacuous: skip``), and
        ``no_word`` (the pair fluent has no preposition, or the event type no verb)."""
        definition = self.world.definition
        stated = {
            (p.subject.event_type, p.subject.role, p.predicate.kind, p.predicate.label,
             p.predicate.value, p.subject.condition)
            for p in statements
            if isinstance(p.subject, EventTerm) and p.predicate.pair_literal
        }  # fmt: skip
        reasons = {
            "someof": 0,
            "computed": 0,
            "ending": 0,
            "pair_condition": 0,
            "numeric_condition": 0,
            "patient_relative": 0,
            "never_holds": 0,
            "no_word": 0,
        }
        effects = literals = made = 0
        skip_never = self.truth.skips_vacuous
        prefix = {
            "pair": "",
            "pair_same": "SAME.",
            "pair_some": SOME_PREFIX,
            "pair_someof": SOMEOF_PREFIX,
        }
        for label in self._event_types_with_events():
            record = definition.event_type(label)
            for literal in record.precondition:
                if not literal.pair:
                    continue
                literals += 1
                if literal.kind not in prefix:
                    # a computed literal (stage d2): since stage d9b the entry of a statement
                    # when its fact has a preposition and two arguments (until stage d8b it
                    # was counted under ``someof``); since stage d11a a form-2 literal is the
                    # entry of a statement when its fact is statable (WM.213), and a chain
                    # literal when its fact has a preposition
                    fact = literal.fact
                    statable = (
                        fact in self.computed_prepositions and literal.second is not None
                    ) or fact in self.with_statable
                    if statable:
                        assert fact is not None
                        key = (label, self._stated_role(literal.first, fact), PRECONDITION,
                               fact, bool(literal.value), ())  # fmt: skip
                        if key in stated:
                            made += 1
                        elif skip_never and not self.truth.causal_symbol_can_hold(fact):
                            reasons["never_holds"] += 1
                        else:
                            reasons["no_word"] += 1
                    else:
                        reasons["computed"] += 1
                    continue
                backward = literal.pair_fluent in self.backward_prepositions
                if literal.kind == "pair_someof" and not backward:
                    reasons["someof"] += 1  # only a backward word says it (stage d8b, WM.80)
                    continue
                name = f"{prefix[literal.kind]}{literal.pair_fluent}"
                key = (
                    label,
                    self._stated_role(literal.first, name),
                    PRECONDITION,
                    name,
                    bool(literal.value),
                    (),
                )
                if key in stated:
                    made += 1
                elif skip_never and not self.truth.causal_symbol_can_hold(name):
                    reasons["never_holds"] += 1
                else:
                    reasons["no_word"] += 1
            for effect in record.effects:
                if not effect.pair:
                    continue
                effects += 1
                if effect.ending:
                    # an automatic ending (stage d9b): the entry of "become near no things"
                    # (and, with a backward word, of the SOMEOF statement) when it guarantees it
                    names = (f"{SOME_PREFIX}{effect.fluent}", f"{SOMEOF_PREFIX}{effect.fluent}")
                    if any((label, effect.role, EFFECT, n, False, ()) in stated for n in names):
                        made += 1
                    elif not any(self.truth.ending_guaranteed(record, effect, n) for n in names):
                        reasons["ending"] += 1
                    else:
                        reasons["no_word"] += 1
                    continue
                if any(lit.pair for lit in effect.condition):
                    reasons["pair_condition"] += 1
                    continue
                condition = self.truth.condition_of(effect)
                if condition is None:
                    reasons["numeric_condition"] += 1
                    continue
                if not realizable_condition(EventTerm(label, effect.role, condition)):
                    reasons["patient_relative"] += 1
                    continue
                key = (
                    label,
                    self._stated_role(effect.role, effect.fluent),
                    EFFECT,
                    effect.fluent,
                    bool(effect.value),
                    condition,
                )
                if key in stated:
                    made += 1
                elif skip_never and not self.truth.causal_symbol_can_hold(effect.fluent):
                    reasons["never_holds"] += 1
                else:
                    reasons["no_word"] += 1
        return {
            "effects": effects,
            "precondition_literals": literals,
            "stated": made,
            "unstated": reasons,
        }

    # Profile statements ----------------------------------------------------------------------

    def profile_statements(self, pair_fluent: str | None = None) -> tuple[Proposition, ...]:
        """The profile statements that the language can state (stage c5a, ruling 5b), or the
        one about a pair fluent: for each symmetric or asymmetric pair fluent between entities
        with a preposition, in label order, the statement of its symmetry, ``nec_all``:
        "things that things are near are near them", "things that things are above are not
        above them". A general pair fluent, a functional or total profile, and a location
        fluent make no statement."""
        if self._profiles is None:
            statements: list[Proposition] = []

            def add(candidate: Proposition) -> None:
                # a pair fluent that can never hold makes its statement true of no pair: it
                # teaches nothing, and is left out (Jon's ruling 2 of WM.75) by the general
                # rule against empty statements (stage d8a, WM.92), in ``Truth.grounded``
                if not self.expressible(candidate):
                    return
                grounded = self.truth.grounded(candidate)
                if grounded is not None:
                    statements.append(grounded)

            for fluent in self.pair_prepositions:
                location = self.world.is_location_fluent(fluent)
                symmetry = self.world.pair_fluent_info[fluent].symmetry
                if symmetry in PROFILE_FORMS and not location:
                    add(
                        Proposition(
                            CLASS,
                            PairTerm(fluent),
                            Predicate(PROFILE, fluent, form=symmetry),
                            True,
                            NEC_ALL,
                        )
                    )
                # the one-partner statements (stage d8b, WM.90): what the functional, total,
                # and backward functional profiles guarantee, as the first argument's partners
                # ("things hold at most one thing", "things are at only one place") and, with
                # the backward word, as the second argument's ("things are held by at most one
                # thing"); a symmetric pair fluent's partners are the same both ways
                for form in COUNT_FORMS:
                    if form == BACKWARD_PARTNERS and (location or self.world.symmetric(fluent)):
                        continue
                    bound = self.truth.partner_bound(fluent, form)
                    if bound is None:
                        continue
                    add(
                        Proposition(
                            CLASS,
                            CategoryTerm(THING),
                            Predicate(PROFILE, fluent, form=form, count=bound),
                            True,
                            NEC_ALL,
                        )
                    )
            # the asymmetric statement of each chain fact with a preposition (stage d11a,
            # WM.81): "things that things are above are not above them"; the law of
            # transitivity is not stated
            for chain in self.chain_prepositions:
                add(
                    Proposition(
                        CLASS,
                        PairTerm(chain),
                        Predicate(PROFILE, chain, form=ASYMMETRIC),
                        True,
                        NEC_ALL,
                    )
                )
            self._profiles = tuple(statements)
        if pair_fluent is None:
            return self._profiles
        # the statements about a pair fluent: its own, and its chain fact's (stage d11a)
        return tuple(
            p for p in self._profiles if pair_fluent_of_label(p.predicate.label) == pair_fluent
        )

    # Link statements (stage d9b) -------------------------------------------------------------

    def link_statements(self, pair_fluent: str | None = None) -> tuple[Proposition, ...]:
        """The link statements that the language can state (stage d9b, ``WORLD_PHASE_D.md``,
        "Class level", WM.82), or those about a pair fluent, at ``propositions.link_statements``:
        for each link of the definition, in label order, whose symbols have words, the
        statement of what it guarantees of every pair, ``nec_all``: an inclusion or a scope as
        "things that hold things are near them" and "things that are near things are at the
        same place as them", and an exclusion, negative, as "things that hold things do not
        chase them", said from both of its sides (its literal stands on both, WM.116). The
        subject is a pair term over the first pair fluent's first arguments, and the predicate
        the second symbol with the bound pronoun. A statement about a pair fluent that can
        never hold is left out by the rule against empty statements (WM.92), as a profile
        statement about one is."""
        if self._links is None:
            statements: list[Proposition] = []
            if self.config.propositions.link_statements:
                for link in self.world.definition.links:
                    sides = [(link.first, link.second)]
                    if link.kind == EXCLUSION_LINK:
                        sides.append((link.second, link.first))
                    for first, second in sides:
                        if first not in self.entity_pair_prepositions:
                            continue
                        if second not in self.link_symbols:
                            continue
                        candidate = Proposition(
                            CLASS,
                            PairTerm(first, FIRST_ARGUMENT),
                            Predicate(LINK, second),
                            link.kind != EXCLUSION_LINK,
                            NEC_ALL,
                        )
                        if not self.expressible(candidate):
                            continue
                        grounded = self.truth.grounded(candidate)
                        if grounded is not None:
                            statements.append(grounded)
            self._links = tuple(statements)
        if pair_fluent is None:
            return self._links
        return tuple(
            p
            for p in self._links
            if isinstance(p.subject, PairTerm) and p.subject.pair_fluent == pair_fluent
        )

    def draw_causal_statement(
        self, rng: np.random.Generator, pool: tuple[Proposition, ...] | None = None
    ) -> Proposition | None:
        """One causal statement, from every one of the world or from ``pool``."""
        pool = self.causal_statements() if pool is None else pool
        if not pool:
            return None
        return pool[int(rng.integers(len(pool)))]

    # Events ----------------------------------------------------------------------------------

    def event_names(self, event: SceneEvent) -> tuple[str, ...]:
        """The labels that have a word and can name an event: its event type, and the
        categories above it, from the event type upward."""
        return tuple(label for label in self.truth.verb_names(event.type) if label in self.named)

    def event_fact(
        self, event: SceneEvent, verb: str | None = None, aspect: str = SIMPLE
    ) -> Proposition | None:
        """The event-level proposition that reports an event, named by its own event type or by
        ``verb``, a category above it, with the report's aspect. None when the name has no
        word, or does not name the event. An event of a place event type (stage c4b) is named
        by its own verb, with the place as its patient."""
        if event.place:
            kind = PLACE_EVENT
        else:
            kind = VERB if event.transitive else CAN
        predicate = Predicate(kind, event.type if verb is None else verb, event.patient)
        candidate = Proposition(
            EVENT,
            event.agent,
            predicate,
            scene=event.scene,
            event=event.label,
            tense=self.config.propositions.event_tense,
            aspect=aspect,
        )
        if not self.expressible(candidate):
            return None
        return self.truth.grounded(candidate)

    def draw_event(
        self, rng: np.random.Generator, event: SceneEvent, aspect: str = SIMPLE
    ) -> Proposition | None:
        """The proposition that reports an event, with its event type named at a level drawn by
        ``mention.event_level_weights`` among the levels that have a word, and the given
        aspect. A level with the weight 0 is never used. None when no level can name the
        event."""
        names = self.event_names(event)
        if not event.transitive or event.place:
            # a one-place event type has one name, and so has a place event type (stage c4b)
            return self.event_fact(event, aspect=aspect) if names else None
        levels = self.config.mention.event_level_weights
        weights = np.array(
            [levels[self.world.event_types[label].level - 1] for label in names], dtype=float
        )
        if weights.sum() == 0:
            return None
        name = names[int(rng.choice(len(names), p=weights / weights.sum()))]
        return self.event_fact(event, name, aspect)

    # Drawing ---------------------------------------------------------------------------------

    def draw_class(
        self,
        rng: np.random.Generator,
        subject: CategoryTerm | str,
        patients: tuple[str, ...] | None = None,
    ) -> Proposition | None:
        """One true class-level proposition about a subject: negative at the class-level
        negation rate. When the subject has no fact of the drawn polarity, the other polarity is
        used."""
        negative = rng.random() < self.config.propositions.negation_rate[CLASS]
        pool = self.class_facts(subject, negative, patients) or self.class_facts(
            subject, not negative, patients
        )
        if not pool:
            return None
        return pool[int(rng.integers(len(pool)))]

    def draw_rule_statement(
        self, rng: np.random.Generator, pool: tuple[Proposition, ...] | None = None
    ) -> Proposition | None:
        """One rule statement, from every rule statement of the world or from ``pool``."""
        pool = self.rule_statements() if pool is None else pool
        if not pool:
            return None
        return pool[int(rng.integers(len(pool)))]

    def draw_instance(
        self, rng: np.random.Generator, instance: str, patients: tuple[str, ...] | None = None
    ) -> Proposition | None:
        """One true instance-level proposition about an instance, negative at the
        instance-level negation rate."""
        negative = rng.random() < self.config.propositions.negation_rate[INSTANCE]
        pool = self.instance_facts(instance, negative, patients) or self.instance_facts(
            instance, not negative, patients
        )
        if not pool:
            return None
        return pool[int(rng.integers(len(pool)))]


def _reads(literal: Literal, feature: str) -> bool:
    """Whether a literal of a restriction reads a feature: the feature itself, or (stage d10)
    for a kind of part its count or one of its part properties."""
    if literal.feature == feature:
        return True
    if literal.count is not None:
        return literal.part == feature
    return is_part_property(literal.feature) and part_and_property(literal.feature)[0] == feature
