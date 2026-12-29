"""The request for the word-form pipeline: ``wordform_request.yaml``.

The corpus is generated first, and the word forms are made for it. ``generate`` writes a request
that the word-form pipeline reads (``request:`` in its configuration). The request lists:

- ``lexemes``: every content lexeme, with its concept, its part of speech, and, for a homonym,
  the lexeme whose word form it shares (``same_form_as``);
- ``takes``: for each part of speech, the affixes that its lexemes' words must be able to take.
  The list comes from the grammar settings alone: with number realized as an affix, every noun
  takes ``PLURAL``, and so does every verb when verbs agree; with tense as an affix, every verb
  takes ``PAST``; with aspect as an affix, every verb takes ``PROGRESSIVE``; with the comparative
  as an affix (the default), every adjective takes ``COMPARATIVE``, because the pole adjectives
  take it and share their part of speech with the other adjectives (stage b3a). So the word that
  a lexeme gets never depends on which inflected forms the documents or the test items happen to
  use;
- ``function_words``: the glosses of the language's function words, most frequent first, by
  their counts in the documents. Function words with the same count keep the lexicon's order;
- ``function_words_used``: how many of them have a frequency above zero, the first of the
  list (stage d8b, Jon's ruling WF.59): the pipeline gives the most frequent half of these,
  rounded up, their short forms, so a function word the corpus never uses moves no boundary;
- ``function_word_order``: the same glosses in the lexicon's order, the order of the grammar's
  fixed list (stage d8a, Jon's ruling WF.57): the pipeline gives the first function words of
  the list two-sound short forms as long as the bank's two-sound class lasts, and later ones
  three-sound short forms, whatever their frequency; the frequency order picks the short or the
  long form each word uses (WF.53);
- ``affixes``: the gloss and the position of every inflection that the grammar settings realize
  as an affix;
- ``inflect``: the lexemes that appear inflected, in a document or in a test item, with the
  affix each one takes, and (stage b3b) the function words that appear inflected, by gloss
  (``{function_words: [is, become], affixes: [PAST]}``: with the tense realized as an affix, the
  auxiliary of a sentence about a time point carries it). The list decides only which inflected
  forms are made, synthesized, and embedded;
- ``meanings``: the file of the categories' meaning vectors, ``wordform_meanings.csv``, which
  ``generate`` writes beside the request. The file is the taxonomy's
  ``categories_generative.csv`` with the world's labels. The path is relative to the request
  file, so the output folder can be moved.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING, Any

from semantic_world.corpus.config import Config
from semantic_world.corpus.lexicon import (
    ADJECTIVE,
    INTRANSITIVE_VERB,
    NOUN,
    PART_NOUN,
    TRANSITIVE_VERB,
)
from semantic_world.corpus.realize import COMPARATIVE, PAST, PLURAL, PROGRESSIVE, token_parts
from semantic_world.corpus.world import World

if TYPE_CHECKING:
    from semantic_world.corpus.generate import Corpus

REQUEST_FILE = "wordform_request.yaml"
MEANINGS_FILE = "wordform_meanings.csv"
VERBS = (INTRANSITIVE_VERB, TRANSITIVE_VERB)


def affix_items(config: Config) -> list[dict[str, str]]:
    """The inflections that the grammar settings realize as affixes, with their positions: an
    inflection that stands after its word is a suffix, and one that stands before it a prefix."""
    morphology = config.grammar.morphology
    parts = (
        (PLURAL, morphology.number),
        (PAST, morphology.tense),
        (PROGRESSIVE, morphology.aspect),
        (COMPARATIVE, morphology.comparative),
    )
    return [
        {"gloss": gloss, "position": "suffix" if part.position == "after" else "prefix"}
        for gloss, part in parts
        if part.enabled and part.realization == "affix"
    ]


def takes(config: Config) -> dict[str, list[str]]:
    """For each part of speech, the affixes that its lexemes' words must be able to take, by the
    grammar settings alone. A part of speech that takes no affix is left out. A part noun takes
    the plural under a counting determiner ("three legs", stage d10a) as a noun does; an
    adjective takes the comparative affix, when the comparative is one."""
    morphology = config.grammar.morphology
    affixes = {item["gloss"] for item in affix_items(config)}
    noun = [PLURAL] if PLURAL in affixes else []
    verb = [PLURAL] if PLURAL in affixes and morphology.agreement else []
    verb += [gloss for gloss in (PAST, PROGRESSIVE) if gloss in affixes]
    adjective = [COMPARATIVE] if COMPARATIVE in affixes else []
    wanted = {
        NOUN: noun,
        PART_NOUN: list(noun),
        **{pos: list(verb) for pos in VERBS},
        ADJECTIVE: adjective,
    }
    return {pos: glosses for pos, glosses in wanted.items() if glosses}


def inflected(token_lists: Iterable[Iterable[str]]) -> dict[str, set[str]]:
    """For each affix gloss, the lexemes (content and function) that appear with the affix among
    the tokens."""
    found: dict[str, set[str]] = {}
    for tokens in token_lists:
        for token in tokens:
            label, affix = token_parts(token)
            if affix is not None:
                found.setdefault(affix, set()).add(label)
    return found


def _number(label: str) -> int:
    return int(label.rsplit(".", 1)[1])


def wordform_request(corpus: Corpus) -> dict[str, Any]:
    """The request of a corpus, as a plain mapping in the file's key order."""
    config = corpus.config
    lexicon = corpus.planner.lexicon
    lexemes = []
    for lexeme in lexicon.content_lexemes:
        record = {"label": lexeme.label, "concept": lexeme.concept, "pos": lexeme.pos}
        if lexeme.same_form_as is not None:
            record["same_form_as"] = lexeme.same_form_as
        lexemes.append(record)
    frequencies = corpus.stats["lexeme_frequencies"]
    function = sorted(
        enumerate(lexicon.function_lexemes), key=lambda item: (-frequencies[item[1].label], item[0])
    )
    token_lists = [s.sentence.tokens for d in corpus.documents for s in d.sentences]
    token_lists += [
        item.input["tokens"] for test_set in corpus.test_sets for item in test_set.items
    ]
    found = inflected(token_lists)
    affixes = affix_items(config)
    entries: list[dict[str, Any]] = []
    for item in affixes:
        gloss = item["gloss"]
        labels = sorted(found.get(gloss, ()), key=_number)
        content = [label for label in labels if lexicon.lexeme(label).content]
        words = [
            lexicon.lexeme(label).gloss for label in labels if not lexicon.lexeme(label).content
        ]
        if content:
            entries.append({"lexemes": content, "affixes": [gloss]})
        if words:
            # the function words that carry the affix (the tense affix on an auxiliary), in the
            # order of the request's function words
            order = {lexeme.gloss: rank for rank, (_, lexeme) in enumerate(function)}
            entries.append({"function_words": sorted(words, key=order.get), "affixes": [gloss]})
    return {
        "lexemes": lexemes,
        "takes": takes(config),
        "function_words": [lexeme.gloss for _, lexeme in function],
        "function_words_used": sum(1 for _, lexeme in function if frequencies[lexeme.label] > 0),
        "function_word_order": [lexeme.gloss for lexeme in lexicon.function_lexemes],
        "affixes": affixes,
        "inflect": entries,
        "meanings": MEANINGS_FILE,
    }


def meanings_csv(world: World) -> str:
    """The categories' meaning vectors, as the taxonomy generator writes them to
    ``categories_generative.csv``, with the world's labels."""
    return world.meanings_csv()
