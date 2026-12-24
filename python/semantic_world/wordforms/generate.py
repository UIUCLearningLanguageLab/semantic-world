"""Generating word forms: pseudowords, real English words, filters, statistics, and spelling.

A pseudoword is built syllable by syllable (``docs/specs/WORDFORM_PIPELINE.md``, layer 1): draw
the syllable count, draw the stress pattern, and draw an onset and a rime for each syllable from
the dictionary counts for that syllable's position and stress. Candidates are rejected by the
phonotactic trigram check, by closeness to real words, and by closeness to accepted forms.

Real words (``source: english`` or ``mixed``) are drawn uniformly, by syllable count, from the
plain alphabetic pattern words (the common words, by default), using each word's first
pronunciation.

Since stage wb of phase (d) (the word bank, ``docs/specs/WORD_BANK.md``), the forms are made
once per sound system, into a bank that every corpus draws from (:mod:`semantic_world.wordforms.
bank`). The generator here is the bank's: all draws come from one stream, in a fixed order, and
a candidate is checked against the forms accepted before it only, so the first ``n`` forms of a
bank of any larger count are the bank of count ``n`` (prefix stability). The slots of the real
words of a ``mixed`` or ``english`` bank are fixed by the share alone, for the same reason.

**Syllables.** The draw builds a pseudoword from an onset and a rime per syllable, but the
accepted word is syllabified again by the maximal-onset rule (:func:`semantic_world.wordforms.
english.syllabify`, the rule the dictionary's words, the inflected forms, and a bank read back
from its folder are syllabified by), so that every run holds the same syllables for a form,
whether it made the bank or loaded it (Jon's ruling WF.56). The split changes no phoneme and no
stress, and the stress mark of the IPA and espeak strings stays after the stressed syllable's
onset.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from semantic_world.wordforms.config import Config, WordformsConfig, real_word_slot
from semantic_world.wordforms.english import (
    English,
    Syllable,
    edit_distance,
    load_english,
    position_of,
    rime_position_of,
    strip_stress,
    syllabify,
)
from semantic_world.wordforms.labels import word_label
from semantic_world.wordforms.phonemes import PhonemeTable, load_tables
from semantic_world.wordforms.spelling import Speller

MAX_REJECTIONS = 10_000
"""Consecutive rejected candidates before generation gives up."""


class GenerationError(RuntimeError):
    """The generator could not satisfy the configuration. The message says what was rejected
    and which parameters to loosen."""


@dataclass
class WordForm:
    """One word form with its statistics. Phonemes are ARPAbet with stress digits."""

    label: str
    syllables: tuple[Syllable, ...]
    real_word: bool
    english_word: str | None = None
    """The dictionary spelling of a real word, used as its spelling."""
    ipa: str = ""
    espeak: str = ""
    spelling: str = ""
    log_probability: float = 0.0
    english_neighbors: int = 0
    nearest_english: str = ""
    lexicon_neighbors: int = 0
    long_synthesis: bool | None = None
    """Whether the word's Piper tokens are unusually long for its syllable count. None until the
    word has been synthesized by Piper."""
    kind: str = "content"
    """``content``, ``function``, ``inflected``, ``marked`` (a word with a branch marker), or,
    in a bank, ``short`` (a short form for function words)."""
    gloss: str | None = None
    """The gloss of a function word."""
    stem: str | None = None
    """The label of an inflected form's stem."""
    affix: str | None = None
    """The label of an inflected form's affix."""
    join: str | None = None
    """How an inflected form's stem and affix were joined: ``none``, ``schwa``, or ``glide``."""
    held_out: bool = False
    """Whether the word is held out from the training of every trained encoder."""
    weak_forms: tuple[str, ...] = ()
    """The other dictionary pronunciations of an English function word (ARPAbet), for connected
    speech later."""
    pos: str | None = None
    """The part of speech of the lexeme that the form was assigned to, when the run assigns the
    lexemes of a request. A form that homonyms of two parts of speech share lists both."""
    bank_form: str | None = None
    """The label of the bank form that the run's form came from: the form's own label for a
    content word, ``SHORTFORM.<n>`` for a function word, and the derived entry's label for an
    inflected form (:mod:`semantic_world.wordforms.bank`). None for a form the bank does not
    hold (an English function word, a marked form)."""

    @property
    def phones(self) -> tuple[str, ...]:
        return tuple(p for s in self.syllables for p in s.phones)

    @property
    def stripped(self) -> tuple[str, ...]:
        return strip_stress(self.phones)

    @property
    def arpabet(self) -> str:
        return " ".join(self.phones)

    @property
    def syllable_count(self) -> int:
        return len(self.syllables)

    @property
    def stress(self) -> str:
        """The stress digit of each syllable, for example ``100``."""
        return "".join(str(s.stress) for s in self.syllables)

    def record(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "arpabet": self.arpabet,
            "ipa": self.ipa,
            "espeak": self.espeak,
            "spelling": self.spelling,
            "syllables": self.syllable_count,
            "stress": self.stress,
            "log_probability": self.log_probability,
            "english_neighbors": self.english_neighbors,
            "nearest_english": self.nearest_english,
            "lexicon_neighbors": self.lexicon_neighbors,
            "real_word": self.real_word,
            "long_synthesis": self.long_synthesis,
            "kind": self.kind,
            "gloss": self.gloss,
            "stem": self.stem,
            "affix": self.affix,
            "join": self.join,
            "weak_forms": "; ".join(self.weak_forms) if self.weak_forms else None,
            "split": "held_out" if self.held_out else "train",
            "bank_form": self.bank_form,
            "pos": self.pos,
        }


@dataclass
class Rejections:
    """Why candidates were rejected, for the summary."""

    phonotactic: int = 0
    english: int = 0
    lexicon: int = 0
    duplicate_real: int = 0

    def total(self) -> int:
        return self.phonotactic + self.english + self.lexicon + self.duplicate_real

    def as_dict(self) -> dict[str, int]:
        return {
            "phonotactic": self.phonotactic,
            "english": self.english,
            "lexicon": self.lexicon,
            "duplicate_real": self.duplicate_real,
            "total": self.total(),
        }


@dataclass
class Lexicon:
    """The generated word forms with the summary of their generation."""

    words: list[WordForm]
    """Every form of the run: the content words, then the function words, then the inflected
    forms."""
    rejections: Rejections
    english_summary: dict[str, Any] = field(default_factory=dict)
    affixes: list[Any] = field(default_factory=list)
    """The affixes (``closed_class.Affix``). An affix is a bound form, and not a word."""
    closed_class: dict[str, Any] | None = None
    """The summary of the closed-class forms, when the run has them."""

    @property
    def content(self) -> list[WordForm]:
        """The content words."""
        return [w for w in self.words if w.kind == "content"]

    def summary(self) -> dict[str, Any]:
        content = self.content
        counts: dict[int, int] = {}
        for w in content:
            counts[w.syllable_count] = counts.get(w.syllable_count, 0) + 1
        summary = {
            "words": len(content),
            "real_words": sum(w.real_word for w in content),
            "syllable_counts": {k: counts[k] for k in sorted(counts)},
            "minimal_pairs": sum(w.lexicon_neighbors for w in content) // 2,
            "rejections": self.rejections.as_dict(),
            "english": self.english_summary,
        }
        if self.closed_class is not None:
            summary["closed_class"] = self.closed_class
        return summary


class _Sampler:
    """Weighted draws of onsets and rimes for each position and stress."""

    def __init__(self, english: English) -> None:
        self.onsets: dict[tuple[str, bool], tuple[list[tuple[str, ...]], np.ndarray]] = {}
        self.rimes: dict[tuple[str, bool], tuple[list[tuple[str, ...]], np.ndarray]] = {}
        for key, counter in english.onset_counts.items():
            self.onsets[key] = _weights(counter)
        for key, counter in english.rime_counts.items():
            self.rimes[key] = _weights(counter)

    def onset(self, rng: np.random.Generator, position: str, stressed: bool) -> tuple[str, ...]:
        items, probabilities = self.onsets[position, stressed]
        return items[int(rng.choice(len(items), p=probabilities))]

    def rime(self, rng: np.random.Generator, position: str, stressed: bool) -> tuple[str, ...]:
        items, probabilities = self.rimes[position, stressed]
        return items[int(rng.choice(len(items), p=probabilities))]


def _weights(counter) -> tuple[list[tuple[str, ...]], np.ndarray]:
    items = sorted(counter)
    if not items:
        raise GenerationError("the dictionary has no counts for a syllable position")
    weights = np.array([counter[i] for i in items], dtype=np.float64)
    return items, weights / weights.sum()


def draw_syllable_count(rng: np.random.Generator, syllables: dict[int, float]) -> int:
    counts = list(syllables)
    probabilities = np.array([syllables[c] for c in counts], dtype=np.float64)
    return counts[int(rng.choice(len(counts), p=probabilities))]


def draw_stress(rng: np.random.Generator, count: int, initial_probability: float) -> int:
    """The index of the stressed syllable."""
    if count == 1 or rng.random() < initial_probability:
        return 0
    return int(rng.integers(1, count))


def draw_pseudoword(
    rng: np.random.Generator, sampler: _Sampler, count: int, stressed_index: int
) -> tuple[Syllable, ...]:
    """One candidate pseudoword of ``count`` syllables with stress on ``stressed_index``:
    syllables with stress digits 1 (stressed) and 0 (unstressed), split as drawn. The caller
    syllabifies an accepted candidate again by the maximal-onset rule (the module's
    description)."""
    syllables = []
    for i in range(count):
        stressed = i == stressed_index
        onset = sampler.onset(rng, position_of(i, count), stressed)
        rime = sampler.rime(rng, rime_position_of(i, count), stressed)
        vowel = rime[0] + ("1" if stressed else "0")
        syllables.append(Syllable(onset, (vowel,) + rime[1:]))
    return tuple(syllables)


def draw_english_word(
    rng: np.random.Generator, english: English, count: int
) -> tuple[str, tuple[Syllable, ...]]:
    """One real word, drawn uniformly among the plain pattern words with ``count`` syllables."""
    candidates = english.by_syllable_count.get(count)
    if not candidates:
        raise GenerationError(
            f"no common English word has {count} syllables; lower english_min_zipf or change "
            f"syllables"
        )
    word, pron = candidates[int(rng.integers(len(candidates)))]
    return word, english.syllables[pron]


def lexicon_distance(stripped: tuple[str, ...], accepted: list[tuple[str, ...]], limit: int) -> int:
    """The smallest edit distance from ``stripped`` to any accepted form, or ``limit`` when
    every accepted form is at least ``limit`` away."""
    best = limit
    for other in accepted:
        if abs(len(other) - len(stripped)) >= best:
            continue
        d = edit_distance(stripped, other)
        if d < best:
            best = d
            if best == 0:
                break
    return best


def generate_forms(
    settings: WordformsConfig,
    count: int,
    rng: np.random.Generator,
    english: English | None = None,
    progress=None,
    statistics: bool = True,
) -> Lexicon:
    """Generate ``count`` content forms with the sound settings ``settings`` from the stream
    ``rng``, in the fixed order that makes the forms prefix-stable (the module's description).
    ``english`` defaults to the dictionary with the settings' ``english_min_zipf``.
    ``progress(done, count)`` is called after every 500 forms. Without ``statistics``, the
    forms get no spelling, transcription, or neighbor counts (the affix stems of a bank)."""
    english = english or load_english(settings.english_min_zipf, settings.exclude_inflections)
    sampler = _Sampler(english)
    ipa_table, espeak_table = load_tables()
    speller = Speller.load()

    words: list[WordForm] = []
    accepted = FormIndex()
    rejections = Rejections()
    for index in range(count):
        label = word_label(index + 1)
        # The syllable count and the stress pattern are drawn once per word, so that rejections
        # do not skew their distributions.
        count = draw_syllable_count(rng, settings.syllables)
        stressed_index = draw_stress(rng, count, settings.initial_stress_probability)
        consecutive = 0
        while True:
            if consecutive >= MAX_REJECTIONS:
                raise GenerationError(
                    f"gave up on {label} after {MAX_REJECTIONS} consecutive rejections "
                    f"({rejections.as_dict()}) for a word of {count} syllables; lower "
                    f"min_lexicon_distance or min_english_distance, give longer words more "
                    f"weight in syllables, or reduce count"
                )
            if real_word_slot(index, settings.english_share):
                english_word, syllables = draw_english_word(rng, english, count)
                stripped = strip_stress(tuple(p for s in syllables for p in s.phones))
                if not accepted.at_least(stripped, settings.min_lexicon_distance):
                    rejections.duplicate_real += 1
                    consecutive += 1
                    continue
                form = WordForm(label, syllables, real_word=True, english_word=english_word)
            else:
                syllables = draw_pseudoword(rng, sampler, count, stressed_index)
                phones = tuple(p for s in syllables for p in s.phones)
                stripped = strip_stress(phones)
                if not english.phonotactic(phones):
                    rejections.phonotactic += 1
                    consecutive += 1
                    continue
                if settings.exclude_real_words and _too_close_to_english(
                    english, stripped, settings.min_english_distance
                ):
                    rejections.english += 1
                    consecutive += 1
                    continue
                if not accepted.at_least(stripped, settings.min_lexicon_distance):
                    rejections.lexicon += 1
                    consecutive += 1
                    continue
                # the syllables of the accepted form are the maximal-onset split, as those of a
                # real word, an inflected form, and a form read back from the bank are (WF.56)
                form = WordForm(label, syllabify(phones, english.onsets), real_word=False)
            break
        words.append(form)
        accepted.add(stripped)
        if progress is not None and (index + 1) % 500 == 0:
            progress(index + 1, count)

    if statistics:
        _add_statistics(words, english, ipa_table, espeak_table, speller)
    return Lexicon(words, rejections, english.summary())


class FormIndex:
    """The forms accepted so far, without stress, indexed for the distance checks: whether a
    candidate lies at least ``limit`` phonemes from every form (``at_least``), and how many forms
    lie at edit distance exactly 1 from a form (``neighbors``). The index answers limits 1 and 2
    by signatures (a form with one position masked, and a form with one phoneme deleted), in
    time that does not grow with the number of forms; a larger limit falls back to the edit
    distance over the forms of a near length. The answers equal :func:`lexicon_distance`'s."""

    def __init__(self, forms=()) -> None:
        self.forms: list[tuple[str, ...]] = []
        self.exact: set[tuple[str, ...]] = set()
        self.masked: dict[tuple, int] = {}
        self.deletions: dict[tuple[str, ...], int] = {}
        for form in forms:
            self.add(form)

    @staticmethod
    def _masks(form: tuple[str, ...]):
        for i in range(len(form)):
            yield form[:i] + (None,) + form[i + 1 :]

    @staticmethod
    def _deleted(form: tuple[str, ...]) -> set[tuple[str, ...]]:
        return {form[:i] + form[i + 1 :] for i in range(len(form))} if len(form) > 1 else set()

    def add(self, form: tuple[str, ...]) -> None:
        self.forms.append(form)
        self.exact.add(form)
        for key in self._masks(form):
            self.masked[key] = self.masked.get(key, 0) + 1
        for shorter in self._deleted(form):
            self.deletions[shorter] = self.deletions.get(shorter, 0) + 1

    def __len__(self) -> int:
        return len(self.forms)

    def __contains__(self, form: tuple[str, ...]) -> bool:
        return form in self.exact

    def distance_one(self, form: tuple[str, ...]) -> int:
        """How many indexed forms other than ``form`` lie at edit distance exactly 1: by one
        substitution (they share a masked signature), one deletion (a deletion of ``form`` is a
        form), or one insertion (``form`` is a deletion of theirs)."""
        own = 1 if form in self.exact else 0
        by_substitution = sum(self.masked.get(key, 0) - own for key in self._masks(form))
        by_deletion = sum(1 for shorter in self._deleted(form) if shorter in self.exact)
        return by_substitution + by_deletion + self.deletions.get(form, 0)

    def at_least(self, form: tuple[str, ...], limit: int) -> bool:
        """Whether every indexed form lies at least ``limit`` phonemes from ``form``."""
        if form in self.exact:
            return False
        if limit <= 1:
            return True
        if limit == 2:
            return self.distance_one(form) == 0
        return lexicon_distance(form, self.forms, limit) >= limit


def _too_close_to_english(english: English, stripped: tuple[str, ...], min_distance: int) -> bool:
    if english.is_pronunciation(stripped):
        return True
    if min_distance == 1:
        return False
    if min_distance == 2:
        return english.count_at_one(stripped) > 0
    return english.neighbors(stripped, max_distance=min_distance - 1).distance < min_distance


def _add_statistics(
    words: list[WordForm],
    english: English,
    ipa_table: PhonemeTable,
    espeak_table: PhonemeTable,
    speller: Speller,
) -> None:
    spellings: dict[str, int] = {}
    index = FormIndex(w.stripped for w in words)
    for word in words:
        word.ipa = ipa_table.render(word.syllables)
        word.espeak = espeak_table.render(word.syllables)
        # a pseudoword never takes the spelling of a word the patterns were learned from
        spelling = word.english_word or speller.spell_avoiding(word.phones, english.pattern_words)
        seen = spellings.get(spelling, 0)
        spellings[spelling] = seen + 1
        word.spelling = spelling if seen == 0 else f"{spelling}{seen + 1}"
        word.log_probability = english.log_probability(word.phones)
        neighbors = english.neighbors(word.phones)
        word.english_neighbors = neighbors.at_one
        word.nearest_english = neighbors.nearest
        word.lexicon_neighbors = index.distance_one(word.stripped)


def word_form_from_arpabet(
    label: str, arpabet: str, english_min_zipf: float | None, exclude_inflections: bool = True
) -> WordForm:
    """A word form from an ARPAbet string with stress digits on its vowels, such as
    ``K AE1 T``: syllabified, with its IPA and espeak-ng strings and its spelling."""
    from semantic_world.wordforms.english import PHONEMES, base, is_vowel, syllabify

    phones = tuple(arpabet.split())
    unknown = [p for p in phones if base(p) not in PHONEMES]
    if unknown or not phones:
        raise ValueError(f"not ARPAbet phonemes: {' '.join(unknown) or arpabet!r}")
    unstressed = [p for p in phones if is_vowel(p) and not p[-1].isdigit()]
    if unstressed:
        raise ValueError(f"vowels need a stress digit (0, 1, or 2): {' '.join(unstressed)}")
    english = load_english(english_min_zipf, exclude_inflections)
    ipa_table, espeak_table = load_tables()
    syllables = syllabify(phones, english.onsets)
    form = WordForm(label, syllables, real_word=english.is_pronunciation(phones))
    form.ipa = ipa_table.render(syllables)
    form.espeak = espeak_table.render(syllables)
    form.spelling = Speller.load().spell(phones)
    return form


def count_neighbors(words: list[WordForm]) -> None:
    """Set each word's ``lexicon_neighbors`` to the number of the other ``words`` at edit
    distance 1 from it, without stress: the minimal pairs among a run's content words, which
    the bank's counts over all its forms do not give."""
    index = FormIndex()
    for word in words:
        index.add(word.stripped)
    for word in words:
        word.lexicon_neighbors = index.distance_one(word.stripped)


def assign_word_splits(config: Config, streams, lexicon: Lexicon) -> None:
    """Mark the words that no trained encoder sees: a seeded share of the content words
    (``training.held_out_word_proportion``, drawn from the ``wordforms:train`` stream), and
    every inflected form of a held-out stem. Function words are never held out: a closed class
    is heard in full."""
    content = lexicon.content
    count = int(math.floor(config.training.held_out_word_proportion * len(content) + 0.5))
    count = min(count, max(0, len(content) - 1))
    held: set[str] = set()
    if count > 0:
        rng = streams.substream("train", "held_out_words")
        held = {content[int(i)].label for i in rng.choice(len(content), size=count, replace=False)}
    # a derived form follows its stem, through a chain of stems (a marked form's inflected form
    # follows the marked form, which follows its base word); stems come before their forms
    held_out: dict[str, bool] = {}
    for word in lexicon.words:
        word.held_out = word.label in held or bool(word.stem and held_out.get(word.stem, False))
        held_out[word.label] = word.held_out
