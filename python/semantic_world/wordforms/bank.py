"""The word bank: the forms of one sound system, made once and shared by every corpus.

``docs/specs/WORD_BANK.md`` (stage wb of phase (d), Jon's ruling WM.93). A bank holds
``bank.count`` content forms, the short forms for function words, and the affixes, made by the
generators of layer 1 and of the closed-class forms from the sound settings of a configuration
(``wordforms``, without ``pool``, and the shapes of ``closed_class``). Its identity, ``bank_id``,
is the SHA-256 hash of those settings, its seed, and the generator's version; the counts extend
a bank in place and take no part in the identity. The bank lives in
``<bank.dir>/<bank_id>/``, with ``bank.yaml``, ``words.csv``, ``short_forms.csv``,
``affixes.csv``, and ``derived.csv``.

**Prefix stability.** The content forms are generated in a fixed order from one stream, each
checked against the forms before it only (:func:`semantic_world.wordforms.generate.
generate_forms`), so the first ``n`` forms of a larger bank are the bank of count ``n``. The
short forms and the affixes are made the same way from streams of their own, and the affixes'
``max_skipped`` share is measured over a fixed sample of pseudowords drawn from a stream of its
own, so no part of the bank depends on the count. A bank whose folder holds fewer forms than a
configuration asks for is generated again to the larger count, and the forms it held are
checked to be the prefix of the new ones.

**Streams.** ``bank:content``, ``bank:short_forms_2``, ``bank:short_forms_3``,
``bank:short_forms_4`` (the third class of short forms, Jon's ruling WF.57, bank version 3),
``bank:suffixes``, ``bank:prefixes``, and ``bank:affix_stems``
are seeded from the bank's seed. The keyed draws of the assignment are too: ``assign:<label>``
for a concept (``assign:<label>:<k>`` for its k-th synonym), ``assign:affix:<gloss>`` for an
affix, and ``assign:function:<gloss>:short`` and ``assign:function:<gloss>:long`` for the two
forms of a function word (Jon's ruling WF.53).

**Derived entries.** A form built from a bank form by a rule (an inflected form today) records
its parent, its operation (the affix and its position), and its result in ``derived.csv``. The
same parent and affix always give the same result. A derived entry whose result is a bank form,
or another derived entry's result, is an error that names both.
"""

from __future__ import annotations

import csv
import dataclasses
import hashlib
import json
import math
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from semantic_world.taxonomy.streams import stream_seed
from semantic_world.wordforms.config import (
    DEFAULT_AFFIX_SHAPES,
    DEFAULT_FUNCTION_SHAPES,
    BankConfig,
    ClosedClassConfig,
    Config,
)
from semantic_world.wordforms.english import English, Syllable, is_vowel, load_english, strip_stress
from semantic_world.wordforms.generate import (
    FormIndex,
    GenerationError,
    Lexicon,
    WordForm,
    generate_forms,
    lexicon_distance,
)
from semantic_world.wordforms.labels import affix_label, joined_label, prefix_label
from semantic_world.wordforms.phonemes import load_tables
from semantic_world.wordforms.spelling import Speller

BANK_VERSION = 3
"""The generator's version, part of every bank's identity. Raise it when a change to the
generators would change the forms of an existing bank. Version 2 (December 20, 2026) draws the
three-phoneme short forms apart from the whole two-phoneme class, for the pairs of Jon's ruling
WF.53."""
BANK_FILE = "bank.yaml"
WORDS_FILE = "words.csv"
SHORT_FORMS_FILE = "short_forms.csv"
AFFIXES_FILE = "affixes.csv"
DERIVED_FILE = "derived.csv"
AFFIX_STEMS = 1000
"""The pseudowords, drawn from the stream ``bank:affix_stems``, over which an affix's
``max_skipped`` share is measured: a fixed sample of the sound system, so that the affixes depend
on no count."""
SHORT_FORM_PREFIX = "SHORTFORM"
"""The label of a short form in the bank, ``SHORTFORM.<n>``. A corpus's function word that takes
it is labeled ``FUNCWORD.<n>`` by the corpus's order of frequency; the run's summary records the
pair of short forms, two-phoneme and three-phoneme, that each function word draws."""
MAX_DRAWS_PER_FORM = 50
"""A keyed draw tries at most this many times the bank's count before it gives up."""

WORD_COLUMNS = (
    "label",
    "arpabet",
    "ipa",
    "espeak",
    "spelling",
    "syllables",
    "stress",
    "first_sound",
    "first_class",
    "length",
    "log_probability",
    "english_neighbors",
    "nearest_english",
    "lexicon_neighbors",
    "real_word",
)
SHORT_FORM_COLUMNS = (
    "label",
    "shape",
    "arpabet",
    "ipa",
    "espeak",
    "spelling",
    "first_sound",
    "first_class",
    "length",
    "log_probability",
    "english_neighbors",
    "nearest_english",
)
AFFIX_COLUMNS = ("label", "position", "shape", "arpabet", "ipa")
DERIVED_COLUMNS = ("label", "parent", "operation", "affix", "position", "result", "join")


class BankError(RuntimeError):
    """The bank cannot be made, read, or extended as asked. The message says why."""


def bank_stream(seed: int, name: str) -> np.random.Generator:
    """The stream ``bank:<name>`` of a bank's seed."""
    return np.random.default_rng(stream_seed(seed, f"bank:{name}"))


def keyed_stream(seed: int, key: str) -> np.random.Generator:
    """The stream ``assign:<key>`` of a bank's seed: the keyed draw of one label."""
    return np.random.default_rng(stream_seed(seed, f"assign:{key}"))


def shape_settings(config: Config) -> ClosedClassConfig:
    """The closed-class settings that shape a bank's short forms and affixes: the run's, or the
    defaults for a run of content words only, so that such a run shares its bank with a run
    that has the default closed class."""
    if config.closed_class is not None:
        return config.closed_class
    return ClosedClassConfig(
        glosses=(),
        gloss_order=(),
        used=0,
        function_source="pseudo",
        function_shapes=dict(DEFAULT_FUNCTION_SHAPES),
        min_distance=2,
        affixes=(),
        affix_source="pseudo",
        affix_shapes=dict(DEFAULT_AFFIX_SHAPES),
        epenthesis=True,
        glide="Y",
        max_skipped=0.1,
        inflect=(),
    )


def identity_settings(config: Config) -> dict[str, Any]:
    """Everything that a bank's forms are a function of: the generator's version, the seed, the
    sound settings of ``wordforms`` (without ``pool``), and the closed-class shapes."""
    shapes = shape_settings(config)
    return {
        "version": BANK_VERSION,
        "seed": config.bank.seed,
        "wordforms": config.wordforms.sound_settings(),
        "closed_class": {
            "function_shapes": dict(shapes.function_shapes),
            "min_distance": shapes.min_distance,
            "affix_shapes": dict(shapes.affix_shapes),
            "epenthesis": shapes.epenthesis,
            "glide": shapes.glide,
            "max_skipped": shapes.max_skipped,
        },
    }


def bank_identity(config: Config) -> str:
    """The bank's identity: the SHA-256 hash of :func:`identity_settings` as JSON."""
    text = json.dumps(identity_settings(config), sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def first_sound(phones: tuple[str, ...]) -> tuple[str, str]:
    """A form's first sound, without stress, and its class: ``vowel`` or ``consonant``."""
    first = phones[0]
    return first.rstrip("012"), "vowel" if is_vowel(first) else "consonant"


@dataclass(frozen=True)
class DerivedEntry:
    """A form built from a bank form by a rule, with its provenance."""

    label: str
    """The derived form's label, ``WORD.12.AFFIX.3`` or ``SHORTFORM.4.AFFIX.3``."""
    parent: str
    """The label of the bank form it was built from."""
    operation: str
    """The rule: ``inflection`` (an affix joined to the parent)."""
    affix: str
    """The label of the bank affix."""
    position: str
    result: str
    """The derived form's phonemes (ARPAbet with stress)."""
    join: str
    """How the parent and the affix were joined: ``none``, ``schwa``, or ``glide``."""

    @property
    def key(self) -> tuple[str, str]:
        return self.parent, self.affix

    @property
    def stripped(self) -> tuple[str, ...]:
        return strip_stress(tuple(self.result.split()))

    def record(self) -> dict[str, str]:
        return {name: getattr(self, name) for name in DERIVED_COLUMNS}


@dataclass
class Bank:
    """One word bank, as a run sees it: its identity, its folder, and its forms, cut to the
    counts the run's configuration asks for."""

    id: str
    folder: Path
    seed: int
    settings: dict[str, Any]
    """The identity's inputs (:func:`identity_settings`)."""
    words: list[WordForm]
    """The content forms, ``WORD.<n>`` by position in the bank, from 1."""
    short_forms: list[WordForm]
    """The short forms for function words, ``SHORTFORM.<n>``: the two-phoneme forms first, in
    the bank's order, then the three-phoneme forms, then, since bank version 3 (WF.57), the
    four-phoneme forms."""
    affixes: list[Any]
    """The affixes (``closed_class.Affix``), ``AFFIX.<n>``: the suffixes, then the prefixes."""
    derived: dict[tuple[str, str], DerivedEntry] = field(default_factory=dict)
    """The derived entries, by parent and affix label."""
    summary: dict[str, Any] = field(default_factory=dict)
    generated: bool = False
    """Whether this call made or extended the bank, or read it from its folder."""
    _results: dict[tuple[str, ...], DerivedEntry] = field(default_factory=dict, repr=False)
    _content: set[tuple[str, ...]] = field(default_factory=set, repr=False)
    _short: set[tuple[str, ...]] = field(default_factory=set, repr=False)

    def __post_init__(self) -> None:
        self._content = {w.stripped for w in self.words}
        self._short = {w.stripped for w in self.short_forms}
        self._results = {entry.stripped: entry for entry in self.derived.values()}

    @property
    def count(self) -> int:
        return len(self.words)

    def two_phoneme(self) -> list[WordForm]:
        return [w for w in self.short_forms if len(w.phones) == 2]

    def three_phoneme(self) -> list[WordForm]:
        return [w for w in self.short_forms if len(w.phones) == 3]

    def four_phoneme(self) -> list[WordForm]:
        """The third class of short forms (WF.57): the long forms of the function words beyond
        the two-phoneme class."""
        return [w for w in self.short_forms if len(w.phones) == 4]

    def affixes_at(self, position: str) -> list[Any]:
        return [a for a in self.affixes if a.position == position]

    def is_form(self, stripped: tuple[str, ...]) -> bool:
        """Whether a phoneme sequence, without stress, is a bank form: a content form or a short
        form."""
        return stripped in self._content or stripped in self._short

    def holder(self, stripped: tuple[str, ...]) -> str | None:
        """The label of the bank form, or of the derived entry, that sounds like ``stripped``;
        None when none does."""
        for word in self.words if stripped in self._content else ():
            if word.stripped == stripped:
                return word.label
        for word in self.short_forms if stripped in self._short else ():
            if word.stripped == stripped:
                return word.label
        entry = self._results.get(stripped)
        return entry.label if entry is not None else None

    def collides(self, parent: str, affix: str, stripped: tuple[str, ...]) -> bool:
        """Whether a derived entry of ``parent`` with ``affix`` whose result sounds like
        ``stripped`` would collide: with a bank form, or with a derived entry of another parent
        or affix."""
        if self.is_form(stripped):
            return True
        other = self._results.get(stripped)
        return other is not None and other.key != (parent, affix)

    def record_derived(self, entry: DerivedEntry) -> DerivedEntry:
        """Record a derived entry, or return the one already recorded for its parent and affix.
        A collision is a :class:`BankError` that names both forms."""
        stripped = entry.stripped
        known = self.derived.get(entry.key)
        if known is not None:
            if known.result != entry.result:
                raise BankError(
                    f"the derived entry {entry.label} ({entry.result}) differs from the one the "
                    f"bank recorded for the same parent and affix ({known.result}): the join "
                    f"settings changed, which the bank's identity does not cover"
                )
            return known
        other = self.holder(stripped)
        if other is not None:
            raise BankError(
                f"the derived entry {entry.label} ({entry.result}) collides with {other}, which "
                f"has the same phonemes without stress"
            )
        self.derived[entry.key] = entry
        self._results[stripped] = entry
        return entry

    def restricted(self, config: BankConfig) -> Bank:
        """The bank cut to a configuration's counts: the first ``count`` content forms, the first
        ``short_forms`` of each shape class, and the first affixes of each position."""
        two = self.two_phoneme()[: config.short_forms]
        three = self.three_phoneme()[: config.short_forms]
        four = self.four_phoneme()[: config.short_forms]
        affixes = self.affixes_at("suffix")[: config.suffixes]
        affixes += self.affixes_at("prefix")[: config.prefixes]
        return Bank(
            self.id,
            self.folder,
            self.seed,
            self.settings,
            self.words[: config.count],
            two + three + four,
            affixes,
            self.derived,
            self.summary,
            self.generated,
        )

    def holds(self, config: BankConfig) -> bool:
        """Whether the bank holds at least what a configuration asks for, or every form the
        rules allow where it holds fewer."""
        made = self.summary.get("short_forms", {})
        enough_two = len(self.two_phoneme()) >= config.short_forms or made.get(
            "two_phoneme_exhausted"
        )
        enough_three = len(self.three_phoneme()) >= config.short_forms or made.get(
            "three_phoneme_exhausted"
        )
        enough_four = len(self.four_phoneme()) >= config.short_forms or made.get(
            "four_phoneme_exhausted"
        )
        return bool(
            self.count >= config.count
            and enough_two
            and enough_three
            and enough_four
            and len(self.affixes_at("suffix")) >= config.suffixes
            and len(self.affixes_at("prefix")) >= config.prefixes
        )

    def resolved(self) -> dict[str, Any]:
        """The bank's record for a run's ``config.yaml`` and ``summary.yaml``."""
        return {
            "id": self.id,
            "folder": self.folder.as_posix(),
            "count": self.count,
            "short_forms": len(self.short_forms),
            "affixes": len(self.affixes),
            "derived": len(self.derived),
        }

    # ---- files ------------------------------------------------------------------------------

    def write(self) -> Path:
        """Write the bank's folder: its settings and identity, its forms, and its derived
        entries."""
        from semantic_world.wordforms import io

        self.folder.mkdir(parents=True, exist_ok=True)
        _write_csv(self.folder / WORDS_FILE, WORD_COLUMNS, [_word_record(w) for w in self.words])
        _write_csv(
            self.folder / SHORT_FORMS_FILE,
            SHORT_FORM_COLUMNS,
            [_short_record(w) for w in self.short_forms],
        )
        _write_csv(
            self.folder / AFFIXES_FILE,
            AFFIX_COLUMNS,
            [
                {
                    "label": a.label,
                    "position": a.position,
                    "shape": a.shape,
                    "arpabet": a.arpabet,
                    "ipa": a.ipa,
                }
                for a in self.affixes
            ],
        )
        self.write_derived()
        commit, dirty = io.git_commit()
        data = {
            "bank_id": self.id,
            "version": BANK_VERSION,
            "seed": self.seed,
            "count": self.count,
            "short_forms": len(self.short_forms),
            "affixes": {
                "suffixes": len(self.affixes_at("suffix")),
                "prefixes": len(self.affixes_at("prefix")),
            },
            "settings": {k: v for k, v in self.settings.items() if k not in ("version", "seed")},
            "summary": self.summary,
            "provenance": {
                "git_commit": commit,
                "git_dirty": dirty,
                "packages": io.package_versions(),
            },
        }
        (self.folder / BANK_FILE).write_text(
            yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8"
        )
        return self.folder

    def write_derived(self) -> None:
        """Write ``derived.csv``, merged with what the file holds now: another run may have
        added entries since this bank was read. A collision between the file's entries and this
        bank's is an error."""
        path = self.folder / DERIVED_FILE
        if path.is_file():
            for entry in _read_derived(path):
                self.record_derived(entry)
        rows = [self.derived[key].record() for key in sorted(self.derived)]
        _write_csv(path, DERIVED_COLUMNS, rows)


def _word_record(word: WordForm) -> dict[str, Any]:
    sound, kind = first_sound(word.phones)
    return {
        "label": word.label,
        "arpabet": word.arpabet,
        "ipa": word.ipa,
        "espeak": word.espeak,
        "spelling": word.spelling,
        "syllables": word.syllable_count,
        "stress": word.stress,
        "first_sound": sound,
        "first_class": kind,
        "length": len(word.phones),
        "log_probability": repr(float(word.log_probability)),
        "english_neighbors": word.english_neighbors,
        "nearest_english": word.nearest_english,
        "lexicon_neighbors": word.lexicon_neighbors,
        "real_word": str(word.real_word).lower(),
    }


def _short_record(word: WordForm) -> dict[str, Any]:
    from semantic_world.wordforms.closed_class import shape_of

    sound, kind = first_sound(word.phones)
    return {
        "label": word.label,
        "shape": shape_of(word.phones),
        "arpabet": word.arpabet,
        "ipa": word.ipa,
        "espeak": word.espeak,
        "spelling": word.spelling,
        "first_sound": sound,
        "first_class": kind,
        "length": len(word.phones),
        "log_probability": repr(float(word.log_probability)),
        "english_neighbors": word.english_neighbors,
        "nearest_english": word.nearest_english,
    }


def _write_csv(path: Path, columns: tuple[str, ...], rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def _read_derived(path: Path) -> list[DerivedEntry]:
    return [DerivedEntry(**{k: row[k] for k in DERIVED_COLUMNS}) for row in _read_csv(path)]


# ---------------------------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------------------------


def generate_bank(
    config: Config,
    english: English | None = None,
    progress=None,
    counts: BankConfig | None = None,
) -> Bank:
    """Generate the bank of a configuration, with the counts of ``counts`` (the configuration's
    by default): the content forms from ``bank:content``, the affixes from ``bank:suffixes`` and
    ``bank:prefixes``
    (their ``max_skipped`` share measured over :data:`AFFIX_STEMS` pseudowords from
    ``bank:affix_stems``), and the short forms from ``bank:short_forms_2`` and
    ``bank:short_forms_3``."""
    counts = counts or config.bank
    settings = config.wordforms
    shapes = shape_settings(config)
    seed = config.bank.seed
    english = english or load_english(settings.english_min_zipf, settings.exclude_inflections)
    tables = load_tables()
    speller = Speller.load()

    lexicon = generate_forms(
        settings, counts.count, bank_stream(seed, "content"), english, progress
    )
    stems = generate_forms(
        settings, AFFIX_STEMS, bank_stream(seed, "affix_stems"), english, statistics=False
    )
    affixes, affix_report = _generate_affixes(shapes, seed, english, tables[0], stems.words, counts)
    short, short_report = _generate_short_forms(
        shapes, seed, english, tables, speller, counts.short_forms
    )
    summary = {
        "content": {
            "count": len(lexicon.words),
            "real_words": sum(w.real_word for w in lexicon.words),
            "syllable_counts": dict(
                sorted(Counter(w.syllable_count for w in lexicon.words).items())
            ),
            "minimal_pairs": sum(w.lexicon_neighbors for w in lexicon.words) // 2,
            "rejections": lexicon.rejections.as_dict(),
        },
        "affix_stems": AFFIX_STEMS,
        "affixes": affix_report,
        "short_forms": short_report,
        "english": english.summary(),
    }
    for word in lexicon.words + short:
        word.bank_form = word.label
    folder = Path(config.bank.dir) / bank_identity(config)
    return Bank(
        bank_identity(config),
        folder,
        seed,
        identity_settings(config),
        lexicon.words,
        short,
        affixes,
        {},
        summary,
        generated=True,
    )


def _generate_affixes(shapes, seed, english, ipa, stems, counts) -> tuple[list[Any], dict]:
    """The suffixes (``AFFIX.<n>``) from ``bank:suffixes`` and the prefixes (``PREFIX.<n>``)
    from ``bank:prefixes``, each position from a stream of its own and distinct within its
    position, so that each list is a prefix of the list of a larger count."""
    from semantic_world.wordforms.closed_class import generate_affixes

    affixes: list[Any] = []
    report: dict[str, Any] = {"source": "pseudo", "count": 0, "max_skipped": shapes.max_skipped}
    merged: dict[str, dict[str, int]] = {}
    for position, number, label in (
        ("suffix", counts.suffixes, affix_label),
        ("prefix", counts.prefixes, prefix_label),
    ):
        items = [(label(i + 1), position) for i in range(number)]
        made, part = generate_affixes(
            shapes, bank_stream(seed, f"{position}es"), english, ipa, stems, items=items
        )
        affixes += made
        report["count"] += part["count"]
        for key in ("shapes", "shape_redraws", "candidates_rejected_for_skipped_stems"):
            for name, value in part[key].items():
                merged.setdefault(key, {})[name] = merged.get(key, {}).get(name, 0) + value
    report.update({key: merged.get(key, {}) for key in ("shapes", "shape_redraws")})
    report["candidates_rejected_for_skipped_stems"] = merged.get(
        "candidates_rejected_for_skipped_stems", {}
    )
    return affixes, report


def _generate_short_forms(
    shapes: ClosedClassConfig,
    seed: int,
    english: English,
    tables,
    speller: Speller,
    per_class: int,
) -> tuple[list[WordForm], dict[str, Any]]:
    """The short forms: up to ``per_class`` two-phoneme forms (the shapes CV, VC, and V, by
    their weights) from the stream ``bank:short_forms_2``, up to ``per_class`` three-phoneme
    forms (CVC) from ``bank:short_forms_3``, and, since Jon's ruling WF.57 (bank version 3), up
    to ``per_class`` four-phoneme forms (CVCC and CCVC, by the weights of
    ``closed_class.function_words.shapes`` where it weights a four-sound shape, else
    ``DEFAULT_LONG_SHAPES``) from ``bank:short_forms_4``, every one at least ``min_distance``
    from every short form of its class before it, drawn as a run's function words were drawn
    before the bank. Since the pairs of Jon's ruling WF.53 (bank version 2) every three-phoneme
    form, and every four-phoneme form, is also at least ``min_distance`` from every two-phoneme
    form the rules allow, the whole class and not only the first ``per_class``, so that any
    two-phoneme short form and any long form of the bank are apart, whatever a configuration's
    ``bank.short_forms``; the three-phoneme class is not complete, so a four-phoneme form is
    kept apart from the three-phoneme forms by the run, which keeps every pair of function
    words apart from every other, and not by the bank, so that each class stays a prefix of the
    class of a larger ``per_class``. Each class has its own stream and its own distance check.
    A class whose rules leave no more form ends early, and the report says so."""
    from semantic_world.wordforms.closed_class import (
        _add_statistics,
        _draw,
        _draw_shape,
        function_candidates,
        function_shape_weights,
    )

    weights = function_shape_weights(shapes)
    pools: dict[str, list[tuple[Syllable, float]]] = {}
    for shape in weights:
        possible = function_candidates(english, shape)
        legal = [(s, w) for s, w in possible if english.phonotactic(s.phones)]
        pools[shape] = [(s, w) for s, w in legal if not english.is_common_pronunciation(s.phones)]
    report: dict[str, Any] = {"per_class": per_class, "shapes": {}}

    def draw_class(length: int, limit: int | None, apart_from: list[tuple[str, ...]]):
        """The forms of one class, up to ``limit`` (None: until the rules leave none), each
        ``min_distance`` from ``apart_from`` and from the forms of the class before it."""
        rng = bank_stream(seed, f"short_forms_{length}")
        accepted = list(apart_from)
        allowed = {s for s in weights if len(s) == length}
        syllables: list[tuple[str, Syllable]] = []
        while limit is None or len(syllables) < limit:
            used_up: set[str] = set()
            syllable = None
            while True:
                shape = _draw_shape(rng, weights, used_up, allowed)
                if shape is None:
                    break
                live = [
                    (s, w)
                    for s, w in pools[shape]
                    if lexicon_distance(strip_stress(s.phones), accepted, shapes.min_distance)
                    >= shapes.min_distance
                ]
                if live:
                    syllable = _draw(rng, live)
                    syllables.append((shape, syllable))
                    break
                used_up.add(shape)
            if syllable is None:
                break
            accepted.append(strip_stress(syllable.phones))
        return syllables

    # the whole two-phoneme class, so that the three-phoneme forms are apart from all of it
    two_all = draw_class(2, None, [])
    apart = [strip_stress(s.phones) for _, s in two_all]
    three = draw_class(3, per_class, apart)
    four = draw_class(4, per_class, apart)
    two = two_all[:per_class]
    forms: list[WordForm] = []
    spellings: set[str] = set()
    for name, made in (("two_phoneme", two), ("three_phoneme", three), ("four_phoneme", four)):
        for shape, syllable in made:
            report["shapes"][shape] = report["shapes"].get(shape, 0) + 1
            form = WordForm(
                f"{SHORT_FORM_PREFIX}.{len(forms) + 1}", (syllable,), real_word=False, kind="short"
            )
            spelling = speller.spell_avoiding(form.phones, english.pattern_words)
            _add_statistics(form, spelling, english, tables, [], spellings)
            forms.append(form)
        report[name] = len(made)
        report[f"{name}_exhausted"] = len(made) < per_class
    report["two_phoneme_allowed"] = len(two_all)
    return forms, report


# ---------------------------------------------------------------------------------------------
# Loading, and making or extending a bank
# ---------------------------------------------------------------------------------------------


def load_bank(folder: str | Path, english: English | None = None) -> Bank:
    """Read a bank from its folder. The forms are rebuilt from their phonemes; the dictionary
    is needed to syllabify them."""
    from semantic_world.wordforms.closed_class import Affix
    from semantic_world.wordforms.english import syllabify

    folder = Path(folder)
    path = folder / BANK_FILE
    if not path.is_file():
        raise BankError(f"{folder} is not a bank folder: {BANK_FILE} is missing")
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    settings = {"version": data["version"], "seed": data["seed"], **data["settings"]}
    if english is None:
        sound = data["settings"]["wordforms"]
        english = load_english(sound["english_min_zipf"], sound["exclude_inflections"])

    def form(row: dict[str, str], kind: str) -> WordForm:
        phones = tuple(row["arpabet"].split())
        word = WordForm(
            row["label"],
            syllabify(phones, english.onsets),
            real_word=row.get("real_word", "false") == "true",
            kind=kind,
        )
        word.ipa, word.espeak, word.spelling = row["ipa"], row["espeak"], row["spelling"]
        word.log_probability = float(row["log_probability"])
        word.english_neighbors = int(row["english_neighbors"])
        word.nearest_english = row["nearest_english"]
        word.lexicon_neighbors = int(row.get("lexicon_neighbors", 0))
        return word

    words = [form(row, "content") for row in _read_csv(folder / WORDS_FILE)]
    short = [form(row, "short") for row in _read_csv(folder / SHORT_FORMS_FILE)]
    for word in words + short:
        word.bank_form = word.label
    affixes = [
        Affix(row["label"], None, row["position"], tuple(row["arpabet"].split()), row["ipa"])
        for row in _read_csv(folder / AFFIXES_FILE)
    ]
    derived_path = folder / DERIVED_FILE
    derived = {e.key: e for e in _read_derived(derived_path)} if derived_path.is_file() else {}
    return Bank(
        data["bank_id"],
        folder,
        data["seed"],
        settings,
        words,
        short,
        affixes,
        derived,
        data.get("summary", {}),
    )


def ensure_bank(config: Config, english: English | None = None, progress=None) -> Bank:
    """The bank of a configuration, cut to its counts: read from its folder when the folder
    holds enough, made when there is no folder, and generated again to the larger counts when
    the folder holds too little, with the forms it held checked to be a prefix of the new ones.
    A bank that is made or extended is written before it is returned."""
    settings = config.wordforms
    identity = bank_identity(config)
    folder = Path(config.bank.dir) / identity
    english = english or load_english(settings.english_min_zipf, settings.exclude_inflections)
    existing = load_bank(folder, english) if (folder / BANK_FILE).is_file() else None
    if existing is not None and existing.holds(config.bank):
        return existing.restricted(config.bank)
    counts = config.bank
    if existing is not None:
        counts = BankConfig(
            count=max(config.bank.count, existing.count),
            seed=config.bank.seed,
            dir=config.bank.dir,
            short_forms=max(
                config.bank.short_forms,
                len(existing.two_phoneme()),
                len(existing.three_phoneme()),
                len(existing.four_phoneme()),
            ),
            suffixes=max(config.bank.suffixes, len(existing.affixes_at("suffix"))),
            prefixes=max(config.bank.prefixes, len(existing.affixes_at("prefix"))),
        )
    bank = generate_bank(config, english, progress, counts)
    if existing is not None:
        _check_prefix(existing, bank)
        bank.derived = dict(existing.derived)
        bank.__post_init__()
    bank.write()
    return bank.restricted(config.bank)


def _check_prefix(existing: Bank, bank: Bank) -> None:
    """The forms a bank folder held must be the first forms of the bank generated again to a
    larger count. A difference means the generator changed without its version."""
    pairs = (
        ("content forms", existing.words, bank.words),
        ("two-phoneme short forms", existing.two_phoneme(), bank.two_phoneme()),
        ("three-phoneme short forms", existing.three_phoneme(), bank.three_phoneme()),
        ("four-phoneme short forms", existing.four_phoneme(), bank.four_phoneme()),
        ("suffixes", existing.affixes_at("suffix"), bank.affixes_at("suffix")),
        ("prefixes", existing.affixes_at("prefix"), bank.affixes_at("prefix")),
    )
    for what, old, new in pairs:
        if len(new) < len(old):
            raise BankError(
                f"the bank {existing.id[:12]} in {existing.folder} held {len(old)} {what}, and "
                f"generating it again gave {len(new)}: the generator changed; raise BANK_VERSION"
            )
        for i, (a, b) in enumerate(zip(old, new, strict=False)):
            if a.arpabet != b.arpabet:
                raise BankError(
                    f"the bank {existing.id[:12]} in {existing.folder} is not a prefix of the "
                    f"bank generated again: {what} {i + 1} was {a.arpabet} and is now "
                    f"{b.arpabet}; the generator changed, so raise BANK_VERSION"
                )


# ---------------------------------------------------------------------------------------------
# Keyed draws
# ---------------------------------------------------------------------------------------------


def keyed_draw(bank: Bank, key: str, count: int, accept) -> int:
    """The keyed draw of one label: the stream ``assign:<key>`` of the bank's seed draws indices
    in ``range(count)`` until ``accept(index)`` is true, and returns that index. Gives up with a
    :class:`GenerationError` after :data:`MAX_DRAWS_PER_FORM` times ``count`` draws."""
    rng = keyed_stream(bank.seed, key)
    limit = MAX_DRAWS_PER_FORM * max(count, 1)
    for _ in range(limit):
        index = int(rng.integers(count))
        if accept(index):
            return index
    raise GenerationError(
        f"no form of the bank is left for {key!r} after {limit} draws among {count}: the bank "
        f"is too small for the request, or too few of its forms pass the request's checks; "
        f"raise bank.count"
    )


def derived_label(parent: str, affix: str) -> str:
    return joined_label(parent, affix)


def derived_entry(parent: WordForm, affix: Any, phones: tuple[str, ...], join: str) -> DerivedEntry:
    """The derived entry of an inflected form."""
    return DerivedEntry(
        derived_label(parent.label, affix.label),
        parent.label,
        "inflection",
        affix.label,
        affix.position,
        " ".join(phones),
        join,
    )


def bank_lexicon(bank: Bank, words: list[WordForm]) -> Lexicon:
    """A run's lexicon over bank forms: ``words`` are the content words the run uses, in bank
    order. The summary of the bank's generation stands in for the generation summary of a run."""
    from semantic_world.wordforms.generate import Rejections

    lexicon = Lexicon(list(words), Rejections(), bank.summary.get("english", {}))
    return lexicon


def pool_words(bank: Bank, config: Config) -> list[WordForm]:
    """The first ``wordforms.pool`` forms of the bank, as the run's content words (a run
    without a request) or as the forms the optimizing modes choose among."""
    from semantic_world.wordforms.generate import count_neighbors

    words = [copy_form(w, "content") for w in bank.words[: min(config.wordforms.pool, bank.count)]]
    count_neighbors(words)
    return words


def copy_form(word: WordForm, kind: str | None = None) -> WordForm:
    """A fresh copy of a bank form for a run, so that a run's marks (its part of speech, its
    split, its synthesis flag) never touch the bank's object."""
    copy = dataclasses.replace(word)
    if kind is not None:
        copy.kind = kind
    return copy


def check_bank_rules(bank: Bank, english: English, margins: int = 4) -> dict[str, Any]:
    """A report of the bank's forms against the sound rules: every content form passes the
    phonotactic check, none is a dictionary pronunciation when real words are excluded, the
    forms are distinct, and the syllable and stress shares lie within ``margins`` standard
    errors of the configured probabilities. For tests and for the ``bank`` command."""
    sound = bank.settings["wordforms"]
    words = bank.words
    n = len(words)
    report: dict[str, Any] = {"forms": n, "problems": []}
    index = FormIndex()
    for word in words:
        if not english.phonotactic(word.phones):
            report["problems"].append(f"{word.label} fails the phonotactic check")
        if (
            sound["exclude_real_words"]
            and not word.real_word
            and english.is_pronunciation(word.stripped)
        ):
            report["problems"].append(f"{word.label} is an English pronunciation")
        if not index.at_least(word.stripped, sound["min_lexicon_distance"]):
            report["problems"].append(f"{word.label} lies too close to an earlier form")
        index.add(word.stripped)
    syllables = {int(k): float(v) for k, v in sound["syllables"].items()}
    counts = Counter(w.syllable_count for w in words)
    report["syllables"] = {}
    for k, p in syllables.items():
        share = counts.get(k, 0) / n if n else 0.0
        margin = margins * math.sqrt(p * (1 - p) / n) if n else 1.0
        report["syllables"][k] = {
            "expected": p,
            "observed": round(share, 4),
            "margin": round(margin, 4),
        }
        if abs(share - p) > margin:
            report["problems"].append(
                f"syllable count {k}: {share:.3f} against {p} (margin {margin:.3f})"
            )
    multi = [w for w in words if w.syllable_count > 1]
    if multi:
        p = sound["initial_stress_probability"]
        share = sum(w.stress[0] == "1" for w in multi) / len(multi)
        margin = margins * math.sqrt(p * (1 - p) / len(multi))
        report["initial_stress"] = {
            "expected": p,
            "observed": round(share, 4),
            "margin": round(margin, 4),
        }
        if abs(share - p) > margin:
            report["problems"].append(
                f"initial stress: {share:.3f} against {p} (margin {margin:.3f})"
            )
    return report
