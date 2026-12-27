"""Stage wb of phase (d): the word bank (``docs/specs/WORD_BANK.md``). Prefix stability, the
bank's identity and its extension in place, the keyed assignment and its label stability, the
closed-class forms from the bank, the derived entries, the sound rules within their margins,
and the caches read on a second run."""

from __future__ import annotations

import math
import shutil
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import yaml
from test_wordforms_request import request_config, request_data, write_request
from wordforms_support import needs_audio, needs_cmudict, needs_wordfreq

from semantic_world.wordforms import run_forms
from semantic_world.wordforms.__main__ import main
from semantic_world.wordforms.bank import (
    AFFIXES_FILE,
    BANK_FILE,
    DERIVED_FILE,
    SHORT_FORMS_FILE,
    WORDS_FILE,
    Bank,
    BankError,
    DerivedEntry,
    bank_identity,
    check_bank_rules,
    ensure_bank,
    generate_bank,
    load_bank,
)
from semantic_world.wordforms.closed_class import shape_of
from semantic_world.wordforms.config import BankConfig, ConfigError, parse_config, real_word_slot
from semantic_world.wordforms.english import strip_stress, syllabify
from semantic_world.wordforms.generate import GenerationError, _Sampler, draw_pseudoword
from semantic_world.wordforms.io import WORD_COLUMNS

pytestmark = [needs_cmudict, needs_wordfreq]


def bank_config(tmp_path, count: int = 60, **sections):
    """A configuration whose bank lives in ``tmp_path/banks``."""
    bank = {"count": count, "seed": 1, "dir": str(tmp_path / "banks"), **sections.pop("bank", {})}
    return parse_config({"bank": bank, **sections}, "bank_test")


def forms_of(bank: Bank) -> list[str]:
    return [w.arpabet for w in bank.words]


# ---------------------------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------------------------


def test_the_bank_section_and_the_pool_replace_the_count():
    config = parse_config({}, "x")
    assert config.bank.seed == 1 and config.bank.short_forms == 40
    assert (config.bank.suffixes, config.bank.prefixes) == (6, 0)
    assert config.wordforms.pool == 500 and "count" not in config.wordforms.resolved()
    resolved = config.resolved()
    assert list(resolved)[:3] == ["name", "seed", "bank"]
    assert resolved["bank"] == {
        "count": config.bank.count,
        "seed": 1,
        "dir": config.bank.dir,
        "short_forms": 40,
        "affixes": {"suffixes": 6, "prefixes": 0},
    }
    with pytest.raises(ConfigError, match="wordforms.count.*word bank.*bank.count.*wordforms.pool"):
        parse_config({"wordforms": {"count": 60}}, "x")


def test_a_request_needs_a_bank_with_enough_forms(tmp_path):
    path = write_request(tmp_path)
    with pytest.raises(ConfigError, match="bank.count.*26 lexemes.*need distinct forms.*10"):
        request_config(tmp_path, path, bank={"count": 10})


def test_real_word_slots_follow_the_share_in_every_prefix():
    """``floor(n share)`` real words among the first ``n`` forms, for every ``n``: the rule that
    keeps a mixed bank prefix-stable."""
    for share in (0.0, 0.25, 0.5, 2 / 3, 1.0):
        real = 0
        for i in range(200):
            real += real_word_slot(i, share)
            assert real == math.floor((i + 1) * share + 1e-9), (share, i)


# ---------------------------------------------------------------------------------------------
# Prefix stability and the identity
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "wordforms",
    [{}, {"source": "mixed", "mixed_proportion_english": 0.25}, {"min_lexicon_distance": 2}],
)
def test_the_bank_is_prefix_stable(tmp_path, english, wordforms):
    """The bank of count 40 is the first 40 forms of the bank of count 90, and so are its short
    forms and affixes: every part of the bank is generated in a fixed order from a stream of
    its own, and checked against the forms before it only."""
    config = bank_config(tmp_path, 90, wordforms=wordforms)
    small = generate_bank(config, english, counts=BankConfig(40, 1, config.bank.dir, 5, 3, 1))
    large = generate_bank(config, english, counts=BankConfig(90, 1, config.bank.dir, 12, 6, 2))
    assert forms_of(small) == forms_of(large)[:40]
    assert [w.label for w in small.words] == [f"WORD.{i}" for i in range(1, 41)]
    assert [w.spelling for w in small.words] == [w.spelling for w in large.words[:40]]
    assert [w.real_word for w in small.words] == [w.real_word for w in large.words[:40]]
    assert [w.arpabet for w in small.two_phoneme()] == [w.arpabet for w in large.two_phoneme()][:5]
    assert [w.arpabet for w in small.three_phoneme()] == [w.arpabet for w in large.three_phoneme()][
        :5
    ]
    assert [w.arpabet for w in small.four_phoneme()] == [w.arpabet for w in large.four_phoneme()][
        :5
    ]
    assert [a.arpabet for a in small.affixes_at("suffix")] == [
        a.arpabet for a in large.affixes_at("suffix")
    ][:3]
    assert [a.arpabet for a in small.affixes_at("prefix")] == [
        a.arpabet for a in large.affixes_at("prefix")
    ][:1]
    if wordforms.get("source") == "mixed":
        assert sum(w.real_word for w in small.words) == 10  # floor(40 * 0.25)


def test_the_identity_covers_the_sound_settings_and_the_seed_only(tmp_path):
    base = bank_identity(bank_config(tmp_path))
    assert len(base) == 64
    same = (
        {"count": 5000},
        {"short_forms": 10},
        {"affixes": {"suffixes": 2}},
    )
    for section in same:
        assert bank_identity(bank_config(tmp_path, bank=section)) == base
    assert bank_identity(bank_config(tmp_path, wordforms={"pool": 20})) == base
    assert bank_identity(bank_config(tmp_path, synthesis={"tokens_per_speaker": 1})) == base
    assert bank_identity(bank_config(tmp_path, embeddings=[])) == base
    assert bank_identity(bank_config(tmp_path, closed_class={"inflect": []})) == base
    assert bank_identity(bank_config(tmp_path, closed_class=None)) == base
    different = (
        {"bank": {"seed": 2}},
        {"wordforms": {"min_lexicon_distance": 2}},
        {"wordforms": {"syllables": {1: 1}}},
        {"wordforms": {"english_min_zipf": 4.0}},
        {"closed_class": {"function_words": {"min_distance": 1}}},
        {"closed_class": {"affixes": {"max_skipped": 0.5}}},
    )
    seen = {base}
    for sections in different:
        identity = bank_identity(bank_config(tmp_path, **sections))
        assert identity not in seen, sections
        seen.add(identity)


def test_the_bank_is_written_read_and_extended_in_place(tmp_path, english):
    """``ensure_bank`` makes the bank when its folder is missing, reads it when the folder holds
    enough, extends it to a larger count in the same folder, with the earlier forms kept, and
    cuts a bank to a configuration's smaller counts without touching the folder."""
    small = bank_config(tmp_path, 30, bank={"short_forms": 4, "affixes": {"suffixes": 2}})
    bank = ensure_bank(small, english)
    folder = Path(small.bank.dir) / bank.id
    assert bank.generated and folder == bank.folder and bank.count == 30
    assert {p.name for p in folder.iterdir()} == {
        BANK_FILE,
        WORDS_FILE,
        SHORT_FORMS_FILE,
        AFFIXES_FILE,
        DERIVED_FILE,
    }
    data = yaml.safe_load((folder / BANK_FILE).read_text())
    assert data["bank_id"] == bank.id and data["count"] == 30 and data["seed"] == 1
    assert data["settings"]["wordforms"]["min_lexicon_distance"] == 1
    assert "pool" not in data["settings"]["wordforms"]
    words = pl.read_csv(folder / WORDS_FILE)
    assert words.height == 30 and words["label"].to_list() == [f"WORD.{i}" for i in range(1, 31)]
    for column in ("syllables", "stress", "first_sound", "first_class", "length"):
        assert column in words.columns
    assert set(words["first_class"].to_list()) <= {"vowel", "consonant"}
    assert (words["length"] == words["arpabet"].str.split(" ").list.len()).all()

    again = ensure_bank(small, english)
    assert not again.generated and forms_of(again) == forms_of(bank)

    larger = bank_config(tmp_path, 70, bank={"short_forms": 6, "affixes": {"suffixes": 3}})
    extended = ensure_bank(larger, english)
    assert extended.generated and extended.folder == folder and extended.count == 70
    assert forms_of(extended)[:30] == forms_of(bank)
    assert [a.arpabet for a in extended.affixes][:2] == [a.arpabet for a in bank.affixes]
    assert pl.read_csv(folder / WORDS_FILE).height == 70

    cut = ensure_bank(small, english)
    assert not cut.generated and cut.count == 30 and len(cut.affixes) == 2
    assert forms_of(cut) == forms_of(bank)
    assert pl.read_csv(folder / WORDS_FILE).height == 70  # the folder keeps the larger bank

    read = load_bank(folder, english)
    assert forms_of(read) == forms_of(extended) and read.id == bank.id


def test_a_form_drawn_into_the_bank_equals_the_form_read_back_from_it(tmp_path, english):
    """Jon's ruling WF.56: the generator syllabifies every drawn content word by the
    maximal-onset rule before the bank is written, as ``load_bank`` syllabifies the phonemes it
    reads, so a run that makes the bank and a run that loads it hold the same forms, syllables
    included (``WordForm`` equality compares them). The property is checked for every content
    word and every short form of a test bank. The draw's own split differs from the
    maximal-onset split for some candidates (the test shows one), which is why the generator
    syllabifies again: without it, 9 of the 200 forms of this bank compared unequal."""
    config = bank_config(tmp_path, 200, bank={"short_forms": 6, "affixes": {"suffixes": 2}})
    made = generate_bank(config, english)
    made.write()
    read = load_bank(made.folder, english)
    assert [w.label for w in read.words] == [w.label for w in made.words]
    for drawn, loaded in zip(made.words, read.words, strict=True):
        assert drawn.syllables == syllabify(drawn.phones, english.onsets), drawn.label
        assert drawn == loaded, drawn.label
    assert read.short_forms == made.short_forms
    # the draw keeps a coda the maximal-onset rule would move to the next onset, for some
    # candidates, so the two rules do differ and the re-syllabification does something
    sampler, rng = _Sampler(english), np.random.default_rng(1)
    candidates = [draw_pseudoword(rng, sampler, 2, 0) for _ in range(200)]
    assert any(
        syllables != syllabify(tuple(p for s in syllables for p in s.phones), english.onsets)
        for syllables in candidates
    ), "no drawn candidate distinguishes the two rules"


def test_a_bank_that_is_not_a_prefix_of_its_regeneration_is_an_error(tmp_path, english):
    config = bank_config(tmp_path, 20)
    bank = ensure_bank(config, english)
    path = bank.folder / WORDS_FILE
    rows = path.read_text().splitlines()
    rows[1] = rows[1].replace(bank.words[0].arpabet, "Z AA1 Z")
    path.write_text("\n".join(rows) + "\n")
    with pytest.raises(BankError, match="not a prefix.*raise BANK_VERSION"):
        ensure_bank(bank_config(tmp_path, 40), english)


# ---------------------------------------------------------------------------------------------
# The bank's forms against the sound rules
# ---------------------------------------------------------------------------------------------


def test_the_banks_forms_follow_the_sound_rules_within_their_margins(tmp_path, english):
    """Every content form passes the phonotactic check, none is an English pronunciation, the
    forms keep ``min_lexicon_distance``, and the syllable and stress shares lie within four
    standard errors of the configured probabilities, for the configured sample size."""
    config = bank_config(tmp_path, 400)
    bank = ensure_bank(config, english)
    report = check_bank_rules(bank, english)
    assert report["forms"] == 400 and report["problems"] == []
    for k, p in config.wordforms.syllables.items():
        expected = report["syllables"][k]
        assert expected["expected"] == p
        assert expected["margin"] == pytest.approx(4 * math.sqrt(p * (1 - p) / 400), abs=1e-4)
    for word in bank.words:
        assert english.phonotactic(word.phones) and not english.is_pronunciation(word.phones)
    stripped = [w.stripped for w in bank.words]
    assert len(set(stripped)) == len(stripped)
    for word in bank.short_forms:
        assert len(word.phones) in (2, 3, 4) and english.phonotactic(word.phones)
        assert not english.is_common_pronunciation(word.phones)
    two, three, four = bank.two_phoneme(), bank.three_phoneme(), bank.four_phoneme()
    assert [w.label for w in two + three + four] == [w.label for w in bank.short_forms]
    assert bank.summary["short_forms"]["two_phoneme"] == len(two)
    assert bank.summary["short_forms"]["four_phoneme"] == len(four) > 0
    # the four-phoneme forms (stage d8a, WF.57) are CVCC or CCVC, apart from every two-phoneme
    # form of the bank; the three-phoneme forms are kept apart from them by the run, not the bank
    assert all(shape_of(w.phones) in ("CVCC", "CCVC") for w in four)
    assert not {w.stripped for w in four} & {w.stripped for w in two}
    for affix in bank.affixes:
        assert affix.position == "suffix" and affix.shape in ("C", "VC", "V")
    assert len({a.phones for a in bank.affixes}) == len(bank.affixes)


# ---------------------------------------------------------------------------------------------
# The keyed assignment
# ---------------------------------------------------------------------------------------------


def lexicon_of(run) -> dict[str, str]:
    """Each lexeme's word, by lexeme label."""
    return {record["lexeme"]: record["word"] for record in run.assignment.lexemes}


def collisions_of(run) -> set[str]:
    return set(run.summary()["assignment"]["lexemes"]["keyed_draws"]["collisions"])


def test_every_lexeme_takes_a_distinct_bank_form_and_no_derived_entry_collides(tmp_path):
    path = write_request(tmp_path)
    run = run_forms(request_config(tmp_path, path, count=300))
    words = lexicon_of(run)
    leaders = [x.label for x in run.config.request.leaders]
    assert len({words[label] for label in leaders}) == len(leaders)
    assert words["L.27"] == words["L.3"] and words["L.28"] == words["L.15"]
    content = run.lexicon.content
    assert [w.label for w in content] == sorted(
        (w.label for w in content), key=lambda s: int(s.split(".")[1])
    )
    assert {w.label for w in content} == {words[label] for label in leaders}
    assert all(w.bank_form == w.label for w in content)
    summary = run.summary()["assignment"]["lexemes"]
    assert summary["keyed_draws"]["lexemes"] == len(leaders)
    assert summary["assigned_by_the_mode"] + summary["assigned_by_keyed_draws"] == len(leaders)
    assert summary["bank_forms"] == 300
    # the inflected forms are derived entries of the bank, distinct from every bank form
    bank = run.bank
    inflected = [w for w in run.lexicon.words if w.kind == "inflected"]
    assert inflected and all(
        w.bank_form in {e.label for e in bank.derived.values()} for w in inflected
    )
    results = [strip_stress(tuple(e.result.split())) for e in bank.derived.values()]
    assert len(set(results)) == len(results)
    assert not any(bank.is_form(result) for result in results)
    # writing the run writes the derived entries to the bank's folder
    frame = pl.read_csv(run.write(tmp_path / "run") / "words.csv")
    derived = pl.read_csv(bank.folder / DERIVED_FILE)
    assert derived.height == len(bank.derived)
    assert set(derived["parent"].to_list()) <= {w.label for w in bank.words} | {
        w.label for w in bank.short_forms
    }
    # the run's words table names the bank form of every form the bank holds
    assert "bank_form" in WORD_COLUMNS and frame["bank_form"].null_count() == 0


def test_removing_a_lexeme_changes_no_other_lexemes_word(tmp_path):
    """Label stability. The one exception the specification allows is a collision: a lexeme
    whose draws hit a form that the removed lexeme held moves on to its next candidate, and the
    full run's summary names every lexeme that met a collision."""
    data = request_data()
    base = run_forms(request_config(tmp_path, write_request(tmp_path, data), count=300))
    words, collided = lexicon_of(base), collisions_of(base)
    for removed in [x for x in data["lexemes"] if "same_form_as" not in x]:
        label = removed["label"]
        if any(x.get("same_form_as") == label for x in data["lexemes"]):
            continue  # a homonym names it
        smaller = {
            **data,
            "lexemes": [x for x in data["lexemes"] if x["label"] != label],
            "inflect": [
                {**e, "lexemes": [y for y in e["lexemes"] if y != label]} for e in data["inflect"]
            ],
        }
        smaller["inflect"] = [e for e in smaller["inflect"] if e["lexemes"]]
        run = run_forms(request_config(tmp_path, write_request(tmp_path, smaller), count=300))
        after = lexicon_of(run)
        changed = {x for x in after if after[x] != words[x]}
        assert changed <= collided, (label, changed)


def test_adding_a_concept_changes_no_existing_word(tmp_path):
    data = request_data()
    base = run_forms(request_config(tmp_path, write_request(tmp_path, data), count=300))
    words, collided = lexicon_of(base), collisions_of(base)
    for position in (0, 7, len(data["lexemes"])):
        lexemes = list(data["lexemes"])
        lexemes.insert(position, {"concept": "CATEGORY.9", "pos": "noun", "label": "L.99"})
        larger = {**data, "lexemes": lexemes}
        run = run_forms(request_config(tmp_path, write_request(tmp_path, larger), count=300))
        after = lexicon_of(run)
        changed = {x for x in words if after[x] != words[x]}
        assert changed <= collided | collisions_of(run), (position, changed)
        assert after["L.99"] not in set(words.values())


def test_two_corpora_give_a_shared_concept_the_same_word(tmp_path):
    """The concepts the two requests share get the same bank form, in request order or not,
    unless a collision intervenes in one of them."""
    first = request_data()
    second = {
        **first,
        "lexemes": [
            {"concept": "EVENTTYPE2.1.2", "pos": "transitive_verb", "label": "X.1"},
            {"concept": "CATEGORY.3.1", "pos": "noun", "label": "X.2"},
            {"concept": "NEW.1", "pos": "noun", "label": "X.3"},
            {"concept": "PROPERTY.2", "pos": "adjective", "label": "X.4"},
            {"concept": "CATEGORY.1.1", "pos": "noun", "label": "X.5"},
            {"concept": "CATEGORY.1.1", "pos": "noun", "label": "X.6"},  # the second synonym
        ],
        "inflect": [],
    }
    # one bank for the two runs, under the test's folder
    bank = {"dir": str(tmp_path / "banks")}
    a = run_forms(
        request_config(tmp_path / "a", write_request(tmp_path / "a", first), count=300, bank=bank)
    )
    b = run_forms(
        request_config(tmp_path / "b", write_request(tmp_path / "b", second), count=300, bank=bank)
    )
    by_concept_a = {r["meaning"]: r["word"] for r in a.assignment.lexemes if r["lexeme"] != "L.26"}
    by_concept_b = {r["meaning"]: r["word"] for r in b.assignment.lexemes if r["lexeme"] != "X.6"}
    collided = collisions_of(a) | collisions_of(b)
    for concept, word in by_concept_b.items():
        if concept in by_concept_a and not collided:
            assert by_concept_a[concept] == word, concept
    # the synonyms of one concept draw from streams of their own, in both requests
    words_a = {r["lexeme"]: r["word"] for r in a.assignment.lexemes}
    words_b = {r["lexeme"]: r["word"] for r in b.assignment.lexemes}
    assert words_a["L.26"] != words_a["L.2"] and words_b["X.6"] != words_b["X.5"]
    if not collided:
        assert words_a["L.26"] == words_b["X.6"]
    # the same bank, read by both runs
    assert a.bank.id == b.bank.id and a.bank.folder == b.bank.folder


def test_the_run_is_deterministic_and_reads_the_bank_the_second_time(tmp_path):
    path = write_request(tmp_path)
    one = run_forms(request_config(tmp_path, path, count=300))
    two = run_forms(request_config(tmp_path, path, count=300))
    assert not two.bank.generated  # the folder holds the bank after the first run
    assert [w.record() for w in one.lexicon.words] == [w.record() for w in two.lexicon.words]
    assert one.assignment.lexemes == two.assignment.lexemes
    assert two.bank.derived.keys() == one.bank.derived.keys()


# ---------------------------------------------------------------------------------------------
# Function words and affixes from the bank
# ---------------------------------------------------------------------------------------------


def test_function_words_draw_keyed_pairs_of_short_forms(tmp_path):
    """Each function word has a pair of forms of the bank, a two-phoneme and a three-phoneme
    form, each by a draw keyed to its gloss (Jon's ruling WF.53). The glosses come in order of
    frequency, and the frequency decides only which form of its pair a word uses: the most
    frequent half (rounded up) use their short forms. Both forms of a pair are reserved: none is
    a content word or a form the content words reserve, and every form of every pair is
    ``min_distance`` from every form of every other pair."""
    from semantic_world.wordforms.bank import keyed_draw
    from semantic_world.wordforms.english import edit_distance

    path = write_request(tmp_path)
    run = run_forms(request_config(tmp_path, path, count=300))
    function_words = [w for w in run.lexicon.words if w.kind == "function"]
    glosses = run.config.closed_class.glosses
    assert [w.gloss for w in function_words] == list(glosses)
    assert [w.label for w in function_words] == [f"FUNCWORD.{i}" for i in range(1, 6)]
    short = math.ceil(len(glosses) / 2)
    assert all(len(w.phones) == 2 for w in function_words[:short])
    assert all(len(w.phones) == 3 for w in function_words[short:])
    bank = run.bank
    by_label = {w.label: w for w in bank.short_forms}
    report = run.summary()["closed_class"]["function_words"]
    pairs = report["pairs"]
    assert list(pairs) == list(glosses)
    for index, word in enumerate(function_words):
        pair = pairs[word.gloss]
        assert pair["used"] == ("short" if index < short else "long")
        assert len(by_label[pair["short"]].phones) == 2
        assert len(by_label[pair["long"]].phones) == 3
        assert word.bank_form == pair[pair["used"]]
        assert word.stripped == by_label[word.bank_form].stripped
    assert report["bank_forms"] == {w.gloss: w.bank_form for w in function_words}
    # every form of every pair is distinct and apart from every form of every other pair
    forms = [by_label[pairs[g][k]].stripped for g in glosses for k in ("short", "long")]
    assert len(set(forms)) == len(forms)
    distance = run.config.closed_class.min_distance
    for i, a in enumerate(forms):
        for b in forms[i + 1 :]:
            assert edit_distance(a, b) >= distance
    content = {w.stripped for w in run.lexicon.content}
    for form in forms:
        assert form not in content and form not in run.assignment.reserved
    # the first form of the stream assign:function:<gloss>:<class> that passes is the pair's
    two, three = bank.two_phoneme(), bank.three_phoneme()
    for gloss in glosses:
        first_two = two[keyed_draw(bank, f"function:{gloss}:short", len(two), lambda i: True)]
        first_three = three[keyed_draw(bank, f"function:{gloss}:long", len(three), lambda i: True)]
        # the first candidate is the pair's form unless the run's checks rejected it
        if pairs[gloss]["short"] != first_two.label:
            assert first_two.stripped in run.assignment.reserved or first_two.stripped in forms
        if pairs[gloss]["long"] != first_three.label:
            assert first_three.stripped in run.assignment.reserved or first_three.stripped in forms


def test_adding_a_function_word_changes_only_one_that_crosses_the_boundary(tmp_path):
    """Jon's ruling WF.53: adding a function word to a request changes no other function word's
    form, except one that crosses the boundary of the most frequent half, which takes its own
    other form. Four glosses give two of them short forms; a fifth moves the boundary to three,
    so the third gloss switches to its own short form; a sixth moves nothing."""
    runs = {}
    glosses = ["the", "a", "is", "not", "can", "with"]
    for n in (4, 5, 6):
        data = request_data()
        data["function_words"] = glosses[:n]
        folder = tmp_path / str(n)
        runs[n] = run_forms(request_config(folder, write_request(folder, data), count=300))
    forms = {
        n: {w.gloss: w.arpabet for w in run.lexicon.words if w.kind == "function"}
        for n, run in runs.items()
    }
    pairs = {n: run.summary()["closed_class"]["function_words"]["pairs"] for n, run in runs.items()}
    by_label = {w.label: w.arpabet for w in runs[4].bank.short_forms}
    # four to five: the pairs of the first four glosses are the same, "is" crosses the boundary
    # and takes its own short form, and the other three keep their forms
    for gloss in glosses[:4]:
        assert {k: pairs[4][gloss][k] for k in ("short", "long")} == {
            k: pairs[5][gloss][k] for k in ("short", "long")
        }
    assert pairs[4]["is"]["used"] == "long" and pairs[5]["is"]["used"] == "short"
    assert forms[5]["is"] == by_label[pairs[4]["is"]["short"]] != forms[4]["is"]
    for gloss in ("the", "a", "not"):
        assert forms[5][gloss] == forms[4][gloss]
    # five to six: the boundary stays at three, and no earlier function word changes
    for gloss in glosses[:5]:
        assert forms[6][gloss] == forms[5][gloss] and pairs[6][gloss] == pairs[5][gloss]
    assert len(runs[6].bank.two_phoneme()) >= 6  # the bank held a short form for every word


def test_the_frequency_order_gives_the_forms_and_reversing_it_moves_them(tmp_path):
    """The frequency order picks the form each gloss uses (WM.76 (4), WF.53): the most frequent
    half use their short forms. Reversing the order keeps every gloss's pair, keyed to the
    gloss, and switches the words that cross the boundary to their own other form."""
    data = request_data()
    forward = run_forms(
        request_config(tmp_path / "f", write_request(tmp_path / "f", data), count=300)
    )
    data["function_words"] = list(reversed(data["function_words"]))
    reverse = run_forms(
        request_config(tmp_path / "r", write_request(tmp_path / "r", data), count=300)
    )
    forms = lambda run: {w.gloss: w.arpabet for w in run.lexicon.words if w.kind == "function"}  # noqa: E731
    assert forms(forward) != forms(reverse)
    pairs = lambda run: run.summary()["closed_class"]["function_words"]["pairs"]  # noqa: E731
    glosses = request_data()["function_words"]  # the forward order
    # five glosses: the first three use their short forms, so the middle gloss keeps its form,
    # and the others switch within their own pairs
    for gloss in glosses:
        f, r = pairs(forward)[gloss], pairs(reverse)[gloss]
        if f["short"] == r["short"] and f["long"] == r["long"]:  # no collision intervened
            assert (forms(forward)[gloss] == forms(reverse)[gloss]) == (f["used"] == r["used"])
    middle = glosses[2]
    assert pairs(forward)[middle]["used"] == pairs(reverse)[middle]["used"] == "short"
    assert pairs(forward)[glosses[0]]["used"] == "short" != pairs(reverse)[glosses[0]]["used"]
    # the lexemes' words do not depend on the function words
    assert lexicon_of(forward) == lexicon_of(reverse)


def test_affixes_are_keyed_to_their_glosses(tmp_path):
    """Each affix item takes a bank affix of its position by a draw keyed to its gloss, so the
    order of the items and the other items change no gloss's affix."""
    data = request_data()
    a = run_forms(request_config(tmp_path / "a", write_request(tmp_path / "a", data), count=300))
    data["affixes"] = list(reversed(data["affixes"]))
    b = run_forms(request_config(tmp_path / "b", write_request(tmp_path / "b", data), count=300))
    by_gloss = lambda run: {x.gloss: (x.label, x.arpabet) for x in run.lexicon.affixes}  # noqa: E731
    assert by_gloss(a) == by_gloss(b)
    assert all(label.startswith("AFFIX.") for label, _ in by_gloss(a).values())
    assert set(by_gloss(a)) == {"PLURAL", "PAST"}
    assert len({arpabet for _, arpabet in by_gloss(a).values()}) == 2
    # the words of the lexemes do not depend on the order of the affix items either
    assert lexicon_of(a) == lexicon_of(b)


def test_more_affixes_than_the_bank_holds_is_an_error(tmp_path):
    data = request_data()
    data["affixes"] = [{"gloss": f"G{i}", "position": "suffix"} for i in range(7)]
    data["takes"] = {}
    data["inflect"] = []
    path = write_request(tmp_path, data)
    with pytest.raises(
        GenerationError, match="7 suffixes and the bank holds 6; raise bank.affixes.suffixes"
    ):
        run_forms(request_config(tmp_path, path, count=300))


def test_a_run_without_a_request_takes_the_first_pool_forms(tmp_path, english):
    config = bank_config(tmp_path, 60, wordforms={"pool": 25}, closed_class={"inflect": []})
    run = run_forms(config)
    bank = load_bank(run.bank.folder, english)
    content = run.lexicon.content
    assert [w.arpabet for w in content] == forms_of(bank)[:25]
    assert [w.label for w in content] == [f"WORD.{i}" for i in range(1, 26)]
    function_words = [w for w in run.lexicon.words if w.kind == "function"]
    assert len(function_words) == 15 and all(
        w.bank_form.startswith("SHORTFORM.") for w in function_words
    )
    assert [a.label for a in run.lexicon.affixes] != [] and run.lexicon.affixes[0].gloss == "PLURAL"
    # the minimal pairs of the run are counted among its own content words
    stripped = [w.stripped for w in content]
    from semantic_world.wordforms.english import edit_distance

    for word in content:
        expected = sum(
            1
            for other in stripped
            if other != word.stripped and edit_distance(word.stripped, other) == 1
        )
        assert word.lexicon_neighbors == expected


# ---------------------------------------------------------------------------------------------
# Derived entries
# ---------------------------------------------------------------------------------------------


def test_a_derived_entry_that_collides_is_an_error_naming_both(tmp_path, english):
    bank = ensure_bank(bank_config(tmp_path, 30), english)
    target = bank.words[3]
    entry = DerivedEntry(
        "WORD.1.AFFIX.1", "WORD.1", "inflection", "AFFIX.1", "suffix", target.arpabet, "none"
    )
    with pytest.raises(BankError, match=f"WORD.1.AFFIX.1 .* collides with {target.label}"):
        bank.record_derived(entry)
    other = DerivedEntry(
        "WORD.2.AFFIX.1", "WORD.2", "inflection", "AFFIX.1", "suffix", "K AE1 T S", "none"
    )
    bank.record_derived(other)
    clash = DerivedEntry(
        "WORD.5.AFFIX.2", "WORD.5", "inflection", "AFFIX.2", "suffix", "K AE1 T S", "none"
    )
    with pytest.raises(BankError, match="WORD.5.AFFIX.2 .* collides with WORD.2.AFFIX.1"):
        bank.record_derived(clash)
    # the same parent and affix give the same result, and are recorded once
    assert bank.record_derived(other) is other and len(bank.derived) == 1
    bank.write_derived()
    rows = pl.read_csv(bank.folder / DERIVED_FILE)
    assert rows.height == 1 and rows["result"][0] == "K AE1 T S"


def test_a_run_without_a_request_skips_an_inflected_form_that_collides(tmp_path, english):
    """A run without a request inflects the first forms of the pool with every affix; a form
    that would collide with a bank form, or with another inflected form, is skipped and
    reported, and no derived entry is recorded for it (WF.52)."""
    from semantic_world.wordforms.closed_class import skip_colliding
    from semantic_world.wordforms.english import syllabify
    from semantic_world.wordforms.generate import WordForm

    # the hand case's bank is made with the whole dictionary, the run's with the default one
    bank = ensure_bank(bank_config(tmp_path / "hand", 30), english)
    stem = WordForm("WORD.9", syllabify(("B", "AA1", "T"), english.onsets), False)
    stem.bank_form = "WORD.9"
    eighth = WordForm("WORD.8", syllabify(("B", "AA1", "T", "S"), english.onsets), False)
    eighth.bank_form = "WORD.8"
    stems = {"WORD.9": stem, "WORD.8": eighth}
    first = WordForm(
        "WORD.9.AFFIX.1",
        syllabify(tuple(bank.words[4].phones), english.onsets),
        False,
        kind="inflected",
        stem="WORD.9",
        affix="AFFIX.1",
    )
    second = WordForm(
        "WORD.9.AFFIX.2",
        syllabify(("B", "AA1", "T", "S"), english.onsets),
        False,
        kind="inflected",
        stem="WORD.9",
        affix="AFFIX.2",
    )
    third = WordForm(
        "WORD.8.AFFIX.3",
        syllabify(("B", "AA1", "T", "S"), english.onsets),
        False,
        kind="inflected",
        stem="WORD.8",
        affix="AFFIX.3",
    )
    skipped: list[dict[str, str]] = []
    kept = skip_colliding(
        bank, stems, bank.affixes, [(first, "a"), (second, "b"), (third, "c")], skipped
    )
    # the entry an earlier run recorded for the same stem and affix is no collision
    from semantic_world.wordforms.bank import DerivedEntry

    bank.record_derived(
        DerivedEntry(
            "WORD.9.AFFIX.2", "WORD.9", "inflection", "AFFIX.2", "suffix", "B AA1 T S", "none"
        )
    )
    again: list[dict[str, str]] = []
    assert [
        f.label for f, _ in skip_colliding(bank, stems, bank.affixes, [(second, "b")], again)
    ] == [second.label]
    assert again == []
    assert [form.label for form, _ in kept] == ["WORD.9.AFFIX.2"]
    assert [s["stem"] for s in skipped] == ["WORD.9", "WORD.8"]
    assert skipped[0]["reason"] == (
        f"the form collides with {bank.words[4].label}, which has the same phonemes"
    )
    assert skipped[1]["reason"].startswith("the form collides with WORD.9.AFFIX.2")
    assert stem.label == "WORD.9" and set(bank.derived) == {("WORD.9", "AFFIX.2")}
    # in a whole run, every inflected form is distinct from every bank form and from each other
    inflect = [{"words": "all", "affixes": ["PLURAL", "PAST", "PROGRESSIVE"]}]
    config = bank_config(tmp_path, 200, wordforms={"pool": 200}, closed_class={"inflect": inflect})
    run = run_forms(config)
    inflected = [w for w in run.lexicon.words if w.kind == "inflected"]
    assert inflected and len({w.stripped for w in inflected}) == len(inflected)
    bank_forms = {tuple(strip_stress(w.phones)) for w in load_bank(run.bank.folder, english).words}
    assert not any(w.stripped in bank_forms for w in inflected)
    collisions = [
        s for s in run.lexicon.closed_class["inflected"]["skipped"] if "collides" in s["reason"]
    ]
    assert all(s["reason"].startswith("the form collides with ") for s in collisions)


def test_derived_entries_accumulate_across_runs(tmp_path, english):
    """A second run on the same bank adds the derived entries it needs and keeps the others."""
    first = request_data("some")
    a = run_forms(request_config(tmp_path, write_request(tmp_path, first), count=300))
    a.write(tmp_path / "a")
    before = pl.read_csv(a.bank.folder / DERIVED_FILE)
    b = run_forms(request_config(tmp_path, write_request(tmp_path, request_data("all")), count=300))
    b.write(tmp_path / "b")
    after = pl.read_csv(b.bank.folder / DERIVED_FILE)
    assert set(before["label"].to_list()) <= set(after["label"].to_list())
    assert after.height > before.height
    assert after["label"].n_unique() == after.height and after["result"].n_unique() == after.height


# ---------------------------------------------------------------------------------------------
# The command, and the caches on a second run
# ---------------------------------------------------------------------------------------------


def test_the_bank_command_reports_and_checks_the_bank(tmp_path, capsys):
    config = tmp_path / "bank.yaml"
    config.write_text(
        yaml.safe_dump(
            {"bank": {"count": 40, "dir": str(tmp_path / "banks")}, "wordforms": {"pool": 10}}
        )
    )
    assert main(["bank", str(config), "--check"]) == 0
    report = yaml.safe_load(capsys.readouterr().out)
    assert report["bank"]["count"] == 40 and report["generated_now"]
    assert report["rules"]["forms"] == 40 and report["rules"]["problems"] == []
    assert main(["bank", str(config)]) == 0
    assert not yaml.safe_load(capsys.readouterr().out)["generated_now"]
    assert main(["forms", str(config), "--out", str(tmp_path / "run")]) == 0
    out = capsys.readouterr().out
    assert "bank " in out and "40 forms" in out
    written = yaml.safe_load((tmp_path / "run" / "config.yaml").read_text())
    assert written["provenance"]["bank"]["id"] == report["bank"]["id"]
    assert yaml.safe_load((tmp_path / "run" / "summary.yaml").read_text())["bank"]["count"] == 40


@needs_audio
@pytest.mark.slow
def test_a_second_run_synthesizes_and_computes_nothing_new(tmp_path):
    """The audio, the front ends, and the fixed embeddings' pretrained layers are cached once
    per form and token: a second run of a corpus reads every clip and every front end from the
    cache and writes the same tables."""
    from semantic_world.wordforms import run_frontends, run_synthesis

    path = write_request(tmp_path)
    config = request_config(tmp_path, path, count=300)
    first = run_frontends(run_synthesis(run_forms(config)), tmp_path / "first")
    assert first.synthesis.summary()["synthesized"] > 0
    cache = Path(config.synthesis.cache_dir)
    files = {p.relative_to(cache) for p in cache.rglob("*") if p.is_file()}
    frontends = {p for p in files if p.parts[1] == "frontends"}
    assert frontends, "the front ends are cached per token"
    second = run_frontends(run_synthesis(run_forms(config)), tmp_path / "second")
    summary = second.synthesis.summary()
    assert summary["synthesized"] == 0 and summary["read_from_cache"] > 0
    assert {p.relative_to(cache) for p in cache.rglob("*") if p.is_file()} == files
    for name in first.frontends:
        assert second.frontends[name].summary()["computed"] == 0
        a = first.frontends[name].frames[:]
        b = second.frontends[name].frames[:]
        assert a.shape == b.shape and (a == b).all()
    shutil.rmtree(tmp_path / "second")
