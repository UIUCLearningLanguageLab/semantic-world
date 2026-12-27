# The word bank

Specification, December 18, 2026. Written in the planning conversation of phase (d), for handoff to Claude Code. **Built on December 19, 2026** (see "As built" below). Decided by Jon as ruling 17 of phase (d), logged as WM.93 (`docs/specs/WORLD_PHASE_D.md`, "Decisions"). It changes two sections of `docs/specs/WORDFORM_PIPELINE.md`, "Layer 1: word forms" and "Sound–meaning assignment", whose notes point here. It is stage **wb** of phase (d): built in parallel with the world stages, and before stage d8.

## What changes, and why

Today each corpus's word-form run makes a pool of `wordforms.count` forms and assigns them to the corpus's lexemes. The pool depends on the count, so a change of count gives nearly every lexeme another word (with 64 in place of 60, 57 of the 58 tiny content lexemes got another word, stage c5b). Every phase that adds words then either reshuffles every word or works against a full budget.

The sound rules are orthogonal to the world and to the corpus. So the forms are made once, in a **word bank**, and each corpus draws from it. What is about the corpus stays per corpus: which concepts get words, how sound is tied to meaning, and the order of the function words by frequency.

## The bank

- **What it holds.** `bank.count` content forms (default 10,000), the short forms for function words, and the affixes, made by the existing generator of layer 1 and of the closed-class forms, from the same sound settings (syllable weights, stress, onsets and rimes, rejections, the IPA table). Every form's syllables are the maximal-onset split of its phonemes, the split that the dictionary's words, the inflected forms, and a bank read back from its folder get, whether the run made the bank or loaded it (Jon's ruling WF.56 of December 24, 2026): the generator syllabifies each drawn content word again by that rule before the bank is written.
- **One bank per sound system.** A bank's identity, `bank_id`, is the SHA-256 hash of its sound settings, its seed, and its generator's version. A language with another phonology (no consonant clusters, tones) is another bank. A corpus's word-form run names the bank it uses, and its outputs record the `bank_id`.
- **Prefix stability.** The bank is generated in a fixed order, so that the first `n` forms of a bank of any larger count are the bank of count `n`. A study that needs more forms raises the count without changing any earlier form.
- **Tags.** Each form carries its properties in `bank/words.csv`: the phonemes (ARPABET and IPA), the spelling, the syllable count, the stress pattern, the first sound and its class (consonant or vowel), the length in phonemes, and the flags of the existing statistics. An assignment can filter and weight by them.
- **Where it lives.** `runs/wordforms/banks/<bank_id>/` (ignored by git), with `bank.yaml` (the settings and the identity), `words.csv`, `short_forms.csv`, `affixes.csv`, and `derived.csv`.

## Derived entries

A form built from a bank form by a rule is a **derived entry**: an inflected form today, and later a derived word or a member of a word family (on the language to-do list). Each derived entry records its parent form, its operation (an affix and its position, or a later rule), and its result. The same parent and the same operation always give the same result. A derived entry that collides with a bank form or another derived entry is an error that names both. Derived entries are added to `derived.csv` as corpora need them, and are synthesized and cached like any form.

## Assignment

- **Stable by label.** In the `arbitrary` mode (the default), each concept's word is drawn from the bank by a draw keyed to the concept's label: the stream part `assign:<label>` of the bank's seed draws candidate indices until it finds a form that no other lexeme of the corpus holds and that passes the corpus's checks (for example, that it can take the affixes its part of speech needs). Adding or removing a lexeme then changes no other lexeme's word, and two corpora that share a concept give it the same word, when no collision intervenes.
- **The other modes** (`target_correlation`, `branch_markers`, `acoustic_mapping`) choose among bank forms as they choose among pool forms today. They optimize over the whole set of lexemes, so their stability holds for one set of lexemes, not across sets. The stated property is the arbitrary mode's.
- **Function words** keep their order by frequency in the corpus (WM.76 (4)); the most frequent half take the bank's short forms, in the bank's order. The to-do items on a noisy relation of frequency and length, and on forms stable across corpora, stay open. *(As built since Jon's rulings WF.53 and WF.57: each function word owns a pair of short forms, a short and a long one, keyed to its gloss, and the frequency picks which it uses; since stage d8a of phase (d) the pairs are owned in the order of the grammar's fixed list, the first words two-sound pairs while the class lasts and the later ones three-sound pairs from the bank's third class. See "As built".)*
- **Affixes** come from the bank's affixes.

## Audio and embeddings

- **Once per form, lazily.** A form is synthesized, for each speaker and token of a run's settings, the first time any corpus uses it, and the clips are stored in the existing audio cache (`runs/wordforms/cache/`, keyed by a hash of the phonemes and the synthesis settings). Every later run reads them. The front ends and the fixed embeddings (HuBERT and the others that need no training) are cached per token the same way.
- **Learned encoders** trained on a study's own audio stay per run, as now.
- **The acoustic mapping** changes a form's recordings by its meaning, so its clips are cached under the mapping's settings and never shared with unmapped runs.

## Configuration

A word-form configuration gains `bank: {count: 10000, seed: 1}` beside its sound settings, and drops `wordforms.count`. `data/wordforms/corpus_tiny.yaml` and `corpus_default.yaml` name the same bank.

## Determinism

The bank is a function of its settings, its seed, and the generator's version. The keyed assignment is a function of the bank, the concept labels, and the corpus's checks. Every corpus's words, given a bank, are independent of the order and the number of its other lexemes in the arbitrary mode.

## Migration

Every word of every corpus changes once, when the bank arrives. The tiny and default word forms are remade from the bank; the snapshot of figures and the guides' figures are rewritten by their commands; `docs/guides/WORDFORMS.md` describes the bank. No later phase changes an existing word by adding a lexeme.

## Acceptance

- Prefix stability: the bank of count 5,000 equals the first 5,000 forms of the bank of count 10,000.
- Label stability: removing a lexeme from the tiny corpus's request changes no other lexeme's word; adding a new concept changes no existing word.
- Two corpora that share a concept give it the same word (the tiny and default corpora, on their shared function and generic concepts, and on any shared content concept).
- No two lexemes of a corpus share a form; no derived entry collides.
- The bank's forms follow the configured sound rules: the statistics of layer 1 (syllable and stress distributions, phonotactic checks) hold of the bank within sampling margins stated from the configuration.
- A second run of a corpus synthesizes nothing new; its run time is recorded in the guides.

## As built

Stage wb was built on December 19, 2026, as specified, with the engineering choices WF.34 to WF.52 of `docs/DECISIONS.md` (the proposal file is `docs/proposals/2026-12-19-wordforms-stage-wb-decisions.md`). The cause of the reshuffle that the stage set out from was the assignment's permutations of the pool, not the generator, whose forms were already prefix-stable; the one count-dependent draw of the generator, the slots of the real words in the `english` and `mixed` sources, follows a counting rule now. The bank's identity covers the sound settings, the closed-class shapes, the seed, and the generator's version, and a larger count extends a bank in its folder. The short forms are two ordered lists, two-phoneme and three-phoneme, up to `bank.short_forms` of each, each from a stream of its own so that both are prefix-stable; since Jon's ruling WF.53 of December 20, 2026, on the stage's first open question, each function word draws a pair of them, one of each list, by a draw keyed to its gloss (`assign:function:<gloss>:short` and `:long`), both reserved and kept `min_distance` from every other pair's forms, and its frequency in the corpus decides only which of its own two forms it uses (the most frequent half, rounded up, their short forms), so that a word that crosses the boundary takes its own other form and no other function word changes; the bank (version 2) draws its three-phoneme forms apart from every two-phoneme form the rules allow, so that the two classes never compete, and a function word for which the small two-phoneme class (22 forms under the default rules) has no form left has its long form alone and is named in the run's summary. Jon's ruling WF.55 of the same day has a rendered corpus's `stats.yaml` carry the keyed draws of its word-form run (`wordforms.first_draw`, `later_draw`, and `collisions`, with the labels of the lexemes involved), and WF.54 keeps `wordforms.pool` at 500. And the affixes are drawn against a fixed sample of 1,000 pseudowords, the suffixes (`AFFIX.<n>`) and the prefixes (`PREFIX.<n>`) each from a stream of its own. A run without a request, which inflects the first forms of the pool with every affix, skips an inflected form that would collide and reports it (WF.52); the error for a colliding derived entry is kept for runs with a request, whose keyed draws avoid such words. The keyed draw's collisions are recorded in the run's summary, under `assignment.lexemes.keyed_draws`, so a word that depends on another lexeme is named. The front ends and the configured layer of a pretrained embedding are cached per clip; the fixed projections and the learned encoders stay per run. `python -m semantic_world.wordforms bank CONFIG [--check]` makes or extends a bank and checks it against the sound rules. A follow-up of December 24, 2026, under Jon's ruling WF.56, made the generator syllabify each drawn content word by the maximal-onset rule before the bank is written, because the generator had kept the onset-and-rime split it drew while `load_bank` split the stored phonemes by maximal onset, so that a run that made the bank and a run that loaded it held different syllables for some forms (9 of 200 in the tests' bank). The split changes no phoneme, no stress, and no written output, and the bank's version stays 2. Stage d8a of phase (d) (December 26, 2026, `docs/proposals/2026-12-26-corpus-stage-d8-decisions.md`, WM.E539) built Jon's ruling WF.57 of December 20, 2026, on the stage's third open question: the bank (version 3) holds a third class of short forms, four-phoneme forms of the shapes CVCC and CCVC from a stream of its own (`bank:short_forms_4`), kept `min_distance` from every two-phoneme form the rules allow; the function words own their pairs in the order of the grammar's fixed list, which the corpus writes into the request as `function_word_order`, the first words a two-phoneme short form and a three-phoneme long form while a usable two-phoneme form is left, and the later ones a three-phoneme short form and a four-phoneme long form (`three_sound_class` in the run's summary, `class` in each pair; `without_a_short_form` is gone); the frequency still picks which of its two forms a word uses. The bank's identity moved once for the version, its content forms and affixes unchanged. Because the keyed draws collide in the small two-phoneme class, the order of the draws decides which word keeps a contested form, and 12 of the 19 function words of the corpora of December 20, 2026, got other forms, which the ruling had not expected; the stage reports it to Jon as its open question 1.

## Not in this change

Part-of-speech shape preferences, derivational morphology, and word families with drift, each a later use of the tags and the derived entries (on the language to-do list).
