# Instructions for Claude Code

This file is read at the start of every Claude Code session in this repository.

## What the project is

Semantic World is an artificial world for comparing cognitive models. A simulated world supplies input to agents. Different cognitive models run "in the head" of the agents. We compare which kinds of models learn which tasks best, and why. See `README.md` for the overview.

## What to read, in order

For work on the world package or the corpus (the disembodied simulation), read `docs/specs/WORLD_AND_LANGUAGE.md` (item 9) and the world guide `docs/guides/WORLD.md` first, and for phase (c) also `docs/specs/WORLD_PHASE_C.md` (item 10), then the corpus guide and the older specifications as needed. Items 1 to 3 are the 3D engine's.

1. `docs/specs/MILESTONE_1.md` — the current build specification: scope, world content, build stages, and acceptance tests. Start here.
2. `docs/CONTRACTS.md` — the ten contracts between the engine, the world, the agents, and the viewer. The contracts are the source of truth for every interface and file format.
3. `docs/ENTITY_DEFINITIONS.md` — how bodies, sensors, actuators, and minds are defined.
4. `docs/specs/TAXONOMY_GENERATOR.md` — the taxonomy feature generator: a standalone Python program in `python/semantic_world/taxonomy/` that builds datasets of categories, instances, and binary features with recorded rules. It does not use the Rust engine. Since stage a5b of the world-and-language refactor the generator writes the labels of `WORLD_AND_LANGUAGE.md` and makes no CAN features: they are the one-place event types of the world package.
5. `docs/specs/TAXONOMY_RELATIONS.md` — the extension of the generator with scalar dimensions, transitive verbs, and a verb taxonomy. The decided proposals in `docs/proposals/` are part of both taxonomy specifications. The scalars stay in the taxonomy; the verbs, their constraints, projections, and relation statistics live in the world package since stage a5b, as the two-place event types (`python/semantic_world/world/event_tree.py`, `constraints.py`, `projections.py`, `relation_stats.py`).
6. `docs/specs/WORDFORM_PIPELINE.md` — the word-form pipeline: a Python program in `python/semantic_world/wordforms/` that makes spoken word forms, synthesizes them, and builds sound embeddings.
7. `docs/specs/CORPUS_GENERATOR.md` — the corpus generator: a Python program in `python/semantic_world/corpus/` that writes documents about the taxonomy's world in an artificial language, with a parse tree and a logical form for every sentence. Its numbered decisions, and the proposals they point to, are part of the specification.
8. `docs/specs/CONNECTED_SPEECH.md` — the plan for spoken sentences: whole utterances, alignment, pauses, speakers, and register. Planned, not built.
9. `docs/specs/WORLD_AND_LANGUAGE.md` — the world-and-language refactor: one world model of state and change for both simulation modes (fluents, event types with preconditions and effects, time steps), a new package `python/semantic_world/world/`, and the corpus rebuilt on that model. Built in phases and stages. Its decisions were reviewed by Jon on October 7, 2026, and are logged as WM.1 to WM.33 in `docs/DECISIONS.md`. Phase (a) is built (stages a1 to a8: the world package, the cut-over of the taxonomy and the corpus, the labels, states, changes, causal statements, descriptions, the documentation, and the regenerated datasets); the engineering choices of each stage are in `docs/proposals/` and logged as WM.E rows. Phase (b) is built: stage b1 (conditional effects), stage b2 (the world's comparisons and numeric fluents), stage b3a (the corpus's comparisons of scalars: relative gradable adjectives as comparisons, comparatives, and the comparison classes read from the world), and stage b3b (the numeric fluents in the corpus, `RAISES` and `LOWERS`, conditional causal statements, and the tense affix on the auxiliaries), each with a proposal file in `docs/proposals/`. Phase (c) is specified in `docs/specs/WORLD_PHASE_C.md` (item 10) and is built (stages c1 to c5b, completed on November 4, 2026): stage c1 (places, the static side) is built, after Jon's ruling WM.60 that every real the world draws is rounded to 4 decimals when drawn, stage c2a (pair fluents from an event file: the definition, the runtime, and the fixtures) is built, after Jon's ruling WM.61 that the taxonomy's similarity range is written at 6 decimals, and stage c2b (the generation of pair fluents) is built, under Jon's ruling WM.63 that the phase (c) settings live in `data/world/tiny_full.yaml` and `default_full.yaml` until stage c4, so that the tiny and default corpora keep running on their own worlds. Stage c3 is split in two (Jon's decision WM.64): c3a (locations as given by hand: location fluents, habitats, moves and acts from an event file, places in episodes and histories, the location fixtures, and the chain example `data/world/tiny_place_chain.yaml`) is built, and so is c3b (the generated location dynamics: drawn moves and acts from `world:place_dynamics`, `SAME` on location fluents in drawn preconditions and the quota `same_rules`, the `place_kind` key of Jon's ruling WM.65, achievability over every effect of the world under WM.66, the location statistics, and `pair_fluents.locations: 1` in `tiny_full.yaml` and `default_full.yaml` under WM.63, with the tiny place requirements reading the place under WM.62), which completes the world side of phase (c). Stage c4 is split in three (Jon's decision WM.71): c4a (the worlds and the truth oracle, built on October 29, 2026: the Boolean rule of WM.70, under which an effect that can never change the state is drawn again; the cut-over of WM.63, which moved the phase (c) settings into `tiny.yaml` and `default.yaml` and removed `tiny_full.yaml` and `default_full.yaml`; the oracle's replay of pair fluents and places; and the corpus running on worlds with pairs and places without naming them) is built, and so are c4b (October 29, 2026, under Jon's rulings WM.72: the lexicon of pair fluents, `SAME`, places, place features, and place event types; prepositional predicates and their word order; places as referents; the predicate kind `pair_state`; moves and acts in narratives; result sentences with pairs and places; and the word forms remade) and c4c (October 29, 2026, under Jon's rulings WM.73: the initial states with pairs, places, and `SAME`; place poles as modifiers; places described and compared; blocked place events with the move rule; and the state, event, and `able_now` sets with pair, location, `SAME`, and place event items and the change `object`), which complete the instance level of phase (c); stage c5a (November 4, 2026, under Jon's rulings WM.74: the class level's grammar and statements: the bound pronoun `them` and the generic noun `SOMEPLACE`; relative clauses with a prepositional predicate and `grammar.word_order.stranding`; quantified objects of prepositions; causal statements with pair literals, `SAME`, and `SOME`, about the event types between entities and the place event types; profile statements, enumerated and checked; and the rule for comparisons and the compared scalar's poles) is built, and so is c5b (November 4, 2026, under Jon's rulings WM.75: a preposition for every pair fluent the dynamics use; documents about pair fluents, with their profile statements, about categories of places, with the fixed test of the place taxonomy and the capacity facts about place event types, and about place features and place event types; the causal sets with pair literals and place event types, the profile sets, and the class sets about places; no mirror statements; and comparisons that try another scalar before they are skipped), which completes phase (c).
10. `docs/specs/WORLD_PHASE_C.md` — phase (c) of the world-and-language refactor: pair fluents (two-place fluents with profiles, `PAIRFL.<n>`), places from a second run of the taxonomy generator, location as a pair fluent toward places, place event types (moves and acts at a place), emergent habitats, and the corpus's statements about them. Decided with Jon on October 15 and 16, 2026 (WM.36 to WM.59). Built in seven stages, c1 to c5b; stage c1 (places: the taxonomy's `labels.kind`, the second taxonomy run, place event types with requirements only, their capacities and statistics, and `view --places`) and stage c2a (pair fluents between entities as an event file defines them: their symbols, literals, initial pairs, compiled literals, the runtime's state and invariant, non-interference over pairs, the `spatial` block, pair changes in histories, and the fixtures) are built, and so is c2b (the generation of pair fluents: drawn profiles and initial rates, pair literals in preconditions, pair effects, and pair conditions at their shares, derived fluents over `SOME` and `SOMEOF`, the `pair_fluents` statistics, and the configurations `tiny_full.yaml` and `default_full.yaml`), and c3a (locations as given by hand: location fluents with the total functional profile, initial places from habitats, moves and acts at a place as an event file gives them, `SAME` and `SOMEOF` on location fluents, places in episodes and histories, the fixture format's `initial_places`, and the place chain example); c3b (the generated location dynamics, built on October 21, 2026: every place event type of a world with location fluents is a drawn move or act, with `place_kind` in its record, two-place event types require `SAME` on the location fluent by the quota and the share, and `tiny_full.yaml` and `default_full.yaml` carry the location settings) completes the world side, with a follow-up of October 28, 2026, under Jon's rulings WM.67 (a density band for the place requirements, and the habitat strength 2 in the full worlds) and WM.68 (an event file's condition that the precondition fixes is an error), and a second follow-up of the same day under WM.69 (the habitats are tested as a mechanism, not for significance, with their expected effect sizes as figures); stage c4a (October 29, 2026, under Jon's decisions WM.70 and WM.71: the Boolean rule, the cut-over of WM.63, the truth oracle on pairs and places, and the corpus on the full worlds saying nothing about them) begins the corpus side; stage c4b (October 29, 2026, under WM.72: the lexicon, the prepositional predicates, places as referents, `pair_state`, moves and acts in narratives, and result sentences with pairs and places) states them at the instance level, and stage c4c (October 29, 2026, under WM.73: the initial states with pairs, places, and `SAME`, place poles as modifiers, places described and compared, blocked place events, and the test sets with the change `object`) completes the instance level; stage c5a (November 4, 2026, under WM.74: `them`, `SOMEPLACE`, relative clauses with a prepositional predicate and stranding, quantified objects of prepositions, causal statements with pair literals and about place event types, profile statements enumerated and checked, and the rule for comparisons) builds the class level's grammar and statements; and stage c5b (November 4, 2026, under WM.75: the prepositions of every used pair fluent, the documents about pair fluents and places, the causal, profile, and class test sets, and the end-of-phase runs) builds the class level's documents and test sets, with a change-track follow-up of November 5, 2026, under Jon's rulings WM.76 on the stage's six open questions (capacity facts about places in the documents about categories of entities; no initial-state sentence and no state item about a pair fluent that can never hold; the corpus guide's examples written by the figures script). Phase (c) is complete; read `WORLD_AND_LANGUAGE.md` first. Phase (d) is specified in item 11.
11. `docs/specs/WORLD_PHASE_D.md` — phase (d) of the world-and-language refactor: sorts and signatures, computed facts (partners related, partner with a feature, partner related to another, and chains), declared profiles, links between pair fluents and carrying, places in space (coordinates and adjacency), parts as features of the whole (part properties and counts) and components, the reachability analysis with its depth measure, and the corpus's statements about all of them. Decided with Jon between November 12 and December 18, 2026 (WM.77 to WM.104). Eleven stages, d1 to d11, with the word bank (item 12) as stage wb. Stage d1 (sorts and signatures: the `sorts` block and a signature on every symbol of `definition.json`, the loader's checks against them, every program reading them in place of its own checks for places, and `SAME.PAIRFL.k` as a declared computed fact, symmetric, whose symmetry the corpus reads in one place) is built, on December 19, 2026, with its engineering choices in `docs/proposals/2026-12-19-world-stage-d1-decisions.md` and logged as WM.E376 and following; every world's identity moved once and nothing else changed. Stage d2 (computed facts of forms 1 to 3 with direction, `PARTNERS.PAIRFL.k.R`, `SOME`/`SOMEOF.PAIRFL.k.WITH.F`, and `VIA`/`VIAOF.PAIRFL.k.R` over the static relations `LOWER` and `HIGHER`, with form 4 reserved for stage d6; the backward functional profile; computed literals in preconditions, conditions, and derived rules, from event files and from generation; the reachability analysis with its depth measure and the dependency summary, which the rules of WM.70, WM.75 (2), and WM.76 (3) read since; the role analysis; the hand fixtures 45 to 48, with the specification's fixture 2 deferred to stage d4; and the held-apart configurations `data/world/tiny_full.yaml` and `default_full.yaml`, which carry the phase (d) settings until stage d7 under WM.63's pattern) is built, on December 20, 2026, with its engineering choices in `docs/proposals/2026-12-20-world-stage-d2-decisions.md` and logged as WM.E388 and following; with the stage's settings off every world is byte-identical to the world of stage d1, and the tiny and default worlds and corpora are unchanged. Stages d3 to d11 are specified, not yet built. Read `WORLD_AND_LANGUAGE.md` and `WORLD_PHASE_C.md` first.
12. `docs/specs/WORD_BANK.md` — the word bank: word forms made once per sound system and shared by every corpus, assigned to lexemes by a draw keyed to their labels (WM.93). Specified, not yet built: stage wb of phase (d), before stage d8. It changes two sections of `WORDFORM_PIPELINE.md` (item 6).
13. `docs/DECISIONS.md` — the log of every design decision of the taxonomy, word-form, and corpus programs, and of the world model. Append new decisions to it.
14. `docs/guides/` — user guides for the world package (`WORLD.md`: what a world is, the commands, the outputs, the configuration, the default world's figures, the two-place share and its levers), the taxonomy generator (`TAXONOMY.md`), the word-form pipeline (`WORDFORMS.md`), and the corpus generator (`CORPUS.md`). `README.md` there has the full chain.
15. `docs/ENVIRONMENT_SURVEY.md` — background only: why the stack was chosen.

The project's planning documents (decisions, to-do lists, research goals, and the first study) live in a private folder that is not available in this repository. Everything needed to build is in `docs/`. If something seems missing, ask rather than guess.

## Working rules

- **On the staged track, work through the build stages in order.** Finish one stage, with its tests passing, before starting the next. Commit at the end of each stage. A piece of work on the change track is one session, committed at its end.
- **What is approved.** The contract additions in `MILESTONE_1.md` are approved, and are also recorded in `CONTRACTS.md`. Items marked **Proposed** in `CONTRACTS.md` are the working design for milestone 1.
- **The contracts are binding.** Never change an interface, file format, or data-file schema in a way that disagrees with `docs/CONTRACTS.md`. If the implementation shows that a contract is wrong or incomplete, stop and write a proposal in `docs/proposals/` (the question, the options, and a recommendation), then ask Jon.
- **Ask about design, decide engineering.** Questions that change the contracts, the world's content, or what agents are given go to Jon. Small engineering choices inside a crate do not.
- **No world content in engine code.** Entity types, numbers, actions, and rules belong in `data/` files. The engine runs any world and hard-codes none. Survival-specific logic that cannot be written as data goes in a named rule module, with its parameters in data.
- **Determinism is a requirement.** Follow the determinism section of `MILESTONE_1.md`: named random streams from one master seed, no hash-map iteration order in simulation logic, and state-hash tests.
- **The world gives no reward.** `step` never returns reward. Reward is computed on the agent's side.
- **Privileged access is labeled.** Only scripted agents and tests may read the full world state, through calls clearly marked as privileged.
- **Tests before done.** Every stage lists acceptance tests, and every change has a test of what it changed. Write the tests, run the tests, and report the results honestly, including anything skipped.
- **Record the run times, and never cap by default.** On the staged track, every stage records the default world's and corpus's run times in the guides (`docs/guides/README.md`, `WORLD.md`, `CORPUS.md`), timed with nothing else running, and the stage's proposal file flags any growth of more than half, with its cause. There is no hard time limit on the default run. A step is never made cheaper by changing what it produces by default: a step that becomes too slow gets a setting that a study can turn on (for example a cap on an enumeration), with the full version as the default. (Jon's ruling 3 on stage a8.)

## Two tracks of work

- The staged track is for redesigns: a specification, build stages, a proposal file for each stage, WM.E rows for engineering choices, reference runs, and the full check list. Jon says when a piece of work takes the staged track.
- The change track is for everything else: a fix, a new setting, a small feature, a follow-up of a stage. It runs in one session.
  - Write a proposal file only when a design question comes up, and then stop and ask Jon.
  - Add a row to `docs/DECISIONS.md` only for a decision Jon makes. Engineering choices go in the commit message.
  - Run the fast tier of the tests while working, and the full check list once before committing.
  - Regenerate a dataset only when the change alters that output. Then rewrite the snapshot of figures (`python -m semantic_world.figures snapshot`) and the guides' figures (`python -m semantic_world.figures guides`), and say in the commit message which figures moved and why.
  - Update a guide only where the change touches what the guide describes.
- When it is unclear which track a piece of work takes, ask Jon.

## Tests

- Two tiers. `pytest -n auto` runs the fast tier, on tiny worlds, on every core, in about two and a half to three and a half minutes (3 minutes 0 seconds on December 20, 2026, stage d2, for 2,190 tests; 2 minutes 52 seconds on November 4, 2026, stage c5b, for 2,093 tests, when main's fast tier took 2 minutes 47 seconds the same hour; 3 minutes 27 seconds the same day, stage c5a, when main's fast tier took 2 minutes 58 seconds on the same machine; 2 minutes 18 seconds on October 29, 2026, stage c4c; 2 minutes 24 seconds on October 29, 2026, stage c4b; 2 minutes 33 seconds on October 29, 2026, stage c4a; 2 minutes 29 seconds on October 28, 2026, the second stage c3b follow-up; 2 minutes 22 seconds on October 28, 2026, the stage c3b follow-up; 2 minutes 27 seconds on October 21, 2026, stage c3b; 2 minutes 20 seconds on October 21, 2026, stage c3a; 2 minutes 11 seconds on October 21, 2026, stage c2b; 1 minute 47 seconds on October 15, 2026, stage b3b). `pytest --slow -n auto` runs the tests that need default-scale runs, and the word-form audio tests. The full check list runs both (`pytest --all -n auto`). A test of the tiny world is in the fast tier whatever its run time (Jon's ruling 5 on the process cleanup).
- Properties, not counts. A test checks what must be true: truth by the oracle, an invariant of the output, determinism of the same seed. A test never pins a count of a default or tiny run.
- One snapshot of figures. The figures of the default and tiny runs live in `tests/figures/snapshot.yaml`, compared by one test. `python -m semantic_world.figures snapshot` rewrites the snapshot on purpose and prints what moved.
- Bounds come from the configuration. A test that checks a rate states its bound from the configured rate and a sampling margin for the sample size, never a number fitted to the last run. A failing bound is a finding to report, not a number to lower.
- Each test has its own folder. Every test writes to its own temporary folder, so that two suites can run at once. Tests never read `runs/`.

## Random streams for new features

- A feature of the world draws from a named random stream of its own, created after the existing streams, so that with the feature off every earlier output stays byte-identical. Each new world feature gets a test that checks this, against an identity kept in the snapshot file (Jon's ruling 3 on the process cleanup, PR.2).
- A feature of the corpus makes no such promise: corpus features share the space of a document, so turning one off reshuffles the others, and designing around exact identity would constrain the corpus for no scientific reason. A new corpus feature still draws from its own stream where that is easy, because it helps review. When a study needs a paired comparison of corpus content, a filter tool that removes one kind of sentence from a full corpus will be built, as change-track work.

## Figures in the guides

- The guides' figures are written by `python -m semantic_world.figures guides` from `stats.yaml` and `world_stats.yaml`, between marker comments. Never type a figure of a run into a guide by hand. A figure from another run, or a run time, stays hand-written with the date of its run.
- The corpus guide's examples of the tiny corpus are written by the same command, from the rendered tiny run, under the keys `tiny.examples.<name>` (Jon's ruling 5 of WM.76). Each example is chosen by a stated property (`EXAMPLES` in `python/semantic_world/figures.py`), never by its words or its label, and the command fails, as for a missing figure, when no sentence has the property. Never type a sentence of a run into a guide by hand. The prose beside an example describes the form its property guarantees. Render the tiny corpus before running the command, because one example shows the spelled rendering. The blocks under "Word order" and "Morphology" of `docs/guides/CORPUS.md` show other grammar settings and stay hand-written.

## Commands

Keep this list current. The commands assume the stable Rust toolchain is on the path (`. ~/.cargo/env` if `rustup` did not add it) and the project's virtual environment is active (`source .venv/bin/activate`, created with `uv venv .venv --python 3.12` and filled with `uv pip install -e ".[dev]"`).

```
cargo fmt --all --check
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo test --workspace --all-features
maturin develop --release        # build the Python module into the active virtual environment
ruff check python tests
pytest -n auto                   # the fast tier on every core (pytest-xdist): 2 to 3.5 minutes; plain pytest, on one core, takes several times longer
pytest --slow -n auto            # the slow tier on every core: 6 to 8 minutes
pytest --all -n auto             # both tiers, as the full check list runs them
```

Other commands:

```
cargo run -p sw-schema -- schemas                                # regenerate schemas/*.json after changing the data-file types
cargo run -p sw-schema -- check data/experiments/m1_smoke.yaml   # load and resolve an experiment
python -m semantic_world.taxonomy data/taxonomy/default.yaml [--seed N] [--out DIR]   # run the taxonomy generator
python -m semantic_world.taxonomy data/taxonomy/places_default.yaml                   # a place taxonomy (labels.kind: place): the default world's second taxonomy run
pytest tests/taxonomy                                            # the taxonomy generator's tests alone
python -m semantic_world.wordforms forms data/wordforms/default.yaml [--seed N] [--out DIR]   # generate word forms
python -m semantic_world.wordforms synth data/wordforms/tiny.yaml [--seed N] [--out DIR]      # word forms and their audio
python -m semantic_world.wordforms frontends data/wordforms/tiny.yaml [--seed N] [--out DIR]  # also the auditory front ends
python -m semantic_world.wordforms all data/wordforms/tiny.yaml [--seed N] [--out DIR]        # every layer: forms, audio, front ends, embeddings, evaluation
python examples/wordforms_lm_inputs.py                            # sound embeddings as language-model inputs (tiny configuration)
python examples/wordforms_contrastive.py                          # sound embeddings aligned with meaning vectors (tiny configuration)
python -m semantic_world.wordforms check-ipa                      # compare the IPA table with espeak-ng
python -m semantic_world.wordforms check-whisper data/wordforms/default.yaml   # transcribe real words synthesized from phonemes
python -m piper.download_voices en_US-libritts_r-medium --download-dir runs/wordforms/voices   # fetch the Piper voice once
pytest tests/wordforms                                           # the word-form pipeline's tests alone
python -m semantic_world.corpus generate data/corpus/default.yaml [--seed N] [--out DIR]   # generate a corpus: documents, test sets, statistics, and the word-form request
python -m semantic_world.wordforms all data/wordforms/corpus_tiny.yaml                     # the word forms of the tiny corpus, from its request (after generate data/corpus/tiny.yaml)
python -m semantic_world.corpus render runs/corpus/tiny_seed1 --wordforms runs/wordforms/corpus_tiny_seed1   # attach the word forms: word labels and the spelled rendering
python -m semantic_world.wordforms all data/wordforms/corpus_default.yaml                  # the word forms of the default corpus (after generate data/corpus/default.yaml); "forms" in place of "all" makes the word forms without audio
pytest tests/corpus                                              # the corpus generator's tests alone
python -m semantic_world.world define data/world/default.yaml [--seed N] [--out DIR]   # generate a world: the embedded taxonomy run, the place taxonomy run, definition.json, entities.csv, initial_pairs.csv, derived values, statistics (since stage c4a the default and tiny worlds carry the phase (c) settings: pair fluents, a location fluent, places with the density band and the habitat strength 2, WM.63)
python -m semantic_world.world define data/world/tiny_pairs.yaml                       # the tiny world with the pair fluents of events/pair_example.yaml (stage c2a): initial_pairs.csv beside entities.csv
python -m semantic_world.world define data/world/tiny_place_chain.yaml                 # the tiny world with a location fluent and the place chain example's moves and acts given by hand (stage c3a: events/place_chain_example.yaml; its quota same_rules is 0, so generation adds nothing to what the file gives)
python -m semantic_world.world define data/world/tiny_full.yaml                        # the tiny world with the phase (d) settings of stage d2 (computed literals at computed_share, the backward functional rate, form-2 rule inputs at with_weight), held apart until stage d7 (WM.63's pattern); default_full.yaml is the default world's counterpart
python -m semantic_world.world view runs/world/tiny_seed1 --preset classic [--include PROPERTY,PART] [--out FILE]   # a table for a model: base, static, or classic
python -m semantic_world.world view runs/world/tiny_seed1 --places [--preset static]   # a table of the places (stage c1): base, static (with the determined place features and CANBE capacities), or classic
python -m semantic_world.world simulate runs/world/tiny_seed1 --episodes 100 [--seed N] [--legal] [--out FILE] [--config data/corpus/default.yaml]   # run episodes of a world run and write episodes.jsonl; --config reads a corpus file's scene block
python tests/taxonomy/make_golden_hashes.py                      # rewrite the taxonomy's golden hashes after a deliberate change of the generator
python -m semantic_world.figures snapshot                        # rewrite tests/figures/snapshot.yaml (the figures of the default and tiny runs in runs/, and the baselines of the off settings) and print what moved
python -m semantic_world.figures guides [--check]                # write the guides' figures, and the corpus guide's examples of the tiny corpus, from the runs in runs/ between their marker comments (--check: report what would move, write nothing; the tiny corpus must be rendered)
python -m semantic_world.world check-fixtures [tests/fixtures/world]   # run the Python runtime and the brute-force evaluator on every conformance fixture
python -m semantic_world.world make-fixtures data/world/tiny.yaml [--out tests/fixtures/world] [--count N] [--steps N]   # regenerate the tiny world's fixtures (expected values from the brute-force evaluator; since stage c4a they carry the tiny world's pair fluents and location fluent)
python -m semantic_world.world make-fixtures data/world/tiny_full.yaml                 # regenerate the tiny_full fixtures of stage d2, whose preconditions carry computed literals
python tests/world/hand_world.py                                 # rewrite the hand-written fixtures from the hand world and its hand-typed cases
python examples/two_place_levers.py [--seeds 1,2,3] [--only TEXT] [--out FILE]   # the default world with one setting changed at a time: the two-place share, the one-place capacity rate, and the two-place pair density (about half an hour)
pytest tests/world                                               # the world package's tests alone (matrices, identity, derived values, the world generator, event types and relations, the runtime, the fixtures, episodes and histories)
```

The full chain of the disembodied simulation, at default scale (the world and the corpus take about 3 minutes together, the word forms with audio and embeddings about half an hour; `docs/guides/README.md`, "The full chain"):

```
python -m semantic_world.world define data/world/default.yaml                                      # the world run (optional: generate defines the world in memory from the same file)
python -m semantic_world.corpus generate data/corpus/default.yaml                                  # the corpus: documents, test sets, statistics, and the word-form request
python -m semantic_world.wordforms all data/wordforms/corpus_default.yaml                          # the word forms of the corpus's lexicon, with audio and embeddings
python -m semantic_world.corpus render runs/corpus/default_seed1 --wordforms runs/wordforms/corpus_default_seed1   # the spelled rendering
```

The same four commands with `tiny` in place of `default` (`data/world/tiny.yaml`, `data/corpus/tiny.yaml`, `data/wordforms/corpus_tiny.yaml`, `runs/corpus/tiny_seed1`, `runs/wordforms/corpus_tiny_seed1`) run the tiny chain in under a minute.

The word-form pipeline needs the `speech` extra (`uv pip install -e ".[dev,speech]"`) and, for the espeak-ng engine and the IPA check, the system program espeak-ng (`brew install espeak-ng`).

The taxonomy generator needs only NumPy, polars, and PyYAML: `PYTHONPATH=python python -m semantic_world.taxonomy data/taxonomy/tiny.yaml` runs without the Rust core built.

This is the full check list. A stage, or a change, is done when the full check list passes locally.

## Git

- The repository's local git config already sets Jon's commit identity. Do not change it.
- Commit at the end of each build stage, or of each session of the change track, with a message naming the stage or the change.
- Do not push, rewrite history, or force-push unless Jon asks. Jon pushes to GitHub and opens pull requests.
- Work on a branch for each stage or change (for example, `m1-stage-3-core`), not directly on `main`.
- Large files never go into git: run outputs go in `runs/` (ignored), and large assets stay outside the repository.

## Writing style for documents

Jon reads and edits the documents. Follow his style in everything written in `docs/`:

- Short sentences. One idea per sentence.
- "We" rather than "you" in explanations.
- Repeat the noun rather than pointing back with "this", "that", or "it" when the referent is more than a sentence away.
- American spelling.
- No hard wrapping. Each paragraph, list item, and table row is one line.
- Periods and commas go outside closing quotation marks.

Never edit an existing document in `docs/` except for the specific change needed, and say which document changed and why.
