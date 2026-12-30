# User guides

These guides are for people who run Semantic World's programs: generating datasets, reading the outputs, and using them in models. They describe what the programs actually do, checked against real runs.

The specifications in `docs/specs/` are a different kind of document. Specifications are written for the people and agents who build the programs. When a guide and a specification disagree, the guide describes the current behavior, and the decided proposals in `docs/proposals/` usually explain the difference.

## The guides

| Guide | Program | Status |
| --- | --- | --- |
| [`WORLD.md`](WORLD.md) | The world package: entities, fluents (Boolean and numeric), event types with requirements, preconditions, and effects, comparisons, places and place event types, pair fluents and locations, episodes, histories, and views | Phases (a) and (b) complete; the world side of phase (c) complete (stage c1, places; stage c2a, pair fluents from an event file; stage c2b, generated pair fluents; stage c3a, locations as given by hand, in `tiny_place_chain.yaml`; stage c3b, the generated location dynamics, with the density band of the place requirements and the expected habitats of its follow-ups of October 28, 2026; stage c4a, the phase (c) settings in `tiny.yaml` and `default.yaml` and the Boolean rule of WM.70) |
| [`TAXONOMY.md`](TAXONOMY.md) | The taxonomy generator: categories, instances, features, rules, and scalar dimensions (the part of a world that is fixed), for entities or for places | Complete |
| [`CORPUS.md`](CORPUS.md) | The corpus generator: documents in an artificial language about a world, their renderings, test sets, and spoken word forms | Complete on phases (a) and (b); since stage c4a it runs on worlds with pair fluents and places, and since stages c4b and c4c (October 29, 2026) it states them at the instance level: prepositions for the pair fluents and `SAME`, nouns and adjectives for the places, moves and acts in narratives, initial states, results, and blocked events with pairs and places, places described and compared, and test sets with pair, location, `SAME`, and place event items; since stage c5a (November 4, 2026) it states them at the class level too: causal statements with pair literals and about place event types, with the bound pronoun `them`, the generic noun for places, and quantified objects of prepositions, and the profile statements; and since stage c5b (November 4, 2026) the documents about pair fluents, categories of places, place features, and place event types, a preposition for every pair fluent the dynamics use, and the causal, profile, and class sets about them: phase (c) is complete |
| [`WORDFORMS.md`](WORDFORMS.md) | The word-form pipeline: spoken word forms, synthesis, auditory front ends, and sound embeddings | Stages 1–7 complete |

## The full chain

Together, the programs make the disembodied simulation: a world, propositions about the world, and language about the world, without the 3D simulation. The chain works now, and its outputs are usable for training and testing models.

1. `define` builds the world: the taxonomy generator makes the categories, instances, and features in memory, and since stage c1 the places from a second taxonomy run, and the world package adds fluents, event types, and place event types, writes the definition, and runs the statistics episodes.
2. `generate` writes the corpus about the world: the documents, the four renderings, the test sets, the statistics, and a request for word forms. It defines the world in memory from the same configuration file, so step 1 is needed only when the world's files are wanted on their own.
3. The word-form pipeline reads the request and makes a spoken word for every lexeme.
4. `render` attaches the spoken words to the corpus.

At default scale, from the root of the repository with `.venv` active (see "Setup" below):

```
python -m semantic_world.world define data/world/default.yaml
python -m semantic_world.corpus generate data/corpus/default.yaml
python -m semantic_world.wordforms all data/wordforms/corpus_default.yaml
python -m semantic_world.corpus render runs/corpus/default_seed1 --wordforms runs/wordforms/corpus_default_seed1
```

| Step | Output folder | What the step writes | Time at default scale |
| --- | --- | --- | --- |
| `define` | `runs/world/default_seed1/` | The embedded taxonomy run, the place taxonomy run, the definition, the entities, the places, and the initial pairs, the derived values, and the world's statistics | about 25 seconds (23.7 seconds on December 29, 2026, stage d10b, when main's code took 23.9 s the same hour, the world unchanged; 23.9 seconds the same day, stage d10a, when main's code took 23.8 s the same hour, the world moved once by the link-draw fix of WM.203; 23.2 seconds on December 26, 2026, the stage d7b follow-up, when `pre-d7`'s code took 10.7 s the same hour; 25.4 seconds the same day, stage d7b, with every phase (d) feature on, when `pre-d7`'s code took 11.3 s the same hour: the growth of more than half is the features themselves, above all the reachability analysis by individual, the links, the carrying, and the adjacency; 10.5 seconds on December 25, 2026, stage d7a, the world unchanged, 10.7 s for `pre-d7` the same hour; 10.7 seconds the same day, stage d6, the world unchanged; 9.9 seconds the same day, the stage d5b follow-up, the world unchanged, 9.8 s for main the same hour; 9.5 seconds the same day, stage d5b, the world unchanged, 9.5 s for main the same hour; 10.5 seconds on December 24, 2026, the stage d5a follow-up, the world unchanged, 10.5 s for main the same hour; 10.2 seconds the same day, stage d5a, the world unchanged; 9.9 seconds on December 23, 2026, the stage d4 follow-up, the world unchanged, 9.8 s the same day at the stage's commit; 9.8 seconds the same day, stage d4, the world unchanged, 9.9 s for main the same hour; 9.7 seconds on December 22, 2026, stage d3b, the world unchanged, 9.5 s for main the same hour; 9.9 seconds the same day, stage d3a, the world unchanged, 9.45 s for main the same hour; 9.7 s on December 20, 2026, stage d2, with the reachability and role analyses; 9.4 s on December 19, 2026, stage d1, with the sorts block, the signatures, and the loader's checks against them; 8.9 s on November 4, 2026, stages c5a and c5b, the world unchanged; 9.3 s for the reference run of stage c5b the same day; 8.4 s on October 29, 2026, stage c4c; 8.5 s in stage c4b; 8.4 s in stage c4a: the default world with its four pair fluents and its location fluent, which were `default_full.yaml`'s until then, 8.4 s on October 28, 2026; without them 6.8 s on October 28, 2026, 6.9 s in stages c3b, c3a, and c2b, 6.8 s in stage c2a, 6.4 s in stage c1, 6.3 s in stage b3b, 6.1 s in stage b3a, 6.7 s in stage b2, 7.6 s in stage b1, 7.8 s in stage a8) |
| `generate` | `runs/corpus/default_seed1/` | Documents, the four renderings, test sets, statistics, and the word-form request | about 4 to 5 minutes (278 s on December 29, 2026, stage d10b, when main's code took 279 s the same hour, so the arrangement nouns and the rulings added no time; 274 s the same day, stage d10a, when main's code took 248 s the same hour: the growth of a tenth is the part sentences, the part with-phrases, and the six part sets; 246 s on December 27, 2026, stage d9a, when main's code took 244 s the same hour; 261 s the same day, stage d8b, when main's code took 252 s the same hour; 240 s on December 26, 2026, stage d8a, when main's code took 243 s the same hour; 237 s the same day, the stage d7b follow-up, when `pre-d7`'s code took 169 s the same hour; 267 s the same day, stage d7b, with every phase (d) feature on, when `pre-d7`'s code took 183 s the same hour: about 14 s of the growth is the world's definition, the rest the scenes' histories with the endings, the carrying, and the adjacency, and the oracle's checks over them; 170 s on December 25, 2026, stage d7a, when `pre-d7`'s code took 173 s on the same machine the same hour and wrote the same corpus; 256 s on December 19, 2026, stage d1, when main's code took 261 s on the same machine the same hour, so the sorts added no time; 175 s on November 4, 2026, stage c5b, with the documents about pair fluents and places and the 56 test sets; the reference run of the same day, from stage c5a's code, took 193 s, so the stage added no time; 181 s in stage c5a, with the causal statements about pair literals and place event types, against 184 s for stage c4c's code the same day; 163 s on October 29, 2026, stage c4c, with the initial states, blocked events, descriptions, comparisons, and test items about pairs and places; 164 s in stage c4b, with the sentences about pairs and places; 160 s in stage c4a, on the world with pair fluents and places: the scenes replay pairs and moves; 142 s in stages c3b to c2a, 134 s in stage c1, 141 s in stage b3b, 133 s in stage b3a, 158 s in stage b2, 157 s in stage b1, 158 s in stage a8) |
| `wordforms all` | `runs/wordforms/corpus_default_seed1/` | Word forms, audio, auditory front ends, sound embeddings, and their evaluation | about 30 to 35 minutes the first time when the content words change, and 12.7 minutes (761 s) on December 20, 2026, the stage wb follow-up, when only the 19 function words' forms changed (794 clips synthesized, 23,442 read from the cache, and the front ends and the embeddings computed again over the 24,210 tokens; 5.4 minutes (322 s) for the second run the same day, which synthesized nothing); 33.8 minutes (2,028 s) on December 19, 2026, stage wb, the first run on the word bank, when every content lexeme's word changed and 23,012 of the run's 24,210 clips were synthesized (the run holds the lexemes' words only, no longer the whole pool of 500, so it has half the tokens of the earlier runs), timed with another program using one core; 5.5 minutes (332 s) the same day for a second run of the same configuration, which synthesized nothing, read every clip from the audio cache, and read the front ends and the embeddings from the stored files; 30 minutes on October 15, 2026, stage b3b; 6.5 minutes (392 s) on November 4, 2026, stage c5b, when the word forms were remade for the preposition of `PAIRFL.2` (WM.75): every one of the 47,790 clips was read from the audio cache, and the front ends and the embeddings were computed again; 34.0 minutes the same day, stage c5a, when the word forms were remade for the new function word `them` and the new content lexeme `SOMEPLACE`: the audio cache held every other clip, and the front ends and the embeddings were computed again over the 47,790 tokens; 28.8 minutes on October 29, 2026, stage c4c, when the default word forms were remade because the request's inflected forms gained the comparatives of the four place pole adjectives: the audio cache held every other clip, and the front ends and the embeddings were computed again over the 47,700 tokens); 5.6 minutes on October 29, 2026, stage c4b, when the word forms were remade for the corpus's 236 content lexemes with the audio cache of the earlier run, which held the clips of 203 of them |
| `render` | `runs/corpus/default_seed1/` | The spelled rendering (`corpus.txt`) and the word columns of `lexicon.csv` | 3 seconds |

Every stage records these times, measured with nothing else running, and its proposal file flags a growth of more than half, with its cause. There is no hard time limit, and no step is made cheaper by changing what it produces by default: a step that becomes too slow gets a setting that a study can turn on, with the full version as the default (Jon's ruling 3 on stage a8).

The default chain ran on December 29, 2026 (stage d10b of phase (d): the worlds unchanged, the corpus regenerated with the arrangement nouns and under Jon's rulings WM.210 and WM.212, the mention preference order keyed to the attributes' labels and no rule statement without a condition, and the word forms remade with `forms` from the request, every lexeme keeping its word; the tiny chain ran the same day from these commands with `tiny` in place of `default`, in about 14 seconds, the word forms with `all`): a world of <!--figure:default.world.entities|d-->284<!--/figure--> entities, <!--figure:default.world.fluents_total|d-->8<!--/figure--> fluents, <!--figure:default.world.numeric.count|d-->2<!--/figure--> numeric fluents, and <!--figure:default.world.event_types.leaves|d-->40<!--/figure--> event types with <!--figure:default.world.conditional.total|d-->12<!--/figure--> conditional and <!--figure:default.world.numeric.effects.total|d-->17<!--/figure--> numeric effects, <!--figure:default.world.places.places|d-->12<!--/figure--> places with <!--figure:default.world.places.place_event_types|d-->4<!--/figure--> place event types, and <!--figure:default.world.pair_fluents.count|d-->5<!--/figure--> pair fluents (<!--figure:default.world.pair_fluents.between_entities|d-->4<!--/figure--> between entities and the location fluent); <!--figure:default.corpus.documents-->10,000<!--/figure--> documents with <!--figure:default.corpus.sentences-->100,075<!--/figure--> sentences; spoken words for <!--figure:default.corpus.lexemes.content|d-->251<!--/figure--> content lexemes and <!--figure:default.corpus.lexemes.function|d-->26<!--/figure--> function words with five sound embeddings; and <!--figure:default.corpus.test_sets.pairs-->20,939<!--/figure--> pairs of test items in <!--figure:default.corpus.test_sets.count|d-->75<!--/figure--> sets. The tiny configurations (`data/world/tiny.yaml`, `data/corpus/tiny.yaml`, and `data/wordforms/corpus_tiny.yaml`) run the same chain in under a minute. With `forms` in place of `all`, the word-form step skips the audio, which `render` does not need.

The taxonomy generator also runs on its own, when only the world's categories and feature vectors are needed (`TAXONOMY.md`), and the world package runs episodes of a world without a corpus (`WORLD.md`, "simulate").

## Setup

The generators are Python programs. They need Python 3.11 or later and three packages:

```
python -m pip install numpy polars pyyaml
```

We run the generators from the root of the repository, with the repository's `python/` folder on the Python path:

```
cd semantic-world
PYTHONPATH=python python -m semantic_world.taxonomy data/taxonomy/tiny.yaml
```

The simulation engine in `crates/` is written in Rust and is separate. The generators do not need Rust.

A conda or virtual environment keeps these packages apart from other projects. Any environment works.

The corpus generator needs the same three packages. The word-form pipeline needs more: its setup is in `WORDFORMS.md`.

The repository also has its own virtual environment, `.venv`, which the full check list and Claude Code use. It holds every package, the speech packages included, and the project is installed in it, so `PYTHONPATH=python` is not needed there. We activate it in each new terminal, from the root of the repository:

```
source .venv/bin/activate
```

The prompt then starts with `(.venv)`. A run that fails with `No module named 'polars'` is usually a run in another environment.

## Where outputs go

Every run writes one folder, by default under `runs/`. The `runs/` folder is ignored by git, so outputs never enter the repository. Every output folder contains a `config.yaml` that records the complete configuration and the random seeds, so any run can be reproduced exactly.
