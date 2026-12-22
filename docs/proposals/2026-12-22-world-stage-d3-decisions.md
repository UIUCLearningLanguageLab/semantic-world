# Proposal: decisions for stage d3a of phase (d), links between pair fluents

December 22, 2026. Raised while building stage d3a of the world-and-language refactor, the first half of the third stage of phase (d) (`docs/specs/WORLD_PHASE_D.md`, "Links between pair fluents", "Episodes and histories", "Explicit event files", "Configuration", "Determinism", "Conformance fixtures" (fixtures 4 to 7), and the d3 entry of "Build stages"). Status: working design. Every choice below is Claude Code's unless Jon changes it. The choices are logged as WM.E409 and following in `docs/DECISIONS.md`, as the earlier stages logged theirs.

Stage d3a adds the links between pair fluents (WM.82): inclusions, exclusions, and scopes as symbols of the kind `link`, drawn from a stream of their own or given by an event file; the compiled literals and effects that keep them; the automatic ending of a move, which ends the mover's pairs on every pair fluent scoped to its location fluent and on the pair fluents included in them; the runtime's invariant and its error; initial and redrawn pairs that obey the links; the endings and the compiled changes in histories, with their causes, and `replay` over them; the `links` statistics; the hand fixtures 49 to 52 (the specification's 4 to 7); and the links in `data/world/tiny_full.yaml` and `default_full.yaml`, which carry the phase (d) settings until stage d7 (WM.63's pattern, WM.94). With the links off every world is byte-identical to the world of stage d2, and the tiny and default worlds and corpora are unchanged.

## Jon's decisions recorded by this stage

- **WM.82 (December 7, 2026, ruling 6).** Links between pair fluents: inclusions, exclusions, and scopes, with the automatic ending of a move.
- **WM.94 (December 15, 2026, ruling 18).** The phase (d) settings live in `tiny_full.yaml` and `default_full.yaml` until stage d7; each new feature draws from a stream of its own, created after every existing stream.
- **WM.114 (December 22, 2026).** Stage d3 is split in two, as the specification allows and as stages c2, c3, and c4 were (WM.57, WM.64, WM.71): d3a, the links, built in this session; d3b, carrying, with the computed literals in drawn conditions of WM.108, which share the condition draw. The split was decided at the start of the session: the links alone touch the definition, the loader, the runtime, the brute-force evaluator, the generator, the event-file reader, the episodes, the histories, the two analyses, the statistics, the fixtures, and the hand world, and carrying adds a second set of compiled effects on the moves (the carried changes) whose interaction with the endings is best built on top of a finished and tested ending.

This stage adds no other decision of Jon's.

## Orientation

### What was read

`CLAUDE.md`; `docs/specs/WORLD_PHASE_D.md` ("Links between pair fluents", "Carrying", "Episodes and histories", "Explicit event files", "Configuration", "Determinism", "Conformance fixtures", and the d3 entry of "Build stages"); WM.82, WM.84, WM.85, and WM.108 in `docs/DECISIONS.md`; and the "Notes for stage d3" and the follow-up section of `docs/proposals/2026-12-20-world-stage-d2-decisions.md`.

### The branch

`world-d3` was made from `origin/main` (5ad3eec, the merge of stage d2 with its follow-up and the word bank), in the working folder.

### How the pieces stood before the stage

Stage d2 left the pair fluents with their profiles' compiled literals (origin `profile`), the moves and acts with their compiled literals (origins `move` and `act`), the computed facts as symbols with `SAME.PAIRFL.k` among them, the reachability analysis treating every effect as the action's own, and the role analysis reading the effects by fluent. A pair change in a history had no cause; every change was the event's own. The runtime's invariant checked the profiles alone.

### Plan for the stage

1. The representation: `Link`, `Links`, the structural rules, the symbol records, and the loader's checks (`links.py`, `definition.py`).
2. The compiled literals and effects, and the ending as an effect kind (`event_types.py`, `place_dynamics.py`, `links.py`).
3. The runtime and the brute-force evaluator: the endings after the named effects, the invariant, non-interference over the endings (`runtime.py`, `fixtures.py`).
4. Generation: the stream, the draws, the initial pairs under the links, the redraws in episodes, the event files' `links` block (`generate.py`, `streams.py`, `episodes.py`, `event_file.py`).
5. Histories with causes and `replay`; the analyses over the endings; the statistics (`history.py`, `reachability.py`, `roles.py`, `planning_graph.py`, `stats.py`).
6. The hand world, the fixtures, the configurations, the tests, the snapshot, the guides, the run times, and this file.

## The reference runs

Stage d2's worlds were generated from `main` (5ad3eec) before the stage, outside the repository, and the branch's runs were compared with them file by file (`diff -rq`):

| Run | Identity on main (d2) | Identity on the branch | Differing files |
| --- | --- | --- | --- |
| `tiny` | `0f2964479c4d` | `0f2964479c4d` | `config.yaml` (the git fields); nothing else |
| `tiny_pairs` | `ca2076661fc8` | `ca2076661fc8` | the same |
| `tiny_place_chain` | `1217a425d95f` | `1217a425d95f` | the same |
| `default` | `cb5ae5a41235` | `cb5ae5a41235` | the same |
| `tiny_full` | `9a1f600a821a` | `99c41a232e09` | with the links off: `9a1f600a821a`, the world of stage d2 (the snapshot's baseline `links_off`) |
| `default_full` | `9d4aab21b57a` | `18887ac8bd2a` | with the links off: `9d4aab21b57a`, the world of stage d2 |

The tiny full world drew two links: `LINK.1`, a scope of `PAIRFL.2` in `SAME.PAIRFL.3` (its location fluent), and `LINK.2`, the inclusion of `PAIRFL.1` in `PAIRFL.2` (its first draw, `PAIRFL.2` in `PAIRFL.1`, was drawn again because `PAIRFL.1` has the initial rate 0, choice 6). The default full world drew four: two scopes (`PAIRFL.2` and `PAIRFL.4`), the inclusion of `PAIRFL.1` in `PAIRFL.4`, and the exclusion of `PAIRFL.2` from `PAIRFL.3`. The default full world's computed block moved in one figure: 42 precondition replacement draws against the share in place of 41, with the same 4 replacements, because the links' compiled literals change which drawn preconditions are drawn again (choice 3) and which event types the statistics episodes find legal. The tiny and default corpora were not regenerated by the stage, because nothing they read changed; the snapshot's figures of the tiny and default worlds and corpora did not move ("Rule-set identities").

## Engineering choices made while building

1. **Links as symbols (WM.E409).** A link is a symbol of the kind `link` (`LINK.<n>`, numbered without a gap, after the computed facts and before the event types in `definition.json`) with `derived` and `fluent` false, `arity` 2, the signature of two entities, `link` (`inclusion`, `exclusion`, or `scope`), `first` (the pair fluent between entities it constrains), and `second` (a pair fluent between entities, or a computed fact of two entities; for a scope, `SAME` on a location fluent). The structural rules of the specification are checked in one place (`check_links`): one link of each kind per `first`; a symmetric pair fluent is never included in an asymmetric one (a general one is allowed, because a general pair fluent can hold both ways); no cycle of inclusions; no pair fluent on both sides of one exclusion; no link repeated. The symbols are hashed into the identity, so a world with links has a new identity and a world without them writes no link symbol and keeps its identity.
2. **What the ending ends (WM.E410).** WM.82 says a move ends "all of the mover's pairs of the scoped pair fluents, both as first and as second argument". This is read as the mover's whole row and column on each scoped pair fluent, and, because an inclusion is an invariant that must hold after every step, on every pair fluent included in it, directly or through other inclusions (`links.included_in`). The ending is an effect of its own kind, `ending`, written on the move with `pair_fluent`, `role` (the mover's), `link` (the scope), `origin` (`scope`), and the expression `END PAIRFL.k(agent)`, after the move's named effects. It applies after every named effect of the step, with no condition, so a pair that a named effect of the same step adds between the mover and another entity goes with the rest: the mover is at a new place, and a scoped pair cannot survive that. The same mechanism keeps an inclusion in a computed fact: an event type between entities whose effects write what the fact reads carries an ending of origin `link` for every pair fluent included in the fact, on the role whose pairs it writes.
3. **The compiled literals and effects (WM.E411).** The compiled literals of the links come after the profiles' compiled literals, in link order, keyed by the pair fluent or fact they read, with the origin `link` (an inclusion's `B(x, y)` or `NOT B(x, y)` for an exclusion, compiled on the adds of both sides) or `scope` (`SAME.PAIRFL.loc(x, y)`). An add on a linked pair fluent is never conditional, because its compiled literal must be read in the precondition, where the roles are bound; the generator draws such an add again when the draw made it conditional, and the checks refuse one from an event file. An add whose compiled literal names a pair the same event type writes (an add of `A(x, y)` with a delete of `B(x, y)` in the same event type) is drawn again, and refused by the checks. A delete of an including pair fluent `B` gains the compiled delete of the included pair of `A` (a pair effect with `origin` `link` and its `link`), which passes the delete's condition on and is not added when the event type writes the pair already or its precondition requires the pair's absence; the loader keeps the `origin` and `link` of such an effect and checks them against the links.
4. **The runtime's invariant and non-interference (WM.E412).** After every step the runtime checks the links over the pair fluents the step wrote (`only=`; the other pair fluents held before the step and nothing wrote them), and a violation is `LinkViolationError` (kind `link`), which a correct definition never raises; the tests force one by hand. `replay` checks every time point, the initial state included, and the loader checks the initial pairs against the links as it checks them against the profiles. For non-interference an ending writes the mover's row and column on every pair fluent it ends, whether or not a pair holds (`("row", fluent, entity)` and `("column", fluent, entity)` keys, which the computed literals of stage d2 read), so that a move and an event that adds a scoped pair of the mover interfere and are never in one step. The brute-force evaluator applies the endings after every named effect and checks every link from the pair sets, a computed fact's by its rule.
5. **Causes in histories (WM.E413).** A history records an ending's changes on the move's event, after the changes of its named effects, each with `cause` `scope` (or `link`), one per pair that held, in entity order of the row and then of the column, a symmetric pair once; a compiled delete's change carries `cause` `link`. The key is written only when a cause is set, so every earlier history is byte-identical, and a change without a cause is the event's own. The oracle's replay of pair fluents reads the changes as before.
6. **The links stream and the draws (WM.E414).** The links are drawn from `world:links`, created after every existing stream (`STREAM_NAMES` ends `computed`, `with_rules`, `links`), after every other draw of the world but the place dynamics and the initial places (which come after the pair fluents, as before): first an event file's links, labeled first in file order; then one draw per pair fluent between entities at `pair_fluents.links.scope_share` (the location fluent drawn uniformly when there are several); then `inclusions` inclusions and `exclusions` exclusions, each by two uniform draws (the first and the second pair fluent), drawn again up to `MAX_TRIES` when a structural rule refuses the pair or when an inclusion's including pair fluent has the initial rate 0 (the included pair fluent would start with no pairs; the tiny full world's first inclusion draw was such a one), and dropped with a count under `links.draws.*_failed` when the tries run out. With fewer than two pair fluents between entities no inclusion or exclusion is drawn. With every setting at 0 and no event-file links the stream is created and never read, so every world's identity stands.
7. **Initial pairs under the links (WM.E415).** After the links are drawn, the linked pair fluents' initial pairs are drawn again from the part `world:links:initial_pairs`, in dependency order (an including pair fluent before the pair fluents included in it), by the procedure of stage c2a over the allowed pairs alone (`allowed_matrix`: the including pair fluent's pairs, the complement of the excluded pair fluent's pairs, the pairs of two entities at one place, or the pairs the computed fact holds of, read from the static relations); the unlinked pair fluents keep the pairs drawn before, so a world whose links are off keeps every initial pair. An episode's redraw (`_initial`) draws the places first, then the unlinked pair fluents as before, then the linked ones under the links among the participants, with the same procedure over the participants' rows.
8. **Event files (WM.E416).** An event file gives links in a `links` block (`LINK.<n>: {kind, first, second}`, labeled in order), checked against the world's pair fluents and computed facts with an error naming the file and the entry (an unknown pair fluent, a pair fluent on both sides, a repeated link, a label out of order, a cycle, a kind that is not one of the three); a scope's `second` may name the location fluent itself, which the reader turns into `SAME` on it. The file's event types get the compiled literals, effects, and endings as drawn ones do, and the checks of the dynamics require them (`tests/fixtures/world/README.md`, "Links (stage d3a)").
9. **The statistics and the analyses (WM.E417).** `world_stats.yaml` gains a `links` block only in a world with links (the links with their kinds, the compiled literals and effects by origin, with `ending_scope` and `ending_link` for the endings, `endings_per_move`, and the draws), and the `episodes` block gains `ending_changes_per_move` and `caused_pair_changes` only then, so that every world without links writes its statistics as before; the figures script carries them into the snapshot and the guide. The reachability analysis takes an ending as producing the absence of every pair of the ended pair fluents (and, by individual, the mover's row and column), as the brief asked, so that a fact the world reaches is never judged impossible; the role analysis counts an ending as changing the mover's state, so a move's agent is `patient and theme` in a world whose moves end pairs (the brief's rule for a carried change, applied to the ending too, because the mover's pairs change).
10. **The hand world (WM.E418).** The hand world gained three pair fluents between entities (`PAIRFL.5`, scoped to the location fluent by `LINK.1`; `PAIRFL.6`, included in `PAIRFL.5` by `LINK.2`; `PAIRFL.7`, excluded from `PAIRFL.6` by `LINK.3`), four event types (`EVENTTYPE2.10` to `2.13`: an add on each linked pair fluent with its compiled literal, and a delete of `PAIRFL.5` with the compiled delete of `PAIRFL.6`), and the endings on its three moves. The check of stage c3a places every pair fluent between entities before the location fluents, so the location fluent moved from `PAIRFL.5` to `PAIRFL.8`, with its computed facts; every hand fixture's identity moved once, as WM.113 accepted for the same reason in stage d2, and no expected value of an earlier case changed (`check-fixtures` passes the sixty-four fixtures). The brief's "no relabeling of existing symbols" concerns the worlds' symbols, which did not move; the hand world is test data, and the move is flagged as open question 4.

## File formats

- `definition.json`: symbols of the kind `link` after the computed facts (`label`, `kind`, `derived` false, `fluent` false, `arity` 2, `signature`, `link`, `first`, `second`); compiled precondition literals with the origins `link` and `scope`; pair effects with `origin` `link` and `link`; effects of the kind `ending` (`kind`, `pair_fluent`, `role`, `link`, `origin`, `expression`) on the moves. Nothing changes in a world without links.
- Histories: `cause` (`scope` or `link`) on a pair change an ending or a compiled delete made, written only when set.
- `world_stats.yaml`: `links`, and `ending_changes_per_move` and `caused_pair_changes` under `episodes`, only in a world with links.
- The fixture format: unchanged; the fixtures of a world with links carry the records above. `tests/fixtures/world/README.md`, "Links (stage d3a)", gives the records and the semantics.
- Event files: the `links` block.
- `tiny_full.yaml` and `default_full.yaml`: `pair_fluents.links: {scope_share: 0.5, inclusions: 1, exclusions: 0 | 1}`.

## Rule-set identities

No committed world's identity moved but the two full worlds' ("The reference runs"): the link symbols and the compiled items are hashed, and the stage's draws come from a stream created after every existing stream, or are off. The hand fixtures' identity moved once (choice 10). The snapshot gained the `links` figures of the two full worlds, the ending figures of their episodes, and the baseline `links_off` for the four worlds; `python -m semantic_world.figures snapshot` reported 228 figures moved, every one an addition (the `links` figures, the ending figures, and the `links_off` baselines) or a figure of a full world (the identities of the two full worlds, their baselines under the other off settings, and the one computed figure above). The working folder's runs of the tiny and default worlds and corpora were regenerated before the snapshot, because the folder's `runs/` dated from before stage d2; the regenerated worlds have the identities of main's, and the corpora's figures did not move. `python -m semantic_world.figures guides` moved two figures of the world guide, both of the default full world (its identity and the computed figure above), and wrote the new markers of the links; `--check` then reports no moving figure in the five guides.

## Run times

Timed with nothing else running, on the same laptop as the earlier stages, against `main` (5ad3eec) timed the same hour:

- `world define data/world/default.yaml`: 9.45 s on main, 9.89 s on the branch (the world is unchanged; the loader's link checks run on no link, and the difference is within the run-to-run spread of the machine).
- `world define data/world/default_full.yaml`: 10.23 s on main, 10.51 s on the branch (four links, the redraw of three pair fluents' initial pairs, and the endings in the statistics episodes).
- `world define data/world/tiny_full.yaml`: 2.01 s on main, 2.10 s on the branch.
- The fast tier (`pytest -n auto`): 3 minutes 20 seconds for 2,256 tests, against 3 minutes 9 seconds for 2,219 tests on main on December 22, 2026; the new test file adds its tests to the tier, among them the 1,000 random states, the 1,000 non-interfering sets, and the 1,000 episodes of `tiny_full`.

No time grew by more than half, so no growth is flagged.

## Test results

The full check list passed on December 22, 2026, before the commit:

- `cargo fmt --all --check`, `cargo clippy --workspace --all-targets --all-features -- -D warnings`, and `cargo test --workspace --all-features`: clean (the Rust side is untouched by the stage).
- `ruff check python tests` and `ruff format --check python tests`: clean.
- `pytest -n auto`, the fast tier: 2,256 tests passed, none failed, none skipped, in 3 minutes 20 seconds.
- `pytest --slow -n auto`, the slow tier: 360 tests passed, none failed, none skipped, in 8 minutes 15 seconds (the 1,000 episodes of the default full world under the links among them).
- `python -m semantic_world.world check-fixtures`: 64 fixtures pass both evaluators (run by the fixture tests).
- `python -m semantic_world.figures guides --check`: no figure would move in the five guides.

## Acceptance

- No link is broken at any time point of 1,000 episodes of the tiny full world, and the histories replay with every ending reproduced: `test_no_link_is_broken_in_episodes_and_replay_reproduces_every_ending`; of the default full world, in the slow tier: `test_default_full_keeps_every_link_in_1000_episodes`. The carried entities' half of the criterion is stage d3b's.
- Applying a step's events together equals applying them one at a time in every order, on 1,000 random non-interfering sets of `tiny_full`, with the endings applied and checked against the brute-force evaluator: `test_applying_together_equals_one_at_a_time_in_every_order`.
- `replay` reproduces every ending (above); the carried changes are stage d3b's.
- Every off setting gives its identity in the snapshot: `tests/world/test_world_off_settings.py` over the four worlds and the thirteen off settings, with `links_off` added; with the links off each full world is byte-identical to the world of stage d2 ("The reference runs", `test_with_the_links_off_tiny_full_is_the_world_of_stage_d2`).
- `legal` and `derive` agree with the brute-force evaluator in 1,000 random states of `tiny_full` drawn under the links: `test_legal_and_derive_agree_with_brute_force_in_random_states`.
- The hand fixtures 49 to 52 (the specification's 4 to 7) pass both evaluators, and the tests check properties, never counts; the `draw_links` rules hold over sixty seeds of a three-pair-fluent world and under the heavy settings that scope every pair fluent.

## Specification edits

- `docs/specs/WORLD_PHASE_D.md`: the as-built note on the d3 entry of "Build stages", which records the split (WM.114) and what d3a built.
- `CLAUDE.md`: item 11 says stage d3a is built and d3b is next; the comments of the `tiny_full` commands name the links.

## Documents changed

- `docs/guides/WORLD.md`: the status, a "Links between pair fluents" concept, `definition.json` (the link symbols and the effects), `world_stats.yaml`, the configuration table (the three settings), the full worlds under "The default world" (with the figures of the links), the fixtures' count, and a recipe.
- `tests/fixtures/world/README.md`: the hand world's new pair fluents and links, the stage's fixtures, and "Links (stage d3a)".
- `docs/guides/README.md`: the run time of `define`.
- `CLAUDE.md`: the fast tier's run time and test count.
- `docs/DECISIONS.md`: WM.114 and WM.E409 to WM.E418.
- `docs/proposals/2026-12-22-world-stage-d3-decisions.md`: this file.

## Open questions for Jon

1. **The ending cascades into the included pair fluents.** The specification's ending names the scoped pair fluents; this stage also ends the pairs of every pair fluent included in a scoped one (choice 2), because an inclusion is an invariant and the included pair would otherwise survive the move while the including pair ends. The alternative, scoping only the pair fluents that are scoped by name and refusing an inclusion of an unscoped pair fluent in a scoped one, would narrow the draws. The choice follows the invariant; a word in the specification would settle it.
2. **An add on a linked pair fluent is never conditional.** The compiled literal of an add must be read in the precondition, so a conditional add on a linked pair fluent is drawn again (choice 3). The alternative, compiling the link's literal into the condition instead, would let an add hold conditionally but would make the condition read a pair literal that the precondition does not fix, which WM.68 made an error for event files. The stage keeps the adds unconditional; a study that wants conditional adds on linked pair fluents would need the alternative.
3. **The exclusion's literal on both sides.** An exclusion compiles `NOT B(x, y)` on the adds of `A` and `NOT A(x, y)` on the adds of `B`, because the invariant is symmetric; the specification's sentence names the add of `A` alone. A one-sided reading would leave the adds of `B` free to break the exclusion. Confirm the two-sided reading.
4. **The hand world's location fluent moved again, to `PAIRFL.8`.** For the reason of WM.113 (the check of stage c3a). Stage d3b will add no pair fluent between entities to the hand world (carrying reads the location fluent), so this should be the last move until stage d4; the alternative is a looser check. Accept, as WM.113 did, or loosen the check.
5. **The role of a mover whose pairs end.** The role analysis says `patient and theme` of a move's agent when the move ends pairs (choice 9), because the mover's pairs change; a reading that counts only the mover's own fluents would say `theme`. The corpus will read the roles in stage d9; the choice is recorded for it.

## Notes for stage d3b

- The carry modes are compiled effects on the moves, as the endings are: the carried change (the carried entity's location) is applied after the named effects and before or with the endings, and the ending must then end the carried entity's scoped pairs too, or not, as the specification decides; the ending's place in `apply_step` and `BruteForce.step` (after every named effect) is where the carried changes plug in.
- The problem builder of the reachability analysis adds every move's compiled effects (the endings) to the move's effects (`reachability.py`, `_effects_of`); a carried change goes in the same place, as the brief asks, and the role analysis's `theme` reads the effects by fluent there (`roles.py`), so a carried change on the location fluent makes the carried role a theme.
- The condition draw (`event_types.py`, the pair conditions at their share) is where the computed literals in drawn conditions of WM.108 go, at a setting and a stream of their own, created after `world:links`; conditional carrying's condition draw shares it.
- `PairChange.cause` carries `scope` and `link`; a carried change gets a cause of its own (`carry`) in the same field, and the oracle's replay reads the changes as before.
- The link check `link_violations_of(definition, pairs)` in `runtime.py` and `check_links` in `fixtures.py` are the invariant checks a carried change must keep; the tests' `_random_state` helper in `tests/world/test_world_links.py` draws states under the links and can draw them under carrying too.
