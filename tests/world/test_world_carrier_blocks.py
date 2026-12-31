"""The stage d11b follow-up, Jon's ruling WM.225: the ``carry`` block of ``world_stats.yaml``
gains, from the statistics episodes, how often the carry literal blocks a move.

The counts are a measurement over the states the episodes pass through: at every step, over
the bindings of the moves with a carry literal (a participant and a place of the episode) whose
requirement holds, how many the carry literal fails for, and how many it alone fails for. The
measurement draws nothing, so the world's identity and the episodes are unchanged, which the
snapshot's identities and the test of the events below check.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from semantic_world.world.config import load_config
from semantic_world.world.dynamics import CARRY_ORIGIN, PAIR_SOME, PAIR_SOMEOF, PairLiteral
from semantic_world.world.episodes import STATS_STREAM, EpisodeGenerator, Relatedness
from semantic_world.world.generate import WorldResult, define
from semantic_world.world.history import replay
from semantic_world.world.runtime import place_able_table

DATA = Path("data/world")
EPISODES = 60


@pytest.fixture(scope="module")
def carry() -> WorldResult:
    return define(load_config(DATA / "tiny_carry.yaml"))


@pytest.fixture(scope="module")
def tiny() -> WorldResult:
    return define(load_config(DATA / "tiny.yaml"))


def _block(result: WorldResult) -> dict:
    return result.stats["carry"]["episodes"]["blocked_by_carrier"]


@pytest.mark.parametrize("name", ["carry", "tiny"])
def test_the_carry_block_holds_the_counts_and_the_shares(request, name: str) -> None:
    result: WorldResult = request.getfixturevalue(name)
    block = _block(result)
    assert set(block) == {
        "bindings",
        "blocked",
        "blocked_only",
        "blocked_share",
        "blocked_only_share",
    }
    assert 0 <= block["blocked_only"] <= block["blocked"] <= block["bindings"]
    bindings = block["bindings"]
    assert block["blocked_share"] == (round(block["blocked"] / bindings, 6) if bindings else 0.0)
    assert block["blocked_only_share"] == (
        round(block["blocked_only"] / bindings, 6) if bindings else 0.0
    )
    # the counts live in the carry block alone, not in the episodes block
    assert "blocked_by_carrier" not in result.stats["episodes"]


def test_the_carry_literal_blocks_moves_in_the_carry_example(carry: WorldResult) -> None:
    """The carry example's pair fluents start with pairs, so some entity is carried at the
    start of an episode, and its moves are blocked by the carry literal."""
    block = _block(carry)
    assert block["bindings"] > 0 and block["blocked"] > 0
    assert 0 < block["blocked_share"] <= 1


def test_the_counts_agree_with_the_pairs_of_the_replayed_states(carry: WorldResult) -> None:
    """An independent count: a binding is blocked by the carry literal exactly when its agent
    is carried on the literal's pair fluent in the state before the step (a pair in its
    column for ``NOT SOMEOF``, in its row for ``NOT SOME``), over the bindings whose
    requirement holds; and a binding blocked by the carry literal alone is one the requirement
    admits and the step did not find legal."""
    runtime = carry.definition.runtime()
    generator = EpisodeGenerator(
        runtime, Relatedness.from_statics(carry.statics, runtime), record_legal=True
    )
    assert generator.carry_moves
    histories = generator.run(1, EPISODES, STATS_STREAM)
    able = place_able_table(runtime)
    checked = 0
    for history in histories:
        states = replay(runtime, history)
        rows = np.asarray(sorted(runtime.entity_index(p) for p in history.participants))
        cols = np.asarray(sorted(runtime.place_index(q) for q in history.places or ()))
        for step, state in zip(history.steps, states, strict=False):
            assert step.carrier_blocks is not None
            expected = {"bindings": 0, "blocked": 0}
            slack = 0
            for label, index in generator.carry_moves:
                lit = runtime.event_type(label).precondition[index]
                assert isinstance(lit, PairLiteral) and lit.origin == CARRY_ORIGIN
                matrix = state.pairs[runtime.pair_index(lit.pair_fluent)]
                carried = matrix.any(axis=0) if lit.kind == PAIR_SOMEOF else matrix.any(axis=1)
                assert lit.kind in (PAIR_SOME, PAIR_SOMEOF) and not lit.value
                held = able[label][np.ix_(rows, cols)]
                expected["bindings"] += int(held.sum())
                expected["blocked"] += int((held & carried[rows][:, None]).sum())
                slack += int(held.sum()) - step.legal[label]
            assert step.carrier_blocks["bindings"] == expected["bindings"]
            assert step.carrier_blocks["blocked"] == expected["blocked"]
            assert step.carrier_blocks["blocked_only"] <= min(expected["blocked"], slack)
            checked += 1
    assert checked > 0


def test_the_measurement_draws_nothing(carry: WorldResult) -> None:
    """With and without the legal counts (which carry the measurement), the episodes hold the
    same events: the measurement reads the state and draws nothing."""
    runtime = carry.definition.runtime()
    relatedness = Relatedness.from_statics(carry.statics, runtime)
    with_counts = EpisodeGenerator(runtime, relatedness, record_legal=True).run(
        1, EPISODES, STATS_STREAM
    )
    without = EpisodeGenerator(runtime, relatedness, record_legal=False).run(
        1, EPISODES, STATS_STREAM
    )
    for a, b in zip(with_counts, without, strict=True):
        assert [s.events for s in a.steps] == [s.events for s in b.steps]
        assert all(s.carrier_blocks is None for s in b.steps)
        assert all(s.carrier_blocks is not None for s in a.steps)
        # the histories agree apart from the legal counts and the measurement
        stripped = [
            {k: v for k, v in s.items() if k not in ("legal", "carrier_blocks")}
            for s in a.to_json()["steps"]
        ]
        assert stripped == b.to_json()["steps"]
