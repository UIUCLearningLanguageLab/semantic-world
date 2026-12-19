"""The shared fixtures and the two tiers of the tests.

``pytest`` runs the fast tier: every test without the ``slow`` marker. ``pytest --slow`` runs the
slow tier alone: the tests marked ``slow``, which need a default-scale run (the default world of
``data/world/default.yaml``, with its 1,000 statistics episodes, or a corpus on it), or
synthesize speech (the word-form audio and embedding tests, which need the speech extra). A test
over the tiny world is in the fast tier whatever its run time (Jon's ruling 5 on the process
cleanup); the fast tier runs on every core with ``pytest -n auto``. ``pytest --all`` runs both
tiers, as the full check list does. A test of one tier is deselected in the other, and the
summary counts the deselected tests.
"""

from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
SLOW = pytest.mark.slow
"""The marker of the slow tier. ``pytest.param("default", marks=SLOW)`` marks one case of a
parametrized test."""


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--slow",
        action="store_true",
        default=False,
        help="run the slow tier alone: the tests that need default-scale runs",
    )
    parser.addoption(
        "--all", action="store_true", default=False, help="run both tiers, fast and slow"
    )


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers",
        "slow: needs a default-scale run, or synthesizes speech; deselected by plain pytest, run "
        "by pytest --slow or pytest --all",
    )


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if config.getoption("--all"):
        return
    want_slow = bool(config.getoption("--slow"))
    kept, dropped = [], []
    for item in items:
        is_slow = item.get_closest_marker("slow") is not None
        (kept if is_slow == want_slow else dropped).append(item)
    if dropped:
        config.hook.pytest_deselected(items=dropped)
        items[:] = kept


@pytest.fixture
def smoke_config() -> Path:
    return REPO / "data" / "experiments" / "m1_smoke.yaml"


@pytest.fixture(autouse=True, scope="session")
def test_banks(tmp_path_factory: pytest.TempPathFactory):
    """Every word bank a test makes goes in a folder of the test session, never in
    ``runs/wordforms/banks``, and a bank defaults to 200 forms, enough for the tests' pools:
    the configurations the tests build leave ``bank`` out. A test that needs more forms sets
    ``bank.count``. Each xdist worker has its own session folder, so two suites never share a
    bank."""
    from semantic_world.wordforms import config

    folder = tmp_path_factory.mktemp("banks")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(config, "DEFAULT_BANK_DIR", str(folder))
        patch.setattr(config, "DEFAULT_BANK_COUNT", 200)
        yield folder
