"""Stage d5 of phase (d) of the world-and-language refactor: parts in the taxonomy.

What the tests check, as properties: the ``parts`` block loads, resolves, and rejects bad values;
the four part streams come after every existing stream and nothing else draws from them, so that
with ``rich_kinds: 0`` every output is byte-identical to the run without the block, and the base
free features, the scalars, and the tree are the same with the parts on; the part properties and
the counts keep their invariants (no part property without the part, a count positive exactly
with the part, typical counts drawn where the part is a trait of the kind and inherited below,
WM.136, exceptions one fewer and never below 1, at the configured rate within a sampling
margin); the rules read part
properties and count thresholds and their matrices agree with the instance table; and the outputs
list them (``features.csv``, ``base.csv``, ``parts.csv``, ``rules.yaml``, ``summary.yaml``).
"""

from __future__ import annotations

import filecmp
import itertools
import math
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import yaml

from semantic_world.taxonomy import (
    STREAM_NAMES,
    ConfigError,
    Streams,
    config_from_mapping,
    generate,
    load_config,
)
from semantic_world.taxonomy.config import COUNT_TYPE, PART_PROPERTY_TYPE
from semantic_world.taxonomy.expressions import Ge, Not, atom_key, parse_expression
from semantic_world.taxonomy.fixed import FIXED_EXACT, FIXED_LOCAL, fixed_by_rule
from semantic_world.taxonomy.rule_matrices import check_rule_agreement
from semantic_world.taxonomy.rules import CONE_ENUMERATION_LIMIT, CountThreshold
from semantic_world.taxonomy.tree import Category, Role

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "data" / "taxonomy"

PARTS = {"rich_kinds": 2, "properties": 2}
"""The tiny parts block: two rich kinds of eight, two part properties."""
LARGE = {
    "taxonomy": {"superordinates": 6, "depth": 3, "branching": 6},
    "superordinates": {"similarity_bound": None},
    "instances": {"per_leaf": 5},
    "scalars": {"count": 1},
    "parts": {"rich_kinds": 10, "properties": 4},
}
"""A run large enough to measure the exception rate: 216 leaves, 1,080 instances."""


def _mapping(name: str = "tiny_relations", **overrides) -> dict:
    data = yaml.safe_load((DATA / f"{name}.yaml").read_text(encoding="utf-8"))
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(data.get(key), dict):
            data[key] = {**data[key], **value}
        else:
            data[key] = value
    return data


def _run(name: str = "tiny_relations", **overrides):
    return generate(config_from_mapping(_mapping(name, **overrides)))


@pytest.fixture(scope="module")
def tiny_parts():
    return generate(load_config(DATA / "tiny_relations.yaml"))


@pytest.fixture(scope="module")
def tiny_parts_folder(tiny_parts, tmp_path_factory: pytest.TempPathFactory) -> Path:
    return tiny_parts.write(tmp_path_factory.mktemp("taxonomy") / "tiny_relations")


@pytest.fixture(scope="module")
def large():
    return generate(config_from_mapping(LARGE))


# ---------------------------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------------------------


def test_the_defaults_keep_the_parts_off() -> None:
    config = config_from_mapping({})
    parts = config.parts
    assert parts.rich_kinds == 0 and not parts.on
    assert parts.properties == 4
    assert parts.proportion_determined == 0.25
    assert parts.counts == (1, 2, 4)
    assert parts.count_exception_rate == 0.05
    assert parts.thresholds == (2, 4)
    resolved = config.resolved()
    assert list(resolved)[-1] == "parts"
    assert resolved["parts"] == {
        "rich_kinds": 0,
        "properties": 4,
        "proportion_determined": 0.25,
        "counts": [1, 2, 4],
        "count_exception_rate": 0.05,
    }
    assert config_from_mapping(resolved).resolved() == resolved
    assert config.rules.sampling.input_type_weights[PART_PROPERTY_TYPE] == 1
    assert config.rules.sampling.input_type_weights[COUNT_TYPE] == 1


def test_the_parts_block_loads_and_resolves() -> None:
    config = config_from_mapping(
        _mapping(parts={**PARTS, "counts": [1, 3, 5], "count_exception_rate": 0.1})
    )
    assert config.parts.on and config.parts.rich_kinds == 2 and config.parts.properties == 2
    assert config.parts.combinations == 4
    assert config.parts.counts == (1, 3, 5) and config.parts.thresholds == (3, 5)
    assert config.parts.count_exception_rate == 0.1
    assert config_from_mapping(config.resolved()).resolved() == config.resolved()


@pytest.mark.parametrize(
    ("parts", "field"),
    [
        ({"rich_kinds": 9, "properties": 2}, "parts.rich_kinds"),
        ({"rich_kinds": -1}, "parts.rich_kinds"),
        ({"rich_kinds": 2, "properties": 0}, "parts.properties"),
        ({"rich_kinds": 2, "counts": []}, "parts.counts"),
        ({"rich_kinds": 2, "counts": [1, 1, 2]}, "parts.counts"),
        ({"rich_kinds": 2, "counts": [0, 2]}, "parts.counts"),
        ({"rich_kinds": 2, "counts": [1.5, 2]}, "parts.counts"),
        ({"rich_kinds": 2, "count_exception_rate": 1.5}, "parts.count_exception_rate"),
        ({"rich_kinds": 2, "weather": 1}, "parts.weather"),
    ],
)
def test_broken_parts_settings_name_the_field(parts: dict, field: str) -> None:
    with pytest.raises(ConfigError) as error:
        config_from_mapping(_mapping(parts=parts))
    assert field in str(error.value)


def test_a_weight_of_zero_keeps_the_rules_from_reading_parts() -> None:
    result = _run(
        parts=PARTS,
        rules={
            "input_type_weights": {
                "property": 1,
                "part": 1,
                "scalar": 1,
                PART_PROPERTY_TYPE: 0,
                COUNT_TYPE: 0,
            }
        },
    )
    for rule in result.rules.rules:
        assert not any(isinstance(item, CountThreshold) for item in rule.inputs)
        # a determined part property's own gate is its part, not another part property
        assert not any(
            getattr(item, "gate", None) is not None and item.label != rule.output.label
            for item in rule.inputs
        )


# ---------------------------------------------------------------------------------------------
# Streams and identity
# ---------------------------------------------------------------------------------------------


def test_the_part_streams_come_after_every_existing_stream() -> None:
    assert STREAM_NAMES[-4:] == ("parts", "part_rules", "part_tree", "part_instances")
    streams = Streams(1)
    for name in STREAM_NAMES[-4:]:
        assert isinstance(getattr(streams, name), np.random.Generator)


def test_without_rich_kinds_the_run_is_byte_identical_to_the_run_without_the_block(
    tmp_path: Path,
) -> None:
    without_block = _mapping("tiny_relations")
    del without_block["parts"]
    plain = generate(config_from_mapping(without_block)).write(tmp_path / "plain")
    off = _run("tiny_relations", parts={"rich_kinds": 0}).write(tmp_path / "off")
    for path in sorted(plain.rglob("*")):
        if path.is_file() and path.name != "config.yaml":
            other = off / path.relative_to(plain)
            assert filecmp.cmp(path, other, shallow=False), path.name
    assert not (plain / "parts.csv").exists() and not (off / "parts.csv").exists()


def test_the_parts_leave_the_base_features_the_scalars_and_the_tree_unchanged(
    tiny_parts,
) -> None:
    """The parts draw from their own streams, so the free base features, the scalars, the
    categories' generative vectors on the base features, and the instance labels are those of
    the run without the block; the determined base features may differ, since their rules may
    read a part."""
    plain = _run(parts={"rich_kinds": 0})  # tiny_relations.yaml carries the parts since d7b
    features = tiny_parts.rules.features
    base = [f.position for f in features.base_free]
    assert [c.label for c in tiny_parts.tree.categories] == [c.label for c in plain.tree.categories]
    for ours, theirs in zip(tiny_parts.tree.categories, plain.tree.categories, strict=True):
        assert np.array_equal(ours.free_values[: len(base)], theirs.free_values)
        assert np.array_equal(ours.scalars, theirs.scalars)
    assert tiny_parts.instances.labels == plain.instances.labels
    plain_free = [f.position for f in plain.rules.features.free]
    assert [features.features[p].label for p in base] == [
        plain.rules.features.features[p].label for p in plain_free
    ]
    assert np.array_equal(
        tiny_parts.instances.values[:, base], plain.instances.values[:, plain_free]
    )
    assert np.array_equal(tiny_parts.instances.scalars, plain.instances.scalars)


def test_the_part_settings_change_only_the_part_draws() -> None:
    """The exception rate is read by the instance draw alone: the rules (which read the count
    thresholds, so the count values would change them) and every category are the same."""
    a = _run(parts=PARTS)
    b = _run(parts={**PARTS, "count_exception_rate": 0.5})
    base = [f.position for f in a.rules.features.base_free]
    assert np.array_equal(a.instances.values[:, base], b.instances.values[:, base])
    assert [r.record() for r in a.rules.rules] == [r.record() for r in b.rules.rules]
    for ours, theirs in zip(a.tree.categories, b.tree.categories, strict=True):
        assert np.array_equal(ours.values, theirs.values)
        assert np.array_equal(ours.typical, theirs.typical)
    assert not np.array_equal(a.instances.counts, b.instances.counts)


def test_the_same_seed_gives_the_same_parts(tmp_path: Path) -> None:
    a = _run(parts=PARTS).write(tmp_path / "a")
    b = _run(parts=PARTS).write(tmp_path / "b")
    for path in sorted(a.rglob("*")):
        if path.is_file():
            assert filecmp.cmp(path, b / path.relative_to(a), shallow=False), path.name


# ---------------------------------------------------------------------------------------------
# Invariants
# ---------------------------------------------------------------------------------------------


def _check_invariants(result) -> None:
    features = result.rules.features
    values, counts = result.instances.values, result.instances.counts
    rich = features.rich_parts
    assert counts.shape == (values.shape[0], len(rich))
    for j, part in enumerate(rich):
        has_part = values[:, part.position] == 1
        # a count is positive exactly with the part, and every part property needs the part
        assert np.array_equal(counts[:, j] > 0, has_part), part.label
        for prop in features.part_properties_of(part):
            assert not np.any(values[:, prop.position] & ~has_part), prop.label
        # the counts are the typical count of the instance's leaf, or one fewer, never below 1
        leaves = result.instances.leaf_index
        typical = np.array([result.tree.categories[i].typical[j] for i in leaves])
        with_part = counts[has_part, j]
        expected = typical[has_part]
        assert np.all((with_part == expected) | (with_part == np.maximum(expected - 1, 1)))
        assert np.all(with_part >= 1)
        assert set(np.unique(typical)) <= set(features.count_values)
    # the roles decide the typical counts (WM.136): a category inherits its parent's count
    # exactly where the part was a trait of an ancestor's kind and is not a trait of its own
    for category in result.tree.categories:
        parent = category.parent
        if parent is None:
            continue
        for j, part in enumerate(rich):
            trait = _is_trait(result, category, part)
            assert category.typical_from_trait[j] == (trait or parent.typical_from_trait[j])
            if parent.typical_from_trait[j] and not trait:
                assert category.typical[j] == parent.typical[j], (category.label, part.label)
    # a category's counts are its typical counts where it has the part, 0 elsewhere
    for category in result.tree.categories:
        has = category.values[[p.position for p in rich]] == 1
        assert np.array_equal(category.counts, np.where(has, category.typical, 0))


def _is_trait(result, category: Category, part) -> bool:
    """Whether a rich kind of part is a trait of the category's kind: its PART feature is
    defining or characteristic at the category itself (a determined part has no role)."""
    free = [f.label for f in result.features.free]
    if part.label not in free:
        return False
    return category.roles[free.index(part.label)] in (Role.DEFINING_NEW, Role.CHARACTERISTIC)


def test_sibling_categories_with_the_part_as_a_trait_can_differ_in_their_counts(large) -> None:
    """WM.136: every category at which a rich kind of part is a trait of its kind draws its own
    typical count, so two siblings that both have the part as a trait need not agree, where the
    reading of stage d5a (the count fixed where the part first appears) made them agree."""
    rich = large.features.rich_parts
    pairs = differing = 0
    for category in large.tree.categories:
        for j, part in enumerate(rich):
            traits = [c for c in category.children if _is_trait(large, c, part)]
            for a, b in itertools.combinations(traits, 2):
                pairs += 1
                differing += int(a.typical[j] != b.typical[j])
    assert pairs >= 30, pairs
    # two independent draws among three equally weighted values agree with probability 1/3;
    # the share that differs is near 2/3, and surely above a third
    assert differing / pairs > 1 / 3, (differing, pairs)


def test_a_count_drawn_at_a_trait_category_is_inherited_until_the_part_is_a_trait_again(
    large,
) -> None:
    """A chain of categories under one at which the part is a trait shares that category's
    count until a lower category has the part as a trait again, which replaces it (WM.136)."""
    rich = large.features.rich_parts
    replaced = inherited = 0
    for leaf in large.tree.leaves:
        for j, part in enumerate(rich):
            chain = [leaf, *leaf.ancestors()]  # the leaf first, up to the superordinate
            traits = [c for c in chain if _is_trait(large, c, part)]
            if not traits:
                assert not leaf.typical_from_trait[j]
                continue
            nearest = traits[0]
            assert leaf.typical[j] == nearest.typical[j], (leaf.label, part.label)
            for category in chain:
                if category is nearest:
                    break
                assert category.typical[j] == nearest.typical[j]
            if len(traits) > 1 and traits[1].typical[j] != nearest.typical[j]:
                replaced += 1
            inherited += 1
    assert inherited > 0 and replaced > 0, (inherited, replaced)


def test_the_tiny_parts_keep_the_invariants(tiny_parts) -> None:
    features = tiny_parts.rules.features
    assert features.has_parts and len(features.rich_parts) == 2 and features.part_properties == 2
    assert all(f.type == "part" for f in features.rich_parts)
    assert features.count_labels == tuple(f"COUNT.{p.label}" for p in features.rich_parts)
    assert len(features.of_type(PART_PROPERTY_TYPE)) == 4
    _check_invariants(tiny_parts)


def test_the_large_run_keeps_the_invariants_and_the_exception_rate(large) -> None:
    _check_invariants(large)
    counts = large.instances.counts
    typical = np.stack([large.tree.categories[i].typical for i in large.instances.leaf_index])
    with_part = counts > 0
    exceptions = with_part & (counts != typical) & (typical > 1)
    eligible = with_part & (typical > 1)
    n = int(eligible.sum())
    assert n > 200
    rate = exceptions.sum() / n
    # the configured rate of 0.05 with a margin of four standard errors
    margin = 4 * math.sqrt(0.05 * 0.95 / n)
    assert abs(rate - 0.05) < margin, (rate, n)
    reported = large.summary["parts"]["counts"]["exceptions"]
    assert reported == int((with_part & (counts != typical)).sum())


def test_every_rich_kind_is_a_part_feature_drawn_without_replacement() -> None:
    seen = set()
    for seed in range(1, 6):
        result = _run(parts=PARTS, seed=seed)
        rich = result.rules.features.rich_parts
        assert len({p.label for p in rich}) == 2
        assert all(p.type == "part" for p in rich)
        assert list(rich) == sorted(rich, key=lambda p: p.position)
        seen.update(p.label for p in rich)
    assert len(seen) > 2


# ---------------------------------------------------------------------------------------------
# Rules that read parts
# ---------------------------------------------------------------------------------------------


def test_part_properties_and_count_thresholds_are_rule_inputs(tiny_parts, large) -> None:
    for result in (tiny_parts, large):
        features = result.rules.features
        read_property = read_count = False
        for rule in result.rules.rules:
            for item in rule.inputs:
                if isinstance(item, CountThreshold):
                    read_count = True
                    assert item.part in features.rich_parts
                    assert item.threshold in features.count_thresholds
                    assert item.column == features.count_column(item.part)
                elif item.type == PART_PROPERTY_TYPE and item.label != rule.output.label:
                    read_property = True
        assert read_property and read_count
        assert result.rules.has_count_thresholds


def test_a_determined_part_property_is_its_part_and_a_function(tiny_parts, large) -> None:
    for result in (tiny_parts, large):
        found = False
        for rule in result.rules.rules:
            output = rule.output
            if output.type != PART_PROPERTY_TYPE:
                continue
            found = True
            assert output.gate is not None and output.gate in rule.inputs
            assert str(rule.expression).startswith(f"{output.gate.label} AND ")
            column = result.instances.values[:, output.position]
            gate = result.instances.values[:, output.gate.position]
            assert not np.any(column & ~gate)
        assert found


def test_rule_matrices_agree_with_the_truth_tables_and_the_expressions(tiny_parts, large) -> None:
    for result in (tiny_parts, large):
        assert result.matrices is not None
        check_rule_agreement(result.matrices, result.rules, result.instances)
        features = result.rules.features
        values, scalars, counts = (
            result.instances.values,
            result.instances.scalars,
            result.instances.counts,
        )
        # the environment of an expression is keyed by its atoms: a feature's label, a scalar
        # threshold's key, a count threshold's key
        env: dict[str, np.ndarray] = {f.label: values[:, f.position] for f in features.features}
        for rule in result.rules.rules:
            for atom in rule.expression.atoms():
                if isinstance(atom, Ge):
                    column = features.count_labels.index(atom.count)
                    env[atom_key(atom)] = (counts[:, column] >= atom.threshold).astype(np.uint8)
                elif not hasattr(atom, "name"):
                    scalar = int(atom.scalar.split(".")[1]) - 1
                    env[atom_key(atom)] = (scalars[:, scalar] > atom.threshold).astype(np.uint8)
            expected = rule.expression.evaluate(env)
            assert np.array_equal(expected.astype(np.uint8), values[:, rule.output.position]), (
                rule.output.label
            )


def test_count_threshold_expressions_parse_and_print() -> None:
    expr = parse_expression("COUNT.PART.3 >= 2 AND NOT (COUNT.PART.3 >= 4)")
    atoms = expr.atoms()
    assert atoms == (Ge("COUNT.PART.3", 2), Ge("COUNT.PART.3", 4))
    assert str(expr) == "COUNT.PART.3 >= 2 AND COUNT.PART.3 < 4"
    assert str(Not(Ge("COUNT.PART.3", 2))) == "COUNT.PART.3 < 2"
    assert parse_expression("COUNT.PART.3 < 4") == Not(Ge("COUNT.PART.3", 4))
    assert atom_key(Ge("COUNT.PART.3", 2)) == "COUNT.PART.3>=2"
    count = np.array([0, 1, 2, 3, 4])
    env = {"COUNT.PART.3>=2": count >= 2, "COUNT.PART.3>=4": count >= 4}
    assert expr.evaluate(env).astype(bool).tolist() == [False, False, True, True, False]
    with pytest.raises(ValueError):
        parse_expression("COUNT.PART.3 >= 2.5")
    with pytest.raises(ValueError):
        parse_expression("COUNT.PART.3 >= 0")


# ---------------------------------------------------------------------------------------------
# Outputs
# ---------------------------------------------------------------------------------------------


def test_features_csv_lists_the_part_properties_and_the_counts(tiny_parts_folder: Path) -> None:
    frame = pl.read_csv(tiny_parts_folder / "features.csv")
    types = frame["type"].to_list()
    labels = frame["label"].to_list()
    properties = [lab for lab, t in zip(labels, types, strict=True) if t == PART_PROPERTY_TYPE]
    counts = [lab for lab, t in zip(labels, types, strict=True) if t == COUNT_TYPE]
    assert len(properties) == 4 and all(".PARTPROPERTY." in lab for lab in properties)
    assert counts == ["COUNT.PART.2", "COUNT.PART.5"] or (
        len(counts) == 2 and all(c.startswith("COUNT.PART.") for c in counts)
    )
    # the part properties follow every PROPERTY and PART row, the counts follow the scalars
    last_base = max(i for i, t in enumerate(types) if t in ("property", "part"))
    assert min(i for i, t in enumerate(types) if t == PART_PROPERTY_TYPE) > last_base
    assert min(i for i, t in enumerate(types) if t == COUNT_TYPE) > max(
        i for i, t in enumerate(types) if t == "scalar"
    )
    kinds = dict(zip(labels, frame["kind"].to_list(), strict=True))
    assert all(kinds[c] == "free" for c in counts)


def test_base_csv_has_the_free_part_properties_and_the_counts_after_the_scalars(
    tiny_parts, tiny_parts_folder: Path
) -> None:
    frame = pl.read_csv(tiny_parts_folder / "base.csv")
    columns = frame.columns
    features = tiny_parts.rules.features
    free_properties = [f.label for f in features.part_free]
    count_labels = list(features.count_labels)
    assert columns[-len(count_labels) :] == count_labels
    scalar_at = columns.index("SCALARDIM.1")
    assert all(columns.index(c) > scalar_at for c in count_labels)
    assert all(columns.index(f) < scalar_at for f in free_properties)
    assert all(columns.index(f) > columns.index("PART.6") for f in free_properties)
    for c in count_labels:
        assert frame[c].dtype == pl.Int64
    assert np.array_equal(frame.select(count_labels).to_numpy(), tiny_parts.instances.counts)
    static = pl.read_csv(tiny_parts_folder / "derived" / "static_features.csv")
    determined = [f.label for f in features.of_type(PART_PROPERTY_TYPE) if not f.free]
    assert determined and all(f in static.columns for f in determined)


def test_parts_csv_lists_each_categorys_typical_counts(tiny_parts, tiny_parts_folder: Path) -> None:
    frame = pl.read_csv(tiny_parts_folder / "parts.csv")
    assert frame.columns == ["label", *tiny_parts.rules.features.count_labels]
    assert frame["label"].to_list() == [c.label for c in tiny_parts.tree.categories]
    assert np.array_equal(
        frame.drop("label").to_numpy(), np.stack([c.typical for c in tiny_parts.tree.categories])
    )


def test_rules_yaml_and_summary_yaml_carry_the_parts(tiny_parts, tiny_parts_folder: Path) -> None:
    rules = yaml.safe_load((tiny_parts_folder / "rules.yaml").read_text())
    assert all("count_thresholds" in entry for entry in rules)
    assert any(entry["count_thresholds"] for entry in rules)
    summary = yaml.safe_load((tiny_parts_folder / "summary.yaml").read_text())
    parts = summary["parts"]
    assert parts["rich_kinds"] == [p.label for p in tiny_parts.rules.features.rich_parts]
    assert parts["properties"] == 2
    assert parts["part_properties"]["free"] + parts["part_properties"]["determined"] == 4
    assert parts["counts"]["values"] == [1, 2, 4]
    assert set(parts["by_kind"]) == set(parts["rich_kinds"])
    assert "parts" not in _run(parts={"rich_kinds": 0}).summary
    config = load_config(tiny_parts_folder / "config.yaml")
    assert config.resolved() == tiny_parts.config.resolved()


# ---------------------------------------------------------------------------------------------
# Count thresholds held as given (stage d10b, Jon's ruling WM.208)
# ---------------------------------------------------------------------------------------------


def _held_count_cases(result):
    """Every count threshold a rule reads, held true and held false, with the categories."""
    rules = result.rules
    thresholds = {c.key: c for rule in rules.rules for c in rules.count_thresholds_of(rule.output)}
    return [
        (category, {key: value})
        for category in result.tree.categories
        for key in sorted(thresholds)
        for value in (0, 1)
    ]


def test_fixed_by_rule_with_no_held_counts_is_the_test_of_before(tiny_parts) -> None:
    """``held_counts`` is empty by default, so the taxonomy's own test is unchanged (WM.208):
    the empty mapping gives the same answer as no mapping, exact and local alike."""
    rules = tiny_parts.rules
    for category in tiny_parts.tree.categories:
        for limit in (CONE_ENUMERATION_LIMIT, -1):
            plain, plain_test = fixed_by_rule(rules, category, limit)
            empty, empty_test = fixed_by_rule(rules, category, limit, held_counts={})
            assert np.array_equal(plain, empty) and np.array_equal(plain_test, empty_test)


def test_the_local_test_with_held_counts_agrees_with_the_exact_test(tiny_parts) -> None:
    """On every rule small enough to enumerate both ways, the local test with a count threshold
    held as given never marks a feature the exact test does not (WM.208): local is a subset of
    exact, and the held threshold takes the given value in both (a feature fixed under the
    threshold held true may be open under it held false, or the other way round)."""
    rules = tiny_parts.rules
    cases = _held_count_cases(tiny_parts)
    assert cases
    differs = 0
    for category, held in cases:
        exact, exact_test = fixed_by_rule(rules, category, held_counts=held)
        assert np.all(exact_test[exact] == FIXED_EXACT), category.label
        local, local_test = fixed_by_rule(rules, category, cone_limit=-1, held_counts=held)
        # a free part property fixed by its gated value is marked exact under either limit
        determined = np.array([not f.free for f in rules.features.features])
        assert np.all(local_test[local & determined] == FIXED_LOCAL)
        assert np.all(local <= exact), (category.label, held)
        plain, _ = fixed_by_rule(rules, category)
        differs += not np.array_equal(plain, exact)
    assert differs > 0, "no held count threshold changed what is fixed"


# ---------------------------------------------------------------------------------------------
# The raw bits of the free part properties (stage d10b, Jon's ruling WM.214)
# ---------------------------------------------------------------------------------------------


def test_part_bits_csv_holds_each_categorys_raw_bits(tiny_parts, tiny_parts_folder: Path) -> None:
    """``part_bits.csv`` (WM.214): one row per category, with the raw generative bit of every
    free part property, before the gating by its part, as the categories' free vectors hold
    them; the category files carry the gated values, which equal the bit where the part is
    present and hide it where it is absent."""
    features = tiny_parts.rules.features
    assert features.part_free, "the tiny parts taxonomy has free part properties"
    frame = pl.read_csv(tiny_parts_folder / "part_bits.csv")
    assert frame.columns == ["label", *(f.label for f in features.part_free)]
    categories = tiny_parts.tree.categories
    assert frame["label"].to_list() == [c.label for c in categories]
    free_labels = [f.label for f in features.free]
    for feature in features.part_free:
        j = free_labels.index(feature.label)
        bits = frame[feature.label].to_list()
        assert bits == [int(c.free_values[j]) for c in categories]
        generative = pl.read_csv(tiny_parts_folder / "categories_generative.csv")
        gated = generative[feature.label].to_list()
        part = generative[feature.gate.label].to_list()
        for bit, value, has_part in zip(bits, gated, part, strict=True):
            assert int(value) == (bit if int(has_part) else 0)


def test_a_taxonomy_without_free_part_properties_writes_no_part_bits(tmp_path: Path) -> None:
    """The tiny taxonomy has no rich kinds of part, so it has no free part property and writes no
    ``part_bits.csv``; a taxonomy with rich kinds whose part properties are all determined
    (``proportion_determined: 1``) writes none either."""
    folder = generate(load_config(DATA / "tiny.yaml")).write(tmp_path / "tiny")
    assert not (folder / "part_bits.csv").exists()
    result = _run(parts={**_mapping()["parts"], "proportion_determined": 1.0})
    assert not result.rules.features.part_free
    assert not (result.write(tmp_path / "no_properties") / "part_bits.csv").exists()
