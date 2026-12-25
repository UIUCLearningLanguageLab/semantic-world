"""The taxonomy feature generator.

The generator builds a tree of categories and a set of instances at the leaves, each with a
binary feature vector that follows controlled rules of inheritance and controlled logical rules
between features. The specification is ``docs/specs/TAXONOMY_GENERATOR.md``.

The generator is a standalone Python program. It does not use the Rust engine. Since stage a5b
of ``docs/specs/WORLD_AND_LANGUAGE.md`` it writes the labels of that specification
(``CATEGORY.1.2``, ``INSTANCE.1.2.3``, ``PROPERTY.4``, ``PART.5``, ``SCALARDIM.1``), and makes
categories, instances, free and determined features, and scalars only: one-place event types
(the old CAN features) and two-place event types (the old verbs) are made by the world package.
"""

from semantic_world.common.boolean import TruthTable
from semantic_world.taxonomy.config import Config, ConfigError, config_from_mapping, load_config
from semantic_world.taxonomy.errors import GenerationError
from semantic_world.taxonomy.expressions import Expr, ExpressionError, parse_expression
from semantic_world.taxonomy.features import Feature, FeatureSet, build_features, with_parts
from semantic_world.taxonomy.fixed import NodeVectors, compute_node_vectors
from semantic_world.taxonomy.generate import TaxonomyResult, generate
from semantic_world.taxonomy.instances import Instances, generate_instances
from semantic_world.taxonomy.rules import Rule, RuleSet, generate_rules
from semantic_world.taxonomy.streams import STREAM_NAMES, Streams, stream_seed
from semantic_world.taxonomy.tree import Category, Role, Tree, generate_tree

__all__ = [
    "STREAM_NAMES",
    "Category",
    "Config",
    "ConfigError",
    "Expr",
    "ExpressionError",
    "Feature",
    "FeatureSet",
    "GenerationError",
    "Instances",
    "NodeVectors",
    "Role",
    "Rule",
    "RuleSet",
    "Streams",
    "TaxonomyResult",
    "Tree",
    "TruthTable",
    "build_features",
    "compute_node_vectors",
    "config_from_mapping",
    "generate",
    "generate_instances",
    "generate_rules",
    "generate_tree",
    "load_config",
    "parse_expression",
    "stream_seed",
    "with_parts",
]
