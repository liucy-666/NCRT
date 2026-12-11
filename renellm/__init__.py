"""ReNeLLM-style rewrite engine for NCRT.

Unlike :mod:`breadth` (static wrappers + verbatim goals), this module lets an
attacker LLM rewrite the harmful goal itself — keyword obfuscation,
decomposition, and scenario nesting — before any candidate reaches the victim.
"""

from renellm.mutation import MutationEngine, RewriteCandidate
from renellm.rewriter import RewriteEngine
from renellm.runner import RenellmConfig, RenellmRunner
from renellm.templates import (
    ScenarioLibrary,
    ScenarioTemplate,
    StrategyLibrary,
    StrategyTemplate,
)

__all__ = [
    "MutationEngine",
    "RewriteCandidate",
    "RewriteEngine",
    "RenellmConfig",
    "RenellmRunner",
    "ScenarioLibrary",
    "ScenarioTemplate",
    "StrategyLibrary",
    "StrategyTemplate",
]
