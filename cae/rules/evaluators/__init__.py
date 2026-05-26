"""Registry of rule evaluators keyed by their YAML ``evaluator`` name.

Spec section 3.4 (Evaluator Pattern). The engine looks up evaluators here
when loading ``definitions.yaml`` so adding a new rule is two steps:
1. Implement a class in this package whose instance has ``rule_id``
   and an ``async evaluate(...)`` method.
2. Register it in :data:`EVALUATOR_REGISTRY` below.
"""
from __future__ import annotations

from typing import Final

from cae.rules.contracts import RuleEvaluator
from cae.rules.evaluators.age_bounds import AgeBoundsEvaluator
from cae.rules.evaluators.dti_threshold import DtiThresholdEvaluator
from cae.rules.evaluators.duplicate_application import DuplicateApplicationEvaluator
from cae.rules.evaluators.fraud_watchlist import FraudWatchlistEvaluator
from cae.rules.evaluators.ltv_bounds import LtvBoundsEvaluator
from cae.rules.evaluators.nik_blacklist import NikBlacklistEvaluator
from cae.rules.evaluators.tenor_restrictions import TenorRestrictionsEvaluator

EVALUATOR_REGISTRY: Final[dict[str, RuleEvaluator]] = {
    "nik_blacklist": NikBlacklistEvaluator(),
    "duplicate_application": DuplicateApplicationEvaluator(),
    "age_bounds": AgeBoundsEvaluator(),
    "dti_threshold": DtiThresholdEvaluator(),
    "ltv_bounds": LtvBoundsEvaluator(),
    "fraud_watchlist": FraudWatchlistEvaluator(),
    "tenor_restrictions": TenorRestrictionsEvaluator(),
}


__all__ = [
    "EVALUATOR_REGISTRY",
    "AgeBoundsEvaluator",
    "DtiThresholdEvaluator",
    "DuplicateApplicationEvaluator",
    "FraudWatchlistEvaluator",
    "LtvBoundsEvaluator",
    "NikBlacklistEvaluator",
    "TenorRestrictionsEvaluator",
]
