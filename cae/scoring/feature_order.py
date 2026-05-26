"""Canonical ordered list of feature names consumed by the LightGBM model.

Spec section 3.5 — the FeatureVector schema is the single source of truth
for which features exist. The model and SHAP explainer however need a
**fixed order** so that array indexing stays consistent between training
and inference. We derive the order programmatically from the Pydantic
schema field declaration order, then freeze it at import time.

Why expose this here instead of inside ``schema.py``?
* ``schemas/`` should remain free of LightGBM-specific concerns.
* Trainer and inference both import from this module to guarantee parity
  (spec 3.8 ``Code Sharing & Parity Guarantee``).
"""
from __future__ import annotations

from typing import Final

from cae.features.schema import FeatureVector

# Fields excluded from the model input vector.
_EXCLUDED_FIELDS: Final[frozenset[str]] = frozenset(
    {
        "is_thinfile",            # used by decision policy, not by the model
        "feature_completeness_pct",  # observability only
    }
)

ACTIVE_FEATURE_NAMES: Final[tuple[str, ...]] = tuple(
    name for name in FeatureVector.model_fields if name not in _EXCLUDED_FIELDS
)


__all__ = ["ACTIVE_FEATURE_NAMES"]
