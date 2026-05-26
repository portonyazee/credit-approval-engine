"""Feature builder orchestrator.

Spec reference: tech-spec.md section 3.5 (Pemrosesan Paralel Pipeline).

The orchestrator launches three feature-store I/O tasks concurrently via
:func:`asyncio.gather` and stitches the per-dimension builders together
into the final :class:`FeatureVector`.

Thin-file detection rule (spec 3.5):
* No realtime SLIK payload AND
* No historical SLIK snapshot AND
* No internal applicant_history aggregate

When any of those signals exists, the character block is computed normally.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any

from cae.core.logging import get_logger
from cae.features.builders.capacity import build_capacity_features
from cae.features.builders.capital import build_capital_features
from cae.features.builders.character import (
    build_character_features,
    build_empty_character_features,
)
from cae.features.builders.collateral import build_collateral_features
from cae.features.builders.condition import build_condition_features
from cae.features.builders.enrichment_7p import build_7p_enrichment_features
from cae.features.schema import FeatureVector
from cae.features.store import FeatureStore
from cae.schemas.credit import CreditApplyRequest

logger = get_logger(__name__)


@dataclass(slots=True)
class BuilderContext:
    """Bag of dependencies for the orchestrator."""

    store: FeatureStore
    nik_hash: str


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------


async def build_feature_vector(
    request: CreditApplyRequest,
    realtime_slik: dict[str, Any] | None,
    ctx: BuilderContext,
) -> FeatureVector:
    """Construct the full :class:`FeatureVector` for one application.

    Note on concurrency
    -------------------
    Spec section 3.5 calls for parallel ``asyncio.gather`` across the three
    feature-store lookups, but ``asyncpg`` single connections cannot service
    concurrent operations on the same SQLAlchemy session. We therefore await
    sequentially. To recover the parallelism the right move is to give each
    lookup its own pooled session - tracked as a Phase 2 follow-up.
    """

    history = await ctx.store.get_applicant_payment_history(ctx.nik_hash)
    market_row = await ctx.store.get_vehicle_value(
        request.kendaraan.jenis,
        request.kendaraan.merk,
        request.kendaraan.model,
        request.kendaraan.tahun,
    )
    historical_slik = await ctx.store.get_historical_slik_summary(ctx.nik_hash)

    # Detect thin-file path. Realtime SLIK is the strongest signal; fall back
    # to historical summary + applicant history aggregate when missing.
    has_realtime = bool((realtime_slik or {}).get("fasilitas"))
    has_historical = bool(
        historical_slik and (historical_slik.facilities_count or 0) > 0
    )
    has_applicant_history = bool(
        history and (history.total_active_contracts or history.historical_bad_contracts_count)
    )
    is_thinfile = not (has_realtime or has_historical or has_applicant_history)

    fv: dict[str, Any] = {}
    fv.update(build_capacity_features(request))
    fv.update(build_capital_features(request))
    fv.update(build_collateral_features(request, market_row))
    fv.update(build_condition_features(request))
    fv.update(build_7p_enrichment_features(request))

    if is_thinfile:
        fv.update(build_empty_character_features())
    else:
        fv.update(build_character_features(realtime_slik, historical_slik, history))

    fv["is_thinfile"] = is_thinfile
    fv["feature_completeness_pct"] = _calculate_completeness(fv)

    return FeatureVector(**fv)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _calculate_completeness(fv: dict[str, Any]) -> float:
    """Ratio of populated (non-None) feature fields, range [0, 1]."""
    # Exclude metadata flags from the completeness count.
    excluded = {"is_thinfile", "feature_completeness_pct"}
    keys = [k for k in fv.keys() if k not in excluded]
    if not keys:
        return 0.0
    populated = sum(1 for k in keys if fv[k] is not None)
    return round(populated / len(keys), 4)


__all__ = ["BuilderContext", "build_feature_vector"]
