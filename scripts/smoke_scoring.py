"""End-to-end scoring smoke test:
build a FeatureVector for the baseline applicant, run the LightGBM
predictor + the thin-file fallback, and print the ScoreResult shape.
"""
from __future__ import annotations

import asyncio
import sys

from cae.features.builders import BuilderContext, build_feature_vector
from cae.features.store import (
    ApplicantHistoryRow,
    SLIKHistoricalSummary,
    VehicleMarketValueRow,
)
from cae.scoring.model_loader import get_model_loader
from cae.scoring.predictor import LightGBMPredictor
from cae.scoring.thinfile import ThinFilePredictor
from datetime import datetime, timezone

# Reuse test fixtures so the script is self-contained.
sys.path.insert(0, "tests")
from tests.fixtures.credit import make_credit_apply_request  # noqa: E402


class _FakeStore:
    def __init__(
        self,
        history: ApplicantHistoryRow | None,
        market: VehicleMarketValueRow | None,
        historical_slik: SLIKHistoricalSummary | None,
    ) -> None:
        self._history = history
        self._market = market
        self._historical_slik = historical_slik

    async def get_applicant_payment_history(self, nik_hash: str):
        return self._history

    async def get_vehicle_value(self, vehicle_type, brand, model, year):
        return self._market

    async def get_historical_slik_summary(self, nik_hash: str):
        return self._historical_slik


async def main() -> None:
    # --- Healthy applicant with realtime SLIK -------------------------
    realtime_slik = {
        "fasilitas": [
            {"kolektibilitas": 1, "nama_pelapor": "Bank Mandiri"},
            {"kolektibilitas": 2, "nama_pelapor": "Bank BCA"},
        ]
    }
    store_full = _FakeStore(
        history=ApplicantHistoryRow(
            nik_hash="a" * 64,
            total_active_contracts=2,
            historical_bad_contracts_count=0,
            average_dpd_3m=2.0,
            last_updated_at=datetime.now(tz=timezone.utc),
        ),
        market=VehicleMarketValueRow(
            vehicle_type="MOBIL",
            brand="TOYOTA",
            model="AVANZA 1.3 G AT",
            year=2023,
            estimated_market_value=215_000_000.0,
            updated_at=datetime.now(tz=timezone.utc),
        ),
        historical_slik=SLIKHistoricalSummary(
            nik_hash="a" * 64,
            snapshot_extracted_at=datetime.now(tz=timezone.utc),
            facilities_count=2,
            worst_kolektibilitas=2,
            avg_kolektibilitas=1.5,
        ),
    )
    fv_full = await build_feature_vector(
        make_credit_apply_request(),
        realtime_slik,
        BuilderContext(store=store_full, nik_hash="a" * 64),  # type: ignore[arg-type]
    )

    loader = get_model_loader()
    model = loader.load_active()
    predictor = LightGBMPredictor(model=model)
    score = await predictor.predict(fv_full)
    print("=== Full-file LightGBMPredictor ===")
    print(f"  pd_score       : {score.pd_score}")
    print(f"  credit_score   : {score.credit_score}")
    print(f"  model_version  : {score.model_version}")
    print(f"  duration       : {score.inference_duration_ms}ms")
    print(f"  is_thinfile    : {score.is_thinfile}")
    print("  top positive (push up risk):")
    for f in score.shap_top_positive:
        print(f"    - {f.feature:<32} {f.framework:<18} {f.impact:<6} {f.contribution:+.4f}")
    print("  top negative (pull down risk):")
    for f in score.shap_top_negative:
        print(f"    - {f.feature:<32} {f.framework:<18} {f.impact:<6} {f.contribution:+.4f}")

    # --- Thin-file applicant -----------------------------------------
    store_thin = _FakeStore(history=None, market=None, historical_slik=None)
    fv_thin = await build_feature_vector(
        make_credit_apply_request(),
        None,
        BuilderContext(store=store_thin, nik_hash="b" * 64),  # type: ignore[arg-type]
    )
    thin_predictor = ThinFilePredictor()
    thin_score = await thin_predictor.predict(fv_thin)
    print("\n=== Thin-file ThinFilePredictor ===")
    print(f"  pd_score       : {thin_score.pd_score}")
    print(f"  credit_score   : {thin_score.credit_score}")
    print(f"  model_version  : {thin_score.model_version}")
    print(f"  duration       : {thin_score.inference_duration_ms}ms")
    print(f"  is_thinfile    : {thin_score.is_thinfile}")
    print("  top positive:")
    for f in thin_score.shap_top_positive:
        print(f"    - {f.feature:<32} {f.framework:<18} {f.impact:<6} {f.contribution:+.4f}")
    print("  top negative:")
    for f in thin_score.shap_top_negative:
        print(f"    - {f.feature:<32} {f.framework:<18} {f.impact:<6} {f.contribution:+.4f}")


if __name__ == "__main__":
    asyncio.run(main())
