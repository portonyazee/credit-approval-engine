"""End-to-end pipeline smoke: FeatureVector -> Score -> Decision.

Run from approval-system root::
    python scripts/smoke_decision.py
"""
from __future__ import annotations

import asyncio
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

# Make tests/ importable for fixtures.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cae.decision.policy import DecisionPolicy
from cae.features.builders import BuilderContext, build_feature_vector
from cae.features.store import (
    ApplicantHistoryRow,
    SLIKHistoricalSummary,
    VehicleMarketValueRow,
)
from cae.scoring.model_loader import get_model_loader
from cae.scoring.predictor import LightGBMPredictor
from cae.scoring.thinfile import ThinFilePredictor

from tests.fixtures.credit import make_credit_apply_request  # noqa: E402


class _StoreFull:
    async def get_applicant_payment_history(self, nik_hash: str):
        return ApplicantHistoryRow(
            nik_hash=nik_hash,
            total_active_contracts=2,
            historical_bad_contracts_count=0,
            average_dpd_3m=2.0,
            last_updated_at=datetime.now(tz=timezone.utc),
        )

    async def get_vehicle_value(self, vehicle_type, brand, model, year):
        return VehicleMarketValueRow(
            vehicle_type=vehicle_type,
            brand=brand,
            model=model,
            year=year,
            estimated_market_value=215_000_000.0,
            updated_at=datetime.now(tz=timezone.utc),
        )

    async def get_historical_slik_summary(self, nik_hash: str):
        return SLIKHistoricalSummary(
            nik_hash=nik_hash,
            snapshot_extracted_at=datetime.now(tz=timezone.utc),
            facilities_count=2,
            worst_kolektibilitas=2,
            avg_kolektibilitas=1.5,
        )


class _StoreThin:
    async def get_applicant_payment_history(self, nik_hash: str):
        return None

    async def get_vehicle_value(self, vehicle_type, brand, model, year):
        return None

    async def get_historical_slik_summary(self, nik_hash: str):
        return None


def _print_decision(label: str, score, decision) -> None:
    print(f"\n=== {label} ===")
    print(f"  score: pd={score.pd_score:.4f}  credit_score={score.credit_score}  "
          f"latency={score.inference_duration_ms}ms  thinfile={score.is_thinfile}")
    print(f"  decision: outcome={decision.outcome}  band={decision.band}  "
          f"threshold_version={decision.threshold_version}")
    if decision.conditions:
        print(f"  conditions: {json.dumps(decision.conditions, indent=2, default=str)}")
    if decision.decision_reason.positive_factors:
        print("  top positive (push up risk):")
        for f in decision.decision_reason.positive_factors:
            print(f"    - {f['feature']:<32} {f['framework']:<18} {f['impact']:<6}"
                  f"  {f['contribution']:+.4f}")
    if decision.decision_reason.negative_factors:
        print("  top negative (pull down risk):")
        for f in decision.decision_reason.negative_factors:
            print(f"    - {f['feature']:<32} {f['framework']:<18} {f['impact']:<6}"
                  f"  {f['contribution']:+.4f}")


async def main() -> None:
    policy = DecisionPolicy.from_yaml()
    print(f"Policy version: {policy.version}")
    print(f"  full_file: {policy.config.thresholds_for(is_thinfile=False)}")
    print(f"  thin_file: {policy.config.thresholds_for(is_thinfile=True)}")

    # 1) Healthy applicant -> LightGBM scoring -> Band X decision
    fv_full = await build_feature_vector(
        make_credit_apply_request(),
        {"fasilitas": [{"kolektibilitas": 1, "nama_pelapor": "Bank A"}]},
        BuilderContext(store=_StoreFull(), nik_hash="a" * 64),  # type: ignore[arg-type]
    )
    model = get_model_loader().load_active()
    predictor = LightGBMPredictor(model=model)
    score_full = await predictor.predict(fv_full)
    decision_full = policy.apply(score_full, fv_full, make_credit_apply_request())
    _print_decision("Healthy applicant (full-file)", score_full, decision_full)

    # 2) Thin-file applicant -> heuristic predictor -> tighter band thresholds
    fv_thin = await build_feature_vector(
        make_credit_apply_request(),
        None,
        BuilderContext(store=_StoreThin(), nik_hash="b" * 64),  # type: ignore[arg-type]
    )
    score_thin = await ThinFilePredictor().predict(fv_thin)
    decision_thin = policy.apply(score_thin, fv_thin, make_credit_apply_request())
    _print_decision("Thin-file applicant", score_thin, decision_thin)

    # 3) High-DTI applicant -> Band B should add tenor cap + DP floor
    from decimal import Decimal

    high_dti_request = make_credit_apply_request(
        finansial={
            "penghasilan_bulanan": Decimal("8000000"),
            "penghasilan_pasangan": Decimal("0"),
            "cicilan_lain_bulanan": Decimal("2000000"),
        },
        kendaraan={"harga": Decimal("200000000")},
        kredit={"dp_amount": Decimal("20000000"), "tenor_bulan": 60},
    )
    fv_high_dti = await build_feature_vector(
        high_dti_request,
        {"fasilitas": [{"kolektibilitas": 1, "nama_pelapor": "Bank A"}]},
        BuilderContext(store=_StoreFull(), nik_hash="c" * 64),  # type: ignore[arg-type]
    )
    score_high = await predictor.predict(fv_high_dti)
    decision_high = policy.apply(score_high, fv_high_dti, high_dti_request)
    _print_decision("High-DTI applicant (Band B mitigation)", score_high, decision_high)


if __name__ == "__main__":
    asyncio.run(main())
