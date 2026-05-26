"""Unit tests for individual feature builders (no I/O)."""
from __future__ import annotations

from datetime import date, datetime, timezone
from decimal import Decimal

import pytest

from cae.features.builders.capacity import build_capacity_features
from cae.features.builders.capital import build_capital_features
from cae.features.builders.character import (
    build_character_features,
    build_empty_character_features,
)
from cae.features.builders.collateral import build_collateral_features
from cae.features.builders.condition import build_condition_features
from cae.features.builders.enrichment_7p import build_7p_enrichment_features
from cae.features.store import (
    ApplicantHistoryRow,
    SLIKHistoricalSummary,
    VehicleMarketValueRow,
)
from tests.fixtures.credit import make_credit_apply_request


# ---------------------------------------------------------------------------
# Capacity
# ---------------------------------------------------------------------------


def test_capacity_basic_health():
    req = make_credit_apply_request()
    fv = build_capacity_features(req)

    assert fv["dti_ratio"] > 0
    assert fv["dti_ratio"] < 0.60
    assert fv["disposable_income"] > 0
    assert fv["monthly_installment_amount"] > 0
    assert fv["income_to_installment_ratio"] > 1
    assert 0.0 <= fv["income_stability_score"] <= 1.0


def test_capacity_zero_income_yields_zero_dti_no_div_zero():
    req = make_credit_apply_request(
        finansial={
            "penghasilan_bulanan": Decimal("0"),
            "penghasilan_pasangan": Decimal("0"),
        }
    )
    fv = build_capacity_features(req)
    assert fv["dti_ratio"] == 0.0


# ---------------------------------------------------------------------------
# Capital
# ---------------------------------------------------------------------------


def test_capital_home_ownership_affects_net_worth():
    req_owner = make_credit_apply_request(
        applicant={"status_kepemilikan_rumah": "MILIK_SENDIRI"}
    )
    req_kost = make_credit_apply_request(
        applicant={"status_kepemilikan_rumah": "KOST"}
    )
    fv_owner = build_capital_features(req_owner)
    fv_kost = build_capital_features(req_kost)

    assert fv_owner["home_ownership_score"] > fv_kost["home_ownership_score"]
    assert fv_owner["net_worth_proxy"] > fv_kost["net_worth_proxy"]


def test_capital_dp_amount_and_ratio_match_request():
    req = make_credit_apply_request(
        kendaraan={"harga": Decimal("100000000")},
        kredit={"dp_amount": Decimal("25000000")},
    )
    fv = build_capital_features(req)
    assert fv["dp_amount"] == 25000000.0
    assert fv["dp_ratio"] == 0.25


# ---------------------------------------------------------------------------
# Collateral
# ---------------------------------------------------------------------------


def test_collateral_uses_market_value_when_available():
    req = make_credit_apply_request(kendaraan={"tahun": 2024})
    market = VehicleMarketValueRow(
        vehicle_type="MOBIL",
        brand="TOYOTA",
        model="AVANZA_1.3_G",
        year=2024,
        estimated_market_value=200_000_000.0,
        updated_at=datetime.now(tz=timezone.utc),
    )
    fv = build_collateral_features(req, market, today=date(2026, 1, 1))
    assert fv["vehicle_market_value"] == 200_000_000.0
    assert fv["vehicle_age_years"] == 2
    assert 0 < fv["vehicle_age_score"] <= 1
    assert 0 < fv["vehicle_depreciation_rate"] < 1


def test_collateral_falls_back_to_request_harga_when_no_market_row():
    req = make_credit_apply_request(
        kendaraan={"tahun": 2018, "harga": Decimal("90000000")}
    )
    fv = build_collateral_features(req, None, today=date(2026, 1, 1))
    assert fv["vehicle_market_value"] == 90_000_000.0
    assert fv["vehicle_age_years"] == 8


# ---------------------------------------------------------------------------
# Condition
# ---------------------------------------------------------------------------


def test_condition_pns_has_higher_stability_than_lainnya():
    req_pns = make_credit_apply_request(finansial={"jenis_pekerjaan": "PNS"})
    req_other = make_credit_apply_request(finansial={"jenis_pekerjaan": "LAINNYA"})
    fv_pns = build_condition_features(req_pns)
    fv_other = build_condition_features(req_other)

    assert fv_pns["employment_stability_score"] > fv_other["employment_stability_score"]
    assert fv_pns["employment_type_encoded"] > fv_other["employment_type_encoded"]
    assert fv_pns["industry_risk_score"] < fv_other["industry_risk_score"]


def test_condition_geo_risk_uses_kode_pos_prefix():
    req = make_credit_apply_request(
        applicant={
            "alamat": {
                "jalan": "Jl. Asia Afrika 1",
                "kota": "Bandung",
                "provinsi": "Jawa Barat",
                "kode_pos": "40123",
            }
        }
    )
    fv = build_condition_features(req)
    assert fv["geographic_risk_score"] == 0.36
    assert fv["economic_segment_index"] == 0.75


# ---------------------------------------------------------------------------
# Character
# ---------------------------------------------------------------------------


def test_character_thinfile_returns_all_none():
    fv = build_empty_character_features()
    assert all(v is None for v in fv.values())
    assert set(fv) == {
        "credit_history_score",
        "payment_behavior_index",
        "on_time_payment_ratio_12m",
        "worst_dpd_12m",
        "active_facilities_count",
        "slik_kolektibilitas",
    }


def test_character_realtime_slik_dominates_over_historical():
    realtime = {
        "fasilitas": [
            {"kolektibilitas": 1, "nama_pelapor": "Bank A"},
            {"kolektibilitas": 2, "nama_pelapor": "Bank B"},
        ]
    }
    historical = SLIKHistoricalSummary(
        nik_hash="x",
        snapshot_extracted_at=datetime.now(tz=timezone.utc),
        facilities_count=5,
        worst_kolektibilitas=4,
        avg_kolektibilitas=3.0,
    )
    history = ApplicantHistoryRow(
        nik_hash="x",
        total_active_contracts=2,
        historical_bad_contracts_count=0,
        average_dpd_3m=0.5,
        last_updated_at=datetime.now(tz=timezone.utc),
    )
    fv = build_character_features(realtime, historical, history)
    assert fv["slik_kolektibilitas"] == 2  # from realtime, not 4 from historical
    assert fv["active_facilities_count"] == 2
    assert fv["credit_history_score"] == 700  # kol 2 -> 700
    assert fv["worst_dpd_12m"] == 0


def test_character_handles_missing_realtime_using_historical():
    realtime = None
    historical = SLIKHistoricalSummary(
        nik_hash="x",
        snapshot_extracted_at=datetime.now(tz=timezone.utc),
        facilities_count=3,
        worst_kolektibilitas=3,
        avg_kolektibilitas=2.0,
    )
    history = ApplicantHistoryRow(
        nik_hash="x",
        total_active_contracts=1,
        historical_bad_contracts_count=1,
        average_dpd_3m=10.0,
        last_updated_at=datetime.now(tz=timezone.utc),
    )
    fv = build_character_features(realtime, historical, history)
    assert fv["active_facilities_count"] == 3
    assert fv["slik_kolektibilitas"] == 3
    assert fv["credit_history_score"] == 600  # kol 3
    # on_time = max(0, 1 - 10/30) = 0.6667
    assert pytest.approx(fv["on_time_payment_ratio_12m"], rel=1e-2) == 0.6667


# ---------------------------------------------------------------------------
# 7P enrichment
# ---------------------------------------------------------------------------


def test_7p_purpose_encoding_and_growth():
    req = make_credit_apply_request(
        kredit={"tujuan_pembiayaan": "PRODUKTIF"},
        finansial={"lama_kerja_bulan": 60},
    )
    fv = build_7p_enrichment_features(req)
    assert fv["purpose_encoded"] == 1
    assert 0.0 <= fv["prospect_income_growth"] <= 0.20
    assert fv["personality_dependents_count"] == req.applicant.tanggungan
    assert fv["protection_insurance_score"] == 0.50
