"""Shared encoding tables and helpers for feature builders.

Centralised so the trainer and the inference pipeline use exactly the same
mappings (spec 3.8 ``Code Sharing & Parity Guarantee``).
"""
from __future__ import annotations

from datetime import date

from cae.schemas.credit import (
    JenisPekerjaan,
    StatusKepemilikanRumah,
    StatusPerkawinan,
    TujuanPembiayaan,
)

# ---------------------------------------------------------------------------
# Numeric encodings
# ---------------------------------------------------------------------------

# Higher score == more stable employment proxy.
EMPLOYMENT_TYPE_ENCODING: dict[JenisPekerjaan, int] = {
    "PNS": 5,
    "TNI_POLRI": 5,
    "PROFESIONAL": 4,
    "KARYAWAN_SWASTA": 3,
    "WIRASWASTA": 2,
    "LAINNYA": 1,
}

EMPLOYMENT_STABILITY_SCORE: dict[JenisPekerjaan, float] = {
    "PNS": 0.95,
    "TNI_POLRI": 0.95,
    "PROFESIONAL": 0.85,
    "KARYAWAN_SWASTA": 0.70,
    "WIRASWASTA": 0.55,
    "LAINNYA": 0.40,
}

INDUSTRY_RISK_SCORE: dict[JenisPekerjaan, float] = {
    "PNS": 0.10,
    "TNI_POLRI": 0.10,
    "PROFESIONAL": 0.20,
    "KARYAWAN_SWASTA": 0.30,
    "WIRASWASTA": 0.45,
    "LAINNYA": 0.55,
}

HOME_OWNERSHIP_SCORE: dict[StatusKepemilikanRumah, float] = {
    "MILIK_SENDIRI": 1.0,
    "KELUARGA": 0.7,
    "KONTRAK": 0.4,
    "KOST": 0.3,
    "DINAS": 0.6,
}

MARITAL_STATUS_BONUS: dict[StatusPerkawinan, float] = {
    "MENIKAH": 0.10,
    "BELUM_MENIKAH": 0.0,
    "CERAI": -0.05,
}

PURPOSE_ENCODING: dict[TujuanPembiayaan, int] = {
    "PRODUKTIF": 1,
    "KONSUMTIF": 0,
}


# Provinsi -> indeks pertumbuhan ekonomi makro regional. Default 0.5 untuk
# wilayah di luar daftar; nilainya akan di-overwrite oleh feed BPS pada
# fase Phase 2.
ECONOMIC_SEGMENT_INDEX_BY_PROVINCE: dict[str, float] = {
    "DKI Jakarta": 0.85,
    "Jawa Barat": 0.75,
    "Banten": 0.72,
    "Jawa Tengah": 0.65,
    "DI Yogyakarta": 0.62,
    "Jawa Timur": 0.70,
    "Bali": 0.74,
    "Sumatera Utara": 0.60,
    "Sulawesi Selatan": 0.58,
    "Kalimantan Timur": 0.66,
}

# Risiko historis berbasis 2-digit awal kode pos. MVP gunakan default 0.5
# sampai data riil tersedia di feature store.
GEOGRAPHIC_RISK_BY_KODE_POS_PREFIX: dict[str, float] = {
    "10": 0.30,  # Jakarta Pusat
    "11": 0.32,
    "12": 0.28,
    "13": 0.35,
    "14": 0.34,
    "15": 0.40,  # Tangerang
    "40": 0.36,  # Bandung
    "50": 0.42,  # Semarang
    "60": 0.40,  # Surabaya
    "80": 0.38,  # Denpasar
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def calculate_age(dob: date, today: date | None = None) -> int:
    today = today or date.today()
    years = today.year - dob.year
    if (today.month, today.day) < (dob.month, dob.day):
        years -= 1
    return years


def vehicle_age_score(age_years: int) -> float:
    """Lower (newer) is safer. Bounded in [0, 1]."""
    if age_years <= 0:
        return 1.0
    if age_years >= 15:
        return 0.10
    return max(0.0, 1.0 - (age_years * 0.06))


def vehicle_depreciation_rate(age_years: int) -> float:
    """Approximate yoY depreciation factor, MVP heuristic."""
    if age_years <= 0:
        return 0.05
    if age_years >= 10:
        return 0.20
    return 0.05 + age_years * 0.015
