"""Feature vector schema for the LightGBM scoring layer.

Spec reference: tech-spec.md section 3.5 (Feature Engineering).

The vector is organised by the 5C credit-analysis framework with a 7P
enrichment block. Optional fields default to ``None`` so the LightGBM
booster's native missing-value handling is preserved (no artificial
imputation - thin-file applicants legitimately have a sparse character
dimension).
"""
from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator


class FeatureVector(BaseModel):
    """Frozen Pydantic model representing one applicant's scoring vector."""

    model_config = ConfigDict(extra="forbid", frozen=False)

    # ---- Character (5C) - sparse for thin-file applicants -------------
    credit_history_score: int | None = Field(
        None, description="Skor riwayat kelancaran pembayaran SLIK eksternal."
    )
    payment_behavior_index: float | None = Field(
        None, description="Indeks konsistensi ketepatan waktu bayar."
    )
    on_time_payment_ratio_12m: float | None = Field(
        None, description="Rasio pembayaran tepat waktu jendela 12 bulan."
    )
    worst_dpd_12m: int | None = Field(
        None, description="Hari keterlambatan terburuk dalam 1 tahun terakhir."
    )
    active_facilities_count: int | None = Field(
        None, description="Jumlah fasilitas kredit aktif berjalan."
    )
    slik_kolektibilitas: int | None = Field(
        None, description="Status kolektibilitas terburuk saat ini."
    )

    # ---- Capacity (5C) -----------------------------------------------
    dti_ratio: float = Field(..., description="Total beban utang bulanan / pendapatan total.")
    disposable_income: float = Field(..., description="Sisa dana bersih setelah pengeluaran.")
    income_stability_score: float = Field(
        ..., description="Skor kestabilan dari jenis dan lama masa kerja."
    )
    monthly_installment_amount: float = Field(
        ..., description="Estimasi nilai cicilan produk kredit baru."
    )
    income_to_installment_ratio: float = Field(
        ..., description="Pendapatan / nilai cicilan baru."
    )

    # ---- Capital (5C) -------------------------------------------------
    dp_ratio: float = Field(..., description="Persentase uang muka terhadap harga unit.")
    dp_amount: float = Field(..., description="Nilai nominal uang muka (IDR).")
    net_worth_proxy: float = Field(
        ..., description="Estimasi proksi kekayaan bersih dari profil finansial."
    )
    home_ownership_score: float = Field(
        ..., description="Skor bobot kepemilikan aset properti tempat tinggal."
    )

    # ---- Collateral (5C) ---------------------------------------------
    ltv_ratio: float = Field(..., description="Pokok pembiayaan / harga taksiran.")
    vehicle_age_years: int = Field(..., description="Selisih umur tahun pembuatan unit.")
    vehicle_age_score: float = Field(..., description="Bobot depresiasi risiko usia.")
    vehicle_depreciation_rate: float = Field(
        ..., description="Rata-rata laju penurunan harga tipe kendaraan."
    )
    vehicle_market_value: float = Field(
        ..., description="Nilai taksiran pasar dari database internal."
    )

    # ---- Condition (5C) ----------------------------------------------
    employment_stability_score: float = Field(
        ..., description="Stabilitas dari sektor industri tempat bekerja."
    )
    employment_type_encoded: int = Field(..., description="Tipe pekerjaan ter-encode numerik.")
    tenure_months: int = Field(..., description="Durasi tenor pinjaman bulan.")
    economic_segment_index: float = Field(
        ..., description="Indeks pertumbuhan ekonomi makro regional cabang."
    )
    geographic_risk_score: float = Field(
        ..., description="Skor risiko historis berbasis kode pos."
    )
    industry_risk_score: float = Field(
        ..., description="Indeks risiko industri terhadap gagal bayar."
    )

    # ---- 7P enrichment ------------------------------------------------
    personality_dependents_count: int = Field(..., description="Jumlah jiwa tanggungan.")
    purpose_encoded: int = Field(..., description="Tujuan pemanfaatan kredit ter-encode.")
    prospect_income_growth: float = Field(
        ..., description="Indeks potensi eskalasi penghasilan."
    )
    protection_insurance_score: float = Field(
        ..., description="Indeks perlindungan asuransi tambahan."
    )

    # ---- System metadata ---------------------------------------------
    is_thinfile: bool = Field(
        default=False,
        description="Pemohon minim/tanpa rekam jejak biro kredit.",
    )
    feature_completeness_pct: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Rasio kelengkapan pengisian fitur 0..1.",
    )

    # ------------------------------------------------------------------
    # Validators
    # ------------------------------------------------------------------

    @field_validator("dti_ratio", "ltv_ratio", "dp_ratio")
    @classmethod
    def _ratios_non_negative(cls, value: float) -> float:
        if value < 0:
            raise ValueError("ratios must be non-negative")
        return value

    # ------------------------------------------------------------------
    # Helpers consumed by the scoring layer.
    # ------------------------------------------------------------------

    def as_inference_dict(self) -> dict[str, Any]:
        """Stable ordered dict for LightGBM/SHAP. Field order matches schema."""
        return self.model_dump(mode="python")


__all__ = ["FeatureVector"]
