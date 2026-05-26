"""Domain DTOs for the Credit Approval Engine API contract.

Spec reference: tech-spec.md section 3.1 (POST /api/v1/credit/apply payload).

These models are the canonical wire contract. Pipeline, rule evaluators,
feature builders, and the API layer all depend on this module - keep it
cycle-free (no imports from ``cae.api``, ``cae.pipeline``, ``cae.rules``,
``cae.features``, ``cae.scoring``, ``cae.decision``).
"""
from __future__ import annotations

from datetime import date
from decimal import Decimal
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, EmailStr, Field, StringConstraints

# ---------------------------------------------------------------------------
# Enumerated literals (kept as Literal types for free Pydantic validation)
# ---------------------------------------------------------------------------

JenisKelamin = Literal["L", "P"]
StatusPerkawinan = Literal["BELUM_MENIKAH", "MENIKAH", "CERAI"]
StatusKepemilikanRumah = Literal["MILIK_SENDIRI", "KELUARGA", "KONTRAK", "KOST", "DINAS"]
JenisPekerjaan = Literal[
    "KARYAWAN_SWASTA",
    "PNS",
    "TNI_POLRI",
    "WIRASWASTA",
    "PROFESIONAL",
    "LAINNYA",
]
JenisKendaraan = Literal["MOBIL", "MOTOR"]
KondisiKendaraan = Literal["BARU", "BEKAS"]
TujuanPembiayaan = Literal["KONSUMTIF", "PRODUKTIF"]
Channel = Literal["MOBILE_APP", "WEB", "BRANCH", "PARTNER"]


# ---------------------------------------------------------------------------
# String type aliases
# ---------------------------------------------------------------------------

NIK = Annotated[str, StringConstraints(min_length=16, max_length=16, pattern=r"^\d{16}$")]
PhoneNumber = Annotated[
    str, StringConstraints(min_length=8, max_length=20, pattern=r"^\+?[0-9]{8,20}$")
]
KodePos = Annotated[str, StringConstraints(min_length=5, max_length=5, pattern=r"^\d{5}$")]


class _StrictBase(BaseModel):
    """Reject extra keys to harden against payload injection (spec 4.4)."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


# ---------------------------------------------------------------------------
# Sub-objects
# ---------------------------------------------------------------------------


class Alamat(_StrictBase):
    jalan: Annotated[str, StringConstraints(min_length=3, max_length=255)]
    kota: Annotated[str, StringConstraints(min_length=2, max_length=64)]
    provinsi: Annotated[str, StringConstraints(min_length=2, max_length=64)]
    kode_pos: KodePos


class Applicant(_StrictBase):
    nik: NIK = Field(..., description="16-digit national ID, plaintext only in transit.")
    nama_lengkap: Annotated[str, StringConstraints(min_length=2, max_length=128)]
    tanggal_lahir: date
    jenis_kelamin: JenisKelamin
    no_telepon: PhoneNumber
    email: EmailStr
    alamat: Alamat
    status_perkawinan: StatusPerkawinan
    tanggungan: Annotated[int, Field(ge=0, le=20)]
    status_kepemilikan_rumah: StatusKepemilikanRumah


class Finansial(_StrictBase):
    penghasilan_bulanan: Annotated[Decimal, Field(ge=0, max_digits=15, decimal_places=2)]
    penghasilan_pasangan: Annotated[
        Decimal, Field(ge=0, max_digits=15, decimal_places=2)
    ] = Decimal("0")
    jenis_pekerjaan: JenisPekerjaan
    lama_kerja_bulan: Annotated[int, Field(ge=0, le=720)]
    nama_perusahaan: Annotated[str, StringConstraints(min_length=2, max_length=128)] | None = None
    pengeluaran_rutin_bulanan: Annotated[
        Decimal, Field(ge=0, max_digits=15, decimal_places=2)
    ]
    cicilan_lain_bulanan: Annotated[
        Decimal, Field(ge=0, max_digits=15, decimal_places=2)
    ] = Decimal("0")


class Kendaraan(_StrictBase):
    jenis: JenisKendaraan
    merk: Annotated[str, StringConstraints(min_length=1, max_length=32)]
    model: Annotated[str, StringConstraints(min_length=1, max_length=64)]
    tahun: Annotated[int, Field(ge=1990, le=2100)]
    kondisi: KondisiKendaraan
    harga: Annotated[Decimal, Field(gt=0, max_digits=15, decimal_places=2)]
    no_polisi: Annotated[str, StringConstraints(max_length=16)] | None = None


class Kredit(_StrictBase):
    dp_amount: Annotated[Decimal, Field(ge=0, max_digits=15, decimal_places=2)]
    tenor_bulan: Annotated[int, Field(ge=6, le=120)]
    tujuan_pembiayaan: TujuanPembiayaan


class Metadata(_StrictBase):
    channel: Channel
    branch_code: Annotated[str, StringConstraints(min_length=1, max_length=16)]
    sales_id: Annotated[str, StringConstraints(min_length=1, max_length=32)] | None = None


# ---------------------------------------------------------------------------
# Top-level request
# ---------------------------------------------------------------------------


class CreditApplyRequest(_StrictBase):
    """Input payload for ``POST /api/v1/credit/apply``."""

    applicant: Applicant
    finansial: Finansial
    kendaraan: Kendaraan
    kredit: Kredit
    metadata: Metadata

    # ------------------------------------------------------------------
    # Convenience helpers consumed by rule evaluators / feature builders.
    # ------------------------------------------------------------------

    @property
    def total_income(self) -> Decimal:
        """Income utama + pasangan."""
        return self.finansial.penghasilan_bulanan + self.finansial.penghasilan_pasangan

    @property
    def disposable_income(self) -> Decimal:
        """Sisa pendapatan setelah pengeluaran rutin & cicilan eksisting."""
        return (
            self.total_income
            - self.finansial.pengeluaran_rutin_bulanan
            - self.finansial.cicilan_lain_bulanan
        )

    @property
    def loan_principal(self) -> Decimal:
        """Pokok pembiayaan = harga unit - DP."""
        return self.kendaraan.harga - self.kredit.dp_amount

    @property
    def dp_ratio(self) -> Decimal:
        """DP / harga unit."""
        if self.kendaraan.harga == 0:
            return Decimal("0")
        return (self.kredit.dp_amount / self.kendaraan.harga).quantize(Decimal("0.0001"))

    @property
    def ltv_ratio(self) -> Decimal:
        """Loan-to-value: pokok pembiayaan / harga unit."""
        if self.kendaraan.harga == 0:
            return Decimal("0")
        return (self.loan_principal / self.kendaraan.harga).quantize(Decimal("0.0001"))


__all__ = [
    "Alamat",
    "Applicant",
    "Channel",
    "CreditApplyRequest",
    "Finansial",
    "JenisKelamin",
    "JenisKendaraan",
    "JenisPekerjaan",
    "Kendaraan",
    "KodePos",
    "KondisiKendaraan",
    "Kredit",
    "Metadata",
    "NIK",
    "PhoneNumber",
    "StatusKepemilikanRumah",
    "StatusPerkawinan",
    "TujuanPembiayaan",
]
