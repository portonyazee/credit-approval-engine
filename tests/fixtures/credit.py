"""Reusable factories for credit application payloads in tests.

Building a full :class:`CreditApplyRequest` for every test case is verbose,
so this module exposes a :func:`make_credit_apply_request` factory that
returns a sane "approvable" baseline. Each test mutates only the field
under test, e.g.::

    req = make_credit_apply_request(tenor_bulan=120)  # triggers R07

The baseline matches the sample payload in spec section 3.1 (Budi Santoso)
but uses generic test values so PII redaction tests stay deterministic.
"""
from __future__ import annotations

from datetime import date
from decimal import Decimal
from typing import Any

from cae.schemas.credit import (
    Alamat,
    Applicant,
    CreditApplyRequest,
    Finansial,
    Kendaraan,
    Kredit,
    Metadata,
)


def _default_payload() -> dict[str, Any]:
    return {
        "applicant": {
            "nik": "3171012345670001",
            "nama_lengkap": "Test User",
            "tanggal_lahir": date(1990, 5, 14),
            "jenis_kelamin": "L",
            "no_telepon": "+6281234567890",
            "email": "test.user@example.com",
            "alamat": {
                "jalan": "Jl. Sudirman No. 45",
                "kota": "Jakarta Pusat",
                "provinsi": "DKI Jakarta",
                "kode_pos": "10220",
            },
            "status_perkawinan": "MENIKAH",
            "tanggungan": 2,
            "status_kepemilikan_rumah": "MILIK_SENDIRI",
        },
        "finansial": {
            "penghasilan_bulanan": Decimal("15000000.00"),
            "penghasilan_pasangan": Decimal("5000000.00"),
            "jenis_pekerjaan": "KARYAWAN_SWASTA",
            "lama_kerja_bulan": 36,
            "nama_perusahaan": "PT Example",
            "pengeluaran_rutin_bulanan": Decimal("6000000.00"),
            "cicilan_lain_bulanan": Decimal("1500000.00"),
        },
        "kendaraan": {
            "jenis": "MOBIL",
            "merk": "TOYOTA",
            "model": "AVANZA 1.3 G AT",
            "tahun": 2023,
            "kondisi": "BEKAS",
            "harga": Decimal("210000000.00"),
            "no_polisi": "B 1234 ABC",
        },
        "kredit": {
            "dp_amount": Decimal("63000000.00"),  # 30% DP -> LTV 0.70 (clean)
            "tenor_bulan": 48,
            "tujuan_pembiayaan": "PRODUKTIF",
        },
        "metadata": {
            "channel": "MOBILE_APP",
            "branch_code": "JKT_01",
            "sales_id": "SLS_992",
        },
    }


def _deep_update(base: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    """Recursively overlay ``overrides`` onto ``base``."""
    out = dict(base)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_update(out[key], value)
        else:
            out[key] = value
    return out


def make_credit_apply_request(**overrides: Any) -> CreditApplyRequest:
    """Build a :class:`CreditApplyRequest` from the approvable baseline.

    Use **flat overrides** that target top-level fields (``applicant``,
    ``finansial``, ``kendaraan``, ``kredit``, ``metadata``) with nested
    dicts, OR pass nested dicts directly.

    Examples::

        make_credit_apply_request(
            kredit={"tenor_bulan": 120},  # only this field overridden
        )
        make_credit_apply_request(
            kendaraan={"kondisi": "BARU", "harga": Decimal("400000000")},
        )
    """
    base = _default_payload()
    payload = _deep_update(base, overrides)
    return CreditApplyRequest(
        applicant=Applicant(**payload["applicant"]),
        finansial=Finansial(**payload["finansial"]),
        kendaraan=Kendaraan(**payload["kendaraan"]),
        kredit=Kredit(**payload["kredit"]),
        metadata=Metadata(**payload["metadata"]),
    )


__all__ = ["make_credit_apply_request"]
