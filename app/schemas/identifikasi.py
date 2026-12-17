"""Skema POST /identifikasi."""

from pydantic import BaseModel, Field

from app.schemas.umum import (
    Kelompok,
    KelompokPemilahan,
    KodeJenis,
    Peluang,
    StatusIdentifikasi,
)


class SaranJenis(BaseModel):
    kode_jenis: KodeJenis
    nama: str
    kelompok: Kelompok
    # Lima kelompok Ingub 5/2026; aplikasi memakainya untuk warna kartu.
    kelompok_pemilahan: KelompokPemilahan
    peluang: Peluang


class HasilIdentifikasi(BaseModel):
    """Tiga saran jenis 58 dari OpenCLIP, urut dari peluang terbesar."""

    saran: list[SaranJenis] = Field(min_length=1, max_length=3)
    status: StatusIdentifikasi
    # True jika kandidat dipersempit oleh kelas YOLO. False jika OpenCLIP mencari
    # di seluruh 58 jenis (kelas residu, confidence YOLO rendah, atau tanpa kelas).
    kandidat_dibatasi: bool
