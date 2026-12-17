"""Skema GET /jenis."""

from pydantic import BaseModel

from app.schemas.umum import JenisLokasi, Kelompok, KelompokPemilahan, KodeJenis


class Jenis(BaseModel):
    """Satu jenis dari taksonomi 58 jenis, untuk pencarian manual di aplikasi."""

    kode_jenis: KodeJenis
    nama: str
    kelompok: Kelompok
    kelompok_pemilahan: KelompokPemilahan
    contoh: list[str]
    # Kosong berarti tanpa lokasi setor; tampilkan catatan sebagai arahan.
    jenis_lokasi_tujuan: list[JenisLokasi]
    catatan: str | None = None
    # Penerimaan berbeda antarlokasi; minta pengguna bertanya dulu sebelum datang.
    perlu_dicek: bool
