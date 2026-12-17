"""Skema POST /saran."""

from pydantic import BaseModel, Field

from app.schemas.umum import KodeJenis, Tindakan


class PermintaanSaran(BaseModel):
    kode_jenis: KodeJenis
    kondisi: str | None = Field(
        default=None,
        max_length=200,
        description="Kondisi sampah, misalnya 'masih ada sisa isi' atau 'pecah'.",
    )


class Sumber(BaseModel):
    judul: str
    tautan: str | None = None


class HasilSaran(BaseModel):
    """Saran penanganan dari RAG.

    LLM hanya menjelaskan cara menyiapkan sampah. Tujuan penyetoran tidak
    pernah ditentukan di sini (Keputusan 5), melainkan di GET /rekomendasi.
    """

    kode_jenis: KodeJenis
    tindakan: Tindakan
    teks_saran: str
    sumber: list[Sumber]
