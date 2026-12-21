"""Skema fitur daur ulang sendiri: GET /daur-ulang dan POST /daur-ulang/tanya."""

from typing import Literal

from pydantic import BaseModel, Field

from app.schemas.umum import KodeJenis


class SumberIde(BaseModel):
    judul: str = Field(description="Judul lengkap dokumen sumber.")
    rujukan: str = Field(description="Bagian di dalam dokumen, misalnya bab dan halaman.")
    tautan: str | None = None


class IdeDaurUlang(BaseModel):
    """Satu ide olahan beserta langkahnya, disalin apa adanya dari dokumen sumber."""

    id: str
    judul: str = Field(description="Nama barang hasil olahan.")
    persiapan: list[str] = Field(description="Langkah menyiapkan bahan, berurutan.")
    bahan: list[str] = Field(description="Alat dan bahan.")
    langkah: list[str] = Field(description="Cara membuat, berurutan.")
    catatan: list[str]
    uraian: list[str] = Field(description="Paragraf panduan tanpa daftar langkah, misalnya panduan kompos.")
    sumber: list[SumberIde]


class Keselamatan(BaseModel):
    teks: str
    sumber: SumberIde


class HasilDaurUlang(BaseModel):
    """Ide daur ulang untuk satu jenis.

    Ide dan langkah tidak ditulis LLM. Jenis berbahaya (elektronik, B3, obat,
    residu, minyak jelantah, puing) tidak pernah diberi ide pengolahan.
    """

    kode_jenis: KodeJenis
    nama: str
    bisa_diolah_sendiri: bool
    alasan: str | None = Field(
        description="Alasan jenis ini tidak diolah sendiri, atau keterangan bahwa panduannya belum tersedia."
    )
    ide: list[IdeDaurUlang]
    keselamatan: Keselamatan | None


class GiliranChat(BaseModel):
    peran: Literal["pengguna", "asisten"]
    teks: str = Field(max_length=1000)


class PertanyaanDaurUlang(BaseModel):
    kode_jenis: KodeJenis
    pertanyaan: str = Field(min_length=1, max_length=300)
    riwayat: list[GiliranChat] = Field(default_factory=list, max_length=6)


class JawabanDaurUlang(BaseModel):
    """Jawaban asisten daur ulang.

    asal "rag": ditulis Gemini dari potongan basis pengetahuan; "tidak_tersedia":
    asisten tidak bisa menjawab (RAG mati, kuota habis, galat, atau jawaban ditolak
    pemeriksa); "ditolak": jenis ini tidak untuk diolah sendiri.
    """

    jawaban: str
    sumber: list[SumberIde]
    asal: Literal["rag", "tidak_tersedia", "ditolak"]
