"""Fitur daur ulang sendiri (Eco Advisor AI): ide olahan dan chat asisten."""

from typing import Annotated

from fastapi import APIRouter, Depends, Path

from app.schemas.daur_ulang import HasilDaurUlang, JawabanDaurUlang, PertanyaanDaurUlang
from app.schemas.umum import KodeJenis
from app.services.asisten_daur_ulang import AsistenDaurUlang, tidak_tersedia
from app.services.basis_pengetahuan import ambil_basis_pengetahuan
from app.services.daur_ulang import alasan_tidak_diolah, daur_ulang_untuk
from app.services.pembatas_laju import batasi_inferensi
from app.services.rag import PenasihatRag, ambil_penasihat
from app.services.taksonomi import cari_jenis

router = APIRouter(prefix="/daur-ulang", tags=["daur ulang"])


@router.get("/{kode_jenis}", summary="Ide daur ulang sendiri untuk satu jenis sampah")
def ide_daur_ulang(
    kode_jenis: Annotated[KodeJenis, Path(description="Kode jenis 58, tidak peka huruf besar-kecil.")],
) -> HasilDaurUlang:
    """Mengembalikan ide olahan beserta persiapan, alat dan bahan, langkah, dan sumbernya.

    Teks diambil apa adanya dari dokumen sumber, tanpa LLM, sehingga tetap tersedia
    walaupun kuota Gemini habis. Jenis berbahaya (elektronik, B3, obat, residu,
    minyak jelantah, puing) mendapat bisa_diolah_sendiri=false beserta alasannya.
    Kode jenis yang tidak ada menghasilkan 404.
    """
    return daur_ulang_untuk(cari_jenis(kode_jenis), ambil_basis_pengetahuan())


@router.post(
    "/tanya",
    summary="Tanya asisten daur ulang (RAG)",
    dependencies=[Depends(batasi_inferensi)],
)
def tanya_asisten(
    permintaan: PertanyaanDaurUlang,
    penasihat: Annotated[PenasihatRag | None, Depends(ambil_penasihat)],
) -> JawabanDaurUlang:
    """Menjawab pertanyaan lanjutan tentang cara mengolah satu jenis sampah.

    Jawaban ditulis Gemini hanya dari potongan basis pengetahuan untuk jenis itu.
    asal "ditolak" untuk jenis yang tidak boleh diolah sendiri (tanpa LLM), dan
    "tidak_tersedia" jika RAG mati, kuota habis, terjadi galat, atau jawaban
    bertentangan dengan tujuan setor. Riwayat chat hanya dikirim aplikasi dan
    tidak disimpan server.
    """
    if penasihat is None:
        jenis = cari_jenis(permintaan.kode_jenis)
        if (alasan := alasan_tidak_diolah(jenis)) is not None:
            return JawabanDaurUlang(jawaban=alasan, sumber=[], asal="ditolak")
        return tidak_tersedia()
    return AsistenDaurUlang(penasihat).tanya(permintaan)
