"""POST /saran: saran penanganan dengan RAG (Eco Advisor AI)."""

from typing import Annotated

from fastapi import APIRouter, Depends, Response

from app.schemas.saran import HasilSaran, PermintaanSaran
from app.services.pembatas_laju import batasi_inferensi
from app.services.rag import PenasihatRag, SumberTeks, ambil_penasihat
from app.services.saran_tabel import saran_dari_tabel
from app.services.statistik import PencatatDep
from app.services.taksonomi import cari_jenis

router = APIRouter(
    prefix="/saran", tags=["saran"], dependencies=[Depends(batasi_inferensi)]
)

PenasihatDep = Annotated[PenasihatRag | None, Depends(ambil_penasihat)]


@router.post("", summary="Saran penanganan untuk satu jenis sampah")
def saran(
    permintaan: PermintaanSaran,
    response: Response,
    penasihat: PenasihatDep,
    pencatat: PencatatDep,
) -> HasilSaran:
    """Mengembalikan tindakan, teks saran, dan sumber regulasi.

    LLM hanya menjelaskan cara menyiapkan sampah. Tujuan penyetoran diambil
    dari GET /rekomendasi. Jika Gemini gagal, melewati batas waktu, atau
    jawabannya bertentangan dengan tujuan setor, teks saran diambil dari catatan
    tabel 58 jenis. Header X-Sumber-Saran berisi "rag" atau "tabel".
    """
    if penasihat is None:
        # Catatan tabel adalah data asli, bukan data tiruan, jadi tetap dipakai
        # walaupun IZINKAN_DATA_TIRUAN=false (misalnya saat kuota Gemini habis
        # ketika server mulai).
        sumber, hasil = SumberTeks.tabel, saran_dari_tabel(cari_jenis(permintaan.kode_jenis))
    else:
        dari_penasihat = penasihat.saran(permintaan)
        sumber, hasil = dari_penasihat.sumber_teks, dari_penasihat.saran
    response.headers["X-Sumber-Saran"] = sumber
    if pencatat is not None:
        # Teks kondisi tidak dicatat, hanya ada atau tidaknya.
        pencatat.catat_saran(hasil.kode_jenis, sumber, bool(permintaan.kondisi and permintaan.kondisi.strip()))
    return hasil
