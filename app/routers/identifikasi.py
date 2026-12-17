"""POST /identifikasi: menentukan jenis rinci dengan YOLO11s-cls (best.pt) atau OpenCLIP."""

from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, UploadFile

from app.config import PengaturanDep
from app.foto import baca_foto
from app.schemas.identifikasi import HasilIdentifikasi
from app.schemas.umum import KelasYolo
from app.services import identifikasi as layanan_identifikasi
from app.services import tiruan
from app.services.pembatas_laju import batasi_inferensi
from app.services.statistik import PencatatDep

router = APIRouter(
    prefix="/identifikasi", tags=["identifikasi"], dependencies=[Depends(batasi_inferensi)]
)

PengenalDep = Annotated[
    layanan_identifikasi.PengenalJenis | None,
    Depends(layanan_identifikasi.ambil_pengenal_jenis),
]


@router.post("", summary="Identifikasi jenis sampah dari potongan foto")
def identifikasi(
    potongan: Annotated[UploadFile, File(description="Potongan foto berisi satu objek.")],
    pengaturan: PengaturanDep,
    pengenal: PengenalDep,
    pencatat: PencatatDep,
    kelas_yolo: Annotated[
        KelasYolo | None,
        Form(description="Kelas YOLO untuk mempersempit kandidat. Kosongkan untuk mencari di seluruh 58 jenis."),
    ] = None,
) -> HasilIdentifikasi:
    """Mengembalikan tiga saran jenis 58 beserta peluangnya.

    Status perlu_konfirmasi jika peluang teratas di bawah ambang (0,6).
    """
    gambar = baca_foto(potongan)
    if pengenal is None:
        hasil = tiruan.identifikasi(kelas_yolo, None, pengaturan)
    else:
        hasil = layanan_identifikasi.identifikasi(gambar, kelas_yolo, None, pengenal, pengaturan)
    if pencatat is not None:
        pencatat.catat_identifikasi(hasil.saran[0].kode_jenis, hasil.status)
    return hasil
