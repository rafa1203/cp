"""POST /deteksi: melokalisasi objek sampah dengan YOLO (SmartWaste AI)."""

from typing import Annotated

from fastapi import APIRouter, Depends, File, UploadFile

from app.config import PengaturanDep, pastikan_tiruan_diizinkan
from app.foto import baca_foto
from app.schemas.deteksi import HasilDeteksi
from app.services import tiruan
from app.services.pembatas_laju import batasi_inferensi
from app.services.yolo import DetektorYolo, ambil_detektor

router = APIRouter(
    prefix="/deteksi", tags=["deteksi"], dependencies=[Depends(batasi_inferensi)]
)

DetektorDep = Annotated[DetektorYolo | None, Depends(ambil_detektor)]


@router.post("", summary="Deteksi objek sampah pada foto")
def deteksi(
    foto: Annotated[UploadFile, File(description="Foto sampah, JPEG atau PNG.")],
    pengaturan: PengaturanDep,
    detektor: DetektorDep,
) -> HasilDeteksi:
    """Mengembalikan kotak pembatas, kelas YOLO, dan confidence setiap objek.

    YOLO hanya melokalisasi. Jenis rinci ditentukan oleh /identifikasi.
    """
    gambar = baca_foto(foto)
    if detektor is None:
        pastikan_tiruan_diizinkan(pengaturan, "YOLO")
        return tiruan.deteksi(gambar.width, gambar.height, pengaturan)
    return HasilDeteksi(
        lebar_foto=gambar.width,
        tinggi_foto=gambar.height,
        objek=detektor.deteksi(gambar, pengaturan.ambang_yolo),
    )
