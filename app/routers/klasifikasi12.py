"""POST /klasifikasi-12: MobileNetV2 12 kelas, khusus pengujian (Keputusan 3)."""

from typing import Annotated

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status

from app.config import PengaturanDep, pastikan_tiruan_diizinkan
from app.foto import baca_foto
from app.schemas.klasifikasi import HasilKlasifikasi12, PeluangLabel
from app.services import tiruan
from app.services.mobilenet import PengklasifikasiMobileNet, ambil_pengklasifikasi
from app.services.pembatas_laju import batasi_inferensi

router = APIRouter(
    prefix="/klasifikasi-12", tags=["pengujian"], dependencies=[Depends(batasi_inferensi)]
)

PengklasifikasiDep = Annotated[
    PengklasifikasiMobileNet | None, Depends(ambil_pengklasifikasi)
]


@router.post("", summary="Klasifikasi 12 kelas Garbage Classification")
def klasifikasi_12(
    foto: Annotated[UploadFile, File(description="Foto sampah, JPEG atau PNG.")],
    pengaturan: PengaturanDep,
    model: PengklasifikasiDep,
) -> HasilKlasifikasi12:
    """Tidak dipakai di alur utama aplikasi. Hanya untuk pembanding dan kompatibilitas."""
    gambar = baca_foto(foto)
    if model is None:
        if not pengaturan.mobilenet_aktif:
            raise HTTPException(
                status.HTTP_503_SERVICE_UNAVAILABLE,
                "MobileNetV2 dimatikan di server ini (MOBILENET_AKTIF=false).",
            )
        pastikan_tiruan_diizinkan(pengaturan, "MobileNetV2")
        return tiruan.klasifikasi_12()
    return HasilKlasifikasi12(
        prediksi=[
            PeluangLabel(label=label, peluang=round(peluang, 4))
            for label, peluang in model.klasifikasi(gambar)
        ]
    )
