"""POST /pindai: gabungan /deteksi dan /identifikasi untuk semua objek."""

from typing import Annotated

from fastapi import APIRouter, Depends, File, UploadFile

from app.config import PengaturanDep
from app.foto import baca_foto
from app.routers.deteksi import DetektorDep
from app.routers.identifikasi import PengenalDep
from app.schemas.pindai import HasilPindai
from app.services import pindai as layanan_pindai
from app.services import tiruan
from app.services.pembatas_laju import batasi_inferensi
from app.services.statistik import PencatatDep

router = APIRouter(
    prefix="/pindai", tags=["pindai"], dependencies=[Depends(batasi_inferensi)]
)


@router.post("", summary="Pindai foto: deteksi lalu identifikasi setiap objek")
def pindai(
    foto: Annotated[UploadFile, File(description="Foto sampah, JPEG atau PNG.")],
    pengaturan: PengaturanDep,
    pengenal: PengenalDep,
    detektor: DetektorDep,
    pencatat: PencatatDep,
) -> HasilPindai:
    """Endpoint pertama yang dipanggil aplikasi.

    Setiap kotak YOLO dipotong dengan margin lalu dikenali pengenal jenis
    (YOLO11s-cls best.pt, atau OpenCLIP jika best.pt belum ada). Jika model YOLO
    SmartWaste belum ada atau tidak menemukan objek, pengenal dijalankan pada foto utuh.
    """
    gambar = baca_foto(foto)
    if pengenal is None:
        hasil = tiruan.pindai(gambar.width, gambar.height, pengaturan)
    else:
        deteksi_yolo = [] if detektor is None else detektor.deteksi(gambar, pengaturan.ambang_yolo)
        hasil = layanan_pindai.pindai(gambar, deteksi_yolo, pengenal, pengaturan)
    if pencatat is not None:
        for objek in hasil.objek:
            teratas = objek.identifikasi.saran[0]
            pencatat.catat_identifikasi(teratas.kode_jenis, objek.identifikasi.status)
    return hasil
