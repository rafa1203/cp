from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field


class StatusModul(StrEnum):
    asli = "asli"
    tiruan = "tiruan"
    # Model belum ada dan IZINKAN_DATA_TIRUAN=false: endpoint menjawab 503.
    # Untuk rag, /saran tetap menjawab dengan catatan tabel 58 jenis.
    nonaktif = "nonaktif"
    # Modul tidak dimuat karena perannya diambil modul lain yang aktif, misalnya
    # OpenCLIP saat PENGENAL_GABUNGAN=false dan best.pt tersedia.
    tidak_dipakai = "tidak_dipakai"


class StatusSemuaModul(BaseModel):
    # Pengenal jenis 58 untuk /identifikasi dan /pindai. Keduanya asli jika
    # peluangnya dirata-rata (PENGENAL_GABUNGAN=true, bawaan).
    yolo_klasifikasi: StatusModul
    openclip: StatusModul
    yolo: StatusModul
    mobilenet: StatusModul
    rag: StatusModul


class HasilKesehatan(BaseModel):
    status: Literal["ok"] = "ok"
    versi: str
    modul: StatusSemuaModul
    jumlah_jenis: int = Field(description="Jumlah jenis sampah di taksonomi (seharusnya 58).")
    jumlah_lokasi: int = Field(description="Jumlah lokasi setor di data EcoDrop.")
