"""Skema POST /pindai."""

from enum import StrEnum

from pydantic import BaseModel

from app.schemas.identifikasi import HasilIdentifikasi
from app.schemas.umum import KelasYolo, Kotak, Peluang


class SumberKotak(StrEnum):
    # Kotak berasal dari deteksi YOLO.
    yolo = "yolo"
    # YOLO tidak menemukan objek, sehingga OpenCLIP dijalankan pada foto utuh.
    foto_utuh = "foto_utuh"


class ObjekPindai(BaseModel):
    kotak: Kotak
    sumber_kotak: SumberKotak
    # Kosong jika sumber_kotak adalah foto_utuh.
    kelas_yolo: KelasYolo | None = None
    confidence_yolo: Peluang | None = None
    identifikasi: HasilIdentifikasi


class HasilPindai(BaseModel):
    lebar_foto: int
    tinggi_foto: int
    objek: list[ObjekPindai]
