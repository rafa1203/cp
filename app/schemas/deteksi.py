"""Skema POST /deteksi."""

from pydantic import BaseModel

from app.schemas.umum import KelasYolo, Kotak, Peluang


class ObjekTerdeteksi(BaseModel):
    kotak: Kotak
    kelas_yolo: KelasYolo
    confidence: Peluang


class HasilDeteksi(BaseModel):
    """Hasil YOLO. Kotak di bawah ambang YOLO sudah dibuang."""

    lebar_foto: int
    tinggi_foto: int
    objek: list[ObjekTerdeteksi]
