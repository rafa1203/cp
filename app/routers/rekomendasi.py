"""GET /rekomendasi, GET /lokasi-terdekat, dan GET /label (modul Haversine EcoDrop)."""

from typing import Annotated

from fastapi import APIRouter, Query

from app.config import PengaturanDep
from app.schemas.rekomendasi import (
    HasilLokasiTerdekat,
    HasilRekomendasi,
    Label,
    ParameterLokasiTerdekat,
    ParameterRekomendasi,
)
from app.services import rekomendasi as layanan_rekomendasi
from app.services.statistik import PencatatDep

router = APIRouter(tags=["rekomendasi"])


@router.get("/rekomendasi", summary="Lokasi setor terdekat per jenis lokasi")
def rekomendasi(
    param: Annotated[ParameterRekomendasi, Query()],
    pengaturan: PengaturanDep,
    pencatat: PencatatDep,
) -> HasilRekomendasi:
    """Tujuan penyetoran diambil secara deterministik dari tabel 58 jenis.

    Jarak adalah garis lurus Haversine, bukan rute. Navigasi lewat tautan Google Maps.
    Kode jenis yang tidak ada di daftar 58 jenis menghasilkan 404.
    """
    hasil = layanan_rekomendasi.rekomendasi(param, pengaturan.ambang_openclip)
    if pencatat is not None:
        pencatat.catat_rekomendasi(hasil.kode_jenis or f"label:{hasil.label_12}", hasil.status)
    return hasil


@router.get("/lokasi-terdekat", summary="Lokasi terdekat untuk satu jenis lokasi")
def lokasi_terdekat(param: Annotated[ParameterLokasiTerdekat, Query()]) -> HasilLokasiTerdekat:
    """Pencarian langsung berdasarkan jenis lokasi, tanpa jenis sampah."""
    return layanan_rekomendasi.lokasi_terdekat(param)


@router.get("/label", summary="Daftar 12 label yang diterima /rekomendasi")
def daftar_label() -> list[Label]:
    """Label Garbage Classification untuk kompatibilitas model 12 kelas."""
    return layanan_rekomendasi.daftar_label()
