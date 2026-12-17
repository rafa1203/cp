"""Rekomendasi lokasi setor terdekat (modul Haversine EcoDrop).

Tujuan penyetoran diambil dari tabel 58 jenis secara deterministik (Keputusan 5),
lalu lokasi dengan jenis tersebut diurutkan menurut jarak garis lurus Haversine.
Perilakunya mengikuti MesinRekomendasi pada proyek EcoDrop.
"""

import csv
import heapq
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from app.config import ambil_pengaturan
from app.schemas.rekomendasi import (
    AkurasiLokasi,
    HasilLokasiTerdekat,
    HasilRekomendasi,
    KelompokLokasi,
    Label,
    Lokasi,
    ParameterLokasiTerdekat,
    ParameterRekomendasi,
    StatusRekomendasi,
)
from app.schemas.umum import JenisLokasi
from app.services.jarak import haversine_km, tautan_rute_google_maps
from app.services.taksonomi import TUJUAN_BAWAAN_LABEL_12, ambil_pemetaan_label_12, cari_jenis

# Kotak batas lima kota administrasi DKI Jakarta tanpa Kepulauan Seribu (sama dengan EcoDrop).
BATAS_DKI = {"lat_min": -6.40, "lat_max": -6.05, "lon_min": 106.65, "lon_max": 107.00}
PERINGATAN_LUAR_DKI = (
    "Lokasi Anda di luar cakupan data. Data lokasi hanya mencakup lima kota "
    "administrasi DKI Jakarta, tanpa Kepulauan Seribu."
)


@dataclass(frozen=True)
class TitikLokasi:
    id: str
    jenis_lokasi: JenisLokasi
    nama: str
    alamat: str | None
    kelurahan: str | None
    kecamatan: str
    kota: str
    lat: float
    lon: float
    akurasi: AkurasiLokasi
    keterangan: str | None
    jam_buka: str | None


def muat_lokasi(path: Path) -> dict[JenisLokasi, tuple[TitikLokasi, ...]]:
    """Membaca data lokasi dan mengelompokkannya per jenis lokasi."""
    per_jenis: dict[JenisLokasi, list[TitikLokasi]] = {jenis: [] for jenis in JenisLokasi}
    with path.open(encoding="utf-8-sig", newline="") as berkas:
        for nomor, baris in enumerate(csv.DictReader(berkas), start=2):
            try:
                titik = TitikLokasi(
                    id=baris["id"],
                    jenis_lokasi=JenisLokasi(baris["jenis_lokasi"]),
                    nama=baris["nama"],
                    alamat=baris["alamat"] or None,
                    kelurahan=baris["kelurahan"] or None,
                    kecamatan=baris["kecamatan"],
                    kota=baris["kota"],
                    lat=float(baris["latitude"]),
                    lon=float(baris["longitude"]),
                    akurasi=AkurasiLokasi(baris["akurasi"]),
                    keterangan=baris["keterangan"] or None,
                    jam_buka=baris["jam_buka"] or None,
                )
            except ValueError as galat:
                raise ValueError(f"{path.name} baris {nomor}: {galat}") from galat
            per_jenis[titik.jenis_lokasi].append(titik)
    return {jenis: tuple(daftar) for jenis, daftar in per_jenis.items()}


@lru_cache
def ambil_lokasi_asli() -> dict[JenisLokasi, tuple[TitikLokasi, ...]]:
    """Data lokasi EcoDrop apa adanya, tanpa perubahan admin."""
    return muat_lokasi(ambil_pengaturan().direktori_data / "lokasi_ecodrop.csv")


@lru_cache
def ambil_lokasi() -> dict[JenisLokasi, tuple[TitikLokasi, ...]]:
    """Lokasi yang dipakai /rekomendasi: data asli ditambah perubahan admin.

    Panel admin memanggil ambil_lokasi.cache_clear() setelah mengubah lokasi.
    """
    # Diimpor di sini karena lokasi_admin memakai TitikLokasi dari modul ini.
    from app.services.lokasi_admin import ambil_penyimpan_lokasi, terapkan_ubahan

    penyimpan = ambil_penyimpan_lokasi()
    dasar = ambil_lokasi_asli()
    return dasar if penyimpan is None else terapkan_ubahan(dasar, penyimpan.semua())


def di_dki(lat: float, lon: float) -> bool:
    b = BATAS_DKI
    return b["lat_min"] <= lat <= b["lat_max"] and b["lon_min"] <= lon <= b["lon_max"]


def cari_terdekat(
    lat: float,
    lon: float,
    jenis_lokasi: JenisLokasi,
    batas: int,
    radius_km: float | None = None,
) -> list[Lokasi]:
    """Lokasi terdekat dari (lat, lon) untuk satu jenis lokasi, urut dari yang terdekat.

    Jika radius_km diisi, lokasi yang lebih jauh dari radius tidak diikutkan.
    """
    berjarak = ((haversine_km(lat, lon, t.lat, t.lon), t) for t in ambil_lokasi()[jenis_lokasi])
    if radius_km is not None:
        berjarak = ((jarak, t) for jarak, t in berjarak if jarak <= radius_km)
    terdekat = heapq.nsmallest(batas, berjarak, key=lambda pasangan: pasangan[0])
    return [
        Lokasi(
            id=t.id,
            nama=t.nama,
            alamat=t.alamat,
            kelurahan=t.kelurahan,
            kecamatan=t.kecamatan,
            kota=t.kota,
            lat=t.lat,
            lon=t.lon,
            akurasi=t.akurasi,
            keterangan=t.keterangan,
            jam_buka=t.jam_buka,
            jarak_km=round(jarak, 2),
            tautan_maps=tautan_rute_google_maps(lat, lon, t.lat, t.lon),
        )
        for jarak, t in terdekat
    ]


def rekomendasi(param: ParameterRekomendasi, ambang_confidence: float) -> HasilRekomendasi:
    """Rekomendasi lokasi setor dengan status seperti REST API EcoDrop.

    Urutan pemeriksaan: confidence di bawah ambang dan belum dikonfirmasi
    (perlu_konfirmasi), jenis tanpa lokasi (tanpa_lokasi), lalu pencarian lokasi
    (ok, atau tidak_ditemukan jika radius terlalu sempit).
    """
    if param.kode_jenis is not None:
        jenis = cari_jenis(param.kode_jenis)
        tujuan, arahan, perlu_dicek = jenis.jenis_lokasi, jenis.catatan, jenis.perlu_dicek
    else:
        # Validator ParameterRekomendasi menjamin label_12 terisi di cabang ini.
        assert param.label_12 is not None
        bawaan = TUJUAN_BAWAAN_LABEL_12[param.label_12]
        tujuan, arahan, perlu_dicek = bawaan.jenis_lokasi, bawaan.arahan, False

    def hasil_dengan(status: StatusRekomendasi, hasil: list[KelompokLokasi]) -> HasilRekomendasi:
        return HasilRekomendasi(
            status=status,
            kode_jenis=param.kode_jenis,
            label_12=param.label_12,
            jenis_lokasi_tujuan=list(tujuan),
            arahan=arahan,
            perlu_dicek=perlu_dicek,
            peringatan=None if di_dki(param.lat, param.lon) else PERINGATAN_LUAR_DKI,
            hasil=hasil,
        )

    kurang_yakin = param.confidence is not None and param.confidence < ambang_confidence
    if kurang_yakin and not param.dikonfirmasi:
        return hasil_dengan(StatusRekomendasi.perlu_konfirmasi, [])
    if not tujuan:
        return hasil_dengan(StatusRekomendasi.tanpa_lokasi, [])
    hasil = [
        KelompokLokasi(
            jenis_lokasi=jenis_lokasi,
            lokasi=cari_terdekat(
                param.lat, param.lon, jenis_lokasi, param.batas, param.radius_km
            ),
        )
        for jenis_lokasi in tujuan
    ]
    ada_lokasi = any(kelompok.lokasi for kelompok in hasil)
    return hasil_dengan(
        StatusRekomendasi.ok if ada_lokasi else StatusRekomendasi.tidak_ditemukan, hasil
    )


def lokasi_terdekat(param: ParameterLokasiTerdekat) -> HasilLokasiTerdekat:
    """Pencarian langsung per jenis lokasi (GET /lokasi-terdekat EcoDrop)."""
    lokasi = cari_terdekat(param.lat, param.lon, param.jenis_lokasi, param.batas, param.radius_km)
    return HasilLokasiTerdekat(
        status=StatusRekomendasi.ok if lokasi else StatusRekomendasi.tidak_ditemukan,
        jenis_lokasi=param.jenis_lokasi,
        peringatan=None if di_dki(param.lat, param.lon) else PERINGATAN_LUAR_DKI,
        lokasi=lokasi,
    )


def daftar_label() -> list[Label]:
    """12 label Garbage Classification beserta tujuan bawaan dan kandidat kode jenisnya."""
    pemetaan = ambil_pemetaan_label_12()
    return [
        Label(
            label=label,
            nama_indonesia=bawaan.nama_indonesia,
            jenis_lokasi_tujuan=list(bawaan.jenis_lokasi),
            arahan=bawaan.arahan,
            kandidat_kode=list(pemetaan[label]),
        )
        for label, bawaan in TUJUAN_BAWAAN_LABEL_12.items()
    ]
