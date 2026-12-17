"""Skema GET /rekomendasi, GET /lokasi-terdekat, dan GET /label.

Kontraknya mengikuti REST API EcoDrop (laporan EcoDrop Subbab 3.5.1), termasuk
status ok, perlu_konfirmasi, tanpa_lokasi, dan tidak_ditemukan.
"""

from enum import StrEnum
from typing import Annotated, Self

from pydantic import BaseModel, Field, model_validator

from app.schemas.umum import JenisLokasi, KodeJenis, Label12, Peluang

Lintang = Annotated[float, Field(ge=-90, le=90)]
Bujur = Annotated[float, Field(ge=-180, le=180)]
Batas = Annotated[int, Field(ge=1, le=20, description="Jumlah lokasi per jenis lokasi.")]
Radius = Annotated[float, Field(gt=0, le=50, description="Batas jarak maksimum dalam km.")]


class ParameterRekomendasi(BaseModel):
    """Isi tepat satu dari kode_jenis atau label_12."""

    kode_jenis: KodeJenis | None = None
    label_12: Label12 | None = Field(
        default=None,
        description="Untuk kompatibilitas model 12 kelas. Tujuan diambil dari tujuan bawaan Tabel 4.3.",
    )
    lat: Lintang
    lon: Bujur
    batas: Batas = 5
    radius_km: Radius | None = None
    confidence: Peluang | None = Field(
        default=None,
        description="Peluang dari model pengenal. Di bawah ambang 0,6 dan belum dikonfirmasi, "
        "status menjadi perlu_konfirmasi dan lokasi belum ditampilkan.",
    )
    dikonfirmasi: bool = False

    @model_validator(mode="after")
    def periksa_satu_acuan(self) -> Self:
        if (self.kode_jenis is None) == (self.label_12 is None):
            raise ValueError("Isi tepat satu dari kode_jenis atau label_12.")
        return self


class ParameterLokasiTerdekat(BaseModel):
    jenis_lokasi: JenisLokasi
    lat: Lintang
    lon: Bujur
    batas: Batas = 5
    radius_km: Radius | None = None


class StatusRekomendasi(StrEnum):
    ok = "ok"
    # Confidence di bawah ambang dan belum dikonfirmasi pengguna.
    perlu_konfirmasi = "perlu_konfirmasi"
    # Jenis ini tidak punya lokasi setor; tampilkan arahan saja.
    tanpa_lokasi = "tanpa_lokasi"
    # Tidak ada lokasi dalam radius yang diminta.
    tidak_ditemukan = "tidak_ditemukan"


class AkurasiLokasi(StrEnum):
    tepat = "tepat"
    # Koordinat tidak persis; sarankan pengguna mencocokkan alamat.
    perkiraan = "perkiraan"


class Lokasi(BaseModel):
    id: str
    nama: str
    alamat: str | None = None
    kelurahan: str | None = None
    kecamatan: str
    kota: str
    lat: float
    lon: float
    akurasi: AkurasiLokasi
    keterangan: str | None = None
    jam_buka: str | None = None
    # Jarak garis lurus Haversine, bukan jarak rute.
    jarak_km: float = Field(ge=0)
    # Rute Google Maps dari posisi pengguna ke lokasi ini.
    tautan_maps: str


class KelompokLokasi(BaseModel):
    jenis_lokasi: JenisLokasi
    # Urut dari yang terdekat.
    lokasi: list[Lokasi]


class HasilRekomendasi(BaseModel):
    status: StatusRekomendasi
    kode_jenis: KodeJenis | None = None
    label_12: Label12 | None = None
    # Diambil secara deterministik dari tabel 58 jenis, bukan dari LLM.
    jenis_lokasi_tujuan: list[JenisLokasi]
    # Catatan penanganan dari tabel 58 jenis. Untuk jenis tanpa lokasi setor
    # (organik, tekstil, sebagian lainnya), inilah satu-satunya arahan.
    arahan: str | None = None
    # Penerimaan berbeda antarlokasi; minta pengguna bertanya dulu sebelum datang.
    perlu_dicek: bool = False
    # Terisi jika posisi pengguna di luar lima kota administrasi DKI Jakarta.
    peringatan: str | None = None
    hasil: list[KelompokLokasi]


class HasilLokasiTerdekat(BaseModel):
    status: StatusRekomendasi
    jenis_lokasi: JenisLokasi
    peringatan: str | None = None
    lokasi: list[Lokasi]


class Label(BaseModel):
    """Satu dari 12 label Garbage Classification yang diterima /rekomendasi."""

    label: Label12
    nama_indonesia: str
    jenis_lokasi_tujuan: list[JenisLokasi]
    arahan: str | None = None
    # Kandidat kode jenis 58 untuk label ini (pemetaan_label_12.csv).
    kandidat_kode: list[KodeJenis]
