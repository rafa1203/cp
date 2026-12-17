"""Perubahan lokasi setor oleh admin.

Data asli EcoDrop (data/lokasi_ecodrop.csv) tidak pernah ditimpa. Perubahan
admin (lokasi baru, ubahan, dan penonaktifan) disimpan di tabel SQLite
terpisah, lalu diterapkan di atas data asli saat lokasi dimuat. Dengan cara
ini, perubahan bisa ditelusuri dan dikembalikan satu per satu, dan tanpa
perubahan hasil /rekomendasi tetap identik dengan MesinRekomendasi EcoDrop.
"""

import json
import logging
import re
import sqlite3
import threading
import time
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, field_validator

from app.config import ambil_pengaturan
from app.schemas.rekomendasi import AkurasiLokasi
from app.schemas.umum import JenisLokasi
from app.services.rekomendasi import BATAS_DKI, TitikLokasi

log = logging.getLogger(__name__)

KOTA_DKI = ("Jakarta Barat", "Jakarta Pusat", "Jakarta Selatan", "Jakarta Timur", "Jakarta Utara")
AWALAN_ID_BARU = "ADM"

_SKEMA = """
CREATE TABLE IF NOT EXISTS lokasi_ubahan (
    id TEXT PRIMARY KEY,
    data TEXT,
    aktif INTEGER NOT NULL DEFAULT 1,
    baru INTEGER NOT NULL DEFAULT 0,
    diubah REAL NOT NULL,
    oleh TEXT NOT NULL
);
"""

StatusLokasi = Literal["asli", "diubah", "baru", "nonaktif"]


class IsianLokasi(BaseModel):
    """Isian formulir lokasi di panel admin."""

    nama: str = Field(min_length=1, max_length=200)
    jenis_lokasi: JenisLokasi
    kota: Literal[KOTA_DKI]  # type: ignore[valid-type]
    kecamatan: str = Field(min_length=1, max_length=100)
    kelurahan: str | None = Field(default=None, max_length=100)
    alamat: str | None = Field(default=None, max_length=300)
    latitude: float = Field(ge=BATAS_DKI["lat_min"], le=BATAS_DKI["lat_max"])
    longitude: float = Field(ge=BATAS_DKI["lon_min"], le=BATAS_DKI["lon_max"])
    akurasi: AkurasiLokasi = AkurasiLokasi.tepat
    keterangan: str | None = Field(default=None, max_length=300)
    jam_buka: str | None = Field(default=None, max_length=100)

    @field_validator("*", mode="before")
    @classmethod
    def _rapikan(cls, nilai: object) -> object:
        # Isian kosong dari formulir berarti tidak diisi; koma desimal diterima.
        if isinstance(nilai, str):
            nilai = " ".join(nilai.split())
            return nilai or None
        return nilai

    @field_validator("latitude", "longitude", mode="before")
    @classmethod
    def _koma_desimal(cls, nilai: object) -> object:
        return nilai.replace(",", ".") if isinstance(nilai, str) else nilai

    def ke_titik(self, id_lokasi: str) -> TitikLokasi:
        return TitikLokasi(
            id=id_lokasi,
            jenis_lokasi=self.jenis_lokasi,
            nama=self.nama,
            alamat=self.alamat,
            kelurahan=self.kelurahan,
            kecamatan=self.kecamatan,
            kota=self.kota,
            lat=self.latitude,
            lon=self.longitude,
            akurasi=self.akurasi,
            keterangan=self.keterangan,
            jam_buka=self.jam_buka,
        )


@dataclass(frozen=True)
class Ubahan:
    id: str
    titik: TitikLokasi | None
    aktif: bool
    baru: bool
    diubah: float
    oleh: str


def _ke_json(titik: TitikLokasi) -> str:
    return json.dumps(asdict(titik), ensure_ascii=False)


def _dari_json(teks: str) -> TitikLokasi:
    data = json.loads(teks)
    data["jenis_lokasi"] = JenisLokasi(data["jenis_lokasi"])
    data["akurasi"] = AkurasiLokasi(data["akurasi"])
    return TitikLokasi(**data)


class PenyimpanLokasi:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._koneksi = sqlite3.connect(path, check_same_thread=False)
        self._kunci = threading.Lock()
        with self._kunci:
            self._koneksi.executescript(_SKEMA)

    def semua(self) -> dict[str, Ubahan]:
        with self._kunci:
            baris = self._koneksi.execute(
                "SELECT id, data, aktif, baru, diubah, oleh FROM lokasi_ubahan"
            ).fetchall()
        return {
            id_: Ubahan(id_, _dari_json(data) if data else None, bool(aktif), bool(baru), diubah, oleh)
            for id_, data, aktif, baru, diubah, oleh in baris
        }

    def simpan(self, titik: TitikLokasi, oleh: str, baru: bool = False) -> None:
        """Menyimpan isi lokasi; status aktif yang sudah ada dipertahankan."""
        with self._kunci, self._koneksi:
            self._koneksi.execute(
                "INSERT INTO lokasi_ubahan (id, data, aktif, baru, diubah, oleh) VALUES (?, ?, 1, ?, ?, ?) "
                "ON CONFLICT (id) DO UPDATE SET data = excluded.data, diubah = excluded.diubah, "
                "oleh = excluded.oleh",
                (titik.id, _ke_json(titik), int(baru), time.time(), oleh),
            )

    def atur_aktif(self, id_lokasi: str, aktif: bool, oleh: str) -> None:
        with self._kunci, self._koneksi:
            self._koneksi.execute(
                "INSERT INTO lokasi_ubahan (id, data, aktif, baru, diubah, oleh) VALUES (?, NULL, ?, 0, ?, ?) "
                "ON CONFLICT (id) DO UPDATE SET aktif = excluded.aktif, diubah = excluded.diubah, "
                "oleh = excluded.oleh",
                (id_lokasi, int(aktif), time.time(), oleh),
            )
            # Lokasi asli yang diaktifkan kembali tanpa ubahan isi tidak perlu dicatat lagi.
            self._koneksi.execute(
                "DELETE FROM lokasi_ubahan WHERE id = ? AND data IS NULL AND aktif = 1", (id_lokasi,)
            )

    def kembalikan(self, id_lokasi: str) -> None:
        """Menghapus semua perubahan admin untuk lokasi ini (lokasi baru ikut terhapus)."""
        with self._kunci, self._koneksi:
            self._koneksi.execute("DELETE FROM lokasi_ubahan WHERE id = ?", (id_lokasi,))

    def id_baru(self) -> str:
        with self._kunci:
            ada = [
                int(cocok.group(1))
                for (id_,) in self._koneksi.execute("SELECT id FROM lokasi_ubahan WHERE baru = 1")
                if (cocok := re.fullmatch(rf"{AWALAN_ID_BARU}(\d+)", id_))
            ]
        return f"{AWALAN_ID_BARU}{max(ada, default=0) + 1:04d}"


@lru_cache
def ambil_penyimpan_lokasi() -> PenyimpanLokasi | None:
    try:
        return PenyimpanLokasi(ambil_pengaturan().berkas_data_admin)
    except (OSError, sqlite3.Error) as galat:
        log.error("Perubahan lokasi oleh admin tidak bisa dibaca: %s", galat)
        return None


def terapkan_ubahan(
    dasar: dict[JenisLokasi, tuple[TitikLokasi, ...]], ubahan: dict[str, Ubahan]
) -> dict[JenisLokasi, tuple[TitikLokasi, ...]]:
    """Data asli ditambah perubahan admin; lokasi nonaktif dibuang."""
    if not ubahan:
        return dasar
    hasil: dict[JenisLokasi, list[TitikLokasi]] = {jenis: [] for jenis in JenisLokasi}
    for daftar in dasar.values():
        for titik in daftar:
            u = ubahan.get(titik.id)
            if u is None:
                hasil[titik.jenis_lokasi].append(titik)
            elif u.aktif:
                baru = u.titik or titik
                hasil[baru.jenis_lokasi].append(baru)
    for u in ubahan.values():
        if u.baru and u.aktif and u.titik is not None:
            hasil[u.titik.jenis_lokasi].append(u.titik)
    return {jenis: tuple(daftar) for jenis, daftar in hasil.items()}


@dataclass(frozen=True)
class BarisLokasi:
    titik: TitikLokasi
    status: StatusLokasi
    ubahan: Ubahan | None


def daftar_lokasi_admin(
    dasar: dict[JenisLokasi, tuple[TitikLokasi, ...]], ubahan: dict[str, Ubahan]
) -> list[BarisLokasi]:
    """Semua lokasi, termasuk yang nonaktif, beserta statusnya untuk tabel admin."""
    hasil: list[BarisLokasi] = []
    for daftar in dasar.values():
        for titik in daftar:
            u = ubahan.get(titik.id)
            if u is None:
                hasil.append(BarisLokasi(titik, "asli", None))
            else:
                status: StatusLokasi = "nonaktif" if not u.aktif else "diubah" if u.titik else "asli"
                hasil.append(BarisLokasi(u.titik or titik, status, u))
    for u in ubahan.values():
        if u.baru and u.titik is not None:
            hasil.append(BarisLokasi(u.titik, "baru" if u.aktif else "nonaktif", u))
    return hasil
