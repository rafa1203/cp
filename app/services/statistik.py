"""Statistik pemakaian untuk panel admin, disimpan di SQLite.

Yang dicatat hanya endpoint, kode status, waktu respons, kode jenis, dan
status hasil. Foto, teks kondisi, koordinat, dan alamat klien tidak dicatat,
sesuai aturan bahwa data pengguna tidak disimpan di server.

Kegagalan menulis statistik tidak boleh menggagalkan permintaan pengguna,
jadi setiap galat SQLite hanya dicatat di log.
"""

import logging
import sqlite3
import threading
import time
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Annotated

import anyio.to_thread
from fastapi import Depends

from app.config import ambil_pengaturan

log = logging.getLogger(__name__)

# Endpoint aplikasi yang waktu responsnya dicatat.
ENDPOINT_DICATAT = frozenset(
    {"/pindai", "/deteksi", "/identifikasi", "/saran", "/daur-ulang/tanya", "/rekomendasi", "/klasifikasi-12", "/jenis"}
)

_SKEMA = """
CREATE TABLE IF NOT EXISTS peristiwa (
    id INTEGER PRIMARY KEY,
    waktu REAL NOT NULL,
    jenis TEXT NOT NULL,
    endpoint TEXT,
    kode_status INTEGER,
    durasi_ms REAL,
    kode_jenis TEXT,
    status TEXT,
    sumber TEXT,
    ada_kondisi INTEGER
);
CREATE INDEX IF NOT EXISTS peristiwa_waktu ON peristiwa (waktu);
"""


@dataclass
class RingkasanEndpoint:
    endpoint: str
    jumlah: int
    gagal: int
    rata_ms: float
    maks_ms: float


@dataclass
class RingkasanStatistik:
    sejak: float
    jumlah_permintaan: int = 0
    jumlah_objek: int = 0
    status_identifikasi: dict[str, int] = field(default_factory=dict)
    jenis_teratas: list[tuple[str, int]] = field(default_factory=list)
    saran_per_sumber: dict[str, int] = field(default_factory=dict)
    saran_berkondisi: int = 0
    rekomendasi_per_status: dict[str, int] = field(default_factory=dict)
    per_endpoint: list[RingkasanEndpoint] = field(default_factory=list)
    per_hari: list[tuple[str, int]] = field(default_factory=list)


class PencatatStatistik:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._koneksi = sqlite3.connect(path, check_same_thread=False)
        self._kunci = threading.Lock()
        with self._kunci:
            self._koneksi.executescript(_SKEMA)

    def _tulis(self, **kolom: object) -> None:
        nama = ", ".join(kolom)
        tanda = ", ".join("?" * len(kolom))
        try:
            with self._kunci, self._koneksi:
                self._koneksi.execute(
                    f"INSERT INTO peristiwa (waktu, {nama}) VALUES (?, {tanda})",
                    (time.time(), *kolom.values()),
                )
        except sqlite3.Error as galat:
            log.warning("Statistik tidak tercatat: %s", galat)

    def catat_permintaan(self, endpoint: str, kode_status: int, durasi_ms: float) -> None:
        self._tulis(jenis="permintaan", endpoint=endpoint, kode_status=kode_status, durasi_ms=durasi_ms)

    def catat_identifikasi(self, kode_jenis: str, status: str) -> None:
        """Satu objek yang dikenali: jenis teratas dan statusnya (terpilih atau perlu_konfirmasi)."""
        self._tulis(jenis="identifikasi", kode_jenis=kode_jenis, status=status)

    def catat_saran(self, kode_jenis: str, sumber: str, ada_kondisi: bool) -> None:
        """Satu saran: asal teksnya (rag atau tabel) dan apakah ada kondisi, tanpa teks kondisinya."""
        self._tulis(jenis="saran", kode_jenis=kode_jenis, sumber=sumber, ada_kondisi=int(ada_kondisi))

    def catat_rekomendasi(self, kode_jenis: str, status: str) -> None:
        self._tulis(jenis="rekomendasi", kode_jenis=kode_jenis, status=status)

    def ringkasan(self, sejak: float) -> RingkasanStatistik:
        hasil = RingkasanStatistik(sejak=sejak)
        with self._kunci:
            q = self._koneksi.execute

            def per_kolom(kolom: str, jenis: str) -> dict[str, int]:
                baris = q(
                    f"SELECT {kolom}, COUNT(*) FROM peristiwa WHERE jenis = ? AND waktu >= ? "
                    f"GROUP BY {kolom} ORDER BY COUNT(*) DESC",
                    (jenis, sejak),
                )
                return {str(nilai): jumlah for nilai, jumlah in baris}

            hasil.jumlah_permintaan = q(
                "SELECT COUNT(*) FROM peristiwa WHERE jenis = 'permintaan' AND waktu >= ?", (sejak,)
            ).fetchone()[0]
            hasil.status_identifikasi = per_kolom("status", "identifikasi")
            hasil.jumlah_objek = sum(hasil.status_identifikasi.values())
            hasil.jenis_teratas = list(per_kolom("kode_jenis", "identifikasi").items())[:10]
            hasil.saran_per_sumber = per_kolom("sumber", "saran")
            hasil.saran_berkondisi = q(
                "SELECT COUNT(*) FROM peristiwa WHERE jenis = 'saran' AND ada_kondisi = 1 AND waktu >= ?",
                (sejak,),
            ).fetchone()[0]
            hasil.rekomendasi_per_status = per_kolom("status", "rekomendasi")
            hasil.per_endpoint = [
                RingkasanEndpoint(endpoint, jumlah, gagal or 0, rata or 0.0, maks or 0.0)
                for endpoint, jumlah, gagal, rata, maks in q(
                    "SELECT endpoint, COUNT(*), SUM(kode_status >= 400), AVG(durasi_ms), MAX(durasi_ms) "
                    "FROM peristiwa WHERE jenis = 'permintaan' AND waktu >= ? "
                    "GROUP BY endpoint ORDER BY COUNT(*) DESC",
                    (sejak,),
                )
            ]
            # Tanggal menurut waktu lokal server (WIB di laptop tim).
            hasil.per_hari = [
                (hari, jumlah)
                for hari, jumlah in q(
                    "SELECT date(waktu, 'unixepoch', 'localtime') AS hari, COUNT(*) FROM peristiwa "
                    "WHERE jenis = 'permintaan' AND endpoint = '/pindai' AND waktu >= ? "
                    "GROUP BY hari ORDER BY hari",
                    (sejak,),
                )
            ]
        return hasil

    def hapus_semua(self) -> None:
        with self._kunci, self._koneksi:
            self._koneksi.execute("DELETE FROM peristiwa")


@lru_cache
def ambil_pencatat() -> PencatatStatistik | None:
    """Pencatat bersama; None jika STATISTIK_AKTIF=false atau basis datanya tidak bisa dibuka."""
    pengaturan = ambil_pengaturan()
    if not pengaturan.statistik_aktif:
        return None
    try:
        return PencatatStatistik(pengaturan.berkas_data_admin)
    except (OSError, sqlite3.Error) as galat:
        log.error("Statistik tidak aktif: %s", galat)
        return None


PencatatDep = Annotated[PencatatStatistik | None, Depends(ambil_pencatat)]


class MiddlewareStatistik:
    """Middleware ASGI yang mencatat waktu respons endpoint di ENDPOINT_DICATAT.

    Pencatat diambil lewat dependency_overrides aplikasi, agar tes bisa
    menggantinya seperti dependensi lain.
    """

    def __init__(self, app) -> None:
        self.app = app

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http" or scope["path"] not in ENDPOINT_DICATAT:
            await self.app(scope, receive, send)
            return
        mulai = time.perf_counter()
        kode_status = 500

        async def kirim(pesan) -> None:
            nonlocal kode_status
            if pesan["type"] == "http.response.start":
                kode_status = pesan["status"]
            await send(pesan)

        try:
            await self.app(scope, receive, kirim)
        finally:
            aplikasi = scope.get("app")
            penyedia = getattr(aplikasi, "dependency_overrides", {}).get(ambil_pencatat, ambil_pencatat)
            pencatat = penyedia()
            if pencatat is not None:
                durasi_ms = (time.perf_counter() - mulai) * 1000
                await anyio.to_thread.run_sync(
                    pencatat.catat_permintaan, scope["path"], kode_status, durasi_ms
                )
