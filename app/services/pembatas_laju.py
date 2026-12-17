"""Pembatasan jumlah permintaan per alamat klien dengan jendela geser 60 detik.

Penghitung disimpan di memori proses. Artinya batas berlaku per proses dan
kembali nol saat server dimulai ulang. Ini cukup untuk satu kontainer dengan
satu worker, seperti di Dockerfile.

Alamat klien diambil dari request.client. Di belakang proxy platform, uvicorn
mengisinya dari X-Forwarded-For hanya jika proxy itu tercantum di
FORWARDED_ALLOW_IPS (lihat Dockerfile).
"""

import math
import threading
import time
from collections import deque
from collections.abc import Callable
from functools import lru_cache
from typing import Annotated

from fastapi import Depends, HTTPException, Request, status

from app.config import ambil_pengaturan

JENDELA_DETIK = 60.0

# Jika jumlah alamat yang tercatat mencapai angka ini, catatan alamat yang
# sudah tidak aktif dibersihkan agar memori tidak terus bertambah.
_BATAS_ALAMAT_TERCATAT = 10_000


class PembatasLaju:
    """Mengizinkan paling banyak `batas` permintaan per klien dalam satu jendela."""

    def __init__(
        self,
        batas: int,
        jendela_detik: float = JENDELA_DETIK,
        jam: Callable[[], float] = time.monotonic,
    ) -> None:
        self.batas = batas
        self.jendela_detik = jendela_detik
        self._jam = jam
        self._catatan: dict[str, deque[float]] = {}
        self._kunci = threading.Lock()

    def catat(self, klien: str) -> float | None:
        """Mencatat satu permintaan dari klien.

        Mengembalikan None jika permintaan diizinkan. Jika batas sudah tercapai,
        mengembalikan lama tunggu dalam detik. Permintaan yang ditolak tidak
        ikut dihitung. Batas 0 atau kurang berarti tanpa batas.
        """
        if self.batas <= 0:
            return None
        sekarang = self._jam()
        awal_jendela = sekarang - self.jendela_detik
        with self._kunci:
            if len(self._catatan) >= _BATAS_ALAMAT_TERCATAT:
                self._catatan = {
                    alamat: waktu
                    for alamat, waktu in self._catatan.items()
                    if waktu and waktu[-1] > awal_jendela
                }
            waktu = self._catatan.setdefault(klien, deque())
            while waktu and waktu[0] <= awal_jendela:
                waktu.popleft()
            if len(waktu) >= self.batas:
                return waktu[0] - awal_jendela
            waktu.append(sekarang)
            return None


@lru_cache
def ambil_pembatas_umum() -> PembatasLaju:
    return PembatasLaju(ambil_pengaturan().batas_permintaan_per_menit)


@lru_cache
def ambil_pembatas_inferensi() -> PembatasLaju:
    return PembatasLaju(ambil_pengaturan().batas_inferensi_per_menit)


def _periksa(pembatas: PembatasLaju, request: Request) -> None:
    alamat = request.client.host if request.client else "tanpa-alamat"
    tunggu = pembatas.catat(alamat)
    if tunggu is not None:
        detik = max(1, math.ceil(tunggu))
        raise HTTPException(
            status.HTTP_429_TOO_MANY_REQUESTS,
            f"Terlalu banyak permintaan. Coba lagi dalam {detik} detik.",
            headers={"Retry-After": str(detik)},
        )


def batasi_umum(
    request: Request, pembatas: Annotated[PembatasLaju, Depends(ambil_pembatas_umum)]
) -> None:
    """Batas untuk semua endpoint."""
    _periksa(pembatas, request)


def batasi_inferensi(
    request: Request, pembatas: Annotated[PembatasLaju, Depends(ambil_pembatas_inferensi)]
) -> None:
    """Batas tambahan untuk endpoint yang menjalankan model atau memanggil Gemini."""
    _periksa(pembatas, request)
