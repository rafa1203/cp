"""Identifikasi jenis rinci dari satu potongan foto (Keputusan 2 dan 6)."""

import logging
from collections.abc import Collection, Sequence
from functools import lru_cache
from typing import Protocol

from PIL import Image

from app.config import Pengaturan, ambil_pengaturan
from app.schemas.identifikasi import HasilIdentifikasi
from app.schemas.umum import KelasYolo
from app.services import openclip, yolo_jenis
from app.services.taksonomi import (
    JUMLAH_JENIS,
    kandidat_perlu_dibatasi,
    kandidat_yolo,
    saran_jenis,
    tentukan_status,
)

log = logging.getLogger(__name__)


class PengenalJenis(Protocol):
    """Model yang menebak jenis 58 dari foto: YOLO11s-cls, OpenCLIP, atau gabungannya."""

    def kenali(
        self, gambar: Image.Image, kandidat: Collection[str] | None = None, jumlah: int = 3
    ) -> list[tuple[str, float]]: ...


class PengenalGabungan:
    """Rata-rata berbobot peluang beberapa pengenal jenis, misalnya YOLO11s-cls dan OpenCLIP.

    best.pt sangat yakin pada foto yang mirip data latihnya, tetapi bisa salah
    dengan yakin pada foto yang berbeda (misalnya sampah di tangan atau di atas
    kain bermotif). Dengan rata-rata, tebakan yang hanya diyakini satu model
    turun di bawah ambang 0,6, sehingga pengguna diminta memilih.
    """

    def __init__(self, *anggota: PengenalJenis, bobot: Sequence[float] | None = None) -> None:
        """[bobot] per anggota, dinormalkan agar berjumlah 1; bawaan sama rata."""
        self.anggota = anggota
        mentah = list(bobot) if bobot is not None else [1.0] * len(anggota)
        if len(mentah) != len(anggota) or sum(mentah) <= 0:
            raise ValueError("Bobot harus satu per anggota dan berjumlah positif.")
        self.bobot = tuple(b / sum(mentah) for b in mentah)

    def kenali(
        self, gambar: Image.Image, kandidat: Collection[str] | None = None, jumlah: int = 3
    ) -> list[tuple[str, float]]:
        total: dict[str, float] = {}
        for pengenal, bobot in zip(self.anggota, self.bobot, strict=True):
            for kode, peluang in pengenal.kenali(gambar, kandidat, jumlah=JUMLAH_JENIS):
                total[kode] = total.get(kode, 0.0) + peluang * bobot
        urutan = sorted(total.items(), key=lambda pasangan: -pasangan[1])
        return urutan[:jumlah]


def anggota_pengenal(pengenal: PengenalJenis | None) -> tuple[PengenalJenis, ...]:
    """Pengenal tunggal yang menyusun [pengenal]; kosong jika None (data tiruan)."""
    if pengenal is None:
        return ()
    if isinstance(pengenal, PengenalGabungan):
        return pengenal.anggota
    return (pengenal,)


@lru_cache
def ambil_pengenal_jenis() -> PengenalJenis | None:
    """Pengenal jenis bersama, dimuat sekali saat server mulai.

    - best.pt dan OpenCLIP ada, PENGENAL_GABUNGAN=true (bawaan): rata-rata keduanya.
    - Hanya best.pt yang ada, atau PENGENAL_GABUNGAN=false: YOLO11s-cls saja.
    - best.pt belum ada: OpenCLIP.
    None berarti /identifikasi dan /pindai memakai data tiruan.
    """
    pengaturan = ambil_pengaturan()
    yolo = yolo_jenis.muat_pengenal(pengaturan.direktori_model)
    if yolo is None:
        log.warning(
            "%s tidak ditemukan di %s; pengenal jenis memakai OpenCLIP.",
            yolo_jenis.BERKAS_MODEL,
            pengaturan.direktori_model,
        )
        return openclip.ambil_pengenal()
    if pengaturan.pengenal_gabungan:
        # OpenCLIP di sini pelengkap, jadi ketiadaannya tidak menghentikan server.
        pembanding = openclip.muat_pengenal(pengaturan.direktori_model)
        if pembanding is not None:
            log.info(
                "Pengenal jenis: rata-rata berbobot YOLO11s-cls (%s, bobot %.2f) dan OpenCLIP %s.",
                yolo_jenis.BERKAS_MODEL,
                pengaturan.bobot_best_pt,
                pengaturan.openclip_varian,
            )
            return PengenalGabungan(
                yolo,
                pembanding,
                bobot=(pengaturan.bobot_best_pt, 1 - pengaturan.bobot_best_pt),
            )
        log.warning("Model OpenCLIP tidak ditemukan; pengenal jenis memakai YOLO11s-cls saja.")
    log.info("Pengenal jenis: YOLO11s-cls (%s).", yolo_jenis.BERKAS_MODEL)
    return yolo


def identifikasi(
    gambar: Image.Image,
    kelas_yolo: KelasYolo | None,
    confidence_yolo: float | None,
    pengenal: PengenalJenis,
    pengaturan: Pengaturan,
) -> HasilIdentifikasi:
    """Tiga saran jenis 58 dari pengenal jenis.

    Kelas YOLO hanya mempersempit kandidat. Kelas residu, confidence YOLO rendah,
    atau tanpa kelas berarti pengenal mencari di seluruh 58 jenis.
    """
    dibatasi = kandidat_perlu_dibatasi(
        kelas_yolo, confidence_yolo, pengaturan.ambang_penyaringan_kandidat
    )
    kandidat = kandidat_yolo(kelas_yolo) if dibatasi and kelas_yolo is not None else None
    teratas = pengenal.kenali(gambar, kandidat)
    return HasilIdentifikasi(
        saran=[saran_jenis(kode, peluang) for kode, peluang in teratas],
        status=tentukan_status(teratas[0][1], pengaturan.ambang_openclip),
        kandidat_dibatasi=dibatasi,
    )
