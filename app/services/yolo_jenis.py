"""Klasifikasi 58 jenis sampah dengan YOLO11s-cls (ONNX Runtime).

Model hasil pelatihan (best.pt, Ultralytics) diekspor sekali ke
models/yolo_jenis.onnx dengan scripts/ekspor_yolo_jenis.py, sehingga server
tidak membutuhkan PyTorch maupun Ultralytics. Nama kelasnya, yang tersimpan di
metadata ONNX, langsung berupa kode jenis EcoDrop (AN01, B301, dan seterusnya).

Antarmukanya sama dengan PengenalOpenClip (metode kenali), sehingga alur
/identifikasi dan /pindai, penyaringan kandidat YOLO, ambang 0,6, dan
rekomendasi lokasi tidak berubah.
"""

import ast
import logging
from collections.abc import Callable, Collection
from pathlib import Path

import numpy as np
from PIL import Image

from app.services.sesi_onnx import buat_sesi
from app.services.taksonomi import ambil_jenis

BERKAS_MODEL = "yolo_jenis.onnx"
UKURAN_MASUKAN = 224

log = logging.getLogger(__name__)


class KelasModelTidakCocok(ValueError):
    """Nama kelas model tidak cocok dengan data/jenis_sampah.csv."""


def praproses(gambar: Image.Image, ukuran: int = UKURAN_MASUKAN) -> np.ndarray:
    """Sama dengan classify_transforms Ultralytics untuk masukan PIL.

    Sisi terpendek diubah menjadi `ukuran` dengan bilinear (Pillow, berantialias,
    seperti torchvision Resize pada gambar PIL), lalu dipotong di tengah,
    diskalakan ke 0-1 tanpa normalisasi rata-rata (DEFAULT_MEAN 0, DEFAULT_STD 1),
    dan disusun NCHW.
    """
    gambar = gambar.convert("RGB")
    lebar, tinggi = gambar.size
    # Rumus ukuran baru sama dengan torchvision: sisi panjang dibulatkan ke bawah.
    if lebar <= tinggi:
        baru = (ukuran, int(ukuran * tinggi / lebar))
    else:
        baru = (int(ukuran * lebar / tinggi), ukuran)
    if baru != (lebar, tinggi):
        gambar = gambar.resize(baru, Image.Resampling.BILINEAR)
    kiri = int(round((baru[0] - ukuran) / 2.0))
    atas = int(round((baru[1] - ukuran) / 2.0))
    gambar = gambar.crop((kiri, atas, kiri + ukuran, atas + ukuran))
    larik = np.asarray(gambar, dtype=np.float32) / 255.0
    return np.ascontiguousarray(larik.transpose(2, 0, 1)[np.newaxis])


class PengenalYoloJenis:
    def __init__(
        self, prediksi_peluang: Callable[[Image.Image], np.ndarray], kode: tuple[str, ...]
    ) -> None:
        # prediksi_peluang mengembalikan peluang softmax berbentuk (jumlah kelas,)
        # dengan urutan yang sama dengan `kode`.
        self._prediksi_peluang = prediksi_peluang
        self.kode = kode
        self._posisi = {k: i for i, k in enumerate(kode)}

    def kenali(
        self, gambar: Image.Image, kandidat: Collection[str] | None = None, jumlah: int = 3
    ) -> list[tuple[str, float]]:
        """Jenis dengan peluang tertinggi beserta peluangnya, urut menurun.

        Jika kandidat diberikan (dari kelas YOLO SmartWaste), peluang dinormalkan
        ulang di antara kandidat itu saja, sama seperti softmax OpenCLIP atas
        kandidat. Kode kandidat yang tidak dikenal model diabaikan.
        """
        peluang = np.asarray(self._prediksi_peluang(gambar), dtype=np.float64)
        if kandidat is None:
            indeks = np.arange(len(peluang))
        else:
            indeks = np.array([self._posisi[k] for k in kandidat if k in self._posisi])
            if indeks.size == 0:
                indeks = np.arange(len(peluang))
        terpilih = peluang[indeks]
        total = terpilih.sum()
        terpilih = terpilih / total if total > 0 else np.full(len(indeks), 1 / len(indeks))
        urutan = np.argsort(-terpilih, kind="stable")[:jumlah]
        return [(self.kode[indeks[i]], float(terpilih[i])) for i in urutan]


def periksa_kode_kelas(kode_model: tuple[str, ...]) -> None:
    """Memastikan setiap kelas model punya data di jenis_sampah.csv.

    Kelas model yang tidak ada di CSV membuat server gagal mulai, karena nama,
    kelompok, dan tujuan setornya tidak bisa ditentukan. Jenis di CSV yang tidak
    dikenal model hanya dicatat di log, karena jenis itu masih bisa dipilih
    manual oleh pengguna.
    """
    kode_csv = set(ambil_jenis())
    tidak_dikenal = sorted(set(kode_model) - kode_csv)
    if tidak_dikenal:
        raise KelasModelTidakCocok(
            f"{BERKAS_MODEL} memuat kelas yang tidak ada di data/jenis_sampah.csv: "
            f"{', '.join(tidak_dikenal)}."
        )
    if len(set(kode_model)) != len(kode_model):
        raise KelasModelTidakCocok(f"{BERKAS_MODEL} memuat nama kelas ganda.")
    tidak_dilatih = sorted(kode_csv - set(kode_model))
    if tidak_dilatih:
        log.warning(
            "%s tidak mengenal %d jenis berikut; jenis ini hanya bisa dipilih manual: %s",
            BERKAS_MODEL,
            len(tidak_dilatih),
            ", ".join(tidak_dilatih),
        )


def kode_dari_metadata(nama: str) -> tuple[str, ...]:
    """Kode jenis dari metadata "names" ekspor Ultralytics, misalnya "{0: 'AN01', 1: 'AN02'}"."""
    peta = ast.literal_eval(nama)
    return tuple(str(peta[i]).strip().upper() for i in range(len(peta)))


def muat_pengenal(direktori_model: Path) -> PengenalYoloJenis | None:
    """Memuat yolo_jenis.onnx dari direktori; None jika berkasnya belum ada."""
    path = direktori_model / BERKAS_MODEL
    if not path.is_file():
        return None
    sesi = buat_sesi(path)
    metadata = sesi.get_modelmeta().custom_metadata_map
    if metadata.get("task", "classify") != "classify":
        raise ValueError(f"{BERKAS_MODEL} bukan model klasifikasi (task={metadata['task']}).")
    if "names" not in metadata:
        raise ValueError(f"{BERKAS_MODEL} tidak memuat nama kelas; ekspor ulang dengan scripts/ekspor_yolo_jenis.py.")
    kode = kode_dari_metadata(metadata["names"])
    periksa_kode_kelas(kode)
    nama_masukan = sesi.get_inputs()[0].name
    # Ekspor dinamis menulis nama dimensi (teks), bukan angka; pakai 224 untuk itu.
    lebar = sesi.get_inputs()[0].shape[-1]
    ukuran = lebar if isinstance(lebar, int) and lebar > 0 else UKURAN_MASUKAN

    def prediksi_peluang(gambar: Image.Image) -> np.ndarray:
        # Keluaran ekspor Ultralytics untuk klasifikasi sudah berupa softmax.
        return sesi.run(None, {nama_masukan: praproses(gambar, ukuran)})[0].reshape(-1)

    return PengenalYoloJenis(prediksi_peluang, kode)
