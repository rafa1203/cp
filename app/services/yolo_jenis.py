"""Klasifikasi 58 jenis sampah dengan YOLO11s-cls (Ultralytics).

Model hasil pelatihan ada di models/best.pt. Nama kelasnya langsung berupa kode
jenis EcoDrop (AN01, B301, dan seterusnya), jadi tidak perlu tabel pemetaan.
Model dimuat sekali saat server mulai dan dijalankan di CPU.

Antarmukanya sama dengan PengenalOpenClip (metode kenali), sehingga alur
/identifikasi dan /pindai, penyaringan kandidat YOLO, ambang 0,6, dan
rekomendasi lokasi tidak berubah.
"""

import logging
import os
import threading
from collections.abc import Callable, Collection
from pathlib import Path

import numpy as np
from PIL import Image

from app.services.taksonomi import ambil_jenis

BERKAS_MODEL = "best.pt"
UKURAN_MASUKAN = 224

log = logging.getLogger(__name__)


class KelasModelTidakCocok(ValueError):
    """Nama kelas di best.pt tidak cocok dengan data/jenis_sampah.csv."""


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


def muat_pengenal(direktori_model: Path) -> PengenalYoloJenis | None:
    """Memuat best.pt dari direktori; None jika berkasnya belum ada."""
    path = direktori_model / BERKAS_MODEL
    if not path.is_file():
        return None

    # Mode luring Ultralytics: tanpa pemeriksaan koneksi saat impor dan tanpa
    # telemetri penggunaan (Ultralytics mengirimnya juga untuk mode predict).
    # Harus diset sebelum impor pertama.
    os.environ.setdefault("YOLO_OFFLINE", "true")
    # Ultralytics mengganti PIL.Image.open untuk seluruh proses saat diimpor.
    # Versi penggantinya mencoba memasang pi-heif lewat pip setiap kali berkas
    # bukan gambar dibuka, sehingga unggahan seperti itu tidak lagi ditolak
    # dengan 422 oleh app/foto.py. Server tidak membutuhkan patch ini karena
    # model menerima gambar PIL yang sudah dibuka, jadi versi asli dikembalikan.
    buka_gambar_asli = Image.open
    try:
        pengenal = _muat_dengan_ultralytics(path)
    finally:
        Image.open = buka_gambar_asli
    return pengenal


def _muat_dengan_ultralytics(path: Path) -> PengenalYoloJenis:
    # Diimpor di sini karena PyTorch butuh beberapa detik untuk dimuat, dan
    # hanya diperlukan jika best.pt memang ada.
    from ultralytics import YOLO

    model = YOLO(str(path), task="classify")
    if model.task != "classify":
        raise ValueError(f"{BERKAS_MODEL} bukan model klasifikasi (task={model.task}).")
    nama = model.names
    kode = tuple(str(nama[i]).strip().upper() for i in range(len(nama)))
    periksa_kode_kelas(kode)

    # Predictor Ultralytics tidak aman dipakai beberapa thread sekaligus,
    # sedangkan FastAPI menjalankan endpoint sinkron di thread pool.
    kunci = threading.Lock()

    def prediksi_peluang(gambar: Image.Image) -> np.ndarray:
        with kunci:
            hasil = model.predict(gambar, imgsz=UKURAN_MASUKAN, device="cpu", verbose=False)[0]
        return hasil.probs.data.cpu().numpy()

    pengenal = PengenalYoloJenis(prediksi_peluang, kode)
    # Pemanasan: panggilan pertama menyiapkan predictor dan jauh lebih lambat,
    # jadi dilakukan saat server mulai, bukan saat permintaan pertama pengguna.
    # Impor Ultralytics yang tertunda juga terjadi di sini, sebelum Image.open
    # dikembalikan.
    pengenal.kenali(Image.new("RGB", (UKURAN_MASUKAN, UKURAN_MASUKAN)))
    return pengenal
