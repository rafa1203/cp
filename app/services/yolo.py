"""Deteksi objek sampah dengan YOLO SmartWaste AI dalam format ONNX (modul Sandi).

Mengikuti laporan SmartWaste AI: model Ultralytics (YOLOv8n, YOLOv9t, atau
YOLOv11n) dengan masukan 640 × 640 dan enam kelas (plastik, kertas dan kardus,
logam, kaca, organik, residu). Ambang confidence diatur lewat AMBANG_YOLO, yaitu
nilai yang memaksimalkan F1 pada data validasi.

Model yang terpasang adalah best.onnx YOLOv9t dari hasil pelatihan Sandi,
disalin apa adanya menjadi backend/models/yolo_smartwaste.onnx (lihat
backend/models/README.md). Nama kelas dibaca dari metadata yang disimpan
Ultralytics di dalam berkas ONNX.
"""

import ast
import logging
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2  # ikut terpasang bersama Ultralytics
import numpy as np
import onnxruntime as ort
from PIL import Image

from app.config import ambil_pengaturan
from app.schemas.deteksi import ObjekTerdeteksi
from app.schemas.umum import KelasYolo, Kotak

BERKAS_YOLO = "yolo_smartwaste.onnx"
UKURAN_BAWAAN = 640
WARNA_PADDING = (114, 114, 114)
# Nilai bawaan prediksi Ultralytics.
AMBANG_IOU_NMS = 0.7
MAKS_DETEKSI = 300

log = logging.getLogger(__name__)

# Nama kelas di dataset Sandi mungkin berbahasa Indonesia atau Inggris.
_ALIAS_KELAS: dict[str, KelasYolo] = {
    **dict.fromkeys(["plastik", "plastic"], KelasYolo.plastik),
    **dict.fromkeys(
        [
            "kertas_dan_kardus",
            "kertas_kardus",
            "kertas",
            "kardus",
            "paper",
            "cardboard",
            "paper_cardboard",
            "paper_and_cardboard",
        ],
        KelasYolo.kertas_kardus,
    ),
    **dict.fromkeys(["logam", "metal"], KelasYolo.logam),
    **dict.fromkeys(["kaca", "glass"], KelasYolo.kaca),
    **dict.fromkeys(["organik", "organic", "biological", "biodegradable"], KelasYolo.organik),
    **dict.fromkeys(["residu", "residue", "trash", "other", "lainnya"], KelasYolo.residu),
}


def petakan_kelas(nama_kelas: Mapping[int, str]) -> dict[int, KelasYolo]:
    """Memetakan indeks kelas model ke KelasYolo; galat jika ada nama yang tidak dikenal."""
    hasil, gagal = {}, []
    for indeks, nama in nama_kelas.items():
        kunci = re.sub(r"[^a-z0-9]+", "_", nama.lower()).strip("_")
        if kunci in _ALIAS_KELAS:
            hasil[int(indeks)] = _ALIAS_KELAS[kunci]
        else:
            gagal.append(nama)
    if gagal:
        raise ValueError(
            f"Nama kelas model YOLO tidak dikenali: {', '.join(gagal)}. "
            f"Gunakan salah satu dari: {', '.join(k.value for k in KelasYolo)}."
        )
    return hasil


@dataclass(frozen=True)
class Letterbox:
    skala: float
    pad_x: int
    pad_y: int


def letterbox(gambar: Image.Image, ukuran: int) -> tuple[np.ndarray, Letterbox]:
    """Praproses sama dengan LetterBox Ultralytics: skala agar muat, sisi kosong diisi abu-abu 114.

    Resize memakai cv2.INTER_LINEAR seperti Ultralytics, bukan Pillow. Pillow
    menghaluskan saat mengecilkan, sehingga pada foto besar confidence bisa
    berbeda sampai 0,4 dari model.predict(). Dengan cv2, hasil /deteksi sama
    dengan YOLO("best.onnx").predict() (diperiksa 16 Desember 2026 pada 20 foto TACO).

    Keluaran berbentuk (1, 3, ukuran, ukuran), RGB, bernilai 0..1.
    """
    larik = np.asarray(gambar.convert("RGB"))
    tinggi, lebar = larik.shape[:2]
    skala = min(ukuran / lebar, ukuran / tinggi)
    lebar_baru, tinggi_baru = int(round(lebar * skala)), int(round(tinggi * skala))
    pad_x = int(round((ukuran - lebar_baru) / 2 - 0.1))
    pad_y = int(round((ukuran - tinggi_baru) / 2 - 0.1))
    if (lebar_baru, tinggi_baru) != (lebar, tinggi):
        larik = cv2.resize(larik, (lebar_baru, tinggi_baru), interpolation=cv2.INTER_LINEAR)
    kanvas = np.full((ukuran, ukuran, 3), WARNA_PADDING, dtype=np.uint8)
    kanvas[pad_y : pad_y + tinggi_baru, pad_x : pad_x + lebar_baru] = larik
    masukan = kanvas.astype(np.float32) / 255.0
    return np.ascontiguousarray(masukan.transpose(2, 0, 1)[np.newaxis]), Letterbox(skala, pad_x, pad_y)


def _nms(kotak: np.ndarray, skor: np.ndarray, ambang_iou: float) -> list[int]:
    urutan = skor.argsort()[::-1]
    luas = (kotak[:, 2] - kotak[:, 0]) * (kotak[:, 3] - kotak[:, 1])
    simpan: list[int] = []
    while urutan.size:
        i = int(urutan[0])
        simpan.append(i)
        sisa = urutan[1:]
        x1 = np.maximum(kotak[i, 0], kotak[sisa, 0])
        y1 = np.maximum(kotak[i, 1], kotak[sisa, 1])
        x2 = np.minimum(kotak[i, 2], kotak[sisa, 2])
        y2 = np.minimum(kotak[i, 3], kotak[sisa, 3])
        irisan = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
        iou = irisan / (luas[i] + luas[sisa] - irisan + 1e-9)
        urutan = sisa[iou <= ambang_iou]
    return simpan


def urai_keluaran(
    keluaran: np.ndarray, jumlah_kelas: int, ambang: float, ambang_iou: float = AMBANG_IOU_NMS
) -> list[tuple[float, float, float, float, float, int]]:
    """Mengurai keluaran ONNX Ultralytics menjadi (x1, y1, x2, y2, confidence, kelas).

    Mendukung dua bentuk:
    - (1, 4 + jumlah_kelas, N) untuk YOLOv8, YOLOv9, dan YOLOv11: kotak cx, cy, w, h
      lalu skor per kelas; NMS dijalankan per kelas.
    - (1, N, 6) untuk model end-to-end tanpa NMS: x1, y1, x2, y2, confidence, kelas.
    Koordinat masih dalam ruang citra hasil letterbox.
    """
    prediksi = keluaran[0]
    if prediksi.shape[0] == 4 + jumlah_kelas:
        prediksi = prediksi.T
        skor_kelas = prediksi[:, 4:]
        kelas = skor_kelas.argmax(axis=1)
        confidence = skor_kelas.max(axis=1)
        terpilih = confidence >= ambang
        cx, cy, w, h = (prediksi[terpilih, k] for k in range(4))
        kotak = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1)
        confidence, kelas = confidence[terpilih], kelas[terpilih]
        # Geser kotak per kelas agar NMS tidak menekan kotak dari kelas berbeda.
        geser = kelas[:, None].astype(np.float32) * 7680.0
        indeks = _nms(kotak + geser, confidence, ambang_iou)[:MAKS_DETEKSI]
    elif prediksi.ndim == 2 and prediksi.shape[1] == 6:
        terpilih = prediksi[:, 4] >= ambang
        kotak, confidence = prediksi[terpilih, :4], prediksi[terpilih, 4]
        kelas = prediksi[terpilih, 5].astype(int)
        indeks = list(np.argsort(-confidence)[:MAKS_DETEKSI])
    else:
        raise ValueError(f"Bentuk keluaran YOLO tidak dikenali: {keluaran.shape}")
    return [
        (*(float(v) for v in kotak[i]), float(confidence[i]), int(kelas[i])) for i in indeks
    ]


class DetektorYolo:
    def __init__(
        self,
        jalankan: Callable[[np.ndarray], np.ndarray],
        kelas: Mapping[int, KelasYolo],
        ukuran: int = UKURAN_BAWAAN,
    ) -> None:
        self._jalankan = jalankan
        self._kelas = dict(kelas)
        self._ukuran = ukuran

    def deteksi(self, gambar: Image.Image, ambang: float) -> list[ObjekTerdeteksi]:
        """Objek di atas ambang, dengan kotak dalam koordinat piksel foto asli."""
        masukan, lb = letterbox(gambar, self._ukuran)
        mentah = urai_keluaran(self._jalankan(masukan), len(self._kelas), ambang)
        lebar, tinggi = gambar.size
        hasil = []
        for x1, y1, x2, y2, confidence, kelas in mentah:
            if kelas not in self._kelas:
                continue
            kotak = Kotak(
                x1=min(max((x1 - lb.pad_x) / lb.skala, 0.0), lebar),
                y1=min(max((y1 - lb.pad_y) / lb.skala, 0.0), tinggi),
                x2=min(max((x2 - lb.pad_x) / lb.skala, 0.0), lebar),
                y2=min(max((y2 - lb.pad_y) / lb.skala, 0.0), tinggi),
            )
            hasil.append(
                ObjekTerdeteksi(
                    kotak=kotak, kelas_yolo=self._kelas[kelas], confidence=round(confidence, 4)
                )
            )
        return hasil


def muat_detektor(direktori_model: Path) -> DetektorYolo | None:
    """Memuat model YOLO dari direktori; None jika berkasnya belum ada."""
    path = direktori_model / BERKAS_YOLO
    return muat_berkas_detektor(path) if path.exists() else None


def muat_berkas_detektor(path: Path) -> DetektorYolo:
    """Memuat berkas ONNX YOLO tertentu (juga dipakai scripts/evaluasi_detektor.py)."""
    sesi = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    metadata = sesi.get_modelmeta().custom_metadata_map
    if "names" not in metadata:
        raise ValueError(
            f"{path.name} tidak memuat metadata 'names'. Ekspor ulang dengan Ultralytics "
            "(yolo export format=onnx) agar nama kelas ikut tersimpan."
        )
    kelas = petakan_kelas(ast.literal_eval(metadata["names"]))
    masukan = sesi.get_inputs()[0]
    ukuran = masukan.shape[2] if isinstance(masukan.shape[2], int) else UKURAN_BAWAAN

    def jalankan(larik: np.ndarray) -> np.ndarray:
        return sesi.run(None, {masukan.name: larik})[0]

    return DetektorYolo(jalankan, kelas, ukuran)


@lru_cache
def ambil_detektor() -> DetektorYolo | None:
    """Detektor YOLO bersama; None berarti /deteksi memakai data tiruan."""
    pengaturan = ambil_pengaturan()
    detektor = muat_detektor(pengaturan.direktori_model)
    if detektor is None:
        log.warning(
            "Model YOLO tidak ditemukan (%s). /deteksi memakai data tiruan dan /pindai "
            "memakai foto utuh.",
            BERKAS_YOLO,
        )
    return detektor
