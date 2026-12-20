"""Klasifikasi 12 kelas Garbage Classification dengan MobileNetV2 (modul Reza).

Mengikuti notebook pelatihan Reza (mobilenetv2_sampah12.ipynb): MobileNetV2
(TensorFlow/Keras, bobot pralatih ImageNet, kepala Global Average Pooling, Dropout,
dan Dense softmax 12 kelas) dengan masukan 224 × 224. Lapisan
Rescaling(1/127.5, offset=-1) ada di dalam model, jadi server mengirim piksel
0-255 apa adanya (MOBILENET_PRAPROSES=mentah, lihat app/config.py). Model .keras
diubah menjadi backend/models/mobilenetv2_12.onnx dengan scripts/ekspor_mobilenet.py.

Urutan keluaran mengikuti urutan abjad folder dataset (sorted(os.listdir) di
notebook), sama dengan urutan Label12.
"""

import logging
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

from app.config import ModePraprosesMobileNet, ambil_pengaturan
from app.schemas.umum import Label12
from app.services.sesi_onnx import buat_sesi

BERKAS_MOBILENET = "mobilenetv2_12.onnx"
UKURAN_MASUKAN = 224
URUTAN_LABEL = tuple(Label12)

log = logging.getLogger(__name__)


def praproses(gambar: Image.Image, mode: ModePraprosesMobileNet, nhwc: bool) -> np.ndarray:
    """Ubah ukuran ke 224 × 224 (seperti pemuat dataset Keras), lalu skalakan sesuai mode."""
    gambar = gambar.convert("RGB").resize((UKURAN_MASUKAN, UKURAN_MASUKAN), Image.Resampling.BILINEAR)
    larik = np.asarray(gambar, dtype=np.float32)
    if mode == "mobilenet_v2":
        # Sama dengan keras.applications.mobilenet_v2.preprocess_input.
        larik = larik / 127.5 - 1.0
    elif mode == "skala_0_1":
        larik = larik / 255.0
    larik = larik[np.newaxis]
    return np.ascontiguousarray(larik if nhwc else larik.transpose(0, 3, 1, 2))


class PengklasifikasiMobileNet:
    def __init__(
        self,
        jalankan: Callable[[np.ndarray], np.ndarray],
        nhwc: bool,
        mode: ModePraprosesMobileNet,
    ) -> None:
        self._jalankan = jalankan
        self._nhwc = nhwc
        self._mode = mode

    def klasifikasi(self, gambar: Image.Image, jumlah: int = 3) -> list[tuple[Label12, float]]:
        """Label dengan peluang tertinggi, urut menurun."""
        keluaran = np.asarray(self._jalankan(praproses(gambar, self._mode, self._nhwc)))
        keluaran = keluaran.reshape(-1).astype(np.float64)
        if keluaran.size != len(URUTAN_LABEL):
            raise ValueError(f"Model MobileNetV2 harus punya 12 keluaran, bukan {keluaran.size}.")
        # Jika model mengeluarkan logit (tanpa softmax), ubah menjadi peluang.
        if np.any(keluaran < 0) or abs(keluaran.sum() - 1.0) > 1e-3:
            keluaran = np.exp(keluaran - keluaran.max())
            keluaran /= keluaran.sum()
        urutan = np.argsort(-keluaran, kind="stable")[:jumlah]
        return [(URUTAN_LABEL[i], float(keluaran[i])) for i in urutan]


def muat_pengklasifikasi(
    direktori_model: Path, mode: ModePraprosesMobileNet
) -> PengklasifikasiMobileNet | None:
    """Memuat model dari direktori; None jika berkasnya belum ada."""
    path = direktori_model / BERKAS_MOBILENET
    if not path.exists():
        return None
    sesi = buat_sesi(path)
    masukan = sesi.get_inputs()[0]
    # Ekspor model Keras mempertahankan NHWC (…, 224, 224, 3); model PyTorch biasanya NCHW.
    nhwc = masukan.shape[-1] == 3

    def jalankan(larik: np.ndarray) -> np.ndarray:
        return sesi.run(None, {masukan.name: larik})[0]

    return PengklasifikasiMobileNet(jalankan, nhwc, mode)


@lru_cache
def ambil_pengklasifikasi() -> PengklasifikasiMobileNet | None:
    """Pengklasifikasi bersama; None berarti /klasifikasi-12 memakai data tiruan atau 503."""
    pengaturan = ambil_pengaturan()
    if not pengaturan.mobilenet_aktif:
        log.info("MobileNetV2 dimatikan (MOBILENET_AKTIF=false); /klasifikasi-12 menjawab 503.")
        return None
    model = muat_pengklasifikasi(pengaturan.direktori_model, pengaturan.mobilenet_praproses)
    if model is None:
        log.warning("Model MobileNetV2 tidak ditemukan (%s). /klasifikasi-12 memakai data tiruan.", BERKAS_MOBILENET)
    return model
