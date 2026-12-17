"""Pengenalan jenis sampah zero-shot dengan OpenCLIP (modul EcoDrop).

Resep mengikuti laporan EcoDrop:
- encoder gambar OpenCLIP dalam format ONNX dengan bobot MatMul int8, dijalankan
  dengan ONNX Runtime di CPU tanpa PyTorch. Laporan memakai ViT-B/32 LAION-400M;
  varian lain dipilih lewat OPENCLIP_VARIAN (lihat VARIAN di bawah);
- 184 deskripsi foto (kolom deskripsi_foto) masing-masing dipasangkan dengan empat
  templat kalimat; vektor teksnya dihitung sekali oleh scripts/ekspor_openclip.py;
- skor jenis = kemiripan kosinus tertinggi di antara deskripsinya (Persamaan 2.2);
- peluang = softmax(γ · skor) atas kandidat (Persamaan 2.3).
"""

import logging
from collections.abc import Callable, Collection
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

from app.config import ambil_pengaturan
from app.services.taksonomi import ambil_jenis, sidik_deskripsi

@dataclass(frozen=True)
class VarianOpenClip:
    """Arsitektur dan bobot pralatih open_clip untuk satu varian model."""

    arsitektur: str
    bobot: str


# Semua varian memakai praproses yang sama: 224 px, potong tengah, normalisasi CLIP.
VARIAN: dict[str, VarianOpenClip] = {
    # Model laporan EcoDrop. Bobot laion400m dilatih dengan QuickGELU; berkas yang
    # diekspor sebelum 26 November 2026 keliru memakai arsitektur ViT-B-32 (GELU).
    "vitb32_laion400m": VarianOpenClip("ViT-B-32-quickgelu", "laion400m_e32"),
    "vitb16_datacomp": VarianOpenClip("ViT-B-16", "datacomp_xl_s13b_b90k"),
    "vitl14_datacomp": VarianOpenClip("ViT-L-14", "datacomp_xl_s13b_b90k"),
}


def berkas_enkoder(varian: str) -> str:
    return f"openclip_{varian}_visual_int8.onnx"


def berkas_teks(varian: str) -> str:
    return f"openclip_{varian}_teks.npz"

UKURAN_MASUKAN = 224
RERATA = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
SIMPANGAN = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)

log = logging.getLogger(__name__)


def praproses(gambar: Image.Image) -> np.ndarray:
    """Praproses CLIP tanpa PyTorch, keluaran berbentuk (1, 3, 224, 224).

    Sisi terpendek diubah menjadi 224 piksel (bikubik), dipotong di tengah menjadi
    224 × 224, lalu dinormalisasi. Sama dengan transformasi validasi open_clip.
    """
    gambar = gambar.convert("RGB")
    lebar, tinggi = gambar.size
    if lebar <= tinggi:
        ukuran_baru = (UKURAN_MASUKAN, int(UKURAN_MASUKAN * tinggi / lebar))
    else:
        ukuran_baru = (int(UKURAN_MASUKAN * lebar / tinggi), UKURAN_MASUKAN)
    gambar = gambar.resize(ukuran_baru, Image.Resampling.BICUBIC)
    kiri = int(round((ukuran_baru[0] - UKURAN_MASUKAN) / 2.0))
    atas = int(round((ukuran_baru[1] - UKURAN_MASUKAN) / 2.0))
    gambar = gambar.crop((kiri, atas, kiri + UKURAN_MASUKAN, atas + UKURAN_MASUKAN))
    larik = np.asarray(gambar, dtype=np.float32) / 255.0
    larik = (larik - RERATA) / SIMPANGAN
    return np.ascontiguousarray(larik.transpose(2, 0, 1)[np.newaxis])


@dataclass(frozen=True)
class VektorTeks:
    # Kode 58 jenis sesuai urutan berkas jenis_sampah.csv.
    kode: tuple[str, ...]
    # (jumlah_deskripsi, dimensi), setiap baris sudah dinormalisasi.
    vektor: np.ndarray
    # (jumlah_deskripsi,), indeks setiap deskripsi ke `kode`.
    indeks_jenis: np.ndarray
    # γ pada Persamaan 2.3, yaitu skala logit hasil pelatihan CLIP.
    skala_logit: float


class PengenalOpenClip:
    def __init__(
        self, enkode_gambar: Callable[[np.ndarray], np.ndarray], teks: VektorTeks
    ) -> None:
        self._enkode_gambar = enkode_gambar
        self._teks = teks
        self._posisi = {kode: i for i, kode in enumerate(teks.kode)}

    def skor_jenis(self, gambar: Image.Image) -> np.ndarray:
        """Skor S_j setiap jenis: kemiripan kosinus tertinggi di antara deskripsinya."""
        vektor_gambar = self._enkode_gambar(praproses(gambar))[0].astype(np.float32)
        vektor_gambar /= np.linalg.norm(vektor_gambar)
        kemiripan = self._teks.vektor @ vektor_gambar
        skor = np.full(len(self._teks.kode), -np.inf, dtype=np.float32)
        np.maximum.at(skor, self._teks.indeks_jenis, kemiripan)
        return skor

    def kenali(
        self, gambar: Image.Image, kandidat: Collection[str] | None = None, jumlah: int = 3
    ) -> list[tuple[str, float]]:
        """Jenis dengan peluang tertinggi beserta peluangnya, urut menurun.

        Jika kandidat diberikan, softmax hanya dihitung di antara kandidat itu.
        """
        skor = self.skor_jenis(gambar)
        if kandidat is None:
            indeks = np.arange(len(skor))
        else:
            indeks = np.array([self._posisi[kode] for kode in kandidat])
        logit = self._teks.skala_logit * skor[indeks]
        peluang = np.exp(logit - logit.max())
        peluang /= peluang.sum()
        urutan = np.argsort(-peluang, kind="stable")[:jumlah]
        return [(self._teks.kode[indeks[i]], float(peluang[i])) for i in urutan]


def muat_vektor_teks(path: Path) -> VektorTeks:
    """Membaca vektor teks dan memastikan masih cocok dengan jenis_sampah.csv."""
    with np.load(path, allow_pickle=False) as data:
        teks = VektorTeks(
            kode=tuple(str(kode) for kode in data["kode"]),
            vektor=data["vektor"].astype(np.float32),
            indeks_jenis=data["indeks_jenis"].astype(np.intp),
            skala_logit=float(data["skala_logit"]),
        )
        sidik = str(data["sidik_deskripsi"])
    semua_jenis = ambil_jenis()
    if teks.kode != tuple(semua_jenis) or sidik != sidik_deskripsi(semua_jenis):
        raise ValueError(
            f"{path.name} tidak cocok dengan data/jenis_sampah.csv (kode atau deskripsi "
            "foto sudah berubah). Jalankan ulang scripts/ekspor_openclip.py."
        )
    return teks


def muat_pengenal(direktori_model: Path, varian: str | None = None) -> PengenalOpenClip | None:
    """Memuat model dari direktori; None jika berkas model belum ada.

    Tanpa [varian], dipakai OPENCLIP_VARIAN dari pengaturan.
    """
    varian = varian or ambil_pengaturan().openclip_varian
    path_enkoder = direktori_model / berkas_enkoder(varian)
    path_teks = direktori_model / berkas_teks(varian)
    if not (path_enkoder.exists() and path_teks.exists()):
        return None
    teks = muat_vektor_teks(path_teks)
    sesi = ort.InferenceSession(str(path_enkoder), providers=["CPUExecutionProvider"])
    nama_masukan = sesi.get_inputs()[0].name

    def enkode_gambar(masukan: np.ndarray) -> np.ndarray:
        return sesi.run(None, {nama_masukan: masukan})[0]

    return PengenalOpenClip(enkode_gambar, teks)


@lru_cache
def ambil_pengenal() -> PengenalOpenClip | None:
    """Pengenal OpenCLIP bersama; None berarti endpoint memakai data tiruan."""
    pengaturan = ambil_pengaturan()
    pengenal = muat_pengenal(pengaturan.direktori_model)
    if pengenal is None:
        pesan = (
            f"Model OpenCLIP tidak ditemukan di {pengaturan.direktori_model} "
            f"({berkas_enkoder(pengaturan.openclip_varian)} dan "
            f"{berkas_teks(pengaturan.openclip_varian)})."
        )
        if not pengaturan.izinkan_data_tiruan:
            raise RuntimeError(pesan + " Data tiruan dimatikan (IZINKAN_DATA_TIRUAN=false).")
        log.warning("%s /identifikasi dan /pindai memakai data tiruan.", pesan)
    return pengenal
