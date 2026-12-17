"""Tes modul OpenCLIP, identifikasi, dan pindai dengan encoder palsu maupun model asli."""

from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.config import ambil_pengaturan
from app.schemas.deteksi import ObjekTerdeteksi
from app.schemas.umum import KelasYolo, Kotak
from app.services.openclip import PengenalOpenClip, VektorTeks, muat_vektor_teks, praproses
from app.services.pindai import pindai, potong_dengan_margin
from app.services.taksonomi import ambil_jenis, ambil_pemetaan_yolo


def _encoder_tetap(vektor: list[float]):
    def enkode(masukan: np.ndarray) -> np.ndarray:
        assert masukan.shape == (1, 3, 224, 224)
        return np.array([vektor], dtype=np.float32)

    return enkode


@pytest.mark.parametrize("ukuran", [(640, 480), (300, 900), (224, 224)])
def test_praproses_menghasilkan_tensor_224(ukuran: tuple[int, int]) -> None:
    hasil = praproses(Image.new("RGB", ukuran, color=(200, 30, 30)))
    assert hasil.shape == (1, 3, 224, 224)
    assert hasil.dtype == np.float32


def test_skor_jenis_memakai_kemiripan_tertinggi_bukan_rata_rata() -> None:
    # AN01 punya dua deskripsi; salah satunya sama persis dengan vektor gambar.
    teks = VektorTeks(
        kode=("AN01", "AN02", "B301"),
        vektor=np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0.8, 0.6]], dtype=np.float32),
        indeks_jenis=np.array([0, 0, 1, 2]),
        skala_logit=100.0,
    )
    pengenal = PengenalOpenClip(_encoder_tetap([0, 1, 0]), teks)
    gambar = Image.new("RGB", (64, 64))

    # Rata-rata AN01 hanya 0,5 (kalah dari B301 0,8), tetapi maksimumnya 1,0.
    assert pengenal.kenali(gambar)[0][0] == "AN01"
    # Dengan kandidat dibatasi, softmax hanya di antara kandidat.
    teratas = pengenal.kenali(gambar, kandidat=["AN02", "B301"])
    assert [kode for kode, _ in teratas] == ["B301", "AN02"]
    assert sum(peluang for _, peluang in teratas) == pytest.approx(1.0)


@pytest.fixture
def pengenal_acak() -> PengenalOpenClip:
    """Pengenal palsu dengan 58 jenis asli dan vektor acak yang tetap."""
    acak = np.random.default_rng(0)
    kode = tuple(ambil_jenis())
    vektor = acak.normal(size=(len(kode), 16)).astype(np.float32)
    vektor /= np.linalg.norm(vektor, axis=1, keepdims=True)
    teks = VektorTeks(kode, vektor, np.arange(len(kode)), 100.0)
    return PengenalOpenClip(_encoder_tetap(list(acak.normal(size=16))), teks)


def test_pindai_tanpa_deteksi_memakai_foto_utuh(pengenal_acak: PengenalOpenClip) -> None:
    hasil = pindai(Image.new("RGB", (640, 480)), [], pengenal_acak, ambil_pengaturan())
    assert len(hasil.objek) == 1
    objek = hasil.objek[0]
    assert objek.sumber_kotak == "foto_utuh"
    assert (objek.kotak.x2, objek.kotak.y2) == (640, 480)
    assert objek.identifikasi.kandidat_dibatasi is False


_DETEKSI_PLASTIK_DAN_LEMAH = [
    ObjekTerdeteksi(
        kotak=Kotak(x1=50, y1=50, x2=300, y2=400), kelas_yolo=KelasYolo.plastik, confidence=0.9
    ),
    # Di bawah ambang YOLO, harus dibuang.
    ObjekTerdeteksi(kotak=Kotak(x1=0, y1=0, x2=10, y2=10), kelas_yolo=KelasYolo.logam, confidence=0.1),
]


def test_pindai_dengan_deteksi_yolo_membatasi_kandidat(pengenal_acak: PengenalOpenClip) -> None:
    pengaturan = ambil_pengaturan().model_copy(update={"penyaringan_kandidat_yolo": True})
    hasil = pindai(Image.new("RGB", (640, 480)), _DETEKSI_PLASTIK_DAN_LEMAH, pengenal_acak, pengaturan)
    assert len(hasil.objek) == 1
    identifikasi = hasil.objek[0].identifikasi
    assert identifikasi.kandidat_dibatasi is True
    kandidat_plastik = set(ambil_pemetaan_yolo()[KelasYolo.plastik])
    assert {saran.kode_jenis for saran in identifikasi.saran} <= kandidat_plastik


def test_pindai_tanpa_penyaringan_tetap_mengembalikan_kelas_yolo(
    pengenal_acak: PengenalOpenClip,
) -> None:
    """Bawaan: kelas YOLO tidak mempersempit kandidat, tetapi tetap ada di respons."""
    assert ambil_pengaturan().penyaringan_kandidat_yolo is False
    hasil = pindai(
        Image.new("RGB", (640, 480)), _DETEKSI_PLASTIK_DAN_LEMAH, pengenal_acak, ambil_pengaturan()
    )
    assert len(hasil.objek) == 1
    objek = hasil.objek[0]
    assert (objek.kelas_yolo, objek.confidence_yolo) == (KelasYolo.plastik, 0.9)
    assert objek.identifikasi.kandidat_dibatasi is False


def test_potong_dengan_margin_dibatasi_tepi_foto() -> None:
    gambar = Image.new("RGB", (100, 80))
    potongan = potong_dengan_margin(gambar, Kotak(x1=0, y1=10, x2=50, y2=70), margin=0.1)
    assert potongan is not None
    assert potongan.size == (55, 72)  # kiri terpotong di 0, bawah di 76
    assert potong_dengan_margin(gambar, Kotak(x1=20, y1=20, x2=20, y2=20), margin=0.0) is None


def test_vektor_teks_basi_ditolak(tmp_path: Path) -> None:
    path = tmp_path / "teks.npz"
    np.savez(
        path,
        kode=np.array(list(ambil_jenis())),
        vektor=np.zeros((58, 4), dtype=np.float32),
        indeks_jenis=np.arange(58),
        skala_logit=np.float32(100),
        sidik_deskripsi=np.array("sidik-lama"),
    )
    with pytest.raises(ValueError, match="ekspor_openclip"):
        muat_vektor_teks(path)


def test_identifikasi_model_asli(klien_model: TestClient, foto_png: bytes) -> None:
    respons = klien_model.post(
        "/identifikasi",
        files={"potongan": ("potongan.png", foto_png)},
        data={"kelas_yolo": "kaca"},
    )
    assert respons.status_code == 200
    data = respons.json()
    assert len(data["saran"]) == 3
    assert data["kandidat_dibatasi"] is True
    assert {s["kode_jenis"] for s in data["saran"]} <= set(ambil_pemetaan_yolo()[KelasYolo.kaca])
    peluang = [s["peluang"] for s in data["saran"]]
    assert peluang == sorted(peluang, reverse=True)


def test_pindai_model_asli_memakai_foto_utuh(klien_model: TestClient, foto_png: bytes) -> None:
    respons = klien_model.post("/pindai", files={"foto": ("sampah.png", foto_png)})
    assert respons.status_code == 200
    objek = respons.json()["objek"]
    assert len(objek) == 1
    assert objek[0]["sumber_kotak"] == "foto_utuh"
