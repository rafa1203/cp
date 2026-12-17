"""Tes modul YOLO (SmartWaste AI) dan MobileNetV2 (Eco Advisor AI) tanpa model asli.

YOLO diuji dengan keluaran sintetis berbentuk ekspor ONNX Ultralytics.
MobileNetV2 diuji dengan model ONNX mini di tests/fixtures yang memetakan warna
rata-rata ke label: merah -> battery, hijau -> biological, biru -> brown-glass.
"""

import io
import shutil
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.config import Pengaturan, ambil_pengaturan
from app.main import app
from app.schemas.umum import KelasYolo, Label12
from app.services.identifikasi import ambil_pengenal_jenis
from app.services.mobilenet import (
    BERKAS_MOBILENET,
    PengklasifikasiMobileNet,
    ambil_pengklasifikasi,
    muat_pengklasifikasi,
    praproses,
)
from app.services.openclip import PengenalOpenClip, VektorTeks
from app.services.taksonomi import ambil_jenis
from app.services.yolo import (
    DetektorYolo,
    ambil_detektor,
    letterbox,
    muat_detektor,
    petakan_kelas,
    urai_keluaran,
)

FIXTURES = Path(__file__).parent / "fixtures"
KELAS_ENAM = dict(enumerate(KelasYolo))


def _png(warna: tuple[int, int, int], ukuran: tuple[int, int] = (320, 240)) -> bytes:
    berkas = io.BytesIO()
    Image.new("RGB", ukuran, warna).save(berkas, format="PNG")
    return berkas.getvalue()


# ---------------------------------------------------------------- YOLO


def test_petakan_kelas_menerima_nama_indonesia_dan_inggris() -> None:
    nama = {0: "plastik", 1: "Kertas dan Kardus", 2: "metal", 3: "Glass", 4: "organik", 5: "trash"}
    assert petakan_kelas(nama) == dict(enumerate(KelasYolo))
    with pytest.raises(ValueError, match="tidak dikenali"):
        petakan_kelas({0: "kayu"})


def test_letterbox_seperti_ultralytics() -> None:
    masukan, lb = letterbox(Image.new("RGB", (1280, 720), (255, 0, 0)), 640)
    assert masukan.shape == (1, 3, 640, 640)
    assert (lb.skala, lb.pad_x, lb.pad_y) == (0.5, 0, 140)
    # Baris paling atas adalah padding abu-abu 114.
    assert masukan[0, :, 0, 0] == pytest.approx([114 / 255] * 3)


def _keluaran_standar(anchor: list[tuple[float, float, float, float, int, float]]) -> np.ndarray:
    """Bentuk (1, 4 + 6, N): cx, cy, w, h, lalu skor per kelas."""
    larik = np.zeros((1, 10, len(anchor)), dtype=np.float32)
    for i, (cx, cy, w, h, kelas, skor) in enumerate(anchor):
        larik[0, :4, i] = [cx, cy, w, h]
        larik[0, 4 + kelas, i] = skor
    return larik


def test_urai_keluaran_dengan_nms_per_kelas() -> None:
    keluaran = _keluaran_standar(
        [
            (100, 100, 50, 50, 0, 0.90),
            (105, 100, 50, 50, 0, 0.80),  # tumpang tindih kelas sama: ditekan NMS
            (105, 100, 50, 50, 2, 0.85),  # kelas berbeda: tetap ada
            (300, 300, 40, 40, 3, 0.10),  # di bawah ambang
            (400, 200, 60, 30, 4, 0.50),
        ]
    )
    hasil = urai_keluaran(keluaran, 6, ambang=0.25)
    assert [(kelas, round(conf, 2)) for *_, conf, kelas in hasil] == [(0, 0.9), (2, 0.85), (4, 0.5)]
    assert hasil[0][:4] == pytest.approx((75, 75, 125, 125))


def test_urai_keluaran_end_to_end() -> None:
    keluaran = np.array([[[10, 20, 50, 60, 0.9, 1], [0, 0, 5, 5, 0.1, 2]]], dtype=np.float32)
    assert urai_keluaran(keluaran, 6, ambang=0.25) == [(10.0, 20.0, 50.0, 60.0, pytest.approx(0.9), 1)]


def _detektor_palsu(anchor: list[tuple[float, float, float, float, int, float]]) -> DetektorYolo:
    return DetektorYolo(lambda masukan: _keluaran_standar(anchor), KELAS_ENAM)


def test_kotak_dikembalikan_ke_koordinat_foto_asli() -> None:
    # Foto 1280 x 720 -> skala 0,5, padding atas 140 pada kanvas 640 x 640.
    detektor = _detektor_palsu([(320, 320, 100, 50, 2, 0.8)])
    hasil = detektor.deteksi(Image.new("RGB", (1280, 720)), ambang=0.25)
    assert len(hasil) == 1
    kotak = hasil[0].kotak
    assert (kotak.x1, kotak.y1, kotak.x2, kotak.y2) == pytest.approx((540, 310, 740, 410))
    assert hasil[0].kelas_yolo is KelasYolo.logam


def test_model_yolo_asli_memuat_enam_kelas() -> None:
    """models/yolo_smartwaste.onnx (jika ada) memuat keenam kelas dan bisa dijalankan."""
    detektor = muat_detektor(ambil_pengaturan().direktori_model)
    if detektor is None:
        pytest.skip("models/yolo_smartwaste.onnx belum ada.")
    assert set(detektor._kelas.values()) == set(KelasYolo)
    lebar, tinggi = 1600, 1200
    for objek in detektor.deteksi(Image.new("RGB", (lebar, tinggi), (200, 180, 150)), 0.01):
        assert 0 <= objek.kotak.x1 <= objek.kotak.x2 <= lebar
        assert 0 <= objek.kotak.y1 <= objek.kotak.y2 <= tinggi


@pytest.fixture
def klien_dengan_model() -> Iterator[TestClient]:
    """Klien dengan detektor YOLO palsu dan pengenal OpenCLIP palsu."""
    acak = np.random.default_rng(1)
    kode = tuple(ambil_jenis())
    vektor = acak.normal(size=(len(kode), 8)).astype(np.float32)
    vektor /= np.linalg.norm(vektor, axis=1, keepdims=True)
    pengenal = PengenalOpenClip(
        lambda x: acak.normal(size=(1, 8)).astype(np.float32),
        VektorTeks(kode, vektor, np.arange(len(kode)), 100.0),
    )
    detektor = _detektor_palsu(
        [(160, 200, 120, 160, 0, 0.92), (480, 400, 100, 120, 5, 0.70), (50, 50, 10, 10, 1, 0.05)]
    )
    app.dependency_overrides[ambil_pengenal_jenis] = lambda: pengenal
    app.dependency_overrides[ambil_detektor] = lambda: detektor
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_deteksi_memakai_model_yolo(klien_dengan_model: TestClient) -> None:
    respons = klien_dengan_model.post("/deteksi", files={"foto": ("a.png", _png((0, 0, 0), (640, 640)))})
    objek = respons.json()["objek"]
    assert [o["kelas_yolo"] for o in objek] == ["plastik", "residu"]


@pytest.mark.parametrize(
    ("penyaringan", "harapan_dibatasi"),
    [
        # Bawaan: kelas YOLO tidak mempersempit kandidat (lihat config.py).
        (False, [False, False]),
        # Keputusan 2: plastik membatasi kandidat; residu mencari di seluruh 58 jenis.
        (True, [True, False]),
    ],
)
def test_pindai_memotong_kotak_yolo_lalu_identifikasi(
    klien_dengan_model: TestClient, penyaringan: bool, harapan_dibatasi: list[bool]
) -> None:
    pengaturan = ambil_pengaturan().model_copy(update={"penyaringan_kandidat_yolo": penyaringan})
    app.dependency_overrides[ambil_pengaturan] = lambda: pengaturan
    respons = klien_dengan_model.post("/pindai", files={"foto": ("a.png", _png((0, 0, 0), (640, 640)))})
    objek = respons.json()["objek"]
    assert len(objek) == 2
    assert all(o["sumber_kotak"] == "yolo" for o in objek)
    assert [o["kelas_yolo"] for o in objek] == ["plastik", "residu"]
    assert [o["identifikasi"]["kandidat_dibatasi"] for o in objek] == harapan_dibatasi


# ---------------------------------------------------------- MobileNetV2


@pytest.mark.parametrize("berkas", ["mobilenet_mini_nhwc.onnx", "mobilenet_mini_nchw.onnx"])
def test_mobilenet_onnx_nhwc_dan_nchw(tmp_path: Path, berkas: str) -> None:
    shutil.copy(FIXTURES / berkas, tmp_path / BERKAS_MOBILENET)
    model = muat_pengklasifikasi(tmp_path, "mobilenet_v2")
    assert model is not None
    for warna, label in [
        ((255, 0, 0), Label12.battery),
        ((0, 255, 0), Label12.biological),
        ((0, 0, 255), Label12.brown_glass),
    ]:
        teratas = model.klasifikasi(Image.new("RGB", (300, 200), warna))
        assert teratas[0][0] is label
        assert len(teratas) == 3


def test_mobilenet_mengubah_logit_menjadi_peluang() -> None:
    logit = np.linspace(-3, 3, 12, dtype=np.float32)[np.newaxis]
    model = PengklasifikasiMobileNet(lambda x: logit, nhwc=True, mode="mobilenet_v2")
    hasil = model.klasifikasi(Image.new("RGB", (50, 50)), jumlah=12)
    assert hasil[0][0] is Label12.white_glass
    assert sum(p for _, p in hasil) == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("mode", "rentang"),
    [("mobilenet_v2", (-1.0, 1.0)), ("skala_0_1", (0.0, 1.0)), ("mentah", (0.0, 255.0))],
)
def test_praproses_mobilenet(mode: str, rentang: tuple[float, float]) -> None:
    gambar = Image.new("RGB", (10, 10), (0, 0, 0))
    gambar.putpixel((0, 0), (255, 255, 255))
    larik = praproses(gambar.resize((10, 10)), mode, nhwc=True)  # type: ignore[arg-type]
    assert larik.shape == (1, 224, 224, 3)
    assert (float(larik.min()), float(larik.max())) == pytest.approx(rentang, abs=1e-6)


def test_klasifikasi_12_memakai_model(tmp_path: Path) -> None:
    shutil.copy(FIXTURES / "mobilenet_mini_nhwc.onnx", tmp_path / BERKAS_MOBILENET)
    model = muat_pengklasifikasi(tmp_path, "mobilenet_v2")
    app.dependency_overrides[ambil_pengklasifikasi] = lambda: model
    try:
        respons = TestClient(app).post("/klasifikasi-12", files={"foto": ("a.png", _png((250, 10, 10)))})
    finally:
        app.dependency_overrides.clear()
    assert respons.json()["prediksi"][0]["label"] == "battery"


# ------------------------------------------------- pengaman data tiruan


def test_tanpa_data_tiruan_endpoint_model_menolak_503(tmp_path: Path) -> None:
    pengaturan = Pengaturan(izinkan_data_tiruan=False, direktori_model=tmp_path)
    app.dependency_overrides[ambil_pengaturan] = lambda: pengaturan
    app.dependency_overrides[ambil_detektor] = lambda: None
    app.dependency_overrides[ambil_pengklasifikasi] = lambda: None
    try:
        klien = TestClient(app)
        saran = klien.post("/saran", json={"kode_jenis": "AN05"})
        deteksi = klien.post("/deteksi", files={"foto": ("a.png", _png((0, 0, 0)))})
        klasifikasi = klien.post("/klasifikasi-12", files={"foto": ("a.png", _png((0, 0, 0)))})
    finally:
        app.dependency_overrides.clear()
    assert (deteksi.status_code, klasifikasi.status_code) == (503, 503)
    # Tanpa RAG, /saran memakai catatan tabel 58 jenis, yang merupakan data asli.
    assert saran.status_code == 200
    assert saran.headers["x-sumber-saran"] == "tabel"
