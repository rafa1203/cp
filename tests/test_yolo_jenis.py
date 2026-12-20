"""Tes pengenal jenis YOLO11s-cls (best.pt sebagai models/yolo_jenis.onnx), dengan model palsu maupun asli."""

import io
import logging
from collections.abc import Callable, Iterator

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.config import Pengaturan
from app.main import app
from app.schemas.umum import KelasYolo
from app.services import identifikasi
from app.services.identifikasi import (
    PengenalGabungan,
    ambil_pengenal_jenis,
    anggota_pengenal,
)
from app.services.openclip import PengenalOpenClip, VektorTeks
from app.services.taksonomi import ambil_jenis, ambil_pemetaan_yolo
from app.services.yolo_jenis import (
    KelasModelTidakCocok,
    PengenalYoloJenis,
    kode_dari_metadata,
    periksa_kode_kelas,
    praproses,
)

KODE = tuple(ambil_jenis())

# Memasang pengenal palsu dengan peluang tertentu, lalu mengembalikan klien.
type PasangKlien = Callable[[dict[str, float]], TestClient]


def _pengenal_palsu(peluang_per_kode: dict[str, float]) -> PengenalYoloJenis:
    """Pengenal dengan peluang tetap; kode lain berbagi sisa peluang secara merata."""
    sisa = (1 - sum(peluang_per_kode.values())) / (len(KODE) - len(peluang_per_kode))
    peluang = np.array([peluang_per_kode.get(k, sisa) for k in KODE], dtype=np.float32)
    return PengenalYoloJenis(lambda gambar: peluang, KODE)


def _png() -> bytes:
    berkas = io.BytesIO()
    Image.new("RGB", (320, 240), (90, 90, 90)).save(berkas, format="PNG")
    return berkas.getvalue()


def test_kenali_tiga_teratas_urut_menurun() -> None:
    pengenal = _pengenal_palsu({"AN16": 0.7, "AN17": 0.2, "B301": 0.05})
    teratas = pengenal.kenali(Image.new("RGB", (64, 64)))
    assert [kode for kode, _ in teratas] == ["AN16", "AN17", "B301"]
    assert teratas[0][1] == pytest.approx(0.7)


def test_kenali_dengan_kandidat_dinormalkan_ulang() -> None:
    pengenal = _pengenal_palsu({"EK05": 0.5, "AN16": 0.3, "AN17": 0.1})
    teratas = pengenal.kenali(Image.new("RGB", (64, 64)), kandidat=["AN16", "AN17"])
    assert [kode for kode, _ in teratas] == ["AN16", "AN17"]
    assert sum(p for _, p in teratas) == pytest.approx(1.0)
    assert teratas[0][1] == pytest.approx(0.75)


def test_kelas_model_di_luar_taksonomi_ditolak() -> None:
    with pytest.raises(KelasModelTidakCocok, match="XX99"):
        periksa_kode_kelas((*KODE[:-1], "XX99"))


def test_kode_kelas_dibaca_dari_metadata_onnx() -> None:
    assert kode_dari_metadata("{0: 'an01', 1: 'B301 '}") == ("AN01", "B301")


def test_praproses_sama_dengan_classify_transforms() -> None:
    # Sisi terpendek menjadi 224, lalu dipotong di tengah. Pita merah di kiri dan
    # biru di kanan terbuang, jadi hanya bagian hijau di tengah yang tersisa.
    gambar = Image.new("RGB", (600, 300), (0, 255, 0))
    gambar.paste((255, 0, 0), (0, 0, 140, 300))
    gambar.paste((0, 0, 255), (460, 0, 600, 300))
    larik = praproses(gambar)
    assert larik.shape == (1, 3, 224, 224) and larik.dtype == np.float32
    assert larik.min() >= 0 and larik.max() <= 1
    assert larik[0, 1].mean() == pytest.approx(1.0) and larik[0, 0].max() == 0


def test_jenis_yang_tidak_dikenal_model_dicatat(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING):
        periksa_kode_kelas(KODE[:-2])
    assert KODE[-1] in caplog.text and KODE[-2] in caplog.text


@pytest.fixture
def klien_yolo_jenis() -> Iterator[PasangKlien]:
    def pasang(peluang_per_kode: dict[str, float]) -> TestClient:
        pengenal = _pengenal_palsu(peluang_per_kode)
        app.dependency_overrides[ambil_pengenal_jenis] = lambda: pengenal
        return TestClient(app)

    yield pasang
    app.dependency_overrides.clear()


def test_peluang_di_atas_ambang_langsung_terpilih(klien_yolo_jenis: PasangKlien) -> None:
    klien = klien_yolo_jenis({"AN16": 0.81, "AN17": 0.1})
    data = klien.post("/identifikasi", files={"potongan": ("a.png", _png())}).json()
    assert data["status"] == "terpilih"
    assert data["saran"][0] == {
        "kode_jenis": "AN16",
        "nama": "Botol kaca",
        "kelompok": "anorganik",
        "kelompok_pemilahan": "anorganik",
        "peluang": 0.81,
    }


def test_peluang_di_bawah_ambang_perlu_konfirmasi(klien_yolo_jenis: PasangKlien) -> None:
    klien = klien_yolo_jenis({"AN05": 0.45, "AN06": 0.35, "AN09": 0.1})
    data = klien.post("/pindai", files={"foto": ("a.png", _png())}).json()
    identifikasi = data["objek"][0]["identifikasi"]
    assert identifikasi["status"] == "perlu_konfirmasi"
    assert [s["kode_jenis"] for s in identifikasi["saran"]] == ["AN05", "AN06", "AN09"]


def test_kesehatan_melaporkan_yolo_klasifikasi(klien_yolo_jenis: PasangKlien) -> None:
    modul = klien_yolo_jenis({"AN01": 0.9}).get("/kesehatan").json()["modul"]
    assert modul["yolo_klasifikasi"] == "asli"
    assert modul["openclip"] == "tidak_dipakai"


# ------------------------------------------------- gabungan dengan OpenCLIP


def test_gabungan_merata_ratakan_peluang() -> None:
    yolo = _pengenal_palsu({"B308": 0.9, "AN04": 0.02})
    pembanding = _pengenal_palsu({"AN04": 0.7, "B308": 0.05})
    teratas = PengenalGabungan(yolo, pembanding).kenali(Image.new("RGB", (64, 64)))
    assert [kode for kode, _ in teratas] == ["B308", "AN04", teratas[2][0]]
    assert teratas[0][1] == pytest.approx((0.9 + 0.05) / 2)
    assert teratas[1][1] == pytest.approx((0.02 + 0.7) / 2)


def test_gabungan_berbobot() -> None:
    yolo = _pengenal_palsu({"B308": 0.9})
    pembanding = _pengenal_palsu({"AN04": 0.9})
    gabungan = PengenalGabungan(yolo, pembanding, bobot=(1, 2))
    assert gabungan.bobot == pytest.approx((1 / 3, 2 / 3))
    teratas = gabungan.kenali(Image.new("RGB", (64, 64)))
    assert teratas[0][0] == "AN04"
    assert teratas[0][1] == pytest.approx(0.9 * 2 / 3 + (0.1 / (len(KODE) - 1)) / 3)
    with pytest.raises(ValueError):
        PengenalGabungan(yolo, pembanding, bobot=(1,))


def test_gabungan_mengikuti_penyaringan_kandidat() -> None:
    yolo = _pengenal_palsu({"EK01": 0.8, "AN16": 0.1})
    pembanding = _pengenal_palsu({"AN17": 0.6, "AN16": 0.3})
    teratas = PengenalGabungan(yolo, pembanding).kenali(
        Image.new("RGB", (64, 64)), kandidat=["AN16", "AN17"]
    )
    assert {kode for kode, _ in teratas} == {"AN16", "AN17"}
    assert sum(peluang for _, peluang in teratas) == pytest.approx(1.0)


def test_tebakan_yakin_satu_model_menjadi_perlu_konfirmasi(
    klien_yolo_jenis: PasangKlien,
) -> None:
    # Kasus dus kecil: best.pt yakin 90% termometer, OpenCLIP menilai kertas karton.
    yolo = _pengenal_palsu({"B308": 0.9})
    pembanding = _pengenal_palsu({"AN04": 0.6, "AN03": 0.3})
    app.dependency_overrides[ambil_pengenal_jenis] = lambda: PengenalGabungan(yolo, pembanding)
    data = TestClient(app).post("/pindai", files={"foto": ("a.png", _png())}).json()
    identifikasi = data["objek"][0]["identifikasi"]
    assert identifikasi["status"] == "perlu_konfirmasi"
    assert "AN04" in [s["kode_jenis"] for s in identifikasi["saran"]]


def test_kesehatan_melaporkan_kedua_model_gabungan(klien_yolo_jenis: PasangKlien) -> None:
    vektor = np.eye(len(KODE), dtype=np.float32)
    pembanding = PengenalOpenClip(
        lambda _: vektor[[0]], VektorTeks(KODE, vektor, np.arange(len(KODE)), 100.0)
    )
    gabungan = PengenalGabungan(_pengenal_palsu({"AN01": 0.9}), pembanding)
    app.dependency_overrides[ambil_pengenal_jenis] = lambda: gabungan
    modul = TestClient(app).get("/kesehatan").json()["modul"]
    assert (modul["yolo_klasifikasi"], modul["openclip"]) == ("asli", "asli")


def test_pemilihan_pengenal_menurut_pengaturan(monkeypatch: pytest.MonkeyPatch) -> None:
    yolo = _pengenal_palsu({"AN01": 0.9})
    pembanding = _pengenal_palsu({"AN01": 0.8})
    monkeypatch.setattr(identifikasi.yolo_jenis, "muat_pengenal", lambda _: yolo)
    monkeypatch.setattr(identifikasi.openclip, "muat_pengenal", lambda _: pembanding)
    pilih = identifikasi.ambil_pengenal_jenis.__wrapped__

    monkeypatch.setattr(identifikasi, "ambil_pengaturan", lambda: Pengaturan(bobot_best_pt=0.25))
    gabungan = pilih()
    assert anggota_pengenal(gabungan) == (yolo, pembanding)
    assert gabungan.bobot == pytest.approx((0.25, 0.75))

    monkeypatch.setattr(
        identifikasi, "ambil_pengaturan", lambda: Pengaturan(pengenal_gabungan=False)
    )
    assert pilih() is yolo

    # OpenCLIP tidak ada: best.pt saja, tanpa menghentikan server.
    monkeypatch.setattr(identifikasi, "ambil_pengaturan", lambda: Pengaturan())
    monkeypatch.setattr(identifikasi.openclip, "muat_pengenal", lambda _: None)
    assert pilih() is yolo


# ---------------------------------------------------------- model asli


@pytest.fixture
def pengenal_asli() -> PengenalYoloJenis:
    """YOLO11s-cls asli (yolo_jenis.onnx), baik dipakai sendiri maupun digabung dengan OpenCLIP."""
    for pengenal in anggota_pengenal(ambil_pengenal_jenis()):
        if isinstance(pengenal, PengenalYoloJenis):
            return pengenal
    pytest.skip("models/yolo_jenis.onnx belum ada.")


def test_model_asli_memuat_58_kode_taksonomi(pengenal_asli: PengenalYoloJenis) -> None:
    assert sorted(pengenal_asli.kode) == sorted(KODE)


def test_model_asli_mengikuti_penyaringan_kandidat_yolo(pengenal_asli: PengenalYoloJenis) -> None:
    respons = TestClient(app).post(
        "/identifikasi", files={"potongan": ("a.png", _png())}, data={"kelas_yolo": "kaca"}
    )
    assert respons.status_code == 200
    data = respons.json()
    assert data["kandidat_dibatasi"] is True
    assert {s["kode_jenis"] for s in data["saran"]} <= set(ambil_pemetaan_yolo()[KelasYolo.kaca])


def test_model_asli_tidak_mengganti_pil_image_open(pengenal_asli: PengenalYoloJenis) -> None:
    # Ultralytics dulu mengganti PIL.Image.open saat diimpor. Server tidak lagi memuat
    # Ultralytics, dan unggahan bukan gambar harus tetap ditolak dengan 422.
    assert Image.open.__module__ == "PIL.Image"
    respons = TestClient(app).post("/pindai", files={"foto": ("a.txt", b"bukan gambar")})
    assert respons.status_code == 422
