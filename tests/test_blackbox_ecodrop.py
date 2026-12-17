"""Skenario black-box EcoDrop (laporan EcoDrop Tabel 3.6) pada API gabungan.

Masukan diadaptasi ke API gabungan: rekomendasi memakai GET /rekomendasi dengan
lat/lon/batas, pencarian per jenis lokasi memakai GET /lokasi-terdekat, dan
pengenalan foto memakai POST /identifikasi.
"""

import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image

# Titik di Jakarta Pusat (Monas) dan di Kota Bogor.
JAKPUS = {"lat": -6.1754, "lon": 106.8272}
BOGOR = {"lat": -6.5971, "lon": 106.8060}


def _semua_lokasi(data: dict) -> list[dict]:
    return [lokasi for kelompok in data["hasil"] for lokasi in kelompok["lokasi"]]


def _jenis_lokasi(data: dict) -> set[str]:
    return {kelompok["jenis_lokasi"] for kelompok in data["hasil"] if kelompok["lokasi"]}


def _terurut(lokasi: list[dict]) -> bool:
    jarak = [item["jarak_km"] for item in lokasi]
    return jarak == sorted(jarak)


def _rekomendasi(klien: TestClient, **param) -> tuple[int, dict]:
    respons = klien.get("/rekomendasi", params=param)
    return respons.status_code, respons.json()


def test_bb01_anorganik_plastic(klien: TestClient) -> None:
    kode, data = _rekomendasi(klien, label_12="plastic", confidence=0.92, **JAKPUS)
    assert (kode, data["status"]) == (200, "ok")
    lokasi = data["hasil"][0]["lokasi"]
    assert len(lokasi) == 5 and _terurut(lokasi)
    assert _jenis_lokasi(data) == {"bank_sampah"}


def test_bb02_anorganik_white_glass(klien: TestClient) -> None:
    kode, data = _rekomendasi(klien, label_12="white-glass", confidence=0.85, **JAKPUS)
    assert kode == 200 and _jenis_lokasi(data) == {"bank_sampah"}


def test_bb03_b3_battery(klien: TestClient) -> None:
    kode, data = _rekomendasi(klien, label_12="battery", confidence=0.88, **JAKPUS)
    assert kode == 200
    assert _jenis_lokasi(data) <= {"dropbox_ewaste", "collection_point_b3"}
    assert _semua_lokasi(data)


def test_bb04_residu_trash(klien: TestClient) -> None:
    kode, data = _rekomendasi(klien, label_12="trash", confidence=0.81, **JAKPUS)
    assert kode == 200 and _jenis_lokasi(data) == {"tps"}


@pytest.mark.parametrize("label", ["biological", "clothes"], ids=["BB-05", "BB-06"])
def test_bb05_bb06_tanpa_lokasi(klien: TestClient, label: str) -> None:
    kode, data = _rekomendasi(klien, label_12=label, **JAKPUS)
    assert (kode, data["status"]) == (200, "tanpa_lokasi")
    assert data["arahan"] and data["hasil"] == []


def test_bb07_confidence_di_bawah_ambang(klien: TestClient) -> None:
    kode, data = _rekomendasi(klien, label_12="paper", confidence=0.45, **JAKPUS)
    assert (kode, data["status"]) == (200, "perlu_konfirmasi")
    assert data["hasil"] == []


def test_bb08_confidence_rendah_sudah_dikonfirmasi(klien: TestClient) -> None:
    kode, data = _rekomendasi(
        klien, label_12="paper", confidence=0.45, dikonfirmasi=True, **JAKPUS
    )
    assert (kode, data["status"]) == (200, "ok")
    assert _jenis_lokasi(data) == {"bank_sampah"}


def test_bb09_jumlah_hasil(klien: TestClient) -> None:
    kode, data = _rekomendasi(klien, label_12="metal", batas=3, **JAKPUS)
    assert kode == 200 and len(data["hasil"][0]["lokasi"]) == 3


def test_bb10_radius_pencarian(klien: TestClient) -> None:
    kode, data = _rekomendasi(klien, label_12="battery", radius_km=0.5, **JAKPUS)
    assert kode == 200
    lokasi = _semua_lokasi(data)
    assert all(item["jarak_km"] <= 0.5 for item in lokasi)
    assert data["status"] == ("ok" if lokasi else "tidak_ditemukan")


@pytest.mark.parametrize(
    "param",
    [
        {"label_12": "kayu", **JAKPUS},
        {"label_12": "plastic", "lat": -95, "lon": 106.8},
        {"label_12": "plastic", "confidence": 1.5, **JAKPUS},
        {"label_12": "plastic", "lon": 106.8},
    ],
    ids=["BB-11", "BB-12", "BB-13", "BB-14"],
)
def test_bb11_bb14_validasi_masukan(klien: TestClient, param: dict) -> None:
    assert klien.get("/rekomendasi", params=param).status_code == 422


def test_bb15_lokasi_di_luar_jakarta(klien: TestClient) -> None:
    kode, data = _rekomendasi(klien, label_12="plastic", **BOGOR)
    assert (kode, data["status"]) == (200, "ok")
    assert data["peringatan"]


def test_bb16_pencarian_per_jenis_lokasi(klien: TestClient) -> None:
    respons = klien.get("/lokasi-terdekat", params={"jenis_lokasi": "tps", "batas": 5, **JAKPUS})
    data = respons.json()
    assert respons.status_code == 200
    assert len(data["lokasi"]) == 5 and _terurut(data["lokasi"])


def test_bb17_jenis_lokasi_tidak_valid(klien: TestClient) -> None:
    respons = klien.get("/lokasi-terdekat", params={"jenis_lokasi": "pasar", **JAKPUS})
    assert respons.status_code == 422


def test_bb18_daftar_label(klien: TestClient) -> None:
    respons = klien.get("/label")
    assert respons.status_code == 200
    assert len(respons.json()) == 12


def test_bb19_daftar_jenis(klien: TestClient) -> None:
    respons = klien.get("/jenis")
    assert respons.status_code == 200 and len(respons.json()) == 58


def test_bb20_kode_jenis_botol_plastik(klien: TestClient) -> None:
    kode, data = _rekomendasi(klien, kode_jenis="AN05", confidence=0.72, **JAKPUS)
    assert (kode, data["status"]) == (200, "ok")
    lokasi = data["hasil"][0]["lokasi"]
    assert len(lokasi) == 5 and _terurut(lokasi)


def test_bb21_kode_jenis_huruf_kecil(klien: TestClient) -> None:
    kode, data = _rekomendasi(klien, kode_jenis="ek05", **JAKPUS)
    assert kode == 200 and data["kode_jenis"] == "EK05"
    assert _jenis_lokasi(data) <= {"dropbox_ewaste", "collection_point_b3"}


def test_bb22_elektronik_besar(klien: TestClient) -> None:
    kode, data = _rekomendasi(klien, kode_jenis="EB03", **JAKPUS)
    assert kode == 200 and _jenis_lokasi(data) == {"collection_point_b3"}


def test_bb23_obat_kedaluwarsa(klien: TestClient) -> None:
    kode, data = _rekomendasi(klien, kode_jenis="LN02", **JAKPUS)
    assert kode == 200 and _jenis_lokasi(data) == {"tps"}
    assert "apotek" in data["arahan"]


def test_bb24_sisa_makanan(klien: TestClient) -> None:
    kode, data = _rekomendasi(klien, kode_jenis="OR01", **JAKPUS)
    assert (kode, data["status"]) == (200, "tanpa_lokasi")
    assert "kompos" in data["arahan"]


def test_bb25_pengenalan_foto_jpeg(klien: TestClient) -> None:
    berkas = io.BytesIO()
    Image.new("RGB", (640, 480), (200, 200, 220)).save(berkas, format="JPEG")
    respons = klien.post("/identifikasi", files={"potongan": ("foto.jpg", berkas.getvalue())})
    assert respons.status_code == 200
    peluang = [saran["peluang"] for saran in respons.json()["saran"]]
    assert len(peluang) == 3 and peluang == sorted(peluang, reverse=True)


def test_bb26_unggah_berkas_teks(klien: TestClient) -> None:
    respons = klien.post(
        "/identifikasi", files={"potongan": ("catatan.txt", b"bukan gambar", "text/plain")}
    )
    assert respons.status_code == 422
