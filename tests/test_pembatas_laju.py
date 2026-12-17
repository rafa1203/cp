from collections.abc import Callable, Iterator

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.services.pembatas_laju import (
    PembatasLaju,
    ambil_pembatas_inferensi,
    ambil_pembatas_umum,
)


class JamPalsu:
    def __init__(self) -> None:
        self.sekarang = 1000.0

    def __call__(self) -> float:
        return self.sekarang


def test_batas_per_klien_dan_jendela_geser() -> None:
    jam = JamPalsu()
    pembatas = PembatasLaju(2, jendela_detik=60, jam=jam)

    assert pembatas.catat("a") is None
    jam.sekarang += 10
    assert pembatas.catat("a") is None
    # Permintaan ketiga ditolak sampai permintaan pertama keluar dari jendela.
    assert pembatas.catat("a") == pytest.approx(50)
    # Klien lain punya kuota sendiri.
    assert pembatas.catat("b") is None

    jam.sekarang += 50
    assert pembatas.catat("a") is None
    assert pembatas.catat("a") == pytest.approx(10)


def test_permintaan_ditolak_tidak_dihitung() -> None:
    jam = JamPalsu()
    pembatas = PembatasLaju(1, jendela_detik=60, jam=jam)
    assert pembatas.catat("a") is None
    for _ in range(5):
        assert pembatas.catat("a") is not None
    jam.sekarang += 60
    assert pembatas.catat("a") is None


def test_batas_nol_berarti_tanpa_batas() -> None:
    pembatas = PembatasLaju(0)
    assert all(pembatas.catat("a") is None for _ in range(1000))


def test_catatan_alamat_lama_dibersihkan(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("app.services.pembatas_laju._BATAS_ALAMAT_TERCATAT", 3)
    jam = JamPalsu()
    pembatas = PembatasLaju(5, jendela_detik=60, jam=jam)
    for alamat in ("a", "b", "c"):
        pembatas.catat(alamat)
    jam.sekarang += 61
    pembatas.catat("d")
    assert set(pembatas._catatan) == {"d"}


@pytest.fixture
def pasang_pembatas() -> Iterator[Callable[[int, int], TestClient]]:
    """Memasang pembatas bersama dengan batas umum dan batas inferensi tertentu."""

    def pasang(umum: int, inferensi: int) -> TestClient:
        pembatas_umum, pembatas_inferensi = PembatasLaju(umum), PembatasLaju(inferensi)
        app.dependency_overrides[ambil_pembatas_umum] = lambda: pembatas_umum
        app.dependency_overrides[ambil_pembatas_inferensi] = lambda: pembatas_inferensi
        return TestClient(app)

    yield pasang
    app.dependency_overrides.clear()


def test_endpoint_inferensi_menjawab_429(
    pasang_pembatas: Callable[[int, int], TestClient],
) -> None:
    klien = pasang_pembatas(0, 2)
    for _ in range(2):
        assert klien.post("/saran", json={"kode_jenis": "AN01"}).status_code == 200
    respons = klien.post("/saran", json={"kode_jenis": "AN01"})
    assert respons.status_code == 429
    assert 1 <= int(respons.headers["Retry-After"]) <= 60
    assert respons.json()["detail"].startswith("Terlalu banyak permintaan.")

    # Endpoint ringan tidak ikut batas inferensi.
    assert klien.get("/jenis").status_code == 200


def test_batas_umum_berlaku_untuk_semua_endpoint(
    pasang_pembatas: Callable[[int, int], TestClient],
) -> None:
    klien = pasang_pembatas(1, 0)
    assert klien.get("/kesehatan").status_code == 200
    assert klien.get("/jenis").status_code == 429
