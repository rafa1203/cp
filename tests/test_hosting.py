"""Tes kesiapan hosting: halaman depan, mode produksi, dan scripts/siapkan_space.py."""

import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import Pengaturan, ambil_pengaturan
from app.main import app
from scripts import siapkan_space


def test_halaman_depan_menampilkan_status_dan_alamat_publik(klien: TestClient) -> None:
    respons = klien.get("/", headers={"x-forwarded-proto": "https", "x-forwarded-host": "ecodrop.hf.space"})
    assert respons.status_code == 200
    assert respons.headers["content-type"].startswith("text/html")
    assert "https://ecodrop.hf.space" in respons.text
    assert "Pengenal 58 jenis" in respons.text
    assert "3.127" in respons.text
    for tautan in ('href="/docs"', 'href="/kesehatan"', 'href="/admin"'):
        assert tautan in respons.text
    # Halaman Space Hugging Face menampilkan halaman ini di iframe.
    assert "frame-ancestors" not in respons.headers["content-security-policy"]
    assert "/" not in app.openapi()["paths"]


def test_halaman_depan_tanpa_proxy_memakai_alamat_permintaan(klien: TestClient) -> None:
    assert "http://testserver" in klien.get("/").text


def test_saran_tanpa_rag_tetap_memakai_tabel_di_mode_produksi(klien: TestClient) -> None:
    # Di image Docker IZINKAN_DATA_TIRUAN=false. Catatan tabel adalah data asli,
    # jadi /saran tetap menjawab saat RAG mati (misalnya kuota Gemini habis).
    app.dependency_overrides[ambil_pengaturan] = lambda: Pengaturan(izinkan_data_tiruan=False)
    respons = klien.post("/saran", json={"kode_jenis": "AN05"})
    assert respons.status_code == 200
    assert respons.headers["x-sumber-saran"] == "tabel"
    assert respons.json()["kode_jenis"] == "AN05"


def test_berkas_space_hanya_yang_dibutuhkan_image() -> None:
    berkas = set(siapkan_space.daftar_berkas())
    for wajib in ("Dockerfile", "pyproject.toml", "app/main.py", "data/jenis_sampah.csv", "models/manifest.json"):
        assert wajib in berkas
    assert "scripts/unduh_model.py" in berkas
    for jalur in berkas:
        assert not jalur.startswith(("tests/", "models/best.pt", "data/chroma/", "data/indeks_rag/", "data/admin/"))
        assert not Path(jalur).name.startswith(".env")
    assert "scripts/siapkan_space.py" not in berkas


def test_pemeriksaan_rahasia(tmp_path: Path) -> None:
    # Kunci palsu dirakit saat tes berjalan agar pemindai rahasia repo tidak terpicu.
    (tmp_path / "bocor.py").write_text('KUNCI = "' + "AI" + "za" + "x" * 35 + '"\n', encoding="utf-8")
    (tmp_path / ".env").write_text("RAG_AKTIF=true\n", encoding="utf-8")
    (tmp_path / "Dockerfile").write_text(
        'RUN MODEL_TOKEN="$(cat /run/secrets/HF_TOKEN)" python unduh.py\n', encoding="utf-8"
    )
    (tmp_path / "README.md").write_text("| `GEMINI_API_KEY` | Secret | kunci Gemini |\n", encoding="utf-8")
    temuan = siapkan_space.periksa_rahasia(tmp_path)
    assert sorted(temuan) == [".env: berkas .env", "bocor.py: kunci Google API"]


def test_siapkan_space_menulis_folder_repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    keluaran = tmp_path / "space"
    monkeypatch.setattr(sys, "argv", ["siapkan_space.py", "--space", "uji/ecodrop", "--keluaran", str(keluaran)])
    assert siapkan_space.main() == 0
    readme = (keluaran / "README.md").read_text(encoding="utf-8")
    assert "sdk: docker" in readme and "app_port: 8000" in readme
    assert "https://huggingface.co/uji/ecodrop-terpadu-model/resolve/main" in readme
    assert "https://uji-ecodrop.hf.space/admin" in readme
    # Berkas teks selalu LF, walaupun folder kerja Windows berisi CRLF.
    for berkas in ("Dockerfile", "app/services/taksonomi.py", "data/jenis_sampah.csv"):
        assert b"\r\n" not in (keluaran / berkas).read_bytes(), berkas
    assert not (keluaran / "tests").exists()
    # Menjalankan ulang menimpa folder buatan skrip sendiri...
    assert siapkan_space.main() == 0
    # ...tetapi tidak menghapus folder lain yang sudah berisi.
    lain = tmp_path / "lain"
    lain.mkdir()
    (lain / "penting.txt").write_text("jangan dihapus", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["siapkan_space.py", "--keluaran", str(lain)])
    with pytest.raises(SystemExit):
        siapkan_space.main()
    assert (lain / "penting.txt").is_file()


ASAL_WEB = "https://ecodrop-uji.netlify.app"


def test_cors_untuk_versi_web(klien: TestClient) -> None:
    # Preflight untuk POST JSON dari versi web di Netlify.
    preflight = klien.options(
        "/saran",
        headers={
            "origin": ASAL_WEB,
            "access-control-request-method": "POST",
            "access-control-request-headers": "content-type",
        },
    )
    assert preflight.status_code == 200
    assert preflight.headers["access-control-allow-origin"] == ASAL_WEB
    # Aplikasi membaca X-Sumber-Saran, jadi header itu harus diekspos.
    saran = klien.post("/saran", json={"kode_jenis": "AN05"}, headers={"origin": ASAL_WEB})
    assert saran.headers["access-control-allow-origin"] == ASAL_WEB
    assert "x-sumber-saran" in saran.headers["access-control-expose-headers"].lower()
    # Tanpa cookie: panel admin tidak bisa dipakai situs lain lewat CORS.
    assert "access-control-allow-credentials" not in saran.headers


def test_cors_menolak_origin_lain(klien: TestClient) -> None:
    preflight = klien.options(
        "/saran",
        headers={"origin": "https://situs-lain.example", "access-control-request-method": "POST"},
    )
    assert preflight.status_code == 400
    biasa = klien.get("/jenis", headers={"origin": "https://situs-lain.example"})
    assert biasa.status_code == 200
    assert "access-control-allow-origin" not in biasa.headers
