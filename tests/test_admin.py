"""Tes panel admin /admin: login, lokasi setor, basis pengetahuan, statistik."""

import sqlite3
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import ambil_pengaturan
from app.main import app
from app.routers.admin import DirektoriSumber, ambil_direktori_sumber, ambil_pembatas_login
from app.services import rag
from app.services.admin_auth import baca_token, buat_token, cocokkan_sandi, hash_sandi
from app.services.lokasi_admin import ambil_penyimpan_lokasi
from app.services.rekomendasi import ambil_lokasi
from app.services.statistik import PencatatStatistik, ambil_pencatat

SANDI = "sandi-uji-panel"
KUNCI = b"kunci-uji"

# Koordinat persis BS0001 (Bank Sampah Anggrek 07); lihat test_endpoint.py.
LAT_BS0001, LON_BS0001 = -6.1649746, 106.724

ISIAN_LOKASI = {
    "nama": "Bank Sampah Uji Admin",
    "jenis_lokasi": "bank_sampah",
    "kota": "Jakarta Pusat",
    "kecamatan": "Gambir",
    "kelurahan": "",
    "alamat": "Jalan Uji 1",
    "latitude": "-6.1754",
    "longitude": "106.8272",
    "akurasi": "tepat",
    "keterangan": "",
    "jam_buka": "",
}

SUMBER_SAH = """---
id: uji_sumber
judul: Dokumen Uji
singkatan: Uji
tautan: https://contoh.go.id/uji
diakses: 2026-12-17
---

## Pasal 1
kelompok: anorganik
kode_jenis: AN05

Botol plastik dibilas sebelum disetor ke bank sampah.
"""


def _kosongkan_cache() -> None:
    for fungsi in (ambil_pengaturan, ambil_penyimpan_lokasi, ambil_lokasi, ambil_pembatas_login):
        fungsi.cache_clear()


@pytest.fixture
def lingkungan_admin(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """Login admin aktif dan basis data admin di folder sementara."""
    # Iterasi kecil agar tes cepat; jumlah iterasi tersimpan di dalam hash.
    monkeypatch.setenv("ADMIN_SANDI_HASH", hash_sandi(SANDI, iterasi=1_000))
    monkeypatch.setenv("ADMIN_NAMA", "admin")
    monkeypatch.setenv("BERKAS_DATA_ADMIN", str(tmp_path / "admin.sqlite3"))
    _kosongkan_cache()
    yield tmp_path
    monkeypatch.undo()
    _kosongkan_cache()


@pytest.fixture
def klien_admin(klien: TestClient, lingkungan_admin: Path) -> TestClient:
    respons = klien.post("/admin/masuk", data={"nama": "admin", "sandi": SANDI}, follow_redirects=False)
    assert respons.status_code == 303
    return klien


def _lokasi_terdekat(klien: TestClient, kode: str, lat: float, lon: float) -> dict:
    data = klien.get("/rekomendasi", params={"kode_jenis": kode, "lat": lat, "lon": lon}).json()
    return data["hasil"][0]["lokasi"][0]


# ------------------------------------------------------------------ sandi, token


def test_hash_sandi_cocok_dan_tahan_format_rusak() -> None:
    tersimpan = hash_sandi("rahasia", iterasi=1_000)
    assert tersimpan.startswith("pbkdf2_sha256:1000:")
    assert cocokkan_sandi("rahasia", tersimpan)
    assert not cocokkan_sandi("Rahasia", tersimpan)
    # Garam acak: hash yang sama tidak pernah dihasilkan dua kali.
    assert hash_sandi("rahasia", iterasi=1_000) != tersimpan
    for rusak in ("", "abc", "md5:1:a:b", "pbkdf2_sha256:x:a:b"):
        assert not cocokkan_sandi("rahasia", rusak)


def test_token_sesi_kedaluwarsa_dan_tanda_tangan() -> None:
    token = buat_token("admin", KUNCI, 3600, jam=lambda: 1_000.0)
    assert baca_token(token, KUNCI, jam=lambda: 2_000.0) == "admin"
    assert baca_token(token, KUNCI, jam=lambda: 4_601.0) is None
    assert baca_token(token, b"kunci-lain", jam=lambda: 2_000.0) is None
    isi, _, tanda = token.partition(".")
    palsu = buat_token("penyusup", KUNCI, 3600, jam=lambda: 1_000.0).partition(".")[0]
    assert baca_token(f"{palsu}.{tanda}", KUNCI, jam=lambda: 2_000.0) is None
    for rusak in ("", "tanpa-titik", f"{isi}.", f".{tanda}"):
        assert baca_token(rusak, KUNCI) is None


# ------------------------------------------------------------------------ login


@pytest.mark.parametrize("path", ["/admin", "/admin/statistik", "/admin/lokasi", "/admin/pengetahuan"])
def test_halaman_admin_mengarahkan_ke_login(klien: TestClient, path: str) -> None:
    respons = klien.get(path, follow_redirects=False)
    assert respons.status_code == 303
    assert respons.headers["location"] == "/admin/masuk"


def test_aksi_admin_tanpa_login_tidak_mengubah_apa_pun(klien: TestClient, lingkungan_admin: Path) -> None:
    respons = klien.post("/admin/lokasi/BS0001/nonaktifkan", follow_redirects=False)
    assert respons.status_code == 303
    assert _lokasi_terdekat(klien, "AN01", LAT_BS0001, LON_BS0001)["id"] == "BS0001"


def test_login_mati_tanpa_hash_sandi(klien: TestClient) -> None:
    halaman = klien.get("/admin/masuk")
    assert halaman.status_code == 200
    assert "buat_sandi_admin.py" in halaman.text
    respons = klien.post("/admin/masuk", data={"nama": "admin", "sandi": "apa saja"})
    assert respons.status_code == 503


def test_login_salah_benar_dan_keluar(klien: TestClient, lingkungan_admin: Path) -> None:
    for nama, sandi in (("admin", "salah"), ("bukan-admin", SANDI)):
        salah = klien.post("/admin/masuk", data={"nama": nama, "sandi": sandi})
        assert salah.status_code == 401
        assert "Nama atau sandi salah" in salah.text

    benar = klien.post("/admin/masuk", data={"nama": "admin", "sandi": SANDI}, follow_redirects=False)
    assert benar.status_code == 303
    assert benar.headers["location"] == "/admin"
    cookie = benar.headers["set-cookie"].lower()
    assert "httponly" in cookie and "samesite=strict" in cookie and "path=/admin" in cookie

    ringkasan = klien.get("/admin")
    assert ringkasan.status_code == 200
    assert ringkasan.headers["cache-control"] == "no-store"
    assert ringkasan.headers["x-frame-options"] == "DENY"
    # Halaman login langsung diteruskan jika sudah masuk.
    assert klien.get("/admin/masuk", follow_redirects=False).headers["location"] == "/admin"

    klien.post("/admin/keluar")
    assert klien.get("/admin", follow_redirects=False).status_code == 303


def test_cookie_palsu_ditolak(klien: TestClient, lingkungan_admin: Path) -> None:
    klien.cookies.set("sesi_admin", buat_token("admin", b"kunci-penyerang", 3600), path="/admin")
    assert klien.get("/admin", follow_redirects=False).status_code == 303


def test_percobaan_login_dibatasi(
    klien: TestClient, lingkungan_admin: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ADMIN_BATAS_LOGIN_PER_MENIT", "2")
    _kosongkan_cache()
    for _ in range(2):
        assert klien.post("/admin/masuk", data={"nama": "admin", "sandi": "salah"}).status_code == 401
    # Sandi benar pun ditolak sampai jendela satu menit lewat.
    dibatasi = klien.post("/admin/masuk", data={"nama": "admin", "sandi": SANDI})
    assert dibatasi.status_code == 429
    assert "Terlalu banyak percobaan" in dibatasi.text


def test_post_dari_situs_lain_ditolak(klien_admin: TestClient) -> None:
    asing = {"origin": "http://situs-jahat.example"}
    assert klien_admin.post("/admin/lokasi/BS0001/nonaktifkan", headers=asing).status_code == 403
    assert klien_admin.post("/admin/statistik/hapus", headers={"origin": "null"}).status_code == 403
    login = klien_admin.post("/admin/masuk", data={"nama": "admin", "sandi": SANDI}, headers=asing)
    assert login.status_code == 403
    # Dari halaman admin sendiri tetap diterima.
    sendiri = klien_admin.post(
        "/admin/lokasi/BS0001/nonaktifkan",
        headers={"origin": "http://testserver"},
        follow_redirects=False,
    )
    assert sendiri.status_code == 303


def test_origin_publik_di_belakang_proxy_diterima(klien_admin: TestClient) -> None:
    # Proxy hosting bisa meneruskan Host internal; alamat publik ada di X-Forwarded-Host.
    publik = {"origin": "https://ecodrop.hf.space", "host": "10.0.0.5:8000", "x-forwarded-host": "ecodrop.hf.space"}
    respons = klien_admin.post("/admin/lokasi/BS0001/nonaktifkan", headers=publik, follow_redirects=False)
    assert respons.status_code == 303
    # Header itu tidak membuat Origin situs lain diterima.
    palsu = {"origin": "https://situs-jahat.example", "x-forwarded-host": "ecodrop.hf.space"}
    assert klien_admin.post("/admin/lokasi/BS0001/aktifkan", headers=palsu).status_code == 403


# ------------------------------------------------------------------- ringkasan


def test_ringkasan_dan_bangun_ulang_rag(klien_admin: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    halaman = klien_admin.get("/admin")
    assert halaman.status_code == 200
    assert "RAG" in halaman.text

    monkeypatch.setattr(rag, "bangun_ulang_penasihat", lambda: None)
    gagal = klien_admin.post("/admin/rag/bangun-ulang", follow_redirects=False)
    assert gagal.headers["location"] == "/admin?pesan=rag_gagal"
    assert "RAG belum aktif" in klien_admin.get(gagal.headers["location"]).text

    monkeypatch.setattr(rag, "bangun_ulang_penasihat", lambda: object())
    berhasil = klien_admin.post("/admin/rag/bangun-ulang", follow_redirects=False)
    assert berhasil.headers["location"] == "/admin?pesan=rag_aktif"


def test_pesan_hanya_dari_daftar_kode(klien_admin: TestClient) -> None:
    halaman = klien_admin.get("/admin", params={"pesan": "<script>alert(1)</script>"})
    assert halaman.status_code == 200
    assert "<script>alert(1)</script>" not in halaman.text


# ----------------------------------------------------------------------- lokasi


def test_nonaktifkan_dan_ubah_lokasi_tercermin_di_rekomendasi(klien_admin: TestClient) -> None:
    klien = klien_admin
    assert _lokasi_terdekat(klien, "AN01", LAT_BS0001, LON_BS0001)["id"] == "BS0001"

    klien.post("/admin/lokasi/BS0001/nonaktifkan")
    assert _lokasi_terdekat(klien, "AN01", LAT_BS0001, LON_BS0001)["id"] != "BS0001"
    assert "BS0001" in klien.get("/admin/lokasi", params={"status": "nonaktif"}).text

    klien.post("/admin/lokasi/BS0001/aktifkan")
    assert _lokasi_terdekat(klien, "AN01", LAT_BS0001, LON_BS0001)["id"] == "BS0001"

    formulir = klien.get("/admin/lokasi/BS0001")
    assert formulir.status_code == 200 and "Anggrek 07" in formulir.text
    isian = {
        **ISIAN_LOKASI,
        "nama": "Anggrek 07 (diperbarui)",
        "kota": "Jakarta Barat",
        "kecamatan": "Cengkareng",
        "latitude": str(LAT_BS0001),
        "longitude": str(LON_BS0001),
        "jam_buka": "Sabtu 08.00-11.00",
    }
    disimpan = klien.post("/admin/lokasi/BS0001", data=isian, follow_redirects=False)
    assert disimpan.headers["location"] == "/admin/lokasi/BS0001?pesan=lokasi_disimpan"
    terdekat = _lokasi_terdekat(klien, "AN01", LAT_BS0001, LON_BS0001)
    assert (terdekat["id"], terdekat["nama"], terdekat["jam_buka"]) == (
        "BS0001", "Anggrek 07 (diperbarui)", "Sabtu 08.00-11.00",
    )

    klien.post("/admin/lokasi/BS0001/kembalikan")
    terdekat = _lokasi_terdekat(klien, "AN01", LAT_BS0001, LON_BS0001)
    assert (terdekat["nama"], terdekat["jam_buka"]) == ("Anggrek 07", None)


def test_tambah_lokasi_baru_dan_hapus(klien_admin: TestClient) -> None:
    klien = klien_admin
    # Koma desimal dari formulir diterima.
    isian = {**ISIAN_LOKASI, "latitude": "-6,1754", "longitude": "106,8272"}
    respons = klien.post("/admin/lokasi/baru", data=isian, follow_redirects=False)
    assert respons.status_code == 303
    assert respons.headers["location"] == "/admin/lokasi/ADM0001?pesan=lokasi_ditambah"

    terdekat = _lokasi_terdekat(klien, "AN01", -6.1754, 106.8272)
    assert (terdekat["id"], terdekat["jarak_km"], terdekat["kota"]) == ("ADM0001", 0.0, "Jakarta Pusat")
    assert "ADM0001" in klien.get("/admin/lokasi", params={"status": "baru"}).text
    assert "ADM0001" in klien.get("/admin/lokasi", params={"q": "uji admin"}).text

    kedua = klien.post("/admin/lokasi/baru", data=isian, follow_redirects=False)
    assert kedua.headers["location"].startswith("/admin/lokasi/ADM0002")

    # Menghapus lokasi baru kembali ke daftar, dan lokasinya hilang dari rekomendasi.
    for id_lokasi in ("ADM0001", "ADM0002"):
        hapus = klien.post(f"/admin/lokasi/{id_lokasi}/kembalikan", follow_redirects=False)
        assert hapus.headers["location"] == "/admin/lokasi?pesan=lokasi_dikembalikan"
    assert not _lokasi_terdekat(klien, "AN01", -6.1754, 106.8272)["id"].startswith("ADM")
    assert klien.get("/admin/lokasi/ADM0001").status_code == 404


@pytest.mark.parametrize(
    ("ubah", "pesan"),
    [
        ({"latitude": "-7.5"}, "Latitude harus berada di dalam lima kota administrasi DKI Jakarta"),
        ({"longitude": "bukan angka"}, "Longitude harus berupa angka"),
        ({"nama": "   "}, "Nama wajib diisi"),
        ({"kota": "Kepulauan Seribu"}, "Kota tidak sah"),
    ],
)
def test_isian_lokasi_tidak_sah(klien_admin: TestClient, ubah: dict[str, str], pesan: str) -> None:
    respons = klien_admin.post("/admin/lokasi/baru", data={**ISIAN_LOKASI, **ubah})
    assert respons.status_code == 422
    assert pesan in respons.text
    assert "ADM0001" not in klien_admin.get("/admin/lokasi", params={"status": "baru"}).text


def test_lokasi_tidak_dikenal(klien_admin: TestClient) -> None:
    assert klien_admin.get("/admin/lokasi/TIDAKADA").status_code == 404
    assert klien_admin.post("/admin/lokasi/TIDAKADA/nonaktifkan").status_code == 404


# ------------------------------------------------------------ basis pengetahuan


@pytest.fixture
def direktori_sumber(tmp_path: Path) -> DirektoriSumber:
    direktori = DirektoriSumber(tmp_path / "sumber", tmp_path / "sumber_nonaktif")
    direktori.aktif.mkdir()
    app.dependency_overrides[ambil_direktori_sumber] = lambda: direktori
    return direktori


def _unggah(klien: TestClient, nama: str, teks: str, ganti: bool = False):
    return klien.post(
        "/admin/pengetahuan/unggah",
        files={"berkas": (nama, teks.encode("utf-8"), "text/markdown")},
        data={"ganti": "true"} if ganti else {},
        follow_redirects=False,
    )


def test_unggah_dan_kelola_sumber(klien_admin: TestClient, direktori_sumber: DirektoriSumber) -> None:
    klien = klien_admin
    respons = _unggah(klien, "uji_sumber.md", SUMBER_SAH)
    assert respons.status_code == 303
    # RAG mati di tes, jadi basis pengetahuan dimuat ulang tanpa indeks.
    assert respons.headers["location"] == "/admin/pengetahuan?pesan=sumber_diunggah_tanpa_rag"
    assert (direktori_sumber.aktif / "uji_sumber.md").read_text(encoding="utf-8") == SUMBER_SAH

    daftar = klien.get("/admin/pengetahuan")
    assert daftar.status_code == 200 and "uji_sumber.md" in daftar.text
    detail = klien.get("/admin/pengetahuan/uji_sumber.md")
    assert detail.status_code == 200 and "Pasal 1" in detail.text and "AN05" in detail.text
    unduh = klien.get("/admin/pengetahuan/uji_sumber.md/unduh")
    assert unduh.text == SUMBER_SAH

    # Nama sama tanpa centang ganti ditolak; dengan centang ditimpa.
    ganda = _unggah(klien, "uji_sumber.md", SUMBER_SAH.replace("dibilas", "dicuci"))
    assert ganda.status_code == 422 and "sudah ada" in ganda.text
    assert _unggah(klien, "uji_sumber.md", SUMBER_SAH.replace("dibilas", "dicuci"), ganti=True).status_code == 303
    assert "dicuci" in (direktori_sumber.aktif / "uji_sumber.md").read_text(encoding="utf-8")

    klien.post("/admin/pengetahuan/uji_sumber.md/nonaktifkan")
    assert not (direktori_sumber.aktif / "uji_sumber.md").exists()
    assert (direktori_sumber.nonaktif / "uji_sumber.md").exists()
    assert klien.get("/admin/pengetahuan/uji_sumber.md").status_code == 200

    klien.post("/admin/pengetahuan/uji_sumber.md/aktifkan")
    assert (direktori_sumber.aktif / "uji_sumber.md").exists()
    assert not (direktori_sumber.nonaktif / "uji_sumber.md").exists()


@pytest.mark.parametrize(
    ("nama", "teks", "pesan"),
    [
        ("../keluar.md", SUMBER_SAH, "Nama berkas harus"),
        ("Huruf Besar.md", SUMBER_SAH, "Nama berkas harus"),
        ("readme.md", SUMBER_SAH, "Nama berkas harus"),
        ("catatan.txt", SUMBER_SAH, "Nama berkas harus"),
        ("tanpa_kepala.md", "## Pasal 1\nkelompok: anorganik\n\nTeks.\n", "kepala berkas"),
        ("kode_salah.md", SUMBER_SAH.replace("AN05", "ZZ99"), "tidak ada di 58 jenis"),
        ("kelompok_salah.md", SUMBER_SAH.replace("kelompok: anorganik", "kelompok: organik"), "tidak tercantum"),
    ],
)
def test_unggah_sumber_tidak_sah(
    klien_admin: TestClient, direktori_sumber: DirektoriSumber, nama: str, teks: str, pesan: str
) -> None:
    respons = _unggah(klien_admin, nama, teks)
    assert respons.status_code == 422
    assert pesan in respons.text
    assert list(direktori_sumber.aktif.iterdir()) == []


def test_unggah_sumber_dengan_id_bentrok(klien_admin: TestClient, direktori_sumber: DirektoriSumber) -> None:
    assert _unggah(klien_admin, "pertama.md", SUMBER_SAH).status_code == 303
    respons = _unggah(klien_admin, "kedua.md", SUMBER_SAH)
    assert respons.status_code == 422
    assert "id potongan sudah dipakai" in respons.text
    assert not (direktori_sumber.aktif / "kedua.md").exists()


def test_unggah_sumber_terlalu_besar_atau_bukan_utf8(
    klien_admin: TestClient, direktori_sumber: DirektoriSumber
) -> None:
    besar = SUMBER_SAH + "x" * (512 * 1024)
    assert "lebih dari 512 KB" in _unggah(klien_admin, "besar.md", besar).text
    bukan_utf8 = klien_admin.post(
        "/admin/pengetahuan/unggah", files={"berkas": ("latin.md", "caf\xe9".encode("latin-1"))}
    )
    assert bukan_utf8.status_code == 422 and "UTF-8" in bukan_utf8.text


def test_sumber_dengan_nama_tidak_sah_tidak_bisa_dibuka(
    klien_admin: TestClient, direktori_sumber: DirektoriSumber
) -> None:
    for nama in ("readme.md", "..%2Fconftest.py", "tidak_ada.md"):
        assert klien_admin.get(f"/admin/pengetahuan/{nama}").status_code == 404


# -------------------------------------------------------------------- statistik


@pytest.fixture
def pencatat(tmp_path: Path) -> PencatatStatistik:
    pencatat = PencatatStatistik(tmp_path / "statistik.sqlite3")
    app.dependency_overrides[ambil_pencatat] = lambda: pencatat
    return pencatat


def test_statistik_tercatat_tanpa_data_pribadi(
    klien_admin: TestClient, pencatat: PencatatStatistik, tmp_path: Path, foto_png: bytes
) -> None:
    klien = klien_admin
    kondisi = "botolnya retak di rumah Pak Budi"
    klien.get("/rekomendasi", params={"kode_jenis": "AN01", "lat": -6.2, "lon": 106.8})
    klien.post("/saran", json={"kode_jenis": "AN05", "kondisi": kondisi})
    klien.post("/saran", json={"kode_jenis": "AN05"})
    klien.post("/identifikasi", files={"potongan": ("potongan.png", foto_png)})
    klien.get("/jenis")
    klien.get("/kesehatan")
    klien.get("/admin/statistik")

    hasil = pencatat.ringkasan(0)
    per_endpoint = {e.endpoint: e.jumlah for e in hasil.per_endpoint}
    # /kesehatan dan halaman admin tidak dicatat.
    assert per_endpoint == {"/rekomendasi": 1, "/saran": 2, "/identifikasi": 1, "/jenis": 1}
    assert hasil.saran_per_sumber == {"tabel": 2}
    assert hasil.saran_berkondisi == 1
    assert hasil.rekomendasi_per_status == {"ok": 1}
    assert hasil.jumlah_objek == 1

    # Teks kondisi, koordinat, dan alamat klien tidak pernah disimpan.
    isi = sqlite3.connect(tmp_path / "statistik.sqlite3").iterdump()
    dump = "\n".join(isi)
    for rahasia in (kondisi, "106.8", "testclient"):
        assert rahasia not in dump

    halaman = klien.get("/admin/statistik", params={"rentang": "semua"})
    assert halaman.status_code == 200 and "/rekomendasi" in halaman.text

    klien.post("/admin/statistik/hapus")
    assert pencatat.ringkasan(0).jumlah_permintaan == 0


def test_statistik_mati(klien_admin: TestClient) -> None:
    # conftest mematikan statistik; halaman tetap terbuka dengan keterangan.
    assert klien_admin.get("/admin/statistik").status_code == 200
    assert klien_admin.get("/admin").status_code == 200
