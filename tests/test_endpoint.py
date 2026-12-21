"""Tes asap: setiap endpoint terdaftar dan mengikuti kontrak skemanya."""

from fastapi.testclient import TestClient

from app.services.taksonomi import cari_jenis


def test_semua_endpoint_terdaftar(klien: TestClient) -> None:
    jalur = klien.get("/openapi.json").json()["paths"]
    assert set(jalur) == {
        "/pindai",
        "/deteksi",
        "/identifikasi",
        "/saran",
        "/daur-ulang/{kode_jenis}",
        "/daur-ulang/tanya",
        "/rekomendasi",
        "/lokasi-terdekat",
        "/label",
        "/jenis",
        "/klasifikasi-12",
        "/kesehatan",
    }


def test_kesehatan(klien: TestClient) -> None:
    data = klien.get("/kesehatan").json()
    assert data["status"] == "ok"
    assert data["jumlah_jenis"] == 58
    assert data["jumlah_lokasi"] == 3127
    # Fixture klien memakai pengenal jenis tiruan; RAG memang masih tiruan.
    assert data["modul"]["yolo_klasifikasi"] == "tiruan"
    assert data["modul"]["openclip"] == "tiruan"
    assert data["modul"]["rag"] == "tiruan"


def test_deteksi(klien: TestClient, foto_png: bytes) -> None:
    respons = klien.post("/deteksi", files={"foto": ("sampah.png", foto_png)})
    assert respons.status_code == 200
    data = respons.json()
    assert (data["lebar_foto"], data["tinggi_foto"]) == (640, 480)
    assert data["objek"]


def test_identifikasi_dengan_kelas_yolo(klien: TestClient, foto_png: bytes) -> None:
    respons = klien.post(
        "/identifikasi",
        files={"potongan": ("potongan.png", foto_png)},
        data={"kelas_yolo": "plastik"},
    )
    assert respons.status_code == 200
    data = respons.json()
    assert len(data["saran"]) == 3
    assert data["status"] == "terpilih"
    assert data["kandidat_dibatasi"] is True


def test_identifikasi_tanpa_kelas_mencari_semua_jenis(klien: TestClient, foto_png: bytes) -> None:
    respons = klien.post("/identifikasi", files={"potongan": ("potongan.png", foto_png)})
    assert respons.status_code == 200
    assert respons.json()["kandidat_dibatasi"] is False


def test_pindai_memuat_kedua_status(klien: TestClient, foto_png: bytes) -> None:
    respons = klien.post("/pindai", files={"foto": ("sampah.png", foto_png)})
    assert respons.status_code == 200
    status = {objek["identifikasi"]["status"] for objek in respons.json()["objek"]}
    assert status == {"terpilih", "perlu_konfirmasi"}


def test_foto_bukan_gambar_ditolak(klien: TestClient) -> None:
    respons = klien.post("/pindai", files={"foto": ("bukan.png", b"bukan gambar")})
    assert respons.status_code == 422


def test_saran(klien: TestClient) -> None:
    respons = klien.post("/saran", json={"kode_jenis": "B305", "kondisi": "masih ada sisa isi"})
    assert respons.status_code == 200
    data = respons.json()
    assert data["tindakan"] == "treatment"
    # Sebelum RAG terpasang, teks saran adalah catatan asli dari tabel 58 jenis.
    assert data["teks_saran"] == cari_jenis("B305").catatan
    assert [s["judul"] for s in data["sumber"]] == [
        "Daftar Jenis Sampah EcoDrop",
        "Instruksi Gubernur DKI Jakarta Nomor 5 Tahun 2026",
    ]


def test_saran_jenis_tanpa_catatan_memberi_petunjuk_umum(klien: TestClient) -> None:
    data = klien.post("/saran", json={"kode_jenis": "EK04"}).json()
    assert data["teks_saran"].startswith("Belum ada petunjuk khusus")
    assert "Portal e-waste Dinas Lingkungan Hidup DKI Jakarta" in [s["judul"] for s in data["sumber"]]


def test_saran_kode_jenis_tidak_valid(klien: TestClient) -> None:
    respons = klien.post("/saran", json={"kode_jenis": "XX99"})
    assert respons.status_code == 422


def test_kode_jenis_berformat_benar_tetapi_tidak_ada(klien: TestClient) -> None:
    saran = klien.post("/saran", json={"kode_jenis": "AN19"})
    rekomendasi = klien.get("/rekomendasi", params={"kode_jenis": "AN19", "lat": -6.2, "lon": 106.8})
    assert saran.status_code == 404
    assert rekomendasi.status_code == 404


def test_rekomendasi_memakai_data_lokasi_asli(klien: TestClient) -> None:
    # Koordinat persis lokasi BS0001 (Bank Sampah Anggrek 07, Jakarta Barat).
    respons = klien.get(
        "/rekomendasi", params={"kode_jenis": "AN01", "lat": -6.1649746, "lon": 106.724}
    )
    data = respons.json()
    terdekat = data["hasil"][0]["lokasi"][0]
    assert data["jenis_lokasi_tujuan"] == ["bank_sampah"]
    assert (terdekat["id"], terdekat["jarak_km"]) == ("BS0001", 0.0)
    assert terdekat["kota"] == "Jakarta Barat"
    assert terdekat["tautan_maps"].startswith("https://www.google.com/maps/dir/?api=1")
    assert data["perlu_dicek"] is False
    assert data["peringatan"] is None


def test_rekomendasi_perlu_dicek(klien: TestClient) -> None:
    # AN10 kantong plastik: tidak semua bank sampah menerima.
    respons = klien.get("/rekomendasi", params={"kode_jenis": "AN10", "lat": -6.2, "lon": 106.8})
    assert respons.json()["perlu_dicek"] is True


def test_rekomendasi_di_luar_dki_diberi_peringatan(klien: TestClient) -> None:
    respons = klien.get("/rekomendasi", params={"kode_jenis": "AN01", "lat": -6.91, "lon": 107.61})
    data = respons.json()
    assert data["peringatan"]
    assert data["hasil"][0]["lokasi"]


def test_rekomendasi_kode_jenis(klien: TestClient) -> None:
    respons = klien.get(
        "/rekomendasi", params={"kode_jenis": "EK01", "lat": -6.2, "lon": 106.8, "batas": 2}
    )
    assert respons.status_code == 200
    data = respons.json()
    assert data["jenis_lokasi_tujuan"] == ["dropbox_ewaste", "collection_point_b3"]
    for kelompok in data["hasil"]:
        jarak = [lokasi["jarak_km"] for lokasi in kelompok["lokasi"]]
        assert len(jarak) == 2
        assert jarak == sorted(jarak)


def test_rekomendasi_organik_tanpa_lokasi(klien: TestClient) -> None:
    respons = klien.get("/rekomendasi", params={"kode_jenis": "OR01", "lat": -6.2, "lon": 106.8})
    data = respons.json()
    assert data["jenis_lokasi_tujuan"] == []
    assert data["hasil"] == []
    assert "kompos" in data["arahan"]


def test_rekomendasi_obat_kedaluwarsa_ke_tps_dengan_arahan_apotek(klien: TestClient) -> None:
    respons = klien.get("/rekomendasi", params={"kode_jenis": "LN02", "lat": -6.2, "lon": 106.8})
    data = respons.json()
    assert data["jenis_lokasi_tujuan"] == ["tps"]
    assert "apotek" in data["arahan"]


def test_rekomendasi_label_12(klien: TestClient) -> None:
    respons = klien.get("/rekomendasi", params={"label_12": "trash", "lat": -6.2, "lon": 106.8})
    assert respons.status_code == 200
    assert respons.json()["jenis_lokasi_tujuan"] == ["tps"]


def test_rekomendasi_wajib_tepat_satu_acuan(klien: TestClient) -> None:
    tanpa_acuan = klien.get("/rekomendasi", params={"lat": -6.2, "lon": 106.8})
    dua_acuan = klien.get(
        "/rekomendasi",
        params={"kode_jenis": "AN01", "label_12": "paper", "lat": -6.2, "lon": 106.8},
    )
    assert tanpa_acuan.status_code == 422
    assert dua_acuan.status_code == 422


def test_klasifikasi_12(klien: TestClient, foto_png: bytes) -> None:
    respons = klien.post("/klasifikasi-12", files={"foto": ("sampah.png", foto_png)})
    assert respons.status_code == 200
    assert respons.json()["prediksi"][0]["label"] == "plastic"


def test_jenis_lengkap_58(klien: TestClient) -> None:
    respons = klien.get("/jenis")
    assert respons.status_code == 200
    data = respons.json()
    assert len(data) == 58
    assert data[0]["kode_jenis"] == "AN01"
    assert data[0]["nama"] == "Kardus"


def test_jenis_disaring_per_kelompok(klien: TestClient) -> None:
    respons = klien.get("/jenis", params={"kelompok": "obat_kedaluwarsa"})
    assert respons.status_code == 200
    assert [jenis["kode_jenis"] for jenis in respons.json()] == ["LN02"]


def test_identifikasi_memakai_nama_jenis_asli(klien: TestClient, foto_png: bytes) -> None:
    respons = klien.post(
        "/identifikasi",
        files={"potongan": ("potongan.png", foto_png)},
        data={"kelas_yolo": "plastik"},
    )
    saran = respons.json()["saran"][0]
    assert saran["nama"] == "Botol plastik minuman (PET)"
    assert saran["kelompok_pemilahan"] == "anorganik"
