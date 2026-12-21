"""Tes fitur daur ulang sendiri: sumber ide, GET /daur-ulang, dan chat asisten.

Ide dan langkah diambil apa adanya dari bagian basis pengetahuan yang punya
kunci `ide`. Chat memakai penyemat dan penulis tiruan, jadi Gemini tidak dipanggil.
"""

from pathlib import Path

import pytest

from app.services.basis_pengetahuan import ambil_basis_pengetahuan, baca_sumber
from app.services.rag import IndeksPotongan, PenasihatRag
from app.services.taksonomi import ambil_jenis, cari_jenis
from tests.test_rag import PenulisTetap, PenyematKata


@pytest.fixture(scope="module")
def indeks(tmp_path_factory) -> IndeksPotongan:
    return IndeksPotongan.bangun(tmp_path_factory.mktemp("indeks"), ambil_basis_pengetahuan(), PenyematKata())


# ------------------------------------------------------------- basis pengetahuan


def test_sumber_daur_ulang_terbaca():
    potongan = ambil_basis_pengetahuan()
    celengan = [p for p in potongan if p.ide == "Celengan hewan dari botol plastik"]
    assert len(celengan) == 1
    assert celengan[0].hanya_daur_ulang is True
    assert "AN05" in celengan[0].kode_jenis

    kompos = [p for p in potongan if p.ide == "Kompos dengan compost bag"]
    assert len(kompos) == 3
    assert all(p.hanya_daur_ulang is False for p in kompos)


def test_kepala_penggunaan_tidak_dikenal_ditolak(tmp_path: Path):
    berkas = tmp_path / "uji.md"
    berkas.write_text(
        "---\nid: uji\njudul: Uji\nsingkatan: Uji\ntautan: https://contoh.id\n"
        "diakses: 2026-12-21\npenggunaan: lain\n---\n\n## bagian\nkelompok: anorganik\n\nTeks.\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="penggunaan"):
        baca_sumber(berkas, ambil_jenis())


@pytest.mark.parametrize("kode", ["AN05", "AN16", "TK01", "OR02", "AN10"])
def test_konteks_saran_tanpa_potongan_daur_ulang(indeks, kode):
    penasihat = PenasihatRag(indeks, PenyematKata(), PenulisTetap(RuntimeError()), jumlah_potongan=5)
    konteks = penasihat.ambil_konteks(cari_jenis(kode), None, 3.0)
    assert konteks
    assert not [p.id for p in konteks if p.hanya_daur_ulang]


# ------------------------------------------------------------ GET /daur-ulang

TEKS_BOTOL_KACA = next(p.teks for p in ambil_basis_pengetahuan() if p.ide == "Vas bunga lukis dari botol kaca")


def test_uraikan_bagian_botol_kaca():
    from app.services.daur_ulang import uraikan_bagian

    bagian = uraikan_bagian(TEKS_BOTOL_KACA)
    assert len(bagian["bahan"]) == 8
    assert bagian["bahan"][0] == "Botol kaca yang telah dibersihkan"
    assert bagian["bahan"][1] == "Cat akrilik: merah, kuning, biru, hitam, putih"
    assert len(bagian["langkah"]) == 9
    assert bagian["langkah"][0] == "Potong selotip kertas menjadi beberapa bagian sesuai kebutuhan."
    assert bagian["langkah"][-1] == "Keringkan."
    assert bagian["catatan"][0].startswith("Tabel pencampuran")
    assert bagian["persiapan"] == []
    assert bagian["uraian"] == []


def test_uraikan_bagian_tanpa_label_menjadi_uraian():
    from app.services.daur_ulang import uraikan_bagian

    bagian = uraikan_bagian("Aduk kompos setiap 3 sampai 7 hari sekali.")
    assert bagian["uraian"] == ["Aduk kompos setiap 3 sampai 7 hari sekali."]
    assert bagian["langkah"] == []


def test_setiap_ide_punya_langkah_atau_uraian():
    from app.services.daur_ulang import uraikan_bagian

    for p in ambil_basis_pengetahuan():
        if p.ide:
            bagian = uraikan_bagian(p.teks)
            assert bagian["langkah"] or bagian["uraian"], p.id
            if bagian["langkah"]:
                assert bagian["bahan"], p.id


def test_daur_ulang_botol_plastik(klien):
    respons = klien.get("/daur-ulang/an05")
    assert respons.status_code == 200
    data = respons.json()
    assert data["kode_jenis"] == "AN05"
    assert data["bisa_diolah_sendiri"] is True
    assert data["alasan"] is None
    judul = {ide["judul"] for ide in data["ide"]}
    assert judul == {"Celengan hewan dari botol plastik", "Tempelan kulkas dari tutup botol plastik"}
    tempelan = next(i for i in data["ide"] if i["judul"].startswith("Tempelan"))
    assert len(tempelan["persiapan"]) == 4
    assert len(tempelan["langkah"]) == 10
    assert tempelan["sumber"][0]["rujukan"] == "Unit 5, kerajinan dari tutup botol bekas (hlm. 274 dan 282–283)"
    assert tempelan["sumber"][0]["judul"].startswith("Buku Panduan Guru Prakarya")
    assert data["keselamatan"]["teks"].startswith("Bahaya yang biasa muncul")


def test_daur_ulang_kompos_sebagai_uraian(klien):
    data = klien.get("/daur-ulang/OR01").json()
    assert [i["judul"] for i in data["ide"]] == ["Kompos dengan compost bag"]
    kompos = data["ide"][0]
    assert len(kompos["uraian"]) == 3
    assert kompos["langkah"] == []
    assert len(kompos["sumber"]) == 3


def test_daur_ulang_organik_mendahulukan_ide_khusus_jenis(klien):
    data = klien.get("/daur-ulang/OR02").json()
    assert [i["judul"] for i in data["ide"]] == [
        "Eco enzyme dari kulit buah dan sisa sayuran",
        "Kompos dengan compost bag",
    ]


@pytest.mark.parametrize("kode", ["B301", "EK05", "RS01", "LN01", "LN02", "LN03"])
def test_daur_ulang_jenis_berbahaya_ditolak(klien, kode):
    data = klien.get(f"/daur-ulang/{kode}").json()
    assert data["bisa_diolah_sendiri"] is False
    assert data["ide"] == []
    assert data["alasan"]
    assert data["keselamatan"] is None


def test_daur_ulang_belum_ada_panduan(klien):
    data = klien.get("/daur-ulang/AN10").json()
    assert data["bisa_diolah_sendiri"] is True
    assert data["ide"] == []
    assert "belum tersedia" in data["alasan"]


def test_daur_ulang_kode_tidak_ada(klien):
    assert klien.get("/daur-ulang/AN99").status_code == 404
    assert klien.get("/daur-ulang/xx").status_code == 422


# ------------------------------------------------------- POST /daur-ulang/tanya


class PenulisChat:
    """Penulis tiruan untuk chat: mengembalikan keluaran tetap atau melempar galat."""

    nama = "tiruan"

    def __init__(self, keluaran) -> None:
        self.keluaran = keluaran
        self.prompt: list[tuple[str, str]] = []

    def tulis_skema(self, instruksi, isi, skema, batas_waktu_detik):
        self.prompt.append((instruksi, isi))
        if isinstance(self.keluaran, Exception):
            raise self.keluaran
        return skema.model_validate(self.keluaran)


def pasang_asisten(indeks, keluaran) -> PenulisChat:
    from app.main import app
    from app.services.rag import ambil_penasihat

    penulis = PenulisChat(keluaran)
    app.dependency_overrides[ambil_penasihat] = lambda: PenasihatRag(indeks, PenyematKata(), penulis)
    return penulis


def test_tanya_memakai_konteks_daur_ulang(klien, indeks):
    penulis = pasang_asisten(
        indeks,
        {"jawaban": "Pakai lem kayu atau lem kanji sebagai bahan finishing.", "potongan_dipakai": [2], "tersedia": True},
    )
    respons = klien.post(
        "/daur-ulang/tanya",
        json={
            "kode_jenis": "an05",
            "pertanyaan": "Kalau tidak punya varnish pakai apa?",
            "riwayat": [{"peran": "pengguna", "teks": "Cara membuat celengan?"}],
        },
    )
    assert respons.status_code == 200
    data = respons.json()
    assert data["asal"] == "rag"
    assert data["jawaban"] == "Pakai lem kayu atau lem kanji sebagai bahan finishing."
    assert len(data["sumber"]) == 1
    instruksi, isi = penulis.prompt[0]
    assert "Celengan hewan dari botol plastik" in isi
    assert "Kalau tidak punya varnish pakai apa?" in isi
    assert "Cara membuat celengan?" in isi
    # Konteks hanya potongan tabel jenis itu dan potongan daur ulang, bukan regulasi /saran.
    assert "Peraturan Daerah" not in isi


def test_tanya_jenis_berbahaya_ditolak_tanpa_llm(klien, indeks):
    penulis = pasang_asisten(indeks, {"jawaban": "x", "potongan_dipakai": [], "tersedia": True})
    data = klien.post("/daur-ulang/tanya", json={"kode_jenis": "B301", "pertanyaan": "Bisa dijadikan apa?"}).json()
    assert data["asal"] == "ditolak"
    assert data["jawaban"]
    assert penulis.prompt == []


def test_tanya_gagal_menjadi_tidak_tersedia(klien, indeks):
    pasang_asisten(indeks, RuntimeError("jaringan putus"))
    respons = klien.post("/daur-ulang/tanya", json={"kode_jenis": "AN05", "pertanyaan": "Bisa jadi apa?"})
    assert respons.status_code == 200
    assert respons.json()["asal"] == "tidak_tersedia"
    assert respons.json()["sumber"] == []


def test_tanya_kuota_harian_habis_mengistirahatkan_asisten(indeks):
    from app.schemas.daur_ulang import PertanyaanDaurUlang
    from app.services.asisten_daur_ulang import AsistenDaurUlang
    from tests.test_rag import PESAN_KUOTA_HARIAN

    penulis = PenulisChat(RuntimeError(PESAN_KUOTA_HARIAN))
    asisten = AsistenDaurUlang(PenasihatRag(indeks, PenyematKata(), penulis))
    pertama = asisten.tanya(PertanyaanDaurUlang(kode_jenis="AN05", pertanyaan="Bisa dibuat apa?"))
    kedua = asisten.tanya(PertanyaanDaurUlang(kode_jenis="AN16", pertanyaan="Bisa dibuat apa?"))
    assert pertama.asal == kedua.asal == "tidak_tersedia"
    # Pertanyaan kedua tidak lagi memanggil Gemini.
    assert len(penulis.prompt) == 1


def test_tanya_bertentangan_dengan_tujuan_setor_diganti(klien, indeks):
    pasang_asisten(indeks, {"jawaban": "Bawa botol ini ke TPS terdekat.", "potongan_dipakai": [1], "tersedia": True})
    data = klien.post("/daur-ulang/tanya", json={"kode_jenis": "AN05", "pertanyaan": "Dibuang ke mana?"}).json()
    assert data["asal"] == "tidak_tersedia"
    assert "TPS" not in data["jawaban"]


def test_tanya_tidak_tersedia_di_panduan_tanpa_sumber(klien, indeks):
    pasang_asisten(
        indeks,
        {"jawaban": "Informasi itu belum tersedia di panduan.", "potongan_dipakai": [1], "tersedia": False},
    )
    data = klien.post("/daur-ulang/tanya", json={"kode_jenis": "AN05", "pertanyaan": "Bisa dijadikan kursi?"}).json()
    assert data["asal"] == "rag"
    assert data["sumber"] == []


@pytest.mark.parametrize("pertanyaan", ["", "x" * 301])
def test_tanya_validasi_panjang_pertanyaan(klien, pertanyaan):
    respons = klien.post("/daur-ulang/tanya", json={"kode_jenis": "AN05", "pertanyaan": pertanyaan})
    assert respons.status_code == 422


def test_tanya_riwayat_paling_banyak_enam(klien):
    riwayat = [{"peran": "pengguna", "teks": "halo"}] * 7
    respons = klien.post("/daur-ulang/tanya", json={"kode_jenis": "AN05", "pertanyaan": "x", "riwayat": riwayat})
    assert respons.status_code == 422


def test_tanya_tanpa_rag(klien):
    data = klien.post("/daur-ulang/tanya", json={"kode_jenis": "AN05", "pertanyaan": "Bisa jadi apa?"}).json()
    assert data["asal"] == "tidak_tersedia"
    assert data["jawaban"]
