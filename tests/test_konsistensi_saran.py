"""Konsistensi saran dan lokasi (Rancangan Bagian 8, Keputusan 5)."""

from fastapi.testclient import TestClient

from app.schemas.saran import HasilSaran
from app.schemas.umum import Tindakan
from app.services.taksonomi import ambil_jenis, cari_jenis
from scripts.uji_konsistensi_saran import periksa_saran


def _saran(kode: str, tindakan: Tindakan, teks: str) -> HasilSaran:
    return HasilSaran(kode_jenis=kode, tindakan=tindakan, teks_saran=teks, sumber=[])


def test_saran_semua_jenis_tidak_bertentangan_dengan_tujuan(klien: TestClient) -> None:
    for kode, jenis in ambil_jenis().items():
        respons = klien.post("/saran", json={"kode_jenis": kode})
        assert respons.status_code == 200
        temuan = periksa_saran(jenis, HasilSaran.model_validate(respons.json()))
        assert [t for t in temuan if t.tingkat == "bertentangan"] == [], kode


def test_tindakan_yang_tidak_cocok_dengan_tujuan_bertentangan() -> None:
    # B306 ke collection point B3, jadi recycle (bank sampah) salah arah.
    temuan = periksa_saran(cari_jenis("B306"), _saran("B306", Tindakan.recycle, "Tutup rapat."))
    assert [t.tingkat for t in temuan] == ["bertentangan"]


def test_teks_yang_mengarahkan_ke_lokasi_lain_bertentangan() -> None:
    saran = _saran("B306", Tindakan.treatment, "Kosongkan isinya. Bawa ke bank sampah terdekat.")
    temuan = periksa_saran(cari_jenis("B306"), saran)
    assert [t.tingkat for t in temuan] == ["bertentangan"]
    assert "bank_sampah" in temuan[0].keterangan


def test_kalimat_yang_menyangkal_tidak_dihitung() -> None:
    saran = _saran("RS05", Tindakan.disposal, "Umumnya tidak diterima bank sampah. Buang ke TPS.")
    assert periksa_saran(cari_jenis("RS05"), saran) == []


def test_kalimat_yang_membatasi_tidak_dihitung() -> None:
    saran = _saran("EB01", Tindakan.treatment, "Dropbox hanya untuk barang kecil.")
    assert periksa_saran(cari_jenis("EB01"), saran) == []


def test_parafrase_kalimat_yang_membatasi_tidak_dihitung() -> None:
    # Jawaban Gemini pada evaluasi RAG 21 Desember 2026 yang sempat ditolak.
    teks = (
        "Karena beratnya lebih dari 5 kg, Anda bisa meminta layanan jemput lewat portal e-waste DLH. "
        "Dropbox hanya diperuntukkan bagi barang berukuran kecil."
    )
    assert periksa_saran(cari_jenis("EB01"), _saran("EB01", Tindakan.treatment, teks)) == []


def test_ajakan_ke_lokasi_lain_tetap_bertentangan() -> None:
    saran = _saran("EB01", Tindakan.treatment, "Bawa televisi ke dropbox terdekat.")
    temuan = periksa_saran(cari_jenis("EB01"), saran)
    assert [t.tingkat for t in temuan] == ["bertentangan"]


def test_kalimat_yang_ragu_perlu_ditinjau() -> None:
    saran = _saran("RS06", Tindakan.disposal, "Sebagian bank sampah menerima saset bersih, tanyakan dulu.")
    temuan = periksa_saran(cari_jenis("RS06"), saran)
    assert [t.tingkat for t in temuan] == ["perlu_ditinjau"]


def test_jenis_tanpa_lokasi_tidak_diperiksa() -> None:
    # Minyak jelantah tidak punya lokasi setor, jadi arahan ke bank sampah tidak melanggar tujuan.
    saran = _saran("LN01", Tindakan.recycle, "Tanyakan ke bank sampah terdekat.")
    assert periksa_saran(cari_jenis("LN01"), saran) == []


def test_tujuan_ganda_menerima_tindakan_dari_salah_satunya() -> None:
    # Elektronik kecil: dropbox e-waste atau collection point B3.
    saran = _saran("EK01", Tindakan.recycle, "Hapus data pribadi, lalu setor ke dropbox e-waste.")
    assert periksa_saran(cari_jenis("EK01"), saran) == []
