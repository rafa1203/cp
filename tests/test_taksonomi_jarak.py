"""Tes logika deterministik yang sudah pasti dari dokumen rancangan."""

from collections import Counter
from pathlib import Path

import pytest

from app.schemas.umum import JenisLokasi, KelasYolo, Kelompok, Label12, StatusIdentifikasi
from app.services.jarak import haversine_km, tautan_rute_google_maps
from app.services.taksonomi import (
    ambil_jenis,
    ambil_pemetaan_label_12,
    ambil_pemetaan_yolo,
    kandidat_perlu_dibatasi,
    kandidat_yolo,
    kelompok_dari_kode,
    muat_jenis,
    tentukan_status,
)


@pytest.mark.parametrize(
    ("kode", "kelompok"),
    [
        ("AN18", Kelompok.anorganik),
        ("B309", Kelompok.b3_rumah_tangga),
        ("LN01", Kelompok.lainnya),
        ("LN02", Kelompok.obat_kedaluwarsa),
        ("TK02", Kelompok.tekstil),
    ],
)
def test_kelompok_dari_kode(kode: str, kelompok: Kelompok) -> None:
    assert kelompok_dari_kode(kode) is kelompok


@pytest.mark.parametrize(
    ("kelas", "confidence", "harapan"),
    [
        (KelasYolo.plastik, 0.9, True),
        (KelasYolo.plastik, None, True),
        (KelasYolo.plastik, 0.3, False),  # confidence YOLO rendah
        (KelasYolo.residu, 0.9, False),  # residu tidak membatasi kandidat
        (None, None, False),
    ],
)
def test_kandidat_perlu_dibatasi(
    kelas: KelasYolo | None, confidence: float | None, harapan: bool
) -> None:
    assert kandidat_perlu_dibatasi(kelas, confidence, ambang_penyaringan=0.5) is harapan


def test_status_tepat_di_ambang_terpilih() -> None:
    assert tentukan_status(0.6, 0.6) is StatusIdentifikasi.terpilih
    assert tentukan_status(0.59, 0.6) is StatusIdentifikasi.perlu_konfirmasi


def test_haversine_satu_derajat_lintang() -> None:
    assert haversine_km(0, 0, 1, 0) == pytest.approx(111.19, abs=0.01)


def test_haversine_monas_ke_bundaran_hi() -> None:
    # Sekitar 2,2 km garis lurus.
    assert haversine_km(-6.1754, 106.8272, -6.1950, 106.8230) == pytest.approx(2.23, abs=0.05)


def test_tautan_rute_google_maps() -> None:
    assert tautan_rute_google_maps(-6.2, 106.8, -6.1, 106.9) == (
        "https://www.google.com/maps/dir/?api=1"
        "&origin=-6.2%2C106.8&destination=-6.1%2C106.9"
    )


def test_daftar_58_jenis_sesuai_ringkasan() -> None:
    semua = ambil_jenis()
    assert len(semua) == 58
    per_tujuan = Counter(jenis.jenis_lokasi for jenis in semua.values())
    assert per_tujuan == {
        (JenisLokasi.bank_sampah,): 18,
        (JenisLokasi.dropbox_ewaste, JenisLokasi.collection_point_b3): 7,
        (JenisLokasi.collection_point_b3,): 13,
        (JenisLokasi.tps,): 10,
        (): 10,
    }
    assert sum(jenis.perlu_dicek for jenis in semua.values()) == 10
    assert all(jenis.deskripsi_foto for jenis in semua.values())


def test_jenis_tanpa_lokasi_selalu_punya_arahan() -> None:
    for jenis in ambil_jenis().values():
        if not jenis.jenis_lokasi:
            assert jenis.catatan, jenis.kode_jenis


def test_pemetaan_yolo_memuat_kandidat_b3_agar_tidak_salah_arah() -> None:
    pemetaan = ambil_pemetaan_yolo()
    assert {"B304", "B305", "B309"} <= set(pemetaan[KelasYolo.plastik])
    assert {"B302", "B303", "B306"} <= set(pemetaan[KelasYolo.logam])
    assert {"B301", "B308"} <= set(pemetaan[KelasYolo.kaca])
    assert kandidat_yolo(KelasYolo.residu) is None


def test_pemetaan_label_12_lengkap() -> None:
    pemetaan = ambil_pemetaan_label_12()
    assert len(pemetaan) == 12
    assert "B301" in pemetaan[Label12.white_glass]
    assert "B301" not in pemetaan[Label12.brown_glass]


def test_berkas_jenis_rusak_ditolak(tmp_path: Path) -> None:
    berkas = tmp_path / "jenis_sampah.csv"
    berkas.write_text(
        "kode_jenis,nama,contoh,kelompok_pemilahan,jenis_lokasi,catatan,"
        "dasar_penentuan,perlu_dicek,deskripsi_foto\n"
        "AN01,Kardus,kardus,anorganik,gudang,,Ingub,tidak,a box\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="baris 2"):
        muat_jenis(berkas)
