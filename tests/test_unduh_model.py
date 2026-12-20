"""Tes scripts/unduh_model.py dengan server tiruan (httpx.MockTransport)."""

import hashlib
from pathlib import Path

import httpx
import pytest

from app.config import ambil_pengaturan
from app.services.mobilenet import BERKAS_MOBILENET
from app.services.openclip import VARIAN, berkas_enkoder, berkas_teks
from app.services.yolo import BERKAS_YOLO
from app.services.yolo_jenis import BERKAS_MODEL as BERKAS_YOLO_JENIS
from scripts.unduh_model import (
    DIREKTORI_MODEL,
    EntriManifest,
    GalatModel,
    buat_klien,
    hapus_dari_manifest,
    muat_manifest,
    periksa_semua,
    tambah_ke_manifest,
    unduh_semua,
)

ISI = b"model palsu " * 200_000  # 2,4 MB, lebih dari satu potongan unduhan
URL_DASAR = "https://contoh.test/rilis/download/model-v1/"


def entri(isi: bytes = ISI, nama: str = "model.onnx") -> EntriManifest:
    return EntriManifest(nama, hashlib.sha256(isi).hexdigest(), len(isi))


def klien_tiruan(isi: bytes, status: int = 200, catatan: list[str] | None = None) -> httpx.Client:
    def tangani(request: httpx.Request) -> httpx.Response:
        if catatan is not None:
            catatan.append(str(request.url))
        return httpx.Response(status, content=isi)

    return httpx.Client(transport=httpx.MockTransport(tangani))


def test_unduh_lalu_periksa(tmp_path: Path) -> None:
    catatan: list[str] = []
    diunduh = unduh_semua(URL_DASAR, tmp_path, [entri()], klien_tiruan(ISI, catatan=catatan))

    assert diunduh == ["model.onnx"]
    assert catatan == [URL_DASAR + "model.onnx"]
    assert (tmp_path / "model.onnx").read_bytes() == ISI
    assert periksa_semua(tmp_path, [entri()]) == []


def test_berkas_yang_cocok_tidak_diunduh_ulang(tmp_path: Path) -> None:
    (tmp_path / "model.onnx").write_bytes(ISI)
    catatan: list[str] = []
    assert unduh_semua(URL_DASAR, tmp_path, [entri()], klien_tiruan(ISI, catatan=catatan)) == []
    assert catatan == []


def test_hash_tidak_cocok_ditolak_tanpa_sisa_berkas(tmp_path: Path) -> None:
    palsu = b"X" * len(ISI)
    with pytest.raises(GalatModel, match="SHA-256"):
        unduh_semua(URL_DASAR, tmp_path, [entri()], klien_tiruan(palsu))
    assert list(tmp_path.iterdir()) == []


def test_ukuran_berlebih_dihentikan(tmp_path: Path) -> None:
    with pytest.raises(GalatModel, match="lebih besar"):
        unduh_semua(URL_DASAR, tmp_path, [entri()], klien_tiruan(ISI + b"tambahan"))
    assert list(tmp_path.iterdir()) == []


def test_galat_http(tmp_path: Path) -> None:
    with pytest.raises(GalatModel, match="gagal diunduh"):
        unduh_semua(URL_DASAR, tmp_path, [entri()], klien_tiruan(b"Not Found", status=404))
    assert list(tmp_path.iterdir()) == []


def test_berkas_rusak_dikenali_lalu_diganti(tmp_path: Path) -> None:
    lama = tmp_path / "model.onnx"
    lama.write_bytes(b"rusak")
    assert periksa_semua(tmp_path, [entri()]) == [
        "model.onnx: SHA-256 atau ukuran tidak cocok dengan manifest."
    ]

    unduh_semua(URL_DASAR, tmp_path, [entri()], klien_tiruan(ISI))
    assert lama.read_bytes() == ISI


def test_berkas_hilang_dikenali(tmp_path: Path) -> None:
    assert periksa_semua(tmp_path, [entri()]) == ["model.onnx: tidak ada."]


def test_tambah_ke_manifest(tmp_path: Path) -> None:
    berkas = tmp_path / "yolo_smartwaste.onnx"
    berkas.write_bytes(ISI)
    manifest = tmp_path / "manifest.json"

    tambah_ke_manifest([berkas], manifest)
    tambah_ke_manifest([berkas], manifest)  # entri bernama sama ditimpa, tidak dobel

    assert muat_manifest(manifest) == [entri(nama="yolo_smartwaste.onnx")]


def test_entri_lama_dihapus_dari_manifest(tmp_path: Path) -> None:
    for nama in ("best.pt", "yolo_jenis.onnx"):
        (tmp_path / nama).write_bytes(ISI)
    manifest = tmp_path / "manifest.json"
    tambah_ke_manifest([tmp_path / "best.pt", tmp_path / "yolo_jenis.onnx"], manifest)

    hapus_dari_manifest(["models/best.pt"], manifest)

    assert muat_manifest(manifest) == [entri(nama="yolo_jenis.onnx")]
    with pytest.raises(GalatModel):
        hapus_dari_manifest(["best.pt"], manifest)


def test_manifest_repo_memuat_model_openclip() -> None:
    nama = {e.nama for e in muat_manifest()}
    varian = ambil_pengaturan().openclip_varian
    assert {berkas_enkoder(varian), berkas_teks(varian)} <= nama
    dikenal = {BERKAS_YOLO, BERKAS_MOBILENET, BERKAS_YOLO_JENIS}
    dikenal |= {berkas(v) for v in VARIAN for berkas in (berkas_enkoder, berkas_teks)}
    assert nama <= dikenal


def test_model_lokal_cocok_dengan_manifest() -> None:
    """Mencegah manifest tertinggal saat model diekspor ulang."""
    daftar = [e for e in muat_manifest() if (DIREKTORI_MODEL / e.nama).is_file()]
    if not daftar:
        pytest.skip("Belum ada berkas model di backend/models.")
    assert periksa_semua(DIREKTORI_MODEL, daftar) == []


def test_token_repo_privat_dikirim_sebagai_header(tmp_path: Path) -> None:
    header: list[str | None] = []

    def tangani(request: httpx.Request) -> httpx.Response:
        header.append(request.headers.get("authorization"))
        return httpx.Response(200, content=ISI)

    with buat_klien("token-uji", transport=httpx.MockTransport(tangani)) as klien:
        unduh_semua(URL_DASAR, tmp_path / "privat", [entri()], klien)
    with buat_klien(None, transport=httpx.MockTransport(tangani)) as klien:
        unduh_semua(URL_DASAR, tmp_path / "publik", [entri()], klien)
    assert header == ["Bearer token-uji", None]
