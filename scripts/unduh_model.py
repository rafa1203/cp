"""Mengunduh berkas model dan memeriksa SHA-256-nya.

Berkas model terlalu besar untuk git, jadi dibagikan lewat repo model Hugging
Face atau aset rilis GitHub (misalnya tag model-v1). Daftar berkas beserta
SHA-256 dan ukurannya ada di models/manifest.json, yang di-commit ke repo. Jika
hash tidak cocok, berkas dibuang dan skrip gagal, sehingga server tidak pernah
memuat model yang rusak atau tertukar. Berkas yang sudah ada dan cocok tidak
diunduh ulang.

Untuk repo privat, isi variabel lingkungan MODEL_TOKEN dengan token baca
(misalnya token Hugging Face). Token dikirim sebagai header Authorization dan
tidak pernah dicetak. httpx membuangnya saat diarahkan ke host lain (CDN).

Pemakaian, dari folder backend/:

    # unduh semua berkas di manifest
    python scripts/unduh_model.py --url-dasar https://huggingface.co/PEMILIK/ecodrop-terpadu-model/resolve/main
    python scripts/unduh_model.py --url-dasar https://github.com/PEMILIK/REPO/releases/download/model-v1

    # periksa berkas di models/ tanpa mengunduh
    python scripts/unduh_model.py --periksa

    # catat berkas model baru (misalnya YOLO dari Sandi) ke manifest,
    # lalu unggah berkas yang sama ke repo model atau rilis
    python scripts/unduh_model.py --tambah models/yolo_smartwaste.onnx
"""

import argparse
import hashlib
import json
import os
import sys
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import httpx

DIREKTORI_MODEL = Path(__file__).resolve().parent.parent / "models"
BERKAS_MANIFEST = DIREKTORI_MODEL / "manifest.json"
UKURAN_POTONGAN = 1024 * 1024

KETERANGAN_MANIFEST = (
    "Daftar berkas model beserta SHA-256 dan ukurannya. Berkasnya diunggah ke "
    "rilis GitHub, lalu diunduh dengan scripts/unduh_model.py. Perbarui dengan "
    "scripts/unduh_model.py --tambah, jangan ubah dengan tangan."
)
BATAS_WAKTU = httpx.Timeout(30.0, read=120.0)


class GalatModel(Exception):
    """Berkas model gagal diunduh atau tidak cocok dengan manifest."""


@dataclass(frozen=True)
class EntriManifest:
    nama: str
    sha256: str
    ukuran: int


def muat_manifest(jalur: Path = BERKAS_MANIFEST) -> list[EntriManifest]:
    data = json.loads(jalur.read_text(encoding="utf-8"))
    return [
        EntriManifest(nama, entri["sha256"].lower(), int(entri["ukuran"]))
        for nama, entri in data["berkas"].items()
    ]


def hitung_sha256(jalur: Path) -> str:
    hash_berkas = hashlib.sha256()
    with jalur.open("rb") as berkas:
        while potongan := berkas.read(UKURAN_POTONGAN):
            hash_berkas.update(potongan)
    return hash_berkas.hexdigest()


def cocok(jalur: Path, entri: EntriManifest) -> bool:
    return (
        jalur.is_file()
        and jalur.stat().st_size == entri.ukuran
        and hitung_sha256(jalur) == entri.sha256
    )


def unduh_berkas(klien: httpx.Client, url: str, tujuan: Path, entri: EntriManifest) -> None:
    """Mengunduh ke berkas .part, memeriksa ukuran dan hash, lalu mengganti nama.

    Berkas tujuan hanya tersentuh jika unduhan lengkap dan hash-nya cocok.
    """
    sementara = tujuan.with_name(tujuan.name + ".part")
    hash_unduhan = hashlib.sha256()
    ukuran = 0
    try:
        with klien.stream("GET", url) as respons, sementara.open("wb") as berkas:
            respons.raise_for_status()
            for potongan in respons.iter_bytes(UKURAN_POTONGAN):
                ukuran += len(potongan)
                if ukuran > entri.ukuran:
                    raise GalatModel(
                        f"{entri.nama}: unduhan lebih besar dari {entri.ukuran} bita di manifest."
                    )
                hash_unduhan.update(potongan)
                berkas.write(potongan)
        if ukuran != entri.ukuran:
            raise GalatModel(
                f"{entri.nama}: unduhan berukuran {ukuran} bita, manifest {entri.ukuran} bita."
            )
        if hash_unduhan.hexdigest() != entri.sha256:
            raise GalatModel(f"{entri.nama}: SHA-256 unduhan tidak cocok dengan manifest.")
        os.replace(sementara, tujuan)
    except httpx.HTTPError as galat:
        raise GalatModel(f"{entri.nama}: gagal diunduh dari {url} ({galat}).") from galat
    finally:
        sementara.unlink(missing_ok=True)


def buat_klien(token: str | None = None, transport: httpx.BaseTransport | None = None) -> httpx.Client:
    """Klien unduhan; token (jika ada) dikirim sebagai header Authorization Bearer."""
    header = {"Authorization": f"Bearer {token}"} if token else None
    return httpx.Client(follow_redirects=True, timeout=BATAS_WAKTU, headers=header, transport=transport)


def unduh_semua(
    url_dasar: str, direktori: Path, daftar: Iterable[EntriManifest], klien: httpx.Client
) -> list[str]:
    """Mengunduh berkas yang belum ada atau tidak cocok. Mengembalikan nama yang diunduh."""
    direktori.mkdir(parents=True, exist_ok=True)
    diunduh = []
    for entri in daftar:
        tujuan = direktori / entri.nama
        if cocok(tujuan, entri):
            print(f"{entri.nama}: sudah ada dan cocok, dilewati.")
            continue
        print(f"{entri.nama}: mengunduh {entri.ukuran / 1_000_000:.1f} MB ...", flush=True)
        unduh_berkas(klien, f"{url_dasar.rstrip('/')}/{entri.nama}", tujuan, entri)
        print(f"{entri.nama}: selesai, SHA-256 cocok.")
        diunduh.append(entri.nama)
    return diunduh


def periksa_semua(direktori: Path, daftar: Iterable[EntriManifest]) -> list[str]:
    """Mengembalikan daftar masalah; kosong berarti semua berkas cocok."""
    masalah = []
    for entri in daftar:
        jalur = direktori / entri.nama
        if not jalur.is_file():
            masalah.append(f"{entri.nama}: tidak ada.")
        elif not cocok(jalur, entri):
            masalah.append(f"{entri.nama}: SHA-256 atau ukuran tidak cocok dengan manifest.")
    return masalah


def _baca_data_manifest(jalur_manifest: Path) -> dict:
    if jalur_manifest.exists():
        return json.loads(jalur_manifest.read_text(encoding="utf-8"))
    return {"keterangan": KETERANGAN_MANIFEST, "berkas": {}}


def _tulis_data_manifest(data: dict, jalur_manifest: Path) -> None:
    data["berkas"] = dict(sorted(data["berkas"].items()))
    jalur_manifest.write_text(
        json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n"
    )


def tambah_ke_manifest(daftar_berkas: Iterable[Path], jalur_manifest: Path) -> None:
    """Mencatat SHA-256 dan ukuran berkas ke manifest, menimpa entri bernama sama."""
    data = _baca_data_manifest(jalur_manifest)
    for jalur in daftar_berkas:
        data["berkas"][jalur.name] = {
            "sha256": hitung_sha256(jalur),
            "ukuran": jalur.stat().st_size,
        }
        print(f"{jalur.name}: dicatat ke manifest.")
    _tulis_data_manifest(data, jalur_manifest)


def hapus_dari_manifest(daftar_nama: Iterable[str], jalur_manifest: Path) -> None:
    """Menghapus entri model yang tidak lagi dipakai server dari manifest."""
    data = _baca_data_manifest(jalur_manifest)
    for nama in daftar_nama:
        if data["berkas"].pop(Path(nama).name, None) is None:
            raise GalatModel(f"{nama} tidak ada di manifest.")
        print(f"{Path(nama).name}: dihapus dari manifest.")
    _tulis_data_manifest(data, jalur_manifest)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Mengunduh dan memeriksa berkas model sesuai models/manifest.json."
    )
    aksi = parser.add_mutually_exclusive_group(required=True)
    aksi.add_argument(
        "--url-dasar",
        help="Alamat folder berkas model, misalnya "
        "https://huggingface.co/PEMILIK/ecodrop-terpadu-model/resolve/main",
    )
    aksi.add_argument("--periksa", action="store_true", help="Hanya memeriksa berkas lokal.")
    aksi.add_argument(
        "--tambah", nargs="+", type=Path, metavar="BERKAS", help="Mencatat berkas ke manifest."
    )
    aksi.add_argument(
        "--hapus", nargs="+", metavar="NAMA", help="Menghapus entri berkas dari manifest."
    )
    parser.add_argument("--direktori", type=Path, default=DIREKTORI_MODEL)
    parser.add_argument("--manifest", type=Path, default=BERKAS_MANIFEST)
    argumen = parser.parse_args()

    if argumen.tambah:
        tambah_ke_manifest(argumen.tambah, argumen.manifest)
        return 0
    if argumen.hapus:
        try:
            hapus_dari_manifest(argumen.hapus, argumen.manifest)
        except GalatModel as galat:
            print(galat, file=sys.stderr)
            return 1
        return 0

    daftar = muat_manifest(argumen.manifest)
    if argumen.periksa:
        masalah = periksa_semua(argumen.direktori, daftar)
        for pesan in masalah:
            print(pesan, file=sys.stderr)
        if not masalah:
            print(f"{len(daftar)} berkas cocok dengan manifest.")
        return 1 if masalah else 0

    # Token baca untuk repo model privat; kosong untuk repo publik.
    token = os.environ.get("MODEL_TOKEN", "").strip() or None
    try:
        with buat_klien(token) as klien:
            unduh_semua(argumen.url_dasar, argumen.direktori, daftar, klien)
    except GalatModel as galat:
        print(galat, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
