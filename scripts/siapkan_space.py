"""Menyiapkan folder repo Hugging Face Space dari isi backend/.

Space Docker membutuhkan Dockerfile dan README.md (dengan bagian YAML) di akar
repo, sedangkan di repo ini keduanya ada di backend/. Skrip ini:

1. menyalin berkas backend yang dibutuhkan image, menurut git, sehingga berkas
   yang diabaikan .gitignore (backend/.env, models/, data/indeks_rag, data/admin)
   tidak pernah ikut;
2. menulis README.md Space beserta daftar variabel dan secret yang harus diisi;
3. memeriksa bahwa tidak ada kunci API, token, atau hash sandi yang ikut tersalin.

Skrip tidak mengunggah apa pun. Perintah unggahnya dicetak di akhir; langkah
lengkapnya ada di docs/Panduan_Hosting.md.

Pemakaian, dari folder backend/:

    python scripts/siapkan_space.py --space PEMILIK/ecodrop-terpadu
"""

import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

DIREKTORI_BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(DIREKTORI_BACKEND))

from app.config import ambil_pengaturan  # noqa: E402

KELUARAN_BAWAAN = DIREKTORI_BACKEND.parent / "dist" / "hf-space"
# Kalimat di README.md Space; menandai folder keluaran yang boleh dihapus skrip ini.
PENANDA = "dibuat dengan `backend/scripts/siapkan_space.py`"

# Berkas yang dibutuhkan Dockerfile; sisanya (tes, skrip evaluasi) tidak ikut.
BERKAS_DISERTAKAN = {
    "Dockerfile",
    ".dockerignore",
    "pyproject.toml",
    "models/manifest.json",
    "scripts/unduh_model.py",
}
AWALAN_DISERTAKAN = ("app/", "data/")
# Sama dengan .dockerignore: hasil evaluasi tidak dibutuhkan server.
AWALAN_DIKECUALIKAN = ("data/rag/hasil/", "data/rag/sumber_mentah/", "data/chroma/", "data/indeks_rag/", "data/admin/")

POLA_RAHASIA = {
    "kunci Google API": re.compile(r"AIza[0-9A-Za-z_\-]{35}"),
    "kunci Gemini": re.compile(r"\bAQ\.[0-9A-Za-z_\-]{30,}"),
    "token Hugging Face": re.compile(r"\bhf_[0-9A-Za-z]{30,}"),
    "isian rahasia": re.compile(
        # Isian berisi nilai; nilai dari perintah shell seperti "$(cat ...)" bukan rahasia.
        r"(?m)^\s*(GEMINI_API_KEY|ADMIN_SANDI_HASH|ADMIN_KUNCI_SESI|HF_TOKEN|MODEL_TOKEN)\s*=\s*(?![\"']?\$)\S"
    ),
    "hash sandi admin": re.compile(r"pbkdf2_sha256:\d+:[0-9A-Za-z_\-]{16,}:[0-9A-Za-z_\-]{20,}"),
}

README_SPACE = """\
---
title: EcoDrop Terpadu
emoji: ♻️
colorFrom: green
colorTo: blue
sdk: docker
app_port: 8000
pinned: false
short_description: {deskripsi_singkat}
---

# EcoDrop Terpadu (server)

Server FastAPI aplikasi EcoDrop Terpadu: gabungan Capstone Project SmartWaste AI,
Eco Advisor AI, dan EcoDrop (Teknik Informatika, Universitas Mercu Buana).
Aplikasi Android mengirim foto sampah ke server ini, lalu menampilkan jenisnya,
cara menanganinya, dan lokasi setor terdekat di DKI Jakarta. Foto tidak disimpan.

- Halaman depan: status modul dan alamat server untuk aplikasi.
- `/docs`: dokumentasi API. `/kesehatan`: status dalam JSON.
- `/admin`: panel admin. Buka langsung di `{alamat_space}/admin`, bukan di dalam halaman huggingface.co.

Folder ini dibuat dengan `backend/scripts/siapkan_space.py`; ubah kodenya di repo
utama, bukan di sini.

## Settings → Variables and secrets

| Nama | Jenis | Isi |
|---|---|---|
| `MODEL_URL_DASAR` | Variable | `https://huggingface.co/{repo_model}/resolve/main` |
| `HF_TOKEN` | Secret | Token baca Hugging Face, karena repo model privat |
| `GEMINI_API_KEY` | Secret | Kunci Gemini untuk saran RAG; tanpa ini saran diambil dari tabel 58 jenis |
| `ADMIN_SANDI_HASH` | Secret | Hasil `python scripts/buat_sandi_admin.py`; tanpa ini login admin mati |
| `ADMIN_KUNCI_SESI` | Secret | Teks acak panjang, agar sesi admin tetap sah setelah restart |
| `CORS_ASAL` | Variable | Alamat versi web di Netlify, misalnya `https://ecodrop-terpadu.netlify.app` |

Disk Space gratis tidak permanen: statistik, perubahan lokasi, dan berkas
sumber yang diunggah lewat panel admin hilang setiap kali Space dimulai ulang.
"""


def daftar_berkas() -> list[str]:
    """Berkas backend menurut git (termasuk yang belum di-commit, tanpa yang diabaikan)."""
    keluaran = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z", "--", "."],
        cwd=DIREKTORI_BACKEND,
        capture_output=True,
        check=True,
    ).stdout.decode("utf-8")
    hasil = set()
    for jalur in filter(None, keluaran.split("\0")):
        jalur = jalur.replace("\\", "/")
        if not (DIREKTORI_BACKEND / jalur).is_file():
            continue  # sudah dihapus dari folder kerja
        if "__pycache__/" in jalur or jalur.startswith(AWALAN_DIKECUALIKAN):
            continue
        if jalur in BERKAS_DISERTAKAN or jalur.startswith(AWALAN_DISERTAKAN):
            hasil.add(jalur)
    hilang = BERKAS_DISERTAKAN - hasil
    if hilang:
        raise SystemExit(f"Berkas wajib tidak ditemukan: {', '.join(sorted(hilang))}")
    return sorted(hasil)


def salin(asal: Path, tujuan: Path) -> None:
    """Menyalin berkas; berkas teks disalin dengan akhir baris LF.

    Folder kerja di Windows bisa berisi CRLF walaupun git menyimpannya sebagai LF,
    sedangkan baris RUN Dockerfile yang berakhir CRLF rusak di shell Linux.
    """
    data = asal.read_bytes()
    if b"\0" not in data and b"\r\n" in data:
        try:
            data.decode("utf-8")
        except UnicodeDecodeError:
            pass
        else:
            data = data.replace(b"\r\n", b"\n")
    tujuan.write_bytes(data)


def nilai_rahasia_lokal() -> list[str]:
    """Nilai rahasia dari backend/.env, untuk dicari di berkas salinan (tidak pernah dicetak)."""
    pengaturan = ambil_pengaturan()
    nilai = []
    for rahasia in (pengaturan.gemini_api_key, pengaturan.admin_sandi_hash, pengaturan.admin_kunci_sesi):
        if rahasia is not None and len(rahasia.get_secret_value().strip()) >= 12:
            nilai.append(rahasia.get_secret_value().strip())
    return nilai


def periksa_rahasia(direktori: Path) -> list[str]:
    """Daftar temuan (nama berkas dan jenis rahasia, tanpa nilainya)."""
    nilai_lokal = nilai_rahasia_lokal()
    temuan = []
    for berkas in sorted(direktori.rglob("*")):
        if not berkas.is_file():
            continue
        relatif = berkas.relative_to(direktori).as_posix()
        if berkas.name.startswith(".env"):
            temuan.append(f"{relatif}: berkas .env")
            continue
        try:
            teks = berkas.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            teks = berkas.read_bytes().decode("latin-1")
        for nama, pola in POLA_RAHASIA.items():
            if pola.search(teks):
                temuan.append(f"{relatif}: {nama}")
        if any(nilai in teks for nilai in nilai_lokal):
            temuan.append(f"{relatif}: nilai rahasia dari backend/.env")
    return temuan


def kosongkan(direktori: Path) -> None:
    """Menghapus folder keluaran lama, hanya jika folder itu dibuat skrip ini atau kosong."""
    if not direktori.exists():
        return
    readme = direktori / "README.md"
    dibuat_skrip = readme.is_file() and PENANDA in readme.read_text(encoding="utf-8")
    if not dibuat_skrip and any(direktori.iterdir()):
        raise SystemExit(
            f"{direktori} sudah berisi berkas lain. Pilih folder kosong dengan --keluaran."
        )
    shutil.rmtree(direktori)


def alamat_space(space: str) -> str:
    # Subdomain Space: pemilik-nama, huruf kecil, karakter selain huruf dan angka menjadi tanda hubung.
    return "https://" + re.sub(r"[^a-z0-9]+", "-", space.lower().replace("/", "-")).strip("-") + ".hf.space"


def main() -> int:
    parser = argparse.ArgumentParser(description="Menyiapkan folder repo Hugging Face Space dari backend/.")
    parser.add_argument("--space", default="PEMILIK/ecodrop-terpadu", help="Id Space, misalnya rafah/ecodrop-terpadu")
    parser.add_argument("--repo-model", help="Id repo model; bawaan PEMILIK/ecodrop-terpadu-model")
    parser.add_argument("--keluaran", type=Path, default=KELUARAN_BAWAAN)
    argumen = parser.parse_args()

    pemilik = argumen.space.split("/")[0]
    repo_model = argumen.repo_model or f"{pemilik}/ecodrop-terpadu-model"
    keluaran: Path = argumen.keluaran.resolve()

    berkas = daftar_berkas()
    kosongkan(keluaran)
    for jalur in berkas:
        tujuan = keluaran / jalur
        tujuan.parent.mkdir(parents=True, exist_ok=True)
        salin(DIREKTORI_BACKEND / jalur, tujuan)
    deskripsi_singkat = "Kenali sampah, cara menangani, dan lokasi setor di Jakarta"
    assert len(deskripsi_singkat) <= 60  # batas short_description Hugging Face
    (keluaran / "README.md").write_text(
        README_SPACE.format(
            deskripsi_singkat=deskripsi_singkat,
            repo_model=repo_model,
            alamat_space=alamat_space(argumen.space),
        ),
        encoding="utf-8",
        newline="\n",
    )

    temuan = periksa_rahasia(keluaran)
    if temuan:
        shutil.rmtree(keluaran)
        print("Dibatalkan, ada rahasia yang ikut tersalin (folder keluaran dihapus):", file=sys.stderr)
        for baris in temuan:
            print(f"  {baris}", file=sys.stderr)
        return 1

    ukuran = sum(p.stat().st_size for p in keluaran.rglob("*") if p.is_file())
    print(f"{len(berkas) + 1} berkas ({ukuran / 1_000_000:.1f} MB) disiapkan di {keluaran}")
    print("Pemeriksaan rahasia: bersih (tanpa .env, kunci API, token, atau hash sandi).")

    if not (DIREKTORI_BACKEND / "data" / "rag" / "semat_potongan.json").is_file():
        print(
            "\nPeringatan: data/rag/semat_potongan.json belum ada. Setiap kali Space mulai, "
            "RAG menyemat ulang semua potongan dan memakai kuota embedding Gemini. "
            "Buat berkasnya dengan: python scripts/ekspor_semat_rag.py"
        )

    manifest = json.loads((DIREKTORI_BACKEND / "models" / "manifest.json").read_text(encoding="utf-8"))
    print("\nLangkah berikutnya (lihat docs/Panduan_Hosting.md):")
    print("  1. Login sekali:  hf auth login")
    print("  2. Unggah model ke repo model privat (dari folder backend/):")
    for nama in manifest["berkas"]:
        print(f"       hf upload {repo_model} models/{nama} {nama} --private")
    print(f"  3. Buat Space Docker {argumen.space}, lalu isi Variables and secrets sesuai README.md di folder keluaran.")
    print(f"  4. Unggah folder ini:  hf upload {argumen.space} \"{keluaran}\" . --type space")
    print(f"  5. Setelah build selesai, buka {alamat_space(argumen.space)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
