"""Menyimpan vektor potongan basis pengetahuan RAG ke data/rag/semat_potongan.json.

Berkas itu di-commit dan ikut ke image Docker, sehingga kontainer baru di
hosting tidak perlu menyemat ulang semua potongan saat mulai. Tanpa berkas
ini, setiap restart kontainer memakai sekitar 120 dari 1.000 kuota embedding
harian, dan RAG mati jika kuota sudah habis (lihat app/services/semat_tersimpan.py).

Jalankan dari folder backend/ setiap kali data/rag/sumber atau tabel 58 jenis
berubah, lalu commit berkasnya:

    python scripts/ekspor_semat_rag.py

Skrip membangun indeks data/chroma seperti saat server mulai (hanya potongan
yang belum punya vektor yang disemat, jadi butuh GEMINI_API_KEY dan kuota
embedding), lalu menulis semua vektornya. Jika kuota habis, skrip gagal tanpa
mengubah berkas.
"""

import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import ambil_pengaturan  # noqa: E402
from app.services import rag, semat_tersimpan  # noqa: E402


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    pengaturan = ambil_pengaturan()
    if pengaturan.gemini_api_key is None:
        print("GEMINI_API_KEY belum diisi di backend/.env.", file=sys.stderr)
        return 1
    # Skrip ini memang untuk RAG, jadi RAG_AKTIF=false di .env diabaikan.
    penasihat = rag.buat_penasihat(pengaturan.model_copy(update={"rag_aktif": True}))
    if penasihat is None:
        print(f"Indeks RAG gagal dibangun: {rag.keterangan_rag}", file=sys.stderr)
        return 1

    jalur = pengaturan.berkas_semat_rag
    nama = penasihat.penyemat.nama
    lama = semat_tersimpan.muat(jalur, nama)
    vektor = penasihat.indeks.vektor_per_sidik()
    semat_tersimpan.simpan(jalur, nama, vektor)
    baru, dibuang = len(vektor.keys() - lama.keys()), len(lama.keys() - vektor.keys())
    print(f"{len(vektor)} vektor ({nama}) disimpan ke {jalur}: {baru} baru, {dibuang} dibuang.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
