"""Cakupan basis pengetahuan RAG per jenis, untuk memeriksa pemetaan data/rag/sumber.

Untuk setiap jenis dari 58 jenis, skrip ini menampilkan potongan dokumen yang
ditandai dengan kode jenisnya, dan banyaknya potongan sekelompok yang dipakai
jika potongan berkode kurang dari tiga (Rancangan Bagian 5). Tidak butuh kunci Gemini.

Pemakaian dari folder backend/:

    python scripts/periksa_basis_pengetahuan.py [--kode AN01,LN02]
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services.basis_pengetahuan import ambil_basis_pengetahuan  # noqa: E402
from app.services.rag import MINIMUM_POTONGAN_KODE  # noqa: E402
from app.services.taksonomi import ambil_jenis  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--kode", help="hanya kode jenis ini, dipisah koma")
    argumen = parser.parse_args()

    potongan = ambil_basis_pengetahuan()
    dokumen = [p for p in potongan if not p.id.startswith("jenis:")]
    semua_jenis = ambil_jenis()
    kode_dipilih = argumen.kode.upper().split(",") if argumen.kode else list(semua_jenis)

    print(f"{len(potongan)} potongan: {len(potongan) - len(dokumen)} dari tabel 58 jenis, {len(dokumen)} dari dokumen.\n")
    diperluas = 0
    for kode in kode_dipilih:
        jenis = semua_jenis[kode]
        berkode = [p for p in dokumen if kode in p.kode_jenis]
        sekelompok = [p for p in dokumen if jenis.kelompok in p.kelompok and kode not in p.kode_jenis]
        perlu_diperluas = 1 + len(berkode) < MINIMUM_POTONGAN_KODE
        diperluas += perlu_diperluas
        print(
            f"{kode} {jenis.nama} [{jenis.kelompok.value}]: {len(berkode)} potongan berkode"
            + (f", diperluas ke {len(sekelompok)} potongan sekelompok" if perlu_diperluas else "")
        )
        for p in berkode:
            print(f"    - {p.singkatan}, {p.rujukan}")
    print(f"\n{diperluas} dari {len(kode_dipilih)} jenis memakai perluasan ke kelompok.")


if __name__ == "__main__":
    main()
