"""Pengujian gabungan: konsistensi saran dan lokasi (Rancangan Bagian 8, Keputusan 5).

Untuk setiap jenis dari 58 jenis, hasil POST /saran diperiksa terhadap tujuan
penyetoran di tabel 58 jenis:
1. tindakan harus sesuai jenis lokasi tujuan, misalnya collection point B3
   berarti treatment dan TPS berarti disposal;
2. teks saran tidak boleh mengarahkan ke jenis lokasi lain. Kalimat yang
   menyangkal ("tidak diterima bank sampah") tidak dihitung, sedangkan kalimat
   yang ragu ("sebagian bank sampah menerima, tanyakan dulu") dicatat sebagai
   perlu ditinjau.
Jenis tanpa lokasi setor (organik, tekstil, sebagian lainnya) tidak punya
tujuan yang bisa dilanggar, jadi hanya tindakannya yang diperiksa.

Pemeriksaan ini terutama untuk modul RAG Eco Advisor AI: jalankan pada server
dengan RAG asli (--url) setiap kali basis pengetahuan atau templat prompt
berubah. Karena keluaran LLM berubah-ubah, --ulang memanggil /saran beberapa
kali per jenis. Tanpa --url, saran diambil dari aplikasi di proses yang sama.

Pemakaian dari folder backend/:

    python scripts/uji_konsistensi_saran.py [--url URL] [--ulang 3]

Kode keluar 1 jika ada saran yang bertentangan.
"""

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.schemas.saran import HasilSaran  # noqa: E402
# Aturan pemeriksaan ada di app/services/konsistensi.py, karena POST /saran juga
# memakainya untuk menolak teks LLM yang mengarah ke jenis lokasi lain.
from app.services.konsistensi import Temuan, periksa_saran  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--url", help="alamat server yang sudah berjalan")
    parser.add_argument("--ulang", type=int, default=1, help="jumlah panggilan /saran per jenis")
    argumen = parser.parse_args()

    from app.services.taksonomi import ambil_jenis

    if argumen.url:
        import httpx

        klien = httpx.Client(base_url=argumen.url.rstrip("/"), timeout=120)
    else:
        # Aplikasi berjalan di proses ini, dan 58 panggilan /saran melewati batas
        # inferensi bawaan, jadi pembatas laju dimatikan sebelum aplikasi dimuat.
        os.environ["BATAS_PERMINTAAN_PER_MENIT"] = "0"
        os.environ["BATAS_INFERENSI_PER_MENIT"] = "0"

        from fastapi.testclient import TestClient

        from app.main import app

        klien = TestClient(app)

    semua_jenis = ambil_jenis()
    temuan: list[Temuan] = []
    for kode, jenis in semua_jenis.items():
        for _ in range(argumen.ulang):
            respons = klien.post("/saran", json={"kode_jenis": kode})
            if respons.status_code != 200:
                raise SystemExit(f"/saran {kode} -> {respons.status_code}: {respons.text[:300]}")
            temuan += periksa_saran(jenis, HasilSaran.model_validate(respons.json()))

    diperiksa = sum(1 for j in semua_jenis.values() if j.jenis_lokasi)
    bertentangan = [t for t in temuan if t.tingkat == "bertentangan"]
    print(
        f"{diperiksa} jenis berlokasi setor diperiksa ({argumen.ulang} kali per jenis); "
        f"{len(semua_jenis) - diperiksa} jenis tanpa lokasi hanya diperiksa tindakannya."
    )
    print(f"Bertentangan: {len(bertentangan)}. Perlu ditinjau: {len(temuan) - len(bertentangan)}.")
    for t in temuan:
        print(f"- [{t.tingkat}] {t.kode_jenis}: {t.keterangan}")
    sys.exit(1 if bertentangan else 0)


if __name__ == "__main__":
    main()
