"""Mengambil respons asli backend sebagai fixture tes aplikasi Flutter.

Jalankan ulang setiap kali skema API berubah, lalu jalankan `flutter test`:

    cd backend
    python scripts/ambil_fixture_flutter.py

Jalankan dengan RAG_AKTIF=false agar saran_AN05.json berasal dari tabel dan
tidak memakai kuota Gemini. Hasil ditulis ke mobile/test/fixtures/. Tes model Flutter akan gagal jika model
Dart belum mengikuti skema yang baru.
"""

import io
import json
import sys
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

DIREKTORI_BACKEND = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(DIREKTORI_BACKEND))

from app.main import app  # noqa: E402
from app.services.identifikasi import ambil_pengenal_jenis  # noqa: E402

TUJUAN = DIREKTORI_BACKEND.parent / "mobile" / "test" / "fixtures"
MONAS = {"lat": -6.1754, "lon": 106.8272}


def simpan(nama: str, data: object) -> None:
    isi = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
    (TUJUAN / nama).write_text(isi, encoding="utf-8")
    print("tersimpan", nama)


def main() -> None:
    TUJUAN.mkdir(parents=True, exist_ok=True)
    berkas = io.BytesIO()
    Image.new("RGB", (640, 480), (40, 120, 60)).save(berkas, "PNG")
    foto = {"foto": ("sampah.png", berkas.getvalue())}
    klien = TestClient(app)

    # Versi tiruan memuat dua objek dengan status terpilih dan perlu_konfirmasi.
    app.dependency_overrides[ambil_pengenal_jenis] = lambda: None
    simpan("pindai_tiruan.json", klien.post("/pindai", files=foto).json())
    app.dependency_overrides.clear()
    if ambil_pengenal_jenis() is not None:
        simpan("pindai_model.json", klien.post("/pindai", files=foto).json())

    simpan("saran_AN05.json", klien.post("/saran", json={"kode_jenis": "AN05"}).json())
    simpan(
        "rekomendasi_EK01.json",
        klien.get("/rekomendasi", params={"kode_jenis": "EK01", **MONAS, "batas": 3}).json(),
    )
    simpan(
        "rekomendasi_OR01.json",
        klien.get("/rekomendasi", params={"kode_jenis": "OR01", **MONAS}).json(),
    )
    simpan(
        "rekomendasi_luar_dki.json",
        klien.get(
            "/rekomendasi", params={"kode_jenis": "AN10", "lat": -6.91, "lon": 107.61, "batas": 2}
        ).json(),
    )
    # Daur ulang: ide berlangkah (AN05), ide berupa uraian (OR01), dan jenis berbahaya (B301).
    for kode in ("AN05", "OR01", "B301"):
        simpan(f"daur_ulang_{kode}.json", klien.get(f"/daur-ulang/{kode}").json())
    # Dengan RAG_AKTIF=false asisten menjawab tidak_tersedia.
    simpan(
        "tanya_daur_ulang_tidak_tersedia.json",
        klien.post("/daur-ulang/tanya", json={"kode_jenis": "AN05", "pertanyaan": "Bisa jadi apa?"}).json(),
    )
    simpan("jenis.json", klien.get("/jenis").json())
    simpan("kesehatan.json", klien.get("/kesehatan").json())


if __name__ == "__main__":
    main()
