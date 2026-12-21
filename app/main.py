"""Titik masuk backend EcoDrop Terpadu."""

from fastapi import Depends, FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, RedirectResponse
from starlette.formparsers import MultiPartParser

from app.config import ambil_pengaturan, daftar_cors_asal
from app.routers import (
    admin,
    beranda,
    daur_ulang,
    deteksi,
    identifikasi,
    jenis,
    kesehatan,
    klasifikasi12,
    pindai,
    rekomendasi,
    saran,
)
from app.services.admin_auth import PerluLogin
from app.services.basis_pengetahuan import ambil_basis_pengetahuan
from app.services.identifikasi import ambil_pengenal_jenis
from app.services.mobilenet import ambil_pengklasifikasi
from app.services.pembatas_laju import batasi_umum
from app.services.rag import ambil_penasihat
from app.services.rekomendasi import ambil_lokasi
from app.services.statistik import MiddlewareStatistik, ambil_pencatat
from app.services.taksonomi import (
    JenisTidakDikenal,
    ambil_jenis,
    ambil_pemetaan_label_12,
    ambil_pemetaan_yolo,
)
from app.services.yolo import ambil_detektor

pengaturan = ambil_pengaturan()
batas_unggahan = pengaturan.batas_ukuran_foto_mb * 1024 * 1024

# Foto pengguna tidak boleh disimpan di server. Secara bawaan Starlette menulis
# unggahan di atas 1 MB ke berkas sementara di disk. Batas spool dinaikkan sama
# dengan batas unggahan supaya foto selalu berada di memori saja.
MultiPartParser.spool_max_size = batas_unggahan

# Muat data dan model sejak awal agar berkas yang rusak langsung ketahuan saat server mulai.
ambil_jenis()
ambil_pemetaan_yolo()
ambil_pemetaan_label_12()
ambil_lokasi()
ambil_pengenal_jenis()
ambil_detektor()
ambil_pengklasifikasi()
# Basis pengetahuan selalu diperiksa; indeks RAG hanya dibangun jika ada kunci Gemini.
ambil_basis_pengetahuan()
ambil_penasihat()
ambil_pencatat()

app = FastAPI(
    title="EcoDrop Terpadu API",
    summary="Deteksi, identifikasi, saran penanganan, dan lokasi setor sampah di DKI Jakarta.",
    version="0.1.0",
    max_body_size=batas_unggahan,
    dependencies=[Depends(batasi_umum)],
)

for modul in (
    pindai, deteksi, identifikasi, saran, daur_ulang, rekomendasi, jenis, klasifikasi12, kesehatan,
    admin, beranda,
):
    app.include_router(modul.router)

# Waktu respons endpoint aplikasi dicatat untuk halaman statistik admin.
app.add_middleware(MiddlewareStatistik)

# Versi web aplikasi (Netlify) memanggil API dari alamat lain. Middleware ini
# ditambahkan terakhir agar menjadi lapisan terluar: preflight dijawab sebelum
# pembatas laju dan statistik, dan jawaban 429 pun membawa header CORS.
if asal_web := daftar_cors_asal(pengaturan):
    app.add_middleware(
        CORSMiddleware,
        allow_origins=asal_web,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
        # Dibaca aplikasi: asal teks saran, dan lama tunggu setelah 429.
        expose_headers=["X-Sumber-Saran", "Retry-After"],
        max_age=600,
    )


@app.exception_handler(PerluLogin)
def arahkan_ke_login(_: Request, __: PerluLogin) -> RedirectResponse:
    return RedirectResponse("/admin/masuk", status.HTTP_303_SEE_OTHER)


@app.exception_handler(JenisTidakDikenal)
def tangani_jenis_tidak_dikenal(_: Request, galat: JenisTidakDikenal) -> JSONResponse:
    return JSONResponse(status_code=status.HTTP_404_NOT_FOUND, content={"detail": str(galat)})
