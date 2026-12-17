"""GET /: halaman depan server untuk orang yang membuka alamat hosting di peramban.

Halaman ini bukan bagian API aplikasi dan tidak masuk OpenAPI. Isinya status
modul (sama dengan GET /kesehatan), alamat server yang diketik di aplikasi
Android, dan tautan ke dokumentasi API serta panel admin.
"""

from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse

from app.config import PengaturanDep
from app.routers.admin import templates
from app.routers.deteksi import DetektorDep
from app.routers.identifikasi import PengenalDep
from app.routers.kesehatan import kesehatan
from app.routers.klasifikasi12 import PengklasifikasiDep
from app.routers.saran import PenasihatDep
from app.schemas.kesehatan import StatusModul

router = APIRouter(include_in_schema=False)

NAMA_MODUL = {
    "yolo": "Deteksi objek (YOLO SmartWaste)",
    "yolo_klasifikasi": "Pengenal 58 jenis (YOLO11s-cls)",
    "openclip": "Pengenal 58 jenis (OpenCLIP)",
    "rag": "Saran penanganan (RAG Gemini)",
    "mobilenet": "Klasifikasi 12 kelas (MobileNetV2, pembanding)",
}

KETERANGAN_STATUS = {
    StatusModul.asli: "aktif",
    StatusModul.tiruan: "data tiruan",
    StatusModul.nonaktif: "nonaktif",
    StatusModul.tidak_dipakai: "tidak dipakai",
}


def _alamat_publik(request: Request) -> str:
    """Alamat server seperti yang dilihat peramban, termasuk di belakang proxy hosting.

    Hanya ditampilkan kembali ke peramban yang sama, jadi header dari klien aman dipakai.
    """
    skema = request.headers.get("x-forwarded-proto", request.url.scheme).split(",")[0].strip()
    host = request.headers.get("x-forwarded-host") or request.headers.get("host") or request.url.netloc
    return f"{skema}://{host.split(',')[0].strip()}"


@router.get("/")
def beranda(
    request: Request,
    pengaturan: PengaturanDep,
    pengenal: PengenalDep,
    detektor: DetektorDep,
    pengklasifikasi: PengklasifikasiDep,
    penasihat: PenasihatDep,
) -> HTMLResponse:
    hasil = kesehatan(request, pengaturan, pengenal, detektor, pengklasifikasi, penasihat)
    modul = [
        (NAMA_MODUL[kunci], status, KETERANGAN_STATUS[status])
        for kunci, status in hasil.modul
        if status != StatusModul.tidak_dipakai
    ]
    respons = templates.TemplateResponse(
        request,
        "beranda.html",
        {
            "alamat": _alamat_publik(request),
            "modul": modul,
            "rag_aktif": hasil.modul.rag == StatusModul.asli,
            "jumlah_jenis": hasil.jumlah_jenis,
            "jumlah_lokasi": hasil.jumlah_lokasi,
            "versi": hasil.versi,
        },
    )
    respons.headers["X-Content-Type-Options"] = "nosniff"
    respons.headers["Referrer-Policy"] = "same-origin"
    # Tanpa frame-ancestors: halaman Space Hugging Face menampilkan halaman ini di iframe.
    respons.headers["Content-Security-Policy"] = (
        "default-src 'none'; style-src 'unsafe-inline'; img-src 'self' data:; base-uri 'none'; form-action 'none'"
    )
    return respons
