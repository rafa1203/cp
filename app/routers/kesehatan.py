"""GET /kesehatan: pemeriksaan server untuk platform hosting dan tim."""

from fastapi import APIRouter, Request

from app.config import PengaturanDep
from app.routers.deteksi import DetektorDep
from app.routers.identifikasi import PengenalDep
from app.routers.klasifikasi12 import PengklasifikasiDep
from app.routers.saran import PenasihatDep
from app.schemas.kesehatan import HasilKesehatan, StatusModul, StatusSemuaModul
from app.services.identifikasi import anggota_pengenal
from app.services.openclip import PengenalOpenClip
from app.services.rekomendasi import ambil_lokasi
from app.services.taksonomi import ambil_jenis
from app.services.yolo_jenis import PengenalYoloJenis

router = APIRouter(prefix="/kesehatan", tags=["kesehatan"])


@router.get("", summary="Status server dan modul")
def kesehatan(
    request: Request,
    pengaturan: PengaturanDep,
    pengenal: PengenalDep,
    detektor: DetektorDep,
    pengklasifikasi: PengklasifikasiDep,
    penasihat: PenasihatDep,
) -> HasilKesehatan:
    """Menunjukkan modul mana yang memakai model asli dan mana yang masih tiruan."""

    def status_modul(siap: bool) -> StatusModul:
        if siap:
            return StatusModul.asli
        return StatusModul.tiruan if pengaturan.izinkan_data_tiruan else StatusModul.nonaktif

    # Pengenal jenis bisa berupa satu model atau gabungan best.pt dan OpenCLIP.
    anggota = anggota_pengenal(pengenal)

    def status_pengenal(kelas: type) -> StatusModul:
        if any(isinstance(model, kelas) for model in anggota):
            return StatusModul.asli
        return StatusModul.tidak_dipakai if anggota else status_modul(False)

    return HasilKesehatan(
        versi=request.app.version,
        modul=StatusSemuaModul(
            yolo_klasifikasi=status_pengenal(PengenalYoloJenis),
            openclip=status_pengenal(PengenalOpenClip),
            yolo=status_modul(detektor is not None),
            mobilenet=(
                status_modul(pengklasifikasi is not None)
                if pengaturan.mobilenet_aktif
                else StatusModul.nonaktif
            ),
            # Tiruan atau nonaktif: teks saran diambil dari catatan tabel 58 jenis.
            rag=status_modul(penasihat is not None),
        ),
        jumlah_jenis=len(ambil_jenis()),
        jumlah_lokasi=sum(len(daftar) for daftar in ambil_lokasi().values()),
    )
