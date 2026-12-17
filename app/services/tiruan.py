"""Data tiruan untuk endpoint yang modelnya belum siap.

Fungsi di sini mengembalikan respons yang sesuai skema API, supaya aplikasi
Flutter bisa disambungkan ke server sebelum model selesai. Setiap fungsi akan
diganti oleh modul aslinya. Kode dan nama jenis diambil dari daftar 58 jenis
yang asli, tetapi pilihan jenis dan peluangnya masih tiruan.

GET /jenis dan GET /rekomendasi sudah memakai data asli dan tidak lewat modul ini.
POST /saran juga tidak: tanpa RAG, sarannya diambil dari tabel 58 jenis
(app/services/saran_tabel.py).
"""

from app.config import Pengaturan
from app.schemas.deteksi import HasilDeteksi, ObjekTerdeteksi
from app.schemas.identifikasi import HasilIdentifikasi, SaranJenis
from app.schemas.klasifikasi import HasilKlasifikasi12, PeluangLabel
from app.schemas.pindai import HasilPindai, ObjekPindai, SumberKotak
from app.schemas.umum import KelasYolo, Kotak, Label12
from app.services.taksonomi import (
    kandidat_perlu_dibatasi,
    saran_jenis,
    tentukan_status,
)

# Kode tiruan per kelas YOLO, mengikuti kandidat pada Tabel 4.2.
_KODE_TIRUAN_PER_KELAS: dict[KelasYolo, tuple[str, str, str]] = {
    KelasYolo.plastik: ("AN05", "AN06", "B305"),
    KelasYolo.kertas_kardus: ("AN01", "AN04", "RS04"),
    KelasYolo.logam: ("AN12", "B306", "AN13"),
    KelasYolo.kaca: ("AN16", "AN17", "B301"),
    KelasYolo.organik: ("OR02", "OR01", "LN01"),
}
# Dipakai saat kandidat tidak dibatasi (pencarian di seluruh 58 jenis).
_KODE_TIRUAN_SEMUA_JENIS = ("RS06", "AN11", "EK07")


def _saran_tiruan(kode_kandidat: tuple[str, str, str], peluang_teratas: float) -> list[SaranJenis]:
    sisa = 1 - peluang_teratas
    daftar_peluang = (peluang_teratas, sisa * 0.6, sisa * 0.25)
    return [
        saran_jenis(kode, peluang)
        for kode, peluang in zip(kode_kandidat, daftar_peluang, strict=True)
    ]


def identifikasi(
    kelas_yolo: KelasYolo | None,
    confidence_yolo: float | None,
    pengaturan: Pengaturan,
    peluang_teratas: float = 0.82,
) -> HasilIdentifikasi:
    # TODO(Rafah): ganti dengan OpenCLIP ViT-B/32 ONNX. Kalimat pembanding ada di
    # kolom deskripsi_foto pada data/jenis_sampah.csv. Penyaringan kandidat
    # menunggu tabel pemetaan YOLO per kode.
    dibatasi = kandidat_perlu_dibatasi(
        kelas_yolo, confidence_yolo, pengaturan.ambang_penyaringan_kandidat
    )
    if dibatasi and kelas_yolo is not None:
        kode = _KODE_TIRUAN_PER_KELAS[kelas_yolo]
    else:
        kode = _KODE_TIRUAN_SEMUA_JENIS
    saran = _saran_tiruan(kode, peluang_teratas)
    return HasilIdentifikasi(
        saran=saran,
        status=tentukan_status(saran[0].peluang, pengaturan.ambang_openclip),
        kandidat_dibatasi=dibatasi,
    )


def _deteksi_mentah(lebar: int, tinggi: int) -> list[tuple[Kotak, KelasYolo, float, float]]:
    """Dua objek tiruan: (kotak, kelas YOLO, confidence YOLO, peluang OpenCLIP).

    Objek pertama yakin (status terpilih). Objek kedua punya confidence YOLO
    rendah, yaitu di atas AMBANG_YOLO (0,434) tetapi di bawah ambang penyaringan
    (0,5), dan peluang OpenCLIP di bawah 0,6 (status perlu_konfirmasi), supaya
    kedua keadaan bisa diuji di aplikasi.
    """
    return [
        (
            Kotak(x1=0.10 * lebar, y1=0.20 * tinggi, x2=0.45 * lebar, y2=0.80 * tinggi),
            KelasYolo.plastik,
            0.91,
            0.82,
        ),
        (
            Kotak(x1=0.55 * lebar, y1=0.35 * tinggi, x2=0.90 * lebar, y2=0.75 * tinggi),
            KelasYolo.logam,
            0.45,
            0.45,
        ),
    ]


def deteksi(lebar: int, tinggi: int, pengaturan: Pengaturan) -> HasilDeteksi:
    # TODO(Sandi): ganti dengan inferensi YOLO ONNX.
    objek = [
        ObjekTerdeteksi(kotak=kotak, kelas_yolo=kelas, confidence=confidence)
        for kotak, kelas, confidence, _ in _deteksi_mentah(lebar, tinggi)
        if confidence >= pengaturan.ambang_yolo
    ]
    return HasilDeteksi(lebar_foto=lebar, tinggi_foto=tinggi, objek=objek)


def pindai(lebar: int, tinggi: int, pengaturan: Pengaturan) -> HasilPindai:
    # TODO(Rafah): gabungkan YOLO, pemotongan dengan margin, dan OpenCLIP.
    objek = [
        ObjekPindai(
            kotak=kotak,
            sumber_kotak=SumberKotak.yolo,
            kelas_yolo=kelas,
            confidence_yolo=confidence,
            identifikasi=identifikasi(kelas, confidence, pengaturan, peluang),
        )
        for kotak, kelas, confidence, peluang in _deteksi_mentah(lebar, tinggi)
        if confidence >= pengaturan.ambang_yolo
    ]
    if not objek:
        # Jalan keluar jika YOLO tidak menemukan objek: OpenCLIP pada foto utuh.
        objek = [
            ObjekPindai(
                kotak=Kotak(x1=0, y1=0, x2=lebar, y2=tinggi),
                sumber_kotak=SumberKotak.foto_utuh,
                identifikasi=identifikasi(None, None, pengaturan),
            )
        ]
    return HasilPindai(lebar_foto=lebar, tinggi_foto=tinggi, objek=objek)


def klasifikasi_12() -> HasilKlasifikasi12:
    # TODO(Reza): ganti dengan MobileNetV2 ONNX.
    return HasilKlasifikasi12(
        prediksi=[
            PeluangLabel(label=Label12.plastic, peluang=0.71),
            PeluangLabel(label=Label12.trash, peluang=0.18),
            PeluangLabel(label=Label12.paper, peluang=0.06),
        ]
    )
