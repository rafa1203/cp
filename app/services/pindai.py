"""Pindai satu foto: deteksi YOLO, potong setiap kotak, lalu identifikasi jenisnya."""

from PIL import Image

from app.config import Pengaturan
from app.schemas.deteksi import ObjekTerdeteksi
from app.schemas.pindai import HasilPindai, ObjekPindai, SumberKotak
from app.schemas.umum import Kotak
from app.services.identifikasi import PengenalJenis, identifikasi


def potong_dengan_margin(gambar: Image.Image, kotak: Kotak, margin: float) -> Image.Image | None:
    """Memotong kotak dengan tambahan margin di setiap sisi, dibatasi tepi foto.

    Margin adalah fraksi dari lebar dan tinggi kotak. None jika kotaknya kosong.
    """
    lebar_kotak, tinggi_kotak = kotak.x2 - kotak.x1, kotak.y2 - kotak.y1
    kiri = round(max(0.0, kotak.x1 - margin * lebar_kotak))
    atas = round(max(0.0, kotak.y1 - margin * tinggi_kotak))
    kanan = round(min(float(gambar.width), kotak.x2 + margin * lebar_kotak))
    bawah = round(min(float(gambar.height), kotak.y2 + margin * tinggi_kotak))
    if kanan - kiri < 1 or bawah - atas < 1:
        return None
    return gambar.crop((kiri, atas, kanan, bawah))


def pindai(
    gambar: Image.Image,
    deteksi_yolo: list[ObjekTerdeteksi],
    pengenal: PengenalJenis,
    pengaturan: Pengaturan,
) -> HasilPindai:
    objek = []
    for deteksi in deteksi_yolo:
        if deteksi.confidence < pengaturan.ambang_yolo:
            continue
        potongan = potong_dengan_margin(gambar, deteksi.kotak, pengaturan.margin_potongan)
        if potongan is None:
            continue
        # Tanpa penyaringan, pengenal mencari di seluruh 58 jenis; kelas YOLO tetap
        # dikembalikan di respons (lihat penyaringan_kandidat_yolo di config.py).
        kelas_saring = deteksi.kelas_yolo if pengaturan.penyaringan_kandidat_yolo else None
        objek.append(
            ObjekPindai(
                kotak=deteksi.kotak,
                sumber_kotak=SumberKotak.yolo,
                kelas_yolo=deteksi.kelas_yolo,
                confidence_yolo=deteksi.confidence,
                identifikasi=identifikasi(
                    potongan, kelas_saring, deteksi.confidence, pengenal, pengaturan
                ),
            )
        )
    if not objek:
        # Jalan keluar jika YOLO tidak menemukan objek: pengenal jenis pada foto utuh.
        objek = [
            ObjekPindai(
                kotak=Kotak(x1=0, y1=0, x2=gambar.width, y2=gambar.height),
                sumber_kotak=SumberKotak.foto_utuh,
                identifikasi=identifikasi(gambar, None, None, pengenal, pengaturan),
            )
        ]
    return HasilPindai(lebar_foto=gambar.width, tinggi_foto=gambar.height, objek=objek)
