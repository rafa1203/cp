"""Tipe bersama yang dipakai lintas endpoint.

Semua nilai di sini berasal dari docs/Rancangan_Integrasi_EcoDrop_Terpadu.md.
Taksonomi 58 jenis adalah satu-satunya acuan label (Keputusan 1). Label YOLO dan
MobileNetV2 hanya dipetakan ke 58 jenis, bukan sebaliknya.
"""

from enum import StrEnum
from typing import Annotated

from pydantic import BaseModel, BeforeValidator, Field, StringConstraints

# Kode jenis 58: AN01-AN18, EK01-EK07, EB01-EB04, B301-B309, RS01-RS09,
# LN01-LN04, OR01-OR05, TK01-TK02 (Tabel 4.1).
POLA_KODE_JENIS = r"^(AN|EK|EB|B3|RS|LN|OR|TK)\d{2}$"


def _normalkan_kode(nilai: object) -> object:
    # Huruf kecil dan spasi diterima, misalnya "ek05" (skenario BB-21 EcoDrop).
    return nilai.strip().upper() if isinstance(nilai, str) else nilai


KodeJenis = Annotated[
    str, BeforeValidator(_normalkan_kode), StringConstraints(pattern=POLA_KODE_JENIS)
]

Peluang = Annotated[float, Field(ge=0, le=1)]


class KelasYolo(StrEnum):
    """Enam kelas deteksi SmartWaste AI (Tabel 4.2).

    Kelas final masih menunggu fase data understanding (Bagian 10 butir 2).
    """

    plastik = "plastik"
    kertas_kardus = "kertas_kardus"
    logam = "logam"
    kaca = "kaca"
    organik = "organik"
    residu = "residu"


class Label12(StrEnum):
    """Dua belas kelas Garbage Classification MobileNetV2 (Tabel 4.3)."""

    battery = "battery"
    biological = "biological"
    brown_glass = "brown-glass"
    cardboard = "cardboard"
    clothes = "clothes"
    green_glass = "green-glass"
    metal = "metal"
    paper = "paper"
    plastic = "plastic"
    shoes = "shoes"
    trash = "trash"
    white_glass = "white-glass"


class KelompokPemilahan(StrEnum):
    """Kelompok pemilahan pada Instruksi Gubernur DKI Jakarta Nomor 5 Tahun 2026.

    Lainnya dipakai untuk jenis yang tidak diatur khusus dalam instruksi tersebut.
    """

    anorganik = "anorganik"
    b3 = "b3"
    residu = "residu"
    organik = "organik"
    lainnya = "lainnya"


class Kelompok(StrEnum):
    """Sembilan kelompok jenis sampah acuan menurut awalan kode (Tabel 4.1)."""

    anorganik = "anorganik"
    elektronik_kecil = "elektronik_kecil"
    elektronik_besar = "elektronik_besar"
    b3_rumah_tangga = "b3_rumah_tangga"
    residu = "residu"
    obat_kedaluwarsa = "obat_kedaluwarsa"
    organik = "organik"
    tekstil = "tekstil"
    lainnya = "lainnya"


class Tindakan(StrEnum):
    """Kategori tindakan pada metadata basis pengetahuan RAG (Bagian 5)."""

    reuse = "reuse"
    recycle = "recycle"
    treatment = "treatment"
    disposal = "disposal"


class JenisLokasi(StrEnum):
    """Empat jenis lokasi setor dalam data lokasi EcoDrop."""

    bank_sampah = "bank_sampah"
    dropbox_ewaste = "dropbox_ewaste"
    collection_point_b3 = "collection_point_b3"
    tps = "tps"


class StatusIdentifikasi(StrEnum):
    """Status hasil OpenCLIP terhadap ambang confidence (Keputusan 6)."""

    # Peluang jenis teratas mencapai ambang. Jenis langsung dipilih, tetapi
    # pengguna tetap bisa menggantinya.
    terpilih = "terpilih"
    # Di bawah ambang. Pengguna memilih dari tiga saran atau mencari manual.
    perlu_konfirmasi = "perlu_konfirmasi"


class Kotak(BaseModel):
    """Kotak pembatas dalam koordinat piksel foto asli (setelah rotasi EXIF)."""

    x1: float = Field(ge=0)
    y1: float = Field(ge=0)
    x2: float = Field(ge=0)
    y2: float = Field(ge=0)
