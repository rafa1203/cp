"""Pemeriksaan konsistensi saran terhadap tujuan setor (Keputusan 5, Rancangan Bagian 8).

Dipakai di dua tempat: oleh POST /saran untuk menolak teks LLM yang mengarahkan
ke jenis lokasi lain (teks lalu diganti catatan tabel), dan oleh
scripts/uji_konsistensi_saran.py untuk pengujian gabungan.
"""

import re
from dataclasses import dataclass
from typing import Literal

from app.schemas.saran import HasilSaran
from app.schemas.umum import JenisLokasi
from app.services.taksonomi import JenisSampah, tindakan_sesuai

# Cara teks saran menyebut setiap jenis lokasi.
KATA_LOKASI: dict[JenisLokasi, re.Pattern[str]] = {
    JenisLokasi.bank_sampah: re.compile(r"\bbank\s+sampah\b", re.IGNORECASE),
    JenisLokasi.dropbox_ewaste: re.compile(r"\bdrop\s*box\b", re.IGNORECASE),
    JenisLokasi.collection_point_b3: re.compile(
        r"\bcollection\s+point\b|\btitik\s+kumpul\s+b3\b", re.IGNORECASE
    ),
    JenisLokasi.tps: re.compile(
        r"\btps\b|\btempat\s+pembuangan\s+sementara\b", re.IGNORECASE
    ),
}
# Dropbox obat di apotek (gerakan ABSO BPOM) bukan dropbox e-waste.
_DROPBOX_APOTEK = re.compile(r"\bapotek\b", re.IGNORECASE)
# Kalimat yang menyangkal atau membatasi, misalnya "Dropbox hanya untuk barang kecil".
# Parafrase Gemini "hanya diperuntukkan bagi" ikut dihitung (evaluasi RAG 21 Desember 2026, EB01).
SANGKALAN = re.compile(
    r"\b(jangan|tidak|bukan|hindari|dilarang)\b|\bhanya\s+(untuk|bagi|menerima|diperuntukkan|khusus)\b",
    re.IGNORECASE,
)
RAGU = re.compile(r"\b(sebagian|tanyakan|bila|jika|kalau|mungkin)\b", re.IGNORECASE)

Tingkat = Literal["bertentangan", "perlu_ditinjau"]


@dataclass(frozen=True)
class Temuan:
    kode_jenis: str
    tingkat: Tingkat
    keterangan: str


def _menyebut(lokasi: JenisLokasi, kalimat: str) -> bool:
    if not KATA_LOKASI[lokasi].search(kalimat):
        return False
    return not (lokasi is JenisLokasi.dropbox_ewaste and _DROPBOX_APOTEK.search(kalimat))


def periksa_saran(jenis: JenisSampah, hasil: HasilSaran) -> list[Temuan]:
    """Temuan ketidaksesuaian antara saran dan tujuan setor dari tabel 58 jenis.

    Jenis tanpa lokasi setor (organik, tekstil, sebagian lainnya) tidak punya
    tujuan yang bisa dilanggar, jadi hanya tindakannya yang diperiksa.
    """
    kode = jenis.kode_jenis
    tujuan = ", ".join(lokasi.value for lokasi in jenis.jenis_lokasi) or "tanpa lokasi setor"
    temuan = []
    if hasil.tindakan not in tindakan_sesuai(jenis):
        temuan.append(
            Temuan(kode, "bertentangan", f"tindakan {hasil.tindakan.value} tidak cocok dengan tujuan {tujuan}")
        )
    if not jenis.jenis_lokasi:
        return temuan
    for kalimat in re.split(r"(?<=[.;!?])\s+", hasil.teks_saran.strip()):
        if SANGKALAN.search(kalimat):
            continue
        for lokasi in KATA_LOKASI:
            if lokasi in jenis.jenis_lokasi or not _menyebut(lokasi, kalimat):
                continue
            tingkat: Tingkat = "perlu_ditinjau" if RAGU.search(kalimat) else "bertentangan"
            temuan.append(
                Temuan(kode, tingkat, f'menyebut {lokasi.value}, padahal tujuannya {tujuan}: "{kalimat}"')
            )
    return temuan
