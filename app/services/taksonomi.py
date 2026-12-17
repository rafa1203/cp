"""Taksonomi 58 jenis sampah EcoDrop dan aturan yang sudah pasti dari dokumen rancangan.

Sumber data: backend/data/jenis_sampah.csv, dibuat dari Daftar_Jenis_Sampah_EcoDrop.xlsx.
Tujuan penyetoran selalu diambil dari tabel ini secara deterministik (Keputusan 5).
"""

import csv
import hashlib
import re
from dataclasses import dataclass
from enum import StrEnum
from functools import lru_cache
from pathlib import Path

from app.config import ambil_pengaturan
from app.schemas.identifikasi import SaranJenis
from app.schemas.jenis import Jenis
from app.schemas.umum import (
    POLA_KODE_JENIS,
    JenisLokasi,
    KelasYolo,
    Kelompok,
    KelompokPemilahan,
    Label12,
    StatusIdentifikasi,
    Tindakan,
)

JUMLAH_JENIS = 58

_KELOMPOK_PER_AWALAN: dict[str, Kelompok] = {
    "AN": Kelompok.anorganik,
    "EK": Kelompok.elektronik_kecil,
    "EB": Kelompok.elektronik_besar,
    "B3": Kelompok.b3_rumah_tangga,
    "RS": Kelompok.residu,
    "OR": Kelompok.organik,
    "TK": Kelompok.tekstil,
    "LN": Kelompok.lainnya,
}


def kelompok_dari_kode(kode_jenis: str) -> Kelompok:
    """Menentukan kelompok dari awalan kode jenis (Tabel 4.1).

    LN02 (obat kedaluwarsa) adalah satu-satunya kode LN yang punya kelompok sendiri.
    """
    if kode_jenis == "LN02":
        return Kelompok.obat_kedaluwarsa
    return _KELOMPOK_PER_AWALAN[kode_jenis[:2]]


@dataclass(frozen=True)
class JenisSampah:
    kode_jenis: str
    nama: str
    contoh: tuple[str, ...]
    kelompok: Kelompok
    kelompok_pemilahan: KelompokPemilahan
    # Kosong berarti tanpa lokasi setor; aplikasi hanya memberi arahan dari catatan.
    jenis_lokasi: tuple[JenisLokasi, ...]
    catatan: str | None
    dasar_penentuan: str
    # Penerimaan jenis ini berbeda antarlokasi, jadi pengguna diminta bertanya dulu.
    perlu_dicek: bool
    # Kalimat bahasa Inggris yang dibandingkan OpenCLIP dengan foto pengguna.
    deskripsi_foto: tuple[str, ...]


class JenisTidakDikenal(LookupError):
    """Kode jenis berformat benar tetapi tidak ada di daftar 58 jenis."""

    def __init__(self, kode_jenis: str) -> None:
        super().__init__(f"Kode jenis '{kode_jenis}' tidak ada di daftar 58 jenis.")


def _pisah(teks: str, pemisah: str) -> tuple[str, ...]:
    return tuple(bagian.strip() for bagian in teks.split(pemisah) if bagian.strip())


def _baca_baris(baris: dict[str, str]) -> JenisSampah:
    kode = baris["kode_jenis"]
    if not re.fullmatch(POLA_KODE_JENIS, kode):
        raise ValueError(f"kode jenis '{kode}' tidak valid")
    if baris["perlu_dicek"] not in ("ya", "tidak"):
        raise ValueError(f"perlu_dicek harus 'ya' atau 'tidak', bukan '{baris['perlu_dicek']}'")
    return JenisSampah(
        kode_jenis=kode,
        nama=baris["nama"],
        contoh=_pisah(baris["contoh"], ","),
        kelompok=kelompok_dari_kode(kode),
        kelompok_pemilahan=KelompokPemilahan(baris["kelompok_pemilahan"]),
        jenis_lokasi=tuple(JenisLokasi(j) for j in _pisah(baris["jenis_lokasi"], ";")),
        catatan=baris["catatan"] or None,
        dasar_penentuan=baris["dasar_penentuan"],
        perlu_dicek=baris["perlu_dicek"] == "ya",
        deskripsi_foto=_pisah(baris["deskripsi_foto"], ";"),
    )


def muat_jenis(path: Path) -> dict[str, JenisSampah]:
    """Membaca dan memvalidasi berkas 58 jenis, dengan urutan sesuai berkas."""
    with path.open(encoding="utf-8-sig", newline="") as berkas:
        semua_baris = list(csv.DictReader(berkas))
    hasil: dict[str, JenisSampah] = {}
    for nomor, baris in enumerate(semua_baris, start=2):
        try:
            jenis = _baca_baris(baris)
        except ValueError as galat:
            raise ValueError(f"{path.name} baris {nomor}: {galat}") from galat
        if jenis.kode_jenis in hasil:
            raise ValueError(f"{path.name} baris {nomor}: kode '{jenis.kode_jenis}' ganda")
        hasil[jenis.kode_jenis] = jenis
    if len(hasil) != JUMLAH_JENIS:
        raise ValueError(f"{path.name} berisi {len(hasil)} jenis, seharusnya {JUMLAH_JENIS}")
    return hasil


@lru_cache
def ambil_jenis() -> dict[str, JenisSampah]:
    return muat_jenis(ambil_pengaturan().direktori_data / "jenis_sampah.csv")


def cari_jenis(kode_jenis: str) -> JenisSampah:
    try:
        return ambil_jenis()[kode_jenis]
    except KeyError:
        raise JenisTidakDikenal(kode_jenis) from None


def saran_jenis(kode_jenis: str, peluang: float) -> SaranJenis:
    """Satu saran jenis untuk /identifikasi dan /pindai, dengan data dari tabel 58 jenis."""
    jenis = cari_jenis(kode_jenis)
    return SaranJenis(
        kode_jenis=jenis.kode_jenis,
        nama=jenis.nama,
        kelompok=jenis.kelompok,
        kelompok_pemilahan=jenis.kelompok_pemilahan,
        peluang=round(peluang, 4),
    )


def daftar_jenis(kelompok: Kelompok | None = None) -> list[Jenis]:
    return [
        Jenis(
            kode_jenis=jenis.kode_jenis,
            nama=jenis.nama,
            kelompok=jenis.kelompok,
            kelompok_pemilahan=jenis.kelompok_pemilahan,
            contoh=list(jenis.contoh),
            jenis_lokasi_tujuan=list(jenis.jenis_lokasi),
            catatan=jenis.catatan,
            perlu_dicek=jenis.perlu_dicek,
        )
        for jenis in ambil_jenis().values()
        if kelompok is None or jenis.kelompok is kelompok
    ]


def sidik_deskripsi(semua_jenis: dict[str, JenisSampah]) -> str:
    """Sidik SHA-256 dari kode dan deskripsi foto setiap jenis.

    Disimpan bersama vektor teks OpenCLIP. Jika CSV diubah tanpa mengekspor
    ulang vektor teks, sidiknya berbeda dan server menolak memuat vektor lama.
    """
    isi = "\n".join(
        f"{kode}\t{' | '.join(jenis.deskripsi_foto)}" for kode, jenis in semua_jenis.items()
    )
    return hashlib.sha256(isi.encode("utf-8")).hexdigest()


def _muat_pemetaan[L: StrEnum](
    path: Path, kolom_label: str, jenis_label: type[L], sumber_sah: set[str]
) -> dict[L, tuple[str, ...]]:
    """Membaca berkas pemetaan label ke kandidat kode jenis, dengan validasi."""
    semua_jenis = ambil_jenis()
    hasil: dict[L, list[str]] = {}
    with path.open(encoding="utf-8-sig", newline="") as berkas:
        for nomor, baris in enumerate(csv.DictReader(berkas), start=2):
            try:
                label = jenis_label(baris[kolom_label])
            except ValueError:
                raise ValueError(
                    f"{path.name} baris {nomor}: label '{baris[kolom_label]}' tidak dikenal"
                ) from None
            kode = baris["kode_jenis"]
            if kode not in semua_jenis:
                raise ValueError(f"{path.name} baris {nomor}: kode '{kode}' tidak ada di 58 jenis")
            if baris["sumber"] not in sumber_sah:
                raise ValueError(f"{path.name} baris {nomor}: sumber '{baris['sumber']}' tidak sah")
            if baris["sumber"] == "tambahan" and not baris["alasan"]:
                raise ValueError(f"{path.name} baris {nomor}: kandidat tambahan wajib diberi alasan")
            daftar = hasil.setdefault(label, [])
            if kode in daftar:
                raise ValueError(f"{path.name} baris {nomor}: pasangan {label}-{kode} ganda")
            daftar.append(kode)
    return {label: tuple(daftar) for label, daftar in hasil.items()}


@lru_cache
def ambil_pemetaan_yolo() -> dict[KelasYolo, tuple[str, ...]]:
    """Kandidat kode jenis per kelas YOLO (Tabel 4.2).

    Kelas residu sengaja tidak ada di berkas: OpenCLIP mencari di seluruh 58 jenis.
    """
    path = ambil_pengaturan().direktori_data / "pemetaan_yolo.csv"
    pemetaan = _muat_pemetaan(path, "kelas_yolo", KelasYolo, {"tabel_4_2", "tambahan"})
    if KelasYolo.residu in pemetaan:
        raise ValueError(f"{path.name}: kelas residu tidak boleh dibatasi kandidatnya")
    kurang = set(KelasYolo) - {KelasYolo.residu} - set(pemetaan)
    if kurang:
        raise ValueError(f"{path.name}: kelas tanpa kandidat: {', '.join(sorted(kurang))}")
    return pemetaan


@lru_cache
def ambil_pemetaan_label_12() -> dict[Label12, tuple[str, ...]]:
    """Kandidat kode jenis per label MobileNetV2 (Tabel 4.3), untuk pengujian pembanding."""
    path = ambil_pengaturan().direktori_data / "pemetaan_label_12.csv"
    pemetaan = _muat_pemetaan(path, "label_12", Label12, {"tabel_4_3", "tambahan"})
    kurang = set(Label12) - set(pemetaan)
    if kurang:
        raise ValueError(f"{path.name}: label tanpa kandidat: {', '.join(sorted(kurang))}")
    return pemetaan


def kandidat_yolo(kelas_yolo: KelasYolo) -> tuple[str, ...] | None:
    """Kandidat kode jenis untuk kelas YOLO; None berarti seluruh 58 jenis."""
    if kelas_yolo is KelasYolo.residu:
        return None
    return ambil_pemetaan_yolo()[kelas_yolo]


def kandidat_perlu_dibatasi(
    kelas_yolo: KelasYolo | None,
    confidence_yolo: float | None,
    ambang_penyaringan: float,
) -> bool:
    """Menentukan apakah kandidat OpenCLIP dipersempit oleh kelas YOLO (Keputusan 2).

    Kandidat tidak dibatasi, artinya OpenCLIP mencari di seluruh 58 jenis, jika
    kelas YOLO tidak ada, kelasnya residu, atau confidence YOLO rendah.
    """
    if kelas_yolo is None or kelas_yolo is KelasYolo.residu:
        return False
    return confidence_yolo is None or confidence_yolo >= ambang_penyaringan


def tentukan_status(peluang_teratas: float, ambang_openclip: float) -> StatusIdentifikasi:
    """Status identifikasi terhadap ambang OpenCLIP (Keputusan 6)."""
    if peluang_teratas >= ambang_openclip:
        return StatusIdentifikasi.terpilih
    return StatusIdentifikasi.perlu_konfirmasi


# Tindakan yang sesuai untuk setiap jenis lokasi (metadata tindakan RAG, Bagian 5).
# E-waste boleh recycle karena dropbox e-waste meneruskannya ke pendaur ulang.
TINDAKAN_SESUAI_LOKASI: dict[JenisLokasi, frozenset[Tindakan]] = {
    JenisLokasi.bank_sampah: frozenset({Tindakan.recycle, Tindakan.reuse}),
    JenisLokasi.dropbox_ewaste: frozenset({Tindakan.treatment, Tindakan.recycle}),
    JenisLokasi.collection_point_b3: frozenset({Tindakan.treatment}),
    JenisLokasi.tps: frozenset({Tindakan.disposal}),
}

# Jenis tanpa lokasi setor: organik diolah di sumber (Ingub 5/2026: kompos, maggot
# BSF, biodigester), tekstil dipakai ulang atau didaur ulang. Kelompok lainnya
# (minyak jelantah, puing, furnitur) belum punya acuan, jadi semua tindakan diterima.
_TINDAKAN_SESUAI_TANPA_LOKASI: dict[Kelompok, frozenset[Tindakan]] = {
    Kelompok.organik: frozenset({Tindakan.treatment}),
    Kelompok.tekstil: frozenset({Tindakan.reuse, Tindakan.recycle}),
}

# Tindakan bawaan per kelompok, mengikuti arah Tabel 3.1 laporan Eco Advisor AI:
# organik dan B3 ditangani khusus (treatment), residu dibuang (disposal). Dipakai
# saat saran diambil dari tabel, atau saat tindakan dari LLM tidak sesuai tujuan setor.
_TINDAKAN_BAWAAN: dict[Kelompok, Tindakan] = {
    Kelompok.anorganik: Tindakan.recycle,
    Kelompok.elektronik_kecil: Tindakan.treatment,
    Kelompok.elektronik_besar: Tindakan.treatment,
    Kelompok.b3_rumah_tangga: Tindakan.treatment,
    Kelompok.residu: Tindakan.disposal,
    Kelompok.obat_kedaluwarsa: Tindakan.disposal,
    Kelompok.organik: Tindakan.treatment,
    Kelompok.tekstil: Tindakan.reuse,
    Kelompok.lainnya: Tindakan.treatment,
}


def tindakan_sesuai(jenis: JenisSampah) -> frozenset[Tindakan]:
    """Tindakan yang tidak bertentangan dengan tujuan setor jenis ini (Keputusan 5).

    Jenis dengan dua tujuan (elektronik kecil: dropbox atau collection point)
    menerima tindakan dari salah satunya.
    """
    if jenis.jenis_lokasi:
        return frozenset().union(*(TINDAKAN_SESUAI_LOKASI[j] for j in jenis.jenis_lokasi))
    return _TINDAKAN_SESUAI_TANPA_LOKASI.get(jenis.kelompok, frozenset(Tindakan))


def tindakan_bawaan(jenis: JenisSampah) -> Tindakan:
    return _TINDAKAN_BAWAAN[jenis.kelompok]


@dataclass(frozen=True)
class TujuanSetor:
    nama_indonesia: str
    jenis_lokasi: tuple[JenisLokasi, ...]
    arahan: str | None = None


_BANK_SAMPAH = (JenisLokasi.bank_sampah,)
_PESAN_KACA = "Kaca bisa dijual ke bank sampah terdekat."

# Tujuan bawaan 12 label (Tabel 4.3). Hanya dipakai jika pemanggil tidak
# mengirim kode jenis rinci. Nama dan pesan sama dengan aturan_label.csv EcoDrop.
TUJUAN_BAWAAN_LABEL_12: dict[Label12, TujuanSetor] = {
    Label12.cardboard: TujuanSetor(
        "Kardus", _BANK_SAMPAH, "Kardus bisa dijual ke bank sampah terdekat."
    ),
    Label12.paper: TujuanSetor("Kertas", _BANK_SAMPAH, "Kertas bisa dijual ke bank sampah terdekat."),
    Label12.metal: TujuanSetor(
        "Logam dan kaleng",
        _BANK_SAMPAH,
        "Logam dan kaleng bisa dijual ke bank sampah terdekat. Kaleng cat dan kaleng "
        "aerosol termasuk B3 dan disetor ke collection point B3.",
    ),
    Label12.plastic: TujuanSetor(
        "Plastik", _BANK_SAMPAH, "Plastik bisa dijual ke bank sampah terdekat."
    ),
    Label12.brown_glass: TujuanSetor("Kaca cokelat", _BANK_SAMPAH, _PESAN_KACA),
    Label12.green_glass: TujuanSetor("Kaca hijau", _BANK_SAMPAH, _PESAN_KACA),
    Label12.white_glass: TujuanSetor("Kaca bening", _BANK_SAMPAH, _PESAN_KACA),
    Label12.battery: TujuanSetor(
        "Baterai",
        (JenisLokasi.dropbox_ewaste, JenisLokasi.collection_point_b3),
        "Baterai termasuk sampah B3. Setorkan ke dropbox e-waste atau collection point B3 terdekat.",
    ),
    Label12.trash: TujuanSetor(
        "Residu",
        (JenisLokasi.tps,),
        "Residu yang tidak bisa dimanfaatkan dibuang ke TPS terdekat.",
    ),
    Label12.biological: TujuanSetor(
        "Sampah organik",
        (),
        "Sampah organik sebaiknya diolah di rumah, misalnya dengan kompos, maggot BSF, "
        "atau biodigester.",
    ),
    Label12.clothes: TujuanSetor(
        "Pakaian", (), "Pakaian yang masih layak sebaiknya dipakai ulang atau didonasikan."
    ),
    Label12.shoes: TujuanSetor(
        "Sepatu", (), "Sepatu yang masih layak sebaiknya dipakai ulang atau didonasikan."
    ),
}
