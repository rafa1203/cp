"""Saran penanganan dari tabel 58 jenis, tanpa LLM.

Jalur cadangan POST /saran: dipakai jika modul RAG tidak aktif (tanpa kunci
Gemini), jika Gemini gagal atau melewati batas waktu, atau jika jawaban LLM
bertentangan dengan tujuan setor. Teks sarannya adalah kolom catatan, dan
sumbernya diambil dari kolom dasar_penentuan.
"""

from app.schemas.saran import HasilSaran, Sumber
from app.services.taksonomi import JenisSampah, tindakan_bawaan

# Nama sumber pada kolom dasar_penentuan, ditulis lengkap untuk pengguna.
# Bagian kolom yang bukan nama sumber (misalnya catatan penerimaan) diabaikan.
_NAMA_SUMBER = {
    "Ingub 5/2026": "Instruksi Gubernur DKI Jakarta Nomor 5 Tahun 2026",
    "Portal e-waste DLH": "Portal e-waste Dinas Lingkungan Hidup DKI Jakarta",
    "PP 27/2020": "Peraturan Pemerintah Nomor 27 Tahun 2020",
    "Pedoman BPOM": "Pedoman BPOM",
}
SUMBER_TABEL = "Daftar Jenis Sampah EcoDrop"
TEKS_TANPA_CATATAN = (
    "Belum ada petunjuk khusus untuk jenis ini. Pisahkan dari sampah lain "
    "sebelum disetor atau dibuang."
)


def sumber_tabel(jenis: JenisSampah) -> list[Sumber]:
    """Sumber teks saran: tabel 58 jenis, lalu dasar penentuannya."""
    judul = [SUMBER_TABEL]
    for bagian in jenis.dasar_penentuan.split(";"):
        nama = _NAMA_SUMBER.get(bagian.split("(")[0].strip())
        if nama and nama not in judul:
            judul.append(nama)
    return [Sumber(judul=j) for j in judul]


def saran_dari_tabel(jenis: JenisSampah) -> HasilSaran:
    return HasilSaran(
        kode_jenis=jenis.kode_jenis,
        tindakan=tindakan_bawaan(jenis),
        teks_saran=jenis.catatan or TEKS_TANPA_CATATAN,
        sumber=sumber_tabel(jenis),
    )
