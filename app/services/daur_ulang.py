"""Ide daur ulang sendiri dari basis pengetahuan (fitur Eco Advisor AI, 21 Desember 2026).

Ide dan langkah tidak ditulis LLM: teksnya diambil apa adanya dari bagian sumber
yang punya kunci `ide`, lalu hanya dipisah menjadi daftar menurut label paragraf
(lihat data/rag/sumber/README.md). Jenis yang boleh diolah sendiri ditentukan aturan
tetap di sini, bukan oleh LLM.
"""

import re
from collections.abc import Sequence

from app.schemas.daur_ulang import HasilDaurUlang, IdeDaurUlang, Keselamatan, SumberIde
from app.schemas.umum import Kelompok
from app.services.basis_pengetahuan import Potongan
from app.services.taksonomi import JenisSampah

# Jenis yang tidak boleh diolah sendiri, dengan alasan yang ditampilkan aplikasi.
_ALASAN_KELOMPOK: dict[Kelompok, str] = {
    Kelompok.elektronik_kecil: (
        "Barang elektronik dan baterai mengandung bahan berbahaya. Jangan dibongkar atau "
        "diolah sendiri; setorkan ke lokasi yang ditunjukkan aplikasi."
    ),
    Kelompok.elektronik_besar: (
        "Barang elektronik mengandung bahan berbahaya. Jangan dibongkar atau diolah "
        "sendiri; setorkan ke lokasi yang ditunjukkan aplikasi."
    ),
    Kelompok.b3_rumah_tangga: (
        "Sampah B3 rumah tangga mengandung bahan berbahaya dan beracun. Jangan diolah "
        "sendiri; setorkan ke lokasi yang ditunjukkan aplikasi."
    ),
    Kelompok.obat_kedaluwarsa: (
        "Obat kedaluwarsa tidak boleh diolah sendiri. Ikuti petunjuk penanganan dan "
        "lokasi setor di aplikasi."
    ),
    Kelompok.residu: (
        "Sampah residu tidak dapat didaur ulang di rumah. Ikuti petunjuk penanganan "
        "dan lokasi setor di aplikasi."
    ),
}
_ALASAN_KODE: dict[str, str] = {
    "LN01": (
        "Mengolah minyak jelantah menjadi sabun memerlukan soda api yang berbahaya, jadi "
        "tidak disarankan dibuat sendiri. Ikuti petunjuk penanganan di aplikasi."
    ),
    "LN03": "Puing bangunan tidak untuk diolah sendiri. Ikuti petunjuk penanganan di aplikasi.",
}
BELUM_TERSEDIA = "Panduan daur ulang untuk jenis ini belum tersedia di basis pengetahuan."

_LABEL = {
    "Persiapan bahan": "persiapan",
    "Alat dan bahan": "bahan",
    "Cara membuat": "langkah",
    "Catatan": "catatan",
}
_POLA_LABEL = re.compile(r"(?:^|(?<=\s))(" + "|".join(_LABEL) + r"):\s")
# Nomor langkah: "1. ", "12. " di awal teks atau setelah spasi. Angka seperti
# "1.800 gram" tidak ikut karena tidak diikuti spasi.
_POLA_NOMOR = re.compile(r"(?:^|(?<=\s))\d{1,2}\.\s")


def alasan_tidak_diolah(jenis: JenisSampah) -> str | None:
    """Alasan jenis ini tidak boleh diolah sendiri; None jika boleh."""
    return _ALASAN_KODE.get(jenis.kode_jenis) or _ALASAN_KELOMPOK.get(jenis.kelompok)


def _langkah(teks: str) -> list[str]:
    bagian = [b.strip() for b in _POLA_NOMOR.split(teks)]
    return [b for b in bagian if b]


def uraikan_bagian(teks: str) -> dict[str, list[str]]:
    """Memisah teks bagian ide menjadi persiapan, bahan, langkah, catatan, dan uraian.

    Kata-kata tidak diubah; yang dibuang hanya label paragraf dan nomor langkah.
    Teks tanpa label menjadi satu uraian.
    """
    hasil: dict[str, list[str]] = {k: [] for k in ("persiapan", "bahan", "langkah", "catatan", "uraian")}
    potongan = _POLA_LABEL.split(teks.strip())
    if potongan[0].strip():
        hasil["uraian"].append(potongan[0].strip())
    for label, isi in zip(potongan[1::2], potongan[2::2], strict=True):
        isi = isi.strip()
        kunci = _LABEL[label]
        if kunci in ("persiapan", "langkah"):
            hasil[kunci] += _langkah(isi)
        elif kunci == "bahan":
            hasil[kunci] += [b.strip().rstrip(".") for b in isi.split(";") if b.strip()]
        else:
            hasil[kunci].append(isi)
    return hasil


def _sumber(p: Potongan) -> SumberIde:
    return SumberIde(judul=p.judul, rujukan=p.rujukan, tautan=p.tautan)


def berlaku_untuk(jenis: JenisSampah, p: Potongan) -> bool:
    """Potongan berlaku untuk jenis ini: kode jenisnya tercantum, atau tanpa kode untuk kelompoknya."""
    if p.kode_jenis:
        return jenis.kode_jenis in p.kode_jenis
    return jenis.kelompok in p.kelompok


def daur_ulang_untuk(jenis: JenisSampah, potongan: Sequence[Potongan]) -> HasilDaurUlang:
    """Ide daur ulang untuk satu jenis, dari potongan basis pengetahuan."""
    alasan = alasan_tidak_diolah(jenis)
    if alasan is not None:
        return HasilDaurUlang(
            kode_jenis=jenis.kode_jenis,
            nama=jenis.nama,
            bisa_diolah_sendiri=False,
            alasan=alasan,
            ide=[],
            keselamatan=None,
        )

    # Bagian dengan nama ide yang sama dalam satu dokumen digabung menjadi satu ide.
    kelompok_ide: dict[tuple[str, str], list[Potongan]] = {}
    for p in potongan:
        if p.ide and berlaku_untuk(jenis, p):
            kelompok_ide.setdefault((p.id.split(":", 1)[0], p.ide), []).append(p)

    ide: list[IdeDaurUlang] = []
    for (dokumen, judul), bagian in kelompok_ide.items():
        isi: dict[str, list[str]] = {k: [] for k in ("persiapan", "bahan", "langkah", "catatan", "uraian")}
        for p in bagian:
            for kunci, nilai in uraikan_bagian(p.teks).items():
                isi[kunci] += nilai
        ide.append(
            IdeDaurUlang(
                id=f"{dokumen}:{re.sub(r'[^a-z0-9]+', '-', judul.lower()).strip('-')}",
                judul=judul,
                sumber=[_sumber(p) for p in bagian],
                **isi,
            )
        )
    # Ide yang khusus untuk sedikit jenis (misalnya eco-enzyme untuk OR02) didahulukan
    # dari ide umum satu kelompok (kompos untuk OR01–OR05). Urutan stabil mengikuti
    # urutan basis pengetahuan.
    ide.sort(key=lambda i: min(len(p.kode_jenis) for p in kelompok_ide[(i.id.split(":", 1)[0], i.judul)]))

    keselamatan = next(
        (
            Keselamatan(teks=p.teks, sumber=_sumber(p))
            for p in potongan
            if p.hanya_daur_ulang and not p.ide and "keselamatan" in p.rujukan.lower() and berlaku_untuk(jenis, p)
        ),
        None,
    )
    return HasilDaurUlang(
        kode_jenis=jenis.kode_jenis,
        nama=jenis.nama,
        bisa_diolah_sendiri=True,
        alasan=None if ide else BELUM_TERSEDIA,
        ide=ide,
        keselamatan=keselamatan,
    )
