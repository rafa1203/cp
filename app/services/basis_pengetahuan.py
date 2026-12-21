"""Basis pengetahuan RAG, diindeks per kode jenis 58 (Keputusan 4, Rancangan Bagian 5).

Isinya dua macam potongan:
1. satu potongan per jenis dari data/jenis_sampah.csv (contoh benda, kelompok,
   tujuan setor, dan pesan penanganan);
2. potongan pasal atau bagian dokumen resmi dari data/rag/sumber/*.md, yang
   formatnya dijelaskan di data/rag/sumber/README.md.

Bagian dengan kunci `ide` berisi cara mengolah sampah menjadi suatu barang, dan
dipakai fitur daur ulang sendiri (GET /daur-ulang). Berkas berkepala
`penggunaan: daur_ulang` hanya dipakai fitur itu dan tidak ikut di /saran.

Metadata setiap potongan: kode_jenis, kelompok, tindakan, lokasi_tujuan, dan sumber.
"""

import re
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from app.config import ambil_pengaturan
from app.schemas.umum import JenisLokasi, Kelompok
from app.services.saran_tabel import SUMBER_TABEL
from app.services.taksonomi import JenisSampah, ambil_jenis, tindakan_sesuai

NAMA_LOKASI: dict[JenisLokasi, str] = {
    JenisLokasi.bank_sampah: "bank sampah",
    JenisLokasi.dropbox_ewaste: "dropbox e-waste",
    JenisLokasi.collection_point_b3: "collection point B3",
    JenisLokasi.tps: "TPS",
}


@dataclass(frozen=True)
class Potongan:
    id: str
    teks: str
    # Judul lengkap dokumen dan rujukan di dalamnya (pasal, lampiran, atau bagian halaman).
    judul: str
    singkatan: str
    rujukan: str
    tautan: str | None
    # Kosong berarti potongan berlaku untuk seluruh kelompoknya.
    kode_jenis: tuple[str, ...]
    kelompok: tuple[Kelompok, ...]
    # Hanya untuk potongan dari tabel 58 jenis.
    tindakan: tuple[str, ...] = ()
    lokasi_tujuan: tuple[str, ...] = ()
    # Nama barang hasil olahan, jika bagian ini berisi cara mendaur ulang.
    ide: str | None = None
    # True untuk potongan dari berkas berkepala "penggunaan: daur_ulang".
    hanya_daur_ulang: bool = False

    @property
    def label_sumber(self) -> str:
        return f"{self.judul}, {self.rujukan}"


def id_jenis(kode_jenis: str) -> str:
    return f"jenis:{kode_jenis}"


def potongan_jenis(jenis: JenisSampah) -> Potongan:
    """Satu potongan untuk satu jenis, dari baris tabel 58 jenis."""
    tujuan = (
        " atau ".join(NAMA_LOKASI[lokasi] for lokasi in jenis.jenis_lokasi)
        if jenis.jenis_lokasi
        else "tidak ada lokasi setor; sampah ini ditangani sendiri sesuai petunjuk"
    )
    kalimat = [
        f"{jenis.nama} (kode {jenis.kode_jenis}).",
        f"Contoh benda: {', '.join(jenis.contoh)}.",
        f"Kelompok pemilahan menurut Ingub 5/2026: {jenis.kelompok_pemilahan.value}.",
        f"Tujuan setor: {tujuan}.",
    ]
    if jenis.catatan:
        kalimat.append(f"Petunjuk penanganan: {jenis.catatan}")
    if jenis.perlu_dicek:
        kalimat.append("Penerimaan jenis ini berbeda antarlokasi, jadi tanyakan dulu ke petugas.")
    kalimat.append(f"Dasar penentuan: {jenis.dasar_penentuan}.")
    return Potongan(
        id=id_jenis(jenis.kode_jenis),
        teks=" ".join(kalimat),
        judul=SUMBER_TABEL,
        singkatan="Daftar Jenis Sampah EcoDrop",
        rujukan=f"{jenis.kode_jenis} {jenis.nama}",
        tautan=None,
        kode_jenis=(jenis.kode_jenis,),
        kelompok=(jenis.kelompok,),
        tindakan=tuple(sorted(t.value for t in tindakan_sesuai(jenis))),
        lokasi_tujuan=tuple(lokasi.value for lokasi in jenis.jenis_lokasi),
    )


_KUNCI_KEPALA = {"id", "judul", "singkatan", "tautan", "diakses", "sha256", "catatan", "penggunaan"}
_KUNCI_BAGIAN = {"kelompok", "kode_jenis", "tautan", "ide"}
# "saran" (bawaan): dipakai /saran dan fitur daur ulang; "daur_ulang": hanya fitur daur ulang.
_PENGGUNAAN = {"saran", "daur_ulang"}


def _slug(teks: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", teks.lower()).strip("-")


def baca_sumber(path: Path, semua_jenis: dict[str, JenisSampah]) -> list[Potongan]:
    """Membaca satu berkas sumber .md dan memvalidasi metadatanya."""
    teks = path.read_text(encoding="utf-8")
    cocok = re.match(r"---\n(.*?)\n---\n(.*)", teks, re.DOTALL)
    if not cocok:
        raise ValueError(f"{path.name}: kepala berkas (--- ... ---) tidak ditemukan")
    kepala: dict[str, str] = {}
    for baris in cocok.group(1).splitlines():
        kunci, _, nilai = baris.partition(":")
        if kunci.strip() not in _KUNCI_KEPALA:
            raise ValueError(f"{path.name}: kunci kepala '{kunci.strip()}' tidak dikenal")
        kepala[kunci.strip()] = nilai.strip()
    for wajib in ("id", "judul", "singkatan", "tautan", "diakses"):
        if not kepala.get(wajib):
            raise ValueError(f"{path.name}: kepala '{wajib}' wajib diisi")
    penggunaan = kepala.get("penggunaan") or "saran"
    if penggunaan not in _PENGGUNAAN:
        raise ValueError(
            f"{path.name}: kepala penggunaan '{penggunaan}' tidak dikenal "
            f"(pilihan: {', '.join(sorted(_PENGGUNAAN))})"
        )

    hasil: list[Potongan] = []
    for blok in re.split(r"^## ", cocok.group(2), flags=re.MULTILINE)[1:]:
        rujukan, _, sisa = blok.partition("\n")
        meta_teks, _, isi = sisa.strip("\n").partition("\n\n")
        meta: dict[str, str] = {}
        for baris in meta_teks.splitlines():
            kunci, _, nilai = baris.partition(":")
            if kunci.strip() not in _KUNCI_BAGIAN:
                raise ValueError(f"{path.name} '{rujukan}': kunci '{kunci.strip()}' tidak dikenal")
            meta[kunci.strip()] = nilai.strip()
        isi = " ".join(isi.split())
        if not isi:
            raise ValueError(f"{path.name} '{rujukan}': teks kosong")
        if not meta.get("kelompok"):
            raise ValueError(f"{path.name} '{rujukan}': kelompok wajib diisi")
        nama_kelompok = meta["kelompok"].split()
        try:
            kelompok = (
                tuple(Kelompok)
                if nama_kelompok == ["semua"]
                else tuple(Kelompok(k) for k in nama_kelompok)
            )
        except ValueError as galat:
            raise ValueError(f"{path.name} '{rujukan}': {galat}") from None
        kode = tuple(meta.get("kode_jenis", "").split())
        for k in kode:
            if k not in semua_jenis:
                raise ValueError(f"{path.name} '{rujukan}': kode '{k}' tidak ada di 58 jenis")
            if semua_jenis[k].kelompok not in kelompok:
                raise ValueError(
                    f"{path.name} '{rujukan}': kelompok {k} ({semua_jenis[k].kelompok.value}) "
                    "tidak tercantum di baris kelompok"
                )
        hasil.append(
            Potongan(
                id=f"{kepala['id']}:{_slug(rujukan)}",
                teks=isi,
                judul=kepala["judul"],
                singkatan=kepala["singkatan"],
                rujukan=rujukan.strip(),
                tautan=meta.get("tautan") or kepala["tautan"],
                kode_jenis=kode,
                kelompok=kelompok,
                ide=meta.get("ide") or None,
                hanya_daur_ulang=penggunaan == "daur_ulang",
            )
        )
    if not hasil:
        raise ValueError(f"{path.name}: tidak ada bagian (## ...)")
    return hasil


def muat_basis_pengetahuan(
    direktori_sumber: Path, semua_jenis: dict[str, JenisSampah]
) -> list[Potongan]:
    """Semua potongan: 58 potongan jenis, lalu potongan dokumen menurut nama berkas."""
    hasil = [potongan_jenis(jenis) for jenis in semua_jenis.values()]
    for path in sorted(direktori_sumber.glob("*.md")):
        if path.name.lower() != "readme.md":
            hasil += baca_sumber(path, semua_jenis)
    ganda = [id_ for id_, jumlah in Counter(p.id for p in hasil).items() if jumlah > 1]
    if ganda:
        raise ValueError(f"id potongan ganda: {', '.join(sorted(ganda))}")
    return hasil


@lru_cache
def ambil_basis_pengetahuan() -> tuple[Potongan, ...]:
    direktori = ambil_pengaturan().direktori_data / "rag" / "sumber"
    return tuple(muat_basis_pengetahuan(direktori, ambil_jenis()))
