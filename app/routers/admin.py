"""Panel admin berbasis web di /admin.

Hanya admin yang login (lihat app/services/admin_auth.py); warga memakai
aplikasi tanpa akun. Halaman ini tidak masuk skema OpenAPI aplikasi.

Fitur: status server dan RAG, statistik pemakaian, pengelolaan lokasi setor,
dan pengelolaan sumber basis pengetahuan RAG.
"""

import math
import os
import re
import shutil
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Request, UploadFile, status
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse, Response
from fastapi.templating import Jinja2Templates
from pydantic import ValidationError

from app.config import PengaturanDep, ambil_pengaturan
from app.routers.deteksi import DetektorDep
from app.routers.identifikasi import PengenalDep
from app.routers.kesehatan import kesehatan as status_kesehatan
from app.routers.klasifikasi12 import PengklasifikasiDep
from app.routers.saran import PenasihatDep
from app.schemas.rekomendasi import AkurasiLokasi
from app.schemas.umum import JenisLokasi
from app.services import rag
from app.services.admin_auth import (
    NAMA_COOKIE,
    AdminDep,
    admin_dari_cookie,
    admin_diaktifkan,
    ambil_kunci_sesi,
    asal_sama,
    buat_token,
    periksa_login,
)
from app.services.basis_pengetahuan import Potongan, ambil_basis_pengetahuan, baca_sumber, id_jenis
from app.services.lokasi_admin import (
    KOTA_DKI,
    BarisLokasi,
    IsianLokasi,
    PenyimpanLokasi,
    ambil_penyimpan_lokasi,
    daftar_lokasi_admin,
)
from app.services.pembatas_laju import PembatasLaju
from app.services.rekomendasi import ambil_lokasi, ambil_lokasi_asli
from app.services.statistik import PencatatDep
from app.services.taksonomi import ambil_jenis

DIREKTORI_TEMPLAT = Path(__file__).resolve().parent.parent / "templates"
templates = Jinja2Templates(directory=DIREKTORI_TEMPLAT)

router = APIRouter(prefix="/admin", include_in_schema=False)

LOKASI_PER_HALAMAN = 50
BATAS_UKURAN_SUMBER = 512 * 1024
POLA_NAMA_SUMBER = re.compile(r"[a-z0-9][a-z0-9_-]*\.md")

LABEL_JENIS_LOKASI = {
    JenisLokasi.bank_sampah: "Bank sampah",
    JenisLokasi.dropbox_ewaste: "Dropbox e-waste",
    JenisLokasi.collection_point_b3: "Collection point B3",
    JenisLokasi.tps: "TPS",
}
LABEL_STATUS_LOKASI = {"asli": "Asli", "diubah": "Diubah", "baru": "Baru", "nonaktif": "Nonaktif"}

# Pesan singkat setelah redirect. Hanya kode yang dikirim lewat URL, agar teks
# halaman tidak bisa diisi dari luar.
PESAN = {
    "rag_aktif": ("berhasil", "Indeks RAG dibangun ulang dan saran kembali ditulis AI."),
    "rag_gagal": ("galat", "RAG belum aktif. Lihat alasannya di bagian Modul RAG."),
    "statistik_dihapus": ("berhasil", "Semua statistik dihapus."),
    "lokasi_ditambah": ("berhasil", "Lokasi baru ditambahkan dan langsung dipakai /rekomendasi."),
    "lokasi_disimpan": ("berhasil", "Perubahan lokasi disimpan."),
    "lokasi_nonaktif": ("berhasil", "Lokasi dinonaktifkan dan tidak lagi direkomendasikan."),
    "lokasi_aktif": ("berhasil", "Lokasi diaktifkan kembali."),
    "lokasi_dikembalikan": ("berhasil", "Semua perubahan admin pada lokasi ini dibatalkan."),
    "sumber_diunggah": ("berhasil", "Sumber disimpan dan indeks RAG dibangun ulang."),
    "sumber_diunggah_tanpa_rag": (
        "peringatan",
        "Sumber disimpan, tetapi indeks RAG belum bisa dibangun ulang. Coba lagi dari halaman Ringkasan.",
    ),
    "sumber_nonaktif": ("berhasil", "Sumber dinonaktifkan dan dikeluarkan dari indeks RAG."),
    "sumber_aktif": ("berhasil", "Sumber diaktifkan kembali dan masuk ke indeks RAG."),
}


def _tampil(
    request: Request, templat: str, admin: str | None, status_code: int = 200, **konteks: object
) -> HTMLResponse:
    pesan = PESAN.get(request.query_params.get("pesan", ""))
    respons = templates.TemplateResponse(
        request,
        f"admin/{templat}",
        {"admin": admin, "pesan": pesan, **konteks},
        status_code=status_code,
    )
    _header_aman(respons)
    return respons


def _header_aman(respons: Response) -> None:
    respons.headers["Cache-Control"] = "no-store"
    respons.headers["X-Frame-Options"] = "DENY"
    respons.headers["X-Content-Type-Options"] = "nosniff"
    respons.headers["Referrer-Policy"] = "same-origin"
    respons.headers["Content-Security-Policy"] = (
        "default-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; "
        "form-action 'self'; frame-ancestors 'none'"
    )


def _ke(url: str, pesan: str | None = None) -> RedirectResponse:
    return RedirectResponse(f"{url}?pesan={pesan}" if pesan else url, status.HTTP_303_SEE_OTHER)


def _waktu(detik: float) -> str:
    return datetime.fromtimestamp(detik).strftime("%d-%m-%Y %H:%M")


templates.env.filters["waktu"] = _waktu
templates.env.filters["ribuan"] = lambda n: f"{n:,}".replace(",", ".")


# ------------------------------------------------------------------------ login


@lru_cache
def ambil_pembatas_login() -> PembatasLaju:
    return PembatasLaju(ambil_pengaturan().admin_batas_login_per_menit)


@router.get("/masuk")
def halaman_masuk(request: Request, pengaturan: PengaturanDep) -> Response:
    if admin_dari_cookie(request) is not None:
        return _ke("/admin")
    return _tampil(request, "masuk.html", None, aktif=admin_diaktifkan(pengaturan), galat=None)


@router.post("/masuk")
def masuk(
    request: Request,
    pengaturan: PengaturanDep,
    pembatas: Annotated[PembatasLaju, Depends(ambil_pembatas_login)],
    nama: Annotated[str, Form(max_length=100)],
    sandi: Annotated[str, Form(max_length=200)],
) -> Response:
    if not asal_sama(request):
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Permintaan dari situs lain ditolak.")
    aktif = admin_diaktifkan(pengaturan)
    if not aktif:
        return _tampil(request, "masuk.html", None, status.HTTP_503_SERVICE_UNAVAILABLE, aktif=False, galat=None)
    alamat = request.client.host if request.client else "tanpa-alamat"
    tunggu = pembatas.catat(alamat)
    if tunggu is not None:
        detik = max(1, math.ceil(tunggu))
        return _tampil(
            request, "masuk.html", None, status.HTTP_429_TOO_MANY_REQUESTS, aktif=True,
            galat=f"Terlalu banyak percobaan. Coba lagi dalam {detik} detik.",
        )
    if not periksa_login(pengaturan, nama, sandi):
        return _tampil(
            request, "masuk.html", None, status.HTTP_401_UNAUTHORIZED, aktif=True,
            galat="Nama atau sandi salah.",
        )
    lama_detik = pengaturan.admin_lama_sesi_jam * 3600
    respons = _ke("/admin")
    respons.set_cookie(
        NAMA_COOKIE,
        buat_token(pengaturan.admin_nama, ambil_kunci_sesi(), lama_detik),
        max_age=int(lama_detik),
        path="/admin",
        httponly=True,
        samesite="strict",
        secure=request.url.scheme == "https",
    )
    return respons


@router.post("/keluar")
def keluar(admin: AdminDep) -> Response:
    respons = _ke("/admin/masuk")
    respons.delete_cookie(NAMA_COOKIE, path="/admin")
    return respons


# -------------------------------------------------------------------- ringkasan


def _awal_hari_ini() -> float:
    return datetime.now().replace(hour=0, minute=0, second=0, microsecond=0).timestamp()


@router.get("")
def ringkasan(
    request: Request,
    admin: AdminDep,
    pengaturan: PengaturanDep,
    pengenal: PengenalDep,
    detektor: DetektorDep,
    pengklasifikasi: PengklasifikasiDep,
    penasihat: PenasihatDep,
    pencatat: PencatatDep,
) -> HTMLResponse:
    kesehatan = status_kesehatan(request, pengaturan, pengenal, detektor, pengklasifikasi, penasihat)
    return _tampil(
        request,
        "ringkasan.html",
        admin,
        kesehatan=kesehatan,
        penasihat=penasihat,
        keterangan_rag=rag.keterangan_rag,
        pengaturan=pengaturan,
        hari_ini=pencatat.ringkasan(_awal_hari_ini()) if pencatat else None,
    )


@router.post("/rag/bangun-ulang")
def bangun_ulang_rag(admin: AdminDep) -> Response:
    """Membangun ulang indeks RAG; bisa makan waktu jika banyak potongan berubah."""
    return _ke("/admin", "rag_aktif" if rag.bangun_ulang_penasihat() else "rag_gagal")


# -------------------------------------------------------------------- statistik

RENTANG_STATISTIK = {"hari_ini": "Hari ini", "7": "7 hari", "30": "30 hari", "semua": "Semua"}


@router.get("/statistik")
def statistik(
    request: Request,
    admin: AdminDep,
    pencatat: PencatatDep,
    rentang: Annotated[str, Query()] = "hari_ini",
) -> HTMLResponse:
    if rentang not in RENTANG_STATISTIK:
        rentang = "hari_ini"
    sejak = {
        "hari_ini": _awal_hari_ini(),
        "7": time.time() - 7 * 86400,
        "30": time.time() - 30 * 86400,
        "semua": 0.0,
    }[rentang]
    nama_jenis = {kode: jenis.nama for kode, jenis in ambil_jenis().items()}
    return _tampil(
        request,
        "statistik.html",
        admin,
        ringkasan=pencatat.ringkasan(sejak) if pencatat else None,
        rentang=rentang,
        pilihan_rentang=RENTANG_STATISTIK,
        nama_jenis=nama_jenis,
    )


@router.post("/statistik/hapus")
def hapus_statistik(admin: AdminDep, pencatat: PencatatDep) -> Response:
    if pencatat is not None:
        pencatat.hapus_semua()
    return _ke("/admin/statistik", "statistik_dihapus")


# ----------------------------------------------------------------------- lokasi


def _penyimpan_lokasi() -> PenyimpanLokasi:
    penyimpan = ambil_penyimpan_lokasi()
    if penyimpan is None:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "Basis data admin tidak bisa dibuka.")
    return penyimpan


PenyimpanLokasiDep = Annotated[PenyimpanLokasi, Depends(_penyimpan_lokasi)]


def _cari_baris(penyimpan: PenyimpanLokasi, id_lokasi: str) -> BarisLokasi:
    for baris in daftar_lokasi_admin(ambil_lokasi_asli(), penyimpan.semua()):
        if baris.titik.id == id_lokasi:
            return baris
    raise HTTPException(status.HTTP_404_NOT_FOUND, f"Lokasi {id_lokasi} tidak ditemukan.")


def _konteks_formulir() -> dict[str, object]:
    return {
        "label_jenis_lokasi": LABEL_JENIS_LOKASI,
        "daftar_kota": KOTA_DKI,
        "daftar_akurasi": list(AkurasiLokasi),
        "label_status": LABEL_STATUS_LOKASI,
    }


def _isian_dari_titik(baris: BarisLokasi) -> dict[str, object]:
    t = baris.titik
    return {
        "nama": t.nama, "jenis_lokasi": t.jenis_lokasi.value, "kota": t.kota, "kecamatan": t.kecamatan,
        "kelurahan": t.kelurahan or "", "alamat": t.alamat or "", "latitude": t.lat, "longitude": t.lon,
        "akurasi": t.akurasi.value, "keterangan": t.keterangan or "", "jam_buka": t.jam_buka or "",
    }


def _pesan_validasi(galat: ValidationError) -> list[str]:
    label = {
        "nama": "Nama", "jenis_lokasi": "Jenis lokasi", "kota": "Kota", "kecamatan": "Kecamatan",
        "kelurahan": "Kelurahan", "alamat": "Alamat", "latitude": "Latitude", "longitude": "Longitude",
        "akurasi": "Akurasi", "keterangan": "Keterangan", "jam_buka": "Jam buka",
    }
    hasil = []
    for e in galat.errors():
        kolom = str(e["loc"][0]) if e["loc"] else ""
        if kolom in ("latitude", "longitude") and e["type"] in ("greater_than_equal", "less_than_equal"):
            teks = "harus berada di dalam lima kota administrasi DKI Jakarta"
        # Isian kosong sudah diubah menjadi None oleh IsianLokasi.
        elif e["type"] in ("missing", "string_too_short") or e.get("input") is None:
            teks = "wajib diisi"
        elif e["type"] == "float_parsing":
            teks = "harus berupa angka, misalnya -6.2088"
        else:
            teks = "tidak sah"
        hasil.append(f"{label.get(kolom, kolom)} {teks}.")
    return hasil


@router.get("/lokasi")
def daftar_lokasi(
    request: Request,
    admin: AdminDep,
    penyimpan: PenyimpanLokasiDep,
    q: Annotated[str, Query(max_length=100)] = "",
    jenis: Annotated[str, Query()] = "",
    kota: Annotated[str, Query()] = "",
    status_lokasi: Annotated[str, Query(alias="status")] = "",
    halaman: Annotated[int, Query(ge=1)] = 1,
) -> HTMLResponse:
    semua = daftar_lokasi_admin(ambil_lokasi_asli(), penyimpan.semua())
    jumlah_status = {s: sum(b.status == s for b in semua) for s in LABEL_STATUS_LOKASI}
    kata = q.casefold().split()
    terpilih = [
        b
        for b in semua
        if (not jenis or b.titik.jenis_lokasi.value == jenis)
        and (not kota or b.titik.kota == kota)
        and (not status_lokasi or b.status == status_lokasi)
        and all(
            k in " ".join(
                filter(None, [b.titik.id, b.titik.nama, b.titik.alamat, b.titik.kelurahan, b.titik.kecamatan])
            ).casefold()
            for k in kata
        )
    ]
    # Lokasi yang diubah admin tampil lebih dulu, lalu urut menurut id.
    terpilih.sort(key=lambda b: (b.status == "asli", b.titik.id))
    jumlah_halaman = max(1, math.ceil(len(terpilih) / LOKASI_PER_HALAMAN))
    halaman = min(halaman, jumlah_halaman)
    awal = (halaman - 1) * LOKASI_PER_HALAMAN
    return _tampil(
        request,
        "lokasi_daftar.html",
        admin,
        baris=terpilih[awal : awal + LOKASI_PER_HALAMAN],
        jumlah=len(terpilih),
        jumlah_status=jumlah_status,
        halaman=halaman,
        jumlah_halaman=jumlah_halaman,
        saringan={"q": q, "jenis": jenis, "kota": kota, "status": status_lokasi},
        **_konteks_formulir(),
    )


@router.get("/lokasi/baru")
def formulir_lokasi_baru(request: Request, admin: AdminDep) -> HTMLResponse:
    return _tampil(
        request, "lokasi_form.html", admin, baris=None, isian={"akurasi": "tepat"}, galat=[],
        **_konteks_formulir(),
    )


@router.post("/lokasi/baru")
async def tambah_lokasi(request: Request, admin: AdminDep, penyimpan: PenyimpanLokasiDep) -> Response:
    isian = dict(await request.form())
    try:
        data = IsianLokasi.model_validate(isian)
    except ValidationError as galat:
        return _tampil(
            request, "lokasi_form.html", admin, status.HTTP_422_UNPROCESSABLE_CONTENT, baris=None,
            isian=isian, galat=_pesan_validasi(galat), **_konteks_formulir(),
        )
    id_lokasi = penyimpan.id_baru()
    penyimpan.simpan(data.ke_titik(id_lokasi), admin, baru=True)
    ambil_lokasi.cache_clear()
    return _ke(f"/admin/lokasi/{id_lokasi}", "lokasi_ditambah")


@router.get("/lokasi/{id_lokasi}")
def formulir_lokasi(request: Request, admin: AdminDep, penyimpan: PenyimpanLokasiDep, id_lokasi: str) -> HTMLResponse:
    baris = _cari_baris(penyimpan, id_lokasi)
    return _tampil(
        request, "lokasi_form.html", admin, baris=baris, isian=_isian_dari_titik(baris), galat=[],
        **_konteks_formulir(),
    )


@router.post("/lokasi/{id_lokasi}")
async def simpan_lokasi(
    request: Request, admin: AdminDep, penyimpan: PenyimpanLokasiDep, id_lokasi: str
) -> Response:
    baris = _cari_baris(penyimpan, id_lokasi)
    isian = dict(await request.form())
    try:
        data = IsianLokasi.model_validate(isian)
    except ValidationError as galat:
        return _tampil(
            request, "lokasi_form.html", admin, status.HTTP_422_UNPROCESSABLE_CONTENT, baris=baris,
            isian=isian, galat=_pesan_validasi(galat), **_konteks_formulir(),
        )
    penyimpan.simpan(data.ke_titik(id_lokasi), admin, baru=baris.ubahan is not None and baris.ubahan.baru)
    ambil_lokasi.cache_clear()
    return _ke(f"/admin/lokasi/{id_lokasi}", "lokasi_disimpan")


@router.post("/lokasi/{id_lokasi}/nonaktifkan")
def nonaktifkan_lokasi(admin: AdminDep, penyimpan: PenyimpanLokasiDep, id_lokasi: str) -> Response:
    _cari_baris(penyimpan, id_lokasi)
    penyimpan.atur_aktif(id_lokasi, False, admin)
    ambil_lokasi.cache_clear()
    return _ke(f"/admin/lokasi/{id_lokasi}", "lokasi_nonaktif")


@router.post("/lokasi/{id_lokasi}/aktifkan")
def aktifkan_lokasi(admin: AdminDep, penyimpan: PenyimpanLokasiDep, id_lokasi: str) -> Response:
    _cari_baris(penyimpan, id_lokasi)
    penyimpan.atur_aktif(id_lokasi, True, admin)
    ambil_lokasi.cache_clear()
    return _ke(f"/admin/lokasi/{id_lokasi}", "lokasi_aktif")


@router.post("/lokasi/{id_lokasi}/kembalikan")
def kembalikan_lokasi(admin: AdminDep, penyimpan: PenyimpanLokasiDep, id_lokasi: str) -> Response:
    baris = _cari_baris(penyimpan, id_lokasi)
    penyimpan.kembalikan(id_lokasi)
    ambil_lokasi.cache_clear()
    # Lokasi baru ikut terhapus, jadi kembali ke daftar.
    if baris.ubahan is not None and baris.ubahan.baru:
        return _ke("/admin/lokasi", "lokasi_dikembalikan")
    return _ke(f"/admin/lokasi/{id_lokasi}", "lokasi_dikembalikan")


# ------------------------------------------------------------ basis pengetahuan


@dataclass(frozen=True)
class DirektoriSumber:
    aktif: Path
    nonaktif: Path


def ambil_direktori_sumber() -> DirektoriSumber:
    dasar = ambil_pengaturan().direktori_data / "rag"
    return DirektoriSumber(dasar / "sumber", dasar / "sumber_nonaktif")


DirektoriSumberDep = Annotated[DirektoriSumber, Depends(ambil_direktori_sumber)]


@dataclass(frozen=True)
class InfoSumber:
    nama: str
    aktif: bool
    potongan: list[Potongan]
    kepala: dict[str, str]
    ukuran: int
    diubah: float
    galat: str | None

    @property
    def kode_jenis(self) -> list[str]:
        return sorted({k for p in self.potongan for k in p.kode_jenis})

    @property
    def kelompok(self) -> list[str]:
        return sorted({k.value for p in self.potongan for k in p.kelompok})


def _kepala(teks: str) -> dict[str, str]:
    cocok = re.match(r"---\n(.*?)\n---\n", teks, re.DOTALL)
    if not cocok:
        return {}
    return {
        kunci.strip(): nilai.strip()
        for kunci, _, nilai in (baris.partition(":") for baris in cocok.group(1).splitlines())
    }


def _info_sumber(path: Path, aktif: bool) -> InfoSumber:
    teks = path.read_text(encoding="utf-8", errors="replace")
    try:
        potongan, galat = baca_sumber(path, ambil_jenis()), None
    except ValueError as e:
        potongan, galat = [], str(e)
    info = path.stat()
    return InfoSumber(path.name, aktif, potongan, _kepala(teks), info.st_size, info.st_mtime, galat)


def _daftar_sumber(direktori: Path, aktif: bool) -> list[InfoSumber]:
    if not direktori.is_dir():
        return []
    return [
        _info_sumber(path, aktif)
        for path in sorted(direktori.glob("*.md"))
        if path.name.lower() != "readme.md"
    ]


def _path_sumber(direktori: Path, nama: str) -> Path:
    """Path berkas sumber; menolak nama yang bisa keluar dari folder."""
    if not POLA_NAMA_SUMBER.fullmatch(nama) or nama == "readme.md":
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Sumber tidak ditemukan.")
    return direktori / nama


def _bangun_ulang_setelah_ubah() -> bool:
    """Memuat ulang basis pengetahuan; True jika RAG aktif setelahnya.

    Tanpa kunci Gemini atau dengan RAG_AKTIF=false, cukup memuat ulang isinya.
    """
    pengaturan = ambil_pengaturan()
    if not pengaturan.rag_aktif or pengaturan.gemini_api_key is None:
        ambil_basis_pengetahuan.cache_clear()
        return False
    return rag.bangun_ulang_penasihat() is not None


@router.get("/pengetahuan")
def daftar_pengetahuan(
    request: Request, admin: AdminDep, direktori: DirektoriSumberDep, penasihat: PenasihatDep
) -> HTMLResponse:
    aktif = _daftar_sumber(direktori.aktif, True)
    return _tampil(
        request,
        "pengetahuan_daftar.html",
        admin,
        aktif=aktif,
        nonaktif=_daftar_sumber(direktori.nonaktif, False),
        jumlah_potongan_dokumen=sum(len(s.potongan) for s in aktif),
        jumlah_jenis=len(ambil_jenis()),
        jumlah_indeks=penasihat.indeks.jumlah if penasihat else None,
        galat=None,
    )


@router.get("/pengetahuan/{nama}")
def detail_pengetahuan(request: Request, admin: AdminDep, direktori: DirektoriSumberDep, nama: str) -> HTMLResponse:
    for folder, aktif in ((direktori.aktif, True), (direktori.nonaktif, False)):
        path = _path_sumber(folder, nama)
        if path.is_file():
            return _tampil(request, "pengetahuan_detail.html", admin, sumber=_info_sumber(path, aktif))
    raise HTTPException(status.HTTP_404_NOT_FOUND, "Sumber tidak ditemukan.")


@router.get("/pengetahuan/{nama}/unduh")
def unduh_pengetahuan(admin: AdminDep, direktori: DirektoriSumberDep, nama: str) -> Response:
    for folder in (direktori.aktif, direktori.nonaktif):
        path = _path_sumber(folder, nama)
        if path.is_file():
            respons = FileResponse(path, media_type="text/markdown; charset=utf-8", filename=nama)
            _header_aman(respons)
            return respons
    raise HTTPException(status.HTTP_404_NOT_FOUND, "Sumber tidak ditemukan.")


def _periksa_sumber_baru(
    teks: str, nama: str, direktori: DirektoriSumber
) -> list[Potongan]:
    """Memvalidasi isi sumber dan memastikan id potongannya tidak bentrok."""
    with tempfile.TemporaryDirectory() as sementara:
        path = Path(sementara) / nama
        path.write_text(teks, encoding="utf-8")
        potongan = baca_sumber(path, ambil_jenis())
    # Id yang bentrok membuat server gagal mulai, jadi diperiksa terhadap potongan
    # jenis dan semua sumber aktif lain.
    id_lain = {id_jenis(kode) for kode in ambil_jenis()} | {
        p.id
        for s in _daftar_sumber(direktori.aktif, True)
        if s.nama != nama
        for p in s.potongan
    }
    bentrok = sorted({p.id for p in potongan} & id_lain)
    if bentrok:
        raise ValueError(f"id potongan sudah dipakai sumber lain: {', '.join(bentrok[:5])}")
    return potongan


def _tulis_atomik(path: Path, teks: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sementara = path.with_suffix(".md.sementara")
    sementara.write_text(teks, encoding="utf-8", newline="\n")
    os.replace(sementara, path)


@router.post("/pengetahuan/unggah")
def unggah_pengetahuan(
    request: Request,
    admin: AdminDep,
    direktori: DirektoriSumberDep,
    penasihat: PenasihatDep,
    berkas: Annotated[UploadFile, File()],
    ganti: Annotated[bool, Form()] = False,
) -> Response:
    nama = (berkas.filename or "").strip().lower()
    galat: str | None = None
    teks = ""
    if not POLA_NAMA_SUMBER.fullmatch(nama) or nama == "readme.md":
        galat = "Nama berkas harus huruf kecil, angka, garis bawah, atau tanda hubung, dan berakhiran .md."
    else:
        isi = berkas.file.read(BATAS_UKURAN_SUMBER + 1)
        if len(isi) > BATAS_UKURAN_SUMBER:
            galat = "Berkas lebih dari 512 KB."
        else:
            try:
                teks = isi.decode("utf-8-sig").replace("\r\n", "\n")
            except UnicodeDecodeError:
                galat = "Berkas harus berenkode UTF-8."
    tujuan = direktori.aktif / nama
    if galat is None and (tujuan.exists() or (direktori.nonaktif / nama).exists()) and not ganti:
        galat = f"{nama} sudah ada. Centang 'Ganti berkas yang sudah ada' untuk menimpanya."
    if galat is None:
        try:
            _periksa_sumber_baru(teks, nama, direktori)
        except ValueError as e:
            galat = f"Format tidak sah: {e}"
    if galat is not None:
        aktif = _daftar_sumber(direktori.aktif, True)
        return _tampil(
            request, "pengetahuan_daftar.html", admin, status.HTTP_422_UNPROCESSABLE_CONTENT,
            aktif=aktif, nonaktif=_daftar_sumber(direktori.nonaktif, False),
            jumlah_potongan_dokumen=sum(len(s.potongan) for s in aktif), jumlah_jenis=len(ambil_jenis()),
            jumlah_indeks=penasihat.indeks.jumlah if penasihat else None, galat=galat,
        )
    _tulis_atomik(tujuan, teks)
    (direktori.nonaktif / nama).unlink(missing_ok=True)
    return _ke(
        "/admin/pengetahuan", "sumber_diunggah" if _bangun_ulang_setelah_ubah() else "sumber_diunggah_tanpa_rag"
    )


@router.post("/pengetahuan/{nama}/nonaktifkan")
def nonaktifkan_pengetahuan(admin: AdminDep, direktori: DirektoriSumberDep, nama: str) -> Response:
    asal = _path_sumber(direktori.aktif, nama)
    if not asal.is_file():
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Sumber tidak ditemukan.")
    direktori.nonaktif.mkdir(parents=True, exist_ok=True)
    shutil.move(asal, direktori.nonaktif / nama)
    _bangun_ulang_setelah_ubah()
    return _ke("/admin/pengetahuan", "sumber_nonaktif")


@router.post("/pengetahuan/{nama}/aktifkan")
def aktifkan_pengetahuan(
    request: Request, admin: AdminDep, direktori: DirektoriSumberDep, nama: str
) -> Response:
    asal = _path_sumber(direktori.nonaktif, nama)
    if not asal.is_file():
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Sumber tidak ditemukan.")
    if (direktori.aktif / nama).exists():
        raise HTTPException(status.HTTP_409_CONFLICT, f"{nama} sudah ada di sumber aktif.")
    try:
        _periksa_sumber_baru(asal.read_text(encoding="utf-8"), nama, direktori)
    except ValueError as e:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, f"Format tidak sah: {e}") from None
    shutil.move(asal, direktori.aktif / nama)
    _bangun_ulang_setelah_ubah()
    return _ke("/admin/pengetahuan", "sumber_aktif")
