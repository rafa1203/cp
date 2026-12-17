"""Login admin: hash sandi PBKDF2 dan cookie sesi bertanda tangan HMAC.

Hanya pustaka standar yang dipakai. Sandi admin tidak pernah disimpan; yang
disimpan di ADMIN_SANDI_HASH adalah hash PBKDF2-SHA256 dengan garam acak.
Cookie sesi berisi nama admin dan waktu kedaluwarsa, ditandatangani dengan
ADMIN_KUNCI_SESI, sehingga server tidak perlu menyimpan daftar sesi.
"""

import base64
import hashlib
import hmac
import json
import logging
import secrets
import time
from collections.abc import Callable
from functools import lru_cache
from typing import Annotated
from urllib.parse import urlsplit

from fastapi import Depends, HTTPException, Request, status

from app.config import Pengaturan, ambil_pengaturan

NAMA_COOKIE = "sesi_admin"
ALGORITME = "pbkdf2_sha256"
# Rekomendasi OWASP 2023 untuk PBKDF2-HMAC-SHA256.
ITERASI_BAWAAN = 600_000

log = logging.getLogger(__name__)


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _dari_b64(teks: str) -> bytes:
    return base64.urlsafe_b64decode(teks + "=" * (-len(teks) % 4))


def hash_sandi(sandi: str, iterasi: int = ITERASI_BAWAAN) -> str:
    """Hash sandi dalam format `pbkdf2_sha256:iterasi:garam:hash`.

    Pemisahnya titik dua, bukan tanda dolar, agar aman ditulis di berkas .env.
    """
    garam = secrets.token_bytes(16)
    hasil = hashlib.pbkdf2_hmac("sha256", sandi.encode("utf-8"), garam, iterasi)
    return f"{ALGORITME}:{iterasi}:{_b64(garam)}:{_b64(hasil)}"


def cocokkan_sandi(sandi: str, tersimpan: str) -> bool:
    """True jika sandi cocok dengan hash; format yang rusak dianggap tidak cocok."""
    try:
        algoritme, iterasi, garam, hasil = tersimpan.split(":")
        if algoritme != ALGORITME:
            return False
        hitung = hashlib.pbkdf2_hmac("sha256", sandi.encode("utf-8"), _dari_b64(garam), int(iterasi))
        return hmac.compare_digest(hitung, _dari_b64(hasil))
    except ValueError:
        return False


def buat_token(nama: str, kunci: bytes, lama_detik: float, jam: Callable[[], float] = time.time) -> str:
    isi = _b64(json.dumps({"n": nama, "k": int(jam() + lama_detik)}).encode("utf-8"))
    tanda = _b64(hmac.new(kunci, isi.encode("ascii"), hashlib.sha256).digest())
    return f"{isi}.{tanda}"


def baca_token(token: str, kunci: bytes, jam: Callable[[], float] = time.time) -> str | None:
    """Nama admin dari token yang sah dan belum kedaluwarsa, atau None."""
    isi, _, tanda = token.partition(".")
    if not isi or not tanda:
        return None
    harapan = _b64(hmac.new(kunci, isi.encode("ascii"), hashlib.sha256).digest())
    if not hmac.compare_digest(harapan, tanda):
        return None
    try:
        data = json.loads(_dari_b64(isi))
        nama, kedaluwarsa = str(data["n"]), float(data["k"])
    except (ValueError, KeyError, TypeError):
        return None
    return nama if jam() < kedaluwarsa else None


@lru_cache
def ambil_kunci_sesi() -> bytes:
    pengaturan = ambil_pengaturan()
    if pengaturan.admin_kunci_sesi is not None:
        return pengaturan.admin_kunci_sesi.get_secret_value().encode("utf-8")
    # Tanpa kunci tetap, sesi berakhir setiap server dimulai ulang.
    return secrets.token_bytes(32)


def admin_diaktifkan(pengaturan: Pengaturan) -> bool:
    return pengaturan.admin_sandi_hash is not None and bool(
        pengaturan.admin_sandi_hash.get_secret_value().strip()
    )


def periksa_login(pengaturan: Pengaturan, nama: str, sandi: str) -> bool:
    if not admin_diaktifkan(pengaturan):
        return False
    assert pengaturan.admin_sandi_hash is not None
    # Sandi selalu dihitung walaupun nama salah, agar lama respons tidak
    # membocorkan nama admin.
    sandi_cocok = cocokkan_sandi(sandi, pengaturan.admin_sandi_hash.get_secret_value().strip())
    return hmac.compare_digest(nama.encode("utf-8"), pengaturan.admin_nama.encode("utf-8")) and sandi_cocok


def admin_dari_cookie(request: Request) -> str | None:
    token = request.cookies.get(NAMA_COOKIE)
    if not token:
        return None
    nama = baca_token(token, ambil_kunci_sesi())
    return nama if nama == ambil_pengaturan().admin_nama else None


def asal_sama(request: Request) -> bool:
    """True jika permintaan berasal dari halaman di server ini (perlindungan CSRF).

    Browser mengirim Origin pada POST formulir. Jika tidak ada (klien lama),
    Referer dipakai. Cookie sesi juga ber-SameSite=Strict.
    """
    asal = request.headers.get("origin") or request.headers.get("referer")
    if not asal:
        return True
    if asal == "null":
        return False
    # Di belakang proxy hosting, Host bisa berisi alamat internal, sedangkan
    # alamat publik ada di X-Forwarded-Host. Halaman situs lain tidak bisa
    # memasang header ini tanpa izin CORS, jadi aman dipakai di pemeriksaan ini.
    host_sah = {request.headers.get("host", request.url.netloc)}
    host_sah.update(
        h.strip() for h in request.headers.get("x-forwarded-host", "").split(",") if h.strip()
    )
    return urlsplit(asal).netloc in host_sah


class PerluLogin(Exception):
    """Dilempar saat halaman admin dibuka tanpa sesi; ditangani dengan redirect ke /admin/masuk."""


def wajib_admin(request: Request) -> str:
    """Dependensi halaman admin: nama admin yang login."""
    nama = admin_dari_cookie(request)
    if nama is None:
        raise PerluLogin
    if request.method == "POST" and not asal_sama(request):
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Permintaan dari situs lain ditolak.")
    return nama


AdminDep = Annotated[str, Depends(wajib_admin)]
