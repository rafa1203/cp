"""Pembacaan foto unggahan.

Foto pengguna hanya diproses di memori dan tidak pernah disimpan di server.
Batas spool multipart dinaikkan di app.main agar unggahan tidak ditulis ke
berkas sementara di disk.
"""

import io

from fastapi import HTTPException, UploadFile, status
from PIL import Image, ImageOps, UnidentifiedImageError


def baca_foto(berkas: UploadFile) -> Image.Image:
    """Membuka foto unggahan sebagai gambar RGB yang sudah diputar sesuai EXIF.

    Rotasi EXIF diterapkan supaya koordinat kotak cocok dengan foto yang
    ditampilkan aplikasi. Jenis berkas tidak dinilai dari content type karena
    klien sering mengirim application/octet-stream; Pillow yang menentukan.
    """
    try:
        gambar = Image.open(io.BytesIO(berkas.file.read()))
        gambar.load()
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as galat:
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            "Berkas tidak dapat dibaca sebagai gambar. Gunakan foto JPEG atau PNG.",
        ) from galat
    return ImageOps.exif_transpose(gambar).convert("RGB")
