"""Vektor potongan basis pengetahuan yang ikut di repo (data/rag/semat_potongan.json).

Di hosting tanpa disk permanen, kontainer selalu mulai tanpa cache data/indeks_rag.
Tanpa berkas ini, setiap kali kontainer mulai, semua potongan disemat ulang dan
memakan kuota embedding harian Gemini; jika kuota sudah habis, RAG tidak aktif
sampai admin membangunnya ulang. Dengan berkas ini, potongan yang teksnya sama
memakai vektor tersimpan, dan hanya potongan baru atau berubah yang disemat.

Kunci vektor adalah SHA-256 teks yang disemat (lihat _sidik_masukan di rag.py),
bukan id potongan, sehingga vektor tidak pernah dipakai untuk teks yang lain.
Vektor disimpan sebagai float32 little-endian dalam base64, agar berkasnya
tetap teks biasa dan bisa diunggah ke repo mana pun tanpa Git LFS.

Berkas diperbarui dengan scripts/ekspor_semat_rag.py setelah basis pengetahuan berubah.
"""

import base64
import json
import logging
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

VERSI = 1

log = logging.getLogger(__name__)


def muat(jalur: Path, penyemat: str) -> dict[str, list[float]]:
    """Vektor tersimpan untuk penyemat ini.

    Mengembalikan dict kosong jika berkas tidak ada, rusak, atau dibuat dengan
    model embedding atau dimensi lain, karena vektor seperti itu tidak bisa
    dibandingkan dengan vektor kueri.
    """
    if not jalur.is_file():
        return {}
    try:
        data = json.loads(jalur.read_text(encoding="utf-8"))
        if data.get("versi") != VERSI or data.get("penyemat") != penyemat:
            log.info("Vektor tersimpan %s dibuat dengan %s, bukan %s; diabaikan", jalur, data.get("penyemat"), penyemat)
            return {}
        dimensi = int(data["dimensi"])
        hasil: dict[str, list[float]] = {}
        for sidik, teks in data["vektor"].items():
            vektor = np.frombuffer(base64.b64decode(teks, validate=True), dtype="<f4")
            if vektor.shape != (dimensi,):
                raise ValueError(f"vektor {sidik[:12]} berdimensi {vektor.size}, bukan {dimensi}")
            hasil[sidik] = vektor.astype(float).tolist()
        return hasil
    except (ValueError, KeyError, TypeError, AttributeError) as galat:
        log.warning("Vektor tersimpan %s rusak dan diabaikan: %s", jalur, galat)
        return {}


def simpan(jalur: Path, penyemat: str, vektor: Mapping[str, Sequence[float]]) -> None:
    """Menulis vektor ke berkas, diurutkan menurut sidik agar perubahan mudah dibaca di git."""
    dimensi = {len(v) for v in vektor.values()}
    if len(dimensi) > 1:
        raise ValueError(f"Dimensi vektor tidak seragam: {sorted(dimensi)}")
    data = {
        "keterangan": (
            "Vektor potongan basis pengetahuan RAG, dibuat dengan scripts/ekspor_semat_rag.py. "
            "Kunci adalah SHA-256 teks yang disemat; nilai adalah float32 little-endian dalam base64."
        ),
        "versi": VERSI,
        "penyemat": penyemat,
        "dimensi": dimensi.pop() if dimensi else 0,
        "vektor": {
            sidik: base64.b64encode(np.asarray(vektor[sidik], dtype="<f4").tobytes()).decode("ascii")
            for sidik in sorted(vektor)
        },
    }
    jalur.parent.mkdir(parents=True, exist_ok=True)
    jalur.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
