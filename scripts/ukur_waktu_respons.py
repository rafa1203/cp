"""Pengujian gabungan: waktu respons alur lengkap (Rancangan Bagian 8).

Target: rata-rata maksimal 10 detik dari foto dikirim sampai saran dan lokasi tampil.

Skrip ini meniru urutan panggilan aplikasi Flutter untuk satu foto:
1. POST /pindai dengan foto seperti yang dikirim aplikasi (sisi terpanjang
   maksimal 1600 px, JPEG kualitas 90, tanpa EXIF, area foto utuh);
2. untuk setiap objek, jenis teratas dipakai, lalu POST /saran dan
   GET /rekomendasi dipanggil paralel (antarobjek juga paralel).
Waktu alur = waktu /pindai + waktu terlama di langkah 2. Waktu pengguna
memilih area atau jenis, serta waktu jaringan HP ke server, tidak dihitung.

Secara bawaan skrip menyalakan server uvicorn sendiri di port acak dengan
pembatas laju dimatikan, lalu mematikannya setelah selesai. Dengan --url,
skrip memakai server yang sudah berjalan; matikan pembatas lajunya dengan
BATAS_PERMINTAAN_PER_MENIT=0 dan BATAS_INFERENSI_PER_MENIT=0.

Pemakaian dari folder backend/:

    python scripts/ukur_waktu_respons.py <folder_foto> [--jumlah 30] [--url URL] [--keluaran hasil.md]

Contoh folder foto: foto/ hasil scripts/siapkan_taco.py (foto TACO resolusi penuh).
"""

import argparse
import io
import os
import platform
import random
import socket
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

import httpx
import numpy as np
from PIL import Image, ImageOps

DIREKTORI_BACKEND = Path(__file__).resolve().parents[1]
TARGET_DETIK = 10.0
SISI_MAKSIMUM = 1600  # sama dengan maxWidth/maxHeight ImagePicker di pindai_screen.dart
KUALITAS_JPEG = 90  # sama dengan pengolah_foto.dart

# Satu titik per kota administrasi, dipakai bergiliran sebagai posisi pengguna.
POSISI_PENGGUNA = [
    ("Jakarta Pusat", -6.1754, 106.8272),
    ("Jakarta Utara", -6.1588, 106.9056),
    ("Jakarta Barat", -6.1914, 106.7690),
    ("Jakarta Selatan", -6.2443, 106.8007),
    ("Jakarta Timur", -6.2250, 106.9004),
]


@dataclass
class HasilSatuFoto:
    pindai: float
    jumlah_objek: int
    status: list[str]
    saran: list[float] = field(default_factory=list)
    # Header X-Sumber-Saran setiap /saran: rag atau tabel.
    asal_saran: list[str] = field(default_factory=list)
    rekomendasi: list[float] = field(default_factory=list)
    total: float = 0.0
    # Waktu sampai kartu jenis dan lokasi semua objek tampil (saran boleh menyusul).
    sampai_lokasi: float = 0.0


def baca_argumen() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("folder_foto", type=Path)
    parser.add_argument("--jumlah", type=int, default=30, help="jumlah foto yang diukur")
    parser.add_argument("--pemanasan", type=int, default=2, help="panggilan awal yang tidak dihitung")
    parser.add_argument("--url", help="alamat server yang sudah berjalan")
    parser.add_argument("--keluaran", type=Path, help="simpan hasil ke berkas Markdown")
    parser.add_argument("--perangkat", default=platform.processor(), help="keterangan CPU server")
    return parser.parse_args()


def siapkan_foto(path: Path) -> bytes:
    """Foto seperti yang dikirim aplikasi: tegak, maksimal 1600 px, JPEG tanpa EXIF."""
    with Image.open(path) as asli:
        gambar = ImageOps.exif_transpose(asli).convert("RGB")
    gambar.thumbnail((SISI_MAKSIMUM, SISI_MAKSIMUM), Image.Resampling.LANCZOS)
    keluaran = io.BytesIO()
    gambar.save(keluaran, format="JPEG", quality=KUALITAS_JPEG)
    return keluaran.getvalue()


def port_bebas() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@contextmanager
def server_sendiri():
    """Menyalakan uvicorn tanpa pembatas laju; menghasilkan (url, detik sampai siap)."""
    port = port_bebas()
    env = os.environ | {"BATAS_PERMINTAAN_PER_MENIT": "0", "BATAS_INFERENSI_PER_MENIT": "0"}
    log = tempfile.TemporaryFile()
    proses = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", str(port)],
        cwd=DIREKTORI_BACKEND,
        env=env,
        stdout=log,
        stderr=subprocess.STDOUT,
    )
    url = f"http://127.0.0.1:{port}"
    mulai = time.perf_counter()
    try:
        while True:
            if proses.poll() is not None:
                log.seek(0)
                raise SystemExit("Server gagal menyala:\n" + log.read().decode(errors="replace")[-3000:])
            try:
                if httpx.get(f"{url}/kesehatan", timeout=2).status_code == 200:
                    break
            except httpx.TransportError:
                pass
            if time.perf_counter() - mulai > 600:
                raise SystemExit("Server tidak siap dalam 10 menit.")
            time.sleep(0.5)
        yield url, time.perf_counter() - mulai
    finally:
        proses.terminate()
        try:
            proses.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proses.kill()
        log.close()


def periksa(respons: httpx.Response) -> httpx.Response:
    if respons.status_code >= 300:
        raise SystemExit(f"{respons.request.method} {respons.request.url} -> {respons.status_code}: {respons.text[:300]}")
    return respons


def ukur_satu_foto(
    klien: httpx.Client, pelaksana: ThreadPoolExecutor, url: str, foto: bytes, posisi: tuple
) -> HasilSatuFoto:
    _, lat, lon = posisi
    mulai = time.perf_counter()
    respons = periksa(klien.post(f"{url}/pindai", files={"foto": ("foto.jpg", foto, "image/jpeg")}))
    selesai_pindai = time.perf_counter()
    objek = respons.json()["objek"]
    hasil = HasilSatuFoto(
        pindai=selesai_pindai - mulai,
        jumlah_objek=len(objek),
        status=[o["identifikasi"]["status"] for o in objek],
    )

    def saran(kode: str) -> tuple[float, float, str]:
        awal = time.perf_counter()
        respons = periksa(klien.post(f"{url}/saran", json={"kode_jenis": kode}))
        akhir = time.perf_counter()
        return akhir - awal, akhir, respons.headers.get("X-Sumber-Saran", "-")

    def rekomendasi(kode: str) -> tuple[float, float]:
        awal = time.perf_counter()
        periksa(klien.get(f"{url}/rekomendasi", params={"kode_jenis": kode, "lat": lat, "lon": lon, "batas": 5}))
        akhir = time.perf_counter()
        return akhir - awal, akhir

    kode = [o["identifikasi"]["saran"][0]["kode_jenis"] for o in objek]
    tugas_saran = [pelaksana.submit(saran, k) for k in kode]
    tugas_rekomendasi = [pelaksana.submit(rekomendasi, k) for k in kode]
    hasil_saran = [t.result() for t in tugas_saran]
    hasil_rekomendasi = [t.result() for t in tugas_rekomendasi]
    hasil.saran = [d for d, _, _ in hasil_saran]
    hasil.asal_saran = [asal for _, _, asal in hasil_saran]
    hasil.rekomendasi = [d for d, _ in hasil_rekomendasi]
    hasil.sampai_lokasi = max(a for _, a in hasil_rekomendasi) - mulai
    hasil.total = max([a for _, a, _ in hasil_saran] + [a for _, a in hasil_rekomendasi]) - mulai
    return hasil


def angka(x: float, desimal: int = 2) -> str:
    """Angka dengan koma desimal, untuk laporan berbahasa Indonesia."""
    return f"{x:.{desimal}f}".replace(".", ",")


def ringkas(nilai: list[float]) -> list[str]:
    x = np.array(nilai)
    return [angka(v) for v in (x.mean(), np.median(x), np.percentile(x, 95), x.max())]


def main() -> None:
    argumen = baca_argumen()
    semua = sorted(
        p for p in argumen.folder_foto.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    if not semua:
        raise SystemExit(f"Tidak ada foto di {argumen.folder_foto}")
    terpilih = random.Random(42).sample(semua, min(argumen.jumlah, len(semua)))
    foto = [siapkan_foto(p) for p in terpilih]
    print(f"{len(foto)} foto, rata-rata {np.mean([len(f) for f in foto]) / 1024:.0f} KB per unggahan")

    with server_sendiri() if argumen.url is None else _server_luar(argumen.url) as (url, waktu_mulai):
        with httpx.Client(timeout=120) as klien, ThreadPoolExecutor(max_workers=16) as pelaksana:
            kesehatan = periksa(klien.get(f"{url}/kesehatan")).json()
            for i in range(argumen.pemanasan):
                ukur_satu_foto(klien, pelaksana, url, foto[i % len(foto)], POSISI_PENGGUNA[0])
            hasil = []
            for i, f in enumerate(foto):
                hasil.append(ukur_satu_foto(klien, pelaksana, url, f, POSISI_PENGGUNA[i % len(POSISI_PENGGUNA)]))
                print(f"  {i + 1}/{len(foto)}: {hasil[-1].total:.2f} s", flush=True)

    total = [h.total for h in hasil]
    memenuhi = sum(t <= TARGET_DETIK for t in total)
    status = [s for h in hasil for s in h.status]
    pindai = [h.pindai for h in hasil]
    modul = ", ".join(f"{k} {v}" for k, v in kesehatan["modul"].items())
    asal = [a for h in hasil for a in h.asal_saran]
    if kesehatan["modul"].get("rag") == "asli":
        keterangan_rag = (
            f"/saran memakai RAG (Gemini): {asal.count('rag')} dari {len(asal)} saran berasal dari RAG dan "
            f"{asal.count('tabel')} dari catatan tabel (header X-Sumber-Saran). Server menyimpan saran per "
            "kode jenis di cache, jadi kode yang muncul lagi tidak memanggil Gemini."
        )
    else:
        keterangan_rag = (
            "Modul RAG tidak aktif, jadi /saran hanya membaca catatan tabel 58 jenis. Karena /saran dan "
            "/rekomendasi berjalan paralel, anggaran untuk RAG (Gemini) kira-kira "
            f"{angka(TARGET_DETIK - np.mean(pindai), 1)} detik dikurangi waktu jaringan."
        )
    baris = [
        ("POST /pindai", pindai),
        ("POST /saran (per objek)", [d for h in hasil for d in h.saran]),
        ("GET /rekomendasi (per objek)", [d for h in hasil for d in h.rekomendasi]),
        ("Sampai kartu jenis dan lokasi tampil", [h.sampai_lokasi for h in hasil]),
        ("Alur lengkap", total),
    ]
    keluaran = [
        "# Waktu respons alur lengkap",
        "",
        f"- Server: {argumen.perangkat}, satu proses uvicorn, semua model di CPU.",
        f"- Modul (GET /kesehatan): {modul}.",
        f"- {len(hasil)} foto TACO acak (seed 42), {sum(h.jumlah_objek for h in hasil)} objek; "
        f"rata-rata unggahan {np.mean([len(f) for f in foto]) / 1024:.0f} KB "
        f"(maksimal {SISI_MAKSIMUM} px, JPEG {KUALITAS_JPEG}). {argumen.pemanasan} panggilan pemanasan tidak dihitung.",
        f"- Status identifikasi: {status.count('terpilih')} terpilih, "
        f"{status.count('perlu_konfirmasi')} perlu_konfirmasi (diukur dengan jenis teratas).",
    ]
    if waktu_mulai is not None:
        keluaran.append(f"- Server siap {angka(waktu_mulai, 0)} detik setelah dinyalakan (memuat model).")
    keluaran += [
        "",
        "| tahap (detik) | rata-rata | median | p95 | maksimum |",
        "|---|---|---|---|---|",
    ]
    keluaran += [f"| {nama} | " + " | ".join(ringkas(nilai)) + " |" for nama, nilai in baris]
    keluaran += [
        "",
        f"Alur lengkap {memenuhi} dari {len(total)} foto ({memenuhi / len(total):.0%}) selesai dalam "
        f"{angka(TARGET_DETIK, 0)} detik; rata-ratanya {angka(np.mean(total))} detik "
        f"({'memenuhi' if np.mean(total) <= TARGET_DETIK else 'tidak memenuhi'} target rata-rata).",
        "",
        "Waktu jaringan HP ke server tidak termasuk. " + keterangan_rag,
    ]
    teks = "\n".join(keluaran) + "\n"
    print("\n" + teks)
    if argumen.keluaran:
        argumen.keluaran.write_text(teks, encoding="utf-8")
        print(f"Disimpan di {argumen.keluaran}")


@contextmanager
def _server_luar(url: str):
    yield url.rstrip("/"), None


if __name__ == "__main__":
    main()
