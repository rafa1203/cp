"""Mengunduh foto TACO dan memotong objeknya ke folder kode jenis EcoDrop.

TACO (Trash Annotations in Context, github.com/pedropro/TACO) berisi foto sampah
di lingkungan nyata. Potongannya dipakai untuk mengukur akurasi pengenal jenis
pada foto di luar gaya studio (scripts/evaluasi_pengenal.py), dan bagian latih
bisa ditambahkan ke data latih best.pt.

Pemakaian (unduh dulu data/annotations.json dari repo TACO ke <folder_TACO>):

    python scripts/siapkan_taco.py <folder_TACO>

Hasil di <folder_TACO>:
- foto/<id>.jpg                 foto asli (resolusi penuh)
- potongan/uji/<KODE>/*.jpg     separuh foto, untuk mengukur akurasi
- potongan/latih/<KODE>/*.jpg   separuh lainnya, untuk tambahan data latih
- potongan/ringkasan.csv        jumlah potongan per kode dan bagian

Pembagian uji/latih per foto: semua objek dari satu foto masuk ke bagian yang sama.
"""

import csv
import hashlib
import json
import sys
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image, ImageOps

# Hanya kategori TACO yang padanannya jelas di 58 jenis EcoDrop.
PETA = {
    "Battery": "EK05",
    "Clear plastic bottle": "AN05",
    "Glass bottle": "AN16",
    "Food Can": "AN13",
    "Aerosol": "B306",
    "Drink can": "AN12",
    "Other carton": "AN04",
    "Drink carton": "AN18",
    "Corrugated carton": "AN01",
    "Disposable plastic cup": "AN06",
    "Foam cup": "RS05",
    "Glass jar": "AN17",
    "Magazine paper": "AN03",
    "Tissues": "RS04",
    "Normal paper": "AN02",
    "Single-use carrier bag": "AN10",
    "Crisp packet": "RS06",
    "Tupperware": "AN09",
    "Foam food container": "RS05",
    "Plastic utensils": "RS07",
    "Scrap metal": "AN14",
    "Shoe": "TK02",
    "Plastic straw": "RS07",
    "Styrofoam piece": "RS05",
    "Cigarette": "RS08",
    "Food waste": "OR01",
}
SISI_MINIMUM = 100  # piksel pada foto asli; objek lebih kecil dilewati
MARGIN = 0.1  # sama dengan margin potongan di backend
SISI_SIMPAN = 640

folder = Path(sys.argv[1]).resolve()
data = json.loads((folder / "annotations.json").read_text(encoding="utf-8"))
nama_kategori = {k["id"]: k["name"] for k in data["categories"]}
gambar = {g["id"]: g for g in data["images"]}

dipakai: dict[int, list[tuple[str, list[float], int]]] = {}
for a in data["annotations"]:
    kode = PETA.get(nama_kategori[a["category_id"]])
    x, y, w, h = a["bbox"]
    if kode and min(w, h) >= SISI_MINIMUM:
        dipakai.setdefault(a["image_id"], []).append((kode, a["bbox"], a["id"]))
print(f"{sum(len(v) for v in dipakai.values())} objek dari {len(dipakai)} foto akan dipakai")

folder_foto = folder / "foto"
folder_foto.mkdir(exist_ok=True)


def unduh(id_gambar: int) -> str | None:
    tujuan = folder_foto / f"{id_gambar}.jpg"
    if tujuan.exists() and tujuan.stat().st_size > 0:
        return None
    url = gambar[id_gambar]["flickr_url"]
    try:
        permintaan = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (pengunduh-dataset)"})
        with urllib.request.urlopen(permintaan, timeout=60) as respons:
            isi = respons.read()
        sementara = tujuan.with_suffix(".tmp")
        sementara.write_bytes(isi)
        sementara.replace(tujuan)
        return None
    except Exception as galat:  # noqa: BLE001 - satu foto gagal tidak menghentikan yang lain
        return f"{id_gambar}: {galat}"


with ThreadPoolExecutor(max_workers=8) as pelaksana:
    galat = [g for g in pelaksana.map(unduh, sorted(dipakai)) if g]
print(f"unduhan gagal: {len(galat)}", galat[:5])


def bagian(id_gambar: int) -> str:
    return "uji" if int(hashlib.sha1(str(id_gambar).encode()).hexdigest(), 16) % 2 == 0 else "latih"


hitung = Counter()
for id_gambar, objek in sorted(dipakai.items()):
    path = folder_foto / f"{id_gambar}.jpg"
    if not path.exists():
        continue
    try:
        foto = Image.open(path)
        foto.load()
    except OSError:
        continue
    # Koordinat anotasi TACO mengikuti ukuran foto asli tanpa rotasi EXIF.
    g = gambar[id_gambar]
    if foto.size != (g["width"], g["height"]):
        foto = ImageOps.exif_transpose(foto)
        if foto.size != (g["width"], g["height"]):
            continue
    foto = foto.convert("RGB")
    nama_bagian = bagian(id_gambar)
    for kode, (x, y, w, h), id_anotasi in objek:
        kiri = max(0, x - MARGIN * w)
        atas = max(0, y - MARGIN * h)
        kanan = min(foto.width, x + w + MARGIN * w)
        bawah = min(foto.height, y + h + MARGIN * h)
        potongan = foto.crop((round(kiri), round(atas), round(kanan), round(bawah)))
        potongan.thumbnail((SISI_SIMPAN, SISI_SIMPAN), Image.Resampling.LANCZOS)
        tujuan = folder / "potongan" / nama_bagian / kode / f"taco_{id_anotasi}.jpg"
        tujuan.parent.mkdir(parents=True, exist_ok=True)
        potongan.save(tujuan, quality=90)
        hitung[(kode, nama_bagian)] += 1

with (folder / "potongan" / "ringkasan.csv").open("w", newline="", encoding="utf-8") as berkas:
    tulis = csv.writer(berkas)
    tulis.writerow(["kode", "uji", "latih"])
    for kode in sorted({k for k, _ in hitung}):
        tulis.writerow([kode, hitung[(kode, "uji")], hitung[(kode, "latih")]])
        print(kode, "uji", hitung[(kode, "uji")], "latih", hitung[(kode, "latih")])
