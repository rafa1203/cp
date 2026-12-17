"""Evaluasi pengenal jenis (best.pt, OpenCLIP, dan gabungannya) pada potongan foto.

Butuh paket grup ekspor (open_clip). Pemakaian dari folder backend/:

    python scripts/evaluasi_pengenal.py . <folder_cache> <folder_uji> [<folder_uji2> ...]

Contoh folder uji: potongan/uji hasil scripts/siapkan_taco.py. Kandidat yang ingin
dilewati bisa disebut di variabel lingkungan LEWATI, misalnya LEWATI=L14.

Setiap folder uji berisi subfolder <KODE>/*.jpg. Peluang tiap model disimpan di
folder_cache agar evaluasi ulang tidak menghitung ulang.
"""

import importlib.util
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

backend = Path(sys.argv[1]).resolve()
cache = Path(sys.argv[2]).resolve()
folder_uji = [Path(p).resolve() for p in sys.argv[3:]]
sys.path.insert(0, str(backend))
cache.mkdir(parents=True, exist_ok=True)

from app.services import openclip, yolo_jenis  # noqa: E402
from app.services.taksonomi import ambil_jenis  # noqa: E402

spek = importlib.util.spec_from_file_location("ekspor", backend / "scripts" / "ekspor_openclip.py")
ekspor = importlib.util.module_from_spec(spek)
spek.loader.exec_module(ekspor)
import open_clip  # noqa: E402

torch.set_num_threads(max(1, torch.get_num_threads()))
semua_jenis = ambil_jenis()
KODE = list(semua_jenis)
POSISI = {k: i for i, k in enumerate(KODE)}
TUJUAN = [tuple(sorted(j.jenis_lokasi)) for j in semua_jenis.values()]

foto, label, asal = [], [], []
for folder in folder_uji:
    for sub in sorted(p for p in folder.iterdir() if p.is_dir()):
        for f in sorted(sub.glob("*.jpg")):
            foto.append(f)
            label.append(POSISI[sub.name])
            asal.append(folder.name)
label = np.array(label)
asal = np.array(asal)
print(f"{len(foto)} foto, {len(set(label))} jenis")
import hashlib
kunci_data = f"{len(foto)}_" + hashlib.md5(chr(10).join(str(f) for f in foto).encode()).hexdigest()[:8]


def buka(path: Path) -> Image.Image:
    return Image.open(path).convert("RGB")


def peluang_dari_pengenal(pengenal) -> np.ndarray:
    hasil = np.zeros((len(foto), len(KODE)), dtype=np.float32)
    for i, f in enumerate(foto):
        for kode, p in pengenal.kenali(buka(f), jumlah=len(KODE)):
            hasil[i, POSISI[kode]] = p
    return hasil


def peluang_clip_torch(arsitektur: str, bobot: str) -> tuple[np.ndarray, float]:
    model, _, _ = open_clip.create_model_and_transforms(arsitektur, pretrained=bobot)
    model.eval()
    tokenizer = open_clip.get_tokenizer(arsitektur)
    vektor, indeks, _ = ekspor.hitung_vektor_teks(model, tokenizer)
    skala = float(model.logit_scale.exp().item())
    embed = []
    with torch.no_grad():
        for mulai in range(0, len(foto), 16):
            batch = np.concatenate([openclip.praproses(buka(f)) for f in foto[mulai : mulai + 16]])
            e = model.encode_image(torch.from_numpy(batch)).numpy()
            embed.append(e / np.linalg.norm(e, axis=1, keepdims=True))
        # Latensi satu foto (seperti di server, tanpa batch).
        x = torch.from_numpy(openclip.praproses(buka(foto[0])))
        model.encode_image(x)
        mulai_waktu = time.perf_counter()
        for _ in range(3):
            model.encode_image(x)
        latensi = (time.perf_counter() - mulai_waktu) / 3
    kemiripan = np.concatenate(embed) @ vektor.T
    skor = np.full((len(foto), len(KODE)), -np.inf, dtype=np.float32)
    for j, posisi in enumerate(indeks):
        skor[:, posisi] = np.maximum(skor[:, posisi], kemiripan[:, j])
    logit = skala * skor
    logit -= logit.max(axis=1, keepdims=True)
    p = np.exp(logit)
    return p / p.sum(axis=1, keepdims=True), latensi


def ambil(nama: str, hitung) -> np.ndarray:
    path = cache / f"{nama}_{kunci_data}.npz"
    if path.exists():
        with np.load(path) as d:
            return d["p"]
    mulai = time.perf_counter()
    hasil = hitung()
    latensi = None
    if isinstance(hasil, tuple):
        hasil, latensi = hasil
    np.savez(path, p=hasil)
    print(f"  {nama}: selesai dalam {time.perf_counter() - mulai:.0f} s"
          + (f", latensi CPU fp32 {latensi * 1000:.0f} ms/foto" if latensi else ""), flush=True)
    return hasil


folder_model = backend / "models"
P = {}
P["best.pt"] = ambil("bestpt", lambda: peluang_dari_pengenal(yolo_jenis.muat_pengenal(folder_model)))
P["CLIP B32-400m terpasang"] = ambil("clip_terpasang", lambda: peluang_dari_pengenal(openclip.muat_pengenal(folder_model, "vitb32_laion400m")))
KANDIDAT = {
    "CLIP B32-400m quickgelu": ("ViT-B-32-quickgelu", "laion400m_e32"),
    "CLIP B32-laion2b": ("ViT-B-32", "laion2b_s34b_b79k"),
    "CLIP B16-datacomp": ("ViT-B-16", "datacomp_xl_s13b_b90k"),
    "CLIP L14-datacomp": ("ViT-L-14", "datacomp_xl_s13b_b90k"),
}
import os
lewati = [x for x in os.environ.get("LEWATI", "").split(",") if x]
for nama, (a, b) in KANDIDAT.items():
    if any(x in nama for x in lewati):
        continue
    P[nama] = ambil(nama.replace(" ", "_"), lambda a=a, b=b: peluang_clip_torch(a, b))


def ukur(p: np.ndarray, pilih: np.ndarray) -> dict[str, float]:
    p, y = p[pilih], label[pilih]
    urut = np.argsort(-p, axis=1)
    pred = urut[:, 0]
    maks = p.max(axis=1)
    benar = pred == y
    per_jenis = [benar[y == k].mean() for k in np.unique(y)]
    tujuan = np.array([TUJUAN[a] == TUJUAN[b] for a, b in zip(pred, y)])
    otomatis = maks >= 0.6
    return {
        "top1": benar.mean(),
        "top1/jenis": float(np.mean(per_jenis)),
        "top3": np.mean([y[i] in urut[i, :3] for i in range(len(y))]),
        "tujuan": tujuan.mean(),
        "otomatis": otomatis.mean(),
        "tepat_otom": benar[otomatis].mean() if otomatis.any() else float("nan"),
        "salah_yakin": (otomatis & ~benar).mean(),
    }


def cetak(judul: str, pilih: np.ndarray) -> None:
    print(f"\n=== {judul} ({pilih.sum()} foto, {len(np.unique(label[pilih]))} jenis) ===")
    kolom = ["top1", "top1/jenis", "top3", "tujuan", "otomatis", "tepat_otom", "salah_yakin"]
    print(f"{'pengaturan':44s}" + "".join(f"{k:>12s}" for k in kolom))
    baris = [(n, ukur(p, pilih)) for n, p in P.items()]
    for nama_clip in [n for n in P if n.startswith("CLIP")]:
        for w in (0.5, 0.33, 0.25):
            gab = w * P["best.pt"] + (1 - w) * P[nama_clip]
            baris.append((f"gabung {w:.2f} best.pt + {nama_clip[5:]}", ukur(gab, pilih)))
    for nama, m in baris:
        print(f"{nama:44s}" + "".join(f"{m[k]:12.1%}" for k in kolom))


for sumber in sorted(set(asal)):
    cetak(sumber, asal == sumber)
