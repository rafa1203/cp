"""Pengujian pembanding OpenCLIP dengan MobileNetV2 (Rancangan Bagian 8, Keputusan 3).

Kedua model dinilai pada potongan objek foto TACO dunia nyata (potongan/uji hasil
scripts/siapkan_taco.py), yang tidak ada di data latih keduanya. MobileNetV2
hanya mengenal 12 kelas, jadi perbandingannya dibuat pada dua tingkat yang bisa
dicapai keduanya:

- kelas 12 benar: label MobileNetV2 termasuk label 12 jenis yang benar menurut
  data/pemetaan_label_12.csv. Untuk pengenal 58 jenis, jenis tebakannya dianggap
  benar jika berbagi label 12 dengan jenis yang benar. Hanya potongan yang jenisnya
  tercakup pemetaan 12 label yang dihitung.
- tujuan benar: jenis lokasi setor dari tebakan sama dengan jenis lokasi jenis yang
  benar. MobileNetV2 memakai tujuan bawaan label 12 (Tabel 4.3), sama dengan
  GET /rekomendasi jika klien hanya mengirim label 12.

Model yang dipakai sama dengan server (backend/models): best.pt, OpenCLIP int8 dari
OPENCLIP_VARIAN, gabungannya dengan BOBOT_BEST_PT, dan mobilenetv2_12.onnx.
Peluang 58 jenis diambil dari <folder_TACO>/cache_server jika sudah ada (dibuat
scripts/uji_penyaringan_kandidat.py).

Pemakaian dari folder backend/:

    python scripts/banding_mobilenet_openclip.py <folder_TACO> [--keluaran hasil.md]
"""

import argparse
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from app.config import ambil_pengaturan  # noqa: E402
from app.schemas.umum import Label12  # noqa: E402
from app.services import mobilenet, openclip, yolo_jenis  # noqa: E402
from app.services.taksonomi import (  # noqa: E402
    TUJUAN_BAWAAN_LABEL_12,
    ambil_jenis,
    ambil_pemetaan_label_12,
)
from uji_penyaringan_kandidat import (  # noqa: E402
    koma,
    kumpulkan_potongan,
    peluang_penuh,
    persen,
    tabel,
)

JUMLAH_UKUR_WAKTU = 50


def baca_argumen() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("taco", type=Path, help="folder TACO hasil siapkan_taco.py")
    parser.add_argument("--keluaran", type=Path, help="simpan tabel hasil ke berkas Markdown")
    return parser.parse_args()


def peluang_mobilenet(model: mobilenet.PengklasifikasiMobileNet, foto: list[Path]) -> np.ndarray:
    hasil = np.zeros((len(foto), len(mobilenet.URUTAN_LABEL)))
    posisi = {label: i for i, label in enumerate(mobilenet.URUTAN_LABEL)}
    for i, f in enumerate(foto):
        with Image.open(f) as gambar:
            for label, p in model.klasifikasi(gambar.convert("RGB"), jumlah=len(posisi)):
                hasil[i, posisi[label]] = p
    return hasil


def waktu_rata(kenali, foto: list[Path]) -> float:
    """Detik per potongan, dari JUMLAH_UKUR_WAKTU potongan pertama (setelah satu pemanasan)."""
    sampel = [Image.open(f).convert("RGB") for f in foto[:JUMLAH_UKUR_WAKTU]]
    kenali(sampel[0])
    mulai = time.perf_counter()
    for gambar in sampel:
        kenali(gambar)
    return (time.perf_counter() - mulai) / len(sampel)


def main() -> None:
    argumen = baca_argumen()
    folder_taco = argumen.taco.resolve()
    pengaturan = ambil_pengaturan()
    semua_jenis = ambil_jenis()
    kode_semua = list(semua_jenis)
    posisi = {k: i for i, k in enumerate(kode_semua)}
    tujuan_jenis = {k: tuple(sorted(j.jenis_lokasi)) for k, j in semua_jenis.items()}

    # Label 12 untuk setiap kode jenis (satu jenis bisa punya beberapa label, misal kaca).
    label_kode: dict[str, set[Label12]] = {k: set() for k in kode_semua}
    for label, daftar_kode in ambil_pemetaan_label_12().items():
        for kode in daftar_kode:
            label_kode[kode].add(label)

    foto, kode_benar, asal = kumpulkan_potongan(folder_taco)
    n = len(foto)
    print(f"{n} potongan uji, {len(set(kode_benar))} jenis")

    best = yolo_jenis.muat_pengenal(pengaturan.direktori_model)
    clip = openclip.muat_pengenal(pengaturan.direktori_model)
    mnet = mobilenet.muat_pengklasifikasi(pengaturan.direktori_model, pengaturan.mobilenet_praproses)
    if best is None or clip is None or mnet is None:
        raise SystemExit("best.pt, model OpenCLIP, dan mobilenetv2_12.onnx harus ada di backend/models.")

    cache = folder_taco / "cache_server"
    jumlah = len(kode_semua)
    p_best, _ = peluang_penuh("bestpt", lambda g: best.kenali(g, None, jumlah), foto, posisi, cache)
    p_clip, _ = peluang_penuh(
        f"openclip_{pengaturan.openclip_varian}",
        lambda g: clip.kenali(g, None, jumlah),
        foto,
        posisi,
        cache,
    )
    w = pengaturan.bobot_best_pt
    p_mnet = peluang_mobilenet(mnet, foto)
    ambang = pengaturan.ambang_openclip

    tercakup = np.array([bool(label_kode[k]) for k in kode_benar])
    baris: list[list[str]] = []

    def nilai_58(nama: str, p: np.ndarray) -> None:
        pred = [kode_semua[i] for i in p.argmax(axis=1)]
        yakin = p.max(axis=1) >= ambang
        jenis_benar = np.array([a == b for a, b in zip(pred, kode_benar)])
        kelas12 = np.array([bool(label_kode[a] & label_kode[b]) for a, b in zip(pred, kode_benar)])
        tujuan = np.array([tujuan_jenis[a] == tujuan_jenis[b] for a, b in zip(pred, kode_benar)])
        baris.append([
            nama,
            persen(jenis_benar.mean()),
            persen(kelas12[tercakup].mean()),
            persen(tujuan.mean()),
            persen((yakin & ~tujuan).mean()),
        ])

    nilai_58("best.pt (58 jenis)", p_best)
    nilai_58(f"OpenCLIP {pengaturan.openclip_varian} (58 jenis)", p_clip)
    nilai_58(f"Gabungan {koma(round(w, 2))} best.pt + {koma(round(1 - w, 2))} OpenCLIP (server)", w * p_best + (1 - w) * p_clip)

    label_mnet = [mobilenet.URUTAN_LABEL[i] for i in p_mnet.argmax(axis=1)]
    yakin_mnet = p_mnet.max(axis=1) >= ambang
    kelas12_mnet = np.array([lab in label_kode[k] for lab, k in zip(label_mnet, kode_benar)])
    tujuan_mnet = np.array([
        tuple(sorted(TUJUAN_BAWAAN_LABEL_12[lab].jenis_lokasi)) == tujuan_jenis[k]
        for lab, k in zip(label_mnet, kode_benar)
    ])
    baris.append([
        "MobileNetV2 (12 kelas)",
        "–",
        persen(kelas12_mnet[tercakup].mean()),
        persen(tujuan_mnet.mean()),
        persen((yakin_mnet & ~tujuan_mnet).mean()),
    ])

    detik_clip = waktu_rata(lambda g: clip.kenali(g, None, 3), foto)
    detik_mnet = waktu_rata(lambda g: mnet.klasifikasi(g), foto)

    # Kategori TACO tempat MobileNetV2 paling sering salah tujuan, beserta tebakannya.
    salah_per_kategori: dict[str, Counter] = {}
    for a, lab, benar in zip(asal, label_mnet, tujuan_mnet):
        if not benar:
            salah_per_kategori.setdefault(a, Counter())[lab.value] += 1
    total_kategori = Counter(asal)
    terburuk = sorted(salah_per_kategori.items(), key=lambda x: -sum(x[1].values()))[:6]

    keluaran = [
        "# OpenCLIP dibanding MobileNetV2 pada potongan foto TACO",
        "",
        f"{n} potongan objek uji TACO, {len(set(kode_benar))} jenis; "
        f"{int(tercakup.sum())} di antaranya berjenis yang tercakup pemetaan 12 label. "
        f"Ambang yakin {koma(ambang)}.",
        "",
        tabel(
            ["Model", "Jenis 58 benar", "Kelas 12 benar", "Tujuan setor benar", "Yakin tetapi tujuan salah"],
            baris,
        ),
        "",
        f"Waktu per potongan di CPU laptop ({JUMLAH_UKUR_WAKTU} potongan): OpenCLIP int8 "
        f"{koma(round(detik_clip, 3))} detik, MobileNetV2 {koma(round(detik_mnet, 3))} detik.",
        "",
        "Sebaran tebakan MobileNetV2: "
        + ", ".join(f"{lab} {c}" for lab, c in Counter(x.value for x in label_mnet).most_common()),
        "",
        "Kategori TACO dengan kesalahan tujuan MobileNetV2 terbanyak:",
        "",
    ]
    for kategori, salah in terburuk:
        rincian = ", ".join(f"{lab} {c}" for lab, c in salah.most_common(3))
        keluaran.append(
            f"- {kategori}: {sum(salah.values())} dari {total_kategori[kategori]} salah (terbaca {rincian})"
        )
    teks = "\n".join(keluaran) + "\n"
    print(teks)
    if argumen.keluaran:
        argumen.keluaran.write_text(teks, encoding="utf-8")


if __name__ == "__main__":
    main()
