"""Pengujian gabungan: pengaruh penyaringan kandidat dari kelas YOLO (Rancangan Bagian 8).

Bagian pertama memakai kelas YOLO simulasi dari kategori anotasi TACO, seolah-olah
YOLO selalu menebak bahan objek dengan benar dan yakin. Hasilnya adalah batas atas
manfaat penyaringan, sekaligus pemeriksaan cakupan data/pemetaan_yolo.csv: jika
jenis yang benar tidak ada di kandidat kelas bahannya, penyaringan pasti membuat
tebakan salah.

Dengan --yolo, ditambahkan bagian kedua yang memakai kelas dan confidence dari
detektor YOLO SmartWaste asli. Detektor dijalankan pada foto utuh (dikecilkan
seperti aplikasi), lalu kotaknya dicocokkan dengan anotasi objek (IoU 0,5, lihat
scripts/evaluasi_detektor.py). Hanya objek yang tertangkap kotak yang dinilai.
Potongannya tetap potongan anotasi, bukan potongan kotak YOLO, agar peluang
pengenal bisa diambil dari cache.

Model yang dipakai sama dengan server: best.pt dan OpenCLIP int8 di
backend/models (varian dari OPENCLIP_VARIAN), dengan bobot BOBOT_BEST_PT.
Berbeda dengan scripts/evaluasi_pengenal.py yang memakai OpenCLIP PyTorch fp32.

Pemakaian dari folder backend/:

    python scripts/uji_penyaringan_kandidat.py <folder_TACO> [--yolo models/yolo_smartwaste.onnx]
        [--keluaran hasil.md]

<folder_TACO> adalah hasil scripts/siapkan_taco.py (annotations.json dan
potongan/uji). Peluang tiap model disimpan di <folder_TACO>/cache_server agar
pengujian ulang tidak menghitung ulang; hapus folder itu setelah model berganti.
"""

import argparse
import hashlib
import json
import sys
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))  # evaluasi_detektor

from app.config import ambil_pengaturan  # noqa: E402
from app.schemas.umum import KelasYolo  # noqa: E402
from app.services import openclip, yolo_jenis  # noqa: E402
from app.services.taksonomi import (  # noqa: E402
    ambil_jenis,
    kandidat_perlu_dibatasi,
    kandidat_yolo,
)
from app.services.yolo import DetektorYolo, muat_berkas_detektor  # noqa: E402
from evaluasi_detektor import buka_seperti_aplikasi, deteksi_foto, muat_foto_uji  # noqa: E402

# Kelas SmartWaste yang paling mungkin untuk setiap kategori TACO di siapkan_taco.py.
# Sepatu dan puntung rokok tidak punya kelas bahan, jadi masuk residu (tanpa penyaringan).
# Baterai tidak punya kelas elektronik, jadi dianggap logam (Rancangan Bagian 4.1).
KELAS_BAHAN: dict[str, KelasYolo] = {
    "Battery": KelasYolo.logam,
    "Clear plastic bottle": KelasYolo.plastik,
    "Glass bottle": KelasYolo.kaca,
    "Food Can": KelasYolo.logam,
    "Aerosol": KelasYolo.logam,
    "Drink can": KelasYolo.logam,
    "Other carton": KelasYolo.kertas_kardus,
    "Drink carton": KelasYolo.kertas_kardus,
    "Corrugated carton": KelasYolo.kertas_kardus,
    "Disposable plastic cup": KelasYolo.plastik,
    "Foam cup": KelasYolo.plastik,
    "Glass jar": KelasYolo.kaca,
    "Magazine paper": KelasYolo.kertas_kardus,
    "Tissues": KelasYolo.kertas_kardus,
    "Normal paper": KelasYolo.kertas_kardus,
    "Single-use carrier bag": KelasYolo.plastik,
    "Crisp packet": KelasYolo.plastik,
    "Tupperware": KelasYolo.plastik,
    "Foam food container": KelasYolo.plastik,
    "Plastic utensils": KelasYolo.plastik,
    "Scrap metal": KelasYolo.logam,
    "Shoe": KelasYolo.residu,
    "Plastic straw": KelasYolo.plastik,
    "Styrofoam piece": KelasYolo.plastik,
    "Cigarette": KelasYolo.residu,
    "Food waste": KelasYolo.organik,
}

KOLOM = ["top1", "top1/jenis", "top3", "tujuan", "otomatis", "tepat_otom", "salah_yakin", "tujuan_salah_yakin"]
KETERANGAN_KOLOM = {
    "top1": "jenis teratas benar",
    "top1/jenis": "rata-rata top1 per jenis (jenis langka berbobot sama)",
    "top3": "jenis benar ada di tiga saran",
    "tujuan": "jenis lokasi tujuan dari jenis teratas sama dengan tujuan jenis benar",
    "otomatis": "peluang teratas >= ambang, sehingga terpilih tanpa konfirmasi",
    "tepat_otom": "ketepatan di antara yang terpilih otomatis",
    "salah_yakin": "terpilih otomatis tetapi jenisnya salah (porsi dari semua foto)",
    "tujuan_salah_yakin": "terpilih otomatis dan tujuan setornya salah; kesalahan yang paling merugikan",
}


def baca_argumen() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("taco", type=Path, help="folder TACO hasil siapkan_taco.py")
    parser.add_argument("--yolo", type=Path, help="berkas ONNX YOLO SmartWaste untuk kelas YOLO asli")
    parser.add_argument("--keluaran", type=Path, help="simpan tabel hasil ke berkas Markdown")
    return parser.parse_args()


def kumpulkan_potongan(folder_taco: Path) -> tuple[list[Path], list[str], list[str]]:
    """Path potongan uji, kode jenis benar, dan kategori TACO aslinya."""
    anotasi = json.loads((folder_taco / "annotations.json").read_text(encoding="utf-8"))
    nama_kategori = {k["id"]: k["name"] for k in anotasi["categories"]}
    kategori = {a["id"]: nama_kategori[a["category_id"]] for a in anotasi["annotations"]}
    foto, kode, asal = [], [], []
    for sub in sorted(p for p in (folder_taco / "potongan" / "uji").iterdir() if p.is_dir()):
        for f in sorted(sub.glob("taco_*.jpg")):
            foto.append(f)
            kode.append(sub.name)
            asal.append(kategori[int(f.stem.removeprefix("taco_"))])
    tanpa_kelas = sorted(set(asal) - set(KELAS_BAHAN))
    if tanpa_kelas:
        raise SystemExit(f"Kategori TACO tanpa kelas bahan: {', '.join(tanpa_kelas)}")
    return foto, kode, asal


def peluang_penuh(
    nama: str,
    kenali: Callable[[Image.Image], list[tuple[str, float]]],
    foto: list[Path],
    posisi: dict[str, int],
    cache: Path,
) -> tuple[np.ndarray, float | None]:
    """Matriks peluang 58 jenis per foto, beserta latensi rata-rata (None jika dari cache)."""
    kunci = hashlib.md5("\n".join(str(f) for f in foto).encode()).hexdigest()[:8]
    path = cache / f"{nama}_{len(foto)}_{kunci}.npz"
    if path.exists():
        with np.load(path) as data:
            return data["p"], None
    hasil = np.zeros((len(foto), len(posisi)), dtype=np.float64)
    mulai = time.perf_counter()
    for i, f in enumerate(foto):
        with Image.open(f) as gambar:
            for kode, p in kenali(gambar.convert("RGB")):
                hasil[i, posisi[kode]] = p
        if (i + 1) % 100 == 0:
            print(f"  {nama}: {i + 1}/{len(foto)}", flush=True)
    latensi = (time.perf_counter() - mulai) / len(foto)
    cache.mkdir(parents=True, exist_ok=True)
    np.savez(path, p=hasil)
    return hasil, latensi


def kelas_yolo_asli(
    folder_taco: Path, foto: list[Path], detektor: DetektorYolo, ambang_yolo: float
) -> list[tuple[KelasYolo, float] | None]:
    """Kelas dan confidence kotak YOLO yang menangkap setiap potongan uji.

    None jika objeknya tidak tertangkap kotak dengan confidence >= ambang_yolo.
    """
    indeks = {int(f.stem.removeprefix("taco_")): i for i, f in enumerate(foto)}
    hasil: list[tuple[KelasYolo, float] | None] = [None] * len(foto)
    for data_foto in muat_foto_uji(folder_taco, None):
        if not indeks.keys() & set(data_foto.id_anotasi):
            continue
        gambar = buka_seperti_aplikasi(data_foto)
        if gambar is None:
            continue
        deteksi = deteksi_foto(detektor, gambar, data_foto, ambang_yolo)
        for i, j in enumerate(deteksi.anotasi_cocok):
            if j >= 0 and data_foto.id_anotasi[j] in indeks:
                hasil[indeks[data_foto.id_anotasi[j]]] = (
                    deteksi.kelas[i],
                    float(deteksi.confidence[i]),
                )
    return hasil


def batasi(p: np.ndarray, topeng: np.ndarray) -> np.ndarray:
    """Normalisasi ulang peluang di antara kandidat, sama seperti kenali(kandidat=...)."""
    terbatas = p * topeng
    total = terbatas.sum(axis=1, keepdims=True)
    # Jika semua kandidat berpeluang nol, peluang dibagi rata seperti di yolo_jenis.
    rata = topeng / topeng.sum(axis=1, keepdims=True)
    return np.divide(terbatas, total, out=rata, where=total > 0)


def ukur(p: np.ndarray, label: np.ndarray, tujuan: list[tuple], ambang: float) -> dict[str, float]:
    urut = np.argsort(-p, axis=1, kind="stable")
    pred = urut[:, 0]
    maks = p.max(axis=1)
    benar = pred == label
    tujuan_benar = np.array([tujuan[a] == tujuan[b] for a, b in zip(pred, label)])
    otomatis = maks >= ambang
    return {
        "top1": benar.mean(),
        "top1/jenis": float(np.mean([benar[label == k].mean() for k in np.unique(label)])),
        "top3": float(np.mean([label[i] in urut[i, :3] for i in range(len(label))])),
        "tujuan": tujuan_benar.mean(),
        "otomatis": otomatis.mean(),
        "tepat_otom": benar[otomatis].mean() if otomatis.any() else float("nan"),
        "salah_yakin": (otomatis & ~benar).mean(),
        "tujuan_salah_yakin": (otomatis & ~tujuan_benar).mean(),
    }


def tabel(judul_kolom: list[str], baris: list[list[str]]) -> str:
    garis = ["| " + " | ".join(judul_kolom) + " |", "|" + "---|" * len(judul_kolom)]
    garis += ["| " + " | ".join(b) + " |" for b in baris]
    return "\n".join(garis)


def persen(x: float) -> str:
    return "–" if np.isnan(x) else f"{x:.1%}".replace(".", ",")


def koma(x: float) -> str:
    return f"{x:g}".replace(".", ",")


def main() -> None:
    argumen = baca_argumen()
    folder_taco = argumen.taco.resolve()
    pengaturan = ambil_pengaturan()
    semua_jenis = ambil_jenis()
    kode_semua = list(semua_jenis)
    posisi = {k: i for i, k in enumerate(kode_semua)}
    tujuan = [tuple(sorted(j.jenis_lokasi)) for j in semua_jenis.values()]

    foto, kode_benar, asal = kumpulkan_potongan(folder_taco)
    label = np.array([posisi[k] for k in kode_benar])
    kelas = [KELAS_BAHAN[a] for a in asal]
    print(f"{len(foto)} potongan uji, {len(set(kode_benar))} jenis")

    best = yolo_jenis.muat_pengenal(pengaturan.direktori_model)
    clip = openclip.muat_pengenal(pengaturan.direktori_model)
    if best is None or clip is None:
        raise SystemExit("best.pt dan model OpenCLIP harus ada di backend/models.")
    cache = folder_taco / "cache_server"
    jumlah = len(kode_semua)
    p_best, lat_best = peluang_penuh(
        "bestpt", lambda g: best.kenali(g, None, jumlah), foto, posisi, cache
    )
    p_clip, lat_clip = peluang_penuh(
        f"openclip_{pengaturan.openclip_varian}",
        lambda g: clip.kenali(g, None, jumlah),
        foto,
        posisi,
        cache,
    )

    # Topeng kandidat per foto: kelas residu berarti seluruh 58 jenis (Keputusan 2).
    topeng = np.ones((len(foto), jumlah))
    for i, k in enumerate(kelas):
        kandidat = kandidat_yolo(k)
        if kandidat is not None:
            topeng[i] = 0
            topeng[i, [posisi[c] for c in kandidat]] = 1
    dibatasi = topeng.sum(axis=1) < jumlah
    di_luar = np.array([topeng[i, label[i]] == 0 for i in range(len(foto))])

    w = pengaturan.bobot_best_pt
    konfigurasi = {
        "best.pt": (lambda m: batasi(p_best, m)),
        f"OpenCLIP {pengaturan.openclip_varian}": (lambda m: batasi(p_clip, m)),
        f"gabungan {w:.2f} best.pt + {1 - w:.2f} OpenCLIP (server)": (
            lambda m: w * batasi(p_best, m) + (1 - w) * batasi(p_clip, m)
        ),
    }
    ambang = pengaturan.ambang_openclip
    penuh = np.ones_like(topeng)

    keluaran = [
        "# Pengaruh penyaringan kandidat kelas YOLO",
        "",
        f"{len(foto)} potongan uji TACO, {len(set(kode_benar))} jenis. Kelas YOLO disimulasikan "
        "dari kategori TACO (bahan selalu benar, confidence 1,0). "
        f"{dibatasi.sum()} potongan ({dibatasi.mean():.0%}) kandidatnya dibatasi; "
        "sisanya berkelas residu sehingga mencari di seluruh 58 jenis. "
        f"Ambang terpilih otomatis {str(ambang).replace('.', ',')}.",
        "",
    ]
    baris = []
    for nama, fungsi in konfigurasi.items():
        for keterangan, m in (("tanpa penyaringan", penuh), ("dengan penyaringan", topeng)):
            hasil = ukur(fungsi(m), label, tujuan, ambang)
            baris.append([f"{nama}, {keterangan}"] + [persen(hasil[k]) for k in KOLOM])
    keluaran += [tabel(["pengaturan"] + KOLOM, baris), ""]
    keluaran += [f"- **{k}**: {v}" for k, v in KETERANGAN_KOLOM.items()]

    # Rincian per kelas bahan untuk konfigurasi server.
    fungsi_server = list(konfigurasi.values())[-1]
    tanpa = fungsi_server(penuh)
    dengan = fungsi_server(topeng)
    baris = []
    for k in KelasYolo:
        pilih = np.array([x is k for x in kelas])
        if not pilih.any():
            continue
        a = ukur(tanpa[pilih], label[pilih], tujuan, ambang)
        b = ukur(dengan[pilih], label[pilih], tujuan, ambang)
        baris.append(
            [k.value, str(pilih.sum())]
            + [persen(a["top1"]), persen(b["top1"]), persen(a["tujuan"]), persen(b["tujuan"])]
            + [persen(a["tujuan_salah_yakin"]), persen(b["tujuan_salah_yakin"]), str(di_luar[pilih].sum())]
        )
    keluaran += [
        "",
        "## Rincian per kelas bahan (pengenal server)",
        "",
        tabel(
            ["kelas", "n", "top1 tanpa", "top1 dengan", "tujuan tanpa", "tujuan dengan",
             "tujuan salah yakin tanpa", "tujuan salah yakin dengan", "jenis benar di luar kandidat"],
            baris,
        ),
    ]

    if di_luar.any():
        pasangan = sorted({(asal[i], kode_benar[i], kelas[i].value) for i in np.flatnonzero(di_luar)})
        keluaran += [
            "",
            "## Jenis benar yang tidak ada di kandidat kelas bahannya",
            "",
            "Penyaringan pasti salah untuk objek ini. Pertimbangkan menambahkannya ke "
            "data/pemetaan_yolo.csv.",
            "",
            tabel(["kategori TACO", "kode jenis", "kelas bahan", "jumlah potongan"],
                  [[a, k, c, str(sum(1 for i in np.flatnonzero(di_luar) if asal[i] == a))]
                   for a, k, c in pasangan]),
        ]

    if argumen.yolo:
        asli = kelas_yolo_asli(
            folder_taco, foto, muat_berkas_detektor(argumen.yolo), pengaturan.ambang_yolo
        )
        tertangkap = np.array([a is not None for a in asli])
        sel = np.flatnonzero(tertangkap)
        sama = np.mean([asli[i][0] is kelas[i] for i in sel])

        def topeng_asli(ambang_penyaringan: float) -> np.ndarray:
            t = np.ones((len(foto), jumlah))
            for i in sel:
                kelas_asli, confidence = asli[i]
                if kandidat_perlu_dibatasi(kelas_asli, confidence, ambang_penyaringan):
                    t[i] = 0
                    t[i, [posisi[c] for c in kandidat_yolo(kelas_asli)]] = 1
            return t

        pilihan = {"tanpa penyaringan": penuh, "kelas simulasi (bahan selalu benar)": topeng}
        for a in sorted({pengaturan.ambang_penyaringan_kandidat, 0.7, 0.8, 0.9}):
            pilihan[f"kelas YOLO asli, ambang penyaringan {koma(a)}"] = topeng_asli(a)
        baris = []
        for nama, m in pilihan.items():
            hasil = ukur(fungsi_server(m)[sel], label[sel], tujuan, ambang)
            dibatasi_sel = m[sel].sum(axis=1) < jumlah
            di_luar_sel = np.array([m[i, label[i]] == 0 for i in sel])
            baris.append(
                [nama, persen(dibatasi_sel.mean()), persen(di_luar_sel.mean())]
                + [persen(hasil[k]) for k in KOLOM]
            )
        keluaran += [
            "",
            "## Dengan kelas YOLO SmartWaste asli",
            "",
            f"Model {argumen.yolo.name}, ambang kotak {koma(pengaturan.ambang_yolo)} (AMBANG_YOLO). "
            f"{len(sel)} dari {len(foto)} potongan ({len(sel) / len(foto):.0%}) tertangkap kotak "
            "YOLO pada foto utuhnya; hanya potongan ini yang dinilai. Kelas bahan YOLO sama "
            f"dengan kelas simulasi pada {persen(sama)} potongan. Pengenal: gabungan server.",
            "",
            tabel(["kelas YOLO", "dibatasi", "jenis benar di luar kandidat"] + KOLOM, baris),
        ]

    tanpa_data = [k for k in kode_semua if k not in set(kode_benar)]
    keluaran += [
        "",
        f"## Jenis tanpa data uji ({len(tanpa_data)} dari {jumlah})",
        "",
        ", ".join(tanpa_data),
    ]
    if lat_best is not None or lat_clip is not None:
        keluaran += ["", "## Latensi pengenal per potongan (CPU, satu foto per panggilan)", ""]
        if lat_best is not None:
            keluaran.append(f"- best.pt: {lat_best * 1000:.0f} ms")
        if lat_clip is not None:
            keluaran.append(f"- OpenCLIP {pengaturan.openclip_varian} int8: {lat_clip * 1000:.0f} ms")

    teks = "\n".join(keluaran) + "\n"
    print("\n" + teks)
    if argumen.keluaran:
        argumen.keluaran.write_text(teks, encoding="utf-8")
        print(f"Disimpan di {argumen.keluaran}")


if __name__ == "__main__":
    main()
