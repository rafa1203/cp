"""Evaluasi detektor YOLO SmartWaste pada foto sampah dunia nyata dari TACO.

Di aplikasi gabungan, YOLO hanya melokalisasi objek (Keputusan 2): setiap kotak
dipotong, lalu jenisnya ditentukan pengenal jenis. Karena itu, yang terutama diukur
adalah apakah setiap objek sampah tertangkap kotak, tanpa melihat kelasnya (IoU 0,5).
Ketepatan kelas bahan diukur terpisah, hanya untuk kategori TACO yang bahannya jelas.

Foto dikecilkan dulu ke sisi terpanjang 1600 px, sama dengan aplikasi
(mobile/lib/ui/features/pindai/views/pindai_screen.dart). Setelah itu foto
dideteksi dengan kode server (app/services/yolo.py), jadi praproses, NMS, dan
pemetaan kotak sama dengan /deteksi.

Pemakaian dari folder backend/:

    python scripts/evaluasi_detektor.py <folder_TACO> models/yolo_smartwaste.onnx \
        [lain.onnx ...] [--nama YOLOv11n ...] [--ambang 0.42 ...] [--keluaran hasil.md]

<folder_TACO> adalah hasil scripts/siapkan_taco.py (annotations.json dan foto/).
Yang dipakai adalah foto yang sudah diunduh di foto/, yaitu foto TACO yang memuat
sedikitnya satu objek dengan padanan jenis EcoDrop. Semua anotasi di foto itu
menjadi kebenaran dasar, termasuk kategori yang tidak punya padanan. Jika bagian
latih TACO (potongan/latih) dipakai melatih model, tambahkan --hanya-uji agar
hanya foto bagian uji yang dinilai.

Catatan: cara anotasi TACO tidak selalu sama dengan data latih SmartWaste. Contohnya,
tumpukan sampah bisa dianotasi per objek di TACO tetapi satu kotak di data lain.
Jadi angka di sini menggambarkan kecocokan dengan foto dunia nyata, bukan kualitas
model pada datanya sendiri. Kualitas model pada datanya sendiri diukur di laporan
SmartWaste AI.
"""

import argparse
import hashlib
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.schemas.umum import KelasYolo  # noqa: E402
from app.services.yolo import DetektorYolo, muat_berkas_detektor  # noqa: E402

SISI_MAKS_APLIKASI = 1600
AMBANG_IOU = 0.5
AMBANG_TERENDAH = 0.01  # deteksi dikumpulkan dari sini agar AP dan kurva F1 bisa dihitung
SISI_OBJEK_BESAR = 100  # piksel pada foto asli; sama dengan batas potongan di siapkan_taco.py

# Kategori TACO yang kelas bahannya jelas. Kategori yang bisa masuk lebih dari satu
# kelas tidak dihitung, misalnya aerosol, karton minuman, styrofoam, plastik
# kemasan, tisu, rokok, dan baterai.
_KELAS_JELAS: dict[KelasYolo, list[str]] = {
    KelasYolo.plastik: [
        "Clear plastic bottle",
        "Other plastic bottle",
        "Disposable plastic cup",
        "Single-use carrier bag",
        "Garbage bag",
        "Disposable food container",
        "Tupperware",
        "Spread tub",
        "Other plastic container",
        "Plastic lid",
        "Plastic bottle cap",
        "Plastic utensils",
        "Plastic straw",
    ],
    KelasYolo.kertas_kardus: [
        "Corrugated carton",
        "Other carton",
        "Meal carton",
        "Pizza box",
        "Egg carton",
        "Toilet tube",
        "Normal paper",
        "Magazine paper",
        "Wrapping paper",
        "Paper bag",
    ],
    KelasYolo.logam: [
        "Drink can",
        "Food Can",
        "Scrap metal",
        "Metal bottle cap",
        "Metal lid",
        "Pop tab",
        "Aluminium foil",
    ],
    KelasYolo.kaca: ["Glass bottle", "Glass jar", "Glass cup", "Broken glass"],
    KelasYolo.organik: ["Food waste"],
}
KELAS_JELAS = {nama: kelas for kelas, daftar in _KELAS_JELAS.items() for nama in daftar}


@dataclass
class FotoUji:
    path: Path
    ukuran_anotasi: tuple[int, int]  # lebar dan tinggi foto asli menurut anotasi
    kotak: np.ndarray  # (n, 4) x1, y1, x2, y2 dalam koordinat foto 1600 px
    besar: np.ndarray  # (n,) objek dengan sisi pendek >= SISI_OBJEK_BESAR pada foto asli
    kategori: list[str]
    id_anotasi: list[int]


@dataclass
class HasilFoto:
    """Deteksi satu foto, sudah dicocokkan dengan anotasi secara berurutan dari confidence tertinggi."""

    confidence: np.ndarray
    kelas: list[KelasYolo]
    anotasi_cocok: np.ndarray  # indeks anotasi yang dicocokkan, -1 jika tidak cocok
    ganda: np.ndarray  # tidak cocok karena objeknya sudah tertangkap kotak lain
    latensi: float


@dataclass
class HasilModel:
    nama: str
    foto: list[HasilFoto] = field(default_factory=list)


def baca_argumen() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("taco", type=Path, help="folder TACO hasil siapkan_taco.py")
    parser.add_argument("model", type=Path, nargs="+", help="berkas ONNX YOLO SmartWaste")
    parser.add_argument("--nama", nargs="+", help="nama tiap model di tabel (bawaan: nama folder)")
    parser.add_argument(
        "--ambang",
        type=float,
        nargs="+",
        help="ambang confidence tiap model, misalnya ambang F1 maksimum data validasinya",
    )
    parser.add_argument("--batas-foto", type=int, help="hanya N foto pertama (untuk uji cepat)")
    parser.add_argument(
        "--hanya-uji",
        action="store_true",
        help="hanya foto bagian uji siapkan_taco.py, jika bagian latih dipakai melatih model",
    )
    parser.add_argument("--keluaran", type=Path, help="simpan tabel hasil ke berkas Markdown")
    return parser.parse_args()


def bagian_uji(id_gambar: int) -> bool:
    """Pembagian uji/latih per foto, sama dengan bagian() di siapkan_taco.py."""
    return int(hashlib.sha1(str(id_gambar).encode()).hexdigest(), 16) % 2 == 0


def muat_foto_uji(folder_taco: Path, batas: int | None, hanya_uji: bool = False) -> list[FotoUji]:
    data = json.loads((folder_taco / "annotations.json").read_text(encoding="utf-8"))
    nama_kategori = {k["id"]: k["name"] for k in data["categories"]}
    info = {g["id"]: g for g in data["images"]}
    anotasi: dict[int, list[dict]] = {}
    for a in data["annotations"]:
        anotasi.setdefault(a["image_id"], []).append(a)
    hasil = []
    for path in sorted((folder_taco / "foto").glob("*.jpg"), key=lambda p: int(p.stem)):
        id_gambar = int(path.stem)
        if id_gambar not in anotasi or (hanya_uji and not bagian_uji(id_gambar)):
            continue
        g = info[id_gambar]
        daftar = anotasi[id_gambar]
        # Skala sama dengan thumbnail() di buka_seperti_aplikasi.
        skala = min(SISI_MAKS_APLIKASI / max(g["width"], g["height"]), 1.0)
        kotak = np.array(
            [[x, y, x + w, y + h] for x, y, w, h in (a["bbox"] for a in daftar)], dtype=np.float64
        )
        hasil.append(
            FotoUji(
                path=path,
                ukuran_anotasi=(g["width"], g["height"]),
                kotak=kotak * skala,
                besar=np.array([min(a["bbox"][2:]) >= SISI_OBJEK_BESAR for a in daftar]),
                kategori=[nama_kategori[a["category_id"]] for a in daftar],
                id_anotasi=[a["id"] for a in daftar],
            )
        )
        if batas and len(hasil) >= batas:
            break
    return hasil


def buka_seperti_aplikasi(foto: FotoUji) -> Image.Image | None:
    """Foto dalam orientasi anotasi TACO, dikecilkan ke sisi terpanjang 1600 px.

    Sama dengan siapkan_taco.py: anotasi TACO mengikuti ukuran foto tanpa rotasi
    EXIF, kecuali jika ukurannya baru cocok setelah rotasi. None jika tetap tidak cocok.
    """
    gambar = Image.open(foto.path)
    gambar.load()
    if gambar.size != foto.ukuran_anotasi:
        gambar = ImageOps.exif_transpose(gambar)
        if gambar.size != foto.ukuran_anotasi:
            return None
    gambar = gambar.convert("RGB")
    gambar.thumbnail((SISI_MAKS_APLIKASI, SISI_MAKS_APLIKASI), Image.Resampling.LANCZOS)
    return gambar


def iou_matriks(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    irisan = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    luas_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    luas_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return irisan / (luas_a[:, None] + luas_b[None, :] - irisan + 1e-9)


def cocokkan(kotak_deteksi: np.ndarray, kotak_anotasi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pencocokan rakus seperti COCO, tanpa melihat kelas; deteksi sudah urut confidence."""
    cocok = np.full(len(kotak_deteksi), -1)
    ganda = np.zeros(len(kotak_deteksi), dtype=bool)
    if len(kotak_deteksi) == 0 or len(kotak_anotasi) == 0:
        return cocok, ganda
    iou = iou_matriks(kotak_deteksi, kotak_anotasi)
    terpakai = np.zeros(len(kotak_anotasi), dtype=bool)
    for i in range(len(kotak_deteksi)):
        kandidat = np.where(~terpakai, iou[i], -1.0)
        j = int(kandidat.argmax())
        if kandidat[j] >= AMBANG_IOU:
            cocok[i] = j
            terpakai[j] = True
        elif iou[i].max() >= AMBANG_IOU:
            ganda[i] = True
    return cocok, ganda


def deteksi_foto(
    detektor: DetektorYolo, gambar: Image.Image, foto: FotoUji, ambang: float = AMBANG_TERENDAH
) -> HasilFoto:
    mulai = time.perf_counter()
    objek = detektor.deteksi(gambar, ambang)
    latensi = time.perf_counter() - mulai
    objek.sort(key=lambda o: -o.confidence)
    kotak = np.array([[o.kotak.x1, o.kotak.y1, o.kotak.x2, o.kotak.y2] for o in objek]).reshape(-1, 4)
    cocok, ganda = cocokkan(kotak, foto.kotak)
    return HasilFoto(
        confidence=np.array([o.confidence for o in objek]),
        kelas=[o.kelas_yolo for o in objek],
        anotasi_cocok=cocok,
        ganda=ganda,
        latensi=latensi,
    )


def average_precision(hasil: HasilModel, jumlah_anotasi: int) -> float:
    """AP@0,5 tanpa kelas, interpolasi 101 titik seperti COCO."""
    conf = np.concatenate([f.confidence for f in hasil.foto])
    benar = np.concatenate([f.anotasi_cocok >= 0 for f in hasil.foto])
    urut = np.argsort(-conf, kind="stable")
    tp = np.cumsum(benar[urut])
    presisi = tp / np.arange(1, len(tp) + 1)
    recall = tp / jumlah_anotasi
    # Presisi dibuat menurun monoton dari belakang.
    presisi = np.maximum.accumulate(presisi[::-1])[::-1]
    titik = np.linspace(0, 1, 101)
    indeks = np.searchsorted(recall, titik, side="left")
    return float(np.mean([presisi[i] if i < len(presisi) else 0.0 for i in indeks]))


def ukur_pada_ambang(hasil: HasilModel, data: list[FotoUji], ambang: float) -> dict[str, float]:
    tp = fp = ganda = tanpa_kotak = 0
    tertangkap = tertangkap_besar = jumlah_besar = 0
    kelas_benar = kelas_dinilai = 0
    jumlah_anotasi = sum(len(f.kotak) for f in data)
    for foto, h in zip(data, hasil.foto, strict=True):
        dipakai = h.confidence >= ambang
        cocok = h.anotasi_cocok[dipakai]
        tp += int((cocok >= 0).sum())
        fp += int((cocok < 0).sum())
        ganda += int(h.ganda[dipakai].sum())
        tanpa_kotak += int(not dipakai.any())
        tertangkap_ini = set(int(j) for j in cocok if j >= 0)
        tertangkap += len(tertangkap_ini)
        jumlah_besar += int(foto.besar.sum())
        tertangkap_besar += sum(1 for j in tertangkap_ini if foto.besar[j])
        for i in np.where(dipakai & (h.anotasi_cocok >= 0))[0]:
            kelas_benar_foto = KELAS_JELAS.get(foto.kategori[h.anotasi_cocok[i]])
            if kelas_benar_foto is not None:
                kelas_dinilai += 1
                kelas_benar += int(h.kelas[i] == kelas_benar_foto)
    presisi = tp / max(tp + fp, 1)
    recall = tertangkap / jumlah_anotasi
    return {
        "ambang": ambang,
        "presisi": presisi,
        "recall": recall,
        "f1": 2 * presisi * recall / max(presisi + recall, 1e-9),
        "recall_besar": tertangkap_besar / max(jumlah_besar, 1),
        "ganda": ganda / max(tp + fp, 1),
        "tanpa_kotak": tanpa_kotak / len(data),
        "kotak_per_foto": (tp + fp) / len(data),
        "kelas_bahan": kelas_benar / max(kelas_dinilai, 1),
        "kelas_dinilai": kelas_dinilai,
    }


def ambang_f1_maks(hasil: HasilModel, data: list[FotoUji]) -> float:
    ambang = np.round(np.arange(0.05, 0.91, 0.01), 2)
    f1 = [ukur_pada_ambang(hasil, data, float(a))["f1"] for a in ambang]
    return float(ambang[int(np.argmax(f1))])


def persen(x: float) -> str:
    return f"{x:.1%}".replace(".", ",")


def koma(x: float, digit: int = 2) -> str:
    return f"{x:.{digit}f}".replace(".", ",")


def tabel(judul: list[str], baris: list[list[str]]) -> str:
    garis = ["| " + " | ".join(judul) + " |", "|" + "---|" * len(judul)]
    return "\n".join(garis + ["| " + " | ".join(b) + " |" for b in baris])


def main() -> None:
    argumen = baca_argumen()
    nama = argumen.nama or [p.parent.name if p.stem == "best" else p.stem for p in argumen.model]
    if len(nama) != len(argumen.model):
        raise SystemExit("Jumlah --nama harus sama dengan jumlah model.")
    if argumen.ambang and len(argumen.ambang) != len(argumen.model):
        raise SystemExit("Jumlah --ambang harus sama dengan jumlah model.")

    data = muat_foto_uji(argumen.taco.resolve(), argumen.batas_foto, argumen.hanya_uji)
    detektor = [muat_berkas_detektor(p) for p in argumen.model]
    hasil = [HasilModel(n) for n in nama]
    jumlah_anotasi = sum(len(f.kotak) for f in data)
    print(
        f"{len(data)} foto, {jumlah_anotasi} objek "
        f"({sum(int(f.besar.sum()) for f in data)} bersisi >= {SISI_OBJEK_BESAR} px)"
    )

    lewati = 0
    for nomor, foto in enumerate(data, start=1):
        gambar = buka_seperti_aplikasi(foto)
        if gambar is None:
            lewati += 1
            continue
        for d, h in zip(detektor, hasil, strict=True):
            h.foto.append(deteksi_foto(d, gambar, foto))
        if nomor % 100 == 0:
            print(f"  {nomor}/{len(data)}", flush=True)
    if lewati:
        raise SystemExit(f"{lewati} foto ukurannya tidak cocok dengan anotasi.")

    baris_utama, baris_ambang = [], []
    for i, h in enumerate(hasil):
        latensi = np.array([f.latensi for f in h.foto]) * 1000
        ap = average_precision(h, jumlah_anotasi)
        terbaik = ambang_f1_maks(h, data)
        daftar_ambang = [0.25, terbaik]
        if argumen.ambang:
            daftar_ambang.insert(1, argumen.ambang[i])
        baris_utama.append(
            [
                h.nama,
                koma(ap, 3),
                koma(terbaik),
                f"{np.mean(latensi):.0f}",
                f"{np.percentile(latensi, 95):.0f}",
            ]
        )
        for a in dict.fromkeys(daftar_ambang):
            m = ukur_pada_ambang(h, data, a)
            sumber = (
                "F1 maks. TACO"
                if a == terbaik
                else "bawaan server"
                if a == 0.25
                else "F1 maks. validasi"
            )
            baris_ambang.append(
                [
                    h.nama,
                    f"{koma(a)} ({sumber})",
                    persen(m["presisi"]),
                    persen(m["recall"]),
                    persen(m["recall_besar"]),
                    koma(m["f1"], 3),
                    persen(m["ganda"]),
                    persen(m["tanpa_kotak"]),
                    koma(m["kotak_per_foto"], 1),
                    f"{persen(m['kelas_bahan'])} ({m['kelas_dinilai']})",
                ]
            )

    teks = "\n\n".join(
        [
            f"{len(data)} foto TACO dikecilkan ke {SISI_MAKS_APLIKASI} px, {jumlah_anotasi} objek "
            f"beranotasi. Pencocokan tanpa kelas pada IoU {koma(AMBANG_IOU, 1)}.",
            tabel(
                ["Model", "AP@0,5 tanpa kelas", "Ambang F1 maks.", "Latensi rata-rata (ms)", "Latensi p95 (ms)"],
                baris_utama,
            ),
            tabel(
                [
                    "Model",
                    "Ambang",
                    "Presisi",
                    "Recall",
                    f"Recall objek >= {SISI_OBJEK_BESAR} px",
                    "F1",
                    "Kotak ganda",
                    "Foto tanpa kotak",
                    "Kotak/foto",
                    "Kelas bahan benar (objek dinilai)",
                ],
                baris_ambang,
            ),
            "Keterangan: kotak ganda adalah kotak yang menimpa objek yang sudah tertangkap kotak "
            "lain (dihitung sebagai salah). Foto tanpa kotak di /pindai jatuh ke pengenalan foto "
            "utuh. Kelas bahan hanya dinilai untuk kategori TACO yang bahannya jelas (KELAS_JELAS). "
            f"Latensi diukur per foto {SISI_MAKS_APLIKASI} px di CPU, termasuk letterbox dan NMS "
            f"pada ambang {AMBANG_TERENDAH}.",
        ]
    )
    print("\n" + teks)
    if argumen.keluaran:
        argumen.keluaran.write_text(teks + "\n", encoding="utf-8")
        print(f"\nTersimpan di {argumen.keluaran}")


if __name__ == "__main__":
    main()
