"""Mengubah model Keras MobileNetV2 Eco Advisor AI menjadi models/mobilenetv2_12.onnx.

Masukannya adalah keluaran notebook pelatihan Reza (mobilenetv2_sampah12.ipynb):
mobilenetv2_sampah12.keras dan labels.json. Skrip ini dijalankan sekali oleh
pengembang, bukan oleh server. Skrip butuh Keras dan PyTorch, sedangkan server
cukup memakai ONNX Runtime.

    cd backend
    pip install torch --index-url https://download.pytorch.org/whl/cpu
    pip install -e . --group ekspor
    python scripts/ekspor_mobilenet.py folder_unduhan/mobilenetv2_sampah12.keras
    python scripts/unduh_model.py --tambah models/mobilenetv2_12.onnx

Berkas .keras tidak terikat pada backend, jadi model yang dilatih dengan
TensorFlow di Kaggle dimuat dengan backend PyTorch lalu diekspor lewat
torch.onnx. Konversi tidak memakai tf2onnx karena tf2onnx menuntut protobuf 3.20,
padahal TensorFlow terbaru butuh protobuf yang jauh lebih baru.

Sebelum berkas dipindah ke models/, skrip memeriksa dua hal:
- urutan labels.json sama dengan Label12 (abjad);
- peluang dari ONNX, lewat praproses backend (MOBILENET_PRAPROSES), sama dengan
  peluang dari model Keras. Jika model memuat lapisan Rescaling sendiri, seperti
  notebook Reza, MOBILENET_PRAPROSES harus "mentah".
"""

import argparse
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

# Backend Keras harus dipilih sebelum keras diimpor.
os.environ["KERAS_BACKEND"] = "torch"

import keras  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

DIREKTORI_BACKEND = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(DIREKTORI_BACKEND))

from app.config import ModePraprosesMobileNet, ambil_pengaturan  # noqa: E402
from app.services.mobilenet import (  # noqa: E402
    BERKAS_MOBILENET,
    UKURAN_MASUKAN,
    URUTAN_LABEL,
    muat_pengklasifikasi,
    praproses,
)

EKSTENSI_FOTO = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
# Selisih peluang maksimum yang masih dianggap setara (PyTorch vs ONNX Runtime, fp32).
BATAS_SELISIH = 1e-3


def periksa_label(path_label: Path) -> None:
    if not path_label.exists():
        raise SystemExit(
            f"{path_label} tidak ditemukan. Notebook menyimpannya bersama berkas .keras "
            "(sel 10); berikan lewat --label."
        )
    label = json.loads(path_label.read_text(encoding="utf-8"))
    diharapkan = [str(l) for l in URUTAN_LABEL]
    if label != diharapkan:
        raise SystemExit(
            f"Urutan label tidak cocok dengan Label12.\n  labels.json: {label}\n  diharapkan:  {diharapkan}"
        )


def model_inferensi(model: keras.Model) -> keras.Model:
    """Model tanpa augmentasi dan dropout, sama dengan export_model di sel 10 notebook.

    Model notebook berupa rantai lurus: augmentasi, Rescaling, MobileNetV2, GAP,
    Dropout, Dense. Pemeriksaan di main() membandingkan hasilnya dengan model asli,
    jadi struktur lain yang tidak cocok akan ketahuan.
    """
    masukan = keras.Input(shape=(UKURAN_MASUKAN, UKURAN_MASUKAN, 3), name="image")
    x = masukan
    for lapisan in model.layers:
        if isinstance(lapisan, (keras.layers.InputLayer, keras.layers.Dropout)):
            continue
        if lapisan.name == "augmentasi":
            continue
        x = lapisan(x, training=False)
    return keras.Model(masukan, x, name=f"{model.name}_inferensi")


def mode_yang_dibutuhkan(model: keras.Model) -> ModePraprosesMobileNet:
    """Notebook Reza memasang Rescaling(1/127.5, offset=-1) di dalam model, jadi
    masukannya piksel 0-255. Tanpa lapisan itu, model mengikuti laporan Eco
    Advisor AI yang memakai preprocess_input MobileNetV2 di luar model."""
    if any(isinstance(lapisan, keras.layers.Rescaling) for lapisan in model.layers):
        return "mentah"
    return "mobilenet_v2"


def gambar_uji(folder_foto: Path | None) -> dict[str, Image.Image]:
    """Gambar sintetis berbagai ukuran, ditambah foto dari --foto jika ada."""
    acak = np.random.default_rng(0)
    hasil: dict[str, Image.Image] = {}
    for lebar, tinggi in ((640, 480), (300, 900), (224, 224), (1000, 750)):
        piksel = acak.integers(0, 256, size=(tinggi, lebar, 3), dtype=np.uint8)
        hasil[f"acak_{lebar}x{tinggi}"] = Image.fromarray(piksel)
    gradasi = np.linspace(0, 255, 512 * 384 * 3).reshape(384, 512, 3).astype(np.uint8)
    hasil["gradasi"] = Image.fromarray(gradasi)
    if folder_foto is not None:
        for path in sorted(folder_foto.rglob("*")):
            if path.suffix.lower() in EKSTENSI_FOTO:
                hasil[str(path.relative_to(folder_foto))] = Image.open(path)
    return hasil


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("keras", type=Path, help="berkas mobilenetv2_sampah12.keras keluaran notebook")
    parser.add_argument(
        "--label", type=Path, help="labels.json keluaran notebook (bawaan: di folder berkas .keras)"
    )
    parser.add_argument(
        "--foto", type=Path, help="folder foto tambahan untuk pemeriksaan, misalnya beberapa foto uji"
    )
    argumen = parser.parse_args()

    pengaturan = ambil_pengaturan()
    periksa_label(argumen.label or argumen.keras.with_name("labels.json"))

    print(f"Memuat {argumen.keras.name} dengan Keras {keras.__version__} (backend {keras.backend.backend()})...")
    model = keras.models.load_model(argumen.keras, compile=False)
    mode = mode_yang_dibutuhkan(model)
    if mode != pengaturan.mobilenet_praproses:
        raise SystemExit(
            f"Model ini butuh praproses '{mode}', tetapi MOBILENET_PRAPROSES bernilai "
            f"'{pengaturan.mobilenet_praproses}'. Ubah pengaturannya (app/config.py atau .env) "
            "agar server memberi masukan yang sama dengan saat pelatihan."
        )
    inferensi = model_inferensi(model)
    contoh = np.zeros((1, UKURAN_MASUKAN, UKURAN_MASUKAN, 3), dtype=np.float32)
    inferensi.predict(contoh, verbose=0)  # Keras hanya mau mengekspor model yang sudah pernah dipanggil.

    direktori_model = pengaturan.direktori_model
    direktori_model.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as sementara:
        path_sementara = Path(sementara) / BERKAS_MOBILENET
        print("Mengekspor ke ONNX lewat torch.onnx...")
        inferensi.export(str(path_sementara), format="onnx", verbose=False)

        print(f"Memeriksa kesetaraan dengan Keras (praproses '{mode}')...")
        pengklasifikasi = muat_pengklasifikasi(Path(sementara), mode)
        if pengklasifikasi is None:
            raise SystemExit("Ekspor ONNX tidak menghasilkan berkas.")
        selisih_terbesar = 0.0
        for nama, gambar in gambar_uji(argumen.foto).items():
            larik = praproses(gambar, mode, nhwc=True)
            asli = keras.ops.convert_to_numpy(model(larik, training=False)).reshape(-1)
            dari_onnx = dict(pengklasifikasi.klasifikasi(gambar, jumlah=len(URUTAN_LABEL)))
            dari_onnx = np.array([dari_onnx[label] for label in URUTAN_LABEL])
            selisih = float(np.abs(asli - dari_onnx).max())
            selisih_terbesar = max(selisih_terbesar, selisih)
            teratas = URUTAN_LABEL[int(dari_onnx.argmax())]
            print(f"  {nama}: {teratas} {dari_onnx.max():.3f} (selisih {selisih:.1e})")
        print(f"  selisih peluang maksimum ONNX vs Keras: {selisih_terbesar:.2e}")
        if selisih_terbesar > BATAS_SELISIH:
            raise SystemExit("Pemeriksaan gagal: hasil ONNX tidak setara dengan model Keras.")

        path_akhir = direktori_model / BERKAS_MOBILENET
        path_akhir.unlink(missing_ok=True)
        shutil.move(path_sementara, path_akhir)

    ukuran_mb = path_akhir.stat().st_size / 1e6
    print(f"Selesai: {path_akhir} ({ukuran_mb:.1f} MB).")
    print(f"Catat di manifest: python scripts/unduh_model.py --tambah models/{BERKAS_MOBILENET}")


if __name__ == "__main__":
    main()
