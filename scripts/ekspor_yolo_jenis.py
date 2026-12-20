"""Mengubah best.pt (YOLO11s-cls 58 jenis, Ultralytics) menjadi models/yolo_jenis.onnx.

Server menjalankan model ini dengan ONNX Runtime, jadi PyTorch dan Ultralytics
tidak perlu dipasang di server atau di image Docker. Skrip ini dijalankan sekali
oleh pengembang setiap kali best.pt diganti:

    cd backend
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
    pip install -e . --group ekspor
    python scripts/ekspor_yolo_jenis.py models/best.pt --foto <folder foto uji>
    python scripts/unduh_model.py --tambah models/yolo_jenis.onnx

Sebelum berkas dipindah ke models/, skrip memeriksa bahwa peluang dari ONNX,
lewat praproses server (app/services/yolo_jenis.py), sama dengan peluang dari
model.predict() Ultralytics pada foto di folder --foto.
"""

import argparse
import os
import shutil
import sys
import tempfile
from pathlib import Path

# Mode luring Ultralytics: tanpa pemeriksaan koneksi dan tanpa telemetri.
os.environ.setdefault("YOLO_OFFLINE", "true")

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

DIREKTORI_BACKEND = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(DIREKTORI_BACKEND))

from app.services.yolo_jenis import (  # noqa: E402
    BERKAS_MODEL,
    UKURAN_MASUKAN,
    kode_dari_metadata,
    periksa_kode_kelas,
    praproses,
)

EKSTENSI_FOTO = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
# Selisih peluang maksimum yang masih dianggap setara (PyTorch vs ONNX Runtime, fp32).
BATAS_SELISIH = 1e-3


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("bobot", type=Path, help="Berkas best.pt hasil pelatihan.")
    parser.add_argument("--foto", type=Path, required=True, help="Folder foto untuk memeriksa kesetaraan.")
    parser.add_argument("--jumlah-foto", type=int, default=80)
    args = parser.parse_args()

    import onnxruntime as ort
    from ultralytics import YOLO

    foto = sorted(p for p in args.foto.rglob("*") if p.suffix.lower() in EKSTENSI_FOTO)[: args.jumlah_foto]
    if not foto:
        raise SystemExit(f"Tidak ada foto di {args.foto}.")

    with tempfile.TemporaryDirectory() as sementara:
        salinan = Path(sementara) / "best.pt"
        shutil.copy2(args.bobot, salinan)
        model = YOLO(str(salinan), task="classify")
        hasil_ekspor = Path(
            model.export(format="onnx", imgsz=UKURAN_MASUKAN, dynamic=False, simplify=False, device="cpu")
        )

        sesi = ort.InferenceSession(str(hasil_ekspor), providers=["CPUExecutionProvider"])
        kode = kode_dari_metadata(sesi.get_modelmeta().custom_metadata_map["names"])
        periksa_kode_kelas(kode)
        nama_masukan = sesi.get_inputs()[0].name

        selisih_maks = 0.0
        beda_top1 = 0
        for path in foto:
            gambar = Image.open(path).convert("RGB")
            acuan = model.predict(gambar, imgsz=UKURAN_MASUKAN, device="cpu", verbose=False)[0].probs.data.numpy()
            onnx = sesi.run(None, {nama_masukan: praproses(gambar)})[0].reshape(-1)
            selisih_maks = max(selisih_maks, float(np.abs(acuan - onnx).max()))
            beda_top1 += int(acuan.argmax() != onnx.argmax())
        print(f"{len(foto)} foto: selisih peluang maksimum {selisih_maks:.2e}, top-1 berbeda {beda_top1}")
        if selisih_maks > BATAS_SELISIH or beda_top1:
            raise SystemExit("ONNX tidak setara dengan best.pt; berkas tidak disalin.")

        tujuan = DIREKTORI_BACKEND / "models" / BERKAS_MODEL
        shutil.copy2(hasil_ekspor, tujuan)
        print(f"Tersimpan: {tujuan} ({tujuan.stat().st_size / 1e6:.1f} MB, {len(kode)} kelas)")
        print(f"Lanjutkan dengan: python scripts/unduh_model.py --tambah models/{BERKAS_MODEL}")


if __name__ == "__main__":
    main()
