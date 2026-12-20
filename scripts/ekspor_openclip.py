"""Menyiapkan model OpenCLIP untuk backend: encoder gambar ONNX int8 dan vektor teks 58 jenis.

Skrip ini dijalankan sekali oleh pengembang, bukan oleh server. Skrip butuh PyTorch
dan open_clip, sedangkan server cukup memakai ONNX Runtime.

    cd backend
    pip install torch --index-url https://download.pytorch.org/whl/cpu
    pip install -e . --group ekspor
    python scripts/ekspor_openclip.py
    python scripts/ekspor_openclip.py --hanya-teks   # hanya vektor teks

Jalankan ulang setiap kali kolom deskripsi_foto di data/jenis_sampah.csv berubah.
Server menolak memuat vektor teks yang tidak cocok dengan CSV. Jika hanya
deskripsi foto yang berubah, --hanya-teks cukup: encoder gambar dipertahankan,
sehingga hanya berkas .npz yang perlu dicatat ulang di manifest.

Hasil di backend/models/ (tidak di-commit), untuk varian <v> (--varian, bawaan
OPENCLIP_VARIAN di pengaturan):
- openclip_<v>_visual_int8.onnx (encoder gambar, 90-300 MB tergantung varian)
- openclip_<v>_teks.npz (vektor deskripsi foto)
"""

import argparse
import sys
import tempfile
from pathlib import Path

import numpy as np
import onnxruntime as ort
import open_clip
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from PIL import Image

DIREKTORI_BACKEND = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(DIREKTORI_BACKEND))

from app.config import ambil_pengaturan  # noqa: E402
from app.services.openclip import (  # noqa: E402
    VARIAN,
    berkas_enkoder,
    berkas_teks,
    praproses,
)
from app.services.taksonomi import ambil_jenis, sidik_deskripsi  # noqa: E402

# Empat templat kalimat sesuai laporan EcoDrop.
TEMPLAT = (
    "a photo of {}.",
    "a close-up photo of {}.",
    "a photo of {} thrown away as trash.",
    "a low quality photo of {}.",
)


class EnkoderGambar(torch.nn.Module):
    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, gambar: torch.Tensor) -> torch.Tensor:
        return self.model.encode_image(gambar)


def hitung_vektor_teks(model, tokenizer) -> tuple[np.ndarray, np.ndarray, tuple[str, ...]]:
    """Satu vektor per deskripsi: rata-rata vektor keempat templat, lalu dinormalisasi."""
    semua_jenis = ambil_jenis()
    vektor, indeks = [], []
    with torch.no_grad():
        for posisi, jenis in enumerate(semua_jenis.values()):
            for deskripsi in jenis.deskripsi_foto:
                kalimat = [templat.format(deskripsi) for templat in TEMPLAT]
                v = model.encode_text(tokenizer(kalimat))
                v = v / v.norm(dim=-1, keepdim=True)
                v = v.mean(dim=0)
                vektor.append((v / v.norm()).numpy())
                indeks.append(posisi)
    return np.stack(vektor).astype(np.float32), np.array(indeks, dtype=np.int32), tuple(semua_jenis)


def ekspor_onnx(model: torch.nn.Module, path: Path) -> None:
    contoh = torch.randn(1, 3, 224, 224)
    torch.onnx.export(
        EnkoderGambar(model).eval(),
        (contoh,),
        str(path),
        input_names=["gambar"],
        output_names=["vektor"],
        dynamic_axes={"gambar": {0: "batch"}, "vektor": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )


def gambar_uji() -> list[Image.Image]:
    """Gambar sintetis berbagai ukuran untuk memeriksa kesetaraan praproses dan encoder."""
    acak = np.random.default_rng(0)
    hasil = []
    for lebar, tinggi in ((640, 480), (300, 900), (224, 224), (1000, 750)):
        piksel = acak.integers(0, 256, size=(tinggi, lebar, 3), dtype=np.uint8)
        hasil.append(Image.fromarray(piksel))
    gradasi = np.linspace(0, 255, 512 * 384 * 3).reshape(384, 512, 3).astype(np.uint8)
    hasil.append(Image.fromarray(gradasi))
    return hasil


def periksa(model, preprocess, path_fp32: Path, path_int8: Path) -> None:
    sesi_fp32 = ort.InferenceSession(str(path_fp32), providers=["CPUExecutionProvider"])
    sesi_int8 = ort.InferenceSession(str(path_int8), providers=["CPUExecutionProvider"])
    selisih_praproses, selisih_fp32, kosinus_int8 = 0.0, 0.0, 1.0
    for gambar in gambar_uji():
        masukan_torch = preprocess(gambar).unsqueeze(0)
        masukan_kita = praproses(gambar)
        selisih_praproses = max(
            selisih_praproses, float(np.abs(masukan_torch.numpy() - masukan_kita).max())
        )
        with torch.no_grad():
            acuan = model.encode_image(masukan_torch).numpy()[0]
        fp32 = sesi_fp32.run(None, {"gambar": masukan_kita})[0][0]
        int8 = sesi_int8.run(None, {"gambar": masukan_kita})[0][0]
        selisih_fp32 = max(selisih_fp32, float(np.abs(acuan - fp32).max()))
        kosinus = float(acuan @ int8 / (np.linalg.norm(acuan) * np.linalg.norm(int8)))
        kosinus_int8 = min(kosinus_int8, kosinus)
    print(f"  selisih praproses (open_clip vs backend): {selisih_praproses:.2e}")
    print(f"  selisih maksimum vektor ONNX fp32 vs PyTorch: {selisih_fp32:.2e}")
    print(f"  kemiripan kosinus terendah ONNX int8 vs PyTorch: {kosinus_int8:.4f}")
    # Ambang kosinus int8 diukur pada gambar derau acak, kasus terburuk bagi
    # kuantisasi. Pada 180 foto TrashNet, top-3 int8 89% vs fp32 91%.
    if selisih_praproses > 1e-4 or selisih_fp32 > 1e-3 or kosinus_int8 < 0.95:
        raise SystemExit("Pemeriksaan gagal: hasil ONNX tidak setara dengan PyTorch.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--hanya-teks",
        action="store_true",
        help="hanya hitung ulang vektor teks; encoder gambar tidak diubah",
    )
    parser.add_argument(
        "--varian",
        choices=sorted(VARIAN),
        default=ambil_pengaturan().openclip_varian,
        help="varian model (bawaan: OPENCLIP_VARIAN di pengaturan)",
    )
    argumen = parser.parse_args()
    arsitektur, bobot = VARIAN[argumen.varian].arsitektur, VARIAN[argumen.varian].bobot
    direktori_model = ambil_pengaturan().direktori_model
    direktori_model.mkdir(parents=True, exist_ok=True)

    print(f"Memuat OpenCLIP {arsitektur} ({bobot})...")
    model, _, preprocess = open_clip.create_model_and_transforms(arsitektur, pretrained=bobot)
    model.eval()
    tokenizer = open_clip.get_tokenizer(arsitektur)

    print("Menghitung vektor teks...")
    vektor, indeks, kode = hitung_vektor_teks(model, tokenizer)
    path_teks = direktori_model / berkas_teks(argumen.varian)
    np.savez(
        path_teks,
        kode=np.array(kode),
        vektor=vektor,
        indeks_jenis=indeks,
        skala_logit=np.float32(model.logit_scale.exp().item()),
        sidik_deskripsi=np.array(sidik_deskripsi(ambil_jenis())),
        arsitektur=np.array(arsitektur),
        bobot=np.array(bobot),
        templat=np.array(TEMPLAT),
    )
    print(f"  {len(kode)} jenis, {len(vektor)} deskripsi -> {path_teks.name}")
    if argumen.hanya_teks:
        print(f"Selesai: {path_teks.name}. Encoder gambar tidak diubah.")
        return

    path_int8 = direktori_model / berkas_enkoder(argumen.varian)
    with tempfile.TemporaryDirectory() as sementara:
        path_fp32 = Path(sementara) / "visual_fp32.onnx"
        print("Mengekspor encoder gambar ke ONNX...")
        ekspor_onnx(model, path_fp32)
        print("Mengkuantisasi bobot MatMul ke int8 (reduce range)...")
        quantize_dynamic(
            str(path_fp32),
            str(path_int8),
            weight_type=QuantType.QInt8,
            op_types_to_quantize=["MatMul"],
            reduce_range=True,
        )
        print("Memeriksa kesetaraan dengan PyTorch...")
        try:
            periksa(model, preprocess, path_fp32, path_int8)
        except SystemExit:
            # Encoder yang gagal diperiksa tidak boleh tertinggal di models/,
            # karena server akan memuatnya jika OPENCLIP_VARIAN menunjuk varian ini.
            path_int8.unlink(missing_ok=True)
            raise
    ukuran_mb = path_int8.stat().st_size / 1e6
    print(f"Selesai: {path_int8.name} ({ukuran_mb:.0f} MB) dan {path_teks.name}")


if __name__ == "__main__":
    main()
