# Model backend

Berkas model tidak di-commit karena ukurannya besar. Taruh berkas di folder ini dengan nama persis seperti tabel di bawah. Server memuat semua model saat mulai. Jika suatu berkas belum ada, endpoint terkait memakai data tiruan dan server menulis peringatan di log. Di server produksi, set `IZINKAN_DATA_TIRUAN=false` supaya endpoint yang modelnya belum ada menjawab 503 dan tidak memakai data tiruan.

| Berkas | Modul | Dipakai oleh | Pemilik |
|---|---|---|---|
| `yolo_jenis.onnx` | YOLO11s-cls 58 jenis (EcoDrop), ekspor ONNX dari `best.pt` | `/identifikasi`, `/pindai` | Rafah |
| `openclip_vitl14_datacomp_visual_int8.onnx` dan `openclip_vitl14_datacomp_teks.npz` | OpenCLIP ViT-L/14 DataComp (varian bawaan `OPENCLIP_VARIAN`), dirata-rata dengan YOLO11s-cls | `/identifikasi`, `/pindai` | Rafah |
| `mobilenetv2_12.onnx` | MobileNetV2 Eco Advisor AI | `/klasifikasi-12` (tidak dimuat jika `MOBILENET_AKTIF=false`) | Reza |
| `yolo_smartwaste.onnx` | YOLO SmartWaste AI | `/deteksi`, `/pindai` | Sandi |

## Berbagi model lewat repo model Hugging Face atau rilis GitHub

Berkas model dibagikan lewat repo model Hugging Face (privat, untuk hosting di Hugging Face Spaces; lihat docs/Panduan_Hosting.md) atau sebagai aset rilis GitHub, misalnya dengan tag `model-v1`. SHA-256 dan ukuran setiap berkas dicatat di `manifest.json`, yang ikut di-commit. Skrip `scripts/unduh_model.py` mengunduh berkas, lalu membuangnya jika hash tidak cocok. Untuk repo privat, token baca diberikan lewat variabel `MODEL_TOKEN`. Dockerfile memakai skrip yang sama, dengan token dari secret build `HF_TOKEN`.

```bash
# anggota tim atau server: unduh semua model di manifest
python scripts/unduh_model.py --url-dasar https://huggingface.co/PEMILIK/ecodrop-terpadu-model/resolve/main
python scripts/unduh_model.py --url-dasar https://github.com/PEMILIK/REPO/releases/download/model-v1

# periksa model di folder ini tanpa mengunduh
python scripts/unduh_model.py --periksa
```

Langkah saat menambah atau mengganti model, misalnya YOLO dari Sandi:

1. Taruh berkasnya di folder ini, lalu jalankan `python scripts/unduh_model.py --tambah models/yolo_smartwaste.onnx`.
2. Buat rilis GitHub baru (misalnya `model-v2`), lalu unggah **semua** berkas yang tercantum di `manifest.json`, bukan hanya berkas baru.
3. Commit `manifest.json`, lalu ganti `MODEL_URL_DASAR` di platform hosting ke tag rilis yang baru.

Rilis lama jangan dihapus. Dengan begitu, commit lama tetap bisa dibangun ulang dengan model yang sama persis.

Jika `ekspor_openclip.py` dijalankan ulang, berkas OpenCLIP berubah. Catat ulang dengan `--tambah` dan buat rilis baru. Tes `test_model_lokal_cocok_dengan_manifest` gagal jika manifest tertinggal.

## YOLO11s-cls 58 jenis (Rafah)

Model klasifikasi Ultralytics hasil pelatihan (`runs/classify/.../weights/best.pt`), ukuran masukan 224 px. Server tidak memuat PyTorch atau Ultralytics, jadi `best.pt` diekspor sekali ke ONNX di laptop:

```bash
# butuh grup ekspor (torch, ultralytics); --foto berisi foto untuk uji kesetaraan
python scripts/ekspor_yolo_jenis.py path/ke/best.pt --foto path/ke/folder_foto
python scripts/unduh_model.py --tambah models/yolo_jenis.onnx
```

Skrip membandingkan peluang ONNX dengan `model.predict()` Ultralytics dan menolak menyalin jika selisihnya lebih dari 0,001 atau ada top-1 yang berbeda. Pada 120 potongan foto TACO (18 Desember 2026), selisih terbesar 2,5 × 10⁻⁶ dan semua top-1 sama. Praproses di server (`app/services/yolo_jenis.py`) meniru `classify_transforms` Ultralytics: sisi terpendek diubah menjadi 224 px (bilinear Pillow), dipotong di tengah, lalu dibagi 255. Nama kelas dibaca dari metadata ONNX. Ketentuannya:

- **Nama kelas** harus berupa kode jenis EcoDrop (`AN01`, `B301`, dan seterusnya). Server membandingkannya dengan `data/jenis_sampah.csv` saat mulai. Kode yang tidak ada di CSV membuat server gagal mulai, sedangkan jenis di CSV yang tidak dikenal model hanya dicatat di log.
- Jika `best.pt` dan model OpenCLIP sama-sama ada, server merata-rata peluang keduanya dengan bobot ⅓ untuk `best.pt` dan ⅔ untuk OpenCLIP (`PENGENAL_GABUNGAN=true` dan `BOBOT_BEST_PT=0.33`, bawaan). Pada 636 potongan foto sampah dunia nyata dari dataset TACO (23 jenis, `scripts/evaluasi_pengenal.py`), gabungan ⅓ `best.pt` + ⅔ OpenCLIP ViT-L/14 benar 57% (top-1), 72% (top-3), dan tujuan setornya benar 76%. Sebagai pembanding, `best.pt` saja 21%, 34%, dan 55%, dengan 49% foto salah tetapi yakin, sedangkan ViT-B/32 laporan EcoDrop saja 20%, 39%, dan 52%. Alasannya: pada foto yang berbeda dari data latih (sampah di tangan, latar kain bermotif), `best.pt` bisa salah dengan yakin, misalnya dus kecil terbaca termometer 90%. Dengan rata-rata, tebakan yang hanya diyakini satu model turun di bawah ambang 0,6, sehingga pengguna diminta memilih. Pada 9 foto uji, tiga tebakan salah yang yakin semuanya berubah menjadi perlu_konfirmasi, dan tebakan yang jelas tetap terpilih. Dengan `PENGENAL_GABUNGAN=false`, hanya `best.pt` yang dipakai. Tanpa `best.pt`, server memakai OpenCLIP saja. `GET /kesehatan` menunjukkan model mana yang aktif.
- Keluaran ONNX sudah berupa peluang softmax. Ambang 0,6 (`AMBANG_OPENCLIP`) dan penyaringan kandidat per kelas YOLO SmartWaste berlaku sama seperti pada OpenCLIP.

## OpenCLIP (Rafah)

Buat dengan `python scripts/ekspor_openclip.py` (lihat README utama). Varian dipilih dengan `--varian` (bawaan `OPENCLIP_VARIAN`):

| Varian | Arsitektur dan bobot open_clip | Encoder int8 |
|---|---|---|
| `vitl14_datacomp` (bawaan) | ViT-L-14, datacomp_xl_s13b_b90k | sekitar 300 MB |
| `vitb16_datacomp` | ViT-B-16, datacomp_xl_s13b_b90k | sekitar 90 MB |
| `vitb32_laion400m` | ViT-B-32-quickgelu, laion400m_e32 (model laporan EcoDrop) | sekitar 90 MB |

**Memilih varian untuk server kecil (18 Desember 2026).** RAM server diukur di Windows setelah dua kali `/pindai` (RAG mati, `MOBILENET_AKTIF=false`). Akurasi diukur pada 636 potongan foto TACO dengan `scripts/evaluasi_pengenal.py` (OpenCLIP PyTorch fp32, digabung ⅓ YOLO11s-cls + ⅔ OpenCLIP):

| Varian | RAM (puncak) | Top-1 | Tujuan setor benar |
|---|---|---|---|
| `vitl14_datacomp` (bawaan) | 453 MB (497 MB) | 57% | 76% |
| `vitb16_datacomp` | 242 MB (283 MB) | 44% | 67% |
| `vitb32_laion400m` | 248 MB (289 MB) | 31% | 55% |
| YOLO11s-cls saja, sebagai pembanding | | 21% | 55% |

ViT-B/32 hampir tidak menambah ketepatan tujuan setor dibanding YOLO11s-cls saja. Jika hosting hanya memberi 512 MB, ViT-B/16 adalah pilihan tengah, tetapi encoder int8-nya belum lolos pemeriksaan `ekspor_openclip.py` (kosinus terendah 0,9488 pada gambar derau, ambang 0,95), jadi akurasinya dengan int8 perlu diuji dulu. Berkas `vitb32_laion400m` di laptop pengembang masih hasil ekspor lama yang keliru (lihat di bawah), jadi ekspor ulang sebelum dipakai.

Berkas `vitb32_laion400m` yang diekspor sebelum 26 November 2026 keliru memakai arsitektur ViT-B-32 (GELU), padahal bobot laion400m dilatih dengan QuickGELU. Ekspor ulang memakai arsitektur yang benar.

Jalankan ulang setiap kali kolom `deskripsi_foto` di `data/jenis_sampah.csv` berubah. Jika hanya deskripsi yang berubah, `--hanya-teks` sudah cukup: encoder gambar tidak diubah, jadi cukup catat ulang berkas `_teks.npz` dengan `--tambah`.

## YOLO (Sandi)

Sandi melatih tiga varian di Kaggle dengan 11.859 gambar (70/15/15, dibagi per foto sumber sehingga salinan augmentasi Roboflow tidak bocor ke data uji). Keluarannya ada di folder `results yolo/` (diabaikan git). Setiap varian punya `best.onnx`, yaitu ekspor Ultralytics 8.4.239 dengan opset 18, masukan tetap `1 × 3 × 640 × 640`, dan keluaran `(1, 10, 8400)`. Berkas ini bisa langsung dipakai tanpa ekspor ulang:

```bash
cp "../results yolo/hasil_smartwaste/YOLOv9t/best.onnx" models/yolo_smartwaste.onnx
python scripts/unduh_model.py --tambah models/yolo_smartwaste.onnx
```

| Varian | mAP@0,5 uji | mAP@0,5:0,95 uji | Ambang F1 maks. validasi | AP@0,5 tanpa kelas, TACO | CPU per foto 1600 px |
|---|---|---|---|---|---|
| YOLOv8n | 0,826 | 0,609 | 0,495 | 0,197 | sekitar 100 ms |
| **YOLOv9t (terpasang)** | **0,835** | **0,635** | **0,434** | 0,185 | sekitar 125 ms |
| YOLOv11n | 0,834 | 0,621 | 0,420 | 0,163 | sekitar 105 ms |

Kolom uji dan validasi berasal dari hasil Sandi (`hasil_perbandingan_test.csv` dan `BoxF1_curve.png`). Kolom TACO diukur dengan `scripts/evaluasi_detektor.py` (lihat `docs/Hasil_Pengujian_Gabungan.md`).

Pada 16 Desember 2026 yang dipasang adalah YOLOv9t, mengikuti aturan pemilihan di laporan SmartWaste AI: model yang memenuhi target kecepatan dengan mAP@0,5 uji tertinggi. Uji kecepatan di Raspberry Pi 5 belum ada di hasil Sandi, dan ketiga varian hampir setara, jadi pilihan ini sementara sampai Sandi menetapkan model akhirnya. Jika varian diganti, ganti juga `AMBANG_YOLO` dengan ambang F1 maksimum validasi varian tersebut.

Ketentuannya:

- **Nama kelas** dibaca dari metadata yang disimpan Ultralytics di dalam berkas ONNX. Nama berikut dikenali, dalam bahasa Indonesia maupun Inggris: `plastik`/`plastic`, `kertas_kardus`/`paper`/`cardboard`, `logam`/`metal`, `kaca`/`glass`, `organik`/`organic`, `residu`/`trash`. Nama lain membuat server gagal mulai, disertai pesan yang menyebut nama tersebut.
- **Ambang confidence** diatur lewat `AMBANG_YOLO`, dengan bawaan 0,434. Nilai ini adalah ambang F1 maksimum validasi YOLOv9t, sesuai laporan SmartWaste AI Subbab 2.1.10.
- **Praproses** sama dengan Ultralytics: letterbox ke 640 × 640 dengan padding abu-abu 114, RGB, nilai 0–1, dan resize `cv2.INTER_LINEAR`. **NMS** dijalankan per kelas dengan IoU 0,7.
- **Format keluaran** yang didukung: `(1, 4 + kelas, N)` untuk YOLOv8, YOLOv9, dan YOLOv11, serta `(1, N, 6)` untuk model end-to-end.

**Kesetaraan dengan Ultralytics.** Pada 30 foto TACO, hasil `/deteksi` sama dengan `YOLO("best.onnx").predict()` untuk ketiga varian: jumlah kotak sama, selisih confidence 0,00005 (pembulatan), dan selisih koordinat di bawah 0,5 px. Awalnya server memakai resize Pillow, yang menghaluskan saat mengecilkan. Akibatnya, pada foto besar confidence berbeda sampai 0,4 dan sebagian kotak berbeda, jadi resize diganti `cv2`. Akurasinya pada TACO hampir sama: AP 0,185–0,197 dengan `cv2`, dibanding 0,158–0,192 dengan Pillow. `predict()` dengan `best.pt` PyTorch tetap sedikit berbeda dari ONNX, karena `.pt` memakai padding persegi panjang minimal, sedangkan ONNX selalu 640 × 640.

**Kelas YOLO tidak dipakai menyaring kandidat jenis.** Pada foto sampah dunia nyata, kelas bahan model ini sering salah: kaleng, botol kaca, dan kardus kebanyakan terbaca plastik. Karena itu `PENYARINGAN_KANDIDAT_YOLO` bawaannya `false`. Kelas YOLO tetap ada di respons `/pindai`, tetapi pengenal jenis mencari di seluruh 58 jenis. Keputusan ini menyimpang dari Keputusan 2 dan menunggu pembahasan tim; datanya ada di `docs/Hasil_Pengujian_Gabungan.md` Bagian 2.

## MobileNetV2 (Reza)

Model dilatih dengan notebook Reza `mobilenetv2_sampah12.ipynb` di Kaggle. Notebook menyimpan `mobilenetv2_sampah12.keras` dan `labels.json` di `/kaggle/working`. Unduh keduanya ke satu folder, lalu ubah ke ONNX dari folder `backend/`:

```bash
pip install -e . --group ekspor
python scripts/ekspor_mobilenet.py folder_unduhan/mobilenetv2_sampah12.keras
python scripts/unduh_model.py --tambah models/mobilenetv2_12.onnx
```

Model yang terpasang sejak 16 Desember 2026 adalah `mobilenetv2_sampah12.keras` dari Kaggle (akurasi uji 96,09% pada 2.328 gambar). Berkas `mobilenetv2_sampah12_best.keras` adalah checkpoint dengan val_accuracy terbaik, bukan model yang dievaluasi notebook, jadi tidak dipakai. Hasil ONNX-nya setara dengan SavedModel TensorFlow dari notebook (selisih peluang 4e-6, tebakan teratas sama 46 dari 46 potongan TACO). Berkas `.tflite` dari notebook memakai kuantisasi dinamis dan hasilnya berbeda (tebakan teratas sama 41 dari 46), jadi jangan dipakai sebagai acuan.

Skrip memuat berkas .keras dengan backend PyTorch Keras, lalu mengekspornya lewat `torch.onnx`. TensorFlow tidak perlu dipasang. tf2onnx tidak dipakai karena menuntut protobuf 3.20, sedangkan TensorFlow 2.21 butuh protobuf yang jauh lebih baru. Lapisan augmentasi dan dropout dibuang, sama dengan `export_model` di sel 10 notebook. Hasilnya sekitar 9 MB.

Sebelum berkas dipindah ke folder ini, skrip memeriksa:

- **Urutan label**: `labels.json` harus sama dengan urutan abjad 12 kelas (battery, biological, brown-glass, cardboard, clothes, green-glass, metal, paper, plastic, shoes, trash, white-glass). Notebook memakai `sorted(os.listdir(DATA_DIR))`, jadi urutannya sudah sama.
- **Praproses**: model notebook memuat `Rescaling(1/127.5, offset=-1)` sendiri, jadi `MOBILENET_PRAPROSES` harus `mentah` (bawaan). Skrip menolak jika pengaturannya berbeda. Dengan `mobilenet_v2`, piksel diskalakan dua kali: pada uji model tiruan, tebakan teratas cocok 0 dari 6 gambar.
- **Kesetaraan**: peluang ONNX, lewat praproses backend, dibandingkan dengan model Keras pada gambar sintetis dan foto dari `--foto` (jika diberikan). Selisih di atas 0,001 membuat skrip gagal. Pada uji 15 Desember 2026 dengan model tiruan berarsitektur sama, selisih ONNX dengan Keras-PyTorch 1,3e-5 dan dengan TensorFlow 5e-6.

Ketentuan lain di server:

- **Tata letak masukan** dikenali otomatis, NHWC (ekspor Keras) maupun NCHW.
- **Praproses** lewat `MOBILENET_PRAPROSES`: `mentah` (bawaan, 0–255 apa adanya), `mobilenet_v2` (`x/127,5 − 1`, untuk model tanpa lapisan `Rescaling` seperti di laporan Eco Advisor AI), atau `skala_0_1` (`x/255`).
- **Ukuran** diubah ke 224 × 224 tanpa mempertahankan rasio, sama dengan `tf.image.resize` di notebook. Server memakai resize bilinear Pillow, yang menghaluskan foto besar, sedangkan `tf.image.resize` tidak.
- **Keluaran** boleh berupa softmax atau logit; logit diubah menjadi peluang secara otomatis.
