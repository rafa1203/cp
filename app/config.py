"""Pengaturan aplikasi dari variabel lingkungan atau berkas backend/.env."""

from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal

from fastapi import Depends, HTTPException, status
from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

DIREKTORI_BACKEND = Path(__file__).resolve().parent.parent

ModePraprosesMobileNet = Literal["mobilenet_v2", "skala_0_1", "mentah"]


class Pengaturan(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=DIREKTORI_BACKEND / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Kunci Gemini hanya ada di server. Jangan pernah disalin ke aplikasi Flutter.
    gemini_api_key: SecretStr | None = None

    # Modul RAG /saran (Eco Advisor AI). Tanpa kunci Gemini, atau jika false,
    # /saran memakai catatan tabel 58 jenis.
    rag_aktif: bool = True
    # Model penulis saran. Gemini 2.5 Flash (rancangan Reza) dihentikan Google
    # pada 1 Desember 2026 dan dialihkan ke gemini-3.5-flash-lite. Pada uji
    # 17 Desember 2026, model ini menjawab /saran dalam 2-4 detik, sedangkan
    # gemini-3.6-flash dan gemini-3.8-flash sering melewati 30 detik (503/504).
    gemini_model: str = "gemini-3.5-flash-lite"
    # Tingkat berpikir model Gemini 3 ("minimal", "low", "medium", "high").
    # Kosongkan untuk model yang tidak mendukungnya.
    gemini_tingkat_berpikir: str | None = "low"
    gemini_suhu: float = Field(default=0.2, ge=0, le=2)
    gemini_model_embedding: str = "gemini-embedding-001"
    rag_dimensi_embedding: int = Field(default=768, ge=128, le=3072)
    # Jumlah potongan konteks per saran, termasuk potongan tabel jenis itu.
    rag_jumlah_potongan: int = Field(default=5, ge=2, le=12)
    # Lewat dari batas ini, /saran memakai catatan tabel (Rancangan Bagian 5).
    rag_batas_waktu_detik: float = Field(default=8.0, gt=0, le=60)
    # Saran yang sama (kode jenis dan kondisi) disimpan di memori. 0 mematikan.
    rag_ukuran_cache: int = Field(default=256, ge=0)
    # Cache vektor potongan yang disemat server sendiri (potongan baru atau yang
    # berubah setelah semat_potongan.json dibuat). Tidak di-commit.
    direktori_indeks_rag: Path = DIREKTORI_BACKEND / "data" / "indeks_rag"
    # Vektor potongan yang di-commit (scripts/ekspor_semat_rag.py). Potongan yang
    # teksnya sama tidak disemat ulang, sehingga kontainer baru di hosting tidak
    # memakai kuota embedding saat mulai.
    berkas_semat_rag: Path = DIREKTORI_BACKEND / "data" / "rag" / "semat_potongan.json"

    # Ambang confidence pengenal jenis (Keputusan 6), berlaku untuk YOLO11s-cls
    # (best.pt, dijalankan sebagai models/yolo_jenis.onnx) maupun OpenCLIP. Di bawah ambang ini status menjadi
    # perlu_konfirmasi. Namanya tetap AMBANG_OPENCLIP agar .env lama tetap berlaku.
    ambang_openclip: float = Field(default=0.6, ge=0, le=1)

    # Jika best.pt (YOLO11s-cls) dan OpenCLIP sama-sama tersedia, peluang
    # keduanya dirata-rata. Tebakan yang hanya diyakini satu model turun di
    # bawah ambang, sehingga pengguna diminta memilih alih-alih menerima jenis
    # yang salah. False berarti hanya best.pt yang dipakai.
    pengenal_gabungan: bool = True
    # Bobot best.pt dalam rata-rata gabungan; sisanya untuk OpenCLIP. Pada 636
    # potongan foto sampah dunia nyata (TACO), 1/3 memberi keseimbangan terbaik
    # antara tebakan benar dan sedikitnya tebakan salah yang terpilih otomatis.
    bobot_best_pt: float = Field(default=0.33, ge=0, le=1)

    # Varian OpenCLIP (nama berkas di models/, lihat VARIAN di app/services/openclip.py).
    # Pada 636 potongan foto TACO, ViT-L/14 DataComp benar 57% (top-1) dan 77% (top-3),
    # dibanding 20% dan 39% untuk ViT-B/32 laporan EcoDrop. Encoder-nya sekitar 300 MB
    # dan butuh sekitar 1 detik per foto di CPU.
    openclip_varian: Literal["vitb32_laion400m", "vitb16_datacomp", "vitl14_datacomp"] = (
        "vitl14_datacomp"
    )

    # Kotak YOLO dengan confidence di bawah ambang ini dibuang. Sesuai laporan
    # SmartWaste AI, nilainya adalah ambang dengan F1 maksimum pada data validasi
    # (BoxF1_curve.png hasil pelatihan): YOLOv9t 0,434, YOLOv11n 0,420, YOLOv8n
    # 0,495. Ganti nilainya jika models/yolo_smartwaste.onnx diganti varian lain.
    ambang_yolo: float = Field(default=0.434, ge=0, le=1)

    # Di bawah ambang ini kelas YOLO dianggap kurang meyakinkan, sehingga
    # OpenCLIP mencari di seluruh 58 jenis (Keputusan 2). Nilai sementara.
    ambang_penyaringan_kandidat: float = Field(default=0.5, ge=0, le=1)

    # Apakah /pindai mempersempit kandidat jenis dengan kelas dari detektor YOLO
    # SmartWaste (Keputusan 2). Bawaannya mati sejak model Sandi terpasang
    # (16 Desember 2026), menunggu keputusan tim. Pada 166 objek TACO yang
    # tertangkap kotak YOLOv9t, kelas bahannya hanya benar 43% (kaleng, kaca, dan
    # kardus kebanyakan terbaca plastik). Penyaringan pada ambang 0,5 menurunkan
    # jenis benar dari 60% ke 37% dan tujuan benar dari 80% ke 61% (lihat
    # docs/Hasil_Pengujian_Gabungan.md). Kelas YOLO tetap tampil di respons;
    # /identifikasi dengan kelas_yolo dari klien tetap disaring.
    penyaringan_kandidat_yolo: bool = False

    # Margin potongan kotak sebelum dikirim ke OpenCLIP, sebagai fraksi dari
    # lebar dan tinggi kotak.
    margin_potongan: float = Field(default=0.1, ge=0, le=1)

    # Jika berkas model belum ada, endpoint memakai data tiruan agar pengembangan
    # aplikasi tetap jalan. Set false di server produksi (bawaan image Docker)
    # supaya endpoint model menjawab 503 alih-alih memberi hasil tiruan kepada
    # pengguna. /saran tidak terpengaruh: tanpa RAG, teksnya dari catatan tabel 58 jenis.
    izinkan_data_tiruan: bool = True

    # Praproses model MobileNetV2 Eco Advisor AI: "mobilenet_v2" (x/127.5 - 1,
    # bawaan keras.applications), "skala_0_1" (x/255), atau "mentah" (0-255, jika
    # model sudah memuat lapisan Rescaling sendiri). Notebook pelatihan Reza
    # (mobilenetv2_sampah12.ipynb) memasang Rescaling(1/127.5, offset=-1) di dalam
    # model, jadi bawaannya "mentah". Dengan "mobilenet_v2", piksel diskalakan dua
    # kali dan tebakan model salah tanpa pesan galat.
    mobilenet_praproses: ModePraprosesMobileNet = "mentah"

    # Batas ukuran unggahan foto dalam megabita.
    batas_ukuran_foto_mb: int = Field(default=10, ge=1, le=50)

    # Batas permintaan per alamat klien per menit. Nilai 0 mematikan batas.
    # Pengguna di satu Wi-Fi (misalnya saat demo di kampus) sering keluar
    # lewat satu alamat publik yang sama, jadi naikkan nilainya untuk demo.
    batas_permintaan_per_menit: int = Field(default=120, ge=0)
    # Batas tambahan untuk endpoint yang menjalankan model atau memanggil
    # Gemini (/pindai, /deteksi, /identifikasi, /saran, /klasifikasi-12).
    # Satu kali pindai dengan 5 objek memakai 6 permintaan (1 pindai, 5 saran).
    batas_inferensi_per_menit: int = Field(default=30, ge=0)

    # Alamat versi web aplikasi yang boleh memanggil API dari peramban (CORS),
    # dipisah koma, misalnya https://ecodrop-terpadu.netlify.app. Kosong berarti
    # tanpa CORS; aplikasi Android tidak membutuhkannya. Cookie tidak diizinkan,
    # jadi panel admin tetap tertutup bagi situs lain.
    cors_asal: str = ""

    direktori_model: Path = DIREKTORI_BACKEND / "models"
    direktori_data: Path = DIREKTORI_BACKEND / "data"

    # ONNX Runtime (app/services/sesi_onnx.py). Jumlah utas 0 berarti otomatis
    # sesuai jumlah inti CPU. Hemat memori mematikan arena memori CPU agar RAM
    # puncak lebih kecil, misalnya untuk hosting dengan RAM 512 MB-1 GB.
    onnx_jumlah_utas: int = Field(default=0, ge=0, le=64)
    onnx_hemat_memori: bool = True
    # MobileNetV2 hanya dipakai untuk pengujian pembanding (/klasifikasi-12,
    # Keputusan 3), jadi bisa dimatikan di hosting agar RAM lebih hemat.
    # Jika false, /klasifikasi-12 menjawab 503 (atau data tiruan di pengembangan).
    mobilenet_aktif: bool = True

    # Panel admin di /admin. Hanya admin yang login; warga tetap memakai
    # aplikasi tanpa akun. Selama ADMIN_SANDI_HASH kosong, login ditolak. Isi
    # hash dengan scripts/buat_sandi_admin.py; sandi aslinya tidak disimpan.
    admin_nama: str = "admin"
    admin_sandi_hash: SecretStr | None = None
    # Kunci penanda tangan cookie sesi. Jika kosong, kunci acak dibuat saat
    # server mulai, sehingga admin harus login ulang setiap server dimulai ulang.
    admin_kunci_sesi: SecretStr | None = None
    admin_lama_sesi_jam: float = Field(default=8, gt=0, le=168)
    # Percobaan login per alamat klien per menit.
    admin_batas_login_per_menit: int = Field(default=5, ge=1)
    # Statistik pemakaian dan perubahan lokasi oleh admin. Yang dicatat hanya
    # endpoint, waktu respons, kode jenis, dan status: tanpa foto, tanpa teks
    # kondisi, dan tanpa alamat klien.
    statistik_aktif: bool = True
    berkas_data_admin: Path = DIREKTORI_BACKEND / "data" / "admin" / "admin.sqlite3"


def daftar_cors_asal(pengaturan: Pengaturan) -> list[str]:
    """Isi CORS_ASAL sebagai daftar origin, tanpa spasi dan garis miring di akhir."""
    return [asal.strip().rstrip("/") for asal in pengaturan.cors_asal.split(",") if asal.strip()]


@lru_cache
def ambil_pengaturan() -> Pengaturan:
    return Pengaturan()


PengaturanDep = Annotated[Pengaturan, Depends(ambil_pengaturan)]


def pastikan_tiruan_diizinkan(pengaturan: Pengaturan, modul: str) -> None:
    """Menolak dengan 503 jika modul belum siap dan data tiruan dimatikan."""
    if not pengaturan.izinkan_data_tiruan:
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE, f"Modul {modul} belum tersedia di server ini."
        )
