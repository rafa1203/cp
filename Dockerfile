# syntax=docker/dockerfile:1
# Image backend EcoDrop Terpadu. Panduan lengkap: docs/Panduan_Hosting.md.
# Build dari folder backend/:
#
#   docker build -t ecodrop-terpadu \
#     --build-arg MODEL_URL_DASAR=https://huggingface.co/PEMILIK/ecodrop-terpadu-model/resolve/main .
#   docker run -p 8000:8000 --env-file .env ecodrop-terpadu
#
# Repo model privat: tambahkan `--secret id=HF_TOKEN,env=HF_TOKEN` (token baca).
# Di Hugging Face Spaces, variabel Space dikirim sebagai build-arg dan secret
# dipasang di /run/secrets, jadi cukup isi MODEL_URL_DASAR dan HF_TOKEN di Settings.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# OpenCV, yang ikut terpasang bersama Ultralytics, membutuhkan libGL dan GLib.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Ultralytics (YOLO11s-cls, models/best.pt) membutuhkan PyTorch. Versi CPU
# dipasang lebih dulu; tanpa ini pip mengunduh versi CUDA yang berukuran beberapa GB.
RUN pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# Dependensi dipasang lebih dulu agar lapisan ini tetap di cache saat kode berubah.
# Paket dipasang editable supaya data/ dan models/ dibaca dari /app.
COPY pyproject.toml ./
RUN mkdir app && touch app/__init__.py && pip install -e .

# Model diunduh sebelum kode disalin, supaya perubahan kode tidak membuat
# model (sekitar 340 MB) diunduh ulang. Skrip gagal jika SHA-256 tidak cocok
# dengan manifest. Token repo privat hanya ada selama langkah ini dan tidak
# tersimpan di image.
COPY models/manifest.json models/
COPY scripts/unduh_model.py scripts/
ARG MODEL_URL_DASAR=""
RUN --mount=type=secret,id=HF_TOKEN,mode=0444,required=false \
    if [ -n "$MODEL_URL_DASAR" ]; then \
        MODEL_TOKEN="$(cat /run/secrets/HF_TOKEN 2>/dev/null || true)" \
        python scripts/unduh_model.py --url-dasar "$MODEL_URL_DASAR"; \
    else \
        echo "MODEL_URL_DASAR kosong: model tidak diunduh, endpoint model menjawab 503."; \
    fi

COPY data data/
COPY app app/

# Hugging Face Spaces menjalankan kontainer sebagai UID 1000.
# data/chroma (indeks RAG) ditulis saat server mulai, sedangkan data/admin dan
# data/rag/sumber ditulis panel admin, jadi semuanya harus bisa ditulis pengguna ini.
# Tanpa penyimpanan permanen, isinya kembali seperti image setiap kontainer dimulai ulang.
RUN useradd --create-home --uid 1000 pengguna \
    && mkdir -p data/chroma data/admin data/rag/sumber_nonaktif \
    && chown -R pengguna data/chroma data/admin data/rag/sumber data/rag/sumber_nonaktif
USER pengguna

# Server publik tidak boleh memberi hasil tiruan: tanpa model, endpoint model
# menjawab 503. /saran tetap jalan dengan catatan tabel 58 jenis jika RAG mati.
# Untuk mencoba image tanpa model, jalankan dengan -e IZINKAN_DATA_TIRUAN=true.
ENV IZINKAN_DATA_TIRUAN=false

# Pembatas laju membaca alamat klien dari X-Forwarded-For hanya jika koneksi
# datang dari proxy di jaringan privat. Alamat palsu yang ditambahkan klien di
# awal header diabaikan. Jika semua pengguna tercatat dengan satu alamat yang
# sama, isi variabel ini dengan alamat proxy platform.
ENV FORWARDED_ALLOW_IPS="127.0.0.1,10.0.0.0/8,172.16.0.0/12,192.168.0.0/16,100.64.0.0/10,fc00::/7"

EXPOSE 8000

# Memuat semua model butuh sekitar 20 detik.
HEALTHCHECK --interval=30s --timeout=10s --start-period=120s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:' + os.environ.get('PORT', '8000') + '/kesehatan', timeout=8)"

# Satu worker: model dan penghitung pembatas laju berada di memori proses.
# Platform yang menentukan port sendiri mengisi variabel PORT.
# Log akses dimatikan karena memuat alamat klien dan koordinat pengguna
# (query /rekomendasi); galat tetap tercatat, dan statistik ada di panel admin.
CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port \"${PORT:-8000}\" --proxy-headers --no-access-log"]
