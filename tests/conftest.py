import io
import os
import tempfile
from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient
from PIL import Image

# Seluruh tes berjalan dari satu alamat klien, jadi pembatas laju dimatikan
# sebelum aplikasi dimuat. Tes pembatas laju memasang pembatasnya sendiri.
os.environ["BATAS_PERMINTAAN_PER_MENIT"] = "0"
os.environ["BATAS_INFERENSI_PER_MENIT"] = "0"
# Tes tidak memanggil Gemini walaupun backend/.env berisi kunci. Tes RAG memakai
# penyemat dan penulis tiruan (tests/test_rag.py).
os.environ["RAG_AKTIF"] = "false"
# Statistik dan perubahan lokasi oleh admin tidak boleh menulis ke backend/data/admin.
# Login admin mati kecuali tes admin menyalakannya (tests/test_admin.py).
os.environ["STATISTIK_AKTIF"] = "false"
os.environ["BERKAS_DATA_ADMIN"] = os.path.join(tempfile.mkdtemp(prefix="ecodrop-uji-"), "admin.sqlite3")
os.environ["ADMIN_SANDI_HASH"] = ""
# Versi web aplikasi diuji dengan satu origin tetap (tests/test_hosting.py).
os.environ["CORS_ASAL"] = "https://ecodrop-uji.netlify.app/"

from app.main import app  # noqa: E402
from app.services.identifikasi import ambil_pengenal_jenis  # noqa: E402
from app.services.mobilenet import ambil_pengklasifikasi  # noqa: E402
from app.services.rag import ambil_penasihat  # noqa: E402
from app.services.yolo import ambil_detektor  # noqa: E402


@pytest.fixture
def klien() -> Iterator[TestClient]:
    """Klien dengan semua model tiruan, agar hasil tes tidak bergantung pada berkas
    model yang kebetulan ada di backend/models."""
    for ambil_model in (ambil_pengenal_jenis, ambil_pengklasifikasi, ambil_detektor, ambil_penasihat):
        app.dependency_overrides[ambil_model] = lambda: None
    yield TestClient(app)
    app.dependency_overrides.clear()


@pytest.fixture
def klien_model() -> TestClient:
    """Klien dengan pengenal jenis asli (best.pt atau OpenCLIP); dilewati jika belum ada."""
    if ambil_pengenal_jenis() is None:
        pytest.skip("Model best.pt maupun OpenCLIP belum ada di backend/models.")
    return TestClient(app)


@pytest.fixture
def foto_png() -> bytes:
    """Foto uji 640x480 yang dibuat di memori."""
    berkas = io.BytesIO()
    Image.new("RGB", (640, 480), color=(40, 120, 60)).save(berkas, format="PNG")
    return berkas.getvalue()
