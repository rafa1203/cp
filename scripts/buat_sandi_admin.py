"""Membuat hash sandi admin untuk ADMIN_SANDI_HASH.

Sandi aslinya tidak disimpan di mana pun; yang ditulis hanya hash PBKDF2-SHA256.
Pemakaian dari folder backend/:

    python scripts/buat_sandi_admin.py              # minta sandi, cetak baris .env
    python scripts/buat_sandi_admin.py --tulis-env  # langsung tulis ke backend/.env
    python scripts/buat_sandi_admin.py --tulis-env --sandi-acak

--sandi-acak membuat sandi acak dan mencetaknya sekali. Dengan --tulis-env,
ADMIN_KUNCI_SESI juga dibuat jika belum ada, agar admin tidak keluar sendiri
setiap server dimulai ulang. Nyalakan ulang server setelah .env diubah.
"""

import argparse
import getpass
import secrets
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services.admin_auth import hash_sandi  # noqa: E402

BERKAS_ENV = Path(__file__).resolve().parents[1] / ".env"
PANJANG_MINIMUM = 10


def tulis_env(path: Path, nilai: dict[str, str], hanya_jika_kosong: set[str]) -> None:
    """Mengganti atau menambah baris KUNCI=nilai tanpa mengubah baris lain."""
    baris = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    sisa = dict(nilai)
    hasil = []
    for b in baris:
        kunci = b.split("=", 1)[0].strip()
        if kunci in sisa:
            if kunci in hanya_jika_kosong and b.split("=", 1)[1].strip():
                sisa.pop(kunci)
                hasil.append(b)
                continue
            hasil.append(f"{kunci}={sisa.pop(kunci)}")
        else:
            hasil.append(b)
    hasil += [f"{k}={v}" for k, v in sisa.items()]
    path.write_text("\n".join(hasil) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--tulis-env", action="store_true", help="tulis ke backend/.env")
    parser.add_argument("--sandi-acak", action="store_true", help="buat sandi acak")
    argumen = parser.parse_args()

    if argumen.sandi_acak:
        sandi = secrets.token_urlsafe(12)
    else:
        sandi = getpass.getpass("Sandi admin baru: ")
        if len(sandi) < PANJANG_MINIMUM:
            raise SystemExit(f"Sandi minimal {PANJANG_MINIMUM} karakter.")
        if getpass.getpass("Ulangi sandi: ") != sandi:
            raise SystemExit("Sandi tidak sama.")
    nilai = {"ADMIN_SANDI_HASH": hash_sandi(sandi)}

    if argumen.tulis_env:
        nilai["ADMIN_KUNCI_SESI"] = secrets.token_urlsafe(32)
        tulis_env(BERKAS_ENV, nilai, hanya_jika_kosong={"ADMIN_KUNCI_SESI"})
        print(f"ADMIN_SANDI_HASH ditulis ke {BERKAS_ENV}. Nyalakan ulang server.")
    else:
        print(f"ADMIN_SANDI_HASH={nilai['ADMIN_SANDI_HASH']}")
    if argumen.sandi_acak:
        print(f"Sandi admin (catat sekarang, tidak ditampilkan lagi): {sandi}")


if __name__ == "__main__":
    main()
