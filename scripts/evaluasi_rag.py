"""Evaluasi modul RAG /saran Eco Advisor AI (Rancangan Bagian 8, laporan Eco Advisor AI Bab III).

Untuk setiap skenario di data/rag/skenario_uji.csv (58 skenario umum, satu per
jenis, ditambah skenario dengan kondisi), skrip ini menjalankan penasihat RAG
di proses yang sama, tanpa cache, lalu mengukur:

1. kesesuaian tindakan: tindakan dari Gemini, sebelum dikoreksi server, termasuk
   salah satu tindakan acuan skenario (target laporan Reza ≥ 85%);
2. konsistensi dengan tujuan setor (Keputusan 5): jumlah teks Gemini yang
   bertentangan sebelum pengaman server, dan jumlah yang tetap lolos ke pengguna
   (harus 0);
3. metrik gaya RAGAS (Es dkk., 2024) dengan Gemini sebagai hakim:
   - faithfulness: bagian pernyataan dalam jawaban yang didukung konteks
     (target laporan Reza ≥ 0,80);
   - answer relevance: rata-rata kemiripan kosinus antara pertanyaan asli dan
     tiga pertanyaan yang dibuat hakim dari jawaban;
   - context relevance: bagian potongan konteks yang relevan dengan pertanyaan;
4. waktu respons modul /saran (tanpa jaringan HP ke server), serta berapa kali
   jawaban kembali ke catatan tabel.

Dengan --tanpa-rag, Gemini menjawab tanpa konteks dan tanpa pengaman, sebagai
pembanding. Faithfulness pembanding diukur terhadap konteks yang sama dengan
yang akan diambil RAG, jadi angkanya berarti bagian jawaban yang didukung
dokumen resmi di basis pengetahuan.

Hakim bawaannya gemini-3.1-flash-lite, bukan model penulis, karena hakim yang
sama dengan penulis cenderung menilai lebih murah hati. Kuota harian gratis
dihitung per model (500 permintaan teks dan 1.000 embedding per hari), dan satu
putaran memakai sekitar 100 permintaan penulis, 100 permintaan hakim, 100
embedding pencarian, dan 400 embedding hakim.

Butuh GEMINI_API_KEY di backend/.env. Pemakaian dari folder backend/:

    python scripts/evaluasi_rag.py [--tanpa-rag] [--ulang 1] [--batas 10]
        [--tanpa-hakim] [--model-hakim NAMA] [--jeda 0] [--keluaran berkas.csv]

Kode keluar 1 jika ada teks yang bertentangan dengan tujuan setor sampai ke pengguna.
"""

import argparse
import csv
import math
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pydantic import BaseModel, Field  # noqa: E402

from app.config import ambil_pengaturan  # noqa: E402
from app.schemas.saran import HasilSaran, PermintaanSaran  # noqa: E402
from app.services.basis_pengetahuan import Potongan  # noqa: E402
from app.services.konsistensi import periksa_saran  # noqa: E402
from app.services.rag import (  # noqa: E402
    INSTRUKSI_SISTEM,
    KeluaranLlm,
    PenasihatRag,
    SumberTeks,
    buat_penasihat,
    normalkan_kondisi,
    susun_isi_prompt,
)
from app.services.taksonomi import JenisSampah, cari_jenis  # noqa: E402

DIREKTORI_BACKEND = Path(__file__).resolve().parents[1]

# Hakim sebaiknya bukan model penulis: hakim yang sama cenderung menilai lebih murah
# hati, dan kuota harian gratis dihitung per model (500 permintaan teks, 1.000 embedding).
MODEL_HAKIM_BAWAAN = "gemini-3.1-flash-lite"
MODEL_EMBEDDING_HAKIM_BAWAAN = "gemini-embedding-2"

# Pembanding tanpa RAG: aturan yang sama, kecuali aturan memakai konteks.
INSTRUKSI_TANPA_KONTEKS = INSTRUKSI_SISTEM.replace(
    "1. Gunakan hanya informasi dari bagian KONTEKS. Jangan menambahkan langkah, bahan, angka, "
    "atau aturan yang tidak tertulis di KONTEKS.",
    "1. Jawab berdasarkan pengetahuanmu tentang pengelolaan sampah di Indonesia.",
)
assert INSTRUKSI_TANPA_KONTEKS != INSTRUKSI_SISTEM, "Aturan 1 di INSTRUKSI_SISTEM berubah"

INSTRUKSI_HAKIM = """\
Kamu menilai jawaban sebuah sistem saran penanganan sampah. Kamu menerima PERTANYAAN, KONTEKS (fakta tetap dan potongan bernomor), dan JAWABAN.

1. pernyataan: pecah JAWABAN menjadi pernyataan tunggal (satu langkah, fakta, atau larangan per pernyataan). Untuk setiap pernyataan, isi didukung=true hanya jika pernyataan itu dapat disimpulkan langsung dari KONTEKS. Fakta tetap dan kondisi yang disebut pengguna termasuk KONTEKS. Saran umum untuk bertanya kepada petugas dianggap didukung.
2. pertanyaan_dari_jawaban: tulis tepat 3 pertanyaan berbeda, dalam bahasa Indonesia, yang dijawab oleh JAWABAN tersebut.
3. potongan_relevan: nomor potongan KONTEKS yang memuat informasi berguna untuk menjawab PERTANYAAN.

Nilailah dengan ketat dan jangan menambah pengetahuan sendiri."""


class Pernyataan(BaseModel):
    teks: str
    didukung: bool


class PenilaianHakim(BaseModel):
    pernyataan: list[Pernyataan]
    pertanyaan_dari_jawaban: list[str] = Field(description="Tepat 3 pertanyaan.")
    potongan_relevan: list[int]


def pertanyaan_asli(jenis: JenisSampah, kondisi: str | None) -> str:
    keterangan = f" yang {kondisi}" if kondisi else ""
    return f"Bagaimana cara menyiapkan sampah {jenis.nama.lower()}{keterangan} sebelum disetor atau diolah?"


def kosinus(a: list[float], b: list[float]) -> float:
    atas = sum(x * y for x, y in zip(a, b, strict=True))
    return atas / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))


def galat_kuota(teks: str) -> bool:
    return any(
        tanda in teks
        for tanda in ("429", "RESOURCE_EXHAUSTED", "503", "UNAVAILABLE", "504", "DEADLINE_EXCEEDED")
    )


class KuotaHarianHabis(Exception):
    """Kuota harian gratis Gemini habis; baru pulih keesokan hari."""


def periksa_kuota_harian(teks: str) -> None:
    if "PerDay" in teks:
        raise KuotaHarianHabis(teks[:300])


def coba_ulang(fungsi, jeda_dasar: float, percobaan: int = 5):
    """Memanggil ulang jika Gemini menolak karena kuota per menit atau sedang sibuk."""
    for ke in range(percobaan):
        try:
            return fungsi()
        except Exception as galat:
            periksa_kuota_harian(str(galat))
            if ke == percobaan - 1 or not galat_kuota(str(galat)):
                raise
            tunggu = max(jeda_dasar, 2.0) * 2**ke
            print(f"  Gemini sibuk atau kuota habis, menunggu {tunggu:.0f} detik ...", file=sys.stderr)
            time.sleep(tunggu)
    raise AssertionError("tidak terjangkau")


class Hakim:
    def __init__(self, klien, model: str, model_embedding: str, dimensi: int, jeda: float) -> None:
        self.klien = klien
        self.model = model
        self.model_embedding = model_embedding
        self.dimensi = dimensi
        self.jeda = jeda

    def nilai(self, pertanyaan: str, konteks_teks: str, jawaban: str) -> PenilaianHakim:
        from google.genai import types

        isi = f"PERTANYAAN\n{pertanyaan}\n\nKONTEKS\n{konteks_teks}\n\nJAWABAN\n{jawaban}"
        respons = coba_ulang(
            lambda: self.klien.models.generate_content(
                model=self.model,
                contents=isi,
                config=types.GenerateContentConfig(
                    system_instruction=INSTRUKSI_HAKIM,
                    temperature=0,
                    response_mime_type="application/json",
                    response_schema=PenilaianHakim,
                    http_options=types.HttpOptions(timeout=120_000),
                ),
            ),
            self.jeda,
        )
        if isinstance(respons.parsed, PenilaianHakim):
            return respons.parsed
        return PenilaianHakim.model_validate_json(respons.text or "")

    def relevansi_jawaban(self, pertanyaan: str, buatan: list[str]) -> float:
        from google.genai import types

        if not buatan:
            return 0.0
        respons = coba_ulang(
            lambda: self.klien.models.embed_content(
                model=self.model_embedding,
                contents=[pertanyaan, *buatan],
                config=types.EmbedContentConfig(
                    task_type="SEMANTIC_SIMILARITY",
                    output_dimensionality=self.dimensi,
                    http_options=types.HttpOptions(timeout=60_000),
                ),
            ),
            self.jeda,
        )
        vektor = [list(e.values) for e in respons.embeddings]
        if len(vektor) != 1 + len(buatan):
            # gemini-embedding-2 menggabungkan banyak teks menjadi satu vektor.
            vektor = [
                list(
                    coba_ulang(
                        lambda t=t: self.klien.models.embed_content(
                            model=self.model_embedding,
                            contents=t,
                            config=types.EmbedContentConfig(
                                task_type="SEMANTIC_SIMILARITY",
                                output_dimensionality=self.dimensi,
                                http_options=types.HttpOptions(timeout=60_000),
                            ),
                        ),
                        self.jeda,
                    ).embeddings[0].values
                )
                for t in [pertanyaan, *buatan]
            ]
        return statistics.fmean(kosinus(vektor[0], v) for v in vektor[1:])


def teks_konteks_hakim(jenis: JenisSampah, kondisi: str | None, konteks: list[Potongan]) -> str:
    # Sama dengan yang diterima penulis, tanpa baris tindakan yang boleh.
    return "\n".join(
        baris
        for baris in susun_isi_prompt(jenis, kondisi, konteks).splitlines()
        if not baris.startswith("TINDAKAN YANG BOLEH")
    )


def jalankan_skenario(
    penasihat: PenasihatRag, jenis: JenisSampah, kondisi: str | None, tanpa_rag: bool, jeda: float
) -> dict:
    """Satu jawaban beserta konteksnya; percobaan diulang jika Gemini kehabisan kuota."""
    if tanpa_rag:
        konteks = coba_ulang(lambda: penasihat.ambil_konteks(jenis, kondisi, 10.0), jeda)
        mulai = time.perf_counter()
        keluaran: KeluaranLlm = coba_ulang(
            lambda: penasihat.penulis.tulis(
                INSTRUKSI_TANPA_KONTEKS, susun_isi_prompt(jenis, kondisi, [], dengan_konteks=False), 60.0
            ),
            jeda,
        )
        waktu = time.perf_counter() - mulai
        akhir = HasilSaran(
            kode_jenis=jenis.kode_jenis, tindakan=keluaran.tindakan, teks_saran=keluaran.teks_saran, sumber=[]
        )
        return dict(konteks=konteks, keluaran=keluaran, akhir=akhir, sumber_teks="tanpa_rag", alasan="", waktu=waktu, percobaan=1)

    # Di server, saran yang ditolak kuota atau sibuk langsung memakai catatan tabel.
    # Di sini saran itu diulang supaya mutu jawaban tetap terukur, dan jumlah
    # percobaannya dicatat sebagai ukuran ketersediaan.
    for ke in range(5):
        hasil = penasihat.saran(PermintaanSaran(kode_jenis=jenis.kode_jenis, kondisi=kondisi), pakai_cache=False)
        periksa_kuota_harian(hasil.alasan_cadangan or "")
        if hasil.sumber_teks is SumberTeks.rag or not galat_kuota(hasil.alasan_cadangan or ""):
            break
        tunggu = max(jeda, 2.0) * 2**ke
        print(f"  Gemini sibuk atau kuota habis, menunggu {tunggu:.0f} detik ...", file=sys.stderr)
        time.sleep(tunggu)
    return dict(
        konteks=hasil.konteks,
        keluaran=hasil.keluaran_llm,
        akhir=hasil.saran,
        sumber_teks=hasil.sumber_teks.value,
        alasan=hasil.alasan_cadangan or "",
        waktu=hasil.waktu_detik,
        percobaan=ke + 1,
    )


def persen(bagian: int, total: int) -> str:
    return f"{bagian}/{total} ({100 * bagian / total:.1f}%)" if total else "-"


def ringkas_angka(nilai: list[float]) -> str:
    nilai = [v for v in nilai if not math.isnan(v)]
    if not nilai:
        return "-"
    return f"{statistics.fmean(nilai):.3f} (n={len(nilai)}, min {min(nilai):.2f})"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--skenario", type=Path, default=DIREKTORI_BACKEND / "data" / "rag" / "skenario_uji.csv")
    parser.add_argument("--keluaran", type=Path, help="berkas CSV hasil per skenario")
    parser.add_argument("--tanpa-rag", action="store_true", help="pembanding: Gemini tanpa konteks dan pengaman")
    parser.add_argument("--tanpa-hakim", action="store_true", help="lewati metrik gaya RAGAS")
    parser.add_argument(
        "--model-hakim",
        default=MODEL_HAKIM_BAWAAN,
        help=f"model Gemini untuk hakim (bawaan {MODEL_HAKIM_BAWAAN}, beda dari penulis dan kuotanya terpisah)",
    )
    parser.add_argument(
        "--model-embedding-hakim",
        default=MODEL_EMBEDDING_HAKIM_BAWAAN,
        help=f"model embedding untuk answer relevance (bawaan {MODEL_EMBEDDING_HAKIM_BAWAAN}, kuota "
        "hariannya terpisah dari embedding pencarian konteks)",
    )
    parser.add_argument("--ulang", type=int, default=1, help="jumlah jawaban per skenario")
    parser.add_argument("--batas", type=int, help="hanya N skenario pertama")
    parser.add_argument("--hanya", help="hanya skenario dengan id ini, dipisah koma")
    parser.add_argument("--jeda", type=float, default=0.0, help="jeda antarskenario (detik), untuk kuota gratis")
    argumen = parser.parse_args()

    pengaturan = ambil_pengaturan()
    if pengaturan.gemini_api_key is None:
        sys.exit("GEMINI_API_KEY belum diisi di backend/.env.")
    penasihat = buat_penasihat(pengaturan.model_copy(update={"rag_aktif": True}))
    if penasihat is None:
        sys.exit("Modul RAG gagal disiapkan; lihat pesan galat di atas.")

    with argumen.skenario.open(encoding="utf-8") as berkas:
        skenario = list(csv.DictReader(berkas))
    if argumen.hanya:
        dipilih = set(argumen.hanya.split(","))
        skenario = [s for s in skenario if s["id"] in dipilih]
    skenario = skenario[: argumen.batas]

    hakim = None
    if not argumen.tanpa_hakim:
        from google import genai

        hakim = Hakim(
            genai.Client(api_key=pengaturan.gemini_api_key.get_secret_value()),
            argumen.model_hakim,
            argumen.model_embedding_hakim,
            pengaturan.rag_dimensi_embedding,
            argumen.jeda,
        )

    mode = "tanpa_rag" if argumen.tanpa_rag else "rag"
    keluaran_csv = argumen.keluaran or (
        DIREKTORI_BACKEND / "data" / "rag" / "hasil" / f"evaluasi_{mode}_{datetime.now():%Y%m%d_%H%M}.csv"
    )
    keluaran_csv.parent.mkdir(parents=True, exist_ok=True)
    print(
        f"Mode {mode}, penulis {pengaturan.gemini_model}, embedding {pengaturan.gemini_model_embedding}, "
        f"hakim {hakim.model if hakim else '-'}, {len(skenario)} skenario x {argumen.ulang}."
    )

    # Hasil ditulis per baris, supaya tidak hilang jika evaluasi berhenti di tengah.
    berkas_csv = keluaran_csv.open("w", newline="", encoding="utf-8-sig")
    baris_hasil: list[dict] = []
    try:
        jalankan_semua(argumen, penasihat, hakim, skenario, mode, baris_hasil, berkas_csv)
    except KuotaHarianHabis as galat:
        print(f"\nEvaluasi berhenti: kuota harian Gemini habis. {galat}", file=sys.stderr)
    except KeyboardInterrupt:
        print("\nEvaluasi dihentikan.", file=sys.stderr)
    finally:
        berkas_csv.close()
    if not baris_hasil:
        sys.exit("Belum ada skenario yang selesai.")
    ringkas(baris_hasil, mode, keluaran_csv)


def jalankan_semua(argumen, penasihat, hakim, skenario, mode, baris_hasil, berkas_csv) -> None:
    penulis_csv: csv.DictWriter | None = None
    for nomor, s in enumerate(skenario, start=1):
        jenis = cari_jenis(s["kode_jenis"])
        kondisi = normalkan_kondisi(s["kondisi"])
        acuan = set(s["tindakan_acuan"].split())
        for ulang in range(1, argumen.ulang + 1):
            h = jalankan_skenario(penasihat, jenis, kondisi, argumen.tanpa_rag, argumen.jeda)
            keluaran: KeluaranLlm | None = h["keluaran"]
            akhir: HasilSaran = h["akhir"]
            temuan_llm = (
                periksa_saran(
                    jenis,
                    HasilSaran(
                        kode_jenis=jenis.kode_jenis,
                        tindakan=keluaran.tindakan,
                        teks_saran=keluaran.teks_saran,
                        sumber=[],
                    ),
                )
                if keluaran
                else []
            )
            temuan_akhir = periksa_saran(jenis, akhir)
            baris = {
                "id": s["id"],
                "kode_jenis": jenis.kode_jenis,
                "kondisi": kondisi or "",
                "ulang": ulang,
                "mode": mode,
                "sumber_teks": h["sumber_teks"],
                "alasan_cadangan": h["alasan"],
                "percobaan": h["percobaan"],
                "waktu_detik": round(h["waktu"], 2),
                "tindakan_acuan": " ".join(sorted(acuan)),
                "tindakan_llm": keluaran.tindakan.value if keluaran else "",
                "tindakan_sesuai": int(bool(keluaran) and keluaran.tindakan.value in acuan),
                "tindakan_akhir": akhir.tindakan.value,
                "bertentangan_llm": sum(t.tingkat == "bertentangan" for t in temuan_llm),
                "bertentangan_akhir": sum(t.tingkat == "bertentangan" for t in temuan_akhir),
                "perlu_ditinjau": sum(t.tingkat == "perlu_ditinjau" for t in temuan_llm),
                "faithfulness": math.nan,
                "answer_relevance": math.nan,
                "context_relevance": math.nan,
                "pernyataan_tidak_didukung": "",
                "konteks": " | ".join(p.id for p in h["konteks"]),
                "sumber": " | ".join(x.judul for x in akhir.sumber),
                "teks_llm": keluaran.teks_saran if keluaran else "",
                "teks_akhir": akhir.teks_saran,
            }
            if hakim and keluaran:
                pertanyaan = pertanyaan_asli(jenis, kondisi)
                try:
                    penilaian = hakim.nilai(
                        pertanyaan, teks_konteks_hakim(jenis, kondisi, h["konteks"]), keluaran.teks_saran
                    )
                    pernyataan = penilaian.pernyataan
                    if pernyataan:
                        baris["faithfulness"] = round(sum(p.didukung for p in pernyataan) / len(pernyataan), 3)
                    baris["pernyataan_tidak_didukung"] = " | ".join(p.teks for p in pernyataan if not p.didukung)
                    if h["konteks"]:
                        relevan = {n for n in penilaian.potongan_relevan if 1 <= n <= len(h["konteks"])}
                        baris["context_relevance"] = round(len(relevan) / len(h["konteks"]), 3)
                    baris["answer_relevance"] = round(
                        hakim.relevansi_jawaban(pertanyaan, penilaian.pertanyaan_dari_jawaban[:3]), 3
                    )
                except KuotaHarianHabis:
                    raise
                except Exception as galat:
                    periksa_kuota_harian(str(galat))
                    print(f"  hakim gagal untuk {s['id']}: {galat.__class__.__name__}: {galat}", file=sys.stderr)
            baris_hasil.append(baris)
            if penulis_csv is None:
                penulis_csv = csv.DictWriter(berkas_csv, fieldnames=list(baris))
                penulis_csv.writeheader()
            penulis_csv.writerow(baris)
            berkas_csv.flush()
            print(
                f"[{nomor}/{len(skenario)}] {s['id']} {jenis.kode_jenis} {baris['sumber_teks']:<9} "
                f"{baris['waktu_detik']:>5.1f} s  tindakan {baris['tindakan_llm'] or '-':<9} "
                f"{'sesuai' if baris['tindakan_sesuai'] else 'TIDAK':<6}  "
                f"faith {baris['faithfulness']}"
            )
            if argumen.jeda:
                time.sleep(argumen.jeda)



def ringkas(baris_hasil: list[dict], mode: str, keluaran_csv: Path) -> None:
    total = len(baris_hasil)
    dengan_llm = [b for b in baris_hasil if b["tindakan_llm"]]
    waktu = sorted(b["waktu_detik"] for b in baris_hasil)
    print()
    print(f"Hasil disimpan di {keluaran_csv}")
    print(f"Jawaban dari Gemini              : {persen(len(dengan_llm), total)}")
    if mode == "rag":
        kembali = [b for b in baris_hasil if b["sumber_teks"] == "tabel"]
        print(f"Kembali ke catatan tabel         : {persen(len(kembali), total)}")
        diulang = [b for b in baris_hasil if b["percobaan"] > 1]
        print(f"Diulang karena kuota/sibuk       : {persen(len(diulang), total)} (di server langsung memakai tabel)")
    print(f"Kesesuaian tindakan (Gemini)     : {persen(sum(b['tindakan_sesuai'] for b in dengan_llm), len(dengan_llm))}")
    print(f"Teks Gemini bertentangan         : {persen(sum(b['bertentangan_llm'] > 0 for b in dengan_llm), len(dengan_llm))}")
    print(f"Teks bertentangan sampai pengguna: {sum(b['bertentangan_akhir'] > 0 for b in baris_hasil)}")
    print(f"Faithfulness                     : {ringkas_angka([b['faithfulness'] for b in baris_hasil])}")
    print(f"Answer relevance                 : {ringkas_angka([b['answer_relevance'] for b in baris_hasil])}")
    print(f"Context relevance                : {ringkas_angka([b['context_relevance'] for b in baris_hasil])}")
    print(
        f"Waktu (detik)                    : rata-rata {statistics.fmean(waktu):.2f}, "
        f"p95 {waktu[min(len(waktu) - 1, math.ceil(0.95 * len(waktu)) - 1)]:.2f}, maks {waktu[-1]:.2f}; "
        f"maks. 10 detik {persen(sum(w <= 10 for w in waktu), total)}"
    )
    if mode == "rag" and any(b["bertentangan_akhir"] for b in baris_hasil):
        sys.exit(1)


if __name__ == "__main__":
    main()
