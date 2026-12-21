# Sumber basis pengetahuan RAG

Berkas di folder ini adalah sumber basis pengetahuan untuk POST /saran (Rancangan Integrasi Bagian 5, Keputusan 4). Saat server mulai, `app/services/basis_pengetahuan.py` membaca semua berkas `.md` di sini dan menambahkan satu potongan per jenis dari `data/jenis_sampah.csv`. Berkas yang formatnya salah, kode jenis yang tidak ada, atau kode yang kelompoknya tidak tercantum membuat server gagal mulai, supaya kesalahan langsung ketahuan. Jika ada `GEMINI_API_KEY`, potongan itu diindeks ke ChromaDB di `data/chroma` (tidak di-commit), dan indeks dibangun ulang otomatis setiap kali isi folder ini berubah.

Untuk melihat potongan mana yang dipakai setiap jenis, jalankan `python scripts/periksa_basis_pengetahuan.py` dari folder `backend/`.

## Aturan isi

- Teks disalin dari dokumen resmi yang tercantum di kepala berkas, bukan ditulis ulang dengan kata sendiri. Kesalahan OCR yang jelas sudah dibetulkan, misalnya "83" menjadi "B3" dan "uiang" menjadi "ulang".
- Hanya pasal atau bagian yang membantu warga menyiapkan sampah yang diambil. Pasal tentang kelembagaan, anggaran, atau kewajiban pemerintah tidak disalin.
- PDF aslinya diunduh ke `data/rag/sumber_mentah/`, yang tidak di-commit. SHA-256 di kepala berkas adalah sidik berkas yang dipakai saat menyalin. Halaman web tidak punya sidik karena isinya bisa berubah, jadi yang dicatat adalah tanggal aksesnya.

## Format

```
---
id: ingub_5_2026
judul: Judul lengkap dokumen
singkatan: Ingub 5/2026
tautan: https://...
diakses: 2026-12-17
sha256: ...            (opsional, hanya untuk PDF)
---

## Rujukan di dalam dokumen, misalnya Pasal 12 ayat (1)
kelompok: organik anorganik      (kelompok jenis menurut Tabel 4.1; "semua" untuk kesembilannya)
kode_jenis: AN01 AN05            (opsional; kosongkan jika berlaku untuk seluruh kelompok)
tautan: https://...              (opsional; menggantikan tautan dokumen untuk bagian ini)

Teks pasal, apa adanya.
```

Untuk artikel web, kalimat yang tidak membahas cara membuang (misalnya sambutan pejabat) dilewati, tetapi kalimat yang diambil tidak diubah.

### Ide daur ulang (ditambahkan 21 Desember 2026)

Fitur **Daur ulang sendiri** (`GET /daur-ulang/{kode_jenis}` dan `POST /daur-ulang/tanya`) memakai bagian yang punya baris `ide:`, yaitu nama barang hasil olahan, misalnya `ide: Celengan hewan dari botol plastik`. Bagian-bagian dengan `ide` yang sama dalam satu berkas digabung menjadi satu ide. Teks bagian ide boleh berupa paragraf berlabel, dan aplikasi menampilkannya sebagai daftar:

- `Persiapan bahan:` berisi langkah bernomor (`1. ... 2. ...`).
- `Alat dan bahan:` berisi butir yang dipisah titik koma.
- `Cara membuat:` berisi langkah bernomor.
- `Catatan:` berisi teks biasa.

Bagian ide tanpa label, seperti panduan kompos, tampil sebagai uraian. Daftar alat dan bahan yang di PDF berupa dua kolom boleh ditulis berurutan dengan titik koma, tetapi kata-katanya tidak diubah.

Kepala berkas boleh berisi `penggunaan: daur_ulang`. Potongan dari berkas seperti itu hanya dipakai fitur daur ulang dan tidak ikut di `/saran`. Tujuannya agar ide kerajinan tidak mengubah saran penanganan yang sudah dievaluasi. Bawaan `penggunaan` adalah `saran`: potongannya dipakai `/saran`, dan bagian ber-`ide` juga dipakai fitur daur ulang, seperti panduan kompos.

Sumber daur ulang yang dipakai:

- **`prakarya_kerajinan_viii_2022.md`**: Buku Panduan Guru Prakarya: Kerajinan Kelas VIII (Kemendikbudristek, 2022). PDF-nya diunduh dari salinan di repositori kampus, karena situs buku resmi tidak dapat diakses saat itu.
- **`eco_enzyme_brmp_jateng.md`**: panduan eco-enzyme dari BRMP Jawa Tengah, Kementerian Pertanian.

Keduanya perlu dinilai Reza kelayakannya sebagai rujukan. Jenis yang aman diolah sendiri tetapi belum punya sumber adalah AN02, AN04, AN06–AN11, AN14, AN15, AN17, AN18, TK02, dan LN04.

Retrieval mencari potongan dengan filter `kode_jenis` lebih dulu. Jika hasilnya kurang dari tiga potongan, pencarian diperluas ke potongan dengan filter `kelompok` (Bagian 5). Karena itu, beri `kode_jenis` hanya jika pasal itu menyebut benda yang memang termasuk jenis tersebut.

## Yang perlu dicek Reza

Pemetaan `kelompok` dan `kode_jenis` di sini masih draf. Statusnya sama dengan `data/pemetaan_yolo.csv`: perlu dicek sebelum hasil evaluasi dipakai di laporan. Ada dua hal yang perlu dibahas dengan tim:

- **Bekas kemasan kosmetik dan obat.** Lampiran I Permen LHK 9/2024 memasukkan keduanya ke sampah yang mengandung B3. Sebaliknya, tabel 58 jenis mengikuti Ingub 5/2026: botol sampo dan sabun (AN08) dibawa ke bank sampah, sedangkan obat kedaluwarsa (LN02) dibawa ke TPS dengan anjuran mengembalikannya ke apotek. Potongan itu tidak ditandai ke AN08 supaya saran tidak bertentangan dengan tujuan setor.
- **Penandaan LN02.** Potongan B3 kedaluwarsa dari PP 27/2020 dan Permen LHK 9/2024 ditandai ke LN02 hanya lewat kelompok, tidak lewat kode jenis.

### Sumber praktis (ditambahkan 17 Desember 2026)

Evaluasi pertama menunjukkan peraturan saja tidak cukup untuk menjawab kondisi seperti "power bank menggembung" atau "termometer pecah". Karena itu ditambahkan tiga sumber praktis berikut, yang perlu dinilai Reza kelayakannya sebagai rujukan laporan:

- **`panduan_epa.md`**: panduan rumah tangga dari United States Environmental Protection Agency, dalam bahasa Inggris. Isinya:
  - raksa tumpah dari termometer (B308);
  - lampu fluoresen pecah (B301);
  - baterai, terutama litium (EK05, EK06, dan perangkat berbaterai);
  - persiapan elektronik sebelum disetor;
  - bahan berbahaya rumah tangga (B303–B306, B309);
  - oli bekas (B309).

  Panduan resmi setara dari pemerintah Indonesia belum ditemukan. Kalimat yang membolehkan membuang ke sampah rumah tangga biasa tidak diambil, karena di Jakarta tujuannya mengikuti tabel 58 jenis.
- **`se_menlhk_3_2021.md`**: ringkasan resmi DLHK Banten atas SE Menteri LHK Nomor 3 Tahun 2021 untuk masker (RS03). Naskah SE dari KLHK belum ditemukan. Isinya terkait Covid-19, jadi perlu diputuskan apakah tetap dipakai untuk masker bekas orang sakit secara umum.
- **`kompos_dlh_pidie_jaya.md`**: panduan kompos dengan compost bag dari DLH Kabupaten Pidie Jaya (OR01–OR05). Panduan ini cocok untuk rumah tanpa halaman, tetapi bukan dari DKI Jakarta.

Pergub DKI 167/2016 tentang limbah minyak goreng sudah diperiksa, tetapi tidak dipakai, karena hanya mengatur pelaku usaha (restoran, hotel, industri), bukan rumah tangga. Minyak jelantah (LN01), tekstil (TK01, TK02), styrofoam (RS05), puntung rokok (RS08), dan pecahan kaca (AN16, RS09) masih belum punya sumber praktis.
