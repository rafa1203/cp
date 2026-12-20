# Data backend

| Berkas | Status | Isi | Sumber |
|---|---|---|---|
| `jenis_sampah.csv` | Ada | 58 jenis sampah: kode, nama, contoh, kelompok pemilahan, jenis lokasi tujuan, catatan, dasar penentuan, perlu dicek, dan deskripsi foto untuk OpenCLIP | `Daftar_Jenis_Sampah_EcoDrop.xlsx`, sheet Daftar Jenis Sampah |
| `lokasi_ecodrop.csv` | Ada | 3.127 lokasi (bank sampah 1.923, dropbox e-waste 34, collection point B3 51, TPS 1.119) di lima kota administrasi DKI Jakarta, tanpa Kepulauan Seribu | Proyek EcoDrop versi 18 November 2026; data diambil 17 November 2026 |
| `pemetaan_yolo.csv` | **Draf, perlu dicek Sandi** | Kandidat kode jenis per kelas YOLO (Tabel 4.2). Kelas residu sengaja tidak ada: OpenCLIP mencari di seluruh 58 jenis | Tabel 4.2, diisi per kode |
| `pemetaan_label_12.csv` | **Draf, perlu dicek Reza** | Kandidat kode jenis per label MobileNetV2 (Tabel 4.3), untuk pengujian pembanding | Tabel 4.3, diisi per kode |

Semua berkas dimuat dan divalidasi saat server mulai. Berkas yang rusak langsung menggagalkan start dengan pesan yang menyebut nomor barisnya.

## Format berkas pemetaan

Satu baris per pasangan label dan kode jenis. Kolom `sumber` berisi `tabel_4_2`/`tabel_4_3` jika kandidat tercantum di dokumen rancangan, atau `tambahan` jika ditambahkan saat mengisi per kode. Kandidat tambahan wajib diberi `alasan`.

Prinsip penambahan sama dengan dokumen rancangan: benda yang bahannya sama tetapi tujuannya berbeda (terutama B3 dan elektronik) dimasukkan sebagai kandidat, supaya tidak otomatis diarahkan ke bank sampah. Contohnya botol oli (B309) di kelas plastik dan charger (EK02) di kelas plastik.

Pada 180 foto TrashNet, kode yang benar menurut `pemetaan_label_12.csv` muncul di tiga saran OpenCLIP untuk 89% foto.

## Format `jenis_sampah.csv`

UTF-8, satu baris per jenis, urutan sama dengan xlsx.

| Kolom | Nilai |
|---|---|
| `kode_jenis` | AN01–AN18, EK01–EK07, EB01–EB04, B301–B309, RS01–RS09, LN01–LN04, OR01–OR05, TK01–TK02 |
| `contoh` | Dipisah koma |
| `kelompok_pemilahan` | `anorganik`, `b3`, `residu`, `organik`, `lainnya` (Ingub 5/2026) |
| `jenis_lokasi` | `bank_sampah`, `dropbox_ewaste;collection_point_b3`, `collection_point_b3`, `tps`, atau kosong untuk tanpa lokasi (arahan) |
| `catatan` | Kosong jika di xlsx tertulis `-` |
| `perlu_dicek` | `ya` atau `tidak` |
| `deskripsi_foto` | Kalimat bahasa Inggris untuk OpenCLIP, dipisah titik koma |

Kolom `kelompok` (9 kelompok per awalan kode, Tabel 4.1) tidak disimpan di berkas. Kolom ini diturunkan dari kode jenis.

Jika xlsx diubah, perbarui CSV ini juga. Backend hanya membaca CSV.

## Format `lokasi_ecodrop.csv`

UTF-8 dengan BOM, dibaca dengan `encoding="utf-8-sig"`. Kolomnya: id, id_sumber, jenis_lokasi, nama, kota, kecamatan, kelurahan, alamat, latitude, longitude, akurasi (`tepat`/`perkiraan`), keterangan, jam_buka, sumber. Untuk TPS, kolom alamat dan kelurahan kosong.

## Tidak di-commit

Indeks RAG berupa matriks numpy di memori, disusun dari dokumen sumber setiap kali server mulai (ChromaDB tidak dipakai lagi sejak 18 Desember 2026). Vektor potongan diambil dari `data/rag/semat_potongan.json` (di-commit, dibuat dengan `scripts/ekspor_semat_rag.py`) dan dari cache `data/indeks_rag/semat_potongan.json` (tidak di-commit), yang menyimpan vektor potongan yang disemat server sendiri. Di hosting, kontainer selalu mulai tanpa cache itu, jadi berkas yang di-commit mencegah semua potongan disemat ulang dan memakai kuota embedding Gemini setiap kali kontainer mulai. Vektor dipakai hanya untuk potongan yang teksnya sama persis, dengan model embedding dan dimensi yang sama.

Basis data panel admin (`data/admin/admin.sqlite3`) berisi statistik pemakaian dan perubahan lokasi yang dibuat admin. `lokasi_ecodrop.csv` tidak pernah ditulis panel admin. Perubahan disimpan terpisah, lalu diterapkan di atas CSV saat /rekomendasi dijalankan. Akibatnya, jika berkas ini dihapus, semua perubahan admin hilang dan data lokasi kembali seperti CSV.

Model OpenCLIP (`backend/models/openclip_<varian>_*`, 90–300 MB tergantung varian) juga tidak di-commit. Ada dua cara memperolehnya: salin dari penyimpanan bersama tim, atau buat ulang dengan `scripts/ekspor_openclip.py`. Skrip itu harus dijalankan ulang setiap kali kolom `deskripsi_foto` berubah.
