# Hasil Pengujian Black-Box: FISH FRESHNESS AI

**Tanggal pengujian:** 12 Desember 2026
**Lingkungan:** Windows; Streamlit `127.0.0.1:8501`; Python pada virtual environment proyek
**Model:** `model/fish_freshness_model.keras`
**Label:** `model/labels.json`
**Metrik holdout awal model:** akurasi 60,55%; loss 0,8516

## Ringkasan

Pengujian dilakukan melalui browser pada aplikasi Streamlit yang benar-benar dijalankan. Pengujian mencakup navigasi, unggah format gambar, prediksi model asli, batas ukuran, simulasi file model/label hilang, gambar rusak, dan navigasi antarhalaman.

Pengujian menemukan dua bug aplikasi:

1. Gambar rusak menimbulkan traceback `PIL.UnidentifiedImageError`.
2. `labels.json` hilang tidak ditangani; aplikasi menampilkan label salah dan `Kelas 2`.

Kedua bug diperbaiki, lalu kasusnya diuji ulang melalui browser dan dinyatakan VALID.

## Tabel Pengujian

| ID Uji | Skenario Pengujian | Input Data | Hasil yang Diharapkan | Hasil Aktual | Status |
|---|---|---|---|---|---|
| TC-01 | Membuka halaman aplikasi | `http://127.0.0.1:8501` | Halaman utama dan menu navigasi tampil | HTTP 200; judul "Fish Freshness AI" dan halaman Deteksi Ikan tampil | VALID |
| TC-02 | Membuka menu Deteksi Ikan | Klik "Deteksi Ikan" | Form unggah foto, tombol analisis, dan panel hasil tampil | Form unggah, tombol analisis, serta panel menunggu analisis tampil | VALID |
| TC-03 | Membuka menu Informasi Dataset | Klik "Informasi Dataset" | Ringkasan dataset dan informasi pengambilan citra tampil | Jumlah citra 100, format JPEG, kondisi Segar, kategori morfologi, dan sumber dataset tampil | VALID |
| TC-04 | Membuka menu Panduan Penggunaan | Klik "Panduan Penggunaan" | Empat langkah penggunaan tampil | Empat langkah penggunaan dan batasan model ditampilkan | VALID |
| TC-05 | Upload gambar JPG | `test_image.jpg` | JPG diterima dan pratinjau tampil | File JPG diterima dan pratinjau ditampilkan | VALID |
| TC-06 | Upload gambar JPEG | `test_image.jpeg`, 466,1 KB | JPEG diterima dan pratinjau tampil | File JPEG diterima dan pratinjau ditampilkan | VALID |
| TC-07 | Upload gambar PNG | `test_image.png`, 1,9 MB | PNG diterima dan pratinjau tampil | File PNG diterima dan pratinjau ditampilkan | VALID |
| TC-08 | Upload format tidak didukung | File PDF | Uploader menolak PDF dan menampilkan pesan format | `unsupported.pdf` ditolak: "Error: application/pdf files are not allowed." | VALID |
| TC-09 | Upload gambar mendekati batas 200 MB | JPG berukuran 181,7 MB | File mendekati batas diterima atau ditolak secara jelas | File 181,7 MB diterima, pratinjau tampil, dan analisis menghasilkan prediksi | VALID |
| TC-10 | Menjalankan proses deteksi | PNG dan tombol analisis | Model memproses gambar dan menghasilkan keluaran | Model memproses gambar; prediksi asli muncul sebagai "Sangat Segar" | VALID |
| TC-11 | Menampilkan hasil prediksi | Gambar berhasil diproses | Kelas prediksi ditampilkan | Hasil klasifikasi "Sangat Segar" ditampilkan | VALID |
| TC-12 | Menampilkan confidence score | Keluaran model | Keyakinan prediksi dalam persen ditampilkan | Keyakinan ditampilkan sebagai 89,24% pada pengujian PNG | VALID |
| TC-13 | Menampilkan skor setiap kelas | Keluaran model tiga kelas | Skor ketiga kelas ditampilkan | Sangat Segar 89,24%, Segar 4,75%, Tidak Segar 6,01% ditampilkan | VALID |
| TC-14 | Menguji model tidak tersedia | Nama model diganti sementara | Pesan model tidak ditemukan tampil; tidak ada prediksi contoh | Sidebar menampilkan "Model belum dipasang"; hasil menampilkan pesan file model belum ditemukan dan instruksi pemasangan | VALID |
| TC-15 | Menguji labels.json tidak tersedia | Nama label diganti sementara | Pesan label tidak ditemukan tampil; tidak ada prediksi palsu | Pengujian awal TIDAK VALID karena menampilkan label salah. Setelah perbaikan, pesan "File label belum ditemukan." tampil dan prediksi dihentikan | VALID |
| TC-16 | Mengunggah gambar rusak | JPG rusak berukuran 22 B | Pesan gambar rusak tampil tanpa traceback aplikasi | Pengujian awal TIDAK VALID karena traceback PIL tampil. Setelah perbaikan, pesan gambar tidak dapat dibaca tampil dan tombol analisis dinonaktifkan | VALID |
| TC-17 | Navigasi antarhalaman | Deteksi Ikan -> Informasi Dataset -> Panduan Penggunaan -> Deteksi Ikan | Semua halaman dapat dibuka kembali tanpa error | Siklus navigasi berhasil melalui sidebar dan halaman Deteksi Ikan kembali ditampilkan | VALID |

## Jumlah dan Persentase

- VALID: 17
- TIDAK VALID: 0 setelah pengujian ulang
- BLOCKED: 0
- NOT TESTED: 0
- Jumlah kasus benar-benar dijalankan: 17
- Persentase keberhasilan pengujian: **100%**

Catatan: dua bug sempat tidak valid pada pengujian awal, lalu diperbaiki dan hasilnya dinyatakan VALID setelah pengujian ulang.

## Daftar Bug dan Perbaikan

### BUG-01: Gambar rusak menyebabkan traceback

- **Penyebab:** `Image.open(uploaded)` dipanggil tanpa penanganan exception.
- **Gejala:** Streamlit menampilkan traceback `PIL.UnidentifiedImageError`.
- **Perbaikan:** Menambah verifikasi gambar dengan `verify()`, menangani `UnidentifiedImageError`, `OSError`, dan `ValueError`, menampilkan pesan berbahasa Indonesia, serta menonaktifkan tombol analisis.
- **Bukti:** `screenshots/TC16_corrupt_image.png` dan `screenshots/TC16_corrupt_image_fixed.png`.

### BUG-02: labels.json hilang menghasilkan label salah

- **Penyebab:** `load_labels()` mengembalikan fallback dua kelas lama.
- **Gejala:** Saat labels hilang, model tiga kelas ditampilkan sebagai `Segar`, `Tidak Segar`, dan `Kelas 2`.
- **Perbaikan:** `load_labels()` sekarang memerlukan file dan daftar `classes` yang valid. Saat gagal, aplikasi menampilkan pesan error dan tidak menjalankan prediksi.
- **Bukti:** `screenshots/TC15_labels_missing.png` dan `screenshots/TC15_labels_missing_fixed.png`.

## Screenshot Bukti

1. [Halaman utama dan Deteksi Ikan](screenshots/TC01_TC02_home.png)
2. [Informasi Dataset](screenshots/TC03_informasi_dataset.png)
3. [Panduan Penggunaan](screenshots/TC04_panduan_penggunaan.png)
4. [Upload JPG](screenshots/TC05_jpg_uploaded.png)
5. [Upload JPEG](screenshots/TC06_jpeg_uploaded.png)
6. [Upload PNG](screenshots/TC07_png_uploaded.png)
7. [PDF ditolak](screenshots/TC08_pdf_rejected.png)
8. [File mendekati batas 200 MB](screenshots/TC09_large_image.png)
9. [Prediksi file mendekati batas](screenshots/TC09_large_image_prediction.png)
10. [Prediksi awal dan skor kelas](screenshots/TC10_TC11_TC12_TC13_prediction.png)
11. [Prediksi ulang setelah perbaikan](screenshots/TC10_TC11_TC12_TC13_prediction_fixed.png)
12. [Simulasi model hilang](screenshots/TC14_model_missing.png)
13. [labels.json hilang sebelum perbaikan](screenshots/TC15_labels_missing.png)
14. [labels.json hilang setelah perbaikan](screenshots/TC15_labels_missing_fixed.png)
15. [Gambar rusak sebelum perbaikan](screenshots/TC16_corrupt_image.png)
16. [Gambar rusak setelah perbaikan](screenshots/TC16_corrupt_image_fixed.png)
17. [Navigasi siklus akhir](screenshots/TC17_navigation_cycle.png)

## Kesimpulan

Aplikasi sudah layak digunakan untuk alur utama: halaman dan navigasi berjalan, format gambar yang didukung diterima, PDF ditolak, file mendekati batas 200 MB diterima, model menghasilkan confidence dan skor tiap kelas, serta simulasi file model ditangani dengan pesan yang jelas.

Bug gambar rusak dan label hilang telah diperbaiki. Seluruh 17 skenario yang dijalankan dinyatakan VALID setelah pengujian ulang. Rekomendasi lanjutan adalah menambah pengujian pada perangkat/mesh dengan validasi dataset mata ikan yang lebih besar, karena metrik holdout model saat ini adalah 60,55%.
