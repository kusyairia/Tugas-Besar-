# FISH FRESHNESS AI — Streamlit

Aplikasi web untuk mengunggah foto close-up mata ikan dan mengklasifikasikan tingkat kesegarannya.

## 1. Persyaratan
- Python 3.10–3.13.
- Koneksi internet untuk instalasi paket.
- Dataset FFE untuk melatih model.

## 2. Instalasi di Windows
Buka Command Prompt pada folder proyek, lalu jalankan:

```bash
py -m venv venv
venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 3. Unduh dataset dan latih model

Unduh dataset **Freshness of the Fish Eyes (FFE)** dari [Mendeley Data](https://data.mendeley.com/datasets/xzyx7pbr3w/1), lalu ekstrak agar folder kelas berada di dalam satu folder dataset. Jalankan training dari folder proyek:

```powershell
python train_model.py --data-dir "C:\path\ke\xzyx7pbr3w-1"
```

Training menghasilkan `model/fish_freshness_model.keras`, `model/labels.json`, dan `model/training_metrics.json`. Urutan kelas keluaran adalah `Sangat Segar`, `Segar`, `Tidak Segar`.

Model memakai MobileNetV2 dengan bobot ImageNet, input RGB 224×224 dan normalisasi yang disertakan di dalam model. Script melatih head klasifikasi lalu fine-tune beberapa lapisan terakhir. Data dibagi acak per kelas menjadi train, validasi, dan holdout test; metrik test bukan jaminan performa pada ikan atau kondisi pemotretan lain. Gunakan `--resume` untuk melanjutkan fine-tuning dari model yang sudah tersimpan.

## 4. Jalankan aplikasi

```bash
streamlit run app.py
```

Aplikasi biasanya terbuka di browser pada `http://localhost:8501`.

## 5. Batasan dan sumber dataset

Model dilatih menggunakan **Freshness of the Fish Eyes (FFE)**, yang berisi citra mata ikan dari 8 spesies dengan tiga label: Highly Fresh, Fresh, dan Not Fresh. Gunakan foto close-up mata ikan; model ini tidak divalidasi untuk foto ikan utuh dan tidak boleh dipakai sebagai jaminan keamanan pangan.

Dataset lokal proyek berisi 100 foto ikan segar utuh dan tidak digunakan untuk training model mata ikan.

Sitasi dataset: Prasetyo, E., Purbaningtyas, R., Adityo, R. D., Suciati, N., & Fatichah, C. (2022). “Combining MobileNetV1 and Depthwise Separable Convolution Bottleneck with Expansion for Classifying the Freshness of Fish Eyes.” *Information Processing in Agriculture*. https://doi.org/10.1016/j.inpa.2022.01.002. Dataset DOI: https://doi.org/10.17632/xzyx7pbr3w.1 (CC BY 4.0).

## Isi folder
- `app.py`: aplikasi Streamlit.
- `train_model.py`: pipeline training dan evaluasi model.
- `requirements.txt`: daftar pustaka Python.
- `model/`: tempat menyimpan model dan label.
