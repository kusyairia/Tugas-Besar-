import json
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image

st.set_page_config(
    page_title="Fish Freshness AI",
    page_icon="🐟",
    layout="wide",
    initial_sidebar_state="expanded",
)

APP_DIR = Path(__file__).parent
MODEL_PATH = APP_DIR / "model" / "fish_freshness_model.keras"
LABELS_PATH = APP_DIR / "model" / "labels.json"

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Manrope:wght@500;600;700;800&display=swap');
html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
.stApp { background: #f3f7f6; }
.block-container { padding-top: 1.5rem; padding-bottom: 3rem; max-width: 1180px; }
.hero {
  background: linear-gradient(120deg, #0b2928 0%, #14544b 58%, #1e7462 100%);
  border-radius: 24px; padding: 30px 34px; color: white; margin-bottom: 24px;
  box-shadow: 0 14px 35px rgba(9, 49, 43, .15);
}
.eyebrow { color: #a7e7d5; font-size: 12px; font-weight: 800; letter-spacing: 2px; }
.hero h1 { color: white; font-family: Manrope, sans-serif; font-size: clamp(30px, 4vw, 44px); margin: 8px 0 8px; }
.hero p { color: #d5eee7; font-size: 15px; margin: 0; max-width: 680px; }
.pill { display:inline-block; border:1px solid rgba(255,255,255,.28); color:#e8fff7;
  border-radius:999px; padding:7px 12px; font-size:11px; font-weight:800; letter-spacing:1px; }
.panel {
  background:white; border:1px solid #e1ebe7; border-radius:20px; padding:22px;
  box-shadow: 0 5px 18px rgba(20, 60, 50, .045); margin-bottom:16px;
}
.panel h3 { color:#143d36; font-family:Manrope,sans-serif; margin:0 0 8px; }
.muted { color:#647873; font-size:13px; }
.metric {
  background:#f0f8f5; border:1px solid #d8eee5; border-radius:16px; padding:18px;
}
.metric-label { color:#57716a; font-size:12px; font-weight:700; text-transform:uppercase; letter-spacing:1px; }
.metric-value { color:#12634f; font-family:Manrope,sans-serif; font-size:32px; font-weight:800; margin-top:5px; }
.result-good { background:#e8f7ef; border:1px solid #bde8ce; color:#17643c; border-radius:14px; padding:15px; }
.result-bad { background:#fff1ed; border:1px solid #ffd0c4; color:#9a3824; border-radius:14px; padding:15px; }
.result-neutral { background:#f0f4f3; border:1px solid #dce7e3; color:#3d5b53; border-radius:14px; padding:15px; }
div.stButton > button {
  background: linear-gradient(90deg,#12634f,#1b8069); color:white; border:0;
  border-radius:12px; padding: .72rem 1rem; font-weight:800; width:100%;
}
div.stButton > button:hover { background:#0b5142; color:white; border:0; }
[data-testid="stFileUploader"] { background:#f8fbfa; border:1px dashed #8db9aa; border-radius:16px; padding:12px; }
footer {visibility:hidden;}
</style>
""", unsafe_allow_html=True)

def load_model():
    if not MODEL_PATH.exists():
        return None, "File model belum ditemukan."
    try:
        from tensorflow.keras.models import load_model as keras_load_model
        return keras_load_model(MODEL_PATH), None
    except Exception as exc:
        return None, f"Model gagal dibuka: {exc}"

def load_labels():
    if not LABELS_PATH.exists():
        return None, "File label belum ditemukan."
    try:
        data = json.loads(LABELS_PATH.read_text(encoding="utf-8"))
        classes = data.get("classes")
        if not isinstance(classes, list) or not classes:
            return None, "Format labels.json tidak valid."
        return [str(label) for label in classes], None
    except Exception as exc:
        return None, f"File label gagal dibuka: {exc}"

def prepare_image(image, target_size=(224, 224)):
    image = image.convert("RGB").resize(target_size)
    arr = np.asarray(image, dtype=np.float32) / 255.0
    return np.expand_dims(arr, axis=0)

def prediction_to_result(model, image, labels):
    x = prepare_image(image)
    pred = np.asarray(model.predict(x, verbose=0))
    scores = pred[0].astype(float).ravel()
    if len(scores) == 1:
        confidence = float(scores[0])
        idx = 1 if confidence >= 0.5 else 0
        confidence = confidence if idx == 1 else 1 - confidence
    else:
        idx = int(np.argmax(scores))
        confidence = float(scores[idx])
    label = labels[idx] if idx < len(labels) else f"Kelas {idx}"
    return label, max(0.0, min(1.0, confidence)), scores

with st.sidebar:
    st.markdown("## 🐟 Fish Freshness AI")
    st.caption("Klasifikasi kesegaran berdasarkan citra mata ikan")
    page = st.radio("NAVIGASI", ["Deteksi Ikan", "Informasi Dataset", "Panduan Penggunaan"])
    st.divider()
    if MODEL_PATH.exists():
        st.success("File model ditemukan")
    else:
        st.warning("Model belum dipasang")
    st.caption("Model CNN harus disimpan di folder `model/`.")

st.markdown("""
<div class="hero">
  <div style="display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap">
    <div class="eyebrow">FISH FRESHNESS AI · COMPUTER VISION</div>
    <span class="pill">AI SYSTEM</span>
  </div>
  <h1>Deteksi Kesegaran Ikan</h1>
  <p>Sistem klasifikasi kesegaran berbasis foto close-up mata ikan. Unggah gambar mata ikan untuk memperoleh prediksi dari model yang telah dilatih.</p>
</div>
""", unsafe_allow_html=True)

if page == "Deteksi Ikan":
    left, right = st.columns([1.05, .95], gap="large")
    with left:
        st.markdown('<div class="panel"><h3>📤 Unggah Foto Mata Ikan</h3><div class="muted">Gunakan close-up mata ikan yang jelas, format JPG, JPEG, atau PNG.</div></div>', unsafe_allow_html=True)
        uploaded = st.file_uploader("Pilih foto mata ikan", type=["jpg", "jpeg", "png"], label_visibility="collapsed")
        image = None
        if uploaded:
            try:
                image = Image.open(uploaded)
                image.verify()
                uploaded.seek(0)
                image = Image.open(uploaded)
                st.image(image, caption="Foto mata ikan yang diunggah", use_container_width=True)
            except (Image.UnidentifiedImageError, OSError, ValueError):
                st.error("Gambar tidak dapat dibaca. Pilih file JPG, JPEG, atau PNG yang tidak rusak.")
        else:
            st.markdown('<div class="panel" style="text-align:center;padding:48px 18px"><div style="font-size:48px">🐟</div><h3>Belum ada gambar</h3><div class="muted">Foto close-up mata ikan yang dipilih akan tampil di sini.</div></div>', unsafe_allow_html=True)
        run = st.button("🔍 ANALISIS GAMBAR IKAN", disabled=uploaded is None or image is None)
    with right:
        st.markdown('<div class="panel"><h3>📊 Hasil Prediksi</h3><div class="muted">Hasil akan ditampilkan setelah gambar dianalisis.</div></div>', unsafe_allow_html=True)
        if run and uploaded:
            model, error = load_model()
            if error:
                st.error(error)
                st.info("Pasang model terlatih bernama `fish_freshness_model.keras` ke folder `model/`. Aplikasi tidak menampilkan prediksi contoh agar hasil tidak menyesatkan.")
            else:
                labels, label_error = load_labels()
                if label_error:
                    st.error(label_error)
                    st.info("Pasang file `labels.json` yang berisi daftar kelas pada folder `model/`.")
                else:
                    try:
                        label, confidence, scores = prediction_to_result(model, image, labels)
                        normalized = label.lower().replace("_", " ")
                        is_fresh = "segar" in normalized and "tidak" not in normalized and "non" not in normalized
                        css = "result-good" if is_fresh else ("result-bad" if "segar" in normalized else "result-neutral")
                        st.markdown(f'<div class="{css}"><b>Hasil klasifikasi</b><h2 style="margin:7px 0">{label}</h2><span>Tingkat keyakinan model</span><h1 style="margin:3px 0">{confidence*100:.2f}%</h1></div>', unsafe_allow_html=True)
                        st.progress(confidence)
                        st.markdown("#### Nilai prediksi")
                        for i, score in enumerate(scores):
                            name = labels[i] if i < len(labels) else f"Kelas {i}"
                            st.write(f"**{name}** — {score*100:.2f}%")
                        st.caption("Persentase merupakan skor keluaran model, bukan jaminan keamanan pangan.")
                    except Exception as exc:
                        st.error(f"Prediksi gagal dilakukan: {exc}")
        else:
            st.markdown('<div class="panel" style="min-height:230px"><div style="font-size:34px">🧪</div><h3>Menunggu analisis</h3><p class="muted">Unggah gambar, lalu tekan tombol Analisis Gambar Ikan. Hasil asli hanya muncul jika model terlatih sudah dipasang.</p></div>', unsafe_allow_html=True)
        st.markdown('<div class="metric"><div class="metric-label">Sistem</div><div class="metric-value" style="font-size:22px">CNN Image Classifier</div><div class="muted">Input gambar · preprocessing · prediksi</div></div>', unsafe_allow_html=True)

elif page == "Informasi Dataset":
    st.markdown('<div class="panel"><h3>📚 Informasi Dataset</h3><p class="muted">Ringkasan berdasarkan dokumen Dataset Deteksi Ikan Segar Kelompok 2.</p></div>', unsafe_allow_html=True)
    c1,c2,c3 = st.columns(3)
    c1.metric("Jumlah citra", "100")
    c2.metric("Format", "JPEG")
    c3.metric("Kondisi pada dataset awal", "Segar")
    st.markdown("### Kategori morfologi yang tercatat")
    st.write("Tongkol · Kembung · Layang/selar · Bawal putih · Udang")
    st.info("Seratus foto lokal ini menunjukkan ikan segar utuh dan tidak dipakai untuk training. Model aplikasi memakai dataset FFE terpisah yang berisi foto close-up mata ikan.")
    st.markdown("### Informasi pengambilan citra")
    st.write("- Lokasi: Pasar Beureunuen, Kecamatan Mutiara, Kabupaten Pidie, Aceh.")
    st.write("- Tanggal: 17 November 2026.")
    st.write("- Kamera: iPhone 13, berdasarkan laporan dataset.")
    st.write("- Latar: tarp biru dan plastik oranye/terakota.")
    st.write("- Resolusi dominan: 960 × 1280 dan 1280 × 960 piksel.")
    st.markdown("### Sumber dataset")
    st.markdown("[Folder dataset Kelompok 2 di Google Drive](https://drive.google.com/drive/folders/1Q-Cq_FpY4xudxzxq8l-CEWocAJncasWY?usp=sharing)")

else:
    st.markdown('<div class="panel"><h3>🧭 Panduan Penggunaan</h3><p class="muted">Langkah menggunakan aplikasi Fish Freshness AI.</p></div>', unsafe_allow_html=True)
    steps = [
        ("01", "Buka menu Deteksi Ikan", "Pilih menu Deteksi Ikan pada navigasi sebelah kiri."),
        ("02", "Unggah foto mata ikan", "Pilih foto close-up mata ikan yang jelas, berformat JPG, JPEG, atau PNG."),
        ("03", "Jalankan analisis", "Tekan tombol Analisis Gambar Ikan."),
        ("04", "Lihat hasil", "Aplikasi menampilkan kelas prediksi, skor keyakinan, dan skor tiap kelas."),
    ]
    for number, title, desc in steps:
        st.markdown(f'<div class="panel"><b style="color:#16836a">{number} · {title}</b><div class="muted">{desc}</div></div>', unsafe_allow_html=True)
    st.info("Model dilatih memakai dataset citra mata ikan, bukan foto ikan utuh. Hasilnya merupakan estimasi visual dan bukan jaminan keamanan pangan.")
