# -*- coding: utf-8 -*-
"""
Aplikasi Streamlit — Prediksi Keinginan Pindah Kerja Peserta Pelatihan
UAS Bengkel Koding Data Science

Menjalankan lokal :  streamlit run app.py
Deployment        :  Streamlit Community Cloud (main file = app.py)

Struktur repo yang dibutuhkan:
    app.py
    common.py                     (dibutuhkan untuk memuat pipeline yang berisi DataCleaner)
    requirements.txt
    artifacts/best_model.joblib
    artifacts/metadata.json
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

# Path relatif terhadap lokasi app.py -> tidak bergantung pada direktori sementara Colab
APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import common as C  # noqa: E402  (harus tersedia agar joblib dapat memuat DataCleaner)

MODEL_PATH = APP_DIR / "artifacts" / "best_model.joblib"
META_PATH = APP_DIR / "artifacts" / "metadata.json"

st.set_page_config(page_title="Prediksi Pindah Kerja", page_icon="📊", layout="wide")


# --------------------------------------------------------------------------
# Memuat model & metadata
# --------------------------------------------------------------------------
@st.cache_resource(show_spinner="Memuat model...")
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_meta():
    with open(META_PATH, encoding="utf-8") as f:
        return json.load(f)


if not MODEL_PATH.exists() or not META_PATH.exists():
    st.error("File `artifacts/best_model.joblib` atau `artifacts/metadata.json` tidak ditemukan. "
             "Jalankan notebook 01–05 di Google Colab, lalu salin kedua file tersebut ke folder `artifacts/` repo ini.")
    st.stop()

model = load_model()
meta = load_meta()

FEATURE_INFO = {
    "indeks_pembangunan_kota": "Indeks pembangunan kota tempat tinggal (skala 0–1)",
    "jam_pelatihan": "Jumlah jam pelatihan yang diselesaikan",
    "skor_tes_awal": "Skor tes awal peserta (0–100)",
    "jumlah_modul_selesai": "Jumlah modul pelatihan yang diselesaikan",
    "skor_kepuasan_kerja": "Skor kepuasan terhadap pekerjaan saat ini (30–90)",
    "persentase_kenaikan_gaji": "Persentase kenaikan gaji terakhir (%)",
    "jarak_rumah_ke_kantor_km": "Jarak rumah ke tempat kerja (km)",
    "estimasi_gaji_bulanan_juta": "Estimasi gaji bulanan (juta Rupiah)",
    "lama_pengalaman_thn": "Total lama pengalaman kerja (tahun)",
    "jeda_pindah_kerja_thn": "Selisih tahun antara pekerjaan sebelumnya dan pekerjaan saat ini",
    "jenis_kelamin": "Jenis kelamin peserta",
    "pengalaman_relevan": "Memiliki pengalaman relevan atau tidak",
    "status_kuliah": "Status perkuliahan peserta",
    "pendidikan": "Jenjang pendidikan terakhir",
    "jurusan": "Bidang jurusan pendidikan",
    "ukuran_perusahaan": "Jumlah karyawan di perusahaan saat ini",
    "tipe_perusahaan": "Jenis perusahaan tempat bekerja saat ini",
    "sumber_info": "Sumber peserta mengetahui program",
    "kegiatan_ekstrakurikuler": "Kegiatan ekstrakurikuler peserta",
    "akses_lamaran_linkedin": "Seberapa sering peserta mengakses lowongan kerja di LinkedIn",
    "sertifikasi_it": "Sertifikasi IT yang dimiliki peserta",
}
LABEL = {k: k.replace("_", " ").title() for k in FEATURE_INFO}


# --------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------
st.sidebar.header("Pengaturan")
threshold = st.sidebar.slider("Threshold keputusan (kelas 1 = ingin pindah)", 0.10, 0.90, 0.50, 0.05)
st.sidebar.markdown("---")
st.sidebar.markdown(f"**Model:** {meta['best_model_name']}")
st.sidebar.markdown(f"**Skenario:** {meta['best_scenario']}")
m = meta["metrics_test"]
st.sidebar.markdown(f"**F1 (data uji):** {m['F1-Score']:.3f}")
st.sidebar.markdown(f"**ROC-AUC (data uji):** {m['ROC-AUC']:.3f}")

st.title("📊 Prediksi Keinginan Pindah Kerja")
st.caption("Memprediksi apakah peserta pelatihan Data Science berpotensi sedang mencari pekerjaan baru. "
           "Pipeline (pembersihan → encoding → model) tersimpan utuh sehingga input mentah dapat langsung diprediksi.")

tab1, tab2, tab3, tab4 = st.tabs(["Prediksi Individual", "Prediksi Batch (CSV)", "Tentang Model", "Penjelasan Fitur"])


def predict(frame: pd.DataFrame):
    prob = model.predict_proba(frame[meta["input_features"]])[:, 1]
    return prob, (prob >= threshold).astype(int)


# --------------------------------------------------------------------------
# Tab 1 — Prediksi individual
# --------------------------------------------------------------------------
with tab1:
    st.subheader("Input Data Peserta")
    ranges = meta["numeric_ranges"]
    opts = meta["categorical_options"]
    values = {}

    st.markdown("**Faktor pekerjaan & kepuasan**")
    c1, c2, c3 = st.columns(3)
    with c1:
        r = ranges["skor_kepuasan_kerja"]
        values["skor_kepuasan_kerja"] = st.slider(LABEL["skor_kepuasan_kerja"], 30.0, 90.0, float(round(r["median"], 1)), 0.5,
                                                  help=FEATURE_INFO["skor_kepuasan_kerja"])
        r = ranges["estimasi_gaji_bulanan_juta"]
        values["estimasi_gaji_bulanan_juta"] = st.number_input(LABEL["estimasi_gaji_bulanan_juta"], 0.0, 100.0,
                                                               float(round(r["median"], 1)), 0.5,
                                                               help=FEATURE_INFO["estimasi_gaji_bulanan_juta"])
    with c2:
        r = ranges["persentase_kenaikan_gaji"]
        values["persentase_kenaikan_gaji"] = st.slider(LABEL["persentase_kenaikan_gaji"], 0.0, 20.0,
                                                       float(round(r["median"], 1)), 0.5,
                                                       help=FEATURE_INFO["persentase_kenaikan_gaji"])
        values["akses_lamaran_linkedin"] = st.selectbox(LABEL["akses_lamaran_linkedin"], opts["akses_lamaran_linkedin"],
                                                        help=FEATURE_INFO["akses_lamaran_linkedin"])
    with c3:
        values["lama_pengalaman_thn"] = st.selectbox(LABEL["lama_pengalaman_thn"], meta["lama_pengalaman_choices"],
                                                     index=meta["lama_pengalaman_choices"].index("5"),
                                                     help=FEATURE_INFO["lama_pengalaman_thn"])
        values["jeda_pindah_kerja_thn"] = st.selectbox(LABEL["jeda_pindah_kerja_thn"], meta["jeda_choices"], index=1,
                                                       help=FEATURE_INFO["jeda_pindah_kerja_thn"])

    st.markdown("**Profil perusahaan & pendidikan**")
    c1, c2, c3, c4 = st.columns(4)
    cat_layout = [
        (c1, ["pengalaman_relevan", "pendidikan", "jurusan"]),
        (c2, ["status_kuliah", "jenis_kelamin", "sertifikasi_it"]),
        (c3, ["ukuran_perusahaan", "tipe_perusahaan", "kegiatan_ekstrakurikuler"]),
        (c4, ["sumber_info"]),
    ]
    for col, names in cat_layout:
        with col:
            for n in names:
                values[n] = st.selectbox(LABEL[n], opts[n], help=FEATURE_INFO[n])

    st.markdown("**Aktivitas pelatihan & lokasi**")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        values["jam_pelatihan"] = st.number_input(LABEL["jam_pelatihan"], 0.0, 1000.0,
                                                  float(round(ranges["jam_pelatihan"]["median"], 0)), 1.0,
                                                  help=FEATURE_INFO["jam_pelatihan"])
    with c2:
        values["jumlah_modul_selesai"] = st.number_input(LABEL["jumlah_modul_selesai"], 0, 50,
                                                         int(round(ranges["jumlah_modul_selesai"]["median"])), 1,
                                                         help=FEATURE_INFO["jumlah_modul_selesai"])
    with c3:
        values["skor_tes_awal"] = st.slider(LABEL["skor_tes_awal"], 0.0, 100.0,
                                            float(round(ranges["skor_tes_awal"]["median"], 1)), 0.5,
                                            help=FEATURE_INFO["skor_tes_awal"])
    with c4:
        values["jarak_rumah_ke_kantor_km"] = st.number_input(LABEL["jarak_rumah_ke_kantor_km"], 0.0, 100.0,
                                                             float(round(ranges["jarak_rumah_ke_kantor_km"]["median"], 0)), 1.0,
                                                             help=FEATURE_INFO["jarak_rumah_ke_kantor_km"])
        values["indeks_pembangunan_kota"] = st.slider(LABEL["indeks_pembangunan_kota"], 0.0, 1.0,
                                                      float(round(ranges["indeks_pembangunan_kota"]["median"], 2)), 0.01,
                                                      help=FEATURE_INFO["indeks_pembangunan_kota"])

    if st.button("Prediksi", type="primary"):
        row = pd.DataFrame([values])
        prob, pred = predict(row)
        p = float(prob[0])
        k1, k2 = st.columns(2)
        k1.metric("Probabilitas ingin pindah kerja", f"{p * 100:.1f}%")
        k2.metric("Hasil prediksi", "Berpotensi pindah kerja (1)" if pred[0] == 1 else "Cenderung bertahan (0)")
        st.progress(min(max(p, 0.0), 1.0))
        if pred[0] == 1:
            st.warning(f"Probabilitas {p * 100:.1f}% ≥ threshold {threshold * 100:.0f}% → peserta berpotensi ingin pindah kerja.")
        else:
            st.success(f"Probabilitas {p * 100:.1f}% < threshold {threshold * 100:.0f}% → peserta cenderung bertahan.")
        with st.expander("Lihat data yang dikirim ke model"):
            st.dataframe(row.T.astype(str).rename(columns={0: "nilai"}), width="stretch")

# --------------------------------------------------------------------------
# Tab 2 — Batch
# --------------------------------------------------------------------------
with tab2:
    st.subheader("Upload CSV untuk Prediksi Massal")
    st.write("File harus memuat kolom berikut (kolom lain diabaikan, sehingga file dataset asli juga dapat dipakai):")
    st.code(", ".join(meta["input_features"]))
    up = st.file_uploader("Pilih file CSV", type=["csv"])
    if up is not None:
        batch = pd.read_csv(up)
        missing = [c for c in meta["input_features"] if c not in batch.columns]
        if missing:
            st.error(f"Kolom berikut belum ada di CSV: {missing}")
        else:
            prob, pred = predict(batch)
            out = batch.copy()
            out["prob_pindah_kerja"] = np.round(prob, 4)
            out["prediksi_pindah_kerja"] = pred
            c1, c2, c3 = st.columns(3)
            c1.metric("Jumlah baris", f"{len(out):,}")
            c2.metric("Diprediksi ingin pindah", f"{int(pred.sum()):,}")
            c3.metric("Persentase", f"{pred.mean() * 100:.1f}%")
            st.dataframe(out.head(100), width="stretch")
            st.download_button("Download hasil prediksi (CSV)", out.to_csv(index=False).encode("utf-8"),
                               file_name="hasil_prediksi_pindah_kerja.csv", mime="text/csv")

# --------------------------------------------------------------------------
# Tab 3 — Tentang model
# --------------------------------------------------------------------------
with tab3:
    st.subheader("Model Terbaik")
    st.write(f"**{meta['best_model_name']}** — skenario **{meta['best_scenario']}**.")
    st.caption(meta["selection_rule"])
    m = meta["metrics_test"]
    cols = st.columns(5)
    for c, k in zip(cols, ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]):
        c.metric(k, f"{m[k]:.3f}")

    cm = meta["confusion_matrix"]
    st.markdown("**Confusion matrix (data uji)**")
    st.dataframe(pd.DataFrame([[cm["TN"], cm["FP"]], [cm["FN"], cm["TP"]]],
                              index=["Aktual 0 (bertahan)", "Aktual 1 (ingin pindah)"],
                              columns=["Prediksi 0", "Prediksi 1"]), width="stretch")

    st.markdown("**Perbandingan 9 eksperimen**")
    exp = pd.DataFrame(meta["all_experiments"])[["Skenario", "Kategori", "Model", "Accuracy", "Precision", "Recall", "F1-Score"]]
    st.dataframe(exp.round(4), width="stretch", hide_index=True)
    st.caption("Skenario Direct memakai kolom `sudah_ajukan_resign` yang berisiko data leakage, sehingga tidak dideploy "
               "meskipun skornya tampak tinggi.")

    st.markdown("**Fitur paling berpengaruh (permutation importance)**")
    fi = pd.DataFrame(meta["feature_importance"]).set_index("fitur")["penurunan_F1"]
    st.bar_chart(fi)

# --------------------------------------------------------------------------
# Tab 4 — Penjelasan fitur
# --------------------------------------------------------------------------
with tab4:
    st.subheader("Penjelasan Fitur Input")
    st.dataframe(pd.DataFrame({"Fitur": list(FEATURE_INFO), "Keterangan": list(FEATURE_INFO.values())}),
                 width="stretch", hide_index=True)
    st.markdown("**Kolom yang tidak dipakai model:** " + ", ".join(f"`{c}`" for c in meta["dropped_columns"]) +
                " (identifier/kardinalitas tinggi atau berisiko data leakage).")
