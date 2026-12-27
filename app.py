# -*- coding: utf-8 -*-
"""
Aplikasi Streamlit - Prediksi Keinginan Pindah Kerja Peserta Pelatihan
UAS Bengkel Koding Data Science

Menjalankan lokal :  streamlit run app.py
Deployment        :  Streamlit Community Cloud (main file = app.py)

Struktur repo:
    app.py
    common.py                     (dibutuhkan agar pipeline tersimpan dapat dimuat)
    requirements.txt
    artifacts/best_model.joblib
    artifacts/metadata.json

Form input dibuat otomatis dari artifacts/metadata.json, sehingga selalu sesuai dengan
fitur yang terpilih saat training di Google Colab.
"""
import datetime
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import hashlib

# Path relatif terhadap app.py -> tidak bergantung pada direktori sementara Colab
APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import common as C  # noqa: E402  (diperlukan joblib untuk memuat FeatureEngineer dkk.)

MODEL_PATH = APP_DIR / "artifacts" / "best_model.joblib"
META_PATH = APP_DIR / "artifacts" / "metadata.json"

st.set_page_config(page_title="Prediksi Pindah Kerja", page_icon="📊", layout="wide")


@st.cache_resource(show_spinner="Memuat model...")
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_meta():
    with open(META_PATH, encoding="utf-8") as f:
        return json.load(f)


if not MODEL_PATH.exists() or not META_PATH.exists():
    st.error("File `artifacts/best_model.joblib` atau `artifacts/metadata.json` tidak ditemukan. "
             "Jalankan notebook di Google Colab, lalu salin kedua file tersebut ke folder `artifacts/` repo ini.")
    st.stop()

model = load_model()
meta = load_meta()
raw_cols = meta["required_raw"]
spec = meta["raw_spec"]


def label(col):
    return col.replace("_", " ").title()


# --------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------
st.sidebar.header("Pengaturan")
threshold = st.sidebar.slider("Threshold keputusan (kelas 1 = ingin pindah)", 0.10, 0.90, 0.50, 0.05)
st.sidebar.markdown("---")
st.sidebar.markdown(f"**Model:** {meta['best_model_name']}")
st.sidebar.markdown(f"**Skenario:** {meta['best_scenario']}")
st.sidebar.markdown(f"**Penanganan imbalance:** {meta.get('best_imbalance', '-')}")
m = meta["metrics_test"]
st.sidebar.markdown(f"**F1 (data uji):** {m['F1-Score']:.3f}")
st.sidebar.markdown(f"**ROC-AUC (data uji):** {m['ROC-AUC']:.3f}")

st.title("📊 Prediksi Keinginan Pindah Kerja")
st.caption(f"Memprediksi apakah peserta pelatihan berpotensi sedang mencari pekerjaan baru, memakai "
           f"{len(meta['selected_features'])} fitur terpilih. Pembersihan dan encoding sudah menyatu dalam model, "
           f"sehingga input mentah dapat langsung diprediksi.")

page = st.sidebar.radio(
    "Navigasi",
    [
        "Prediksi Individual",
        "Prediksi Batch (CSV)",
        "Tentang Model",
        "Penjelasan Fitur"
    ]
)

def predict(frame):
    prob = model.predict_proba(frame)[:, 1]
    return prob, (prob >= threshold).astype(int)

def predict_batch(frame, chunk_size=1000):
    probabilities = []
    predictions = []

    for start in range(0, len(frame), chunk_size):
        chunk = frame.iloc[start:start + chunk_size]

        prob = model.predict_proba(chunk)[:, 1]
        pred = (prob >= threshold).astype(int)

        probabilities.extend(prob)
        predictions.extend(pred)

    return np.array(probabilities), np.array(predictions)

# --------------------------------------------------------------------------
# Tab 1 - individual (form dibangun dari metadata)
# --------------------------------------------------------------------------
if page == "Prediksi Individual":
    st.subheader("Input Data Peserta")
    values = {}
    cols = st.columns(3)
    for i, col in enumerate(raw_cols):
        s = spec[col]
        help_txt = C.FEATURE_INFO.get(col, "")
        with cols[i % 3]:
            kind = s["kind"]
            if kind == "num":
                kosong = False
                if s.get("nullable"):
                    kosong = st.checkbox(f"{label(col)}: tidak diketahui / kosong", key=f"na_{col}")
                v = st.number_input(label(col), float(s["min"]), float(s["max"]), float(s["median"]),
                                    float(s["step"]), help=help_txt, key=f"in_{col}", disabled=kosong)
                values[col] = np.nan if kosong else v
            elif kind in ("cat", "choice"):
                opts = s["options"]
                default = s.get("default")
                idx = opts.index(default) if default in opts else 0
                values[col] = st.selectbox(label(col), opts, index=idx, help=help_txt, key=f"in_{col}")
            elif kind == "date":
                d = st.date_input(label(col), datetime.date(2024, 1, 1), help=help_txt, key=f"in_{col}")
                values[col] = d.strftime("%m/%d/%Y")
            else:
                values[col] = st.text_input(label(col), s.get("default", ""), help=help_txt, key=f"in_{col}")

    if st.button("Prediksi", type="primary"):
        row = pd.DataFrame([values], columns=raw_cols)
        prob, pred = predict(row)
        p = float(prob[0])
        k1, k2 = st.columns(2)
        k1.metric("Probabilitas ingin pindah kerja", f"{p * 100:.1f}%")
        k2.metric("Hasil prediksi", "Berpotensi pindah kerja (1)" if pred[0] == 1 else "Cenderung bertahan (0)")
        st.progress(min(max(p, 0.0), 1.0))
        if pred[0] == 1:
            st.warning(f"Probabilitas {p * 100:.1f}% ≥ threshold {threshold * 100:.0f}% → berpotensi ingin pindah kerja.")
        else:
            st.success(f"Probabilitas {p * 100:.1f}% < threshold {threshold * 100:.0f}% → cenderung bertahan.")
        with st.expander("Lihat data yang dikirim ke model"):
            st.dataframe(row.T.astype(str).rename(columns={0: "nilai"}), width="stretch")

# --------------------------------------------------------------------------
# Tab 2 - batch
# --------------------------------------------------------------------------

# --------------------------------------------------------------------------
# Tab 2 - batch
# --------------------------------------------------------------------------
elif page == "Prediksi Batch (CSV)":
    st.subheader("Upload CSV untuk Prediksi Massal")

    st.write(
        "CSV harus memuat kolom berikut "
        "(kolom lain diabaikan):"
    )
    st.code(", ".join(raw_cols))

    up = st.file_uploader(
        "Pilih file CSV",
        type=["csv"]
    )

    if up is not None:
        file_bytes = up.getvalue()
        file_hash = hashlib.sha256(file_bytes).hexdigest()
        cache_key = (file_hash, threshold)

        if st.button("Proses Prediksi", type="primary"):
            try:
                batch = pd.read_csv(up)

                missing = [
                    c for c in raw_cols
                    if c not in batch.columns
                ]

                if missing:
                    st.error(
                        f"Kolom berikut belum ada di CSV: {missing}"
                    )
                    st.session_state.pop("batch_result", None)

                elif batch.empty:
                    st.warning("CSV tidak memiliki data.")

                else:
                    cols_in = list(dict.fromkeys(
                        raw_cols +
                        (["kode_kota"] if "kode_kota" in batch.columns else [])
                    ))

                    with st.spinner(
                        f"Memproses {len(batch):,} baris data..."
                    ):
                        prob, pred = predict_batch(
                            batch[cols_in],
                            chunk_size=1000
                        )

                        out = batch.copy()
                        out["prob_pindah_kerja"] = np.round(prob, 4)
                        out["prediksi_pindah_kerja"] = pred

                        st.session_state["batch_result"] = {
                            "key": cache_key,
                            "data": out
                        }

            except Exception as e:
                st.error(f"Gagal memproses CSV: {e}")

        result = st.session_state.get("batch_result")

        if result and result["key"] == cache_key:
            out = result["data"]
            pred = out["prediksi_pindah_kerja"]

            c1, c2, c3 = st.columns(3)

            c1.metric("Jumlah baris", f"{len(out):,}")
            c2.metric(
                "Diprediksi ingin pindah",
                f"{int(pred.sum()):,}"
            )
            c3.metric(
                "Persentase",
                f"{pred.mean() * 100:.1f}%"
            )

            st.dataframe(
                out.head(100),
                width="stretch"
            )

            st.download_button(
                "Download hasil prediksi (CSV)",
                out.to_csv(index=False).encode("utf-8"),
                file_name="hasil_prediksi_pindah_kerja.csv",
                mime="text/csv"
            )

        elif result:
            st.info(
                "Threshold atau file CSV berubah. "
                "Silakan proses prediksi kembali."
            )


# --------------------------------------------------------------------------
# Tab 3 - tentang model
# --------------------------------------------------------------------------
elif page == "Tentang Model":
    st.subheader("Model Terbaik")
    st.write(f"**{meta['best_model_name']}** - skenario **{meta['best_scenario']}** - "
             f"penanganan imbalance: **{meta.get('best_imbalance', '-')}**.")
    st.caption(meta["selection_rule"])
    m = meta["metrics_test"]
    cc = st.columns(5)
    for c, k in zip(cc, ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]):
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
               "meskipun skornya dapat tampak tinggi.")

    st.markdown("**Fitur paling berpengaruh (permutation importance, kolom mentah)**")
    fi = pd.DataFrame(meta["feature_importance"]).set_index("fitur")["penurunan_F1"]
    st.bar_chart(fi)

# --------------------------------------------------------------------------
# Tab 4 - penjelasan fitur
# --------------------------------------------------------------------------
elif page == "Penjelasan Fitur":
    st.subheader("Fitur Terpilih (10-15 fitur)")
    sel = pd.DataFrame({"Fitur terpilih": meta["selected_features"]})
    st.dataframe(sel, width="stretch", hide_index=True)
    st.subheader("Kolom Input & Keterangan")
    info = pd.DataFrame({"Kolom": raw_cols, "Keterangan": [C.FEATURE_INFO.get(c, "") for c in raw_cols]})
    st.dataframe(info, width="stretch", hide_index=True)
    st.markdown("**Kolom yang dibuang:** " + ", ".join(f"`{c}`" for c in meta["dropped_columns"]) +
                " (identifier, risiko data leakage, atau tidak informatif).")
