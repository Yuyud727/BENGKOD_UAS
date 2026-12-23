# -*- coding: utf-8 -*-
"""
common.py - Modul pendukung UAS Bengkel Koding Data Science
===========================================================
Berisi konfigurasi, fungsi pembersihan data (DataCleaner), pembangun pipeline
untuk 3 kategori model x 3 skenario, serta fungsi evaluasi.

File ini dipakai bersama oleh kelima notebook (01-05) dan oleh app.py (Streamlit),
sehingga pipeline yang disimpan dengan joblib dapat dimuat kembali di mana saja.
"""
import os
import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, RobustScaler, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix)

# --------------------------------------------------------------------------
# Konfigurasi umum
# --------------------------------------------------------------------------
RANDOM_STATE = 42
TEST_SIZE = 0.2
TARGET = "ingin_pindah_kerja"

MODEL_NAMES = {
    "konvensional": "Logistic Regression",
    "bagging": "Random Forest",
    "voting": "Voting (LR+KNN+DT)",
}
SCENARIOS = ["direct", "preprocessing", "tuned"]

PLACEHOLDERS = {"", "-", "?", "nan", "none", "null", "tidak diisi", "n/a", "na"}

# Kolom yang dibuang pada skenario preprocessing (alasan: lihat Bagian 1 & 3)
#  - id_peserta, kode_kota, kode_departemen_asal : identifier / kardinalitas sangat tinggi
#  - tanggal_daftar                              : tidak punya hubungan dengan target
#  - sudah_ajukan_resign                         : risiko data leakage (konsekuensi dari keinginan pindah)
DROP_COLS = ["id_peserta", "kode_kota", "kode_departemen_asal",
             "tanggal_daftar", "sudah_ajukan_resign"]

# Kolom hasil pembersihan
NUM_COLS = [
    "indeks_pembangunan_kota", "lama_pengalaman_thn", "jeda_pindah_kerja_thn",
    "belum_pernah_pindah", "jam_pelatihan", "skor_tes_awal", "jumlah_modul_selesai",
    "skor_kepuasan_kerja", "persentase_kenaikan_gaji", "jarak_rumah_ke_kantor_km",
    "estimasi_gaji_bulanan_juta",
]
CAT_COLS = [
    "jenis_kelamin", "pengalaman_relevan", "status_kuliah", "pendidikan", "jurusan",
    "ukuran_perusahaan", "tipe_perusahaan", "sumber_info", "kegiatan_ekstrakurikuler",
    "akses_lamaran_linkedin", "sertifikasi_it",
]


# Kolom mentah (sebelum dibersihkan) yang dibaca oleh DataCleaner -> input aplikasi
RAW_NUM_COLS = [
    "indeks_pembangunan_kota", "jam_pelatihan", "skor_tes_awal", "jumlah_modul_selesai",
    "skor_kepuasan_kerja", "persentase_kenaikan_gaji", "jarak_rumah_ke_kantor_km",
    "estimasi_gaji_bulanan_juta",
]
RAW_TEXT_NUM_COLS = ["lama_pengalaman_thn", "jeda_pindah_kerja_thn"]  # berisi teks seperti '>20', 'Belum pernah'
INPUT_FEATURES = RAW_NUM_COLS + RAW_TEXT_NUM_COLS + [
    "jenis_kelamin", "pengalaman_relevan", "status_kuliah", "pendidikan", "jurusan",
    "ukuran_perusahaan", "tipe_perusahaan", "sumber_info", "kegiatan_ekstrakurikuler",
    "akses_lamaran_linkedin", "sertifikasi_it",
]
LAMA_PENGALAMAN_CHOICES = ["<1"] + [str(i) for i in range(1, 21)] + [">20"]
JEDA_CHOICES = ["Belum pernah", "1", "2", "3", "4", ">4"]
LEAKY_COLS = ["sudah_ajukan_resign"]


# --------------------------------------------------------------------------
# Path helper (Colab / non-Colab)
# --------------------------------------------------------------------------
def get_paths(base_dir):
    """Mengembalikan dictionary path standar proyek berdasarkan BASE_DIR."""
    p = {
        "base": base_dir,
        "data": os.path.join(base_dir, "datasets", "UAS_DS_BENGKOD.csv"),
        "art": os.path.join(base_dir, "artifacts"),
        "direct": os.path.join(base_dir, "artifacts", "direct"),
        "preprocessing": os.path.join(base_dir, "artifacts", "preprocessing"),
        "tuned": os.path.join(base_dir, "artifacts", "tuned"),
        "results": os.path.join(base_dir, "results"),
    }
    for k, v in p.items():
        if k not in ("data",):
            os.makedirs(v, exist_ok=True)
    os.makedirs(os.path.dirname(p["data"]), exist_ok=True)
    return p


# --------------------------------------------------------------------------
# Pembersihan data (stateless -> aman dari data leakage)
# --------------------------------------------------------------------------
def _clean_text(s):
    """Strip spasi, samakan huruf besar/kecil, dan ubah placeholder menjadi NaN."""
    s = s.astype("string").str.strip()
    s = s.mask(s.str.lower().isin(PLACEHOLDERS))
    return s


def _to_float(s):
    return pd.to_numeric(s, errors="coerce").astype(float)


def parse_pengalaman(s):
    """'>20' -> 21, '<1' -> 0.5, '4 tahun' -> 4."""
    t = _clean_text(s).str.lower().str.replace("tahun", "", regex=False).str.strip()
    out = _to_float(t)
    out = out.mask(t == ">20", 21.0).mask(t == "<1", 0.5)
    return out


def parse_jeda(s):
    """'Belum pernah' -> (0, flag=1), '>4' -> 5, selain itu angka."""
    t = _clean_text(s).str.lower()
    belum = (t == "belum pernah").astype(float)
    out = _to_float(t)
    out = out.mask(t == ">4", 5.0).mask(t == "belum pernah", 0.0)
    return out, belum


class DataCleaner(BaseEstimator, TransformerMixin):
    """
    Pembersihan baris-per-baris (tidak mempelajari statistik dari data),
    sehingga aman dipakai di dalam Pipeline tanpa kebocoran data uji.

    Aturan:
    - placeholder ('?', '-', 'tidak diisi', dll) -> NaN
    - kategori: strip spasi + samakan kapitalisasi ('  S1 ', 's1' -> 'S1')
    - 'Oct-49' (salah parse Excel dari '10-49') -> '10-49'
    - lama_pengalaman_thn & jeda_pindah_kerja_thn dikonversi ke numerik
    - nilai di luar rentang logis -> NaN (atau dikoreksi bila jelas salah skala)
    - kolom bermasalah/leakage (DROP_COLS) dibuang
    - NaN pada kategori diisi 'Tidak diketahui' (missingness bisa informatif)
    """

    def __init__(self, drop_cols=None, fill_cat="Tidak diketahui"):
        self.drop_cols = drop_cols
        self.fill_cat = fill_cat

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        df = pd.DataFrame(X).copy()
        drop = DROP_COLS if self.drop_cols is None else self.drop_cols

        # --- numerik ---
        out = pd.DataFrame(index=df.index)
        out["indeks_pembangunan_kota"] = _to_float(df["indeks_pembangunan_kota"])
        # skala seharusnya 0-1; nilai > 1 (mis. 9.2) adalah salah geser desimal
        m = out["indeks_pembangunan_kota"] > 1
        out.loc[m, "indeks_pembangunan_kota"] = out.loc[m, "indeks_pembangunan_kota"] / 10
        out.loc[out["indeks_pembangunan_kota"] > 1, "indeks_pembangunan_kota"] = np.nan

        out["lama_pengalaman_thn"] = parse_pengalaman(df["lama_pengalaman_thn"])
        jeda, belum = parse_jeda(df["jeda_pindah_kerja_thn"])
        out["jeda_pindah_kerja_thn"] = jeda
        out["belum_pernah_pindah"] = belum

        jam = _to_float(df["jam_pelatihan"])
        out["jam_pelatihan"] = jam.mask((jam < 0) | (jam > 1000))
        skor = _to_float(df["skor_tes_awal"])
        out["skor_tes_awal"] = skor.mask((skor < 0) | (skor > 100))
        out["jumlah_modul_selesai"] = _to_float(df["jumlah_modul_selesai"]).clip(lower=0)
        out["skor_kepuasan_kerja"] = _to_float(df["skor_kepuasan_kerja"]).clip(0, 100)
        out["persentase_kenaikan_gaji"] = _to_float(df["persentase_kenaikan_gaji"]).clip(0, 100)
        out["jarak_rumah_ke_kantor_km"] = _to_float(df["jarak_rumah_ke_kantor_km"]).clip(lower=0)
        out["estimasi_gaji_bulanan_juta"] = _to_float(df["estimasi_gaji_bulanan_juta"]).clip(lower=0)

        # --- kategorikal ---
        for c in CAT_COLS:
            s = _clean_text(df[c]).str.lower()
            if c == "ukuran_perusahaan":
                s = s.replace({"oct-49": "10-49"})   # Excel salah membaca '10-49' sebagai tanggal
            elif c == "pendidikan":
                s = s.str.upper()                     # s1/S1/' S1 ' -> S1
            else:
                s = s.str.capitalize()
            out[c] = s
        out["jurusan"] = out["jurusan"].replace({"Stem": "STEM"})
        # kolom lain yang sengaja dipertahankan jika tidak di-drop
        for c in ["id_peserta", "kode_kota", "kode_departemen_asal", "tanggal_daftar",
                  "sudah_ajukan_resign"]:
            if c in df.columns and c not in drop:
                out[c] = df[c]

        for c in CAT_COLS:
            out[c] = out[c].astype(object).where(out[c].notna(), self.fill_cat)
        out = out.drop(columns=[c for c in drop if c in out.columns])
        return out


# --------------------------------------------------------------------------
# Data loading & split
# --------------------------------------------------------------------------
def load_data(path):
    return pd.read_csv(path)


def split_data(df):
    """Split stratified dengan parameter tetap -> sama persis di semua skenario."""
    X = df.drop(columns=[TARGET])
    y = df[TARGET].astype(int)
    return train_test_split(X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)


# --------------------------------------------------------------------------
# Model per kategori
# --------------------------------------------------------------------------
def get_models(scenario="preprocessing"):
    """
    3 model wakil tiap kategori.
    - direct        : konfigurasi default (tanpa penanganan imbalance)
    - preprocessing : class_weight='balanced' untuk menangani ketidakseimbangan kelas
    """
    cw = "balanced" if scenario != "direct" else None
    lr = LogisticRegression(max_iter=2000, class_weight=cw, random_state=RANDOM_STATE)
    rf = RandomForestClassifier(n_estimators=200, class_weight=cw, random_state=RANDOM_STATE, n_jobs=-1)
    voting = VotingClassifier(
        estimators=[
            ("lr", LogisticRegression(max_iter=2000, class_weight=cw, random_state=RANDOM_STATE)),
            ("knn", KNeighborsClassifier(n_neighbors=15)),
            ("dt", DecisionTreeClassifier(max_depth=6, class_weight=cw, random_state=RANDOM_STATE)),
        ],
        voting="soft", n_jobs=1,
    )
    return {MODEL_NAMES["konvensional"]: lr,
            MODEL_NAMES["bagging"]: rf,
            MODEL_NAMES["voting"]: voting}


# --- skenario 1: konversi minimal -------------------------------------------------
def build_direct_pipeline(model, X_ref):
    """
    Konversi minimal: kolom numerik -> imputasi median; kolom teks -> isi 'missing'
    lalu OrdinalEncoder. Tanpa scaling, tanpa pembersihan, tanpa tuning.
    Seluruh kolom selain target dipakai sebagai fitur.
    """
    num = X_ref.select_dtypes(include="number").columns.tolist()
    cat = [c for c in X_ref.columns if c not in num]
    prep = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), num),
        ("cat", Pipeline([
            ("imp", SimpleImputer(strategy="constant", fill_value="missing")),
            ("enc", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
        ]), cat),
    ])
    return Pipeline([("prep", prep), ("model", model)])


# --- skenario 2 & 3: preprocessing penuh -----------------------------------------
def build_preprocess_pipeline(model, scale=True):
    """DataCleaner -> imputasi -> scaling -> OHE -> model (semua dipelajari dari data latih)."""
    num_steps = [("imp", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("scaler", RobustScaler()))
    prep = ColumnTransformer([
        ("num", Pipeline(num_steps), NUM_COLS),
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=20, sparse_output=False), CAT_COLS),
    ])
    return Pipeline([("clean", DataCleaner()), ("prep", prep), ("model", model)])


# --------------------------------------------------------------------------
# Evaluasi
# --------------------------------------------------------------------------
def evaluate(pipe, X_test, y_test, threshold=0.5):
    prob = pipe.predict_proba(X_test)[:, 1]
    pred = (prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
    return {
        "Accuracy": accuracy_score(y_test, pred),
        "Precision": precision_score(y_test, pred, zero_division=0),
        "Recall": recall_score(y_test, pred, zero_division=0),
        "F1-Score": f1_score(y_test, pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y_test, prob),
        "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
    }


def slug(name):
    return (name.lower().replace(" ", "_").replace("(", "").replace(")", "")
            .replace("+", "_").replace("__", "_"))
