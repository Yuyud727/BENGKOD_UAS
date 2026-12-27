# -*- coding: utf-8 -*-
"""
common.py - Modul pendukung UAS Bengkel Koding Data Science (revisi)
====================================================================
Berisi: konfigurasi, deduplikasi, rekayasa fitur (FeatureEngineer), seleksi fitur
10-15 berbasis korelasi/mutual information, metode penanganan imbalance, pembangun
pipeline untuk 3 skenario, dan fungsi evaluasi.

Dipakai oleh notebook dan oleh app.py (Streamlit). Library imbalanced-learn hanya
diimpor di dalam fungsi pembuat pipeline, sehingga model yang tersimpan (sklearn
Pipeline tanpa sampler) dapat dimuat di Streamlit tanpa imbalanced-learn.
"""
import os
import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import (FunctionTransformer, OneHotEncoder, OrdinalEncoder,
                                   RobustScaler)
from sklearn.model_selection import train_test_split
from sklearn.feature_selection import mutual_info_classif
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
ID_COL = "id_peserta"
LEAKY_COLS = ["sudah_ajukan_resign"]   # konsekuensi dari target -> tidak dipakai di skenario 2 & 3

MODEL_NAMES = {
    "konvensional": "Logistic Regression",
    "bagging": "Random Forest",
    "voting": "Voting (LR+KNN+DT)",
}
IMBALANCE_METHODS = ["Class weight", "Undersampling", "Oversampling", "SMOTE", "Gaussian noise"]

PLACEHOLDERS = {"", "-", "?", "nan", "none", "null", "tidak diisi", "n/a", "na"}

# Kandidat fitur hasil rekayasa (FeatureEngineer)
CAND_NUM = [
    "indeks_pembangunan_kota", "lama_pengalaman_thn", "jeda_pindah_kerja_thn", "jam_pelatihan",
    "skor_tes_awal", "jumlah_modul_selesai", "skor_kepuasan_kerja", "persentase_kenaikan_gaji",
    "jarak_rumah_ke_kantor_km", "estimasi_gaji_bulanan_juta",
    "no_dept", "bulan", "tahun", "hari",                         # fitur tersembunyi (kode & tanggal)
]
CAT_BASE = [
    "jenis_kelamin", "pengalaman_relevan", "status_kuliah", "pendidikan", "jurusan",
    "ukuran_perusahaan", "tipe_perusahaan", "sumber_info", "kegiatan_ekstrakurikuler",
    "akses_lamaran_linkedin",
]
# penanda nilai kosong pada kolom numerik -> kolom sumber
MISS_SRC = {
    "kosong_jeda": "jeda_pindah_kerja_thn",
    "kosong_kenaikan_gaji": "persentase_kenaikan_gaji",
    "kosong_kepuasan": "skor_kepuasan_kerja",
    "kosong_skor_tes": "skor_tes_awal",
    "kosong_jam": "jam_pelatihan",
    "kosong_jarak": "jarak_rumah_ke_kantor_km",
    "kosong_gaji": "estimasi_gaji_bulanan_juta",
}
CAND_CAT = CAT_BASE + ["punya_sertifikasi", "dept", "prov", "belum_pernah_pindah"] + list(MISS_SRC)
CAND_ALL = CAND_NUM + CAND_CAT

# kolom mentah yang dibutuhkan tiap fitur (selain yang namanya sama)
FEATURE_SOURCE = {
    "indeks_pembangunan_kota": ["indeks_pembangunan_kota", "kode_kota"],
    "punya_sertifikasi": ["sertifikasi_it"],
    "dept": ["kode_departemen_asal"], "prov": ["kode_departemen_asal"], "no_dept": ["kode_departemen_asal"],
    "bulan": ["tanggal_daftar"], "tahun": ["tanggal_daftar"], "hari": ["tanggal_daftar"],
    "belum_pernah_pindah": ["jeda_pindah_kerja_thn"],
    **{k: [v] for k, v in MISS_SRC.items()},
}
LAMA_PENGALAMAN_CHOICES = ["<1"] + [str(i) for i in range(1, 21)] + [">20"]
JEDA_CHOICES = ["Belum pernah", "1", "2", "3", "4", ">4"]

FEATURE_INFO = {
    "indeks_pembangunan_kota": "Indeks pembangunan kota tempat tinggal (skala 0-1)",
    "lama_pengalaman_thn": "Total lama pengalaman kerja (tahun)",
    "jeda_pindah_kerja_thn": "Selisih tahun antara pekerjaan sebelumnya dan saat ini",
    "jam_pelatihan": "Jumlah jam pelatihan yang diselesaikan",
    "skor_tes_awal": "Skor tes awal peserta (0-100)",
    "jumlah_modul_selesai": "Jumlah modul pelatihan yang diselesaikan",
    "skor_kepuasan_kerja": "Skor kepuasan terhadap pekerjaan saat ini (30-90)",
    "persentase_kenaikan_gaji": "Persentase kenaikan gaji terakhir (%)",
    "jarak_rumah_ke_kantor_km": "Jarak rumah ke tempat kerja (km)",
    "estimasi_gaji_bulanan_juta": "Estimasi gaji bulanan (juta Rupiah)",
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
    "kode_departemen_asal": "Kode departemen asal, format DEPT-PROV-NOMOR",
    "tanggal_daftar": "Tanggal pendaftaran program",
    "kode_kota": "Kode kota tempat tinggal",
}


# --------------------------------------------------------------------------
# Path helper
# --------------------------------------------------------------------------
def get_paths(base_dir):
    """Dictionary path standar proyek; folder dibuat otomatis dengan os.makedirs()."""
    p = {
        "base": base_dir,
        "art": os.path.join(base_dir, "artifacts"),
        "direct": os.path.join(base_dir, "artifacts", "direct"),
        "preprocessing": os.path.join(base_dir, "artifacts", "preprocessing"),
        "tuned": os.path.join(base_dir, "artifacts", "tuned"),
        "results": os.path.join(base_dir, "results"),
    }
    for k, v in p.items():
        os.makedirs(v, exist_ok=True)
    return p


# --------------------------------------------------------------------------
# Pembersihan dasar
# --------------------------------------------------------------------------
def _clean_text(s):
    """Strip spasi dan ubah placeholder ('?', '-', 'tidak diisi', dst.) menjadi NaN."""
    s = pd.Series(s).astype("string").str.strip()
    return s.mask(s.str.lower().isin(PLACEHOLDERS))


def _to_float(s):
    return pd.to_numeric(pd.Series(s), errors="coerce").astype(float)


def _col(df, name):
    """Ambil kolom; bila tidak ada (mis. di aplikasi) kembalikan NaN agar tetap aman."""
    if name in df.columns:
        return df[name]
    return pd.Series(np.nan, index=df.index, dtype="float64")


def parse_pengalaman(s):
    """'>20' -> 21, '<1' -> 0.5, '4 tahun' -> 4."""
    t = _clean_text(s).str.lower().str.replace("tahun", "", regex=False).str.strip()
    out = _to_float(t)
    return out.mask(t == ">20", 21.0).mask(t == "<1", 0.5)


def parse_jeda(s):
    """'Belum pernah' -> 0, '>4' -> 5, selain itu angka. Mengembalikan (nilai, flag_belum_pernah)."""
    t = _clean_text(s).str.lower()
    belum = (t == "belum pernah").fillna(False).astype(float)
    out = _to_float(t)
    out = out.mask(t == ">4", 5.0).mask(t == "belum pernah", 0.0)
    return out, belum


def convert_text_numeric(X):
    """Konversi minimal (skenario Direct): hanya mengubah dua kolom teks-angka menjadi numerik."""
    X = pd.DataFrame(X).copy()
    X["lama_pengalaman_thn"] = parse_pengalaman(X["lama_pengalaman_thn"]).values
    X["jeda_pindah_kerja_thn"] = parse_jeda(X["jeda_pindah_kerja_thn"])[0].values
    return X


def _is_missing(v):
    v = pd.Series(v)
    txt = v.astype("string").str.strip().str.lower()
    return (v.isna() | txt.isin(PLACEHOLDERS).fillna(False)).to_numpy()


# --------------------------------------------------------------------------
# Deduplikasi & split
# --------------------------------------------------------------------------
def load_data(path):
    return pd.read_csv(path)


def count_duplicates(df):
    """Jumlah baris duplikat: (termasuk ID, hanya ID, selain ID)."""
    cols = [c for c in df.columns if c != ID_COL]
    return {
        "termasuk_id": int(df.duplicated().sum()),
        "id_kembar": int(df[ID_COL].duplicated().sum()) if ID_COL in df.columns else 0,
        "selain_id": int(df.duplicated(subset=cols).sum()),
    }


def count_label_conflicts(df):
    """Hitung kelompok baris dengan fitur identik (selain ID & target) namun target berbeda."""
    feat_cols = [c for c in df.columns if c not in (ID_COL, TARGET)]
    if not feat_cols or TARGET not in df.columns:
        return 0
    grp = df.groupby(feat_cols, dropna=False)[TARGET].nunique()
    return int((grp > 1).sum())


def dedup(df):
    """Hapus baris yang identik di semua kolom selain id_peserta (dilakukan SEBELUM split)."""
    cols = [c for c in df.columns if c != ID_COL]
    n_conf = count_label_conflicts(df)
    if n_conf:
        print(f"[info] Ditemukan {n_conf} kelompok fitur identik dengan label berbeda; keep='first' dipakai.")
    return df.drop_duplicates(subset=cols, keep="first").reset_index(drop=True)


def split_data(df):
    """Dedup -> buang id_peserta -> split stratified (80:20, seed 42). Sama di semua skenario."""
    d = dedup(df)
    X = d.drop(columns=[TARGET, ID_COL], errors="ignore")
    y = d[TARGET].astype(int)
    return train_test_split(X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)


# --------------------------------------------------------------------------
# Rekayasa fitur
# --------------------------------------------------------------------------
class FeatureEngineer(BaseEstimator, TransformerMixin):
    """
    Mengubah data mentah menjadi kandidat fitur bersih.

    Dipelajari dari data latih (fit):
      - pemetaan kode_kota -> indeks_pembangunan_kota (memulihkan indeks yang kosong)
      - batas atas jam_pelatihan (persentil 99)
    Aturan (transform):
      - placeholder -> NaN; kategori: strip + seragamkan huruf; 'Oct-49' -> '10-49'
      - lama_pengalaman & jeda -> numerik
      - indeks_pembangunan_kota > 1 dibagi 10 (salah geser desimal)
      - jam_pelatihan negatif -> nilai mutlak, lalu dibatasi persentil 99
      - skor_tes_awal di luar 0-100 -> NaN; gaji 0 -> NaN
      - fitur tersembunyi: dept/prov/no_dept dari kode_departemen_asal; bulan/tahun/hari dari tanggal_daftar;
        punya_sertifikasi dari sertifikasi_it; penanda 'kosong_*' untuk kolom numerik
      - kategori kosong -> 'Tidak diketahui'
    Kolom mentah yang tidak ada dibiarkan NaN, sehingga aplikasi cukup mengirim kolom yang dipakai.
    """

    def __init__(self, include_resign=False, fill_cat="Tidak diketahui"):
        self.include_resign = include_resign
        self.fill_cat = fill_cat

    # --- helper ---
    @staticmethod
    def _indeks(X):
        v = _to_float(_col(X, "indeks_pembangunan_kota")).reset_index(drop=True)
        v = v.where(~(v > 1), v / 10)
        v = v.mask(v > 1)
        v.index = X.index
        return v

    @staticmethod
    def _kota(X):
        k = _clean_text(_col(X, "kode_kota")).str.upper().astype(object)
        k.index = X.index
        return k

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        tmp = pd.DataFrame({"k": self._kota(X), "i": self._indeks(X)}).dropna()
        self.kota_map_ = tmp.groupby("k")["i"].agg(lambda s: s.mode().iloc[0]).to_dict()
        jam = _to_float(_col(X, "jam_pelatihan")).abs()
        self.jam_cap_ = float(jam.quantile(0.99))
        return self

    def transform(self, X):
        X = pd.DataFrame(X)
        idx = X.index
        out = pd.DataFrame(index=idx)

        # --- numerik ---
        indeks = self._indeks(X)
        mapped = pd.to_numeric(self._kota(X).map(self.kota_map_), errors="coerce")
        out["indeks_pembangunan_kota"] = indeks.fillna(mapped).astype(float)

        def f(name):
            s = _to_float(_col(X, name)); s.index = idx
            return s

        out["lama_pengalaman_thn"] = parse_pengalaman(_col(X, "lama_pengalaman_thn")).set_axis(idx)
        jeda, belum = parse_jeda(_col(X, "jeda_pindah_kerja_thn"))
        out["jeda_pindah_kerja_thn"] = jeda.set_axis(idx)
        out["jam_pelatihan"] = f("jam_pelatihan").abs().clip(upper=self.jam_cap_)
        skor = f("skor_tes_awal"); out["skor_tes_awal"] = skor.mask((skor < 0) | (skor > 100))
        out["jumlah_modul_selesai"] = f("jumlah_modul_selesai").clip(lower=0)
        out["skor_kepuasan_kerja"] = f("skor_kepuasan_kerja").clip(0, 100)
        out["persentase_kenaikan_gaji"] = f("persentase_kenaikan_gaji").clip(0, 100)
        out["jarak_rumah_ke_kantor_km"] = f("jarak_rumah_ke_kantor_km").clip(lower=0)
        gaji = f("estimasi_gaji_bulanan_juta").clip(lower=0); out["estimasi_gaji_bulanan_juta"] = gaji.mask(gaji == 0)

        # --- fitur tersembunyi dari kode departemen & tanggal ---
        kode = _clean_text(_col(X, "kode_departemen_asal")).str.upper()
        p = kode.str.extract(r"^([A-Z]+)[-_]([A-Z]+)[-_](\d+)$")
        p.index = idx
        out["dept"] = p[0].astype(object)
        out["prov"] = p[1].astype(object)
        out["no_dept"] = _to_float(p[2]).set_axis(idx)
        raw_tgl = pd.Series(_col(X, "tanggal_daftar")).astype("string")
        tgl = pd.to_datetime(raw_tgl, format="%m/%d/%Y", errors="coerce")
        if tgl.isna().any():
            fb = pd.to_datetime(raw_tgl[tgl.isna()], format="mixed", dayfirst=False, errors="coerce")
            tgl = tgl.fillna(fb)
        tgl.index = idx
        out["bulan"] = tgl.dt.month.astype(float)
        out["tahun"] = tgl.dt.year.astype(float)
        out["hari"] = tgl.dt.dayofweek.astype(float)

        # --- kategorikal ---
        for c in CAT_BASE:
            s = _clean_text(_col(X, c)).str.lower()
            if c == "ukuran_perusahaan":
                s = s.replace({"oct-49": "10-49"})          # Excel salah membaca '10-49' sebagai tanggal
            elif c == "pendidikan":
                s = s.str.upper()
            else:
                s = s.str.capitalize()
            if c == "jurusan":
                s = s.replace({"Stem": "STEM"})
            out[c] = s.astype(object).set_axis(idx)

        sert = _clean_text(_col(X, "sertifikasi_it")).astype(object)
        out["punya_sertifikasi"] = [np.nan if pd.isna(v) else ("Tidak" if str(v).strip().lower() == "tidak ada" else "Ya")
                                    for v in sert]
        out["belum_pernah_pindah"] = np.where(belum.to_numpy() == 1, "Ya", "Tidak")
        for k, src in MISS_SRC.items():
            out[k] = np.where(_is_missing(_col(X, src)), "Ya", "Tidak")

        if self.include_resign:
            out["sudah_ajukan_resign"] = _clean_text(_col(X, "sudah_ajukan_resign")).str.capitalize().astype(object).set_axis(idx)

        cats = [c for c in out.columns if c not in CAND_NUM]
        for c in cats:
            out[c] = out[c].astype(object).where(out[c].notna(), self.fill_cat)
        for c in CAND_NUM:
            out[c] = out[c].astype(float)
        return out[CAND_NUM + cats]


# --------------------------------------------------------------------------
# Encoding, korelasi, dan seleksi fitur (10-15 fitur)
# --------------------------------------------------------------------------
def encode_for_selection(F):
    """Numerik: isi median. Kategorikal: ordinal code. Hanya untuk analisis korelasi/MI."""
    Z = pd.DataFrame(index=F.index)
    for c in F.columns:
        if c in CAND_NUM:
            Z[c] = F[c].fillna(F[c].median())
        else:
            Z[c] = F[c].astype("category").cat.codes
    return Z


def cramers_v(a, b):
    ct = pd.crosstab(a, b)
    n = ct.values.sum()
    if min(ct.shape) < 2:
        return 0.0
    exp = np.outer(ct.sum(1), ct.sum(0)) / n
    chi2 = ((ct.values - exp) ** 2 / exp).sum()
    return float(np.sqrt(chi2 / (n * (min(ct.shape) - 1))))


def rank_features(F, y):
    """Tabel peringkat: mutual information dan asosiasi dengan target (|r| untuk numerik, Cramer's V untuk kategorikal)."""
    Z = encode_for_selection(F)
    discrete = [(c not in CAND_NUM) or Z[c].nunique() <= 12 for c in Z.columns]
    mi = mutual_info_classif(Z, y, discrete_features=discrete, random_state=RANDOM_STATE)
    y = pd.Series(np.asarray(y), index=F.index)
    rows = []
    for c, m in zip(Z.columns, mi):
        if c in CAND_NUM:
            tipe, assoc = "numerik", abs(float(np.corrcoef(Z[c], y)[0, 1])) if Z[c].nunique() > 1 else 0.0
        else:
            tipe, assoc = "kategorikal", cramers_v(F[c], y)
        rows.append({"fitur": c, "tipe": tipe, "MI": float(m), "asosiasi": assoc})
    return pd.DataFrame(rows).sort_values("MI", ascending=False).reset_index(drop=True)


def select_features(F, ranking, k_min=10, k_max=15, min_mi=0.003, corr_thr=0.8):
    """
    Pilih 10-15 fitur: urut MI menurun; lewati fitur numerik yang berkorelasi > corr_thr dengan fitur
    terpilih (redundan); berhenti di k_max; fitur ber-MI < min_mi hanya diambil bila belum mencapai k_min.
    Mengembalikan (daftar_terpilih, tabel_keputusan).
    """
    Z = encode_for_selection(F)
    corr = Z[CAND_NUM].corr().abs()
    selected, rows = [], []
    for _, r in ranking.iterrows():
        f = r["fitur"]
        alasan = None
        if f in CAND_NUM:
            for g in selected:
                if g in CAND_NUM and corr.loc[f, g] > corr_thr:
                    alasan = f"redundan dengan {g} (|r|={corr.loc[f, g]:.2f})"
                    break
        if alasan is None and len(selected) >= k_max:
            alasan = f"melebihi batas {k_max} fitur"
        if alasan is None and r["MI"] < min_mi and len(selected) >= k_min:
            alasan = f"MI {r['MI']:.4f} < {min_mi}"
        if alasan is None:
            selected.append(f)
        rows.append({"fitur": f, "MI": round(r["MI"], 4), "asosiasi": round(r["asosiasi"], 4),
                     "keputusan": "DIPILIH" if alasan is None else "dibuang", "alasan": alasan or ""})
    return selected, pd.DataFrame(rows)


def required_raw(selected):
    """Kolom mentah yang harus dikirim aplikasi agar fitur terpilih dapat dihitung."""
    out = []
    for f in selected:
        for r in FEATURE_SOURCE.get(f, [f]):
            if r not in out:
                out.append(r)
    return out


# --------------------------------------------------------------------------
# Model & penanganan imbalance
# --------------------------------------------------------------------------
def get_models(class_weight=None):
    """3 model wakil kategori: konvensional, ensemble bagging, ensemble voting."""
    lr = LogisticRegression(max_iter=2000, class_weight=class_weight, random_state=RANDOM_STATE)
    rf = RandomForestClassifier(n_estimators=200, class_weight=class_weight, random_state=RANDOM_STATE, n_jobs=-1)
    voting = VotingClassifier(
        estimators=[
            ("lr", LogisticRegression(max_iter=2000, class_weight=class_weight, random_state=RANDOM_STATE)),
            ("knn", KNeighborsClassifier(n_neighbors=15)),
            ("dt", DecisionTreeClassifier(max_depth=6, class_weight=class_weight, random_state=RANDOM_STATE)),
        ],
        voting="soft", n_jobs=1,
    )
    return {MODEL_NAMES["konvensional"]: lr, MODEL_NAMES["bagging"]: rf, MODEL_NAMES["voting"]: voting}


def gaussian_oversample(X, y, n_num=0, noise=0.1, seed=RANDOM_STATE):
    """Oversampling: duplikasi acak kelas minoritas + noise Gaussian pada kolom numerik (n_num kolom pertama)."""
    rng = np.random.RandomState(seed)
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    minor = 1 if (y == 1).sum() < (y == 0).sum() else 0
    idx = np.where(y == minor)[0]
    n_new = int((y != minor).sum() - len(idx))
    if n_new <= 0:
        return X, y
    pick = rng.choice(idx, n_new, replace=True)
    Xn = X[pick].copy()
    k_num = min(int(n_num), X.shape[1])
    if k_num > 0 and n_new > 0:
        Xn[:, :k_num] += rng.normal(0.0, noise, size=(n_new, k_num)) * (X[idx, :k_num].std(axis=0) + 1e-9)
    return np.vstack([X, Xn]), np.concatenate([y, np.full(n_new, minor)])


def make_sampler(name, n_num):
    """Sampler imbalanced-learn untuk metode tertentu (None untuk 'Class weight')."""
    if name == "Class weight":
        return None
    from imblearn import FunctionSampler
    from imblearn.over_sampling import RandomOverSampler, SMOTE
    from imblearn.under_sampling import RandomUnderSampler
    if name == "Undersampling":
        return RandomUnderSampler(random_state=RANDOM_STATE)
    if name == "Oversampling":
        return RandomOverSampler(random_state=RANDOM_STATE)
    if name == "SMOTE":
        return SMOTE(random_state=RANDOM_STATE)
    if name == "Gaussian noise":
        return FunctionSampler(func=gaussian_oversample, validate=True,
                               kw_args={"n_num": n_num, "noise": 0.1, "seed": RANDOM_STATE})
    raise ValueError(name)


def model_for(model_name, imbalance):
    """Model dengan class_weight='balanced' hanya bila metode imbalance = 'Class weight'."""
    return get_models("balanced" if imbalance == "Class weight" else None)[model_name]


# --------------------------------------------------------------------------
# Pipeline
# --------------------------------------------------------------------------
def build_direct_pipeline(model, X_ref):
    """
    Skenario 1 (Direct): seluruh kolom (kecuali target & id). Konversi minimal saja:
    lama_pengalaman & jeda -> numerik; numerik: median; teks: isi 'missing' + OrdinalEncoder.
    Tanpa scaling, tanpa pembersihan lanjutan, tanpa penanganan imbalance, tanpa tuning.
    """
    conv = convert_text_numeric(X_ref)
    num = conv.select_dtypes(include="number").columns.tolist()
    cat = [c for c in conv.columns if c not in num]
    prep = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), num),
        ("cat", Pipeline([
            ("imp", SimpleImputer(strategy="constant", fill_value="missing")),
            ("enc", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
        ]), cat),
    ])
    return Pipeline([("conv", FunctionTransformer(convert_text_numeric)), ("prep", prep), ("model", model)])


def build_preprocess_pipeline(model, selected, imbalance="Class weight", include_resign=False):
    """
    Skenario 2 & 3: FeatureEngineer -> imputasi median + RobustScaler (numerik) / One-Hot (kategorikal)
    -> [sampler imbalance, hanya saat fit] -> model. Semua statistik dipelajari dari data latih.
    """
    from imblearn.pipeline import Pipeline as ImbPipeline
    sel_num = [f for f in selected if f in CAND_NUM]
    sel_cat = [f for f in selected if f not in CAND_NUM]
    prep = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("scaler", RobustScaler())]), sel_num),
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=20, sparse_output=False), sel_cat),
    ])
    steps = [("fe", FeatureEngineer(include_resign=include_resign)), ("prep", prep)]
    sampler = make_sampler(imbalance, len(sel_num))
    if sampler is not None:
        steps.append(("sampler", sampler))
    steps.append(("model", model))
    return ImbPipeline(steps)


def strip_sampler(pipe):
    """Pipeline sklearn murni tanpa sampler (sampler tidak dipakai saat prediksi) -> tidak butuh imbalanced-learn."""
    return Pipeline([s for s in pipe.steps if s[0] != "sampler"])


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
