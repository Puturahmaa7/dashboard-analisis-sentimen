# ═════════════════════════════════════════════
# IMPORT LIBRARY
# ─ streamlit/pandas/numpy : UI dashboard & olah data
# ─ plotly (express/graph_objects) : semua chart interaktif (bar, pie, heatmap, dst)
# ─ wordcloud + matplotlib : render gambar wordcloud per-sentimen & per-topik
# ─ shutil/zipfile/Path : utilitas cari & ekstrak folder dataset (lihat resolve_data_dir)
# ═════════════════════════════════════════════
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from wordcloud import WordCloud
import matplotlib.pyplot as plt

import shutil
import zipfile
from pathlib import Path

# ─────────────────────────────────────────────
# KONFIGURASI HALAMAN STREAMLIT (judul tab, ikon, layout lebar, sidebar default terbuka)
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Dashboard Analisis Sentimen DANA",
    page_icon="💙",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
# CSS GLOBAL — tema warna DANA (biru), styling sidebar, kartu metric,
# kartu chart (.dash-card), badge, dan elemen UI lain yang dipakai di semua halaman
# ─────────────────────────────────────────────
st.markdown("""
<style>
  /* Import Google Font */
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

  :root {
    --dana-blue: #0581E9;
    --dana-blue-dark: #023D7A;
    --dana-blue-darker: #012C59;
    --dana-blue-light: #EAF4FF;
    --dana-blue-border: #1A05A2;
    --dana-ink: #0B2545;
    --dana-muted: #6B86A8;
  }

  html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
  }

  /* Overall app background */
  .stApp {
    background: var(--dana-blue-light);
  }

  /* Hide default streamlit header & footer */
  #MainMenu, footer, header { visibility: hidden; }

  /* Sidebar selalu terbuka - sembunyikan tombol toggle */
  [data-testid="stSidebarCollapsedControl"],
  [data-testid="collapsedControl"],
  button[kind="header"] { display: none !important; }

  /* Paksa sidebar selalu tampil */
  section[data-testid="stSidebar"] {
    transform: none !important;
    min-width: 260px !important;
    max-width: 320px !important;
  }

  /* ───────── Sidebar (DANA blue, flat solid sesuai gaya app DANA) ───────── */
  section[data-testid="stSidebar"] {
    background: #1473E6;
  }
  section[data-testid="stSidebar"] * {
    color: rgba(255,255,255,0.9) !important;
  }
  section[data-testid="stSidebar"] .stRadio label {
    color: rgba(255,255,255,0.75) !important;
    font-size: 13px !important;
  }

  /* Sidebar nav buttons */
  section[data-testid="stSidebar"] .stButton > button,
  section[data-testid="stSidebar"] button {
    width: 100% !important;
    background: rgba(255,255,255,0.10) !important;
    border: 1px solid rgba(255,255,255,0.15) !important;
    color: rgba(255,255,255,0.92) !important;
    text-align: left !important;
    justify-content: flex-start !important;
    border-radius: 12px !important;
    font-size: 13.3px !important;
    font-weight: 600 !important;
    height: 44px !important;
    padding: 0.5rem 0.9rem !important;
    margin-bottom: 4px !important;
    box-shadow: none !important;
    transition: background 0.18s ease, border-color 0.18s ease;
  }
  section[data-testid="stSidebar"] .stButton > button:hover,
  section[data-testid="stSidebar"] button:hover {
    background: rgba(255,255,255,0.22) !important;
    border-color: rgba(255,255,255,0.28) !important;
    color: #ffffff !important;
  }
  section[data-testid="stSidebar"] .stButton > button:focus {
    box-shadow: none !important;
  }
  /* Active nav item (type="primary") */
  section[data-testid="stSidebar"] button[kind="primary"],
  section[data-testid="stSidebar"] button[kind="primaryFormSubmit"],
  section[data-testid="stSidebar"] div[data-testid^="stBaseButton-primary"] button {
    background: rgba(255,255,255,0.24) !important;
    color: #ffffff !important;
    font-weight: 700 !important;
    border: 1px solid rgba(255,255,255,0.4) !important;
    border-radius: 12px !important;
    box-shadow: 0 3px 10px rgba(0,0,0,0.18) !important;
  }

  /* Sidebar quick-stat pill */
  .sidebar-stat {
    background: rgba(255,255,255,0.12);
    border-radius: 12px;
    padding: 0.65rem 0.9rem;
    margin-bottom: 0.5rem;
    text-align: center;
  }
  .sidebar-stat.pos { background: rgba(34,197,94,0.20); }
  .sidebar-stat.neg { background: rgba(239,68,68,0.20); }
  .sidebar-stat .sv { font-size: 1.2rem; font-weight: 800; color: #ffffff; }
  .sidebar-stat .sl { font-size: 0.66rem; color: rgba(255,255,255,0.75); font-weight: 600; text-transform: uppercase; letter-spacing: 0.06em; margin-top: 1px; }

  /* ───────── Metric cards ───────── */
  div[data-testid="metric-container"] {
    background: var(--dana-blue-light);
    border: 1px solid var(--dana-blue-border);
    border-radius: 16px;
    padding: 1rem 1.25rem;
    box-shadow: 0 2px 10px rgba(5,129,233,0.08);
    transition: transform 0.15s ease, box-shadow 0.15s ease;
  }
  div[data-testid="metric-container"]:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 20px rgba(5,129,233,0.16);
  }
  div[data-testid="metric-container"] label {
    font-size: 12px !important;
    font-weight: 600 !important;
    color: var(--dana-muted) !important;
    text-transform: uppercase;
    letter-spacing: 0.05em;
  }
  div[data-testid="metric-container"] div[data-testid="stMetricValue"] {
    font-size: 26px !important;
    font-weight: 700 !important;
    color: var(--dana-ink) !important;
  }

  /* ───────── Card wrapper (chart container) ───────── */
  .dash-card {
    background: #FFF8F3;
    border: 1px solid var(--dana-blue-border);
    border-radius: 18px;
    padding: 1.25rem 1.5rem;
    margin-bottom: 1.1rem;
    box-shadow: 0 2px 10px rgba(5,129,233,0.08);
    transition: transform 0.15s ease, box-shadow 0.15s ease;
  }
  .dash-card:hover {
    transform: translateY(-2px);
    box-shadow: 0 10px 24px rgba(5,129,233,0.16);
  }
  .card-title {
    font-size: 16px;
    font-weight: 700;
    color: var(--dana-blue-dark);
    margin-bottom: 0.75rem;
    padding-bottom: 0.5rem;
    border-bottom: 1px solid var(--dana-blue-border);
  }

  /* Make plotly charts blend with the light-blue card */
  .stPlotlyChart, div[data-testid="stPlotlyChart"] {
    background: transparent !important;
    border-radius: 14px;
    overflow: hidden;
  }

  /* Dataframes / tables rounded to match card style */
  div[data-testid="stDataFrame"] {
    border-radius: 14px;
    overflow: hidden;
    border: 1px solid var(--dana-blue-border);
  }

  /* Badge */
  .badge {
    display: inline-block;
    border-radius: 999px;
    padding: 3px 12px;
    font-size: 11px;
    font-weight: 600;
  }
  .badge-pos { background: #d1fae5; color: #065f46; }
  .badge-neg { background: #fee2e2; color: #991b1b; }
  .badge-neu { background: #dbeafe; color: #1e40af; }
  .badge-nb  { background: #fef3c7; color: #92400e; }
  .badge-svm { background: #ede9fe; color: #4c1d95; }

  /* Pipeline step */
  .pipe-step {
    background: var(--dana-blue-light);
    border: 1px solid var(--dana-blue-border);
    border-radius: 16px;
    padding: 1rem 1.25rem;
    margin-bottom: 0.75rem;
    display: flex;
    gap: 1rem;
    align-items: flex-start;
    transition: transform 0.15s ease, box-shadow 0.15s ease;
  }
  .pipe-step:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 18px rgba(5,129,233,0.14);
  }
  .step-num {
    width: 30px; height: 30px;
    background: var(--dana-blue); color: #fff;
    border-radius: 50%;
    display: flex; align-items: center; justify-content: center;
    font-size: 13px; font-weight: 700;
    flex-shrink: 0;
  }
  .step-body .step-title {
    font-size: 13.5px; font-weight: 600; color: var(--dana-ink); margin-bottom: 4px;
  }
  .step-body .step-desc {
    font-size: 12px; color: var(--dana-muted); line-height: 1.65;
  }
  .step-tags { display: flex; flex-wrap: wrap; gap: 5px; margin-top: 8px; }
  .stag {
    background: #ffffff; color: #374151;
    border: 1px solid var(--dana-blue-border);
    border-radius: 999px; padding: 2px 10px; font-size: 11px;
  }
  .stag-blue { background:#ffffff; color:#0568c4; border-color:var(--dana-blue-border); }
  .stag-green { background:#f0fdf4; color:#166534; border-color:#bbf7d0; }
  .stag-amber { background:#fffbeb; color:#92400e; border-color:#fde68a; }

  /* ───────── Topbar (header) — consistent on every page ───────── */
  .topbar {
    background: #1473E6;
    border-bottom: 2px solid var(--dana-blue-light);
    border-radius: 16px;
    padding: 1rem 1.25rem;
    margin-bottom: 1.25rem;
    box-shadow: 0 2px 10px rgba(5,129,233,0.06);
    display: flex;
    align-items: center;
    gap: 12px;
  }
  .topbar-title { font-size: 18px; font-weight: 800; color: #ffffff ; margin: 0; }

  /* ───────── Footer — consistent on every page ───────── */
  .app-footer {
    background: linear-gradient(135deg, var(--dana-blue), var(--dana-blue-dark));
    border-radius: 16px;
    padding: 1rem 1.5rem;
    margin-top: 1.5rem;
    text-align: center;
    color: rgba(255,255,255,0.9);
    box-shadow: 0 2px 10px rgba(5,129,233,0.18);
  }
  .app-footer .footer-title { font-size: 13px; font-weight: 700; color: #ffffff; }
  .app-footer .footer-sub { font-size: 11px; color: rgba(255,255,255,0.7); margin-top: 2px; }

  /* Sidebar nav item */
  .nav-group-label {
    font-size: 10px; font-weight: 700;
    color: rgba(255,255,255,0.45);
    text-transform: uppercase;
    letter-spacing: 0.08em;
    padding: 8px 0 4px 4px;
  }

  /* Summary boxes */
  .summary-box {
    text-align: center;
    border-radius: 14px;
    padding: 1rem 0.5rem;
  }
  .summary-val { font-size: 30px; font-weight: 700; }
  .summary-label { font-size: 12px; font-weight: 600; margin-top: 4px; }
  .summary-sub { font-size: 11px; margin-top: 2px; opacity: 0.8; }
</style>
""", unsafe_allow_html=True)

# ═════════════════════════════════════════════
# LOKASI DATASET (otomatis dideteksi)
# Dashboard ini mencari dataset secara berurutan:
#   1) folder "BDT/" (atau folder lain) di sebelah file dashboard ini
#   2) file .zip (mis. BDT.zip) di folder yang sama -> diekstrak otomatis ke .bdt_cache
#   3) folder "data/" di sebelah file dashboard ini
# Tujuannya: dashboard tetap bisa jalan tanpa perlu hardcode path absolut.
# ═════════════════════════════════════════════
APP_DIR = Path(__file__).resolve().parent
CACHE_DIR = APP_DIR / ".bdt_cache"

REQUIRED_FILE = "dana_full_labeled.csv"


def _has_required_data(folder: Path) -> bool:
    """Cek apakah folder ini sudah punya file wajib (dana_full_labeled.csv)."""
    return folder.is_dir() and (folder / REQUIRED_FILE).exists()


def _find_data_folder(roots):
    """Cari folder yang langsung berisi dana_full_labeled.csv, baik
    folder root itu sendiri maupun sub-folder (mis. BDT/) di dalamnya."""
    for root in roots:
        if not root.exists() or not root.is_dir():
            continue
        if _has_required_data(root):
            return root
        for child in sorted(root.iterdir()):
            if child.is_dir() and _has_required_data(child):
                return child
    return None


def _extract_zip(zip_path: Path) -> Path:
    """Ekstrak zip ke cache lokal. Hanya ekstrak ulang kalau file zip
    berubah (dicek dari ukuran + waktu modifikasi), supaya cepat."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    target = CACHE_DIR / zip_path.stem
    fingerprint = f"{zip_path.stat().st_mtime_ns}_{zip_path.stat().st_size}"
    marker = target / ".fingerprint"

    already_fresh = (
        target.exists()
        and marker.exists()
        and marker.read_text().strip() == fingerprint
    )

    if not already_fresh:
        if target.exists():
            shutil.rmtree(target)
        target.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(target)
        marker.write_text(fingerprint)

    return _find_data_folder([target]) or target


def _find_zip_candidates(roots):
    """Kumpulkan semua file .zip yang ada di folder-folder kandidat (roots)."""
    zips = []
    for root in roots:
        if root.exists() and root.is_dir():
            zips.extend(sorted(root.glob("*.zip")))
    return zips


def resolve_data_dir():
    """Cari lokasi dataset secara otomatis: folder BDT siap pakai dulu,
    kalau tidak ada baru cari file .zip dan ekstrak otomatis."""
    search_roots = [
        APP_DIR,
        APP_DIR / "data",
        APP_DIR / "BDT",
        Path.cwd(),
        Path.cwd() / "data",
    ]

    folder = _find_data_folder(search_roots)
    if folder:
        return folder

    for zp in _find_zip_candidates(search_roots):
        try:
            extracted = _extract_zip(zp)
            if _has_required_data(extracted):
                return extracted
        except (zipfile.BadZipFile, OSError):
            continue

    return None


# Path folder dataset final yang dipakai di seluruh halaman dashboard
DATA_DIR = resolve_data_dir()



# ═════════════════════════════════════════════
# LOAD & PREPROCESS DATASET UTAMA (dana_full_labeled.csv)
# Di-cache oleh Streamlit (@st.cache_data) supaya tidak diproses ulang
# setiap kali pindah halaman/navigasi — hanya jalan ulang kalau DATA_DIR berubah.
# Mengembalikan dict besar (lihat blok `return` di akhir fungsi) yang berisi
# semua agregasi siap pakai untuk tiap halaman (statistik, tren, wordcloud, dst).
# ═════════════════════════════════════════════
@st.cache_data(show_spinner="Memuat & memproses data DANA...")
def load_data(data_dir: str):

    import pandas as pd
    from collections import Counter

    data_path = Path(data_dir)

    def read_csv_if_exists(name):
        f = data_path / name
        return pd.read_csv(f) if f.exists() else None

    df = read_csv_if_exists("dana_full_labeled.csv")
    if df is None:
        raise FileNotFoundError(f"{REQUIRED_FILE} tidak ditemukan di {data_path}") 

    total = len(df)

    # ── Statistik dasar: jumlah ulasan per-label sentimen ──────────────
    sentiment_counts = df["label_text"].value_counts()

    pos_n = int(sentiment_counts.get("Positif", 0))
    neg_n = int(sentiment_counts.get("Negatif", 0))
    neu_n = int(sentiment_counts.get("Netral", 0)) 

    # ── Tren sentimen per-minggu (untuk halaman "Tren Per-Minggu") ───────
    df["review_date"] = pd.to_datetime(
        df["review_date"],
        errors="coerce"
    )

    df["month"] = df["review_date"].dt.strftime("%Y-%m")

    trend = (
        df.groupby(["month", "label_text"])
        .size()
        .reset_index(name="count")
        .sort_values("month")
    )

    # ── Rata-rata rating bintang per kelas sentimen ────────────────────
    avg_rating = (
        df.groupby("label_text")["rating"]
        .mean()
        .reset_index()
        .round(2)
    )

    # ── Distribusi jumlah ulasan per-topik hasil LDA ───────────────────
    topic_dist = (
        df["topic_name"]
        .value_counts()
        .reset_index()
    )

    topic_dist.columns = [
        "topic_name",
        "count"
    ]

    # ── Komposisi sentimen di dalam tiap topik LDA ─────────────────────
    topic_sent = (
        df.groupby(
            ["topic_name", "label_text"]
        )
        .size()
        .reset_index(name="count")
    )

    # ── Hitung frekuensi kata (untuk wordcloud) ────────────────────────
    def top_words(texts, n=50):

        text = " ".join(
            texts.dropna().astype(str)
        )

        words = text.split()

        return Counter(words).most_common(n)

    # Top kata paling sering muncul, dipecah per kelas sentimen (Positif/Negatif/Netral)
    wc_pos = top_words(
        df.loc[
            df["label_text"] == "Positif",
            "review_text"
        ]
    )

    wc_neg = top_words(
        df.loc[
            df["label_text"] == "Negatif",
            "review_text"
        ]
    )

    wc_neu = top_words(
        df.loc[
            df["label_text"] == "Netral",
            "review_text"
        ]
    )

    # Top kata per-topik LDA (untuk halaman "Wordcloud Topik")
    wc_topic = {}

    for topic in sorted(
        df["topic_name"].dropna().unique()
    ):

        wc_topic[topic] = top_words(
            df.loc[
                df["topic_name"] == topic,
                "review_text"
            ]
        )

    # ── Daftar ulasan contoh: paling positif, paling negatif, & paling disukai ──
    top_positive = (
        df[df["label_text"] == "Positif"]
        .sort_values(
            ["likes", "rating"],
            ascending=False
        )
        .head(10)
    )

    top_negative = (
        df[df["label_text"] == "Negatif"]
        .sort_values(
            ["likes", "rating"],
            ascending=False
        )
        .head(10)
    )

    most_liked = (
        df.sort_values(
            "likes",
            ascending=False
        )
        .head(20)
    )

    # ── Ukuran data latih/uji (dari file dana_train.csv & dana_test.csv) ──
    train_df = read_csv_if_exists("dana_train.csv")
    test_df = read_csv_if_exists("dana_test.csv")

    train_size = len(train_df) if train_df is not None else None
    test_size = len(test_df) if test_df is not None else None

    # ═════════════════════════════════════════════
    # EVALUASI MODEL NB & SVM PADA DATA TEST (dana_test.csv)
    # Hanya jalan kalau vectorizer.pkl, model_nb.pkl, model_svm.pkl, dan
    # kolom "label" di dana_test.csv semuanya tersedia. Hasilnya dipakai
    # di halaman Naive Bayes / SVM / Confusion Matrix / Perbandingan Model.
    # ═════════════════════════════════════════════
    models_ready = False
    y_test = nb_pred = svm_pred = None
    nb_metrics = svm_metrics = None
    nb_cm = svm_cm = None
    nb_report_df = svm_report_df = None

    vec_path = data_path / "vectorizer.pkl"
    nb_path = data_path / "model_nb.pkl"
    svm_path = data_path / "model_svm.pkl"

    if (
        test_df is not None
        and vec_path.exists()
        and nb_path.exists()
        and svm_path.exists()
        and "label" in test_df.columns
    ):
        try:
            import joblib
            from sklearn.metrics import (
                accuracy_score,
                precision_score,
                recall_score,
                f1_score,
                confusion_matrix,
                classification_report,
            )

            # Load model & vectorizer hasil training dari notebook (file .pkl)
            vectorizer = joblib.load(vec_path)
            model_nb = joblib.load(nb_path)
            model_svm = joblib.load(svm_path)

            # Transform teks test set ke representasi TF-IDF, lalu prediksi dengan kedua model
            X_test = vectorizer.transform(test_df["review_text"].astype(str))
            y_test = test_df["label"].astype(int)

            nb_pred = model_nb.predict(X_test)
            svm_pred = model_svm.predict(X_test)

            # Urutan label numerik & nama kelas harus konsisten dengan label_map
            # di halaman analisis_ulasan: -1=Negatif, 0=Netral, 1=Positif
            label_order = [-1, 0, 1]
            label_names = ["Negatif", "Netral", "Positif"]

            # Ringkas metrik utama (accuracy/precision/recall/f1) jadi satu dict
            def summarize(y_true, y_pred):
                return {
                    "accuracy": accuracy_score(y_true, y_pred),
                    "precision": precision_score(
                        y_true, y_pred, average="weighted", zero_division=0
                    ),
                    "recall": recall_score(
                        y_true, y_pred, average="weighted", zero_division=0
                    ),
                    "f1": f1_score(
                        y_true, y_pred, average="weighted", zero_division=0
                    ),
                }

            nb_metrics = summarize(y_test, nb_pred)
            svm_metrics = summarize(y_test, svm_pred)

            # Confusion matrix kedua model (dipakai di halaman "Confusion Matrix")
            nb_cm = confusion_matrix(y_test, nb_pred, labels=label_order)
            svm_cm = confusion_matrix(y_test, svm_pred, labels=label_order)

            # Classification report per-kelas (precision/recall/f1/support), jadi DataFrame
            nb_report_df = pd.DataFrame(
                classification_report(
                    y_test, nb_pred, labels=label_order,
                    target_names=label_names, output_dict=True,
                    zero_division=0,
                )
            ).T.loc[label_names]

            svm_report_df = pd.DataFrame(
                classification_report(
                    y_test, svm_pred, labels=label_order,
                    target_names=label_names, output_dict=True,
                    zero_division=0,
                )
            ).T.loc[label_names]

            models_ready = True
        except Exception:
            # Kalau ada apapun yang gagal (file korup, kolom hilang, dst),
            # models_ready=False -> halaman evaluasi akan menampilkan pesan warning saja
            models_ready = False


    # ── Kumpulkan semua hasil olahan di atas jadi satu dict, dipakai sebagai
    # sumber data tunggal (variabel global `D`) di seluruh halaman dashboard ──
    return {
        "df": df,

        "total": total,

        "pos_n": pos_n,
        "neg_n": neg_n,
        "neu_n": neu_n,

        "trend": trend,

        "avg_rating": avg_rating,

        "topic_dist": topic_dist,

        "topic_sent": topic_sent,

        "wc_pos": wc_pos,
        "wc_neg": wc_neg,
        "wc_neu": wc_neu,

        "wc_topic": wc_topic,

        "top_positive": top_positive,
        "top_negative": top_negative,

        "most_liked": most_liked,

        "train_size": train_size,
        "test_size": test_size,

        "models_ready": models_ready,

        "y_test": y_test,
        "nb_pred": nb_pred,
        "svm_pred": svm_pred,

        "nb": nb_metrics,
        "svm": svm_metrics,

        "nb_cm": nb_cm,
        "svm_cm": svm_cm,

        "nb_report_df": nb_report_df,
        "svm_report_df": svm_report_df,
    }


# Eksekusi load_data sekali (hasilnya di-cache Streamlit) -> dict `D` ini
# jadi sumber data tunggal yang dipakai berulang kali di semua halaman di bawah
D = load_data(str(DATA_DIR))

# Palet warna baku untuk label sentimen (dipakai di beberapa chart Plotly):
# Positif = hijau, Negatif = merah, Netral = biru
COLOR = {
    "Positif": "#2ecc71",
    "Negatif": "#e74c3c",
    "Netral": "#3498db"
}


# ═════════════════════════════════════════════
# HALAMAN EVALUASI MODEL (dipakai bersama oleh halaman "Naive Bayes" & "SVM")
# Menampilkan: 4 KPI card (accuracy/precision/recall/f1), tabel classification
# report (mode dashboard/raw), bar chart perbandingan metrik per kelas,
# confusion matrix, dan narasi insight otomatis berdasarkan f1-score tiap kelas.
# model_key: "nb" atau "svm" -> dipakai untuk ambil data terkait dari dict `D`
# ═════════════════════════════════════════════
def render_model_eval_page(model_key, model_label, badge_class):


    if not D["models_ready"]:
        st.warning(
            "File model atau dataset evaluasi belum lengkap "
            "(vectorizer.pkl / model.pkl / dana_test.csv)."
        )
        return

    metrics = D[model_key]
    cm = D[f"{model_key}_cm"]
    report_df = D[f"{model_key}_report_df"]

    classes = ["Negatif", "Netral", "Positif"]

    # ── 4 KPI card: Accuracy / Precision / Recall / F1-Score ───────────
    c1, c2, c3, c4 = st.columns(4)

    with c1:
        st.markdown(f"""
        <div class="card total">
            <div class="title">Accuracy</div>
            <div class="value">{metrics['accuracy']:.4f}</div>
            <div class="sub blue">Model Performance</div>
        </div>
        """, unsafe_allow_html=True)

    with c2:
        st.markdown(f"""
        <div class="card train">
            <div class="title">Precision</div>
            <div class="value">{metrics['precision']:.4f}</div>
            <div class="sub green">Rata-rata presisi kelas</div>
        </div>
        """, unsafe_allow_html=True)

    with c3:
        st.markdown(f"""
        <div class="card test">
            <div class="title">Recall</div>
            <div class="value">{metrics['recall']:.4f}</div>
            <div class="sub orange">Kemampuan deteksi kelas</div>
        </div>
        """, unsafe_allow_html=True)

    with c4:
        st.markdown(f"""
        <div class="card topic">
            <div class="title">F1-Score</div>
            <div class="value">{metrics['f1']:.4f}</div>
            <div class="sub green">Balance precision-recall</div>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("<div style='margin-top: 50px;'></div>", unsafe_allow_html=True)

    # ── Tabel classification report, dengan toggle "Dashboard Mode" (tabel rapi)
    # vs "Raw Sklearn Report Mode" (tampilan teks mentah ala sklearn) ──────────
    with st.container(border=True):

        st.markdown(f"### Report Evaluasi Model {model_label}")

        if "view_mode" not in st.session_state:
            st.session_state.view_mode = "dashboard"

        col1, col2 = st.columns(2)

        with col1:
            if st.button("Dashboard Mode", use_container_width=True):
                st.session_state.view_mode = "dashboard"

        with col2:
            if st.button("Raw Sklearn Report Mode", use_container_width=True):
                st.session_state.view_mode = "raw"

        if st.session_state.view_mode == "raw":

            st.markdown(f"""
            ```
            Accuracy: {metrics['accuracy']:.4f}

                          precision    recall  f1-score   support

                Negatif       {report_df.loc['Negatif','precision']:.2f}      {report_df.loc['Negatif','recall']:.2f}      {report_df.loc['Negatif','f1-score']:.2f}       {int(report_df.loc['Negatif','support'])}
                  Netral       {report_df.loc['Netral','precision']:.2f}      {report_df.loc['Netral','recall']:.2f}      {report_df.loc['Netral','f1-score']:.2f}       {int(report_df.loc['Netral','support'])}
                Positif       {report_df.loc['Positif','precision']:.2f}      {report_df.loc['Positif','recall']:.2f}      {report_df.loc['Positif','f1-score']:.2f}       {int(report_df.loc['Positif','support'])}

                accuracy                           {metrics['accuracy']:.2f}       {int(cm.sum())}
              macro avg       {metrics['precision']:.2f}      {metrics['recall']:.2f}      {metrics['f1']:.2f}
            weighted avg       {metrics['precision']:.2f}      {metrics['recall']:.2f}      {metrics['f1']:.2f}
            ```
            """, unsafe_allow_html=True)

        else:
            st.dataframe(report_df.round(4), use_container_width=True)
    
    st.markdown("<div style='margin-top: 50px;'></div>", unsafe_allow_html=True)

    # ── Bar chart perbandingan precision/recall/f1-score per kelas sentimen ──
    with st.container(border=True):

        st.markdown(f"### Perbandingan Evaluasi {model_label}")

        chart_df = report_df.reset_index().rename(columns={"index": "Kelas"})
        chart_df = chart_df.melt(
            id_vars="Kelas",
            value_vars=["precision", "recall", "f1-score"],
            var_name="Metric",
            value_name="Score"
        )

        fig = px.bar(
            chart_df,
            x="Kelas",
            y="Score",
            color="Metric",
            barmode="group",
            color_discrete_sequence=["#3b82f6", "#f59e0b", "#10b981"],
        )

        fig.update_layout(
            height=360,
            yaxis_range=[0, 1.1],
            plot_bgcolor="#fafafa",
            margin=dict(t=10, b=10, l=10, r=10),
        )

        st.plotly_chart(fig, use_container_width=True)
    
    st.markdown("<div style='margin-top: 50px;'></div>", unsafe_allow_html=True)

    # ── Heatmap confusion matrix: baris = label sebenarnya, kolom = label prediksi ──
    with st.container(border=True):

        st.markdown(f"### Confusion Matrix  {model_label}")

        fig_cm = px.imshow(
            cm,
            text_auto=True,
            x=classes,
            y=classes,
            color_continuous_scale="Blues",
            labels=dict(x="Predicted", y="Actual"),
        )

        fig_cm.update_layout(
            height=420,
            margin=dict(t=10, b=10, l=10, r=10),
        )

        st.plotly_chart(fig_cm, use_container_width=True)

    st.markdown("<div style='margin-top: 30px;'></div>", unsafe_allow_html=True)

    # ── Narasi insight otomatis: kelas dengan F1 terbaik/terendah + rata-rata makro ──
    best_class = report_df["f1-score"].idxmax()
    best_f1 = report_df["f1-score"].max()

    worst_class = report_df["f1-score"].idxmin()
    worst_f1 = report_df["f1-score"].min()

    macro_f1 = report_df["f1-score"].mean()

    st.markdown(f"""
    <div class='dash-card'>

    <div class='card-title'>
    Insight Evaluasi Model {model_label}
    </div>

    <div style="line-height:1.8; font-size:15px">

    <b>Kinerja Terbaik</b><br>
    Model menunjukkan performa paling stabil pada kelas
    <b>{best_class}</b> dengan F1-Score sebesar
    <b>{best_f1:.4f}</b>. Hal ini menunjukkan bahwa model mampu mengenali pola kelas ini dengan baik dan konsisten.

    <b>Kinerja Terendah</b><br>
    Performa terlemah terjadi pada kelas
    <b>{worst_class}</b> dengan F1-Score sebesar
    <b>{worst_f1:.4f}</b>.
    Hal ini mengindikasikan adanya tantangan dalam membedakan pola teks pada kelas tersebut, kemungkinan akibat ketidakseimbangan data atau kemiripan antar kelas.


    <b>Rata-rata Performa Model</b><br>
    Secara keseluruhan, model memiliki rata-rata F1-Score (macro) sebesar
    <b>{macro_f1:.4f}</b>, yang mencerminkan keseimbangan performa antar kelas.


    <b>Dataset Evaluasi</b><br>
    Evaluasi dilakukan menggunakan total
    <b>{int(cm.sum()):,}</b> data testing dari file
    <code>dana_test.csv</code>.

    </div>

    </div>
    """, unsafe_allow_html=True)

# ═════════════════════════════════════════════
# SIDEBAR — Logo/header DANA + menu navigasi antar halaman
# Navigasi dikelola lewat st.session_state["page"]; setiap klik nav_button
# mengubah session_state dan rerun, lalu blok routing (if/elif page == ...)
# di bagian bawah file akan merender halaman yang sesuai.
# ═════════════════════════════════════════════
with st.sidebar:
    st.markdown("""
    <div style="text-align:center;padding:22px 0 14px;">
        <div style="display:inline-flex;align-items:center;justify-content:center;
                    background:#ffffff;border-radius:14px;padding:8px 22px;margin-bottom:10px;">
            <span style="font-size:1.3rem;font-weight:900;color:#1473E6;letter-spacing:-0.02em;">DANA</span>
        </div>
        <div style="font-size:1rem;font-weight:800;letter-spacing:0.2px;color:#ffffff;margin-top:4px;">
            Dashboard Analisis Sentimen Aplikasi DANA
        </div>
    </div>
    <hr style="border:none;border-top:1px solid rgba(255,255,255,0.2);margin:0 0 14px;">
    """, unsafe_allow_html=True)
    

    st.markdown("<div class='nav-group-label'>Utama</div>", unsafe_allow_html=True)
    # Pengelompokan menu sidebar per kategori. Key (kanan) = id halaman yang
    # dicocokkan dengan blok routing "if/elif page == ..." di bawah.
    pages_main = {
        "Overview": "overview",
        "Alur Pipeline": "pipeline",
    }
    pages_sent = {
        "Distribusi Sentimen": "dist_sentimen",
        "Tren Per-Minggu": "tren",
        "Rating Per-Sentimen": "rating",
    }
    pages_topic = {
        "Distribusi Topik LDA": "dist_topik",
        "Sentimen Per-Topik": "sentimen_topik",
    }
    pages_text = {
        "Wordcloud Sentimen": "wc_sentimen",
        "Wordcloud Topik": "wc_topik",
    }
    pages_model = {
        "Naive Bayes": "naive_bayes",
        "SVM": "svm_page",
        "Confusion Matrix": "confusion",
        "Perbandingan Model": "perbandingan",
    }
    pages_prediksi = {
        "Analisis Ulasan": "analisis_ulasan",
    }

    # Gabungkan semua grup jadi satu lookup label -> id halaman
    all_pages = {}
    all_pages.update(pages_main)
    all_pages.update(pages_sent)
    all_pages.update(pages_topic)
    all_pages.update(pages_text)
    all_pages.update(pages_model)
    all_pages.update(pages_prediksi)

    def nav_button(label, key):
        """Render satu tombol navigasi sidebar. Tombol jadi tipe 'primary'
        (highlight) kalau halaman terkait sedang aktif/dibuka."""
        sel = st.session_state.get("page", "overview")
        is_active = (all_pages[label] == sel)
        if st.button(
            label,
            key=key,
            use_container_width=True,
            type="primary" if is_active else "secondary",
        ):
            st.session_state["page"] = all_pages[label]
            st.rerun()

    # Render tiap grup menu sebagai daftar tombol, dipisah label kategori
    st.markdown("<div class='nav-group-label'> </div>", unsafe_allow_html=True)
    for lbl in pages_main:
        nav_button(lbl, f"nav_{all_pages[lbl]}")

    st.markdown("<div class='nav-group-label'>Analisis Sentimen</div>", unsafe_allow_html=True)
    for lbl in pages_sent:
        nav_button(lbl, f"nav_{all_pages[lbl]}")

    st.markdown("<div class='nav-group-label'>Topic Modeling</div>", unsafe_allow_html=True)
    for lbl in pages_topic:
        nav_button(lbl, f"nav_{all_pages[lbl]}")

    st.markdown("<div class='nav-group-label'>Eksplorasi Teks</div>", unsafe_allow_html=True)
    for lbl in pages_text:
        nav_button(lbl, f"nav_{all_pages[lbl]}")

    st.markdown("<div class='nav-group-label'>Model ML</div>", unsafe_allow_html=True)
    for lbl in pages_model:
        nav_button(lbl, f"nav_{all_pages[lbl]}")
    st.markdown("<div class='nav-group-label'>Prediksi & Insight</div>", unsafe_allow_html=True)
    for lbl in pages_prediksi:
        nav_button(lbl, f"nav_{all_pages[lbl]}")

    # ── Statistik ringkas (persentase positif/negatif) untuk ditampilkan di sidebar ──
    _tot = D.get("total")
    if _tot:
        _pos_pct = D["pos_n"] / _tot * 100
        _neg_pct = D["neg_n"] / _tot * 100

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("""
    <div style='font-size:10px;color:rgba(255,255,255,0.55);text-align:center;padding-top:0.75rem;
                border-top:1px solid rgba(255,255,255,0.15)'>
      Dashboard Analisis Sentimen Aplikasi DANA
    </div>""", unsafe_allow_html=True)

# ═════════════════════════════════════════════
# ROUTING HALAMAN
# Baca halaman aktif dari session_state (default "overview"), lalu ambil
# judul + subtitle dari PAGE_TITLES untuk ditampilkan di topbar.
# Konten sebenarnya dirender oleh blok if/elif page == "..." di bawah.
# ═════════════════════════════════════════════
if "page" not in st.session_state:
    st.session_state["page"] = "overview"

page = st.session_state["page"]

PAGE_TITLES = {
    "overview":       ("Overview", "dana_full_labeled.csv · Google Play Store · id.dana"),
    "pipeline":       ("Alur Pipeline", "9 tahapan proses dari scraping hingga visualisasi"),
    "dist_sentimen":  ("Distribusi Sentimen", "Pie & Bar chart distribusi label sentimen"),
    "tren":           ("Tren Per-Minggu", "Perkembangan sentimen dari waktu ke waktu"),
    "rating":         ("Rating Per-Sentimen", "Rata-rata bintang berdasarkan label sentimen"),
    "dist_topik":     ("Distribusi Topik LDA", "Jumlah ulasan per-topik yang ditemukan LDA"),
    "sentimen_topik": ("Sentimen Per Topik", "Komposisi sentimen dalam tiap topik LDA"),
    "wc_sentimen":    ("Wordcloud Sentimen", "Kata-kata dominan per kelompok sentimen"),
    "wc_topik":       ("Wordcloud Topik", "Kata-kata dominan per-topik LDA"),
    "naive_bayes":    ("Naive Bayes", "Performa Multinomial Naive Bayes + TF-IDF + SMOTE"),
    "svm_page":       ("SVM", "Performa LinearSVC + TF-IDF + SMOTE"),
    "confusion":      ("Confusion Matrix", "Visualisasi prediksi vs aktual kedua model"),
    "perbandingan":   ("Perbandingan Model", "Naive Bayes vs SVM — Accuracy & F1"),
    "analisis_ulasan": ("Analisis Ulasan", "Eksplorasi & Insight Data Review")

}
title, subtitle = PAGE_TITLES.get(page, ("Dashboard", ""))

# ── Render topbar (judul halaman aktif, di atas konten) ────────────────
st.markdown(f"""
<div class='topbar'>
  <div>
    <span class='topbar-title'>{title}</span><br>
  </div>
</div>
""", unsafe_allow_html=True)

# ── CSS untuk kartu KPI bergaya gradient (.card / .card.total/.train/.test/.topic)
# dipakai di halaman evaluasi model (Accuracy/Precision/Recall/F1) ─────────────
st.markdown("""
<style>
.card{
    border-radius:18px;
    padding:20px;
    color:white;
    text-align:center;
    box-shadow:0 4px 12px rgba(0,0,0,0.12);
    margin-bottom:10px;
}

.card.total{
    background:linear-gradient(135deg,#2563EB,#3B82F6);
}

.card.train{
    background:linear-gradient(135deg,#059669,#10B981);
}

.card.test{
    background:linear-gradient(135deg,#EA580C,#F97316);
}

.card.topic{
    background:linear-gradient(135deg,#7C3AED,#A855F7);
}

.title{
    font-size:15px;
    font-weight:600;
    opacity:0.9;
}

.value{
    font-size:34px;
    font-weight:700;
    margin:8px 0;
}

.sub{
    font-size:13px;
    opacity:0.9;
}
</style>
""", unsafe_allow_html=True)

# ── CSS untuk kartu ringkasan sentimen (.sentiment-card .positive/.negative/.neutral)
# dipakai di halaman Overview & Distribusi Sentimen untuk highlight pos/neg/netral ──
st.markdown("""
<style>
.sentiment-card{
    border-radius:18px;
    padding:20px;
    color:white;
    text-align:center;
    box-shadow:0 4px 12px rgba(0,0,0,0.10);
}

.positive{
    background:linear-gradient(135deg,#16A34A,#22C55E);
}

.negative{
    background:linear-gradient(135deg,#DC2626,#EF4444);
}

.neutral{
    background:linear-gradient(135deg,#64748B,#94A3B8);
}

.title{
    font-size:15px;
    font-weight:600;
    opacity:0.95;
}

.value{
    font-size:32px;
    font-weight:700;
    margin:8px 0;
}

.sub{
    font-size:13px;
    opacity:0.9;
}
</style>
""", unsafe_allow_html=True)

# ═════════════════════════════════════════════════════════════════════════
# HALAMAN: OVERVIEW
# Ringkasan umum dataset: total ulasan, jumlah topik, persentase tiap
# sentimen, info pelabelan (Gemini + IndoBERT agreement), dan split train/test.
# ═════════════════════════════════════════════════════════════════════════
if page == "overview":

    total_reviews = D["total"]

    topic_count = D["df"]["topic_name"].nunique()

    pos_pct = (D["pos_n"] / total_reviews) * 100
    neg_pct = (D["neg_n"] / total_reviews) * 100
    neu_pct = (D["neu_n"] / total_reviews) * 100

    train_size = D["train_size"]
    test_size = D["test_size"]

    has_split = (
        train_size is not None
        and test_size is not None
    )

    split_total = (
        train_size + test_size
        if has_split
        else None
    )

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        st.markdown(f"""
        <div class="card total">
            <div class="title">Total Ulasan</div>
            <div class="value">{total_reviews:,}</div>
            <div class="sub green">Dataset Final</div>
        </div>
        """.replace(",", "."), unsafe_allow_html=True)

    with c2:
        train_pct = (train_size / split_total * 100) if has_split else 0

        st.markdown(f"""
        <div class="card train">
            <div class="title">Data Training</div>
            <div class="value">{f"{train_size:,}".replace(",", ".") if has_split else "—"}</div>
            <div class="sub blue">
                {f"{train_pct:.0f}% dari {split_total:,}".replace(",", ".") + " data"
                if has_split else "dana_train.csv tidak ditemukan"}
            </div>
        </div>
        """, unsafe_allow_html=True)

    with c3:
        test_pct = (test_size / split_total * 100) if has_split else 0

        st.markdown(f"""
        <div class="card test">
            <div class="title">Data Test</div>
            <div class="value">{f"{test_size:,}".replace(",", ".") if has_split else "—"}</div>
            <div class="sub orange">
                {f"{test_pct:.0f}% dari {split_total:,}".replace(",", ".") + " data"
                if has_split else "dana_test.csv tidak ditemukan"}
            </div>
        </div>
        """, unsafe_allow_html=True)

    with c4:
        st.markdown(f"""
        <div class="card topic">
            <div class="title">Topik LDA</div>
            <div class="value">{topic_count}</div>
            <div class="sub green">{f"{total_reviews:,}".replace(",", ".")} ulasan</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<div style='margin-top: 50px;'></div>", unsafe_allow_html=True)

    fig_pie = px.pie(
        names=[
            "Positif",
            "Negatif",
            "Netral"
        ],
        values=[
            D["pos_n"],
            D["neg_n"],
            D["neu_n"]
        ],
        color=[
            "Positif",
            "Negatif",
            "Netral"
        ],
        color_discrete_map=COLOR,
        hole=0.42
    )

    fig_pie.update_traces(
        textinfo="percent+label",
        textfont_size=12
    )

    fig_pie.update_layout(
        showlegend=False,
        height=400,
        margin=dict(t=20, b=20, l=20, r=20)
    )
    

    with st.container(border=True):

        st.markdown("### Distribusi Sentimen Keseluruhan")

        st.plotly_chart(
            fig_pie,
            use_container_width=True
        )
        
    st.markdown("<div style='margin-top: 50px;'></div>", unsafe_allow_html=True)

    fig_bar = px.bar(
        D["topic_dist"],
        x="count",
        y="topic_name",
        orientation="h",
        color="count",
        color_continuous_scale="Blues",
        labels={
            "count": "Jumlah Ulasan",
            "topic_name": ""
        },
        text="count"
    )

    fig_bar.update_traces(
        textposition="outside"
    )

    fig_bar.update_layout(
        coloraxis_showscale=False,
        yaxis=dict(
            autorange="reversed"
        ),
        height=450
    )


    with st.container(border=True):

        st.markdown("### Distribusi Ulasan Per-Topik LDA")

        st.plotly_chart(
            fig_bar,
            use_container_width=True
        )

    st.markdown("<div style='margin-top: 50px;'></div>", unsafe_allow_html=True)

    agreement_count = total_reviews


    with st.container(border=True):

        st.markdown("### Labeling Strategy dengan Gemini dan IndoBERT Agreement")
        
        st.markdown("<div style='margin-top: 10px;'></div>", unsafe_allow_html=True)
        col1, col2, col3 = st.columns(3)

        with col1:
            st.info(
                "**Labeling Model dengan Gemini 2.5 Flash**\n\n"
                "Model ini digunakan untuk melakukan pelabelan sentimen secara otomatis menggunakan LLM.\n\n"
                "**Output label:**\n"
                "- Positif: opini mendukung / bernilai baik\n"
                "- Negatif: opini kritik / keluhan\n"
                "- Netral: opini informatif tanpa sentimen kuat\n\n"
                "Berperan sebagai **pseudo-label generator (label awal)**."
            )

        with col2:
            st.success(
                "**Validation Model dengan IndoBERT**\n\n"
                "Model NLP pretrained bahasa Indonesia: w11wo/indonesian-roberta-base-sentiment-classifier\n\n"
                "**Fungsi utama:**\n"
                "- Memprediksi sentimen berbasis deep learning\n"
                "- Memvalidasi hasil labeling dari Gemini\n"
                "- Menjaga konsistensi dan akurasi label dataset\n\n"
                "Berperan sebagai **validator model**."
            )

        with col3:
            st.warning(
                f"**Agreement Filtering**\n\n"
                "Proses penyaringan data berdasarkan kesesuaian label dari dua model (Gemini dan IndoBERT).\n\n"
                "**Aturan agreement:**\n"
                "- Jika label sama maka, data dianggap valid\n"
                "- Jika berbeda maka, data tidak digunakan / difilter\n\n"
                "**Hasil akhir:**\n"
                f"{agreement_count:,} ulasan lolos agreement\n\n"
                "Dataset ini digunakan sebagai **data final training/analysis**."
            )

    st.markdown("<div style='margin-top: 50px;'></div>", unsafe_allow_html=True)
    with st.container(border=True):
        st.markdown("### Ringkasan Distribusi Sentimen")
        st.markdown("<div style='margin-top: 10px;'></div>", unsafe_allow_html=True)
        c1, c2, c3 = st.columns(3)

        with c1:
            st.markdown(f"""
            <div class="sentiment-card positive">
                <div class="title">Positif</div>
                <div class="value">{pos_pct:.2f}%</div>
                <div class="sub green">{D['pos_n']:,} ulasan</div>
            </div>
            """.replace(",", "."), unsafe_allow_html=True)

        with c2:
            st.markdown(f"""
            <div class="card sentiment-card negative">
                <div class="title">Negatif</div>
                <div class="value">{neg_pct:.2f}%</div>
                <div class="sub red">{D['neg_n']:,} ulasan</div>
            </div>
            """.replace(",", "."), unsafe_allow_html=True)

        with c3:
            st.markdown(f"""
            <div class="card sentiment-card neutral">
                <div class="title">Netral</div>
                <div class="value">{neu_pct:.2f}%</div>
                <div class="sub gray">{D['neu_n']:,} ulasan</div>
            </div>
            """.replace(",", "."), unsafe_allow_html=True)

    st.markdown("<div style='margin-top: 30px;'></div>", unsafe_allow_html=True)

    dominant_sentiment = max(
        [
            ("Positif", D["pos_n"]),
            ("Negatif", D["neg_n"]),
            ("Netral", D["neu_n"])
        ],
        key=lambda x: x[1]
    )

    st.markdown(f"""
    <div class='dash-card'>

    <div class='card-title'>
    Ringkasan Insight Dataset
    </div>

    <div style="font-size:15px; line-height:1.8">

    <b>Volume Data</b><br>
    Dataset terdiri dari <b>{total_reviews:,}</b> ulasan pengguna aplikasi DANA yang telah melalui proses pembersihan dan siap dianalisis.


    <b>Struktur Topik (LDA)</b><br>
    Pemodelan <b>Latent Dirichlet Allocation (LDA)</b> menghasilkan <b>{topic_count}</b> topik utama yang merepresentasikan pola isu, pengalaman, dan kebutuhan pengguna.


    <b>Pelabelan Sentimen</b><br>
    Seluruh data telah melalui proses <b>agreement labeling</b> menggunakan kombinasi <b>Gemini AI</b> dan <b>IndoBERT</b> untuk meningkatkan konsistensi label.

    <b>Distribusi Sentimen</b><br>
    Sentimen yang paling dominan adalah <b>{dominant_sentiment[0]}</b> dengan total <b>{dominant_sentiment[1]:,}</b> ulasan.

    <ul style="margin-top:8px; line-height:1.6">
    <li>Positif: <b>{D['pos_n']:,}</b> ({pos_pct:.2f}%)</li>
    <li>Negatif: <b>{D['neg_n']:,}</b> ({neg_pct:.2f}%)</li>
    <li>Netral: <b>{D['neu_n']:,}</b> ({neu_pct:.2f}%)</li>
    </ul>


    <b>Persiapan Model</b><br>
    Dataset dibagi menjadi <b>{train_size:,}</b> data training dan <b>{test_size:,}</b> data testing untuk mendukung proses pelatihan dan evaluasi model.

    </div>

    </div>
    """.replace(",", "."), unsafe_allow_html=True)

# ═════════════════════════════════════════════════════════════════════════
# HALAMAN: ALUR PIPELINE
# Penjelasan 9 tahapan proses end-to-end: scraping data -> cleaning ->
# split train/label -> pelabelan otomatis (Gemini + IndoBERT) -> training
# model -> evaluasi -> hingga visualisasi di dashboard ini.
# ═════════════════════════════════════════════════════════════════════════
elif page == "pipeline":
    steps = [
        {
            "title": "Data Collecting",
            "desc": "Proses dimulai dengan mengumpulkan 10.000 ulasan terbaru pengguna aplikasi DANA dari Google Play Store. Data diambil langsung dari halaman aplikasi dengan ID id.dana, diurutkan berdasarkan ulasan paling baru, sehingga mencerminkan opini pengguna yang relevan dengan kondisi aplikasi saat ini. Setiap ulasan yang terkumpul memuat isi teks ulasan, jumlah bintang yang diberikan, jumlah like dari pengguna lain, dan tanggal ulasan dibuat.",
        },
        {
            "title": "Data Preprocessing",
            "desc": "Sebelum dianalisis, data mentah dibersihkan secara menyeluruh agar siap diproses oleh model. Ulasan yang duplikat dan yang kosong dihapus terlebih dahulu. Setelah itu teks dibersihkan dari mention akun (@username), tanda hashtag, tautan atau URL, angka, karakter selain huruf, kata yang hanya terdiri dari satu huruf, huruf yang diulang-ulang secara berlebihan, spasi ganda, dan emoticon berbentuk teks. Kata-kata gaul atau singkatan tidak baku kemudian dinormalisasi menjadi bentuk baku, seluruh teks diubah menjadi huruf kecil, lalu kata-kata umum yang tidak bermakna (stopword) dihapus agar model dapat fokus pada kata-kata yang benar-benar membawa makna sentimen.",
        },
        {
            "title": "Data Splitting",
            "desc": "Data hasil pembersihan kemudian dibagi menjadi dua kelompok dengan tujuan berbeda. Kelompok pertama, dana_to_train, disiapkan untuk diberi label secara manual sebagai dasar pembelajaran model. Kelompok kedua, dana_to_label, disiapkan untuk nantinya diberi label secara otomatis oleh model yang telah dilatih, sehingga seluruh data ulasan pada akhirnya dapat memiliki label sentimen.",
        },
        {
            "title": "Labeling Data Latih",
            "desc": "Data dana_to_train diberi label sentimen dengan bantuan dua model kecerdasan buatan, yaitu Gemini dan Indonesian RoBERTa, yang bekerja secara independen satu sama lain. Label suatu ulasan baru dianggap valid dan digunakan apabila kedua model tersebut menghasilkan kesimpulan yang sama. Pendekatan ini dipilih untuk menjaga kualitas dan konsistensi label, mengingat penilaian sentimen oleh satu model saja masih berisiko bias atau kurang akurat.",
        },
        {
            "title": "Data Split Train dan Test",
            "desc": "Data yang telah berlabel kemudian dibagi lagi menjadi data latih sebanyak 1.464 ulasan dan data uji sebanyak 367 ulasan. Pembagian ini dilakukan secara proporsional terhadap distribusi kelas sentimen, sehingga performa model yang nantinya diuji benar-benar mencerminkan kemampuannya dalam mengenali ulasan baru, bukan sekadar menghafal data latih.",
        },
        {
            "title": "Analisis Sentimen",
            "desc": "Tahap ini melatih dua model klasifikasi sentimen menggunakan representasi TF-IDF dari teks ulasan. Model pertama, Naive Bayes, dan model kedua, Support Vector Machine (SVM), masing-masing dilatih pada data yang sama lalu diuji performanya melalui nilai akurasi dan classification report. Setelah pelatihan selesai, kedua model beserta vectorizer-nya disimpan ke dalam file model_nb.pkl, model_svm.pkl, dan vectorizer.pkl agar dapat digunakan kembali tanpa perlu melatih ulang dari awal.",
        },
        {
            "title": "Prediksi Data Tersisa",
            "desc": "Model SVM yang telah dilatih dan dianggap memiliki performa baik kemudian digunakan untuk memprediksi label sentimen pada data dana_to_label, yaitu kelompok data yang sebelumnya belum diberi label secara manual. Dengan cara ini, seluruh ulasan yang terkumpul pada akhirnya memiliki label sentimen, baik yang berasal dari proses labeling manual maupun dari hasil prediksi model.",
        },
        {
            "title": "Confusion Matrix",
            "desc": "Untuk memahami lebih dalam jenis kesalahan yang dibuat oleh masing-masing model, hasil prediksi pada data uji dibandingkan dengan label sebenarnya melalui confusion matrix. Visualisasi ini menunjukkan secara rinci ulasan dari kelas mana yang paling sering tertukar dengan kelas lain, sehingga kelemahan setiap model dapat diketahui secara lebih spesifik dibandingkan hanya melihat angka akurasi saja.",
        },
        {
            "title": "Perbandingan Model",
            "desc": "Performa Naive Bayes dan SVM kemudian dibandingkan secara berdampingan menggunakan dua ukuran utama, yaitu accuracy dan F1-score. Perbandingan ini membantu menentukan model mana yang lebih unggul dan lebih layak diandalkan untuk mengklasifikasikan sentimen ulasan pengguna DANA secara keseluruhan.",
        },
        {
            "title": "Penggabungan Semua Data",
            "desc": "Setelah seluruh ulasan memiliki label, data dana_to_train yang berlabel manual dan data dana_to_label yang berlabel hasil prediksi model digabungkan menjadi satu kesatuan dataset utuh bernama dana_full_labeled. Dataset gabungan inilah yang selanjutnya menjadi sumber data tunggal untuk seluruh proses analisis dan visualisasi pada dashboard ini.",
        },
        {
            "title": "Topic Modeling",
            "desc": "Menggunakan metode Latent Dirichlet Allocation (LDA), ulasan dikelompokkan ke dalam lima topik utama berdasarkan kemiripan kata-kata yang sering muncul bersamaan. Setiap topik kemudian diberi nama yang mencerminkan isinya, yaitu Kepuasan Layanan, Masalah Saldo dan Transaksi, Fitur Cicilan dan PayLater, Akses dan Batas Fitur, serta Masalah Akun dan Login. Setiap ulasan pada akhirnya ditandai dengan topik yang paling dominan di dalamnya.",
        },
        {
            "title": "Data Visualisation",
            "desc": "Pada tahap akhir, seluruh hasil analisis disajikan dalam bentuk visualisasi interaktif agar mudah dipahami. Visualisasi yang disediakan meliputi distribusi sentimen ulasan secara keseluruhan, tren sentimen dari bulan ke bulan, rata-rata rating berdasarkan sentimen, distribusi topik hasil LDA, distribusi sentimen pada masing-masing topik, wordcloud kata-kata dominan per sentimen dan per topik, hingga perbandingan performa kedua model klasifikasi.",
        },
    ]
 
    html = ""
    for i, s in enumerate(steps, 1):
        html += f"""
        <div class='pipe-step'>
          <div class='step-num'>{i}</div>
          <div class='step-body'>
            <div class='step-title'>{s['title']}</div>
            <div class='step-desc'>{s['desc']}</div>
          </div>
        </div>"""
 
    st.markdown(html, unsafe_allow_html=True)

# ═════════════════════════════════════════════════════════════════════════
# HALAMAN: DISTRIBUSI SENTIMEN
# Pie chart & bar chart proporsi label sentimen (Positif/Negatif/Netral)
# di seluruh dataset ulasan.
# ═════════════════════════════════════════════════════════════════════════
elif page == "dist_sentimen":

    total_reviews = D["total"]

    pos_pct = (D["pos_n"] / total_reviews) * 100
    neg_pct = (D["neg_n"] / total_reviews) * 100
    neu_pct = (D["neu_n"] / total_reviews) * 100

    c1, c2, c3 = st.columns(3)

    with c1:
            st.markdown(f"""
            <div class="sentiment-card positive">
                <div class="title">Positif</div>
                <div class="value">{D['pos_n']:,}</div>
                <div class="sub green">{pos_pct:.2f}% dari seluruh ulasan</div>
            </div>
            """.replace(",", "."), unsafe_allow_html=True)

    with c2:
            st.markdown(f"""
            <div class="sentiment-card negative">
                <div class="title">Negatif</div>
                <div class="value">{D['neg_n']:,}</div>
                <div class="sub red">{neg_pct:.2f}% dari seluruh ulasan</div>
            </div>
            """.replace(",", "."), unsafe_allow_html=True)

    with c3:
            st.markdown(f"""
            <div class="sentiment-card neutral">
                <div class="title">Netral</div>
                <div class="value">{D['neu_n']:,}</div>
                <div class="sub gray">{neu_pct:.2f}% dari seluruh ulasan</div>
            </div>
            """.replace(",", "."), unsafe_allow_html=True)
            
    st.markdown("<div style='margin-top: 50px;'></div>", unsafe_allow_html=True)

    with st.container(border=True):

        st.markdown("### Distribusi Sentimen Keseluruhan")

        fig = px.pie(
            names=["Positif", "Negatif", "Netral"],
            values=[
                D["pos_n"],
                D["neg_n"],
                D["neu_n"]
            ],
            color=[
                "Positif",
                "Negatif",
                "Netral"
            ],
            color_discrete_map=COLOR,
            hole=0.55
        )

        fig.update_traces(
            textinfo="percent+label",
            textfont_size=14,
            pull=[0.02, 0.02, 0.02]
        )

        fig.update_layout(
            height=500,
            showlegend=True,
            legend=dict(
                orientation="h",
                y=-0.1,
                x=0.5,
                xanchor="center"
            ),
            margin=dict(
                t=20,
                b=20,
                l=20,
                r=20
            ),
            annotations=[
                dict(
                    text=f"{total_reviews:,}<br>Ulasan",
                    x=0.5,
                    y=0.5,
                    font_size=20,
                    showarrow=False
                )
            ]
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    st.markdown("<div style='margin-top: 30px;'></div>", unsafe_allow_html=True)

    dominan = max(
        [
            ("Positif", D["pos_n"]),
            ("Negatif", D["neg_n"]),
            ("Netral", D["neu_n"])
        ],
        key=lambda x: x[1]
    )

    st.markdown(f"""
    <div class='dash-card'>

    <div class='card-title'>
    Insight Distribusi Sentimen
    </div>

    <div style="line-height:1.8; font-size:15px">

    <b>Gambaran Umum</b><br>
    Analisis dilakukan terhadap <b>{total_reviews:,}</b> ulasan pengguna aplikasi DANA yang telah melalui proses preprocessing dan pelabelan sentimen.



    <b>Sentimen Positif</b><br>
    Terdapat <b>{D['pos_n']:,}</b> ulasan positif atau sekitar <b>{pos_pct:.2f}%</b>. Hal ini menunjukkan sebagian besar pengguna memiliki pengalaman yang baik terhadap layanan aplikasi.



    <b>Sentimen Negatif</b><br>
    Sebanyak <b>{D['neg_n']:,}</b> ulasan atau <b>{neg_pct:.2f}%</b> menunjukkan adanya kendala, keluhan, atau ketidakpuasan terhadap fitur tertentu.



    <b>Sentimen Netral</b><br>
    Sebanyak <b>{D['neu_n']:,}</b> ulasan atau <b>{neu_pct:.2f}%</b> bersifat netral, biasanya berupa pertanyaan atau komentar tanpa emosi kuat.



    <b>Temuan Utama</b><br>
    Sentimen <b>{dominan[0]}</b> merupakan kategori yang paling dominan dengan total <b>{dominan[1]:,}</b> ulasan. Ini menunjukkan bahwa persepsi pengguna cenderung didominasi oleh kategori tersebut selama periode pengamatan.

    </div>

    </div>
    """.replace(",", "."), unsafe_allow_html=True)
    
# ═════════════════════════════════════════════════════════════════════════
# HALAMAN: TREN PER-MINGGU
# Line/area chart perkembangan jumlah ulasan per kelas sentimen dari waktu
# ke waktu (berdasarkan kolom "month" hasil agregasi di load_data -> trend).
# ═════════════════════════════════════════════════════════════════════════
elif page == "tren":

    trend_df = D["trend"].copy()

    latest_month = trend_df["month"].max()

    latest_data = trend_df[
        trend_df["month"] == latest_month
    ]

    dominant_sentiment = latest_data.loc[
        latest_data["count"].idxmax(),
        "label_text"
    ]

    dominant_count = latest_data["count"].max()

    peak_row = trend_df.loc[
        trend_df["count"].idxmax()
    ]

    peak_month = peak_row["month"]
    peak_sentiment = peak_row["label_text"]
    peak_count = peak_row["count"]

    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown(f"""
        <div class="card total">
            <div class="title">Bulan Terbaru</div>
            <div class="value">{latest_month}</div>
            <div class="sub blue">Periode Terakhir</div>
        </div>
        """, unsafe_allow_html=True)

    with c2:
        st.markdown(f"""
        <div class="sentiment-card negative">
            <div class="title">Sentimen Dominan</div>
            <div class="value">{dominant_sentiment}</div>
            <div class="sub orange">
                {dominant_count:,} ulasan
            </div>
        </div>
        """.replace(",", "."), unsafe_allow_html=True)

    with c3:
        st.markdown(f"""
        <div class="sentiment-card positive">
            <div class="title">Puncak Tren</div>
            <div class="value">{peak_count:,}</div>
            <div class="sub green">
                {peak_sentiment} • {peak_month}
            </div>
        </div>
        """.replace(",", "."), unsafe_allow_html=True)

    st.markdown("<div style='margin-top: 50px;'></div>", unsafe_allow_html=True)

    fig = px.line(
        trend_df,
        x="month",
        y="count",
        color="label_text",
        color_discrete_map=COLOR,
        markers=True,
        labels={
            "month": "Bulan",
            "count": "Jumlah Ulasan",
            "label_text": "Sentimen"
        }
    )

    fig.update_traces(
        line_width=3
    )

    fig.update_layout(
        xaxis_tickangle=-30,
        legend_title="Sentimen",
        margin=dict(
            t=10,
            b=10,
            l=5,
            r=5
        ),
        height=400,
        plot_bgcolor="#fafafa",
        yaxis=dict(
            showgrid=True,
            gridcolor="#f3f4f6"
        )
    )

    with st.container(border=True):

        st.markdown("### Tren Sentimen Ulasan DANA Per-Minggu")

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    st.markdown("<div style='margin-top: 50px;'></div>", unsafe_allow_html=True)

    fig2 = px.area(
        trend_df,
        x="month",
        y="count",
        color="label_text",
        color_discrete_map=COLOR,
        labels={
            "month": "Bulan",
            "count": "Jumlah Ulasan",
            "label_text": "Sentimen"
        }
    )

    fig2.update_layout(
        xaxis_tickangle=-30,
        legend_title="Sentimen",
        margin=dict(
            t=10,
            b=10,
            l=5,
            r=5
        ),
        height=350,
        plot_bgcolor="#fafafa"
    )

    with st.container(border=True):

        st.markdown("### Komposisi Sentimen Per-Minggu")

        st.plotly_chart(
            fig2,
            use_container_width=True
        )

    st.markdown("<div style='margin-top: 30px;'></div>", unsafe_allow_html=True)

    total_sentiment = (
        trend_df.groupby("label_text")["count"]
        .sum()
        .sort_values(ascending=False)
    )

    top_sentiment = total_sentiment.index[0]
    top_total = total_sentiment.iloc[0]

    lowest_sentiment = total_sentiment.index[-1]
    lowest_total = total_sentiment.iloc[-1]

    st.markdown(f"""
    <div class='dash-card'>

    <div class='card-title'>
    Insight Tren Sentimen
    </div>

    <div style="line-height:1.85; font-size:15px">

    <b>Gambaran Umum Tren</b>
    <div style="margin-top:6px; margin-bottom:14px;">
    Tren sentimen menggambarkan dinamika respons pengguna terhadap aplikasi DANA berdasarkan distribusi ulasan dari waktu ke waktu.
    </div>

    <b>Sentimen Dominan</b>
    <div style="margin-top:6px; margin-bottom:14px;">
    Sentimen <b>{top_sentiment}</b> menjadi yang paling dominan dengan total <b>{top_total:,}</b> ulasan, menunjukkan kecenderungan utama opini pengguna selama periode analisis.
    </div>

    <b>Sentimen Terendah</b>
    <div style="margin-top:6px; margin-bottom:14px;">
    Sentimen <b>{lowest_sentiment}</b> memiliki jumlah paling sedikit yaitu <b>{lowest_total:,}</b> ulasan, sehingga relatif jarang muncul dibanding kategori lain.
    </div>

    <b>Puncak Aktivitas</b>
    <div style="margin-top:6px; margin-bottom:14px;">
    Puncak ulasan terjadi pada bulan <b>{peak_month}</b> dengan sentimen <b>{peak_sentiment}</b> sebanyak <b>{peak_count:,}</b> ulasan, menunjukkan adanya lonjakan aktivitas pengguna pada periode tersebut.
    </div>

    <b>Kondisi Terbaru</b>
    <div style="margin-top:6px; margin-bottom:14px;">
    Pada bulan <b>{latest_month}</b>, sentimen dominan adalah <b>{dominant_sentiment}</b> dengan total <b>{dominant_count:,}</b> ulasan, mencerminkan kondisi persepsi pengguna terkini.
    </div>

    <b>Kesimpulan</b>
    <div style="margin-top:6px;">
    Secara keseluruhan, tren sentimen menunjukkan fluktuasi yang konsisten dari waktu ke waktu. Insight ini dapat digunakan untuk mengidentifikasi periode performa baik maupun area yang perlu perbaikan.
    </div>

    </div>

    </div>
    """.replace(",", "."), unsafe_allow_html=True)

# ═════════════════════════════════════════════════════════════════════════
# HALAMAN: RATING PER-SENTIMEN
# Bar chart rata-rata rating bintang (1-5) untuk tiap kelas sentimen
# (dari D["avg_rating"]) — mengecek konsistensi antara rating numerik
# dan label sentimen hasil model.
# ═════════════════════════════════════════════════════════════════════════
elif page == "rating":

    rating_df = D["avg_rating"].copy()

    best_rating = rating_df.loc[
        rating_df["rating"].idxmax()
    ]

    worst_rating = rating_df.loc[
        rating_df["rating"].idxmin()
    ]

    overall_rating = D["df"]["rating"].mean()

    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown(f"""
        <div class="sentiment-card neutral">
            <div class="title">Rating Rata-rata</div>
            <div class="value">{overall_rating:.2f}</div>
            <div class="sub gray">Seluruh Sentimen</div>
        </div>
        """, unsafe_allow_html=True)

    with c2:
        st.markdown(f"""
        <div class="sentiment-card positive">
            <div class="title">Rating Tertinggi</div>
            <div class="value">{best_rating['rating']:.2f}</div>
            <div class="sub green">{best_rating['label_text']}</div>
        </div>
        """, unsafe_allow_html=True)

    with c3:
        st.markdown(f"""
        <div class="sentiment-card negative">
            <div class="title">Rating Terendah</div>
            <div class="value">{worst_rating['rating']:.2f}</div>
            <div class="sub red">{worst_rating['label_text']}</div>
        </div>
        """, unsafe_allow_html=True)

    fig = px.bar(
        rating_df,
        x="label_text",
        y="rating",
        color="label_text",
        color_discrete_map=COLOR,
        text="rating",
        labels={
            "label_text": "Sentimen",
            "rating": "Rata-rata Rating"
        }
    )

    fig.update_traces(
        texttemplate="%{y:.2f}",
        textposition="outside"
    )

    fig.update_layout(
        showlegend=False,
        yaxis_range=[0, 5.5],
        height=400
    )


    st.markdown("<div style='margin-top: 50px;'></div>", unsafe_allow_html=True)

    with st.container(border=True):

        st.markdown("### Rata-rata Rating Per-Sentimen")
        st.plotly_chart(
            fig,
            use_container_width=True
        )


    st.markdown("<div style='margin-top: 50px;'></div>", unsafe_allow_html=True)
    with st.container(border=True):

        st.markdown("### Ringkasan Rating Per-Sentimen")

        cols = st.columns(len(rating_df))

        for idx, (_, row) in enumerate(rating_df.iterrows()):

            total_review = len(
                D["df"][
                    D["df"]["label_text"] ==
                    row["label_text"]
                ]
            )

            stars = "⭐" * round(row["rating"])

            if row["label_text"] == "Positif":
                card_class = "positive"
                sub_class = "green"
            elif row["label_text"] == "Negatif":
                card_class = "negative"
                sub_class = "red"
            else:
                card_class = "neutral"
                sub_class = "gray"

            with cols[idx]:

                st.markdown(f"""
                <div class="sentiment-card {card_class}">
                    <div class="title">{row['label_text']}</div>
                    <div class="value">{row['rating']:.2f}</div>
                    <div class="sub {sub_class}">
                        {stars}
                    </div>
                    <div class="sub">
                        {total_review:,} ulasan
                    </div>
                </div>
                """.replace(",", "."), unsafe_allow_html=True)

        st.markdown("<div style='margin-top: 10px;'></div>", unsafe_allow_html=True)

    positive_rating = rating_df[
        rating_df["label_text"] == "Positif"
    ]["rating"].values[0]

    negative_rating = rating_df[
        rating_df["label_text"] == "Negatif"
    ]["rating"].values[0]

    gap_rating = positive_rating - negative_rating

    st.markdown(f"""
    <div class='dash-card'>

    <div class='card-title'>
    Insight Rating Pengguna
    </div>

    <div style="line-height:1.85; font-size:15px">

    <b>Gambaran Umum Rating</b>
    <div style="margin-top:6px; margin-bottom:14px;">
    Berdasarkan seluruh ulasan yang dianalisis, aplikasi DANA memperoleh rating rata-rata sebesar <b>{overall_rating:.2f}</b> dari skala 5. Nilai ini mencerminkan tingkat kepuasan pengguna terhadap layanan dan fitur aplikasi.
    </div>

    <b>Rating Tertinggi</b>
    <div style="margin-top:6px; margin-bottom:14px;">
    Kategori sentimen <b>{best_rating['label_text']}</b> memiliki rata-rata rating tertinggi yaitu <b>{best_rating['rating']:.2f}</b>, menunjukkan bahwa pengguna pada kelompok ini cenderung puas terhadap pengalaman penggunaan aplikasi.
    </div>

    <b>Rating Terendah</b>
    <div style="margin-top:6px; margin-bottom:14px;">
    Kategori sentimen <b>{worst_rating['label_text']}</b> memiliki rata-rata rating terendah yaitu <b>{worst_rating['rating']:.2f}</b>, yang umumnya berkaitan dengan keluhan atau kendala penggunaan.
    </div>

    <b>Perbandingan Positif vs Negatif</b>
    <div style="margin-top:6px; margin-bottom:14px;">
    Selisih rata-rata rating antara sentimen positif dan negatif mencapai <b>{gap_rating:.2f}</b> poin, menunjukkan adanya perbedaan persepsi yang cukup jelas antar kelompok sentimen.
    </div>

    <b>Temuan Utama</b>
    <div style="margin-top:6px;">
    Kategori <b>{best_rating['label_text']}</b> menjadi kelompok dengan kepuasan tertinggi, sedangkan <b>{worst_rating['label_text']}</b> menunjukkan kepuasan terendah. Rating terbukti konsisten sebagai indikator kuat terhadap sentimen pengguna.
    </div>

    </div>

    </div>
    """, unsafe_allow_html=True)

# ═════════════════════════════════════════════════════════════════════════
# HALAMAN: DISTRIBUSI TOPIK LDA
# Jumlah ulasan per-topik hasil Topic Modeling LDA (dari D["topic_dist"]).
# ═════════════════════════════════════════════════════════════════════════
elif page == "dist_topik":

    topic_df = D["topic_dist"].copy()

    total_reviews = topic_df["count"].sum()
    total_topics = len(topic_df)

    top_topic = topic_df.iloc[0]
    lowest_topic = topic_df.iloc[-1]

    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown(f"""
        <div class="card topic">
            <div class="title">Jumlah Topik</div>
            <div class="value">{total_topics}</div>
            <div class="sub blue">Hasil Topic Modeling LDA</div>
        </div>
        """, unsafe_allow_html=True)

    with c2:
        st.markdown(f"""
        <div class="card train">
            <div class="title">Topik Dominan</div>
            <div class="value">{top_topic['count']:,}</div>
            <div class="sub green">{top_topic['topic_name']}</div>
        </div>
        """.replace(",", "."), unsafe_allow_html=True)

    with c3:
        st.markdown(f"""
        <div class="card total">
            <div class="title">Total Ulasan</div>
            <div class="value">{total_reviews:,}</div>
            <div class="sub blue">Dataset Final</div>
        </div>
        """.replace(",", "."), unsafe_allow_html=True)

    fig = px.bar(
        topic_df,
        x="count",
        y="topic_name",
        orientation="h",
        color="count",
        color_continuous_scale="Blues",
        text="count",
        labels={
            "count": "Jumlah Ulasan",
            "topic_name": "Topik"
        }
    )

    fig.update_traces(textposition="outside")

    fig.update_layout(
        coloraxis_showscale=False,
        yaxis=dict(autorange="reversed"),
        height=400
    )
    
    st.markdown("<div style='margin-top: 50px;'></div>", unsafe_allow_html=True)

    with st.container(border=True):

        st.markdown("### Distribusi Topik LDA")

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    ranking_df = topic_df.copy()

    ranking_df["Persentase (%)"] = (
        ranking_df["count"] /
        total_reviews * 100
    ).round(2)

    ranking_df.insert(
        0,
        "Ranking",
        range(1, len(ranking_df) + 1)
    )

    ranking_df.columns = [
        "Ranking",
        "Nama Topik",
        "Jumlah Ulasan",
        "Persentase (%)"
    ]

    st.markdown("<div style='margin-top: 50px;'></div>", unsafe_allow_html=True)
    with st.container(border=True):

        st.markdown("### Ranking dan Detail Distribusi Topik")


        st.dataframe(
            ranking_df,
            use_container_width=True,
            hide_index=True
        )

    top_pct = top_topic["count"] / total_reviews * 100
    low_pct = lowest_topic["count"] / total_reviews * 100
    
    st.markdown("<div style='margin-top: 50px;'></div>", unsafe_allow_html=True)

    st.markdown(f"""
    <div class='dash-card'>

    <div class='card-title'>
    Insight Distribusi Topik
    </div>

    <div style="line-height:1.85; font-size:15px">

    <b>Gambaran Umum Topik</b>
    <div style="margin-top:6px; margin-bottom:14px;">
    Hasil pemodelan <b>Latent Dirichlet Allocation (LDA)</b> berhasil mengelompokkan <b>{total_reviews:,}</b> ulasan ke dalam <b>{total_topics}</b> topik utama. Setiap topik merepresentasikan tema pembahasan yang sering muncul dalam ulasan pengguna aplikasi DANA.
    </div>

    <b>Topik Paling Dominan</b>
    <div style="margin-top:6px; margin-bottom:14px;">
    Topik <b>{top_topic['topic_name']}</b> menjadi yang paling banyak dibahas dengan total <b>{top_topic['count']:,}</b> ulasan atau sekitar <b>{top_pct:.2f}%</b>. Hal ini menunjukkan bahwa isu pada topik tersebut merupakan perhatian utama pengguna.
    </div>

    <b>Topik Paling Sedikit Dibahas</b>
    <div style="margin-top:6px; margin-bottom:14px;">
    Topik <b>{lowest_topic['topic_name']}</b> memiliki jumlah paling rendah yaitu <b>{lowest_topic['count']:,}</b> ulasan atau <b>{low_pct:.2f}%</b>, sehingga relatif jarang muncul dibandingkan topik lainnya.
    </div>

    <b>Sebaran Diskusi Pengguna</b>
    <div style="margin-top:6px; margin-bottom:14px;">
    Distribusi topik menunjukkan bahwa ulasan pengguna tersebar ke berbagai aspek layanan dan fitur, bukan hanya terpusat pada satu isu. Ini mengindikasikan variasi pengalaman pengguna terhadap aplikasi DANA.
    </div>

    <b>Temuan Utama</b>
    <div style="margin-top:6px;">
    Topik <b>{top_topic['topic_name']}</b> dengan kontribusi <b>{top_pct:.2f}%</b> dapat dianggap sebagai fokus utama pembahasan pengguna. Informasi ini penting untuk mengidentifikasi area layanan yang paling banyak mendapat perhatian.
    </div>

    </div>

    </div>
    """.replace(",", "."), unsafe_allow_html=True)
        
# ═════════════════════════════════════════════════════════════════════════
# HALAMAN: SENTIMEN PER-TOPIK
# Komposisi (stacked/grouped) sentimen Positif/Negatif/Netral di dalam
# masing-masing topik LDA (dari D["topic_sent"]).
# ═════════════════════════════════════════════════════════════════════════
elif page == "sentimen_topik":

    topic_sent = D["topic_sent"].copy()

    total_reviews = topic_sent["count"].sum()

    top_row = topic_sent.loc[
        topic_sent["count"].idxmax()
    ]

    total_topics = topic_sent["topic_name"].nunique()

    top_pct = (
        top_row["count"] /
        total_reviews * 100
    )

    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown(f"""
        <div class="card topic">
            <div class="title">Jumlah Topik</div>
            <div class="value">{total_topics}</div>
            <div class="sub blue">Topik Hasil LDA</div>
        </div>
        """, unsafe_allow_html=True)

    with c2:
        st.markdown(f"""
        <div class="card total">
            <div class="title">Total Ulasan</div>
            <div class="value">{total_reviews:,}</div>
            <div class="sub green">Dataset Final</div>
        </div>
        """.replace(",", "."), unsafe_allow_html=True)

    with c3:
        st.markdown(f"""
        <div class="card train">
            <div class="title">Dominasi Tertinggi</div>
            <div class="value">{top_pct:.2f}%</div>
            <div class="sub green">
                {top_row['label_text']} • {top_row['count']:,} ulasan
            </div>
        </div>
        """.replace(",", "."), unsafe_allow_html=True)

    fig = px.bar(
        topic_sent,
        x="topic_name",
        y="count",
        color="label_text",
        barmode="stack",
        text_auto=True,
        color_discrete_map=COLOR,
        labels={
            "topic_name": "Topik",
            "count": "Jumlah Ulasan",
            "label_text": "Sentimen"
        }
    )

    fig.update_layout(
        xaxis_tickangle=-20,
        height=420,
        legend_title="Sentimen"
    )

    st.markdown("<div style='margin-top: 50px;'></div>", unsafe_allow_html=True)
    with st.container(border=True):

        st.markdown("### Distribusi Sentimen Per-Topik")

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    pivot_df = topic_sent.pivot(
        index="topic_name",
        columns="label_text",
        values="count"
    ).fillna(0)

    fig3 = px.imshow(
        pivot_df,
        text_auto=True,
        aspect="auto",
        color_continuous_scale="Blues"
    )

    fig3.update_layout(
        height=450
    )

    st.markdown("<div style='margin-top: 50px;'></div>", unsafe_allow_html=True)
    with st.container(border=True):

        st.markdown("### Heatmap Sentimen Per-Topik")
        st.plotly_chart(
            fig3,
            use_container_width=True
        )

    st.markdown("<div style='margin-top: 50px;'></div>", unsafe_allow_html=True)
    with st.container(border=True):
        st.markdown("### Sentimen Dominan pada Setiap Topik")

        topics = topic_sent["topic_name"].unique()

        for i in range(0, len(topics), 2):

            cols = st.columns(2)

            for j, topic in enumerate(topics[i:i+2]):

                temp = topic_sent[
                    topic_sent["topic_name"] == topic
                ]

                dominant = temp.loc[
                    temp["count"].idxmax()
                ]

                total_topic = temp["count"].sum()

                pct = (
                    dominant["count"] /
                    total_topic * 100
                )

                if dominant["label_text"] == "Positif":
                    badge_color = "#10b981"
                    bg_color = "#ecfdf5"

                elif dominant["label_text"] == "Negatif":
                    badge_color = "#ef4444"
                    bg_color = "#fef2f2"

                else:
                    badge_color = "#6b7280"
                    bg_color = "#f9fafb"

                with cols[j]:

                    st.markdown(f"""
                    <div style="
                        background:{bg_color};
                        border-left:5px solid {badge_color};
                        border-radius:12px;
                        padding:18px;
                        margin-bottom:15px;
                    ">

                    <div style="
                        font-size:16px;
                        font-weight:700;
                        margin-bottom:12px;
                    ">
                    {topic}
                    </div>

                    <div style="
                        display:inline-block;
                        background:{badge_color};
                        color:white;
                        padding:4px 10px;
                        border-radius:20px;
                        font-size:13px;
                        font-weight:600;
                        margin-bottom:12px;
                    ">
                    {dominant["label_text"]}
                    </div>

                    <div style="font-size:14px;line-height:1.8">

                    <b>Jumlah Ulasan Dominan</b><br>
                    {dominant["count"]:,}

                    <b>Persentase Dominasi</b><br>
                    {pct:.2f}%

                    </div>

                    </div>
                    """.replace(",", "."), unsafe_allow_html=True)

    st.markdown("<div style='margin-top: 30px;'></div>", unsafe_allow_html=True)

    dominant_topic = (
        topic_sent
        .groupby("topic_name")["count"]
        .sum()
        .idxmax()
    )

    dominant_topic_count = (
        topic_sent
        .groupby("topic_name")["count"]
        .sum()
        .max()
    )

    dominant_topic_pct = dominant_topic_count / total_reviews * 100

    st.markdown(f"""
    <div class='dash-card'>

    <div class='card-title'>
    Insight Sentimen Per-Topik
    </div>

    <div style="line-height:1.85; font-size:15px">

    <b>Gambaran Umum Analisis</b>
    <div style="margin-top:6px; margin-bottom:14px;">
    Analisis sentimen per-topik dilakukan untuk memahami bagaimana persepsi pengguna terhadap setiap kelompok pembahasan berdasarkan hasil <b>Latent Dirichlet Allocation (LDA)</b>. Sebanyak <b>{total_topics}</b> topik berhasil diidentifikasi dari <b>{total_reviews:,}</b> ulasan.
    </div>

    <b>Topik dengan Aktivitas Tertinggi</b>
    <div style="margin-top:6px; margin-bottom:14px;">
    Topik <b>{dominant_topic}</b> menjadi yang paling banyak dibahas dengan total <b>{dominant_topic_count:,}</b> ulasan atau sekitar <b>{dominant_topic_pct:.2f}%</b>. Hal ini menunjukkan bahwa topik tersebut memiliki tingkat perhatian pengguna paling tinggi.
    </div>

    <b>Pola Sentimen Antar Topik</b>
    <div style="margin-top:6px; margin-bottom:14px;">
    Distribusi sentimen menunjukkan adanya variasi persepsi di setiap topik. Beberapa topik didominasi sentimen positif, sementara lainnya memiliki proporsi negatif yang lebih tinggi, mencerminkan perbedaan pengalaman pengguna pada tiap aspek layanan.
    </div>

    <b>Implikasi Analisis</b>
    <div style="margin-top:6px; margin-bottom:14px;">
    Topik dengan dominasi sentimen negatif dapat menjadi prioritas perbaikan, sedangkan topik dengan sentimen positif dapat dipertahankan dan dikembangkan lebih lanjut untuk meningkatkan kepuasan pengguna.
    </div>

    <b>Temuan Utama</b>
    <div style="margin-top:6px;">
    Kombinasi analisis topik dan sentimen memberikan insight yang lebih dalam dibandingkan analisis tunggal, karena mampu mengidentifikasi tidak hanya apa yang dibahas pengguna, tetapi juga bagaimana mereka meresponsnya.
    </div>

    </div>

    </div>
    """.replace(",", "."), unsafe_allow_html=True)

# ═════════════════════════════════════════════════════════════════════════
# HALAMAN: WORDCLOUD SENTIMEN
# Visualisasi WordCloud kata-kata paling dominan untuk tiap kelas sentimen
# (Positif/Negatif/Netral), memakai frekuensi kata dari D["wc_pos"/"wc_neg"/"wc_neu"].
# ═════════════════════════════════════════════════════════════════════════
elif page == "wc_sentimen":

    with st.container(border=True):

        st.markdown("### WordCloud Berdasarkan Sentimen")

        total_reviews = len(D["df"])
        sentiments = [
            ("Positif", "Greens"),
            ("Negatif", "Reds"),
            ("Netral", "Blues")
        ]

        cols = st.columns(3)

        for idx, (sentiment, cmap) in enumerate(sentiments):

            with cols[idx]:

                df_s = D["df"][
                    D["df"]["label_text"] == sentiment
                ]

                total_sentiment = len(df_s)
                pct = total_sentiment / total_reviews * 100

                if sentiment == "Positif":
                    card_class = "positive"
                    sub_class = "green"

                elif sentiment == "Negatif":
                    card_class = "negative"
                    sub_class = "red"

                else:
                    card_class = "neutral"
                    sub_class = "gray"

                st.markdown(f"""
                <div class="sentiment-card {card_class}">
                    <div class="title">{sentiment}</div>
                    <div class="value">{total_sentiment:,}</div>
                    <div class="sub {sub_class}">
                        {pct:.2f}% dari seluruh ulasan
                    </div>
                </div>
                """.replace(",", "."), unsafe_allow_html=True)

                st.markdown("<div style='margin-top:10px'></div>", unsafe_allow_html=True)

                text = " ".join(
                    df_s["review_text"]
                    .dropna()
                    .astype(str)
                )

                if text.strip():

                    wc = WordCloud(
                        width=900,
                        height=450,
                        background_color="white",
                        colormap=cmap,
                        max_words=100,
                        random_state=42
                    ).generate(text)

                    fig, ax = plt.subplots(
                        figsize=(6, 4)
                    )

                    ax.imshow(
                        wc,
                        interpolation="bilinear"
                    )

                    ax.axis("off")

                    st.pyplot(fig)

                    plt.close()

    st.markdown("<div style='margin-top: 50px;'></div>", unsafe_allow_html=True)
    with st.container(border=True):

        st.markdown("### Detail WordCloud Per-Sentimen")

        sent_sel = st.selectbox(
            "Pilih Sentimen",
            ["Positif", "Negatif", "Netral"]
        )

        cmap_sel = {
            "Positif":"Greens",
            "Negatif":"Reds",
            "Netral":"Blues"
        }[sent_sel]

        df_s = D["df"][
            D["df"]["label_text"] == sent_sel
        ]

        txt = " ".join(
            df_s["review_text"]
            .dropna()
            .astype(str)
        )

        if txt.strip():

            wc = WordCloud(
                width=900, height=450, background_color='white', max_words=100, random_state=42
            ).generate(txt)

            fig, ax = plt.subplots(
                figsize=(13,6)
            )

            ax.imshow(
                wc,
                interpolation="bilinear"
            )

            ax.axis("off")

            ax.set_title(
                f"WordCloud Ulasan {sent_sel}"
            )

            st.pyplot(fig)

            plt.close()
    
# ═════════════════════════════════════════════════════════════════════════
# HALAMAN: WORDCLOUD TOPIK
# Visualisasi WordCloud kata-kata paling dominan untuk tiap topik LDA
# (dari D["wc_topic"], dict per nama topik).
# ═════════════════════════════════════════════════════════════════════════
elif page == "wc_topik":

    with st.container(border=True):

        st.markdown("### WordCloud Per-Topik LDA")

        topics = sorted(
            D["df"]["topic_name"]
            .dropna()
            .unique()
        )

        cols = st.columns(2)

        for i, topic in enumerate(topics):

            df_topic = D["df"][
                D["df"]["topic_name"] == topic
            ]

            total_topic = len(df_topic)

            pct = (
                total_topic /
                len(D["df"]) * 100
            )

            text = " ".join(
                df_topic["review_text"]
                .dropna()
                .astype(str)
            )

            with cols[i % 2]:

                st.markdown(f"""
                <div class="card topic">
                    <div class="title">Topik {i+1}</div>
                    <div class="value">{total_topic:,}</div>
                    <div class="sub blue">
                        {topic}
                    </div>
                    <div class="sub gray">
                        {pct:.2f}% dari seluruh ulasan
                    </div>
                </div>
                """.replace(",", "."), unsafe_allow_html=True)

                if text.strip():

                    wc = WordCloud(
                        width=900,
                        height=450,
                        background_color="white",
                        max_words=100,
                        random_state=42
                    ).generate(text)

                    fig, ax = plt.subplots(
                        figsize=(6,4)
                    )

                    ax.imshow(
                        wc,
                        interpolation="bilinear"
                    )

                    ax.axis("off")

                    st.pyplot(fig)

                    plt.close()

    st.markdown("<div style='margin-top: 50px;'></div>", unsafe_allow_html=True)
    with st.container(border=True):

        st.markdown("### Detail WordCloud Per-Topik LDA")

        topic_selected = st.selectbox(
            "Pilih Topik",
            topics
        )

        df_topic = D["df"][
            D["df"]["topic_name"]
            == topic_selected
        ]

        txt = " ".join(
            df_topic["review_text"]
            .dropna()
            .astype(str)
        )

        if txt.strip():

            wc = WordCloud(
                width=900,
                height=450,
                background_color="white",
                max_words=100,
                random_state=42
            ).generate(txt)

            fig, ax = plt.subplots(
                figsize=(13,6)
            )

            ax.imshow(
                wc,
                interpolation="bilinear"
            )

            ax.axis("off")

            ax.set_title(
                topic_selected,
                fontsize=14
            )

            st.pyplot(fig)

            plt.close()
            
# ═════════════════════════════════════════════════════════════════════════
# HALAMAN: NAIVE BAYES
# Cuma memanggil render_model_eval_page() dengan model_key="nb" — semua
# logika tampilan (KPI card, report, chart, confusion matrix, insight)
# sudah didefinisikan satu kali di fungsi tersebut (lihat di atas) supaya
# tidak duplikat dengan halaman SVM.
# ═════════════════════════════════════════════════════════════════════════
elif page == "naive_bayes":

    render_model_eval_page("nb", "Naive Bayes", "badge-nb")

# ═════════════════════════════════════════════════════════════════════════
# HALAMAN: SVM
# Sama seperti halaman Naive Bayes di atas, tapi untuk model_key="svm".
# ═════════════════════════════════════════════════════════════════════════
elif page == "svm_page":

    render_model_eval_page("svm", "SVM", "badge-svm")

# ═════════════════════════════════════════════════════════════════════════
# HALAMAN: CONFUSION MATRIX (Naive Bayes vs SVM)
# Menampilkan confusion matrix kedua model berdampingan, plus narasi
# interpretasi (kelas terbaik/tersulit, jumlah prediksi benar) untuk masing-masing.
# ═════════════════════════════════════════════════════════════════════════
elif page == "confusion":

    if not D["models_ready"]:

        st.warning(
            "Halaman ini membutuhkan "
            "`vectorizer.pkl`, `model_nb.pkl`, "
            "`model_svm.pkl`, dan `dana_test.csv` "
            "agar confusion matrix dapat dihitung."
        )

    else:

        classes = [
            "Negatif",
            "Netral",
            "Positif"
        ]

        nb_cm = D["nb_cm"]
        svm_cm = D["svm_cm"]

        # Accuracy dihitung ulang dari confusion matrix: trace (jumlah diagonal,
        # yaitu prediksi yang benar) dibagi total seluruh sel matrix.
        nb_acc = np.trace(nb_cm) / nb_cm.sum()
        svm_acc = np.trace(svm_cm) / svm_cm.sum()

        # ── KPI card ringkas: accuracy NB vs SVM ────────────────────────
        c1, c2 = st.columns(2)

        with c1:
            st.markdown(f"""
            <div class="card total">
                <div class="title">Naive Bayes</div>
                <div class="value">{nb_acc:.4f}</div>
                <div class="sub blue">Accuracy Model NB</div>
            </div>
            """, unsafe_allow_html=True)

        with c2:
            st.markdown(f"""
            <div class="card topic">
                <div class="title">SVM</div>
                <div class="value">{svm_acc:.4f}</div>
                <div class="sub green">Accuracy Model SVM</div>
            </div>
            """, unsafe_allow_html=True)

        def cm_fig(cm, title):
            """Bangun heatmap confusion matrix (Plotly) untuk satu model."""
            fig = go.Figure(
                go.Heatmap(
                    z=cm,
                    x=classes,
                    y=classes,
                    colorscale="Blues",
                    showscale=True,
                    text=cm,
                    texttemplate="%{text}",
                    textfont={"size":16}
                )
            )

            fig.update_layout(
                title=title,
                xaxis_title="Predicted",
                yaxis_title="Actual",
                yaxis_autorange="reversed",
                height=420,
                margin=dict(
                    t=60,
                    b=30,
                    l=30,
                    r=30
                )
            )

            return fig

        # ── Render dua heatmap confusion matrix (NB & SVM) berdampingan ─────
        st.markdown("<div style='margin-top: 50px;'></div>", unsafe_allow_html=True)
        with st.container(border=True):

            st.markdown("### Detail WordCloud Per-Sentimen")

            col1, col2 = st.columns(2)

            with col1:
                st.plotly_chart(
                    cm_fig(nb_cm, "Naive Bayes"),
                    use_container_width=True
                )

                st.markdown("</div>", unsafe_allow_html=True)

            with col2:

                st.plotly_chart(
                    cm_fig(svm_cm, "SVM"),
                    use_container_width=True
                )

                st.markdown("</div>", unsafe_allow_html=True)

        def get_insight(cm):
            """Ekstrak ringkasan insight dari satu confusion matrix:
            accuracy, kelas dengan prediksi benar terbanyak/tersedikit
            (dilihat dari nilai diagonal cm, yaitu True Positive tiap kelas)."""
            total = cm.sum()

            correct = np.trace(cm)

            acc = correct / total

            diagonal = np.diag(cm)

            best_idx = np.argmax(diagonal)

            worst_idx = np.argmin(diagonal)

            return {
                "accuracy": acc,
                "best_class": classes[best_idx],
                "best_correct": int(diagonal[best_idx]),
                "worst_class": classes[worst_idx],
                "worst_correct": int(diagonal[worst_idx]),
                "total_correct": int(correct),
                "total_data": int(total)
            }

        nb_info = get_insight(nb_cm)
        svm_info = get_insight(svm_cm)

        # Model dengan accuracy lebih tinggi dianggap "lebih baik" untuk narasi
        better_model = (
            "SVM"
            if svm_info["accuracy"] > nb_info["accuracy"]
            else "Naive Bayes"
        )

        # ── Narasi interpretasi confusion matrix berdampingan (NB vs SVM) ───
        st.markdown("<div style='margin-top: 50px;'></div>", unsafe_allow_html=True)
        with st.container(border=True):
            st.markdown("### Interpretasi Confusion Matrix")

            col1, col2 = st.columns(2)

            with col1:

                st.info("Naive Bayes")

                st.write(
                    f"**Accuracy:** {nb_info['accuracy']:.4f}"
                )

                st.write(
                    f"**Prediksi Benar:** "
                    f"{nb_info['total_correct']} dari "
                    f"{nb_info['total_data']} data"
                )

                st.write(
                    f"**Kelas Terbaik:** "
                    f"{nb_info['best_class']} "
                    f"({nb_info['best_correct']} data)"
                )

                st.write(
                    f"**Kelas Tersulit:** "
                    f"{nb_info['worst_class']} "
                    f"({nb_info['worst_correct']} data)"
                )

            with col2:

                st.info("SVM")

                st.write(
                    f"**Accuracy:** {svm_info['accuracy']:.4f}"
                )

                st.write(
                    f"**Prediksi Benar:** "
                    f"{svm_info['total_correct']} dari "
                    f"{svm_info['total_data']} data"
                )

                st.write(
                    f"**Kelas Terbaik:** "
                    f"{svm_info['best_class']} "
                    f"({svm_info['best_correct']} data)"
                )

                st.write(
                    f"**Kelas Tersulit:** "
                    f"{svm_info['worst_class']} "
                    f"({svm_info['worst_correct']} data)"
                )

            st.divider()

            st.success(
                f"Model terbaik berdasarkan confusion matrix adalah **{better_model}**"
            )

# ═════════════════════════════════════════════════════════════════════════
# HALAMAN: PERBANDINGAN MODEL (Naive Bayes vs SVM)
# Side-by-side accuracy & F1-Score kedua model, grouped bar chart, dan
# narasi otomatis penentuan model terbaik berdasarkan F1-Score.
# ═════════════════════════════════════════════════════════════════════════
elif page == "perbandingan":

    if not D["models_ready"]:
        st.warning(
            "Halaman ini membutuhkan model_nb.pkl, model_svm.pkl, "
            "vectorizer.pkl dan dana_test.csv."
        )

    else:

        nb_acc = D["nb"]["accuracy"]
        nb_f1  = D["nb"]["f1"]

        svm_acc = D["svm"]["accuracy"]
        svm_f1  = D["svm"]["f1"]

        # ── 4 KPI card: Accuracy & F1-Score untuk masing-masing model ──────
        c1, c2, c3, c4 = st.columns(4)

        with c1:
            st.markdown(f"""
            <div class="card topic">
                <div class="title">NB Accuracy</div>
                <div class="value">{nb_acc:.4f}</div>
                <div class="sub blue">Naive Bayes</div>
            </div>
            """, unsafe_allow_html=True)

        with c2:
            st.markdown(f"""
            <div class="card train">
                <div class="title">NB F1-Score</div>
                <div class="value">{nb_f1:.4f}</div>
                <div class="sub green">Naive Bayes</div>
            </div>
            """, unsafe_allow_html=True)

        with c3:
            st.markdown(f"""
            <div class="card total">
                <div class="title">SVM Accuracy</div>
                <div class="value">{svm_acc:.4f}</div>
                <div class="sub blue">Support Vector Machine</div>
            </div>
            """, unsafe_allow_html=True)

        with c4:
            st.markdown(f"""
            <div class="card test">
                <div class="title">SVM F1-Score</div>
                <div class="value">{svm_f1:.4f}</div>
                <div class="sub green">Support Vector Machine</div>
            </div>
            """, unsafe_allow_html=True)

        # ── Grouped bar chart: Accuracy vs F1-Score, NB vs SVM ──────────────
        models = ["Naive Bayes", "SVM"]

        accuracies = [
            nb_acc,
            svm_acc
        ]

        f1_scores = [
            nb_f1,
            svm_f1
        ]

        fig = go.Figure()

        fig.add_trace(
            go.Bar(
                name="Accuracy",
                x=models,
                y=accuracies,
                text=[f"{v:.4f}" for v in accuracies],
                textposition="outside"
            )
        )

        fig.add_trace(
            go.Bar(
                name="F1-Score",
                x=models,
                y=f1_scores,
                text=[f"{v:.4f}" for v in f1_scores],
                textposition="outside"
            )
        )

        fig.update_layout(
            barmode="group",
            yaxis_range=[0, 1.05],
            height=450
        )

        st.markdown("<div style='margin-top: 50px;'></div>", unsafe_allow_html=True)
        with st.container(border=True):
            st.markdown("### Perbandingan Model Naive Bayes vs SVM")

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        # Model terbaik ditentukan dari F1-Score (lebih representatif daripada
        # accuracy saja karena memperhitungkan precision & recall sekaligus)
        best_model = (
            "SVM"
            if svm_f1 > nb_f1
            else "Naive Bayes"
        )

        st.markdown("<div style='margin-top: 50px;'></div>", unsafe_allow_html=True)
        st.success(
            f"Model terbaik berdasarkan F1-Score adalah {best_model}"
        )

        # ── Narasi interpretasi akhir (perbandingan naratif NB vs SVM) ──────
        st.markdown(f"""
            <div class='dash-card'>

            <div class='card-title'> Interpretasi Model
            </div>

            <div style="line-height:1.85; font-size:15px">

            <div style="margin-top:6px; margin-bottom:14px;">
                Model <b>Naive Bayes</b> memperoleh accuracy sebesar <b>{nb_acc:.4f}</b> dengan F1-Score <b>{nb_f1:.4f}</b>.</div>
            <div style="margin-top:6px; margin-bottom:14px;">
                Sementara itu, model <b>SVM</b> menunjukkan performa lebih tinggi dengan accuracy <b>{svm_acc:.4f}</b> dan F1-Score <b>{svm_f1:.4f}</b>.</div>
            <div style="margin-top:6px; margin-bottom:14px;">
                Berdasarkan evaluasi F1-Score yang mempertimbangkan keseimbangan precision dan recall, model <b>{best_model}</b> menjadi model dengan performa terbaik pada data pengujian. </div>
        """, unsafe_allow_html=True)
        
# ═════════════════════════════════════════════════════════════════════════
# HALAMAN: ANALISIS ULASAN (Prediksi Sentimen Input Baru)
# Halaman interaktif: user mengetik ulasan baru -> teks diproses dengan
# pipeline preprocessing yang identik dengan notebook training -> diprediksi
# pakai model Naive Bayes dan/atau SVM yang sudah di-load dari file .pkl.
# Menampilkan: label prediksi, confidence/decision score, top kata TF-IDF,
# serta perbandingan hasil kalau kedua model dipakai bersamaan.
# ═════════════════════════════════════════════════════════════════════════
elif page == "analisis_ulasan":
    import re
    
    # ── CSS untuk kotak hasil prediksi (.pred-box), tahapan preprocessing
    # (.step-row/.step-dot/.step-txt), dan progress bar confidence (.conf-bar) ──
    st.markdown("""
    <style>
    .pred-box {
        border-radius: 14px; padding: 1.5rem 1.75rem;
        text-align: center; margin-bottom: 0.5rem;
        box-shadow: 0 2px 12px rgba(0,0,0,0.08);
    }
    .pred-label { font-size: 1rem; font-weight: 700; opacity: 0.85; }
    .pred-val   { font-size: 2.4rem; font-weight: 900; line-height: 1.15; margin: 6px 0; }
    .pred-conf  { font-size: 0.82rem; opacity: 0.80; font-weight: 500; }
    .step-row {
        display: flex; align-items: flex-start; gap: 12px;
        padding: 0.65rem 0; border-bottom: 1px solid #EBF0FB;
    }
    .step-dot {
        width: 22px; height: 22px; border-radius: 50%;
        background: #1473E6; color: white;
        font-size: 10px; font-weight: 800;
        display: flex; align-items: center; justify-content: center; flex-shrink: 0;
    }
    .step-lbl { font-size: 11px; font-weight: 700; color: #8A9BBB;
                text-transform: uppercase; letter-spacing: .05em; }
    .step-txt { font-size: 13px; color: #1A2E4A; font-family: monospace;
                word-break: break-all; margin-top: 2px; }
    .conf-bar-wrap {
        background: #EBF0FB; border-radius: 999px; height: 10px;
        overflow: hidden; margin: 4px 0 2px;
    }
    .conf-bar { height: 100%; border-radius: 999px; transition: width .5s; }
    </style>
    """, unsafe_allow_html=True)
 
    # ── Hero banner (kotak intro biru di atas form input) ──────────────
    st.markdown("""
    <div class="hero">
      <div class="hero-sub">
        Masukkan ulasan DANA, lalu lihat prediksi sentimen beserta confidence score
        dari model Naive Bayes dan SVM yang telah dilatih.
      </div>
    </div>
    """, unsafe_allow_html=True)
 
    # ── CSS styling tombol biru (versi awal — lihat juga blok styling
    # tombol berikutnya di bawah yang menimpa beberapa rule ini) ─────────
    st.markdown("""
    <style>
    div.stButton > button {
        background-color: #1E88E5 !important;  
        color: white !important;
        font-weight: 700;
        padding: 0.75rem 1rem;
        border-radius: 10px;
        width: 100%;
        border: none;
    }
 
    div.stButton > button:hover {
        background-color: #1565C0 !important;
        transform: scale(1.01);
    }
    </style>
    """, unsafe_allow_html=True)
 
    # ── CSS styling textarea input ulasan (border, fokus, placeholder) ──
    st.markdown("""
    <style>
    /* Text area border biru */
    div[data-baseweb="textarea"] textarea {
        border: 2px solid #1E88E5 !important;
        border-radius: 10px !important;
        background-color: var(--dana-blue-light) !important;
        box-shadow: 0 2px 6px rgba(30,136,229,0.1) !important;
    }
 
    /* Fokus (saat diklik) */
    div[data-baseweb="textarea"] textarea:focus {
        border: 2px solid var(--dana-blue-light) !important;
        box-shadow: 0 0 0 2px rgba(30,136,229,0.2) !important;
        outline: none !important;
    }
 
    /* Placeholder lebih soft */
    div[data-baseweb="textarea"] textarea::placeholder {
        color: #90CAF9 !important;
    }
    </style>
    """, unsafe_allow_html=True)
    # ── CSS tema DANA blue lanjutan: ulang definisi var warna, textarea,
    # tombol, kartu (.card), dan hero box dengan variant warna yang sedikit
    # berbeda dari blok sebelumnya (rule terakhir akan menimpa yang lama) ──
    st.markdown("""
    <style>

    :root {
        --dana-blue: #1E88E5;
        --dana-blue-dark: #1565C0;
        --dana-blue-light: #EAF3FF;
    }
 
    /* Background textarea */
    div[data-baseweb="textarea"] textarea {
        border: 2px solid var(--dana-blue) !important;
        border-radius: 12px !important;
        background-color: var(--dana-blue-light) !important;
        box-shadow: 0 2px 8px rgba(30,136,229,0.15) !important;
        transition: 0.2s ease;
    }
 
    /* Focus effect */
    div[data-baseweb="textarea"] textarea:focus {
        border: 2px solid var(--dana-blue-dark) !important;
        box-shadow: 0 0 0 3px rgba(30,136,229,0.25) !important;
        outline: none !important;
    }
 
    /* Placeholder */
    div[data-baseweb="textarea"] textarea::placeholder {
        color: #7FB3FF !important;
    }
 
    div.stButton > button {
        background-color: var(--dana-blue) !important;
        color: white !important;
        font-weight: 700;
        padding: 0.75rem 1rem;
        border-radius: 12px;
        width: 100%;
        border: none;
        transition: 0.2s ease;
    }
 
    div.stButton > button:hover {
        background-color: var(--dana-blue-dark) !important;
        transform: scale(1.01);
    }

    .card {
        background: white;
        border-radius: 14px;
        padding: 1rem 1.25rem;
        box-shadow: 0 3px 12px rgba(0,0,0,0.06);
        border: 1px solid #E6F0FF;
    }
 
    /* Hero box */
    .hero {
        background: linear-gradient(135deg, #1E88E5, #1565C0);
        color: white;
        padding: 1.5rem;
        border-radius: 14px;
    }
 
    .hero-sub {
        opacity: 0.9;
        font-size: 0.95rem;
    }
 
    </style>
    """, unsafe_allow_html=True)
    # ── CSS styling dropdown "Pilih Model" (selectbox biru DANA) ────────
    st.markdown("""
    <style>
    div[data-baseweb="select"] {
        border: 2px solid #1E88E5 !important;
        border-radius: 10px !important;
        background-color: #EAF3FF !important;
        box-shadow: 0 2px 6px rgba(30,136,229,0.15) !important;
    }
 
    /* dropdown box */
    div[data-baseweb="popover"] {
        border-radius: 10px !important;
    }
 
    /* selected value text */
    div[data-baseweb="select"] span {
        color: #EAF3FF!important;
        font-weight: 600 !important;
    }
 
    /* hover effect */
    div[data-baseweb="select"]:hover {
        border-color: #1565C0 !important;
        transform: scale(1.01);
    }
    </style>
    """, unsafe_allow_html=True)
    # ── Pastikan file model & vectorizer hasil training tersedia di DATA_DIR ──
    p = Path(DATA_DIR)
    vec_path = p / "vectorizer.pkl"
    nb_path  = p / "model_nb.pkl"
    svm_path = p / "model_svm.pkl"
    slang_path = p / "slang_indo.csv"
 
    missing = [n for n, f in [("vectorizer.pkl", vec_path),
                               ("model_nb.pkl",   nb_path),
                               ("model_svm.pkl",  svm_path)] if not f.exists()]
    if missing:
        st.error(f"File tidak ditemukan di folder dataset: **{', '.join(missing)}**  \n"
                 "Pastikan file .pkl ada di folder yang sama dengan CSV.")
        st.stop()
 
    # ── Load vectorizer TF-IDF + model NB & SVM hasil training (di-cache resource
    # supaya file .pkl hanya dibaca sekali, bukan setiap kali halaman dirender) ──
    @st.cache_resource
    def load_models(dp):
        import joblib
        dp = Path(dp)
        return (joblib.load(dp/"vectorizer.pkl"),
                joblib.load(dp/"model_nb.pkl"),
                joblib.load(dp/"model_svm.pkl"))
 
    vectorizer, model_nb, model_svm = load_models(str(DATA_DIR))
 
    # ── Load kamus normalisasi slang (slang_indo.csv) + stopword remover
    # Sastrawi, dilengkapi daftar stopword tambahan khusus konteks ulasan DANA ──
    @st.cache_data
    def load_preprocess_tools(dp):
        from Sastrawi.StopWordRemover.StopWordRemoverFactory import (
            StopWordRemoverFactory, StopWordRemover, ArrayDictionary)
        dp = Path(dp)
        norm_dict = {}
        if (dp / "slang_indo.csv").exists():
            norm = pd.read_csv(dp / "slang_indo.csv", header=None, names=["slang","baku"])
            norm_dict = dict(zip(norm["slang"].astype(str), norm["baku"].astype(str)))
        extra_sw = [
            'app','aplikasi','dana','nya','sih','deh','aja','gan',
            'yg','dong','lah','kah','pun','hp','android','phone',
            'play','store','google','tolong','mohon','halo','hai',
            'min','admin','cs','customer','service'
        ]
        sw = StopWordRemoverFactory().get_stop_words() + extra_sw
        remover = StopWordRemover(ArrayDictionary(sw))
        return norm_dict, remover
 
    # Sastrawi bersifat opsional — kalau gagal dimuat, has_sastrawi=False dan
    # langkah stopword-removal di preprocessing nanti otomatis dilewati
    try:
        norm_dict, remover = load_preprocess_tools(str(DATA_DIR))
        has_sastrawi = True
    except Exception:
        has_sastrawi = False
        norm_dict, remover = {}, None
 
    # ── Fungsi preprocessing teks — identik dengan pipeline di notebook training,
    # supaya teks input baru diproses dengan cara yang sama persis seperti data
    # latih (mention/hashtag/URL/angka/karakter non-huruf dibuang, huruf berulang
    # disederhanakan, lalu dirapikan spasinya) ──────────────────────────────────
    def clean_text(text):
        if not isinstance(text, str): return ""
        text = re.sub(r'@[A-Za-z0-9_]+', ' ', text)
        text = re.sub(r'#\w+',           ' ', text)
        text = re.sub(r'http\S+',        ' ', text)
        text = re.sub(r'\d+',            ' ', text)
        text = re.sub(r'[^A-Za-z\s]',   ' ', text)
        text = re.sub(r'\b\w\b',         ' ', text)
        text = re.sub(r'(.)\1+',        r'\1', text)
        text = re.sub(r'\s+',            ' ', text).strip()
        return text
 
    # Normalisasi kata slang/tidak baku jadi kata baku, memakai kamus dari slang_indo.csv
    def normalize_text(text):
        if not isinstance(text, str): return ""
        for slang, baku in norm_dict.items():
            text = re.sub(r'\b' + re.escape(slang) + r'\b', baku, text, flags=re.IGNORECASE)
        return text
 
    # ── Form input: textarea ulasan + pilihan model + jumlah top kata TF-IDF ──
    col_in, col_cfg = st.columns([3, 1])
 
    with col_in:
        st.markdown("<div class='card'><div class='card-title'>Input Ulasan</div>",
                    unsafe_allow_html=True)
        review_input = st.text_area(
            label="Tulis ulasan DANA di sini:",
            height=130,
            placeholder="Contoh: Aplikasi DANA sangat membantu transaksi saya, cepat dan aman!",
            label_visibility="collapsed",
        )
        st.markdown("</div>", unsafe_allow_html=True)
 
    with col_cfg:
        st.markdown("<div class='card'><div class='card-title'>Konfigurasi</div>",
                    unsafe_allow_html=True)
        model_choice = st.selectbox(
            "Pilih Model",
            ["Keduanya", "Naive Bayes", "SVM"],
        )
        top_n_words = st.slider("Top kata TF-IDF", 3, 15, 8)
        st.markdown("</div>", unsafe_allow_html=True)
 
    # ── Tombol trigger prediksi ─────────────────────────────────────────
    run_pred = st.button("Prediksi Sentimen", type="primary", use_container_width=True)
 
    if run_pred:
        if not review_input.strip():
            st.warning("Masukkan ulasan terlebih dahulu.")
            st.stop()
 
        # Preprocessing step-by-step (dipecah per-tahap, bukan dipanggil lewat
        # satu fungsi preprocess(), supaya tiap langkahnya bisa ditampilkan
        # satu-satu di expander "Lihat Tahapan Preprocessing" di bawah)
        step_clean  = clean_text(review_input)
        step_norm   = normalize_text(step_clean)
        step_lower  = step_norm.lower()
        step_sw     = remover.remove(step_lower) if has_sastrawi else step_lower
        step_final  = re.sub(r'\s+', ' ', step_sw).strip()
 
        # Ubah teks hasil preprocessing jadi vektor TF-IDF, sesuai vectorizer
        # yang sama dengan yang dipakai saat training di notebook
        X_pred = vectorizer.transform([step_final])
 
        # label_map: kode numerik -> label sentimen, HARUS konsisten dengan
        # label_order=[-1,0,1] yang dipakai saat training model di notebook
        label_map = {-1: "NEGATIF", 0: "NETRAL", 1: "POSITIF"}
        # Konvensi warna sentimen: Positif = hijau, Negatif = merah, Netral = abu-abu
        color_cfg = {
            "POSITIF": {"bg":"#EAFBF0","text":"#15803D","border":"#22C55E"},
            "NEGATIF": {"bg":"#FEF2F2","text":"#B91C1C","border":"#EF4444"},
            "NETRAL":  {"bg":"#F4F5F7","text":"#4B5563","border":"#9CA3AF"},
        }
        conf_colors = {"POSITIF":"#22C55E","NEGATIF":"#EF4444","NETRAL":"#9CA3AF"}
 
        # ── Panel "Lihat Tahapan Preprocessing": tampilkan teks di tiap
        # tahap (raw -> cleaning -> normalisasi slang -> lowercase -> stopword
        # removal) supaya proses transformasi teks transparan bagi user ──────
        with st.expander("Lihat Tahapan Preprocessing", expanded=False):
            steps = [
                ("1", "Raw Text",          review_input),
                ("2", "Cleaning",          step_clean),
                ("3", "Normalisasi Slang", step_norm),
                ("4", "Lowercase",         step_lower),
                ("5", "Stopword Removal",  step_sw),
            ]
            html_steps = ""
            for num, lbl, val in steps:
                html_steps += f"""
                <div class="step-row">
                  <div class="step-dot">{num}</div>
                  <div style="flex:1">
                    <div class="step-lbl">{lbl}</div>
                    <div class="step-txt">{val if val.strip() else '<em style="color:#ccc">kosong</em>'}</div>
                  </div>
                </div>"""
            st.markdown(f"<div class='card' style='padding:1rem 1.25rem'>{html_steps}</div>",
                        unsafe_allow_html=True)
 
            cinfo1, cinfo2 = st.columns(2)
            cinfo1.metric("Kata setelah preprocessing", len(step_final.split()))
            cinfo2.metric("Fitur dikenali model (TF-IDF nnz)", X_pred.nnz)
 
        st.markdown("---")
 
        # ── Bangun HTML hasil prediksi untuk SATU model (label + detail
        # probabilitas/decision score + narasi kesimpulan). Dipakai untuk NB
        # maupun SVM lewat parameter `model` — supaya tidak perlu duplikasi
        # logika rendering untuk masing-masing model ────────────────────────
        def _result_html(model, label_map, conf_colors, color_cfg):
            pred  = int(model.predict(X_pred)[0])
            label = label_map[pred]
            cfg   = color_cfg[label]
 
            box_html = f"""
            <div class="pred-box" style="background:{cfg['bg']};border:2px solid {cfg['border']}">
              <div class="pred-label" style="color:{cfg['text']}">{label}</div>
            </div>"""
 
            detail_html = ""
            narasi_type = None
            narasi_msg  = ""
 
            # ── Cabang model dengan predict_proba (Naive Bayes) — tampilkan
            # distribusi probabilitas tiap kelas + level keyakinan (confidence) ──
            if hasattr(model, "predict_proba"):
                proba   = model.predict_proba(X_pred)[0]
                classes = model.classes_
                conf    = float(max(proba)) * 100
                # Kategorisasi level keyakinan berdasarkan probabilitas tertinggi
                if   conf >= 90: kualitas, kq = "Sangat Tinggi", "#16A34A"
                elif conf >= 80: kualitas, kq = "Tinggi",        "#2563EB"
                elif conf >= 70: kualitas, kq = "Sedang",        "#D97706"
                else:            kualitas, kq = "Rendah",        "#DC2626"
 
                # Bar probabilitas per-kelas, diurutkan dari yang paling besar
                bars = ""
                for cls, prob in sorted(zip(classes, proba), key=lambda x: -x[1]):
                    nm   = label_map[int(cls)]
                    bc   = conf_colors.get(nm, "#1473E6")
                    pct  = prob * 100
                    fw   = "font-weight:800;" if nm == label else ""
                    bars += f"""<div style="margin-bottom:8px">
                      <div style="display:flex;justify-content:space-between;font-size:12px;margin-bottom:2px">
                        <span style="color:#374151;{fw}">{nm}</span>
                        <span style="color:{bc};font-weight:700">{pct:.2f}%</span>
                      </div>
                      <div class="conf-bar-wrap"><div class="conf-bar" style="width:{pct:.1f}%;background:{bc}"></div></div>
                    </div>"""
 
                detail_html = f"""
                <div class="card" style="margin-top:0.4rem;padding:0.85rem 1rem">
                  <div class="card-title">Distribusi Probabilitas</div>
                  {bars}
                  <div style="display:flex;gap:8px;margin-top:0.5rem">
                    <div style="flex:1;text-align:center;background:#F0F4FF;border-radius:8px;padding:0.5rem">
                      <div style="font-size:1.2rem;font-weight:900;color:{kq}">{conf:.1f}%</div>
                      <div style="font-size:10px;color:#8A9BBB;font-weight:700">CONFIDENCE</div>
                    </div>
                    <div style="flex:1;text-align:center;background:#F0F4FF;border-radius:8px;padding:0.5rem">
                      <div style="font-size:1.2rem;font-weight:900;color:{kq}">{kualitas}</div>
                      <div style="font-size:10px;color:#8A9BBB;font-weight:700">KEYAKINAN</div>
                    </div>
                  </div>
                </div>"""
                if label == "POSITIF":
                    narasi_type, narasi_msg = "success", f"POSITIF: confidence {conf:.2f}%. Ulasan menunjukkan kepuasan pengguna."
                elif label == "NEGATIF":
                    narasi_type, narasi_msg = "error",   f"NEGATIF: confidence {conf:.2f}%. Ulasan mengandung keluhan/pengalaman buruk."
                else:
                    narasi_type, narasi_msg = "warning", f"NETRAL: confidence {conf:.2f}%. Ulasan bersifat informatif."
 
            else:
                # ── Cabang model tanpa predict_proba, pakai decision_function
                # (SVM/LinearSVC) — skor mentah per-kelas, bukan probabilitas.
                # Dipasangkan dengan model.classes_ (BUKAN urutan [-1,0,1] yang
                # dihardcode) supaya label & skor selalu sesuai urutan asli model ──
                bars = ""
                if hasattr(model, "decision_function"):
                    df_s    = model.decision_function(X_pred)[0]
                    classes = model.classes_
                    # np.atleast_1d: jaga-jaga kalau decision_function mengembalikan
                    # skalar (kasus klasifikasi biner), supaya zip() tidak error
                    df_s = np.atleast_1d(df_s)
                    for cls, sc in sorted(zip(classes, df_s), key=lambda x: -x[1]):
                        nm  = label_map[int(cls)]
                        bc  = conf_colors.get(nm, "#1473E6")
                        fw  = "font-weight:800;" if nm == label else "color:#8A9BBB;"
                        # Normalisasi skor decision_function (kira-kira -3..3) ke
                        # rentang 0-100% supaya bisa digambar sebagai progress bar
                        bw  = min(100, max(0, (sc + 3) / 6 * 100))
                        bars += f"""<div style="margin-bottom:8px">
                          <div style="display:flex;justify-content:space-between;font-size:12px;margin-bottom:2px">
                            <span style="{fw}">{nm}</span>
                            <span style="color:{bc};font-weight:700">{sc:.4f}</span>
                          </div>
                          <div class="conf-bar-wrap"><div class="conf-bar" style="width:{bw:.1f}%;background:{bc}"></div></div>
                        </div>"""
                detail_html = f"""
                <div class="card" style="margin-top:0.4rem;padding:0.85rem 1rem">
                  <div class="card-title">Decision Function Score</div>
                  {bars}
                </div>"""
                if label == "POSITIF":
                    narasi_type, narasi_msg = "success", "SVM memprediksi sentimen POSITIF."
                elif label == "NEGATIF":
                    narasi_type, narasi_msg = "error",   "SVM memprediksi sentimen NEGATIF."
                else:
                    narasi_type, narasi_msg = "warning", "SVM memprediksi sentimen NETRAL."
 
            return label, box_html, detail_html, narasi_type, narasi_msg
 
        def _render_tfidf():
            """TF-IDF top kata kunci — independen dari model (NB/SVM), hanya dari vectorizer.
            Karena itu cukup ditampilkan SATU KALI setelah preprocessing, bukan diulang per model."""
            feature_names = vectorizer.get_feature_names_out()
            cx    = X_pred.tocoo()
            items = sorted(zip(cx.col, cx.data), key=lambda x: -x[1])[:top_n_words]
            if not items:
                st.info("Tidak ada kata yang dikenali model setelah preprocessing.")
                return
            wdf = pd.DataFrame(
                [(feature_names[c], round(float(v), 4)) for c, v in items],
                columns=["Kata", "TF-IDF Score"]
            )
            st.markdown("<div class='card' style='padding:1rem 1.25rem'>"
                        "<div class='card-title'>Top Kata Kunci (TF-IDF)</div>",
                        unsafe_allow_html=True)
            fig_w = px.bar(wdf, x="TF-IDF Score", y="Kata", orientation="h",
                           color="TF-IDF Score", color_continuous_scale="Blues", text="TF-IDF Score")
            fig_w.update_traces(texttemplate="%{x:.4f}", textposition="outside")
            fig_w.update_layout(
                coloraxis_showscale=False, yaxis_autorange="reversed",
                margin=dict(t=5, b=5, l=5, r=70),
                height=max(200, len(items) * 42),
                paper_bgcolor="white", plot_bgcolor="white",
            )
            st.plotly_chart(fig_w, use_container_width=True, key="tfidf_shared")
            st.markdown("</div>", unsafe_allow_html=True)

        # TF-IDF hanya bergantung pada vectorizer + teks input (X_pred), sama untuk
        # NB maupun SVM — jadi dirender SATU KALI di sini, sebelum hasil prediksi model.
        _render_tfidf()
        st.markdown("<hr style='border:none;border-top:2px dashed #C7D8F5;margin:1.1rem 0'>",
                    unsafe_allow_html=True)
 
        def _show_result(model, model_name):
            """Render hasil prediksi satu model (label + probabilitas/decision score + narasi)."""
            label, box_html, detail_html, n_type, n_msg = _result_html(
                model, label_map, conf_colors, color_cfg)
            st.markdown(box_html + detail_html, unsafe_allow_html=True)
            if   n_type == "success": st.success(f"**{n_msg}**")
            elif n_type == "error":   st.error(  f"**{n_msg}**")
            else:                     st.warning( f"**{n_msg}**")
 
        # ── Dispatch berdasarkan pilihan dropdown "Pilih Model" ─────────────
        if model_choice == "Naive Bayes":
            _show_result(model_nb, "NB")
 
        elif model_choice == "SVM":
            _show_result(model_svm, "SVM")
 
        else:
            # ── Mode "Keduanya": tampilkan hasil NB, lalu SVM, lalu narasi
            # perbandingan apakah kedua model sepakat atau berbeda pendapat ──
            st.markdown("""
            <div class="card" style="background:#1473E6;padding:0.6rem 1.25rem;margin-bottom:0.25rem">
              <span style="color:white;font-size:13px;font-weight:700">Naive Bayes</span>
            </div>
            """, unsafe_allow_html=True)
 
            label_nb, box_nb, detail_nb, nt_nb, nm_nb = _result_html(
                model_nb, label_map, conf_colors, color_cfg)
            st.markdown(box_nb + detail_nb, unsafe_allow_html=True)
            if   nt_nb == "success": st.success(f"**{nm_nb}**")
            elif nt_nb == "error":   st.error(  f"**{nm_nb}**")
            else:                    st.warning( f"**{nm_nb}**")
 
            st.markdown("<hr style='border:none;border-top:2px dashed #C7D8F5;margin:1.25rem 0'>",
                        unsafe_allow_html=True)
 
            # ── Hasil prediksi model SVM (struktur sama seperti blok NB di atas) ──
            st.markdown("""
            <div class="card" style="background:#0A52C4;padding:0.6rem 1.25rem;margin-bottom:0.25rem">
              <span style="color:white;font-size:13px;font-weight:700">SVM</span>
            </div>
            """, unsafe_allow_html=True)
 
            label_svm, box_svm, detail_svm, nt_svm, nm_svm = _result_html(
                model_svm, label_map, conf_colors, color_cfg)
            st.markdown(box_svm + detail_svm, unsafe_allow_html=True)
            if   nt_svm == "success": st.success(f"**{nm_svm}**")
            elif nt_svm == "error":   st.error(  f"**{nm_svm}**")
            else:                     st.warning( f"**{nm_svm}**")
 
            st.markdown("<hr style='border:none;border-top:2px dashed #C7D8F5;margin:1.25rem 0'>",
                        unsafe_allow_html=True)

            # ── Kartu perbandingan: cek apakah label prediksi NB & SVM sama
            # (sepakat -> kartu hijau) atau berbeda (tidak sepakat -> kartu oranye) ──
            agree = label_nb == label_svm
            st.markdown(f"""
            <div class="card" style="background:{"#EBF8EF" if agree else "#FFF7ED"};
                 border:1px solid {"#86EFAC" if agree else "#FCD34D"}">
              <div class="card-title" style="color:{"#166534" if agree else "#92400E"}">
                {"Kedua Model Sepakat" if agree else "Kedua Model Berbeda Pendapat"}
              </div>
              <div style="font-size:13px;line-height:1.9;color:#374151">
                Naive Bayes: <b>{label_nb}</b> &nbsp;|&nbsp; SVM: <b>{label_svm}</b><br>
                {"Kedua model menghasilkan prediksi yang sama." if agree
                 else "Prediksi berbeda. Pertimbangkan hasil SVM yang biasanya lebih akurat."}
              </div>
            </div>
            """, unsafe_allow_html=True)