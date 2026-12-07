# Dashboard Analisis Sentimen Aplikasi DANA

Dashboard interaktif berbasis **Streamlit** untuk menganalisis sentimen ulasan pengguna aplikasi DANA. Dashboard ini menggabungkan visualisasi data eksplorasi, pemodelan machine learning (Naive Bayes & SVM), serta fitur prediksi sentimen secara real-time.

---

## Daftar Isi

- [Fitur](#-fitur)
- [Struktur Halaman](#-struktur-halaman)
- [Persyaratan](#-persyaratan)
- [Instalasi](#-instalasi)
- [Struktur Data](#-struktur-data)
- [Cara Menjalankan](#-cara-menjalankan)
- [Struktur Folder](#-struktur-folder)

---

## Fitur

- **Overview** — Ringkasan statistik dataset (total ulasan, distribusi sentimen, ukuran train/test)
- **Alur Pipeline** — Visualisasi tahapan preprocessing & pemodelan
- **Distribusi Sentimen** — Pie chart & bar chart distribusi label Positif, Negatif, Netral
- **Tren Per-Bulan** — Line chart tren sentimen dari waktu ke waktu
- **Rating Per-Sentimen** — Rata-rata rating bintang berdasarkan label sentimen
- **Distribusi Topik LDA** — Distribusi topik hasil pemodelan LDA
- **Sentimen Per-Topik** — Breakdown sentimen di setiap topik
- **Wordcloud Sentimen** — Wordcloud kata-kata dominan per label sentimen
- **Wordcloud Topik** — Wordcloud kata-kata dominan per topik LDA
- **Evaluasi Naive Bayes** — Accuracy, Precision, Recall, F1-Score + Confusion Matrix
- **Evaluasi SVM** — Accuracy, Precision, Recall, F1-Score + Confusion Matrix
- **Perbandingan Model** — Perbandingan head-to-head NB vs SVM
- **Analisis Ulasan** — Input teks bebas → prediksi sentimen real-time (NB / SVM / keduanya) lengkap dengan probabilitas & skor TF-IDF

---

## Struktur Halaman

| Kategori          | Halaman                                                  |
| ----------------- | -------------------------------------------------------- |
| Utama             | Overview, Alur Pipeline                                  |
| Analisis Sentimen | Distribusi Sentimen, Tren Per-Bulan, Rating Per-Sentimen |
| Analisis Topik    | Distribusi Topik LDA, Sentimen Per-Topik                 |
| Analisis Teks     | Wordcloud Sentimen, Wordcloud Topik                      |
| Evaluasi Model    | Naive Bayes, SVM, Confusion Matrix, Perbandingan Model   |
| Prediksi          | Analisis Ulasan                                          |

---

## Persyaratan

- Python 3.8+
- Paket Python (install via `pip`):

```
streamlit
pandas
numpy
plotly
wordcloud
matplotlib
scikit-learn
joblib
```

Install sekaligus:

```bash
pip install streamlit pandas numpy plotly wordcloud matplotlib scikit-learn joblib
```

---

## Instalasi

1. Clone atau download repository ini.

2. Install dependensi

3. Siapkan folder dataset (lihat [Struktur Data](#-struktur-data)).

4. Jalankan dashboard:

```bash
streamlit run dashboard_sentimen_dana.py
```

---

## Struktur Data

Letakkan file-file berikut di dalam folder `BDT/` (atau `data/`) di direktori yang sama dengan script:

```
BDT/
├── dana_full_labeled.csv   ← WAJIB: dataset utama berlabel
├── dana_train.csv          ← Opsional: data training
├── dana_test.csv           ← Opsional: data testing (untuk evaluasi model)
├── vectorizer.pkl          ← WAJIB: TF-IDF vectorizer terlatih
├── model_nb.pkl            ← WAJIB: model Naive Bayes terlatih
└── model_svm.pkl           ← WAJIB: model SVM terlatih
```

> **Catatan:** File `.zip` yang berisi folder `BDT/` juga didukung — dashboard akan mengekstrak otomatis.

### Kolom yang diperlukan pada `dana_full_labeled.csv`

| Kolom         | Keterangan                                          |
| ------------- | --------------------------------------------------- |
| `review_text` | Teks ulasan pengguna                                |
| `label_text`  | Label sentimen: `Positif`, `Negatif`, atau `Netral` |
| `label`       | Label numerik: `1`, `-1`, atau `0`                  |
| `rating`      | Rating bintang (1–5)                                |
| `likes`       | Jumlah likes pada ulasan                            |
| `review_date` | Tanggal ulasan (format datetime)                    |
| `topic_name`  | Nama topik hasil LDA                                |

---

## Cara Menjalankan

```bash
streamlit run dashboard_sentimen_dana.py
```

Dashboard akan terbuka otomatis di browser pada `http://localhost:8501`.

### Mode Evaluasi & Prediksi

Fitur evaluasi model (Naive Bayes, SVM, Confusion Matrix) dan prediksi real-time hanya aktif jika file berikut tersedia:

- `dana_test.csv`
- `vectorizer.pkl`
- `model_nb.pkl`
- `model_svm.pkl`

Jika file-file tersebut tidak ada, halaman analisis EDA (eksplorasi data) tetap dapat diakses sepenuhnya.

---

## Struktur Folder

```
BDT/
├── dashboard_sentimen_dana.py   ← Script utama Streamlit
├── README.md
├── dana_full_labeled.csv
├── dana_train.csv
├── dana_test.csv
├── vectorizer.pkl
├── model_nb.pkl
└── model_svm.pkl
```

---

## Informasi Proyek

Dashboard ini dikembangkan sebagai proyek analisis sentimen ulasan pengguna aplikasi dompet digital **DANA** menggunakan pendekatan machine learning berbasis TF-IDF + Naive Bayes dan SVM.
