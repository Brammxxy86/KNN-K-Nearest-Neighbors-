# Prediksi Diabetes dengan K-Nearest Neighbors (TA-10)

Tugas Akhir 10 · Pembelajaran Mesin (Semester 5)
**Bayu Muhammad Ramadhan** · NIM 301240008 · Kelas 5A · Teknik Informatika, Universitas Bale Bandung
Dosen: Mohammad Bayu Anggara, S.Kom., M.Kom.

Klasifikasi pasien diabetes (positif/negatif) pada dataset **Pima Indians Diabetes** (768 data, 8 fitur)
menggunakan **KNN** dengan K optimal = **21** (accuracy uji 0,76).

## Struktur Proyek
```
├── app.py                    # Aplikasi web Streamlit
├── train_model.py            # Pelatihan: split, scaling, cari K, evaluasi, simpan model
├── KNN_Diabetes_TA10.ipynb   # Notebook Jupyter (alur lengkap + output)
├── data/diabetes.csv         # Dataset Pima Indians Diabetes
├── models/                   # knn_diabetes.joblib, meta.json
├── assets/                   # elbow_plot.png, confusion_matrix.png, distribusi_kelas.png
├── requirements.txt
├── Procfile · railway.json   # Konfigurasi deployment Railway
└── README.md
```

## Menjalankan di Lokal (VS Code)
```bash
python -m venv .venv
.venv\Scripts\activate          # Windows   (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
streamlit run app.py            # buka http://localhost:8501
```
Opsional: `python train_model.py` untuk melatih ulang model dan memperbarui `models/` dan `assets/`.
Notebook dapat dibuka di VS Code (ekstensi Jupyter) atau Google Colab (dataset otomatis diunduh bila folder `data/` tidak ada).

## Deployment (Railway)
1. Unggah repositori ini ke GitHub.
2. Di Railway: **New Project → Deploy from GitHub repo**, pilih repositori ini.
3. Railway membaca `railway.json`/`Procfile` dan menjalankan
   `streamlit run app.py --server.port $PORT --server.address 0.0.0.0`.
4. Buka **Settings → Networking → Generate Domain** untuk mendapatkan URL publik.

## Hasil Utama
| Metrik (data uji, kelas positif) | Nilai |
|---|---|
| Accuracy | 0,760 |
| Precision | 0,698 |
| Recall | 0,556 |
| F1-Score | 0,620 |

> Aplikasi ini untuk tujuan pembelajaran dan bukan alat diagnosis medis.
