"""Aplikasi Streamlit: Prediksi Diabetes dengan K-Nearest Neighbors (TA-10).

Jalankan lokal:  streamlit run app.py
"""
import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

BASE = Path(__file__).parent

st.set_page_config(page_title="Prediksi Diabetes - KNN", page_icon="🩺", layout="wide")


@st.cache_resource
def load_artifacts():
    bundle = joblib.load(BASE / "models" / "knn_diabetes.joblib")
    meta = json.loads((BASE / "models" / "meta.json").read_text())
    return bundle, meta


@st.cache_data
def load_data():
    return pd.read_csv(BASE / "data" / "diabetes.csv")


bundle, meta = load_artifacts()
df = load_data()

st.title("🩺 Prediksi Diabetes dengan K-Nearest Neighbors")
st.caption(
    f"Dataset Pima Indians Diabetes · K optimal = {meta['best_k']} · "
    "Tugas Akhir 10 Pembelajaran Mesin · Bayu Muhammad Ramadhan (301240008)"
)

tab_pred, tab_eval, tab_data = st.tabs(["🔮 Prediksi", "📊 Evaluasi Model", "🗂️ Dataset"])

# ---------------------------------------------------------------- Prediksi
with tab_pred:
    st.subheader("Input data klinis pasien")
    med = meta["medians"]
    c1, c2, c3, c4 = st.columns(4)
    preg = c1.number_input("Pregnancies (jumlah kehamilan)", 0, 20, 2)
    glu = c2.number_input("Glucose (mg/dL)", 40, 250, 150)
    bp = c3.number_input("BloodPressure (mm Hg)", 20, 140, 80)
    skin = c4.number_input("SkinThickness (mm)", 0, 100, int(med["SkinThickness"]))
    ins = c1.number_input("Insulin (µU/mL)", 0, 900, int(med["Insulin"]))
    bmi = c2.number_input("BMI", 10.0, 70.0, 30.0, step=0.1)
    dpf = c3.number_input("DiabetesPedigreeFunction", 0.05, 2.5, 0.50, step=0.01)
    age = c4.number_input("Age (tahun)", 18, 100, 35)

    if st.button("Prediksi", type="primary"):
        row = pd.DataFrame([[preg, glu, bp, skin, ins, bmi, dpf, age]], columns=meta["features"])
        X = bundle["scaler"].transform(bundle["imputer"].transform(row))
        pred = int(bundle["knn"].predict(X)[0])
        proba = float(bundle["knn"].predict_proba(X)[0][1])
        if pred == 1:
            st.error(f"Pasien diprediksi: **Positif Diabetes** (proporsi tetangga positif {proba:.0%})")
        else:
            st.success(f"Pasien diprediksi: **Negatif Diabetes** (proporsi tetangga positif {proba:.0%})")

        k = meta["best_k"]
        n_pos = round(proba * k)
        st.write(f"Hasil voting {k} tetangga terdekat: **{n_pos} positif** vs **{k - n_pos} negatif**.")
        st.progress(proba)
    st.info("Hasil ini hanya simulasi pembelajaran mesin, bukan diagnosis medis.")

# ---------------------------------------------------------------- Evaluasi
with tab_eval:
    st.subheader("Performa pada data uji (20%)")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Accuracy", f"{meta['accuracy']:.3f}")
    m2.metric("Precision (positif)", f"{meta['precision']:.3f}")
    m3.metric("Recall (positif)", f"{meta['recall']:.3f}")
    m4.metric("F1-Score (positif)", f"{meta['f1']:.3f}")
    left, right = st.columns(2)
    left.image(str(BASE / "assets" / "elbow_plot.png"), caption="Elbow method K = 1..40")
    right.image(str(BASE / "assets" / "confusion_matrix.png"), caption="Confusion matrix")
    st.markdown(
        f"Model dilatih dengan **{meta['n_train']}** data latih dan diuji pada **{meta['n_test']}** data uji. "
        f"Recall kelas positif yang lebih rendah dari kelas negatif menandakan model masih cenderung "
        f"melewatkan sebagian pasien positif."
    )

# ---------------------------------------------------------------- Dataset
with tab_data:
    st.subheader("Dataset Pima Indians Diabetes")
    st.write(f"{df.shape[0]} baris · {df.shape[1]} kolom · target: `Outcome` (1 = positif, 0 = negatif)")
    st.dataframe(df, use_container_width=True, height=380)
    st.write("Statistik deskriptif")
    st.dataframe(df.describe().T.round(2), use_container_width=True)
