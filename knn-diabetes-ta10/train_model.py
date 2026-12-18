"""Pelatihan model KNN untuk prediksi diabetes (TA-10).

Alur: Load Data -> Split -> Scale -> Cari K Optimal -> Evaluasi -> Simpan model.
Jalankan:  python train_model.py
"""
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_score,
                             recall_score)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

BASE = Path(__file__).parent
RANDOM_STATE = 42
ZERO_AS_MISSING = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]

# 1. Load data
df = pd.read_csv(BASE / "data" / "diabetes.csv")
df[ZERO_AS_MISSING] = df[ZERO_AS_MISSING].replace(0, np.nan)  # 0 = data hilang

# 2. Pisahkan fitur & target, lalu split SEBELUM scaling (hindari data leakage)
X = df.drop(columns="Outcome")
y = df["Outcome"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y)

# 3. Imputasi median + StandardScaler, hanya di-fit pada data latih
imputer = SimpleImputer(strategy="median").fit(X_train)
scaler = StandardScaler().fit(imputer.transform(X_train))
prep = lambda d: scaler.transform(imputer.transform(d))
X_train_s, X_test_s = prep(X_train), prep(X_test)

# 4. Elbow method: error rate K = 1..40 (test) + pembanding CV 5-fold (train)
ks = list(range(1, 41))
err_test, err_cv = [], []
for k in ks:
    m = KNeighborsClassifier(n_neighbors=k).fit(X_train_s, y_train)
    err_test.append(float(np.mean(m.predict(X_test_s) != y_test)))
    cv = cross_val_score(KNeighborsClassifier(n_neighbors=k), X_train_s, y_train,
                         cv=5, scoring="accuracy")
    err_cv.append(float(1 - cv.mean()))

# Pilih K ganjil (hindari seri) dengan error test terendah; K<3 dikecualikan
# karena K=1 cenderung overfitting.
cand = [k for k in ks if k % 2 == 1 and k >= 3]
best_k = min(cand, key=lambda k: (err_test[k - 1] + err_cv[k - 1]) / 2)

plt.figure(figsize=(9, 4.5))
plt.plot(ks, err_test, "o-", ms=4, label="Error rate (data uji)")
plt.plot(ks, err_cv, "s--", ms=4, label="Error rate (CV 5-fold, data latih)")
plt.axvline(best_k, color="red", ls=":", label=f"K terpilih = {best_k}")
plt.xlabel("Nilai K"); plt.ylabel("Error rate")
plt.title("Elbow Method: Error Rate vs Nilai K"); plt.legend(); plt.grid(alpha=.3)
plt.tight_layout(); plt.savefig(BASE / "assets" / "elbow_plot.png", dpi=150); plt.close()

# 5. Model final & evaluasi
knn = KNeighborsClassifier(n_neighbors=best_k).fit(X_train_s, y_train)
y_pred = knn.predict(X_test_s)
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(4.5, 3.8))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Negatif", "Positif"], yticklabels=["Negatif", "Positif"])
plt.xlabel("Prediksi"); plt.ylabel("Aktual"); plt.title(f"Confusion Matrix (K={best_k})")
plt.tight_layout(); plt.savefig(BASE / "assets" / "confusion_matrix.png", dpi=150); plt.close()

# distribusi kelas
plt.figure(figsize=(4.5, 3.5))
sns.countplot(x=y.map({0: "Negatif", 1: "Positif"}), hue=y.map({0: "Negatif", 1: "Positif"}), legend=False)
plt.title("Distribusi Kelas Outcome"); plt.xlabel(""); plt.tight_layout()
plt.savefig(BASE / "assets" / "distribusi_kelas.png", dpi=150); plt.close()

report = classification_report(y_test, y_pred, target_names=["Negatif", "Positif"], output_dict=True)
meta = {
    "best_k": int(best_k),
    "features": list(X.columns),
    "n_total": int(len(df)), "n_train": int(len(X_train)), "n_test": int(len(X_test)),
    "accuracy": float(accuracy_score(y_test, y_pred)),
    "precision": float(precision_score(y_test, y_pred)),
    "recall": float(recall_score(y_test, y_pred)),
    "f1": float(f1_score(y_test, y_pred)),
    "confusion_matrix": cm.tolist(),
    "report": report,
    "ks": ks, "err_test": err_test, "err_cv": err_cv,
    "cv_acc_best_k": float(1 - err_cv[best_k - 1]),
    "medians": X_train.median().to_dict(),
    "class_counts": y.value_counts().to_dict(),
    "k1_error": err_test[0],
}
joblib.dump({"imputer": imputer, "scaler": scaler, "knn": knn}, BASE / "models" / "knn_diabetes.joblib")
(BASE / "models" / "meta.json").write_text(json.dumps(meta, indent=2))

print(f"K optimal: {best_k}")
print(classification_report(y_test, y_pred, target_names=["Negatif", "Positif"]))
print("Confusion matrix:\n", cm)
print("Error test K=1:", round(err_test[0],4), "| K terpilih:", round(err_test[best_k-1],4), "| CV acc:", round(1-err_cv[best_k-1],4))
print("Top-5 K (error test):", sorted(zip(err_test, ks))[:5])
