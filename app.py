import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.dummy import DummyRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

st.set_page_config(
    page_title="Prediksi Nilai Matematika",
    page_icon="📊",
    layout="wide"
)

@st.cache_data
def load_data():
    # Letakkan student-mat.csv satu folder dengan app.py
    return pd.read_csv("student-mat.csv", sep=";")

@st.cache_resource
def train_model(data):
    y = data["G3"]
    # Menggunakan faktor non-akademik; G1, G2, failures, dan G3 tidak menjadi fitur.
    X = data.drop(columns=["G1", "G2", "failures", "G3"])

    numerical_features = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
    categorical_features = X.select_dtypes(include=["object", "category"]).columns.tolist()

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", "passthrough", numerical_features),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features)
        ]
    )

    model = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("regressor", RandomForestRegressor(
            n_estimators=100,
            random_state=42
        ))
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    baseline = DummyRegressor(strategy="mean")
    baseline.fit(X_train, y_train)
    baseline_predictions = baseline.predict(X_test)

    metrics = {
        "rf_mae": mean_absolute_error(y_test, predictions),
        "rf_rmse": np.sqrt(mean_squared_error(y_test, predictions)),
        "rf_r2": r2_score(y_test, predictions),
        "base_mae": mean_absolute_error(y_test, baseline_predictions),
        "base_rmse": np.sqrt(mean_squared_error(y_test, baseline_predictions)),
        "base_r2": r2_score(y_test, baseline_predictions),
    }

    results = pd.DataFrame({
        "Nilai aktual": y_test.to_numpy(),
        "Prediksi Random Forest": predictions
    })

    return model, X, metrics, results, numerical_features, categorical_features

st.title("📊 Dashboard Prediksi Nilai Akhir Matematika")
st.caption("Prediksi nilai akhir siswa berdasarkan faktor non-akademik menggunakan algoritma Random Forest.")

try:
    data = load_data()
except FileNotFoundError:
    st.error("File student-mat.csv tidak ditemukan. Letakkan file tersebut satu folder dengan app.py.")
    st.stop()

try:
    model, X, metrics, results, numerical_features, categorical_features = train_model(data)
except Exception as error:
    st.error(f"Terjadi kesalahan saat menyiapkan model: {error}")
    st.stop()

tab1, tab2, tab3 = st.tabs(["Ringkasan & Evaluasi", "Visualisasi", "Prediksi Siswa"])

with tab1:
    st.subheader("Ringkasan Dataset")
    c1, c2, c3 = st.columns(3)
    c1.metric("Jumlah data", f"{len(data)}")
    c2.metric("Fitur prediksi", f"{X.shape[1]}")
    c3.metric("Target", "G3 (0–20)")

    st.markdown("#### Pembagian Data")
    st.write("Data dibagi menjadi 80% data latih dan 20% data uji dengan `random_state=42`.")

    st.markdown("#### Evaluasi Random Forest")
    a, b, c = st.columns(3)
    a.metric("MAE", f"{metrics['rf_mae']:.3f}")
    b.metric("RMSE", f"{metrics['rf_rmse']:.3f}")
    c.metric("R²", f"{metrics['rf_r2']:.3f}")

    st.markdown("#### Perbandingan dengan Baseline")
    comparison = pd.DataFrame({
        "Metrik": ["MAE", "RMSE", "R²"],
        "Random Forest": [metrics["rf_mae"], metrics["rf_rmse"], metrics["rf_r2"]],
        "Baseline": [metrics["base_mae"], metrics["base_rmse"], metrics["base_r2"]]
    })
    st.dataframe(comparison.round(3), use_container_width=True, hide_index=True)
    st.info("MAE dan RMSE yang lebih rendah serta R² yang lebih tinggi menunjukkan hasil yang lebih baik. Nilai R² perlu diperhatikan untuk menilai kemampuan model menjelaskan variasi nilai.")

with tab2:
    st.subheader("Nilai Aktual dan Hasil Prediksi")
    st.write("Grafik berikut membandingkan nilai aktual dengan prediksi Random Forest pada data uji.")
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(results["Nilai aktual"], results["Prediksi Random Forest"], alpha=0.7)
    ax.plot([0, 20], [0, 20], linestyle="--")
    ax.set_xlim(0, 20)
    ax.set_ylim(0, 20)
    ax.set_xlabel("Nilai aktual (G3)")
    ax.set_ylabel("Nilai prediksi")
    ax.set_title("Aktual vs Prediksi")
    ax.grid(alpha=0.2)
    st.pyplot(fig)
    plt.close(fig)

    st.markdown("#### Sampel Hasil Prediksi")
    st.dataframe(results.head(15).round(2), use_container_width=True, hide_index=True)

with tab3:
    st.subheader("Prediksi Nilai Siswa")
    st.write("Masukkan informasi siswa berdasarkan faktor non-akademik. Model akan memberikan estimasi nilai akhir matematika.")
    st.warning("Hasil merupakan estimasi model, bukan nilai resmi atau jaminan nilai siswa.")

    input_data = {}
    with st.form("prediction_form"):
        st.markdown("##### Data Siswa")
        cols = st.columns(2)
        for index, feature in enumerate(X.columns):
            with cols[index % 2]:
                if feature in categorical_features:
                    options = sorted(X[feature].dropna().astype(str).unique().tolist())
                    default_index = 0
                    input_data[feature] = st.selectbox(feature, options, index=default_index)
                else:
                    series = pd.to_numeric(X[feature], errors="coerce").dropna()
                    minimum = int(series.min())
                    maximum = int(series.max())
                    median = int(series.median())
                    input_data[feature] = st.number_input(
                        feature,
                        min_value=minimum,
                        max_value=maximum,
                        value=median,
                        step=1
                    )
        submitted = st.form_submit_button("Prediksi Nilai")

    if submitted:
        input_df = pd.DataFrame([input_data], columns=X.columns)
        prediction = float(model.predict(input_df)[0])
        prediction = max(0.0, min(20.0, prediction))
        st.success(f"Estimasi nilai akhir matematika (G3): **{prediction:.2f}** dari 20")
        st.caption("Gunakan hasil ini sebagai estimasi berdasarkan pola pada dataset, bukan sebagai penilaian tunggal terhadap kemampuan siswa.")

st.divider()
st.caption("Proyek machine learning — Random Forest Regression | Dataset: UCI Student Performance (mathematics)")
