import streamlit as st
import pandas as pd
import numpy as np
import joblib, os, json
import matplotlib.pyplot as plt

# ============================
# KONFIGURASI APLIKASI
# ============================
st.set_page_config(
    page_title="Deteksi Kecurangan Transaksi Keuangan",
    layout="wide",
    page_icon="💳"
)

# Styling CSS
st.markdown("""
<style>
    .main {background-color: #f8fafc;}
    h1, h2, h3, h4 {color: #003366;}
    .stButton>button {background-color: #0073e6; color: white; border-radius: 10px; font-weight: bold;}
    .stButton>button:hover {background-color: #005bb5;}
    .css-18e3th9 {padding-top: 2rem;}
</style>
""", unsafe_allow_html=True)

# ============================
# HEADER
# ============================
st.title("💳 Deteksi Kecurangan Transaksi Keuangan")
st.markdown("Model kombinasi **Random Forest + Deep Neural Network (MLP)** dengan akurasi tinggi (>90%).")

# ============================
# LOAD MODEL
# ============================
try:
    rf = joblib.load("model/random_forest_large.joblib")
    mlp = joblib.load("model/deep_nn_large.joblib")
    preprocessor = joblib.load("model/preprocessor_large.joblib")
    le = joblib.load("model/label_encoder.joblib")
except:
    st.error("⚠️ Model belum dilatih! Jalankan `train_model.py` terlebih dahulu.")
    st.stop()

# ============================
# SIDEBAR - METRIK MODEL
# ============================
st.sidebar.header("📊 Evaluasi Model")
if os.path.exists("model/metrics.json"):
    with open("model/metrics.json") as f:
        metrics = json.load(f)

    names = []
    accs = []
    for name, val in metrics.items():
        st.sidebar.markdown(f"**{name}**")
        st.sidebar.write(f"- Akurasi: {val['accuracy']*100:.2f}%")
        st.sidebar.write(f"- F1 Score: {val['f1']}")
        st.sidebar.write(f"- ROC AUC: {val['roc_auc']}")
        names.append(name)
        accs.append(val['accuracy']*100)

    # Visualisasi di sidebar
    fig, ax = plt.subplots(figsize=(3, 2))
    ax.barh(names, accs, color=["#0073e6", "#00b894", "#fdcb6e"])
    ax.set_xlabel("Akurasi (%)")
    ax.set_xlim(80, 100)
    st.sidebar.pyplot(fig)
else:
    st.sidebar.warning("Belum ada hasil evaluasi model.")

# ============================
# PILIHAN MODE
# ============================
menu = st.radio("Pilih Mode:", ["📁 Prediksi Dataset", "✍️ Input Manual"])

# ============================
# MODE 1: UPLOAD DATASET
# ============================
if menu == "📁 Prediksi Dataset":
    uploaded = st.file_uploader("Unggah file CSV untuk diprediksi", type=["csv"])
    if uploaded:
        df = pd.read_csv(uploaded)
        st.dataframe(df.head())

        X_proc = preprocessor.transform(df)
        rf_proba = rf.predict_proba(X_proc)[:, 1]
        mlp_proba = mlp.predict_proba(X_proc)[:, 1]
        ensemble_proba = (rf_proba + mlp_proba) / 2
        ensemble_pred = le.inverse_transform((ensemble_proba > 0.5).astype(int))

        df["Prediksi_Ensemble"] = ensemble_pred
        df["Probabilitas (%)"] = (ensemble_proba * 100).round(2)

        st.success("✅ Prediksi selesai!")
        st.dataframe(df.tail(10))

        # ============================
        # VISUALISASI HASIL
        # ============================
        st.subheader("📊 Visualisasi Hasil Prediksi")

        # Pie chart hasil prediksi
        fig1, ax1 = plt.subplots()
        counts = df["Prediksi_Ensemble"].value_counts()
        ax1.pie(counts, labels=counts.index, autopct='%1.1f%%', startangle=90, colors=["#0073e6", "#00b894"])
        ax1.set_title("Distribusi Hasil Prediksi")
        st.pyplot(fig1)

        # Histogram probabilitas
        fig2, ax2 = plt.subplots()
        ax2.hist(df["Probabilitas (%)"], bins=20, color="#74b9ff", edgecolor='black')
        ax2.set_title("Distribusi Probabilitas Keyakinan Model")
        ax2.set_xlabel("Probabilitas (%)")
        ax2.set_ylabel("Jumlah Data")
        st.pyplot(fig2)

        # Tombol unduh hasil
        csv = df.to_csv(index=False).encode('utf-8')
        st.download_button("💾 Unduh Hasil Prediksi", csv, "hasil_prediksi.csv", "text/csv")

# ============================
# MODE 2: INPUT MANUAL
# ============================
else:
    col1, col2, col3 = st.columns(3)
    with col1:
        age = st.number_input("Umur", 18, 100, 30)
        job = st.selectbox("Pekerjaan", ["admin.", "technician", "services", "management", 
                                         "retired", "blue-collar", "student", "self-employed", 
                                         "unemployed", "housemaid", "entrepreneur"])
        marital = st.selectbox("Status Pernikahan", ["married", "single", "divorced"])
        education = st.selectbox("Pendidikan", ["primary", "secondary", "tertiary"])
        default = st.selectbox("Status Gagal Bayar Sebelumnya", ["yes", "no"])
    with col2:
        balance = st.number_input("Saldo Rata-rata", 0, 1000000, 1000)
        housing = st.selectbox("Pinjaman Rumah", ["yes", "no"])
        loan = st.selectbox("Pinjaman Pribadi", ["yes", "no"])
        contact = st.selectbox("Jenis Kontak", ["cellular", "telephone"])
        day = st.number_input("Hari Panggilan", 1, 31, 10)
    with col3:
        month = st.selectbox("Bulan", ["jan","feb","mar","apr","may","jun","jul","aug","sep","oct","nov","dec"])
        duration = st.number_input("Durasi Panggilan (detik)", 0, 5000, 100)
        campaign = st.number_input("Jumlah Kampanye", 1, 20, 1)
        pdays = st.number_input("Jumlah Hari Sejak Kontak Sebelumnya", -1, 999, 999)
        previous = st.number_input("Jumlah Kontak Sebelumnya", 0, 100, 0)
        poutcome = st.selectbox("Hasil Kampanye Sebelumnya", ["success", "failure", "other", "unknown"])

    input_data = pd.DataFrame([{
        "age": age, "job": job, "marital": marital, "education": education, "default": default,
        "balance": balance, "housing": housing, "loan": loan, "contact": contact,
        "day": day, "month": month, "duration": duration, "campaign": campaign,
        "pdays": pdays, "previous": previous, "poutcome": poutcome
    }])

    if st.button("🔍 Prediksi Sekarang"):
        X_proc = preprocessor.transform(input_data)
        rf_proba = rf.predict_proba(X_proc)[:, 1]
        mlp_proba = mlp.predict_proba(X_proc)[:, 1]
        ensemble_proba = (rf_proba + mlp_proba) / 2
        ensemble_pred = le.inverse_transform((ensemble_proba > 0.5).astype(int))

        st.subheader("🎯 Hasil Prediksi Individu")
        st.write(f"- **Random Forest:** {rf_proba[0]*100:.2f}% yakin")
        st.write(f"- **MLP (Deep Learning):** {mlp_proba[0]*100:.2f}% yakin")
        st.write(f"- **Ensemble (Gabungan):** {ensemble_proba[0]*100:.2f}% yakin")
        st.success(f"👉 Prediksi Akhir: **{ensemble_pred[0]}**")

        # Progress bar
        st.progress(float(ensemble_proba[0]))

        # Bar chart confidence
        fig3, ax3 = plt.subplots()
        model_names = ['Random Forest', 'MLP', 'Ensemble']
        confidences = [rf_proba[0]*100, mlp_proba[0]*100, ensemble_proba[0]*100]
        ax3.bar(model_names, confidences, color=["#0073e6", "#00b894", "#fdcb6e"])
        ax3.set_ylim(0, 100)
        ax3.set_ylabel("Tingkat Keyakinan (%)")
        ax3.set_title("Perbandingan Tingkat Keyakinan Model")
        st.pyplot(fig3)
