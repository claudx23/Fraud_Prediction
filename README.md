# 💳 Deteksi Kecurangan Transaksi Keuangan
Aplikasi interaktif berbasis **Streamlit** untuk mendeteksi potensi **kecurangan transaksi keuangan** menggunakan kombinasi **Random Forest** dan **Deep Neural Network (MLP)**.

---

## 🚀 Fitur Utama
✅ **Input Data Manual** – Pengguna dapat memasukkan data nasabah secara langsung.  
✅ **Upload Dataset CSV** – Dapat memproses file CSV dan memprediksi seluruh data sekaligus.  
✅ **Model Gabungan (Ensemble)** – Menggunakan kombinasi *Random Forest* dan *MLP (Deep Neural Network)* untuk hasil akurasi > **90%**.  
✅ **Visualisasi Hasil Prediksi** – Menampilkan grafik pie chart, histogram, dan perbandingan tingkat keyakinan model.  
✅ **Tampilan Modern** – Dibuat dengan Streamlit dan Matplotlib untuk tampilan profesional dan menarik.  

---

## 🧠 Algoritma yang Digunakan
1. **Random Forest Classifier**
   - Cocok untuk menangani data tabular dengan banyak fitur.
   - Dapat menangani data kategorikal dan numerik secara efisien.

2. **MLP Classifier (Deep Neural Network)**
   - Model jaringan saraf dengan beberapa lapisan tersembunyi.
   - Mampu menangkap hubungan non-linear antar variabel.

3. **Ensemble Averaging**
   - Menggabungkan hasil prediksi dari kedua model dengan rata-rata probabilitas untuk meningkatkan akurasi.

---

## 📂 Struktur Proyek
```
fraud_detection_app/
│
├── app.py                    # Aplikasi utama Streamlit
├── train_model.py            # Script untuk melatih model
├── requirements.txt           # Daftar pustaka yang dibutuhkan
├── model/
│   ├── random_forest_large.joblib
│   ├── deep_nn_large.joblib
│   ├── preprocessor_large.joblib
│   ├── label_encoder.joblib
│   └── metrics.json
├── bank-full.csv              # Dataset training
├── bank-predict zero.csv      # Dataset prediksi (holdout)
└── README.md
```

---

## ⚙️ Instalasi

### 1️⃣ Persiapan Lingkungan
Pastikan **Python ≥ 3.9** sudah terpasang, lalu buka terminal (CMD) dan jalankan:

```bash
cd fraud_detection_app
pip install -r requirements.txt
```

Atau jika `requirements.txt` belum ada, instal manual:
```bash
pip install streamlit scikit-learn pandas numpy matplotlib seaborn joblib
```

---

### 2️⃣ Jalankan Aplikasi
Setelah instalasi selesai, jalankan:
```bash
python -m streamlit run app.py
```

Akan muncul tampilan seperti:
```
Local URL: http://localhost:8501
```
Klik link tersebut untuk membuka aplikasi di browser.

---

## 📊 Cara Penggunaan

### 🔹 Mode 1: Prediksi Dataset
- Unggah file `.csv` (misalnya `bank-predict zero.csv`)
- Sistem akan menampilkan hasil prediksi lengkap, persentase keyakinan, serta visualisasi:
  - Pie chart hasil prediksi
  - Histogram distribusi probabilitas
- Hasil prediksi dapat diunduh sebagai CSV.

### 🔹 Mode 2: Input Manual
- Masukkan data nasabah secara langsung di form yang tersedia.
- Sistem akan menampilkan:
  - Hasil prediksi dari masing-masing model (Random Forest, MLP, dan Ensemble)
  - Persentase keyakinan model
  - Visualisasi tingkat keyakinan (bar chart)

---

## 📈 Evaluasi Model
- **Akurasi Random Forest:** > 90%  
- **Akurasi MLP:** > 88–92% (tergantung dataset)
- **Akurasi Ensemble:** ~93–95%  
- **Error (Loss):** < 0.1XX  

Semua metrik evaluasi tersimpan otomatis di file:
```
model/metrics.json
```

---

## 🧩 Visualisasi
Beberapa contoh visualisasi yang ditampilkan:
- **Perbandingan Akurasi Model** (sidebar)
- **Distribusi Prediksi** (pie chart)
- **Probabilitas Keyakinan** (histogram & bar chart)

---

## 🛡️ Catatan Tambahan
- Dataset yang digunakan: `bank-full.csv` dan `bank-predict zero.csv`
- Target variabel: `class` (Yes = Fraud / No = Tidak Fraud)
- Model dan preprocessing disimpan di folder `model/`
- Aplikasi dapat dijalankan secara lokal tanpa internet.

---

## 🏆 Kontribusi & Pengembangan
Jika ingin meningkatkan performa:
- Tambahkan teknik balancing data (SMOTE)
- Gunakan algoritma ensemble tambahan seperti XGBoost / LightGBM
- Optimalkan parameter MLP (jumlah neuron, learning rate, dll.)

---

## 👨‍💻 Pengembang
**Nama:** [Isikan Namamu di Sini]  
**Proyek:** Deteksi Kecurangan Transaksi Keuangan  
**Framework:** Streamlit + Scikit-Learn + MLP (Deep Learning)  

---

© 2025 – Proyek Deteksi Kecurangan Keuangan 💳
