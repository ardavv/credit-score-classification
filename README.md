# 🏦 Credit Score Classification - Machine Learning Pipeline

Proyek ini adalah implementasi *Machine Learning* untuk mengklasifikasikan tingkat risiko kredit (*Credit Score*) nasabah ke dalam tiga kategori: **Poor (0), Standard (1), dan Good (2)**. 

Proyek ini dibangun menggunakan pendekatan *Data Science* yang ketat, berfokus pada penanganan data panel (longitudinal), mitigasi ketimpangan kelas (*class imbalance*), dan pencegahan kebocoran data (*data leakage*) menggunakan skema validasi berbasis grup.

---

## 🎯 Objektif Bisnis & Teknis
* **Bisnis:** Membantu institusi keuangan memprediksi kelayakan kredit nasabah secara akurat guna menekan angka *Non-Performing Loan* (kredit macet) tanpa kehilangan potensi dari nasabah yang kooperatif.
* **Teknis:** Mengembangkan *pipeline* pemrosesan data yang kebal terhadap kebocoran fitur historis bulanan dan membandingkan algoritma klasifikasi untuk menemukan performa makro terbaik.

---

## 📊 Dataset
* **Sumber:** Data mentah terdiri dari sekitar 100.000 entri catatan perilaku finansial dengan 28 atribut (pendapatan, jumlah pinjaman, keterlambatan bayar, dll).
* **Karakteristik Utama:** - **Data Panel:** Satu nasabah (`Customer_ID`) memiliki beberapa baris data historis untuk bulan yang berbeda.
  - **Class Imbalance:** Kelas target didominasi oleh kelas *Standard* (53%), *Poor* (29%), dan *Good* (18%).

---

## ⚙️ Data Preprocessing & Feature Engineering
Kami menerapkan serangkaian langkah *cleaning* dan ekstraksi fitur:
1. **Pembersihan Logika & Regex:** Mengekstrak angka dari nilai *string* yang kotor (misal pada fitur `Credit_History_Age`) dan membatasi anomali logika (*hardcoding limits*) seperti batas umur atau suku bunga negatif.
2. **Intra-group Imputation:** Mengisi *missing values* (`NaN`) menggunakan *Forward-fill* dan *Backward-fill* khusus di dalam ruang lingkup `Customer_ID` yang sama untuk menjaga keaslian jejak historis keuangan tiap individu.
3. **Winsorization:** Melakukan *capping* pada fitur numerik di kuantil 1% dan 99% untuk meredam pencilan (*outlier*) ekstrem.
4. **Dekomposisi Fitur:** Memecah variabel kompleks seperti tipe pinjaman (`Type_of_Loan`) menjadi *multi-label biner* dan memparsing data `Payment_Behaviour`.
5. **Reduksi Multikolinearitas (VIF):** Menghapus fitur redundan dan saling tumpang tindih (VIF > 10) untuk menjaga stabilitas model linear.

---

## 🛡️ Strategi Validasi Silang (Anti-Leakage)
Karena dataset memiliki karakteristik jejak bulan nasabah, pembagian *Train-Test Split* secara acak akan memicu **Data Leakage** (kebocoran data). Model akan menghafal nasabah yang sama dari bulan yang berbeda. Untuk mencegahnya, kami menggunakan:

* **GroupShuffleSplit:** Mengunci 20% populasi *Customer_ID* untuk dijadikan Data Uji (*Test Set*). Model tidak akan pernah melihat data historis dari nasabah ini selama proses pelatihan.
* **StratifiedGroupKFold:** Skema *Cross-Validation* (CV) 5-Lipatan yang mengunci seluruh baris data individu agar tidak menyeberang ke fold evaluasi, sekaligus menjaga proporsi kelas target (Poor, Standard, Good) agar seimbang di setiap fold.

---

## 🧠 Pemodelan & Hyperparameter Tuning
Kami melatih dan mengevaluasi tiga algoritma dengan mekanisme penalti kelas untuk mengatasi data yang timpang:

1. **Logistic Regression (Baseline Model):**
   - Menggunakan parameter `class_weight='balanced'`.
   - Cepat dilatih dan memberikan batasan keputusan linear dasar.
2. **Random Forest (Ensemble Bagging):**
   - Menggunakan parameter `class_weight='balanced'`.
   - Mengatasi non-linearitas dan menangkap interaksi antar-fitur secara otomatis.
3. **XGBoost Classifier (Advanced Ensemble Boosting):**
   - Diimplementasikan di dalam *Scikit-Learn Pipeline*.
   - Menerapkan injeksi `sample_weight` berbasis fungsi `compute_sample_weight` agar algoritma peka terhadap nasabah kelas minoritas.
   - Dioptimasi menggunakan **RandomizedSearchCV** untuk mencari kombinasi *hyperparameter* terbaik (`n_estimators`, `max_depth`, `learning_rate`, dll).

---

## 🏆 Hasil Eksperimen & Evaluasi Model

Setelah melewati proses validasi dan dievaluasi secara murni pada data uji akhir (*Test Set*), berikut adalah hasil performa dari ketiga algoritma tersebut. Fokus utama evaluasi ada pada **F1-Score (Macro)**.

### 1. Tabel Komparasi Performa (Test Set)

| Algoritma | Accuracy | Precision (Macro) | Recall (Macro) | F1-Score (Macro) |
| :--- | :---: | :---: | :---: | :---: |
| **Logistic Regression (Baseline)** | 0.61 | 0.61 | 0.67 | 0.61 |
| **Random Forest (Tuned)** | 0.67 | 0.66 | 0.71 | 0.66 |
| **XGBoost (Tuned)** | **0.68** | **0.66** | **0.71** | **0.67** |

### 2. Analisis Kinerja
* **Efektivitas Penanganan Imbalance:** Penggunaan teknik pembobotan kelas terbukti berhasil. Seluruh model mencetak skor *Macro Recall* yang memuaskan (0.67 - 0.71), menandakan model mampu mengenali kelas minoritas (*Good* dan *Poor*) dengan baik dan tidak sekadar menebak kelas mayoritas secara buta.
* **Superioritas Algoritma Non-Linear:** XGBoost keluar sebagai model terbaik dengan keseimbangan performa tertinggi. Kemampuannya memetakan interaksi rumit antar-fitur finansial sukses mendongkrak ketepatan prediksi kelas *Standard*, sesuatu yang sulit diselesaikan oleh model linear.

### 3. Visualisasi Evaluasi Model Terbaik (XGBoost)

<div align="center">
  <img src="images/confusion_matrix_xgb.png" alt="XGBoost Confusion Matrix" width="45%">
  <img src="images/learning_curve_xgb.png" alt="XGBoost Learning Curve" width="45%">
</div>

*(Kiri: Confusion Matrix XGBoost pada Test Set. Kanan: Learning Curve yang membuktikan model mampu melakukan konvergensi dan terhindar dari overfitting parah berkat skema validasi berbasis grup).*

---

## 🚀 Cara Menjalankan Kode (How to Run)

1. Clone repositori ini:
   ```bash
   git clone [https://github.com/ardavv/credit-score-classification.git](https://github.com/ardavv/credit-score-classification.git)
   cd credit-score-classification
   ```
2. Pastikan dependensi lingkungan Python sudah ter-install:
   ```bash
   pip install -r requirements.txt
   ```
3. Buka dan jalankan Jupyter Notebook:
   ```bash
   jupyter notebook ML_CREDITSCORE_CLASSIFICATION.ipynb
   ```
*(Catatan: Dataset akan diunduh secara otomatis via `kagglehub` saat mengeksekusi cell pertama di dalam notebook).*

---

## 👥 Tim Pengembang (Kelompok 6)
* **Arya Davi Sulaiman** - 2310511064
* **Andrew J P Siagian** - 2310511068
* **Muhammad Fahmi Idrus** - 2310511079
* **Juan Carlo Binsar P** - 2310511087

*Program Studi Informatika - Universitas Pembangunan Nasional "Veteran" Jakarta (UPNVJ)*
