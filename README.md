# ANALISIS KOMPARATIF K-NEAREST NEIGHBORS DAN DECISION TREE PADA KLASIFIKASI RISIKO KESEHATAN IBU HAMIL

Final Project Machine Learning yang bertujuan untuk membandingkan performa algoritma **K-Nearest Neighbors (KNN)** dan **Decision Tree** dalam klasifikasi tingkat risiko kesehatan ibu hamil (*Low*, *High*).

---

## Panduan Git (Clone & Pull)

### 1. Git Clone (Mengunduh Repositori Pertama Kali)
Gunakan perintah ini untuk menyalin repositori ke komputer lokal Anda:

```bash
# Clone repositori via HTTPS
git clone https://github.com/IrsyadMajid/MachineLearning_FinalProject.git

# Masuk ke direktori proyek
cd MachineLearning_FinalProject
```

### 2. Git Pull (Mengambil Pembaruan Terbaru)
Jika sudah pernah melakukan *clone* dan ingin memperbarui kode lokal dengan versi terbaru dari GitHub:

```bash
# Pastikan berada pada branch main
git checkout main

# Tarik pembaruan terbaru dari remote repository
git pull origin main
```

> **Tips:** Jika Anda memiliki perubahan lokal yang belum di-*commit* dan ingin mengamankannya sebelum melakukan pull:
> ```bash
> git stash
> git pull origin main
> git stash pop
> ```

---

## Panduan Penggunaan Notebook

Jalankan notebook secara berurutan sesuai alur pipeline berikut:

1. **Preprocessing ([`Preprocessing_Maternal_Risk.ipynb`](Preprocessing_Maternal_Risk.ipynb))**  
   Memuat dataset mentah `Maternal Risk Data Set.csv`, melakukan audit kualitas data (anomali, missing values, duplikat), lalu menghasilkan dua file:
   - `Maternal_Risk_Modeling.csv` → **untuk pemodelan**; missing values sengaja dipertahankan.
   - `Maternal_Risk_Clean.csv` → sudah diimputasi, **hanya untuk EDA/visualisasi**.

2. **Pemodelan KNN ([`KNN_Maternal_Risk.ipynb`](KNN_Maternal_Risk.ipynb))**  
   Memuat `Maternal_Risk_Modeling.csv`, melakukan stratified split, lalu memakai `Pipeline` berisi `SimpleImputer` + `StandardScaler` yang **di-fit hanya pada data latih**, melatih K-Nearest Neighbors, mengevaluasi performa data uji, dan menyimulasikan prediksi pasien baru.

3. **Pemodelan Decision Tree ([`Decision_Tree_Maternal_Risk.ipynb`](Decision_Tree_Maternal_Risk.ipynb))**  
   Memuat `Maternal_Risk_Modeling.csv`, memakai `Pipeline` berisi `SimpleImputer` (tanpa scaling karena DT *scale-invariant*), melatih Decision Tree, mengevaluasi performa data uji, dan menyimulasikan prediksi pasien baru.

4. **Analisis Komparatif KNN vs Decision Tree ([`Comparison_Maternal_Risk.ipynb`](Comparison_Maternal_Risk.ipynb))**  
   Membandingkan performa KNN dan Decision Tree secara *head-to-head* pada pembagian data uji yang sama (tabel metrik evaluasi, *side-by-side Confusion Matrix*, *overlay* kurva ROC, 5-Fold Stratified Cross-Validation, *Hyperparameter Tuning* dengan `GridSearchCV`, serta perbandingan simulasi prediksi pasien baru). Seluruh varian model memakai pipeline anti-leakage yang sama.

> **Catatan anti-leakage:** imputasi tidak lagi dihitung dari seluruh dataset sebelum split. `SimpleImputer` (dan `StandardScaler` untuk KNN) berada di dalam `Pipeline` dan di-fit hanya pada data latih/fold CV, baik untuk baseline, CV, tuning, maupun simulasi.

*Dependencies:* `pandas`, `numpy`, `matplotlib`, `seaborn`, `scikit-learn`.

---

## Dataset Overview
- **Dataset Asli**: `Maternal Risk Data Set.csv`
- **Dataset Pemodelan**: `Maternal_Risk_Modeling.csv` (dipakai oleh ketiga notebook model; missing values masih ada)
- **Dataset EDA**: `Maternal_Risk_Clean.csv` (sudah diimputasi, bukan input training)
- **Jumlah Fitur**: 11 fitur prediktor + 1 kolom target (`Risk Level`)
- **Daftar Fitur / Atribut**:
  1. `Age` : Usia ibu hamil (tahun)
  2. `Systolic BP` : Tekanan darah sistolik (mmHg)
  3. `Diastolic` : Tekanan darah diastolik (mmHg)
  4. `BS` : Kadar gula darah / Blood Sugar (mmol/L)
  5. `Body Temp` : Suhu tubuh (°F)
  6. `BMI` : Indeks Massa Tubuh / Body Mass Index (kg/m²)
  7. `Previous Complications` : Riwayat komplikasi kehamilan sebelumnya (0 = Tidak, 1 = Ya)
  8. `Preexisting Diabetes` : Riwayat diabetes sebelum kehamilan (0 = Tidak, 1 = Ya)
  9. `Gestational Diabetes` : Riwayat diabetes gestasional saat hamil (0 = Tidak, 1 = Ya)
  10. `Mental Health` : Riwayat masalah kesehatan mental (0 = Tidak, 1 = Ya)
  11. `Heart Rate` : Detak jantung (bpm)
  12. `Risk Level` : Tingkat risiko kesehatan (`Low`, `High`) — *Target*

---

## Ringkasan Proses Data Cleaning

Proses audit dan pembersihan data dilakukan pada notebook [`Preprocessing_Maternal_Risk.ipynb`](Preprocessing_Maternal_Risk.ipynb) sebelum data digunakan pada tahapan pemodelan.

### 1. Temuan Audit Kualitas Data
Sebelum proses pembersihan, dilakukan audit kualitas data dengan ringkasan temuan sebagai berikut:
- **Total Baris Awal**: 1.205 baris
- **Missing Values Total**: 53 nilai kosong
  - `Risk Level` (Target): 18 baris
  - `BMI`: 18 baris
  - `Systolic BP`: 5 baris
  - `Diastolic`: 4 baris
  - `BS`: 2 baris
  - `Heart Rate`: 2 baris
  - `Previous Complications`: 2 baris
  - `Preexisting Diabetes`: 2 baris
- **Exact Duplicates**: 18 baris (1.49%)
- **Konflik Label**: 0 (tidak ditemukan kombinasi fitur identik dengan label berbeda)
- **Anomali Klinis**:
  - `Age > 100`: 1 baris (`Age = 325`, kesalahan input/typo fisiologis)
  - `BMI <= 5`: 1 baris (`BMI = 0.0`, mustahil secara biologis pada manusia hidup)

### 2. Langkah-Langkah Cleaning
1. **Pembersihan Target Missing & Anomali Medis**:
   - Menghapus 18 baris dengan `Risk Level == NaN` karena data tanpa label target tidak dapat digunakan untuk *supervised learning*.
   - Menghapus 1 baris anomali umur ekstrim `Age = 325`.
   - Mengonversi `BMI == 0.0` menjadi `NaN` agar diimputasi dengan nilai yang valid.
2. **Pembersihan Exact Duplicates**:
   - Menghapus 18 baris duplikat identik untuk mencegah bias dan *data leakage*.
3. **Penanganan Missing Values pada Fitur (Imputasi)**:
   - Untuk pemodelan, imputasi **tidak** dihitung dari seluruh dataset. Fitur numerik (`Systolic BP`, `Diastolic`, `BS`, `BMI`, `Heart Rate`) diimputasi dengan **Median**, dan fitur biner (`Previous Complications`, `Preexisting Diabetes`, dll.) dengan **Modus**, tetapi keduanya berada di dalam `Pipeline` dan di-fit hanya pada data latih/fold CV.
   - `Maternal_Risk_Clean.csv` tetap diimputasi penuh untuk keperluan EDA/visualisasi; file ini **tidak digunakan sebagai input training**.

### 3. Hasil Akhir Data Cleaning
| Metrik | Sebelum Cleaning | Setelah Cleaning |
| :--- | :---: | :---: |
| **Jumlah Baris** | 1.205 | **1.168** |
| **Jumlah Kolom** | 12 | **12** |
| **Missing Values (Total)** | 53 | **0** |
| **Exact Duplicates** | 18 | **0** |
| **Konflik Label Tersisa** | 0 | **0** |
| **Anomali Usia & BMI Tersisa** | 2 | **0** |
| **Persentase Data Dipertahankan** | 100% | **96.93%** |

### 4. Perbandingan Distribusi Target (`Risk Level`)
| Kelas Target | Sebelum Cleaning (1.187 baris berlabel) | Setelah Cleaning (1.168 baris) |
| :--- | :---: | :---: |
| **Low** | 713 (60.07%) | **695 (59.50%)** |
| **High** | 474 (39.93%) | **473 (40.50%)** |

Data yang telah bersih disimpan ke file **[`Maternal_Risk_Clean.csv`](Maternal_Risk_Clean.csv)** dan siap untuk tahap *Stratified Train-Test Split* serta eksperimen perbandingan model KNN dan Decision Tree.

---

## Hasil Pemodelan K-Nearest Neighbors (KNN)

Pemodelan dilakukan pada [`KNN_Maternal_Risk.ipynb`](KNN_Maternal_Risk.ipynb) dengan konfigurasi:

- Dataset: 1.168 baris, 11 fitur prediktor.
- Pembagian data: **Stratified Train-Test Split 80:20** → 934 baris latih dan 234 baris uji (`random_state=42`).
- Pra-pemrosesan: `SimpleImputer` (median/modus) + `StandardScaler` digabung dalam `Pipeline` dan di-*fit* hanya pada data latih, lalu diterapkan ke data uji.
- Model: `KNeighborsClassifier(n_neighbors=5)` dengan jarak Euclidean (*default*).

### 1. Metrik Evaluasi pada Data Uji

| Kelas | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **Low Risk** | 0.9716 | 0.9856 | 0.9786 | 139 |
| **High Risk** | 0.9785 | 0.9579 | 0.9681 | 95 |
| **Accuracy** | | | **0.9744** | 234 |
| **Macro Avg** | 0.9751 | 0.9718 | 0.9733 | 234 |
| **Weighted Avg** | 0.9744 | 0.9744 | 0.9743 | 234 |

- **ROC-AUC**: `0.9889`
- **Confusion Matrix**: True Negative = 137, False Positive = 2, False Negative = 4, True Positive = 91.

### 2. Interpretasi Singkat

- Model sangat baik dalam mengenali kedua kelas, dengan **recall High Risk 95.79%**.
- Hanya **4 pasien High Risk yang terlewat** (*False Negative*) dari 95 kasus aktual.
- Simulasi dua pasien baru menghasilkan prediksi **High Risk (100%)** untuk profil dengan tekanan darah, gula darah, BMI, dan riwayat komplikasi tinggi, serta **Low Risk (0%)** untuk profil normal.
- Kelemahan: KNN adalah *lazy learner* — seluruh data latih harus disimpan saat prediksi, dan probabilitas yang dihasilkan bersifat diskrit (kelipatan `1/k`).

---

## Hasil Pemodelan Decision Tree

Pemodelan dilakukan pada [`Decision_Tree_Maternal_Risk.ipynb`](Decision_Tree_Maternal_Risk.ipynb) dengan konfigurasi:

- Dataset dan pembagian data identik dengan eksperimen KNN (80:20, `stratify=y`, `random_state=42`) agar perbandingan adil.
- `SimpleImputer` (median/modus) berada di dalam `Pipeline` dan di-*fit* hanya pada data latih; tidak memerlukan standarisasi (*scale-invariant*).
- Model: `DecisionTreeClassifier(random_state=42)` dengan kriteria **Gini Impurity** tanpa batas kedalaman.
- Struktur akhir: **kedalaman 11**, **39 daun**.

### 1. Metrik Evaluasi pada Data Uji

| Kelas | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **Low Risk** | 0.9500 | 0.9568 | 0.9534 | 139 |
| **High Risk** | 0.9362 | 0.9263 | 0.9312 | 95 |
| **Accuracy** | | | **0.9444** | 234 |
| **Macro Avg** | 0.9431 | 0.9416 | 0.9423 | 234 |
| **Weighted Avg** | 0.9444 | 0.9444 | 0.9444 | 234 |

- **ROC-AUC**: `0.9416`
- **Confusion Matrix**: True Negative = 133, False Positive = 6, False Negative = 7, True Positive = 88.

### 2. Interpretasi Singkat

- Kinerja sedikit di bawah KNN, namun model tetap dapat diinterpretasi melalui aturan cabang dan *feature importance*.
- **7 pasien High Risk terlewat** (*False Negative*), lebih banyak dibanding KNN (4 kasus).
- Pohon tumbuh hingga kedalaman 11 tanpa pemangkasan → berisiko *overfitting*; hal ini kemudian diatasi pada notebook komparasi melalui tuning `max_depth`.
- Simulasi pasien baru menghasilkan **High Risk (100%)** untuk profil berisiko tinggi dan **Low Risk (0%)** untuk profil normal.
- Keunggulan utama: waktu inferensi sangat cepat dan struktur keputusan dapat divisualisasikan/dijelaskan ke tenaga medis.

---

## Analisis Komparatif KNN vs Decision Tree

Analisis lengkap ada pada [`Comparison_Maternal_Risk.ipynb`](Comparison_Maternal_Risk.ipynb), mencakup perbandingan metrik, *confusion matrix* berdampingan, kurva ROC, uji konsistensi 5-Fold CV, *GridSearchCV*, *feature importance*, dan simulasi pasien baru.

### 1. Perbandingan Baseline pada Data Uji

| Metrik | KNN (k=5) | Decision Tree | Selisih (KNN − DT) | Unggul |
| :--- | :---: | :---: | :---: | :---: |
| Accuracy | 0.9744 | 0.9444 | +0.0299 | KNN |
| Precision (High Risk) | 0.9785 | 0.9362 | +0.0423 | KNN |
| Recall (High Risk) | 0.9579 | 0.9263 | +0.0316 | KNN |
| F1-Score (High Risk) | 0.9681 | 0.9312 | +0.0369 | KNN |
| F1-Score (Macro) | 0.9733 | 0.9423 | +0.0310 | KNN |
| ROC-AUC | 0.9889 | 0.9416 | +0.0474 | KNN |

KNN mengungguli Decision Tree pada **seluruh metrik utama** saat konfigurasi baseline.

### 2. Uji Konsistensi — 5-Fold Stratified Cross-Validation

| Metrik | KNN (Mean ± Std) | Decision Tree (Mean ± Std) | Unggul |
| :--- | :---: | :---: | :---: |
| Accuracy | 0.9717 ± 0.0145 | 0.9683 ± 0.0084 | KNN |
| Precision (High Risk) | 0.9630 ± 0.0299 | 0.9621 ± 0.0100 | KNN |
| Recall (High Risk) | 0.9683 ± 0.0095 | 0.9598 ± 0.0246 | KNN |
| F1-Score (High Risk) | 0.9654 ± 0.0174 | 0.9607 ± 0.0110 | KNN |
| ROC-AUC | 0.9934 ± 0.0050 | 0.9669 ± 0.0108 | KNN |

Hasil CV menunjukkan keunggulan KNN tidak hanya terjadi pada satu pembagian data uji, meskipun selisih accuracy-nya kecil (±0.0034).

### 3. Hyperparameter Tuning (`GridSearchCV`, 5-Fold, F1 High Risk)

| Model | Parameter Terbaik | CV F1 High Risk |
| :--- | :--- | :---: |
| KNN | `metric='manhattan'`, `n_neighbors=5`, `weights='uniform'` | 0.9705 |
| Decision Tree | `criterion='gini'`, `max_depth=7`, `min_samples_leaf=1`, `min_samples_split=2` | 0.9574 |

- Decision Tree berhasil dipangkas dari **kedalaman 11 / 39 daun** menjadi **kedalaman 7 / 27 daun**.
- Dampak tuning pada data uji:

| Model | Accuracy | Precision (High) | Recall (High) | F1 (High) | F1 Macro | ROC-AUC | FN |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| KNN Baseline | 0.9744 | 0.9785 | 0.9579 | 0.9681 | 0.9733 | 0.9889 | 4 |
| KNN Tuned | 0.9744 | 0.9785 | 0.9579 | 0.9681 | 0.9733 | **0.9953** | 4 |
| DT Baseline | 0.9444 | 0.9362 | 0.9263 | 0.9312 | 0.9423 | 0.9416 | 7 |
| DT Tuned | **0.9573** | 0.9381 | 0.9579 | 0.9479 | 0.9558 | 0.9672 | **4** |

Tuning menutup jarak performa Decision Tree: recall High Risk naik dari 0.9263 ke 0.9579 dan *False Negative* turun dari 7 menjadi 4, sehingga setara dengan KNN dalam menjaring pasien berisiko tinggi.

### 4. Fitur Paling Berpengaruh (Decision Tree Tuned)

| Fitur | Importance |
| :--- | :---: |
| `BS` (gula darah) | 0.5036 |
| `Heart Rate` | 0.2193 |
| `Gestational Diabetes` | 0.0849 |
| `Preexisting Diabetes` | 0.0726 |
| `BMI` | 0.0529 |

Lima fitur tersebut menyumbang lebih dari 93% kepentingan model, selaras dengan logika klinis risiko kehamilan.

### 5. Perbandingan Efisiensi Komputasi

| Model | Train Time | Predict Time |
| :--- | :---: | :---: |
| KNN (k=5) | 65.385 ms | 28.436 ms |
| Decision Tree | 22.202 ms | 39.749 ms |

Angka di atas berasal dari satu kali pengukuran setelah kedua model memakai `Pipeline` (imputer di dalam model), sehingga sudah termasuk biaya transform imputasi/scaling. Secara konseptual KNN adalah *lazy learner* yang menghitung jarak ke seluruh data latih saat prediksi, sedangkan Decision Tree hanya menelusuri cabang pohon; dengan adanya pipeline, selisih waktu inferensi menjadi kecil dan dipengaruhi *overhead* transformer, sehingga sebaiknya tidak dijadikan satu-satunya dasar pemilihan model.

### 6. Simulasi Prediksi Pasien Baru

| Kasus Pasien | KNN (k=5) | KNN Tuned | DT Default | DT Tuned |
| :--- | :---: | :---: | :---: | :---: |
| Pasien 1 — indikasi risiko tinggi | High Risk (100%) | High Risk (100%) | High Risk (100%) | High Risk (100%) |
| Pasien 2 — kondisi normal | Low Risk (0%) | Low Risk (0%) | Low Risk (0%) | Low Risk (0.2%) |
| Pasien 3 — kasus *borderline* | High Risk (100%) | High Risk (100%) | High Risk (100%) | High Risk (100%) |

Keempat varian model konsisten pada kasus ekstrem maupun *borderline*; perbedaan hanya terlihat pada probabilitas kecil di pasien normal (DT Tuned: 0.2%).

### 7. Kesimpulan Akhir

1. **KNN (k=5) lebih unggul dalam akurasi dan ROC-AUC**, baik pada data uji tunggal maupun 5-Fold CV, dengan *False Negative* lebih rendah pada baseline.
2. **Decision Tree lebih interpretabel**; dengan tuning `max_depth=7`, kemampuan deteksi High Risk-nya setara dengan KNN (recall 0.9579, FN = 4). Keunggulan utamanya adalah transparansi aturan, bukan lagi kecepatan inferensi absolut setelah imputasi dimasukkan ke dalam pipeline.
3. **Rekomendasi**: gunakan **KNN** jika prioritas utama adalah kinerja klasifikasi dan sensitivitas; gunakan **Decision Tree Tuned** jika kebutuhan utama adalah transparansi aturan keputusan yang mudah dijelaskan ke tenaga kesehatan.
4. **Konsistensi metodologis**: seluruh eksperimen memakai `Maternal_Risk_Modeling.csv` dan pipeline anti-leakage; imputer/scaler di-fit hanya pada data latih atau fold CV. Metrik akurasi/AUC tidak berubah setelah perbaikan ini.
5. **Keterbatasan**: dataset ini memiliki pola ambang batas klinik yang sangat kuat (mis. `BS > 7.85` dan `Heart Rate > 80.5` hampir selalu berlabel *High*), sehingga skor sangat tinggi perlu diverifikasi ulang pada data klinis nyata sebelum digunakan untuk keputusan medis.
