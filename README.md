# Deteksi Anomali Aliran Daya & Susut Non-Teknis pada Sistem Metering Transmisi

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/elzebrejv87/adkp-metering-anomaly-detection/blob/main/Metering_Anomaly_Detection.ipynb)
[![Open Dashboard](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://metering-anomaly-detection.streamlit.app)

- **Penyusun:** Farid Azhar (NPM: 2506564121)
- **Program Studi:** Manajemen Keselamatan Proses — S2 Teknik Kimia, Universitas Indonesia
- **Mata Kuliah:** Analisa Data dan Keselamatan Proses (ADKP)

---

## 1. Latar Belakang & Tujuan Proyek

Pada sistem penyaluran tenaga listrik tegangan tinggi (150 kV), akurasi pencatatan energi transaksi (`kWh` dan `kVARh` ekspor-impor) sangat krusial untuk menekan angka **susut energi (*transmission losses*)** sekaligus menjaga keandalan keselamatan peralatan Gardu Induk. Penyimpangan profil beban antar fasa maupun selisih antara *Main Meter* dan *Check Meter* dapat bersumber dari dua kondisi berbeda:

1. **Anomali Metering / Susut Non-Teknis:** Degradasi akurasi *Current Transformer* (CT) / *Potential Transformer* (PT), pergeseran polaritas/sudut fasa, atau longgarnya terminasi rangkaian sekunder meter.
2. **Anomali Keselamatan Proses (*Process Safety*):** Indikasi awal pemanasan lokal (*hot-spot*) akibat resistansi kontak tinggi maupun gejala awal kegagalan isolasi (*incipient insulation fault*) yang berpotensi memicu *internal arcing* dan kebakaran peralatan.

Proyek ini membangun model *unsupervised machine learning* berbasis algoritma **Isolation Forest** untuk mendeteksi anomali aliran daya secara otomatis serta memisahkan rekomendasi tindak lanjut antara audit metering dan inspeksi keselamatan peralatan.

---

## 2. Data & Rekayasa Fitur (*Feature Engineering*)

- **Dataset:** `metering_transmission_data.csv` (2.880 baris × interval 15-menit selama 30 hari pada bay transmisi 150 kV, data sintetik berbasis fisika kelistrikan).
- **Fitur Utama yang Diekstrak:**
  - `Current_Unbalance_Pct`: Persentase deviasi maksimum arus fasa $R, S, T$ terhadap arus rata-rata.
  - `Energy_Delta_Pct`: Selisih persentase energi aktif antara *Main Meter* dan *Check Meter*.
  - `QP_Ratio`: Rasio daya reaktif terhadap daya aktif ($\text{kVARh} / \text{kWh}$).

---

## 3. Formulasi Matematis & Metode

### A. Ketidakseimbangan Arus Antar Fasa (*Current Unbalance*)
Digunakan sebagai indikator awal anomali pembebanan fasa maupun potensi *hot-spot* / gangguan isolasi:

$$\text{Current Unbalance (\%)} = \frac{\max\left(\vert{}I_R - I_{\text{avg}}\vert{}, \vert{}I_S - I_{\text{avg}}\vert{}, \vert{}I_T - I_{\text{avg}}\vert{}\right)}{I_{\text{avg}}} \times 100\%$$

dengan $I_{\text{avg}} = \frac{I_R + I_S + I_T}{3}$.

### B. Selisih Neraca Energi (*Main vs Check Meter Delta*)
Digunakan untuk memantau deviasi kelas akurasi sistem metering transaksi (mengacu batas toleransi kelas akurasi 0,2S / 0,5S sesuai IEC 62053-22):

$$\text{Energy Delta (\%)} = \frac{\text{kWh}_{\text{Main}} - \text{kWh}_{\text{Check}}}{\text{kWh}_{\text{Check}}} \times 100\%$$

### C. Rasio Daya Reaktif terhadap Daya Aktif ($Q/P$)

$$\text{Q/P Ratio} = \frac{\text{kVARh}_{\text{Main}}}{\text{kWh}_{\text{Main}}}$$

### D. Algoritma *Isolation Forest*
*Isolation Forest* mengisolasi titik data anomali dengan membentuk pohon keputusan acak (*Isolation Trees*). Titik anomali memiliki karakteristik jauh dari distribusi operasi normal sehingga membutuhkan jumlah partisi (panjang lintasan pohon $h(x)$) yang jauh lebih pendek. Skor anomali dihitung melalui:

$$s(x, n) = 2^{-\frac{E(h(x))}{c(n)}}$$

dengan $E(h(x))$ adalah rata-rata panjang lintasan titik $x$ di seluruh pohon, dan $c(n)$ adalah faktor normalisasi rata-rata panjang lintasan pada *Binary Search Tree* ($c(n) = 2H(n-1) - \frac{2(n-1)}{n}$). Nilai $s(x, n)$ yang mendekati $1$ mengindikasikan anomali kuat.

---

## 4. Hasil Deteksi, Visualisasi & Logika Diagnostik

### A. Visualisasi Deteksi Anomali Aliran Daya & Skor Isolation Forest
![Deteksi Anomali Aliran Daya](Images/anomali_aliran_daya.png)

![Distribusi Skor Isolation Forest](Images/distribusi_skor_isoforest.png)

### B. Klasifikasi Diagnostik & Rekomendasi Tindak Lanjut
Model tidak hanya menandai titik anomali (`anomaly = -1`), tetapi juga mengklasifikasikan akar masalah berdasarkan kombinasi fitur fisika:

| Pola Anomali Terdeteksi | Indikasi Teknis Utama | Rekomendasi Tindak Lanjut Lapangan |
| :--- | :--- | :--- |
| **`Energy_Delta_Pct` tinggi** ($> \pm 0{,}5\%$) dengan arus fasa seimbang | Pergeseran rasio/polaritas CT-PT atau deviasi kalibrasi meter | **Audit Metering & Susut Non-Teknis:** Verifikasi *wiring* sekunder, uji beban CT/PT, dan komparasi log kejadian meter. |
| **`Current_Unbalance_Pct` tinggi** ($> 10\%$) atau lonjakan `QP_Ratio` | Pemanasan lokal (*hot-spot*) terminasi atau gejala awal degradasi isolasi | **Inspeksi Process Safety:** Pemindaian termografi inframerah (*thermovision*) klem/bushing dan pengujian DGA (*Dissolved Gas Analysis*). |
| **Kombinasi keduanya** | Gangguan rangkaian tegangan/arus fasa tunggal (putus *fuse* PT / hubung singkat parsial) | **Prioritas Kritis:** Pemeriksaan fisik segera pada panel marshalling kiosk dan proteksi bay. |

---

## 5. Struktur Repository

```
├── Metering_Anomaly_Detection.ipynb      # Notebook utama (pra-pemrosesan, Isolation Forest & diagnostik)
├── metering_transmission_data.csv        # Dataset load profile 15-menit selama 30 hari (2.880 baris)
├── Images/                               # Folder grafik hasil analisis untuk dokumentasi README
│   ├── anomali_aliran_daya.png
│   └── distribusi_skor_isoforest.png
├── app.py                                # Aplikasi dashboard interaktif Streamlit
├── requirements.txt                      # Daftar dependensi pustaka Python
└── README.md                             # Dokumentasi teknis model dan panduan eksekusi
```
---

## 6. Cara Menjalankan Kode di Google Colab

1. Klik tombol biru **Open in Colab** di bagian paling atas halaman ini
2. Pilih Runtime → Run all untuk mengeksekusi seluruh tahapan pelatihan model dan visualisasi deteksi anomali.

---

## 7. Keterbatasan Analisis
Dataset yang digunakan merupakan data simulasi berbasis fisika kelistrikan untuk menjaga kerahasiaan data transaksi operasional, sehingga ambang batas kontaminasi (contamination rate) perlu dikalibrasi ulang saat diterapkan pada data SCADA/AMR aktual.

Pemisahan antara anomali metering dan Process Safety berbasis aturan (rule-based post-processing) memerlukan konfirmasi hasil uji lapangan (termografi/DGA/uji akurasi) sebagai umpan balik pembaruan model.

---

## 8. Referensi
1. Liu, F. T., Ting, K. M., & Zhou, Z. H. (2008). Isolation Forest. 2008 Eighth IEEE International Conference on Data Mining, 413–422.
2. IEC 62053-22:2020. Electricity metering equipment — Particular requirements — Part 22: Static meters for AC active energy (classes 0,1S, 0,2S and 0,5S).
3. Peraturan Menteri ESDM No. 20 Tahun 2020. Aturan Jaringan Sistem Tenaga Listrik (Grid Code).
4. Center for Chemical Process Safety (CCPS). Guidelines for Asset Integrity Management.

---
