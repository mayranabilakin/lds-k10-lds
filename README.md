# Dashboard Keputusan Harga Emas (Kelompok 10)

Proyek Lab. Data Sains yang membantu membaca pergerakan harga emas dan mengambil keputusan berdasarkan data. Dashboard menjawab empat pertanyaan:

1. **Deskriptif**: apa yang terjadi pada harga emas?
2. **Diagnostik**: mengapa harga bergerak, dan faktor makro apa yang berpengaruh?
3. **Prediktif**: apa yang mungkin terjadi ke depan?
4. **Preskriptif**: apa yang sebaiknya dilakukan oleh investor jangka panjang dan trader jangka pendek?

## Sumber Data

| Data | Kode | Sumber |
|---|---|---|
| Gold Futures (data utama) | `GC=F` | Yahoo Finance (`yfinance`) |
| US Dollar Index Broad | `DTWEXBGS` | FRED |
| US Real Yield 10 tahun | `DFII10` | FRED |
| VIX | `VIXCLS` | FRED |
| Consumer Price Index (CPI) | `CPIAUCSL` | FRED |

## Alat yang Dipakai

- **Google Colab** untuk mengolah data: pengambilan, penggabungan, pengecekan kualitas, dan eksplorasi.
- **Streamlit** untuk menampilkan dashboard.


## Struktur

- `app.py`: dashboard
- `src/data.py`: ambil dan gabung data, cek kualitas
- `src/analisis.py`: korelasi, rezim volatilitas & real yield (Tahap 2–3)
- `src/risiko.py`: uji arah, prakiraan volatilitas (EWMA), rentang ketidakpastian (prediktif)
- `src/prescriptive.py`: aturan keputusan dan backtest
- `src/modeling.py`: fitur teknikal (RSI, ATR) dan model lama (tidak lagi dipakai dashboard untuk prediksi)
- `notebooks/02_tahap1_konsolidasi_pembersihan.ipynb`: Tahap 1, gabung data & bersihkan
- `notebooks/03_tahap2_eda.ipynb`: Tahap 2, EDA (statistik, tren, distribusi, korelasi)
- `notebooks/04_tahap3_rezim.ipynb`: Tahap 3, rezim volatilitas & real yield
- `notebooks/05_prediktif_pilih_algoritma.ipynb`: pilihan algoritma prediktif dengan walk-forward
- `notebooks/01_data_dan_kualitas.ipynb`: notebook awal (versi lama dari Tahap 1)
- `data/sampel/`: data cadangan jika unduhan gagal
- `LOG-AI.md`: catatan progres

# Catatan Riset Awal: Analisis Harga Emas (`GC=F`) & Faktor Makroekonomi

Dokumen ini berisi catatan riset awal (*preliminary research*) untuk proyek analisis pergerakan harga emas berjangka dan indikator makroekonomi selama ~10 tahun terakhir, yang juga menjadi dasar pengembangan dashboard **[https://lds-k10-lds.streamlit.app/](https://lds-k10-lds.streamlit.app/)**.

---

## 1. Latar Belakang Riset

Harga emas global sering kali bergerak merespons perubahan kondisi makroekonomi dan sentimen risiko pasar. Sebagai aset yang tidak memberikan imbal hasil (*non-yielding asset*) namun berfungsi sebagai *safe haven* dan lindung nilai (*hedging*), harga emas berpotensi dipengaruhi oleh kekuatan dolar AS, tingkat suku bunga riil, ekspektasi inflasi, serta tingkat kepanikan atau volatilitas di pasar saham.

Riset awal ini bertujuan memetakan pertanyaan penelitian, karakteristik data, hipotesis hubungan antarvariabel, serta kebutuhan pra-pemrosesan data sebelum masuk ke tahap analisis eksploratif (*EDA*) dan pemodelan.

---

## 2. Rumusan Masalah (Pertanyaan Riset)

1. Bagaimana pola tren, siklus, dan volatilitas harga emas berjangka (`GC=F`) dalam kurun waktu ~10 tahun terakhir?
2. Bagaimana arah dan kekuatan hubungan antara harga emas dengan:
   * Kekuatan dolar AS (*Broad Trade-Weighted US Dollar Index* — `DTWEXBGS`),
   * Imbal hasil riil obligasi Treasury AS 10 tahun (`DFII10`),
   * Indeks volatilitas pasar saham (`VIXCLS`), dan
   * Inflasi konsumen AS (`CPIAUCSL`)?
3. Apakah hubungan antarvariabel tersebut konsisten sepanjang waktu, atau berubah pada rezim ekonomi tertentu (misalnya periode suku bunga rendah, guncangan pandemi 2020, lonjakan inflasi, dan periode pengetatan moneter)?

---

## 3. Ringkasan Dataset & Variabel

| Dataset | Kode / Ticker | Sumber | Frekuensi | Variabel Utama | Catatan Teknis |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Gold Futures | `GC=F` | Yahoo Finance (`yfinance`) | Harian | `Date`, `Open`, `High`, `Low`, `Close`, `Volume` | Data target/utama pergerakan harga emas global. |
| US Dollar Index Broad | `DTWEXBGS` | FRED | Harian | `observation_date`, `DTWEXBGS` | *Broad trade-weighted dollar index* (bukan DXY). |
| US Real Yield | `DFII10` | FRED | Harian | `observation_date`, `DFII10` | *10-Year Treasury Inflation-Indexed Security, Constant Maturity*. |
| CBOE Volatility Index | `VIXCLS` | FRED | Harian | `observation_date`, `VIXCLS` | Mengukur ekspektasi volatilitas pasar saham AS. |
| Consumer Price Index | `CPIAUCSL` | FRED | Bulanan | `observation_date`, `CPIAUCSL` | Indikator inflasi konsumen perkotaan AS (*All Urban Consumers*). |

---

## 4. Hipotesis Awal

Berdasarkan teori ekonomi dan mekanisme pasar keuangan, hipotesis awal yang akan diuji adalah:

1. **`DTWEXBGS` vs `GC=F` (Negatif):** Penguatan dolar AS secara luas cenderung menekan harga emas karena emas diperdagangkan dalam denominasi USD sehingga menjadi relatif lebih mahal bagi pemegang mata uang lain.
2. **`DFII10` vs `GC=F` (Negatif):** Kenaikan imbal hasil riil obligasi AS meningkatkan *opportunity cost* dalam memegang emas yang tidak memberikan bunga, sehingga cenderung menekan harga emas.
3. **`VIXCLS` vs `GC=F` (Positif pada Kondisi *Risk-Off*):** Lonjakan volatilitas pasar saham mencerminkan meningkatnya ketidakpastian, yang dapat mendorong investor mengalihkan dana ke aset aman (*safe haven*) seperti emas.
4. **`CPIAUCSL` vs `GC=F` (Positif Jangka Menengah–Panjang):** Kenaikan indeks harga konsumen mencerminkan tekanan inflasi yang mendorong permintaan emas sebagai penyimpan nilai (*store of value*).

---

## 5. Catatan Pra-pemrosesan Data (*Data Preparation*)

Sebelum dilakukan analisis statistik dan korelasi, terdapat beberapa kondisi data yang perlu ditangani:

1. **Perbedaan Frekuensi Data:**
   Empat dataset (`GC=F`, `DTWEXBGS`, `DFII10`, `VIXCLS`) berfrekuensi **harian**, sedangkan `CPIAUCSL` berfrekuensi **bulanan**. Perlu penyelarasan frekuensi—misalnya menggunakan *forward-fill* untuk analisis harian atau melakukan agregasi/resampling ke frekuensi bulanan (dan menghitung tingkat perubahan/YoY inflasi dari `CPIAUCSL`).
2. **Nilai Kosong (*Missing Values*) & Hari Libur:**
   Seri harian dari FRED (`DTWEXBGS`, `DFII10`, `VIXCLS`) mengandung baris dengan nilai kosong pada hari libur bank/pasar, dan pada `CPIAUCSL` terdapat observasi kosong (mis. `2025-10-01`). Diperlukan strategi pembersihan yang konsisten (seperti *inner join* tanggal perdagangan aktif atau *forward-fill* terbatas sesuai konteks variabel).
3. **Stasioneritas & Skala:**
   Karena harga emas dan indeks harga konsumen berupa level harga yang cenderung memiliki tren, analisis korelasi dan pemodelan perlu mempertimbangkan transformasi seperti *daily/monthly return* atau perubahan persentase (*percentage change*) agar terhindar dari *spurious correlation*.

---

## 6. Rencana Langkah Riset Selanjutnya

- [ ] **Tahap 1 — Konsolidasi & Pembersihan Data:** Menggabungkan kelima dataset berdasarkan tanggal, menangani nilai kosong, dan menyelaraskan frekuensi `CPIAUCSL`.
- [ ] **Tahap 2 — *Exploratory Data Analysis* (EDA):** Menghitung statistik deskriptif, memvisualisasikan tren historis ~10 tahun, menganalisis distribusi *return*, serta menghitung korelasi statis maupun *rolling correlation*.
- [ ] **Tahap 3 — Analisis Rezim & Pendalaman:** Membandingkan perilaku harga emas pada periode volatilitas tinggi vs rendah serta periode perubahan *real yield*.
- [ ] **Tahap 4 — Sinkronisasi Dashboard:** Memastikan temuan utama dan visualisasi riset tercermin dengan jelas pada dashboard.
