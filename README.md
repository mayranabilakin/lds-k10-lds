# Dashboard Keputusan Harga Emas (Kelompok 10)

Proyek Lab Data Sains yang membantu membaca pergerakan harga emas dan mengambil keputusan berdasarkan data. Dashboard menjawab empat pertanyaan:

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

