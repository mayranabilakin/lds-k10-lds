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

Data diambil otomatis setiap dashboard dibuka, jadi tanggal terbaru ikut masuk. CPI berfrekuensi bulanan, sedangkan data lainnya harian.

## Alat yang Dipakai

- **Google Colab** untuk mengolah data: pengambilan, penggabungan, pengecekan kualitas, dan eksplorasi.
- **Streamlit** untuk menampilkan dashboard.


## Struktur

- `app.py`: dashboard
- `src/data.py`: ambil dan gabung data, cek kualitas
- `src/modeling.py`: fitur, model, walk-forward
- `src/prescriptive.py`: aturan keputusan dan backtest
- `notebooks/01_data_dan_kualitas.ipynb`: notebook data dan cek kualitas
- `data/sampel/`: data cadangan jika unduhan gagal
- `LOG-AI.md`: catatan progres

