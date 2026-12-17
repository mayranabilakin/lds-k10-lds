# Log Progres AI

| Tanggal | Aktivitas | File | Status |
| :--- | :--- | :--- | :--- |
| 2026-12-18 | Modul ambil data otomatis (Yahoo Finance + FRED), gabung per tanggal, laporan kualitas data | `src/data.py` | Selesai, diuji |
| 2026-12-18 | Fitur + model prediksi return (Ridge, Random Forest, Gradient Boosting) dengan uji walk-forward | `src/modeling.py` | Selesai, diuji |
| 2026-12-18 | Aturan keputusan per profil (jangka panjang & trader) + backtest | `src/prescriptive.py` | Selesai, diuji |
| 2026-12-18 | Dashboard Streamlit 4 tab (deskriptif, diagnostik, prediktif, preskriptif) + tab kualitas data | `app.py`, `requirements.txt` | Selesai, diuji lokal |
| 2026-12-18 | Notebook cek kualitas data + dataset gabungan | `notebooks/01_data_dan_kualitas.ipynb` | Selesai, kode diuji |
| 2026-12-18 | Tahap 1 diulang: notebook mandiri 10 langkah (unduh, inspeksi, selaraskan CPI, gabung, isi kosong, cek kualitas, simpan) | `notebooks/02_tahap1_konsolidasi_pembersihan.ipynb` | Selesai, semua sel kode diuji |
| 2026-12-18 | Tahap 2 EDA: statistik deskriptif, tren 10 tahun, distribusi return, korelasi statis (Pearson+Spearman), rolling correlation 126 hari | `notebooks/03_tahap2_eda.ipynb` | Selesai, semua sel kode diuji |
| 2026-12-18 | Tahap 3 rezim: volatilitas (VIX rendah/sedang/tinggi), perubahan real yield 20 hari, korelasi per rezim & per tahun, tabel silang return 20 hari ke depan | `notebooks/04_tahap3_rezim.ipynb` | Selesai, semua sel kode diuji |
| 2026-12-18 | Pilih ulang algoritma prediktif: Ridge (utama) + Gradient Boosting/Logistic/baseline (pembanding); prediksi arah & volatilitas 20 hari, rentang ketidakpastian terkalibrasi, walk-forward | `notebooks/05_prediktif_algoritma.ipynb` | Selesai, semua sel kode diuji. `src/modeling.py` belum diperbarui |
| 2026-12-18 | Pilih ulang algoritma prediktif dengan walk-forward: arah 20 hari (Ridge, Gradient Boosting vs baseline), volatilitas 20 hari (EWMA, Ridge-HAR+VIX vs naif), rentang ketidakpastian 80% | `notebooks/05_prediktif_pilih_algoritma.ipynb` | Selesai, semua sel kode diuji; `src/modeling.py` & `app.py` belum disinkronkan |
| 2026-12-18 | Tahap 4: dashboard disinkronkan. Diagnostik pakai tanggal sama + rezim VIX/real yield + korelasi per tahun; prediktif jadi rentang risiko (EWMA); preskriptif tanpa market timing + ukuran posisi mengikuti volatilitas; perbaikan CPI di `src/data.py` (data kini mulai Feb 2016) | `app.py`, `src/analisis.py`, `src/risiko.py`, `src/prescriptive.py`, `src/data.py` | Selesai, diuji headless + dilihat di browser; angka cocok dengan notebook |

## Penjelasan singkat

- **Dashboard disinkronkan (Tahap 4):** semua tab memakai modul yang sama dengan notebook. Aturan preskriptif lama dibuang karena diuji tidak terbukti ('mahal' >10% di atas MA200 justru diikuti return 63 hari +5,4% vs +2,3% saat 'wajar'). Kini: cicilan rutin, dibagi 1/2/4 kali menurut kondisi risiko; trader memakai tren+RSI dan ukuran posisi dari ATR. Backtest: posisi mengikuti volatilitas menurunkan drawdown (-34% jadi -24%) dengan Sharpe 0,71 vs 0,63, return sedikit lebih rendah; sinyal tren+RSI tidak mengalahkan buy & hold.
- **Pilihan algoritma (diulang 2026-12-18):** arah/return 20 hari tidak bisa diprediksi (Ridge R² luar-sampel −0,25; Gradient Boosting −0,20 vs baseline), jadi tidak dijadikan sinyal. Risiko (volatilitas) bisa diprediksi: EWMA λ=0,94 terbaik (RMSE 7,41 vs naif 8,22), VIX tidak menambah akurasi. Output prediktif = rentang 80% return 20 hari yang melebar-menyempit mengikuti volatilitas.
- **Data otomatis:** dashboard mengunduh data terbaru dari Yahoo Finance (emas `GC=F`) dan FRED (dolar, real yield, VIX, CPI) setiap dibuka (cache 1 jam, tombol "Perbarui data sekarang"). Urutan cadangan: unduh langsung, cache lokal, lalu `data/sampel`.
- **Tanpa kebocoran data:** nilai FRED digeser 1 hari, CPI baru dipakai ±45 hari setelah bulan rujukannya, dan uji model memakai walk-forward dengan celah sebesar horizon prediksi.
- **Temuan model (jujur):** pada uji walk-forward, tidak ada model yang mengalahkan baseline "rata-rata historis" (horizon 5 hari maupun 63 hari). Harga emas sulit diprediksi. Dashboard menampilkan ini dan menjadikan rentang ketidakpastian sebagai bagian dari rekomendasi. Jika model tidak mengalahkan baseline, sinyal trader hanya memakai tren + RSI.
- **Keterbatasan:** `GC=F` adalah kontrak berjangka (bukan harga spot), harga dalam USD, dan rekomendasi bukan nasihat investasi.
