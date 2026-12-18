# Kenapa Kami

Catatan ini mendokumentasikan latar belakang pemilihan proyek, alasan pemilihan dataset, serta pertimbangan teknis dan metodologis yang digunakan oleh Kelompok 10 dalam pengembangan proyek dan dashboard **[Analisis Emas & Makroekonomi]( https://lds-k10-lds.streamlit.app/)**.

---

## 1. Kenapa Kami Memilih Proyek Ini

1. **Peran Strategis Emas sebagai Aset *Safe Haven*:**
   Emas secara historis berfungsi sebagai aset lindung nilai (*hedging*) terhadap inflasi, pelemahan mata uang, dan ketidakpastian pasar keuangan global. Memahami faktor-faktor yang menggerakkan harga emas memberikan wawasan penting baik secara akademis maupun praktis.
2. **Keterkaitan Kuat dengan Indikator Makroekonomi:**
   Harga emas tidak bergerak secara terisolasi; pergerakannya sangat dipengaruhi oleh kondisi makroekonomi seperti tingkat suku bunga riil, nilai tukar dolar AS, inflasi, dan sentimen risiko pasar. Karakteristik multivariat ini menjadikan topik emas sangat ideal untuk dieksplorasi dengan pendekatan sains data.
3. **Kebutuhan Visualisasi yang Interaktif dan Mudah Dipahami:**
   Data deret waktu keuangan (*financial time series*) yang mentah sulit dibaca polanya secara langsung. Dengan membangun dashboard interaktif di **[ https://lds-k10-lds.streamlit.app/]( https://lds-k10-lds.streamlit.app/)**, tren historis dan hubungan antarvariabel selama ~10 tahun terakhir dapat dieksplorasi secara visual dan intuitif.

---

## 2. Kenapa Kami Menggunakan Data Ini

Proyek ini menggabungkan **lima dataset utama** dengan cakupan historis sekitar **10 tahun terakhir** (menyesuaikan ketersediaan observasi aktual) agar mampu menangkap berbagai rezim pasar—mulai dari periode suku bunga rendah, guncangan pandemi, lonjakan inflasi, hingga siklus pengetatan moneter terkini:

| No | Dataset | Kode / Ticker | Sumber | Frekuensi | Alasan Pemilihan |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | **Gold Futures** (Data Utama) | `GC=F` | Yahoo Finance (`yfinance`) | Harian | Menjadi acuan harga emas berjangka global dengan likuiditas tinggi serta menyediakan data `Open`, `High`, `Low`, `Close`, dan `Volume` untuk analisis tren dan volatilitas. |
| 2 | **US Dollar Index Broad** | `DTWEXBGS` | [FRED](https://fred.stlouisfed.org/series/DTWEXBGS) | Harian | Mengukur kekuatan dolar AS secara luas terhadap mata uang mitra dagang utama (*broad trade-weighted dollar index*, bukan DXY). Karena emas dihargakan dalam USD, penguatan/pelemahan dolar umumnya berdampak langsung terhadap harga emas. |
| 3 | **US Real Yield** | `DFII10` | [FRED](https://fred.stlouisfed.org/series/DFII10) | Harian | Merepresentasikan imbal hasil riil obligasi Treasury AS 10 tahun (*inflation-indexed*). Karena emas tidak memberikan bunga (*non-yielding*), *real yield* mencerminkan *opportunity cost* dalam memegang emas. |
| 4 | **VIX (CBOE Volatility Index)** | `VIXCLS` | [FRED](https://fred.stlouisfed.org/series/VIXCLS) | Harian | Mengukur ekspektasi volatilitas dan tingkat kecemasan pasar saham AS. Lonjakan VIX mencerminkan kondisi *risk-off* yang sering mendorong aliran modal ke aset aman seperti emas. |
| 5 | **Consumer Price Index (CPI)** | `CPIAUCSL` | [FRED](https://fred.stlouisfed.org/series/CPIAUCSL) | Bulanan | Indikator utama inflasi konsumen perkotaan AS yang menjadi pendorong fundamental jangka panjang permintaan emas sebagai penyimpan nilai (*store of value*). |

---

## 3. Kenapa Kami Lainnya (Pertimbangan Teknis & Kolaborasi)

* **Kenapa Memilih Sumber Data Terbuka (`yfinance` & FRED):**
  Kedua sumber bersifat publik, kredibel, dan terdokumentasi dengan baik sehingga analisis dapat direproduksi ulang (*reproducible*) dan diperbarui sewaktu-waktu tanpa kendala lisensi data berbayar.
* **Kenapa Memilih Rentang Waktu ~10 Tahun:**
  Periode 10 tahun cukup panjang untuk melihat siklus ekonomi dan korelasi jangka menengah–panjang, namun tetap relevan dengan dinamika pasar keuangan modern.
* **Kenapa Menggunakan Streamlit:**
  Streamlit memungkinkan tim membangun antarmuka dashboard analitik berbasis Python dengan cepat, ringan, dan langsung dapat diakses oleh siapa saja melalui tautan web ([ https://lds-k10-lds.streamlit.app/]( https://lds-k10-lds.streamlit.app/)).
* **Kenapa Menggunakan Git & GitHub:**
  Untuk menjaga keteraturan alur kerja kelompok (*version control*), memisahkan pekerjaan pada branch masing-masing, serta mendokumentasikan seluruh artefak proyek secara transparan.
