## Dataset yang Digunakan

Proyek ini menggunakan lima dataset utama yang mencakup periode historis sekitar **10 tahun terakhir** berdasarkan ketersediaan observasi aktual:

### 1. Gold Futures — Data Utama
* **Ticker:** `GC=F`
* **Sumber:** Yahoo Finance
* **Library:** `yfinance`
* **Frekuensi:** Harian
* **Variabel:** `Date`, `Open`, `High`, `Low`, `Close`, `Volume`

### 2. US Dollar Index Broad
* **Kode FRED:** `DTWEXBGS`
* **Sumber:** [Federal Reserve Economic Data (FRED)](https://fred.stlouisfed.org/series/DTWEXBGS)
* **Frekuensi:** Harian
* **Deskripsi:** *Trade Weighted U.S. Dollar Index: Broad*
* **Catatan:** Jangan menyebutnya sebagai DXY karena seri ini merupakan *broad trade-weighted dollar index*.

### 3. US Real Yield
* **Kode FRED:** `DFII10`
* **Sumber:** [Federal Reserve Economic Data (FRED)](https://fred.stlouisfed.org/series/DFII10)
* **Frekuensi:** Harian
* **Deskripsi:** *10-Year Treasury Inflation-Indexed Security, Constant Maturity*

### 4. VIX (CBOE Volatility Index)
* **Kode FRED:** `VIXCLS`
* **Sumber:** [Federal Reserve Economic Data (FRED)](https://fred.stlouisfed.org/series/VIXCLS)
* **Frekuensi:** Harian
* **Deskripsi:** *CBOE Volatility Index*

### 5. Consumer Price Index (CPI)
* **Kode FRED:** `CPIAUCSL`
* **Sumber:** [Federal Reserve Economic Data (FRED)](https://fred.stlouisfed.org/series/CPIAUCSL)
* **Frekuensi:** Bulanan
* **Deskripsi:** *Consumer Price Index for All Urban Consumers*
