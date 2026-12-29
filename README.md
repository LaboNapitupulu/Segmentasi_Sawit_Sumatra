# Segmentasi Sawit Sumatra

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![ONNX Runtime](https://img.shields.io/badge/ONNX_Runtime-005CED?style=for-the-badge&logo=onnx&logoColor=white)
![Google Earth Engine](https://img.shields.io/badge/Earth_Engine-4285F4?style=for-the-badge&logo=googleearth&logoColor=white)
![JavaScript](https://img.shields.io/badge/JavaScript-F7DF1E?style=for-the-badge&logo=javascript&logoColor=black)
![OpenLayers](https://img.shields.io/badge/OpenLayers-1F6B75?style=for-the-badge&logo=openlayers&logoColor=white)

Segmentasi Sawit Sumatra memetakan kebun sawit dari citra Sentinel-2 dengan U-Net. Proyek ini membandingkan masukan empat band (10 m) dan sepuluh band pada lokasi, label, dan pembagian data yang sama, lalu menyediakan model akhirnya sebagai aplikasi web.

*Proyek ini dibuat untuk tugas besar mata kuliah Proyek Sains Data.*

[Coba aplikasi web](https://segmentasi-sawit-sumatra.netlify.app/) · [Metodologi](docs/methodology.md) · [Data](data/README.md)

![Citra Sentinel-2 grid 40 di Riau, label acuan, dan prediksi model empat dan sepuluh band](docs/images/example_prediction.png)

## Fitur Utama

- **Perbandingan terkendali**: Kedua model memakai piksel, lipatan, jumlah epoch, dan seed yang sama. Yang berbeda hanya jumlah band masukan.
- **Uji pada lokasi baru**: Grid yang berdekatan dikelompokkan, sehingga lokasi uji tidak pernah ikut dilatih.
- **Prediksi tanpa GPU**: Model ONNX sudah tersedia di repositori dan berjalan tanpa PyTorch.
- **Aplikasi web lokal**: Model berjalan di browser dengan WebAssembly. Citra tidak diunggah ke server.
- **Keluaran GeoTIFF**: Peta kelas dan probabilitas mempertahankan proyeksi dan posisi citra asal.
- **Hasil dapat dihitung ulang**: Satu perintah menghitung semua tabel dari model tersimpan dan membandingkannya dengan `results/`.

## Hasil

| Pengujian | Empat band | Sepuluh band |
|---|---:|---:|
| mIoU pada lokasi yang tidak dilatih, rerata ± SD tiga seed | 0,4745 ± 0,0376 | **0,5385 ± 0,0227** |
| Akurasi pada 120 titik referensi 2019 | 60,83% | **75,00%** |

*Pengujian lokasi mencakup 11 grid dalam 9 kelompok geografis. Baca [Batasan Hasil](#batasan-hasil) sebelum memakai angka ini.*

## Arsitektur

```text
Label Wafiq et al.      Sentinel-2 (Google Earth Engine)
        |                              |
        |                              v
        |                  scripts/download_data.py
        |                              |
        +--------------+---------------+
                       |
                       v
               scripts/train.py
          (U-Net, 36 model, 3 seed)
                       |
          +------------+-------------+
          |                          |
          v                          v
 scripts/evaluate.py       scripts/export_onnx.py
          |                          |
          v                          v
      results/                  Model ONNX
                                     |
                        +------------+------------+
                        |                         |
                        v                         v
               scripts/predict.py        web/ (WebAssembly)
```

### Struktur Repositori

| Folder | Isi |
|---|---|
| `configs/` | Lipatan geografis, seed, dan hyperparameter |
| `data/` | Daftar grid, titik konfirmasi, dan label |
| `docs/` | Metodologi |
| `notebooks/` | Data, perbandingan band, dan konfirmasi |
| `results/` | Tabel hasil |
| `scripts/` | Perintah untuk mengunduh, melatih, mengevaluasi, dan memprediksi |
| `src/oilpalm/` | Paket Python |
| `tests/` | Pengujian Python |
| `web/` | Aplikasi web dan model ONNX |

## Kebutuhan Sistem

- **Python 3.11** atau lebih baru
- **Node.js 24**, hanya untuk aplikasi web
- **Akun Google Earth Engine**, hanya untuk mengunduh citra pelatihan
- **GPU NVIDIA**, disarankan untuk melatih ulang model

## Instalasi Lokal

1. **Klon repositori:**
   ```bash
   git clone https://github.com/LaboNapitupulu/Segmentasi_Sawit_Sumatra.git
   cd Segmentasi_Sawit_Sumatra
   ```

2. **Siapkan lingkungan:**
   ```bash
   python -m venv .venv

   # Windows
   .venv\Scripts\activate
   # macOS/Linux
   source .venv/bin/activate

   pip install -e .
   ```

3. **Coba prediksi pada citra contoh:**
   ```bash
   python scripts/predict.py web/public/examples/referensi.tif output/contoh
   ```
   Hasilnya adalah `output/contoh_probability.tif` dan `output/contoh_classes.tif`.

## Prediksi Citra Sendiri

Citra masukan harus memenuhi ketentuan berikut:

| Ketentuan | Nilai |
|---|---|
| Format | GeoTIFF, 10 m, proyeksi UTM |
| Urutan band | B2, B3, B4, B5, B6, B7, B8, B8A, B11, B12 |
| Nilai piksel | Reflektansi permukaan; untuk nilai digital Sentinel-2 tambahkan `--scale 0.0001` |
| Awan | Sudah dibuang dan ditandai sebagai NoData |

Pada peta kelas, 0 berarti bukan sawit, 1 berarti sawit, dan 255 berarti tanpa data.

## Mengulang Eksperimen

1. **Pasang dependensi pelatihan:**
   ```bash
   pip install -e ".[train,data,notebooks]"
   ```

2. **Unduh citra:**
   ```bash
   earthengine authenticate
   python scripts/download_data.py --project ID_PROYEK_GOOGLE_CLOUD
   ```

3. **Latih 36 model:**
   ```bash
   python scripts/train.py
   ```
   Pelatihan dapat dilanjutkan bila terhenti.

4. **Hitung ulang hasil:**
   ```bash
   python scripts/evaluate.py
   ```

*Pelatihan ulang pada perangkat lain dapat memberi angka yang sedikit berbeda.*

## Aplikasi Web

Jalankan secara lokal:

```bash
cd web
npm ci
npm run build
python tools/serve.py
```

**Deployment Netlify:** gunakan `web` sebagai *base directory*. Perintah build dan folder publikasi sudah diatur di `web/netlify.toml`.

## Referensi Skrip

| Skrip | Fungsi | Kebutuhan tambahan |
|---|---|---|
| `predict.py` | Memprediksi citra GeoTIFF | Tidak ada |
| `download_data.py` | Mengunduh citra Sentinel-2 | `data`, akun Earth Engine |
| `train.py` | Melatih semua model | `train`, citra hasil unduhan |
| `evaluate.py` | Menghitung ulang tabel hasil | `train`, model hasil pelatihan |
| `export_onnx.py` | Mengekspor model akhir ke ONNX | `train`, model hasil pelatihan |

## Pemeriksaan Kualitas

Jalankan sebelum push:

```bash
pip install -e ".[dev]"
black --check src scripts tests web/tools
pytest
cd web && npm test
```

## Batasan Hasil

- Data berasal dari 25 grid di lima provinsi. Hasilnya bukan akurasi untuk seluruh Sumatra.
- Sepuluh band lebih baik pada 6 kelompok lokasi dan lebih buruk pada 3 kelompok.
- Sekitar 77% kenaikan berasal dari satu dari tiga lipatan uji, jadi manfaatnya tidak merata antarlokasi.
- Bila jumlah band dipilih otomatis dari data validasi, mIoU menjadi 0,4892 ± 0,0455. Tebakan kelas terbanyak menghasilkan 0,3674.
- Titik referensi 2019 memakai definisi sawit yang berbeda dari label pelatihan.
- Luas sawit adalah hitungan piksel model, bukan luas kebun terverifikasi.

## Sumber Data

| Data | Sumber |
|---|---|
| Label tutupan lahan | Wafiq et al., [Zenodo 23874371](https://doi.org/10.5281/zenodo.23874371), CC BY-NC-SA 4.0 |
| Citra Sentinel-2 | Copernicus, melalui [Google Earth Engine](https://developers.google.com/earth-engine/datasets/catalog/COPERNICUS_S2_SR_HARMONIZED) |
| Titik referensi 2019 | [Descals et al. (2021)](https://doi.org/10.5194/essd-13-1211-2021) |

## Kontributor

Tim penyusun tugas besar mata kuliah Proyek Sains Data:

- Labo Napitupulu
- Givaro Ananta
- Eigi Artamevia

## Lisensi

Kode berlisensi [MIT](LICENSE). Lisensi ini tidak mencakup data: label, contoh citra, dan model turunannya mengikuti ketentuan nonkomersial dari sumber label. Rincian atribusi ada di [NOTICE](web/public/NOTICE.txt).
