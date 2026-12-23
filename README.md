# Segmentasi Sawit Sumatra

Pemetaan kebun sawit dari citra Sentinel-2 dengan U-Net. Proyek ini membandingkan masukan empat band (10 m) dan sepuluh band pada lokasi, label, dan pembagian data yang sama.

[Coba aplikasi web](https://segmentasi-sawit-sumatra.netlify.app/) · [Metodologi](docs/methodology.md) · [Data](data/README.md)

![Citra Sentinel-2 grid 40 di Riau, label acuan, dan prediksi model empat dan sepuluh band](docs/images/example_prediction.png)

## Hasil

| Pengujian | Empat band | Sepuluh band |
|---|---:|---:|
| mIoU pada lokasi yang tidak dilatih, rerata ± SD tiga seed | 0,4745 ± 0,0376 | **0,5385 ± 0,0227** |
| Akurasi pada 120 titik referensi 2019 | 60,83% | **75,00%** |

- Pengujian lokasi mencakup 11 grid dalam 9 kelompok geografis. Sepuluh band lebih baik pada 6 kelompok dan lebih buruk pada 3 kelompok.
- Sekitar 77% kenaikan berasal dari satu dari tiga lipatan uji, jadi manfaatnya tidak merata antarlokasi.
- Bila jumlah band dipilih otomatis dari data validasi, mIoU menjadi 0,4892 ± 0,0455. Tebakan kelas terbanyak menghasilkan 0,3674.
- Data berasal dari 25 grid di lima provinsi. Angka di atas bukan akurasi untuk seluruh Sumatra.

## Struktur

```text
configs/     lipatan geografis, seed, dan hyperparameter
data/        daftar grid, titik konfirmasi, dan label; citra diunduh terpisah
docs/        metodologi
notebooks/   data, perbandingan band, dan konfirmasi
results/     tabel hasil
scripts/     unduh data, latih, evaluasi, prediksi, ekspor ONNX
src/oilpalm/ paket Python
tests/       pengujian Python
web/         aplikasi web dan model ONNX
```

## Instalasi

Perlu Python 3.11 atau lebih baru.

```bash
git clone https://github.com/LaboNapitupulu/Segmentasi_Sawit_Sumatra.git
cd Segmentasi_Sawit_Sumatra
python -m venv .venv
```

Aktifkan lingkungan dengan `.venv\Scripts\activate` di Windows atau `source .venv/bin/activate` di Linux dan macOS, lalu:

```bash
pip install -e .
```

## Prediksi citra sendiri

Model ONNX sudah tersedia di repositori, sehingga prediksi tidak memerlukan PyTorch atau GPU.

```bash
python scripts/predict.py web/public/examples/referensi.tif output/contoh
```

Perintah itu menulis `output/contoh_probability.tif` dan `output/contoh_classes.tif` (0 bukan sawit, 1 sawit, 255 tanpa data).

Citra masukan harus berupa GeoTIFF 10 m dalam proyeksi UTM, dengan urutan band B2, B3, B4, B5, B6, B7, B8, B8A, B11, B12. Tutup awan perlu dibuang lebih dulu. Untuk nilai digital Sentinel-2, tambahkan `--scale 0.0001`.

## Mengulang eksperimen

```bash
pip install -e ".[train,data,notebooks]"
earthengine authenticate
python scripts/download_data.py --project ID_PROYEK_GOOGLE_CLOUD
python scripts/train.py
python scripts/evaluate.py
```

`train.py` melatih 36 model dan dapat dilanjutkan bila terhenti. `evaluate.py` menghitung ulang semua tabel dan membandingkannya dengan `results/`. Pelatihan ulang pada perangkat lain dapat memberi angka yang sedikit berbeda.

## Aplikasi web

Aplikasi menjalankan model langsung di browser dengan WebAssembly; citra tidak diunggah ke server. Perlu Node.js 24.

```bash
cd web
npm ci
npm run build
python tools/serve.py
```

Untuk Netlify, gunakan `web` sebagai *base directory*.

## Pengujian

```bash
pip install -e ".[dev]"
pytest
cd web && npm test
```

## Kontributor

- Labo Napitupulu
- Givaro Ananta
- Eigi Artamevia

## Sumber data dan lisensi

| Data | Sumber |
|---|---|
| Label tutupan lahan | Wafiq et al., [Zenodo 23874371](https://doi.org/10.5281/zenodo.23874371), CC BY-NC-SA 4.0 |
| Citra Sentinel-2 | Copernicus, melalui [Google Earth Engine](https://developers.google.com/earth-engine/datasets/catalog/COPERNICUS_S2_SR_HARMONIZED) |
| Titik referensi 2019 | [Descals et al. (2021)](https://doi.org/10.5194/essd-13-1211-2021) |

Kode berlisensi [MIT](LICENSE). Lisensi ini tidak mencakup data: label, contoh citra, dan model turunannya mengikuti ketentuan nonkomersial dari sumber label. Rincian atribusi ada di [NOTICE](web/public/NOTICE.txt).
