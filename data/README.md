# Data

| Berkas | Isi |
|---|---|
| `grids.csv` | ID scene, tanggal, provinsi, kelompok geografis, dan jumlah piksel 25 grid |
| `confirmation_points.csv` | 120 titik referensi 2019 |
| `masks/grid_XX.npz` | label dan mask 10 m untuk setiap grid |
| `processed/` | citra hasil unduhan, tidak disimpan di Git |

Isi `masks/grid_XX.npz`:

| Larik | Keterangan |
|---|---|
| `target` | 0 bukan sawit, 1 sawit, 255 diabaikan |
| `original_class` | kelas asal 1–15, 255 tidak diketahui |
| `observed` | piksel citra yang tersedia dan bebas awan |
| `transform`, `crs` | posisi grid |

Unduh citra dengan akun Google Earth Engine:

```bash
python scripts/download_data.py --project ID_PROYEK_GOOGLE_CLOUD
```

Label berasal dari Wafiq et al., *Open Land Use Reference Dataset for Palm Oil Landscapes in Indonesia*, [Zenodo 23874371](https://doi.org/10.5281/zenodo.23874371), CC BY-NC-SA 4.0. Label dipotong untuk Sumatra, diubah ke raster 10 m, dan dikelompokkan menjadi dua kelas. Titik referensi berasal dari [Descals et al. (2021)](https://doi.org/10.5194/essd-13-1211-2021).
