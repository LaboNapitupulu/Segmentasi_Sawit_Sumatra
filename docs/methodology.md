# Metodologi

## Pertanyaan

Apakah enam band tambahan Sentinel-2 (tepi merah, inframerah dekat sempit, dan inframerah gelombang pendek) memperbaiki segmentasi sawit dibandingkan empat band 10 m?

## Data

- **Grid:** 25 grid berukuran 600 × 600 piksel (6 × 6 km) di Riau, Jambi, Sumatera Barat, Sumatera Selatan, dan Bengkulu.
- **Label:** kelas 1 dan 2 dari Wafiq et al. menjadi sawit; kelas 3 sampai 15 menjadi bukan sawit. Piksel tanpa label atau dengan label yang bertentangan bernilai 255 dan diabaikan.
- **Citra:** satu scene Sentinel-2 Surface Reflectance per grid, dipilih dekat dengan tanggal label. Piksel berawan dibuang dengan Cloud Score+ (`cs_cdf` minimal 0,6).
- **Resolusi:** band 20 m diresample bilinear ke 10 m. Resampling tidak menambah detail spasial.

Kedua masukan memakai piksel berlabel yang sama. Piksel yang tidak lengkap pada salah satu band dikeluarkan dari keduanya.

## Pembagian data

Grid yang berdekatan digabung menjadi 17 kelompok geografis. Satu kelompok tidak pernah muncul di data latih dan data uji sekaligus.

- **Tiga lipatan luar** mengukur kinerja pada lokasi yang tidak dilatih.
- **Dua lipatan dalam** pada setiap lipatan luar menentukan jumlah epoch dan pilihan jumlah band.

Pengujian utama memakai 11 grid dalam 9 kelompok yang memenuhi syarat evaluasi. Grid lain tetap dipakai untuk pelatihan.

## Model dan pelatihan

| Komponen | Nilai |
|---|---|
| Arsitektur | U-Net empat tingkat, 16 kanal awal |
| Patch | 128 × 128 piksel, tanpa tumpang tindih |
| Augmentasi | rotasi kelipatan 90° dan pembalikan horizontal |
| Fungsi rugi | 0,5 BCE berbobot kelas + 0,5 Dice dua kelas |
| Pengoptimal | AdamW, laju belajar 0,001, *weight decay* 0,0001 |
| Ukuran batch | 8 |
| Epoch | maksimal 60, berhenti setelah 10 epoch tanpa perbaikan |
| Seed | 42, 123, 2026 |
| Ambang kelas | 0,5 |

Normalisasi dihitung dari data latih setiap lipatan. Pada seed yang sama, kedua model memulai dengan bobot identik kecuali pada konvolusi pertama. Keduanya juga dilatih dengan jumlah epoch yang sama, yaitu median epoch terbaik dari lipatan dalam: 14, 9, dan 10.

Total ada 36 model: 12 untuk lipatan dalam, 18 untuk lipatan luar, dan 6 dilatih ulang pada seluruh data.

## Evaluasi

mIoU dihitung per kelompok geografis, dirata-ratakan pada sembilan kelompok, lalu dirangkum sebagai rerata dan simpangan baku tiga seed. Cara ini mencegah kelompok besar mendominasi hasil.

| Kondisi | mIoU |
|---|---:|
| Empat band | 0,4745 ± 0,0376 |
| Sepuluh band | 0,5385 ± 0,0227 |
| Jumlah band dipilih pada lipatan dalam | 0,4892 ± 0,0455 |
| Selalu menebak kelas terbanyak | 0,3674 |

Selisih sepuluh dan empat band adalah 0,0640. Rentang persentil 95% dari bootstrap sembilan kelompok adalah 0,0137 sampai 0,1178.

Model akhir merupakan ensemble tiga seed yang dilatih ulang pada seluruh data. Model itu diuji sekali pada 120 titik publik tahun 2019 dan benar pada 90 titik.

## Batasan

- Sampel tidak acak dan hanya mencakup lima provinsi, sehingga hasil tidak mewakili seluruh Sumatra.
- Sembilan kelompok uji terlalu sedikit untuk rentang ketidakpastian yang presisi. Tiga kelompok justru memburuk dengan sepuluh band.
- Grid uji pernah dipakai pada percobaan pendahuluan, jadi pengujian ini bukan uji buta sepenuhnya.
- Titik 2019 memakai definisi sawit bertajuk tertutup, berbeda dari label pelatihan, dan jumlah kelasnya diseimbangkan.
- Hasil di aplikasi web berasal dari model akhir. Skor per daerah berasal dari model lipatan luar yang tidak dilatih di daerah itu.
- Probabilitas belum dikalibrasi. Luas sawit adalah hitungan piksel, bukan luas kebun terverifikasi.
