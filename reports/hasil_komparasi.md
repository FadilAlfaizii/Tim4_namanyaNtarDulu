# Hasil komparasi (dibangkitkan run_all.py)

Hash protokol aktif `7306f92d5484f7aa0a224b85dc8d9fa2`. Skor validasi dan durasi memakai rerata ± simpangan baku sampel antar-seed. `val_acc` adalah akurasi per label yang diketahui. Durasi mengikuti cakupan pengukuran masing-masing runner. Perangkat, parameter, latensi, dan metrik uji (jika diizinkan) berasal dari seed terakhir. [Metrik per seed](../results/komparasi_sprint2.json).

| NIM | Model | seed | val_acc | val_macro_f1 | test_acc | parameter | latensi (ms) | durasi (s) | perangkat |
|---|---|---|---|---|---|---|---|---|---|
| baseline | MFCC dasar + RF | 1,2,3 | 0.8567 ± 0.0014 | 0.4490 ± 0.0070 | — | — | — | 1.4447 ± 0.0367 | cpu |
| non_dl | MFCC delta/maks + RF berbobot | 1,2,3 | 0.8369 ± 0.0075 | 0.5024 ± 0.0179 | — | — | — | 1.5987 ± 0.0607 | cpu |
| 123450044 | cnn | 1,2,3 | 0.8788 ± 0.0044 | 0.4506 ± 0.0064 | — | 25319 | 0.926 | 27.6033 ± 0.3576 | cpu laptop |
| 123450076 | tl | 1,2,3 | 0.7697 ± 0.0078 | 0.4336 ± 0.0101 | — | 1525031 | — | 20.1773 ± 0.3490 | cpu laptop |
| 123450115 | trf | 1,2,3 | 0.7920 ± 0.0161 | 0.5628 ± 0.0060 | — | 46471 | — | 12.7667 ± 0.4875 | cpu laptop |

## F1 per kelas

| NIM / metode | buka_pintu | tutup_pintu | ketuk_meja | letakkan_gelas | kipas | pompa | buzzer |
|---|---|---|---|---|---|---|---|
| baseline | 0.0278 ± 0.0481 | 0.0307 ± 0.0266 | 0.2352 ± 0.0181 | 0.0950 ± 0.0194 | 0.9112 ± 0.0115 | 0.8434 ± 0.0153 | 1.0000 ± 0.0000 |
| non_dl | 0.1115 ± 0.0187 | 0.0000 ± 0.0000 | 0.3731 ± 0.0421 | 0.2281 ± 0.0431 | 0.9328 ± 0.0182 | 0.8711 ± 0.0149 | 1.0000 ± 0.0000 |
| 123450044 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.2783 ± 0.0164 | 0.0000 ± 0.0000 | 0.9572 ± 0.0041 | 0.9185 ± 0.0251 | 1.0000 ± 0.0000 |
| 123450076 | 0.1972 ± 0.0314 | 0.0730 ± 0.0628 | 0.2844 ± 0.0673 | 0.1579 ± 0.0345 | 0.7681 ± 0.0234 | 0.6572 ± 0.0489 | 0.8976 ± 0.0059 |
| 123450115 | 0.1814 ± 0.0079 | 0.2149 ± 0.0855 | 0.4102 ± 0.0455 | 0.1873 ± 0.0553 | 0.9607 ± 0.0221 | 0.9851 ± 0.0050 | 1.0000 ± 0.0000 |
