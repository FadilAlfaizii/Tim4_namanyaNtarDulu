# Hasil komparasi (dibangkitkan run_all.py)

Dokumen ini memuat hasil komparasi antara model **Deep Learning** dengan model **Non-Deep Learning** (Baseline `mfcc_rf`) pada kasus klasifikasi multi-label peristiwa suara meja Tim 04.

| NIM | Model | seed | val_acc | val_macro_f1 | test_macro_f1 | durasi (s) | perangkat |
|---|---|---|---|---|---|---|---|
| baseline | mfcc_rf | 2026 | 0.9250 | 0.9236 | — | 0.6 | cpu |
| 123450044 | cnn | 1 | 0.9362 | 0.9396 | — | 38.4 | cpu laptop |
| 123450044 | cnn | 2 | 0.9569 | 0.9580 | — | 38.2 | cpu laptop |
| 123450044 | cnn | 3 | 0.9665 | 0.9672 | — | 37.6 | cpu laptop |
| 123450076 | tl | 1 | 0.8262 | 0.8423 | — | 68.6 | cpu laptop |
