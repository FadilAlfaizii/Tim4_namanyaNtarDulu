# Hasil komparasi (dibangkitkan run_all.py)

Skor validasi diringkas dari seed yang tersedia. Durasi, perangkat, dan metrik uji diambil dari run terakhir. Cakupan label dan F1 per kelas tercatat di `results/<nim>/metrics.json`.

| NIM | Model | seed | val_acc | val_macro_f1 | test_acc | parameter | latensi (ms) | durasi (s) | perangkat |
|---|---|---|---|---|---|---|---|---|---|
| baseline | mfcc_rf | 2026 | 0.9250 | 0.9236 | — | — | — | 0.5 | cpu |
| 123450044 | cnn | 1 | 0.9394 | 0.9423 | — | — | — | 16.0 | cpu laptop |
| 123450076 | tl | 1 | 0.8182 | 0.8408 | — | — | — | 23.1 | cpu laptop |
| 123450115 | trf | 1 | 0.9936 | 0.9935 | — | — | — | 6.9 | cpu laptop |
