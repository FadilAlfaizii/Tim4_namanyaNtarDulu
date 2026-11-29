# Hasil komparasi (dibangkitkan run_all.py)

Cakupan label dan F1 per kelas tercatat di `results/<nim>/metrics.json`.

| NIM | Model | seed | val_acc | val_macro_f1 | test_acc | durasi (s) | perangkat |
|---|---|---|---|---|---|---|---|
| baseline | mfcc_rf | 2026 | 0.9250 | 0.9236 | — | 0.6 | cpu |
| 123450044 | cnn | 1 | 0.9474 | 0.9494 | — | 21.5 | cpu laptop |
| 123450044 | cnn | 2 | 0.9490 | 0.9508 | — | 21.8 | cpu laptop |
| 123450044 | cnn | 3 | 0.9665 | 0.9670 | — | 20.9 | cpu laptop |
| 123450076 | tl | 1 | 0.8246 | 0.8438 | — | 34.3 | cpu laptop |
| 123450076 | tl | 2 | 0.8134 | 0.8266 | — | 34.3 | cpu laptop |
| 123450076 | tl | 3 | 0.8022 | 0.8218 | — | 35.4 | cpu laptop |
| 123450115 | trf | 1 | 0.9936 | 0.9935 | — | 10.5 | cpu laptop |
| 123450115 | trf | 2 | 0.9936 | 0.9936 | — | 11.2 | cpu laptop |
| 123450115 | trf | 3 | 0.9984 | 0.9983 | — | 10.5 | cpu laptop |
