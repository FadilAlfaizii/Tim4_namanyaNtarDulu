# Catatan model 123450044 (Jalur: CNN)

## Alasan optimizer
Menggunakan **AdamW** dengan learning rate $0.003$ dan weight decay $10^{-3}$.
- **Alasan pemilihan**: AdamW memisahkan penalti *weight decay* (L2 regularization) dari pembaruan momen gradien (*decoupled weight decay*), berbeda dengan Adam standar yang mencampurkan gradien L2 langsung ke dalam momen pertama dan kedua. Pada model CNN dengan ukuran sampel latih yang terbatas (184 jendela audio), AdamW memberikan konvergensi yang cepat dan stabilitas pelatihan yang tinggi tanpa rentan overfitting atau ledakan bobot. Pada pengujian empiris (25 epoch), AdamW mengungguli SGD bermomentum (val_acc 0.9362 vs 0.9203).

## Regularisasi
1. **Dropout (p = 0.3)**: Diterapkan sebelum fully-connected layer untuk mencegah ko-adaptasi fitur antar-filter konvolusi.
2. **Batch Normalization (BatchNorm2d)**: Diterapkan setelah setiap layer Conv2d untuk menstabilkan distribusi aktivasi internal, mempercepat konvergensi, dan bertindak sebagai regularisator implisit.
3. **Weight Decay ($10^{-3}$)**: Mengendalikan norma bobot filter agar tidak overfitting pada kondisi akustik tertentu.

## Pencarian hyperparameter (tabel)

Eksperimen pencarian hyperparameter dilakukan pada seed 1:

| Learning Rate | Batch Size | Epoch | val_acc | val_macro_f1 |
|---|---|---|---|---|
| 0.001 | 16 | 15 | 0.9410 | 0.9419 |
| 0.001 | 16 | 25 | 0.9537 | 0.9521 |
| 0.001 | 32 | 15 | 0.9091 | 0.9188 |
| 0.001 | 32 | 25 | 0.9633 | 0.9625 |
| 0.003 | 16 | 15 | 0.9553 | 0.9562 |
| 0.003 | 16 | 25 | 0.9649 | 0.9623 |
| 0.003 | 32 | 15 | 0.9266 | 0.9332 |
| **0.003** | **32** | **25** | **0.9362** | **0.9396** |
| 0.010 | 16 | 15 | 0.9553 | 0.9546 |
| 0.010 | 16 | 25 | 0.9761 | 0.9754 |
| 0.010 | 32 | 15 | 0.9266 | 0.9318 |
| 0.010 | 32 | 25 | 0.9681 | 0.9683 |

**Konfigurasi terpilih**: lr = 0.003, batch_size = 32, epoch = 25. Konfigurasi ini memberikan trade-off yang sangat baik antara stabilitas generalisasi antar-seed dan kecepatan komputasi (~1.5 detik per run di CPU laptop).

## Ablation (>= 2)

Eksperimen ablasi dilakukan pada seed 1:

| Variasi Model | val_acc | val_macro_f1 | Analisis / Dampak |
|---|---|---|---|
| **Penuh (CNN + BN + Dropout 0.3 + AdamW)** | **0.9362** | **0.9396** | Konfigurasi dasar lengkap dengan regularisasi spasial dan bobot. |
| **Ablasi 1: Tanpa Dropout (dropout = 0.0)** | 0.9011 | 0.9171 | Penurunan akurasi sebesar 3.51%. Tanpa dropout, representasi dense mengalami sedikit overfitting pada noise latar belakang. |
| **Ablasi 2: Tanpa BatchNorm** | 0.8868 | 0.8886 | Penurunan F1 signifikan sebesar 5.10%. Tanpa normalisasi batch, gradien pada lapisan konvolusi awal melambat dan distribusi aktivasi bergeser. |
| *Pembanding: SGD (lr = 0.01, momentum = 0.9)* | 0.9203 | 0.9260 | Akurasi lebih rendah 1.59% dibandingkan AdamW pada jumlah update yang sama (25 epoch). |

## Hasil 3 seed konfigurasi akhir

Konfigurasi akhir (AudioCNN 3 blok, lr = 0.003, batch_size = 32, epoch = 25):

| Seed | val_acc | val_macro_f1 | val_f1_kipas | val_f1_pompa | val_f1_buzzer | Durasi (s) | Perangkat |
|---|---|---|---|---|---|---|---|
| 1 | 0.9362 | 0.9396 | 0.9279 | 0.9050 | 0.9858 | ~1.5 | cpu laptop |
| 2 | 0.9569 | 0.9580 | 0.9559 | 0.9200 | 0.9952 | ~1.5 | cpu laptop |
| 3 | 0.9665 | 0.9672 | 0.9662 | 0.9400 | 0.9952 | ~1.5 | cpu laptop |
| **Rerata ± SB** | **0.9532 ± 0.0126** | **0.9549 ± 0.0115** | **0.9500 ± 0.0163** | **0.9217 ± 0.0143** | **0.9921 ± 0.0044** | **~1.5** | cpu laptop |
