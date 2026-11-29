# Catatan model 123450115

## Alasan optimizer

AdamW (Adaptive Moment Estimation dengan Weight decay) dipilih karena weight decay yang dapat diterapkan secara terpisah dari pembaruan adaptif.

## Regularisasi

Encoder Modul 9 diadaptasi dari token teks ke patch log-mel. Konfigurasi awal memakai
28 patch `16 × 14`, dan konfigurasi sementara terpilih memakai 56 patch `16 × 7`.
`Conv2d` dengan kernel dan stride yang sama memproyeksikan tiap patch tanpa tumpang tindih
ke 48 dimensi. Model memakai posisi yang dipelajari, dua blok encoder dengan empat head,
GELU, feed-forward 96 dimensi, mean pooling, dan tujuh logit independen. Konfigurasi utama
memiliki 46.471 parameter. BCE mengabaikan sel target `-1`. Prediksi kelas tanpa label
latih ditulis sebagai 0 dalam artefak biner, sementara evaluator tetap mengabaikan target
yang belum diketahui.

Weight decay 0,01 diterapkan melalui AdamW. Dropout 0,15 diterapkan di blok encoder. Semua run memakai batch 32 dan 24 epoch, dengan maksimal empat thread CPU. Ambang per kelas dipilih dengan F1 tertinggi dari kandidat 0,35–0,65 dalam langkah 0,05 pada validasi. Jika seri, pilih kandidat terdekat ke 0,5. Validasi yang sama dipakai untuk membandingkan konfigurasi, sehingga skor ini bersifat eksploratif.

## Pencarian hyperparameter (tabel)

Perbandingan satu faktor dengan seed 1. Semua run memakai hash data draf
`4974a01ef218b520299f0a657d230eef` dan 209 jendela validasi.

| Konfigurasi | Patch | Learning rate | Posisi | Macro-F1 val | Akurasi label val |
|---|---|---:|---|---:|---:|
| Acuan | 16 × 14 | 0,001 | Ya | 0,9788 | 0,9793 |
| Pencarian LR | 16 × 14 | 0,0003 | Ya | 0,9773 | 0,9777 |

LR 0,001 dipertahankan berdasarkan perbandingan seed 1 dengan patch 16 × 14.

## Ablation (>= 2)

Kedua ablation memakai seed dan data validasi yang sama seperti pencarian learning rate.

| Konfigurasi | Patch | Learning rate | Posisi | Macro-F1 val | Akurasi label val |
|---|---|---:|---|---:|---:|
| Acuan | 16 × 14 | 0,001 | Ya | 0,9788 | 0,9793 |
| Ablation posisi | 16 × 14 | 0,001 | Tidak | 0,9821 | 0,9825 |
| Ablation ukuran patch | 16 × 7 | 0,001 | Ya | 0,9935 | 0,9936 |

Penghapusan posisi sedikit menaikkan F1 pada satu seed. Patch 16 × 7 menaikkan macro-F1 pada ketiga seed terutama lewat kelas kipas. Patch lebih
pendek memberi lebih banyak token waktu dan menambah waktu latih. Posisi tetap digunakan
pada konfigurasi sementara untuk menguji hipotesis urutan waktu setelah anotasi aksi.

## Hasil 3 seed konfigurasi akhir

Konfigurasi sementara terpilih memakai patch 16 × 7, learning rate 0,001, dan posisi yang dipelajari. Hasil patch 16 × 14 disertakan sebagai acuan.

| Patch | Seed 1 | Seed 2 | Seed 3 | Macro-F1 val (rata-rata ± Deviasi sampel) |
|---|---:|---:|---:|---:|
| 16 × 14 | 0,9788 | 0,9918 | 0,9870 | 0,9859 ± 0,0066 |
| 16 × 7 | 0,9935 | 0,9936 | 0,9983 | 0,9951 ± 0,0028 |

Hasil memakai tiga label alat. Simpangan baku menggambarkan variasi antar-seed pada satu
split validasi. 

## Reproduksi

```bash
python models/123450115/run.py --seed 1
python models/123450115/run.py --seed 1 --patch 16 14
python models/123450115/run.py --seed 1 --patch 16 14 --lr 0.0003
python models/123450115/run.py --seed 1 --patch 16 14 --tanpa-posisi
python run_all.py --hanya 123450115 --seeds 1 2 3
```

Artefak tiap run: `results/123450115/eksperimen/`.
`results/123450115/metrics.json` dan `pred_val.npy` menghasilkan run konfigurasi. Durasi mencakup loop pelatihan, termasuk inisialisasi optimizer, dengan pemuatan fitur dan inferensi di luar pengukuran.
