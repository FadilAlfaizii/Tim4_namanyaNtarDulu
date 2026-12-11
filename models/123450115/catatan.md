# Catatan model 123450115

## Sprint 2 — Transformer kecil untuk aksi dan alat

Arsip sesi Sprint 1 dipakai kembali tanpa perekaman ulang. Protokol aktif memakai 184 jendela latih dan 209 jendela validasi, dengan log-mel `64 × 98` dan tujuh label biner. Jendela dipisahkan menurut ulangan. Konfigurasi akhir mempertahankan patch `16 × 7`, posisi yang dipelajari, 46.471 parameter, dropout 0,15, dan AdamW (`lr=0,001`, weight decay 0,01, 24 epoch, batch 32). Data uji tidak dievaluasi.

Sprint 1 hanya menilai alat, sehingga Sprint 2 menguji pemulihan aksi yang jarang. BCE masih mengabaikan target yang tidak diketahui. Bobot positif tiap aksi adalah akar rasio negatif terhadap positif, dihitung dari split latih saja. Tiga label alat tetap berbobot 1. Ambang per label dipilih pada validasi yang sama, sehingga skor menggambarkan validasi eksploratif.

### Ablasi dan penyempurnaan (seed 1)

| Varian | Jendela validasi | Macro-F1 aksi | Macro-F1 7 label | Akurasi label | Kesimpulan |
|---|---:|---:|---:|---:|---|
| A0, geser 0 | 209 | 0,2914 | 0,5874 | 0,7956 | Skor dengan label mentah lebih tinggi pada seed ini. |
| A1 / S0, geser +2, semua jendela | 209 | 0,2421 | 0,5561 | 0,7765 | Koreksi mengikuti audit lonjakan bunyi, dan peningkatan F1 aksi tidak terlihat pada perbandingan dengan label masing-masing. |
| S1, A1 dievaluasi saat semua alat mati | 27 | 0,1933 | — | — | Subset senyap tidak menunjukkan kenaikan F1 aksi pada seed ini. |
| A1, subset dengan alat aktif | 182 | 0,2473 | — | — | Perbedaan komposisi aksi membatasi interpretasi pengaruh bising. |
| A1, tanpa bobot positif aksi | 209 | 0,2190 | 0,5420 | 0,8305 | Pembobotan menaikkan F1 aksi sebesar 0,0231 dan menurunkan akurasi label sebesar 0,0540, sehingga F1 dipakai untuk memilih konfigurasi akhir. |

Untuk A0 dan A1, pemuat mengubah target aksi pada 145 dari 184 jendela latih dan 162 dari 209 jendela validasi. Target alat dan pembagian jendela identik. Geser `+2` ditetapkan dari audit lonjakan protokol sebelum eksperimen model. Nilai 0,20 dari panduan merujuk pada akurasi tebakan lima kelas, sedangkan tabel memakai macro-F1 empat label aksi biner.

S0 dan S1 memakai prediksi serta ambang yang sama dari model yang dilatih pada semua 184 jendela. S1 terdiri dari 27 jendela dari sembilan kondisi, dengan dukungan aksi buka, tutup, ketuk, dan gelas masing-masing 6, 9, 3, dan 6 jendela. Label aksi diwariskan dari kondisi ke tiga jendela tanpa cap waktu bunyi. Sampel senyap yang kecil dan perubahan komposisi aksi membatasi kesimpulan tentang efek bising dan pengenalan waktu kejadian.

Pada target validasi A1 yang sama, prediksi A0 yang tersimpan memperoleh F1 aksi 0,2167 dan A1 memperoleh 0,2421.

### Konfigurasi akhir (seed 1, 2, 3)

| Seed | Akurasi label | Macro-F1 7 label | Macro-F1 aksi | Waktu latih CPU (s) |
|---|---:|---:|---:|---:|
| 1 | 0,7765 | 0,5561 | 0,2421 | 12,625 |
| 2 | 0,7908 | 0,5646 | 0,2524 | 12,611 |
| 3 | 0,8086 | 0,5677 | 0,2508 | 12,886 |
| Rerata ± simpangan baku sampel | 0,7920 ± 0,0161 | 0,5628 ± 0,0060 | 0,2484 ± 0,0055 | 12,71 ± 0,15 |

`data_hash` untuk A1 dan konfigurasi akhir adalah `7306f92d5484f7aa0a224b85dc8d9fa2`, dihitung oleh protokol dari manifest dan konfigurasi split. A0 memiliki hash `282eeec7b90d0e6eeea609da8e106589`. Hasil per run tersimpan di [results/123450115/sprint2](../../results/123450115/sprint2), dan [metrics.json utama](../../results/123450115/metrics.json) berisi seed 3 konfigurasi akhir.

### Reproduksi Sprint 2

Jalankan blok PowerShell berikut sebagai satu perintah dari root repo dengan Python dan arsip dari `data/MANIFEST.json` tersedia. Metrik S1 otomatis dibuat dari prediksi A1.

```powershell
& {
    python -m pip install -r requirements.txt
    if ($LASTEXITCODE -ne 0) { throw 'Pemasangan dependensi gagal' }
    $geserLama = $env:PROTOKOL_GESER
    try {
        $env:PROTOKOL_GESER = '2'
        foreach ($seed in 1, 2, 3) {
            python models/123450115/run.py --seed $seed
            if ($LASTEXITCODE -ne 0) { throw "Konfigurasi akhir gagal pada seed $seed" }
        }
        python models/123450115/run.py --seed 1 --tanpa-bobot-aksi
        if ($LASTEXITCODE -ne 0) { throw 'Ablasi bobot aksi gagal' }
        $env:PROTOKOL_GESER = '0'
        python models/123450115/run.py --seed 1
        if ($LASTEXITCODE -ne 0) { throw 'Ablasi geser label gagal' }
    } finally {
        $env:PROTOKOL_GESER = $geserLama
    }
}
```

## Arsip Sprint 1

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
