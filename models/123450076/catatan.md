# Catatan Model 123450076 — Jalur Transfer Learning

Komparasi tim Sprint 2 memakai backbone beku, 25 epoch, pemilihan epoch berdasarkan macro-F1 validasi, koreksi label dari pemuat data, dan tujuh keluaran aktif. Tabel di bawah ini mengarsipkan eksperimen pengembangan yang memakai cakupan label dan pembagian berbeda. Lihat [komparasi tim](../../reports/hasil_komparasi.md) untuk angka pada protokol aktif.

## 1. Alasan Optimizer & Penyempurnaan Sprint 2

Arsitektur menggunakan **MobileNetV3-Small** pralatih ImageNet-1K (`1.076.519` parameter total: `927.008` pada *backbone* `features` dan `149.511` pada *classifier head*; median latensi CPU `17.12 ms` per sampel):

1. **AdamW + Discriminative Learning Rate + Cosine Annealing LR**: *Weight decay* terpisah ($10^{-3}$) menjaga stabilitas bobot tanpa mengganggu adaptasi gradien adaptif. Laju belajar *backbone* disetel lebih kecil ($3 \times 10^{-4}$) daripada kepala klasifikasi ($10^{-3}$) agar fitur pralatih tidak rusak (*catastrophic forgetting*).
2. **Pembekuan Statistik BatchNorm2d (`freeze_bn=True`)**: Temuan Sprint 1 menunjukkan performa TL tertinggal karena *BatchNorm2d* pada *backbone* diperbarui menggunakan *batch* kecil (`batch_size=16` pada $N=184$ jendela latih), sehingga *running mean/variance* bergeser liar. Dengan mengunci modul `BatchNorm2d` pada mode `.eval()` selama pelatihan, filter konvolusi tetap dapat beradaptasi ke spektrogram log-mel tanpa merusak normalisasi fitur pralatih.
3. **Pemilihan Epoch Terbaik & Kalibrasi Ambang Validasi**: Bobot terbaik dipilih berdasarkan *macro-F1* validasi tertinggi tiap *epoch* (bukan *epoch* terakhir saja), ditambah *Dropout* ($p=0.3$) pada kepala klasifikasi serta kalibrasi ambang per label.

## 2. Batas Data pada Protokol Tim

Pada protokol beku tim (`src/protokol/data.py`), `src/protokol/anotasi_aksi.json` masih kosong (`{}`), sehingga seluruh 4 kolom aksi bernilai `-1` (`val_n_buka_pintu = 0`, `val_n_tutup_pintu = 0`, `val_n_ketuk_meja = 0`, `val_n_letakkan_gelas = 0`). Dengan demikian, evaluasi resmi `results/123450076/metrics.json` pada `n_val = 209` jendela 1 detik (`data_hash = 4974a01ef218b520299f0a657d230eef`) hanya mengukur 3 label alat (`kipas`, `pompa`, `buzzer`). Untuk menjawab pertanyaan kasus terkait aksi (Ablasi 2 dan 3), evaluasi tambahan dilakukan langsung pada klip 4 detik dari arsip sesi tim tanpa mengubah `src/protokol/`.

## 3. Studi Ablasi (Seed = 1)

Seluruh studi ablasi dapat direproduksi lewat `python models/123450076/model.py` (dengan `PYTHONPATH=.`).

### Ablasi 1 — Strategi Transfer Learning (`src.protokol.data`, Jendela 1 s, 3 Label Alat, `n_val=209`)

| Varian | Strategi | Best Ep | Val Macro F1 (th=0.5) | Val Acc (th=0.5) | Val Macro F1 (Cal) | Val Acc (Cal) | F1 Kipas / Pompa / Buzzer (th=0.5) | Durasi (s) |
|---|---|---|---|---|---|---|---|---|
| `L0_sprint1` | Fine-tune penuh, BN `.train()`, ep akhir | 22 | 0.8111 | 0.7656 | 0.8344 | 0.8054 | 0.7372 / 0.7451 / 0.9510 | 50.3 |
| `L1_head_only` | Backbone & BN beku, latih kepala saja | 22 | 0.7741 | 0.7624 | 0.7897 | 0.7576 | 0.7826 / 0.6552 / 0.8846 | 22.8 |
| `L2_gradual_frozen_bn` | Warmup kepala 4 ep + unfreeze penuh, BN beku | 13 | 0.8950 | 0.8900 | 0.9024 | 0.8979 | 0.8638 / 0.8546 / 0.9665 | 51.3 |
| **`L3_full_frozen_bn` (Akhir)** | **Fine-tune penuh + BN beku + best epoch** | **17** | **0.9096** | **0.9075** | **0.9113** | **0.9091** | **0.9023 / 0.8756 / 0.9510** | **59.0** |

**Kesimpulan:** Kelemahan TL pada Sprint 1 bukan disebabkan ketidakcocokan model pralatih terhadap audio, melainkan pergeseran statistik *BatchNorm2d* pada *batch* kecil (`batch_size=16`), yang saat dibekukan (`L3_full_frozen_bn`) langsung meningkatkan *macro-F1* validasi dari `0.8344` menjadi `0.9113`.

### Ablasi 2 (Utama) — Sebelum vs Sesudah Koreksi Geser Label Aksi (`+2`) pada Klip 4 s (`n_tr=62`, `n_va=68`)

| Varian | Pasangan Audio–Label Aksi | Jumlah Klip (`tr / va`) | Akurasi Aksi (5 Kelas) | Macro-F1 Aksi | Pembanding Acak |
|---|---|---|---|---|---|
| `A0` | Tanpa geser (`audio k ← aksi k`) | 62 / 68 | 0.1912 | 0.1771 | 0.2000 |
| **`A1`** | **Geser +2 (`audio k ← aksi k−2`)** | **62 / 68** | **0.5441** | **0.5413** | **0.2000** |

**Kesimpulan:** Koreksi geser label aksi `+2` menaikkan akurasi pengenalan 5 aksi TL dari setara tebakan acak (`0.1912` vs `0.2000`) menjadi `0.5441` (`+0.3529`), konsisten dengan bukti uji lonjakan non-model di `reports/mutu-data.md` (`AUROC 0.416 → 0.828`).

### Ablasi 3 (Utama) — Semua Klip (`S0`) vs Subset Tanpa Alat Nyala (`S1`) pada Klip 4 s (Geser `+2`)

| Varian | Cakupan Data Latih & Validasi | Jumlah Klip (`tr / va`) | Akurasi Aksi (5 Kelas) | Macro-F1 Aksi |
|---|---|---|---|---|
| `S0` (Semua klip) | Latih semua klip, evaluasi semua klip | 62 / 68 | 0.5441 | 0.5413 |
| `S0` pada subset bersih | Latih semua klip, evaluasi hanya `kipas=pompa=buzzer=0` | 62 / 10 | 0.6000 | 0.5476 |
| `S1` (Subset tanpa alat) | Latih & evaluasi hanya `kipas=pompa=buzzer=0` | 8 / 10 | 0.4000 | 0.2933 |

**Kesimpulan:** Bising alat menurunkan performa pengenalan aksi (`0.6000` pada subset bersih vs `0.5441` pada seluruh klip), namun pelatihan khusus subset tanpa alat (`S1`, `n_tr=8`) gagal karena sampel latih terlalu sedikit.

## 4. Hasil Konfigurasi Akhir (3 Seed, Protokol Tim `data_hash = 4974a01ef218b520299f0a657d230eef`)

Dijalankan melalui `python models/123450076/run.py --seed <1|2|3>` tanpa `--final` (`n_val = 209`, `n_test = 0`):

| Seed | Val Macro F1 | Val Acc | F1 Kipas | F1 Pompa | F1 Buzzer | Durasi (s) | Perangkat |
|---|---|---|---|---|---|---|---|
| 1 | 0.9113 | 0.9091 | 0.9023 | 0.8756 | 0.9561 | 69.0 | cpu laptop |
| 2 | 0.9288 | 0.9282 | 0.9261 | 0.8651 | 0.9952 | 80.9 | cpu laptop |
| 3 | 0.9317 | 0.9330 | 0.9346 | 0.8700 | 0.9904 | 81.8 | cpu laptop |
| **Rerata ± Sb** | **0.9239 ± 0.0110** | **0.9234 ± 0.0127** | **0.9210 ± 0.0167** | **0.8702 ± 0.0052** | **0.9806 ± 0.0213** | **77.2 ± 7.1** | **cpu laptop** |
