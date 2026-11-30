# Analisis kesalahan (validasi, seed 1)

Validasi = ulangan [6], 36 klip. Satu klip = 2.8 poin akurasi, jadi selisih kecil antarmodel belum bermakna.

## F1 per kelas

| Kelas | baseline starter | AE | CNN | TL | Transformer | non-DL |
|---|---|---|---|---|---|---|
| diam | 0.47 | 0.64 | 0.64 | 0.61 | 0.67 | 0.67 |
| buka pintu kotak | 0.00 | 0.33 | 0.18 | 0.57 | 0.25 | 0.13 |
| tutup pintu kotak | 0.00 | 0.31 | 0.38 | 0.22 | 0.43 | 0.14 |
| ketuk meja 3 kali | 0.00 | 0.71 | 0.55 | 0.46 | 0.60 | 0.44 |
| letakkan gelas | 0.00 | 0.55 | 0.33 | 0.20 | 0.50 | 0.31 |
| kipas | 0.00 | 0.65 | 0.92 | 0.20 | 0.97 | 1.00 |
| pompa | 0.00 | 0.62 | 0.97 | 0.68 | 0.97 | 0.97 |
| buzzer | 0.00 | 1.00 | 1.00 | 0.88 | 1.00 | 1.00 |
| **rerata** | **0.06** | **0.60** | **0.62** | **0.48** | **0.67** | **0.58** |
| akurasi aksi | 0.31 | 0.53 | 0.44 | 0.47 | 0.53 | 0.36 |
| akurasi kipas | 0.50 | 0.69 | 0.92 | 0.56 | 0.97 | 1.00 |
| akurasi pompa | 0.50 | 0.67 | 0.97 | 0.56 | 0.97 | 0.97 |
| akurasi buzzer | 0.50 | 1.00 | 1.00 | 0.89 | 1.00 | 1.00 |
| semua label benar | 0.00 | 0.25 | 0.44 | 0.14 | 0.50 | 0.36 |

### baseline starter: matriks kebingungan aksi

| benar \ tebakan | diam | buka | tutup | ketuk | gelas |
|---|---|---|---|---|---|
| diam | 11 | 0 | 0 | 0 | 0 |
| buka | 5 | 0 | 0 | 0 | 0 |
| tutup | 8 | 0 | 0 | 0 | 0 |
| ketuk | 6 | 0 | 0 | 0 | 0 |
| gelas | 6 | 0 | 0 | 0 | 0 |

### AE: matriks kebingungan aksi

| benar \ tebakan | diam | buka | tutup | ketuk | gelas |
|---|---|---|---|---|---|
| diam | 7 | 1 | 2 | 0 | 1 |
| buka | 1 | 2 | 1 | 0 | 1 |
| tutup | 2 | 2 | 2 | 2 | 0 |
| ketuk | 1 | 0 | 0 | 5 | 0 |
| gelas | 0 | 2 | 0 | 1 | 3 |

### CNN: matriks kebingungan aksi

| benar \ tebakan | diam | buka | tutup | ketuk | gelas |
|---|---|---|---|---|---|
| diam | 7 | 2 | 2 | 0 | 0 |
| buka | 1 | 1 | 2 | 0 | 1 |
| tutup | 1 | 2 | 3 | 1 | 1 |
| ketuk | 1 | 0 | 0 | 3 | 2 |
| gelas | 1 | 1 | 1 | 1 | 2 |

### TL: matriks kebingungan aksi

| benar \ tebakan | diam | buka | tutup | ketuk | gelas |
|---|---|---|---|---|---|
| diam | 10 | 0 | 0 | 1 | 0 |
| buka | 2 | 2 | 0 | 0 | 1 |
| tutup | 5 | 0 | 1 | 1 | 1 |
| ketuk | 2 | 0 | 0 | 3 | 1 |
| gelas | 3 | 0 | 0 | 2 | 1 |

### Transformer: matriks kebingungan aksi

| benar \ tebakan | diam | buka | tutup | ketuk | gelas |
|---|---|---|---|---|---|
| diam | 8 | 1 | 2 | 0 | 0 |
| buka | 2 | 1 | 1 | 0 | 1 |
| tutup | 2 | 1 | 3 | 0 | 2 |
| ketuk | 0 | 0 | 0 | 3 | 3 |
| gelas | 1 | 0 | 0 | 1 | 4 |

### non-DL: matriks kebingungan aksi

| benar \ tebakan | diam | buka | tutup | ketuk | gelas |
|---|---|---|---|---|---|
| diam | 7 | 2 | 2 | 0 | 0 |
| buka | 1 | 1 | 2 | 0 | 1 |
| tutup | 0 | 5 | 1 | 0 | 2 |
| ketuk | 1 | 1 | 0 | 2 | 2 |
| gelas | 1 | 1 | 1 | 1 | 2 |
