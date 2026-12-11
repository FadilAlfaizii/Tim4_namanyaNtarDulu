# Analisis kesalahan Sprint 2

Analisis memakai prediksi validasi dari seed terakhir tiap metode. Empat keluaran aksi dapat aktif bersamaan, sehingga prediksi beberapa aksi memiliki kolom tersendiri. Semua keluaran aksi nonaktif dihitung sebagai diam.

## baseline (seed 3)

F1 per label — buka_pintu 0.0833, tutup_pintu 0.0465, ketuk_meja 0.2456, letakkan_gelas 0.0727, kipas 0.9016, pompa 0.8269, buzzer 1.0000.

| Benar / prediksi | diam | buka_pintu | tutup_pintu | ketuk_meja | letakkan_gelas | beberapa aksi |
|---|---|---|---|---|---|---|
| diam | 50 | 0 | 0 | 0 | 2 | 0 |
| buka_pintu | 22 | 1 | 0 | 0 | 0 | 0 |
| tutup_pintu | 39 | 0 | 1 | 0 | 2 | 0 |
| ketuk_meja | 37 | 0 | 0 | 6 | 0 | 1 |
| letakkan_gelas | 40 | 0 | 0 | 6 | 2 | 0 |
| beberapa aksi | 0 | 0 | 0 | 0 | 0 | 0 |

## non_dl (seed 3)

F1 per label — buka_pintu 0.0930, tutup_pintu 0.0000, ketuk_meja 0.3562, letakkan_gelas 0.1867, kipas 0.9347, pompa 0.8557, buzzer 1.0000.

| Benar / prediksi | diam | buka_pintu | tutup_pintu | ketuk_meja | letakkan_gelas | beberapa aksi |
|---|---|---|---|---|---|---|
| diam | 36 | 6 | 3 | 2 | 5 | 0 |
| buka_pintu | 19 | 2 | 0 | 1 | 1 | 0 |
| tutup_pintu | 29 | 1 | 0 | 3 | 9 | 0 |
| ketuk_meja | 23 | 2 | 1 | 12 | 5 | 1 |
| letakkan_gelas | 26 | 8 | 0 | 7 | 4 | 3 |
| beberapa aksi | 0 | 0 | 0 | 0 | 0 | 0 |

## 123450044 (seed 3)

F1 per label — buka_pintu 0.0000, tutup_pintu 0.0000, ketuk_meja 0.2963, letakkan_gelas 0.0000, kipas 0.9615, pompa 0.9474, buzzer 1.0000.

| Benar / prediksi | diam | buka_pintu | tutup_pintu | ketuk_meja | letakkan_gelas | beberapa aksi |
|---|---|---|---|---|---|---|
| diam | 52 | 0 | 0 | 0 | 0 | 0 |
| buka_pintu | 23 | 0 | 0 | 0 | 0 | 0 |
| tutup_pintu | 42 | 0 | 0 | 0 | 0 | 0 |
| ketuk_meja | 36 | 0 | 0 | 8 | 0 | 0 |
| letakkan_gelas | 46 | 0 | 0 | 2 | 0 | 0 |
| beberapa aksi | 0 | 0 | 0 | 0 | 0 | 0 |

## 123450076 (seed 3)

F1 per label — buka_pintu 0.1765, tutup_pintu 0.1455, ketuk_meja 0.3582, letakkan_gelas 0.1515, kipas 0.7411, pompa 0.6034, buzzer 0.9023.

| Benar / prediksi | diam | buka_pintu | tutup_pintu | ketuk_meja | letakkan_gelas | beberapa aksi |
|---|---|---|---|---|---|---|
| diam | 44 | 3 | 1 | 2 | 2 | 0 |
| buka_pintu | 17 | 3 | 1 | 1 | 1 | 0 |
| tutup_pintu | 28 | 2 | 4 | 3 | 5 | 0 |
| ketuk_meja | 26 | 1 | 3 | 9 | 2 | 3 |
| letakkan_gelas | 35 | 2 | 3 | 2 | 3 | 3 |
| beberapa aksi | 0 | 0 | 0 | 0 | 0 | 0 |

## 123450115 (seed 3)

F1 per label — buka_pintu 0.1772, tutup_pintu 0.2424, ketuk_meja 0.3636, letakkan_gelas 0.2200, kipas 0.9858, pompa 0.9851, buzzer 1.0000.

| Benar / prediksi | diam | buka_pintu | tutup_pintu | ketuk_meja | letakkan_gelas | beberapa aksi |
|---|---|---|---|---|---|---|
| diam | 19 | 8 | 3 | 0 | 14 | 8 |
| buka_pintu | 6 | 5 | 0 | 3 | 4 | 5 |
| tutup_pintu | 8 | 4 | 2 | 3 | 10 | 15 |
| ketuk_meja | 10 | 4 | 5 | 9 | 2 | 14 |
| letakkan_gelas | 10 | 6 | 8 | 5 | 8 | 11 |
| beberapa aksi | 0 | 0 | 0 | 0 | 0 | 0 |
