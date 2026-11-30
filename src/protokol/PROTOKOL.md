# Protokol evaluasi tim — Tim 4: Klasifikasi peristiwa suara di meja

Dibekukan pada akhir Sprint 0 (pemotong dan kodek diuji pada sesi tiruan), lalu diisi angka setelah sesi meja masuk.
Perubahan setelah ini hanya lewat *pull request* yang disetujui pembimbing.

| Butir | Isi |
|---|---|
| Kasus (dari kartu Kasus tim) | Mengenali aksi di meja (buka/tutup pintu kotak, ketuk meja, letakkan gelas, diam) sekaligus alat yang bersuara (kipas, pompa, buzzer) dari mikrofon |
| Sumber dataset | Sesi meja `sesi-20261116-084442` (16 Nov 2026, 2026-11-16 08:44–2026-11-16 09:02), arsip dari kartu *Data meja*; daftar berkas + sha256 di `data/MANIFEST.json` |
| Jenis tugas (`TUGAS`) | multi-label: 1 aksi dari 5 (saling eksklusif) + 3 label alat nyala/mati. Ke penilai starter diserahkan sebagai `klasifikasi` dengan kode gabungan 0–39 (`src/protokol/kodek.py`) |
| Satuan contoh | **Satu kondisi = satu klip 4 s** sejak `t_mulai_host` (205 klip) |
| Masukan | Log-mel 64 pita, jendela FFT 25 ms, langkah 10 ms → `[1, 64, 398]`; audio 48 kHz diturunkan ke 16 kHz |
| Koreksi label aksi | **Audio kondisi k diberi label aksi kondisi k−2** (`GESER_ISYARAT`); label alat tetap dari kondisi k. Bukti: uji geser, bagian di bawah |
| Kondisi dikeluarkan | 35 dari 240: dua kondisi pertama (isyarat yang dilihat operator tidak diketahui) dan kondisi yang keadaan alatnya di `aktuator.csv` ≠ label pada detik 1, 2, atau 3,9 (sambungan Wi-Fi ESP32 putus) |
| Satuan pemisahan | **Ulangan** (1–6) |
| Cara split | `split.indeks` seed 2026 atas daftar 6 ulangan: 2 uji (porsi 1/3), lalu atas 4 sisanya: 1 validasi (porsi 1/4), 3 latih |
| Ulangan latih / validasi / uji | 3, 4, 5 / 6 / 1, 2 |
| Ukuran latih / validasi / uji | 101 / 36 / 68 klip |
| Metrik utama untuk komparasi | **F1 per kelas** (5 aksi + 3 alat) dan rata-ratanya (`val_f1_kelas` di `tambahan.json`). Akurasi dari penilai starter = semua label benar sekaligus (ketat); macro-F1 penilai starter dihitung atas kode gabungan dan tidak dipakai untuk menyimpulkan |
| Kepala model | 5 logit aksi (softmax, cross-entropy berbobot kelas) + 3 logit alat (sigmoid, binary cross-entropy) |
| Praproses yang sama untuk semua model | Normalisasi per pita mel dari **data latih saja**; non-DL memakai log-mel sebelum normalisasi |
| Pemilihan epoch | Rata-rata F1 per kelas validasi terbaik (`src/tim/latih.py` dengan kodek) |
| Anggaran komputasi per run | ≤ 20 menit CPU laptop per jalur per seed |
| Evaluasi data uji | Sekali, oleh Penjaga Data, pada sprint terakhir (`run_all.py --final`). Sprint 1 belum menyentuh data uji |
| `data_hash` saat dibekukan | `3dd6bcd4971263ffb3b6225abef3d0be` |

## Mengapa klip 4 s, bukan jendela 1 s seperti di kartu Kasus

Kartu Kasus meminta jendela 1 s, dengan label aksi hanya pada jendela yang memuat bunyi aksi. Pada sesi asli,
lonjakan bunyi aksi (kondisi tanpa alat menyala) tersebar dari detik pertama sampai hampir detik keempat;
73% terjadi setelah detik pertama. Tanpa penanda letak aksi, jendela 1 s akan sering diberi
label aksi padahal bunyinya ada di jendela lain, yang justru diperingatkan panduan tim. Menebak letak dengan
ambang energi juga tidak andal: kondisi "diam" punya lonjakan sekuat aksi (bising ruang). Klip 4 s pasti memuat
aksinya; model dengan rata-rata global atas waktu tidak bergantung pada letaknya.

Harganya: contoh menjadi sedikit (101 klip latih). Alternatif untuk Sprint 2: jendela 1 s dengan label
lemah per kondisi (*multiple-instance learning*), atau penanda letak dari tombol yang ditekan operator.

## Mengapa label aksi digeser 2 kondisi

Sebelum dikoreksi, semua model (termasuk non-DL) menebak aksi setara acak. Uji geser (`reports/mutu-data.md`)
memasangkan label aksi kondisi k dengan audio kondisi k + geser dan mengukur seberapa baik lonjakan bunyi memisahkan
"ada aksi" dari "diam": AUROC 0,42 tanpa geser, 0,83 pada geser +2. Puncak
yang sama muncul di awal, tengah, dan akhir sesi, dan jedanya tetap dalam satuan kondisi (bukan detik), jadi bukan
reaksi operator yang lambat. Sebab yang paling mungkin: operator membaca kartu web "Eksperimen berjalan" yang
menyorot kondisi yang sudah selesai, bukan halaman isyarat komputer meja.

Label alat tidak digeser: alat disetel skrip tepat di awal kondisi, dan dipelajari hampir sempurna tanpa koreksi.
Koreksi ini adalah perbaikan data yang dicatat terang di protokol, bukan penyetelan model: angka geser dipilih dari
lonjakan bunyi dan label saja, tanpa model. Uji geser memakai seluruh sesi, termasuk klip uji; itu dapat dibela
karena koreksinya berlaku seragam untuk semua klip dan tidak memilih model atau hiperparameter. Tim yang ingin
lebih ketat dapat menghitung uji geser dari ulangan latih dan validasi saja; hasilnya tetap +2.

## Mengapa kondisi dengan sambungan putus dikeluarkan

Label alat berasal dari perintah skrip. Saat sambungan Wi-Fi ESP32 putus, perintah tidak sampai dan alat tidak
menyala/mati seperti label. Melatih dengan label yang diketahui salah lebih buruk daripada kehilangan
35 contoh. Aksi pada kondisi itu sebenarnya tetap benar (dilakukan operator), tetapi untuk
kesederhanaan kondisi dikeluarkan utuh; menyimpan label aksinya saja adalah perbaikan yang sah di Sprint 2.

## Pemeriksaan kebocoran

`test_label_acak_aksi_tidak_lebih_baik_dari_tebakan`: label aksi latih diacak, Random Forest dilatih; akurasi
aksi validasi harus turun ke sekitar 1/5. Dengan 36 klip validasi, ambangnya longgar (≤ 0,35).
