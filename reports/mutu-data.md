# Mutu data sesi sesi-20261116-084442

Dibangkitkan `python -m src.protokol.mutu`; angka mentah di `reports/mutu.json`.

## Kelengkapan

| Pemeriksaan | Hasil | Harapan |
|---|---|---|
| Jumlah kondisi | 240 | 240 |
| Kombinasi aksi × alat | 40 kombinasi, masing-masing 6–6 kali | 40 × 6 |
| Kondisi per ulangan | 40–40 | 40 |
| Log berakhir 'Selesai' | ya | ya |
| Berkas cocok dengan manifest.json | semua | semua |
| Audio | 19 berkas, [48000] Hz (laju asli NEMESIS, rencana 16 kHz), celah terbesar 1.3 ms | tanpa celah |
| Berkas dengan sampel terpotong (clipping) | 18 dari 19 (maks 0.094 % sampel) | 0 |
| Daya bising saat hening per pita | 40-60 Hz: -36.0 dB, 90-110 Hz: -48.3 dB, 500-2000 Hz: -39.3 dB, 2000-8000 Hz: -43.8 dB; puncak di ±47 Hz | tanpa puncak dengung |

## Sambungan ESP32 dan kondisi yang dikeluarkan

- Sambungan Wi-Fi ESP32 putus pada 08:44:51, 08:45:03, 08:51:39, 08:52:28, 09:00:28; antrean perintah penuh pada 08:57:55.
- **35 kondisi dikeluarkan**: keadaan kipas/pompa/buzzer di `aktuator.csv` berbeda dari label pada detik 1.0, 2.0, 3.9. 32 di antaranya dalam 90 s dari sambungan putus.
- Nomor kondisi yang dikeluarkan (berkelompok): 1–4, 62, 90–103, 108–114, 176, 186, 193–194, 201, 206–210, 214, 229.
- Per ulangan: 1: 8, 2: 4, 3: 7, 4: 4, 5: 8, 6: 4.
- Arus kipas pada kondisi yang dipakai: median -0.1 mA saat mati, 238.4 mA saat nyala (terendah 211.9 mA), jadi label kipas yang tersisa sesuai putaran kipas.

## Apakah label aksi sejajar dengan bunyinya? (uji geser)

Skor tiap kondisi = lonjakan bunyi terkuat di klipnya. AUROC "ada aksi" vs "diam" bila label kondisi k dipasangkan dengan audio kondisi k + geser. Tanpa kesalahan, puncaknya di geser 0.

| Geser (kondisi) | -2 | -1 | +0 | +1 | +2 | +3 | +4 |
|---|---|---|---|---|---|---|---|
| AUROC | 0.513 | 0.428 | 0.416 | 0.544 | **0.828** | 0.535 | 0.503 |

Puncak di geser +2: bunyi aksi terdengar 2 kondisi setelah labelnya. Sebab yang paling mungkin: operator membaca kartu web "Eksperimen berjalan", yang menyorot kondisi yang sudah selesai, bukan halaman isyarat komputer meja. Label alat tidak terdampak (alat disetel skrip). Protokol memasangkan audio kondisi k dengan aksi kondisi k−2.

## Kapan bunyi aksi terdengar (label dikoreksi, kondisi tanpa alat menyala)

Lonjakan energi terbesar di klip 0–4 s, per aksi:

| Aksi | n | paling awal (s) | median (s) | paling akhir (s) | kekuatan lonjakan (median) |
|---|---|---|---|---|---|
| tutup pintu kotak | 7 | 0.24 | 2.22 | 3.09 | 3.9 |
| letakkan gelas | 6 | 0.32 | 1.42 | 3.32 | 5.5 |
| buka pintu kotak | 7 | 0.18 | 3.27 | 3.96 | 1.5 |
| ketuk meja 3 kali | 2 | 0.49 | 1.75 | 3.01 | 3.5 |
| diam | 4 | 0.1 | 1.47 | 3.9 | 1.4 |

73% lonjakan aksi terjadi setelah detik pertama, sisanya di detik pertama. Bunyi aksi bisa jatuh di mana saja dalam 4 detik, jadi jendela 1 s tidak bisa diberi label aksi tanpa menandai letaknya. Kondisi 'diam' pun punya lonjakan (bising ruang); bandingkan kekuatannya di tabel.

## Apakah aksi dapat dibedakan? (label dikoreksi)

Random Forest atas MFCC + fitur transien, validasi silang per ulangan (6 lipatan, semua klip):

| Pertanyaan | Akurasi | Pembanding |
|---|---|---|
| ada aksi vs diam | 0.78 | menebak kelas terbanyak 0.805 |
| aksi mana (5 kelas) | 0.532 | acak 0,2 |
| kipas nyala/mati | 0.985 | acak 0,5 |
| pompa nyala/mati | 0.98 | acak 0,5 |
| buzzer nyala/mati | 0.995 | acak 0,5 |

## Tingkat suara alat (median dBFS, kondisi diam, detik 1–4)

| Keadaan | dBFS |
|---|---|
| hening | -25.7 |
| kipas saja | -28.6 |
| pompa saja | -25.3 |
| buzzer saja | -26.2 |

## Temuan

- Rekaman berbising tinggi: puncak spektrum saat hening di ±47 Hz (dengung listrik 50 Hz dan harmoniknya), dan 18 dari 19 berkas audio memuat sampel terpotong (paling banyak 0.094 % sampel). Tingkat suara total saat hening, kipas, pompa, dan buzzer hampir sama (tabel di bawah), tetapi spektrumnya tetap membedakan alat (lihat F1 alat di reports/kesalahan.md).
- 35 dari 240 kondisi dikeluarkan karena keadaan alat menurut ESP32 berbeda dari label; 32 di antaranya dalam 90 s dari sambungan Wi-Fi ESP32 yang putus (08:44:51, 08:45:03, 08:51:39, 08:52:28, 09:00:28).
- Label aksi meleset 2 kondisi: bunyi aksi terdengar 2 kondisi setelah kondisi berlabel aksi itu (AUROC 0.416 tanpa geser, 0.828 dengan geser 2). Protokol memakai GESER_ISYARAT = 2.

## Audit ulang protokol Sprint 2

`python -m src.protokol.mutu` mengukur apakah puncak rasio energi pada kondisi tanpa alat aktif membedakan adanya aksi dari diam. Audit memakai 25 kondisi dan mengambil skor maksimum dari jendela 1 detik setiap kondisi.

| Geser kondisi | −2 | −1 | 0 | +1 | +2 | +3 | +4 |
|---|---:|---:|---:|---:|---:|---:|---:|
| AUROC | 0,4514 | 0,0435 | 0,2738 | 0,4286 | 0,7262 | 0,6304 | 0,5300 |

Geser +2 menghasilkan AUROC tertinggi. Angka di atas memakai jendela dan penyaringan protokol Sprint 2, sehingga catatan audit klip penuh sebelumnya menggunakan perhitungan berbeda. Audit memakai sinyal energi tanpa pelatihan model.
