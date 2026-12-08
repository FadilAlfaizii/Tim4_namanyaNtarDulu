# Naskah Demo Sprint 1 — Tim 04

**Durasi target 4 menit 30 detik.** Tunjukkan bagaimana satu rekaman meja diubah menjadi jendela audio, lalu bandingkan hasil validasi untuk kipas, pompa, dan buzzer.

## Persiapan sebelum rekam

- Buka repo `capstone-deep-learning` di PowerShell dengan environment Python yang biasa dipakai tim. Pastikan `data/tim04_sesi-20261116-084442.tar.gz` tersedia.
- Siapkan tiga tampilan sesuai urutan rekaman. Buka [rencana sesi](rencana/t04-peristiwa-suara.yaml), [catatan sesi](data/CATATAN-SESI.md), dan [hasil Transformer](results/123450115/metrics.json). Jalankan dua blok di bawah saat gladi agar keluarannya siap ditampilkan.
- Gunakan tabel dari berkas `metrics.json` untuk angka yang dibacakan. [Tabel komparasi tersimpan](reports/hasil_komparasi.md) masih menampilkan CNN seed 1 dengan F1 0,9423. Artefak CNN saat ini memakai seed 3 dengan F1 0,9672.
- Saat merekam, tampilkan keluaran yang sudah disiapkan jika pemuatan audio memakan waktu. Kedua perintah hanya membaca data dan hasil validasi.

## Alur rekaman

### 0:00–0:35 · Koordinator · Tujuan

**Tampilkan** judul Tim 04 dan bagian faktor pada [rencana sesi](rencana/t04-peristiwa-suara.yaml).

> Kami mengembangkan klasifikasi peristiwa suara di meja dari satu mikrofon. Targetnya mencakup aksi seperti membuka pintu, mengetuk meja, dan meletakkan gelas, serta status kipas, pompa, dan buzzer. Pada Sprint 1, kami sudah bisa menunjukkan alur dari rekaman sampai evaluasi tiga label alat.

### 0:35–1:45 · Penjaga data · Rekaman dan split

**Tampilkan** [catatan sesi](data/CATATAN-SESI.md), lalu keluaran blok pemuatan data.

> Sesi 16 November merekam 240 kondisi dan 19 potongan WAV. Kami menyaring kondisi dengan gangguan perekaman atau setelan alat yang tidak cocok. Dari audio yang lolos, kami ambil jendela satu detik setelah detik transisi, lalu ubah menjadi log-mel 64 pita dan 98 frame. Kami memisahkan data per ulangan supaya jendela dari satu ulangan tetap berada di bagian yang sama. Di sini terlihat 184 jendela latih dan 209 jendela validasi.

### 1:45–3:25 · Perwakilan model · Hasil validasi

**Tampilkan** tabel dari blok ringkasan, lalu sorot `val_f1_kipas`, `val_f1_pompa`, `val_f1_buzzer`, dan `val_n_buka_pintu` pada [hasil Transformer](results/123450115/metrics.json).

> Pembanding MFCC dan Random Forest mendapat macro-F1 0,9236. Artefak terakhir CNN mendapat 0,9672 pada seed 3, transfer learning 0,8408 pada seed 1, dan Transformer 0,9935 pada seed 1. Keempat hasil memakai split dan sidik data yang sama.
>
> Untuk Transformer, F1 kipas 0,9855, pompa 0,9950, dan buzzer 1,0000. Tiga label itulah yang masuk ke macro-F1. Empat label aksi masih memiliki nol anotasi terkonfirmasi di validasi. Angka ini menggambarkan kemampuan mengenali alat pada split tersebut. Tabel ini menampilkan satu run per jalur dan seed-nya beragam, jadi urutan skor masih sementara.

### 3:25–4:30 · Koordinator · Batas dan langkah berikutnya

**Tampilkan** kembali cakupan label di `metrics.json` dan catatan anotasi pada [catatan sesi](data/CATATAN-SESI.md).

> Langkah berikutnya adalah menyelesaikan anotasi dengar untuk menandai jendela yang benar-benar memuat bunyi aksi. Setelah cakupan label dikonfirmasi, kami akan menghitung ulang F1 per kelas dan membandingkan konfigurasi akhir dengan tiga seed. Bagian uji disimpan untuk evaluasi final oleh Penjaga Data. Hasil yang kami tunjukkan hari ini seluruhnya berasal dari validasi.

## Perintah untuk gladi dan rekaman

Jalankan dari root repo. Blok pertama memuat latih dan validasi serta menampilkan pembagian ulangan dan sidik data.

```powershell
python -c "from src.protokol import data; Xtr, ytr, Xval, yval, _, _ = data.muat(sertakan_uji=False); print('Ulangan (latih, validasi, uji):', data.grup_split()); print('Latih:', Xtr.shape, 'Validasi:', Xval.shape); print('Sidik data:', data.data_hash())"
```

Periksa keluaran `(184, 64, 98)` untuk latih, `(209, 64, 98)` untuk validasi, dan sidik data `4974a01ef218b520299f0a657d230eef`. Ulangan uji yang tercetak hanya menunjukkan pembagian grup.

Blok kedua membaca hasil yang sudah tersimpan.

```powershell
'baseline', '123450044', '123450076', '123450115' | ForEach-Object {
    $m = Get-Content -Raw -Encoding UTF8 "results/$_/metrics.json" | ConvertFrom-Json
    [pscustomobject]@{
        Folder = $_
        Model = $m.model
        Seed = $m.seed
        Jendela_validasi = $m.n_val
        Macro_F1 = '{0:F4}' -f $m.metrik.val_macro_f1
        Sidik_data = $m.data_hash
    }
} | Format-Table -AutoSize
```
