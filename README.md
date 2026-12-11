# Capstone Deep Learning — Tim 04

Tim 04 mengerjakan **klasifikasi multi-label peristiwa suara di meja** untuk Capstone Deep
Learning Program Studi Sains Data ITERA. Tiga jalur model memakai rekaman meja dan protokol
evaluasi yang sama. Setiap anggota bertanggung jawab atas satu keluarga model dan satu folder.

## Purwarupa pencatat peristiwa

Satu klip WAV mono 4 detik menghasilkan satu aksi (diam, buka pintu, tutup pintu,
ketuk meja, atau letakkan gelas) dan status kipas, pompa, serta buzzer. Purwarupa
memakai Transformer seed 3. Model ini mencapai macro-F1 validasi **0,5628 ± 0,0060**
untuk tujuh label dan **0,2484 ± 0,0055** untuk empat aksi pada tiga seed. Purwarupa
ONNX memberi akurasi **100% per alat** dan **23,88% aksi lima kelas** pada 67 klip
validasi utuh. Deteksi alat berjalan baik pada sesi ini, sedangkan prediksi aksi
masih perlu diperiksa manusia.

Artefak [Transformer ONNX](deploy/transformer.onnx) berukuran **222,40 KB**
(222.402 byte). Latensi median untuk satu klip 4 detik adalah **7,63 ms**, termasuk
resampling, log-mel, inferensi, dan dekode. Inferensi plus dekode dengan log-mel
siap adalah **1,13 ms**. Pengukuran memakai CPU AMD Ryzen 5 7535HS, ONNX Runtime
1.32.0 dengan satu thread, 10 pemanasan dan 50 pengulangan. Pengukuran dimulai
dari PCM di memori setelah model dimuat. Tiga jendela `[1, 2)`, `[2, 3)`,
dan `[3, 4)` mengikuti protokol Sprint 2. Skor dirata-ratakan sebelum softmax
lima aksi dan sigmoid tiga alat.

Contoh berikut mengambil kondisi validasi utuh pertama untuk tiap aksi menurut
nomor kondisi. Label aksi sudah memakai koreksi `+2`. Urutan status alat adalah
**kipas / pompa / buzzer**, dengan `1` untuk nyala dan `0` untuk mati.

| Kondisi | Ulangan | Label aksi | Prediksi aksi | Label alat | Prediksi alat |
|---:|---:|---|---|:---:|:---:|
| 14 | 4 | diam | diam | 1/1/1 | 1/1/1 |
| 37 | 4 | buka pintu | diam | 0/1/0 | 0/1/0 |
| 24 | 4 | tutup pintu | ketuk meja | 1/1/0 | 1/1/0 |
| 11 | 4 | ketuk meja | tutup pintu | 1/0/0 | 1/0/0 |
| 6 | 6 | letakkan gelas | tutup pintu | 1/0/0 | 1/0/0 |

Jalankan dari root repo dengan WAV PCM mono 16-bit pada 16 atau 48 kHz.

```bash
python -m pip install -r deploy/requirements.txt
python -m deploy.inferensi klip.wav
```

Bangun ulang artefak dengan `python -m pip install -r requirements.txt -r deploy/requirements.txt onnx`,
lalu `python -m deploy.ekspor --wav-demo data/bmin-validasi.wav` setelah arsip sesi
dari manifest tersedia. Perintah ekspor juga memeriksa keluaran ONNX terhadap
PyTorch pada klip validasi dan mencetak ulang tabel contoh serta latensi.

## Struktur

```text
src/common/        milik starter — jangan diubah: evaluate (penilai), split (split beku), manifest (data_hash), baseline
src/protokol/      milik tim, DIBEKUKAN setelah Sprint 0 dengan persetujuan pembimbing: data.py (pemuat kasus tim), PROTOKOL.md
data/              dataset kasus tim (tidak di-commit; lihat data/MANIFEST.json)
models/<nim>/      milik satu anggota — kode model, run.py
results/<nim>/     berkas hasil anggota: pred_val.npy, pred_test.npy, metrics.json
reports/individu/<nim>.md   laporan perorangan (≤ 1200 kata)
reports/tim.md     laporan tim (6 bagian)
AI_LOG.md          catatan pemakaian AI tim
run_all.py         satu perintah: jalankan semua model dan rakit tabel komparasi
```

## Sprint 0: membekukan protokol tim

1. Letakkan salinan arsip sesi Tim 04 di `data/tim04_sesi-20261116-084442.tar.gz`. Sumber
   dan SHA-256 ada di `data/MANIFEST.json`. Arsip lokal diabaikan Git.
2. Gunakan `src/protokol/data.py`. Fungsi `muat()` mengembalikan `X_train, y_train, X_val,
   y_val, X_test, y_test`. Split memakai ID ulangan dengan seed 2026.
3. Ikuti [protokol Tim 04](src/protokol/PROTOKOL.md) untuk anotasi dengar, aturan ekstraksi,
   urutan label, dan penilaian multi-label. Lengkapi anotasi dan verifikasi lembar sesi.
4. Jalankan baseline MFCC + Random Forest untuk memeriksa jalur evaluasi:

   ```bash
   pip install -r requirements.txt
   python -m src.protokol.baseline --seed 2026
   ```

   Hasil validasi ada di `results/baseline/metrics.json`. Selama anotasi aksi belum lengkap,
   cakupan label dilaporkan bersama skor.

5. Penjaga Data & Evaluasi meminta persetujuan pembimbing lewat *pull request* ke `main`.
   Setelah digabung, perubahan `src/protokol/` memerlukan *pull request* yang disetujui pembimbing.

## Sprint 1 dan seterusnya: model tiap anggota

1. Salin `models/TEMPLATE/` menjadi `models/<nim>/`, isi `run.py` sesuai `models/README.md`.
2. Jalankan tiga seed pada konfigurasi akhir:

   ```bash
   python models/<nim>/run.py --seed 1 && python models/<nim>/run.py --seed 2 && python models/<nim>/run.py --seed 3
   ```

   Setiap run menulis `results/<nim>/metrics.json` lewat `src.protokol.evaluate`. Local Runner
   memeriksanya (skema `metrik/seed/data_hash`, isi sama dengan HEAD) saat *Periksa artefak*
   ditekan di aplikasi DSWorkbench.
3. Jalankan `python run_all.py --seeds 1 2 3` untuk membandingkan baseline MFCC dasar,
   non-DL yang disetel, CNN, transfer learning, dan Transformer. Runner menilai ulang
   prediksi validasi dan memeriksa hash tiap run sebelum menulis tabel. Gunakan
   `python -m src.protokol.analisis` untuk matriks aksi dari seed terakhir.

## Yang dibakukan untuk Tim 04

- Split beku per ulangan dengan seed 2026 (`src/common/split.py`). Data uji
  hanya dievaluasi **sekali** oleh Penjaga Data pada sprint terakhir (`--final`).
- Metrik utama adalah F1 per kelas. Hasil konfigurasi akhir dilaporkan sebagai rerata ±
  simpangan baku dari 3 seed.
- Anggaran komputasi ≤ 20 menit pelatihan per run di CPU laptop (atau sesuai yang disetujui
  pembimbing untuk kasus tim); catat `--durasi` dan `--perangkat`.
- `data_hash` dihitung dari berkas di `data/MANIFEST.json` dan split; jangan diisi manual.

## Jalur model

| Jalur | Keluarga | Modul |
|---|---|---|
| `cnn` | CNN (1D/2D sesuai data) | 05 |
| `tl` | Transfer learning / fine-tuning model pralatih | 06 |
| `trf` | Transformer encoder | 09 |

Tim 04 memilih CNN, transfer learning, dan Transformer. Tim 04 tidak mengambil jalur autoencoder (`ae`).

Pembimbing boleh menyesuaikan pilihan jalur dengan sifat data kasus tim. Syarat semua model:
optimizer dengan alasan tertulis, ≥ 1 regularisasi, tuning hyperparameter dengan catatan
pencarian, ≥ 2 ablation, 3 seed pada konfigurasi akhir.

Lisensi: MIT. Repo ini masuk Galeri Capstone sebagai portofolio setelah semester berakhir.

## Reproduksi demo alur data Tim 04

Jalankan perintah berikut dari root repo di PowerShell.

```powershell
python -m pip install -r requirements.txt

Get-FileHash data/tim04_sesi-20261116-084442.tar.gz -Algorithm SHA256

python -c "from src.protokol.data import muat; xtr, ytr, xval, yval, _, _ = muat(sertakan_uji=False); print('Latih:', xtr.shape, ytr.shape); print('Validasi:', xval.shape, yval.shape)"

python run_all.py --seeds 1

Get-Content -Encoding utf8 reports/hasil_komparasi.md
```

Perintah demo memakai seed 1 untuk baseline, non-DL, dan tiga jalur model.
Gunakan `python run_all.py --seeds 1 2 3` untuk komparasi Sprint 2 lengkap.

Jika direktori cache PyTorch bawaan tidak bisa ditulis, jalankan
`$env:TORCH_HOME = Join-Path $PWD 'data/.torch-cache'` sebelum menjalankan `run_all.py`.
