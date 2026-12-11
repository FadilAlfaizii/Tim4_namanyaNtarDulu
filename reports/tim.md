# Laporan tim — Tim 04, Sprint 2

## Ringkasan

Tim 04 membandingkan CNN, transfer learning MobileNetV3-Small, dan Transformer kecil dengan dua konfigurasi MFCC + Random Forest untuk mengenali aksi meja dan alat yang aktif. Kedua konfigurasi Random Forest memakai keluarga model yang sama. Baseline memakai statistik MFCC dasar, sedangkan varian non-DL menambahkan fitur delta, nilai maksimum, dan bobot kelas seimbang.

## Protokol

Arsip sesi Sprint 1 dipakai kembali dan SHA-256 arsip serta `label.csv` cocok dengan manifest. Split beku memakai seed 2026 dan memisahkan ulangan 5 dan 3 (latih, 184 jendela) dari ulangan 6 dan 4 (validasi, 209 jendela). Ulangan 1 dan 2 disimpan untuk pengujian pada sprint terakhir oleh Penjaga Data. Semua metode memakai tujuh label, koreksi aksi +2 kondisi, seed pelatihan 1–3, dan anggaran CPU 20 menit per run. Metrik utama adalah F1 per kelas dan rerata makronya. Akurasi per label juga dilaporkan dengan simpangan baku sampel antar-seed.

## Hasil

[Tabel komparasi tiga seed](hasil_komparasi.md) memuat skor agregat, F1 per kelas, parameter jika tersedia, dan durasi. [Analisis kesalahan](analisis_sprint2.md) memuat matriks aksi dari seed terakhir. [Metrik per seed](../results/komparasi_sprint2.json) menyimpan hasil yang dinilai ulang dari prediksi tiap run.

Transformer meraih macro-F1 tertinggi (0,5628 ± 0,0060). Non-DL yang disetel mencapai 0,5024 ± 0,0179, dibanding 0,4490 ± 0,0070 untuk baseline. CNN meraih akurasi label tertinggi (0,8788 ± 0,0044) dan F1 nol pada tiga dari empat aksi. F1 tutup pintu sangat rendah pada baseline (0,0307) dan nol pada non-DL yang disetel. Pada transfer learning, pompa memiliki F1 terendah di antara tiga alat (0,6572). Pada Transformer, buka pintu memiliki F1 terendah (0,1814).

## Analisis

Audit energi pada 25 kondisi tanpa alat menghasilkan AUROC 0,2738 untuk geser 0 dan 0,7262 untuk +2. Audit ini mendukung koreksi sebelum pemodelan. Label aksi berasal dari tingkat kondisi dan diwariskan ke tiga jendela satu detik. Tanpa cap waktu aksi, sebagian jendela berlabel positif bisa tidak memuat bunyi aksi. Skor validasi mengukur kemampuan mengikuti label tersebut, sehingga kesimpulan tentang kemampuan mendeteksi waktu bunyi masih terbatas. [Audit mutu data](mutu-data.md)

## Rekomendasi

Transformer layak dipilih bila prioritasnya macro-F1 dan semua metode memenuhi anggaran CPU. Random Forest yang disetel layak dipilih bila waktu pelatihan menjadi batas utama. Skor berasal dari satu split validasi dan hasil uji belum tersedia.

## Purwarupa inferensi Sprint 2

Transformer dipilih untuk pencatat peristiwa. Pada tiga seed, macro-F1 aksi Transformer adalah 0,2484 ± 0,0055, didukung ablasi pembobotan aksi yang menaikkan skor seed 1 dari 0,2190 ke 0,2421. CNN mencapai akurasi label lebih tinggi (0,8788), dengan F1 nol pada tiga aksi. Non-DL yang disetel mencapai macro-F1 tujuh label 0,5024, sementara Transformer mencapai 0,5628. Pada 67 klip 4 detik utuh dari ulangan validasi 4 dan 6, seed 3 yang diekspor mencapai akurasi 100% untuk masing-masing alat dan 23,88% untuk aksi lima kelas. Akurasi aksi membatasi penggunaan purwarupa pada pencatatan alat dan saran aksi yang perlu ditinjau manusia.

Artefak ONNX berukuran **222,40 KB** (222.402 byte). Median latensi satu klip 4 detik adalah **7,63 ms** dari PCM di memori ke prediksi, dengan **1,13 ms** untuk model dan dekode saat log-mel siap. Pengukuran di CPU AMD Ryzen 5 7535HS memakai ONNX Runtime 1.32.0 dengan satu thread, 10 pemanasan dan 50 pengulangan pada kondisi validasi 6. CNN memiliki lebih sedikit parameter (25.319 vs 46.471). Ukuran 222,40 KB dan latensi di bawah 8 ms pada pengukuran ini mendukung pemilihan Transformer untuk purwarupa, sambil mempertahankan F1 aksi yang lebih tinggi. [Artefak ONNX](../deploy/transformer.onnx) · [Contoh validasi dan penggunaan](../README.md#purwarupa-pencatat-peristiwa)

## Pembagian kerja

| Anggota | NIM | Jalur | Catatan eksperimen |
|---|---|---|---|
| Fairuz Ary Syifa | 123450044 | CNN | [Catatan CNN](../models/123450044/catatan.md) |
| Iqfina Halika | 123450076 | Transfer learning | [Catatan transfer learning](../models/123450076/catatan.md) |
| Muhammad Fadil Alfaizi | 123450115 | Transformer | [Catatan Transformer](../models/123450115/catatan.md) |
