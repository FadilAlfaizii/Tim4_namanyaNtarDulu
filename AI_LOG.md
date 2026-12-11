# AI_LOG — Tim 04
Satu baris per pemakaian AI yang bermakna (ChatGPT, Claude, Copilot, Bravais, dan sejenisnya).
Ringkas dan jujur; transkrip penuh tidak diminta. Yang dinilai bukan "pakai AI atau tidak",
melainkan "mengerti atau tidak" — isi kolom terakhir dengan apa yang Anda ubah dari keluarannya.

| Tanggal | Siapa (NIM) | Alat | Untuk apa | Apa yang diubah dari keluarannya |
|---|---|---|---|---|
| 2026-11-03 | 12345678 | Copilot | kerangka DataLoader | ganti normalisasi, tambah seed worker |
| 2026-11-19 | 123450115 | Codex | Evaluasi encoder Transformer Modul 9 ke patch log-mel | Peninjauan hasil serta penyesuaian setelah anotasi akhir masih tertunda. |
| 2026-11-19 | 123450076 | Antigravity | Pemeriksaan model transfer learning | Menyesuaikan arsitektur dan pencarian ambang F1 per kelas validasi. |
| 2026-11-29 | 123450044 | Gemini | Penyusunan arsitektur CNN 2D (`models/123450044/run.py`), verifikasi evaluasi `metrics.json`, serta penyusunan catatan Log Sprint 1 dan draf laporan individu | Menyesuaikan masking label `ANOTASI_TIDAK_PASTI` dan penetapan prediksi kelas yang belum dianotasi ke `0`, menjalankan pelatihan melalui environment `.venv` lokal, serta memverifikasi seluruh angka keluaran langsung dari `results/123450044/metrics.json` dan `results/baseline/metrics.json`. |
| 2026-11-29 | 123450115 | Codex | Penyesuaian run.py berdasarkan Repo Kunci | Hasil metrics.json yang sesuai dengan syarat berdasarkan Repo Kunci  |
| 2026-12-08 | 123450044 | Gemini | Sinkronisasi protokol Sprint 2 (GESER_ISYARAT=2 + sakelar PROTOKOL_GESER, dokumentasi 35 kondisi ESP32 putus di PROTOKOL.md, uji geser mutu.py, & suite pytest tests/test_protokol.py) | Implementasi src/protokol/data.py, mutu.py, PROTOKOL.md, dan verifikasi 5/5 pytest lolos tanpa kebocoran split |
| 2026-12-11 | 123450115 | Codex | Pembobotan aksi, ablasi protokol, dan tiga seed Transformer Sprint 2 | Membandingkan prediksi pada target yang sama dan memeriksa ulang angka dari artefak validasi. |
