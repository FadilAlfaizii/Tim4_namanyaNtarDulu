"""Bangun ONNX seed 3 dan ukur purwarupa pada klip validasi."""
from __future__ import annotations

import argparse
import importlib
import tarfile
import time
import wave
from collections import defaultdict
from pathlib import Path

import numpy as np
import onnx
import torch
from torch import nn

from deploy import inferensi
from src.common import manifest
from src.protokol import data

jalur = importlib.import_module("models.123450115.model")
JUMLAH_AKSI = len(data.AKSI)


class Purwarupa(nn.Module):
    def __init__(self, model, rata, simpangan, ambang):
        super().__init__()
        self.model = model
        self.register_buffer("rata", torch.as_tensor(rata, dtype=torch.float32))
        self.register_buffer("simpangan", torch.as_tensor(simpangan, dtype=torch.float32))
        self.register_buffer("ambang_alat", torch.from_numpy(ambang[JUMLAH_AKSI:]))

    def forward(self, log_mel):
        skor = self.model((log_mel - self.rata) / self.simpangan).mean(dim=0)
        # Softmax lima pilihan berasal dari log-odds empat aksi dan acuan diam (0).
        aksi = torch.cat((torch.zeros_like(skor[:1]), skor[:JUMLAH_AKSI])).softmax(dim=0)
        alat = skor[JUMLAH_AKSI:].sigmoid()
        return aksi, alat, alat >= self.ambang_alat


def validasi_klip(indeks):
    jendela, target, pakai = indeks
    per_kondisi = defaultdict(list)
    for j, y, masuk in zip(jendela, target, pakai):
        if masuk:
            per_kondisi[j.kondisi].append((j, y))

    info = manifest.baca()
    with tarfile.open(manifest.AKAR / info["arsip"], "r:gz") as arsip:
        for nomor, pasangan in sorted(per_kondisi.items()):
            jendela_klip, label = zip(*pasangan)
            pertama = jendela_klip[0]
            awal = pertama.sampel_awal - data.RATE_ASLI
            if awal < 0 or tuple(j.detik for j in jendela_klip) != data.DETIK:
                continue
            if any(j.berkas != pertama.berkas or j.sampel_awal != awal + j.detik * data.RATE_ASLI
                   for j in jendela_klip) or not np.all(np.stack(label) == label[0]):
                continue
            with arsip.extractfile(f"{info['sesi']}/audio/{pertama.berkas}") as file, wave.open(file) as wav:
                wav.setpos(awal)
                pcm = np.frombuffer(wav.readframes(inferensi.DURASI * data.RATE_ASLI), dtype="<i2")
            fitur = inferensi.fitur(pcm, data.RATE_ASLI)
            np.testing.assert_allclose(fitur, data._log_mel(np.stack([j.audio for j in jendela_klip])), atol=1e-5)
            yield nomor, pertama.ulangan, pcm, fitur, label[0]


def ukur(runtime, pcm, fitur):
    def latensi(operasi):
        for _ in range(10):
            operasi()
        durasi = []
        for _ in range(50):
            mulai = time.perf_counter_ns()
            operasi()
            durasi.append((time.perf_counter_ns() - mulai) / 1e6)
        return float(np.median(durasi))

    return (
        latensi(lambda: inferensi.prediksi(runtime, inferensi.fitur(pcm, data.RATE_ASLI))),
        latensi(lambda: inferensi.prediksi(runtime, fitur)),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wav-demo", type=Path, help="opsional, simpan contoh validasi pertama untuk uji CLI")
    args = parser.parse_args()
    torch.backends.mha.set_fastpath_enabled(False)
    indeks = list(data.indeks_data(sertakan_uji=False, geser_isyarat=data.GESER_ISYARAT))
    audio, _, pakai = indeks[0]
    mentah = data._log_mel(np.stack([j.audio for j, masuk in zip(audio, pakai) if masuk]))
    rata = mentah.mean(axis=(0, 2), dtype=np.float64, keepdims=True)
    simpangan = mentah.std(axis=(0, 2), dtype=np.float64, keepdims=True).clip(min=1e-6)
    Xtr, ytr, Xva, yva, _, _ = data.muat(sertakan_uji=False, geser_isyarat=data.GESER_ISYARAT)
    model, _ = jalur.jalankan(Xtr, ytr, seed=3, lr=jalur.LAJU_BELAJAR, patch=jalur.PATCH,
                            posisi=True, bobot_aksi=True)
    prob = jalur.probabilitas(jalur.prediksi(model, Xva))
    tersedia = (ytr != data.ANOTASI_TIDAK_PASTI).any(axis=0)
    ambang = jalur.pilih_ambang(prob, yva, tersedia)
    np.testing.assert_array_equal(prob >= ambang, np.load("results/123450115/pred_val.npy", allow_pickle=False))

    artefak = Purwarupa(model, rata, simpangan, ambang).eval()
    torch.onnx.export(artefak, (torch.zeros(3, 64, 98),), str(inferensi.MODEL), dynamo=False,
                      opset_version=17, input_names=["log_mel"],
                      output_names=["prob_aksi", "prob_alat", "status_alat"])
    onnx.checker.check_model(str(inferensi.MODEL))
    runtime = inferensi.sesi()
    contoh = {}
    benar_aksi, prediksi_alat, target_alat = [], [], []
    for nomor, ulangan, pcm, fitur, label in validasi_klip(indeks[1]):
        hasil = inferensi.prediksi(runtime, fitur)
        with torch.inference_mode():
            referensi = artefak(torch.from_numpy(fitur))
        for aktual, nilai in zip(runtime.run(None, {"log_mel": fitur}), referensi):
            np.testing.assert_allclose(aktual, nilai.numpy(), atol=1e-5)
        aksi_aktif = np.flatnonzero(label[:JUMLAH_AKSI] == 1)
        aksi_label = inferensi.AKSI[aksi_aktif[0] + 1] if len(aksi_aktif) else "diam"
        benar_aksi.append(hasil["aksi"] == aksi_label)
        pred_alat = tuple(map(int, hasil["alat"].values()))
        label_alat = tuple(label[JUMLAH_AKSI:])
        prediksi_alat.append(pred_alat)
        target_alat.append(label_alat)
        contoh.setdefault(aksi_label, (nomor, ulangan, hasil["aksi"], label_alat, pred_alat))
        if len(benar_aksi) == 1:
            utuh_ms, model_ms = ukur(runtime, pcm, fitur)
            if args.wav_demo:
                with wave.open(str(args.wav_demo), "wb") as wav:
                    wav.setparams((1, 2, data.RATE_ASLI, len(pcm), "NONE", "not compressed"))
                    wav.writeframes(pcm.tobytes())

    if not benar_aksi:
        raise ValueError("Tidak ada klip validasi utuh untuk purwarupa.")
    print(f"{len(benar_aksi)} klip validasi; akurasi aksi {np.mean(benar_aksi):.4f}; "
          f"akurasi tiap alat {np.mean(np.equal(prediksi_alat, target_alat), axis=0)}")
    print(f"ONNX {inferensi.MODEL.stat().st_size} byte; PCM ke prediksi {utuh_ms:.3f} ms; model {model_ms:.3f} ms")
    for aksi_label in inferensi.AKSI:
        if aksi_label in contoh:
            nomor, ulangan, pred_aksi, label_alat, pred_alat = contoh[aksi_label]
            status_label = "/".join(map(str, label_alat))
            status_pred = "/".join(map(str, pred_alat))
            print(f"| {nomor} | {ulangan} | {aksi_label} | {pred_aksi} | {status_label} | {status_pred} |")


if __name__ == "__main__":
    main()
