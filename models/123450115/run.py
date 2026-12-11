"""Jalur Transformer patch. Arsitektur dan hiperparameter ada di model.py.

    python models/123450115/run.py --seed 1 [--final]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
import sys
from pathlib import Path

import numpy as np

AKAR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(AKAR))
from src.protokol import data, evaluate  # noqa: E402

FOLDER = Path(__file__).resolve().parent.name
JALUR = "trf"


def ringkas_aksi(target, prediksi):
    metrik = evaluate.metrik(target, prediksi)
    f1 = {nama: metrik.get(f"f1_{nama}") for nama in data.AKSI}
    terukur = [nilai for nilai in f1.values() if nilai is not None]
    return {
        "n_jendela": len(target),
        "positif_aksi": {nama: metrik[f"positif_{nama}"] for nama in data.AKSI},
        "f1_aksi": f1,
        "macro_f1_aksi": round(float(np.mean(terukur)), 6) if terukur else None,
    }


def muat_model():
    spec = importlib.util.spec_from_file_location("model_jalur", Path(__file__).with_name("model.py"))
    modul = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modul)
    return modul


def tulis_hasil(relatif, seed, pred_val, pred_test, logit_val, durasi, perangkat):
    out = AKAR / "results" / relatif
    out.mkdir(parents=True, exist_ok=True)
    val_path = out / "pred_val.npy"
    np.save(val_path, pred_val, allow_pickle=False)
    np.save(out / "logit_val.npy", logit_val, allow_pickle=False)
    test_path = None
    if pred_test is not None:
        test_path = out / "pred_test.npy"
        np.save(test_path, pred_test, allow_pickle=False)
    evaluate.simpan(str(relatif), JALUR, seed, str(val_path), durasi, perangkat, test_path)
    return out


def main() -> None:
    jalur = muat_model()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--final", action="store_true", help="Khusus Penjaga Data pada sprint terakhir")
    ap.add_argument("--perangkat", default="cpu laptop")
    ap.add_argument("--lr", type=float, default=jalur.LAJU_BELAJAR)
    ap.add_argument("--patch", type=int, nargs=2, default=jalur.PATCH, metavar=("MEL", "FRAME"))
    ap.add_argument("--tanpa-posisi", action="store_true")
    ap.add_argument("--tanpa-bobot-aksi", action="store_true")
    a = ap.parse_args()
    patch = tuple(a.patch)
    geser = data.geser_aktif()
    bobot_aksi = not a.tanpa_bobot_aksi
    standar = (patch == jalur.PATCH and a.lr == jalur.LAJU_BELAJAR and not a.tanpa_posisi
               and geser == data.GESER_ISYARAT and bobot_aksi)
    if not np.isfinite(a.lr) or a.lr <= 0:
        ap.error("--lr harus bernilai positif dan hingga")
    if a.final:
        if not standar:
            ap.error("--final memakai konfigurasi standar")
        for _, target, pakai in data.indeks_data():
            y = target[pakai]
            if (y < 0).any() or not ((y == 0).any(axis=0) & (y == 1).any(axis=0)).all():
                ap.error("--final memerlukan anotasi lengkap serta contoh positif dan negatif per label di tiap split")

    np.random.seed(a.seed)
    Xtr, ytr, Xva, yva, Xte, _ = data.muat(sertakan_uji=a.final)
    bentuk = Xtr.shape[1:]
    if any(p < 1 or n % p for p, n in zip(patch, bentuk)):
        ap.error(f"Ukuran patch harus membagi setiap sumbu masukan {bentuk}")

    posisi = not a.tanpa_posisi
    model, durasi = jalur.jalankan(
        Xtr, ytr, seed=a.seed, lr=a.lr, patch=patch, posisi=posisi, bobot_aksi=bobot_aksi,
    )
    tersedia = (ytr != data.ANOTASI_TIDAK_PASTI).any(axis=0)
    logit_val = jalur.prediksi(model, Xva)
    prob_val = jalur.probabilitas(logit_val)
    ambang = jalur.pilih_ambang(prob_val, yva, tersedia)
    pred_val = ((prob_val >= ambang) & tersedia).astype(np.int8)
    pred_test = None
    if a.final:
        prob_test = jalur.probabilitas(jalur.prediksi(model, Xte))
        pred_test = (prob_test >= ambang).astype(np.int8)

    konfigurasi = f"patch-{patch[0]}x{patch[1]}_lr-{a.lr:g}_pos-{int(posisi)}_geser-{geser}_bobot-{int(bobot_aksi)}"
    relatif = Path(FOLDER) if a.final else Path(FOLDER, "sprint2", konfigurasi, f"seed-{a.seed}")
    print(f"Konfigurasi: {konfigurasi}")
    print("Ambang validasi:", dict(zip(data.LABEL, [round(float(nilai), 2) for nilai in ambang])))
    out = tulis_hasil(relatif, a.seed, pred_val, pred_test, logit_val, durasi, a.perangkat)
    tanpa_alat = (yva[:, len(data.AKSI):] == 0).all(axis=1)
    tambahan = {
        "parameter": sum(p.numel() for p in model.parameters()),
        "semua": ringkas_aksi(yva, pred_val),
        "tanpa_alat": ringkas_aksi(yva[tanpa_alat], pred_val[tanpa_alat]),
        "dengan_alat": ringkas_aksi(yva[~tanpa_alat], pred_val[~tanpa_alat]),
    }
    (out / "tambahan.json").write_text(json.dumps(tambahan, indent=2) + "\n", encoding="utf-8")
    if standar and not a.final:
        tujuan = AKAR / "results" / FOLDER
        for nama in ("pred_val.npy", "logit_val.npy", "metrics.json", "tambahan.json"):
            shutil.copyfile(out / nama, tujuan / nama)


if __name__ == "__main__":
    main()
