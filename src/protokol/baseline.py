"""Jalankan baseline multi-label Tim 04: MFCC + Random Forest per label (Sprint 2)."""
from __future__ import annotations

import argparse
import json
import shutil
import time

import numpy as np
from scipy.fft import dct
from sklearn.ensemble import RandomForestClassifier

from src.common.manifest import AKAR
from src.protokol import data, evaluate

# Konfigurasi akhir default (dipakai otomatis saat dipanggil tanpa argumen tambahan)
FITUR_DEFAULT = "mfcc_delta_max"      # F0: "mfcc_dasar" (26 fitur), F1: "mfcc_delta_max" (65 fitur)
BOBOT_DEFAULT = "balanced"            # W0: "none", W1: "balanced"


def fitur(log_mel: np.ndarray, mode: str = FITUR_DEFAULT) -> np.ndarray:
    """Ekstraksi fitur statistik MFCC dari spektrogram log-mel."""
    if log_mel.ndim == 4:
        log_mel = log_mel[:, 0]
    mfcc = dct(log_mel, type=2, norm="ortho", axis=1)[:, :13]  # (N, 13, T)

    if mode == "mfcc_dasar":
        # F0 (Sprint 1): mean + std per koefisien MFCC (26 fitur)
        return np.concatenate((mfcc.mean(axis=2), mfcc.std(axis=2)), axis=1)

    if mode == "mfcc_delta_max":
        # F1 (Sprint 2): tambah nilai puncak (max) dan dinamika temporal (delta mean & std) (65 fitur)
        delta = np.diff(mfcc, axis=2) if mfcc.shape[2] > 1 else np.zeros_like(mfcc)
        return np.concatenate(
            (
                mfcc.mean(axis=2),
                mfcc.std(axis=2),
                mfcc.max(axis=2),
                delta.mean(axis=2),
                delta.std(axis=2),
            ),
            axis=1,
        )

    raise ValueError(f"Mode fitur tidak dikenal: {mode}")


def _rekap_3_seed(exp_dir, tag_konfig: str) -> None:
    """Mencetak rerata ± simpangan baku jika seed 1, 2, dan 3 sudah tersedia."""
    berkas = [exp_dir / f"{tag_konfig}_seed{s}.json" for s in (1, 2, 3)]
    if not all(p.exists() for p in berkas):
        return

    semua = [json.loads(p.read_text(encoding="utf-8"))["metrik"] for p in berkas]
    print(f"\n=== REKAP BASELINE NON-DL 3 SEED ({tag_konfig}) ===")
    for k in ("val_macro_f1", "val_acc", "val_f1_kipas", "val_f1_pompa", "val_f1_buzzer"):
        vals = [d[k] for d in semua if k in d]
        if vals:
            rerata = float(np.mean(vals))
            std = float(np.std(vals, ddof=1))
            print(f"  {k:16s}: {rerata:.4f} ± {std:.4f}  (seed 1..3: {[round(v, 4) for v in vals]})")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--nama-hasil", choices=["baseline", "non_dl"], default="baseline")
    ap.add_argument(
        "--fitur",
        default=FITUR_DEFAULT,
        choices=["mfcc_dasar", "mfcc_delta_max"],
        help="Ablation fitur: F0=mfcc_dasar (26 fitur), F1=mfcc_delta_max (65 fitur)",
    )
    ap.add_argument(
        "--bobot-kelas",
        default=BOBOT_DEFAULT,
        choices=["none", "balanced"],
        help="Ablation bobot kelas: W0=none, W1=balanced",
    )
    a = ap.parse_args()

    Xtr, ytr, Xva, _, _, _ = data.muat(normalisasi=False, sertakan_uji=False)
    Xtr_f = fitur(Xtr, mode=a.fitur)
    Xva_f = fitur(Xva, mode=a.fitur)

    cw = "balanced" if a.bobot_kelas == "balanced" else None
    pred = np.zeros((len(Xva_f), len(data.LABEL)), dtype=np.int8)

    t0 = time.perf_counter()
    for i in range(len(data.LABEL)):
        diketahui = ytr[:, i] != data.ANOTASI_TIDAK_PASTI
        if not diketahui.any():
            continue
        model = RandomForestClassifier(
            n_estimators=100,
            min_samples_leaf=2,
            class_weight=cw,
            random_state=a.seed,
            n_jobs=1,
        )
        model.fit(Xtr_f[diketahui], ytr[diketahui, i])
        pred[:, i] = model.predict(Xva_f)
    durasi = time.perf_counter() - t0

    base_dir = AKAR / "results" / a.nama_hasil
    base_dir.mkdir(parents=True, exist_ok=True)
    out = base_dir / "pred_val.npy"
    np.save(out, pred, allow_pickle=False)
    evaluate.simpan(a.nama_hasil, "mfcc_rf", a.seed, str(out), durasi, "cpu")

    # Simpan salinan per varian & seed agar hasil ablation dan 3-seed tidak saling menimpa
    tag_konfig = f"fitur-{a.fitur}_bobot-{a.bobot_kelas}"
    exp_dir = base_dir / "eksperimen"
    exp_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(base_dir / "metrics.json", exp_dir / f"{tag_konfig}_seed{a.seed}.json")

    print(f"[BASELINE | {tag_konfig} | seed={a.seed}] jumlah_fitur={Xtr_f.shape[1]} | durasi={durasi:.2f}s")
    _rekap_3_seed(exp_dir, tag_konfig)


if __name__ == "__main__":
    main()
