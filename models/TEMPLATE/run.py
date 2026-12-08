"""Kerangka run.py anggota. Salin folder ini menjadi models/<nim>/ lalu isi bagian MODEL.

    python models/<nim>/run.py --seed 1 [--final]
"""
from __future__ import annotations

import argparse
import sys
from time import perf_counter
from pathlib import Path

import numpy as np

AKAR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(AKAR))
from src.protokol import data, evaluate  # noqa: E402  (protokol tim yang dibekukan)

NIM = Path(__file__).resolve().parent.name     # nama folder = NIM
JALUR = "cnn"                                  # cnn | tl | trf | ae


def latih_dan_prediksi(seed: int, final: bool) -> tuple[np.ndarray, np.ndarray | None]:
    """Kembalikan (pred_val, pred_test|None). Ganti isi fungsi ini dengan model Anda."""
    import torch

    torch.manual_seed(seed)
    np.random.seed(seed)
    Xtr, ytr, Xva, _, Xte, _ = data.muat(sertakan_uji=final)
    # ---- MODEL (contoh minimal; ganti dengan arsitektur jalur Anda) ----
    def ke_tensor(fitur):
        return torch.as_tensor(fitur, dtype=torch.float32).flatten(start_dim=1)

    X, y = ke_tensor(Xtr), torch.as_tensor(ytr, dtype=torch.float32)
    model = torch.nn.Linear(X.shape[1], len(data.LABEL))
    opt = torch.optim.SGD(model.parameters(), lr=0.01)       # tulis alasan pilihan optimizer di catatan.md
    for _ in range(2):
        for i in range(0, len(X), 128):
            target = y[i:i + 128]
            diketahui = target != data.ANOTASI_TIDAK_PASTI
            if not diketahui.any():
                continue
            opt.zero_grad()
            logit = model(X[i:i + 128])
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logit[diketahui], target[diketahui])
            loss.backward()
            opt.step()
    tersedia = (ytr != data.ANOTASI_TIDAK_PASTI).any(axis=0)

    def prediksi(fitur):
        logit = model(ke_tensor(fitur)).numpy()
        return ((logit >= 0) & tersedia).astype(np.int8)

    model.eval()
    with torch.no_grad():
        pred_val = prediksi(Xva)
        pred_test = prediksi(Xte) if Xte is not None else None
    return pred_val, pred_test


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--final", action="store_true", help="sprint terakhir: evaluasi data uji sekali")
    ap.add_argument("--perangkat", default="cpu laptop")
    a = ap.parse_args()
    t0 = perf_counter()
    pred_val, pred_test = latih_dan_prediksi(a.seed, a.final)
    durasi = perf_counter() - t0
    out = AKAR / "results" / NIM
    out.mkdir(parents=True, exist_ok=True)
    val_path = out / "pred_val.npy"
    np.save(val_path, pred_val, allow_pickle=False)
    test_path = None
    if pred_test is not None:
        test_path = out / "pred_test.npy"
        np.save(test_path, pred_test, allow_pickle=False)
    evaluate.simpan(NIM, JALUR, a.seed, val_path, durasi, a.perangkat, test_path)


if __name__ == "__main__":
    main()
