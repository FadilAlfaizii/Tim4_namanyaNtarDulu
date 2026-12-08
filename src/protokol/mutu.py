"""Audit mutu & uji geser lonjakan bunyi Tim 04 (tanpa memakai model)."""
from __future__ import annotations

import json

import numpy as np
from scipy.stats import rankdata

from src.protokol import data


def _auroc(y_true: list[int], y_score: list[float]) -> float:
    """Hitung AUROC via peringkat Mann-Whitney U tanpa dependensi luar."""
    yt = np.asarray(y_true, dtype=np.int8)
    ys = np.asarray(y_score, dtype=np.float64)
    pos = yt == 1
    n_pos = int(pos.sum())
    n_neg = len(yt) - n_pos
    peringkat = rankdata(ys)
    return float((peringkat[pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def skor_lonjakan(audio: np.ndarray) -> float:
    """Rasio energi puncak blok 50 ms terhadap median energi 1 detik."""
    blok = audio[: (len(audio) // 800) * 800].reshape(-1, 800)
    rms = np.sqrt(np.mean(blok.astype(np.float64) ** 2, axis=1)) + 1e-12
    return float(np.max(rms) / np.median(rms))


def uji_geser_lonjakan(rentang: range = range(-2, 5)) -> dict[int, dict[str, float | int]]:
    """Hitung AUROC lonjakan energi membedakan 'ada aksi' vs 'diam' pada kondisi tanpa alat."""
    jendela = data.ekstrak()
    peta = data.peta_aksi_kondisi()
    per_kondisi: dict[int, list[float]] = {}
    tanpa_alat: set[int] = set()
    for j in jendela:
        per_kondisi.setdefault(j.kondisi, []).append(skor_lonjakan(j.audio))
        if sum(j.target_alat) == 0:
            tanpa_alat.add(j.kondisi)

    hasil: dict[int, dict[str, float | int]] = {}
    for g in rentang:
        y_true, y_score = [], []
        for k in sorted(tanpa_alat):
            teks = peta.get(k - g)
            if teks is None:
                continue
            y_true.append(0 if teks == "diam" else 1)
            y_score.append(max(per_kondisi[k]))
        hasil[g] = {
            "n": len(y_true),
            "auroc": round(_auroc(y_true, y_score), 4),
        }
    return hasil


if __name__ == "__main__":
    print(json.dumps(uji_geser_lonjakan(), indent=2))