"""Buat ringkasan F1 dan matriks aksi dari prediksi validasi komparasi tim."""
from __future__ import annotations

import json

import numpy as np

from src.common.manifest import AKAR
from src.protokol import data, evaluate


def kode_aksi(y: np.ndarray) -> np.ndarray:
    jumlah = y.sum(axis=1)
    return np.where(jumlah == 0, 0, np.where(jumlah == 1, y.argmax(axis=1) + 1, len(data.AKSI) + 1))


def main() -> None:
    hasil = AKAR / "results"
    ringkasan = json.loads((hasil / "komparasi_sprint2.json").read_text(encoding="utf-8"))
    _, (_, y, pakai) = data.indeks_data(sertakan_uji=False)
    y_val = y[pakai]
    jumlah_aksi = len(data.AKSI)
    diketahui = (y_val[:, :jumlah_aksi] != data.ANOTASI_TIDAK_PASTI).all(axis=1)
    benar = kode_aksi(y_val[diketahui, :jumlah_aksi])
    kelas = ("diam", *data.AKSI, "beberapa aksi")
    baris = [
        "# Analisis kesalahan Sprint 2", "",
        "Analisis memakai prediksi validasi dari seed terakhir tiap metode. "
        "Empat keluaran aksi dapat aktif bersamaan, sehingga prediksi beberapa aksi memiliki kolom tersendiri. "
        "Semua keluaran aksi nonaktif dihitung sebagai diam.", "",
    ]
    hash_aktif = data.data_hash()
    for nama, daftar in ringkasan.items():
        rekaman = daftar[-1]
        pred = np.load(hasil / nama / "pred_val.npy", allow_pickle=False)
        skor = evaluate.metrik(y_val, pred)
        if rekaman["data_hash"] != hash_aktif or any(
            rekaman["metrik"][f"val_{k}"] != round(v, 6) for k, v in skor.items()
        ):
            raise ValueError(f"Prediksi {nama} tidak cocok dengan komparasi")
        tebakan = kode_aksi(pred[diketahui, :jumlah_aksi])
        matriks = np.zeros((len(kelas), len(kelas)), dtype=int)
        np.add.at(matriks, (benar, tebakan), 1)
        f1 = {label: f"{skor[f'f1_{label}']:.4f}" if f"f1_{label}" in skor else "—" for label in data.LABEL}
        baris.extend([
            f"## {nama} (seed {rekaman['seed']})", "",
            "F1 per label — " + ", ".join(f"{label} {nilai}" for label, nilai in f1.items()) + ".", "",
            "| Benar / prediksi | " + " | ".join(kelas) + " |",
            "|" + "---|" * (len(kelas) + 1),
        ])
        baris.extend(f"| {label} | " + " | ".join(map(str, nilai)) + " |"
                     for label, nilai in zip(kelas, matriks))
        baris.append("")
    out = AKAR / "reports" / "analisis_sprint2.md"
    out.write_text("\n".join(baris), encoding="utf-8")
    print("analisis ->", out.relative_to(AKAR))


if __name__ == "__main__":
    main()
