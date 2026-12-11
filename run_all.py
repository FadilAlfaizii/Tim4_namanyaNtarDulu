"""Satu perintah reproduksi tim.

    python run_all.py [--seeds 1 2 3] [--final] [--hanya <nim> ...]

Menjalankan baseline Tim 04 dan ``models/<nim>/run.py`` setiap anggota untuk tiap seed, lalu
merakit ``reports/hasil_komparasi.md`` dari ``results/*/metrics.json`` dan
``results/*/tambahan.json`` bila tersedia. Skor dari beberapa seed diringkas sebagai
rata-rata dan simpangan baku sampel.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path

from src.protokol import data, evaluate

AKAR = Path(__file__).resolve().parent


def jalankan(perintah: list[str]) -> None:
    print("$", " ".join(perintah), flush=True)
    env = os.environ.copy()
    env.pop("ABLATION", None)
    env["PROTOKOL_GESER"] = str(data.GESER_ISYARAT)
    subprocess.run(perintah, check=True, cwd=AKAR, env=env)


def baca(folder: str, seed: int, hash_aktif: str, final: bool = False) -> tuple[dict, dict]:
    hasil = AKAR / "results" / folder
    metrik = json.loads((hasil / "metrics.json").read_text(encoding="utf-8"))
    if metrik.get("seed") != seed or metrik.get("data_hash") != hash_aktif:
        raise ValueError(f"Seed atau hash hasil {folder} berbeda dari run yang diminta")
    test_path = str(hasil / "pred_test.npy") if final else None
    skor, ukuran = evaluate.nilai(str(hasil / "pred_val.npy"), test_path)
    if metrik.get("metrik") != {k: round(v, 6) for k, v in skor.items()} or any(
        metrik.get(k) != v for k, v in ukuran.items()
    ):
        raise ValueError(f"Metrik {folder} seed {seed} tidak sesuai dengan prediksi tersimpan")
    tambahan = hasil / "tambahan.json"
    return metrik, json.loads(tambahan.read_text(encoding="utf-8")) if tambahan.exists() else {}


def ringkas(nilai: list[float]) -> str:
    if not nilai:
        return "—"
    if len(nilai) == 1:
        return f"{nilai[0]:.4f}"
    return f"{statistics.mean(nilai):.4f} ± {statistics.stdev(nilai):.4f}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--hanya", nargs="*", default=None, help="NIM tertentu saja")
    ap.add_argument("--tanpa-baseline", action="store_true")
    a = ap.parse_args()
    if len(set(a.seeds)) != len(a.seeds):
        ap.error("--seeds harus berisi seed unik")
    os.environ["PROTOKOL_GESER"] = str(data.GESER_ISYARAT)
    hash_aktif = data.data_hash()

    per_seed: dict[str, list[tuple[dict, dict]]] = {}
    if not a.tanpa_baseline:
        acuan = ["--fitur", "mfcc_dasar", "--bobot-kelas", "none"]
        for nama, opsi in (("baseline", acuan), ("non_dl", [])):
            for seed in a.seeds:
                jalankan([sys.executable, "-m", "src.protokol.baseline", "--seed", str(seed),
                          "--nama-hasil", nama, *opsi])
                per_seed.setdefault(nama, []).append(baca(nama, seed, hash_aktif))
    anggota = sorted(p for p in (AKAR / "models").iterdir() if p.is_dir() and (p / "run.py").exists()
                     and p.name != "TEMPLATE" and (a.hanya is None or p.name in a.hanya))
    for m in anggota:
        for i, s in enumerate(a.seeds):
            perintah = [sys.executable, str(m / "run.py"), "--seed", str(s)]
            final = a.final and i == len(a.seeds) - 1
            if final:
                perintah.append("--final")
            jalankan(perintah)
            per_seed.setdefault(m.name, []).append(baca(m.name, s, hash_aktif, final))

    baris = [
        "| NIM | Model | seed | val_acc | val_macro_f1 | test_acc | parameter | latensi (ms) | durasi (s) | perangkat |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    kelas = ["| NIM / metode | " + " | ".join(data.LABEL) + " |",
             "|" + "---|" * (len(data.LABEL) + 1)]
    nama_model = {"baseline": "MFCC dasar + RF", "non_dl": "MFCC delta/maks + RF berbobot"}
    for nama, daftar in per_seed.items():
        terakhir, tambahan = daftar[-1]
        seeds = ",".join(str(hasil["seed"]) for hasil, _ in daftar)
        acc = ringkas([hasil["metrik"]["val_acc"] for hasil, _ in daftar if "val_acc" in hasil["metrik"]])
        f1 = ringkas([hasil["metrik"]["val_macro_f1"] for hasil, _ in daftar if "val_macro_f1" in hasil["metrik"]])
        uji = terakhir["metrik"].get("test_acc")
        test_acc = f"{uji:.4f}" if uji is not None else "—"
        baris.append(
            f"| {nama} | {nama_model.get(nama, terakhir['model'])} | {seeds} | {acc} | {f1} | {test_acc} | "
            f"{tambahan.get('parameter', '—')} | {tambahan.get('latensi_ms', '—')} | "
            f"{ringkas([hasil['durasi_detik'] for hasil, _ in daftar])} | {terakhir.get('perangkat', '')} |"
        )
        f1_kelas = [ringkas([m["metrik"][k] for m, _ in daftar if k in m["metrik"]])
                    for k in (f"val_f1_{label}" for label in data.LABEL)]
        kelas.append(f"| {nama} | " + " | ".join(f1_kelas) + " |")
    (AKAR / "reports").mkdir(exist_ok=True)
    out = AKAR / "reports" / "hasil_komparasi.md"
    keterangan = (
        f"Hash protokol aktif `{hash_aktif}`. Skor validasi dan durasi memakai rerata ± "
        "simpangan baku sampel antar-seed. `val_acc` adalah akurasi per label yang diketahui. "
        "Durasi mengikuti cakupan pengukuran masing-masing runner. Perangkat, parameter, latensi, "
        "dan metrik uji (jika diizinkan) berasal dari seed terakhir. "
        "[Metrik per seed](../results/komparasi_sprint2.json).\n\n"
    )
    riwayat = {nama: [hasil for hasil, _ in daftar] for nama, daftar in per_seed.items()}
    (AKAR / "results" / "komparasi_sprint2.json").write_text(
        json.dumps(riwayat, indent=2) + "\n", encoding="utf-8",
    )
    out.write_text("# Hasil komparasi (dibangkitkan run_all.py)\n\n" + keterangan
                   + "\n".join(baris) + "\n\n## F1 per kelas\n\n"
                   + "\n".join(kelas) + "\n", encoding="utf-8")
    print("tabel komparasi ->", out.relative_to(AKAR))


if __name__ == "__main__":
    main()
