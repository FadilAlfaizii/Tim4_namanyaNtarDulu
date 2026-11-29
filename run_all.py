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
import statistics
import subprocess
import sys
from pathlib import Path

AKAR = Path(__file__).resolve().parent


def jalankan(perintah: list[str]) -> None:
    print("$", " ".join(perintah), flush=True)
    subprocess.run(perintah, check=True, cwd=AKAR)


def baca(folder: str) -> tuple[dict, dict]:
    hasil = AKAR / "results" / folder
    metrik = json.loads((hasil / "metrics.json").read_text(encoding="utf-8"))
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

    if not a.tanpa_baseline:
        jalankan([sys.executable, "-m", "src.protokol.baseline", "--seed", "2026"])
    anggota = sorted(p for p in (AKAR / "models").iterdir() if p.is_dir() and (p / "run.py").exists()
                     and p.name != "TEMPLATE" and (a.hanya is None or p.name in a.hanya))
    per_seed: dict[str, list[tuple[dict, dict]]] = {}
    for m in anggota:
        for i, s in enumerate(a.seeds):
            perintah = [sys.executable, str(m / "run.py"), "--seed", str(s)]
            if a.final and i == len(a.seeds) - 1:
                perintah.append("--final")
            jalankan(perintah)
            per_seed.setdefault(m.name, []).append(baca(m.name))

    for path in (AKAR / "results").glob("*/metrics.json"):
        nama = path.parent.name
        if nama not in per_seed:
            per_seed[nama] = [baca(nama)]

    baris = [
        "| NIM | Model | seed | val_acc | val_macro_f1 | test_acc | parameter | latensi (ms) | durasi (s) | perangkat |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for nama in sorted(per_seed, key=lambda nama: (nama != "baseline", nama)):
        daftar = per_seed[nama]
        terakhir, tambahan = daftar[-1]
        seeds = ",".join(str(hasil["seed"]) for hasil, _ in daftar)
        acc = ringkas([hasil["metrik"]["val_acc"] for hasil, _ in daftar if "val_acc" in hasil["metrik"]])
        f1 = ringkas([hasil["metrik"]["val_macro_f1"] for hasil, _ in daftar if "val_macro_f1" in hasil["metrik"]])
        uji = terakhir["metrik"].get("test_acc")
        test_acc = f"{uji:.4f}" if uji is not None else "—"
        baris.append(
            f"| {nama} | {terakhir.get('model', '')} | {seeds} | {acc} | {f1} | {test_acc} | "
            f"{tambahan.get('parameter', '—')} | {tambahan.get('latensi_ms', '—')} | "
            f"{terakhir.get('durasi_detik', 0):.1f} | {terakhir.get('perangkat', '')} |"
        )
    (AKAR / "reports").mkdir(exist_ok=True)
    out = AKAR / "reports" / "hasil_komparasi.md"
    keterangan = (
        "Skor validasi diringkas dari seed yang tersedia. Durasi, perangkat, dan metrik uji "
        "diambil dari run terakhir. Cakupan label dan F1 per kelas tercatat di "
        "`results/<nim>/metrics.json`.\n\n"
    )
    out.write_text("# Hasil komparasi (dibangkitkan run_all.py)\n\n" + keterangan
                   + "\n".join(baris) + "\n", encoding="utf-8")
    print("tabel komparasi ->", out.relative_to(AKAR))


if __name__ == "__main__":
    main()
