"""Transformer patch audio Tim 04, jalur trf."""
from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
import numpy as np

AKAR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(AKAR))
from src.protokol import data, evaluate

NIM = Path(__file__).resolve().parent.name
PATCH = (16, 7)
LAJU_BELAJAR = 1e-3
EPOCH = 24
BATCH = 32


class PatchTransformer(nn.Module):
    def __init__(self, bentuk, patch, posisi):
        super().__init__()
        dim = 48
        self.patch = nn.Conv2d(1, dim, kernel_size=patch, stride=patch)
        jumlah_patch = (bentuk[0] // patch[0]) * (bentuk[1] // patch[1])
        layer = nn.TransformerEncoderLayer(
            d_model=dim, nhead=4, dim_feedforward=96, dropout=0.15,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            layer, num_layers=2, norm=nn.LayerNorm(dim), enable_nested_tensor=False,
        )
        self.head = nn.Linear(dim, len(data.LABEL))
        self.posisi = nn.Parameter(torch.empty(1, jumlah_patch, dim)) if posisi else None
        if self.posisi is not None:
            nn.init.trunc_normal_(self.posisi, std=0.02)

    def forward(self, x):
        token = self.patch(x.unsqueeze(1)).flatten(2).transpose(1, 2)
        if self.posisi is not None:
            token = token + self.posisi
        return self.head(self.encoder(token).mean(dim=1))


def latih(model, X, y, seed, lr):
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    generator = torch.Generator().manual_seed(seed)
    model.train()
    for _ in range(EPOCH):
        for idx in torch.randperm(len(X), generator=generator).split(BATCH):
            logits = model(X[idx])
            target = y[idx]
            diketahui = target != data.ANOTASI_TIDAK_PASTI
            loss = F.binary_cross_entropy_with_logits(logits[diketahui], target[diketahui])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()


@torch.inference_mode()
def probabilitas(model, X):
    model.eval()
    batch = (model(x).sigmoid() for x in torch.from_numpy(X).split(BATCH))
    return torch.cat(tuple(batch)).numpy()


def pilih_ambang(prob, label, tersedia):
    ambang = np.full(prob.shape[1], 0.5, dtype=np.float32)
    # Urutan kandidat mengutamakan 0.5 lalu ambang terdekat saat F1 seri.
    kandidat = np.asarray([0.5, 0.45, 0.55, 0.4, 0.6, 0.35, 0.65], dtype=np.float32)
    for k in np.flatnonzero(tersedia):
        diketahui = label[:, k] != data.ANOTASI_TIDAK_PASTI
        positif = label[diketahui, k] == 1
        if not positif.any() or positif.all():
            continue
        pred = prob[diketahui, k, None] >= kandidat
        f1 = 2 * np.sum(pred & positif[:, None], axis=0) / (positif.sum() + pred.sum(axis=0))
        ambang[k] = kandidat[np.argmax(f1)]
    return ambang


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--final", action="store_true", help="Khusus Penjaga Data pada sprint terakhir")
    ap.add_argument("--perangkat", default="cpu laptop")
    ap.add_argument("--lr", type=float, default=LAJU_BELAJAR)
    ap.add_argument("--patch", type=int, nargs=2, default=PATCH, metavar=("MEL", "FRAME"))
    ap.add_argument("--tanpa-posisi", action="store_true")
    a = ap.parse_args()
    patch = tuple(a.patch)
    standar = patch == PATCH and a.lr == LAJU_BELAJAR and not a.tanpa_posisi
    if not np.isfinite(a.lr) or a.lr <= 0:
        ap.error("--lr harus bernilai positif dan hingga")
    if a.final:
        if not standar:
            ap.error("--final memakai konfigurasi standar")
        for _, target, pakai in data.indeks_data():
            y = target[pakai]
            if (y < 0).any() or not ((y == 0).any(axis=0) & (y == 1).any(axis=0)).all():
                ap.error("--final memerlukan anotasi lengkap serta contoh positif dan negatif per label di tiap split")

    torch.set_num_threads(min(torch.get_num_threads(), 4))
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    Xtr, ytr, Xva, yva, Xte, _ = data.muat(sertakan_uji=a.final)
    bentuk = Xtr.shape[1:]
    if any(p < 1 or n % p for p, n in zip(patch, bentuk)):
        ap.error(f"Ukuran patch harus membagi setiap sumbu masukan {bentuk}")
    model = PatchTransformer(bentuk, patch, posisi=not a.tanpa_posisi)
    # Samakan RNG dropout antar-ablation terlepas dari inisialisasi posisi.
    torch.manual_seed(a.seed)
    t0 = time.perf_counter()
    latih(model, torch.from_numpy(Xtr), torch.as_tensor(ytr, dtype=torch.float32), a.seed, a.lr)
    durasi = time.perf_counter() - t0

    tersedia = (ytr != data.ANOTASI_TIDAK_PASTI).any(axis=0)
    prob_val = probabilitas(model, Xva)
    ambang = pilih_ambang(prob_val, yva, tersedia)
    konfigurasi = f"patch-{patch[0]}x{patch[1]}_lr-{a.lr:g}_pos-{int(not a.tanpa_posisi)}"
    relatif = Path(NIM, "eksperimen", konfigurasi, f"seed-{a.seed}")
    if a.final:
        relatif = Path(NIM)
    out = AKAR / "results" / relatif
    out.mkdir(parents=True, exist_ok=True)
    pred_val = out / "pred_val.npy"
    np.save(pred_val, ((prob_val >= ambang) & tersedia).astype(np.int8), allow_pickle=False)
    pred_test = None
    if a.final:
        pred_test = out / "pred_test.npy"
        np.save(pred_test, (probabilitas(model, Xte) >= ambang).astype(np.int8), allow_pickle=False)
    print(f"Konfigurasi: {konfigurasi}, parameter: {sum(p.numel() for p in model.parameters())}")
    print("Ambang validasi:", dict(zip(data.LABEL, [round(float(nilai), 2) for nilai in ambang])))
    evaluate.simpan(str(relatif), "trf", a.seed, str(pred_val), durasi, a.perangkat, pred_test)
    if standar and not a.final:
        tujuan = AKAR / "results" / NIM
        shutil.copyfile(pred_val, tujuan / pred_val.name)
        shutil.copyfile(out / "metrics.json", tujuan / "metrics.json")


if __name__ == "__main__":
    main()
