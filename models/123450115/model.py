"""Model Transformer patch untuk log-mel Tim 04."""
from __future__ import annotations

import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from src.protokol import data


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


def latih(model, X, y, seed, lr, bobot_aksi):
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    generator = torch.Generator().manual_seed(seed)
    bobot = torch.ones(y.shape[1])
    if bobot_aksi:
        aksi = y[:, :len(data.AKSI)]
        positif = (aksi == 1).sum(dim=0).clamp_min(1)
        negatif = (aksi == 0).sum(dim=0).clamp_min(1)
        bobot[:len(data.AKSI)] = (negatif / positif).sqrt()
    model.train()
    for _ in range(EPOCH):
        for idx in torch.randperm(len(X), generator=generator).split(BATCH):
            logits = model(X[idx])
            target = y[idx]
            diketahui = target != data.ANOTASI_TIDAK_PASTI
            if not diketahui.any():
                continue
            loss = F.binary_cross_entropy_with_logits(
                logits[diketahui], target[diketahui],
                pos_weight=bobot.expand_as(target)[diketahui],
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()


@torch.inference_mode()
def prediksi(model, X):
    model.eval()
    batch = (model(x) for x in torch.from_numpy(X).split(BATCH))
    return torch.cat(tuple(batch)).numpy()


def probabilitas(logit):
    return torch.from_numpy(logit).sigmoid().numpy()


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


def jalankan(Xtr, ytr, *, seed, lr, patch, posisi, bobot_aksi):
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    torch.manual_seed(seed)
    model = PatchTransformer(Xtr.shape[1:], patch, posisi=posisi)
    # Samakan RNG dropout antar-ablation terlepas dari inisialisasi posisi.
    torch.manual_seed(seed)
    t0 = time.perf_counter()
    latih(model, torch.from_numpy(Xtr), torch.as_tensor(ytr, dtype=torch.float32), seed, lr, bobot_aksi)
    return model, time.perf_counter() - t0
