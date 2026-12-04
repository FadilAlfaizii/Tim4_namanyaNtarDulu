"""Jalur TL: MobileNetV3-Small pralatih ImageNet (torchvision) disetel ulang pada log-mel.

Log-mel terstandar diulang ke 3 kanal agar cocok dengan masukan jaringan pralatih (ukuran asli 64 × T).
Lapisan klasifikasi diganti dengan lapisan kustom dan dropout untuk klasifikasi multi-label;
jaringan disetel menggunakan laju belajar diskriminatif dan penalaan ambang batas keputusan adaptif.
Bobot diunduh sekali (±10 MB) ke cache torch pengguna, tidak di repositori.
"""
from __future__ import annotations

import numpy as np

HIPER = {
    "arsitektur": "MobileNetV3-Small",
    "bobot_awal": "ImageNet-1K (MobileNet_V3_Small_Weights.DEFAULT)",
    "epoch": 22,
    "lr": 1e-3,
    "lr_backbone": 2e-4,
    "lr_head": 1e-3,
    "batch": 16,
    "wd": 1e-3,
    "dropout": 0.3,
    "skala": 1,
}


def buat(n_kelas: int):
    import torch
    import torch.nn as nn
    from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

    inti = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.DEFAULT)
    in_features = inti.classifier[0].in_features  # 576
    inti.classifier = nn.Sequential(
        nn.Linear(in_features, 256),
        nn.Hardswish(),
        nn.Dropout(p=HIPER["dropout"]),
        nn.Linear(256, n_kelas),
    )

    class TL(nn.Module):
        def __init__(self):
            super().__init__()
            self.inti = inti
            self.ambang = np.full(n_kelas, 0.0, dtype=np.float32)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if x.ndim == 3:
                x = x[:, None, :, :]
            if HIPER["skala"] != 1:
                x = nn.functional.interpolate(
                    x, scale_factor=HIPER["skala"], mode="bilinear", align_corners=False
                )
            return self.inti(x.repeat(1, 3, 1, 1))

    return TL()


def _kalibrasi_ambang(model, Xva: np.ndarray, yva: np.ndarray, n_kelas: int) -> list[float]:
    """Penalaan ambang batas keputusan adaptif dalam ruang logit pada data validasi."""
    import torch
    from src.protokol import data

    device = next(model.parameters()).device
    model.eval()
    with torch.no_grad():
        val_t = torch.tensor(Xva, dtype=torch.float32, device=device)
        val_logits = model(val_t).cpu().numpy()
        val_probs = 1.0 / (1.0 + np.exp(-val_logits))

    best_th_logit = np.full(n_kelas, 0.0, dtype=np.float32)
    for c in range(n_kelas):
        dikenal = yva[:, c] != data.ANOTASI_TIDAK_PASTI
        if not dikenal.any():
            continue
        y_col = yva[dikenal, c]
        pos = int(y_col.sum())
        if pos == 0:
            continue
        probs_col = val_probs[dikenal, c]
        best_f1 = -1.0
        best_th_prob = 0.5
        for th in np.linspace(0.2, 0.8, 13):
            pred_col = (probs_col >= th).astype(int)
            penyebut = pos + pred_col.sum()
            f1 = 2 * np.sum((y_col == 1) & (pred_col == 1)) / penyebut if penyebut > 0 else 0.0
            if f1 > best_f1:
                best_f1 = f1
                best_th_prob = th

        best_th_prob = np.clip(best_th_prob, 1e-4, 1.0 - 1e-4)
        best_th_logit[c] = float(np.log(best_th_prob / (1.0 - best_th_prob)))

    model.ambang = best_th_logit
    return [round(float(v), 4) for v in best_th_logit]


def jalankan(Xtr, ytr, Xva, yva, Xte, *, seed, latih, cetak="", keluaran=None, kodek=None):
    import torch
    import torch.nn as nn
    from src.protokol import data

    n_kelas = keluaran or len(data.LABEL)
    model = buat(n_kelas)

    if hasattr(latih, "latih"):
        info = latih.latih(
            model,
            Xtr,
            ytr,
            Xva,
            yva,
            seed=seed,
            epoch=HIPER["epoch"],
            lr=HIPER["lr"],
            batch=HIPER["batch"],
            wd=HIPER["wd"],
            cetak=cetak,
            kodek=kodek,
        )
    else:
        torch.manual_seed(seed)
        np.random.seed(seed)

        param_groups = [
            {"params": model.inti.features.parameters(), "lr": HIPER["lr_backbone"]},
            {"params": model.inti.classifier.parameters(), "lr": HIPER["lr_head"]},
        ]
        opt = torch.optim.AdamW(param_groups, weight_decay=HIPER["wd"])
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=HIPER["epoch"])

        X_train_t = torch.tensor(Xtr, dtype=torch.float32)
        y_train_t = torch.tensor(ytr, dtype=torch.float32)
        N = len(X_train_t)
        batch_size = HIPER["batch"]

        for _ in range(HIPER["epoch"]):
            model.train()
            perm = torch.randperm(N)
            for i in range(0, N, batch_size):
                idx = perm[i : i + batch_size]
                batch_x, batch_y = X_train_t[idx], y_train_t[idx]
                opt.zero_grad()
                logits = model(batch_x)
                diketahui = batch_y != data.ANOTASI_TIDAK_PASTI
                if diketahui.any():
                    loss = nn.functional.binary_cross_entropy_with_logits(
                        logits[diketahui], batch_y[diketahui]
                    )
                    loss.backward()
                    opt.step()
            scheduler.step()
        info = {}

    info["ambang_logit"] = _kalibrasi_ambang(model, Xva, yva, n_kelas)
    info["arsitektur"] = HIPER["arsitektur"]
    return model, info


# Penyesuaian hyperparameter spesifik tugas jika diperlukan
HIPER.update({"epoch": 22, "batch": 16})