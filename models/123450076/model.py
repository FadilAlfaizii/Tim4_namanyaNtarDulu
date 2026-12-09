"""Jalur TL: MobileNetV3-Small pralatih ImageNet (torchvision) disetel ulang pada log-mel.

Log-mel terstandar diulang ke 3 kanal agar cocok dengan masukan jaringan pralatih (ukuran asli 64 × T;
versi pertama yang diperbesar 2× memakan ±26 menit per run, melewati anggaran 20 menit protokol). Lapisan klasifikasi
diganti sesuai jumlah keluaran; mendukung ablation Sprint 2:
- L0 / L1 / L1_gradual: fine-tune penuh vs kepala saja (backbone beku) vs unfreeze bertahap.
- A0 / A1: label aksi apa adanya (k <- k) vs koreksi pergeseran (k <- k-2).
- S0 / S1: semua klip vs subset tanpa kipas/pompa/buzzer nyala.
Bobot diunduh sekali (±10 MB) ke cache torch pengguna, tidak di repositori.
"""
from __future__ import annotations

import os

HIPER = {
    "epoch": 8,
    "lr": 5e-4,
    "batch": 32,
    "wd": 1e-4,
    "skala": 1,
    "beku_backbone": True,   # False: L0 (fine-tune penuh), True: L1 (kepala saja), "bertahap": unfreeze bertahap
    "geser_aksi": -2,        # 0: A0 (audio k <- label aksi k), -2: A1 (audio k <- label aksi k-2)
    "tanpa_alat": False,     # False: S0 (semua klip), True: S1 (hanya klip tanpa kipas/pompa/buzzer)
}


def buat(n_kelas: int):
    import torch.nn as nn
    from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

    inti = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.IMAGENET1K_V1)
    inti.classifier[-1] = nn.Linear(inti.classifier[-1].in_features, n_kelas)

    if HIPER["beku_backbone"] in (True, "bertahap"):
        for p in inti.features.parameters():
            p.requires_grad = False

    class TL(nn.Module):
        def __init__(self):
            super().__init__()
            self.inti = inti

        def forward(self, x):
            if x.ndim == 3:
                x = x.unsqueeze(1)
            if HIPER["skala"] != 1:
                x = nn.functional.interpolate(
                    x, scale_factor=HIPER["skala"], mode="bilinear", align_corners=False
                )
            return self.inti(x.repeat(1, 3, 1, 1))

    return TL()


def _siapkan_label_dan_subset(X, y, *, filter_klip: bool):
    import numpy as np
    from src.protokol import data

    mask_tp = getattr(data, "ANOTASI_TIDAK_PASTI", -1)
    y_baru = np.array(y, copy=True)

    if y_baru.ndim != 2 or y_baru.shape[1] < 7:
        return X, y_baru, {"n_total": int(len(X)), "n_dipakai": int(len(X))}

    # Ablation 1 (A0 vs A1): koreksi pergeseran label aksi (audio k <- label aksi k + geser_aksi)
    geser = int(HIPER["geser_aksi"])
    sel_aksi_valid = int((y_baru[:, :4] != mask_tp).sum())
    if geser != 0 and sel_aksi_valid > 0:
        aksi_lama = y_baru[:, :4].copy()
        aksi_geser = np.full_like(aksi_lama, mask_tp)
        if geser < 0 and len(y_baru) > abs(geser):
            aksi_geser[abs(geser) :] = aksi_lama[: -abs(geser)]
        elif geser > 0 and len(y_baru) > geser:
            aksi_geser[:-geser] = aksi_lama[geser:]
        y_baru[:, :4] = aksi_geser

    # Ablation 2 (S0 vs S1): subset klip tanpa alat nyala (kipas=0, pompa=0, buzzer=0)
    mask_tanpa_alat = (y_baru[:, 4:7] == 0).all(axis=1)
    n_tanpa_alat = int(mask_tanpa_alat.sum())
    if filter_klip and HIPER["tanpa_alat"] and n_tanpa_alat > 0:
        X_out, y_out = X[mask_tanpa_alat], y_baru[mask_tanpa_alat]
    else:
        X_out, y_out = X, y_baru

    meta = {
        "n_total": int(len(X)),
        "n_dipakai": int(len(X_out)),
        "n_tanpa_alat": n_tanpa_alat,
        "sel_aksi_valid": sel_aksi_valid,
    }
    return X_out, y_out, meta


def _evaluasi_rinci(y_true, y_pred) -> dict:
    import numpy as np
    from src.protokol import data

    mask_tp = getattr(data, "ANOTASI_TIDAK_PASTI", -1)
    if y_true.ndim != 2 or y_true.shape[1] < 7:
        return {}

    def _f1_grup(yt, yp, cols):
        f1s = []
        for c in cols:
            valid = yt[:, c] != mask_tp
            if not valid.any():
                continue
            yc, pc = yt[valid, c], yp[valid, c]
            denom = int(yc.sum()) + int(pc.sum())
            tp = int(((yc == 1) & (pc == 1)).sum())
            f1s.append(2.0 * tp / denom if denom > 0 else 0.0)
        return round(float(np.mean(f1s)), 6) if f1s else None

    valid_aksi = y_true[:, :4] != mask_tp
    acc_aksi = round(float(np.mean(y_true[:, :4][valid_aksi] == y_pred[:, :4][valid_aksi])), 6) if valid_aksi.any() else None

    mask_bersih = (y_true[:, 4:7] == 0).all(axis=1)
    n_bersih = int(mask_bersih.sum())
    f1_aksi_bersih = _f1_grup(y_true[mask_bersih], y_pred[mask_bersih], [0, 1, 2, 3]) if n_bersih > 0 else None

    return {
        "val_acc_aksi": acc_aksi,
        "val_macro_f1_aksi": _f1_grup(y_true, y_pred, [0, 1, 2, 3]),
        "val_macro_f1_alat": _f1_grup(y_true, y_pred, [4, 5, 6]),
        "val_n_tanpa_alat": n_bersih,
        "val_macro_f1_aksi_tanpa_alat": f1_aksi_bersih,
    }


def jalankan(Xtr, ytr, Xva, yva, Xte, *, seed, latih, cetak="", keluaran=None, kodek=None):
    import numpy as np

    Xtr_s2, ytr_s2, meta_tr = _siapkan_label_dan_subset(Xtr, ytr, filter_klip=True)
    _, yva_s2, meta_va = _siapkan_label_dan_subset(Xva, yva, filter_klip=False)

    model = buat(keluaran or int(ytr.max()) + 1)

    if HIPER["beku_backbone"] == "bertahap":
        ep1 = HIPER["epoch"] // 2
        ep2 = HIPER["epoch"] - ep1
        latih.latih(
            model, Xtr_s2, ytr_s2, Xva, yva_s2, seed=seed,
            epoch=ep1, lr=HIPER["lr"], batch=HIPER["batch"], wd=HIPER["wd"],
            cetak=cetak, kodek=kodek,
        )
        for p in model.inti.features[-3:].parameters():
            p.requires_grad = True
        info = latih.latih(
            model, Xtr_s2, ytr_s2, Xva, yva_s2, seed=seed + 100,
            epoch=ep2, lr=HIPER["lr"] * 0.2, batch=HIPER["batch"], wd=HIPER["wd"],
            cetak=cetak, kodek=kodek,
        )
    else:
        info = latih.latih(
            model, Xtr_s2, ytr_s2, Xva, yva_s2, seed=seed,
            epoch=HIPER["epoch"], lr=HIPER["lr"], batch=HIPER["batch"], wd=HIPER["wd"],
            cetak=cetak, kodek=kodek,
        )

    z_va = latih.prediksi(model, Xva)
    p_va = kodek.dekode(z_va) if kodek else (z_va >= 0.0).astype(np.int8)
    metrik_s2 = _evaluasi_rinci(yva_s2, p_va)

    ablation_nama = os.getenv("ABLATION", "final_L1")
    param_trainable = int(sum(p.numel() for p in model.parameters() if p.requires_grad))
    info.update({
        "ablation": ablation_nama,
        "param_trainable": param_trainable,
        "data_latih": meta_tr,
        "data_val": meta_va,
        **metrik_s2,
    })
    print(
        f"[SPRINT2 | {ablation_nama} | seed={seed}] trainable={param_trainable:,} | "
        f"latih={meta_tr['n_dipakai']}/{meta_tr['n_total']} (tanpa_alat={meta_tr['n_tanpa_alat']}) | "
        f"val_tanpa_alat={meta_va['n_tanpa_alat']} | sel_aksi_valid={meta_va['sel_aksi_valid']} | "
        f"f1_aksi={metrik_s2.get('val_macro_f1_aksi')} | f1_alat={metrik_s2.get('val_macro_f1_alat')}"
    )
    return model, info


# Konfigurasi akhir Sprint 2 (L1: backbone beku + koreksi aksi A1 + semua klip S0)
HIPER.update({
    "epoch": 25,
    "batch": 16,
    "lr": 1e-3,
    "wd": 1e-3,
    "beku_backbone": True,
    "geser_aksi": -2,
    "tanpa_alat": False,
})

# Pemilihan variasi ablation lewat variabel lingkungan ABLATION tanpa mengubah run.py
_ABLATION = os.getenv("ABLATION", "").strip()
if _ABLATION == "L0":
    HIPER.update({"beku_backbone": False, "lr": 5e-4})
elif _ABLATION == "L1":
    HIPER.update({"beku_backbone": True, "lr": 1e-3})
elif _ABLATION == "L1_gradual":
    HIPER.update({"beku_backbone": "bertahap", "lr": 1e-3})
elif _ABLATION == "A0":
    HIPER.update({"geser_aksi": 0})
elif _ABLATION == "A1":
    HIPER.update({"geser_aksi": -2})
elif _ABLATION == "S0":
    HIPER.update({"tanpa_alat": False})
elif _ABLATION == "S1":
    HIPER.update({"tanpa_alat": True})