"""Model CNN 2D untuk klasifikasi multi-label peristiwa suara di meja (Tim 04).
NIM: 123450044

Penggunaan:
    python models/123450044/run.py --seed 1 [--final] [--ablation none|tanpa_earlystop|tanpa_dropout|tanpa_bn]
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np

AKAR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(AKAR))
from src.protokol import data, evaluate  # noqa: E402

NIM = Path(__file__).resolve().parent.name
JALUR = "cnn"
KELAS_AKSI_5 = ("diam", "buka pintu kotak", "tutup pintu kotak", "ketuk meja 3 kali", "letakkan gelas")


def bangun_model(num_classes: int = 7, dropout: float = 0.3, use_bn: bool = True):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class AudioCNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1)
            self.bn1 = nn.BatchNorm2d(16) if use_bn else nn.Identity()
            self.pool1 = nn.MaxPool2d(2, 2)

            self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
            self.bn2 = nn.BatchNorm2d(32) if use_bn else nn.Identity()
            self.pool2 = nn.MaxPool2d(2, 2)

            self.conv3 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
            self.bn3 = nn.BatchNorm2d(64) if use_bn else nn.Identity()
            self.pool3 = nn.AdaptiveAvgPool2d((2, 2))

            self.dropout = nn.Dropout(dropout)
            self.fc = nn.Linear(64 * 2 * 2, num_classes)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = self.pool1(F.relu(self.bn1(self.conv1(x))))
            x = self.pool2(F.relu(self.bn2(self.conv2(x))))
            x = self.pool3(F.relu(self.bn3(self.conv3(x))))
            x = torch.flatten(x, 1)
            x = self.dropout(x)
            return self.fc(x)

    return AudioCNN()


def latih_dan_prediksi(
    seed: int, final: bool, ablation: str = "none"
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray, int, float]:
    """Latih AudioCNN dan kembalikan (pred_val, pred_test|None, logit_val, n_param, latensi_ms)."""
    import torch
    import torch.nn.functional as F

    torch.set_num_threads(min(torch.get_num_threads(), 4))
    torch.manual_seed(seed)
    np.random.seed(seed)
    Xtr, ytr, Xva, _, Xte, _ = data.muat(sertakan_uji=final)

    pakai_bn = ablation != "tanpa_bn"
    dropout_rate = 0.0 if ablation == "tanpa_dropout" else 0.3
    pakai_earlystop = ablation != "tanpa_earlystop"

    def ke_tensor(X: np.ndarray) -> torch.Tensor:
        return torch.tensor(np.asarray(X, dtype=np.float32)).unsqueeze(1)

    X_train = ke_tensor(Xtr)
    y_train = torch.as_tensor(ytr, dtype=torch.float32)

    model = bangun_model(num_classes=len(data.LABEL), dropout=dropout_rate, use_bn=pakai_bn)
    n_param = sum(p.numel() for p in model.parameters() if p.requires_grad)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=25, eta_min=3e-4) if pakai_earlystop else None

    batch_size = 32
    epochs = 25
    best_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    no_improve = 0
    patience = 6

    model.train()
    for _ in range(epochs):
        perm = torch.randperm(len(X_train))
        running_loss = 0.0
        n_batches = 0
        for i in range(0, len(X_train), batch_size):
            idx = perm[i:i + batch_size]
            opt.zero_grad()
            out = model(X_train[idx])
            target = y_train[idx]
            diketahui = target != data.ANOTASI_TIDAK_PASTI
            loss = F.binary_cross_entropy_with_logits(out[diketahui], target[diketahui])
            loss.backward()
            opt.step()
            running_loss += float(loss.item())
            n_batches += 1

        if sched is not None:
            sched.step()

        epoch_loss = running_loss / max(n_batches, 1)
        if pakai_earlystop:
            if epoch_loss < best_loss - 1e-4:
                best_loss = epoch_loss
                best_state = copy.deepcopy(model.state_dict())
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= patience:
                    break

    if pakai_earlystop:
        model.load_state_dict(best_state)

    model.eval()
    X_val_t = ke_tensor(Xva)
    with torch.no_grad():
        t_inf0 = time.perf_counter()
        val_logits_t = model(X_val_t)
        latensi_ms = ((time.perf_counter() - t_inf0) * 1000.0) / max(len(Xva), 1)
        logit_val = val_logits_t.cpu().numpy().astype(np.float32)
        pred_val = (logit_val >= 0).astype(np.int8)
        for c in range(len(data.LABEL)):
            if (ytr[:, c] == data.ANOTASI_TIDAK_PASTI).all():
                pred_val[:, c] = 0

        if Xte is not None:
            test_logits = model(ke_tensor(Xte)).cpu().numpy()
            pred_test = (test_logits >= 0).astype(np.int8)
            for c in range(len(data.LABEL)):
                if (ytr[:, c] == data.ANOTASI_TIDAK_PASTI).all():
                    pred_test[:, c] = 0
        else:
            pred_test = None

    return pred_val, pred_test, logit_val, n_param, latensi_ms


def evaluasi_ablation_sprint2(seed: int = 1) -> dict:
    """Jalankan ablation khusus Sprint 2:
    1. A0 vs A1: Koreksi label aksi (+2 kondisi) dari arsip sesi (1 seed).
    2. S0 vs S1: Semua klip validasi vs subset tanpa alat nyala (1 seed).
    """
    import torch
    import torch.nn.functional as F

    jendela = data.ekstrak()
    peta_aksi_kondisi = {j.kondisi: j.aksi_isyarat for j in jendela}
    grup_latih, grup_val, _ = data.grup_split()

    def jalankan_aksi(geser: int) -> dict:
        torch.manual_seed(seed)
        np.random.seed(seed)
        X_tr, y_tr, X_va, y_va = [], [], [], []
        for j in jendela:
            kode_target = j.kondisi - geser
            if kode_target not in peta_aksi_kondisi:
                continue
            label_str = peta_aksi_kondisi[kode_target]
            if label_str not in KELAS_AKSI_5:
                continue
            y_idx = KELAS_AKSI_5.index(label_str)
            if j.ulangan in grup_latih:
                X_tr.append(j.audio)
                y_tr.append(y_idx)
            elif j.ulangan in grup_val:
                X_va.append(j.audio)
                y_va.append(y_idx)

        mel_tr = data._log_mel(np.stack(X_tr))
        mel_va = data._log_mel(np.stack(X_va))
        rata = mel_tr.mean(axis=(0, 2), dtype=np.float64, keepdims=True)
        sd = mel_tr.std(axis=(0, 2), dtype=np.float64, keepdims=True).clip(min=1e-6)
        mel_tr = ((mel_tr - rata) / sd).astype(np.float32)
        mel_va = ((mel_va - rata) / sd).astype(np.float32)

        Xt = torch.tensor(mel_tr).unsqueeze(1)
        yt = torch.tensor(y_tr, dtype=torch.long)
        Xv = torch.tensor(mel_va).unsqueeze(1)
        yv = np.asarray(y_va, dtype=np.int64)

        mdl = bangun_model(num_classes=len(KELAS_AKSI_5), dropout=0.3, use_bn=True)
        opt = torch.optim.AdamW(mdl.parameters(), lr=0.003, weight_decay=1e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=25, eta_min=3e-4)
        mdl.train()
        for _ in range(25):
            perm = torch.randperm(len(Xt))
            for i in range(0, len(Xt), 32):
                idx = perm[i:i + 32]
                opt.zero_grad()
                loss = F.cross_entropy(mdl(Xt[idx]), yt[idx])
                loss.backward()
                opt.step()
            sched.step()

        mdl.eval()
        with torch.no_grad():
            pred = mdl(Xv).argmax(dim=1).cpu().numpy()

        acc = float((pred == yv).mean())
        f1_per_kelas = []
        for c in range(len(KELAS_AKSI_5)):
            tp = int(((yv == c) & (pred == c)).sum())
            denom = int((yv == c).sum() + (pred == c).sum())
            f1_per_kelas.append((2.0 * tp / denom) if denom > 0 else 0.0)
        return {
            "geser": geser,
            "n_latih": len(yv_tr := y_tr),
            "n_val": len(yv),
            "aksi_acc": round(acc, 4),
            "aksi_macro_f1": round(float(np.mean(f1_per_kelas)), 4),
        }

    hasil_a0 = jalankan_aksi(geser=0)
    hasil_a1 = jalankan_aksi(geser=2)

    # Ablation 2: Subset tanpa alat nyala (S1) vs semua klip validasi (S0)
    _, ytr, _, yva, _, _ = data.muat(sertakan_uji=False)
    pred_val, _, _, _, _ = latih_dan_prediksi(seed=seed, final=False, ablation="none")
    idx_alat = [4, 5, 6]  # kipas, pompa, buzzer
    tanpa_alat = (yva[:, idx_alat].sum(axis=1) == 0)
    dengan_alat = ~tanpa_alat

    acc_s0 = float((pred_val[:, idx_alat] == yva[:, idx_alat]).mean())
    acc_s1 = float((pred_val[tanpa_alat][:, idx_alat] == yva[tanpa_alat][:, idx_alat]).mean())
    fpr_s1 = float((pred_val[tanpa_alat][:, idx_alat] == 1).mean())
    acc_dengan_alat = float((pred_val[dengan_alat][:, idx_alat] == yva[dengan_alat][:, idx_alat]).mean())

    return {
        "ablation_aksi_geser": {"A0_tanpa_geser": hasil_a0, "A1_geser_plus2": hasil_a1},
        "ablation_subset_alat": {
            "S0_semua_klip": {"n": int(len(yva)), "acc_alat": round(acc_s0, 4)},
            "S1_tanpa_alat": {
                "n": int(tanpa_alat.sum()),
                "acc_alat": round(acc_s1, 4),
                "false_positive_rate": round(fpr_s1, 4),
            },
            "S2_dengan_alat_aktif": {"n": int(dengan_alat.sum()), "acc_alat": round(acc_dengan_alat, 4)},
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--final", action="store_true", help="sprint terakhir: evaluasi data uji sekali")
    ap.add_argument("--perangkat", default="cpu laptop")
    ap.add_argument(
        "--ablation",
        choices=["none", "tanpa_earlystop", "tanpa_dropout", "tanpa_bn", "sprint2_studi"],
        default="none",
    )
    a = ap.parse_args()

    if a.ablation == "sprint2_studi":
        ringkasan = evaluasi_ablation_sprint2(seed=a.seed)
        print(json.dumps(ringkasan, indent=2))
        return

    t0 = time.time()
    pred_val, pred_test, logit_val, n_param, latensi_ms = latih_dan_prediksi(a.seed, a.final, a.ablation)
    durasi = time.time() - t0
    out = AKAR / "results" / NIM
    out.mkdir(parents=True, exist_ok=True)
    val_path = out / "pred_val.npy"
    np.save(val_path, np.asarray(pred_val), allow_pickle=False)
    np.save(out / "logit_val.npy", np.asarray(logit_val), allow_pickle=False)
    test_path = None
    if pred_test is not None:
        test_path = out / "pred_test.npy"
        np.save(test_path, np.asarray(pred_test), allow_pickle=False)

    evaluate.simpan(NIM, JALUR, a.seed, str(val_path), durasi, a.perangkat, str(test_path) if test_path else None)
    (out / "tambahan.json").write_text(
        json.dumps({"parameter": n_param, "latensi_ms": round(latensi_ms, 3)}, indent=2) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
