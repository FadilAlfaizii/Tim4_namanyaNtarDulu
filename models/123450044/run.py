"""Model CNN 2D untuk klasifikasi multi-label peristiwa suara di meja (Tim 04).
NIM: 123450044

Penggunaan:
    python models/123450044/run.py --seed 1 [--final] [--ablation none|tanpa_dropout|tanpa_bn]
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

AKAR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(AKAR))
from src.protokol import data  # noqa: E402

NIM = Path(__file__).resolve().parent.name
JALUR = "cnn"


def latih_dan_prediksi(seed: int, final: bool, ablation: str = "none") -> tuple[np.ndarray, np.ndarray | None]:
    """Latih model CNN 2D dan kembalikan (pred_val, pred_test|None)."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    torch.manual_seed(seed)
    np.random.seed(seed)
    Xtr, ytr, Xva, _, Xte, _ = data.muat(sertakan_uji=final)

    pakai_bn = ablation != "tanpa_bn"
    dropout_rate = 0.0 if ablation == "tanpa_dropout" else 0.3

    class AudioCNN(nn.Module):
        def __init__(self, num_classes: int = 7, dropout: float = 0.3, use_bn: bool = True):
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

    def ke_tensor(X: np.ndarray) -> torch.Tensor:
        return torch.tensor(np.asarray(X, dtype=np.float32)).unsqueeze(1)

    X_train = ke_tensor(Xtr)
    y_train = torch.as_tensor(ytr, dtype=torch.float32)

    model = AudioCNN(num_classes=len(data.LABEL), dropout=dropout_rate, use_bn=pakai_bn)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=1e-3)

    model.train()
    batch_size = 32
    epochs = 25
    for _ in range(epochs):
        perm = torch.randperm(len(X_train))
        for i in range(0, len(X_train), batch_size):
            idx = perm[i:i + batch_size]
            opt.zero_grad()
            out = model(X_train[idx])
            target = y_train[idx]
            diketahui = target != data.ANOTASI_TIDAK_PASTI
            loss = F.binary_cross_entropy_with_logits(out[diketahui], target[diketahui])
            loss.backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        val_logits = model(ke_tensor(Xva))
        pred_val = (val_logits >= 0).cpu().numpy().astype(np.int8)
        for c in range(len(data.LABEL)):
            if (ytr[:, c] == data.ANOTASI_TIDAK_PASTI).all():
                pred_val[:, c] = 0

        if Xte is not None:
            test_logits = model(ke_tensor(Xte))
            pred_test = (test_logits >= 0).cpu().numpy().astype(np.int8)
            for c in range(len(data.LABEL)):
                if (ytr[:, c] == data.ANOTASI_TIDAK_PASTI).all():
                    pred_test[:, c] = 0
        else:
            pred_test = None

    return pred_val, pred_test


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--final", action="store_true", help="sprint terakhir: evaluasi data uji sekali")
    ap.add_argument("--perangkat", default="cpu laptop")
    ap.add_argument("--ablation", choices=["none", "tanpa_dropout", "tanpa_bn"], default="none")
    a = ap.parse_args()
    t0 = time.time()
    pred_val, pred_test = latih_dan_prediksi(a.seed, a.final, a.ablation)
    durasi = time.time() - t0
    out = AKAR / "results" / NIM
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "pred_val.npy", np.asarray(pred_val))
    perintah = [sys.executable, "-m", "src.protokol.evaluate", "--nim", NIM, "--model", JALUR, "--seed", str(a.seed),
                "--pred-val", str(out / "pred_val.npy"), "--durasi", f"{durasi:.1f}", "--perangkat", a.perangkat]
    if pred_test is not None:
        np.save(out / "pred_test.npy", np.asarray(pred_test))
        perintah += ["--pred-test", str(out / "pred_test.npy")]
    subprocess.run(perintah, check=True, cwd=AKAR)


if __name__ == "__main__":
    main()