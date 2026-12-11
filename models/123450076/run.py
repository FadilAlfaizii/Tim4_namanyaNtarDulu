"""Transfer learning MobileNetV3-Small untuk tujuh label Tim 04."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

AKAR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(AKAR))
from src.protokol import data, evaluate  # noqa: E402
import model as jalur  # noqa: E402

FOLDER = Path(__file__).resolve().parent.name


class Latih:
    @staticmethod
    @torch.inference_mode()
    def prediksi(model, X):
        model.eval()
        return torch.cat([model(x) for x in torch.from_numpy(X).split(32)]).numpy()

    @staticmethod
    def latih(model, Xtr, ytr, Xva, yva, *, seed, epoch, lr, batch, wd, cetak, kodek):
        generator = torch.Generator().manual_seed(seed)
        masukan = torch.from_numpy(Xtr)
        target = torch.as_tensor(ytr, dtype=torch.float32)
        optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=lr, weight_decay=wd)
        terbaik = -1.0
        for i in range(1, epoch + 1):
            model.train()
            for blok in model.inti.features:
                if not any(p.requires_grad for p in blok.parameters()):
                    blok.eval()
            for indeks in torch.randperm(len(Xtr), generator=generator).split(batch):
                label = target[indeks]
                diketahui = label != data.ANOTASI_TIDAK_PASTI
                if not diketahui.any():
                    continue
                optimizer.zero_grad()
                logit = model(masukan[indeks])
                F.binary_cross_entropy_with_logits(logit[diketahui], label[diketahui]).backward()
                optimizer.step()
            pred = (Latih.prediksi(model, Xva) >= 0).astype(np.int8)
            f1 = evaluate.metrik(yva, pred).get("macro_f1", 0.0)
            if f1 > terbaik:
                terbaik = f1
                epoch_terbaik = i
                bobot_terbaik = deepcopy(model.state_dict())
        model.load_state_dict(bobot_terbaik)
        return {"epoch_terbaik": epoch_terbaik}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--final", action="store_true", help="evaluasi uji pada sprint terakhir")
    ap.add_argument("--perangkat", default="cpu laptop")
    a = ap.parse_args()

    ablation = os.getenv("ABLATION", "").strip()
    if ablation in {"A0", "A1"}:
        os.environ["PROTOKOL_GESER"] = "0" if ablation == "A0" else str(data.GESER_ISYARAT)
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    torch.manual_seed(a.seed)
    Xtr, ytr, Xva, yva, Xte, _ = data.muat(sertakan_uji=a.final)
    mulai = time.perf_counter()
    model, info = jalur.jalankan(Xtr, ytr, Xva, yva, Xte, seed=a.seed, latih=Latih,
                                 cetak=FOLDER, keluaran=len(data.LABEL))
    durasi = time.perf_counter() - mulai

    tersedia = (ytr != data.ANOTASI_TIDAK_PASTI).any(axis=0)
    logit_val = Latih.prediksi(model, Xva)
    out = AKAR / "results" / FOLDER
    out.mkdir(parents=True, exist_ok=True)
    val_path = out / "pred_val.npy"
    np.save(val_path, ((logit_val >= 0) & tersedia).astype(np.int8), allow_pickle=False)
    test_path = None
    if Xte is not None:
        test_path = out / "pred_test.npy"
        np.save(test_path, ((Latih.prediksi(model, Xte) >= 0) & tersedia).astype(np.int8), allow_pickle=False)
    np.save(out / "logit_val.npy", logit_val, allow_pickle=False)
    evaluate.simpan(FOLDER, "tl", a.seed, str(val_path), durasi, a.perangkat, test_path)
    info["parameter"] = sum(p.numel() for p in model.parameters())
    (out / "tambahan.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
