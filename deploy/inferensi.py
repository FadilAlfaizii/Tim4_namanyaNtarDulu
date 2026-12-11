"""Inferensi purwarupa untuk satu klip WAV mono 4 detik."""
from __future__ import annotations

import argparse
import json
import wave
from pathlib import Path

import numpy as np
import onnxruntime as ort
from scipy.signal import resample_poly

from src.protokol import data

MODEL = Path(__file__).with_name("transformer.onnx")
AKSI = ("diam", *data.AKSI)
DURASI = 4


def sesi() -> ort.InferenceSession:
    opsi = ort.SessionOptions()
    opsi.intra_op_num_threads = 1
    opsi.inter_op_num_threads = 1
    return ort.InferenceSession(str(MODEL), sess_options=opsi, providers=["CPUExecutionProvider"])


def baca_klip(jalur: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(jalur), "rb") as wav:
        rate = wav.getframerate()
        if wav.getnchannels() != 1 or wav.getsampwidth() != 2 or rate not in (data.RATE, data.RATE_ASLI):
            raise ValueError("Gunakan WAV PCM mono 16-bit, 16 atau 48 kHz.")
        if wav.getnframes() != DURASI * rate:
            raise ValueError("Klip harus berdurasi tepat 4 detik.")
        return np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2"), rate


def fitur(pcm: np.ndarray, rate: int) -> np.ndarray:
    if rate not in (data.RATE, data.RATE_ASLI) or pcm.shape != (DURASI * rate,):
        raise ValueError("Masukan harus berupa PCM mono 4 detik pada 16 atau 48 kHz.")
    # Detik pertama dilewati sesuai jendela protokol. Resampling dilakukan per jendela.
    audio = pcm[rate:].reshape(len(data.DETIK), rate).astype(np.float32) / 32768
    if rate != data.RATE:
        audio = resample_poly(audio, data.RATE, rate, axis=1)
    return data._log_mel(audio)


def prediksi(runtime: ort.InferenceSession, fitur_klip: np.ndarray) -> dict:
    aksi, _, alat = runtime.run(None, {"log_mel": fitur_klip})
    indeks = int(aksi.argmax())
    return {
        "aksi": AKSI[indeks],
        "probabilitas_aksi": float(aksi[indeks]),
        "alat": dict(zip(data.ALAT, map(bool, alat))),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav", type=Path)
    args = parser.parse_args()
    try:
        hasil = prediksi(sesi(), fitur(*baca_klip(args.wav)))
    except (ValueError, OSError, wave.Error) as exc:
        parser.error(str(exc))
    print(json.dumps(hasil, indent=2))


if __name__ == "__main__":
    main()
