"""Pengujian protokol Tim 04: pemotong/pemisah bebas kebocoran & sakelar koreksi."""
from __future__ import annotations

import numpy as np

from src.protokol import data, mutu


def test_grup_split_saling_asing_dan_lengkap():
    latih, val, uji = data.grup_split()
    set_latih, set_val, set_uji = set(latih), set(val), set(uji)
    assert set_latih.isdisjoint(set_val)
    assert set_latih.isdisjoint(set_uji)
    assert set_val.isdisjoint(set_uji)
    assert set_latih | set_val | set_uji == {1, 2, 3, 4, 5, 6}


def test_indeks_data_tanpa_kebocoran_kondisi_atau_ulangan():
    splits = list(data.indeks_data(sertakan_uji=True))
    assert len(splits) == 3
    ulangan_per_split = []
    kondisi_per_split = []
    id_per_split = []
    for jendela, _, masker in splits:
        terpilih = [j for j, m in zip(jendela, masker) if m]
        ulangan_per_split.append({j.ulangan for j in terpilih})
        kondisi_per_split.append({j.kondisi for j in terpilih})
        id_per_split.append({j.id for j in terpilih})

    for i in range(3):
        for k in range(i + 1, 3):
            assert ulangan_per_split[i].isdisjoint(ulangan_per_split[k])
            assert kondisi_per_split[i].isdisjoint(kondisi_per_split[k])
            assert id_per_split[i].isdisjoint(id_per_split[k])


def test_sakelar_geser_isyarat_mengubah_label_aksi_bukan_alat(monkeypatch):
    _, y_tr_2, _, y_va_2, _, _ = data.muat(normalisasi=False, sertakan_uji=False, geser_isyarat=2)
    _, y_tr_0, _, y_va_0, _, _ = data.muat(normalisasi=False, sertakan_uji=False, geser_isyarat=0)

    # Label alat (3 kolom terakhir) harus identik antara geser=2 dan geser=0
    np.testing.assert_array_equal(y_tr_2[:, 4:], y_tr_0[:, 4:])
    np.testing.assert_array_equal(y_va_2[:, 4:], y_va_0[:, 4:])

    # Label aksi (4 kolom pertama) harus berbeda akibat koreksi +2 dan mengandung nilai biner valid
    assert not np.array_equal(y_va_2[:, :4], y_va_0[:, :4])
    assert (y_va_2[:, :4] >= 0).any()

    # Uji sakelar via environment variable PROTOKOL_GESER
    monkeypatch.setenv("PROTOKOL_GESER", "0")
    _, y_tr_env, _, y_va_env, _, _ = data.muat(normalisasi=False, sertakan_uji=False)
    np.testing.assert_array_equal(y_tr_env, y_tr_0)
    np.testing.assert_array_equal(y_va_env, y_va_0)


def test_data_hash_konsisten_dan_berbeda_antar_mode():
    h_default = data.data_hash()
    h_geser2 = data.data_hash(geser_isyarat=2)
    h_geser0 = data.data_hash(geser_isyarat=0)
    assert h_default == h_geser2
    assert h_geser2 != h_geser0


def test_uji_geser_lonjakan_puncak_di_plus2():
    hasil = mutu.uji_geser_lonjakan(range(0, 4))
    assert hasil[2]["auroc"] == max(v["auroc"] for v in hasil.values())
    assert hasil[2]["auroc"] > hasil[0]["auroc"] + 0.40