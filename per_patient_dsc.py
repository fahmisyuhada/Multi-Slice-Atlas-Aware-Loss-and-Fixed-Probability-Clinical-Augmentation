"""
DSC per pasien (partisi TEST) dari best_model.keras tiap run.
Untuk uji berpasangan antar-loss / antar-protokol (R2-1).

Pakai (satu folder dengan experiment_runner.py; boleh dijalankan saat training lain berjalan,
tetapi lebih aman setelah semuanya selesai karena berbagi GPU):
    python per_patient_dsc.py                     # semua run yang punya result.json
    python per_patient_dsc.py combined            # hanya satu skenario

Keluaran: ../TRAINED_MODEL/per_patient_dsc.csv
Kolom: run, scenario, loss, tag, protocol, seed, case_id, dsc (= metrics.dice_fg_only), dsc_vol (DSC volumetrik)
Sanity check: rerata per-pasien dibandingkan dengan DSC test di result.json (selisih > 0.3 poin
ditandai, artinya definisi DSC di sini berbeda dengan metrics.dice_fg_only; cek metrics.py).
"""
import os, sys, json, glob
import numpy as np
import tensorflow as tf
import experiment_runner as er


def dice_np(y_true, y_pred, thr=0.5, eps=1e-7):
    p = (y_pred > thr).astype("float32")
    t = (y_true > 0.5).astype("float32")
    inter = (p * t).sum()
    return (2.0 * inter + eps) / (p.sum() + t.sum() + eps)


def dice_metric(y, pred):
    """DSC persis seperti yang dipakai saat training/evaluasi (metrics.dice_fg_only)."""
    import metrics as mt
    v = mt.dice_fg_only(tf.constant(np.asarray(y), tf.float32), tf.constant(np.asarray(pred), tf.float32))
    return float(tf.reduce_mean(v).numpy())


def main(only_scenario=None):
    from DataLoader.DataGenerator_V1_5_2 import DataGenerator
    split = er._load_split()
    rows, flags = [], []
    for rp in sorted(glob.glob(os.path.join(er.OUT_ROOT, "EXP_S3_*", "result.json"))):
        d = json.load(open(rp))
        if only_scenario and d["scenario"] != only_scenario:
            continue
        mp = os.path.join(os.path.dirname(rp), "best_model.keras")
        if not os.path.exists(mp):
            continue                                   # model ensemble butuh kelas khusus
        scenario = d["scenario"]
        ds = er.SCENARIOS[scenario]["dataset_name"]
        ids = er._ids(split, scenario, "test", ["none"])
        gen = DataGenerator(ids, dataset_name=ds)
        model = tf.keras.models.load_model(mp, compile=False)
        vals = []
        for i in range(len(gen)):
            X, y = gen[i][:2]
            pred = model.predict(X, verbose=0)
            pred = pred[0] if isinstance(pred, (list, tuple)) else pred
            dsc = dice_metric(y, pred)
            dsc_vol = float(dice_np(np.asarray(y), np.asarray(pred)))
            vals.append(dsc)
            rows.append(dict(run=d["name"], scenario=scenario, loss=d["loss"], tag=d.get("tag", ""),
                             protocol=d["protocol"], seed=d["seed"],
                             case_id=str(ids[i][0]), dsc=dsc * 100, dsc_vol=dsc_vol * 100))
        ref = er._dice(d["results"]["test"]) * 100
        mean = 100 * float(np.mean(vals))
        flag = "  <-- PERIKSA" if abs(mean - ref) > 0.3 else ""
        print(f"{d['name']}: n={len(vals)} rerata={mean:.2f} result.json={ref:.2f}{flag}")
        if flag:
            flags.append(d["name"])
        tf.keras.backend.clear_session()
    import pandas as pd
    out = os.path.join(er.OUT_ROOT, "per_patient_dsc.csv")
    pd.DataFrame(rows).to_csv(out, index=False)
    print("tersimpan:", out, "| baris:", len(rows), "| ditandai:", len(flags))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)