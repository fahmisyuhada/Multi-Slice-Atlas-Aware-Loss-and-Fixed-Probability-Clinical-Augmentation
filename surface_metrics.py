"""
ASD dan HD95 (mm) per pasien pada partisi TEST, dari best_model.keras tiap run.

Pakai (satu folder dengan experiment_runner.py):
    python surface_metrics.py combined                       # satu skenario
    python surface_metrics.py                                # semua skenario
    python surface_metrics.py combined --spacing spacing_per_case.csv

Spasi voksel (mm) PENTING. Volume sudah di-resize ke 128x128x64; spasi nominal 1.0 mm pada
log reslice BUKAN spasi fisik. Beri file CSV dengan kolom: case_id, sz, sy, sx
(mm per voksel pada grid 128x128x64; sz = sumbu slice/axis-0, sy dan sx = sumbu dalam-bidang).
Tanpa --spacing, skrip memakai (1,1,1) dan semua keluaran diberi label 'unit_voksel', jangan
dilaporkan sebagai mm.

Definisi (sama dengan Eq. 11 di makalah):
  permukaan = mask - erosi(mask), prediksi dibinarkan pada 0.5, tanpa post-processing.
  ASD  = (sum_a d(a,S_B) + sum_b d(b,S_A)) / (|S_A| + |S_B|)
  HD95 = persentil ke-95 dari gabungan semua jarak terarah (A->B dan B->A).
Prediksi kosong -> NaN dan dihitung terpisah (tidak dirata-rata diam-diam).

Keluaran: ../TRAINED_MODEL/surface_metrics.csv
"""
import os, sys, json, glob
import numpy as np


def _surface(mask):
    from scipy import ndimage as ndi
    er_ = ndi.binary_erosion(mask, structure=ndi.generate_binary_structure(3, 1), border_value=0)
    return mask & ~er_


def surface_distances(gt, pr, spacing):
    """gt, pr: bool 3D. spacing: (sz, sy, sx) mm. Kembalikan (d_gt_to_pr, d_pr_to_gt) pada voksel permukaan."""
    from scipy import ndimage as ndi
    sg, sp = _surface(gt), _surface(pr)
    dt_to_pr = ndi.distance_transform_edt(~sp, sampling=spacing)   # jarak ke permukaan prediksi
    dt_to_gt = ndi.distance_transform_edt(~sg, sampling=spacing)   # jarak ke permukaan GT
    return dt_to_pr[sg], dt_to_gt[sp]


def asd_hd95(gt, pr, spacing):
    if gt.sum() == 0 or pr.sum() == 0:
        return np.nan, np.nan
    a, b = surface_distances(gt, pr, spacing)
    asd = (a.sum() + b.sum()) / (a.size + b.size)
    hd95 = np.percentile(np.concatenate([a, b]), 95)
    return float(asd), float(hd95)


def _selftest():
    zz, yy, xx = np.mgrid[0:40, 0:40, 0:40]
    gt = ((zz - 20) ** 2 + (yy - 20) ** 2 + (xx - 20) ** 2) <= 10 ** 2
    pr = ((zz - 20) ** 2 + (yy - 20) ** 2 + (xx - 23) ** 2) <= 10 ** 2   # geser 3 voksel
    a, h = asd_hd95(gt, gt, (1, 1, 1))
    assert a == 0 and h == 0, (a, h)
    a1, h1 = asd_hd95(gt, pr, (1, 1, 1))
    a2, h2 = asd_hd95(gt, pr, (2, 2, 2))
    assert abs(a2 - 2 * a1) < 1e-6 and abs(h2 - 2 * h1) < 1e-6      # skala linear dengan spasi
    assert 1.0 < a1 < 3.5 and 2.0 < h1 <= 3.5, (a1, h1)
    print(f"selftest OK: bola geser 3 voksel -> ASD={a1:.2f}, HD95={h1:.2f} (voksel)")


def main(only_scenario=None, spacing_csv=None):
    import tensorflow as tf
    import pandas as pd
    import experiment_runner as er
    from DataLoader.DataGenerator_V1_5_2 import DataGenerator

    sp_map = None
    if spacing_csv:
        sp = pd.read_csv(spacing_csv)
        sp_map = {str(r.case_id): (r.sz, r.sy, r.sx) for r in sp.itertuples()}
    unit = "mm" if sp_map else "unit_voksel"
    if not sp_map:
        print("PERINGATAN: --spacing tidak diberikan; jarak dalam VOKSEL, bukan mm.")

    split = er._load_split()
    rows = []
    for rp in sorted(glob.glob(os.path.join(er.OUT_ROOT, "EXP_S3_*", "result.json"))):
        d = json.load(open(rp))
        if only_scenario and d["scenario"] != only_scenario:
            continue
        mp = os.path.join(os.path.dirname(rp), "best_model.keras")
        if not os.path.exists(mp):
            continue
        scenario = d["scenario"]
        ds = er.SCENARIOS[scenario]["dataset_name"]
        ids = er._ids(split, scenario, "test", ["none"])
        gen = DataGenerator(ids, dataset_name=ds)
        model = tf.keras.models.load_model(mp, compile=False)
        asds, hds, n_empty = [], [], 0
        for i in range(len(gen)):
            X, y = gen[i][:2]
            pred = model.predict(X, verbose=0)
            pred = pred[0] if isinstance(pred, (list, tuple)) else pred
            gt = np.squeeze(np.asarray(y)) > 0.5          # (slice, H, W)
            pr = np.squeeze(np.asarray(pred)) > 0.5
            if i == 0 and len(rows) == 0:
                print("bentuk volume (axis0=slice?):", gt.shape)
            cid = str(ids[i][0])
            spc = sp_map.get(cid, (1.0, 1.0, 1.0)) if sp_map else (1.0, 1.0, 1.0)
            if sp_map and cid not in sp_map:
                print("  tidak ada spasi untuk", cid, "-> pakai (1,1,1)")
            a, h = asd_hd95(gt, pr, spc)
            n_empty += int(np.isnan(a))
            asds.append(a); hds.append(h)
            rows.append(dict(run=d["name"], scenario=scenario, loss=d["loss"], tag=d.get("tag", ""),
                             protocol=d["protocol"], seed=d["seed"], case_id=cid,
                             asd=a, hd95=h, unit=unit))
        print(f"{d['name']}: ASD={np.nanmean(asds):.3f} HD95={np.nanmean(hds):.3f} {unit}"
              f" | prediksi kosong: {n_empty}/{len(asds)}")
        tf.keras.backend.clear_session()
    out = os.path.join(er.OUT_ROOT, "surface_metrics.csv")
    pd.DataFrame(rows).to_csv(out, index=False)
    print("tersimpan:", out, "| baris:", len(rows))


if __name__ == "__main__":
    args = [a for a in sys.argv[1:]]
    if args and args[0] == "--selftest":
        _selftest(); sys.exit()
    spacing = None
    if "--spacing" in args:
        k = args.index("--spacing"); spacing = args[k + 1]; del args[k:k + 2]
    main(args[0] if args else None, spacing)