"""
experiment_runner.py
====================
Satu fungsi untuk menjalankan SEMUA skenario eksperimen paper pada partisi
pasien 60/20/20 yang sama (file JSON dari Sel 1).

Letakkan file ini di folder proyek (sejajar dengan DataLoader/, LossFunction/,
Models/, metrics.py), lalu di Jupyter:

    from experiment_runner import run_experiment, collect_results
    run_experiment("combined", loss="msa", protocol="aug")

Skenario  : "pddca" | "segrap" | "combined"
Protokol  : "aug"            augmentasi penuh (rotasi + augmentasi klinis)
            "noaug"          tanpa augmentasi, 96 langkah/epoch (cepat)
            "noaug_matched"  tanpa augmentasi, jumlah langkah/epoch disamakan
Loss      : lihat LOSS_NAMES (msa + 10 loss pembanding)

Hasil tiap run: ../TRAINED_MODEL/EXP_S3_<skenario>_<loss>_<protokol>_seed<seed>/result.json
Run yang sudah punya result.json dilewati (kecuali force=True).
"""
import os, json, gc, glob, importlib
import numpy as np
import tensorflow as tf
from tensorflow.keras.callbacks import ModelCheckpoint, ReduceLROnPlateau, EarlyStopping, CSVLogger

# --------------------------------------------------------------------------
# KONFIGURASI
# --------------------------------------------------------------------------
SPLIT_FILE = "split_60_20_20_seed42.json"
OUT_ROOT = "../TRAINED_MODEL/"
IMG_SIZE = 128

AUG_MODES = ['none',
             'rotate-axial-3', 'rotate-axial-min-3', 'rotate-axial-5', 'rotate-axial-min-5',
             'rotate-sagital-3', 'rotate-sagital-min-3', 'rotate-sagital-5', 'rotate-sagital-min-5',
             'rotate-coronal-3', 'rotate-coronal-min-3', 'rotate-coronal-5', 'rotate-coronal-min-5']

# nama dataset yang dikenali DataGenerator (sesuai notebook Anda)
SCENARIOS = {
    "pddca":    {"dataset_name": "pddca",        "cohorts": ["pddca"]},
    "segrap":   {"dataset_name": "segrep",       "cohorts": ["segrap"]},
    "combined": {"dataset_name": "segrep_pddca", "cohorts": ["pddca", "segrap"]},
}

PROTOCOLS = {
    "aug":           {"modes": AUG_MODES, "augment": True,  "repeat": 1},
    "noaug":         {"modes": ["none"],  "augment": False, "repeat": 1},
    "noaug_matched": {"modes": ["none"],  "augment": False, "repeat": len(AUG_MODES)},
}

LOSS_NAMES = ["msa", "msa2", "frs", "hybrid", "bce_tversky_focal", "csl_ssl", "bil",
              "anl", "uncertainty", "ath", "region_edge", "ensemble"]

# optimizer SAMA untuk semua metode (sesuai Tabel hyperparameter paper)
OPT_COMMON = dict(learning_rate=2e-4, weight_decay=1e-5, clipnorm=1.0)
_OPT_DEFAULT = dict(OPT_COMMON)   # salinan tetap; tidak ikut berubah jika OPT_COMMON diubah di notebook


# --------------------------------------------------------------------------
# DATA
# --------------------------------------------------------------------------
def _load_split():
    if not os.path.exists(SPLIT_FILE):
        raise FileNotFoundError(f"{SPLIT_FILE} tidak ada. Jalankan Sel 1 (split) dulu.")
    return json.load(open(SPLIT_FILE))


def _ids(split, scenario, part, modes, repeat=1):
    out = [[p, m] for c in SCENARIOS[scenario]["cohorts"]
           for p in split[c][part] for m in modes]
    return out * repeat


def _check_split(split):
    for c, d in split.items():
        tr, tu, te = set(d["train"]), set(d["tune"]), set(d["test"])
        assert not (tr & tu) and not (tr & te) and not (tu & te), f"{c}: pasien ganda antar partisi"


def _build_atlas(scenario, split, DataGenerator, min_area=25):
    """Atlas hanya dari pasien LATIH skenario ini (tanpa augmentasi)."""
    path = f"atlas_{scenario}_train.npy"
    if os.path.exists(path):
        return np.load(path)
    from scipy.ndimage import gaussian_filter
    gen = DataGenerator(_ids(split, scenario, "train", ["none"]), dataset_name=SCENARIOS[scenario]["dataset_name"])
    masks = []
    for i in range(len(gen)):
        _, y = gen[i]
        y = np.asarray(y)
        y = y.reshape(-1, *y.shape[-3:])
        masks.extend(m for m in y if m.sum() > min_area)
    atlas = gaussian_filter(np.mean(masks, axis=0), sigma=2.0)
    atlas = np.squeeze(atlas).astype("float32")
    assert atlas.shape == (IMG_SIZE, IMG_SIZE), atlas.shape
    np.save(path, atlas)
    return atlas


# --------------------------------------------------------------------------
# LOSS (konstruktor persis seperti di notebook Anda)
# --------------------------------------------------------------------------
def build_loss(name, atlas=None, **overrides):
    if name == "msa2":    # MSA-Loss v2: suku konteks (Surface/Neighbor/Grad/Consensus) AKTIF
        from LossFunction.MSALOSS_V2 import MSALossV2
        kw = dict(vol_slices=64, use_sdf=True, from_logits=False, alpha=0.30, beta=0.70,
                  gamma=0.75, max_pos_weight=6.0, far_radius=5, hem_ratio=0.10,
                  n_context_slices=2, slice_decay=0.8, consensus_tau=0.05,
                  atlas_prior=atlas, defect_safe=True,
                  w1=0.35, w2=0.20, w3=0.15, w4=0.10, w5=0.10,
                  w6=0.05, w7=0.05, w8=0.03, w9=0.04, w10=0.03)
        kw.update(overrides)          # untuk tuning bobot / ablasi (hanya msa2)
        return MSALossV2(**kw)
    if name == "msa":
        from LossFunction.MSALOSS import MSALoss
        return MSALoss(from_logits=False, alpha=0.30, beta=0.70, gamma=0.75,
                       max_pos_weight=6.0, far_radius=5, hem_ratio=0.10,
                       n_context_slices=2, slice_decay=0.8, consensus_tau=0.05,
                       atlas_prior=atlas, defect_safe=True,
                       w1=0.35, w2=0.20, w3=0.15, w4=0.10, w5=0.10,
                       w6=0.05, w7=0.05, w8=0.03, w9=0.04, w10=0.03)
    if name == "frs":                       # Dar 2026
        import LossFunction.Dar2026lossfunctions as m
        return m.make_frs_dice_loss(alpha=0.3, w_frs=0.6, w_dice=0.4)
    if name == "hybrid":                    # Zhu 2018
        import LossFunction.Zhu2018lossfunctions as m
        return m.make_anatomy_hybrid_loss(lambda_focal=0.5, alpha=0.5, beta=0.5, gamma=2.0)
    if name == "bce_tversky_focal":         # Abraham 2019
        from LossFunction.Bcelossfunctions import make_bce_tversky_focal
        return make_bce_tversky_focal(t_alpha=0.3, t_beta=0.7, focal_alpha=0.25, focal_gamma=2.0,
                                      bce_weight=0.4, tversky_weight=0.4, focal_weight=0.2,
                                      from_logits=False)
    if name == "csl_ssl":                   # Chen 2024
        import LossFunction.Chen2024lossfunctions as m
        return m.make_chen2024_ssl_loss(lambda_ce=1.0, lambda_ssl=0.375, beta=2.0, dilation_rates=[1, 2, 3])
    if name == "bil":                       # Peng 2023
        import LossFunction.Peng2023lossfunctions as m
        return m.make_bil_loss(background_weight=0.5)
    if name == "anl":                       # Li 2026
        import LossFunction.Li2026anllossfunctions as m
        return m.make_anl_loss(alpha=0.5, beta=0.3, gamma=0.2)
    if name == "uncertainty":               # Zheng 2026
        import LossFunction.Zheng2026lossfunctions as m
        return m.make_cew1_loss(mu=4, tau=0.005)
    if name == "ath":                       # Lei 2021
        import LossFunction.Lei2021lossfunctions as m
        return m.make_ath_lexp_loss(alpha=0.5)
    if name == "region_edge":               # Xu 2021
        import LossFunction.Xu2021lossfunctions as m
        return m.make_mandible_loss(lambda_edge=10.0, alpha=0.25, gamma=2.0)
    raise ValueError(f"loss tidak dikenal: {name}")


def _make_ensemble_model(base_model):
    """Li 2025 Ensemble Loss: bobot loss ikut dipelajari (sama dengan Cell 13)."""
    import LossFunction.EnsembleLossFunction as eli

    import metrics as mt

    class ModelWithLearnableLoss(tf.keras.Model):
        def __init__(self, base, **kw):
            super().__init__(**kw)
            self.base_model = base
            self.learnable_loss = eli.LearnableEnsembleLoss(n_losses=4)
            self.t_loss = tf.keras.metrics.Mean(name="loss")
            self.t_dice = tf.keras.metrics.Mean(name="dice_fg_only")
            self.t_prec = tf.keras.metrics.Precision(thresholds=0.5, name="precision")
            self.t_rec = tf.keras.metrics.Recall(thresholds=0.5, name="recall")

        @property
        def metrics(self):
            return [self.t_loss, self.t_dice, self.t_prec, self.t_rec]

        def call(self, inputs, training=False):
            return self.base_model(inputs, training=training)

        def _update(self, y_true, y_pred, loss):
            self.t_loss.update_state(loss)
            self.t_dice.update_state(mt.dice_fg_only(y_true, y_pred))
            self.t_prec.update_state(y_true, y_pred)
            self.t_rec.update_state(y_true, y_pred)
            return {m.name: m.result() for m in self.metrics}

        def train_step(self, data):
            x, y_true = data[0], data[1]
            with tf.GradientTape() as tape:
                y_pred = self(x, training=True)
                loss = self.learnable_loss(y_true, y_pred)
            tv = self.base_model.trainable_variables + self.learnable_loss.trainable_variables
            self.optimizer.apply_gradients(zip(tape.gradient(loss, tv), tv))
            return self._update(y_true, y_pred, loss)

        def test_step(self, data):
            x, y_true = data[0], data[1]
            y_pred = self(x, training=False)
            loss = self.learnable_loss(y_true, y_pred)
            return self._update(y_true, y_pred, loss)

    return ModelWithLearnableLoss(base_model)


class _SaveBaseOnBest(tf.keras.callbacks.Callback):
    def __init__(self, path, monitor="val_dice_fg_only"):
        super().__init__(); self.path, self.monitor, self.best = path, monitor, -1.0
    def on_epoch_end(self, epoch, logs=None):
        v = (logs or {}).get(self.monitor)
        if v is not None and float(v) > self.best + 1e-12:
            self.best = float(v); self.model.base_model.save(self.path)


def _flatten_floats(d, prefix=""):
    """Ratakan hasil evaluate: nilai dict -> kunci 'a/b'; array -> rata-rata; non-numerik dibuang."""
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(_flatten_floats(v, key + "/"))
            continue
        try:
            arr = np.asarray(v, dtype="float64")
            out[key] = float(arr.reshape(-1)[0]) if arr.size == 1 else float(arr.mean())
        except Exception:
            pass
    return out


def _dice(part):
    """Ambil DSC dari hasil evaluate; toleran terhadap nama berprefiks (mis. main_output/dice_fg_only)."""
    if "dice_fg_only" in part:
        return part["dice_fg_only"]
    c = [k for k in part if k.endswith("dice_fg_only")]
    if not c:
        raise KeyError(f"dice_fg_only tidak ada di {sorted(part)}")
    return part[sorted(c)[0]]


# --------------------------------------------------------------------------
# SATU EKSPERIMEN
# --------------------------------------------------------------------------
def _run_experiment_impl(scenario, loss="msa", protocol="aug", seed=42, epochs=50,
                   patience=15, include_surface_metrics=False, force=False, optimizer_cfg=None,
                   loss_kwargs=None, tag=""):
    """optimizer_cfg=None -> optimizer bersama (_OPT_DEFAULT). Isi dict hanya untuk uji khusus (mis. FRS)."""
    opt_cfg = dict(optimizer_cfg) if optimizer_cfg else dict(_OPT_DEFAULT)
    assert scenario in SCENARIOS and protocol in PROTOCOLS and loss in LOSS_NAMES
    name = f"EXP_S3_{scenario}_{loss}{'_' + tag if tag else ''}_{protocol}_seed{seed}"
    save_dir = os.path.join(OUT_ROOT, name)
    result_path = os.path.join(save_dir, "result.json")
    if os.path.exists(result_path) and not force:
        print(f"[skip] {name} sudah selesai")
        return json.load(open(result_path))
    os.makedirs(save_dir, exist_ok=True)

    import metrics as mt
    from DataLoader.DataGenerator_V1_5_2 import DataGenerator
    from Models.UNET2D_512 import UNET2D

    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(seed)
    tf.config.optimizer.set_jit(False)

    split = _load_split()
    _check_split(split)
    ds = SCENARIOS[scenario]["dataset_name"]
    prot = PROTOCOLS[protocol]

    # --- data ---
    train_ids = _ids(split, scenario, "train", prot["modes"], prot["repeat"])
    train_gen = DataGenerator(train_ids, augment=prot["augment"], dataset_name=ds)
    train_eval_gen = DataGenerator(_ids(split, scenario, "train", ["none"]), dataset_name=ds)
    tune_gen = DataGenerator(_ids(split, scenario, "tune", ["none"]), dataset_name=ds)
    test_gen = DataGenerator(_ids(split, scenario, "test", ["none"]), dataset_name=ds)
    print(f"{name}: steps/epoch={len(train_gen)}")

    # --- model + loss ---
    atlas = _build_atlas(scenario, split, DataGenerator) if loss == "msa" else None
    base = UNET2D((IMG_SIZE, IMG_SIZE, 1), ker_init='he_normal', dropout=0.3)
    model = _make_ensemble_model(base) if loss == "ensemble" else base
    optimizer = tf.keras.optimizers.AdamW(**opt_cfg)

    metrics = [mt.dice_fg_only,
               tf.keras.metrics.Precision(thresholds=0.5),
               tf.keras.metrics.Recall(thresholds=0.5)]
    if include_surface_metrics:      # satuan PIKSEL, bukan mm; lambat
        metrics += [mt.make_hd95_metric(0.5, (1.0, 1.0)), mt.make_asd_metric(0.5, (1.0, 1.0))]

    compile_kw = dict(optimizer=optimizer, metrics=metrics, jit_compile=False)
    if loss != "ensemble":
        compile_kw["loss"] = build_loss(loss, atlas, **(loss_kwargs or {}))
    model.compile(**compile_kw)

    # --- callback baru tiap run (objek lama menyimpan state) ---
    callbacks = [
        CSVLogger(os.path.join(save_dir, "training_log.csv")),
        EarlyStopping(monitor='val_dice_fg_only', mode='max', patience=patience,
                      restore_best_weights=True, verbose=1, min_delta=0.001),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=8, min_lr=1e-7,
                          verbose=1, cooldown=2),
        ModelCheckpoint(os.path.join(save_dir, "best_model.keras"),
                        monitor='val_dice_fg_only', mode='max', save_best_only=True),
    ]

    if loss == "ensemble":
        callbacks = [c for c in callbacks if not isinstance(c, ModelCheckpoint)] + \
                    [_SaveBaseOnBest(os.path.join(save_dir, "best_model.keras"))]
    # --- latih: hanya tuning set yang dipantau ---
    history = model.fit(train_gen, validation_data=tune_gen, epochs=epochs,
                        callbacks=callbacks, verbose=2)

    # --- evaluasi akhir: test set disentuh di sini saja ---
    res = {}
    for part, gen in [("train_noaug", train_eval_gen), ("tuning", tune_gen), ("test", test_gen)]:
        r = model.evaluate(gen, verbose=0, return_dict=True)
        res[part] = _flatten_floats(r)
    if not res["test"]:
        raise RuntimeError(f"hasil evaluasi kosong, cek tipe nilai: {r}")
    gap = (_dice(res["train_noaug"]) - _dice(res["test"])) * 100

    print("raw evaluate keys:", sorted(res["test"].keys()))
    out = {"name": name, "scenario": scenario, "loss": loss, "protocol": protocol,
           "seed": seed, "tag": tag, "loss_kwargs": loss_kwargs or {},
           "epochs_run": len(history.history["loss"]),
           "steps_per_epoch": len(train_gen),
           "n_patients": {p: sum(len(split[c][p]) for c in SCENARIOS[scenario]["cohorts"])
                          for p in ("train", "tune", "test")},
           "optimizer": opt_cfg, "results": res, "gap_percent": float(gap)}
    json.dump(out, open(result_path, "w"), indent=2)
    print(f"[done] {name}  DSC test={_dice(res['test'])*100:.2f}  Gap={gap:.2f}")

    del model, base, train_gen, tune_gen, test_gen, train_eval_gen
    tf.keras.backend.clear_session()
    gc.collect()
    return out


# --------------------------------------------------------------------------
# REKAP
# --------------------------------------------------------------------------
def collect_results(root=OUT_ROOT):
    import pandas as pd
    rows = []
    for p in glob.glob(os.path.join(root, "EXP_S3_*", "result.json")):
        d = json.load(open(p))
        rows.append({"scenario": d["scenario"], "loss": d["loss"], "protocol": d["protocol"],
                     "seed": d["seed"], "tag": d.get("tag", ""), "epochs_run": d["epochs_run"],
                     "lr": d.get("optimizer", {}).get("learning_rate"),
                     "dsc_train": _dice(d["results"]["train_noaug"]) * 100,
                     "dsc_tune": _dice(d["results"]["tuning"]) * 100,
                     "dsc_test": _dice(d["results"]["test"]) * 100,
                     "gap": d["gap_percent"]})
    return pd.DataFrame(rows).sort_values(["scenario", "protocol", "dsc_test"], ascending=[True, True, False])


# --------------------------------------------------------------------------
# LOG BERSIH + DAFTAR RUN YANG BELUM SELESAI
# --------------------------------------------------------------------------
import sys, contextlib

_NOISE = ("=== ", "=====", "Shape:", "Jumlah slice", "Voxel spacing", "Jarak antar slice",
          "Total thickness", "--- SEBELUM", "--- SETELAH", "RESLICING PAIR")


class _NoiseFilter:
    """Buang cetakan reslicing dari DataGenerator; sisanya diteruskan apa adanya."""
    def __init__(self, target):
        self.target, self.buf = target, ""

    def write(self, text):
        self.buf += text
        while "\n" in self.buf:
            line, self.buf = self.buf.split("\n", 1)
            if line.strip() and not line.strip().startswith(_NOISE):
                self.target.write(line + "\n")
        return len(text)

    def flush(self):
        self.target.flush()

    def __getattr__(self, k):
        return getattr(self.target, k)


@contextlib.contextmanager
def _quiet():
    old = sys.stdout
    sys.stdout = _NoiseFilter(old)
    try:
        yield
    finally:
        sys.stdout = old


def run_experiment(*args, quiet=True, **kwargs):
    """Sama dengan _run_experiment_impl, tetapi log bebas cetakan reslicing."""
    if quiet:
        with _quiet():
            return _run_experiment_impl(*args, **kwargs)
    return _run_experiment_impl(*args, **kwargs)


def pending_runs(scenarios, losses, protocols, seed=42):
    """Daftar (skenario, loss, protokol) yang belum punya result.json."""
    miss = []
    for sc in scenarios:
        for ls in losses:
            for pr in protocols:
                if not os.path.exists(os.path.join(OUT_ROOT, f"EXP_S3_{sc}_{ls}_{pr}_seed{seed}", "result.json")):
                    miss.append((sc, ls, pr))
    return miss