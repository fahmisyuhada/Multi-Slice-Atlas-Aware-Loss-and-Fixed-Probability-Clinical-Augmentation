import re, shutil, sys
def load(p): return open(p, encoding="utf-8").read()
def save(p, s): shutil.copy(p, p + ".bak"); open(p, "w", encoding="utf-8").write(s)

p = "experiment_runner.py"; s = load(p)
if "_SaveBaseOnBest" in s: sys.exit("experiment_runner.py sudah ditambal.")
a = s.index("    class ModelWithLearnableLoss"); b = s.index("    return ModelWithLearnableLoss(base_model)")
new_cls = '''    import metrics as mt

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

'''
s = s[:a] + new_cls + s[b:]
saver = '''class _SaveBaseOnBest(tf.keras.callbacks.Callback):
    def __init__(self, path, monitor="val_dice_fg_only"):
        super().__init__(); self.path, self.monitor, self.best = path, monitor, -1.0
    def on_epoch_end(self, epoch, logs=None):
        v = (logs or {}).get(self.monitor)
        if v is not None and float(v) > self.best + 1e-12:
            self.best = float(v); self.model.base_model.save(self.path)


'''
k = s.index("def _flatten_floats"); s = s[:k] + saver + s[k:]
m = "    # --- latih: hanya tuning set yang dipantau ---"
if m not in s: sys.exit("pola 'latih' tidak ditemukan di experiment_runner.py")
s = s.replace(m, '''    if loss == "ensemble":
        callbacks = [c for c in callbacks if not isinstance(c, ModelCheckpoint)] + \\
                    [_SaveBaseOnBest(os.path.join(save_dir, "best_model.keras"))]
''' + m)
save(p, s)

for q in ("per_patient_dsc.py", "surface_metrics.py"):
    t = load(q); n = t.replace('d["loss"] == "ensemble" or not os.path.exists(mp)', 'not os.path.exists(mp)')
    if n == t: print("peringatan: pola ensemble tidak ditemukan di", q)
    else: save(q, n)
print("Selesai. Cadangan: *.bak")
