"""Uji berpasangan per-pasien dari per_patient_dsc.csv.

Jalankan dari folder repo:  python paired_stats.py
Keluaran: ../TRAINED_MODEL/paired_stats.csv + tabel di layar.

Unit analisis = pasien test. Untuk tiap pasien, DSC dirata-rata atas 3 seed
(42, 123, 2024) sehingga tiap konfigurasi punya satu nilai per pasien.
Selisih berpasangan dihitung per pasien; CI 95% = bootstrap atas pasien
(10000 resample); p = Wilcoxon signed-rank (dua sisi).
"""
import sys
import numpy as np
import pandas as pd

METRIC = sys.argv[1] if len(sys.argv) > 1 else "dsc"      # dsc | asd | hd95
CSV = "../TRAINED_MODEL/per_patient_dsc.csv" if METRIC == "dsc" else "../TRAINED_MODEL/surface_metrics.csv"
OUT = f"../TRAINED_MODEL/paired_stats_{METRIC}.csv"
SEEDS = {42, 123, 2024}
rng = np.random.default_rng(0)

df = pd.read_csv(CSV)
df = df.rename(columns={METRIC: "dsc"})   # nama kolom internal tetap "dsc"
df = df.dropna(subset=["dsc"])
df["tag"] = df["tag"].fillna("").astype(str)


def label(r):
    if "bce_tversky_focal" in r["loss"]:
        return "btf"
    if r["loss"] == "msa2" and r["tag"] in ("", "full"):
        return "full"
    if r["loss"] == "msa2" and "compact" in r["tag"]:
        return "compact"
    return None


df["cfg"] = df.apply(label, axis=1)
print("Label konfigurasi (loss, tag) -> cfg:")
print(df.drop_duplicates(["loss", "tag"])[["loss", "tag", "cfg"]].to_string(index=False))
df = df[df["cfg"].notna()]
print("\nJumlah seed & pasien per (scenario, protocol, cfg):")
print(df.groupby(["scenario", "protocol", "cfg"])
        .agg(seeds=("seed", lambda s: sorted(set(s))), n_pasien=("case_id", "nunique"))
        .to_string())

# hanya konfigurasi dengan ketiga seed lengkap
ok = df.groupby(["scenario", "protocol", "cfg"])["seed"].apply(lambda s: set(s) == SEEDS)
df = df.merge(ok.rename("complete").reset_index(), on=["scenario", "protocol", "cfg"])
df = df[df["complete"]]

# rata-rata atas seed -> satu nilai per pasien
pp = (df.groupby(["scenario", "protocol", "cfg", "case_id"])["dsc"]
        .mean().reset_index())


def paired(a, b):
    d = a - b
    n = len(d)
    boots = np.array([d[rng.integers(0, n, n)].mean() for _ in range(10000)])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    try:
        from scipy.stats import wilcoxon
        p = wilcoxon(d).pvalue if np.any(d != 0) else 1.0
    except Exception:
        p = np.nan
    dz = d.mean() / d.std(ddof=1) if d.std(ddof=1) > 0 else np.nan
    return d.mean(), lo, hi, p, dz, (d > 0).sum(), n


rows = []
# (1) antar loss, dalam protokol yang sama
for sc in sorted(pp.scenario.unique()):
    for pr in ["noaug", "aug"]:
        for A, B in [("compact", "btf"), ("full", "btf"), ("full", "compact")]:
            a = pp[(pp.scenario == sc) & (pp.protocol == pr) & (pp.cfg == A)].set_index("case_id")["dsc"]
            b = pp[(pp.scenario == sc) & (pp.protocol == pr) & (pp.cfg == B)].set_index("case_id")["dsc"]
            ids = a.index.intersection(b.index)
            if len(ids) < 5:
                continue
            m, lo, hi, p, dz, win, n = paired(a[ids].values, b[ids].values)
            rows.append(dict(scenario=sc, kind="loss", protocol=pr, contrast=f"{A} - {B}",
                             mean_diff=m, ci_lo=lo, ci_hi=hi, p_wilcoxon=p, dz=dz, wins=win, n=n))
# (2) efek augmentasi, per loss
for sc in sorted(pp.scenario.unique()):
    for c in ["btf", "compact", "full"]:
        a = pp[(pp.scenario == sc) & (pp.protocol == "aug") & (pp.cfg == c)].set_index("case_id")["dsc"]
        b = pp[(pp.scenario == sc) & (pp.protocol == "noaug") & (pp.cfg == c)].set_index("case_id")["dsc"]
        ids = a.index.intersection(b.index)
        if len(ids) < 5:
            continue
        m, lo, hi, p, dz, win, n = paired(a[ids].values, b[ids].values)
        rows.append(dict(scenario=sc, kind="aug", protocol="aug-noaug", contrast=c,
                         mean_diff=m, ci_lo=lo, ci_hi=hi, p_wilcoxon=p, dz=dz, wins=win, n=n))

# ringkasan rerata +- SD antar-seed (rerata per-seed atas pasien)
seedm = df.groupby(["scenario", "protocol", "cfg", "seed"])["dsc"].mean().reset_index()
summ = seedm.groupby(["scenario", "protocol", "cfg"])["dsc"].agg(["mean", "std"]).round(3)
print(f"\nRingkasan {METRIC} (rerata +- SD antar-seed):")
print(summ.to_string())
res = pd.DataFrame(rows)
res.to_csv(OUT, index=False)
pd.set_option("display.width", 200)
print()
print(res.round(3).to_string(index=False))
print("\nTersimpan:", OUT)