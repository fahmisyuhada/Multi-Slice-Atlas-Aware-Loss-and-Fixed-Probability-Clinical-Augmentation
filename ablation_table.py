"""Tabel ablasi (mean ± SD antar seed): abl1..abl4 + Full (msa2 tag ''/'full', protokol noaug, skenario gabungan)."""
import pandas as pd, glob, json
D = "../TRAINED_MODEL/"
dsc = pd.read_csv(D + "per_patient_dsc.csv"); sf = pd.read_csv(D + "surface_metrics.csv")
key = ["run","scenario","loss","tag","protocol","seed","case_id"]
df = dsc.merge(sf[key + ["asd","hd95"]], on=key)
df = df[(df.scenario == "combined") & (df.protocol == "noaug") & (df.loss == "msa2")].copy()
df["tag"] = df.tag.fillna("").astype(str)
N = {"abl1":"Dice-Imbalance Group","abl2":"+ Boundary-HD95 Group","abl3":"+ Surface-Continuity Group",
     "abl4":"+ Consensus-Coherence Group","":"+ Anatomy-Mining Group (Full MSA)"}
gap = {}
for p in glob.glob(D + "EXP_S3_combined_msa2*_noaug_seed*/result.json"):
    d = json.load(open(p)); gap[(d.get("tag","") or "", d["seed"])] = d["gap_percent"]
print("Konfigurasi\tDSC (%)\tASD (voxel)\tHD95 (voxel)\tGap\tn seed\tDSC<50")
for t, nm in N.items():
    g = df[df.tag.isin([t, "full"] if t == "" else [t])]
    if g.empty: print(nm, "\t(belum ada)"); continue
    per = g.groupby("seed")[["dsc","asd","hd95"]].mean()
    m, sd = per.mean(), per.std(ddof=1)
    gs = pd.Series({s: gap[(t, s)] for s in per.index if (t, s) in gap} or {s: gap.get(("full", s)) for s in per.index})
    print(f"{nm}\t{m.dsc:.2f} ± {sd.dsc:.2f}\t{m.asd:.3f} ± {sd.asd:.3f}\t{m.hd95:.3f} ± {sd.hd95:.3f}\t"
          f"{gs.mean():.2f} ± {gs.std(ddof=1):.2f}\t{len(per)}\t{int((per.dsc < 50).sum())}")