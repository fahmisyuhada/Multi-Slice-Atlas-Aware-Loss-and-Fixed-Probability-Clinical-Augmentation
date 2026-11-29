"""Tabel 3 LENGKAP (susunan baris/kolom seperti naskah lama) dari hasil eksperimen kita.
Jalankan dari folder repo:  python table3_full.py
Keluaran: ../TRAINED_MODEL/table3_full.tsv (tempel ke Word/Excel) + cetak ke layar + daftar sel yang masih KOSONG.
Sumber: per_patient_dsc.csv (DSC uji), surface_metrics.csv (ASD/HD95, unit voksel), EXP_S3_*/result.json (Gap).
Protokol: argumen (noaug|aug), default noaug. Setiap loss dengan >=2 seed: rerata (+- SD antar-seed); jika hanya 1 seed: nilai seed itu tanpa SD.
"""
import glob, json, os, sys, numpy as np, pandas as pd
PROT = sys.argv[1] if len(sys.argv) > 1 else "noaug"   # noaug (Tabel 3) atau aug (Tabel 4)
RUNTUH = 50.0   # run dianggap runtuh bila DSC uji rerata-pasien < 50% (kriteria ditetapkan sebelum melihat hasil akhir tabel)
D = "../TRAINED_MODEL/"
dsc = pd.read_csv(D + "per_patient_dsc.csv"); sf = pd.read_csv(D + "surface_metrics.csv")
key = ["run","scenario","loss","tag","protocol","seed","case_id"]
df = dsc.merge(sf[key + ["asd","hd95"]], on=key); df = df[df.protocol == PROT].copy()
def cfg(r):
    t = "" if pd.isna(r.tag) else str(r.tag)
    if r.loss == "bce_tversky_focal": return "btf"
    if r.loss == "msa2": return "msa" if t in ("", "full") else None
    if r.loss == "msa": return None
    return r.loss
df["cfg"] = df.apply(cfg, axis=1); df = df[df.cfg.notna()]
gp = []
for p in glob.glob(D + "EXP_S3_*/result.json"):
    d = json.load(open(p))
    if d["protocol"] != PROT: continue
    t = d.get("tag", "") or ""
    c = "btf" if d["loss"] == "bce_tversky_focal" else ("msa" if d["loss"] == "msa2" and t in ("", "full")
        else (None if d["loss"] in ("msa", "msa2") else d["loss"]))
    if c: gp.append(dict(scenario=d["scenario"], cfg=c, seed=d["seed"], gap=d["gap_percent"]))
gp = pd.DataFrame(gp)
NAME = {"msa":"Proposed Loss Function","hybrid":"Hybrid Loss","frs":"Fuzzy Rough Set (FRS)","btf":"BCE Tversky Focal",
        "anl":"Adaptive Noise-Aware Loss (ANL)","ath":"Attention to Hard Voxels Loss","csl_ssl":"CSL & SSL",
        "bil":"Body Inside Loss (BIL)","ensemble":"Ensemble Loss Function","region_edge":"Combination Region+Edge Loss",
        "uncertainty":"Uncertainty and Hardness-Weighted Loss"}
ORDER = {"pddca": ["msa","hybrid","frs","btf","anl","ath","csl_ssl","bil","ensemble","region_edge","uncertainty"],
         "segrap": ["msa","frs","hybrid","btf","csl_ssl","bil","anl","uncertainty","ath","region_edge","ensemble"],
         "combined": ["msa","frs","hybrid","btf","bil","csl_ssl","uncertainty","anl","ath","region_edge","ensemble"]}
TITLE = {"pddca":"Within-dataset PDDCA","segrap":"Within-dataset SegRap","combined":"Within-dataset PDDCA & SegRap"}
def f(v, sd, p, multi): return "n/a" if pd.isna(v) else (f"{v:.{p}f} ± {sd:.{p}f}" if multi else f"{v:.{p}f}")
lines = ["Loss Function\tDSC (%)\tASD (voxel)\tHD95 (voxel)\tGap (%)\tRun runtuh (DSC<50%)\tDSC tanpa run runtuh"]; kosong = []
for sc in ["pddca", "segrap", "combined"]:
    lines.append(TITLE[sc])
    for c in ORDER[sc]:
        g = df[(df.scenario == sc) & (df.cfg == c)]
        multi = g.seed.nunique() > 1
        if g.empty: lines.append(f"{NAME[c]}\tKOSONG\tKOSONG\tKOSONG\tKOSONG\tKOSONG\tKOSONG"); kosong.append((sc, c, f"tidak ada run {PROT}")); continue
        if multi: per = g.groupby("seed")[["dsc","asd","hd95"]].mean(); m, sd = per.mean(), per.std(ddof=1)
        else: per = g[["dsc","asd","hd95"]]; m, sd = per.mean(), per.std(ddof=1)
        gg = gp[(gp.scenario == sc) & (gp.cfg == c)] if len(gp) else gp
        if len(gg) == 0: gs = "KOSONG"; kosong.append((sc, c, "result.json tidak ada"))
        else:
            gv = gg.gap.mean() if multi else gg.gap.mean()
            gs = f"{gv:.2f}" + (f" ± {gg.gap.std(ddof=1):.2f}" if multi else "")
        ps = g.groupby("seed").dsc.mean(); ok = ps[ps >= RUNTUH]
        nr = f"{len(ps) - len(ok)}/{len(ps)}"
        dok = "n/a (semua runtuh)" if len(ok) == 0 else (f"{ok.mean():.2f}" + (f" ± {ok.std(ddof=1):.2f}" if len(ok) > 1 else ""))
        lines.append(f"{NAME[c]}\t{f(m.dsc,sd.dsc,2,multi)}\t{f(m.asd,sd.asd,3,multi)}\t{f(m.hd95,sd.hd95,3,multi)}\t{gs}\t{nr}\t{dok}")
open(D + f"table_{PROT}_full.tsv", "w").write("\n".join(lines))
print("\n".join(lines)); print("\nSel KOSONG:", kosong if kosong else "tidak ada"); print("Tersimpan:", D + f"table_{PROT}_full.tsv")