"""Ablasi kumulatif MSA-Loss (skenario gabungan, TANPA augmentasi, protokol final).
Konfigurasi (bobot grup dari MSA-Loss v2; grup yang belum ditambahkan diberi bobot 0, TANPA renormalisasi):
  abl1 = G1                      Dice-Imbalance   : w1 (Focal Tversky) + w2 (Weighted BCE)
  abl2 = G1+G2                   Boundary-HD95    : w3 (Boundary Dice) + w4 (Far FP Penalty)
  abl3 = G1+G2+G3                Surface-Continuity: w5 (Surface) + w7 (Neighbor)
  abl4 = G1+G2+G3+G4             Consensus-Coherence: w8 (Consensus) + w9 (Gradient)
  full = G1..G5 (G5 = w6 Hard Example Mining + w10 Shape Prior)  -> run msa2 yang SUDAH ADA (Tabel 5), tidak dilatih ulang
Pakai (dari folder repo, env tf-gpu):
    python run_ablation.py --list
    nohup python run_ablation.py > ablation.log 2>&1 &
Run yang sudah punya result.json dilewati. Satu run = satu proses baru (cegah OOM).
Setelah selesai:  python per_patient_dsc.py combined ; python surface_metrics.py combined ; python ablation_table.py
"""
import argparse, os, subprocess, sys
G = {1: dict(w1=.35, w2=.20), 2: dict(w3=.15, w4=.10), 3: dict(w5=.10, w7=.05),
     4: dict(w8=.03, w9=.04), 5: dict(w6=.05, w10=.03)}
ALL = [f"w{i}" for i in range(1, 11)]
def kw(n):                       # n = jumlah grup aktif
    on = {}
    for g in range(1, n + 1): on.update(G[g])
    return {w: on.get(w, 0.0) for w in ALL}
ap = argparse.ArgumentParser()
ap.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 2024])
ap.add_argument("--configs", nargs="+", type=int, default=[1, 2, 3, 4])
ap.add_argument("--epochs", type=int, default=300)
ap.add_argument("--patience", type=int, default=15)
ap.add_argument("--list", action="store_true")
ap.add_argument("--one", nargs=2, metavar=("N", "SEED"))
a = ap.parse_args()
OUT = "../TRAINED_MODEL/"
def done(n, sd): return os.path.exists(f"{OUT}EXP_S3_combined_msa2_abl{n}_noaug_seed{sd}/result.json")
if a.one:
    from experiment_runner import run_experiment
    n, sd = int(a.one[0]), int(a.one[1])
    run_experiment("combined", loss="msa2", protocol="noaug", seed=sd, epochs=a.epochs, patience=a.patience,
                   loss_kwargs=kw(n), tag=f"abl{n}")
    raise SystemExit
todo = [(n, sd) for n in a.configs for sd in a.seeds if not done(n, sd)]
print(f"{len(todo)} run belum ada:", todo); print("bobot per konfigurasi:", {n: round(sum(kw(n).values()), 2) for n in a.configs})
if a.list: raise SystemExit
for i, (n, sd) in enumerate(todo, 1):
    print(f"\n##### [{i}/{len(todo)}] abl{n} seed={sd}", flush=True)
    rc = subprocess.call([sys.executable, os.path.abspath(__file__), "--one", str(n), str(sd),
                          "--epochs", str(a.epochs), "--patience", str(a.patience)])
    if rc != 0 or not done(n, sd): print(f"[GAGAL] abl{n} seed={sd} (kode {rc})", flush=True)
print("\nSelesai. Lanjut: python per_patient_dsc.py combined ; python surface_metrics.py combined ; python ablation_table.py")