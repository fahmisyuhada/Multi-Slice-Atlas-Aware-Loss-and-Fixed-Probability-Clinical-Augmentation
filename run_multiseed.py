"""Jalankan seed tambahan (123, 2024) untuk loss pembanding agar Tabel 3 punya rerata ± SD untuk SEMUA baris.
Pakai (dari folder repo, env tf-gpu):
    python run_multiseed.py --list                       # lihat run yang belum ada, tanpa melatih
    python run_multiseed.py                              # semua loss pembanding, 3 skenario, noaug, seed 123 & 2024
    python run_multiseed.py --losses frs hybrid          # subset loss
    python run_multiseed.py --scenarios pddca            # subset skenario
    python run_multiseed.py --seeds 42 123 2024          # juga isi seed 42 yang kosong (mis. ensemble, ath)
Run yang sudah punya result.json dilewati otomatis, jadi aman dihentikan dan dilanjutkan.
Disarankan di tmux/nohup:  nohup python run_multiseed.py > multiseed.log 2>&1 &
Pengaturan latih HARUS sama dengan run btf/msa2 yang sudah ada (epochs/patience di bawah); cek dengan --check.
"""
import argparse, json, os, glob
ap = argparse.ArgumentParser()
ap.add_argument("--losses", nargs="+", default=["frs","hybrid","csl_ssl","bil","anl","uncertainty","region_edge","ath","ensemble"])
ap.add_argument("--scenarios", nargs="+", default=["pddca","segrap","combined"])
ap.add_argument("--seeds", nargs="+", type=int, default=[123, 2024])
ap.add_argument("--protocol", default="noaug")
ap.add_argument("--epochs", type=int, default=300)
ap.add_argument("--patience", type=int, default=15)
ap.add_argument("--list", action="store_true")
ap.add_argument("--one", nargs=3, metavar=("SCEN","LOSS","SEED"), help="(internal) jalankan satu run di proses ini")
ap.add_argument("--inproc", action="store_true", help="semua run dalam satu proses (cara lama; memori menumpuk)")
ap.add_argument("--check", action="store_true", help="bandingkan epochs_run run btf yang ada dengan --epochs")
a = ap.parse_args()
OUT = "../TRAINED_MODEL/"
def done(sc, ls, pr, sd): return os.path.exists(f"{OUT}EXP_S3_{sc}_{ls}_{pr}_seed{sd}/result.json")
todo = [(sc, ls, sd) for sc in a.scenarios for ls in a.losses for sd in a.seeds if not done(sc, ls, a.protocol, sd)]
if a.check:
    for p in sorted(glob.glob(OUT + "EXP_S3_*_bce_tversky_focal_*noaug_seed*/result.json"))[:6]:
        d = json.load(open(p)); print(d["name"], "epochs_run =", d["epochs_run"], "| steps/epoch =", d["steps_per_epoch"])
    print("--epochs =", a.epochs, "--patience =", a.patience, "(harus sama dengan run btf: batas maksimum 300, patience 15)")
print(f"{len(todo)} run belum ada:"); [print("  ", t) for t in todo]
if a.one:
    from experiment_runner import run_experiment
    sc, ls, sd = a.one[0], a.one[1], int(a.one[2])
    run_experiment(sc, loss=ls, protocol=a.protocol, seed=sd, epochs=a.epochs, patience=a.patience)
    raise SystemExit
if a.list or not todo: raise SystemExit
import subprocess, sys
for i, (sc, ls, sd) in enumerate(todo, 1):
    print(f"\n##### [{i}/{len(todo)}] {sc} {ls} {a.protocol} seed={sd}", flush=True)
    # satu run = satu proses baru: memori RAM/GPU dibebaskan penuh setelah tiap run (mencegah proses 'killed' karena OOM)
    cmd = [sys.executable, os.path.abspath(__file__), "--one", sc, ls, str(sd),
           "--protocol", a.protocol, "--epochs", str(a.epochs), "--patience", str(a.patience)]
    rc = subprocess.call(cmd)
    if rc != 0 or not done(sc, ls, a.protocol, sd):
        print(f"[GAGAL] {sc} {ls} seed={sd} (kode keluar {rc}) - dilanjutkan ke run berikutnya", flush=True)
print("\nSelesai. Lanjut: python per_patient_dsc.py ; python surface_metrics.py ; python table3_full.py")