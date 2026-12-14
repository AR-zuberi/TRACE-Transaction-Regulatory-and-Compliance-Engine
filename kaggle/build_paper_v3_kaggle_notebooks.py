"""Generate the Kaggle notebooks for the conference-paper v3 runs that need Linux or a GPU.

    python kaggle/build_paper_v3_kaggle_notebooks.py

Reuses the shared cells of kaggle/build_kaggle_notebooks.py (same MEGA commit, same pinned
environment, same lab early-stop rule), so these runs match the earlier Kaggle runs. Writes:

  kaggle/kaggle_cpu_paper_v3_build_cache_hi_small_without_payment_format.ipynb      (R1-R3, step 1, CPU)
  kaggle/kaggle_gpu_paper_v3_mega_pna_hi_small_without_payment_format_one_seed.ipynb (R1-R3, step 2, GPU,
        one seed per session: train with the lab protocol, then export the edge scores for the sweep)
  kaggle/kaggle_cpu_paper_v3_b1_gfp_xgboost_hi_small_with_saved_scores.ipynb          (R4a, CPU)

Edit this file, not the .ipynb files.
"""
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).parent
E3 = HERE.parent / "e3_identifier_sweep_hi_small_and_li_small_2026-12-04"
_spec = importlib.util.spec_from_file_location("shared", HERE / "build_kaggle_notebooks.py")
shared = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(shared)
HELPERS, ENV_SETUP, CPU_BUILD, TRAIN_RULE, TRAIN_RUN, TRAIN_REPORT, notebook = (
    shared.HELPERS, shared.ENV_SETUP, shared.CPU_BUILD, shared.TRAIN_RULE, shared.TRAIN_RUN,
    shared.TRAIN_REPORT, shared.notebook)


def embed(path: Path, dest: str, what: str) -> str:
    """A cell that writes one of our scripts, verbatim, into the Kaggle session."""
    return (f"# Verbatim copy of {path.relative_to(HERE.parent)} ({what})\n"
            f"{dest.upper()} = Path('/tmp/{path.name}')\n"
            f"{dest.upper()}.write_text({path.read_text()!r})\n"
            f"print('ready:', {dest.upper()})\n")


# --------------------------------------------------------------------------------------
# R1-R3 step 1 (CPU): processed cache of HI-Small with Payment Format set to one constant
# --------------------------------------------------------------------------------------
NOPF_CACHE_INTRO = r'''
# TR@CE paper v3, R1-R3 step 1: MEGA cache for HI-Small **without Payment Format** (CPU)

Makes a copy of `HI-Small_Trans.csv` in which the Payment Format column holds one constant value ("ACH"); every other byte of every row is unchanged (script `paper_v3_r1_make_hi_small_copy_without_payment_format.py`, embedded below). MEGA then builds its processed cache from that copy exactly as it did for the main runs. MEGA maps each Payment Format string to an integer code (now always 0) and z-normalises each edge feature, mapping a zero-variance column to 0, so the model sees no payment format. The cell after the build checks that MEGA's formatted file has a single Payment Format code.

**Settings:** Accelerator **None (CPU)**. Internet **On**.
**Input:** the public dataset `ealtman2019/ibm-transactions-for-anti-money-laundering-aml`.
**Run:** Save Version → **Save & Run All**.
**Output:** `mega_processed_cache_no_payment_format/AML/Small-HI/processed/*` + `mega_processed_cache_no_payment_format_manifest.json`. Add this output as an input to the GPU notebook `kaggle_gpu_paper_v3_mega_pna_hi_small_without_payment_format_one_seed`.
'''

NOPF_CACHE_PARAMS = r'''
DATASETS = {"Small-HI": "HI-Small_Trans.csv"}
CONFIG_FOR = {"Small-HI": "configs/PNA/AML-Small-HI-MEGA-PNA.yaml"}
'''

NOPF_CACHE_RAW = r'''
import pandas as pd
src = find_one("/kaggle/input/**/HI-Small_Trans.csv", "HI-Small_Trans.csv (IBM AML dataset)")
sh(f"{PY} -I {COPY_SCRIPT} --csv {src} --out-root {DATA}")
raw = DATA / "AML" / "Small-HI" / "raw"
pf_report = json.loads((raw / "payment_format_removed_report.json").read_text())
assert pf_report["data_rows"] == 5078345, pf_report["data_rows"]
lab = pd.read_csv(raw / "HI-Small_Trans.csv", usecols=["Is Laundering", "Payment Format"])
assert lab["Payment Format"].nunique() == 1
manifest = {"versions": VERSIONS, "payment_format_removed": pf_report,
            "datasets": {"Small-HI": {"raw_csv": "HI-Small_Trans.csv (Payment Format constant)",
                                      "transactions": int(len(lab)), "laundering": int(lab["Is Laundering"].sum())}}}
assert manifest["datasets"]["Small-HI"]["laundering"] == 5177
print(manifest["datasets"])
'''

NOPF_CACHE_CHECK = r'''
fmt = pd.read_csv(DATA / "AML" / "Small-HI" / "raw" / "formatted_transactions.csv")
fmt.columns = fmt.columns.str.strip()   # MEGA's header string carries indentation spaces
codes = sorted(fmt["Payment Format"].unique().tolist())
print("Payment Format codes in MEGA's formatted file:", codes)
assert codes == [0], codes
manifest["formatted_payment_format_codes"] = codes
'''

NOPF_CACHE_SAVE = r'''
OUT = WORK / "mega_processed_cache_no_payment_format" / "AML"
src = DATA / "AML" / "Small-HI" / "processed"
dst = OUT / "Small-HI" / "processed"
if dst.exists():
    shutil.rmtree(dst)
shutil.copytree(src, dst)
manifest["datasets"]["Small-HI"]["processed_files"] = {
    p.name: {"bytes": p.stat().st_size, "sha256": sha256(p)} for p in sorted(dst.iterdir())}
(WORK / "mega_processed_cache_no_payment_format_manifest.json").write_text(json.dumps(manifest, indent=1))
print(sh(f"du -sh {OUT}/*", quiet=True))
print("Done. Add this notebook's output as an input to the no-payment-format GPU notebook.")
'''

# --------------------------------------------------------------------------------------
# R1-R3 step 2 (GPU, one seed per session): train, then export edge scores
# --------------------------------------------------------------------------------------
NOPF_TRAIN_INTRO = r'''
# TR@CE paper v3, R1-R3 step 2: MEGA-PNA on HI-Small **without Payment Format**, one seed (GPU)

Same protocol as the main HI-Small runs on the lab PC (official, unmodified MEGA code; config `AML-Small-HI-MEGA-PNA.yaml`; batch 4096 × accumulation 8, 512 iterations per epoch, 100-epoch budget; the lab early-stop rule, embedded verbatim: never before epoch 40, then stop when val F1 and val PR-AUC have not improved by 0.005 for 24 epochs, or train loss is flat and val F1 stalled). The only data change: the processed cache comes from the step 1 notebook, built from a copy of the CSV whose Payment Format column is constant.

**Kaggle only (report as deviations):** Tesla T4 (lab: RTX 4000 Ada), 3 data-loader workers, and a wall-clock cap (`TRAIN_WALL_CAP_H`) that stops training cleanly so the score export still fits in Kaggle's 12 h session. MEGA keeps the best-validation-F1 checkpoint, so stopping loses nothing.

After training, the notebook exports MEGA's score for every validation and test transfer from the best checkpoint (`export_mega_pna_edge_scores_from_checkpoint.py`, embedded), matched to rows of the **original** `HI-Small_Trans.csv`, with the usual self-check (within 0.01 of the run's own stats.json).

**Settings:** Accelerator **GPU T4 x2**. Internet **On**.
**Inputs:** (1) the output of `kaggle_cpu_paper_v3_build_cache_hi_small_without_payment_format`; (2) the public dataset `ealtman2019/ibm-transactions-for-anti-money-laundering-aml`.
**Run:** set `SEED` (0, 1 or 2), then Save Version → **Save & Run All**. One seed per session.
**Output:** `results/mega_pna_no_payment_format_hi_small_seed<S>_100_epochs_kaggle_t4/`, `logs/`, and `mega_pna_edge_scores/` (scores `.csv.gz` + manifest) for the identifier sweep.
'''

NOPF_TRAIN_PARAMS = r'''
SEED = 0                       # change per run: 0, 1, 2 (MEGA seed i is paired with overlay seed i)
MAX_EPOCH = 100                # same budget as the lab HI-Small runs
TRAIN_WALL_CAP_H = 10.75       # leaves time for setup (~10 min) and the score export (~15 min) in 12 h
NUM_WORKERS = 3                # Kaggle GPU sessions have 4 vCPUs
CFG = "configs/PNA/AML-Small-HI-MEGA-PNA.yaml"
CFG_NAME = "AML-Small-HI-MEGA-PNA"
LAB_SETTINGS = ("train.batch_size 4096 optim.batch_accumulation 8 train.iter_per_epoch 512 "
                "wandb.use False")
ALLOC = {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
RUN = f"mega_pna_no_payment_format_hi_small_seed{SEED}_{MAX_EPOCH}_epochs_kaggle_t4"
'''

NOPF_TRAIN_INPUTS = r'''
cache = Path(find_one("/kaggle/input/**/mega_processed_cache_no_payment_format", "no-payment-format cache (step 1 output)"))
manifest = json.loads(Path(find_one("/kaggle/input/**/mega_processed_cache_no_payment_format_manifest.json",
                                    "cache manifest")).read_text())
assert manifest["formatted_payment_format_codes"] == [0], "the cache still has payment formats"
hi = manifest["datasets"]["Small-HI"]
assert (hi["transactions"], hi["laundering"]) == (5078345, 5177), hi
dst = DATA / "AML" / "Small-HI"
(dst / "raw").mkdir(parents=True, exist_ok=True)
if not (dst / "processed").exists():
    shutil.copytree(cache / "AML" / "Small-HI" / "processed", dst / "processed")
CSV = find_one("/kaggle/input/**/HI-Small_Trans.csv", "original HI-Small_Trans.csv (IBM AML dataset)")
print("no-payment-format cache OK; original CSV for row matching:", CSV)
GPU_NAME = VERSIONS["gpu"]
assert GPU_NAME, "No GPU: set Accelerator = GPU T4 x2"
print("GPU:", GPU_NAME)
'''

NOPF_TRAIN_RUN = TRAIN_RUN.replace("--cfg {CFG_LI}", "--cfg {CFG}")
NOPF_TRAIN_REPORT = (TRAIN_REPORT
                     .replace('"dataset": "AMLworld LI-Small", "model": "MEGA-PNA"',
                              '"dataset": "AMLworld HI-Small, Payment Format set to one constant", '
                              '"model": "MEGA-PNA (paper v3 R1-R3)"')
                     .replace('"512 iterations/epoch (paper LI config: full pass)"',
                              '"512 iterations/epoch (paper HI config: 256 at batch 8192)"'))
assert "--cfg {CFG}" in NOPF_TRAIN_RUN and "LI-Small" not in NOPF_TRAIN_REPORT

NOPF_EXPORT = r'''
OUT = WORK / "mega_pna_edge_scores"
OUT.mkdir(parents=True, exist_ok=True)
log_path = WORK / "logs" / f"export_mega_pna_edge_scores_no_payment_format_hi_small_seed{SEED}.log"
cmd = (f"{PY} -u {EXPORT_SCRIPT} --run-dir {save_dir} --mega-repo {MEGA} --data-dir {DATA} "
       f"--transactions-csv {CSV} --out-dir {OUT} --num-workers {NUM_WORKERS} --sampling-draws 1 --device cuda:0")
rc, _ = stream(cmd, cwd=MEGA, log_path=log_path)
if rc:
    raise RuntimeError(f"export failed, see {log_path}")
m = json.loads(next(OUT.glob(f"*seed{SEED}_epoch*_edge_scores_manifest.json")).read_text())
for split in ("val", "test"):
    chk = m["self_check_against_training_run"][split]
    print(split, "export", chk["export"], "run", chk["training_run"], "within 0.01:", chk["within_0.01"])
# name the files so they cannot be mistaken for the main (with payment format) exports
for p in list(OUT.glob("mega_pna_*")):
    p.rename(p.with_name(p.name.replace("mega_pna_", "mega_pna_no_payment_format_", 1)))
print(sh(f"ls -la {OUT}", quiet=True))
'''

# --------------------------------------------------------------------------------------
# R4a (CPU): B1 = GFP + XGBoost, retrained exactly as on the lab PC, now saving its scores
# --------------------------------------------------------------------------------------
B1_INTRO = r'''
# TR@CE paper v3, R4a: B1 (GFP graph features + XGBoost) on HI-Small, saving its scores (CPU)

Re-runs the team's B1 script (`scripts/train_baseline_xgboost_graph_features.py`, embedded below) with the lab PC's package versions (conda env "b1": Python 3.10, snapml 1.17.2, xgboost 3.2.0, numpy 2.2.6, pandas 2.3.3, scikit-learn 1.7.2) and the new `--save-scores` flag. Training is unchanged; the flag only writes each seed's validation and test scores in the layout of the MEGA score export, keyed by the original CSV row, so the identifier sweep can assemble rings from B1 scores with the same Leiden step.

Acceptance check (last cell): test F1 per seed should match the lab run (0.5966 / 0.6035 / 0.6171; mean 60.57 ± 1.04). Small differences can come from 4 CPU threads here vs 8 on the lab PC.

**Settings:** Accelerator **None (CPU)**. Internet **On**.
**Input:** the public dataset `ealtman2019/ibm-transactions-for-anti-money-laundering-aml`.
**Run:** Save Version → **Save & Run All**.
**Output:** `b1_gfp_xgboost_edge_scores/b1_gfp_xgboost_hi_small_seed{0,1,2}_edge_scores_val_test.csv.gz`, `b1_gfp_xgboost_hi_small_3_seeds_with_saved_scores.json`, the log.
'''

B1_ENV = r'''
import os, json, time, subprocess, hashlib, glob
from pathlib import Path
WORK = Path("/kaggle/working")
ENV = Path("/tmp/b1_env")
PY = ENV / "bin" / "python"

def sh(cmd, quiet=False):
    p = subprocess.run(cmd, shell=True, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if not quiet and p.stdout.strip():
        print(p.stdout[-3000:])
    if p.returncode:
        raise RuntimeError(f"failed ({p.returncode}): {cmd}\n{p.stdout[-3000:]}")
    return p.stdout

if not PY.exists():
    sh("curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/1.5.10 | tar -xj -C /tmp bin/micromamba")
    sh(f"/tmp/bin/micromamba -r /tmp/mamba_root create -y -q -p {ENV} -c conda-forge python=3.10 pip", quiet=True)
    sh(f"{PY} -m pip install -q numpy==2.2.6 pandas==2.3.3 scikit-learn==1.7.2 snapml==1.17.2 xgboost==3.2.0", quiet=True)
CHECK = Path("/tmp/b1_env_versions.py")
CHECK.write_text("import json, sys, importlib.metadata as md\n"
                 "import snapml, xgboost  # both must import\n"
                 "v = {p: md.version(p) for p in ['numpy', 'pandas', 'scikit-learn', 'snapml', 'xgboost']}\n"
                 "v['python'] = sys.version.split()[0]\n"
                 "print(json.dumps(v))\n")
VERSIONS = json.loads(sh(f"{PY} {CHECK}", quiet=True).strip().splitlines()[-1])
print(VERSIONS, "| CPUs:", os.cpu_count())
'''

B1_RUN = r'''
CSV = sorted(glob.glob("/kaggle/input/**/HI-Small_Trans.csv", recursive=True))[0]
OUT_JSON = WORK / "b1_gfp_xgboost_hi_small_3_seeds_with_saved_scores.json"
LOG = WORK / "b1_gfp_xgboost_hi_small_3_seeds_with_saved_scores.log"
cmd = (f"{PY} -u {B1_SCRIPT} --csv {CSV} --seeds 0 1 2 --threads {os.cpu_count()} "
       f"--out {OUT_JSON} --save-scores {WORK / 'b1_gfp_xgboost_edge_scores'}")
print("$", cmd)
t0 = time.time()
with open(LOG, "w") as log:
    p = subprocess.Popen(cmd, shell=True, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, bufsize=1,
                         env=dict(os.environ, PYTHONUNBUFFERED="1"))
    for line in p.stdout:
        line = time.strftime("%H:%M:%S ") + line
        log.write(line)
        print(line.rstrip()[:240])
    p.wait()
print(f"finished in {(time.time() - t0) / 3600:.2f} h, code {p.returncode}")
assert p.returncode == 0
'''

B1_CHECK = r'''
LAB = {0: 0.5966125129623229, 1: 0.6034858387799564, 2: 0.6171138506163887}   # lab PC, 25 Nov
res = json.loads(OUT_JSON.read_text())
res["versions"] = VERSIONS
for r in res["runs"]:
    r["lab_test_f1"] = LAB[r["seed"]]
    print(f"seed {r['seed']}: test F1 {r['test_f1']:.4f} (lab {LAB[r['seed']]:.4f}), "
          f"PR-AUC {r['test_pr_auc']:.4f}, best iteration {r['best_iteration']}")
print(f"mean test F1 {res['test_f1_mean']} ± {res['test_f1_std']} (lab 60.57 ± 1.04)")
OUT_JSON.write_text(json.dumps(res, indent=2))
print(sh(f"ls -la {WORK / 'b1_gfp_xgboost_edge_scores'}", quiet=True))
'''

NOTEBOOKS = {
    "kaggle_cpu_paper_v3_build_cache_hi_small_without_payment_format.ipynb": notebook([
        ("markdown", NOPF_CACHE_INTRO), ("code", HELPERS), ("code", NOPF_CACHE_PARAMS),
        ("markdown", "## 1. Environment (same versions as the lab PC)"), ("code", ENV_SETUP),
        ("markdown", "## 2. Copy of the CSV with Payment Format constant"),
        ("code", embed(E3 / "code" / "paper_v3_r1_make_hi_small_copy_without_payment_format.py", "copy_script",
                       "makes the copy")),
        ("code", NOPF_CACHE_RAW),
        ("markdown", "## 3. Build the processed cache (slow, CPU only)"), ("code", CPU_BUILD),
        ("markdown", "## 4. Check: one Payment Format code left"), ("code", NOPF_CACHE_CHECK),
        ("markdown", "## 5. Save the cache as notebook output"), ("code", NOPF_CACHE_SAVE),
    ], accelerator="none"),
    "kaggle_gpu_paper_v3_mega_pna_hi_small_without_payment_format_one_seed.ipynb": notebook([
        ("markdown", NOPF_TRAIN_INTRO), ("code", HELPERS), ("code", NOPF_TRAIN_PARAMS),
        ("markdown", "## 1. Environment (same versions as the lab PC)"), ("code", ENV_SETUP),
        ("markdown", "## 2. Inputs: no-payment-format cache, original CSV"), ("code", NOPF_TRAIN_INPUTS),
        ("markdown", "## 3. Early-stop rule (same as the lab)"), ("code", TRAIN_RULE),
        ("markdown", "## 4. Train (early stop + wall-clock cap)"), ("code", NOPF_TRAIN_RUN),
        ("markdown", "## 5. Result summary"), ("code", NOPF_TRAIN_REPORT),
        ("markdown", "## 6. Export the scores for the identifier sweep"),
        ("code", embed(E3 / "code" / "export_mega_pna_edge_scores_from_checkpoint.py", "export_script",
                       "the E3 score export")),
        ("code", NOPF_EXPORT),
    ], accelerator="gpu"),
    "kaggle_cpu_paper_v3_b1_gfp_xgboost_hi_small_with_saved_scores.ipynb": notebook([
        ("markdown", B1_INTRO),
        ("markdown", "## 1. Environment (same versions as the lab's conda env b1)"), ("code", B1_ENV),
        ("markdown", "## 2. The B1 script"),
        ("code", embed(HERE.parent / "scripts" / "train_baseline_xgboost_graph_features.py", "b1_script",
                       "B1 with --save-scores")),
        ("markdown", "## 3. Train B1 for seeds 0, 1, 2 and save the scores"), ("code", B1_RUN),
        ("markdown", "## 4. Check against the lab run"), ("code", B1_CHECK),
    ], accelerator="none"),
}

if __name__ == "__main__":
    for name, nb in NOTEBOOKS.items():
        (HERE / name).write_text(json.dumps(nb, indent=1) + "\n")
        print("wrote", HERE / name)
