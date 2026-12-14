#!/usr/bin/env bash
# TRACE — capture the seed 0 reference on the lab PC (Ubuntu WSL, RTX 4000 Ada).
#
# Run from the TRACE repo root, in the SAME Python env you trained seed 0 with.
# It writes lab_reference/ — upload that whole folder as ONE private Kaggle dataset.
#
#   CKPT=results/<config>/0/ckpt/39.ckpt \
#   CONFIG=configs/<config>.yaml \
#   RAW_CSV=/path/to/HI-Small_Trans.csv \
#   EVAL_CMD='python main.py --cfg {config} ...  (loads {ckpt}, evaluates the test split)' \
#   bash lab_capture_reference.sh
#
# Optional:
#   DATA_DIR=/path/to/preprocessed   PREPROCESSED="formatted_transactions.csv other.pt"
#     -> hashes those files (relative to DATA_DIR) so Kaggle's preprocessing can be compared.
#
# EVAL_CMD placeholders: {ckpt} {config} {data_dir} {out_dir} {repo}
# Use the EXACT same EVAL_CMD in the Kaggle notebook — same command on both machines.
set -euo pipefail
: "${CKPT:?set CKPT to the seed 0 checkpoint}"
: "${CONFIG:?set CONFIG to the seed 0 config yaml}"
: "${RAW_CSV:?set RAW_CSV to HI-Small_Trans.csv}"

OUT=lab_reference
rm -rf "$OUT"
mkdir -p "$OUT"

echo "[1/5] environment"
python --version > "$OUT/python_version.txt" 2>&1
pip freeze > "$OUT/env.txt"
nvidia-smi > "$OUT/nvidia_smi.txt" 2>&1 || echo "nvidia-smi unavailable" > "$OUT/nvidia_smi.txt"
python - > "$OUT/torch_info.txt" 2>&1 <<'EOF' || echo "  WARNING: could not import torch — are you in the seed 0 environment?"
import torch
print("torch", torch.__version__)
print("cuda", torch.version.cuda)
print("cudnn", torch.backends.cudnn.version())
print("gpu", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none")
EOF

echo "[2/5] code version"
git rev-parse HEAD > "$OUT/git_commit.txt"
git status --porcelain --untracked-files=no > "$OUT/git_status.txt"   # modified tracked files only
if [ -s "$OUT/git_status.txt" ]; then
  echo "  WARNING: uncommitted changes — Kaggle clones the commit, not your working tree."
  echo "           Commit and push first, or the check compares different code."
fi
cp "$CONFIG" "$OUT/config.yaml"

echo "[3/5] checkpoint"
cp "$CKPT" "$OUT/"

echo "[4/5] hashes"
python - "$OUT/hashes.json" <<'EOF'
import hashlib, json, os, sys
def h(p):
    s = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            s.update(b)
    return s.hexdigest()
out = {"raw_csv": h(os.environ["RAW_CSV"]), "checkpoint": h(os.environ["CKPT"]), "preprocessed": {}}
d = os.environ.get("DATA_DIR", "")
for rel in os.environ.get("PREPROCESSED", "").split():
    out["preprocessed"][rel] = h(os.path.join(d, rel))
json.dump(out, open(sys.argv[1], "w"), indent=2)
EOF

echo "[5/5] reference evaluation"
if [ -n "${EVAL_CMD:-}" ]; then
  python - <<'EOF'
import os, subprocess, sys, time
out_dir = os.path.abspath("lab_reference/eval_out")
os.makedirs(out_dir, exist_ok=True)
cmd = os.environ["EVAL_CMD"].format(
    ckpt=os.path.abspath(os.environ["CKPT"]), config=os.environ["CONFIG"],
    data_dir=os.environ.get("DATA_DIR", ""), out_dir=out_dir, repo=os.getcwd())
env = dict(os.environ, CUBLAS_WORKSPACE_CONFIG=":4096:8", PYTHONHASHSEED="0")
print("  $", cmd)
t0 = time.time()
with open("lab_reference/eval.log", "w") as log:
    r = subprocess.run(cmd, shell=True, stdout=log, stderr=subprocess.STDOUT, env=env)
open("lab_reference/eval_seconds.txt", "w").write(f"{time.time() - t0:.1f}\n")
if r.returncode:
    sys.exit(f"  eval failed ({r.returncode}) — see lab_reference/eval.log")
EOF
  if [ -f "$OUT/eval_out/metrics.json" ]; then cp "$OUT/eval_out/metrics.json" "$OUT/metrics.json"; fi
else
  echo "  EVAL_CMD not set — skipped. The check needs it: set EVAL_CMD and re-run."
fi

echo
echo "Done: $OUT/"
ls -la "$OUT"
echo "Upload $OUT/ as a private Kaggle dataset (kaggle.com -> Datasets -> New Dataset)."
