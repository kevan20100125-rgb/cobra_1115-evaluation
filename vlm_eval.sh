#!/bin/bash
#SBATCH --job-name=vlm_eval
#SBATCH --account=MST114205
#SBATCH --partition=dev
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --time=2:00:00
#SBATCH -o outputs/slurm/%x_%j.out
#SBATCH -e outputs/slurm/%x_%j.err

set -euo pipefail

# ==============================
# 1. Runtime environment
# ==============================
module load cuda/12.4

# conda activate (nounset-safe)
set +u
source /work/asdf1234/miniconda3/etc/profile.d/conda.sh
conda activate cobra
set -u

export ADDR2LINE=${ADDR2LINE:-$(command -v addr2line || true)}
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-6}"

# ==============================
# 2. Cobra repo wiring
# ==============================

# cobra_1115 project root (required for fake-quant)
export COBRA_1115_ROOT="${COBRA_1115_ROOT:-/work/asdf1234/cobra_1115}"
export PYTHONPATH="${COBRA_1115_ROOT}:${PYTHONPATH:-}"

# base float model id (for cobra.load)
export COBRA_MODEL_BASE_ID="${COBRA_MODEL_BASE_ID:-cobra+3b}"

# Baseline:
#   - weights: fake-quant (W8/W4/W2)
#   - activations: float (no pct_hi_lo, no rotation, no fusion)
export BACKEND="${BACKEND:-fake}"   # float | fake
export BITS="${BITS:-W8}"           # W8 | W4 | W2 (legacy W8A8 accepted)

BACKEND_LOWER="$(echo "${BACKEND}" | tr 'A-Z' 'a-z')"
case "${BACKEND_LOWER}" in
  float|fake) ;;
  *)
    echo "[ERROR] Unsupported BACKEND='${BACKEND}'. Only BACKEND=float|fake is supported." >&2
    exit 1
    ;;
esac

# Normalize BITS -> "W{2|4|8}"
# Accept legacy forms: W8A8 / w4a4 / W2A2 ...
BITS_UPPER="$(echo "${BITS}" | tr 'a-z' 'A-Z')"
if [[ "${BITS_UPPER}" =~ ^W([0-9]+)$ ]]; then
  W_BITS="${BASH_REMATCH[1]}"
elif [[ "${BITS_UPPER}" =~ ^W([0-9]+)A([0-9]+)$ ]]; then
  W_BITS="${BASH_REMATCH[1]}"
else
  echo "[ERROR] Invalid BITS='${BITS}'. Use W8/W4/W2 (legacy W8A8 accepted)." >&2
  exit 1
fi

case "${W_BITS}" in
  2|4|8) ;;
  *)
    echo "[ERROR] Unsupported weight bits W${W_BITS}. Use W8/W4/W2." >&2
    exit 1
    ;;
esac

BITS_STAGE1="W${W_BITS}"
BITS_LOWER="$(echo "${BITS_STAGE1}" | tr 'A-Z' 'a-z')"

# ==============================
# 3. Project roots
# ==============================

VLM_ROOT="${VLM_ROOT:-/work/asdf1234/vlm-evaluation}"
cd "${VLM_ROOT}"

mkdir -p outputs/slurm
mkdir -p results

# ==============================
# 4. Controls
# ==============================

MODE="${MODE:-full}"  # prepare | evaluate | score | full

DATA_ROOT="${DATA_ROOT:-/work/asdf1234/datasets}"
DATASET_FAMILY="${DATASET_FAMILY:-text-vqa}"
DATASET_KEY="${DATASET_KEY:-TEXTVQA_SLIM}"

MODEL_FAMILY="${MODEL_FAMILY:-cobra}"

# MODEL_ID:
#   float: cobra+3b
#   fake : cobra+3b-ptq-w8-fake   (W-only)
case "${BACKEND_LOWER}" in
  float)
    MODEL_ID="${MODEL_ID:-${COBRA_MODEL_BASE_ID}}"
    MODEL_DIR=""
    ;;
  fake)
    MODEL_ID="${MODEL_ID:-${COBRA_MODEL_BASE_ID}-ptq-${BITS_LOWER}-${BACKEND_LOWER}}"
    MODEL_DIR="${MODEL_DIR:-${COBRA_1115_ROOT}}"
    ;;
esac

RESULTS_DIR="${RESULTS_DIR:-results}"
HF_TOKEN_PATH="${HF_TOKEN_PATH:-${VLM_ROOT}/.hf_token}"

export MODE DATA_ROOT DATASET_FAMILY DATASET_KEY
export MODEL_FAMILY MODEL_ID MODEL_DIR
export RESULTS_DIR HF_TOKEN_PATH
export BITS="${BITS_STAGE1}" BACKEND COBRA_MODEL_BASE_ID COBRA_1115_ROOT

# ==============================
# 4.5 Optional LLM mixer rotation controls (default OFF)
# ==============================
# Enable by setting:
#   export COBRA_LLM_MIXER_ROTATE=1
#
# Optional knobs:
#   COBRA_LLM_MIXER_ACT_KLT=1                 # enable act-KLT (IN side)
#   COBRA_LLM_MIXER_OUT_TRANSFORM=1           # enable output-side transform (requires OUT payload)
#   COBRA_LLM_MIXER_BLOCK=512                 # block size
#   ACT_KLT_OUTPROJ_IN=/path/to/in.pt         # required if ACT_KLT=1
#   ACT_KLT_OUTPROJ_OUT=/path/to/out.pt       # required if OUT_TRANSFORM=1
#   COBRA_LLM_MIXER_TARGETS=out_proj          # keep default
#   COBRA_LLM_MIXER_KLT_DTYPE=fp32|fp16       # optional (fp32 default)
#
# Strongly recommended when rotation is enabled:
#   COBRA_DISABLE_MAMBA_FAST_PATH=1           # avoids bypassing nn.Linear hooks
#
export COBRA_LLM_MIXER_ROTATE="${COBRA_LLM_MIXER_ROTATE:-0}"

if [[ "${COBRA_LLM_MIXER_ROTATE}" == "1" ]]; then
  export COBRA_LLM_MIXER_HADAMARD="${COBRA_LLM_MIXER_HADAMARD:-1}"
  export COBRA_LLM_MIXER_TARGETS="${COBRA_LLM_MIXER_TARGETS:-out_proj}"
  export COBRA_LLM_MIXER_BLOCK="${COBRA_LLM_MIXER_BLOCK:-512}"

  # act-KLT (IN)
  export COBRA_LLM_MIXER_ACT_KLT="${COBRA_LLM_MIXER_ACT_KLT:-0}"
  if [[ "${COBRA_LLM_MIXER_ACT_KLT}" == "1" ]]; then
    export ACT_KLT_OUTPROJ_IN="${ACT_KLT_OUTPROJ_IN:-${COBRA_1115_ROOT}/outputs/quantize/act_klt_outproj_in_bs${COBRA_LLM_MIXER_BLOCK}/act_klt_outproj_in.pt}"
  fi

  # output-side transform (optional)
  export COBRA_LLM_MIXER_OUT_TRANSFORM="${COBRA_LLM_MIXER_OUT_TRANSFORM:-0}"
  if [[ "${COBRA_LLM_MIXER_OUT_TRANSFORM}" == "1" ]]; then
    export ACT_KLT_OUTPROJ_OUT="${ACT_KLT_OUTPROJ_OUT:-${COBRA_1115_ROOT}/outputs/quantize/act_klt_outproj_out_bs${COBRA_LLM_MIXER_BLOCK}/act_klt_outproj_out.pt}"
  fi

  # ensure mamba slow path so hooks are honored
  export COBRA_DISABLE_MAMBA_FAST_PATH="${COBRA_DISABLE_MAMBA_FAST_PATH:-1}"

  echo "[INFO] COBRA_LLM_MIXER_ROTATE=1"
  echo "[INFO] COBRA_LLM_MIXER_HADAMARD=${COBRA_LLM_MIXER_HADAMARD}"
  echo "[INFO] COBRA_LLM_MIXER_TARGETS=${COBRA_LLM_MIXER_TARGETS}"
  echo "[INFO] COBRA_LLM_MIXER_BLOCK=${COBRA_LLM_MIXER_BLOCK}"
  echo "[INFO] COBRA_LLM_MIXER_ACT_KLT=${COBRA_LLM_MIXER_ACT_KLT}"
  if [[ "${COBRA_LLM_MIXER_ACT_KLT}" == "1" ]]; then
    echo "[INFO] ACT_KLT_OUTPROJ_IN=${ACT_KLT_OUTPROJ_IN}"
  fi
  echo "[INFO] COBRA_LLM_MIXER_OUT_TRANSFORM=${COBRA_LLM_MIXER_OUT_TRANSFORM}"
  if [[ "${COBRA_LLM_MIXER_OUT_TRANSFORM}" == "1" ]]; then
    echo "[INFO] ACT_KLT_OUTPROJ_OUT=${ACT_KLT_OUTPROJ_OUT}"
  fi
  echo "[INFO] COBRA_DISABLE_MAMBA_FAST_PATH=${COBRA_DISABLE_MAMBA_FAST_PATH}"
else
  echo "[INFO] COBRA_LLM_MIXER_ROTATE=0"
fi

echo "[INFO] MODE=${MODE}"
echo "[INFO] DATASET_FAMILY=${DATASET_FAMILY}, DATASET_KEY=${DATASET_KEY}"
echo "[INFO] MODEL_FAMILY=${MODEL_FAMILY}"
echo "[INFO] MODEL_ID=${MODEL_ID}"
echo "[INFO] MODEL_DIR(run_dir)=${MODEL_DIR}"
echo "[INFO] RESULTS_DIR=${RESULTS_DIR}"
echo "[INFO] HF_TOKEN_PATH=${HF_TOKEN_PATH}"
echo "[INFO] VLM_ROOT=${VLM_ROOT}"
echo "[INFO] COBRA_1115_ROOT=${COBRA_1115_ROOT}"
echo "[INFO] BACKEND=${BACKEND}, BITS=${BITS}"

# ==============================
# 5. Dataset prepare (scripts/datasets/prepare.py)
# ==============================
if [[ "${MODE}" == "prepare" || "${MODE}" == "full" ]]; then
  echo "[STEP] Running vlm-evaluation dataset prepare (family=${DATASET_FAMILY})..."

  python - << 'PY'
import os
from pathlib import Path

from scripts.datasets.prepare import DatasetPreparationConfig, prepare

dataset_family = os.environ.get("DATASET_FAMILY", "vqa-v2")
data_root = Path(os.environ.get("DATA_ROOT", "/work/asdf1234/datasets"))
hf_token_path = Path(os.environ.get("HF_TOKEN_PATH", ".hf_token"))

if not hf_token_path.is_file():
    raise SystemExit(
        f"[ERROR] HF token file not found: {hf_token_path}\n"
        f"        Please create it (one-line token) or set HF_TOKEN_PATH correctly."
    )

cfg = DatasetPreparationConfig(
    dataset_family=dataset_family,
    root_dir=data_root,
    hf_token=hf_token_path,
)

prepare(cfg)
PY

  echo "[STEP] Dataset prepare finished for family=${DATASET_FAMILY}"
fi

# ==============================
# 6. Evaluate (scripts/evaluate.py)
# ==============================
if [[ "${MODE}" == "evaluate" || "${MODE}" == "full" ]]; then
  echo "[STEP] Running vlm-evaluation evaluate.py ..."

  python - << 'PY'
import os
from pathlib import Path

from vlm_eval.conf.datasets import DatasetConfig, DatasetRegistry
from scripts.evaluate import EvaluationConfig, evaluate

dataset_key = os.environ.get("DATASET_KEY", "VQAv2_FULL")
data_root = Path(os.environ.get("DATA_ROOT", "/work/asdf1234/datasets"))

model_family = os.environ.get("MODEL_FAMILY", "cobra")
model_id = os.environ.get("MODEL_ID", "cobra+3b")
model_dir_str = os.environ.get("MODEL_DIR", "").strip()
results_dir = Path(os.environ.get("RESULTS_DIR", "results"))
hf_token_path = Path(os.environ.get("HF_TOKEN_PATH", ".hf_token"))

hf_token = hf_token_path

try:
    ds_enum = DatasetRegistry[dataset_key]
except KeyError as e:
    raise SystemExit(
        f"[ERROR] Unknown DATASET_KEY={dataset_key!r}. "
        f"Please verify DatasetRegistry in vlm_eval/conf/datasets.py."
    ) from e

ds_cls = DatasetConfig.get_choice_class(ds_enum.dataset_id)
dataset_cfg = ds_cls()
dataset_cfg.root_dir = data_root

model_dir = Path(model_dir_str) if model_dir_str else None

cfg = EvaluationConfig(
    dataset=dataset_cfg,
    model_family=model_family,
    model_id=model_id,
    model_dir=model_dir,
    results_dir=results_dir,
    hf_token=hf_token,
)

evaluate(cfg)
PY

  echo "[STEP] Evaluate finished for MODEL_FAMILY=${MODEL_FAMILY}, MODEL_ID=${MODEL_ID}, DATASET_KEY=${DATASET_KEY}"
fi

# ==============================
# 7. Score (scripts/score.py)
# ==============================
if [[ "${MODE}" == "score" || "${MODE}" == "full" ]]; then
  echo "[STEP] Running vlm-evaluation score.py ..."

  python - << 'PY'
import os
import inspect
from pathlib import Path

from scripts.score import ScoreConfig, score
from vlm_eval.conf.datasets import DatasetConfig, DatasetRegistry

dataset_key = os.environ.get("DATASET_KEY", "VQAv2_FULL")
results_dir = Path(os.environ.get("RESULTS_DIR", "results"))
model_id = os.environ.get("MODEL_ID", "cobra+3b")
data_root = Path(os.environ.get("DATA_ROOT", "/work/asdf1234/datasets"))

sig = inspect.signature(ScoreConfig)
params = sig.parameters

kwargs = {}

def _build_dataset_cfg(key: str):
    try:
        ds_enum = DatasetRegistry[key]
    except KeyError as e:
        raise SystemExit(
            f"[ERROR] Unknown DATASET_KEY={key!r}. "
            f"Please verify DatasetRegistry in vlm_eval/conf/datasets.py."
        ) from e

    ds_cls = DatasetConfig.get_choice_class(ds_enum.dataset_id)
    cfg = ds_cls()
    cfg.root_dir = data_root
    return cfg

# dataset selector (API differs across repo revisions)
# Prefer passing DatasetConfig instance when possible; score.py often expects cfg.dataset.dataset_id
if "dataset" in params:
    kwargs["dataset"] = _build_dataset_cfg(dataset_key)
elif "dataset_key" in params:
    kwargs["dataset_key"] = dataset_key
elif "dataset_name" in params:
    kwargs["dataset_name"] = dataset_key
elif "dataset_id" in params:
    kwargs["dataset_id"] = dataset_key

# results dir (API differs across repo revisions)
if "results_dir" in params:
    kwargs["results_dir"] = results_dir
elif "root_dir" in params:
    kwargs["root_dir"] = results_dir
elif "results_root" in params:
    kwargs["results_root"] = results_dir
elif "predictions_dir" in params:
    kwargs["predictions_dir"] = results_dir

# model selector (API differs across repo revisions)
if "model_id" in params:
    kwargs["model_id"] = model_id
elif "model" in params:
    kwargs["model"] = model_id

try:
    cfg = ScoreConfig(**kwargs)
except TypeError as e:
    raise SystemExit(
        "[ERROR] Failed to construct ScoreConfig with inferred kwargs.\n"
        f"  inferred kwargs={kwargs}\n"
        f"  ScoreConfig signature={sig}\n"
        f"  original error: {e}"
    )

score(cfg)
PY

  echo "[STEP] Score finished for DATASET_KEY=${DATASET_KEY}"
fi
echo "[INFO] vlm-evaluation script completed."
