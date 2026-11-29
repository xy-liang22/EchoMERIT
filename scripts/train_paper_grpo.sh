#!/usr/bin/env bash
set -euo pipefail
if [[ "${1:-}" == "--help" ]]; then
  cat <<'HELP'
Run the paper's F7 GRPO recipe after authorized asset preparation.
Required environment variables: MODEL_PATH, SFT_ADAPTER, DATASET_ROOT, STUDY_BUNDLE,
SV_BUNDLE, SV_COHORT, MEMORY, OOF_DIR, CORRECTION_CACHE, OUTPUT_DIR.
CORRECTION_CACHE must be the actor-safe TRAIN OOF cache (never Val/Test).
Optional: PYTHON_BIN (default python), SEED (default 42).
Target 30 effective updates; update 20 is the paper's validation-selected operating point.
HELP
  exit 0
fi
for name in MODEL_PATH SFT_ADAPTER DATASET_ROOT STUDY_BUNDLE SV_BUNDLE SV_COHORT MEMORY OOF_DIR CORRECTION_CACHE OUTPUT_DIR; do
  if [[ -z "${!name:-}" ]]; then
    printf 'Missing required environment variable: %s\n' "$name" >&2
    exit 2
  fi
done
repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
"${PYTHON_BIN:-python}" "$repo_dir/scripts/sonoharness/train_grpo.py" \
  --model-path "$MODEL_PATH" --sft-adapter "$SFT_ADAPTER" \
  --dataset-root "$DATASET_ROOT" --study-bundle "$STUDY_BUNDLE" \
  --sv-bundle "$SV_BUNDLE" --sv-cohort "$SV_COHORT" \
  --memory "$MEMORY" --oof-dir "$OOF_DIR" \
  --correction-mode m2_dist --correction-cache "$CORRECTION_CACHE" \
  --output-dir "$OUTPUT_DIR" --seed "${SEED:-42}" \
  --reward-mode harness_v3_cf --adv-mode dr_grpo --paw-zero \
  --curriculum-easy-to-hard --replay-mixed \
  --study-limit 240 --sv-limit 80 --text-limit 0 \
  --group-size 6 --lr 1.5e-6 --beta 0.08 --temperature 0.80 \
  --ppo-epochs 2 --tool-turn-weight 0.5 --token-level-loss \
  --clip-eps 0.20 --clip-eps-high 0.28 --max-seq-len 5120 \
  --target-updates 30 --save-every-updates 5 --max-steps 640
