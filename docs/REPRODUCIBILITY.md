# Reproduction guide

Run commands from the checkout root after installation. Each real stage requires authorized
source assets and a fresh output directory. The examples use `/data/echomerit` as a placeholder;
change it consistently with your local configuration. No command below has been executed on
clinical data as part of release preparation.

## 1. CPU-only demonstration and checks

```bash
python examples/synthetic_demo.py
python -m pytest tests/release -q
PYTHONPATH=src python -B tests/sonoharness/test_sonoharness.py
# Full optional component regression suite, after vision/planner dependencies:
PYTHONPATH=src python -m unittest discover -s tests/verge -p 'test_*.py'
```

No patient inputs, local checkpoints, or network access are required by the demo. Some retained
neural integration tests are CUDA/asset dependent and skip when those resources are absent.

## 2. Build reference QA and runtime bundles offline

Place the authorized global patient split and runtime inventory at the paths described in
`ARTIFACTS.md`, then prepare the Study benchmark:

```bash
python scripts/sonoharness/build_sonoechobench.py \
  --paths configs/paths.yaml \
  --out-dataset /data/echomerit/processed/a2/datasets/sonoechobench_v1 \
  --out-bundle /data/echomerit/processed/a2/runtime_assets/sonoharness_v2_bundle/study_bundle.json
python scripts/sonoharness/build_text_reasoning_bench.py \
  --paths configs/paths.yaml \
  --out-dir /data/echomerit/processed/a2/datasets/sonoechobench_v1/text_reasoning_v2
python scripts/sonoharness/build_spatial_bench.py --help
python scripts/sonoharness/build_single_video_bench.py --help
```

Spatial uses official EchoNet partitions. SV v2 pairs a canonical view with the exact
cached w0 clip key; use the supplied CLI options and Attr-Corr manifests to preserve this
identity. The parent-patient relation is required for OOF calibration. Do not fall back to
full-study predictions for a single-video correction cache miss.

## 3. Build OOF memory and Attr-Corr assets

```bash
python scripts/sonoharness/build_memory.py \
  --dataset-root /data/echomerit/processed/a2/datasets/sonoechobench_v1 \
  --bundle /data/echomerit/processed/a2/runtime_assets/sonoharness_v2_bundle/study_bundle.json \
  --single-video-cohort /data/echomerit/processed/a2/datasets/sonoechobench_v1/single_video_v2/cohorts/sv_train_pool_v2.json \
  --single-video-bundle /data/echomerit/processed/a2/runtime_assets/sonoharness_v2_bundle/single_video_bundle_v2.json \
  --out /data/echomerit/processed/memory_train_v4.json \
  --out-oof-dir /data/echomerit/processed/memory_oof_5fold_pat_v4
python -m verge.heatmaps.cache --help
python -m verge.engine.train_nn --help
python -m verge.engine.train_vlm --help
python scripts/sonoharness/export_verge_caches.py dist5fold --help
```

Neural cache generation supports the Dynamic, LVH, and MIMIC PanEcho/EchoPrime tracks.
Train/val are the default preparation splits; sealed test execution needs the corresponding
explicit CLI unlock and a frozen protocol. Train reference manifests must remain offline.
Export actor-safe OOF Train predictions for training and ensemble Val/Test predictions for
inference. `m2_dist_gated` uses median regression and risk-gated mean classification outputs.

## 4. Project, run, and score the agent

```bash
python scripts/sonoharness/run_agent.py project \
  --cohort /data/echomerit/processed/a2/datasets/sonoechobench_v1/cohorts/val_eval_v1.json \
  --out /data/echomerit/processed/actor_val.json
python scripts/sonoharness/run_agent.py run \
  --paths configs/paths.yaml --actor-inputs /data/echomerit/processed/actor_val.json \
  --bundle /data/echomerit/processed/a2/runtime_assets/sonoharness_v2_bundle/study_bundle.json \
  --memory /data/echomerit/processed/memory_train_v4.json \
  --arms full --correction-mode m2_dist \
  --correction-cache /data/echomerit/processed/val_m2_dist_gated_actor_safe.jsonl \
  --output-dir /data/echomerit/results/val_full
python scripts/sonoharness/run_agent.py score \
  --cohort /data/echomerit/processed/a2/datasets/sonoechobench_v1/cohorts/val_eval_v1.json \
  --run-dir /data/echomerit/results/val_full --arms full --strict-complete
```

The CLI's `m2_dist` hook consumes the **already gated** cache file; the export mode determines
the aggregation policy. Use the same evidence cache, prompt, output budget, and backend
configuration for paired comparisons. `--adapter` supplies the SFT/RL LoRA adapter.
For a self-hosted frontier planner see `SETUP.md`. API audit logs contain restricted inputs
and belong in authorized run storage, never Git.

## 5. Planner training

```bash
python scripts/sonoharness/build_sft_dataset.py programmatic --help
python scripts/sonoharness/build_sft_dataset.py reject-sample --help
python scripts/sonoharness/build_sft_dataset.py export --help
# Override model/dataset/output paths for your installation.
llamafactory-cli train configs/sft/image_only.yaml
bash scripts/train_paper_grpo.sh --help
```

The SFT builder uses parent-patient OOF Memory and OOF correction caches, filters trajectories
by the independent scorer, and exports LLaMA-Factory ShareGPT data. It excludes the six imaging
and two Text held-out tasks from planner supervision. Exact candidate counts depend on the
restricted frozen inputs; do not claim a regenerated set is identical without hashing it.

The paper RL recipe starts from image-only E3, uses six rollouts, KL 0.08, learning rate
1.5e-6, temperature 0.80, two PPO epochs, turn weight 0.5, the harness_v3_cf group reward,
PAW=0, curriculum, and mixed-frontier replay. It targets 30 updates; **update 20** is the
validation-selected final operating point. Save all checkpoints and select on validation,
never on Test. The wrapper reconstructs the manuscript-listed settings; unreported options
use the current trainer defaults. The original paper did not archive a separate per-run seed
manifest, so this preparation does not promise bitwise training replication.

## 6. Statistics and runtime

```bash
python scripts/sonoharness/export_paper_stats.py --help
python scripts/sonoharness/audit_correction_impact.py --help
python scripts/sonoharness/benchmark_b0_uncached_e2e.py --help
python scripts/sonoharness/eval_direct_vlms.py --help
python tools/check_release.py
```

Report Answer and Strict metrics, cohort completeness, exact input scope, cache provenance,
patient/exposure history, correction benefits and harms, and uncertainty grouping. Refer to
`EVALUATION.md` before interpreting CI, safety, or latency claims.
