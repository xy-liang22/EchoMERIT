# Setup and model assets

Install the lightweight package first, then the optional components you need. No installation
step downloads clinical datasets or model weights automatically.

| Component | Install / requirement |
|---|---|
| Evidence, tools, synthetic demo | `python -m pip install -e .` |
| Release checks | `python -m pip install -e ".[dev]"` |
| Native visual tools and Attr-Corr | `python -m pip install -e ".[vision,planner]"` |
| Qwen3 planner and GRPO | Compatible CUDA PyTorch + `.[planner]` |
| LoRA SFT | LLaMA-Factory 0.9.5; configs under `configs/sft/` |

The recorded scientific environment used Python 3.12, PyTorch 2.10.0+cu128,
torchvision 0.25.0+cu128, NumPy 1.26.4, scikit-learn 1.7.2, pydicom 3.0.1,
OpenCV 4.10.0, transformers 4.57.1, and PEFT 0.18.1. The dependency ranges in
`pyproject.toml` support installation; they are not a claim of measured parity across versions.
Package installation outside this recorded environment should be validated before comparing scores.

Create the configured output/cache directories in authorized storage before running Attr-Corr:

```bash
mkdir -p /data/echomerit/{processed,results,cache,models/pretrained,models/finetuned}
```

Replace `/data/echomerit` with your own configured root. This command does not create or download raw data.

## External model assets

| Asset | Original source | Expected local location |
|---|---|---|
| Qwen3-8B | `Qwen/Qwen3-8B` on Hugging Face | `models.text_audit_model` in local paths YAML |
| PanEcho source | https://github.com/CarDS-Yale/PanEcho | `<cache_root>/a2/wp3_vendor/panecho_836c46ef6bc4` |
| PanEcho weights | Upstream v1.0 release | `<pretrained_root>/a2/panecho/v1.0/panecho.pt` |
| EchoPrime source and model_data | https://github.com/echonet/EchoPrime | `<cache_root>/a2/wp3_vendor/echoprime_6d9c1eee02ec` |
| EchoNet-LVH source | https://github.com/echonet/lvh | `<cache_root>/a2/wp37_vendor/lvh_8eb4bbd6aef6` |
| EchoNet-LVH weights | Upstream authorized download | `<pretrained_root>/a2/lvh/v1.0/hypertrophy_model.pt` |
| EchoNet-Dynamic mask / EF | https://github.com/echonet/dynamic | `<pretrained_root>/a2/dynamic/v1.0.0/` |
| BiomedBERT | `microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext` | See `verge.models.neural.BiomedBertPromptCache` |
| Local VLM baselines | Their original model cards | Explicit `vlm_models` entries in paths YAML |
| EchoMERIT LoRA and Attr-Corr checkpoints | Author-trained artifacts | User-supplied `--adapter` / `--eval-checkpoints` paths |

Pinned source commits: PanEcho `836c46ef6bc4eace50b7dc36704ecef2d33affde`,
EchoPrime `6d9c1eee02eca040dfb45c0a59cbf7377510f4ec`; the LVH adapter records prefix
`8eb4bbd6aef6`. Verify that prefix against the upstream checkout before use.
The source/cache subdirectory names are retained because they form part of historical cache
identity. Do not rename them or change native preprocessing while claiming frozen-run parity.

Dynamic filenames are `deeplabv3_resnet50_random.pt` and
`r2plus1d_18_32_2_pretrained.pt`. EchoPrime expects upstream `model_data` and candidate
embeddings in its source tree. Never load an untrusted pickle checkpoint.

Weights are not bundled and this preparation does not claim that a public checkpoint URL exists.
See the author review items in `docs/RELEASE_REVIEW.md`.

## Self-hosted API planners

Copy `configs/api.example.json` to `configs/api.local.json`, set the model ID and explicit
approved endpoint, and set `clinical_data_allowed=true` only for infrastructure permitted by
your data agreement. Supply credentials through `ECHOMERIT_API_KEY`; never store credentials
in JSON or commit request/response audit logs. Run with:

```bash
python scripts/sonoharness/run_agent.py run \
  --paths configs/paths.yaml --planner-mode api --api-config configs/api.local.json \
  --actor-inputs /data/echomerit/processed/actor_val.json \
  --bundle /data/echomerit/processed/study_bundle.json \
  --memory /data/echomerit/processed/memory_train.json \
  --arms full --output-dir /data/echomerit/results/api_val
```

This uses native Chat Completions tool calls through the supplied APIPlanner, without a
repository-specific SSH host or secret-file dependency. It is a packaging addition; no
new frontier-model experiment was run during release preparation.
