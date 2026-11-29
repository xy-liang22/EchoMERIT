# EchoMERIT

**Unifying Clinical Experience, Tool Correction, and Deterministic Verification for Echocardiography Agents**

Xinyue Liang · Yue Zhou · Dianye Huang · Zhongliang Jiang

EchoMERIT is a tool-augmented echocardiography agent for clinical questions over full studies,
single videos, spatial outputs, and explicitly supplied text measurements. It combines a
read-only clinical experience memory, attribution-conditioned visual error calibration
(**Attr-Corr**), and an asymmetric deterministic verification harness. Optional patient-OOF
supervised warm-start and verification-guided GRPO train a local Qwen3-8B planner.

This repository brings the paper's two implementation packages together: `sonoharness`
contains the agent, tools, memory, verification, and evaluation; `verge` implements Attr-Corr.
Their Python names are preserved for checkpoint and experiment compatibility.

## Overview

```mermaid
flowchart LR
  Q[Clinical question and authorized input] --> P[Planner]
  M[Read-only clinical experience memory] --> P
  P --> T[Typed echo and clinical tools]
  T --> C[Attr-Corr]
  C --> E[Evidence store]
  E --> H[Deterministic verification harness]
  H -->|bounded correction feedback| P
  H --> A[Evidence-cited answer or abstention]
```

- **Clinical tools:** PanEcho and EchoPrime predictions; EchoNet masks, landmarks, and EF;
  16 deterministic formulas; 19 guideline/reporting rules; study metadata and capability lookup.
- **Memory:** scope-specific calibration priors, workflow playbooks, and training error lessons.
- **Attr-Corr:** 3D attribution calibration for dynamic EF and a zero-RGB, five-fold model for
  multi-head clinical outputs. Raw and corrected predictions remain separately traceable.
- **Verification:** bounded retries for recoverable execution errors and forced abstention for
  explicitly unsupported concepts or image-free questions without measurements.

## Installation

Python 3.12 is recommended. The lightweight package and synthetic demo need no GPU or patient data.

```bash
git clone https://github.com/xy-liang22/EchoMERIT.git
cd EchoMERIT
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
python examples/synthetic_demo.py
python -m pytest tests/release -q
```

For visual inference, Attr-Corr training, or a local planner, install a compatible PyTorch/torchvision
build for your accelerator, then `python -m pip install -e ".[vision,planner,dev]"`.
SFT additionally uses [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory) (paper environment: 0.9.5).
See [setup and model assets](docs/SETUP.md) for the recorded environment and upstream checkpoints.

## Quick start

The [synthetic demo](examples/synthetic_demo.py) runs a deterministic LAVI tool-use episode,
performs formula and guideline checks, and prints the evidence-cited result. Its input and
predictions are fabricated demonstration values, not a clinical example or a performance test.

Real experiments require authorized datasets, frozen local manifests, and model weights.
These are deliberately not bundled. Set local paths using:

```bash
cp configs/paths.example.yaml configs/paths.yaml
# Edit configs/paths.yaml for your storage; keep generated artifacts outside the checkout.
```

The [reproduction guide](docs/REPRODUCIBILITY.md) covers actor-input projection, cache-backed
inference, offline scoring, OOF memory, SFT, GRPO, and Attr-Corr training. A configurable,
explicitly authorized self-hosted API planner is available with `--planner-mode api`.
[Artifact schemas](docs/ARTIFACTS.md) explain which files each stage requires.

## Results reported in the manuscript

Internal EchoToolBench test results below reproduce manuscript Table I. These are
**concept-grounded Strict accuracy (%)** for tool agents, not clinical validation results.

| Planner / configuration | Study (242) | Single-Video (140) | Spatial (45) | Text (500) | Study invalid calls/query |
|---|---:|---:|---:|---:|---:|
| Qwen3-8B base tools | 56.61 | 52.14 | 82.22 | 73.00 | 0.56 |
| + EchoMERIT, no planner training | 68.60 | 67.86 | 82.22 | 91.40 | 0.13 |
| + EchoMERIT, trained local planner | 70.25 | 65.71 | 82.22 | 92.20 | 0.01 |
| DeepSeek-V4.1-Flash base tools | 64.05 | — | — | — | 0.13 |
| + EchoMERIT | 69.83 | — | — | — | 0.09 |
| Qwen3.8-Flash base tools | 63.64 | 60.71 | 82.22 | 99.00 | 0.16 |
| + EchoMERIT | 70.66 | 72.86 | 82.22 | 99.20 | 0.11 |

The trained local operating point is **F7, update 20**, selected on validation. It improves
tool-use discipline; it does not dominate every SFT/scalar-calibration configuration.
External MIMICEchoQA transfer is mixed: the trained 8B system underperforms its base agent,
and output-position priors are strong. See the manuscript appendix and
[evaluation notes](docs/EVALUATION.md); the internal table is not evidence of universal superiority.

The five [aggregate manuscript tables](results/paper_tables/) are included as reporting snapshots.
They do not contain episode traces, patient identifiers, or imaging data. Code and ablation names
are mapped to the paper in [the experiment map](docs/EXPERIMENT_MAP.md).

## Data, weights, and evaluation boundaries

- MIMIC-IV-Echo and MIMICEchoQA must be obtained through their authorized access channels.
  EchoNet datasets and upstream weights retain their original access and license terms.
- Clinical reference measurements and answers are used only by offline builders, scoring,
  and training rewards. Actor inputs and correction caches must exclude reference fields.
  The inference guard is a **cooperative in-process Python audit hook**, not an OS sandbox.
- Study Test242 has historical patient exposure and earlier deterministic Attr-Corr replay.
  A subset without early WP exposure is reported separately; that subset also participated in
  the earlier replay and is not a never-observed holdout. See [evaluation notes](docs/EVALUATION.md).
- Unsupported-concept refusal refers to the declared capability boundary and benchmark templates.
  It is not a general clinical-safety guarantee. Spatial mask success uses Dice >= 0.80.
- Cache-backed agent timings exclude earlier encoder computation. Cold-start timings must include
  decoding, encoders, attribution, calibration, and planner execution.

## Repository layout

```text
src/sonoharness/       Agent, evidence, tools, memory, harness, scoring, native adapters
src/verge/            Attr-Corr models, attribution extraction, datasets, trainers
scripts/sonoharness/  Offline preparation, agent evaluation, post-training, statistics
configs/              Portable paths/API examples and SFT configurations
examples/             Patient-free runnable demonstration
tests/                Release checks and retained component regression suites
docs/                 Setup, reproduction, schemas, evaluation, paper-to-code mapping
results/paper_tables/ Aggregate manuscript tables
tools/                Release validation
```

## Citation and attribution

Use [CITATION.cff](CITATION.cff) for the software citation. No publication venue, DOI, or arXiv
identifier is asserted before an author-provided publication link exists. Please also cite the
upstream models and datasets used in your experiments.

Third-party assets are not relicensed or redistributed by this repository. See
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). No project-wide open-source code license
has been specified for this release; no new license grant is asserted.
