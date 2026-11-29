# EchoMERIT contributor instructions

Work in this repository only. The original research worktrees and manuscript are source
references, not runtime dependencies or places to edit during release maintenance.

- Keep the `sonoharness` and `verge` package names and serialized schemas compatible with
  existing checkpoints and experiment artifacts. Paper names are mapped in `docs/EXPERIMENT_MAP.md`.
- Read `docs/ARTIFACTS.md` and `docs/EVALUATION.md` before changing evidence, data preparation,
  correction-cache identity, patient splits, scoring, or scientific claims.
- Reuse the existing tools, formulas, preprocessing, and adapters. Do not silently change
  native clip sampling, section mapping, calibration, or physiological thresholds.
- Keep raw medical images, case-level references, split membership, weights, heatmaps,
  complete predictions, credentials, and API audit logs out of Git. Use explicit local paths.
- Benchmark labels are available only to offline builders/evaluators and training rewards.
  Actor-visible caches and inputs must remain reference-free. The audit hook is cooperative,
  not an OS security boundary.
- Distinguish Answer accuracy, concept-grounded Strict accuracy, synthetic test success,
  weak clinical references, historical test exposure, and independently validated outcomes.
- Validate ordinary changes with `python tools/check_release.py`,
  `python -m pytest tests/release -q`, and the smallest relevant retained component tests.
  Run heavyweight CUDA/data experiments only within the user's requested task.
- Record portability changes and actual verification in `docs/RELEASE_REVIEW.md` and
  `docs/VALIDATION.json`. Do not invent an upstream license, checkpoint URL, citation, or result.
