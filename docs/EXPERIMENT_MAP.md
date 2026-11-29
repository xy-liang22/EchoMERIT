# Paper terminology and implementation map

| Paper term | Implementation | Notes |
|---|---|---|
| EchoMERIT | `sonoharness.core.agent.run_episode` | Native multi-turn tools; bounded budgets |
| EchoToolBench | `scripts/sonoharness/build_*bench.py` | Serialized versions retain `sonoechobench` identifiers |
| Clinical experience memory | `sonoharness.memory.store`, `build_memory.py` | Train priors, hand-authored workflows, aggregated lessons |
| Asymmetric deterministic verification | `sonoharness.harness.verifier` | Gates 1/1b force abstention; recoverable gates use retries |
| Attr-Corr / ZeroRGB-Attr | `verge.models`, `verge.engine.train_nn` | `m2_dist_gated` cache export; five-fold ensemble |
| 3D-Attr | `verge.models.neural`, mode `I5_proto_phase_seg` | R(2+1)D-18 and task-conditioned FiLM |
| Attribution extraction | `verge.heatmaps.extractors`, `verge.heatmaps.cache` | Native preprocessing and w0 alignment |
| Correction-to-agent integration | `sonoharness.harness.verge_adapter` | Raw/corrected evidence provenance |
| OOF-SFT / E3 | `build_sft_dataset.py`, `configs/sft/image_only.yaml` | 1,475 image trajectories; no Text-scope SFT |
| EchoMERIT-RL / F7 upd20 | `train_grpo.py`, `scripts/train_paper_grpo.sh` | SFT init.; harness_v3_cf; PAW guard; validation-selected update 20 |
| Neural/VLM calibration baselines | `verge.engine.train_nn`, `verge.engine.train_vlm` | M0, shuffled inputs, trained VLM correction |
| Direct video VLMs | `eval_direct_vlms.py` | No tools; explicit frame budget |
| Inference versus independent scoring | `run_agent.py run` / `score` | Reference answers never enter actor projection |
| Cold-start latency | `benchmark_b0_uncached_e2e.py` | Live in-memory native predictions and five-fold correction |
| Statistical analysis | `export_paper_stats.py`, `audit_correction_impact.py` | Completeness, paired flips, CI grouping caveats |

The historical `verge.harness.replay` module retains its frozen standalone clinical-rule
mirrors and optional legacy imports for old deterministic comparisons. Its `using_real_sonoharness`
flag must be reported. It is not a learned planner or the current six-tool end-to-end agent.

Legacy WP runs, retired GoalState/coordinator stacks, old A1/B implementations, host-specific
SSH launchers, personal API-key paths, and project-internal narrative ledgers are not included.
Packaging edits are listed in `RELEASE_REVIEW.md`; original file hashes are recorded in
`SOURCE_MANIFEST.json`.
