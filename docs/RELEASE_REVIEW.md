# Release preparation and author review

This independent repository contains the source-only release for `xy-liang22/EchoMERIT`.
The research worktrees, manuscript directory, data, model weights, and historical run outputs
were not modified during release preparation. Publication is authorized by the repository
owner; model weights and restricted artifacts are not part of this release.

## Included

- Active six-tool agent, memory, harness, typed evidence, scorer and native model adapters.
- Attr-Corr extraction, heatmap cache schema, neural/VLM correctors, training and evaluation.
- Benchmark builders, OOF memory/SFT preparation, GRPO, direct VLM evaluation, statistical
  analysis and uncached runtime benchmarking scripts.
- Original focused component tests, a new synthetic release demo and packaging checks.
- Portable config examples, three SFT recipes, the paper F7 command wrapper and paper/code map.
- Five aggregate manuscript table snapshots, with provenance and no patient-level artifacts.

## Excluded (preserved in their original worktrees)

- Other research routes, retired `legacy_v1` / `verge.legacy` implementations, old WP launchers.
- Historical narrative ledgers, chat prompts, audit transcripts, source PDFs, manuscript drafts,
  LaTeX build products, publication workflow backups, and patient-containing figure assets.
- Raw/restricted medical data, split membership manifests, runtime index, clinical labels,
  complete trajectories, API audit logs, scalar predictions, heatmap arrays and weights.
- Personal configs, lab IP addresses, SSH hostnames, secret-file paths, remote deployment helpers.

## Packaging changes (no new scientific experiments)

- Combined `sonoharness` and `verge` under one installable `src/` layout while retaining APIs.
- Omitted the unused old ten-tool imaging service, whose dependency is the retired runtime.
- Removed the exact Conda environment-name requirement; retained asset-existence validation.
- Converted SFT locations to explicit portable placeholders and disabled accidental overwrite.
- Added public native self-hosted API CLI mode using the existing APIPlanner; endpoint use
  requires explicit clinical-input authorization.
- Removed VLM fallback paths that climbed into an author's unrelated local model directories.
- Made cross-package `--verge-src` default to this repository's `src/` directory.
- Changed real-weight optional tests to use `ECHOMERIT_PRETRAINED_ROOT` rather than lab paths;
  the retained hook test now resolves the bundled source directory instead of another checkout.
- Anchored generated asset directories in `.gitignore` so `src/*/models/` remains publishable.
- Kept scientific preprocessing, formulas, gates, cache schema, corrections and rewards intact.

## Assets and metadata not included in this code-only release

1. **Project code license:** neither source worktree supplied a project-wide license grant.
   This release leaves the license unspecified rather than inventing MIT/Apache terms.
2. **Model artifact distribution:** provide approved model-card/download locations for the E3
   LoRA, final F7 update-20 LoRA, and Attr-Corr checkpoints, or explicitly publish code only.
3. **Restricted artifact access:** decide how authorized users obtain the original split/runtime
   index. Until then, document these as prerequisites rather than claiming one-command exact
   reproduction from unrestricted data.
4. **Manuscript link:** add the author-approved public preprint/publication URL and identifier
   when available. No venue, DOI, or arXiv identifier has been fabricated.

Validation actually completed is recorded in `VALIDATION.json`. CUDA/model/data experiments
are not rerun during packaging; CPU synthetic success is not clinical validation.
