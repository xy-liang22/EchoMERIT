# Evaluation and interpretation

Answer accuracy checks the reported answer against the reference and task tolerance.
Strict accuracy additionally requires at least one task-relevant cited evidence concept.
This is concept relevance, not an independent clinical entailment adjudication. Compound
evidence coverage is also checked by the harness. Correct unsupported-query abstention counts
as correct without a numeric evidence handle. No-Tools comparisons report Answer accuracy
separately because a tool-free model cannot create tool-evidence IDs.

All cohort entries must be scored. Use `run_agent.py score --strict-complete`; missing outputs
otherwise become failures rather than being silently removed. Segmentation success is
Dice >= 0.80; landmark success uses mean point error <= 20 pixels. Neither equals clinical
measurement validation in centimeters. Four-class Spatial EF uses balanced reference classes.

## Exposure history

Global patient assignment prevents current train/val/test overlap. It does not erase earlier
experiments: Study Test242 contains 48 patients, 20 with early WP exposure tags; 12 were in
old visual-head training and 13 in earlier test evaluations, with overlap between these groups.
The full Test242 cohort was also scored by deterministic Attr-Corr replay without an LLM.
A 28-patient subset has no early WP tags, but it also participated in that replay. Call it
"without early WP exposure", not "never observed". Retain this disclosure when reporting
current-agent test results. Post-freeze supplemental ablations should be labeled as such.

## Uncertainty and statistics

`export_paper_stats.py` computes paired exact McNemar tests and bootstrap intervals from
saved episodes. For a patient-clustered interval, the cohort must contain `patient_ref` or
an equivalent validated patient grouping. The historical Text v2 cohort lacks that field:
its fallback grouping is QA ID, so the corresponding intervals are **QA-level bootstrap**,
not patient-clustered intervals. A study handle is a study-level group, not a patient ID.
Do not claim independent-patient precision when grouping information is unavailable.

The VERGE fold models select checkpoints on the held-out training fold. This is not fully
nested cross-fitting; report its model-selection limitation. Validation was repeatedly used
for development. One- or two-question gains and non-significant recipe comparisons should
not be described as clinical generalization or a causal policy-training advantage.

## Scope and deployment limitations

Structured MIMIC reference measurements are weak study-associated references rather than
independently adjudicated pixel measurements. Text v2 supplies standardized scenario
assumptions explicitly; these are not observations from the original patient's chart.
Published refusal rates apply to declared unsupported concepts and benchmark templates.
Ordinary recoverable gates allow bounded retries and can release the draft after the retry
limit; only the declared unsupported/missing-input gates force abstention.

Cache-backed episodes measure planning and interface work. Use the uncached benchmark
separately for decoding + encoders + attribution + live correction + planner cost. A correction
cache hit is not new image acquisition. Native preprocessing and deterministic w0 window
alignment must remain unchanged when comparing correction backends.

MIMICEchoQA has strong answer-position priors (Always-B: 357/622 = 57.40%), unsupported
structures, and measurements requiring absent context. Direct VLMs and tool agents also differ
in input budget and available interfaces. The manuscript reports these trade-offs and negative
transfer results; use its full appendix rather than an isolated favorable number.
