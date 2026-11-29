# Artifact contracts and data access

Generated data live in authorized storage, not this Git checkout. Local path configuration
supplies the storage roots. Historical `a2/` and `verge/` suffixes preserve frozen asset identities.

| Artifact | Producer / source | Role |
|---|---|---|
| `patient_split_v2/patients.json` | Authorized frozen study partition | Single global patient assignment; prior-exposure metadata |
| `runtime_assets/.../index.json` | Authorized imaging inventory and native cache preparation | Study/object inventory and DICOM references, without reference measurements |
| `study_bundle.json` | `build_sonoechobench.py` | `actor_safe=true`; inventory, DICOM demographics, native predictions |
| `tasks/<task_id>.json` | Offline benchmark builders | Reference answers and provenance; evaluator/builders only |
| `cohorts/*.json` | Offline benchmark builders | Frozen train/val/test QA selections; evaluator only |
| `actor_inputs.json` | `run_agent.py project` | Question, options, opaque study handle and optional spatial asset; no targets |
| `memory_train_v4.json` | `build_memory.py` | Aggregated Train calibration and workflow/lesson memory |
| `memory_oof_fold{k}.json` | `build_memory.py --out-oof-dir` | Parent-patient OOF priors for training trajectories |
| Attr-Corr manifests and heatmap arrays | `python -m verge.heatmaps.cache` | Offline neural training inputs; target-bearing manifests never enter actors |
| Actor-safe correction JSONL | `export_verge_caches.py` | Whitelisted predicted correction/probability/risk fields only |
| Episode and API-audit JSON | Agent runner | Restricted traces; keep outside Git even after identifier hashing |

## Exact reproduction versus a new cohort

The released builders consume the original **authorized frozen patient split and runtime index**.
They are not substitutes for those artifacts. Neither the split, restricted runtime index,
original native caches, nor source medical data is redistributed here. Re-deriving a cohort
from a fresh download or choosing new patients is a new experiment, not bitwise reproduction
of the paper. The older project-specific inventory migration pipeline is excluded from this
release; obtain the authorized frozen artifacts through the authors' approved access process.

Input index structure used by native adapters:

```json
{
  "actor_safe": true,
  "studies": {
    "opaque_study_handle": {
      "objects": [{
        "object_id": "opaque_video_handle",
        "dicom_path": "/authorized/path/to/video.dcm",
        "frames": 90,
        "sampling_index": 0,
        "compatibility": {"panecho": true, "echoprime": true}
      }],
      "video_cache": {}
    }
  },
  "live": {"paths": {}, "cache_root": "/authorized/cache", "model_fingerprints": {}}
}
```

This illustrates required keys, not a complete real inventory. Modality compatibility,
frame count, sampling order, model fingerprints, view mapping and metadata must come from
the actual native acquisition pipeline. Do not populate them with guesses.

## Isolation and publication boundaries

Raw MIMIC IDs, medical pixels, structured measurements, reference answers, patient split
manifests, embeddings, heatmaps, bulk predictions, model weights, and complete trajectories
are excluded. Hashing an identifier is not permission to publish its row.
The code defines field names such as `subject_id` and `ground_truth` to read or prohibit them;
those schema names are not patient records.

The inference CLI installs the cooperative Python audit hook and probes file/SQLite denial.
Offline dataset construction, rejection sampling, and GRPO reward computation deliberately
have access to training references; these stages are not OS-isolated actor processes.
