"""Consistent original DICOM height/weight metadata, never clinical target tables."""

import math
import warnings

from .cache import file_identity


def study_context(objects, cache):
    spec = {
        "version": "dicom_demographics_consensus_v1",
        "objects": [file_identity(o["dicom_path"]) for o in objects],
    }
    saved = cache.read("patient_context", spec) if cache else None
    if saved is not None:
        return saved
    import pydicom

    values = {k: set() for k in ["PatientSize", "PatientWeight", "PatientSex"]}
    errors = 0
    for obj in objects:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                ds = pydicom.dcmread(
                    obj["dicom_path"],
                    stop_before_pixels=True,
                    specific_tags=list(values),
                )
            for key in values:
                raw = str(getattr(ds, key, "")).strip()
                if not raw:
                    continue
                if key == "PatientSex":
                    if raw in {"M", "F"}:
                        values[key].add(raw)
                else:
                    v = float(raw)
                    if v > 0 and math.isfinite(v):
                        values[key].add(v)
        except Exception:
            errors += 1
    conflict = [key for key, v in values.items() if len(v) > 1]
    result = {
        "status": "unverified",
        "reason": "missing_or_conflicting_header_metadata",
        "header_read_errors": errors,
        "conflicts": conflict,
        "source": "original DICOM headers; never structured measurements",
        "physical_units": "PatientSize meters; PatientWeight kilograms; DICOM PS3.3 C.7.2.2",
        "clinical_review": "pending",
        "metadata": {},
    }
    if (
        not errors
        and not conflict
        and all(len(values[k]) == 1 for k in ["PatientSize", "PatientWeight"])
    ):
        h = next(iter(values["PatientSize"]))
        w = next(iter(values["PatientWeight"]))
        # Broad engineering data checks, NOT clinical reference limits.
        if 0.3 < h < 3 and 1 < w < 500:
            result.update(
                status="ok",
                reason=None,
                metadata={"height_cm": h * 100, "weight_kg": w},
            )
        else:
            result["reason"] = "header_units_or_plausibility_unverified"
    if len(values["PatientSex"]) == 1:
        result["sex"] = next(iter(values["PatientSex"]))
    if cache:
        cache.write("patient_context", spec, result)
    return result
