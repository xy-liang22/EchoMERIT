"""Local cyclic extrema with continuity checks; candidates are not clinical phase GT."""

import numpy as np
from scipy.signal import find_peaks


def phase_candidates(signal, fps, timestamps=None):
    x = np.asarray(signal, dtype=float)
    times = (
        np.asarray(timestamps, dtype=float)
        if timestamps is not None
        else np.arange(len(x)) / fps
        if fps
        else np.full(len(x), np.nan)
    )
    if len(times) != len(x):
        raise ValueError("Timestamp and signal lengths differ")
    if timestamps is not None and len(times) > 1:
        deltas = np.diff(times)
        if np.isfinite(deltas).all() and (deltas > 0).all():
            fps = float(1 / np.median(deltas))
    valid = np.isfinite(x) & (x > 0)
    if len(x) < 25 or valid.mean() < 0.9:
        return {
            "status": "failed",
            "reason": "insufficient_valid_temporal_signal",
            "valid_fraction": float(valid.mean()) if len(x) else 0.0,
            "fps": fps,
            "method_version": "a2.phase_candidates.3",
            "cycles": [],
        }
    gaps = np.where(~valid)[0]
    if len(gaps) and any(
        len(g) > 2 for g in np.split(gaps, np.where(np.diff(gaps) > 1)[0] + 1)
    ):
        return {
            "status": "failed",
            "reason": "long_invalid_gap",
            "cycles": [],
            "valid_fraction": float(valid.mean()),
            "fps": fps,
            "method_version": "a2.phase_candidates.3",
        }
    x = np.interp(np.arange(len(x)), np.where(valid)[0], x[valid])
    y = np.convolve(
        np.pad(x, (2, 2), mode="edge"), np.array([1, 2, 3, 2, 1]) / 9, mode="valid"
    )
    prominence = max(float(np.median(y)) * 0.02, float(np.ptp(y)) * 0.1)
    distance = max(3, int(fps * 0.25)) if fps else 25
    ed, _ = find_peaks(y, distance=distance, prominence=prominence)
    es, _ = find_peaks(-y, distance=distance, prominence=prominence)
    cycles, rejected = [], []
    for cycle_index, (left, right) in enumerate(zip(ed[:-1], ed[1:])):
        interval = {"cycle_index": cycle_index, "ED": int(left), "next_ED": int(right)}
        mid = [int(i) for i in es if left < i < right]
        if len(mid) != 1:
            rejected.append(
                {
                    **interval,
                    "reason": "not_one_systolic_extremum",
                    "ES_candidates": mid,
                }
            )
            continue
        duration = (
            float(times[right] - times[left])
            if np.isfinite(times[[left, right]]).all()
            else None
        )
        if duration is not None and not 0.3 <= duration <= 2.0:
            rejected.append(
                {
                    **interval,
                    "ES": mid[0],
                    "reason": "period_outside_engineering_bounds",
                    "duration_seconds": duration,
                }
            )
            continue
        cycles.append(
            {
                **interval,
                "ED": int(left),
                "ES": mid[0],
                "next_ED": int(right),
                "duration_seconds": duration,
                "amplitude_fraction": float((y[left] - y[mid[0]]) / y[left]),
                "ED_timestamp_seconds": float(times[left])
                if np.isfinite(times[left])
                else None,
                "ES_timestamp_seconds": float(times[mid[0]])
                if np.isfinite(times[mid[0]])
                else None,
                "validity": "candidate",
            }
        )
    return {
        "status": "unverified" if cycles else "failed",
        "reason": "candidate_cycles_not_ECG_or_expert_verified"
        if cycles
        else "no_consistent_local_cycle",
        "cycles": cycles,
        "rejected_cycles": rejected,
        "method_version": "a2.phase_candidates.3",
        "independent_phase_reference": "unavailable",
        "ED_candidates": sorted(
            {c["ED"] for c in cycles} | {c["next_ED"] for c in cycles}
        ),
        "ES_candidates": [c["ES"] for c in cycles],
        "valid_fraction": float(valid.mean()),
        "fps": fps,
        "QC": "local extrema; <=2 interpolated missing frames; period/amplitude checks; engineering thresholds",
        "area_fractional_change_is_not_EF": True,
    }
