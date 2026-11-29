"""Shared read-only DICOM/AVI decoding, preserving original pixel grid."""

import warnings

import numpy as np


def frame_timing(path, count, fps=None):
    """Relative timing from the image header, never from target measurements."""
    import pydicom

    if count < 1:
        return None, "no frames"
    if not str(path).lower().endswith(".avi"):
        ds = pydicom.dcmread(
            path,
            stop_before_pixels=True,
            specific_tags=["FrameTimeVector", "FrameTime", "CineRate"],
        )
        vector = np.asarray(getattr(ds, "FrameTimeVector", []), dtype=float)
        if len(vector) == count and np.isfinite(vector).all() and (vector >= 0).all():
            times = np.cumsum(vector) / 1000
            return (times - times[0]).tolist(), "DICOM FrameTimeVector"
        delta = float(getattr(ds, "FrameTime", 0))
        if delta > 0:
            return (np.arange(count) * delta / 1000).tolist(), "DICOM FrameTime"
        fps = float(getattr(ds, "CineRate", 0)) or fps
    return (
        ((np.arange(count) / fps).tolist(), "nominal video frame rate")
        if fps
        else (None, "unknown")
    )


def frames(path):
    import cv2
    import pydicom

    if str(path).lower().endswith(".avi"):
        cap = cv2.VideoCapture(str(path))
        fps = cap.get(cv2.CAP_PROP_FPS)
        out = []
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            out.append(frame[..., ::-1])
        cap.release()
        return np.array(out), fps, None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ds = pydicom.dcmread(path)
        a = ds.pixel_array
    if int(getattr(ds, "NumberOfFrames", 1)) == 1:
        a = a[None]
    if a.ndim == 3:
        a = np.repeat(a[..., None], 3, -1)
    fps = (
        1000 / float(ds.FrameTime)
        if getattr(ds, "FrameTime", 0)
        else float(getattr(ds, "CineRate", 0)) or None
    )
    return a, fps, ds


def inventory_page(
    rows, study_id, view, modality, policy, include_static, top_k, cursor
):
    """Stable pages over the requested inventory, without dropping object IDs."""
    import base64
    import hashlib
    import json

    limit = 5 if top_k is None else top_k
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 100:
        raise ValueError("top_k must be between 1 and 100")
    signature = hashlib.sha256(
        json.dumps(
            [
                study_id,
                view,
                modality,
                policy,
                include_static,
                [r["object_id"] for r in rows],
            ],
            sort_keys=True,
        ).encode()
    ).hexdigest()[:20]
    offset = 0
    if cursor:
        if not isinstance(cursor, str) or len(cursor) > 300:
            raise ValueError("Invalid inventory cursor")
        try:
            token = json.loads(base64.urlsafe_b64decode(cursor.encode()).decode())
        except Exception as error:
            raise ValueError("Invalid inventory cursor") from error
        if token.get("key") != signature:
            raise ValueError("Cursor does not match this inventory/filter")
        offset = token.get("offset")
        if (
            isinstance(offset, bool)
            or not isinstance(offset, int)
            or not 0 <= offset <= len(rows)
        ):
            raise ValueError("Invalid page offset")
    end = min(offset + limit, len(rows))
    following = (
        base64.urlsafe_b64encode(
            json.dumps({"key": signature, "offset": end}).encode()
        ).decode()
        if end < len(rows)
        else None
    )
    return {
        "videos": rows[offset:end],
        "total_matches": len(rows),
        "total": len(rows),
        "next_cursor": following,
    }
