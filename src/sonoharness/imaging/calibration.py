"""DICOM PS3.3 C.8.5.5 region calibration; no reference measurements are used."""

import math

import numpy as np


def regions(ds):
    fields = [
        "RegionSpatialFormat",
        "RegionDataType",
        "RegionLocationMinX0",
        "RegionLocationMinY0",
        "RegionLocationMaxX1",
        "RegionLocationMaxY1",
        "PhysicalUnitsXDirection",
        "PhysicalUnitsYDirection",
        "PhysicalDeltaX",
        "PhysicalDeltaY",
        "ReferencePixelX0",
        "ReferencePixelY0",
        "ReferencePixelPhysicalValueX",
        "ReferencePixelPhysicalValueY",
    ]
    return [
        {name: float(getattr(r, name)) if hasattr(r, name) else None for name in fields}
        for r in getattr(ds, "SequenceOfUltrasoundRegions", [])
    ]


def contains(r, points):
    box = [
        r.get(k)
        for k in [
            "RegionLocationMinX0",
            "RegionLocationMinY0",
            "RegionLocationMaxX1",
            "RegionLocationMaxY1",
        ]
    ]
    return all(v is not None for v in box) and all(
        box[0] <= x <= box[2] and box[1] <= y <= box[3] for x, y in points
    )


def space_measurement(points, rs):
    points = np.asarray(points, dtype=float)
    matches = [
        r
        for r in rs
        if r["RegionSpatialFormat"] == 1
        and r["PhysicalUnitsXDirection"] == 3
        and r["PhysicalUnitsYDirection"] == 3
        and contains(r, points)
        and all(
            r[k] is not None and math.isfinite(r[k]) and r[k] != 0
            for k in ["PhysicalDeltaX", "PhysicalDeltaY"]
        )
    ]
    scales = {(r["PhysicalDeltaX"], r["PhysicalDeltaY"]) for r in matches}
    if len(scales) != 1:
        return {
            "valid": False,
            "reason": "missing_or_ambiguous_spatial_calibration",
            "value": None,
            "unit": None,
        }
    dx, dy = next(iter(scales))
    delta = points[1] - points[0]
    return {
        "valid": True,
        "value": float(math.hypot(delta[0] * dx, delta[1] * dy)),
        "unit": "cm",
        "source": "DICOM Ultrasound Region Calibration",
        "region": matches[0],
        "clinical_endpoint_validated": False,
    }


def spectral_regions(rs):
    return [
        r
        for r in rs
        if r["RegionSpatialFormat"] == 3
        and r["PhysicalUnitsXDirection"] == 4
        and r["PhysicalUnitsYDirection"] == 7
        and all(
            r[k] is not None and math.isfinite(r[k]) and r[k] != 0
            for k in ["PhysicalDeltaX", "PhysicalDeltaY"]
        )
    ]


def doppler_point(point, r):
    if not contains(r, [point]):
        return {"valid": False, "reason": "peak_outside_spectral_region", "value": None}
    if r["ReferencePixelY0"] is None or r["ReferencePixelPhysicalValueY"] is None:
        return {
            "valid": False,
            "reason": "missing_reference_pixel_or_physical_value",
            "value": None,
        }
    if r not in spectral_regions([r]):
        return {"valid": False, "reason": "wrong_physical_units", "value": None}
    baseline = (
        r["RegionLocationMinY0"]
        + r["ReferencePixelY0"]
        - r["ReferencePixelPhysicalValueY"] / r["PhysicalDeltaY"]
    )
    signed = (
        r["ReferencePixelPhysicalValueY"]
        + (point[1] - r["RegionLocationMinY0"] - r["ReferencePixelY0"])
        * r["PhysicalDeltaY"]
    )
    return {
        "valid": True,
        "signed_cm_s": signed,
        "value": abs(signed) / 100,
        "unit": "m/s",
        "zero_velocity_y": baseline,
        "source": "DICOM signed delta and region-relative reference pixel",
        "anatomical_flow_site_verified": False,
    }


def lvh_transform(shape):
    h, w = shape[:2]
    x0 = y0 = 0
    cw, ch = w, h
    if w / h > 640 / 480:
        x0 = int(round((w - (640 / 480) * h) / 2))
        cw = w - 2 * x0
    elif w / h < 640 / 480:
        y0 = int(round((h - w / (640 / 480)) / 2))
        ch = h - 2 * y0
    if cw <= 0 or ch <= 0:
        raise ValueError("Invalid crop")
    return {
        "crop": [x0, y0, cw, ch],
        "output": [640, 480],
        "original": [w, h],
        "pixel_convention": "OpenCV center-aligned resize",
    }


def original_points(points, transform):
    x0, y0, w, h = transform["crop"]
    ow, oh = transform["output"]
    p = np.asarray(points, dtype=float).copy()
    p[..., 0] = (p[..., 0] + 0.5) * w / ow - 0.5 + x0
    p[..., 1] = (p[..., 1] + 0.5) * h / oh - 0.5 + y0
    return p
