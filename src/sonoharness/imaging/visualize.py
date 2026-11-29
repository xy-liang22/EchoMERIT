"""Controlled scientific video overlays; never invent phase or calibration."""


def movie(obj, sequence, phase, output):
    """Actual pixels and model outputs only; restricted artifact, never a GT overlay."""
    import cv2
    import numpy as np

    from .dicom import frame_timing, frames

    images, fps, _ = frames(obj["dicom_path"])
    signal = np.asarray(
        sequence.get("signal_LVID_pixels", sequence.get("LV_area_pixels")), dtype=float
    )
    times, _ = frame_timing(obj["dicom_path"], len(images), fps)
    if times is not None and len(times) > 1:
        delta = np.diff(times)
        if (delta > 0).all():
            fps = float(1 / np.median(delta))
    height, width = images.shape[1:3]
    writer = cv2.VideoWriter(
        str(output), cv2.VideoWriter_fourcc(*"mp4v"), fps or 25, (width, height + 240)
    )
    if not writer.isOpened():
        raise RuntimeError("MP4 encoder unavailable")
    masks, box = None, None
    if sequence.get("mask_artifact"):
        with np.load(sequence["mask_artifact"]) as artifact:
            masks, box = artifact["masks"], artifact["crop"].astype(int)
    valid = np.isfinite(signal)
    lo, hi = (
        (float(np.nanmin(signal[valid])), float(np.nanmax(signal[valid])))
        if valid.any()
        else (0, 1)
    )
    scale = max(hi - lo, 1)
    points = [
        (
            int(40 + i * (width - 60) / max(len(signal) - 1, 1)),
            int(190 - (v - lo) * 130 / scale),
        )
        if np.isfinite(v)
        else None
        for i, v in enumerate(signal)
    ]
    plot = np.zeros((240, width, 3), np.uint8)
    for left, right in zip(points[:-1], points[1:]):
        if left and right:
            cv2.line(plot, left, right, (0, 220, 0), 1)
    for key, color in [
        ("ED_candidates", (0, 0, 255)),
        ("ES_candidates", (255, 255, 0)),
    ]:
        for index in phase.get(key, []):
            if points[index]:
                cv2.circle(plot, points[index], 4, color, -1)
    for cycle in phase.get("rejected_cycles", []):
        cv2.line(
            plot,
            (int(40 + cycle["ED"] * (width - 60) / max(len(signal) - 1, 1)), 210),
            (int(40 + cycle["next_ED"] * (width - 60) / max(len(signal) - 1, 1)), 210),
            (0, 140, 255),
            5,
        )
    cv2.putText(
        plot,
        "Pixel signal | red ED, cyan ES | orange rejected cycle",
        (8, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        (255, 255, 255),
        1,
    )
    for index, rgb in enumerate(images):
        image = rgb[..., ::-1].copy()
        if masks is not None:
            x0, y0, x1, y1 = box
            mask = cv2.resize(
                masks[index].astype(np.uint8),
                (x1 - x0, y1 - y0),
                interpolation=cv2.INTER_NEAREST,
            ).astype(bool)
            region = image[y0:y1, x0:x1]
            region[mask] = (0.6 * region[mask] + 0.4 * np.array([0, 255, 0])).astype(
                np.uint8
            )
        elif "points" in sequence:
            coordinates = np.asarray(sequence["points"][index], dtype=float)
            for point in coordinates:
                if np.isfinite(point).all():
                    cv2.circle(
                        image, tuple(np.rint(point).astype(int)), 3, (0, 0, 255), -1
                    )
            for left, right in zip(coordinates[:-1], coordinates[1:]):
                if np.isfinite([left, right]).all():
                    cv2.line(
                        image,
                        tuple(np.rint(left).astype(int)),
                        tuple(np.rint(right).astype(int)),
                        (0, 255, 0),
                        2,
                    )
        cycle_id = next(
            (
                c["cycle_index"]
                for c in phase.get("cycles", [])
                if c["ED"] <= index <= c["next_ED"]
            ),
            "unassigned",
        )
        stamp = f"{times[index]:.3f}s" if times is not None else "time unknown"
        cv2.putText(
            image,
            f"Frame {index} | {stamp} | Cycle {cycle_id}",
            (8, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 255),
            1,
        )
        cv2.putText(
            image,
            "CANDIDATE / UNVALIDATED - NO INDEPENDENT PHASE GT",
            (8, 45),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (0, 0, 255),
            1,
        )
        if not phase.get("cycles"):
            cv2.putText(
                image,
                "NO ACCEPTED CYCLE",
                (8, 65),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 140, 255),
                1,
            )
        lower = plot.copy()
        if points[index]:
            cv2.line(
                lower,
                (points[index][0], 40),
                (points[index][0], 200),
                (255, 255, 255),
                1,
            )
        writer.write(np.vstack([image, lower]))
    writer.release()
    check = cv2.VideoCapture(str(output))
    encoded = int(check.get(cv2.CAP_PROP_FRAME_COUNT))
    check.release()
    if encoded != len(images):
        raise ValueError("Encoded frame count mismatch")
    return {
        "frames": encoded,
        "render_fps": fps or 25,
        "render_fps_source": "DICOM timing or video rate"
        if fps
        else "display-only fallback",
        "candidate_cycles": len(phase.get("cycles", [])),
        "rejected_cycles": len(phase.get("rejected_cycles", [])),
        "bytes": output.stat().st_size,
    }
