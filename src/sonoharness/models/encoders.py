"""Pinned native model loaders/preprocessing, extracted from the tested WP3 adapter.
No dataset audit, SQLite, Structured Measurement or report dependency.
"""

import contextlib
import hashlib
import importlib.util
import io
import os
import pickle
import sys
import warnings
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np


def iter_pixels(*args, **kwargs):
    from pydicom.pixels import iter_pixels as decode

    return decode(*args, **kwargs)


def clean(obj):
    if isinstance(obj, dict):
        return {str(k): clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean(x) for x in obj]
    if isinstance(obj, np.ndarray):
        return clean(obj.tolist())
    if isinstance(obj, (float, np.floating)):
        return float(obj) if np.isfinite(obj) else None
    if isinstance(obj, np.integer):
        return int(obj)
    return obj


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@contextlib.contextmanager
def cwd(path):
    old = os.getcwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(old)


def load_panecho(cfg, device):
    import torch
    import torchvision

    vendor = Path(cfg["cache_root"]) / "a2/wp3_vendor/panecho_836c46ef6bc4"
    allowed = {
        (module, name): value
        for module, name, value in [
            ("numpy.core.multiarray", "_reconstruct", np.core.multiarray._reconstruct),
            ("numpy._core.multiarray", "_reconstruct", np.core.multiarray._reconstruct),
            ("numpy", "ndarray", np.ndarray),
            ("numpy", "dtype", np.dtype),
            ("numpy.core.multiarray", "scalar", np.core.multiarray.scalar),
            ("numpy._core.multiarray", "scalar", np.core.multiarray.scalar),
        ]
    }

    class Restricted(pickle.Unpickler):
        def find_class(self, module, name):
            if (module, name) not in allowed:
                raise ValueError("Unexpected task metadata class")
            return allowed[module, name]

    raw = Restricted(io.BytesIO((vendor / "content/tasks.pkl").read_bytes())).load()
    specs = [
        {
            "name": k,
            "type": v["task_type"],
            "classes": v["class_names"].tolist(),
            "mean": float(v["mean"]) if np.isfinite(v["mean"]) else None,
        }
        for k, v in raw.items()
    ]
    module = load_module("a2_panecho_models", vendor / "src/models.py")
    original = torchvision.models.convnext_tiny

    def no_download(*args, **kwargs):
        kwargs["weights"] = None
        return original(*args, **kwargs)

    with patch.object(torchvision.models, "convnext_tiny", no_download):
        encoder = module.FrameTransformer("convnext_tiny", 8, 4, 0.0, "mean", 16)
    tasks = [
        SimpleNamespace(
            task_name=s["name"],
            task_type=s["type"],
            class_names=np.array(s["classes"]),
            mean=s["mean"],
        )
        for s in specs
    ]
    model = module.MultiTaskModel(
        encoder, encoder.encoder.n_features, tasks, 0.25, True
    )
    checkpoint = Path(cfg["pretrained_root"]) / "a2/panecho/v1.0/panecho.pt"
    weights = torch.load(checkpoint, map_location="cpu", weights_only=True)["weights"]
    del weights["encoder.time_encoder.pe"]
    result = model.load_state_dict(weights, strict=False)
    assert (
        result.missing_keys == ["encoder.time_encoder.pe"]
        and not result.unexpected_keys
    )
    model.eval().to(device)
    return model, {
        "upstream_commit": "836c46ef6bc4eace50b7dc36704ecef2d33affde",
        "output_fields": len(specs),
        "learned_task_heads": len(specs),
        "task_specs": specs,
        "missing_keys": result.missing_keys,
        "input_layout": "upstream B,C,T,H,W and native reshape retained",
    }


def panecho_clip(frames):
    import torch

    # The pinned loader uses cv2 BGR, resize256, center224, ImageNet normalization.
    bgr = [
        cv2.resize(frame[..., ::-1], (256, 256), interpolation=cv2.INTER_AREA)[
            16:240, 16:240
        ]
        for frame in frames
    ]
    x = torch.from_numpy(np.stack(bgr).transpose(3, 0, 1, 2).copy()).float() / 255
    x = (x - torch.tensor([0.485, 0.456, 0.406])[:, None, None, None]) / torch.tensor(
        [0.229, 0.224, 0.225]
    )[:, None, None, None]
    return x


def load_echoprime(cfg, device, log):
    import torch

    vendor = Path(cfg["cache_root"]) / "a2/wp3_vendor/echoprime_6d9c1eee02ec"
    sys.path.insert(0, str(vendor))
    original_load = torch.load

    def cpu_load(*args, **kwargs):
        kwargs["map_location"] = "cpu"
        kwargs["weights_only"] = True
        return original_load(*args, **kwargs)

    with cwd(vendor), contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
        module = load_module("a2_echoprime_model", vendor / "echo_prime/model.py")
        module.tqdm = lambda iterable, **kwargs: iterable
        with patch.object(torch, "load", cpu_load):
            model = module.EchoPrime(device=device)
    assert model.device.type == torch.device(device).type and model.device.index in [
        None,
        0,
    ]
    names = [x for values in model.section_to_phenotypes.values() for x in values]
    return (
        model,
        module,
        vendor,
        {
            "upstream_commit": "6d9c1eee02eca040dfb45c0a59cbf7377510f4ec",
            "output_fields": len(names),
            "learned_task_heads": 0,
            "metric_names": names,
            "prediction_method": "retrieval_label_aggregation_not_multitask_heads",
            "coarse_views": module.utils.COARSE_VIEWS,
            "candidate_embeddings_shape": list(model.candidate_embeddings.shape),
        },
    )


def echoprime_video(model, module, vendor, path, temp, device):
    import pydicom
    import torch

    temp.mkdir(parents=True, exist_ok=False)
    (temp / "input.dcm").symlink_to(path)
    original_read = pydicom.dcmread

    def legacy_read(*args, **kwargs):
        ds = original_read(*args, **kwargs)
        ds.pixel_array_options(use_v2_backend=True)
        return ds

    log = io.StringIO()
    with (
        cwd(vendor),
        warnings.catch_warnings(record=True) as warning_records,
        contextlib.redirect_stdout(log),
        contextlib.redirect_stderr(log),
    ):
        with patch.object(pydicom, "dcmread", legacy_read):
            x = model.process_dicoms(str(temp))
    if "Error masking returned as is." in log.getvalue():
        raise ValueError("native_mask_fallback_not_accepted")
    assert x.shape == (1, 3, 16, 224, 224) and torch.isfinite(x).all()
    if x.std().item() < 1e-6:
        raise ValueError("constant_preprocessed_clip")
    with torch.inference_mode():
        encoded = model.encode_study(x).detach().cpu()
    view_index = int(encoded[0, 512:].argmax())
    return (
        encoded,
        x[0],
        {
            "clip_starts": [0],
            "clip_length": 16,
            "stride": 2,
            "view": module.utils.COARSE_VIEWS[view_index],
            "input_sha256": hashlib.sha256(x.numpy().tobytes()).hexdigest(),
            "decoder_warnings": len(warning_records),
            "preprocess_log": log.getvalue(),
        },
    )
