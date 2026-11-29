"""Frozen EchoNet model and DICOM transfer input adapter; no agent dependencies."""
import warnings
from pathlib import Path
import numpy as np
_POOL = {}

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


class EchoModels:
    def __init__(self, cfg):
        self.cfg = cfg

    def dynamic_model(self, output):
        import torch
        import torchvision

        names = {"mask": "deeplabv3_resnet50_random.pt", "ef": "r2plus1d_18_32_2_pretrained.pt"}
        path = Path(self.cfg["pretrained_root"]) / "a2/dynamic/v1.0.0" / names[output]
        key = (output, path.resolve())
        if key not in _POOL:
            if output == "mask":
                model = torchvision.models.segmentation.deeplabv3_resnet50(
                    weights=None, weights_backbone=None, aux_loss=False
                )
                model.classifier[4] = torch.nn.Conv2d(256, 1, 1)
            else:
                model = torchvision.models.video.r2plus1d_18(weights=None)
                model.fc = torch.nn.Linear(model.fc.in_features, 1)
            # These configured official legacy weights carry NumPy checkpoint metadata.
            weights = torch.load(path, map_location="cpu", weights_only=False)
            model.load_state_dict({k.removeprefix("module."): v for k, v in weights.get("state_dict", weights).items()})
            _POOL[key] = model.eval().cuda()
        return _POOL[key]


    @staticmethod
    def dynamic_input(path):
        import cv2
        import torch

        a, fps, ds = frames(path)
        box = [0, 0, a.shape[2], a.shape[1]]
        if ds:
            rr = [r for r in regions(ds) if r["RegionSpatialFormat"] == 1]
            if len(rr) != 1:
                raise ValueError("No unique tissue crop for Dynamic transfer")
            r = rr[0]
            box = list(
                map(
                    int,
                    [
                        r["RegionLocationMinX0"],
                        r["RegionLocationMinY0"],
                        r["RegionLocationMaxX1"] + 1,
                        r["RegionLocationMaxY1"] + 1,
                    ],
                )
            )
        x0, y0, x1, y1 = box
        small = np.stack([cv2.resize(frame[y0:y1, x0:x1], (112, 112)) for frame in a])
        # Official external-test notebook estimates input-set mean/std. Here the set is one video.
        mean = small.astype(np.float32).mean((0, 1, 2))
        std = small.astype(np.float32).std((0, 1, 2))
        if np.any(std < 1):
            raise ValueError("Near-constant Dynamic input")
        x = torch.from_numpy(
            ((small.astype(np.float32) - mean) / std).transpose(0, 3, 1, 2)
        )
        return x, box, fps, mean, std, list(a.shape[1:3])

    def lvh_model(self, device="cuda"):
        """Load pinned EchoNet-LVH PlaxModel (4-landmark PLAX heatmap predictor)."""
        from unittest.mock import patch
        import torch
        import torchvision
        from .encoders import load_module

        vendor = Path(self.cfg["cache_root"]) / "a2/wp37_vendor/lvh_8eb4bbd6aef6"
        ckpt = Path(self.cfg["pretrained_root"]) / "a2/lvh/v1.0/hypertrophy_model.pt"
        key = ("lvh", ckpt.resolve(), str(device))
        if key not in _POOL:
            module = load_module("a2_lvh_model", vendor / "models.py")
            utils = load_module("a2_lvh_utils", vendor / "utils.py")
            orig = torchvision.models.segmentation.deeplabv3_resnet50
            with patch.object(
                torchvision.models.segmentation,
                "deeplabv3_resnet50",
                lambda *a, **kw: orig(*a, weights_backbone=None, **kw),
            ):
                model = module.PlaxModel()
            model.load_state_dict(
                torch.load(ckpt, map_location="cpu", weights_only=True)
            )
            model.eval().to(device)
            for p in model.parameters():
                p.requires_grad_(False)
            _POOL[key] = (model, utils)
        return _POOL[key]

    @staticmethod
    def lvh_transform(shape):
        """Return exact crop-and-scale geometry mapping (H, W) -> (640, 480)."""
        h, w = int(shape[0]), int(shape[1])
        x0 = y0 = 0
        cw, ch = w, h
        if w / h > 640 / 480:
            x0 = int(round((w - (640 / 480) * h) / 2))
            cw = w - 2 * x0
        elif w / h < 640 / 480:
            y0 = int(round((h - w / (640 / 480)) / 2))
            ch = h - 2 * y0
        if cw <= 0 or ch <= 0:
            raise ValueError("Invalid LVH crop geometry")
        return {
            "crop": [x0, y0, cw, ch],
            "output": [640, 480],
            "original": [w, h],
            "pixel_convention": "OpenCV center-aligned resize",
        }

    @staticmethod
    def lvh_original_points(points, transform):
        """Map (640, 480) landmark coordinates back to original pixel space."""
        x0, y0, w, h = transform["crop"]
        ow, oh = transform["output"]
        p = np.asarray(points, dtype=float).copy()
        p[..., 0] = (p[..., 0] + 0.5) * w / ow - 0.5 + x0
        p[..., 1] = (p[..., 1] + 0.5) * h / oh - 0.5 + y0
        return p

    @staticmethod
    def lvh_crop_and_scale(img, res=(640, 480)):
        """Match pinned EchoNet-LVH utils.crop_and_scale without vendor import."""
        import cv2

        h, w = img.shape[:2]
        r_in = w / h
        r_out = res[0] / res[1]
        if r_in > r_out:
            padding = int(round((w - r_out * h) / 2))
            if padding > 0:
                img = img[:, padding:-padding]
        elif r_in < r_out:
            padding = int(round((h - w / r_out) / 2))
            if padding > 0:
                img = img[padding:-padding]
        return cv2.resize(img, res)

    @classmethod
    def lvh_input(cls, source, indices=None):
        """Prepare EchoNet-LVH input tensor `(T, 3, 480, 640)` in `[0, 1]` BGR layout.

        `source` may be a video/DICOM path or an RGB uint8 array `(T, H, W, 3)`.
        Returns `(x, transform, fps, orig_hw)`.
        """
        import torch

        if isinstance(source, (str, Path)):
            a, fps, _ = frames(source)
        else:
            a = np.asarray(source)
            fps = None
        if indices is not None:
            a = a[np.asarray(indices, dtype=int)]
        orig_hw = [int(a.shape[1]), int(a.shape[2])]
        tr = cls.lvh_transform(orig_hw)
        batch = np.stack([cls.lvh_crop_and_scale(frame[..., ::-1], res=(640, 480)) for frame in a])
        x = torch.from_numpy(batch.transpose(0, 3, 1, 2).copy()).float().div(255.0)
        return x, tr, fps, orig_hw
