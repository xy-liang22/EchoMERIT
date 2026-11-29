"""Native aggregation over previously computed video outputs; no target-label access.

PanEcho retains clip-activated/video-mean predictions. EchoPrime executes the
pinned upstream predict_metrics body, loading retrieval model assets only.
No encoder inference or new downloads occur in these cache-backed adapters.
"""

import ast
import hashlib
from pathlib import Path
from types import MethodType, SimpleNamespace


def aggregate_panecho(records):
    import numpy as np

    if not records:
        raise ValueError("No video predictions")
    keys = set(records[0]["prediction"])
    if any(set(r["prediction"]) != keys for r in records):
        raise ValueError("Incomplete native heads")
    return {
        k: np.mean([r["prediction"][k] for r in records], axis=0).tolist()
        for k in sorted(keys)
    }


class EchoPrimeRetrieval:
    def __init__(self, assets):
        import numpy as np
        import pandas as pd
        import torch

        source = Path(assets["source"])
        content = source.read_bytes()
        if hashlib.sha256(content).hexdigest() != assets["source_sha256"]:
            raise ValueError("Pinned EchoPrime source changed")
        cls = next(
            x
            for x in ast.parse(content).body
            if isinstance(x, ast.ClassDef) and x.name == "EchoPrime"
        )
        fn = next(
            x
            for x in cls.body
            if isinstance(x, ast.FunctionDef) and x.name == "predict_metrics"
        )
        module = ast.Module(body=[fn], type_ignores=[])
        namespace = {"torch": torch, "np": np}
        exec(compile(module, str(source), "exec"), namespace)
        vendor = source.parents[1]
        data = vendor / "model_data/candidates_data"
        mil = pd.read_csv(vendor / "assets/MIL_weights.csv")
        model = SimpleNamespace(
            non_empty_sections=list(mil["Section"]),
            section_weights=mil.iloc[:, 1:].to_numpy(),
            candidate_embeddings=torch.cat(
                [
                    torch.load(
                        data / f"candidate_embeddings_p{i}.pt",
                        map_location="cpu",
                        weights_only=True,
                    )
                    for i in [1, 2]
                ],
                dim=0,
            ),
            candidate_studies=list(
                pd.read_csv(data / "candidate_studies.csv")["Study"]
            ),
            candidate_labels=pd.read_pickle(data / "candidate_labels.pkl"),
            section_to_phenotypes=pd.read_pickle(
                vendor / "assets/section_to_phenotypes.pkl"
            ),
        )
        model.predict_metrics = MethodType(namespace["predict_metrics"], model)
        self.model = model
        self.sections = list(model.non_empty_sections)
        self.weights = model.section_weights.copy()

    def predict(self, embeddings, corrected=False):
        import warnings

        import torch

        model = self.model
        order = (
            (
                [self.sections.index(k) for k in model.section_to_phenotypes]
                + [
                    i
                    for i, s in enumerate(self.sections)
                    if s not in model.section_to_phenotypes
                ]
            )
            if corrected
            else list(range(len(self.sections)))
        )
        model.non_empty_sections = [self.sections[i] for i in order]
        model.section_weights = self.weights[order]
        try:
            with torch.inference_mode(), warnings.catch_warnings():
                warnings.simplefilter("ignore")
                return model.predict_metrics(
                    torch.tensor(embeddings, dtype=torch.float32)
                )
        finally:
            model.non_empty_sections = self.sections
            model.section_weights = self.weights.copy()
