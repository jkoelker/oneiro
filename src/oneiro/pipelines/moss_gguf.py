"""Memory-map MOSS Image GGUF weights and retain packed linear layers."""

from pathlib import Path

import torch

from oneiro.pipelines.backports.moss import MOSSImageTransformer2DModel
from oneiro.pipelines.comfy_checkpoint import index_comfy_tensors, load_comfy_weights
from oneiro.pipelines.gguf_checkpoint import GGUFCheckpoint
from oneiro.pipelines.moss_checkpoint import iter_moss_weights


def load_moss_gguf(path: Path, dtype: torch.dtype) -> MOSSImageTransformer2DModel:
    """Load OpenMOSS and Comfy GGUF layouts without expanding quantized matrices."""
    with torch.device("meta"):
        model = MOSSImageTransformer2DModel().to(dtype=dtype)
    with GGUFCheckpoint(path) as checkpoint:
        keys = index_comfy_tensors(checkpoint, "MOSS")
        # The reference transformer regenerates these deterministic frequencies in FP32.
        keys.pop("rope.bands", None)
        load_comfy_weights(checkpoint, model, keys, "MOSS", iter_moss_weights)
    return model.eval()
