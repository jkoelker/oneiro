"""Wan 2.2 TI2V-5B single-file transformer loading."""

from collections.abc import Iterator

import torch
from accelerate import init_empty_weights
from diffusers import WanTransformer3DModel
from diffusers.loaders.single_file_utils import convert_wan_transformer_to_diffusers
from safetensors import safe_open

from oneiro.pipelines.comfy_checkpoint import index_comfy_tensors, load_comfy_weights


def _wan_weight(key: str, tensor: torch.Tensor) -> Iterator[tuple[str, torch.Tensor]]:
    """Use the released TI2V mapping without materializing a dense state dict."""
    if key.endswith(".modulation.weight"):
        key = key.removesuffix(".weight")
    yield from convert_wan_transformer_to_diffusers({key: tensor}).items()


def load_wan_transformer(path: str, repo: str, dtype: torch.dtype) -> WanTransformer3DModel:
    """Install packed Comfy weights with the 5B repo's architecture and precision policy."""
    if path.lower().endswith(".gguf"):
        from oneiro.pipelines.gguf_checkpoint import GGUFCheckpoint

        source = GGUFCheckpoint(path)
    else:
        source = safe_open(path, framework="pt", device="cpu")
    config = WanTransformer3DModel.load_config(repo, subfolder="transformer")
    with init_empty_weights():
        model = WanTransformer3DModel.from_config(config)
    for name, param in model.named_parameters():
        if not any(key in name for key in model._keep_in_fp32_modules):
            param.data = param.data.to(dtype)
    with source as checkpoint:
        keys = index_comfy_tensors(checkpoint, "Wan")
        # These tables are bare parameters, not Linear modules. Give the layer
        # reader a weight field; the native converter maps each to scale_shift_table.
        for key in tuple(keys):
            if key.endswith(".modulation"):
                if key + ".weight" in keys:
                    raise ValueError(f"Duplicate Wan modulation table: {key}")
                keys[key + ".weight"] = keys.pop(key)
        load_comfy_weights(checkpoint, model, keys, "Wan", _wan_weight)
    return model.eval()
