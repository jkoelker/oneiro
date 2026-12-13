"""Load OpenMOSS, Comfy and Diffusers MOSS Image transformer safetensors."""

from collections.abc import Iterator
from pathlib import Path

import torch

from oneiro.pipelines.backports.moss.transformer_moss_image import MOSSImageTransformer2DModel
from oneiro.pipelines.comfy_checkpoint import index_comfy_tensors, load_comfy_weights, strip_prefix

_EMBEDDERS = {
    "video_embedder": "x_embedder",
    "text_embedder.proj": "context_embedder",
    "time_embedding.0": "time_embedder.linear_1",
    "time_embedding.2": "time_embedder.linear_2",
    "shared_block_modulation": "block_modulation",
    "video_head_modulation": "norm_out_modulation",
    "final_norm_video": "norm_out",
    "final_linear_video": "proj_out",
}
_BLOCK_LAYERS = {
    "q_norm": "attn.norm_q",
    "k_norm": "attn.norm_k",
    "proj.q": "attn.to_q",
    "proj.k": "attn.to_k",
    "proj.v": "attn.to_v",
    "proj.o": "attn.to_out",
    "proj.ffn_up_gate": "ff_in",
    "proj.ffn_down": "ff_out",
    "qkv": "attn.to_qkv",
    "proj": "attn.to_out",
    "ffn_gate": "ff_gate",
    "ffn_up": "ff_up",
    "ffn_down": "ff_down",
}


def iter_moss_weights(key: str, weight: torch.Tensor) -> Iterator[tuple[str, torch.Tensor]]:
    """Map a transformer tensor, splitting only Comfy's fused joint QKV into row views."""
    key = strip_prefix(key)
    if key == "rope.bands":
        # The reference transformer regenerates these deterministic frequencies in FP32.
        return
    layer, _, field = key.rpartition(".")
    for source, target in (
        ("layers.", "transformer_blocks"),
        ("text_embedder.blocks.", "context_refiner"),
    ):
        if not layer.startswith(source):
            continue
        index, _, name = layer.removeprefix(source).partition(".")
        prefix = f"{target}.{index}"
        if name == "proj.qkv" and target == "transformer_blocks":
            if weight.ndim != 2 or weight.shape[0] % 3:
                raise ValueError(f"Invalid MOSS fused QKV shape for {key}: {tuple(weight.shape)}")
            for projection, part in zip("qkv", weight.chunk(3), strict=True):
                yield f"{prefix}.attn.to_{projection}.{field}", part
            return
        yield f"{prefix}.{_BLOCK_LAYERS.get(name, name)}.{field}", weight
        return
    yield f"{_EMBEDDERS.get(layer, layer)}.{field}", weight


def load_moss_transformer(checkpoint_path: Path, dtype: torch.dtype) -> MOSSImageTransformer2DModel:
    """Stream a validated single-file MOSS Image transformer into an empty CPU model."""
    from safetensors import safe_open

    with torch.device("meta"):
        model = MOSSImageTransformer2DModel().to(dtype=dtype)
    with safe_open(checkpoint_path, framework="pt", device="cpu") as checkpoint:
        keys = index_comfy_tensors(checkpoint, "MOSS")
        if "rope.bands" in keys:
            bands = checkpoint.get_tensor(keys.pop("rope.bands"))
            if bands.shape != (model.rope.num_bands,) or bands.dtype not in (
                torch.bfloat16,
                torch.float16,
                torch.float32,
            ):
                raise ValueError("Invalid MOSS rope.bands tensor")
        load_comfy_weights(checkpoint, model, keys, "MOSS", iter_moss_weights)
    return model.eval()
