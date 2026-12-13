"""Load Comfy and Diffusers MiniMax-H3 Image and joint video/audio transformers."""

from collections.abc import Iterator
from functools import partial
from itertools import chain
from typing import TypeVar

import torch
from diffusers import MiniMaxH3ImageTransformer2DModel, MiniMaxH3Transformer3DModel
from safetensors import safe_open
from torch import nn

from oneiro.pipelines.comfy_checkpoint import index_comfy_tensors, load_comfy_weights

_Model = TypeVar("_Model", MiniMaxH3ImageTransformer2DModel, MiniMaxH3Transformer3DModel)
_DENSE = (torch.float32, torch.float16, torch.bfloat16)
_LAYERS = {
    "video_patch_proj": "proj_in",
    "audio_patch_proj": "audio_proj_in",
    "time_embedder.proj_in": "time_embedder.linear_1",
    "time_embedder.proj_out": "time_embedder.linear_2",
    "final_layer.video_out": "proj_out",
    "final_layer.audio_out": "audio_proj_out",
    "condition_proj": "context_embedder",
    "token_refiner.final_norm": "token_refiner.final_norm",
    "final_layer.adaln_proj.linear": "norm_out.linear",
    "final_layer.norm": "norm_out.norm",
}
_PROJECTIONS = {
    "attn.qkv_proj": "attn.to_qkv",
    "attn.out_proj": "attn.to_out.0",
    "mlp.fc1": "ff.net.0.proj",
    "mlp.fc2": "ff.net.2",
}
_BLOCK_LAYERS = {
    **_PROJECTIONS,
    "attn.q_norm": "attn.norm_q",
    "attn.k_norm": "attn.norm_k",
    "norm1": "norm1",
    "norm2": "norm2",
    "adaln_proj.linear": "adaln_proj.linear",
}


class _TimeCurve(nn.Module):
    """Interpolate the pruned checkpoint's shared, already activated timestep basis."""

    def __init__(self, table: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("table", table)

    def forward(self, timestep: torch.Tensor) -> torch.Tensor:
        position = timestep.clamp(0, 1) * (self.table.shape[0] - 1)
        lower = position.long().clamp(max=self.table.shape[0] - 2)
        return torch.lerp(self.table[lower], self.table[lower + 1], (position - lower)[:, None])


class _TimeActivation(nn.Module):
    """Activate the full timestep MLP once, before casting to the block stack's dtype."""

    def __init__(self, dtype: torch.dtype) -> None:
        super().__init__()
        self.dtype = dtype

    def forward(self, temb: torch.Tensor) -> torch.Tensor:
        return nn.functional.silu(temb).to(self.dtype)


class _Modulation(nn.Module):
    """Project an already activated basis, then modulate at block stack precision."""

    def __init__(self, linear: nn.Linear, dtype: torch.dtype) -> None:
        super().__init__()
        self.linear = linear
        self.dtype = dtype

    def forward(self, temb: torch.Tensor) -> tuple[torch.Tensor, ...]:
        # Each timestep has three consecutive rows: visual, text, audio.
        rows = self.linear(temb).view(-1, self.linear.out_features // 3)
        return rows.to(self.dtype).chunk(6, dim=-1)


class _ModulatedOutput(nn.Module):
    """Apply the final shift and scale to the normalized packed sequence."""

    def __init__(self, norm: nn.RMSNorm, linear: nn.Linear) -> None:
        super().__init__()
        self.norm = norm
        self.linear = linear

    def forward(
        self, hidden_states: torch.Tensor, temb: torch.Tensor, timestep_indices: torch.Tensor
    ) -> torch.Tensor:
        shift, scale = self.linear(temb).chunk(2, dim=-1)
        scaled = self.norm(hidden_states) * (1 + scale.index_select(0, timestep_indices))
        return scaled + shift.index_select(0, timestep_indices)


class _GateFirstSwiGLU(nn.Module):
    """Comfy stores gate before value. Swap the views, not packed weights and scales."""

    def __init__(self, proj: nn.Linear) -> None:
        super().__init__()
        self.proj = proj

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        gate, value = self.proj(hidden_states).chunk(2, dim=-1)
        return nn.functional.silu(gate) * value


def _map_weight(
    key: str, tensor: torch.Tensor, *, heads: int
) -> Iterator[tuple[str, torch.Tensor]]:
    """Map Comfy names and recover the individual PDD heads from the stacked delta bank."""
    layer, _, field = key.rpartition(".")
    if heads and layer == "final_layer.video_out":
        if tensor.dtype not in _DENSE or not tensor.ndim or tensor.shape[0] % heads:
            raise ValueError(f"Invalid H3 Image PDD tensor: {key}")
        parts = tensor.float().chunk(heads)
        for index, part in enumerate(parts):
            yield f"pdd_proj_out.{index}.{field}", part if index == 0 else parts[0] + part
        return
    if layer in _LAYERS:
        yield f"{_LAYERS[layer]}.{field}", tensor
        return
    for source, target in (
        ("blocks.", "transformer_blocks"),
        ("token_refiner.blocks.", "token_refiner.refiner_blocks"),
    ):
        if layer.startswith(source):
            index, _, name = layer.removeprefix(source).partition(".")
            if name in _BLOCK_LAYERS:
                yield f"{target}.{index}.{_BLOCK_LAYERS[name]}.{field}", tensor
                return
    raise ValueError(f"Unexpected H3 checkpoint tensor: {key}")


def _native_weight(key: str, tensor: torch.Tensor) -> Iterator[tuple[str, torch.Tensor]]:
    yield key, tensor


def _prepare_model(
    model: _Model, dtype: torch.dtype, table: torch.Tensor | None, *, native: bool
) -> None:
    """Select the timestep basis and projection order while the weights are still empty."""
    # Patch projections, full timestep MLP and output heads compute in FP32.
    model.context_embedder.to(dtype=dtype)
    model.token_refiner.to(dtype=dtype)
    model.transformer_blocks.to(dtype=dtype)
    model.norm_out.norm.to(dtype=dtype)
    if table is not None:
        model.time_proj = nn.Identity()
        model.time_embedder = _TimeCurve(table.float())
    else:
        model.time_embedder.post_act = _TimeActivation(dtype)
        model.norm_out.linear.to(dtype=dtype)
    # Use the basis dtype rather than inferring it from packed AdaLN storage.
    model.norm_out = _ModulatedOutput(model.norm_out.norm, model.norm_out.linear)
    for block in model.transformer_blocks:
        linear = block.adaln_proj.linear
        block.adaln_proj = _Modulation(linear.float() if table is not None else linear, dtype)
    if native:
        # Unsloth's Diffusers exports already have split Q/K/V and value-first SwiGLU.
        return
    for block in chain(model.transformer_blocks, model.token_refiner.refiner_blocks):
        # Comfy has already grouped all Q, then all K, then all V rows. Use the
        # native fused processor, with no expanded or unused split projections.
        attn = block.attn
        attn.fuse_projections()
        del attn.to_q, attn.to_k, attn.to_v
        attn._supports_qkv_fusion = False
        block.ff.net[0] = _GateFirstSwiGLU(block.ff.net[0].proj)


def _load_h3(
    path: str, repo: str, subfolder: str, dtype: torch.dtype, model_type: type[_Model]
) -> _Model:
    image = model_type is MiniMaxH3ImageTransformer2DModel
    family = "H3 Image" if image else "H3 Video"
    if str(path).lower().endswith(".gguf"):
        from oneiro.pipelines.gguf_checkpoint import GGUFCheckpoint

        source = GGUFCheckpoint(path)
    else:
        source = safe_open(path, framework="pt", device="cpu")

    with source as checkpoint:
        keys = index_comfy_tensors(checkpoint, family)
        native = "time_embedder.table" in keys or "time_embedder.linear_1.weight" in keys
        table_key = "time_embedder.table" if native else "adaln_t_table"
        table = None
        if table_key in keys:
            table = checkpoint.get_tensor(keys.pop(table_key))
            if (
                table.ndim != 2
                or table.shape[0] < 2
                or not table.shape[1]
                or table.dtype not in _DENSE
                or not torch.isfinite(table).all()
            ):
                raise ValueError(f"Invalid {family} {table_key}")
        elif not native and "time_embedder.proj_in.weight" not in keys:
            raise ValueError(f"Missing {family} adaln_t_table or timestep MLP")

        config = model_type.load_config(repo, subfolder=subfolder)
        if table is not None:
            config["time_embed_dim"] = table.shape[1]
        with torch.device("meta"):
            model = model_type.from_config(config)
            _prepare_model(model, dtype, table, native=native)

        if native:
            # Diffusers doesn't persist the rotary buffer. Regenerate it on CPU, not meta.
            model.rope = type(model.rope)(model.config.rope_freq_dim, model.config.rope_theta)
            load_comfy_weights(checkpoint, model, keys, family, _native_weight)
        else:
            if "rope.inv_freq" not in keys:
                raise ValueError(f"{family} requires rope.inv_freq")
            freq = checkpoint.get_tensor(keys.pop("rope.inv_freq"))
            if freq.dtype not in _DENSE or freq.shape != model.rope.inv_freq.shape:
                raise ValueError(f"Invalid {family} rope.inv_freq")
            model.rope.inv_freq = freq.float()
            quantized = tuple(_PROJECTIONS)
            # Comfy W6A8 packs the video head too; full INT8 packs the wide AdaLN linears.
            if not image:
                quantized += ("final_layer.video_out",)
            if table is None:
                quantized += ("adaln_proj.linear",)
            load_comfy_weights(
                checkpoint,
                model,
                keys,
                family,
                partial(_map_weight, heads=len(model.pdd_proj_out) if image else 0),
                quantized_layers=quantized,
            )
    return model.eval()


def load_h3_transformer(
    path: str, repo: str, dtype: torch.dtype
) -> MiniMaxH3ImageTransformer2DModel:
    """Load a pruned or full H3 Image transformer with its per-step output heads."""
    return _load_h3(path, repo, "transformer_diffusers", dtype, MiniMaxH3ImageTransformer2DModel)


def load_h3_video_transformer(
    path: str, repo: str, subfolder: str, dtype: torch.dtype
) -> MiniMaxH3Transformer3DModel:
    """Load a pruned or full FL2VA/Ref2VA transformer with both video and audio streams."""
    return _load_h3(path, repo, subfolder, dtype, MiniMaxH3Transformer3DModel)
