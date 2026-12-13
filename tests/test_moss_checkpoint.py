"""Tiny offline MOSS Image checkpoint conversion and inference tests."""

import json
from functools import partial
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from oneiro.pipelines import moss_checkpoint
from oneiro.pipelines.backports.moss.transformer_moss_image import MOSSImageTransformer2DModel

# OpenMOSS SFT names. Comfy fuses the three joint attention projections, not the refiner.
_SOURCE = {
    "x_embedder": "video_embedder",
    "context_embedder": "text_embedder.proj",
    "time_embedder.linear_1": "time_embedding.0",
    "time_embedder.linear_2": "time_embedding.2",
    "block_modulation": "shared_block_modulation",
    "norm_out_modulation": "video_head_modulation",
    "norm_out": "final_norm_video",
    "proj_out": "final_linear_video",
    "context_refiner.0.norm1": "text_embedder.blocks.0.norm1",
    "context_refiner.0.norm2": "text_embedder.blocks.0.norm2",
    "context_refiner.0.attn.norm_q": "text_embedder.blocks.0.q_norm",
    "context_refiner.0.attn.norm_k": "text_embedder.blocks.0.k_norm",
    "context_refiner.0.attn.to_qkv": "text_embedder.blocks.0.qkv",
    "context_refiner.0.attn.to_out": "text_embedder.blocks.0.proj",
    "context_refiner.0.ff_up": "text_embedder.blocks.0.ffn_up",
    "context_refiner.0.ff_gate": "text_embedder.blocks.0.ffn_gate",
    "context_refiner.0.ff_down": "text_embedder.blocks.0.ffn_down",
    "transformer_blocks.0.norm1": "layers.0.norm1",
    "transformer_blocks.0.norm2": "layers.0.norm2",
    "transformer_blocks.0.attn.norm_q": "layers.0.q_norm",
    "transformer_blocks.0.attn.norm_k": "layers.0.k_norm",
    "transformer_blocks.0.attn.to_q": "layers.0.proj.q",
    "transformer_blocks.0.attn.to_k": "layers.0.proj.k",
    "transformer_blocks.0.attn.to_v": "layers.0.proj.v",
    "transformer_blocks.0.attn.to_out": "layers.0.proj.o",
    "transformer_blocks.0.ff_in": "layers.0.proj.ffn_up_gate",
    "transformer_blocks.0.ff_out": "layers.0.proj.ffn_down",
}


@pytest.fixture
def tiny(monkeypatch: pytest.MonkeyPatch) -> MOSSImageTransformer2DModel:
    """Use the real architecture at a small width without changing process RNG state."""
    factory = partial(
        MOSSImageTransformer2DModel,
        in_channels=4,
        num_layers=1,
        num_refiner_layers=1,
        num_attention_heads=1,
        attention_head_dim=8,
        ffn_dim=128,
        text_embed_dim=12,
        timestep_embed_dim=8,
    )
    monkeypatch.setattr(moss_checkpoint, "MOSSImageTransformer2DModel", factory)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(297)
        return factory().bfloat16().eval()


def _openmoss(model: MOSSImageTransformer2DModel) -> dict[str, torch.Tensor]:
    state = {"rope.bands": torch.ones(1)}
    for key, value in model.state_dict().items():
        layer, field = key.rsplit(".", 1)
        state[f"{_SOURCE[layer]}.{field}"] = value
    return state


def _descriptor(**config: object) -> torch.Tensor:
    return torch.tensor(list(json.dumps(config).encode()), dtype=torch.uint8)


@pytest.mark.parametrize("layout", ["openmoss", "comfy", "diffusers"])
def test_dense_checkpoint_preserves_predictions(
    layout: str, tiny: MOSSImageTransformer2DModel, tmp_path: Path
) -> None:
    state = tiny.state_dict() if layout == "diffusers" else _openmoss(tiny)
    if layout == "comfy":
        state["layers.0.proj.qkv.weight"] = torch.cat(
            [state.pop(f"layers.0.proj.{p}.weight") for p in "qkv"]
        )
        state = {f"model.diffusion_model.{key}": value for key, value in state.items()}
    path = tmp_path / "model.safetensors"
    save_file(state, path)
    loaded = moss_checkpoint.load_moss_transformer(path, torch.float32)
    latents = torch.linspace(-1, 1, 32).view(2, 4, 2, 2)
    times = torch.tensor([720.0, 110.0])
    prompts = [torch.eye(12)[:2], torch.eye(12)[:5]]
    with torch.inference_mode():
        expected = tiny.float()(latents, times, prompts).sample
        actual = loaded(latents, times, prompts).sample
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("layout", ["comfy", "unsloth"])
def test_convrot8_rotates_and_scales_each_projection(
    layout: str, tiny: MOSSImageTransformer2DModel, tmp_path: Path
) -> None:
    state = _openmoss(tiny)
    metadata = {}
    scales = torch.arange(1, 25, dtype=torch.float32).reshape(24, 1)
    for index, p in enumerate("qkv"):
        layer = f"layers.0.proj.{p}"
        del state[f"{layer}.weight"]
        if layout == "unsloth":
            state[f"{layer}._weight_qdata"] = torch.eye(8, dtype=torch.int8)
            state[f"{layer}._weight_scale"] = scales.chunk(3)[index].clone()
            state[f"{layer}._weight_zero_point"] = torch.zeros((8, 1), dtype=torch.int8)
    if layout == "comfy":
        state["layers.0.proj.qkv.weight"] = torch.eye(8, dtype=torch.int8).repeat(3, 1)
        state["layers.0.proj.qkv.weight_scale"] = scales
        state["layers.0.proj.qkv.comfy_quant"] = _descriptor(
            format="int8_tensorwise", convrot=True, convrot_groupsize=4
        )
        state["layers.0.comfy_attention.config"] = _descriptor(attention="comfy_kitchen_int8")
    else:
        metadata["unsloth_metadata"] = json.dumps(
            {
                "activation_rotation": "convrot_hadamard_v1",
                "activation_rotation_group": 4,
                "activation_rotation_fqns": [f"layers.0.proj.{p}" for p in "qkv"],
            }
        )
    path = tmp_path / "int8.safetensors"
    save_file(state, path, metadata=metadata)
    model = moss_checkpoint.load_moss_transformer(path, torch.float32)
    attn = model.transformer_blocks[0].attn
    x = torch.eye(8)[:1]
    # The regular 4x4 Hadamard has first row (+1, +1, +1, -1) / 2.
    rotated = torch.tensor([[0.5, 0.5, 0.5, -0.5, 0, 0, 0, 0]])
    for projection, scale in zip((attn.to_q, attn.to_k, attn.to_v), scales.chunk(3), strict=True):
        assert projection.weight.dtype == torch.int8
        torch.testing.assert_close(projection(x), rotated * scale.T)


@pytest.mark.parametrize("layout", ["raw", "comfy", "legacy", "torchao"])
def test_fp8_uses_checkpoint_scales(
    layout: str, tiny: MOSSImageTransformer2DModel, tmp_path: Path
) -> None:
    state = tiny.state_dict()
    layer = "transformer_blocks.0.attn.to_q"
    state[f"{layer}.weight"] = torch.eye(8).to(torch.float8_e4m3fn)
    scale = torch.tensor(1.0 if layout == "raw" else 0.25)
    if layout == "comfy":
        state[f"{layer}.comfy_quant"] = _descriptor(format="float8_e4m3fn")
        state[f"{layer}.weight_scale"] = scale
        state[f"{layer}.input_scale"] = torch.tensor(0.5)
    elif layout == "legacy":
        state["scaled_fp8"] = torch.zeros(2)
        state[f"{layer}.scale_weight"] = scale
    elif layout == "torchao":
        state[f"{layer}._weight_qdata"] = state.pop(f"{layer}.weight")
        scale = torch.arange(1, 9, dtype=torch.float32).reshape(8, 1)
        state[f"{layer}._weight_scale"] = scale
    path = tmp_path / "fp8.safetensors"
    save_file(state, path)
    model = moss_checkpoint.load_moss_transformer(path, torch.float32)
    projection = model.transformer_blocks[0].attn.to_q
    assert projection.weight.dtype == torch.float8_e4m3fn
    torch.testing.assert_close(projection(torch.eye(8)), torch.eye(8) * scale)


@pytest.mark.parametrize(
    ("dtype", "expected"),
    [(torch.float8_e4m3fn, [224.0, -224.0, 1.125]), (torch.float8_e5m2, [1024.0, -1024.0, 1.0])],
)
def test_fp8_activation_range_matches_checkpoint(
    dtype: torch.dtype, expected: list[float], tiny: MOSSImageTransformer2DModel, tmp_path: Path
) -> None:
    state = tiny.state_dict()
    layer = "transformer_blocks.0.attn.to_q"
    state[f"{layer}.weight"] = torch.eye(8).to(dtype)
    state[f"{layer}.weight_scale"] = torch.tensor(1.0)
    state[f"{layer}.input_scale"] = torch.tensor(0.5)
    path = tmp_path / "fp8.safetensors"
    save_file(state, path)
    model = moss_checkpoint.load_moss_transformer(path, torch.float32)
    projection = model.transformer_blocks[0].attn.to_q
    # Exercise the CUDA path's actual activation quantizer on the CPU eager backend.
    x = torch.tensor([[1024.0, -1024.0, 1.125, 0, 0, 0, 0, 0]])
    activation = projection._quantize_activation(x)
    torch.testing.assert_close(activation.dequantize()[0, :3], torch.tensor(expected))


@pytest.mark.parametrize("fmt", ["convrot_w4a4", "nvfp4"])
def test_packed_projection_preserves_logical_width(
    fmt: str, tiny: MOSSImageTransformer2DModel, tmp_path: Path
) -> None:
    state = _openmoss(tiny)
    layer = "layers.0.proj.ffn_down"
    # Both nibbles represent one. Regular ConvRot leaves constant rows unchanged.
    if fmt == "convrot_w4a4":
        state[f"{layer}.weight"] = torch.full((8, 64), 0x11, dtype=torch.int8)
        state[f"{layer}.weight_scale"] = torch.full((8,), 0.25)
    else:
        state[f"{layer}.weight"] = torch.full((8, 64), 0x22, dtype=torch.uint8)
        state[f"{layer}.weight_scale"] = torch.ones(128, 8).to(torch.float8_e4m3fn)
        state[f"{layer}.weight_scale_2"] = torch.tensor(0.125)
        state[f"{layer}.pre_quant_scale"] = torch.full((128,), 2.0)
    metadata = {"layers": {layer: {"format": fmt, "convrot_groupsize": 4}}}
    path = tmp_path / "int4.safetensors"
    save_file(state, path, metadata={"_quantization_metadata": json.dumps(metadata)})
    model = moss_checkpoint.load_moss_transformer(path, torch.float32)
    projection = model.transformer_blocks[0].ff_out
    assert projection.weight.shape == (8, 64)
    torch.testing.assert_close(projection(torch.ones(1, 128)), torch.full((1, 8), 32.0))


@pytest.mark.parametrize(
    ("fault", "message"),
    [
        ("missing", "missing tensors"),
        ("extra", "Unexpected"),
        ("duplicate", "duplicate"),
        ("shape", "expected shape"),
        ("qkv", "fused QKV"),
        ("scale", "Invalid MOSS scale"),
        ("missing_scale", "Missing MOSS quantization tensor"),
        ("format", "Unsupported MOSS quantization format"),
        ("rotation", "Invalid MOSS ConvRot group size"),
    ],
)
def test_rejects_invalid_checkpoint(
    fault: str, message: str, tiny: MOSSImageTransformer2DModel, tmp_path: Path
) -> None:
    state = _openmoss(tiny)
    layer = "layers.0.proj.q"
    if fault == "missing":
        del state["text_embedder.blocks.0.qkv.bias"]
    elif fault == "extra":
        state["unrelated.weight"] = torch.ones(1)
    elif fault == "duplicate":
        state["transformer_blocks.0.attn.to_q.weight"] = torch.eye(8)
    elif fault == "shape":
        state[f"{layer}.weight"] = torch.ones(8, 7)
    elif fault == "qkv":
        state["layers.0.proj.qkv.weight"] = torch.ones(23, 8)
    else:
        state[f"{layer}.weight"] = torch.eye(8, dtype=torch.int8)
        state[f"{layer}.comfy_quant"] = _descriptor(
            format="unknown" if fault == "format" else "int8_tensorwise",
            convrot=fault == "rotation",
            convrot_groupsize=3,
        )
        if fault != "missing_scale":
            state[f"{layer}.weight_scale"] = torch.tensor(float("nan"))
    path = tmp_path / "bad.safetensors"
    save_file(state, path)
    with pytest.raises(ValueError, match=message):
        moss_checkpoint.load_moss_transformer(path, torch.float32)
