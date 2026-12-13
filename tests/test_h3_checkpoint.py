"""Offline conversion tests for Comfy H3 Image and joint video/audio transformers."""

import json
from pathlib import Path

import pytest
import torch
from diffusers import MiniMaxH3ImageTransformer2DModel, MiniMaxH3Transformer3DModel
from safetensors.torch import save_file

from oneiro.pipelines.h3_checkpoint import load_h3_transformer, load_h3_video_transformer

_TIMES = torch.tensor([0.25, 0.75])
_TINY = {
    "num_layers": 1,
    "num_refiner_layers": 1,
    "hidden_size": 32,
    "num_attention_heads": 4,
    "attention_head_dim": 16,
    "rope_freq_dim": 2,
    "ffn_dim": 64,
    "in_channels": 2,
    "freq_dim": 16,
    "time_embed_hidden_dim": 16,
}


@pytest.fixture
def tiny(tmp_path: Path) -> MiniMaxH3ImageTransformer2DModel:
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(3045867)
        model = MiniMaxH3ImageTransformer2DModel(**_TINY, text_dim=16, time_embed_dim=8)
    # In the hosted config the original timestep MLP is wider than the pruned curve.
    model.register_to_config(time_embed_dim=64)
    model.save_config(tmp_path / "transformer_diffusers")
    return model.requires_grad_(False).eval()


def _tiny_video(tmp_path: Path, time_embed_dim: int = 8) -> MiniMaxH3Transformer3DModel:
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(3045867)
        model = MiniMaxH3Transformer3DModel(
            **_TINY, text_dim=32, audio_in_channels=4, time_embed_dim=time_embed_dim
        )
    model.save_config(tmp_path / "transformer_ref")
    return model.requires_grad_(False).eval()


def _checkpoint(
    model: MiniMaxH3ImageTransformer2DModel | MiniMaxH3Transformer3DModel, *, pruned: bool = True
) -> dict[str, torch.Tensor]:
    state = {
        "rope.inv_freq": model.rope.inv_freq,
        "final_layer.norm.weight": model.norm_out.norm.weight,
        "token_refiner.final_norm.weight": model.token_refiner.final_norm.weight,
    }
    if pruned:
        # Interpolating the table at _TIMES must reproduce the dense model's activated MLP.
        a, b = torch.nn.functional.silu(model.time_embedder(model.time_proj(_TIMES)))
        state["adaln_t_table"] = torch.stack([2 * a, torch.zeros_like(a), 2 * b])
    for field in ("weight", "bias"):
        if not pruned:
            state[f"time_embedder.proj_in.{field}"] = getattr(model.time_embedder.linear_1, field)
            state[f"time_embedder.proj_out.{field}"] = getattr(model.time_embedder.linear_2, field)
        state[f"video_patch_proj.{field}"] = getattr(model.proj_in, field)
        state[f"condition_proj.{field}"] = getattr(model.context_embedder, field)
        state[f"final_layer.adaln_proj.linear.{field}"] = getattr(model.norm_out.linear, field)
        if isinstance(model, MiniMaxH3Transformer3DModel):
            state[f"audio_patch_proj.{field}"] = getattr(model.audio_proj_in, field)
            state[f"final_layer.video_out.{field}"] = getattr(model.proj_out, field)
            state[f"final_layer.audio_out.{field}"] = getattr(model.audio_proj_out, field)
        else:
            heads = [getattr(head, field) for head in model.pdd_proj_out]
            state[f"final_layer.video_out.{field}"] = torch.cat(
                [heads[0], *(head - heads[0] for head in heads[1:])]
            )
        linear = model.transformer_blocks[0].adaln_proj.linear
        state[f"blocks.0.adaln_proj.linear.{field}"] = getattr(linear, field)
    for prefix, block in (
        ("blocks.0", model.transformer_blocks[0]),
        ("token_refiner.blocks.0", model.token_refiner.refiner_blocks[0]),
    ):
        attn = block.attn
        state[f"{prefix}.norm1.weight"] = block.norm1.weight
        state[f"{prefix}.norm2.weight"] = block.norm2.weight
        state[f"{prefix}.attn.q_norm.weight"] = attn.norm_q.weight
        state[f"{prefix}.attn.k_norm.weight"] = attn.norm_k.weight
        state[f"{prefix}.attn.qkv_proj.weight"] = torch.cat(
            [attn.to_q.weight, attn.to_k.weight, attn.to_v.weight]
        )
        state[f"{prefix}.attn.out_proj.weight"] = attn.to_out[0].weight
        value, gate = block.ff.net[0].proj.weight.chunk(2)
        state[f"{prefix}.mlp.fc1.weight"] = torch.cat([gate, value])
        state[f"{prefix}.mlp.fc2.weight"] = block.ff.net[2].weight
    return state


def _predict(model: MiniMaxH3ImageTransformer2DModel, step: int) -> torch.Tensor:
    return model(
        hidden_states=torch.linspace(-1, 1, 24).reshape(1, 3, 8),
        encoder_hidden_states=torch.eye(16)[None, :2],
        timestep=_TIMES,
        timestep_indices=torch.tensor([0, 0, 1, 0, 0]),
        token_tags=torch.tensor([1, 1, 0, 0, 0]),
        position_ids=torch.arange(15).reshape(5, 3),
        image_indices=torch.tensor([2, 3, 4]),
        text_indices=torch.tensor([0, 1]),
        pdd_step_index=step,
    ).sample


def _predict_video(model: MiniMaxH3Transformer3DModel) -> tuple[torch.Tensor, torch.Tensor]:
    return model(
        hidden_states=torch.linspace(-1, 1, 24).reshape(1, 3, 8),
        audio_hidden_states=torch.linspace(1, -1, 8).reshape(1, 2, 4),
        encoder_hidden_states=torch.eye(32)[None, :2],
        timestep=_TIMES,
        timestep_indices=torch.tensor([0, 0, 1, 0, 1, 1, 0]),
        token_tags=torch.tensor([1, 1, 0, 2, 0, 2, 0]),
        position_ids=torch.arange(21).reshape(7, 3),
        video_indices=torch.tensor([2, 4, 6]),
        audio_indices=torch.tensor([3, 5]),
        text_indices=torch.tensor([0, 1]),
        return_dict=False,
    )


@pytest.mark.parametrize("pruned", [True, False])
def test_video_and_audio_predictions_match_diffusers(tmp_path: Path, pruned: bool) -> None:
    tiny = _tiny_video(tmp_path)
    if pruned:
        tiny.register_to_config(time_embed_dim=64)
        tiny.save_config(tmp_path / "transformer_ref")
    state = _checkpoint(tiny, pruned=pruned)
    # Some mixed-precision releases also downcast the small FP32 projections and RoPE.
    for name in ("video_patch_proj.weight", "final_layer.audio_out.weight", "rope.inv_freq"):
        dense = state[name]
        state[name] = dense.bfloat16()
        dense.copy_(state[name])
    path = tmp_path / "video.safetensors"
    save_file(state, path)
    loaded = load_h3_video_transformer(str(path), str(tmp_path), "transformer_ref", torch.float32)
    torch.testing.assert_close(_predict_video(loaded), _predict_video(tiny))


@pytest.mark.parametrize(
    ("fmt", "layer", "pruned"),
    [
        ("int8_tensorwise", "blocks.0.adaln_proj.linear", False),
        ("float8_e4m3fn", "blocks.0.adaln_proj.linear", False),
        ("float8_e4m3fn", "final_layer.video_out", True),
        ("w6a8_int8", "final_layer.video_out", True),
        ("nvfp4", "blocks.0.mlp.fc2", True),
    ],
)
def test_packed_video_projections(tmp_path: Path, fmt: str, layer: str, pruned: bool) -> None:
    tiny = _tiny_video(tmp_path, time_embed_dim=32)
    state = _checkpoint(tiny, pruned=pruned)
    key = f"{layer}.weight"
    n, k = state[key].shape
    config = {"format": fmt}
    # Constant rows are invariant under regular ConvRot. Each encoding below represents 1/64.
    state[key].fill_(1 / 64)
    if fmt == "int8_tensorwise":
        config.update(convrot=True, convrot_groupsize=16)
        state[key] = torch.ones(n, k, dtype=torch.int8)
        state[f"{layer}.weight_scale"] = torch.full((n, 1), 1 / 64)
    elif fmt == "w6a8_int8":
        config.update(convrot=True, convrot_groupsize=16, group_size=32)
        state[key] = torch.full((n, 3 * k // 4), -1, dtype=torch.int8)
        state[f"{layer}.weight_s_rel"] = torch.ones(n, k // 32).to(torch.float8_e4m3fn)
        state[f"{layer}.weight_s_channel"] = torch.full((n,), 1 / (31 * 64))
    elif fmt == "nvfp4":
        state[key] = torch.full((n, k // 2), 0x22, dtype=torch.uint8)
        state[f"{layer}.weight_scale"] = torch.ones(128, 4).to(torch.float8_e4m3fn)
        state[f"{layer}.weight_scale_2"] = torch.tensor(1 / 64)
    else:
        state[key] = torch.ones(n, k).to(torch.float8_e4m3fn)
        state[f"{layer}.weight_scale"] = torch.tensor(1 / 64)
    state[f"{layer}.comfy_quant"] = torch.tensor(
        list(json.dumps(config).encode()), dtype=torch.uint8
    )
    path = tmp_path / "packed-video.safetensors"
    save_file(state, path)
    loaded = load_h3_video_transformer(str(path), str(tmp_path), "transformer_ref", torch.float32)
    torch.testing.assert_close(_predict_video(loaded), _predict_video(tiny))


@pytest.mark.parametrize("video", [True, False])
@pytest.mark.parametrize("int8", [True, False])
def test_unsloth_native_curve(
    tiny: MiniMaxH3ImageTransformer2DModel, tmp_path: Path, video: bool, int8: bool
) -> None:
    model = _tiny_video(tmp_path) if video else tiny
    state = {k: v for k, v in model.state_dict().items() if not k.startswith("time_embedder.")}
    state["time_embedder.table"] = _checkpoint(model)["adaln_t_table"]
    # The Unsloth exports already have split Q/K/V and independent image heads. Video
    # uses BF16 INT8 scales without zero points; Image uses FP32 and explicit zeros.
    layer = "context_embedder"
    weight = state.pop(f"{layer}.weight")
    n, k = weight.shape
    scales = torch.arange(1, n + 1, dtype=torch.float32)[:, None] / 1024
    weight.copy_(scales)
    metadata = {}
    if int8:
        state[f"{layer}._weight_qdata"] = torch.ones(n, k, dtype=torch.int8)
        if video:
            scales = scales.bfloat16()
        else:
            state[f"{layer}._weight_zero_point"] = torch.zeros(n, 1, dtype=torch.int8)
        metadata["unsloth_metadata"] = json.dumps(
            {
                "activation_rotation": "convrot_hadamard_v1",
                "activation_rotation_group": 16,
                "activation_rotation_fqns": [layer],
            }
        )
    else:
        state[f"{layer}._weight_qdata"] = torch.ones(n, k).to(torch.float8_e4m3fn)
    state[f"{layer}._weight_scale"] = scales
    path = tmp_path / "native.safetensors"
    save_file(state, path, metadata=metadata)
    if video:
        loaded = load_h3_video_transformer(
            str(path), str(tmp_path), "transformer_ref", torch.float32
        )
        torch.testing.assert_close(_predict_video(loaded), _predict_video(model))
    else:
        loaded = load_h3_transformer(str(path), str(tmp_path), torch.float32)
        torch.testing.assert_close(_predict(loaded, 5), _predict(model, 5))


@pytest.mark.parametrize("pruned", [True, False])
def test_curve_or_mlp_and_delta_heads_preserve_predictions(
    tiny: MiniMaxH3ImageTransformer2DModel, tmp_path: Path, pruned: bool
) -> None:
    if not pruned:
        tiny.register_to_config(time_embed_dim=8)
        tiny.save_config(tmp_path / "transformer_diffusers")
    path = tmp_path / "image.safetensors"
    state = {f"model.diffusion_model.{k}": v for k, v in _checkpoint(tiny, pruned=pruned).items()}
    save_file(state, path)
    model = load_h3_transformer(str(path), str(tmp_path), torch.float32)
    for step in (0, 5):
        torch.testing.assert_close(_predict(model, step), _predict(tiny, step))


@pytest.mark.parametrize("bits", [8, 6, 4])
def test_packed_projections_preserve_row_scales_and_logical_width(
    tiny: MiniMaxH3ImageTransformer2DModel, tmp_path: Path, bits: int
) -> None:
    state = _checkpoint(tiny)
    for key, value in state.items():
        if key.startswith(("blocks.", "token_refiner.", "condition_proj.", "final_layer.adaln")):
            dtype = torch.float16 if key.endswith("adaln_proj.linear.weight") else torch.bfloat16
            state[key] = value.to(dtype)
    layers = {}
    projections = {"blocks.0.attn.qkv_proj": bits}
    if bits == 4:
        # The mixed file also uses six-bit late projections and an eight-bit refiner.
        projections["blocks.0.mlp.fc1"] = 6
        projections["token_refiner.blocks.0.attn.qkv_proj"] = 8
    for name, width in projections.items():
        n, k = state[f"{name}.weight"].shape
        scales = torch.arange(1, n + 1, dtype=torch.float32) / 1024
        config = {"convrot": True, "convrot_groupsize": 16}
        if width == 8:
            config["format"] = "int8_tensorwise"
            state[f"{name}.weight"] = torch.ones(n, k, dtype=torch.int8)
            state[f"{name}.weight_scale"] = scales[:, None]
        else:
            config["format"] = "w6a8_int8" if width == 6 else "asym_w4a8_int8"
            group = 32 if bits == 6 else 16
            config["group_size"] = group
            state[f"{name}.weight_s_channel"] = scales
            state[f"{name}.weight_s_rel"] = torch.ones(n, k // group).to(torch.float8_e4m3fn)
            state[f"{name}.weight"] = torch.full(
                (n, k * width // 8), -1 if width == 6 else 0x22, dtype=torch.int8
            )
            if width == 4:
                state[f"{name}.weight_codebook"] = torch.arange(16, dtype=torch.float32) - 5
        if bits == 8:
            state[f"{name}.comfy_quant"] = torch.tensor(
                list(json.dumps(config).encode()), dtype=torch.uint8
            )
        else:
            layers[name] = config
    metadata = {"_quantization_metadata": json.dumps({"layers": layers})} if layers else {}
    path = tmp_path / "packed.safetensors"
    save_file(state, path, metadata=metadata)
    model = load_h3_transformer(str(path), str(tmp_path), torch.bfloat16)
    block = model.transformer_blocks[0]
    qkv = block.attn.to_qkv
    assert block.adaln_proj.linear.weight.dtype == torch.float32
    assert model.context_embedder.weight.dtype == torch.bfloat16
    assert model.pdd_proj_out[4].weight.dtype == torch.float32
    assert qkv.weight.dtype == torch.int8
    assert qkv.weight.shape == (192, 32 * bits // 8)
    # Regular ConvRot preserves constant rows. Six-bit all-ones decodes to 63-32,
    # nibble 2 selects -3 in this codebook (not the uniform quantizer's -6).
    value = {8: 1, 6: 31, 4: -3}[bits]
    expected = torch.arange(1, 193, dtype=torch.float32) * (32 * value / 1024)
    torch.testing.assert_close(qkv(torch.ones(1, 32)), expected[None])
    if bits == 4:
        assert block.ff.net[0].proj.weight.shape == (128, 24)
        assert model.token_refiner.refiner_blocks[0].attn.to_qkv.weight.dtype == torch.int8
    assert torch.isfinite(_predict(model, 4)).all()


@pytest.mark.parametrize(
    ("key", "message"),
    [
        ("adaln_t_table", "adaln_t_table"),
        ("final_layer.video_out.bias", "PDD"),
        ("blocks.0.attn.qkv_proj.weight", "expected shape"),
    ],
)
def test_rejects_truncated_checkpoint(
    tiny: MiniMaxH3ImageTransformer2DModel, tmp_path: Path, key: str, message: str
) -> None:
    state = _checkpoint(tiny)
    state[key] = state[key][:1]
    path = tmp_path / "broken.safetensors"
    save_file(state, path)
    with pytest.raises(ValueError, match=message):
        load_h3_transformer(str(path), str(tmp_path), torch.float32)


@pytest.mark.parametrize("bits", [3, 5])
def test_multiplane_grouped_weights(
    tiny: MiniMaxH3ImageTransformer2DModel, tmp_path: Path, bits: int
) -> None:
    """The extra bit plane selects codebook index seven or uniform level fifteen."""
    state = _checkpoint(tiny)
    layer = "blocks.0.mlp.fc2"
    n, k = state[f"{layer}.weight"].shape
    state[f"{layer}.weight"] = torch.full((n, k * bits // 8), -1, dtype=torch.int8)
    state[f"{layer}.weight_s_channel"] = torch.full((n,), 1 / k)
    state[f"{layer}.weight_s_rel"] = torch.ones(n, k // 16).to(torch.float8_e4m3fn)
    if bits == 3:
        state[f"{layer}.weight_codebook"] = torch.arange(8, dtype=torch.float32) - 4
    config = {"format": f"w{bits}a8_int8", "params": {"convrot_groupsize": 16}}
    path = tmp_path / "multiplane.safetensors"
    metadata = {"_quantization_metadata": json.dumps({"layers": {layer: config}})}
    save_file(state, path, metadata=metadata)
    model = load_h3_transformer(str(path), str(tmp_path), torch.float32)
    fc2 = model.transformer_blocks[0].ff.net[2]
    assert fc2.weight.shape == (n, k * bits // 8)
    expected = torch.full((1, n), 3.0 if bits == 3 else 15.0)
    torch.testing.assert_close(fc2(torch.ones(1, k)), expected)
    assert torch.isfinite(_predict(model, 4)).all()
