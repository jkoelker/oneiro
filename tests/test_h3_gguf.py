"""Exercise H3 GGUF layouts against independently decoded, tiny dense checkpoints."""

from pathlib import Path

import gguf
import pytest
import torch
from accelerate import cpu_offload
from diffusers import MiniMaxH3ImageTransformer2DModel
from diffusers.quantizers.gguf.utils import GGUFLinear
from gguf import GGMLQuantizationType as Type
from safetensors.torch import save_file

from oneiro.pipelines.gguf_checkpoint import GGUFCheckpoint
from oneiro.pipelines.h3_checkpoint import load_h3_transformer, load_h3_video_transformer
from tests import test_h3_checkpoint as h3

# Reuse the same deterministic architecture, projection mapping and forward inputs.
tiny = h3.tiny
_CONFIG = '{"transformer":{"pdd_steps":6}}'
_PREFIX = "model.diffusion_model."
_ATTENTION = "blocks.0.attn.comfy_attention.config"


def _q4_k(weight: torch.Tensor) -> torch.Tensor:
    """Pack across rows like Comfy's full-width AdaLN; gguf-py only decodes K quants."""
    # Each 256-value block has d=1/32, dmin=8/32, eight unit scales and minima,
    # then four pairs of 32-value groups sharing low/high nibbles.
    scales = torch.tensor([1 / 32, 8 / 32], dtype=torch.float16).view(torch.uint8)
    header = torch.cat((scales, torch.tensor([1] * 8 + [0x11] * 4, dtype=torch.uint8)))
    codes = (weight * 32 + 8).round().clamp_(0, 15).to(torch.uint8).view(-1, 4, 2, 32)
    pairs = (codes[:, :, 0] | (codes[:, :, 1] << 4)).flatten(1)
    return torch.cat((header.expand(len(pairs), -1), pairs), dim=1)


def _write_pair(
    directory: Path, state: dict[str, torch.Tensor], kinds: dict[str, Type]
) -> tuple[str, str]:
    """Write packed weights and a dense reference using gguf-py's independent decoder."""
    path = directory / "model.gguf"
    dense = directory / "reference.safetensors"
    writer = gguf.GGUFWriter(path, "minimax_h3")
    writer.add_string("config", _CONFIG)
    config = torch.tensor(list(b'{"attention":"comfy_kitchen_int8"}'), dtype=torch.int8)
    writer.add_tensor(_PREFIX + _ATTENTION, config.numpy())
    reference = {}
    for key, tensor in state.items():
        name = _PREFIX + key
        kind = kinds.get(key)
        value = tensor.detach()
        if kind is not None:
            if kind == Type.Q4_K:
                writer.add_array(f"comfy.gguf.orig_shape.{name}", list(value.shape))
                data = _q4_k(value).numpy()
            else:
                data = gguf.quantize(value.float().numpy(), kind)
            writer.add_tensor(name, data, raw_dtype=kind)
            decoded = torch.from_numpy(gguf.dequantize(data, kind)).view_as(value)
            # Diffusers multiplies the quant codes by FP16 scales before promoting.
            reference[key] = decoded if kind == Type.BF16 else decoded.half().float()
        else:
            if key in ("adaln_t_table", "rope.inv_freq", "final_layer.video_out.weight"):
                value = value.half()
            reference[key] = value.float()
            if key in ("adaln_t_table", "final_layer.video_out.weight"):
                writer.add_array(f"comfy.gguf.orig_shape.{name}", list(value.shape))
                value = value.flatten()
            writer.add_tensor(name, value.numpy())
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    save_file(reference, dense)
    return str(path), str(dense)


def test_packed_image_predictions_survive_offload(
    tiny: MiniMaxH3ImageTransformer2DModel, tmp_path: Path
) -> None:
    path, dense = _write_pair(
        tmp_path,
        h3._checkpoint(tiny),
        {
            "blocks.0.attn.qkv_proj.weight": Type.Q4_0,
            "blocks.0.mlp.fc1.weight": Type.Q8_0,
            "condition_proj.weight": Type.BF16,
        },
    )
    with GGUFCheckpoint(path) as checkpoint:
        assert checkpoint.metadata()["config"] == _CONFIG
        assert checkpoint.get_tensor(_PREFIX + _ATTENTION).dtype == torch.uint8
    expected = load_h3_transformer(dense, str(tmp_path), torch.float32)
    model = load_h3_transformer(path, str(tmp_path), torch.float32)
    qkv = model.transformer_blocks[0].attn.to_qkv
    assert isinstance(qkv, GGUFLinear)
    assert qkv.weight.dtype == torch.uint8
    assert qkv.weight.shape == (192, 18)
    cpu_offload(model, execution_device=torch.device("cpu"))
    for step in (0, 5):
        torch.testing.assert_close(h3._predict(model, step), h3._predict(expected, step))
        assert qkv.weight.is_meta
        assert qkv.weight.quant_type == Type.Q4_0


@pytest.mark.parametrize("pruned", [True, False])
def test_video_conditioning_and_full_adaln(tmp_path: Path, pruned: bool) -> None:
    model = h3._tiny_video(tmp_path, time_embed_dim=8 if pruned else 32)
    kinds = {
        "condition_proj.weight": Type.Q8_0,
        "token_refiner.blocks.0.attn.qkv_proj.weight": Type.Q4_0,
        "blocks.0.mlp.fc2.weight": Type.Q8_0,
    }
    if not pruned:
        kinds["blocks.0.adaln_proj.linear.weight"] = Type.Q4_K
    path, dense = _write_pair(tmp_path, h3._checkpoint(model, pruned=pruned), kinds)
    args = (str(tmp_path), "transformer_ref", torch.bfloat16)
    expected = load_h3_video_transformer(dense, *args)
    actual = load_h3_video_transformer(path, *args)
    assert isinstance(actual.context_embedder, GGUFLinear)
    assert actual.context_embedder.bias.dtype == torch.bfloat16
    if not pruned:
        linear = actual.transformer_blocks[0].adaln_proj.linear
        assert isinstance(linear, GGUFLinear)
        assert linear.weight.quant_type == Type.Q4_K
        cpu_offload(linear, execution_device=torch.device("cpu"))
    torch.testing.assert_close(h3._predict_video(actual), h3._predict_video(expected))


def test_rejects_wrong_logical_width(
    tiny: MiniMaxH3ImageTransformer2DModel, tmp_path: Path
) -> None:
    state = h3._checkpoint(tiny)
    key = "blocks.0.mlp.fc2.weight"
    state[key] = state[key][:, :32].contiguous()
    path, _ = _write_pair(tmp_path, state, {key: Type.Q8_0})
    with pytest.raises(ValueError, match="Invalid GGUF shape.*mlp.fc2"):
        load_h3_transformer(path, str(tmp_path), torch.float32)
