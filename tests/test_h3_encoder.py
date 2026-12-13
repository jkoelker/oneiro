"""Offline H3 conditioning with mixed K-quants and a split Qwen3-VL vision tower."""

from pathlib import Path

import gguf
import pytest
import torch
from diffusers.hooks import apply_group_offloading
from diffusers.modular_pipelines.minimax_h3.encoders import get_qwen3vl_prompt_embeds
from gguf import GGMLQuantizationType as Type
from transformers import (
    Qwen2Tokenizer,
    Qwen2VLImageProcessor,
    Qwen3VLConfig,
    Qwen3VLForConditionalGeneration,
    Qwen3VLProcessor,
    Qwen3VLVideoProcessor,
)

from oneiro.pipelines.quantization import load_h3_encoder
from tests.test_video_models import cpu  # noqa: F401


def h3_processor() -> Qwen3VLProcessor:
    """Use the token IDs and patch layout of the tiny H3 conditioners."""
    tokenizer = Qwen2Tokenizer(
        vocab={
            "<|endoftext|>": 0,
            "a": 1,
            "<|image_pad|>": 2,
            "<|video_pad|>": 3,
            "<|vision_start|>": 4,
            "<|vision_end|>": 5,
        }
    )
    return Qwen3VLProcessor(
        Qwen2VLImageProcessor(patch_size=16, min_pixels=1024), tokenizer, Qwen3VLVideoProcessor()
    )


def _blocks(rows: int, kind: Type) -> torch.Tensor:
    """Make 256-value GGML blocks with exactly representable scales and random codes."""
    data = torch.randint(256, (rows, gguf.GGML_QUANT_SIZES[kind][1]), dtype=torch.uint8)
    if kind == Type.Q6_K:
        data[:, -18:-2] = 1
        data[:, -2:] = torch.tensor([1 / 1024], dtype=torch.float16).view(torch.uint8)
    else:
        step = 1 / 256 if kind == Type.Q4_K else 1 / 512
        data[:, :4] = torch.tensor([step, 1 / 32], dtype=torch.float16).view(torch.uint8)
        data[:, 4:12] = 1
        data[:, 12:16] = 0x11
    return data


def write_encoder(
    directory: Path, kind: Type, *, omit: str | None = None
) -> tuple[str, Qwen3VLForConditionalGeneration]:
    """Write the published two-file layout and independently decode a dense reference."""
    config = Qwen3VLConfig(
        image_token_id=2,
        video_token_id=3,
        vision_start_token_id=4,
        vision_end_token_id=5,
        vision_config={
            "depth": 2,
            "num_heads": 2,
            "hidden_size": 32,
            "intermediate_size": 64,
            "out_hidden_size": 256,
            "deepstack_visual_indexes": [1],
        },
        text_config={
            "vocab_size": 32,
            "hidden_size": 256,
            "intermediate_size": 32,
            "head_dim": 16,
            "num_hidden_layers": 52,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
        },
    )
    config.save_pretrained(directory / "text_encoder")
    reference = Qwen3VLForConditionalGeneration(config).eval()
    path = directory / f"MiniMax-H3-encoder-{kind.name}_M.gguf"
    text = gguf.GGUFWriter(path, "qwen3vl")
    names = gguf.get_tensor_name_map(gguf.MODEL_ARCH.QWEN3VL, 52)
    for name, value in reference.model.language_model.state_dict().items():
        key = names.get_name(f"model.{name}", try_suffixes=(".weight",))
        assert key is not None
        if value.ndim == 2 and value.shape[1] == 256:
            fmt = Type.Q6_K if "attn_v" in key else kind
            data = _blocks(value.shape[0], fmt).numpy()
            text.add_tensor(key, data, raw_dtype=fmt)
            value.copy_(torch.from_numpy(gguf.dequantize(data, fmt)))
        else:
            text.add_tensor(key, value.numpy())
    vision = gguf.GGUFWriter(directory / "MiniMax-H3-encoder-mmproj-F16.gguf", "clip")
    vision.add_string("clip.projector_type", "qwen3vl_merger")
    names = gguf.get_tensor_name_map(gguf.MODEL_ARCH.MMPROJ, 2)
    for name, value in reference.model.visual.state_dict().items():
        layer, _, field = name.rpartition(".")
        if name == "patch_embed.proj.weight":
            vision.add_tensor("v.patch_embd.weight", value[:, :, 0].contiguous().numpy())
            vision.add_tensor("v.patch_embd.weight.1", value[:, :, 1].contiguous().numpy())
            continue
        if layer.startswith("deepstack_merger_list."):
            suffix = layer.split(".")[-1].removeprefix("linear_")
            key = f"v.deepstack.1.{suffix}.{field}"
        elif layer.startswith("merger."):
            target = {"norm": "v.post_ln", "linear_fc1": "mm.0", "linear_fc2": "mm.2"}
            key = f"{target[layer.split('.')[-1]]}.{field}"
        else:
            key = names.get_name(f"visual.{name}", try_suffixes=(".weight", ".bias"))
            assert key is not None
        if key == omit:
            continue
        if value.ndim == 2 and name != "pos_embed.weight":
            data = gguf.quantize(value.numpy(), Type.BF16)
            vision.add_tensor(key, data, raw_dtype=Type.BF16)
            value.copy_(torch.from_numpy(gguf.dequantize(data, Type.BF16)))
        else:
            vision.add_tensor(key, value.numpy())
    for writer in (text, vision):
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()
    return str(path), reference


@pytest.mark.usefixtures("cpu")
@pytest.mark.parametrize("kind", [Type.Q4_K, Type.Q5_K])
@torch.no_grad()
def test_packed_conditioning_matches_dense(tmp_path: Path, kind: Type) -> None:
    """Exercise layer 50, temporal patch order, DeepStack and packed embedding lookup."""
    source, reference = write_encoder(tmp_path, kind)
    config = {"text_encoder": source}
    if kind == Type.Q5_K:
        custom = tmp_path / "custom.gguf"
        (tmp_path / "MiniMax-H3-encoder-mmproj-F16.gguf").rename(custom)
        config["mmproj"] = str(custom)
    encoder = load_h3_encoder(str(tmp_path), torch.float32, config)
    language = encoder.model.language_model
    assert language.embed_tokens.weight.quant_type == kind
    assert language.layers[0].self_attn.v_proj.weight.quant_type == Type.Q6_K
    assert not any(p.is_meta or p.requires_grad for p in encoder.parameters())
    apply_group_offloading(
        encoder.model,
        onload_device=torch.device("cpu"),
        offload_type="leaf_level",
        use_stream=False,
    )
    processor = h3_processor()
    pixels = torch.randn(4, 3 * 2 * 16 * 16)
    grid = torch.tensor([[1, 2, 2]])
    for ids, media in (
        ([1, 1], {}),
        ([4, 2, 5, 1], {"pixel_values": pixels, "image_grid_thw": grid}),
        ([4, 3, 5, 1], {"pixel_values_videos": pixels, "video_grid_thw": grid}),
    ):
        actual = get_qwen3vl_prompt_embeds(encoder, processor, ids, media)
        expected = get_qwen3vl_prompt_embeds(reference, processor, ids, media)
        torch.testing.assert_close(actual, expected)


@pytest.mark.usefixtures("cpu")
def test_incomplete_vision_tower_rejected(tmp_path: Path) -> None:
    source, _ = write_encoder(tmp_path, Type.Q4_K, omit="v.deepstack.1.fc2.weight")
    with pytest.raises(ValueError, match=r"Missing .*v\.deepstack\.1\.fc2\.weight"):
        load_h3_encoder(str(tmp_path), torch.bfloat16, {"text_encoder": source})
