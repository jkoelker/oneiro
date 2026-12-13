"""Tiny local checkpoints exercise the actual packed CPU paths without model downloads."""

from pathlib import Path

import gguf
import pytest
import torch
from diffusers import MiniMaxH3Transformer3DModel, WanTransformer3DModel
from safetensors.torch import save_file
from transformers import UMT5Config, UMT5EncoderModel

from oneiro.pipelines.quantization import QUANTIZATIONS, load_text_encoder, load_transformer
from oneiro.pipelines.wan_checkpoint import load_wan_transformer
from tests.test_h3_checkpoint import _predict_video
from tests.test_video_models import cpu  # noqa: F401

pytestmark = pytest.mark.usefixtures("cpu")


@pytest.mark.parametrize("kind", QUANTIZATIONS)
def test_quantized_video_and_conditioner(tmp_path: Path, kind: str) -> None:
    """Check joint predictions, language encoding and actual compression, not only config parsing."""
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        model = MiniMaxH3Transformer3DModel(
            num_attention_heads=8,
            attention_head_dim=16,
            hidden_size=128,
            num_layers=1,
            num_refiner_layers=1,
            ffn_dim=128,
            text_dim=32,
            freq_dim=16,
            in_channels=2,
            audio_in_channels=4,
            time_embed_hidden_dim=128,
            time_embed_dim=128,
            rope_freq_dim=2,
        ).eval()
        encoder = UMT5EncoderModel(
            UMT5Config(vocab_size=8, d_model=128, d_ff=128, d_kv=16, num_layers=1, num_heads=8)
        ).eval()
    model.save_pretrained(tmp_path / "transformer")
    encoder.save_pretrained(tmp_path / "text_encoder")
    loaded = load_transformer(str(tmp_path), "transformer", torch.bfloat16, kind)
    text = load_text_encoder(str(tmp_path), torch.bfloat16, kind, wan=True)
    ids = torch.tensor([[1, 2, 3]])
    with torch.no_grad():
        predictions = _predict_video(loaded)
        expected = _predict_video(model)
        for output, reference in zip(predictions, expected, strict=True):
            assert output.dtype == torch.float32
            assert torch.cosine_similarity(output.flatten(), reference.flatten(), dim=0) > 0.7
        assert (
            torch.cosine_similarity(
                text(ids).last_hidden_state.float(), encoder(ids).last_hidden_state, dim=-1
            ).min()
            > 0.7
        )
    if kind != "none":
        for projection in (
            loaded.transformer_blocks[0].attn.to_q,
            text.encoder.block[0].layer[0].SelfAttention.q,
        ):
            weight = projection.weight
            if hasattr(weight, "qdata"):
                weight = weight.qdata
            elif hasattr(weight, "quantized_data"):
                weight = weight.quantized_data
            assert weight.nbytes <= 128 * 128


@pytest.mark.parametrize("fmt", ["gguf", "fp8"])
def test_quantized_wan_preserves_tables_and_projection(tmp_path: Path, fmt: str) -> None:
    """Both file types use the original Wan keys and non-linear modulation tensors."""
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(7)
        model = WanTransformer3DModel(
            num_attention_heads=2,
            attention_head_dim=16,
            in_channels=4,
            out_channels=4,
            text_dim=32,
            freq_dim=32,
            ffn_dim=64,
            num_layers=1,
        )
    model.save_config(tmp_path / "transformer")
    state = {}
    for key, value in model.state_dict().items():
        key = key.replace("blocks.0.norm2.", "blocks.0.norm3.")
        key = key.replace("blocks.0.scale_shift_table", "blocks.0.modulation")
        key = key.replace("scale_shift_table", "head.modulation").replace("proj_out.", "head.head.")
        key = key.replace("attn1.to_q.", "self_attn.q.")
        key = key.replace("condition_embedder.time_embedder.linear_1.", "time_embedding.0.")
        state[key] = value
    query = "blocks.0.self_attn.q.weight"
    if fmt == "gguf":
        path = tmp_path / "wan.gguf"
        writer = gguf.GGUFWriter(path, "wan")
        kind = gguf.GGMLQuantizationType.Q8_0
        for key, tensor in state.items():
            if key in (query, "time_embedding.0.weight"):
                writer.add_tensor(key, gguf.quantize(tensor.numpy(), kind), raw_dtype=kind)
            else:
                writer.add_tensor(key, tensor.numpy())
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()
    else:
        path = tmp_path / "wan.safetensors"
        state[query] = (state[query] * 128).to(torch.float8_e4m3fn)
        state[query + "_scale"] = torch.tensor(1 / 128)
        save_file(state, path)
    loaded = load_wan_transformer(str(path), str(tmp_path), torch.float32)
    torch.testing.assert_close(loaded.scale_shift_table, model.scale_shift_table)
    torch.testing.assert_close(
        loaded.blocks[0].scale_shift_table, model.blocks[0].scale_shift_table
    )
    torch.testing.assert_close(
        loaded.blocks[0].attn1.to_q(torch.eye(32)),
        model.blocks[0].attn1.to_q(torch.eye(32)),
        atol=0.01,
        rtol=0,
    )
    # The first timestep projection must receive fractional sinusoidal features,
    # not values truncated to the packed weight's byte dtype.
    timesteps = torch.tensor([1.0, 37.5])
    text = torch.zeros(2, 1, 32)
    torch.testing.assert_close(
        loaded.condition_embedder(timesteps, text)[0],
        model.condition_embedder(timesteps, text)[0],
        atol=0.01,
        rtol=0,
    )
