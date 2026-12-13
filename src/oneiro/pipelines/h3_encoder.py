"""Load H3's Qwen3-VL conditioner from a llama.cpp GGUF and its vision sidecar."""

import torch
from accelerate import init_empty_weights
from diffusers.quantizers.gguf.utils import GGUFParameter, dequantize_gguf_tensor
from torch import nn
from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration

from oneiro.pipelines.gguf_checkpoint import GGUFCheckpoint, gguf_linear
from oneiro.pipelines.modular import ModularPipelineWrapper

_TEXT_BLOCK = {
    "input_layernorm": "attn_norm",
    "post_attention_layernorm": "ffn_norm",
    "self_attn.q_proj": "attn_q",
    "self_attn.k_proj": "attn_k",
    "self_attn.v_proj": "attn_v",
    "self_attn.o_proj": "attn_output",
    "self_attn.q_norm": "attn_q_norm",
    "self_attn.k_norm": "attn_k_norm",
    "mlp.gate_proj": "ffn_gate",
    "mlp.up_proj": "ffn_up",
    "mlp.down_proj": "ffn_down",
}
_VISION_BLOCK = {
    "norm1": "ln1",
    "norm2": "ln2",
    "attn.qkv": "attn_qkv",
    "attn.proj": "attn_out",
    "mlp.linear_fc1": "ffn_up",
    "mlp.linear_fc2": "ffn_down",
}
_VISION_LAYERS = {
    "patch_embed.proj": "v.patch_embd",
    "pos_embed": "v.position_embd",
    "merger.norm": "v.post_ln",
    "merger.linear_fc1": "mm.0",
    "merger.linear_fc2": "mm.2",
}


class _PackedEmbedding(nn.Embedding):
    """Dequantize only the requested rows, not the whole 152k-token vocabulary."""

    def __init__(self, weight: GGUFParameter, dtype: torch.dtype) -> None:
        super().__init__(*weight.quant_shape, device="meta")
        self.weight = weight
        self.compute_dtype = dtype

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        rows = self.weight.index_select(0, input.flatten())
        return dequantize_gguf_tensor(rows).to(self.compute_dtype).view(*input.shape, -1)


def _layer_key(name: str, deepstack: list[int]) -> str:
    """Map Transformers projections to llama.cpp's text and vision names."""
    if name == "embed_tokens":
        return "token_embd"
    if name == "norm":
        return "output_norm"
    if name in _VISION_LAYERS:
        return _VISION_LAYERS[name]
    group, index, layer = name.split(".", 2)
    if group == "layers":
        return f"blk.{index}.{_TEXT_BLOCK[layer]}"
    if group == "blocks":
        return f"v.blk.{index}.{_VISION_BLOCK[layer]}"
    if group == "deepstack_merger_list":
        # GGUF uses the source vision layer (8, 16, 24), not the merger ordinal.
        return f"v.deepstack.{deepstack[int(index)]}.{layer.removeprefix('linear_')}"
    raise ValueError(f"Unsupported Qwen3-VL layer: {name}")


def _load_tower(tower: nn.Module, source: str, dtype: torch.dtype, architecture: str) -> None:
    path, _ = ModularPipelineWrapper._parse_transformer_path(source)
    with GGUFCheckpoint(path) as checkpoint:
        metadata = checkpoint.metadata()
        if metadata.get("general.architecture") != architecture or (
            architecture == "clip" and metadata.get("clip.projector_type") != "qwen3vl_merger"
        ):
            raise ValueError(f"Expected Qwen3-VL {architecture} GGUF: {source}")
        deepstack = getattr(tower.config, "deepstack_visual_indexes", [])
        for name, param in list(tower.named_parameters()):
            layer, _, field = name.rpartition(".")
            key = f"{_layer_key(layer, deepstack)}.{field}"
            try:
                value = checkpoint.get_tensor(key)
                if key == "v.patch_embd.weight":
                    # llama.cpp stores the two temporal slices of the Conv3d separately.
                    second = checkpoint.get_tensor(key + ".1")
                    if value.shape != second.shape:
                        raise ValueError("Mismatched Qwen3-VL temporal patch shapes")
                    value = torch.stack((value, second), dim=2)
            except KeyError as error:
                raise ValueError(f"Missing Qwen3-VL GGUF tensor: {error}") from error
            module = tower.get_submodule(layer)
            if isinstance(value, GGUFParameter):
                if isinstance(module, nn.Linear) and field == "weight":
                    tower.set_submodule(layer, gguf_linear(module.to(dtype=dtype), value, key))
                elif isinstance(module, nn.Embedding) and value.quant_shape == param.shape:
                    tower.set_submodule(layer, _PackedEmbedding(value, dtype))
                else:
                    raise ValueError(f"Invalid packed Qwen3-VL GGUF tensor: {key}")
            else:
                if value.shape != param.shape or not value.is_floating_point():
                    raise ValueError(f"Invalid Qwen3-VL GGUF tensor: {key}, expected {param.shape}")
                setattr(module, field, nn.Parameter(value.to(dtype), requires_grad=False))


def load_h3_gguf_encoder(
    repo: str, dtype: torch.dtype, text_encoder: str, mmproj: str
) -> Qwen3VLForConditionalGeneration:
    """Use H3's tokenizer and RoPE configuration without downloading dense encoder weights."""
    config = Qwen3VLConfig.from_pretrained(repo, subfolder="text_encoder")
    # Diffusers reads hidden_states[50]. The last state is post-norm, so retain
    # one more decoder than the conditioning depth, but not the rest or the LM head.
    if config.text_config.num_hidden_layers < 51:
        raise ValueError("MiniMax-H3 requires at least 51 Qwen3-VL decoder layers")
    config.text_config.num_hidden_layers = 51
    with init_empty_weights(include_buffers=False):
        encoder = Qwen3VLForConditionalGeneration(config)
    del encoder.lm_head
    _load_tower(encoder.model.visual, mmproj, dtype, "clip")
    _load_tower(encoder.model.language_model, text_encoder, dtype, "qwen3vl")
    return encoder.eval()
