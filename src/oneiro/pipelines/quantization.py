"""Component-level load-time quantization for MiniMax H3 and Wan TI2V."""

import re
from typing import Any

import torch

_PACKED = ("int3", "int4", "int5", "int6", "convrot8", "w4a4", "mxfp8", "nvfp4")
QUANTIZATIONS = ("none", "int8", "int8-dynamic", "fp8", "fp8-e5m2", "nf4", *_PACKED)


def _encoder_files(config: dict[str, Any]) -> tuple[str, str]:
    """Pair published H3 encoder names before resolving local or Hub paths."""
    if config.get("type") == "wan":
        raise ValueError("GGUF text_encoder and mmproj are only supported for MiniMax-H3")
    if config.get("text_encoder_quantization", "none") != "none":
        raise ValueError("Do not set text_encoder_quantization for a GGUF text_encoder")
    source = config.get("text_encoder")
    if not isinstance(source, str) or not source.lower().endswith(".gguf"):
        raise ValueError("text_encoder must name a Qwen3-VL .gguf file")
    projector = config.get("mmproj")
    if "mmproj" not in config:
        projector = re.sub(r"-Q\d[\w]*\.gguf$", "-mmproj-F16.gguf", source, flags=re.IGNORECASE)
    if (
        not isinstance(projector, str)
        or not projector.lower().endswith(".gguf")
        or projector == source
    ):
        raise ValueError("Specify the matching Qwen3-VL vision sidecar with mmproj = '...gguf'")
    return source, projector


def validate_quantization(
    config: dict[str, Any], *, group_offload: bool, video_h3: bool = False
) -> None:
    """Reject unsupported precision, checkpoint and placement combinations."""
    for key in ("quantization", "text_encoder_quantization"):
        if config.get(key, "none") not in QUANTIZATIONS:
            raise ValueError(f"{key} must be one of {', '.join(QUANTIZATIONS)}")
        # Diffusers' group hooks swap .data, not NF4Tensor's packed data and scales.
        if group_offload and config.get(key) == "nf4":
            raise ValueError(
                f"{key} = 'nf4' is incompatible with group offload. "
                "Disable cpu_offload or choose another quantization."
            )
    if "text_encoder" in config or "mmproj" in config:
        _encoder_files(config)
    if "transformer_ref" in config and not video_h3:
        raise ValueError("transformer_ref is only available for MiniMax-H3 video")
    for key in ("transformer", "transformer_ref"):
        if key in config:
            path = config[key]
            if not isinstance(path, str) or not path.lower().endswith((".safetensors", ".gguf")):
                raise ValueError(f"{key} must name a .safetensors or .gguf file")
    if config.get("quantization", "none") != "none" and (
        config.keys() & {"transformer", "transformer_ref", "checkpoint_path", "civitai_model_id"}
        or config.get("type") == "civitai"
    ):
        raise ValueError("Use checkpoint precision instead of quantization for single files")


def _recipe(kind: str) -> Any:
    """Build one TorchAO recipe without changing process-wide compiler settings."""
    from torchao.quantization import (
        Float8WeightOnlyConfig,
        Int8DynamicActivationInt8WeightConfig,
        Int8WeightOnlyConfig,
    )

    if kind == "int8":
        return Int8WeightOnlyConfig(set_inductor_config=False)
    if kind == "int8-dynamic":
        return Int8DynamicActivationInt8WeightConfig(set_inductor_config=False)
    if kind in ("fp8", "fp8-e5m2"):
        dtype = torch.float8_e4m3fn if kind == "fp8" else torch.float8_e5m2
        return Float8WeightOnlyConfig(weight_dtype=dtype, set_inductor_config=False)
    if kind == "nf4":
        from torchao.prototype._nf4tensor_api import NF4WeightOnlyConfig

        return NF4WeightOnlyConfig()
    if kind in _PACKED:
        from oneiro.pipelines.packed_quantization import PackedConfig

        return PackedConfig(kind)
    raise ValueError(f"Unsupported quantization: {kind}")


def load_text_encoder(
    repo: str, dtype: torch.dtype, kind: str, *, wan: bool = False
) -> torch.nn.Module:
    """Compress the language blocks, retaining vision and embedding weights."""
    from transformers import Qwen3VLForConditionalGeneration, TorchAoConfig, UMT5EncoderModel

    model = UMT5EncoderModel if wan else Qwen3VLForConditionalGeneration
    options = {}
    if kind != "none":
        excluded = ["model.visual", "model.language_model.embed_tokens", "lm_head"]
        if wan:
            # UMT5 casts activations to wo.weight.dtype unless the storage is signed int8.
            excluded = [".wo.weight"] if kind in ("nvfp4", "mxfp8") else []
        options["quantization_config"] = TorchAoConfig(
            _recipe(kind), modules_to_not_convert=excluded
        )
    return model.from_pretrained(
        repo, subfolder="text_encoder", dtype=dtype, **options
    ).requires_grad_(False)


def load_h3_encoder(repo: str, dtype: torch.dtype, config: dict[str, Any]) -> torch.nn.Module:
    """Load either a prequantized multimodal pair or the repository's conditioner."""
    if "text_encoder" in config:
        from oneiro.pipelines.h3_encoder import load_h3_gguf_encoder

        return load_h3_gguf_encoder(repo, dtype, *_encoder_files(config))
    return load_text_encoder(repo, dtype, config.get("text_encoder_quantization", "int8"))


def load_transformer(
    repo: str, subfolder: str, dtype: torch.dtype, kind: str, *, wan: bool = False
) -> torch.nn.Module:
    """Load just the requested transformer, preserving family-specific precision islands."""
    from diffusers import (
        MiniMaxH3ImageTransformer2DModel,
        MiniMaxH3Transformer3DModel,
        TorchAoConfig,
        WanTransformer3DModel,
    )

    if wan:
        model = WanTransformer3DModel
        excluded = ["condition_embedder", "proj_out"]
    else:
        model = (
            MiniMaxH3ImageTransformer2DModel
            if subfolder == "transformer_diffusers"
            else MiniMaxH3Transformer3DModel
        )
        excluded = [
            "proj_in",
            "audio_proj_in",
            "context_embedder",
            "time_embedder",
            "time_proj",
            "token_refiner",
            "norm_out",
            "proj_out",
            "audio_proj_out",
            "pdd_proj_out",
        ]
    options = {}
    if kind != "none":
        options["quantization_config"] = TorchAoConfig(
            _recipe(kind), modules_to_not_convert=excluded
        )
    return model.from_pretrained(repo, subfolder=subfolder, dtype=dtype, **options).requires_grad_(
        False
    )
