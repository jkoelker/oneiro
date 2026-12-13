"""Offline MiniMax H3 Image workflow and precision tests."""

import io
import json
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import pytest
import torch
from diffusers import (
    AutoencoderKLMiniMaxH3Image,
    MiniMaxH3ImageTransformer2DModel,
    MiniMaxH3Scheduler,
)
from gguf import GGMLQuantizationType
from PIL import Image

from oneiro.civitai import CivitaiError, Model
from oneiro.device import DevicePolicy
from oneiro.pipelines.civitai_checkpoint import CivitaiCheckpointPipeline
from oneiro.pipelines.minimax_h3_image import (
    MiniMaxH3ImagePipelineWrapper,
    load_h3_image_components,
)
from tests.test_h3_encoder import h3_processor, write_encoder
from tests.test_video_models import cpu, save_h3_encoder  # noqa: F401

ImageWrapper = MiniMaxH3ImagePipelineWrapper | CivitaiCheckpointPipeline


@pytest.fixture(params=[MiniMaxH3ImagePipelineWrapper, CivitaiCheckpointPipeline])
def wrapper(request: pytest.FixtureRequest) -> ImageWrapper:
    """Use real workflow declarations without resolving any Hub assets."""
    pipeline = request.param()
    pipeline.validate_config({"base_model": "MiniMax-H3-Image"})
    return pipeline


@pytest.mark.parametrize(
    ("controls", "error"),
    [
        ({"steps": 5}, "6 steps"),
        ({"guidance_scale": 2.0}, "guidance_scale"),
        ({"negative_prompt": "blur"}, "Negative prompts"),
        ({"has_image": True, "has_mask": True}, "inpainting"),
        ({"has_image": True, "strength": 0.5}, "strength"),
        ({"has_image": True, "has_reference": True}, "cannot be combined"),
        ({"scheduler": "euler"}, "not compatible"),
    ],
)
def test_rejects_incompatible_controls_before_loading(
    wrapper: ImageWrapper, controls: dict[str, Any], error: str
) -> None:
    with pytest.raises(ValueError, match=error):
        wrapper.validate_request(**controls)


def test_invalid_model_defaults_rejected_before_download(wrapper: ImageWrapper) -> None:
    with pytest.raises(ValueError, match="6 steps"):
        wrapper.validate_config({"base_model": "MiniMax H3 Image", "steps": 8})
    with pytest.raises(ValueError, match="text_encoder_quantization"):
        wrapper.validate_config(
            {"base_model": "MiniMax H3 Image", "text_encoder_quantization": "unknown"}
        )


@pytest.mark.parametrize("key", ["quantization", "text_encoder_quantization"])
def test_h3_image_nf4_rejects_active_group_offload(
    wrapper: ImageWrapper, key: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    profile = {"base_model": "MiniMax H3 Image", key: "nf4", "group_offload_use_stream": False}
    with pytest.raises(ValueError, match=f"{key} .*group offload"):
        wrapper.validate_config(profile)
    wrapper.validate_config({**profile, "cpu_offload": False})
    assert wrapper.family == "minimax-h3-image"


def test_native_edit_keeps_reference_order_and_omits_denoising_controls(
    wrapper: ImageWrapper,
) -> None:
    wrapper.pipe = wrapper.blocks.init_pipeline()
    references = [Image.new("RGB", (64, 32), "red"), Image.new("RGB", (32, 64), "blue")]
    inputs = {
        "prompt": "Move <Picture 2> above <Picture 1>",
        "negative_prompt": None,
        "width": 768,
        "height": 512,
        "steps": 6,
        "guidance_scale": 1.0,
        "generator": torch.Generator().manual_seed(1),
        "strength": None,
    }
    assert wrapper.validate_request(has_reference=True) == "image_conditioned"
    assert wrapper.validate_request(has_image=True) == "image_conditioned"
    edit = wrapper.build_generation_kwargs(**inputs, init_image=None, reference_image=references)
    assert [image.size for image in edit["image"]] == [(64, 32), (32, 64)]
    single = wrapper.build_generation_kwargs(**inputs, init_image=references[0])
    assert single["image"] is references[0]
    text = wrapper.build_generation_kwargs(**inputs, init_image=None)
    assert set(text) == {"prompt", "width", "height", "generator"}
    assert edit == {**text, "image": references}
    assert single == {**text, "image": references[0]}
    with pytest.raises(ValueError, match="1:4"):
        wrapper.build_generation_kwargs(**inputs, init_image=Image.new("RGB", (4096, 32)))


async def test_remote_precision_selects_older_int6_despite_int8_metadata() -> None:
    model = Model.from_dict(
        {
            "id": 3045867,
            "name": "MiniMax H3 Image",
            "type": "Checkpoint",
            "modelVersions": [
                {
                    "id": version,
                    "name": precision,
                    "baseModel": "MiniMax H3 Image",
                    "files": [
                        {
                            "id": version,
                            "name": f"MiniMax-H3-Image-{precision}.safetensors",
                            "metadata": {"format": "SafeTensor", "fp": "int8"},
                            "downloadUrl": f"https://example.org/{version}",
                        }
                    ],
                }
                for version, precision in [(2, "int8"), (1, "int6")]
            ],
        }
    )
    client = AsyncMock()
    client.get_model.return_value = model
    client.download_model_version.side_effect = CivitaiError("offline")
    with pytest.raises(CivitaiError, match="offline"):
        await CivitaiCheckpointPipeline().load_async(
            {"civitai_model_id": model.id, "precision": "int6"}, client
        )
    selected = model.versions[1]
    client.download_model_version.assert_awaited_once_with(selected, model_file=selected.files[0])


@pytest.fixture
def image_repo(tmp_path: Path, cpu: None) -> Path:  # noqa: F811
    """Save a tiny, separate image VAE with the published compression ratio."""
    AutoencoderKLMiniMaxH3Image(
        block_out_channels=(8, 8, 8, 8, 8),
        layers_per_block=1,
        spatial_downsample_factors=(2, 2, 2, 2, 1),
        temporal_downsample_factors=(1, 1, 1, 1, 1),
        norm_num_groups=4,
        decoder_num_layers=1,
        decoder_num_attention_heads=1,
        decoder_attention_head_dim=32,
    ).save_pretrained(tmp_path / "vae_diffusers")
    return tmp_path


@torch.no_grad()
def test_image_codec_round_trip_keeps_float32_with_half_precision_denoiser(
    image_repo: Path,
) -> None:
    """A video codec or a different VAE subfolder cannot decode the image latents."""
    policy = DevicePolicy(device="cpu", dtype=torch.float16)
    codec = load_h3_image_components(str(image_repo), policy, {})["vae"]
    pixels = torch.randn(1, 3, 32, 64)
    latent = codec.encode(pixels).latent_dist.mode()
    assert latent.shape == (1, 24, 2, 4)
    assert latent.dtype == torch.float32
    decoded = codec.decode(latent).sample
    assert decoded.shape == pixels.shape
    assert decoded.isfinite().all()


@pytest.mark.parametrize("kind", ["none", "int4", "gguf"])
def test_six_head_inference_and_reference_edit(image_repo: Path, kind: str) -> None:
    """Exercise the native layer-50 conditioning, step-specific heads and image codec."""
    if kind == "gguf":
        source, _ = write_encoder(image_repo, GGMLQuantizationType.Q4_K)
        config = {"text_encoder": source}
    else:
        save_h3_encoder(image_repo, layers=51)
        config = {"quantization": kind, "text_encoder_quantization": kind}
    processor = h3_processor()
    processor.tokenizer.save_pretrained(image_repo / "tokenizer")
    processor.save_pretrained(image_repo / "processor")
    MiniMaxH3ImageTransformer2DModel(
        num_attention_heads=2,
        attention_head_dim=16,
        hidden_size=32,
        num_layers=1,
        num_refiner_layers=1,
        ffn_dim=64,
        text_dim=256 if kind == "gguf" else 32,
        freq_dim=16,
        time_embed_hidden_dim=32,
        time_embed_dim=16,
        rope_freq_dim=2,
    ).save_pretrained(image_repo / "transformer_diffusers")
    MiniMaxH3Scheduler(shift_provided_sigmas=False, euler_update_form="velocity").save_pretrained(
        image_repo / "scheduler"
    )
    index: dict[str, Any] = {
        "_class_name": "MiniMaxH3ImageModularPipeline",
        "_blocks_class_name": "MiniMaxH3ImageBlocks",
        "reference_min_short_edge": 32,
        "vision_min_short_edge": 32,
    }
    for name, library, cls, subfolder in (
        ("text_encoder", "transformers", "Qwen3VLForConditionalGeneration", "text_encoder"),
        ("tokenizer", "transformers", "Qwen2TokenizerFast", "tokenizer"),
        ("processor", "transformers", "Qwen3VLProcessor", "processor"),
        ("vae", "diffusers", "AutoencoderKLMiniMaxH3Image", "vae_diffusers"),
        ("transformer", "diffusers", "MiniMaxH3ImageTransformer2DModel", "transformer_diffusers"),
        ("scheduler", "diffusers", "MiniMaxH3Scheduler", "scheduler"),
    ):
        index[name] = [
            library,
            cls,
            {
                "type_hint": [library, cls],
                "pretrained_model_name_or_path": str(image_repo),
                "subfolder": subfolder,
            },
        ]
    (image_repo / "modular_model_index.json").write_text(json.dumps(index))
    wrapper = MiniMaxH3ImagePipelineWrapper()
    wrapper.load({"repo": str(image_repo), **config})
    try:
        settings = {"width": 64, "height": 32, "seed": 3, "min_generation_area": 1024}
        text = wrapper.generate("aa", **settings)
        reference = io.BytesIO()
        Image.new("RGB", (32, 32), "blue").save(reference, format="PNG")
        edit = wrapper.generate("aa", reference_image=reference.getvalue(), **settings)
        assert (text.workflow, edit.workflow) == ("text2image", "image_conditioned")
        assert (text.steps, edit.steps) == (6, 6)
        assert text.image.size == edit.image.size == (64, 32)
        assert text.image.tobytes() != edit.image.tobytes()
    finally:
        wrapper.unload()
