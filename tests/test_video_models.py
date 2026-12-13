"""Offline tests of native video conditioning, scheduling and small local checkpoints."""

import asyncio
import io
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import av
import pytest
import torch
from diffusers import (
    AutoencoderKLWan,
    MiniMaxH3Blocks,
    MiniMaxH3Transformer3DModel,
    UniPCMultistepScheduler,
    WanPipeline,
    WanTransformer3DModel,
)
from PIL import Image
from transformers import (
    Qwen3VLConfig,
    Qwen3VLForConditionalGeneration,
    T5Tokenizer,
    UMT5Config,
    UMT5EncoderModel,
)

from oneiro.config import Config
from oneiro.pipelines import PipelineManager
from oneiro.pipelines.quantization import load_text_encoder, load_transformer
from oneiro.pipelines.video import VideoRequest
from oneiro.pipelines.video_models import (
    _dimensions,
    _num_frames,
    decode_video_images,
    validate_video_request,
    video_partition,
)
from oneiro.queue import GenerationQueue
from tests.test_pipelines_moss import components as moss_components  # noqa: F401


def _png(color: str = "red", size: tuple[int, int] = (32, 32)) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGBA", size, color).save(buffer, format="PNG")
    return buffer.getvalue()


@pytest.fixture
def cpu(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Keep local inference deterministic and independent of the test host's accelerator."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            yield
    finally:
        torch.set_num_threads(threads)


@pytest.mark.parametrize(
    ("family", "kwargs", "error"),
    [
        ("wan", {"last_image": b""}, "first image"),
        ("wan", {"references": (b"",)}, "first image"),
        ("wan", {"video_references": (b"",)}, "first image"),
        ("wan", {"duration": 4}, "5 to 15"),
        ("minimax-h3", {"duration": 16}, "5 to 15"),
        ("minimax-h3", {"duration": 6.5}, "whole seconds"),
        ("minimax-h3", {"aspect_ratio": "4:3"}, "aspect ratio"),
        ("minimax-h3", {"last_image": b"", "references": (b"",)}, "combined"),
        ("minimax-h3", {"image": b"", "video_references": (b"",)}, "combined"),
        ("minimax-h3", {"references": (b"",) * 10}, "9 images"),
        ("minimax-h3", {"video_references": (b"",) * 4}, "3 videos"),
        ("minimax-h3", {"audio_references": (b"",)}, "requires an image or video"),
        (
            "minimax-h3",
            {"references": (b"",) * 9, "video_references": (b"",) * 3, "audio_references": (b"",)},
            "12 total",
        ),
    ],
)
def test_incompatible_inputs_rejected_before_decode(
    family: str, kwargs: dict[str, Any], error: str
) -> None:
    with pytest.raises(ValueError, match=error):
        validate_video_request({"type": family}, VideoRequest("motion", family, **kwargs))


@pytest.mark.parametrize(
    ("config", "error"),
    [
        ({"type": "wan", "height": 540}, "multiples of 32"),
        ({"type": "wan", "width": 0}, "positive"),
        ({"type": "minimax-h3", "steps": 1}, "at least 2"),
        ({"type": "minimax-h3", "quantization": "unknown"}, "quantization"),
        ({"type": "wan", "text_encoder_quantization": "unknown"}, "text_encoder_quantization"),
        ({"type": "wan", "transformer_ref": "ref.gguf"}, "transformer_ref"),
        ({"type": "wan", "text_encoder": "encoder-Q4_K_M.gguf"}, "MiniMax-H3"),
        ({"type": "minimax-h3", "mmproj": "vision.gguf"}, "text_encoder"),
        ({"type": "minimax-h3", "text_encoder": "encoder.gguf"}, "mmproj"),
        ({"type": "minimax-h3", "text_encoder": "encoder.pt"}, "text_encoder"),
        (
            {"type": "minimax-h3", "text_encoder": "encoder-Q5_K_M.gguf", "mmproj": "bad.pt"},
            "mmproj",
        ),
        (
            {
                "type": "minimax-h3",
                "text_encoder": "encoder-Q4_K_M.gguf",
                "text_encoder_quantization": "int8",
            },
            "text_encoder_quantization",
        ),
        ({"type": "wan", "transformer": "unsafe.pt"}, "safetensors"),
        (
            {"type": "minimax-h3", "transformer_ref": "ref.gguf", "quantization": "int4"},
            "single files",
        ),
    ],
)
def test_profile_cannot_silently_change_native_geometry_or_sampling(
    config: dict[str, Any], error: str
) -> None:
    with pytest.raises(ValueError, match=error):
        validate_video_request(config, VideoRequest("motion", "custom"))


@pytest.mark.parametrize("key", ["quantization", "text_encoder_quantization"])
def test_nf4_requires_non_group_placement(key: str) -> None:
    request = VideoRequest("motion", "custom")
    profile = {"type": "minimax-h3", key: "nf4"}
    with pytest.raises(ValueError, match=f"{key} .*group offload"):
        validate_video_request(profile, request)
    assert validate_video_request({**profile, "cpu_offload": False}, request) == "t2va"
    assert validate_video_request({"type": "wan", key: "nf4"}, request) == "text2video"


def test_reference_decode_rejects_invalid_or_unbounded_upscaling() -> None:
    with pytest.raises(ValueError, match="Invalid image"):
        decode_video_images(VideoRequest("motion", "h3", image=b"not an image"), "fl2va")
    with pytest.raises(ValueError, match="1:4"):
        decode_video_images(
            VideoRequest("motion", "h3", references=(_png(size=(81, 20)),)), "ref2va"
        )


@pytest.mark.parametrize("bad_frame", ["image", "last_image"])
async def test_h3_rejects_extreme_keyframes_before_model_switch(
    bad_frame: str, tmp_path: Path
) -> None:
    base = tmp_path / "config.toml"
    base.write_text('[video.models.custom]\ntype = "minimax-h3"\n')
    config = Config(base)
    config.load()
    manager = PipelineManager(config)
    frames = {"image": _png(), "last_image": _png()}
    frames[bad_frame] = _png(size=(1, 4096))
    with pytest.raises(ValueError, match="1:4"):
        await manager.generate_video(VideoRequest("motion", "custom", **frames))


def test_h3_keyframe_aspect_boundaries_and_wan_geometry() -> None:
    request = VideoRequest(
        "motion", "custom", image=_png(size=(16, 64)), last_image=_png(size=(64, 16))
    )
    frames = decode_video_images(request, "fl2va")
    assert frames["image"].size == (16, 64) and frames["last_image"].size == (64, 16)
    wan = VideoRequest("motion", "custom", image=_png(size=(16, 65)))
    assert decode_video_images(wan, "image2video")["image"].size == (16, 65)


@pytest.mark.parametrize(("first", "last"), [(True, False), (False, True), (True, True)])
def test_h3_keyframe_anchors_are_not_interchangeable(first: bool, last: bool) -> None:
    request = VideoRequest(
        "motion", "h3", image=_png() if first else None, last_image=_png("blue") if last else None
    )
    config = {"type": "minimax-h3", "width": 64, "height": 32}
    workflow = validate_video_request(config, request)
    assert workflow == "fl2va"
    text = validate_video_request(config, VideoRequest("motion", "h3"))
    assert video_partition(workflow) == video_partition(text)
    prepare = MiniMaxH3Blocks().get_workflow(workflow).sub_blocks["before_encode"].init_pipeline()
    width, height = _dimensions(config, "9:16")
    state = prepare(width=width, height=height, **decode_video_images(request, workflow))
    assert state.get("keyframe_anchors") == ("first",) * first + ("last",) * last
    assert all(frame.size == (32, 64) for frame in state.get("keyframes"))


@pytest.mark.parametrize(("duration", "expected"), [(5, 124), (10, 243), (15, 345)])
def test_h3_reference_order_and_frame_grid(duration: int, expected: int) -> None:
    request = VideoRequest(
        "<Picture 1> follows <Picture 2>",
        "h3",
        duration=duration,
        references=(_png(), _png("blue")),
    )
    config = {"type": "minimax-h3"}
    workflow = validate_video_request(config, request)
    assert video_partition(workflow) != video_partition("fl2va")
    prepare = MiniMaxH3Blocks().get_workflow(workflow).sub_blocks["before_encode"].init_pipeline()
    prepare.update_components(reference_image_short_edge=32)
    width, height = _dimensions(config, request.aspect_ratio)
    state = prepare(
        width=width,
        height=height,
        num_frames=_num_frames(request.duration, config["type"]),
        **decode_video_images(request, workflow),
    )
    assert state.get("num_frames") == expected
    assert (state.get("width"), state.get("height")) == (960, 544)
    assert [ref.image.getpixel((0, 0)) for ref in state.get("normalized_references")] == [
        (255, 0, 0),
        (0, 0, 255),
    ]


@pytest.mark.parametrize("kind", ["none", "int8"])
async def test_wan_text_and_first_frame_share_a_local_ti2v_checkpoint(
    tmp_path: Path,
    moss_components: Path,  # noqa: F811
    cpu: None,
    kind: str,
) -> None:
    """Run image → Wan text and keyframe → image through the real queue and CPU models."""
    repo = tmp_path / "wan"
    WanPipeline(
        tokenizer=T5Tokenizer(extra_ids=0),
        text_encoder=UMT5EncoderModel(
            UMT5Config(vocab_size=8, d_model=16, d_ff=32, d_kv=8, num_layers=1, num_heads=2)
        ),
        vae=AutoencoderKLWan(
            base_dim=4,
            z_dim=4,
            dim_mult=[1, 1, 1, 1],
            num_res_blocks=1,
            is_residual=True,
            in_channels=12,
            out_channels=12,
            patch_size=2,
            scale_factor_spatial=16,
            latents_mean=[0.0] * 4,
            latents_std=[1.0] * 4,
        ),
        transformer=WanTransformer3DModel(
            num_attention_heads=1,
            attention_head_dim=16,
            in_channels=4,
            out_channels=4,
            text_dim=16,
            freq_dim=16,
            ffn_dim=32,
            num_layers=1,
        ),
        scheduler=UniPCMultistepScheduler(
            use_flow_sigmas=True, flow_shift=5.0, prediction_type="flow_prediction"
        ),
        expand_timesteps=True,
    ).save_pretrained(repo)
    config = Config(tmp_path / "config.toml")
    config.base_path.write_text(
        f'[models.moss]\ntype = "moss"\nrepo = "{moss_components}"\n'
        f'[video.models.tiny]\ntype = "wan"\nrepo = "{repo}"\nwidth = 64\nheight = 32\nsteps = 2\n'
        f'quantization = "{kind}"\ntext_encoder_quantization = "{kind}"\n'
    )
    config.load()
    manager = PipelineManager(config)
    await manager.load_model("moss", scheduler="euler_a")
    sample = {"prompt": "aa", "width": 32, "height": 32, "seed": 7, "steps": 6}
    first = await manager.generate(**sample)
    text = VideoRequest("motion", "tiny", aspect_ratio="1:1", seed=0)
    image = VideoRequest("motion", "tiny", image=_png(), duration=15, seed=0)
    results: list[Any] = []

    async def completed(result: Any) -> None:
        results.append(result)

    queue = GenerationQueue()
    await queue.start(manager)
    try:
        for request in (text, image, sample):
            queue.add(user_id=1, request=request, callback=completed)
        await asyncio.wait_for(queue._queue.join(), timeout=30)
        for result in results:
            if isinstance(result, Exception):
                raise result
        text_result, image_result, restored = results
        assert restored.model_name == "moss"
        assert restored.image.tobytes() == first.image.tobytes()
    finally:
        await queue.stop()
        if manager.pipeline is not None:
            manager.pipeline.unload()
    assert text_result.workflow == "text2video"
    assert (text_result.width, text_result.height, text_result.num_frames) == (32, 32, 121)
    assert image_result.workflow == "image2video"
    assert image_result.seed == 0
    assert (image_result.width, image_result.height, image_result.num_frames) == (64, 32, 357)
    with av.open(io.BytesIO(image_result.data)) as output:
        assert output.streams.video[0].average_rate == 24
        assert output.streams.video[0].frames == 357
        assert not output.streams.audio


def test_int8_loaders_preserve_vision_and_audio_projections(tmp_path: Path, cpu: None) -> None:
    """Use the real CPU quantizers, not the full-size CUDA checkpoints."""
    MiniMaxH3Transformer3DModel(
        num_attention_heads=2,
        attention_head_dim=16,
        hidden_size=32,
        num_layers=1,
        num_refiner_layers=1,
        ffn_dim=64,
        text_dim=32,
        freq_dim=16,
        time_embed_hidden_dim=32,
        time_embed_dim=16,
        rope_freq_dim=2,
    ).save_pretrained(tmp_path / "transformer_ref")
    save_h3_encoder(tmp_path, layers=1)
    transformer = load_transformer(str(tmp_path), "transformer_ref", torch.bfloat16, "int8")
    encoder = load_text_encoder(str(tmp_path), torch.bfloat16, "int8")
    assert transformer.transformer_blocks[0].attn.to_q.weight.qdata.dtype == torch.int8
    assert encoder.model.language_model.layers[0].self_attn.q_proj.weight.qdata.dtype == torch.int8
    assert transformer.audio_proj_out.weight.dtype == torch.float32
    assert not hasattr(encoder.model.visual.blocks[0].attn.qkv.weight, "qdata")
    assert not any(p.requires_grad for p in transformer.parameters())
    assert not any(p.requires_grad for p in encoder.parameters())


def save_h3_encoder(tmp_path: Path, layers: int) -> None:
    """Write the shared Qwen3-VL conditioner at the depth required by the workflow."""
    Qwen3VLForConditionalGeneration(
        Qwen3VLConfig(
            image_token_id=2,
            video_token_id=3,
            vision_start_token_id=4,
            vision_end_token_id=5,
            vision_config={
                "depth": 1,
                "num_heads": 2,
                "hidden_size": 32,
                "intermediate_size": 64,
                "out_hidden_size": 32,
                "deepstack_visual_indexes": [],
            },
            text_config={
                "vocab_size": 32,
                "hidden_size": 32,
                "intermediate_size": 64,
                "head_dim": 16,
                "num_hidden_layers": layers,
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
            },
        )
    ).save_pretrained(tmp_path / "text_encoder")
