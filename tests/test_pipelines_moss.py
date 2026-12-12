"""Offline MOSS Image integration with tiny local components and real quantized files."""

import io
from collections.abc import Iterator
from functools import partial
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, patch

import gguf
import pytest
import torch
from diffusers import AutoencoderKLFlux2, FlowMatchEulerDiscreteScheduler
from PIL import Image
from transformers import Qwen2Tokenizer, Qwen3_5TextConfig, Qwen3_5TextModel

from oneiro.civitai import CivitaiError, ModelVersion
from oneiro.config import Config
from oneiro.device import DevicePolicy
from oneiro.pipelines import CivitaiCheckpointPipeline, MOSSPipelineWrapper, PipelineManager
from oneiro.pipelines.backports.moss import MOSSImageTransformer2DModel
from oneiro.pipelines.backports.moss.scheduler import MOSSAncestralScheduler
from oneiro.pipelines.moss_gguf import load_moss_gguf

TINY = {
    "num_layers": 1,
    "num_refiner_layers": 1,
    "num_attention_heads": 2,
    "attention_head_dim": 16,
    "ffn_dim": 64,
    "text_embed_dim": 32,
    "timestep_embed_dim": 32,
}


@pytest.fixture
def components(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """Save small real components, without a model index or any Hub Python code."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            tokenizer = Qwen2Tokenizer(vocab={"<|endoftext|>": 0, "a": 1, "b": 2})
            tokenizer.chat_template = "a{{ messages[0]['content'] }}"
            tokenizer.save_pretrained(tmp_path / "tokenizer")
            Qwen3_5TextModel(
                Qwen3_5TextConfig(
                    vocab_size=8,
                    hidden_size=32,
                    intermediate_size=64,
                    num_hidden_layers=2,
                    num_attention_heads=2,
                    num_key_value_heads=1,
                    head_dim=16,
                    linear_num_key_heads=1,
                    linear_num_value_heads=2,
                    linear_key_head_dim=16,
                    linear_value_head_dim=16,
                    layer_types=["linear_attention", "full_attention"],
                )
            ).save_pretrained(tmp_path / "text_encoder")
            AutoencoderKLFlux2(
                block_out_channels=(8, 8, 8, 8), layers_per_block=1, norm_num_groups=4
            ).save_pretrained(tmp_path / "vae")
            MOSSImageTransformer2DModel(**TINY).save_pretrained(tmp_path / "transformer")
            yield tmp_path
    finally:
        torch.set_num_threads(threads)


@pytest.mark.parametrize("checkpoint", [False, True], ids=["hosted", "checkpoint"])
@torch.no_grad()
def test_group_offload_restores_linear_attention_weights(
    components: Path, monkeypatch: pytest.MonkeyPatch, checkpoint: bool
) -> None:
    """Direct convolution weight reads must see the loaded weights on every prompt."""
    from diffusers.hooks import apply_group_offloading

    if checkpoint:
        monkeypatch.setattr(
            "oneiro.pipelines.moss_checkpoint.MOSSImageTransformer2DModel",
            partial(MOSSImageTransformer2DModel, **TINY),
        )
        wrapper = CivitaiCheckpointPipeline()
        wrapper.load(
            {
                "base_model": "MOSS Image",
                "component_repo": str(components),
                "checkpoint_path": str(next((components / "transformer").glob("*.safetensors"))),
            }
        )
    else:
        wrapper = MOSSPipelineWrapper()
        wrapper.load({"repo": str(components)})

    try:
        encoder = wrapper.pipe.text_encoder
        ids = torch.tensor([[1, 1, 2]])
        expected = encoder(ids, use_cache=False).last_hidden_state

        def cpu_group(module: torch.nn.Module, **kwargs: Any) -> None:
            # Disk offload evicts the actual weights even on a CPU-only test host.
            if module is encoder:
                kwargs["offload_to_disk_path"] = str(components / "offload")
            else:
                assert kwargs["offload_type"] == "leaf_level"
            kwargs.update(onload_device=torch.device("cpu"), use_stream=False)
            apply_group_offloading(module, **kwargs)

        monkeypatch.setattr(torch.accelerator, "current_accelerator", lambda: torch.device("cuda"))
        monkeypatch.setattr("diffusers.hooks.apply_group_offloading", cpu_group)
        DevicePolicy(device="cuda", dtype=torch.float32).apply_to_modular_pipeline(
            wrapper.pipe, wrapper.components_manager
        )
        for _ in range(2):
            # Poison the evicted storage so a missed onload cannot pass by allocator reuse.
            encoder.layers[0].linear_attn.conv1d.weight.fill_(float("nan"))
            actual = encoder(ids, use_cache=False).last_hidden_state
            torch.testing.assert_close(actual, expected)
    finally:
        wrapper.unload()


def test_moss_guidance_and_denoising(components: Path) -> None:
    """CFG 1 skips negative encoding; an override uses both prompts and stays request-local."""
    wrapper = MOSSPipelineWrapper()
    wrapper.load({"repo": str(components)})
    try:
        sample = {"width": 32, "height": 48, "seed": 7}
        result = wrapper.generate("aa", negative_prompt="aa", **sample)
        assert (result.width, result.height, result.steps, result.guidance_scale) == (32, 48, 7, 1)
        assert isinstance(wrapper.pipe.scheduler, FlowMatchEulerDiscreteScheduler)
        assert len(wrapper.pipe.scheduler.timesteps) == 7
        guided = wrapper.generate("aa", negative_prompt="bb", guidance_scale=2.5, **sample)
        assert guided.image.tobytes() != result.image.tobytes()
        again = wrapper.generate("aa", negative_prompt="bb", **sample)
        assert again.image.tobytes() == result.image.tobytes()
        image = io.BytesIO()
        Image.new("RGB", (32, 48), "red").save(image, format="PNG")
        edited = wrapper.generate("aa", init_image=image.getvalue(), strength=0.4, **sample)
        assert edited.workflow == "image2image"
        assert edited.image.size == (32, 48)
        assert edited.image.tobytes() != result.image.tobytes()
    finally:
        wrapper.unload()


def test_ancestral_simple_schedule_and_partial_step() -> None:
    """The Simple grid is shifted once; img2img starts at the selected noise level."""
    scheduler = MOSSAncestralScheduler(shift=5.0)
    scheduler.set_timesteps(6)
    grid = torch.tensor([1000, 834, 667, 500, 334, 167, 0]) / 1000
    expected = 5 * grid / (1 + 4 * grid)
    torch.testing.assert_close(scheduler.sigmas, expected)
    torch.testing.assert_close(scheduler.timesteps, expected[:-1] * 1000)

    scheduler.set_begin_index(4)
    generator = torch.Generator().manual_seed(9)
    sample = torch.tensor([0.3, -0.5])
    velocity = torch.tensor([-0.2, 0.4])
    clean = sample - expected[4] * velocity
    down = expected[5] ** 2 / expected[4]
    retained = down / expected[4]
    scale = (1 - expected[5]) / (1 - down)
    noise = torch.randn(2, generator=torch.Generator().manual_seed(9))
    target = scale * (retained * sample + (1 - retained) * clean)
    target += noise * (expected[5] ** 2 - (down * scale) ** 2).sqrt()
    result = scheduler.step(velocity, scheduler.timesteps[4], sample, generator=generator)
    torch.testing.assert_close(result.prev_sample, target)
    final = scheduler.step(velocity, scheduler.timesteps[5], target, generator=generator)
    torch.testing.assert_close(final.prev_sample, target - expected[5] * velocity)


async def test_hosted_sampler_overrides(components: Path) -> None:
    """Model choices persist, dream overrides don't, and seeded ancestral noise repeats."""
    config = Config(components / "config.toml")
    config.base_path.write_text(f'[models.moss]\ntype = "moss"\nrepo = "{components}"\n')
    config.load()
    manager = PipelineManager(config)
    await manager.load_model("moss", scheduler="euler_a")
    try:
        sample = {"width": 32, "height": 32, "seed": 7, "steps": 6}
        first = await manager.generate("aa", **sample)
        euler = await manager.generate("aa", scheduler="euler", **sample)
        again = await manager.generate("aa", **sample)
        assert first.image.tobytes() != euler.image.tobytes()
        assert first.image.tobytes() == again.image.tobytes()
        await manager.load_model("moss", scheduler="euler")
        restored = await manager.generate("aa", **sample)
        assert restored.image.tobytes() == euler.image.tobytes()
        override = await manager.generate("aa", scheduler="euler_a", **sample)
        assert override.image.tobytes() == first.image.tobytes()
    finally:
        manager.pipeline.unload()


def test_checkpoint_preflight_rejects_unsupported_controls() -> None:
    """MOSS cannot use an SDXL sampler or silently round the generated size."""
    wrapper = CivitaiCheckpointPipeline()
    wrapper.validate_config({"base_model": "MOSS Image", "scheduler": "euler"})
    with pytest.raises(ValueError, match="not compatible"):
        wrapper.validate_request(scheduler="heun")
    with pytest.raises(ValueError, match="divisible by 16"):
        wrapper.validate_request(width=1032)
    with pytest.raises(ValueError, match="reference|image_conditioned"):
        wrapper.validate_request(has_reference=True)


@pytest.mark.parametrize("base_model", ["MOSS Image", "MOSS-Image"])
async def test_remote_precision_selection(base_model: str) -> None:
    """A configured FP8 request must not download a primary BF16 file instead."""
    client = AsyncMock()
    version = ModelVersion.from_dict(
        {
            "id": 9,
            "name": "MOSS",
            "baseModel": base_model,
            "files": [
                {"id": 1, "name": "sft-bf16.safetensors", "downloadUrl": "a", "primary": True},
                {"id": 2, "name": "sft-fp8.safetensors", "downloadUrl": "b"},
            ],
        }
    )
    client.get_model_version.return_value = version
    profile = {"civitai_model_id": 1, "civitai_version_id": 9}
    with pytest.raises(CivitaiError, match="int8"):
        await CivitaiCheckpointPipeline().load_async({**profile, "precision": "int8"}, client)
    client.download_model_version.assert_not_awaited()
    wrapper = CivitaiCheckpointPipeline()
    with patch.object(wrapper, "load"):
        await wrapper.load_async({**profile, "precision": "fp8"}, client)
    client.download_model_version.assert_awaited_once_with(version, model_file=version.files[1])


@pytest.fixture
def fused_gguf(components: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, torch.Tensor]:
    """Write a tiny MOSS checkpoint with a real packed Q8_0 projection."""
    path = components / "moss.gguf"
    writer = gguf.GGUFWriter(path, "moss_image")
    state = MOSSImageTransformer2DModel(**TINY).state_dict()
    qkv = torch.cat([state.pop(f"transformer_blocks.0.attn.to_{key}.weight") for key in "qkv"])
    kind = gguf.GGMLQuantizationType.Q8_0
    packed = gguf.quantize(qkv.numpy(), kind)
    writer.add_tensor("model.diffusion_model.layers.0.proj.qkv.weight", packed, raw_dtype=kind)
    for name, value in state.items():
        writer.add_tensor(name, value.numpy())
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    monkeypatch.setattr(
        "oneiro.pipelines.moss_gguf.MOSSImageTransformer2DModel",
        partial(MOSSImageTransformer2DModel, **TINY),
    )
    return path, torch.from_numpy(gguf.dequantize(packed, kind))


def test_fused_gguf_checkpoint(components: Path, fused_gguf: tuple[Path, torch.Tensor]) -> None:
    """Split a prefixed, fused Q8_0 projection without losing its quantization scales."""
    from diffusers.quantizers.gguf.utils import GGUFLinear

    path, expected = fused_gguf
    model = load_moss_gguf(path, torch.float32)
    attn = model.transformer_blocks[0].attn
    assert isinstance(attn.to_q, GGUFLinear)
    output = torch.cat([layer(torch.eye(32)).T for layer in (attn.to_q, attn.to_k, attn.to_v)])
    # Diffusers multiplies Q8_0 scales in FP16, whereas gguf's reference uses FP32.
    torch.testing.assert_close(output, expected, rtol=torch.finfo(torch.float16).eps / 2, atol=0)
    wrapper = CivitaiCheckpointPipeline()
    wrapper.load(
        {
            "base_model": "MOSS Image",
            "component_repo": str(components),
            "checkpoint_path": str(path),
            "scheduler": "euler_a",
        }
    )
    try:
        result = wrapper.generate("ab", width=32, height=32, seed=7, scheduler="euler")
        assert (result.steps, result.guidance_scale) == (7, 1.0)
        assert isinstance(wrapper.pipe.scheduler, FlowMatchEulerDiscreteScheduler)
        assert result.image.getbbox() == (0, 0, 32, 32)
        ancestral = wrapper.generate("ab", width=32, height=32, seed=7)
        assert ancestral.image.tobytes() != result.image.tobytes()
        assert wrapper.pipe.scheduler.sigmas[-2].item() == pytest.approx(
            5 * 0.143 / (1 + 4 * 0.143)
        )
    finally:
        wrapper.unload()


@pytest.mark.parametrize("source", ["hosted", "local", "civitai"])
async def test_gguf_sequential_offload(
    components: Path, fused_gguf: tuple[Path, torch.Tensor], source: str
) -> None:
    """Repeated meta round trips must preserve the packed projection and seeded output."""
    from accelerate import cpu_offload

    path, expected = fused_gguf
    if source == "hosted":
        wrapper = MOSSPipelineWrapper()
        wrapper.load({"repo": str(components), "transformer": str(path)})
    else:
        wrapper = CivitaiCheckpointPipeline()
        profile = {"component_repo": str(components), "base_model": "MOSS Image"}
        if source == "local":
            wrapper.load({**profile, "checkpoint_path": str(path)})
        else:
            client = AsyncMock()
            client.get_model_version.return_value = ModelVersion.from_dict(
                {
                    "id": 9,
                    "name": "MOSS",
                    "baseModel": "MOSS Image",
                    "files": [{"id": 1, "name": path.name, "downloadUrl": "a"}],
                }
            )
            client.download_model_version.return_value = path
            await wrapper.load_async(
                {**profile, "civitai_model_id": 1, "civitai_version_id": 9, "precision": "gguf"},
                client,
            )
    try:
        sample = {"width": 32, "height": 32, "seed": 7, "steps": 2}
        baseline = wrapper.generate("ab", **sample).image.tobytes()
        transformer = wrapper.pipe.transformer
        cpu_offload(transformer, execution_device=torch.device("cpu"))
        projection = transformer.transformer_blocks[0].attn.to_q
        for _ in range(2):
            assert projection.weight.is_meta
            assert projection.weight.quant_type == gguf.GGMLQuantizationType.Q8_0
            assert projection.weight.quant_shape == expected.chunk(3)[0].shape
            assert wrapper.generate("ab", **sample).image.tobytes() == baseline
    finally:
        wrapper.unload()
