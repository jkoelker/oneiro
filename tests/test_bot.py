"""Tests for bot helper functions."""

import asyncio
import io
import json
import socket
import struct
import threading
import zlib
from collections.abc import Callable, Iterator
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import discord
import httpx
import pytest
import respx
import torch
from discord.state import ConnectionState
from discord.webhook.async_ import handle_message_parameters
from PIL import Image
from pillow_heif import from_pillow

from oneiro.civitai import CivitaiClient, CivitaiError, ModelVersion
from oneiro.config import Config
from oneiro.discord.commands import (
    get_generation_defaults,
    krea2_component_repo,
    register_commands,
    slugify,
)
from oneiro.discord.handlers import (
    DreamContext,
    create_dream_callbacks,
    format_exception_response,
    handle_reaction_delete,
)
from oneiro.lora_detector import AutoLoraDetector
from oneiro.pipelines import GenerationResult, LoraConfig, LoraSource, PipelineManager
from oneiro.pipelines.base import MAX_INPUT_IMAGE_BYTES
from oneiro.pipelines.civitai_checkpoint import CivitaiCheckpointPipeline
from oneiro.pipelines.krea2_checkpoint import get_krea2_checkpoint_precision
from oneiro.pipelines.video import VideoRequest
from oneiro.queue import GenerationQueue, QueueStatus
from oneiro.services.generation import (
    MAX_LORA_WEIGHT,
    MIN_LORA_WEIGHT,
    LoraResolutionResult,
    parse_lora_param,
    validate_lora_weight,
)


@pytest.fixture(autouse=True)
def offline_commands(monkeypatch: pytest.MonkeyPatch) -> None:
    """Forbid live Discord, CivitAI, or model-source connections in command tests."""

    def disallow_connection(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("Network access is forbidden in the command gate")

    monkeypatch.setattr(socket.socket, "connect", disallow_connection)
    monkeypatch.delenv("CIVITAI_API_KEY", raising=False)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")


def _register_test_commands() -> dict[str, Any]:
    commands = {}
    bot = MagicMock()

    def slash_command(**kwargs: Any) -> Callable[[Any], Any]:
        def register(command: Any) -> Any:
            commands[kwargs["name"]] = command
            return command

        return register

    bot.slash_command.side_effect = slash_command
    register_commands(bot)
    return commands


async def _dream_context(base_model: str = "Krea 2", **recipe: Any) -> Any:
    """Use real metadata-only workflow declarations; never load weights or Discord."""
    profile = {"type": "civitai", "checkpoint_path": "unused", "base_model": base_model, **recipe}
    pipeline = CivitaiCheckpointPipeline()
    profile = await pipeline.resolve_config(profile, None)
    config = MagicMock()
    config.get.side_effect = lambda *keys, default=None: (
        profile if keys == ("models", "submitted-model") else {}
    )
    manager = PipelineManager(config)
    manager.pipeline = pipeline
    manager.current_model = "submitted-model"
    queue = GenerationQueue()
    queue.add = MagicMock(wraps=queue.add)
    message = MagicMock()
    message.add_reaction = AsyncMock()
    message.edit = AsyncMock()
    ctx = MagicMock()
    ctx.defer = AsyncMock()
    ctx.followup.send = AsyncMock(return_value=message)
    ctx.channel.send = AsyncMock()
    ctx.interaction.created_at = discord.utils.utcnow()
    ctx.app_permissions = discord.Permissions.all()
    ctx.bot.pipeline_manager = manager
    ctx.bot.config = config
    ctx.bot.generation_queue = queue
    ctx.bot.content_filter = None
    ctx.bot.civitai_client = None
    ctx.bot.lora_detector = None
    return ctx


def _attachment(contents: bytes = b"image", **metadata: Any) -> Any:
    """Represent only Discord's external attachment boundary."""
    attachment = SimpleNamespace(size=len(contents), filename="image.png", content_type="image/png")
    for key, value in metadata.items():
        setattr(attachment, key, value)
    attachment.read = AsyncMock(return_value=contents)
    return attachment


def _image_bytes(format: str = "PNG", *, image: Image.Image | None = None, **options: Any) -> bytes:
    """Encode a bounded local upload fixture."""
    buffer = io.BytesIO()
    image = image if image is not None else Image.new("RGB", (8, 8), "blue")
    if format == "HEIF":
        # Direct encoding must not register the Pillow opener for the application.
        from_pillow(image).save(buffer, quality=100, **options)
    else:
        image.save(buffer, format=format, **options)
    return buffer.getvalue()


def _walk_components(components: list[dict[str, Any]]) -> Iterator[dict[str, Any]]:
    """Inspect nested Discord components without depending on card item ordering."""
    for component in components:
        yield component
        yield from _walk_components(component.get("components", []))
        if "accessory" in component:
            yield component["accessory"]


def _model_context(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    """Keep actual native schedulers and manager ownership; replace only model assets."""
    from tests.test_civitai_checkpoint import checkpoint_wrapper

    pipeline, profile, components = checkpoint_wrapper(tmp_path, monkeypatch)
    pipeline.load(profile)
    profiles = {name: {"type": "civitai", **profile} for name in ("pony", "new", "third")}
    config = MagicMock(data={"models": profiles}, state_path=None)
    config.get.side_effect = lambda *keys, default=None: (
        profiles[keys[1]] if len(keys) == 2 and keys[0] == "models" else default
    )
    manager = PipelineManager(config)
    manager.pipeline, manager.current_model = pipeline, "pony"

    def load(owner: CivitaiCheckpointPipeline, *args: Any) -> None:
        owner.initialize_pipeline(profile["component_repo"], owner.blocks, components)

    monkeypatch.setattr(CivitaiCheckpointPipeline, "load", load)
    monkeypatch.setattr(
        "oneiro.pipelines.civitai_checkpoint.get_weighted_text_embeddings_sdxl",
        lambda *args, **kwargs: (torch.ones(1),) * 4,
    )
    ctx = MagicMock()
    ctx.bot.pipeline_manager, ctx.bot.config = manager, config
    ctx.defer, ctx.respond = AsyncMock(), AsyncMock()
    ctx.followup.send = AsyncMock(return_value=MagicMock(edit=AsyncMock()))
    return ctx


@pytest.mark.parametrize("fail_assets", [False, True], ids=["successful-assets", "failing-assets"])
async def test_model_hosted_scheduler_rejects_before_switch_assets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fail_assets: bool
) -> None:
    """The registered command must preserve a usable model even if target assets would fail."""
    from diffusers import ModularPipeline
    from diffusers.modular_pipelines.modular_pipeline_utils import ComponentSpec

    from oneiro.pipelines.qwen import QwenPipelineWrapper
    from tests.test_pipelines_modular import capture_generation, load_hosted

    ctx = _model_context(tmp_path, monkeypatch)
    manager = ctx.bot.pipeline_manager
    old = manager.pipeline
    calls = capture_generation(old, monkeypatch)
    profile = {"type": "qwen", "cpu_offload": False}
    ctx.bot.config.data["models"]["qwen"] = profile
    # Install only source/component asset doubles; keep the actual Qwen loader and scheduler.
    prepared, records = load_hosted(QwenPipelineWrapper, monkeypatch, profile)
    prepared.unload()
    records["spec_loads"].clear()
    component_load = ComponentSpec.load

    def load(spec: ComponentSpec, **kwargs: Any) -> Any:
        if fail_assets:
            records["spec_loads"].append(spec.name)
            raise OSError("deliberate asset failure")
        return component_load(spec, **kwargs)

    monkeypatch.setattr(ComponentSpec, "load", load)
    scheduler = old.pipe.scheduler
    source = MagicMock(wraps=ModularPipeline._load_pipeline_config.__func__)
    try:
        with (
            patch.object(old, "unload", wraps=old.unload) as unload,
            patch.object(old.pipe, "update_components", wraps=old.pipe.update_components) as update,
            patch.object(
                ModularPipeline,
                "_load_pipeline_config",
                new=classmethod(source),
            ),
            patch("oneiro.pipelines.resolve_lora_path") as lora,
            patch("oneiro.pipelines.resolve_embedding_path") as embedding,
        ):
            await _register_test_commands()["model"](ctx, "qwen", scheduler="euler")
            messages = [str(call) for call in ctx.followup.send.await_args_list]
            assert any("Scheduler override is not supported" in text for text in messages), messages
            unload.assert_not_called()
            source.assert_not_called()
            update.assert_not_called()
            lora.assert_not_awaited()
            embedding.assert_not_awaited()
            assert records["spec_loads"] == []
            assert manager.pipeline is old and manager.current_model == "pony"
            assert old.pipe.scheduler is scheduler
        assert (await manager.generate("still usable")).model_name == "pony"
        assert len(calls) == 1
        ctx.defer.assert_awaited_once()
        ctx.bot.config.set.assert_not_called()
    finally:
        if manager.pipeline:
            manager.pipeline.unload()
        if old.pipe:
            old.unload()


@pytest.mark.parametrize("target", ["pony", "new"], ids=["already-active", "post-load"])
@pytest.mark.parametrize("cancel_generation", [False, True])
async def test_model_scheduler_waits_for_owned_inference(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, target: str, cancel_generation: bool
) -> None:
    """Both real command branches must wait for inference and its scheduler restoration."""
    from diffusers import EulerDiscreteScheduler

    ctx = _model_context(tmp_path, monkeypatch)
    manager = ctx.bot.pipeline_manager
    old = manager.pipeline
    profile = old.pipe.scheduler
    started, release = threading.Event(), threading.Event()

    def inference(values: dict[str, Any], is_img2img: bool) -> dict[str, Any]:
        started.set()
        assert release.wait(10)
        return {"images": [Image.new("RGB", (32, 32))]}

    monkeypatch.setattr(old, "run_inference", inference)
    generation = asyncio.create_task(manager.generate("positive", scheduler="ddim"))
    command = None
    try:
        assert await asyncio.to_thread(started.wait, 10)
        owned_scheduler = old.pipe.scheduler
        if cancel_generation:
            generation.cancel()
            await asyncio.sleep(0)
            generation.cancel()
        command = asyncio.create_task(
            _register_test_commands()["model"](ctx, target, scheduler="euler")
        )
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        assert manager._lock.locked() and not command.done()
        assert old.pipe.scheduler is owned_scheduler
        release.set()
        if cancel_generation:
            with pytest.raises(asyncio.CancelledError):
                await generation
        else:
            await generation
        await command
        assert manager.current_model == target
        assert isinstance(manager.pipeline.pipe.scheduler, EulerDiscreteScheduler)
        if target == "pony":
            assert manager.pipeline.pipe.scheduler is not profile
        ctx.defer.assert_awaited_once()
    finally:
        release.set()
        await asyncio.gather(
            *[task for task in (generation, command) if task], return_exceptions=True
        )
        if manager.pipeline:
            manager.pipeline.unload()


@pytest.mark.parametrize("target", ["pony", "new"], ids=["already-active", "post-load"])
async def test_cancelled_model_scheduler_drains_worker_before_switch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, target: str
) -> None:
    """Repeated command cancellation cannot release ownership while scheduler setup is running."""
    ctx = _model_context(tmp_path, monkeypatch)
    manager = ctx.bot.pipeline_manager
    started, release = threading.Event(), threading.Event()
    original = CivitaiCheckpointPipeline.configure_scheduler
    loop_thread = threading.get_ident()

    def configure(owner: CivitaiCheckpointPipeline, name: str | None) -> None:
        original(owner, name)
        if name == "euler":
            started.set()
            if threading.get_ident() != loop_thread:
                assert release.wait(10)

    monkeypatch.setattr(CivitaiCheckpointPipeline, "configure_scheduler", configure)
    command = asyncio.create_task(
        _register_test_commands()["model"](ctx, target, scheduler="euler")
    )
    switch = None
    try:
        assert await asyncio.to_thread(started.wait, 10)
        command.cancel()
        await asyncio.sleep(0)
        command.cancel()
        switch = asyncio.create_task(manager.load_model("third"))
        await asyncio.sleep(0)
        assert manager._lock.locked() and not command.done() and not switch.done()
        assert manager.current_model == target
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await command
        await switch
        assert manager.current_model == "third"
    finally:
        release.set()
        await asyncio.gather(*[task for task in (command, switch) if task], return_exceptions=True)
        if manager.pipeline:
            manager.pipeline.unload()


async def test_model_post_load_scheduler_cannot_mutate_a_competing_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Interleaving after load returns must never install the requested scheduler on another model."""
    from diffusers import EulerDiscreteScheduler

    ctx = _model_context(tmp_path, monkeypatch)
    manager = ctx.bot.pipeline_manager
    original = manager.load_model
    loaded, release = asyncio.Event(), asyncio.Event()
    targets = []

    async def load(name: str, **kwargs: Any) -> None:
        await original(name, **kwargs)
        if name == "new":
            targets.append(manager.pipeline.pipe.scheduler)
            loaded.set()
            await release.wait()

    monkeypatch.setattr(manager, "load_model", load)
    command = asyncio.create_task(_register_test_commands()["model"](ctx, "new", scheduler="euler"))
    try:
        await asyncio.wait_for(loaded.wait(), 10)
        await manager.load_model("third")
        competing = manager.pipeline.pipe.scheduler
        release.set()
        await command
        assert manager.current_model == "third"
        assert manager.pipeline.pipe.scheduler is competing
        assert isinstance(targets[0], EulerDiscreteScheduler)
    finally:
        release.set()
        await asyncio.gather(command, return_exceptions=True)
        if manager.pipeline:
            manager.pipeline.unload()


async def test_model_active_branch_reloads_its_target_after_queued_switch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A command queued behind another switch must bind its override to its named model."""
    from diffusers import EulerDiscreteScheduler

    ctx = _model_context(tmp_path, monkeypatch)
    manager = ctx.bot.pipeline_manager
    started, release = threading.Event(), threading.Event()

    def inference(values: dict[str, Any], is_img2img: bool) -> dict[str, Any]:
        started.set()
        assert release.wait(10)
        return {"images": [Image.new("RGB", (32, 32))]}

    monkeypatch.setattr(manager.pipeline, "run_inference", inference)
    generation = asyncio.create_task(manager.generate("positive"))
    switch = command = None
    try:
        assert await asyncio.to_thread(started.wait, 10)
        switch = asyncio.create_task(manager.load_model("third"))
        await asyncio.sleep(0)
        command = asyncio.create_task(
            _register_test_commands()["model"](ctx, "pony", scheduler="euler")
        )
        await asyncio.sleep(0)
        assert manager.current_model == "pony" and not command.done()
        release.set()
        await generation
        await switch
        await command
        assert manager.current_model == "pony"
        assert isinstance(manager.pipeline.pipe.scheduler, EulerDiscreteScheduler)
    finally:
        release.set()
        await asyncio.gather(
            *[task for task in (generation, switch, command) if task], return_exceptions=True
        )
        if manager.pipeline:
            manager.pipeline.unload()


@pytest.mark.parametrize(
    ("base_model", "inputs"),
    [
        ("Flux.2", {"mask": True, "image": True}),
        ("SD 3.5", {"reference_image": True}),
        ("SDXL 1.0", {"reference_image": True}),
        ("Krea 2", {"mask": True}),
        ("Krea 2", {"image": True, "reference_image": True}),
        ("Krea 2", {"image": True, "mask": True, "reference_image": True}),
        ("Krea 2", {"reference_image": True, "strength": 0.75}),
        ("Flux.2", {"image": True, "strength": 0.75}),
        ("Flux.2 Klein 4B", {"reference_image": True, "strength": 0.0}),
        ("Krea 2", {"strength": 0.75}),
        *[("Krea 2", {"image": True, "strength": value}) for value in (-0.1, 1.1, float("nan"))],
    ],
)
async def test_dream_rejects_unsupported_inputs_before_io(
    base_model: str, inputs: dict[str, Any]
) -> None:
    """Capability and mixed-input failures cannot download, resolve resources, or queue."""
    commands = _register_test_commands()
    ctx = await _dream_context(base_model)
    attachments = {key: _attachment() for key in inputs if key != "strength"}
    params = {**inputs, **attachments}
    with patch("oneiro.discord.commands.resolve_loras", new_callable=AsyncMock) as resolve:
        await commands["dream"](ctx, "prompt", **params)
    ctx.defer.assert_awaited_once()
    for attachment in attachments.values():
        attachment.read.assert_not_awaited()
    resolve.assert_not_awaited()
    ctx.bot.generation_queue.add.assert_not_called()
    failure = ctx.followup.send.await_args
    assert failure.kwargs == {"ephemeral": True}
    assert "❌" in failure.args[0]
    assert "Traceback" not in failure.args[0]


@pytest.mark.parametrize(
    "settings,overrides,user,expected",
    [
        ({"steps": 17, "guidance_scale": 6.0}, {}, {}, (17, 6.0)),
        (
            {"steps": 17, "guidance_scale": 6.0},
            {"steps": 21, "guidance_scale": 2.5},
            {},
            (21, 2.5),
        ),
        (
            {"steps": 17, "guidance_scale": 6.0},
            {"steps": 21, "guidance_scale": 2.5},
            {"steps": 11, "guidance_scale": 0.0},
            (11, 0.0),
        ),
        ({"steps": 17, "guidance_scale": 6.0}, {"guidance_scale": 0.0}, {}, (17, 0.0)),
        ({"steps": 17, "guidance_scale": 6.0, "true_cfg_scale": 1.3}, {}, {}, (17, 1.3)),
        (
            {"steps": 17, "guidance_scale": 6.0, "true_cfg_scale": 1.3},
            {"guidance_scale": 2.5},
            {},
            (17, 2.5),
        ),
        (
            {"steps": 17, "guidance_scale": 6.0, "true_cfg_scale": 1.3},
            {"guidance_scale": 2.5},
            {"guidance_scale": 0.0},
            (17, 0.0),
        ),
    ],
)
async def test_dream_parameter_precedence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    settings: dict[str, Any],
    overrides: dict[str, Any],
    user: dict[str, Any],
    expected: tuple[int, float],
) -> None:
    """Actual execution resolves user > persistent override > model/Qwen defaults."""
    ctx = await _dream_context("Qwen")
    base = tmp_path / "config.toml"
    base.write_text(
        '[models.submitted-model]\ntype = "civitai"\nbase_model = "Qwen"\n'
        + "\n".join(f"{key} = {value}" for key, value in settings.items())
    )
    config = Config(base, state_path=tmp_path / "state.json")
    config.load()
    for key, value in overrides.items():
        config.set("model_overrides", "submitted-model", key, value=value)
    ctx.bot.config = ctx.bot.pipeline_manager.config = config
    from oneiro.pipelines.qwen import QwenPipelineWrapper
    from tests.test_pipelines_modular import capture_generation, load_hosted

    ctx.bot.pipeline_manager.pipeline, _ = load_hosted(QwenPipelineWrapper, monkeypatch)
    capture_generation(ctx.bot.pipeline_manager.pipeline, monkeypatch)

    await _register_test_commands()["dream"](ctx, "prompt", **user)

    request = ctx.bot.generation_queue._pending_requests[0].request
    result = await ctx.bot.pipeline_manager.generate(**request)
    assert (result.steps, result.guidance_scale) == expected


@pytest.mark.parametrize("target", ["pony", "new"])
@pytest.mark.parametrize("guidance", [0.0, 2.5])
async def test_model_persists_generation_overrides(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, target: str, guidance: float
) -> None:
    """Both actual /model branches persist overrides readable after a config reload."""
    ctx = _model_context(tmp_path, monkeypatch)
    profile = ctx.bot.config.get("models", "pony")
    base = tmp_path / "config.toml"
    base.write_text(
        '[defaults]\nmodel = "pony"\n\n'
        + "\n\n".join(
            f"[models.{name}]\n"
            + "\n".join(f"{key} = {json.dumps(value)}" for key, value in profile.items())
            for name in ("pony", "new")
        )
    )
    config = Config(base, state_path=tmp_path / "state.json")
    config.load()
    ctx.bot.config = ctx.bot.pipeline_manager.config = config

    await _register_test_commands()["model"](ctx, target, steps=17, guidance_scale=guidance)

    reloaded = Config(base, state_path=config.state_path)
    reloaded.load()
    assert reloaded.get("model_overrides", target) == {"steps": 17, "guidance_scale": guidance}
    assert reloaded.get("defaults", "model") == target
    assert ctx.bot.pipeline_manager.current_model == target


@pytest.mark.parametrize("variant", ["raw", "turbo"])
@pytest.mark.parametrize(
    "inputs", [{}, {"image": True}, {"image": True, "mask": True}, {"reference_image": True}]
)
async def test_dream_admits_krea_image_mask_reference_workflows(
    variant: str, inputs: dict[str, bool], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The one-reference UI forwards bytes and leaves omitted strength omitted."""
    ctx = await _dream_context(
        krea2_component_repo=f"krea/Krea-2-{variant.title()}", variant=variant
    )
    attachments = {key: _attachment(_image_bytes()) for key in inputs}
    await _register_test_commands()["dream"](ctx, "prompt", **attachments)
    request = ctx.bot.generation_queue._pending_requests[0].request
    assert "strength" not in request
    for option, key in (
        ("image", "init_image"),
        ("mask", "mask_image"),
        ("reference_image", "reference_image"),
    ):
        assert (key in request) is (option in inputs)
        if option in inputs:
            assert request[key] == _image_bytes()
            attachments[option].read.assert_awaited_once()
    assert "steps" not in request and "guidance_scale" not in request
    from tests.test_pipelines_modular import capture_generation

    pipeline = ctx.bot.pipeline_manager.pipeline
    pipeline.pipe = pipeline.blocks.init_pipeline()
    capture_generation(pipeline, monkeypatch)
    result = await ctx.bot.pipeline_manager.generate(**request)
    assert (result.steps, result.guidance_scale) == ((28, 4.5) if variant == "raw" else (8, 0.0))


@pytest.mark.parametrize("variant", ["raw", "turbo"])
@pytest.mark.parametrize("has_mask", [False, True])
@pytest.mark.parametrize("strength", [0.0, float("nan"), float("inf")])
async def test_dream_rejects_invalid_denoising_strength_before_io(
    variant: str, has_mask: bool, strength: float
) -> None:
    """Zero/nonfinite denoising strength cannot read attachments, resolve LoRAs, or queue."""
    ctx = await _dream_context(component_repo=f"krea/Krea-2-{variant.title()}")
    attachments = {"image": _attachment()}
    if has_mask:
        attachments["mask"] = _attachment()
    with patch(
        "oneiro.discord.commands.resolve_loras", new=AsyncMock(return_value=LoraResolutionResult())
    ) as resolve:
        await _register_test_commands()["dream"](ctx, "prompt", strength=strength, **attachments)
    ctx.defer.assert_awaited_once()
    for attachment in attachments.values():
        attachment.read.assert_not_awaited()
    resolve.assert_not_awaited()
    ctx.bot.generation_queue.add.assert_not_called()
    failure = ctx.followup.send.await_args
    assert failure.kwargs == {"ephemeral": True}
    assert "Strength" in failure.args[0] and "Traceback" not in failure.args[0]


@pytest.mark.parametrize("variant", ["raw", "turbo"])
@pytest.mark.parametrize("has_mask", [False, True])
@pytest.mark.parametrize("strength", [0.45, 1.0])
async def test_dream_preserves_explicit_strength(
    variant: str, has_mask: bool, strength: float
) -> None:
    """Valid supplied denoising strengths survive image/mask queue admission unchanged."""
    ctx = await _dream_context(component_repo=f"krea/Krea-2-{variant.title()}")
    attachments = {"image": _attachment()}
    if has_mask:
        attachments["mask"] = _attachment()
    await _register_test_commands()["dream"](ctx, "prompt", strength=strength, **attachments)
    assert ctx.bot.generation_queue._pending_requests[0].request["strength"] == strength


@pytest.mark.parametrize("base_model", ["Flux.2", "Flux.2 Klein 4B", "Flux.2 Klein 9B-base"])
@pytest.mark.parametrize("option", ["image", "reference_image"])
async def test_dream_conditioning_omits_strength(base_model: str, option: str) -> None:
    """Conditioning must not acquire the img2img default at submission."""
    ctx = await _dream_context(base_model)
    await _register_test_commands()["dream"](ctx, "prompt", **{option: _attachment()})
    request = ctx.bot.generation_queue._pending_requests[0].request
    assert "strength" not in request
    assert request["init_image" if option == "image" else "reference_image"] == b"image"


async def test_dream_loras_use_resolved_checkpoint_family() -> None:
    """A CivitAI source cannot hide Krea's family from actual LoRA auto-detection."""
    ctx = await _dream_context()
    lora = LoraConfig(
        name="style",
        source=LoraSource.LOCAL,
        path="unused",
        base_model="Krea 2",
        trigger_words=["style"],
    )
    detector = AutoLoraDetector()
    detector.register_loras([lora])
    ctx.bot.lora_detector = detector
    await _register_test_commands()["dream"](ctx, "style portrait")
    assert ctx.bot.generation_queue._pending_requests[0].request["loras"] == [lora]


async def test_dream_unloaded_manager_rejects_malformed_inputs_privately() -> None:
    """Lazy recovery still rejects model-independent image conflicts before upload I/O."""
    ctx = await _dream_context()
    ctx.bot.pipeline_manager.pipeline = None
    reference = _attachment()
    image = _attachment()
    await _register_test_commands()["dream"](ctx, "prompt", image=image, reference_image=reference)
    ctx.defer.assert_awaited_once()
    reference.read.assert_not_awaited()
    image.read.assert_not_awaited()
    ctx.bot.generation_queue.add.assert_not_called()
    failure = ctx.followup.send.await_args
    assert failure.kwargs["ephemeral"] is True
    assert "Reference and initial images cannot be combined" in failure.args[0]


@pytest.mark.parametrize("model_name", ["execution-model", None])
@pytest.mark.parametrize(
    ("workflow", "strength", "mode"),
    [
        ("text2image", None, ""),
        ("image2image", 0.75, " (img2img)"),
        ("inpainting", 0.2, " (inpaint)"),
        ("reference", None, " (reference)"),
        ("image_conditioned", None, " (image conditioned)"),
    ],
)
async def test_completion_uses_actual_workflow_and_model(
    workflow: str, strength: float | None, mode: str, model_name: str | None
) -> None:
    """Execution metadata overrides stale submission-time mode, strength, and model."""
    ctx = await _dream_context()
    context = DreamContext(
        ctx=ctx,
        prompt="prompt",
        negative_prompt=None,
        current_model="submitted-model",
        scheduler=None,
        lora_configs=[],
        auto_detected_loras=[],
        is_img2img=True,
        is_inpaint=True,
        strength=0.9,
        pipeline_manager=ctx.bot.pipeline_manager,
    )
    result = GenerationResult(
        Image.new("RGB", (8, 8)),
        7,
        "prompt",
        None,
        8,
        8,
        4,
        1.0,
        workflow=workflow,
        strength=strength,
        model_name=model_name,
    )
    await create_dream_callbacks(context)[2](result)
    response = ctx.channel.send.await_args.kwargs
    assert "view" in response and "embed" not in response
    text = "\n".join(
        item["content"]
        for item in _walk_components(response["view"].to_components())
        if item["type"] == 10
    )
    assert "🎨 Dream Generated" + mode in text
    assert f"**Model:** `{model_name or 'submitted-model'}`" in text
    assert ("**Strength:**" in text) is (strength is not None)
    if strength is not None:
        assert f"**Strength:** {strength:.2f}" in text


@pytest.mark.parametrize("delivery", ["send", "edit", "missing"])
@pytest.mark.parametrize(
    "source", [None, "image", "cmyk", "transparent", "gray16", "reference_image", "inpainting"]
)
async def test_dream_completion_attaches_input_thumbnail(source: str | None, delivery: str) -> None:
    """Dropping either input handoff or thumbnail uploads breaks the actual completion payload."""
    ctx = await _dream_context()
    delivered: list[tuple[dict[str, Any], dict[str, bytes]]] = []

    def consume_upload(kwargs: dict[str, Any]) -> tuple[dict[str, Any], dict[str, bytes]]:
        """Serialize the real Discord payload and consume streams like an HTTP upload."""
        params = handle_message_parameters(**kwargs)
        assert params.multipart is not None
        payload = json.loads(params.multipart[0]["value"])
        contents = {part["filename"]: part["value"].read() for part in params.multipart[1:]}
        for file in params.files or []:
            file.close()
        return payload, contents

    async def edit(**kwargs: Any) -> None:
        if "view" not in kwargs:
            return
        upload = consume_upload(kwargs)
        if delivery == "missing":
            raise discord.errors.NotFound(
                SimpleNamespace(status=404, reason="Not Found"),
                {"message": "Unknown Message", "code": 10008},
            )
        delivered.append(upload)

    message = SimpleNamespace(edit=edit, add_reaction=AsyncMock())

    async def send(content: str | None = None, **kwargs: Any) -> Any:
        if "view" in kwargs or "embed" in kwargs:
            delivered.append(consume_upload(kwargs))
        return message

    ctx.channel.send = send
    if delivery != "send":
        ctx.bot.generation_queue.add(
            user_id=0, request=VideoRequest("motion", "h3"), callback=AsyncMock()
        )

    inputs: dict[str, Any] = {}
    workflow = "text2image"
    if source is not None:
        buffer = io.BytesIO()
        format = {
            "image": "JPEG",
            "cmyk": "JPEG",
            "transparent": "PNG",
            "gray16": "PNG",
            "reference_image": "WEBP",
            "inpainting": "PNG",
        }[source]
        image = Image.new("RGB", (1024, 512), "blue")
        if source == "cmyk":
            image = image.convert("CMYK")
        elif source == "transparent":
            image = image.convert("RGBA")
            image.putalpha(128)
        elif source == "gray16":
            image = Image.new("I;16", (1024, 512), 65535)
        image.save(buffer, format=format)
        option = "image" if source in {"inpainting", "cmyk", "transparent", "gray16"} else source
        inputs[option] = _attachment(
            buffer.getvalue(),
            filename=f"source.{format.lower()}",
            content_type=f"image/{format.lower()}",
        )
        workflow = {
            "image": "image2image",
            "cmyk": "image2image",
            "transparent": "image2image",
            "gray16": "image2image",
            "reference_image": "reference",
            "inpainting": "inpainting",
        }[source]
        if source == "gray16":
            accepted = ctx.bot.pipeline_manager.pipeline._load_init_image(buffer.getvalue())
            assert accepted.mode == "RGB" and accepted.size == (1024, 512)
        if source == "inpainting":
            mask_buffer = io.BytesIO()
            Image.new("RGB", (1024, 512), "red").save(mask_buffer, format="PNG")
            inputs["mask"] = _attachment(mask_buffer.getvalue())

    await _register_test_commands()["dream"](ctx, "prompt", **inputs)
    pending = ctx.bot.generation_queue._pending_requests[-1]
    assert ctx.followup.send.await_args.kwargs["ephemeral"]
    ctx.interaction.created_at -= timedelta(hours=1)
    ctx.followup.send.reset_mock()
    if delivery != "send":
        await pending.on_position_update(1)
        await pending.on_start()
    result = GenerationResult(
        Image.new("RGB", (32, 32), "red"),
        7,
        "prompt",
        None,
        32,
        32,
        8,
        0.0,
        workflow=workflow,
    )
    await pending.callback(result)
    ctx.followup.send.assert_not_awaited()
    assert len(delivered) == 1
    payload, contents = delivered[0]
    assert payload["flags"] & (1 << 15)
    assert not payload.get("embeds") and not payload.get("content")
    assert payload["allowed_mentions"]["parse"] == []
    components = list(_walk_components(payload["components"]))
    gallery = next(item for item in components if item["type"] == 12)
    assert len(gallery["items"]) == 1 and gallery["items"][0]["spoiler"] is True
    generated = gallery["items"][0]["media"]["url"].removeprefix("attachment://")
    assert generated.startswith("SPOILER_")
    with Image.open(io.BytesIO(contents[generated])) as output:
        assert output.size == (32, 32) and output.getpixel((0, 0)) == (255, 0, 0)
    if source is None:
        assert not any(item["type"] == 11 for item in components) and len(contents) == 1
    else:
        accessory = next(item for item in components if item["type"] == 11)
        assert accessory["spoiler"] is True
        thumbnail = accessory["media"]["url"].removeprefix("attachment://")
        assert thumbnail.startswith("SPOILER_")
        assert thumbnail != generated and len(contents) == 2
        assert len(contents[thumbnail]) < 256 * 1024
        with Image.open(io.BytesIO(contents[thumbnail])) as preview:
            assert max(preview.size) <= 256 and preview.width == 2 * preview.height
            red, green, blue = preview.convert("RGB").getpixel((0, 0))
            if source == "gray16":
                assert (red, green, blue) == (255, 255, 255)
            else:
                assert red < 5 and green < 5 and blue > 250
            if source == "transparent":
                assert preview.getpixel((0, 0)) == (0, 0, 255, 128)


@pytest.mark.parametrize("delivery", ["send", "edit", "missing"])
@pytest.mark.parametrize(
    "error",
    [ValueError("preview failed"), OSError("preview failed"), RuntimeError("preview failed")],
)
async def test_thumbnail_failure_preserves_successful_queue_result(
    delivery: str,
    error: Exception,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """An optional preview must not send a successful generation through the queue error path."""
    ctx = await _dream_context()
    pipeline = ctx.bot.pipeline_manager.pipeline
    pipeline.pipe = pipeline.blocks.init_pipeline()
    monkeypatch.setattr(
        pipeline,
        "run_inference",
        lambda *args: {"images": [Image.new("RGB", (32, 32), "red")]},
    )

    def fail_preview(data: bytes) -> bytes:
        raise error

    monkeypatch.setattr("oneiro.discord.handlers._input_thumbnail", fail_preview)
    queue = ctx.bot.generation_queue
    queue._pipeline = ctx.bot.pipeline_manager
    if delivery == "send":
        ctx.channel.send.side_effect = [
            discord.HTTPException(
                SimpleNamespace(status=500, reason="Internal Server Error"), "Status failed"
            ),
            AsyncMock(),
        ]
    await _register_test_commands()["dream"](
        ctx,
        "prompt",
        image=_attachment(_image_bytes()),
        width=32,
        height=32,
    )
    status_message = ctx.channel.send.return_value
    if delivery == "missing":
        status_message.edit.side_effect = discord.errors.NotFound(
            SimpleNamespace(status=404, reason="Not Found"),
            {"message": "Unknown Message", "code": 10008},
        )
    ctx.followup.send.reset_mock()
    await queue._process_request(queue._pending_requests[-1])
    ctx.followup.send.assert_not_awaited()
    response = (status_message.edit if delivery == "edit" else ctx.channel.send).await_args.kwargs
    assert not any(
        item["type"] == 11 for item in _walk_components(response["view"].to_components())
    )
    assert len(response["files"]) == 1
    assert response["files"][0].filename == "SPOILER_dream.png"
    with Image.open(response["files"][0].fp) as generated:
        assert generated.size == (32, 32) and generated.getpixel((0, 0)) == (255, 0, 0)
    assert "preview failed" in capsys.readouterr().out


async def test_completion_card_bounds_text_without_losing_metadata() -> None:
    """Verbose prompts/LoRAs cannot invalidate the card or make prompt mentions ping."""
    ctx = await _dream_context()
    ctx.author.name = "requester"
    context = DreamContext(
        ctx=ctx,
        prompt="@everyone " + "p" * 5000,
        negative_prompt="@here " + "n" * 5000,
        current_model="submitted-model",
        scheduler="euler" + "s" * 5000,
        lora_configs=[LoraConfig("portrait" + "l" * 5000, LoraSource.LOCAL, path="unused")],
        auto_detected_loras=[("style" + "a" * 5000, "trigger" + "t" * 5000)],
        is_img2img=True,
        is_inpaint=False,
        strength=0.9,
        pipeline_manager=ctx.bot.pipeline_manager,
        input_image=_image_bytes(),
    )
    result = GenerationResult(
        Image.new("RGB", (32, 32)),
        7,
        "prompt",
        None,
        32,
        32,
        8,
        0.0,
        workflow="image2image",
        strength=0.75,
        model_name="execution-model" + "m" * 5000,
    )
    await create_dream_callbacks(context)[2](result)
    params = handle_message_parameters(**ctx.channel.send.await_args.kwargs)
    payload = json.loads(params.multipart[0]["value"])
    for file in params.files or []:
        file.close()
    assert payload["flags"] & (1 << 15)
    texts = [
        item["content"] for item in _walk_components(payload["components"]) if item["type"] == 10
    ]
    assert sum(map(len, texts)) <= 4000
    text = "\n".join(texts)
    assert "🎨 Dream Generated (img2img)" in text
    for label in (
        "Prompt",
        "Negative Prompt",
        "Size",
        "Seed",
        "Time",
        "Model",
        "Steps",
        "CFG",
        "Strength",
        "LoRA",
        "Auto LoRAs",
        "Scheduler",
    ):
        assert f"**{label}" in text
    assert "execution-model" in text and "portrait" in text and "style" in text and "euler" in text
    assert "Requested by requester" in text and "React ❌ to delete" in text
    assert payload["allowed_mentions"]["parse"] == []
    assert payload["allowed_mentions"].get("replied_user", False) is False
    assert not payload["components"][0].get("spoiler", False)


async def _sent_result_card(input_image: bytes | None) -> dict[str, Any]:
    """Serialize the card request a successful generation sends to Discord."""
    ctx = await _dream_context()
    context = DreamContext(
        ctx=ctx,
        prompt="prompt",
        negative_prompt=None,
        current_model="submitted-model",
        scheduler=None,
        lora_configs=[],
        auto_detected_loras=[],
        is_img2img=input_image is not None,
        is_inpaint=False,
        strength=None,
        pipeline_manager=ctx.bot.pipeline_manager,
        input_image=input_image,
    )
    result = GenerationResult(Image.new("RGB", (8, 8)), 7, "prompt", None, 8, 8, 4, 1.0)
    await create_dream_callbacks(context)[2](result)
    params = handle_message_parameters(**ctx.channel.send.await_args.kwargs)
    for file in params.files or []:
        file.close()
    return json.loads(params.multipart[0]["value"])


@pytest.mark.parametrize(
    ("kind", "author", "reaction_user", "emoji", "deleted"),
    [
        ("card", "bot", 2, "❌", True),
        ("img2img-card", "bot", 2, "❌", True),
        ("legacy", "bot", 2, "❌", True),
        ("text", "bot", 2, "❌", False),
        ("other-card", "bot", 2, "❌", False),
        ("card", "user", 2, "❌", False),
        ("card", "bot", 1, "❌", False),
        ("card", "bot", 2, "✅", False),
    ],
)
async def test_reaction_delete_recognizes_only_bot_image_results(
    kind: str, author: str, reaction_user: int, emoji: str, deleted: bool
) -> None:
    """Cards remain deletable without allowing reactions to delete unrelated messages."""
    sent: dict[str, Any] = {"flags": 0, "components": []}
    if kind in {"card", "img2img-card"}:
        sent = await _sent_result_card(_image_bytes() if kind == "img2img-card" else None)
    elif kind == "other-card":
        status = [{"type": 17, "components": [{"type": 10, "content": "Queued"}]}]
        sent = {"flags": 1 << 15, "components": status}
    # Fetched as Discord returns it: files referenced by components are not attachments.
    data = {
        "id": "20",
        "channel_id": "10",
        "author": {
            "id": "1" if author == "bot" else "3",
            "username": author,
            "discriminator": "0",
            "avatar": None,
        },
        "content": "❌ Generation failed" if kind == "text" else "",
        "timestamp": "2026-10-22T00:00:00+00:00",
        "edited_timestamp": None,
        "tts": False,
        "mention_everyone": False,
        "mentions": [],
        "mention_roles": [],
        "attachments": [],
        "embeds": [{"type": "rich", "title": "🎨 Dream Generated"}] if kind == "legacy" else [],
        "pinned": False,
        "type": 0,
        "flags": sent["flags"],
        "components": sent["components"],
    }
    http = SimpleNamespace(get_message=AsyncMock(return_value=data), delete_message=AsyncMock())
    state = ConnectionState(
        dispatch=lambda *args: None,
        handlers={},
        hooks={},
        http=http,
        loop=asyncio.get_running_loop(),
    )
    state.user = discord.ClientUser(
        state=state, data={"id": "1", "username": "bot", "discriminator": "0", "avatar": None}
    )
    channel = discord.PartialMessageable(state=state, id=10)
    bot = SimpleNamespace(user=state.user, get_channel=lambda _: channel)
    payload = discord.RawReactionActionEvent(
        {"message_id": "20", "channel_id": "10", "user_id": str(reaction_user)},
        discord.PartialEmoji(name=emoji),
        "REACTION_ADD",
    )
    await handle_reaction_delete(bot, payload)
    if deleted:
        http.delete_message.assert_awaited_once_with(10, 20, reason=None)
    else:
        http.delete_message.assert_not_awaited()


@pytest.mark.parametrize(
    ("format", "extension", "content_type"),
    [
        ("HEIF", "heic", "image/heic"),
        ("HEIF", "heif", "image/heif"),
        ("AVIF", "avif", "image/avif"),
        ("TIFF", "tif", "image/tiff"),
        ("TIFF", "tiff", "image/tiff"),
        ("BMP", "bmp", "image/bmp"),
    ],
)
@pytest.mark.parametrize("option", ["image", "reference_image", "mask"])
@pytest.mark.parametrize("metadata", ["extension", "mime"])
async def test_dream_new_image_formats_reach_inference_and_preview(
    format: str,
    extension: str,
    content_type: str,
    option: str,
    metadata: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Real codecs and the queue preserve orientation, alpha and RGB model inputs."""
    ctx = await _dream_context()
    pipeline = ctx.bot.pipeline_manager.pipeline
    pipeline.pipe = pipeline.blocks.init_pipeline()
    image = Image.new("RGB" if format == "BMP" else "RGBA", (64, 32), "blue")
    image.paste("red", (0, 0, 32, 32))
    options: dict[str, Any] = {}
    if format != "BMP":
        image.putalpha(128)
        exif = Image.Exif()
        exif[274] = 6  # The left red half becomes the top half after a clockwise rotation.
        options["exif"] = exif.tobytes()
    if format == "AVIF":
        options.update(quality=100, max_threads=1, speed=10)
    contents = _image_bytes(format, image=image, **options)
    attachment = _attachment(
        contents,
        filename=f"phone.{extension.upper()}" if metadata == "extension" else "upload.bin",
        content_type=None if metadata == "extension" else content_type,
    )
    expected_size = (64, 32) if format == "BMP" else (32, 64)

    def assert_oriented(decoded: Image.Image) -> None:
        assert decoded.size == expected_size
        first = decoded.convert("RGB").getpixel((8, 8))
        last = decoded.convert("RGB").getpixel((expected_size[0] - 8, expected_size[1] - 8))
        assert first[0] > 245 and first[1] < 10 and first[2] < 10
        assert last[0] < 10 and last[1] < 10 and last[2] > 245
        assert decoded.getexif().get(274, 1) == 1

    inferred: list[Image.Image] = []

    def infer(values: dict[str, Any], is_img2img: bool) -> dict[str, Any]:
        key = {"image": "image", "reference_image": "reference_image", "mask": "mask_image"}[option]
        decoded = values[key]
        assert decoded.mode == "RGB"
        assert_oriented(decoded)
        if option == "mask":
            assert_oriented(values["image"])
        inferred.append(decoded)
        return {"images": [Image.new("RGB", (32, 32), "green")]}

    monkeypatch.setattr(pipeline, "run_inference", infer)
    inputs = {option: attachment}
    if option == "mask":
        inputs["image"] = _attachment(
            _image_bytes(
                "PNG",
                image=image,
                **{key: value for key, value in options.items() if key == "exif"},
            )
        )
    await _register_test_commands()["dream"](ctx, "prompt", width=32, height=32, **inputs)
    queue = ctx.bot.generation_queue
    assert len(queue._pending_requests) == 1
    queue._pipeline = ctx.bot.pipeline_manager
    ctx.followup.send.reset_mock()
    await queue._process_request(queue._pending_requests[0])
    assert len(inferred) == 1
    ctx.followup.send.assert_not_awaited()
    response = ctx.channel.send.return_value.edit.await_args.kwargs
    params = handle_message_parameters(**response)
    payload = json.loads(params.multipart[0]["value"])
    uploads = {part["filename"]: part["value"].read() for part in params.multipart[1:]}
    for file in params.files or []:
        file.close()
    thumbnail = next(item for item in _walk_components(payload["components"]) if item["type"] == 11)
    assert thumbnail["media"]["url"] == "attachment://SPOILER_input.png"
    assert thumbnail["spoiler"] is True
    with Image.open(io.BytesIO(uploads["SPOILER_dream.png"])) as generated:
        assert generated.format == "PNG" and generated.getpixel((0, 0)) == (0, 128, 0)
    with Image.open(io.BytesIO(uploads["SPOILER_input.png"])) as preview:
        assert_oriented(preview)
        if format != "BMP":
            assert preview.mode == "RGBA" and preview.getpixel((8, 8))[3] == 128


@pytest.mark.parametrize("format", ["PNG", "JPEG", "WEBP"])
@pytest.mark.parametrize("option", ["image", "reference_image"])
@pytest.mark.parametrize("metadata_error", [None, struct.error, AttributeError])
async def test_malformed_exif_keeps_valid_pixels_and_thumbnail(
    format: str,
    option: str,
    metadata_error: type[Exception] | None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Optional EXIF cannot reject pixels or suppress the input preview."""
    ctx = await _dream_context()
    pipeline = ctx.bot.pipeline_manager.pipeline
    pipeline.pipe = pipeline.blocks.init_pipeline()
    contents = _image_bytes(format, exif=b"Exif\x00\x00\x00\x01\x02\x03garbage", dpi=(72, 72))
    inferred: list[Image.Image] = []

    def infer(values: dict[str, Any], is_img2img: bool) -> dict[str, Any]:
        decoded = values["image" if option == "image" else "reference_image"]
        assert decoded.mode == "RGB" and decoded.size == (8, 8)
        r, g, b = decoded.getpixel((0, 0))
        assert r < 10 and g < 10 and b > 245
        inferred.append(decoded)
        return {"images": [Image.new("RGB", (32, 32), "red")]}

    if metadata_error is not None:

        def fail_orientation(image: Image.Image) -> Image.Image:
            raise metadata_error("corrupt EXIF")

        monkeypatch.setattr("PIL.ImageOps.exif_transpose", fail_orientation)
    monkeypatch.setattr(pipeline, "run_inference", infer)
    await _register_test_commands()["dream"](
        ctx,
        "prompt",
        width=32,
        height=32,
        **{
            option: _attachment(
                contents, filename=f"phone.{format.lower()}", content_type=f"image/{format.lower()}"
            )
        },
    )
    queue = ctx.bot.generation_queue
    queue._pipeline = ctx.bot.pipeline_manager
    ctx.followup.send.reset_mock()
    await queue._process_request(queue._pending_requests[0])
    assert len(inferred) == 1
    ctx.followup.send.assert_not_awaited()
    response = ctx.channel.send.return_value.edit.await_args.kwargs
    thumbnail = next(
        item for item in _walk_components(response["view"].to_components()) if item["type"] == 11
    )
    assert thumbnail["media"]["url"] == "attachment://SPOILER_input.png"
    assert thumbnail["spoiler"] is True
    uploads = {file.filename: file.fp.read() for file in response["files"]}
    with Image.open(io.BytesIO(uploads["SPOILER_input.png"])) as preview:
        assert preview.size == (8, 8)
        r, g, b = preview.convert("RGB").getpixel((0, 0))
        assert r < 10 and g < 10 and b > 245
    with Image.open(io.BytesIO(uploads["SPOILER_dream.png"])) as generated:
        assert generated.size == (32, 32) and generated.getpixel((0, 0)) == (255, 0, 0)


@pytest.mark.parametrize("format", ["HEIF", "AVIF", "TIFF", "BMP"])
@pytest.mark.parametrize("limit", ["bytes", "pixels"])
async def test_new_image_formats_retain_decode_limits(
    format: str, limit: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """New codecs cannot bypass the existing attachment byte or decoded-pixel boundary."""
    ctx = await _dream_context()
    contents = _image_bytes(format)
    constant, maximum, message = (
        ("MAX_INPUT_IMAGE_BYTES", len(contents) - 1, "25 MiB")
        if limit == "bytes"
        else ("MAX_INPUT_IMAGE_PIXELS", 63, "Input image is too large")
    )
    monkeypatch.setattr(f"oneiro.pipelines.base.{constant}", maximum)
    with pytest.raises(ValueError, match=message):
        ctx.bot.pipeline_manager.pipeline._load_init_image(contents)


@pytest.mark.parametrize("format", ["HEIF", "TIFF", "AVIF", "MPO"])
async def test_multiframe_upload_selects_primary_or_first_still(format: str) -> None:
    """A phone JPG with an MPF secondary image uses its first still, like TIFF/AVIF."""
    blue = Image.new("RGB", (64, 32), "blue")
    red = Image.new("RGB", (64, 32), "red")
    if format == "HEIF":
        container = from_pillow(red)
        container.add_from_pillow(blue)
        buffer = io.BytesIO()
        container.save(buffer, save_all=True, primary_index=1, quality=100)
        contents = buffer.getvalue()
    else:
        contents = _image_bytes(format, image=blue, save_all=True, append_images=[red])
    ctx = await _dream_context()
    pipeline = ctx.bot.pipeline_manager.pipeline
    pipeline.pipe = pipeline.blocks.init_pipeline()
    inferred: list[Image.Image] = []

    def infer(values: dict[str, Any], is_img2img: bool) -> dict[str, Any]:
        inferred.append(values["image"])
        return {"images": [Image.new("RGB", (32, 32), "red")]}

    pipeline.run_inference = infer
    extension = "jpg" if format == "MPO" else format.lower()
    content_type = "image/jpeg" if format == "MPO" else f"image/{format.lower()}"
    await _register_test_commands()["dream"](
        ctx,
        "prompt",
        image=_attachment(contents, filename=f"phone.{extension}", content_type=content_type),
        width=32,
        height=32,
    )
    queue = ctx.bot.generation_queue
    queue._pipeline = ctx.bot.pipeline_manager
    ctx.followup.send.reset_mock()
    await queue._process_request(queue._pending_requests[0])
    assert len(inferred) == 1
    ctx.followup.send.assert_not_awaited()
    response = ctx.channel.send.return_value.edit.await_args.kwargs
    thumbnail = next(
        item for item in _walk_components(response["view"].to_components()) if item["type"] == 11
    )
    assert thumbnail["media"]["url"] == "attachment://SPOILER_input.png"
    assert thumbnail["spoiler"] is True
    preview_file = next(file for file in response["files"] if file.filename == "SPOILER_input.png")
    with Image.open(preview_file.fp) as preview:
        for image in (inferred[0], preview):
            assert image.size == (64, 32)
            r, g, b = image.convert("RGB").getpixel((8, 8))
            assert r < 10 and g < 10 and b > 245


@pytest.mark.parametrize(
    "failure", ["size", "type", "read", "decode", "format", "pixels", "avif", "heif"]
)
async def test_reference_attachment_trust_boundaries(
    failure: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """References retain metadata checks and the real backend's byte/decode/pixel boundary."""
    ctx = await _dream_context()
    contents = (
        b"not an image"
        if failure == "decode"
        else _image_bytes("GIF" if failure == "format" else "PNG")
    )
    if failure in {"avif", "heif"}:
        contents = _image_bytes(failure.upper())[:-1]
    if failure == "pixels":
        # Give Pillow a real oversized IHDR without allocating a 16-megapixel fixture.
        header = bytearray(contents)
        header[16:20] = (4097).to_bytes(4, "big")
        header[20:24] = (4096).to_bytes(4, "big")
        header[29:33] = zlib.crc32(header[12:29]).to_bytes(4, "big")
        contents = bytes(header)
    reference = _attachment(contents, filename="phone.heic", content_type="image/heic")
    if failure == "size":
        reference.size = MAX_INPUT_IMAGE_BYTES + 1
    elif failure == "type":
        reference.filename, reference.content_type = "notes.txt", "text/plain"
    elif failure == "read":
        reference.read.side_effect = RuntimeError("https://civitai.com/download?token=SUPER_SECRET")
    with patch(
        "oneiro.discord.commands.resolve_loras", new=AsyncMock(return_value=LoraResolutionResult())
    ) as resolve:
        await _register_test_commands()["dream"](ctx, "prompt", reference_image=reference)
    if failure in {"size", "type", "read"}:
        resolve.assert_not_awaited()
        ctx.bot.generation_queue.add.assert_not_called()
        if failure != "read":
            reference.read.assert_not_awaited()
            reason = "25 MiB or smaller" if failure == "size" else "HEIC/HEIF"
            assert reason in ctx.followup.send.await_args.args[0]
        else:
            response = ctx.followup.send.await_args.kwargs
            assert response["ephemeral"] is True
            assert "SUPER_SECRET" not in response["content"]
            assert "token=<redacted>" in response["content"]
    else:
        queue = ctx.bot.generation_queue
        pipeline = ctx.bot.pipeline_manager.pipeline
        pipeline.pipe = SimpleNamespace(components={"scheduler": object(), "guider": None})
        inference = MagicMock(side_effect=AssertionError("Invalid image reached inference"))
        monkeypatch.setattr(pipeline, "run_inference", inference)
        queued = queue._pending_requests[0]
        assert queued.request["reference_image"] == contents
        assert "strength" not in queued.request
        queue._pipeline = ctx.bot.pipeline_manager
        await queue._process_request(queued)
        inference.assert_not_called()
        assert queue.size == 0 and queue.user_count(ctx.author.id) == 0
        public = ctx.channel.send.return_value.edit.await_args.kwargs["content"]
        assert public.startswith("❌ Generation failed:")
        assert "Traceback" not in public and "SUPER_SECRET" not in public
        reason = {
            "decode": "Invalid image attachment",
            "format": "Image attachment must be",
            "pixels": "maximum supported size is 4096×4096",
            "avif": "Invalid image attachment",
            "heif": "Invalid image attachment",
        }[failure]
        assert reason in public


@pytest.mark.parametrize(
    "base_model",
    [
        None,
        "SD 1.5",
        "SD 2.1",
        "PixArt",
        "Kolors",
        "Hunyuan DiT",
        "Lumina",
        "AuraFlow",
        "Unknown future model",
        "Krea2",
        "Krea 2 Turbo",
    ],
)
async def test_fetch_rejects_unsupported_checkpoint_before_download(base_model: str | None) -> None:
    """Removed, missing, and unknown checkpoint metadata cannot cause a download."""
    ctx = await _dream_context()
    ctx.bot.config.state_path = "state.toml"
    version = ModelVersion.from_dict({"id": 2, "modelId": 1, "name": "v1", "baseModel": base_model})
    model = SimpleNamespace(
        type="Checkpoint", name="unsupported", latest_version=version, versions=[version]
    )
    ctx.bot.civitai_client = MagicMock()
    ctx.bot.civitai_client.get_model = AsyncMock(return_value=model)
    ctx.bot.civitai_client.download_model_version = AsyncMock()
    await _register_test_commands()["fetch"](ctx, "https://civitai.com/models/1")
    ctx.bot.civitai_client.download_model_version.assert_not_awaited()
    ctx.bot.config.set.assert_not_called()
    failure = ctx.followup.send.await_args
    assert failure.kwargs == {"ephemeral": True}
    assert "base model" in failure.args[0] and "Traceback" not in failure.args[0]


@pytest.mark.parametrize(
    ("base_model", "family", "repo", "variant", "steps", "guidance"),
    [
        ("Pony", "sdxl", "stabilityai/stable-diffusion-xl-base-1.0", None, 25, 7.0),
        ("Illustrious", "sdxl", "stabilityai/stable-diffusion-xl-base-1.0", None, 25, 7.0),
        ("Flux.1 S", "flux1", "black-forest-labs/FLUX.1-schnell", "schnell", 4, 0.0),
        ("Flux.1 Krea", "flux1", "black-forest-labs/FLUX.1-dev", "dev", 28, 3.5),
        ("Flux.2", "flux2", "black-forest-labs/FLUX.2-dev", None, 50, 4.0),
        (
            "Flux.2 Klein 4B-base",
            "flux2-klein",
            "black-forest-labs/FLUX.2-klein-base-4B",
            "base",
            50,
            4.0,
        ),
        (
            "Flux.2 Klein 9B",
            "flux2-klein",
            "black-forest-labs/FLUX.2-klein-9B",
            "distilled",
            4,
            1.0,
        ),
        ("Qwen", "qwen", "Qwen/Qwen-Image", "image", 8, 4.0),
        ("Z-Image Turbo", "zimage", "Tongyi-MAI/Z-Image-Turbo", "turbo", 9, 0.0),
        ("SD 3.5 Large Turbo", "sd3", "stabilityai/stable-diffusion-3.5-large-turbo", None, 4, 0.0),
    ],
)
async def test_fetch_retained_profile_resolves_recipe(
    base_model: str, family: str, repo: str, variant: str | None, steps: int, guidance: float
) -> None:
    """Fetched profiles carry the reviewed component recipe and can be resolved unchanged."""
    ctx = await _dream_context()
    ctx.bot.config.state_path = "state.toml"
    version = ModelVersion.from_dict({"id": 2, "modelId": 1, "name": "v1", "baseModel": base_model})
    model = SimpleNamespace(
        type="Checkpoint", name="retained", latest_version=version, versions=[version]
    )
    ctx.bot.civitai_client = MagicMock()
    ctx.bot.civitai_client.get_model = AsyncMock(return_value=model)
    ctx.bot.civitai_client.download_model_version = AsyncMock(return_value="local.safetensors")
    await _register_test_commands()["fetch"](ctx, "https://civitai.com/models/1")
    profile = ctx.bot.config.set.call_args.kwargs["value"]
    assert profile["base_model"] == base_model
    assert profile["component_repo"] == repo and profile["family"] == family
    assert profile.get("variant") == variant
    assert (profile["steps"], profile["guidance_scale"]) == (steps, guidance)
    assert profile["civitai_model_id"] == 1 and profile["civitai_version_id"] == 2
    assert not {"pipeline_class", "sequential_cpu_offload"} & profile.keys()
    pipeline = CivitaiCheckpointPipeline()
    resolved = await pipeline.resolve_config(profile, None)
    assert resolved["component_repo"] == repo and resolved["variant"] == variant


def test_short_exception_response_omits_file_and_is_valid_for_pycord():
    """Short traceback responses omit py-cord's invalid file=None value."""
    response = format_exception_response("❌ Failed", RuntimeError("short"))

    assert "file" not in response
    handle_message_parameters(**response)


def test_exception_response_redacts_tokens_from_preview_and_attachment():
    """Tokenized URLs are redacted from every traceback representation."""
    request = httpx.Request("GET", "https://civitai.com/download?token=SUPER_SECRET")
    http_response = httpx.Response(401, request=request)

    try:
        http_response.raise_for_status()
    except httpx.HTTPStatusError as cause:
        try:
            raise RuntimeError("x" * 3000) from cause
        except RuntimeError as error:
            response = format_exception_response("❌ Failed", error)

    assert "SUPER_SECRET" not in response["content"]
    assert "SUPER_SECRET" not in response["file"].fp.getvalue().decode()


async def test_generation_traceback_is_ephemeral_and_attaches_full_trace_when_truncated():
    """Queued generation failures keep details private and preserve the full traceback."""
    ctx = await _dream_context()
    await _register_test_commands()["dream"](ctx, "prompt")
    pending = ctx.bot.generation_queue._pending_requests[0]
    await pending.on_start()
    error_message = "x" * 3000
    try:
        raise RuntimeError(error_message)
    except RuntimeError as cause:
        try:
            raise CivitaiError("Download failed: HTTP 401") from cause
        except CivitaiError as error:
            await pending.callback(error)

    public = ctx.channel.send.return_value.edit.await_args.kwargs["content"]
    assert public == "❌ Generation failed: Download failed: HTTP 401"
    call = ctx.followup.send.await_args
    assert call.kwargs["content"].startswith("❌ Generation failed")
    assert "Traceback (most recent call last)" in call.kwargs["content"]
    assert len(call.kwargs["content"]) <= 2000
    assert call.kwargs["ephemeral"] is True
    assert call.kwargs["file"].filename == "traceback.txt"
    assert error_message in call.kwargs["file"].fp.getvalue().decode()


async def test_generation_public_summary_is_bounded_for_long_top_level_error() -> None:
    """Long top-level errors keep the public summary within Discord's limit."""
    ctx = await _dream_context()
    await _register_test_commands()["dream"](ctx, "prompt")
    pending = ctx.bot.generation_queue._pending_requests[0]
    await pending.on_start()
    await pending.callback(RuntimeError("useful context " + "x" * 3000))

    public_message = ctx.channel.send.return_value.edit.await_args.kwargs["content"]
    assert len(public_message) <= 2000
    assert public_message.startswith("❌ Generation failed: useful context ")
    assert public_message.endswith("...")
    private_call = ctx.followup.send.await_args
    assert private_call.kwargs["ephemeral"] is True
    assert "RuntimeError: useful context" in private_call.kwargs["content"]
    assert private_call.kwargs["file"].filename == "traceback.txt"


@pytest.mark.parametrize("expired", [False, True])
async def test_generation_traceback_not_found_reposts_public_summary(expired: bool) -> None:
    """A missing status message gets a sanitized summary even after token expiry."""
    ctx = await _dream_context()
    await _register_test_commands()["dream"](ctx, "prompt")
    pending = ctx.bot.generation_queue._pending_requests[0]
    await pending.on_start()
    status_message = ctx.channel.send.return_value
    status_message.edit.side_effect = discord.errors.NotFound(
        MagicMock(status=404, reason="Not Found"),
        {"message": "Unknown Message", "code": 10008},
    )
    if expired:
        ctx.interaction.created_at -= timedelta(minutes=15)
    ctx.followup.send.reset_mock()
    await pending.callback(
        RuntimeError("Download failed: https://civitai.com/download?token=SUPER_SECRET")
    )

    public_message = ctx.channel.send.await_args.args[0]
    assert "SUPER_SECRET" not in status_message.edit.await_args.kwargs["content"]
    assert "SUPER_SECRET" not in public_message
    assert "token=<redacted>" in public_message
    if expired:
        ctx.followup.send.assert_not_awaited()
    else:
        private_call = ctx.followup.send.await_args
        assert private_call.kwargs["content"] != public_message
        assert private_call.kwargs["ephemeral"] is True


async def test_model_error_includes_traceback_and_attaches_full_trace_when_truncated():
    """Unexpected model failures retain the complete traceback without exceeding Discord limits."""
    commands = _register_test_commands()
    error = RuntimeError("x" * 3000)
    ctx = MagicMock()
    ctx.defer = AsyncMock()
    ctx.followup.send = AsyncMock(return_value=MagicMock())
    ctx.bot.config.get.return_value = {"type": "test"}
    ctx.bot.pipeline_manager.current_model = "working"
    ctx.bot.pipeline_manager.load_model = AsyncMock(side_effect=error)

    await commands["model"](ctx, "broken")

    call = ctx.followup.send.await_args_list[-1]
    assert call.kwargs["content"].startswith("❌ Failed to load model")
    assert "Traceback (most recent call last)" in call.kwargs["content"]
    assert len(call.kwargs["content"]) <= 2000
    assert call.kwargs["ephemeral"] is True
    assert call.kwargs["file"].filename == "traceback.txt"
    assert str(error) in call.kwargs["file"].fp.getvalue().decode()


@pytest.mark.parametrize("error", [ValueError("invalid model configuration")])
async def test_model_expected_error_is_concise_and_ephemeral(error):
    """Expected model failures omit traceback details and attachments."""
    commands = _register_test_commands()
    ctx = MagicMock()
    ctx.defer = AsyncMock()
    ctx.followup.send = AsyncMock(return_value=MagicMock())
    ctx.bot.config.get.return_value = {"type": "test"}
    ctx.bot.pipeline_manager.current_model = "working"
    ctx.bot.pipeline_manager.load_model = AsyncMock(side_effect=error)

    await commands["model"](ctx, "broken")

    call = ctx.followup.send.await_args_list[-1]
    assert call.args == (f"❌ Failed to load model: {error}",)
    assert call.kwargs == {"ephemeral": True}


async def test_model_civitai_error_includes_traceback():
    """Civitai model-load failures include their traceback for diagnosis."""
    commands = _register_test_commands()
    error = CivitaiError("checkpoint download failed")
    ctx = MagicMock()
    ctx.defer = AsyncMock()
    ctx.followup.send = AsyncMock(return_value=MagicMock())
    ctx.bot.config.get.return_value = {"type": "test"}
    ctx.bot.pipeline_manager.current_model = "working"
    ctx.bot.pipeline_manager.load_model = AsyncMock(side_effect=error)

    await commands["model"](ctx, "broken")

    call = ctx.followup.send.await_args_list[-1]
    assert call.kwargs["content"].startswith("❌ Failed to load model")
    assert "Traceback (most recent call last)" in call.kwargs["content"]
    assert "CivitaiError: checkpoint download failed" in call.kwargs["content"]
    assert call.kwargs.keys() == {"content", "ephemeral"}


async def test_model_post_load_value_error_includes_traceback():
    """Unexpected state persistence failures retain their traceback."""
    commands = _register_test_commands()
    error = ValueError("state persistence failed")
    ctx = MagicMock()
    ctx.defer = AsyncMock()
    ctx.followup.send = AsyncMock(return_value=MagicMock())
    ctx.bot.config.get.return_value = {"type": "test"}
    ctx.bot.config.state_path = "state.toml"
    ctx.bot.config.set.side_effect = error
    ctx.bot.pipeline_manager.current_model = "working"
    ctx.bot.pipeline_manager.load_model = AsyncMock()

    await commands["model"](ctx, "broken")

    call = ctx.followup.send.await_args_list[-1]
    assert call.kwargs["content"].startswith("❌ Failed to load model")
    assert "Traceback (most recent call last)" in call.kwargs["content"]
    assert "ValueError: state persistence failed" in call.kwargs["content"]
    assert call.kwargs.keys() == {"content", "ephemeral"}


async def test_fetch_error_includes_traceback():
    """Unexpected fetch failures include their traceback in the response."""
    commands = _register_test_commands()
    error = RuntimeError("fetch exploded")
    ctx = MagicMock()
    ctx.defer = AsyncMock()
    ctx.followup.send = AsyncMock(return_value=MagicMock())
    ctx.bot.config.state_path = "state.toml"
    ctx.bot.civitai_client.get_model = AsyncMock(side_effect=error)

    await commands["fetch"](ctx, "https://civitai.com/models/1")

    call = ctx.followup.send.await_args_list[-1]
    assert call.kwargs["content"].startswith("❌ Failed to fetch")
    assert "Traceback (most recent call last)" in call.kwargs["content"]
    assert "RuntimeError: fetch exploded" in call.kwargs["content"]
    assert call.kwargs.keys() == {"content", "ephemeral"}


async def test_fetch_long_civitai_error_attaches_full_details():
    """Expected Civitai failures preserve diagnostics beyond Discord's limit."""
    commands = _register_test_commands()
    error = CivitaiError("x" * 2500)
    ctx = MagicMock()
    ctx.defer = AsyncMock()
    ctx.followup.send = AsyncMock(return_value=MagicMock())
    ctx.bot.config.state_path = "state.toml"
    ctx.bot.civitai_client.get_model = AsyncMock(side_effect=error)

    await commands["fetch"](ctx, "https://civitai.com/models/1")

    call = ctx.followup.send.await_args_list[-1]
    assert call.kwargs["content"].startswith("❌ Civitai error")
    assert len(call.kwargs["content"]) <= 2000
    assert call.kwargs["file"].filename == "traceback.txt"
    assert str(error) in call.kwargs["file"].fp.getvalue().decode()


async def test_fetch_civitai_error_includes_traceback():
    """Expected Civitai failures include their traceback for diagnosis."""
    commands = _register_test_commands()
    error = CivitaiError("checkpoint rejected")
    ctx = MagicMock()
    ctx.defer = AsyncMock()
    ctx.followup.send = AsyncMock(return_value=MagicMock())
    ctx.bot.config.state_path = "state.toml"
    ctx.bot.civitai_client.get_model = AsyncMock(side_effect=error)

    await commands["fetch"](ctx, "https://civitai.com/models/1")

    call = ctx.followup.send.await_args_list[-1]
    assert call.kwargs["content"].startswith("❌ Civitai error")
    assert "Traceback (most recent call last)" in call.kwargs["content"]
    assert "CivitaiError: checkpoint rejected" in call.kwargs["content"]
    assert call.kwargs.keys() == {"content", "ephemeral"}


async def test_image_read_error_includes_traceback():
    """Unexpected image read failures include their traceback in the response."""
    commands = _register_test_commands()
    error = RuntimeError("image exploded")
    image = MagicMock(filename="image.png", content_type="image/png", size=1)
    image.read = AsyncMock(side_effect=error)
    ctx = await _dream_context()

    await commands["dream"](ctx, "prompt", image=image)

    call = ctx.followup.send.await_args_list[-1]
    assert call.kwargs["content"].startswith("❌ Failed to read image")
    assert "Traceback (most recent call last)" in call.kwargs["content"]
    assert "RuntimeError: image exploded" in call.kwargs["content"]
    assert call.kwargs.keys() == {"content", "ephemeral"}


async def test_mask_read_error_includes_traceback():
    """Unexpected mask read failures include their traceback in the response."""
    commands = _register_test_commands()
    error = RuntimeError("mask exploded")
    image = MagicMock(filename="image.png", content_type="image/png", size=1)
    image.read = AsyncMock(return_value=b"image")
    mask = MagicMock(filename="mask.png", content_type="image/png", size=1)
    mask.read = AsyncMock(side_effect=error)
    ctx = await _dream_context()

    await commands["dream"](ctx, "prompt", image=image, mask=mask)

    call = ctx.followup.send.await_args_list[-1]
    assert call.kwargs["content"].startswith("❌ Failed to read mask image")
    assert "Traceback (most recent call last)" in call.kwargs["content"]
    assert "RuntimeError: mask exploded" in call.kwargs["content"]
    assert call.kwargs.keys() == {"content", "ephemeral"}


class TestSlugify:
    """Tests for slugify function."""

    def test_basic_text(self):
        """Slugify basic text."""
        assert slugify("My Cool Model") == "my-cool-model"

    def test_special_characters_removed(self):
        """Special characters are removed."""
        assert slugify("Model (v1.2)") == "model-v12"

    def test_multiple_spaces_collapsed(self):
        """Multiple spaces become single hyphen."""
        assert slugify("model   with   spaces") == "model-with-spaces"

    def test_underscores_removed(self):
        """Underscores are removed (filtered out by special char regex)."""
        # Underscores are removed by the [^a-z0-9\s-] regex before space handling
        assert slugify("model_name") == "modelname"

    def test_empty_string_returns_unnamed(self):
        """Empty string returns 'unnamed'."""
        assert slugify("") == "unnamed"

    def test_only_special_chars_returns_unnamed(self):
        """String with only special chars returns 'unnamed'."""
        assert slugify("!!!@@@") == "unnamed"


@pytest.mark.parametrize("embedded", [False, True])
@pytest.mark.parametrize(
    ("parent_id", "resource_type"),
    [(3045867, "LORA"), (1, "Checkpoint"), (3045867, "Checkpoint")],
)
@respx.mock
async def test_fetch_rejects_unrelated_version(
    tmp_path: Path, embedded: bool, parent_id: int, resource_type: str
) -> None:
    """A LoRA URL must not route a different model's checkpoint to a generic download."""
    ctx = await _dream_context()
    ctx.bot.config.state_path = tmp_path / "state.json"
    version = {
        "id": 2,
        "modelId": parent_id,
        "model": {"type": resource_type},
        "name": "H3",
        "baseModel": "MiniMax H3 Image",
        "files": [
            {
                "id": 3,
                "name": "h3_INT8.safetensors",
                "downloadUrl": "https://civitai.com/api/download/models/2",
            }
        ],
    }
    respx.get("https://civitai.com/api/v1/models/1").respond(
        json={
            "id": 1,
            "type": "LORA",
            "name": "style",
            "modelVersions": [version] if embedded else [],
        }
    )
    if not embedded:
        respx.get("https://civitai.com/api/v1/model-versions/2").respond(json=version)
    async with CivitaiClient(cache_dir=tmp_path) as client:
        ctx.bot.civitai_client = client
        client.download_model_version = AsyncMock()
        await _register_test_commands()["fetch"](
            ctx, "https://civitai.com/models/1?modelVersionId=2"
        )
        client.download_model_version.assert_not_awaited()
    ctx.bot.config.set.assert_not_called()
    assert (
        "does not match model" in ctx.followup.send.return_value.edit.await_args.kwargs["content"]
    )


@pytest.mark.parametrize("base_model", ["Krea 2", "Krea-2", "MOSS Image"])
async def test_fetch_unavailable_precision_rejects_before_download(base_model: str) -> None:
    """Krea never probes FP8, and MOSS cannot substitute a different requested precision."""
    ctx = await _dream_context()
    ctx.bot.config.state_path = "state.json"
    version = ModelVersion.from_dict(
        {
            "id": 2,
            "name": "v1",
            "baseModel": base_model,
            "files": [
                {
                    "id": 3,
                    "name": "model.safetensors",
                    "metadata": {"format": "SafeTensor", "fp": "bf16"},
                    "downloadUrl": "https://civitai.com/download/3",
                }
            ],
        }
    )
    model = SimpleNamespace(type="Checkpoint", name="model", latest_version=version)
    ctx.bot.civitai_client = client = MagicMock(spec=CivitaiClient)
    client.get_model.return_value = model
    await _register_test_commands()["fetch"](ctx, "https://civitai.com/models/1", precision="fp8")
    client.get_safetensor_header.assert_not_awaited()
    client.download_model_version.assert_not_awaited()
    ctx.bot.config.set.assert_not_called()
    failure = ctx.followup.send.await_args
    assert failure.kwargs == {"ephemeral": True}
    assert "Cannot fetch checkpoint" in failure.args[0] and "Traceback" not in failure.args[0]


@pytest.mark.parametrize(
    ("precision", "expected", "file_id"),
    [("auto", "bf16", 2), ("int8", "int8", 1), ("fp8", "fp8", 3), ("gguf", "gguf", 4)],
)
@respx.mock
async def test_fetch_moss_persists_selected_checkpoint(
    tmp_path: Path, precision: str, expected: str, file_id: int
) -> None:
    """The selected file, not the primary, survives a state reload and recipe resolution."""
    ctx = await _dream_context()
    base = tmp_path / "config.toml"
    base.touch()
    ctx.bot.config = Config(base, state_path=tmp_path / "state.json")
    ctx.bot.config.load()
    files = [
        {
            "id": index,
            "name": filename,
            "metadata": {"format": fmt, "fp": fp},
            "primary": index == 1,
            "downloadUrl": f"https://civitai.com/api/download/models/2?fileId={index}",
            "sizeKB": 1024 * index,
        }
        for index, (filename, fmt, fp) in enumerate(
            [
                ("moss-CONVROT8.safetensors", "SafeTensor", "int8"),
                ("moss.safetensors", "SafeTensor", "bf16"),
                ("moss-fp8_e4m3fn.safetensors", "SafeTensor", None),
                ("moss-Q4_K_M.gguf", "GGUF", None),
            ],
            start=1,
        )
    ]
    respx.get("https://civitai.com/api/v1/models/1").respond(
        json={
            "id": 1,
            "type": "Checkpoint",
            "name": "MOSS-Checkpoint",
            "modelVersions": [{"id": 2, "name": "v3", "baseModel": "MOSS Image", "files": files}],
        }
    )
    respx.get(files[file_id - 1]["downloadUrl"]).respond(content=expected.encode())
    async with CivitaiClient(cache_dir=tmp_path) as client:
        ctx.bot.civitai_client = client
        await _register_test_commands()["fetch"](
            ctx, "https://civitai.com/models/1", precision=precision
        )
    ctx.bot.config.load()
    profile = ctx.bot.config.get("models", "moss-checkpoint")
    assert profile["family"] == "moss"
    assert (profile["steps"], profile["guidance_scale"]) == (7, 1.0)
    resolved = await CivitaiCheckpointPipeline().resolve_config(profile, None)
    path = Path(resolved["checkpoint_path"])
    assert path.read_bytes() == expected.encode()
    assert path.suffix == (".gguf" if expected == "gguf" else ".safetensors")
    embed = ctx.followup.send.return_value.edit.await_args.kwargs["embed"]
    fields = {field.name: field.value for field in embed.fields}
    assert fields["Precision"] == f"`{expected}`"
    assert fields["Size"] == f"{file_id:.1f} MB"


@pytest.mark.parametrize(
    ("precision", "version_id"),
    [("auto", 3462708), ("int8", 3462708), ("int6", 3462709), ("int4", 3462712)],
)
@respx.mock
async def test_fetch_h3_image_selects_checkpoint_across_versions(
    tmp_path: Path, precision: str, version_id: int
) -> None:
    """W6A8 is published as int8, and must not be confused with the INT8 release."""
    ctx = await _dream_context()
    base = tmp_path / "config.toml"
    base.write_text("[minimax]\nimage_authorized = true\n")
    ctx.bot.config = Config(base, state_path=tmp_path / "state.json")
    ctx.bot.config.load()
    versions = []
    for version, filename, fp in (
        (3462708, "minimax_H3_image_pruned_INT8", "int8"),
        (3462709, "minimaxh3_image_W6A8_GPTQ", "int8"),
        (3462712, "minimaxh3_image_W4A8_GPTQ", "int4"),
    ):
        versions.append(
            {
                "id": version,
                "name": filename,
                "baseModel": "MiniMax H3 Image",
                "files": [
                    {
                        "id": version,
                        "type": "Diffusion Model",
                        "name": filename + ".safetensors",
                        "metadata": {"format": "SafeTensor", "fp": fp},
                        "downloadUrl": f"https://civitai.com/api/download/models/{version}",
                    }
                ],
            }
        )
    respx.get("https://civitai.com/api/v1/models/3045867").respond(
        json={"id": 3045867, "name": "H3", "type": "Checkpoint", "modelVersions": versions}
    )
    download = respx.get(f"https://civitai.com/api/download/models/{version_id}").respond(
        content=b"checkpoint"
    )
    fetch = _register_test_commands()["fetch"]
    url = "https://civitai.com/models/3045867/minimax-h3-image-int8int6int4"
    async with CivitaiClient(cache_dir=tmp_path) as client:
        ctx.bot.civitai_client = client
        await fetch(ctx, url + "?modelVersionId=3462708", precision="int6")
        assert "No int6" in ctx.followup.send.await_args.args[0]
        assert not download.called
        await fetch(ctx, url, precision=precision)
        ctx.bot.config.load()
        profile = ctx.bot.config.get("models", "h3")
        assert profile["civitai_version_id"] == version_id
        assert profile["family"] == "minimax-h3-image"
        assert profile["component_repo"] == "MiniMaxAI/MiniMax-H3-Image"
        assert (profile["steps"], profile["guidance_scale"]) == (6, 1.0)
        assert Path(profile["checkpoint_path"]).read_bytes() == b"checkpoint"
        assert download.call_count == 1
        ctx.bot.config.set("minimax", "image_authorized", value=False)
        await fetch(ctx, url, precision=precision)
        assert "authorization" in ctx.followup.send.await_args.args[0]
        assert download.call_count == 1
        with pytest.raises(ValueError, match="authorization"):
            await PipelineManager(ctx.bot.config).load_model("h3")


@pytest.mark.parametrize(
    ("model_name", "version_name", "expected"),
    [
        ("Krea 2 Raw", "v1", "krea/Krea-2-Raw"),
        ("Krea 2", "raw v1", "krea/Krea-2-Raw"),
        ("Krea 2 Turbo", "v1", "krea/Krea-2-Turbo"),
        ("Krea 2 Turbo Raw", "v1 Turbo", "krea/Krea-2-Turbo"),
    ],
)
def test_krea2_component_repo_follows_civitai_names(model_name, version_name, expected):
    """Fetched Krea checkpoints carry the matching hosted component recipe."""
    assert krea2_component_repo(model_name, version_name) == expected


def test_get_generation_defaults_uses_wrapper_signature():
    """Native wrappers retain their declared generation defaults."""

    class Pipeline:
        def generate(self, prompt, steps=28, guidance_scale=3.5):
            pass

    assert get_generation_defaults(Pipeline()) == (28, 3.5)


def test_get_generation_defaults_handles_unloaded_pipeline():
    """A failed model load can still queue a request for automatic reload."""
    assert get_generation_defaults(None) == (9, 0.0)


@pytest.mark.parametrize(
    ("checkpoint_kind", "writes_config"),
    [
        ("krea", True),
        ("quantized", False),
        ("lora", False),
        ("malformed", False),
        ("cached", True),
        ("cached_malformed", True),
        ("cached_io_error", False),
        ("fallback", True),
        ("precision_mismatch", True),
        ("local_fallback", True),
        ("transport", False),
    ],
)
@pytest.mark.parametrize("krea2_variant", ["raw", "auto"])
@respx.mock
async def test_fetch_krea2_validates_header_before_writing_config(
    checkpoint_kind, writes_config, krea2_variant, tmp_path
):
    """Fetch persists only validated Krea checkpoints and reports header precision."""
    commands = {}
    bot = MagicMock()

    def slash_command(**kwargs):
        def register(command):
            commands[kwargs["name"]] = command
            return command

        return register

    bot.slash_command.side_effect = slash_command
    register_commands(bot)

    files = [
        {
            "id": 3,
            "name": "krea.safetensors",
            "sizeKB": 200,
            "type": "Model",
            "downloadUrl": "https://civitai.com/download/3",
            "metadata": {"format": "SafeTensor", "fp": "bf16"},
            "hashes": {"SHA256": "ABC123"},
            "primary": True,
        }
    ]
    if checkpoint_kind in {"fallback", "precision_mismatch", "local_fallback", "transport"}:
        files.append(
            {
                "id": 4,
                "name": "krea.safetensors",
                "sizeKB": 100,
                "type": "Model",
                "downloadUrl": "https://civitai.com/download/4",
                "metadata": {
                    "format": "SafeTensor",
                    "fp": "fp16" if checkpoint_kind == "precision_mismatch" else "bf16",
                },
                "hashes": {"SHA256": "DEF456"},
            }
        )
    version = ModelVersion.from_dict(
        {
            "id": 2,
            "modelId": 1,
            "name": "v1 Turbo",
            "baseModel": "Krea 2",
            "files": files,
        }
    )
    model = MagicMock()
    model.name = "Krea 2 Turbo Raw"
    model.type = "Checkpoint"
    model.latest_version = version
    model.versions = [version]

    status = MagicMock()
    status.edit = AsyncMock()
    ctx = MagicMock()
    ctx.defer = AsyncMock()
    ctx.followup.send = AsyncMock(return_value=status)
    ctx.bot.config.state_path = "state.toml"
    ctx.bot.config.get.return_value = {}
    ctx.bot.config.set = MagicMock()
    ctx.bot.pipeline_manager = None
    ctx.bot.civitai_client.get_model = AsyncMock(return_value=model)
    downloaded_path = tmp_path / "krea.safetensors"
    import torch
    from safetensors.torch import save_file

    dtype = torch.int8 if checkpoint_kind == "quantized" else torch.bfloat16
    malformed = checkpoint_kind in {"malformed", "cached_malformed"}
    tensors = (
        {
            "first.weight": torch.ones(1, dtype=dtype),
            "last.linear.weight": torch.ones(1, dtype=dtype),
            "blocks.0.attn.wq.weight": torch.ones(1, dtype=dtype),
        }
        if checkpoint_kind != "lora"
        else {"lora_unet_blocks_0_attn_wq.alpha": torch.ones(1, dtype=torch.float16)}
    )
    if malformed:
        downloaded_path.write_bytes(b"not a safetensor")
    elif checkpoint_kind == "lora":
        save_file(tensors, downloaded_path)
    elif checkpoint_kind == "krea":
        tensors["last.norm.scale"] = torch.ones(1, dtype=torch.float32)
        save_file(tensors, downloaded_path)
    else:
        save_file(tensors, downloaded_path)

    header_kind = (
        "krea"
        if malformed or checkpoint_kind in {"cached", "precision_mismatch"}
        else checkpoint_kind
    )
    header_dtype = "I8" if header_kind == "quantized" else "BF16"
    header_keys = (
        ["lora_unet_blocks_0_attn_wq.alpha"]
        if header_kind == "lora"
        else ["first.weight", "last.linear.weight", "blocks.0.attn.wq.weight"]
    )
    header = {
        key: {"dtype": header_dtype, "shape": [1], "data_offsets": [0, 2]} for key in header_keys
    }
    header_client = None
    header_route = None
    if checkpoint_kind == "krea":
        contents = downloaded_path.read_bytes()
        header_size = int.from_bytes(contents[:8], "little")
        header_route = respx.get("https://civitai.com/download/3")
        header_route.side_effect = [
            httpx.Response(
                206,
                content=contents[:8],
                headers={"Content-Range": f"bytes 0-7/{len(contents)}"},
            ),
            httpx.Response(
                206,
                content=contents[: 8 + header_size],
                headers={"Content-Range": f"bytes 0-{7 + header_size}/{len(contents)}"},
            ),
        ]
        header_client = CivitaiClient(cache_dir=tmp_path)
        ctx.bot.civitai_client.get_safetensor_header = header_client.get_safetensor_header
    elif checkpoint_kind in {"fallback", "precision_mismatch"}:
        first_dtype = "F16" if checkpoint_kind == "precision_mismatch" else "BF16"
        ctx.bot.civitai_client.get_safetensor_header = AsyncMock(
            side_effect=[
                (
                    {
                        key: {
                            "dtype": first_dtype,
                            "shape": [1],
                            "data_offsets": [0, 2],
                        }
                        for key in header_keys
                    }
                    if checkpoint_kind == "precision_mismatch"
                    else {
                        "lora.alpha": {
                            "dtype": "BF16",
                            "shape": [1],
                            "data_offsets": [0, 2],
                        }
                    }
                ),
                header,
            ]
        )
    elif checkpoint_kind == "local_fallback":
        ctx.bot.civitai_client.get_safetensor_header = AsyncMock(return_value=header)
    elif checkpoint_kind == "transport":
        ctx.bot.civitai_client.get_safetensor_header = AsyncMock(
            side_effect=CivitaiError("header request failed")
        )
    else:
        ctx.bot.civitai_client.get_safetensor_header = AsyncMock(return_value=header)
    ctx.bot.civitai_client.cache.get.return_value = (
        downloaded_path if checkpoint_kind.startswith("cached") else None
    )

    async def download_model_version(*args, **kwargs):
        if checkpoint_kind == "cached_malformed":
            save_file(
                {
                    "first.weight": torch.ones(1, dtype=torch.bfloat16),
                    "last.linear.weight": torch.ones(1, dtype=torch.bfloat16),
                    "blocks.0.attn.wq.weight": torch.ones(1, dtype=torch.bfloat16),
                },
                downloaded_path,
            )
        elif checkpoint_kind == "local_fallback":
            if kwargs["model_file"].id == 3:
                downloaded_path.write_bytes(b"not a safetensor")
            else:
                save_file(
                    {
                        "first.weight": torch.ones(1, dtype=torch.bfloat16),
                        "last.linear.weight": torch.ones(1, dtype=torch.bfloat16),
                        "blocks.0.attn.wq.weight": torch.ones(1, dtype=torch.bfloat16),
                    },
                    downloaded_path,
                )
        return downloaded_path

    ctx.bot.civitai_client.download_model_version = AsyncMock(side_effect=download_model_version)

    with (
        patch("oneiro.discord.commands.DevicePolicy.auto_detect") as auto_detect,
        patch(
            "oneiro.discord.commands.get_krea2_checkpoint_precision",
            wraps=get_krea2_checkpoint_precision,
        ) as inspect_local_precision,
    ):
        auto_detect.return_value.dtype = "bfloat16"
        if checkpoint_kind == "cached_io_error":
            inspect_local_precision.side_effect = OSError("cached checkpoint read failed")
        await commands["fetch"](
            ctx,
            "https://civitai.com/models/1",
            precision="bf16" if checkpoint_kind == "precision_mismatch" else "auto",
            krea2_variant=krea2_variant,
        )
    if header_client:
        await header_client.close()

    assert ctx.bot.config.set.called is writes_config
    if writes_config:
        if checkpoint_kind == "cached":
            inspect_local_precision.assert_called_once_with(downloaded_path)
            ctx.bot.civitai_client.download_model_version.assert_not_awaited()
            ctx.bot.civitai_client.get_safetensor_header.assert_not_awaited()
        else:
            expected_downloads = 2 if checkpoint_kind == "local_fallback" else 1
            assert ctx.bot.civitai_client.download_model_version.await_count == expected_downloads
        if checkpoint_kind == "krea":
            assert header_route is not None and header_route.call_count == 2
        elif checkpoint_kind != "cached":
            expected_calls = (
                2 if checkpoint_kind in {"fallback", "precision_mismatch", "local_fallback"} else 1
            )
            assert ctx.bot.civitai_client.get_safetensor_header.await_count == expected_calls
        if checkpoint_kind in {"fallback", "precision_mismatch", "local_fallback"}:
            selected = ctx.bot.civitai_client.download_model_version.call_args.kwargs["model_file"]
            assert selected.id == 4
        checkpoint_config = ctx.bot.config.set.call_args.kwargs["value"]
        expected_repo, expected_variant, expected_steps, expected_guidance = (
            ("krea/Krea-2-Raw", "raw", 28, 4.5)
            if krea2_variant == "raw"
            else ("krea/Krea-2-Turbo", "turbo", 8, 0.0)
        )
        assert checkpoint_config["krea2_component_repo"] == expected_repo
        assert checkpoint_config["component_repo"] == expected_repo
        assert checkpoint_config["family"] == "krea2"
        assert checkpoint_config["variant"] == expected_variant
        assert checkpoint_config["civitai_model_id"] == 1
        assert checkpoint_config["civitai_version_id"] == 2
        assert not {"pipeline_class", "sequential_cpu_offload"} & checkpoint_config.keys()
        assert checkpoint_config["steps"] == expected_steps
        assert checkpoint_config["guidance_scale"] == expected_guidance
        embed = status.edit.call_args.kwargs["embed"]
        assert next(field.value for field in embed.fields if field.name == "Precision") == "`bf16`"
        recipe = next(field.value for field in embed.fields if field.name == "Krea 2 Recipe")
        assert expected_repo in recipe
        assert f"{expected_steps} steps" in recipe
        assert f"guidance {expected_guidance:g}" in recipe

        manager = PipelineManager(ctx.bot.config)
        manager.pipeline = CivitaiCheckpointPipeline()
        await manager.pipeline.resolve_config(checkpoint_config, None)
        manager.current_model = "fetched-krea"
        ctx.bot.pipeline_manager = manager
        ctx.bot.content_filter = None
        ctx.bot.config.get.side_effect = lambda *keys, default=None: (
            checkpoint_config if keys == ("models", "fetched-krea") else {}
        )
        queue_result = MagicMock(status=QueueStatus.QUEUED, position=1)
        ctx.bot.generation_queue.add = MagicMock(return_value=queue_result)
        ctx.author.id = 1
        lora_result = MagicMock(configs=[], warnings=[], auto_detected=False)

        with (
            patch(
                "oneiro.discord.commands.resolve_loras",
                new=AsyncMock(return_value=lora_result),
            ),
            patch(
                "oneiro.discord.commands.create_dream_callbacks",
                return_value=(MagicMock(), MagicMock(), MagicMock()),
            ),
        ):
            await commands["dream"](ctx, "test prompt")

        request = ctx.bot.generation_queue.add.call_args.kwargs["request"]
        assert "steps" not in request and "guidance_scale" not in request

        operator_config = {
            key: value
            for key, value in checkpoint_config.items()
            if key not in {"steps", "guidance_scale"}
        }
        ctx.bot.config.get.side_effect = lambda *keys, default=None: (
            operator_config if keys == ("models", "fetched-krea") else {}
        )
        ctx.bot.generation_queue.add.reset_mock()
        with (
            patch(
                "oneiro.discord.commands.resolve_loras",
                new=AsyncMock(return_value=lora_result),
            ),
            patch(
                "oneiro.discord.commands.create_dream_callbacks",
                return_value=(MagicMock(), MagicMock(), MagicMock()),
            ),
        ):
            await commands["dream"](ctx, "test prompt")
        operator_request = ctx.bot.generation_queue.add.call_args.kwargs["request"]
        assert "steps" not in operator_request and "guidance_scale" not in operator_request
    elif checkpoint_kind == "cached_io_error":
        ctx.bot.civitai_client.download_model_version.assert_not_awaited()
        ctx.bot.civitai_client.get_safetensor_header.assert_not_awaited()
        ctx.bot.civitai_client.cache.remove.assert_not_called()
        failure = ctx.followup.send.await_args_list[-1]
        assert "OSError: cached checkpoint read failed" in failure.kwargs["content"]
    elif checkpoint_kind in {"quantized", "lora", "transport"}:
        ctx.bot.civitai_client.download_model_version.assert_not_awaited()
        ctx.bot.civitai_client.get_safetensor_header.assert_awaited_once()
        if checkpoint_kind == "quantized":
            failure = ctx.followup.send.await_args_list[-1].kwargs["content"]
            assert "krea.safetensors (bf16, file 3)" in failure
            assert "I8" in failure
    else:
        ctx.bot.civitai_client.download_model_version.assert_awaited_once()
        ctx.bot.civitai_client.get_safetensor_header.assert_awaited_once()
        assert not downloaded_path.exists()
        assert ctx.bot.civitai_client.cache.remove.call_count == 1
        ctx.bot.civitai_client.cache.remove.assert_called_with("ABC123")


class TestValidateLoraWeight:
    """Tests for validate_lora_weight function."""

    def test_valid_weight_zero(self):
        """Weight 0.0 is valid."""
        validate_lora_weight(0.0, "test-lora")  # Should not raise

    def test_valid_weight_one(self):
        """Weight 1.0 is valid."""
        validate_lora_weight(1.0, "test-lora")  # Should not raise

    def test_valid_weight_max(self):
        """Weight at MAX_LORA_WEIGHT is valid."""
        validate_lora_weight(MAX_LORA_WEIGHT, "test-lora")  # Should not raise

    def test_valid_weight_min(self):
        """Weight at MIN_LORA_WEIGHT is valid."""
        validate_lora_weight(MIN_LORA_WEIGHT, "test-lora")  # Should not raise

    def test_valid_weight_negative(self):
        """Negative weight within range is valid."""
        validate_lora_weight(-1.5, "test-lora")  # Should not raise

    def test_invalid_weight_too_high(self):
        """Weight above MAX_LORA_WEIGHT raises ValueError."""
        with pytest.raises(ValueError, match="out of range"):
            validate_lora_weight(2.5, "test-lora")

    def test_invalid_weight_too_low(self):
        """Weight below MIN_LORA_WEIGHT raises ValueError."""
        with pytest.raises(ValueError, match="out of range"):
            validate_lora_weight(-3.0, "test-lora")

    def test_invalid_weight_extreme(self):
        """Extremely large weight raises ValueError."""
        with pytest.raises(ValueError, match="out of range"):
            validate_lora_weight(100.0, "test-lora")

    def test_error_message_includes_lora_name(self):
        """Error message includes the LoRA name."""
        with pytest.raises(ValueError, match="my-custom-lora"):
            validate_lora_weight(5.0, "my-custom-lora")

    def test_error_message_includes_weight(self):
        """Error message includes the invalid weight value."""
        with pytest.raises(ValueError, match="5.0"):
            validate_lora_weight(5.0, "test-lora")


class TestParseLoraParam:
    """Tests for parse_lora_param function."""

    def test_empty_string(self):
        """Empty string returns empty list."""
        assert parse_lora_param("") == []

    def test_single_lora_name_only(self):
        """Single LoRA name without weight defaults to 1.0."""
        result = parse_lora_param("my-lora")
        assert result == [("my-lora", 1.0)]

    def test_single_lora_with_weight(self):
        """Single LoRA with weight parses correctly."""
        result = parse_lora_param("my-lora:0.8")
        assert result == [("my-lora", 0.8)]

    def test_civitai_id_only(self):
        """Civitai ID without weight defaults to 1.0."""
        result = parse_lora_param("civitai:12345")
        assert result == [("civitai:12345", 1.0)]

    def test_civitai_id_with_weight(self):
        """Civitai ID with weight parses correctly."""
        result = parse_lora_param("civitai:12345:0.7")
        assert result == [("civitai:12345", 0.7)]

    def test_multiple_loras(self):
        """Multiple comma-separated LoRAs parse correctly."""
        result = parse_lora_param("lora1:0.8,lora2:0.5")
        assert result == [("lora1", 0.8), ("lora2", 0.5)]

    def test_multiple_loras_mixed_formats(self):
        """Multiple LoRAs with mixed formats parse correctly."""
        result = parse_lora_param("my-lora,civitai:12345:0.7,another:0.5")
        assert result == [
            ("my-lora", 1.0),
            ("civitai:12345", 0.7),
            ("another", 0.5),
        ]

    def test_spaces_trimmed(self):
        """Spaces around entries are trimmed."""
        result = parse_lora_param("  lora1:0.8  ,  lora2:0.5  ")
        assert result == [("lora1", 0.8), ("lora2", 0.5)]

    def test_invalid_weight_falls_back_to_name(self):
        """Non-numeric weight treats whole thing as name."""
        result = parse_lora_param("lora-with-invalid:abc")
        assert result == [("lora-with-invalid:abc", 1.0)]

    def test_negative_weight_valid(self):
        """Negative weight within range is accepted."""
        result = parse_lora_param("my-lora:-1.5")
        assert result == [("my-lora", -1.5)]

    def test_weight_at_max_bound(self):
        """Weight at maximum bound is accepted."""
        result = parse_lora_param("my-lora:2.0")
        assert result == [("my-lora", 2.0)]

    def test_weight_at_min_bound(self):
        """Weight at minimum bound is accepted."""
        result = parse_lora_param("my-lora:-2.0")
        assert result == [("my-lora", -2.0)]

    def test_weight_exceeds_max_raises(self):
        """Weight exceeding maximum raises ValueError."""
        with pytest.raises(ValueError, match="out of range"):
            parse_lora_param("my-lora:2.5")

    def test_weight_below_min_raises(self):
        """Weight below minimum raises ValueError."""
        with pytest.raises(ValueError, match="out of range"):
            parse_lora_param("my-lora:-3.0")

    def test_civitai_weight_exceeds_max_raises(self):
        """Civitai LoRA weight exceeding maximum raises ValueError."""
        with pytest.raises(ValueError, match="out of range"):
            parse_lora_param("civitai:12345:5.0")

    def test_civitai_weight_below_min_raises(self):
        """Civitai LoRA weight below minimum raises ValueError."""
        with pytest.raises(ValueError, match="out of range"):
            parse_lora_param("civitai:12345:-10.0")

    def test_error_message_includes_lora_name(self):
        """Error for invalid weight includes LoRA name."""
        with pytest.raises(ValueError, match="test-lora"):
            parse_lora_param("test-lora:10.0")

    def test_mixed_valid_and_invalid_raises_on_invalid(self):
        """Parsing stops with error when invalid weight encountered."""
        with pytest.raises(ValueError, match="out of range"):
            parse_lora_param("valid-lora:0.8,invalid-lora:100.0")

    def test_empty_parts_ignored(self):
        """Empty parts from multiple commas are ignored."""
        result = parse_lora_param("lora1,,lora2")
        assert result == [("lora1", 1.0), ("lora2", 1.0)]
