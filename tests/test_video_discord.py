"""Offline /video command, queue admission and Pycord message serialization."""

import json
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, Mock

import discord
import pytest

from oneiro.app import OneiroBot
from oneiro.config import Config
from oneiro.discord.handlers import handle_reaction_delete
from oneiro.discord.video import register_video_command
from oneiro.filters import ContentFilter
from oneiro.pipelines import PipelineManager
from oneiro.pipelines.video import VideoGenerationResult, VideoRequest
from oneiro.queue import GenerationQueue


@pytest.fixture
async def ctx(base_config_file: Path) -> Any:
    """Register before loading the configuration, as in create_app."""
    bot = OneiroBot()
    register_video_command(bot)
    with base_config_file.open("a") as config:
        config.write('[video]\ndefault_model="custom"\n[video.models.custom]\ntype="wan"\n')
        config.write('[video.models.h3]\ntype="minimax-h3"\n')
    bot.config = Config(base_config_file)
    bot.config.load()
    bot.content_filter = ContentFilter(bot.config)
    bot.pipeline_manager = PipelineManager(bot.config)
    bot.generation_queue = GenerationQueue(max_per_user=1)
    bot.generation_queue.add = Mock(wraps=bot.generation_queue.add)
    return SimpleNamespace(
        bot=bot,
        command=bot.pending_application_commands[0],
        author=SimpleNamespace(id=17, name="requester"),
        defer=AsyncMock(),
        respond=AsyncMock(),
        followup=SimpleNamespace(send=AsyncMock()),
        channel=SimpleNamespace(send=AsyncMock()),
        app_permissions=discord.Permissions.all(),
        guild=SimpleNamespace(filesize_limit=50 * 1024 * 1024),
        attachment_size_limit=100 * 1024 * 1024,
        interaction=SimpleNamespace(created_at=discord.utils.utcnow()),
    )


def _upload(data: bytes, filename: str, content_type: str | None = None) -> Any:
    return SimpleNamespace(
        size=len(data),
        filename=filename,
        content_type=content_type,
        read=AsyncMock(return_value=data),
    )


def _image(data: bytes) -> Any:
    return _upload(data, "upload.png", "image/png")


async def test_video_command_serializes_and_completes_video_models(ctx: Any) -> None:
    payload = ctx.command.to_dict()
    options = {item["name"]: item for item in payload["options"]}
    assert payload["name"] == "video"
    assert [name for name, item in options.items() if item["required"]] == ["prompt"]
    assert options["model"]["autocomplete"]
    assert (options["duration"]["min_value"], options["duration"]["max_value"]) == (5, 15)
    assert {name for name, item in options.items() if item["type"] == 11} == {
        "image",
        "last_image",
        *(f"reference_{i}" for i in range(1, 10)),
        *(f"video_{i}" for i in range(1, 4)),
        *(f"audio_{i}" for i in range(1, 4)),
    }
    model = next(item for item in ctx.command.options if item.name == "model")
    assert await model.autocomplete(SimpleNamespace(bot=ctx.bot, value="H")) == ["h3"]


async def test_ordered_references_and_bot_upload_limit(ctx: Any) -> None:
    await ctx.command(
        ctx,
        "waves",
        model="h3",
        duration=6,
        aspect_ratio="9:16",
        seed=21,
        reference_9=_image(b"last"),
        reference_1=_image(b"first"),
        reference_3=_image(b"middle"),
        video_3=_upload(b"v3", "third.MOV"),
        audio_2=_upload(b"a2", "second.wav"),
        video_1=_upload(b"v1", "first.webm"),
        audio_1=_upload(b"a1", "first", "audio/ogg; codecs=opus"),
    )
    ctx.defer.assert_awaited_once_with(ephemeral=True)
    queued = ctx.bot.generation_queue.add.call_args.kwargs
    assert queued["request"] == VideoRequest(
        prompt="waves",
        model="h3",
        duration=6,
        aspect_ratio="9:16",
        seed=21,
        references=(b"first", b"middle", b"last"),
        video_references=(b"v1", b"v3"),
        audio_references=(b"a1", b"a2"),
        max_bytes=ctx.guild.filesize_limit,
    )
    assert ctx.bot.generation_queue.user_count(ctx.author.id) == 1
    await ctx.command(ctx, "one more")
    assert "pending" in ctx.followup.send.await_args.args[0]
    assert ctx.followup.send.await_args.kwargs["ephemeral"]
    assert ctx.bot.generation_queue.size == 1


@pytest.mark.parametrize("case", ["total", "audio size", "video size", "audio type", "video type"])
async def test_rejects_multimodal_uploads_before_downloads(ctx: Any, case: str) -> None:
    image = _image(b"x")
    video = _upload(b"y", "v.mp4")
    audio = _upload(b"z", "a.m4a")
    limit = 25 * 1024 * 1024
    if case == "total":
        image.size = video.size = limit
    elif case == "audio size":
        audio.size = limit + 1
    elif case == "video size":
        video.size = limit + 1
    elif case == "audio type":
        audio.filename = "wrong.mp4"
    else:
        video.filename = "wrong.wav"
    await ctx.command(ctx, "waves", model="h3", reference_1=image, video_3=video, audio_3=audio)
    for item in (image, video, audio):
        item.read.assert_not_awaited()
    assert ctx.bot.generation_queue.size == 0
    error = ctx.followup.send.await_args
    assert error.kwargs["ephemeral"]
    assert ("50 MiB" if case == "total" else case.split()[0]) in error.args[0]


async def test_audio_only_rejection_uses_presence_before_download(ctx: Any) -> None:
    audio = _upload(b"private", "voice.mp3")

    await ctx.command(ctx, "waves", model="h3", audio_2=audio)
    audio.read.assert_not_awaited()
    assert ctx.bot.generation_queue.size == 0
    assert "image or video" in ctx.followup.send.await_args.args[0]


async def test_keyframe_roles_and_interaction_limit(ctx: Any) -> None:
    ctx.attachment_size_limit = 10 * 1024 * 1024
    await ctx.command(ctx, "rise", model="h3", image=_image(b"start"), last_image=_image(b"end"))
    request = ctx.bot.generation_queue.add.call_args.kwargs["request"]
    assert (request.image, request.last_image, request.references) == (b"start", b"end", ())
    assert request.max_bytes == ctx.attachment_size_limit


@pytest.mark.parametrize("case", ["blocked", "permissions", "workflow", "size", "type"])
async def test_rejections_precede_all_downloads(ctx: Any, case: str) -> None:
    first, last = _image(b"a"), _image(b"b")
    if case == "permissions":
        ctx.app_permissions.attach_files = False
    elif case == "size":
        last.size = 26 * 1024 * 1024
    elif case == "type":
        last.filename, last.content_type = "clip.mp4", "video/mp4"
    await ctx.command(
        ctx,
        "banned" if case == "blocked" else "waves",
        model=None if case == "workflow" else "h3",
        image=first,
        last_image=last,
    )
    first.read.assert_not_awaited()
    last.read.assert_not_awaited()
    assert ctx.bot.generation_queue.size == 0
    response = ctx.respond if case == "blocked" else ctx.followup.send
    assert response.await_args.kwargs["ephemeral"]


async def test_expired_interaction_delivers_spoiler_and_reaction_delete(ctx: Any) -> None:
    """Exercise actual Message.send/edit multipart and replay its card for reaction deletion."""
    state = ctx.bot._connection
    author = {"id": "1", "username": "bot", "discriminator": "0", "avatar": None}
    state.user = discord.ClientUser(state=state, data=author)
    ctx.channel = discord.PartialMessageable(state=state, id=10)
    ctx.bot.get_channel = lambda _: ctx.channel
    message = {
        "id": "20",
        "channel_id": "10",
        "author": author,
        "type": 0,
        "timestamp": "2026-10-22T00:00:00+00:00",
        "edited_timestamp": None,
        "tts": False,
        "pinned": False,
        "mention_everyone": False,
        "mentions": [],
        "mention_roles": [],
        "embeds": [],
        "attachments": [],
        "content": "Generating...",
    }
    state.http.request = AsyncMock(return_value=message)
    await ctx.command(ctx, "waves")
    queued = ctx.bot.generation_queue.add.call_args.kwargs
    assert queued["request"].model == "custom"
    ctx.interaction.created_at -= timedelta(hours=1)
    ctx.followup.send.reset_mock()
    await queued["on_position_update"](2)
    await queued["on_start"]()
    await queued["callback"](
        VideoGenerationResult(
            data=b"mp4 bytes",
            prompt="waves @everyone",
            model_name="rendered-model",
            seed=456,
            width=960,
            height=544,
            fps=16,
            num_frames=81,
            has_audio=True,
            workflow="text2video",
        )
    )
    ctx.followup.send.assert_not_awaited()
    edit, reaction = state.http.request.await_args_list[-2:]
    assert edit.args[0].method == "PATCH"
    assert reaction.args[0].method == "PUT" and "reactions" in reaction.args[0].path
    form = edit.kwargs["form"]
    payload = json.loads(form[0]["value"])
    assert payload["flags"] & (1 << 15)
    assert not payload["allowed_mentions"]["parse"]
    assert form[1]["filename"] == "SPOILER_video.mp4"
    assert form[1]["value"].getvalue() == b"mp4 bytes"
    components = payload["components"][0]["components"]
    gallery = next(item for item in components if item["type"] == 12)
    assert gallery["items"][0]["spoiler"]
    assert gallery["items"][0]["media"]["url"] == "attachment://SPOILER_video.mp4"
    text = "\n".join(item["content"] for item in components if item["type"] == 10)
    for detail in (
        "AI-generated",
        "rendered-model",
        "456",
        "960×544",
        "5.06s",
        "81 frames",
        "16 fps",
        "with audio",
    ):
        assert detail in text

    # Discord omits attachments consumed by a media gallery when fetching the message.
    message.update(content="", flags=payload["flags"], components=payload["components"])
    event = discord.RawReactionActionEvent(
        {"message_id": "20", "channel_id": "10", "user_id": "17"},
        discord.PartialEmoji(name="❌"),
        "REACTION_ADD",
    )
    await handle_reaction_delete(ctx.bot, event)
    assert state.http.request.await_args.args[0].method == "DELETE"


async def test_deleted_status_reposts_with_fresh_upload(ctx: Any) -> None:
    await ctx.command(ctx, "waves")
    queued = ctx.bot.generation_queue.add.call_args.kwargs
    await queued["on_start"]()
    status = ctx.channel.send.return_value
    status.edit.side_effect = discord.NotFound(
        SimpleNamespace(status=404, reason="Not Found"), "Unknown Message"
    )
    await queued["callback"](
        VideoGenerationResult(
            b"movie", "waves", "custom", 12, 960, 544, 16, 81, False, "text2video"
        )
    )
    upload = ctx.channel.send.await_args.kwargs["files"][0]
    assert upload is not status.edit.await_args.kwargs["files"][0]
    assert upload.fp.read() == b"movie"
    ctx.followup.send.assert_awaited_once()


@pytest.mark.parametrize("expired", [False, True])
async def test_failure_redaction_and_private_trace_before_expiry(ctx: Any, expired: bool) -> None:
    await ctx.command(ctx, "waves")
    queued = ctx.bot.generation_queue.add.call_args.kwargs
    await queued["on_start"]()
    if expired:
        ctx.interaction.created_at -= timedelta(hours=1)
    ctx.followup.send.reset_mock()
    await queued["callback"](RuntimeError("render failed ?token=secret"))
    public = ctx.channel.send.return_value.edit.await_args.kwargs["content"]
    assert "Video generation failed" in public
    assert "render failed" not in public and "secret" not in public
    if expired:
        ctx.followup.send.assert_not_awaited()
    else:
        details = ctx.followup.send.await_args.kwargs
        assert details["ephemeral"] and "RuntimeError" in details["content"]
        assert "secret" not in details["content"]
