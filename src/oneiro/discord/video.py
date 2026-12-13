"""Discord admission and long-lived bot delivery for local video generation."""

from dataclasses import replace
from itertools import islice
from typing import TYPE_CHECKING

import discord
from discord import option

from oneiro.discord.handlers import (
    GenerationDelivery,
    _sanitize_error_text,
    acknowledge_generation,
    defer_generation,
    format_exception_response,
    validate_image_attachment,
)
from oneiro.pipelines.base import MAX_INPUT_IMAGE_BYTES
from oneiro.pipelines.video import VideoGenerationResult, VideoRequest

if TYPE_CHECKING:
    from oneiro.app import OneiroBot


_MAX_TOTAL_BYTES = 50 * 1024 * 1024
_MEDIA_TYPES = {
    "video": (
        (".mp4", ".webm", ".mov"),
        {"video/mp4", "video/webm", "video/quicktime"},
    ),
    "audio": (
        (".wav", ".flac", ".m4a", ".mp3", ".ogg"),
        {
            "audio/wav",
            "audio/x-wav",
            "audio/flac",
            "audio/x-flac",
            "audio/mp4",
            "audio/x-m4a",
            "audio/mpeg",
            "audio/ogg",
        },
    ),
}


def _validate_attachment(kind: str, label: str, attachment: discord.Attachment) -> str | None:
    """Apply the same per-file limit to images, audio and video."""
    if kind not in _MEDIA_TYPES:
        return validate_image_attachment(attachment, label)
    if attachment.size > MAX_INPUT_IMAGE_BYTES:
        return f"❌ {label} must be {MAX_INPUT_IMAGE_BYTES // (1024 * 1024)} MiB or smaller."
    extensions, mime_types = _MEDIA_TYPES[kind]
    mime_type = (attachment.content_type or "").partition(";")[0].lower()
    if mime_type not in mime_types and not attachment.filename.lower().endswith(extensions):
        return f"❌ {label} must be one of: {', '.join(extensions)}."
    return None


async def _read_attachments(
    ctx: discord.ApplicationContext,
    request: VideoRequest,
    groups: dict[str, tuple[discord.Attachment | None, ...]],
) -> VideoRequest | None:
    """Check all upload metadata before downloading the first byte, retaining slot order."""
    total = 0
    uploads: list[tuple[str, str, discord.Attachment]] = []
    for kind, slots in groups.items():
        for index, item in enumerate(slots, 1):
            if item is None:
                continue
            label = kind if len(slots) == 1 else f"{kind} {index}"
            error = _validate_attachment(kind, label, item)
            if error:
                await ctx.followup.send(error, ephemeral=True)
                return None
            total += item.size
            if total > _MAX_TOTAL_BYTES:
                await ctx.followup.send("❌ Attachments must total 50 MiB or less.", ephemeral=True)
                return None
            uploads.append((kind, label, item))
    if not uploads:
        return request

    inputs: dict[str, list[bytes]] = {kind: [] for kind in groups}
    for kind, label, item in uploads:
        try:
            inputs[kind].append(await item.read())
        except Exception as error:
            await ctx.followup.send(
                **format_exception_response(f"❌ Failed to read {label}", error), ephemeral=True
            )
            return None
    return replace(
        request,
        image=inputs["image"][0] if inputs["image"] else None,
        last_image=inputs["last image"][0] if inputs["last image"] else None,
        references=tuple(inputs["reference"]),
        video_references=tuple(inputs["video"]),
        audio_references=tuple(inputs["audio"]),
    )


async def _model_choices(ctx: discord.AutocompleteContext) -> list[str]:
    """Suggest configured video profiles, including changes since registration."""
    if ctx.bot.config is None:
        return []
    models = ctx.bot.config.get("video", "models", default={})
    if not isinstance(models, dict):
        return []
    prefix = (ctx.value or "").lower()
    matches = (
        name
        for name, profile in models.items()
        if isinstance(profile, dict) and name.lower().startswith(prefix)
    )
    return list(islice(matches, 25))


def _video_card(result: VideoGenerationResult, author: str) -> discord.ui.DesignerView:
    """Display the encoded output's metadata, not the requested duration or seed."""
    duration = result.num_frames / result.fps
    audio = "with audio" if result.has_audio else "silent"
    card = discord.ui.Container(colour=discord.Colour.purple())
    card.add_item(
        discord.ui.TextDisplay(f"## AI-generated video\n**Prompt:**\n{result.prompt[:1024]}")
    )
    card.add_item(
        discord.ui.TextDisplay(
            f"**Model:** `{result.model_name[:128]}` · **Workflow:** {result.workflow}\n"
            f"**Size:** {result.width}×{result.height} · **Seed:** {result.seed}\n"
            f"**Duration:** {duration:.2f}s · {result.num_frames} frames at {result.fps} fps · {audio}"
        )
    )
    card.add_item(
        discord.ui.MediaGallery(
            discord.MediaGalleryItem(
                "attachment://SPOILER_video.mp4", description="AI-generated video", spoiler=True
            )
        )
    )
    card.add_item(discord.ui.TextDisplay(f"-# Requested by {author[:128]} • React ❌ to delete"))
    return discord.ui.DesignerView(card, timeout=None, store=False)


def register_video_command(bot: "OneiroBot") -> None:
    """Register /video before the bot loads its configuration."""

    @bot.slash_command(
        name="video", description="Generate a video from a prompt and optional images"
    )
    @option("prompt", str, description="Describe the video and motion", required=True)
    @option("model", str, description="Video model", autocomplete=_model_choices)
    @option(
        "duration", int, description="Duration in seconds (default: 5)", min_value=5, max_value=15
    )
    @option("aspect_ratio", str, description="Output aspect ratio", choices=["16:9", "9:16", "1:1"])
    @option("seed", int, description="Random seed (-1 for random)", min_value=-1)
    @option("image", discord.Attachment, description="First frame (instead of references)")
    @option("last_image", discord.Attachment, description="Last frame (H3 also allows last only)")
    @option(
        "reference_1", discord.Attachment, description="Reference image 1 (instead of keyframes)"
    )
    @option("reference_2", discord.Attachment, description="Reference image 2")
    @option("reference_3", discord.Attachment, description="Reference image 3")
    @option("reference_4", discord.Attachment, description="Reference image 4")
    @option("reference_5", discord.Attachment, description="Reference image 5")
    @option("reference_6", discord.Attachment, description="Reference image 6")
    @option("reference_7", discord.Attachment, description="Reference image 7")
    @option("reference_8", discord.Attachment, description="Reference image 8")
    @option("reference_9", discord.Attachment, description="Reference image 9")
    @option("video_1", discord.Attachment, description="Reference video 1 (MP4, WebM, MOV)")
    @option("video_2", discord.Attachment, description="Reference video 2")
    @option("video_3", discord.Attachment, description="Reference video 3")
    @option(
        "audio_1", discord.Attachment, description="Reference audio 1 (WAV, FLAC, M4A, MP3, OGG)"
    )
    @option("audio_2", discord.Attachment, description="Reference audio 2")
    @option("audio_3", discord.Attachment, description="Reference audio 3")
    async def video(
        ctx: discord.ApplicationContext,
        prompt: str,
        model: str | None = None,
        duration: int = 5,
        aspect_ratio: str = "16:9",
        seed: int = -1,
        image: discord.Attachment | None = None,
        last_image: discord.Attachment | None = None,
        reference_1: discord.Attachment | None = None,
        reference_2: discord.Attachment | None = None,
        reference_3: discord.Attachment | None = None,
        reference_4: discord.Attachment | None = None,
        reference_5: discord.Attachment | None = None,
        reference_6: discord.Attachment | None = None,
        reference_7: discord.Attachment | None = None,
        reference_8: discord.Attachment | None = None,
        reference_9: discord.Attachment | None = None,
        video_1: discord.Attachment | None = None,
        video_2: discord.Attachment | None = None,
        video_3: discord.Attachment | None = None,
        audio_1: discord.Attachment | None = None,
        audio_2: discord.Attachment | None = None,
        audio_3: discord.Attachment | None = None,
    ) -> None:
        """Validate the workflow and all upload metadata before downloading any attachment."""
        queue = ctx.bot.generation_queue
        manager = ctx.bot.pipeline_manager
        config = ctx.bot.config
        if queue is None or manager is None or config is None:
            await ctx.respond("❌ Bot is still initializing, please wait...", ephemeral=True)
            return
        if ctx.bot.content_filter is not None:
            allowed, word = ctx.bot.content_filter.check(prompt)
            if not allowed:
                await ctx.respond(
                    f"❌ Your prompt contains a blocked word: `{word}`", ephemeral=True
                )
                return

        if not await defer_generation(ctx):
            return

        references = (
            reference_1,
            reference_2,
            reference_3,
            reference_4,
            reference_5,
            reference_6,
            reference_7,
            reference_8,
            reference_9,
        )
        videos = (video_1, video_2, video_3)
        audio = (audio_1, audio_2, audio_3)
        # The interaction limit can include a user's Nitro boost; a bot send cannot.
        limit = ctx.guild.filesize_limit if ctx.guild else 10 * 1024 * 1024
        request = VideoRequest(
            prompt=prompt,
            model=model or config.get("video", "default_model", default="wan"),
            duration=duration,
            aspect_ratio=aspect_ratio,
            seed=seed,
            image=b"" if image is not None else None,
            last_image=b"" if last_image is not None else None,
            references=tuple(b"" for item in references if item is not None),
            video_references=tuple(b"" for item in videos if item is not None),
            audio_references=tuple(b"" for item in audio if item is not None),
            max_bytes=min(limit, ctx.attachment_size_limit or limit),
        )
        try:
            manager.validate_video_request(request)
        except ValueError as error:
            await ctx.followup.send(f"❌ {_sanitize_error_text(str(error))}"[:2000], ephemeral=True)
            return
        except Exception as error:
            await ctx.followup.send(
                **format_exception_response("❌ Failed to validate video request", error),
                ephemeral=True,
            )
            return

        loaded = await _read_attachments(
            ctx,
            request,
            {
                "image": (image,),
                "last image": (last_image,),
                "reference": references,
                "video": videos,
                "audio": audio,
            },
        )
        if loaded is None:
            return
        delivery = GenerationDelivery(ctx, "video")

        async def on_complete(result: VideoGenerationResult | Exception) -> None:
            if isinstance(result, Exception):
                prefix = "❌ Video generation failed"
                await delivery.failure(prefix, f"{prefix} for **{ctx.author.name}**.", result)
                return
            await delivery.publish(
                _video_card(result, ctx.author.name),
                [("SPOILER_video.mp4", result.data, "AI-generated video")],
            )

        queued = queue.add(
            user_id=ctx.author.id,
            request=loaded,
            callback=on_complete,
            on_start=delivery.on_start,
            on_position_update=delivery.on_position_update,
        )
        await acknowledge_generation(ctx, queued)
