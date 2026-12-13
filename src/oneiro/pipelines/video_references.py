"""Decode untrusted Discord attachments into in-memory H3 media references."""

import io
import math
from fractions import Fraction

import av
import numpy as np
import torch
from diffusers.modular_pipelines.minimax_h3 import MiniMaxH3AudioReference, MiniMaxH3VideoReference

from oneiro.pipelines.base import MAX_INPUT_IMAGE_BYTES
from oneiro.pipelines.video import VideoRequest

_SAMPLE_RATE = 32_000
_MAX_SECONDS = 15
_MAX_PIXELS = 1920 * 1080
# FFmpeg aligns width to at most 64 pixels. At 1:4 the tallest allowed
# frame is sqrt(4 * max_pixels) rows. Only the decoder gets this headroom.
_MAX_DECODE_PIXELS = _MAX_PIXELS + 63 * math.isqrt(4 * _MAX_PIXELS)


def _aac_length(track: av.AudioStream, last: av.AudioFrame, decoded: int) -> int | None:
    """Return the resampled length only for a verified partial final AAC frame."""
    if track.duration is None or not track.time_base or not last.time_base or not last.duration:
        return None
    duration = track.duration * track.time_base
    padding = decoded - duration * last.sample_rate
    if not 0 < padding < last.samples:
        return None
    # Never truncate to a container claim alone. The final packet must account
    # for exactly the same shortfall in the decoder's native sample clock.
    if last.duration * last.time_base * last.sample_rate != last.samples - padding:
        return None
    return math.ceil(duration * _SAMPLE_RATE)


def _decode_reference(
    data: bytes, *, video: bool, remaining: Fraction
) -> tuple[MiniMaxH3VideoReference | MiniMaxH3AudioReference, Fraction]:
    """Bound decoded samples and frames, not just potentially misleading container metadata."""
    if len(data) > MAX_INPUT_IMAGE_BYTES:
        raise ValueError("Reference attachment exceeds 25 MiB")
    # Only self-contained media; never let FFmpeg follow playlists or external tracks.
    options = {
        "format_whitelist": "mov,mp4,m4a,3gp,3g2,mj2,matroska,webm,wav,mp3,flac,ogg",
        "protocol_whitelist": "pipe",
        "max_pixels": str(_MAX_DECODE_PIXELS),
    }
    frames = []
    samples = []
    decoded_samples = 0
    last_audio = None
    audio_length = None
    frame_count = 0
    rotation = 0
    resampler = av.AudioResampler(format="fltp", layout="stereo", rate=_SAMPLE_RATE)
    with av.open(io.BytesIO(data), options=options) as container:
        streams = []
        if video:
            if not container.streams.video:
                raise ValueError("Reference clip has no video track")
            stream = container.streams.video[0]
            fps = stream.average_rate
            if not fps or not 1 <= fps <= 60:
                raise ValueError("Reference video must have a frame rate between 1 and 60 fps")
            # av.open applies its options during probing, not to PyAV's fresh decoder.
            codec = stream.codec_context
            if codec is None:
                raise ValueError("Unsupported reference video codec")
            codec.options["max_pixels"] = options["max_pixels"]
            scale = 24 / float(fps)
            streams.append(stream)
        aac_track = None
        if container.streams.audio:
            track = container.streams.audio[0]
            if track.codec_context is None:
                raise ValueError("Unsupported reference audio codec")
            if track.codec_context.name == "aac":
                aac_track = track
            streams.append(track)
        elif not video:
            raise ValueError("Reference audio has no audio track")
        for frame in container.decode(*streams):
            if isinstance(frame, av.VideoFrame):
                if frame.width * frame.height > _MAX_PIXELS or not (
                    0.25 <= frame.width / frame.height <= 4
                ):
                    raise ValueError("Reference video must fit 1080p and be between 1:4 and 4:1")
                frame_count += 1
                if frame_count / fps > remaining:
                    raise ValueError("Reference videos exceed 15 seconds in total")
                if frames and frames[0].shape[:2] != (frame.height, frame.width):
                    raise ValueError("Reference video dimensions changed within the clip")
                rotation = frame.rotation
                # H3 rounds each frame's end slot half up. Drop empty slots before RGB conversion.
                if scale < 1 and math.floor(frame_count * scale + 0.5) <= len(frames):
                    continue
                frames.append(frame.to_ndarray(format="rgb24"))
            else:
                decoded_samples += frame.samples
                # Allow at most one AAC frame pending verification, before resampling.
                allowance = frame.samples if aac_track is not None else 0
                if decoded_samples > frame.sample_rate * _MAX_SECONDS + allowance:
                    raise ValueError("Reference audio exceeds 15 seconds")
                last_audio = frame
                samples.extend(chunk.to_ndarray() for chunk in resampler.resample(frame))
        if last_audio is not None:
            samples.extend(chunk.to_ndarray() for chunk in resampler.resample(None))
            if aac_track is not None:
                audio_length = _aac_length(aac_track, last_audio, decoded_samples)
    audio = None
    if samples:
        audio = torch.from_numpy(np.concatenate(samples, axis=1)[:, :audio_length])
        if audio.shape[1] > _SAMPLE_RATE * _MAX_SECONDS:
            raise ValueError("Reference audio exceeds 15 seconds")
    if video:
        duration = frame_count / fps
        if duration < 2:
            raise ValueError("Reference video must be at least 2 seconds")
        # Undo the display matrix as H3 does. Rotate views before making one contiguous clip.
        turns = round(rotation / 90.0) % 4
        if turns:
            frames = [np.rot90(rgb, k=-turns) for rgb in frames]
        reference = MiniMaxH3VideoReference(
            frames=np.asarray(frames, order="C"),
            fps=float(min(fps, 24)),
            audio=audio,
            sample_rate=_SAMPLE_RATE,
        )
        return reference, duration
    if audio is None or audio.shape[1] < 2 * _SAMPLE_RATE:
        raise ValueError("Reference audio must be at least 2 seconds")
    duration = Fraction(audio.shape[1], _SAMPLE_RATE)
    if duration > remaining:
        raise ValueError("Reference audio exceeds 15 seconds in total")
    return MiniMaxH3AudioReference(audio=audio, sample_rate=_SAMPLE_RATE), duration


def decode_media_references(
    request: VideoRequest,
) -> list[MiniMaxH3VideoReference | MiniMaxH3AudioReference]:
    """Keep video soundtracks paired and preserve the order within each reference type."""
    references = []
    for video, attachments in ((True, request.video_references), (False, request.audio_references)):
        remaining = Fraction(_MAX_SECONDS)
        for data in attachments:
            try:
                reference, duration = _decode_reference(data, video=video, remaining=remaining)
            except av.FFmpegError as error:
                raise ValueError("Invalid or unsupported video or audio reference") from error
            references.append(reference)
            remaining -= duration
    return references
