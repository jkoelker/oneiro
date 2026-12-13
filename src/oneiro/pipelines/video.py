"""Video jobs and their Discord-ready MP4 output."""

import io
from dataclasses import dataclass
from typing import TYPE_CHECKING

import av
from PIL import Image

if TYPE_CHECKING:
    import torch


@dataclass(frozen=True)
class VideoRequest:
    """A queued video job with a fixed model selection and ordered attachments."""

    prompt: str
    model: str
    duration: int = 5
    aspect_ratio: str = "16:9"
    seed: int = -1
    image: bytes | None = None
    last_image: bytes | None = None
    references: tuple[bytes, ...] = ()
    video_references: tuple[bytes, ...] = ()
    audio_references: tuple[bytes, ...] = ()
    max_bytes: int = 10 * 1024 * 1024


@dataclass(frozen=True)
class VideoGenerationResult:
    """Encoded output with the actual frame count and rendering parameters."""

    data: bytes
    prompt: str
    model_name: str
    seed: int
    width: int
    height: int
    fps: int
    num_frames: int
    has_audio: bool
    workflow: str


def encode_video(
    frames: list[Image.Image],
    *,
    fps: int,
    audio: "torch.Tensor | None",
    sampling_rate: int | None,
    max_bytes: int,
) -> bytes:
    """Mux RGB frames and optional planar stereo audio without stacking a second clip."""
    if audio is not None and not sampling_rate:
        raise ValueError("Audio requires a sampling rate")
    audio_rate = 128_000 if audio is not None else 0
    # Reserve container overhead and one second of VBV headroom for complex scenes.
    bitrate = int(max_bytes * 8 * 0.95 / (len(frames) / fps + 1)) - audio_rate
    if bitrate < 100_000:
        raise ValueError("Discord upload limit is too small for this clip")
    buffer = io.BytesIO()
    with av.open(buffer, mode="w", format="mp4") as container:
        video = container.add_stream("libx264", rate=fps)
        video.width, video.height = frames[0].size
        video.pix_fmt = "yuv420p"
        video.options = {
            "crf": "18",
            "preset": "fast",
            "maxrate": str(bitrate),
            "bufsize": str(bitrate),
        }
        if audio is not None:
            soundtrack = container.add_stream("aac", rate=sampling_rate)
            soundtrack.layout = "stereo"
            soundtrack.bit_rate = audio_rate
        for index, image in enumerate(frames):
            frame = av.VideoFrame.from_image(image)
            frame.pts = index
            container.mux(video.encode(frame))
        container.mux(video.encode())
        if audio is not None:
            samples = av.AudioFrame.from_ndarray(
                audio.contiguous().numpy(), format="fltp", layout="stereo"
            )
            samples.sample_rate = sampling_rate
            samples.pts = 0
            container.mux(soundtrack.encode(samples))
            container.mux(soundtrack.encode())
    data = buffer.getvalue()
    if len(data) > max_bytes:
        raise ValueError("Video exceeds the Discord upload limit; try a shorter clip")
    return data
