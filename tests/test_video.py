"""Offline round trips through the same codecs used for Discord attachments."""

import io
import struct
import wave
from fractions import Fraction

import av
import numpy as np
import pytest
import torch
from PIL import Image

from oneiro.pipelines.video import VideoRequest, encode_video
from oneiro.pipelines.video_references import decode_media_references


def _clip(seconds: int, *, audio: bool = True, fps: int = 24) -> bytes:
    """Generate a clip whose soundtrack and first/last frames are distinguishable."""
    start = Image.new("RGB", (64, 32), "red")
    end = Image.new("RGB", (64, 32), "blue")
    samples = torch.arange(seconds * 32000) * (2 * torch.pi / 80)
    return encode_video(
        [start] * (seconds * fps - 1) + [end],
        fps=fps,
        audio=torch.stack((samples.sin(), samples.cos())) if audio else None,
        sampling_rate=32000 if audio else None,
        max_bytes=1024 * 1024,
    )


def _wav(seconds: int) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as output:
        output.setparams((1, 2, 16000, 0, "NONE", ""))
        output.writeframes(bytes(16000 * 2 * seconds))
    return buffer.getvalue()


def _aac(samples: int, rate: int = 32000) -> bytes:
    """Mux an AAC track with a sample-accurate final packet in an MP4 container."""
    buffer = io.BytesIO()
    with av.open(buffer, mode="w", format="mp4") as container:
        stream = container.add_stream("aac", rate=rate)
        stream.layout = "mono"
        frame = av.AudioFrame.from_ndarray(
            np.zeros((1, samples), dtype=np.float32), format="fltp", layout="mono"
        )
        frame.sample_rate = rate
        frame.pts = 0
        container.mux(stream.encode(frame))
        container.mux(stream.encode())
    return buffer.getvalue()


@pytest.mark.parametrize("audio", [True, False])
def test_discord_mp4_keeps_playback_and_soundtrack(audio: bool) -> None:
    data = _clip(2, audio=audio)
    assert len(data) <= 1024 * 1024
    with av.open(io.BytesIO(data)) as container:
        video = container.streams.video[0]
        assert video.codec_context.name == "h264"
        assert video.pix_fmt == "yuv420p"
        assert (video.frames, video.average_rate) == (48, 24)
        assert len(container.streams.audio) == int(audio)
        if audio:
            track = container.streams.audio[0]
            assert track.codec_context.name == "aac"
            assert (track.rate, track.channels) == (32000, 2)
    (reference,) = decode_media_references(VideoRequest("motion", "h3", video_references=(data,)))
    assert reference.frames.shape == (48, 32, 64, 3)
    assert reference.frames[0, 0, 0, 0] > 240 and reference.frames[-1, 0, 0, 2] > 240
    assert reference.has_audio is audio
    if audio:
        assert reference.audio.shape == (2, 64000)
        assert (reference.audio[0] - reference.audio[1]).abs().mean() > 0.5


def test_audio_resampling_and_video_rate() -> None:
    refs = decode_media_references(
        VideoRequest(
            "motion", "h3", video_references=(_clip(2, fps=30),), audio_references=(_wav(2),)
        )
    )
    assert [ref.kind for ref in refs] == ["video", "audio"]
    assert refs[0].fps == 24 and refs[0].frames.shape[0] == 48
    assert refs[1].sample_rate == 32000 and refs[1].audio.shape == (2, 64000)
    np.testing.assert_array_equal(refs[1].audio.numpy(), 0)


@pytest.mark.parametrize("rate", [16000, 32000, 44100])
def test_aac_at_duration_limit_trims_only_padding(rate: int) -> None:
    data = _aac(15 * rate, rate)
    (ref,) = decode_media_references(VideoRequest("motion", "h3", audio_references=(data,)))
    assert ref.audio.shape == (2, 480000)


def test_aac_aggregate_uses_unpadded_lengths() -> None:
    first = _aac(7 * 32000)
    second = _aac(8 * 32000)
    refs = decode_media_references(VideoRequest("motion", "h3", audio_references=(first, second)))
    assert [ref.audio.shape[1] for ref in refs] == [224000, 256000]
    with pytest.raises(ValueError, match="15 seconds in total"):
        decode_media_references(
            VideoRequest("motion", "h3", audio_references=(first, _aac(8 * 32000 + 160)))
        )


@pytest.mark.parametrize(("samples", "error"), [(480160, "15 seconds"), (63840, "at least 2")])
def test_aac_padding_does_not_relax_duration_limits(samples: int, error: str) -> None:
    with pytest.raises(ValueError, match=error):
        decode_media_references(VideoRequest("motion", "h3", audio_references=(_aac(samples),)))


@pytest.mark.parametrize("width", [1080, 1088])
def test_portrait_video_alignment_does_not_change_visible_limit(width: int) -> None:
    data = encode_video(
        [Image.new("RGB", (width, 1920))] * 2,
        fps=1,
        audio=None,
        sampling_rate=None,
        max_bytes=1024 * 1024,
    )
    request = VideoRequest("motion", "h3", video_references=(data,))
    if width == 1080:
        (ref,) = decode_media_references(request)
        assert ref.frames.shape == (2, 1920, 1080, 3)
    else:
        with pytest.raises(ValueError, match="1080p"):
            decode_media_references(request)


def test_video_pixel_limit_rejects_during_decode(monkeypatch: pytest.MonkeyPatch) -> None:
    data = _clip(2, audio=False)
    monkeypatch.setattr("oneiro.pipelines.video_references._MAX_DECODE_PIXELS", 32 * 32)
    with pytest.raises(ValueError) as error:
        decode_media_references(VideoRequest("motion", "h3", video_references=(data,)))
    # A Python frame-size error would mean the decoder already allocated the oversized frame.
    assert isinstance(error.value.__cause__, av.FFmpegError)


def test_video_display_rotation() -> None:
    frame = Image.new("RGB", (64, 32), "red")
    frame.paste("blue", (32, 0, 64, 32))
    data = bytearray(
        encode_video([frame] * 2, fps=1, audio=None, sampling_rate=None, max_bytes=1024 * 1024)
    )
    # PyAV 16 can read but not write rotation. Set the MP4 v0 track header's
    # display matrix to +90 degrees (16.16 fixed point).
    unit = 1 << 16
    struct.pack_into(">5i", data, data.index(b"tkhd") + 44, 0, -unit, 0, unit, 0)
    (reference,) = decode_media_references(
        VideoRequest("motion", "h3", video_references=(bytes(data),))
    )
    assert reference.frames.shape == (2, 64, 32, 3)
    assert reference.frames.flags.c_contiguous
    assert reference.frames[0, 0, 0, 0] > 240 and reference.frames[0, -1, 0, 2] > 240


@pytest.mark.parametrize(
    ("fps", "count", "expected"),
    [
        (48, 96, list(range(0, 96, 2))),
        (Fraction(55, 2), 55, [i for i in range(55) if i % 8 != 3]),
    ],
)
def test_video_samples_on_h3_grid(fps: int | Fraction, count: int, expected: list[int]) -> None:
    buffer = io.BytesIO()
    with av.open(buffer, mode="w", format="mp4") as container:
        stream = container.add_stream("libx264rgb", rate=fps)
        stream.codec_context.width, stream.codec_context.height = 64, 32
        stream.codec_context.pix_fmt = "rgb24"
        stream.codec_context.options["crf"] = "0"
        for index in range(count):
            frame = av.VideoFrame.from_ndarray(np.full((32, 64, 3), index, dtype=np.uint8))
            frame.pts = index
            container.mux(stream.encode(frame))
        container.mux(stream.encode())
    (reference,) = decode_media_references(
        VideoRequest("motion", "h3", video_references=(buffer.getvalue(),))
    )
    assert reference.fps == 24
    np.testing.assert_array_equal(reference.frames[:, 0, 0, 0], expected)


def test_clip_limit_and_malformed_media() -> None:
    with pytest.raises(ValueError, match="upload limit"):
        encode_video(
            [Image.new("RGB", (64, 32))], fps=24, audio=None, sampling_rate=None, max_bytes=20
        )
    for content in (b"not media", _wav(2), _clip(1)):
        with pytest.raises(ValueError, match="reference|Reference"):
            decode_media_references(VideoRequest("motion", "h3", video_references=(content,)))
    for attachments in ((_wav(1),), (_wav(8), _wav(8))):
        with pytest.raises(ValueError, match="seconds"):
            decode_media_references(VideoRequest("motion", "h3", audio_references=attachments))
    with pytest.raises(ValueError, match="15 seconds"):
        decode_media_references(VideoRequest("motion", "h3", video_references=(_clip(8),) * 2))
