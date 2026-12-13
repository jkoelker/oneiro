"""Local Wan 2.2 TI2V-5B and joint video/audio MiniMax-H3 generation."""

import gc
import random
from typing import Any

import torch
from PIL import Image

from oneiro.device import DevicePolicy, OffloadType
from oneiro.pipelines.base import BasePipeline
from oneiro.pipelines.modular import ModularPipelineWrapper
from oneiro.pipelines.quantization import (
    load_h3_encoder,
    load_text_encoder,
    load_transformer,
    validate_quantization,
)
from oneiro.pipelines.video import VideoGenerationResult, VideoRequest, encode_video

_FPS = 24
_REPOS = {"wan": "Wan-AI/Wan2.2-TI2V-5B-Diffusers", "minimax-h3": "MiniMaxAI/MiniMax-H3"}


def video_partition(workflow: str) -> str:
    """Return the set of weights shared by compatible generation paths."""
    if workflow in ("text2video", "image2video"):
        return "wan"
    if workflow in ("t2va", "fl2va"):
        return "fl2va"
    if workflow == "ref2va":
        return "ref2va"
    raise ValueError(f"Unknown video workflow: {workflow}")


def _dimensions(config: dict[str, Any], aspect_ratio: str) -> tuple[int, int]:
    width, height = config.get("width", 960), config.get("height", 544)
    if any(type(n) is not int or n <= 0 or n % 32 for n in (width, height)):
        raise ValueError("Video width and height must be positive multiples of 32")
    if width < height:
        raise ValueError("Configure video width and height in landscape orientation")
    if aspect_ratio == "16:9":
        return width, height
    if aspect_ratio == "9:16":
        return height, width
    if aspect_ratio == "1:1":
        return height, height
    raise ValueError("Video aspect ratio must be 16:9, 9:16 or 1:1")


def _num_frames(duration: int, family: str) -> int:
    # Round up to a decodable frame count, except where that would exceed 15s.
    # Wan uses 4n+1 frames and H3 uses 17n+5 (362 is rejected after alignment).
    stride, offset = (4, 1) if family == "wan" else (17, 5)
    frames = duration * _FPS
    frames += (offset - frames) % stride
    return frames if frames <= 15 * _FPS else frames - stride


def validate_video_request(config: dict[str, Any], request: VideoRequest) -> str:
    """Select a workflow without reading attachments or loading model weights."""
    family = config.get("type")
    if family not in _REPOS:
        raise ValueError(f"Unknown video model type: {family}")
    if not request.prompt.strip():
        raise ValueError("Video prompt must not be empty")
    if type(request.duration) is not int or not 5 <= request.duration <= 15:
        raise ValueError("Video duration must be 5 to 15 whole seconds")
    if type(request.seed) is not int or not -1 <= request.seed < 2**64:
        raise ValueError("Video seed must be -1 or an unsigned 64-bit integer")
    if request.max_bytes <= 0:
        raise ValueError("Video upload limit must be positive")
    _dimensions(config, request.aspect_ratio)
    h3 = family == "minimax-h3"
    validate_quantization(config, video_h3=h3, group_offload=h3 and config.get("cpu_offload", True))
    steps = config.get("steps", 50)
    minimum = 1 if family == "wan" else 2  # H3 counts the terminal zero in its sigma grid.
    if type(steps) is not int or steps < minimum:
        raise ValueError(f"{family} video generation requires at least {minimum} steps")
    images = len(request.references)
    videos = len(request.video_references)
    audios = len(request.audio_references)
    total = images + videos + audios
    if family == "wan":
        if request.last_image is not None or total:
            raise ValueError("Wan supports only text and an optional first image")
        return "image2video" if request.image is not None else "text2video"
    keyframes = request.image is not None or request.last_image is not None
    if total:
        if keyframes:
            raise ValueError("References cannot be combined with first or last frames")
        if images > 9 or videos > 3 or audios > 3 or total > 12:
            raise ValueError(
                "MiniMax-H3 accepts at most 9 images, 3 videos and 3 audio clips, 12 total"
            )
        if not images and not videos:
            raise ValueError("An audio reference requires an image or video reference")
        return "ref2va"
    return "fl2va" if keyframes else "t2va"


def _decode_h3_image(data: bytes) -> Image.Image:
    """Bound cover-resize intermediates before Diffusers crops a keyframe or reference."""
    image = BasePipeline._load_init_image(data)
    if max(image.size) > 4 * min(image.size):
        raise ValueError("MiniMax-H3 image aspect ratio must be between 1:4 and 4:1")
    return image


def decode_video_images(request: VideoRequest, workflow: str) -> dict[str, Any]:
    """Decode validated inputs once, in prompt order, before loading any weights."""
    references: list[Any] = []
    if request.references:
        from diffusers.modular_pipelines.minimax_h3 import MiniMaxH3ImageReference

        for data in request.references:
            references.append(MiniMaxH3ImageReference(image=_decode_h3_image(data)))
    if request.video_references or request.audio_references:
        from oneiro.pipelines.video_references import decode_media_references

        references.extend(decode_media_references(request))
    if references:
        return {"references": references}
    decode = _decode_h3_image if workflow == "fl2va" else BasePipeline._load_init_image
    return {
        name: decode(data)
        for name, data in (("image", request.image), ("last_image", request.last_image))
        if data is not None
    }


class VideoPipeline:
    """Own a single video checkpoint partition and its native inference views."""

    def __init__(self, config: dict[str, Any], workflow: str) -> None:
        self.config = config
        self.partition = video_partition(workflow)
        self.pipe: Any = None
        self._image_pipe: Any = None

    def load(self) -> None:
        """Load just the requested partition onto this host's devices."""
        if self.pipe is not None:
            raise RuntimeError("Video pipeline is already loaded")
        family = self.config["type"]
        repo = self.config.get("repo", _REPOS[family])
        offload = self.config.get("cpu_offload", True)
        policy = DevicePolicy.auto_detect(cpu_offload=offload, offload_type=OffloadType.MODEL)
        if family == "wan":
            self._load_wan(repo, policy)
        else:
            if policy.device != "cuda" or policy.dtype != torch.bfloat16:
                raise ValueError("MiniMax-H3 video requires a CUDA device with bfloat16 support")
            self._load_h3(repo, policy.dtype, offload)

    def _load_wan(self, repo: str, policy: DevicePolicy) -> None:
        from diffusers import WanImageToVideoPipeline, WanPipeline

        # The released modular Wan22 graph is for the two-denoiser A14B.
        # These native 5B paths use one denoiser and a per-patch timestep mask.
        components = {}
        if source := self.config.get("transformer"):
            from oneiro.pipelines.wan_checkpoint import load_wan_transformer

            path, _ = ModularPipelineWrapper._parse_transformer_path(source)
            components["transformer"] = load_wan_transformer(path, repo, policy.dtype)
        elif self.config.get("quantization", "none") != "none":
            components["transformer"] = load_transformer(
                repo, "transformer", policy.dtype, self.config["quantization"], wan=True
            )
        encoder_kind = self.config.get("text_encoder_quantization", "none")
        if encoder_kind != "none":
            components["text_encoder"] = load_text_encoder(
                repo, policy.dtype, encoder_kind, wan=True
            )
        self.pipe = WanPipeline.from_pretrained(
            repo, dtype={"default": policy.dtype, "vae": torch.float32}, **components
        )
        if not self.pipe.config.expand_timesteps or self.pipe.config.boundary_ratio is not None:
            raise ValueError("Wan video requires a Wan 2.2 TI2V-5B checkpoint")
        self.pipe.vae.enable_tiling()
        # from_pipe casts *all* shared weights to one dtype, including the FP32 VAE.
        self._image_pipe = WanImageToVideoPipeline(**self.pipe.components, expand_timesteps=True)
        policy.apply_to_pipeline(self.pipe)

    def _load_h3(self, repo: str, dtype: torch.dtype, offload: bool) -> None:
        from diffusers import ModularPipeline
        from diffusers.hooks import apply_group_offloading

        validate_quantization(self.config, video_h3=True, group_offload=offload)
        # Keep input routing dynamic but never load both transformer partitions.
        self.pipe = ModularPipeline.from_pretrained(repo)
        name = "transformer_ref" if self.partition == "ref2va" else "transformer"
        kind = self.config.get("quantization", "int8")
        source = self.config.get(name)
        if source:
            from oneiro.pipelines.h3_checkpoint import load_h3_video_transformer

            path, _ = ModularPipelineWrapper._parse_transformer_path(source)
            transformer = load_h3_video_transformer(path, repo, name, dtype)
        else:
            transformer = load_transformer(repo, name, dtype, kind)
        encoder = load_h3_encoder(repo, dtype, self.config)
        self.pipe.register_components(text_encoder=encoder, **{name: transformer})
        self.pipe.load_components(workflow=self.partition, dtype=dtype)
        required = self.pipe.blocks.get_workflow(self.partition).expected_components
        components = self.pipe.components
        missing = [spec.name for spec in required if components.get(spec.name) is None]
        if missing:
            raise RuntimeError(f"Missing MiniMax-H3 components: {', '.join(missing)}")

        device = torch.device("cuda")
        if offload:
            transformer.enable_group_offload(
                onload_device=device,
                offload_type="block_level",
                num_blocks_per_group=1,
                # Single-file GGUF parameters cannot use streamed data swaps.
                use_stream=not source,
            )
            # Unlike the denoiser, Qwen and the VAE take different paths for each
            # mix of inputs. A prefetch trace of the first run would go stale.
            apply_group_offloading(
                encoder.model, onload_device=device, offload_type="leaf_level", use_stream=False
            )
            self.pipe.vae.enable_group_offload(
                onload_device=device, offload_type="leaf_level", use_stream=False
            )
        else:
            transformer.to(device)
            encoder.model.to(device)
            self.pipe.vae.to(device)
        self.pipe.audio_vae.to(device)

    def unload(self) -> None:
        """Release both views and their shared model or group offload hooks."""
        if self.pipe is None:
            return
        self._image_pipe = None
        if self.partition == "wan":
            self.pipe.remove_all_hooks()
            self.pipe = None
            gc.collect()
            DevicePolicy.clear_cache()
        else:
            # ModularPipeline already collects cycles and clears the accelerator cache.
            self.pipe.unload_components(list(self.pipe.components))
            self.pipe = None

    def generate(
        self, request: VideoRequest, images: dict[str, Any] | None = None
    ) -> VideoGenerationResult:
        """Run the selected local workflow and mux the actual output for Discord."""
        workflow = validate_video_request(self.config, request)
        if self.pipe is None or self.partition != video_partition(workflow):
            raise RuntimeError(f"Video workflow {workflow} is not loaded")
        width, height = _dimensions(self.config, request.aspect_ratio)
        seed = request.seed if request.seed >= 0 else random.randint(0, 2**32 - 1)
        if images is None:
            images = decode_video_images(request, workflow)
        inputs = {
            **images,
            "prompt": request.prompt,
            "width": width,
            "height": height,
            "num_frames": _num_frames(request.duration, self.config["type"]),
            "generator": torch.Generator(device="cpu").manual_seed(seed),
            "output_type": "pil",
        }
        if "steps" in self.config:
            inputs["num_inference_steps"] = self.config["steps"]

        audio = sampling_rate = None
        if self.partition == "wan":
            if workflow == "image2video":
                try:
                    frames = self._image_pipe(**inputs).frames[0]
                finally:
                    # Accelerate hooks belong to the view that installed them.
                    self.pipe.maybe_free_model_hooks()
            else:
                frames = self.pipe(**inputs).frames[0]
        else:
            result = self.pipe(**inputs, output=["videos", "audio", "sampling_rate"])
            frames = result["videos"][0]
            audio = result["audio"][0].cpu()
            sampling_rate = result["sampling_rate"]
        data = encode_video(
            frames, fps=_FPS, audio=audio, sampling_rate=sampling_rate, max_bytes=request.max_bytes
        )
        return VideoGenerationResult(
            data=data,
            prompt=request.prompt,
            model_name=request.model,
            seed=seed,
            width=frames[0].width,
            height=frames[0].height,
            fps=_FPS,
            num_frames=len(frames),
            has_audio=audio is not None,
            workflow=workflow,
        )
