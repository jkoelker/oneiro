"""MiniMax-H3-Image's native six-head text and reference-image recipe."""

from dataclasses import replace
from pathlib import Path
from typing import Any

import torch
from diffusers import AutoencoderKLMiniMaxH3Image, MiniMaxH3ImageBlocks

from oneiro.device import DevicePolicy, OffloadMode, OffloadType
from oneiro.pipelines.quantization import load_h3_encoder, load_transformer, validate_quantization
from oneiro.pipelines.schedulers import ScheduledPipelineWrapper

DEFAULT_H3_IMAGE_REPO = "MiniMaxAI/MiniMax-H3-Image"
H3_IMAGE_STEPS = 6
H3_IMAGE_GUIDANCE = 1.0


def validate_h3_sampling(controls: dict[str, Any]) -> None:
    """Reject overrides that would otherwise be silently dropped by the native graph."""
    if controls.get("steps") not in (None, H3_IMAGE_STEPS):
        raise ValueError("MiniMax H3 Image requires exactly 6 steps")
    if controls.get("guidance_scale") not in (None, H3_IMAGE_GUIDANCE):
        raise ValueError("MiniMax H3 Image requires guidance_scale=1")
    if controls.get("negative_prompt") is not None:
        raise ValueError("Negative prompts are not supported for MiniMax H3 Image")


def h3_image_policy(config: dict[str, Any], policy: DevicePolicy) -> DevicePolicy:
    """Keep placement compatible with native submodule calls and changing output heads."""
    validate_h3_sampling(config)
    group_offload = (
        policy.device == "cuda"
        and policy.offload != OffloadMode.NEVER
        and policy.offload_type == OffloadType.GROUP
    )
    validate_quantization(config, group_offload=group_offload)
    if group_offload:
        # Qwen is called via text_encoder.model rather than the root forward. A streamed
        # trace would also only see the first of the six step-specific output heads.
        return replace(
            policy,
            group_offload_type="leaf_level",
            group_offload_num_blocks_per_group=None,
            group_offload_use_stream=False,
        )
    return policy


def load_h3_image_components(
    repo: str, policy: DevicePolicy, config: dict[str, Any], checkpoint: Path | None = None
) -> dict[str, Any]:
    """Load replacements before Diffusers fills gaps from the modular model index."""
    components: dict[str, Any] = {}
    if checkpoint is not None:
        from oneiro.pipelines.h3_checkpoint import load_h3_transformer

        components["transformer"] = load_h3_transformer(str(checkpoint), repo, policy.dtype)
    elif config.get("quantization", "none") != "none":
        components["transformer"] = load_transformer(
            repo, "transformer_diffusers", policy.dtype, config["quantization"]
        )
    # The image codec uses RGB ImageNet normalization and 24-channel 2D latents,
    # not the video VAE. Keep the published float32 encoder and decoder weights.
    components["vae"] = AutoencoderKLMiniMaxH3Image.from_pretrained(
        repo, subfolder="vae_diffusers", torch_dtype=torch.float32
    )
    default = "int8" if policy.device == "cuda" else "none"
    if "text_encoder" in config or config.get("text_encoder_quantization", default) != "none":
        components["text_encoder"] = load_h3_encoder(repo, policy.dtype, config)
    return components


class MiniMaxH3ImagePipelineWrapper(ScheduledPipelineWrapper):
    """Generate or edit images using MiniMax's distilled image transformer."""

    family = "minimax-h3-image"
    default_steps = H3_IMAGE_STEPS
    default_guidance_scale = H3_IMAGE_GUIDANCE

    def validate_config(
        self, model_config: dict[str, Any], full_config: dict[str, Any] | None = None
    ) -> None:
        """Declare both workflows and reject invalid overrides before any download."""
        self._validate_scheduler(model_config.get("scheduler"))
        super().validate_config(model_config, full_config)
        self.policy = h3_image_policy(model_config, self.policy)
        self._component_repo = model_config.get("repo", DEFAULT_H3_IMAGE_REPO)
        self.blocks = MiniMaxH3ImageBlocks()

    def validate_request(self, **kwargs: Any) -> str:
        """Keep reported sampling settings aligned with the checkpoint's fixed schedule."""
        validate_h3_sampling(kwargs)
        return super().validate_request(**kwargs)

    def load(self, model_config: dict[str, Any], full_config: dict[str, Any] | None = None) -> None:
        """Use the hosted transformer unless a single-file replacement is requested."""
        self.validate_config(model_config, full_config)
        checkpoint = None
        if source := model_config.get("transformer"):
            path, _ = self._parse_transformer_path(source)
            checkpoint = Path(path)
        components = load_h3_image_components(
            self._component_repo, self.policy, model_config, checkpoint
        )
        self.initialize_pipeline(self._component_repo, self.blocks, components)
