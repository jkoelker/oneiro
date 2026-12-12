"""Hosted MOSS Image and shared single-file component loading."""

from pathlib import Path
from typing import Any

import torch
from diffusers import AutoencoderKLFlux2

from oneiro.pipelines.backports.moss import (
    DEFAULT_MOSS_REPO,
    MOSS_GUIDANCE,
    MOSS_REVISION,
    MOSS_STEPS,
    MOSSImageBlocks,
)
from oneiro.pipelines.schedulers import ScheduledPipelineWrapper


def load_moss_components(
    repo: str, dtype: torch.dtype, checkpoint: Path | None = None
) -> dict[str, Any]:
    """Inject custom weights before the modular loader fills remaining components."""
    components = {}
    if checkpoint is not None:
        if checkpoint.suffix.lower() == ".gguf":
            from oneiro.pipelines.moss_gguf import load_moss_gguf

            components["transformer"] = load_moss_gguf(checkpoint, dtype)
        else:
            from oneiro.pipelines.moss_checkpoint import load_moss_transformer

            components["transformer"] = load_moss_transformer(checkpoint, dtype)
    # The published recipe keeps the VAE and normalized latent space in float32.
    components["vae"] = AutoencoderKLFlux2.from_pretrained(
        repo,
        revision=MOSS_REVISION if repo == DEFAULT_MOSS_REPO else None,
        subfolder="vae",
        torch_dtype=torch.float32,
    )
    return components


class MOSSPipelineWrapper(ScheduledPipelineWrapper):
    """Run MOSS Image SFT or a replacement transformer in the same native graph."""

    family = "moss"
    default_steps = MOSS_STEPS
    default_guidance_scale = MOSS_GUIDANCE

    def validate_config(
        self, model_config: dict[str, Any], full_config: dict[str, Any] | None = None
    ) -> None:
        """Declare capabilities before loading components or resolving Hub assets."""
        self._validate_scheduler(model_config.get("scheduler"))
        self._component_repo = model_config.get("repo", DEFAULT_MOSS_REPO)
        self.blocks = MOSSImageBlocks()
        super().validate_config(model_config, full_config)

    def load(self, model_config: dict[str, Any], full_config: dict[str, Any] | None = None) -> None:
        """Load the published component layout without trusting remote model code."""
        self.validate_config(model_config, full_config)
        checkpoint = None
        if source := model_config.get("transformer"):
            path, _ = self._parse_transformer_path(source)
            checkpoint = Path(path)
        components = load_moss_components(self._component_repo, self.policy.dtype, checkpoint)
        self.initialize_pipeline(self._component_repo, self.blocks, components)
        self.configure_scheduler(model_config.get("scheduler"))
