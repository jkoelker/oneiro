# Copyright 2026 OpenMOSS and The HuggingFace Team. All rights reserved.
# Licensed under Apache-2.0; see LICENSE. Adapted for Oneiro's single-image workflows.
"""MOSS Image inference using local blocks and released Diffusers components."""

import os
from copy import deepcopy

import torch
from diffusers import FlowMatchEulerDiscreteScheduler
from diffusers.configuration_utils import FrozenDict
from diffusers.guiders import ClassifierFreeGuidance
from diffusers.modular_pipelines import (
    ComponentSpec,
    InputParam,
    ModularPipeline,
    ModularPipelineBlocks,
    OutputParam,
    PipelineState,
    SequentialPipelineBlocks,
)
from diffusers.modular_pipelines.components_manager import ComponentsManager
from diffusers.modular_pipelines.flux2.decoders import Flux2DecodeStep
from diffusers.modular_pipelines.flux2.encoders import Flux2VaeEncoderStep
from diffusers.utils.torch_utils import randn_tensor
from transformers import Qwen2Tokenizer, Qwen3_5TextModel

from .transformer_moss_image import MOSSImageTransformer2DModel

DEFAULT_MOSS_REPO = "OzzyGT/MOSS_Image_SFT_diffusers"
MOSS_REVISION = "d720d07babdeedc0848f224c705155d5076d84e2"
MOSS_STEPS = 7
MOSS_GUIDANCE = 1.0


class _EncodePrompt(ModularPipelineBlocks):
    """Encode prompts separately: padding changes Qwen3.5's linear-attention state."""

    @property
    def expected_components(self) -> list[ComponentSpec]:
        return [
            ComponentSpec("text_encoder", Qwen3_5TextModel),
            ComponentSpec("tokenizer", Qwen2Tokenizer),
            ComponentSpec(
                "guider",
                ClassifierFreeGuidance,
                config=FrozenDict({"guidance_scale": MOSS_GUIDANCE}),
                default_creation_method="from_config",
            ),
        ]

    @property
    def inputs(self) -> list[InputParam]:
        return [InputParam("prompt", required=True), InputParam("negative_prompt", default="")]

    @property
    def intermediate_outputs(self) -> list[OutputParam]:
        return [OutputParam("prompt_embeds"), OutputParam("negative_prompt_embeds")]

    @staticmethod
    def _encode(pipe: ModularPipeline, prompt: str) -> torch.Tensor:
        text = pipe.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True,
        )
        ids = (
            pipe.tokenizer(text, return_tensors="pt").input_ids[:, :4096].to(pipe._execution_device)
        )
        return pipe.text_encoder(
            input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False
        ).last_hidden_state[0]

    @torch.no_grad()
    def __call__(
        self, pipe: ModularPipeline, state: PipelineState
    ) -> tuple[ModularPipeline, PipelineState]:
        data = self.get_block_state(state)
        data.prompt_embeds = self._encode(pipe, data.prompt)
        data.negative_prompt_embeds = (
            self._encode(pipe, data.negative_prompt) if pipe.guider.num_conditions > 1 else None
        )
        self.set_block_state(state, data)
        return pipe, state


class _PrepareLatents(Flux2VaeEncoderStep):
    """Use the FLUX.2 patch layout with MOSS's static shift and float32 noise."""

    @property
    def expected_components(self) -> list[ComponentSpec]:
        return [
            *super().expected_components,
            ComponentSpec(
                "scheduler",
                FlowMatchEulerDiscreteScheduler,
                config=FrozenDict({"shift": 5.0}),
                default_creation_method="from_config",
            ),
        ]

    @property
    def inputs(self) -> list[InputParam]:
        return [
            InputParam("height", default=1024),
            InputParam("width", default=1024),
            InputParam("generator"),
            InputParam("num_inference_steps", default=MOSS_STEPS),
            InputParam("image"),
            InputParam("strength", default=0.75),
        ]

    @property
    def intermediate_outputs(self) -> list[OutputParam]:
        return [OutputParam("latents"), OutputParam("timesteps")]

    @torch.no_grad()
    def __call__(
        self, pipe: ModularPipeline, state: PipelineState
    ) -> tuple[ModularPipeline, PipelineState]:
        data = self.get_block_state(state)
        device = pipe._execution_device
        scheduler = pipe.scheduler
        steps = data.num_inference_steps
        scheduler.set_timesteps(steps, device=device)
        start = 0 if data.image is None else int(steps - steps * data.strength)
        scheduler.set_begin_index(start)
        data.timesteps = scheduler.timesteps[start:]
        noise = randn_tensor(
            (1, 128, data.height // 16, data.width // 16),
            generator=data.generator,
            device=device,
            dtype=torch.float32,
        )
        if data.image is None:
            data.latents = noise
        else:
            pixels = pipe.image_processor.preprocess(
                data.image.convert("RGB"), height=data.height, width=data.width
            ).to(device, pipe.vae.dtype)
            source = self._encode_vae_image(pipe.vae, pixels, data.generator)
            data.latents = scheduler.scale_noise(source, data.timesteps[:1], noise)
        self.set_block_state(state, data)
        return pipe, state


class _Denoise(ModularPipelineBlocks):
    """Keep Euler updates and CFG in float32 regardless of transformer storage precision."""

    @property
    def expected_components(self) -> list[ComponentSpec]:
        return [ComponentSpec("transformer", MOSSImageTransformer2DModel)]

    @property
    def inputs(self) -> list[InputParam]:
        return [
            InputParam("latents", required=True),
            InputParam("timesteps", required=True),
            InputParam("generator"),
            InputParam("prompt_embeds", required=True),
            InputParam("negative_prompt_embeds"),
        ]

    @property
    def intermediate_outputs(self) -> list[OutputParam]:
        return [OutputParam("latents")]

    @torch.no_grad()
    def __call__(
        self, pipe: ModularPipeline, state: PipelineState
    ) -> tuple[ModularPipeline, PipelineState]:
        data = self.get_block_state(state)
        # The first weight can be packed GGUF or FP8; the bias retains the compute dtype.
        dtype = pipe.transformer.x_embedder.bias.dtype
        positive = [data.prompt_embeds.to(dtype)]
        negative = (
            [data.negative_prompt_embeds.to(dtype)]
            if data.negative_prompt_embeds is not None
            else None
        )
        for index, t in enumerate(data.timesteps):
            pipe.guider.set_state(step=index, num_inference_steps=len(data.timesteps), timestep=t)
            latents = data.latents.to(dtype)
            cond = pipe.transformer(latents, t, positive, return_dict=False)[0].float()
            uncond = None
            if negative is not None:
                uncond = pipe.transformer(
                    latents, t, negative, skip_layers=[22], return_dict=False
                )[0].float()
            prediction = pipe.guider.forward(cond, uncond).pred
            data.latents = pipe.scheduler.step(
                prediction, t, data.latents, generator=data.generator, return_dict=False
            )[0]
        self.set_block_state(state, data)
        return pipe, state


class MOSSImageBlocks(SequentialPipelineBlocks):
    """Bind local component types instead of importing Python from the Hub model index."""

    model_name = "moss-image"
    block_classes = [_EncodePrompt, _PrepareLatents, _Denoise, Flux2DecodeStep]
    block_names = ["text_encoder", "prepare_latents", "denoise", "decode"]
    _workflow_map = {"text2image": {"prompt": True}, "image2image": {"prompt": True, "image": True}}
    _repo: str | None = None

    @property
    def expected_components(self) -> list[ComponentSpec]:
        specs = super().expected_components
        for spec in specs:
            if spec.default_creation_method == "from_pretrained":
                spec.pretrained_model_name_or_path = self._repo
                spec.subfolder = spec.name
                if self._repo == DEFAULT_MOSS_REPO:
                    spec.revision = MOSS_REVISION
        return specs

    def init_pipeline(
        self,
        pretrained_model_name_or_path: str | os.PathLike | None = None,
        components_manager: ComponentsManager | None = None,
        collection: str | None = None,
    ) -> ModularPipeline:
        """Preflight without assets; load only missing weights from the chosen repository."""
        blocks = deepcopy(self)
        if pretrained_model_name_or_path is not None:
            blocks._repo = os.fspath(pretrained_model_name_or_path)
        return ModularPipeline(
            blocks=blocks, components_manager=components_manager, collection=collection
        )
