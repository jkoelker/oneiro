"""Euler Ancestral with a Simple schedule for MOSS rectified flow."""

import numpy as np
import torch
from diffusers.schedulers.scheduling_flow_match_euler_discrete import (
    FlowMatchEulerDiscreteScheduler,
    FlowMatchEulerDiscreteSchedulerOutput,
)
from diffusers.utils.torch_utils import randn_tensor


class MOSSAncestralScheduler(FlowMatchEulerDiscreteScheduler):
    """Sample the shifted training grid with full ancestral noise (eta = 1)."""

    def set_timesteps(
        self, num_inference_steps: int, device: str | torch.device | None = None
    ) -> None:
        """Stride backwards over training indices; Diffusers shifts once and appends zero."""
        count = self.config.num_train_timesteps
        offsets = np.floor(np.arange(num_inference_steps) * (count / num_inference_steps))
        super().set_timesteps(sigmas=(count - offsets) / count, device=device)

    def step(
        self,
        model_output: torch.Tensor,
        timestep: torch.Tensor,
        sample: torch.Tensor,
        *,
        generator: torch.Generator | None = None,
        return_dict: bool = True,
    ) -> FlowMatchEulerDiscreteSchedulerOutput | tuple[torch.Tensor]:
        """Take a velocity step, then restore the target signal and noise amplitudes."""
        if self.step_index is None:
            self._init_step_index(timestep)
        index = self.step_index
        sigma, target = self.sigmas[index], self.sigmas[index + 1]
        if index + 1 == self.num_inference_steps:
            previous = sample - sigma * model_output
        else:
            # Flow interpolates (1 - sigma) * clean + sigma * noise, unlike SDXL.
            down = target.square() / sigma
            signal = (1 - target) / (1 - down)
            renoise = (target.square() - (down * signal).square()).clamp_min(0).sqrt()
            noise = randn_tensor(
                sample.shape, generator=generator, device=sample.device, dtype=sample.dtype
            )
            previous = signal * (sample + (down - sigma) * model_output) + renoise * noise
        self._step_index += 1
        if not return_dict:
            return (previous,)
        return FlowMatchEulerDiscreteSchedulerOutput(prev_sample=previous)
