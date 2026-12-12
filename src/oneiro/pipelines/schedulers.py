"""Scheduler overrides for modular pipelines with selectable samplers."""

from typing import Any

import diffusers

from oneiro.pipelines.backports.moss.scheduler import MOSSAncestralScheduler
from oneiro.pipelines.modular import ModularPipelineWrapper

SCHEDULER_MAP: dict[str, tuple[str | None, dict[str, Any]]] = {
    "dpm++_karras": (
        "DPMSolverMultistepScheduler",
        {"algorithm_type": "sde-dpmsolver++", "use_karras_sigmas": True},
    ),
    "dpm++": (
        "DPMSolverMultistepScheduler",
        {"algorithm_type": "sde-dpmsolver++", "use_karras_sigmas": False},
    ),
    "euler_a": ("EulerAncestralDiscreteScheduler", {}),
    "euler": ("EulerDiscreteScheduler", {}),
    "heun": ("HeunDiscreteScheduler", {}),
    "ddim": ("DDIMScheduler", {}),
    "default": (None, {}),
}
SCHEDULER_CHOICES = list(SCHEDULER_MAP)
_MOSS_SCHEDULERS = {
    "euler": diffusers.FlowMatchEulerDiscreteScheduler,
    "euler_a": MOSSAncestralScheduler,
}


class ScheduledPipelineWrapper(ModularPipelineWrapper):
    """Keep profile and model selections separate from temporary request overrides."""

    _resource_controls = ModularPipelineWrapper._resource_controls | {"scheduler"}
    _original_scheduler: Any = None

    def _validate_scheduler(self, name: str | None) -> None:
        """Restrict discrete schedulers to SDXL and flow samplers to MOSS."""
        if name in (None, "default"):
            return
        if name not in SCHEDULER_MAP:
            raise ValueError(f"Unknown scheduler '{name}'")
        if self.family != "sdxl" and not (self.family == "moss" and name in _MOSS_SCHEDULERS):
            raise ValueError(f"Scheduler '{name}' is not compatible with {self.family}")

    def validate_request(self, **kwargs: Any) -> str:
        """Reject incompatible samplers before loading any resources."""
        self._validate_scheduler(kwargs.get("scheduler"))
        return super().validate_request(**kwargs)

    def configure_scheduler(self, scheduler_name: str | None) -> None:
        """Replace the scheduler under the manager's ownership."""
        self._validate_scheduler(scheduler_name)
        if scheduler_name in (None, "default"):
            return
        if self.family == "moss":
            scheduler_type = _MOSS_SCHEDULERS[scheduler_name]
            if type(self.pipe.scheduler) is scheduler_type:
                return
            scheduler = scheduler_type.from_config(self.pipe.scheduler.config)
        else:
            class_name, kwargs = SCHEDULER_MAP[scheduler_name]
            scheduler = getattr(diffusers, class_name).from_config(
                self.pipe.scheduler.config, **kwargs
            )
        self.pipe.update_components(scheduler=scheduler)

    def pre_generate(self, **kwargs: Any) -> None:
        """Install the scheduler only after controls and attachments validate."""
        if kwargs.get("scheduler") not in (None, "default"):
            self._original_scheduler = self.pipe.scheduler
            self.configure_scheduler(kwargs["scheduler"])
        super().pre_generate(**kwargs)

    def post_generate(self, **kwargs: Any) -> None:
        """Restore scheduler ownership even when adapter setup or inference fails."""
        try:
            original = self._original_scheduler
            if original is not None and self.pipe.scheduler is not original:
                self.pipe.update_components(scheduler=original)
        finally:
            self._original_scheduler = None
            super().post_generate(**kwargs)
