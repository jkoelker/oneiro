"""TorchAO load-time handler for the same packed layouts as Comfy single files."""

from dataclasses import dataclass, fields
from typing import Any

import torch
from comfy_kitchen.tensor import get_layout_class
from torch import nn
from torchao.core.config import AOBaseConfig
from torchao.quantization.transform_module import register_quantize_module_handler

from oneiro.pipelines.comfy_checkpoint import install_packed_linear


@dataclass
class PackedConfig(AOBaseConfig):
    """Pack each linear as its dense source tensor arrives, before offload hooks attach."""

    format: str


@register_quantize_module_handler(PackedConfig)
@torch.no_grad()
def _pack_linear(module: nn.Linear, config: PackedConfig) -> nn.Linear:
    """Keep ordinary packed parameters so device moves preserve codes and sidecars."""
    kind = config.format
    kwargs: dict[str, Any] = {}
    if kind in ("nvfp4", "mxfp8"):
        layout = "TensorCoreNVFP4Layout" if kind == "nvfp4" else "TensorCoreMXFP8Layout"
    else:
        # ConvRot needs a power of four dividing K. H3 AdaLN's K=2688 takes 64.
        group = next((g for g in (256, 64, 16) if module.in_features % g == 0), None)
        if group is None:
            raise ValueError(f"{kind} requires a multiple of 16 input features: {module}")
        kwargs["convrot_groupsize"] = group
        if kind == "convrot8":
            layout = "TensorWiseINT8Layout"
            kwargs.update(per_channel=True, convrot=True)
        elif kind == "w4a4":
            layout = "TensorCoreConvRotW4A4Layout"
        else:
            layout = "AsymW4A8Int8Layout"
            kwargs["bits"] = int(kind.removeprefix("int"))

    packed, params = get_layout_class(layout).quantize(module.weight.detach(), **kwargs)
    scales = {}
    options = {}
    for field in fields(params):
        if field.name in ("orig_dtype", "orig_shape"):
            continue
        value = getattr(params, field.name)
        if isinstance(value, torch.Tensor):
            scales[field.name] = value
        else:
            options[field.name] = value

    module.weight = nn.Parameter(packed, requires_grad=False)
    module.input_scale = module.pre_quant_scale = None
    install_packed_linear(module, layout, options, scales, full_precision=False)
    return module
