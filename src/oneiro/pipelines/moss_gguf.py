"""Memory-map MOSS Image GGUF weights and retain packed linear layers."""

from pathlib import Path
from typing import Self

import torch
from diffusers.quantizers.gguf.utils import (
    SUPPORTED_GGUF_QUANT_TYPES,
    GGUFLinear,
    GGUFParameter,
)
from gguf import GGMLQuantizationType, GGUFReader

from oneiro.pipelines.backports.moss import MOSSImageTransformer2DModel
from oneiro.pipelines.moss_checkpoint import iter_moss_weights


class _MossGGUFParameter(GGUFParameter):
    """Keep the packed layout when Accelerate rebuilds a parameter on or off meta."""

    def __new__(
        cls,
        data: torch.Tensor,
        requires_grad: bool = False,
        quant_type: GGMLQuantizationType | None = None,
    ) -> Self:
        # Accelerate passes only the moved tensor and requires_grad to the constructor.
        if quant_type is None and isinstance(data, GGUFParameter):
            quant_type = data.quant_type
        return super().__new__(cls, data, requires_grad=requires_grad, quant_type=quant_type)


def load_moss_gguf(path: Path, dtype: torch.dtype) -> MOSSImageTransformer2DModel:
    """Load OpenMOSS and Comfy GGUF layouts without expanding quantized matrices."""
    with torch.device("meta"):
        model = MOSSImageTransformer2DModel()
    expected = model.state_dict()
    # Copy-on-write keeps file pages shared without handing Torch a read-only array.
    for tensor in GGUFReader(path, mode="c").tensors:
        value = torch.from_numpy(tensor.data)
        kind = tensor.tensor_type
        if kind == GGMLQuantizationType.BF16:
            value = value.view(torch.bfloat16)
        packed = not value.is_floating_point()
        if packed and kind not in SUPPORTED_GGUF_QUANT_TYPES:
            raise ValueError(f"Unsupported GGUF type {kind.name} for {tensor.name}")
        for name, weight in iter_moss_weights(tensor.name, value):
            target = expected.pop(name, None)
            if target is None:
                raise ValueError(f"Unexpected or duplicate MOSS tensor: {name}")
            module_name, _, field = name.rpartition(".")
            module = model.get_submodule(module_name)
            if packed:
                if not isinstance(module, torch.nn.Linear) or field != "weight":
                    raise ValueError(f"Packed GGUF tensor must be a linear weight: {name}")
                param = _MossGGUFParameter(weight, quant_type=kind)
                if param.quant_shape != target.shape:
                    raise ValueError(f"Invalid GGUF shape for {name}: {param.quant_shape}")
                linear = GGUFLinear(
                    module.in_features, module.out_features, compute_dtype=dtype, device="meta"
                )
                linear.weight = param
                linear.bias = module.bias
                model.set_submodule(module_name, linear)
            else:
                if weight.shape != target.shape:
                    raise ValueError(f"Invalid GGUF shape for {name}: {weight.shape}")
                setattr(module, field, torch.nn.Parameter(weight.to(dtype), requires_grad=False))
    if expected:
        raise ValueError(f"Missing MOSS GGUF tensor: {next(iter(expected))}")
    return model.eval()
