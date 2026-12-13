"""Memory-mapped GGUF tensors and offloadable Diffusers projections."""

from collections.abc import KeysView
from contextlib import AbstractContextManager
from math import prod
from pathlib import Path
from typing import Self

import torch
from diffusers.quantizers.gguf.utils import (
    SUPPORTED_GGUF_QUANT_TYPES,
    GGUFLinear,
    GGUFParameter,
    dequantize_gguf_tensor,
)
from gguf import GGML_QUANT_SIZES, GGMLQuantizationType, GGUFReader, GGUFValueType
from torch import nn


class _OffloadGGUFParameter(GGUFParameter):
    """Keep the packed layout when Accelerate rebuilds a parameter on or off meta."""

    original_shape: tuple[int, ...] | None = None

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


class GGUFCheckpoint(AbstractContextManager):
    """Expose a safe_open-style index without reading or expanding any weights up front."""

    def __init__(self, path: str | Path) -> None:
        # Copy-on-write shares file pages without handing Torch a read-only array.
        reader = GGUFReader(path, mode="c")
        self._fields = reader.fields
        self._tensors = {tensor.name: tensor for tensor in reader.tensors}

    def __exit__(self, *exc: object) -> None:
        # Only the NumPy views retained by installed Torch weights keep the mapping alive.
        self._fields.clear()
        self._tensors.clear()

    def keys(self) -> KeysView[str]:
        return self._tensors.keys()

    def metadata(self) -> dict[str, str]:
        return {
            key: field.contents()
            for key, field in self._fields.items()
            if field.types == [GGUFValueType.STRING]
        }

    def get_tensor(self, key: str) -> torch.Tensor:
        tensor = self._tensors[key]
        value = torch.from_numpy(tensor.data)
        kind = tensor.tensor_type
        if kind == GGMLQuantizationType.BF16:
            value = value.view(torch.bfloat16)
        if kind == GGMLQuantizationType.I8 and key.endswith(".comfy_attention.config"):
            return value.view(torch.uint8)

        original = self._fields.get(f"comfy.gguf.orig_shape.{key}")
        shape = None
        if original is not None:
            dims = original.contents()
            if (
                not isinstance(dims, list)
                or not dims
                or not all(isinstance(dim, int) and dim > 0 for dim in dims)
                or prod(dims) != tensor.n_elements
            ):
                raise ValueError(f"Invalid GGUF original shape for {key}: {dims}")
            shape = tuple(dims)
        if value.is_floating_point():
            return value.view(shape) if shape else value
        if kind not in SUPPORTED_GGUF_QUANT_TYPES:
            raise ValueError(f"Unsupported GGUF type {kind.name} for {key}")
        if shape and shape[-1] % GGML_QUANT_SIZES[kind][0] == 0:
            value = value.view(*shape[:-1], -1)
            shape = None
        param = _OffloadGGUFParameter(value, quant_type=kind)
        param.original_shape = shape
        return param


class _ReshapedGGUFLinear(GGUFLinear):
    """Comfy can pack across rows, e.g. 2688-wide H3 AdaLN with 256-value K blocks."""

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        weight = dequantize_gguf_tensor(self.weight).view(self.out_features, self.in_features)
        return nn.functional.linear(inputs, weight.to(self.compute_dtype), self.bias)


def gguf_linear(module: nn.Linear, weight: GGUFParameter, key: str) -> GGUFLinear:
    """Replace an empty projection, validating logical dimensions, not packed byte counts."""
    original = getattr(weight, "original_shape", None)
    shape = original or weight.quant_shape
    if shape != module.weight.shape:
        raise ValueError(
            f"Invalid GGUF shape for {key}: expected {tuple(module.weight.shape)}, got {shape}"
        )
    cls = _ReshapedGGUFLinear if original else GGUFLinear
    linear = cls(
        module.in_features, module.out_features, compute_dtype=module.weight.dtype, device="meta"
    )
    # Wan casts timesteps to the first parameter's dtype. Register the packed
    # weight after the compute-precision bias, as for Comfy projections.
    del linear.weight
    linear.bias = module.bias
    linear.weight = weight
    return linear
