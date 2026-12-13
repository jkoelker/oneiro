"""Stream dense and packed Comfy projections into empty Diffusers modules."""

import json
from collections.abc import Callable, Iterator
from typing import Any

import torch
from torch import nn

_FLOAT = (torch.bfloat16, torch.float16, torch.float32)
_FP8 = {torch.float8_e4m3fn: "float8_e4m3fn", torch.float8_e5m2: "float8_e5m2"}
_GROUPED_BITS = {"w3a8_int8": 3, "asym_w4a8_int8": 4, "w5a8_int8": 5, "w6a8_int8": 6}
_LAYOUTS = {
    "float8_e4m3fn": ("TensorCoreFP8Layout", torch.float8_e4m3fn),
    "float8_e5m2": ("TensorCoreFP8Layout", torch.float8_e5m2),
    "int8_tensorwise": ("TensorWiseINT8Layout", torch.int8),
    "convrot_w4a4": ("TensorCoreConvRotW4A4Layout", torch.int8),
    **dict.fromkeys(_GROUPED_BITS, ("AsymW4A8Int8Layout", torch.int8)),
    "nvfp4": ("TensorCoreNVFP4Layout", torch.uint8),
    "mxfp8": ("TensorCoreMXFP8Layout", torch.float8_e4m3fn),
}


def strip_prefix(key: str) -> str:
    return key.removeprefix("model.diffusion_model.").removeprefix("diffusion_model.")


class _QuantizedLinear(nn.Linear):
    """Keep packed storage and scales as ordinary tensors for Diffusers offload hooks."""

    _layout: str
    _options: dict[str, Any]
    _scale_names: tuple[str, ...]
    _full_precision: bool
    scale: torch.Tensor
    input_scale: torch.Tensor | None
    pre_quant_scale: torch.Tensor | None

    def _quantize_activation(self, input: torch.Tensor) -> torch.Tensor:
        from comfy_kitchen.tensor import QuantizedTensor

        if self._layout == "TensorCoreFP8Layout":
            # Both FP8 formats share a layout, but E5M2 scales can exceed E4M3's range.
            return QuantizedTensor.from_float(
                input, self._layout, scale=self.input_scale, dtype=self.weight.dtype
            )
        return QuantizedTensor.from_float(input, self._layout, scale=self.input_scale)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        """Execute the checkpoint layout or dequantize just this projection for compute."""
        from comfy_kitchen.tensor import QuantizedTensor, get_layout_class

        if self.pre_quant_scale is not None:
            input = input * self.pre_quant_scale.to(input.dtype)
        if self._layout == "TensorCoreFP8Layout" and self.scale.numel() != 1:
            # TorchAO FP8 uses per-output-channel scales, not Comfy's scalar scale.
            weight = self.weight.to(input.dtype).mul_(self.scale)
            return nn.functional.linear(input, weight, self.bias)

        layout = get_layout_class(self._layout)
        params = layout.Params(
            orig_dtype=input.dtype,
            orig_shape=(self.out_features, self.in_features),
            **self._options,
            **{name: getattr(self, name) for name in self._scale_names},
        )
        packed = QuantizedTensor(self.weight, self._layout, params)
        if self._full_precision or not input.is_cuda:
            return nn.functional.linear(input, packed.dequantize(), self.bias)
        if self.weight.dtype == torch.int8:
            # Integer kernels perform their own activation quantization and ConvRot.
            return nn.functional.linear(input, packed, self.bias)
        activation = self._quantize_activation(input.reshape(-1, self.in_features))
        output = nn.functional.linear(activation, packed, self.bias)
        return output.reshape(*input.shape[:-1], self.out_features)


def _configure_quantization(
    family: str,
    module: nn.Linear,
    layer: str,
    weight: torch.Tensor,
    config: dict[str, Any],
    tensors: dict[str, torch.Tensor],
) -> None:
    """Validate Comfy storage against the logical linear dimensions before installing it."""
    fmt = config.get("format")
    if not isinstance(fmt, str) or fmt not in _LAYOUTS:
        raise ValueError(f"Unsupported {family} quantization format for {layer}: {fmt}")
    layout, storage = _LAYOUTS[fmt]
    n, k = module.out_features, module.in_features
    shape = (n, k)
    options: dict[str, Any] = {}
    scales: dict[str, torch.Tensor] = {}
    params = config.get("params", {})
    if not isinstance(params, dict):
        raise ValueError(f"Invalid {family} quantization parameters for {layer}")
    config = {**params, **config}
    full_precision = config.get("full_precision_matrix_mult", False)
    rotated = config.get("convrot", False)
    if not isinstance(full_precision, bool) or not isinstance(rotated, bool):
        raise ValueError(f"Invalid {family} quantization flags for {layer}")

    def take(
        name: str, *shapes: tuple[int, ...], dtype: torch.dtype = torch.float32
    ) -> torch.Tensor:
        tensor = tensors.pop(name, None)
        if tensor is None:
            raise ValueError(f"Missing {family} quantization tensor: {layer}.{name}")
        if tensor.dtype == torch.uint8 and dtype.itemsize == 1:
            tensor = tensor.view(dtype)
        if tensor.shape not in shapes or tensor.dtype != dtype:
            raise ValueError(f"Invalid {family} quantization tensor: {layer}.{name}")
        return tensor

    def scale(name: str, *shapes: tuple[int, ...]) -> torch.Tensor:
        tensor = take(name, *shapes)
        if not torch.isfinite(tensor).all() or not (tensor > 0).all():
            raise ValueError(f"Invalid {family} scale: {layer}.{name}")
        return tensor

    if storage == torch.int8 and (rotated or fmt != "int8_tensorwise"):
        group = config.get("convrot_groupsize", 256)
        if (
            not isinstance(group, int)
            or group < 4
            or group & (group - 1)
            or group.bit_length() % 2 == 0
            or k % group
        ):
            raise ValueError(f"Invalid {family} ConvRot group size for {layer}: {group}")
        options["convrot_groupsize"] = group
    if fmt in _FP8.values():
        scales["scale"] = scale("weight_scale", (), (1,), (n, 1))
    elif fmt == "int8_tensorwise":
        options["convrot"] = rotated
        scales["scale"] = (
            scale("weight_scale", (n, 1)) if rotated else scale("weight_scale", (), (1,), (n, 1))
        )
    elif fmt == "convrot_w4a4":
        linear_dtype = config.get("linear_dtype", "int4")
        if k % 64 or linear_dtype not in ("int4", "int8"):
            raise ValueError(f"Invalid {family} ConvRot W4A4 parameters for {layer}")
        shape = (n, k // 2)
        options["linear_dtype"] = linear_dtype
        scales["scale"] = scale("weight_scale", (n,))
    elif fmt in _GROUPED_BITS:
        group = config.get("group_size", 16)
        bits = _GROUPED_BITS[fmt]
        # Each bit plane must fill whole 8-byte chunks, even the 1-bit plane at 3/5 bits.
        alignment = {4: 16, 6: 32}.get(bits, 64)
        if (
            not isinstance(group, int)
            or group < 4
            or k % group
            or k % alignment
            or (group % 16 and (bits != 4 or 16 % group))
        ):
            raise ValueError(f"Invalid {family} quantization group size for {layer}: {group}")
        shape = (n, k * bits // 8)
        options["group_size"] = group
        relative = tensors.get("weight_s_rel")
        dtype = (
            torch.float32
            if relative is not None and relative.dtype == torch.float32
            else torch.float8_e4m3fn
        )
        scales["scale"] = take("weight_s_rel", (n, k // group), dtype=dtype)
        scales["s_channel"] = scale("weight_s_channel", (n,))
        if bits == 3 or (bits == 4 and "weight_codebook" in tensors):
            scales["codebook"] = take("weight_codebook", (1 << bits,))
    else:
        # Block scales use padded, swizzled 128-row tiles.
        block = 16 if fmt == "nvfp4" else 32
        block_shape = ((n + 127) // 128 * 128, (k + 4 * block - 1) // (4 * block) * 4)
        if fmt == "nvfp4":
            shape = (n, k // 2)
            scales["scale"] = scale("weight_scale_2", (), (1,))
            scales["block_scale"] = take("weight_scale", block_shape, dtype=torch.float8_e4m3fn)
        else:
            scales["scale"] = take("weight_scale", block_shape, dtype=torch.float8_e8m0fnu)
    module.input_scale = None
    module.pre_quant_scale = None
    if fmt == "nvfp4" and "pre_quant_scale" in tensors:
        module.pre_quant_scale = nn.Parameter(scale("pre_quant_scale", (k,), (1, k)), False)
    if storage != torch.int8 and "input_scale" in tensors:
        module.input_scale = nn.Parameter(scale("input_scale", (), (1,)), False)
    if weight.shape != shape or weight.dtype != storage:
        raise ValueError(f"Invalid {family} {fmt} weight for {layer}: expected {shape} {storage}")
    if tensors:
        raise ValueError(f"Unexpected {family} quantization tensor: {layer}.{next(iter(tensors))}")
    install_packed_linear(module, layout, options, scales, full_precision)


def install_packed_linear(
    module: nn.Linear,
    layout: str,
    options: dict[str, Any],
    scales: dict[str, torch.Tensor],
    full_precision: bool,
) -> None:
    """Install the same offloadable projection for checkpoint and on-load quantization."""
    module.__class__ = _QuantizedLinear
    if module.bias is not None:
        # Diffusers casts H3 projection inputs to the first floating parameter's dtype.
        # Keep the compute-precision bias ahead of FP8 storage and its scale tensors.
        weight = module.weight
        del module.weight
        module.weight = weight
    module._layout = layout
    module._options = options
    module._scale_names = tuple(scales)
    module._full_precision = full_precision
    for name, tensor in scales.items():
        module.register_parameter(name, nn.Parameter(tensor, False))


def _quantization_metadata(metadata: dict[str, str], family: str) -> dict[str, dict[str, Any]]:
    """Read legacy Comfy descriptors or the exact layers rotated by Unsloth."""
    if "_quantization_metadata" in metadata:
        config = json.loads(metadata["_quantization_metadata"])
        layers = config.get("layers") if isinstance(config, dict) else None
        if not isinstance(layers, dict) or not all(isinstance(v, dict) for v in layers.values()):
            raise ValueError(f"Invalid {family} quantization metadata")
        return {strip_prefix(name): desc for name, desc in layers.items()}
    if "unsloth_metadata" not in metadata:
        return {}
    config = json.loads(metadata["unsloth_metadata"])
    if not isinstance(config, dict):
        raise ValueError(f"Invalid {family} Unsloth metadata")
    if "activation_rotation" not in config:
        return {}
    names = config.get("activation_rotation_fqns")
    if (
        config["activation_rotation"] != "convrot_hadamard_v1"
        or not isinstance(names, list)
        or not names
        or not all(isinstance(name, str) for name in names)
    ):
        raise ValueError(f"Invalid {family} activation rotation metadata")
    return {
        strip_prefix(name): {
            "format": "int8_tensorwise",
            "convrot": True,
            "convrot_groupsize": config.get("activation_rotation_group"),
        }
        for name in names
    }


def _read_layer(
    family: str,
    checkpoint: Any,
    layer: str,
    fields: dict[str, str],
    config: dict[str, Any] | None,
    legacy_fp8: bool | None,
) -> tuple[torch.Tensor, dict[str, Any] | None, dict[str, torch.Tensor]]:
    """Read one projection and its sidecars, leaving all other weights mapped on disk."""
    if "comfy_quant" in fields:
        encoded = checkpoint.get_tensor(fields.pop("comfy_quant"))
        if encoded.dtype != torch.uint8 or encoded.ndim != 1 or encoded.numel() > 4096:
            raise ValueError(f"Invalid {family} quantization descriptor for {layer}")
        descriptor = json.loads(bytes(encoded.tolist()))
        if not isinstance(descriptor, dict) or (config is not None and config != descriptor):
            raise ValueError(f"Invalid or conflicting {family} quantization descriptor for {layer}")
        config = descriptor
    torchao = "_weight_qdata" in fields
    if torchao:
        if "weight" in fields:
            raise ValueError(f"Duplicate {family} checkpoint tensor: {layer}.weight")
        fields["weight"] = fields.pop("_weight_qdata")
    if "weight" not in fields:
        raise ValueError(f"Missing {family} checkpoint tensor: {layer}.weight")
    weight = checkpoint.get_tensor(fields.pop("weight"))
    if torchao and weight.dtype == torch.int8:
        # Symmetric TorchAO exports may omit the all-zero sidecar entirely.
        if "_weight_zero_point" in fields:
            zero = checkpoint.get_tensor(fields.pop("_weight_zero_point"))
            if zero.dtype != torch.int8 or zero.shape != (weight.shape[0], 1) or zero.any():
                raise ValueError(f"Unsupported {family} INT8 zero point for {layer}")
        if config is None:
            config = {"format": "int8_tensorwise"}
    aux = {name: checkpoint.get_tensor(path) for name, path in fields.items()}
    if torchao and "weight_scale" in aux and aux["weight_scale"].dtype == torch.bfloat16:
        aux["weight_scale"] = aux["weight_scale"].float()
    if weight.dtype in _FP8 and weight.ndim == 2 and config is None:
        config = {"format": _FP8[weight.dtype], "full_precision_matrix_mult": bool(legacy_fp8)}
        if legacy_fp8 is None and not torchao and "weight_scale" not in aux:
            aux["weight_scale"] = torch.ones((), dtype=torch.float32)
    if config is None and (aux or torchao):
        raise ValueError(f"Unexpected {family} checkpoint tensors for {layer}: {', '.join(fields)}")
    return weight, config, aux


def _projection_scales(
    family: str, aux: dict[str, torch.Tensor], index: int, rows: int
) -> dict[str, torch.Tensor]:
    """Split per-row scales on the same boundaries as fused QKV, sharing scalar scales."""
    result = aux.copy()
    for name in ("weight_scale", "weight_s_channel", "weight_s_rel"):
        scale = aux.get(name)
        if scale is not None and scale.numel() != 1:
            # MOSS Q, K and V each span a whole number of 128-row scale tiles.
            if scale.shape[0] != rows:
                raise ValueError(f"Invalid {family} fused QKV {name} shape: {tuple(scale.shape)}")
            result[name] = scale.chunk(3)[index]
    return result


def index_comfy_tensors(checkpoint: Any, family: str) -> dict[str, str]:
    """Index names without loading data, accepting both Comfy transformer prefixes."""
    keys = {}
    for key in checkpoint.keys():
        name = strip_prefix(key)
        if name in keys:
            raise ValueError(f"Duplicate {family} checkpoint tensor: {key}")
        keys[name] = key
    return keys


def load_comfy_weights(
    checkpoint: Any,
    model: nn.Module,
    keys: dict[str, str],
    family: str,
    map_weight: Callable[[str, torch.Tensor], Iterator[tuple[str, torch.Tensor]]],
    *,
    quantized_layers: tuple[str, ...] | None = None,
) -> None:
    """Install projections in the meta model's declared dtypes, preserving packed weights."""
    expected = dict(model.named_parameters())
    descriptors = _quantization_metadata(checkpoint.metadata() or {}, family)
    sources: dict[str, dict[str, str]] = {}
    legacy_fp8 = None
    aliases = {
        "scale_weight": "weight_scale",
        "scale_input": "input_scale",
        "_weight_scale": "weight_scale",
    }
    for name, key in keys.items():
        if name == "scaled_fp8":
            legacy_fp8 = checkpoint.get_tensor(key).numel() == 2
            continue
        if name.endswith(".comfy_attention.config"):
            # Comfy attention preferences are not weights; Diffusers dispatches attention.
            continue
        layer, _, field = name.rpartition(".")
        fields = sources.setdefault(layer, {})
        field = aliases.get(field, field)
        if field in fields:
            raise ValueError(f"Duplicate {family} checkpoint tensor: {key}")
        fields[field] = key

    for layer, fields in sources.items():
        bias = fields.pop("bias", None)
        weight, config, aux = _read_layer(
            family, checkpoint, layer, fields, descriptors.pop(layer, None), legacy_fp8
        )
        for field in ("weight", "bias"):
            if field == "bias" and bias is None:
                continue
            key = f"{layer}.{field}"
            tensor = weight if field == "weight" else checkpoint.get_tensor(bias)
            for index, (target, part) in enumerate(map_weight(key, tensor)):
                param = expected.pop(target, None)
                if param is None:
                    raise ValueError(f"Unexpected or duplicate {family} checkpoint tensor: {key}")
                module_name, _, target_field = target.rpartition(".")
                module = model.get_submodule(module_name)
                if hasattr(part, "quant_type") and not isinstance(module, nn.Linear):
                    # Some Wan files also pack the patch convolution or modulation tables.
                    from diffusers.quantizers.gguf.utils import dequantize_gguf_tensor

                    shape = part.original_shape or part.quant_shape
                    if shape != param.shape:
                        raise ValueError(f"Invalid {family} GGUF shape for {key}: {shape}")
                    part = dequantize_gguf_tensor(part).view(shape)
                if hasattr(part, "quant_type"):
                    from oneiro.pipelines.gguf_checkpoint import gguf_linear

                    if field != "weight" or not isinstance(module, nn.Linear) or config is not None:
                        raise ValueError(f"Unexpected {family} GGUF tensor: {key}")
                    model.set_submodule(module_name, gguf_linear(module, part, key))
                    continue
                if field == "weight" and config is not None:
                    if not isinstance(module, nn.Linear) or (
                        quantized_layers is not None and not layer.endswith(quantized_layers)
                    ):
                        raise ValueError(f"Unexpected {family} quantized tensor: {key}")
                    scales = (
                        _projection_scales(family, aux, index, tensor.shape[0])
                        if part.shape != tensor.shape
                        else aux
                    )
                    _configure_quantization(family, module, layer, part, config, scales)
                else:
                    if part.shape != param.shape or part.dtype not in (*_FLOAT, *_FP8):
                        raise ValueError(
                            f"Invalid {family} tensor {key}: expected shape {tuple(param.shape)}, "
                            f"got {tuple(part.shape)} {part.dtype}"
                        )
                    part = part.to(param.dtype)
                setattr(module, target_field, nn.Parameter(part, requires_grad=False))
    if descriptors:
        raise ValueError(f"Orphaned {family} quantization descriptor: {next(iter(descriptors))}")
    if expected:
        missing = ", ".join(sorted(expected)[:3])
        raise ValueError(f"{family} checkpoint is missing tensors: {missing}")
