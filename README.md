# Oneiro

Discord bot for local image and video generation using Hugging Face Diffusers and Civitai.

## Installation

```bash
pip install -e ".[dev]"
```

## Usage

```bash
export TOKEN="your-discord-bot-token"
python -m oneiro
```

Or after installation:

```bash
oneiro
```

## Configuration

Config uses layered TOML with hot-reload:

- **Base config**: Required, primary settings (`config.toml`)
- **Overlay config**: Optional, overrides base values
- **State file**: JSON, runtime-persisted values

The bundled config includes Krea 2 Turbo and Raw profiles. The official model repositories
may require accepting their Hugging Face license and setting `HF_TOKEN` before loading.

### Modular pipeline migration

Oneiro uses released `diffusers>=0.43.0` (no VCS dependency) and native family workflows.
Hosted image model types are `flux1`, `flux2`, `flux2-klein`, `moss`, `minimax-h3-image`,
`qwen`, `krea2`, and `zimage`.
`type = "civitai"` selects the checkpoint source, **not** its architecture: SDXL/Pony/
Illustrious and SD3/3.5 are retained through that source, alongside the hosted families.

| Actual family | Product workflows |
|---------------|-------------------|
| FLUX.1 dev/schnell | Text, denoising image-to-image |
| FLUX.2 / Klein distilled/base | Text, image-conditioned generation (not denoising) |
| Qwen-Image | Text, denoising image-to-image, masks |
| Krea 2 Raw/Turbo | Text, denoising image-to-image, masks, reference conditioning |
| MOSS Image | Text, denoising image-to-image |
| MiniMax H3 Image | Text, reference-image editing |
| Z-Image Turbo recipe | Text, denoising image-to-image, native masks |
| SDXL/Pony/Illustrious checkpoints | Text, denoising image-to-image, masks |
| SD3/3.5 checkpoints | Text, denoising image-to-image |

Before reusing an older config or persisted state:

1. Remove SD1/SD2, PixArt, Kolors, Hunyuan-DiT, Lumina, and AuraFlow profiles. Their
   backend mappings are retired. Missing/unknown CivitAI `base_model` metadata is an error,
   never an SDXL fallback; a remote family's metadata cannot be bypassed with an override.
2. Remove checkpoint `pipeline_class` and `sequential_cpu_offload`. Use a known
   `base_model` for local files and `offload_type = "sequential"` when desired. Remove
   legacy capability/default toggles such as `supports_negative_prompt`,
   `requires_negative`, and `quantized`; native inputs and component configs decide these.
3. Keep `repo` for hosted models; use `checkpoint_path` or `civitai_model_id` plus optional
   `civitai_version_id` for checkpoints. `component_repo` supplies missing native components;
   `single_file_config_repo` supplies single-file conversion config. Existing family-specific
   component overrides (for example `krea2_component_repo` and `sdxl_component_repo`) remain.
   `/fetch` persists the resolved `family`, `variant`, and `component_repo` together with
   those CivitAI IDs, not legacy pipeline-class/offload overrides.
4. For custom variant-sensitive sources, specify `variant`: FLUX.1 `dev`/`schnell`,
   hosted FLUX.2 `dev`, Klein `distilled`/`base`, Krea `raw`/`turbo`, Qwen `image`,
   Z-Image `turbo`. These sources resolve known official variants and reject explicit
   contradictions. FLUX.2 checkpoints always select the native FLUX.2 graph from
   `base_model`; their component-source `variant` is neither required nor validated.
   Repository-name substrings are not a recipe detector.

The retained profiles in `config.toml` keep their sampling defaults: Krea Turbo 8 steps/0.0
guidance, Raw 28/4.5, Klein distilled 4/1.0 (base 50/4.0). Discord uses profile `steps` and
`guidance_scale`, with `/model` persisted overrides and `/dream` per-request overrides.
Qwen's existing `true_cfg_scale` profile key maps to native CFG guidance. Negative prompts
are not synthesized. Controls are validated against the actual loaded recipe again at
execution, so a queued request cannot silently use stale capabilities after a model switch.

CFG and negative prompts are recipe-specific, not a universal switch. Krea Raw accepts
negative prompts and CFG; Turbo rejects negatives and non-recipe guidance. FLUX.1/2 and
Klein do not expose negative prompts here; Schnell and distilled Klein reject unsupported
guidance overrides. Qwen and SDXL/SD3 use native CFG; Qwen and classic SDXL/SD3 checkpoint
guidance `<=1` preserve positive-only/no-CFG sampling, with the native LCM recipe retained.
Z-Image Turbo rejects negative prompts, including masks, because its fixed guidance 0
does not apply negative conditioning. Z-Image mask generation remains its native pipeline,
sharing components, adapters, and placement with the modular owner; source and mask align
to the requested size.

### Local video

`/video` defaults to [Wan 2.2 TI2V-5B](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B-Diffusers)
for silent text-to-video or first-frame animation. It loads on demand. The bundled
`[video.models.wan]` profile uses 960×544, 50 steps and model offload on CUDA.
Set `video.default_model` to a configured video profile name to change the default.
Configure landscape dimensions in multiples of 32. Video and image jobs share one queue
and GPU. Switching releases the previous weights; the next `/dream` reloads the selected
image model and sampler.

[MiniMax H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) generates synchronized
stereo audio and video. To opt in, review the license below and uncomment
`[video.models.minimax-h3]` and its settings in `config.toml`. This profile needs
BF16-capable CUDA and substantial CPU memory for offload. It defaults to INT8 for
both transformer and text encoder. [Diffusers' memory guide](https://huggingface.co/docs/diffusers/v0.43.0/en/api/pipelines/minimax_h3)
estimates around 75 GB of RAM for INT8. Budget disk for the original weights as well.
Text and keyframes share one transformer; references load a different checkpoint.

### MiniMax licenses and H3 Image

The [video](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE) and
[image](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/blob/main/LICENSE) community
licenses exclude the US, UK, EU and South Korea. Check rights for your deployment,
users and outputs, and provide the applicable agreement to users. Third-party hosting
of H3 Image, including quantized derivatives, requires
[prior written authorization](https://platform.minimax.io/console/license).
Both models are disabled by default. Only set `[minimax]` `image_authorized = true`
once authorized; this allows H3 Image downloads and use, not video.

For official image weights also enable `[models.minimax-h3-image]`. Alternatively,
with state persistence enabled, fetch a [pruned Civitai transformer](https://civitai.com/models/3045867/minimax-h3-image-int8int6int4):

```text
/fetch url:https://civitai.com/models/3045867/minimax-h3-image-int8int6int4 name:h3-int6 precision:int6
/model model:h3-int6
/dream prompt:a glass observatory at dusk
```

Choose `int8`, `int6` (W6A8) or `int4` (W4A8). A URL with `modelVersionId` pins that
version. These are image transformers, not video models. The image VAE and, by default,
the Qwen3-VL conditioner come from MiniMax. On CUDA the conditioner defaults to INT8; set
`text_encoder_quantization = "none"` for native precision. Group offload uses
non-streamed leaves. Sampling is fixed at six steps, guidance 1. Use `reference_image`
or `image` for edits (`<Picture 1>` in the prompt), without masks, strength, negative
prompts or scheduler overrides. The native recipe renders at least 2048² pixels before
resizing to the requested dimensions.

### Prequantized H3 text encoder

For H3 video or H3 Image, replace `text_encoder_quantization` with `text_encoder` to
load the [Qwen3-VL GGUF pair](https://huggingface.co/joeygambino/MiniMax-H3-encoder-GGUF)
instead of downloading the original encoder weights. For example, after checking the
license, use this profile for `/video model:h3-gguf`:

```toml
[video.models.h3-gguf]
type = "minimax-h3"
transformer = "joeygambino/MiniMax-H3-curve-GGUF:fl2va/MiniMax-H3-fl2va-curve-Q5_1.gguf"
transformer_ref = "joeygambino/MiniMax-H3-curve-GGUF:ref2va/MiniMax-H3-ref2va-curve-Q5_1.gguf"
text_encoder = "joeygambino/MiniMax-H3-encoder-GGUF:MiniMax-H3-encoder-Q4_K_M.gguf"
cpu_offload = true
width = 864
height = 480
steps = 20
```

`Q4_K_M` and `Q5_K_M` use the same `MiniMax-H3-encoder-mmproj-F16.gguf` vision
sidecar. Oneiro looks beside the encoder in the same Hub repository or local folder.
For renamed files or separate locations, set `mmproj` explicitly. Both settings
accept a local path or `repo:filename`. The pair is required even for text-only
jobs so the loaded model can also process image and video references. The H3
repository still supplies the tokenizer, processor, configuration and VAEs.

### H3 and Wan quantization

Set `quantization` for the transformer and `text_encoder_quantization` independently
in an image or video profile. Both accept these **load-time** modes:

| Setting | Storage / compute |
|---|---|
| `none` | Native model precision (default for Wan and the hosted H3 Image transformer) |
| `int8`, `int8-dynamic` | INT8 weights, respectively native or dynamic INT8 activations |
| `fp8`, `fp8-e5m2` | Row-scaled FP8 weights, E4M3 or E5M2 |
| `nf4` | Blockwise NormalFloat 4-bit weights |
| `int3`, `int4`, `int5`, `int6` | Grouped ConvRot W3A8, W4A8, W5A8 or W6A8 |
| `convrot8`, `w4a4` | Rotated INT8 or INT4 |
| `mxfp8`, `nvfp4` | Block-scaled FP8 or FP4 |

These modes still download the original weights. They compress linear layers, not
VAEs, vision encoders or sensitive input/output heads. Fewer bits can reduce quality
and may be slower: hardware and layout determine whether a fast kernel is available
or weights are unpacked for compute. Start with `int8` before trying lower bit widths.

H3 group offload does not support `nf4` for either the transformer or text encoder.
Choose another mode or set `cpu_offload = false` if both fit in GPU memory.

For an **already quantized transformer**, omit `quantization` and set `transformer`
to a local path or `repo:filename`. Use a matching Comfy-format `.safetensors` or
`.gguf` file for H3 Image, H3 video FL2VA (text/keyframes), or Wan 2.2 TI2V-5B.
For H3 video references use `transformer_ref` with a REF2VA file, not FL2VA.
A partition without a file uses the configured repository. The separate text encoder
setting still applies. Do not use pickled `.pt` files or a different Wan architecture.

H3 supports pruned and full Comfy transformers and the
[Unsloth H3 Image FP8/INT8 SafeTensors](https://huggingface.co/unsloth/MiniMax-H3-Image-FP8).
The single-file readers handle dense
BF16/FP16/FP32, scaled FP8, MXFP8, INT8, ConvRot W4A4, grouped W3A8 through W6A8,
NVFP4 and Diffusers-supported GGUF types. Not every model is published in every
format. For Civitai H3 Image and MOSS, `/fetch precision:` selects a **file**, not a
conversion: `auto`, `bf16`, `fp16`, `fp32`, `fp8`, `mxfp8`, `int8`, `int6`, `int5`,
`int4`, `int3`, `nvfp4` or `gguf`.

### MOSS Image

Select `/model moss-image` for the hosted SFT weights. For a CivitAI MOSS Image checkpoint,
use `/fetch` with its model URL, then switch to the returned model name. Choose a file with
`precision:fp8`, `precision:int8`, or `precision:gguf`, for example. `auto` prefers BF16.
Downloads may require `CIVITAI_API_KEY`.

MOSS defaults to **7 steps, CFG 1.0, flow-matching Euler** (shift 5). For checkpoints that
recommend Euler Ancestral with Simple scheduling, use `scheduler:euler_a` on `/dream` for
one image or on `/model` for the loaded model. Use `scheduler:euler` to switch back.
At CFG 1 only the positive prompt runs; increase guidance to use a negative prompt.
Dimensions must be multiples of 16. MOSS masks, reference conditioning, LoRAs and embeddings
are not supported.

Local `type = "civitai"` profiles use `base_model = "MOSS Image"` and `checkpoint_path`.
Hosted `type = "moss"` also accepts a replacement `transformer` as a path or `repo:filename`.
MOSS accepts the same single-file formats listed above.
Quantizing the transformer does not quantize the Qwen3.5 text encoder or the FP32 FLUX.2 VAE.

The Apache-2.0 [local implementation](src/oneiro/pipelines/backports/moss/) adapts
[OpenMOSS and Hugging Face's modular blocks](https://huggingface.co/OzzyGT/moss_image_custom_blocks/tree/2f5c1ccd9a908a8af48ed5084cc7082f7983d4c7)
and [transformer](https://huggingface.co/OzzyGT/MOSS_Image_SFT_diffusers/tree/d720d07babdeedc0848f224c705155d5076d84e2).
Oneiro loads component weights without executing remote Python.

### Placement and quantization

`cpu_offload = true` defaults to `offload_type = "group"` on CUDA for image
families, including Qwen checkpoints. `"model"` uses native component-manager offload;
`"sequential"` is explicit. `cpu_offload = false` disables offload. Group controls are
`group_offload_type = "leaf_level"` or `"block_level"`, `group_offload_use_stream` (default
true), and `group_offload_num_blocks_per_group` (block-level default 1). Placement is shared,
not reinstalled for each workflow. Streaming is disabled for FP8-bearing components.
With group offloading, MOSS always moves its Qwen3.5 text encoder in whole decoder blocks.
The transformer and VAE still use the configured granularity.

Hosted FLUX.2 retains repository-native BNB quantization. Qwen's `transformer` accepts a
local single file or `repo:filename`; `.gguf` selects native GGUF loading. Transformer-only
Qwen/FLUX.2/Klein/Z-Image checkpoint loaders also recognize GGUF. Krea's Comfy checkpoint
conversion preserves FP8 weights, scales, and quantized layer identities using
`comfy-kitchen`; placement does not cast those weights to the activation dtype. Qwen
checkpoint `qwen_transformer_dtype`/`transformer_dtype` remains an explicit conversion knob,
not a promise that every FP8 file format is supported. Compatible LoRAs use the native loader;
textual inversions are limited to supported SDXL and FLUX.1 checkpoint recipes. Incompatible
global embedding auto-load entries warn and skip; model-specific embeddings remain required.
Download and native loading errors still fail rather than risk partially loaded resources.

### Environment Variables

| Variable | Required | Description |
|----------|----------|-------------|
| `TOKEN` | Yes | Discord bot token |
| `CONFIG_PATH` | No | Base config path (default: `config.toml`) |
| `CONFIG_OVERLAY_PATH` | No | Overlay config for overrides |
| `STATE_PATH` | No | Runtime state persistence (JSON) |
| `HF_HOME` | No | Hugging Face cache directory |
| `HF_TOKEN` | No | Hugging Face token for gated model repositories |
| `CIVITAI_API_KEY` | No | Civitai API key for downloading restricted models |
| `CIVITAI_CACHE_DIR` | No | Civitai cache directory (default: `~/.cache/civitai`) |
| `ENABLE_PROGRESS_BARS` | No | Set to `1` to enable tqdm progress bars (disabled by default) |

## Discord Commands

| Command | Description |
|---------|-------------|
| `/dream` | Generate an image from a text prompt |
| `/video` | Generate an MP4 from text and optional media |
| `/model` | Switch the active image model |
| `/queue` | Check your queue status |
| `/config` | Show current configuration |
| `/fetch` | Fetch and auto-configure a model from Civitai URL |

Both `/dream` and `/video` confirm queue position privately, then post status and
spoilered results in the channel, even after the interaction expires. The bot needs
Send Messages (Send Messages in Threads for threads) and Attach Files.

### /video Parameters

```text
/video prompt:Waves break over a lighthouse at sunrise duration:5 aspect_ratio:16:9 seed:42
/video prompt:A slow tracking shot with ocean sounds model:minimax-h3 image:shore.png
```

`prompt` is required. Optional: `model`, `duration` (5–15 whole seconds, default 5),
`aspect_ratio` (`16:9`, `9:16`, `1:1`), `seed` and `image` (first frame).
H3 also accepts a `last_image`, alone or with the first frame. H3 keyframes and
reference images must have aspect ratios between 1:4 and 4:1. Instead of keyframes,
H3 accepts up to 12 references: `reference_1`–`reference_9` for images,
`video_1`–`video_3` for MP4/WebM/MOV and `audio_1`–`audio_3` for WAV/FLAC/M4A/MP3/OGG.
Use an image or video with audio references. Inputs are ordered by type then slot.
Clips must be at least 2 seconds each, at most 15 seconds total per type; reference
videos support up to 1080p and 1–60 fps. Attachments are limited to 25 MiB each,
50 MiB combined.

The H.264 MP4 result reports actual duration: each model rounds to a valid frame count at
24 fps. Oversized results are rejected rather than uploaded partially.

### /dream Parameters

| Parameter | Description |
|-----------|-------------|
| `prompt` | Text prompt for generation (required) |
| `negative_prompt` | What to avoid in the image |
| `image` | Initial image for denoising, or conditioning image for FLUX.2/Klein or H3 Image |
| `mask` | Mask image for supported inpaint models (white = repaint, black = keep) |
| `reference_image` | One optional reference attachment for supported conditioning workflows |
| `strength` | Denoising only: finite `0 < strength <= 1`; omitted resolves to 0.75 at execution |
| `width` | Image width (512, 768, 1024) |
| `height` | Image height (512, 768, 1024) |
| `seed` | Random seed (-1 for random) |
| `steps` / `guidance_scale` | Per-request sampling controls, subject to the native recipe |
| `lora` | LoRA(s) to apply (see below) |
| `scheduler` | SDXL-family checkpoint overrides; MOSS Image accepts `euler` and `euler_a` (Simple) |

Masks require `image`; reference and initial/mask images cannot be combined. Reference and
`image_conditioned` workflows reject denoising strength rather than treating it as conditioning
weight. Explicit zero strength is invalid, including before attachment reads or resource work.
Discord exposes one `reference_image`; the backend accepts multiple ordered references for
native workflows that support them. Attachments can be PNG, JPEG, WebP, HEIC/HEIF, AVIF,
TIFF, or BMP, at most 25 MiB each and at most `4096 * 4096` decoded pixels. Image orientation
is preserved; multi-image files use the HEIF primary image or the first TIFF/AVIF frame.
JPEG phone photos with MPF/MPO secondary images use their primary (first) image.
Generated results and input thumbnails are PNG. Completion metadata reports the actual
execution model/workflow and shows strength only for denoising workflows.
Results use Components V2 cards: generated images and optional input thumbnails have
independent spoiler overlays while metadata stays visible. Spoilers follow the viewer's
Discord settings; they are not access control. React ❌ to delete a result.

### LoRA Usage

The `lora` parameter supports multiple formats:

```
# Named LoRA from config
/dream prompt:"a portrait" lora:my-lora

# Named LoRA with custom weight
/dream prompt:"a portrait" lora:my-lora:0.8

# Direct Civitai reference (downloads on-demand)
/dream prompt:"a portrait" lora:civitai:12345

# Civitai reference with weight
/dream prompt:"a portrait" lora:civitai:12345:0.7

# Multiple LoRAs
/dream prompt:"a portrait" lora:my-lora:0.8,civitai:12345:0.5
```

## Civitai Integration

Oneiro supports downloading and using models from [Civitai](https://civitai.com):

- **LoRAs**: Use in `/dream` via `lora:civitai:<id>` or fetch with `/fetch`
- **Checkpoints**: Fetch with `/fetch` and switch with `/model`
- **Embeddings**: Fetch with `/fetch` for textual inversions

### /fetch Command

Download and auto-configure resources from Civitai:

```
/fetch url:https://civitai.com/models/12345
/fetch url:https://civitai.com/models/12345 name:my-custom-name
```

The command automatically:
- Detects resource type (LoRA, Checkpoint, Embedding)
- Downloads to the cache directory
- Configures the resource in the state file
- Shows usage instructions

### API Key

Some Civitai models require authentication. Set `CIVITAI_API_KEY` to download restricted content:

1. Go to https://civitai.com/user/account
2. Generate an API key
3. Set the environment variable

See `config.toml` for full configuration options with examples.

## Container and acceptance checks

`Containerfile` uses these official, immutable runtime sources (no image substitution):

- `ghcr.io/astral-sh/uv:0.12.23@sha256:61d393e44e249f2e4b526b6c7ddcecce245946826e608e11c93ad4f5bba55b21`
- `docker.io/pytorch/pytorch:2.14.1-cuda13.2-cudnn9-runtime@sha256:c4ab67f95221a342dff0e8ca4543a7b8885f79f7a0029c0e2e39685d5eaf1722`

The image installs into the base Python with a disposable-image PEP 668 override and constrains
Torch to the base's installed wheel. The unused `spin` developer tool is removed because its
Click cap conflicts with required Hugging Face Hub. The final Oneiro wheel install uses
`--no-deps`. No shadow virtualenv or replacement Torch is installed.

```bash
podman build -f Containerfile -t localhost/oneiro:modernization .
podman run --rm -i --network=none \
  -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e CUDA_VISIBLE_DEVICES=-1 \
  --entrypoint python localhost/oneiro:modernization - < tests/runtime_container_smoke.py
```

The smoke check imports the **installed** package, native blocks, backport and quantization
modules, verifies one unchanged CUDA-enabled Torch distribution and packaged license/provenance,
checks native AVIF support and the maintained HEIF codec,
and runs `uv pip check --system`. It loads no model assets, connects no bot, mounts no production
config, and allocates no GPU. The wheel gate builds offline using installed Setuptools:

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python -m pytest \
  tests/test_packaging.py::test_backport_is_in_built_wheel -q
```

These checks and tiny local-weight workflow tests validate packaging/interfaces, **not** real
model inference, FP8/GGUF GPU kernels, VRAM/throughput, or image quality. Those remain unverified;
no deployment or production inference is implied by a successful import.

### Local Krea backport

The isolated [Krea backport](src/oneiro/pipelines/backports/krea2/PROVENANCE.md) derives from
Diffusers PR #14370 revision `e67bd2caf337868c70259ad6e4edda5101af2864`. Its eight local modules,
Apache-2.0 [license](src/oneiro/pipelines/backports/krea2/LICENSE), and provenance ship in the wheel.
It reuses released attention fixes and adds image/mask/reference workflows without patching
site-packages. The **original Turbo graph initializes before workflow pruning**, preserving its
native defaults. Remove this backport only when a released Diffusers provides all four Raw/Turbo
workflows and the existing tiny workflow, checkpoint-shape, and initialization tests pass against
the native replacements; then switch the local imports and remove its modules/package-data entry.

## License

Oneiro: MIT - see [LICENSE](LICENSE). The local Krea-derived code retains Apache-2.0 notices
and provenance as linked above. Model repository licenses are separate.

HEIF decoding uses maintained `pillow-heif` (BSD-3-Clause Python code). Its binary wheels
are distributed under GPLv2 because they bundle the x265 encoder; bundled libheif and
libde265 are LGPLv3. The runtime image includes this dependency. Bundled codec licenses
and source references ship in its installed distribution.
