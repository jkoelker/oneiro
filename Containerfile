# Oneiro - Discord bot with embedded Diffusers image generation
FROM ghcr.io/astral-sh/uv:0.13.15@sha256:9e1afff0fa28872489c48436636abdb8b81f1a7cb4ad2052e73cb28b834f0027 AS uv
FROM docker.io/pytorch/pytorch:2.15.0-cuda13.2-cudnn9-runtime@sha256:924707fa828f821c9a82d987b405675df6369eee5ce368aece6757b025ffcde5

WORKDIR /app

# Install uv from the official container image
COPY --from=uv /uv /uvx /bin/

# Install dependencies first for caching (only rebuilds when pyproject.toml changes)
COPY pyproject.toml README.md LICENSE ./
# This disposable image uses distro-managed Python; retain its existing Torch wheel.
# spin is unused development tooling whose Click cap conflicts with Hugging Face Hub.
RUN python -c 'from importlib.metadata import version; print("torch==" + version("torch"))' > /app/runtime-constraints.txt \
    && uv pip uninstall --system --break-system-packages spin \
    && mkdir -p src/oneiro \
    && touch src/oneiro/__init__.py \
    && uv pip install --system --break-system-packages --no-cache --constraint /app/runtime-constraints.txt .

# Copy source and reinstall without deps (fast rebuild on source changes)
COPY config.toml .
COPY src/ src/

# Discard the bootstrap wheel's build cache before installing the real package initializer.
RUN rm -rf /app/build && uv pip install --system --break-system-packages --no-cache --no-deps .

# Environment configuration
ENV HF_HOME=/data/huggingface
ENV PYTHONUNBUFFERED=1
ENV CONFIG_PATH=/config/base.toml
ENV CONFIG_OVERLAY_PATH=/data/config.toml

# Run the bot
CMD ["python", "-m", "oneiro"]
