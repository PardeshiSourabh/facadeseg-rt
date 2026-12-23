# CPU image by default. For an NVIDIA GPU, add: --build-arg RUNTIME=gpu
FROM python:3.12-slim-trixie@sha256:d348349087e79cfc52b4a3eda389c62ff9cee8f71f01cafb9e0f4e3e7eb70c14 AS build
COPY --from=ghcr.io/astral-sh/uv:0.14.0@sha256:63f073253f2826c7776cfd6072c08003422c4ada0ed87c7edc734ad2358f2c7f /uv /usr/local/bin/uv
WORKDIR /app
COPY pyproject.toml uv.lock README.md LICENSE THIRD_PARTY.md ./
COPY src ./src
ARG RUNTIME=cpu
RUN uv sync --locked --no-dev --no-editable --extra "$RUNTIME" --python-preference only-system

FROM python:3.12-slim-trixie@sha256:d348349087e79cfc52b4a3eda389c62ff9cee8f71f01cafb9e0f4e3e7eb70c14
COPY --from=build /app/.venv /app/.venv
ENV PATH="/app/.venv/bin:$PATH" FACADESEG_RT_CACHE=/cache
RUN useradd --create-home app && install -d -o app /cache /work
USER app
VOLUME /cache
WORKDIR /work
ENTRYPOINT ["facadeseg-rt"]
