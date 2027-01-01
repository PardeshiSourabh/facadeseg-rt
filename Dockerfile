# CPU image by default. For an NVIDIA GPU, add: --build-arg RUNTIME=gpu
FROM python:3.15-slim-trixie@sha256:0f67aa500f18586fe4e9bb124c4431661e28e5254fddab76027fc8b8fc751b8a AS build
COPY --from=ghcr.io/astral-sh/uv:0.14.0@sha256:63f073253f2826c7776cfd6072c08003422c4ada0ed87c7edc734ad2358f2c7f /uv /usr/local/bin/uv
WORKDIR /app
COPY pyproject.toml uv.lock README.md LICENSE THIRD_PARTY.md ./
COPY src ./src
ARG RUNTIME=cpu
RUN uv sync --locked --no-dev --no-editable --extra "$RUNTIME" --python-preference only-system

FROM python:3.15-slim-trixie@sha256:0f67aa500f18586fe4e9bb124c4431661e28e5254fddab76027fc8b8fc751b8a
COPY --from=build /app/.venv /app/.venv
ENV PATH="/app/.venv/bin:$PATH" FACADESEG_RT_CACHE=/cache
RUN useradd --create-home app && install -d -o app /cache /work
USER app
VOLUME /cache
WORKDIR /work
ENTRYPOINT ["facadeseg-rt"]
