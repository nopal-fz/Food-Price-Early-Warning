FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:0.5 /uv /bin/uv
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy DO_NOT_TRACK=true MLFLOW_DISABLE_AGENT_HINT=1 PREFECT_SERVER_ANALYTICS_ENABLED=false
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project
COPY src ./src
COPY flows ./flows
COPY dashboard ./dashboard
RUN uv sync --frozen --no-dev
ENV PATH="/app/.venv/bin:$PATH"
