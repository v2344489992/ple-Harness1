# Dockerfile for PLE custom OpenAI harness
# Builds the harness container for local testing with Docker

FROM python:3.12-slim

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Install uv
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

# Set working directory
WORKDIR /app

# Copy harness source code
COPY . /app/

# Create virtual environment and install dependencies
RUN uv venv --python 3.12 /opt/harness/venv \
    && uv pip install --python /opt/harness/venv/bin/python -r /app/requirements.txt

# Set the serve command as entrypoint
ENTRYPOINT ["/opt/harness/venv/bin/python", "/app/serve.py"]

# Default port for the WebSocket server
EXPOSE 8765