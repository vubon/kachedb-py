# syntax=docker/dockerfile:1
# vllm/vllm-openai:v0.11.1, with the amd64 manifest selected at build time.
FROM vllm/vllm-openai@sha256:d5b12dfb74d605615f8b29ebafaa52294c118bcac7bc9e941785c4108fdb913a

ARG TARGETARCH
ARG CUDA_VERSION=12.9.1
RUN test "$TARGETARCH" = amd64 && test "$CUDA_VERSION" = 12.9.1 && \
    python3 -c 'from importlib.metadata import version; assert version("vllm") == "0.11.1"; assert version("torch").split("+", 1)[0] == "2.9.0"'

WORKDIR /opt/kachedb-py
COPY pyproject.toml README.md ./
COPY src ./src
COPY docker/vllm-0.11.1/ready-save-wakeup.patch /tmp/kachedb-ready-save.patch

RUN python3 -m pip install --no-cache-dir '.[kv]' && \
    apt-get update && apt-get install -y --no-install-recommends patch && \
    patch --batch --forward -p1 -d "$(python3 -c 'from importlib.metadata import distribution; print(distribution("vllm").locate_file("."))')" \
        -i /tmp/kachedb-ready-save.patch && \
    rm -rf /var/lib/apt/lists/*
