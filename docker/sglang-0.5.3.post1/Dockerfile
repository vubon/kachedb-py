# syntax=docker/dockerfile:1
# Stock lmsysorg/sglang:v0.5.3.post1-cu129-amd64 (zero SGLang patches required).
FROM lmsysorg/sglang@sha256:8d8716b94a4547f4d743566f1afb830ec348171dbb7b0d7c4ad284eead0b84b0

ARG TARGETARCH
ARG CUDA_VERSION=12.9.1
RUN test "$TARGETARCH" = amd64 && test "$CUDA_VERSION" = 12.9.1 && \
    python3 -c 'from importlib.metadata import version; assert version("sglang") == "0.5.3.post1"; assert version("torch").split("+", 1)[0] == "2.8.0"'

WORKDIR /opt/kachedb-py
COPY pyproject.toml README.md ./
COPY src ./src

RUN python3 -m pip install --no-cache-dir '.[kv]'
