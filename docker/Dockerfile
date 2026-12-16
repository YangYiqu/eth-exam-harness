FROM python:3.12-slim-bookworm AS base
RUN apt-get update && apt-get install -y --no-install-recommends \
    g++ openjdk-17-jdk-headless nodejs \
    && rm -rf /var/lib/apt/lists/*
ENV PYTHONDONTWRITEBYTECODE=1 HOME=/tmp LANG=C.UTF-8
WORKDIR /work
USER 65534:65534

FROM base AS scientific
USER root
COPY requirements-scientific.txt /tmp/requirements-scientific.txt
RUN python -m pip install --no-cache-dir --only-binary=:all: -r /tmp/requirements-scientific.txt \
    && python -m pip check
LABEL org.exam-harness.python-packages="numpy,scipy,sympy,pandas,matplotlib,sklearn,networkx,PIL,control"
ENV OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/matplotlib
USER 65534:65534

FROM base AS standard
