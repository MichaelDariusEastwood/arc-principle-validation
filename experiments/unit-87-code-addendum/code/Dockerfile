# syntax=docker/dockerfile:1
# Unit 87 (zfdjq), the counted test of persistence after capability training: the optional second route to the run's
# environment. No pod of the run is created from an image built here (decision E1505), and none built here is published:
# every pod is created from the published image this file starts from, and the libraries below are installed once on the
# network volume by u87_env_install.py, from the same requirements.lock. A replicator, or the image workflow, can build
# this file to have both in one image; u87_image_check.py holds either route to the same lock, and the tests hold this
# file's base, its variables and its pip command to the ones the run uses.
#
# Registration draft 38 (e5e16bb7): line 184 ("both calculations judge ladder answers with the same interpreter in
# the same environment image, which the code addendum pins"), line 188 (the Unicode Character Database is the pinned
# interpreter's), line 192 (the 8-bit optimiser state "by a library and version fixed in the code addendum") and
# line 210 (the software frozen by hash "with the version of every library it loads").
#
# The image holds the environment only: the interpreter and the locked libraries, never the study's code or data.
#
# Build for linux/amd64 with timestamps rewritten, so that two builds of these bytes can be compared:
#   docker buildx build --platform linux/amd64 --build-arg SOURCE_DATE_EPOCH=0 \
#     --output type=docker,name=u87-second-route:here,rewrite-timestamp=true .
# Every Python distribution comes from requirements.lock by exact wheel and SHA-256, with --no-deps, so nothing is
# resolved at build time. No apt package is installed: the published image already carries python3, sh, GNU coreutils
# (base64, sha256sum, stat), util-linux (setsid), sed and /proc, which u87_pid1.py and u87_pod_job.py need on a pod.

FROM docker.io/library/python:3.12.16-slim-bookworm@sha256:44cf1793efa7c7a476bb0f2cff81443f4a072c90c1cb127e2924933daa3e8c64

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    HF_HUB_DISABLE_TELEMETRY=1 \
    CUBLAS_WORKSPACE_CONFIG=:4096:8 \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    LANG=C.UTF-8

WORKDIR /opt/u87
COPY requirements.lock u87_image_lock.json u87_image_check.py /opt/u87/
RUN python -m pip install --no-index --no-deps --require-hashes --only-binary=:all: --no-compile \
        -r /opt/u87/requirements.lock \
    && python -m pip check \
    && python -I /opt/u87/u87_image_check.py --lock /opt/u87/u87_image_lock.json --no-libraries

CMD ["python", "-I", "/opt/u87/u87_image_check.py", "--lock", "/opt/u87/u87_image_lock.json"]
