# Vendored MioCodec

Source: https://github.com/Aratako/MioCodec, commit f41765d4d6f48649461fbb0c67add80169ce0f00 (`src/miocodec`).
License: MIT (see LICENSE), plus the third-party notice in `licenses/`.

It is copied here instead of installed as a package because its `pyproject.toml` points uv at
CUDA-only PyTorch builds, which cannot be installed on macOS.

Local change: `util.py` loads vocoder checkpoints with `torch.load(..., weights_only=True)`.
