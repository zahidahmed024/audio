# Vendored Demucs (htdemucs inference only)

Source: https://github.com/facebookresearch/demucs, tag v4.0.1 (`demucs/`).
License: MIT (see LICENSE).

Only the files needed to run the htdemucs model are copied: `htdemucs.py`, `hdemucs.py`,
`demucs.py`, `transformer.py`, `spec.py`, `apply.py`, `utils.py` and `states.py`.

It is copied here instead of installed as a package because the PyPI package pulls in
dora-search, omegaconf, lameenc and openunmix, and loads checkpoints with full pickle.

Local changes:

- `hdemucs.py` no longer imports `openunmix`. A stub `wiener` raises `NotImplementedError`; it is
  only used when a model is configured with `cac=False`, which htdemucs is not. `htdemucs.py`
  imports the stub from `hdemucs.py`.
- `states.py` keeps only `set_state` and `capture_init`, without the omegaconf and dora imports.
  `set_state` refuses quantized checkpoints.

The checkpoint itself (`955717e8-8726e21a.th`) is downloaded by the Models page and checked
against its sha256. `backend/app/lab_models.py` loads it with `torch.load(weights_only=True)` and
an explicit allowlist of the classes it contains.
