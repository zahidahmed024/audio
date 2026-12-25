# Vendored Chatterbox Multilingual

Source: https://github.com/resemble-ai/chatterbox, commit ab55923c27757c90cfcc407baa57dc25a7d25217
(`src/chatterbox/models`). License: MIT (see LICENSE). Files under `s3gen` that come from CosyVoice,
Matcha-TTS, HiFi-GAN and 3D-Speaker keep their own notices.

`s3tokenizer/model_v2.py` comes from the `s3tokenizer` package, version 0.3.0 (Apache-2.0, see
`licenses/s3tokenizer.LICENSE`).

It is copied here instead of installed because the package pins old versions of torch, transformers,
librosa and numpy, and pulls in gradio.

Local changes:

- Only what speech generation needs: no Turbo model, training code, voice conversion or other languages' text tools.
- `t3/t3.py` is a shorter rewrite of the sampling loop, without the Hugging Face `generate` wrapper.
- `s3gen/matcha/transformer.py` replaces the `diffusers` block with an equal one in plain PyTorch.
- `s3tokenizer/model_v2.py` joins three upstream files and drops audio over 30 s, ONNX and v1/v3 support.
- `print` and progress bars removed.

The watermark (`resemble-perth`) is applied in `app/engines/chatterbox.py`, as upstream does.
