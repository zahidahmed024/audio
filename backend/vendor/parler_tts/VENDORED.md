# Vendored Parler-TTS (inference only)

Source: https://github.com/huggingface/parler-tts, commit d108732cd57788ec86bc857d99a6cabd66663d68
(`parler_tts/`). License: Apache-2.0 (see LICENSE).

`dac_codec/` holds the Descript Audio Codec network from
https://github.com/descriptinc/descript-audio-codec, commit c7cfc5d2647e26471dc394f95846a0830e7bec34
(`dac/nn/layers.py`, `dac/nn/quantize.py`, `dac/model/dac.py`). License: MIT (see dac_codec/LICENSE).
Indic Parler-TTS does not use it (its checkpoint uses the DAC model built into transformers), but
other Parler-TTS checkpoints on the Hub use the `dac_on_the_hub` wrapper that needs it.

The code is copied here instead of installed because the parler-tts package pins
`transformers==4.46.1`, while the app needs transformers 5 for Indic-Mio and Whisper. The `dac`
package also pulls in descript-audiotools and its many dependencies.

Copied: `configuration_parler_tts.py`, `modeling_parler_tts.py`, `logits_processors.py` and
`dac_wrapper/`. Not copied: `streamer.py` and the training code.

Local changes for transformers 5:

- `__init__.py` and `modeling_parler_tts.py` always register the `dac_on_the_hub` config (with
  `exist_ok=True`) and set `is_dac_integrated_to_transformers = True`.
- `logits_processors.py` uses `torch.isin`, because `transformers.pytorch_utils.isin_mps_friendly`
  was removed.
- `ParlerTTSForCausalLM` and `ParlerTTSForConditionalGeneration` inherit `GenerationMixin`.
- `ParlerTTSForConditionalGeneration.tie_weights` accepts the new arguments and defers to
  transformers. Checkpoints that tie the text encoder to the decoder are refused.
- Cross-attention reads cached keys and values from `cache.layers[i].keys` and `.values`
  instead of the removed `key_cache` and `value_cache` lists.
- Positional embeddings are cast to the model's dtype, so the model runs in float16.
- `ParlerTTSDecoderConfig` defaults `cross_attention_hidden_size` to None, which transformers 4 set
  on every config.
- `ParlerTTSForConditionalGeneration.generate` is rewritten as a self-contained sampling loop.
  The original drove private generation helpers whose signatures changed. Sampling matches the
  old defaults: sampling from the generation config, temperature 1, top-k 50, the delay pattern
  and Parler's end-of-speech rule. It takes an optional `should_stop()` callback.
- `dac_codec/` drops the audiotools base classes and the `torch.jit.script` decorator; its imports
  are made relative.
