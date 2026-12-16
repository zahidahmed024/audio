"""The vendored Parler-TTS code runs on the installed transformers version.

A tiny random model is built from configs, so no download is needed. It checks loading the
package, the rewritten generation loop (delay pattern, end of speech, KV cache) and decoding
codes to audio with transformers' DAC model.
"""

import sys

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from app.engines.parler import VENDOR_DIR  # noqa: E402

if str(VENDOR_DIR) not in sys.path:
    sys.path.insert(0, str(VENDOR_DIR))


def _tiny_model():
    from parler_tts import ParlerTTSConfig, ParlerTTSDecoderConfig, ParlerTTSForConditionalGeneration
    from transformers import DacConfig, T5Config

    text = T5Config(vocab_size=64, d_model=16, d_kv=4, d_ff=32, num_layers=1, num_heads=2)
    audio = DacConfig(encoder_hidden_size=4, downsampling_ratios=[2, 2], decoder_hidden_size=8,
                      upsampling_ratios=[2, 2], n_codebooks=3, codebook_size=32, codebook_dim=4, hidden_size=16)
    decoder = ParlerTTSDecoderConfig(vocab_size=34, max_position_embeddings=64, num_hidden_layers=1, ffn_dim=32,
                                     num_attention_heads=2, hidden_size=16, num_codebooks=3,
                                     pad_token_id=32, eos_token_id=32, bos_token_id=33)
    config = ParlerTTSConfig(text_encoder=text.to_dict(), audio_encoder=audio.to_dict(), decoder=decoder.to_dict(),
                             vocab_size=64, pad_token_id=32, decoder_start_token_id=33)
    torch.manual_seed(0)
    model = ParlerTTSForConditionalGeneration(config).eval()
    model.generation_config.update(bos_token_id=33, pad_token_id=32, eos_token_id=32,
                                   decoder_start_token_id=33, do_sample=True, max_length=24)
    return model


def test_vendored_parler_generates_audio():
    model = _tiny_model()
    description = torch.tensor([[5, 6, 7, 1]])
    prompt = torch.tensor([[8, 9, 10, 11, 1]])
    with torch.inference_mode():
        audio = model.generate(input_ids=description, attention_mask=torch.ones_like(description),
                               prompt_input_ids=prompt, prompt_attention_mask=torch.ones_like(prompt))
    assert audio.ndim == 2 and audio.shape[0] == 1
    assert torch.isfinite(audio).all()


def test_vendored_parler_generation_can_be_cancelled():
    model = _tiny_model()
    ids = torch.tensor([[5, 6, 1]])
    with torch.inference_mode(), pytest.raises(InterruptedError):
        model.generate(input_ids=ids, prompt_input_ids=ids, should_stop=lambda: True)


def test_storyteller_is_picked_per_language():
    from app.render import storyteller

    speakers = {"bn": ["Aditi", "Arjun", "Riya"], "hi": ["Divya", "Rohit"], "en": ["Mary", "Riya"]}
    assert storyteller(speakers, "bn", None) == "Aditi"
    assert storyteller(speakers, "bn", "Arjun") == "Arjun"
    # A Hindi name does not fit Bangla: the Bangla default is used, never the Hindi name.
    assert storyteller(speakers, "bn", "Rohit") == "Aditi"
    # Names bound to a language apply only there, even when another language has the same name.
    wanted = "bn:Riya,en:Mary,hi:Rohit"
    assert storyteller(speakers, "bn", wanted) == "Riya"
    assert storyteller(speakers, "en", wanted) == "Mary"
    assert storyteller(speakers, "hi", wanted) == "Rohit"
    assert storyteller({}, "bn", "en:Someone,Narrator") == "Narrator"
