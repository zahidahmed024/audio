"""Parler-TTS inference code, vendored from huggingface/parler-tts (Apache-2.0).
See VENDORED.md for the source and the local changes."""

__version__ = "0.2.2"

from transformers import AutoConfig, AutoModel

from .configuration_parler_tts import ParlerTTSConfig, ParlerTTSDecoderConfig
from .dac_wrapper import DACConfig, DACModel
from .modeling_parler_tts import (
    ParlerTTSForCausalLM,
    ParlerTTSForConditionalGeneration,
    apply_delay_pattern_mask,
    build_delay_pattern_mask,
)

# transformers has its own "dac" model type, so the hub checkpoints use "dac_on_the_hub".
AutoConfig.register("dac_on_the_hub", DACConfig, exist_ok=True)
AutoModel.register(DACConfig, DACModel, exist_ok=True)
