"""Parler-TTS family (for example ai4bharat/indic-parler-tts).

These models do not clone a voice. They use named preset speakers and a text
description that controls emotion, pace and recording quality, for example
"Aditi whispers in a hushed, breathy, very soft voice".

The model code is vendored in backend/vendor/parler_tts (see VENDORED.md there): the
parler-tts package pins transformers 4.46, which would break the other engines.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from ..emotions import DESCRIPTION
from .base import Capabilities, EngineError, ModelInfo, SynthRequest, SynthResult, TTSEngine

VENDOR_DIR = Path(__file__).resolve().parents[2] / "vendor"

# Indic Parler-TTS speakers. The model card lists names only; these follow the names. Parler does
# not tie a name to one voice strictly, so the description also says "male" or "female".
SPEAKER_GENDERS = {
    "Aditi": "female", "Arjun": "male", "Tapan": "male", "Rashmi": "female", "Arnav": "male", "Riya": "female",
    "Divya": "female", "Rohit": "male", "Aman": "male", "Rani": "female",
    "Mary": "female", "Thoma": "male", "Swapna": "female", "Dinesh": "male", "Meera": "female",
    "Jatin": "male", "Aakash": "male", "Sneha": "female", "Kabir": "male", "Tisha": "female",
    "Priya": "female", "Tarun": "male", "Gauri": "female", "Nisha": "female", "Raghav": "male",
    "Kavya": "female", "Ravi": "male", "Vikas": "male",
}


class ParlerEngine(TTSEngine):
    family = "parler"

    def __init__(self, model: ModelInfo):
        super().__init__(model)
        self.net = None
        self.tokenizer = None
        self.desc_tokenizer = None
        self.sr = int(model.config.get("sample_rate", 44100))

    @property
    def speakers_by_lang(self) -> dict[str, list[str]]:
        return self.model.config.get("speakers", {})

    def storytellers(self) -> dict[str, list[dict]]:
        """Speakers per language, with their gender when known, for the Studio's pickers."""
        return {lang: [{"name": n, "gender": SPEAKER_GENDERS.get(n)} for n in names]
                for lang, names in self.speakers_by_lang.items()}

    @property
    def caps(self) -> Capabilities:
        names = sorted({n for names in self.speakers_by_lang.values() for n in names})
        return Capabilities(languages=self.model.languages, cloning=False, emotion_mode="description",
                            sample_rate=self.sr, speakers=names)

    def load(self, device: str) -> None:
        import torch
        from transformers import AutoTokenizer

        if str(VENDOR_DIR) not in sys.path:
            sys.path.insert(0, str(VENDOR_DIR))
        from parler_tts import ParlerTTSForConditionalGeneration

        path = str(self.model.path)
        net = ParlerTTSForConditionalGeneration.from_pretrained(path).eval()
        if device in ("mps", "cuda"):
            # Half precision is about 4 times faster on Apple GPUs and sounds the same. transformers 5
            # loads sub-models in their own saved dtype, so cast here. The audio codec stays float32.
            net.to(torch.float16)
            net.audio_encoder.float()
        self.net = net.to(device)
        self.tokenizer = AutoTokenizer.from_pretrained(path)
        # The description goes through the model's T5 encoder, which has its own tokenizer
        # (google/flan-t5-large, a few MB, fetched once into the Hugging Face cache).
        self.desc_tokenizer = AutoTokenizer.from_pretrained(self.net.config.text_encoder._name_or_path)
        self.sr = int(self.net.config.sampling_rate)
        self.device = device

    def describe(self, speaker: str | None, lang: str, emotion: str) -> str:
        names = self.speakers_by_lang.get(lang) or []
        if not speaker or (names and speaker not in names):
            speaker = names[0] if names else None
        who = speaker or "A speaker"
        phrase = DESCRIPTION.get(emotion, DESCRIPTION["neutral"])
        return f"{who} {phrase}, with very clear audio and a close recording that has no background noise."

    def synthesize(self, req: SynthRequest) -> SynthResult:
        if self.net is None:
            raise EngineError("Model is not loaded.")
        import torch

        description = self.describe(req.speaker, req.lang, req.emotion)
        d = self.desc_tokenizer(description, return_tensors="pt").to(self.device)
        p = self.tokenizer(req.text, return_tensors="pt").to(self.device)
        torch.manual_seed(0)
        with torch.inference_mode():
            out = self.net.generate(
                input_ids=d.input_ids, attention_mask=d.attention_mask,
                prompt_input_ids=p.input_ids, prompt_attention_mask=p.attention_mask,
            )
        wave = out.to(torch.float32).cpu().numpy().squeeze()
        return SynthResult(audio=np.asarray(wave, dtype=np.float32), sample_rate=self.sr, emotion_applied=True)
