"""Parler-TTS family (for example ai4bharat/indic-parler-tts).

These models do not clone a voice. They use named preset speakers and a text
description that controls emotion, pace and recording quality, for example
"Aditi whispers in a hushed, breathy, very soft voice".
"""

from __future__ import annotations

import numpy as np

from ..emotions import DESCRIPTION
from .base import Capabilities, EngineError, ModelInfo, SynthRequest, SynthResult, TTSEngine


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

    @property
    def caps(self) -> Capabilities:
        names = sorted({n for names in self.speakers_by_lang.values() for n in names})
        return Capabilities(languages=self.model.languages, cloning=False, emotion_mode="description",
                            sample_rate=self.sr, speakers=names)

    def load(self, device: str) -> None:
        try:
            from parler_tts import ParlerTTSForConditionalGeneration
            from transformers import AutoTokenizer
        except ImportError as exc:
            raise EngineError(
                "Parler engine needs the parler-tts package: "
                "uv pip install git+https://github.com/huggingface/parler-tts.git"
            ) from exc
        path = str(self.model.path)
        self.net = ParlerTTSForConditionalGeneration.from_pretrained(path).to(device).eval()
        self.tokenizer = AutoTokenizer.from_pretrained(path)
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
