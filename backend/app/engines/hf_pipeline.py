"""Generic Hugging Face transformers text-to-speech models.

VITS models (for example Meta MMS: facebook/mms-tts-ben, -hin, -eng) load
directly. Other architectures supported by the transformers "text-to-speech"
pipeline (for example Bark) go through the pipeline. These engines have one
fixed voice and no emotion control, so emotion comes from the DSP fallback.
"""

from __future__ import annotations

import numpy as np

from .base import Capabilities, EngineError, ModelInfo, SynthRequest, SynthResult, TTSEngine


class HFPipelineEngine(TTSEngine):
    family = "hf_pipeline"

    def __init__(self, model: ModelInfo):
        super().__init__(model)
        self.vits = None
        self.tokenizer = None
        self.pipe = None
        self.sr = int(model.config.get("sample_rate", 16000))
        self.uroman = None

    @property
    def caps(self) -> Capabilities:
        return Capabilities(languages=self.model.languages, cloning=False, emotion_mode="none", sample_rate=self.sr)

    def load(self, device: str) -> None:
        try:
            import transformers
        except ImportError as exc:
            raise EngineError("This engine needs the 'engines' extra: uv sync --extra engines") from exc
        path = str(self.model.path)
        arch = self.model.config.get("architecture", "")
        # Small models run faster on CPU than through the MPS fallback path.
        self.device = "cpu"
        if arch == "VitsModel":
            self.tokenizer = transformers.AutoTokenizer.from_pretrained(path)
            self.vits = transformers.VitsModel.from_pretrained(path).eval()
            self.sr = int(self.vits.config.sampling_rate)
            if getattr(self.tokenizer, "is_uroman", False):
                try:
                    import uroman

                    self.uroman = uroman.Uroman()
                except ImportError as exc:
                    raise EngineError("This MMS model needs romanized input: uv pip install uroman") from exc
        else:
            self.pipe = transformers.pipeline("text-to-speech", model=path, device="cpu")

    def synthesize(self, req: SynthRequest) -> SynthResult:
        import torch

        text = req.text
        if self.vits is not None:
            if self.uroman is not None:
                text = self.uroman.romanize_string(text)
            inputs = self.tokenizer(text, return_tensors="pt")
            if inputs["input_ids"].shape[-1] == 0:
                raise EngineError("The model cannot read any character of this text.")
            torch.manual_seed(0)
            with torch.inference_mode():
                wave = self.vits(**inputs).waveform[0].cpu().numpy()
            return SynthResult(audio=wave.astype(np.float32), sample_rate=self.sr, emotion_applied=False)
        if self.pipe is not None:
            out = self.pipe(text)
            wave = np.asarray(out["audio"], dtype=np.float32).reshape(-1)
            return SynthResult(audio=wave, sample_rate=int(out["sampling_rate"]), emotion_applied=False)
        raise EngineError("Model is not loaded.")
