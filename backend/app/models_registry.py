"""Model catalog, Hugging Face search, family detection, download and removal."""

from __future__ import annotations

import fnmatch
import json
import re
import shutil
import threading
import time
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from .config import MODELS_DIR, load_settings, save_settings
from .engines import chatterbox, kokoro, pocket, pokka, qwentts
from .engines.base import ModelInfo

REGISTRY_FILE = MODELS_DIR / "registry.json"
OUR_LANGS = ("bn", "hi", "en")
LANG_ALIASES = {
    "bn": "bn", "ben": "bn", "bengali": "bn", "bangla": "bn",
    "hi": "hi", "hin": "hi", "hindi": "hi",
    "en": "en", "eng": "en", "english": "en",
}
WEIGHT_EXT = (".safetensors", ".pt", ".pth", ".bin", ".ckpt")
PICKLE_EXT = (".pt", ".pth", ".bin", ".ckpt")


def _configure_hub_client() -> None:
    """Give Hugging Face connections a short connect timeout.

    A host name can resolve to several addresses. With no connect timeout, an
    unreachable address stalls each new connection for the OS limit (75 s on
    macOS) before the next address is tried. With a timeout, the next address is
    tried after a few seconds. Reads keep no timeout, for large downloads.
    """
    try:
        import httpx
        from huggingface_hub.utils import _http

        class ConnectTimeoutTransport(httpx.HTTPTransport):
            # huggingface_hub passes timeout=None per request, so set it here.
            def handle_request(self, request: httpx.Request) -> httpx.Response:
                timeout = dict(request.extensions.get("timeout") or {})
                if timeout.get("connect") is None:
                    timeout["connect"] = 5.0
                    request.extensions["timeout"] = timeout
                return super().handle_request(request)

        def factory() -> httpx.Client:
            return httpx.Client(
                event_hooks={"request": [_http.hf_request_event_hook]},
                follow_redirects=True,
                timeout=None,
                transport=ConnectTimeoutTransport(),
            )

        _http.set_client_factory(factory)
    except (ImportError, AttributeError):
        pass


_configure_hub_client()


class ModelError(RuntimeError):
    pass


class ConfirmRequired(ModelError):
    def __init__(self, reasons: list[str]):
        super().__init__("; ".join(reasons))
        self.reasons = reasons


class CatalogEntry(BaseModel):
    id: str
    repo: str
    name: str
    family: str
    languages: list[str]
    license: str
    commercial: bool
    size_mb: int
    description: str
    gated: bool = False
    heavy: bool = False
    supported: bool = True
    default_for: list[str] = Field(default_factory=list)
    allow_patterns: list[str] | None = None
    config: dict = Field(default_factory=dict)


INDIC_PARLER_SPEAKERS = {
    "bn": ["Aditi", "Arjun", "Tapan", "Rashmi", "Arnav", "Riya"],
    "hi": ["Divya", "Rohit", "Aman", "Rani"],
    "en": ["Mary", "Thoma", "Swapna", "Dinesh", "Meera", "Jatin", "Aakash", "Sneha", "Kabir", "Tisha",
           "Priya", "Tarun", "Gauri", "Nisha", "Raghav", "Kavya", "Ravi", "Vikas", "Riya"],
}

CATALOG: list[CatalogEntry] = [
    CatalogEntry(
        id="indicf5", repo="ai4bharat/IndicF5", name="IndicF5", family="f5", languages=["bn", "hi"],
        license="MIT (training data non-commercial)", commercial=False, size_mb=1400, gated=True,
        default_for=["bn", "hi"],
        description="Best Bangla and Hindi voice cloning. Clones your voice and its emotion from a short sample.",
        allow_patterns=["model.safetensors", "checkpoints/vocab.txt", "config.json", "README.md", "prompts/*"],
        config={"ckpt": "model.safetensors", "vocab": "checkpoints/vocab.txt", "v1": False},
    ),
    CatalogEntry(
        id="f5-en", repo="SWivid/F5-TTS", name="F5-TTS v1 (English)", family="f5", languages=["en"],
        license="cc-by-nc-4.0", commercial=False, size_mb=1350, default_for=["en"],
        description="English voice cloning. Uses the same voice samples as IndicF5.",
        allow_patterns=["F5TTS_v1_Base/model_1250000.safetensors", "F5TTS_v1_Base/vocab.txt", "README.md"],
        config={"ckpt": "F5TTS_v1_Base/model_1250000.safetensors", "vocab": "F5TTS_v1_Base/vocab.txt", "v1": True},
    ),
    CatalogEntry(
        id="f5-hindi", repo="SPRINGLab/F5-Hindi-24KHz", name="F5-Hindi (SPRING Lab)", family="f5",
        languages=["hi"], license="cc-by-4.0", commercial=True, size_mb=632,
        description="Smaller Hindi voice-cloning model. No login needed.",
        allow_patterns=["model_2500000.safetensors", "vocab.txt", "README.md"],
        config={"ckpt": "model_2500000.safetensors", "vocab": "vocab.txt", "v1": False},
    ),
    CatalogEntry(
        id="spring-f5", repo="SPRINGLab/SPRING_F5", name="SPRING F5 (Indic multilingual)", family="f5",
        languages=["bn", "hi", "en"], license="apache-2.0", commercial=True, size_mb=5401, heavy=True,
        description="Voice cloning for Bangla, Hindi, English and 21 more Indian languages, including "
                    "code-mixed text. No login needed. Downloads 5.4 GB once, then keeps a 1.3 GB copy.",
        allow_patterns=["checkpoints/model_170000.pt", "checkpoints/vocab.txt", "config.json", "README.md"],
        config={"ckpt": "checkpoints/model_170000.pt", "vocab": "checkpoints/vocab.txt", "v1": True,
                "use_ema": False},
    ),
    CatalogEntry(
        id="indic-mio", repo="SPRINGLab/Indic-Mio", name="Indic-Mio", family="mio",
        languages=["bn", "hi", "en"], license="apache-2.0", commercial=True, size_mb=1750,
        description="Small, fast voice cloning for Bangla, Hindi, English and 20 more Indian languages. "
                    "Moods come from the model itself (happy, sad, angry, fear, surprise; whisper in English). "
                    "A voice needs only a sample clip, no transcript. Also downloads its 0.5 GB codec.",
        allow_patterns=["model.safetensors", "*.json", "merges.txt", "chat_template.jinja", "README.md"],
    ),
    CatalogEntry(
        id="f5-bengali-openbible", repo="multilingual-tts/F5-TTS-OpenBible-Bengali",
        name="F5 Bengali (OpenBible)", family="f5", languages=["bn"], license="cc-by-sa-4.0", commercial=True,
        size_mb=5374, heavy=True,
        description="Community Bangla voice cloning fine-tune. No login needed, but a 5.4 GB pickle checkpoint.",
        allow_patterns=["model_last.pt", "vocab.txt", "*.yaml", "README.md"],
        config={"ckpt": "model_last.pt", "vocab": "vocab.txt", "v1": True},
    ),
    CatalogEntry(
        id="indic-parler", repo="ai4bharat/indic-parler-tts", name="Indic Parler-TTS", family="parler",
        languages=["bn", "hi", "en"], license="apache-2.0", commercial=True, size_mb=3750, gated=True,
        description="Preset storyteller voices. Emotion from a text description. No cloning.",
        config={"speakers": INDIC_PARLER_SPEAKERS},
    ),
    CatalogEntry(
        id="kokoro", repo=kokoro.REPO, name="Kokoro-82M", family="kokoro", languages=["en", "hi"],
        license="apache-2.0", commercial=True, size_mb=345,
        description="Tiny and fast, with 28 English and 4 Hindi storytellers. No cloning, and moods are only "
                    "an approximate effect.",
        allow_patterns=["kokoro-v1_0.pth", "config.json", "README.md", "VOICES.md",
                        *(f"voices/{v}.pt" for names in kokoro.VOICES.values() for v, _ in names.values())],
        config={"ckpt": "kokoro-v1_0.pth", "speakers": kokoro.SPEAKERS},
    ),
    CatalogEntry(
        id="pocket-tts", repo="kyutai/pocket-tts", name="Pocket TTS (clones voices)", family="pocket",
        languages=["en"], license="cc-by-4.0", commercial=True, size_mb=220, gated=True,
        description="Small, fast English voice cloning on the processor. Copies the tone and pace of the sample, "
                    "and needs no transcript. Accept the terms on its Hugging Face page first.",
        allow_patterns=pocket.MODEL_FILES,
        config={"cloning": True, "revision": "db04f0e653473e5c7333c69686ac92b7460b0c1d"},
    ),
    CatalogEntry(
        id="pocket-tts-voices", repo="kyutai/pocket-tts-without-voice-cloning", name="Pocket TTS (ready-made voices)",
        family="pocket", languages=["en"], license="cc-by-4.0", commercial=True, size_mb=340,
        description="The same small, fast English model with 19 ready-made storytellers. No cloning and no login. "
                    "Moods are only an approximate effect.",
        allow_patterns=pocket.MODEL_FILES + pocket.VOICE_FILES,
        config={"speakers": pocket.SPEAKERS, "revision": "0fc18535ef60b43603130f82832a2b6dbbe6b04b"},
    ),
    CatalogEntry(
        id="chatterbox", repo="ResembleAI/chatterbox", name="Chatterbox Multilingual V3", family="chatterbox",
        languages=["en", "hi"], license="mit", commercial=True, size_mb=3207, heavy=True,
        description="Expressive English and Hindi voice cloning. Moods change how intensely it speaks. Needs only "
                    "a sample clip, no transcript. Does not read Bangla. Adds an inaudible watermark to its audio.",
        allow_patterns=chatterbox.MODEL_FILES,
        config={"revision": "5bb1f6ee58e50c3b8d408bc82a6d3740c2db6e18"},
    ),
    CatalogEntry(
        id="banglabox", repo="EMTIAZZ/banglabox-bangladeshi-bangla-tts", name="BanglaBox (Bangla Chatterbox)",
        family="chatterbox", languages=["bn"], license="mit", commercial=True, size_mb=3484, heavy=True,
        description="Bangladeshi Bangla voice cloning, built on Chatterbox. Moods change how intensely it speaks. "
                    "Needs only a sample clip, no transcript. Downloads 3.5 GB, then keeps 2.1 GB. Adds an inaudible "
                    "watermark to its audio.",
        allow_patterns=chatterbox.BANGLA_FILES,
        config={"variant": "bangla", "revision": "b3766b4afae25fed3f6a23d81899d8f5ab3c3da3"},
    ),
    CatalogEntry(
        id="pokka", repo="bgub/pokka", name="Pokka", family="pokka", languages=["bn", "hi", "en"],
        license="apache-2.0", commercial=True, size_mb=497,
        description="Small and very fast voice cloning for Bangla, Hindi and English. Copies the tone and pace of "
                    "the sample, and needs no transcript.",
        allow_patterns=pokka.MODEL_FILES,
        config={"revision": "b446ce463298e0b45565b8885c6ab5d74b5e141e"},
    ),
    CatalogEntry(
        id="qwen3-tts", repo="Serveurperso/Qwen3-TTS-GGUF", name="Qwen3-TTS 0.6B (GGUF)", family="qwentts",
        languages=["en"], license="apache-2.0", commercial=True, size_mb=1284,
        description="English voice cloning. Does not read Bangla or Hindi, but a voice with only Bangla samples "
                    "works. The install also compiles its C++ runtime, which needs git, cmake and Xcode's "
                    "command line tools.",
        allow_patterns=qwentts.MODEL_FILES,
        config={"revision": "b7ee2e8c7459c3bea99da23e3d178125a7d1713c"},
    ),
    CatalogEntry(
        id="mms-ben", repo="facebook/mms-tts-ben", name="MMS Bangla", family="hf_pipeline", languages=["bn"],
        license="cc-by-nc-4.0", commercial=False, size_mb=145,
        description="Tiny, fast, one fixed voice. Emotion only through the DSP effect.",
        allow_patterns=["*.json", "model.safetensors", "README.md"], config={"architecture": "VitsModel"},
    ),
    CatalogEntry(
        id="mms-hin", repo="facebook/mms-tts-hin", name="MMS Hindi", family="hf_pipeline", languages=["hi"],
        license="cc-by-nc-4.0", commercial=False, size_mb=145,
        description="Tiny, fast, one fixed voice. Emotion only through the DSP effect.",
        allow_patterns=["*.json", "model.safetensors", "README.md"], config={"architecture": "VitsModel"},
    ),
    CatalogEntry(
        id="mms-eng", repo="facebook/mms-tts-eng", name="MMS English", family="hf_pipeline", languages=["en"],
        license="cc-by-nc-4.0", commercial=False, size_mb=145,
        description="Tiny, fast, one fixed voice. Emotion only through the DSP effect.",
        allow_patterns=["*.json", "model.safetensors", "README.md"], config={"architecture": "VitsModel"},
    ),
    CatalogEntry(
        id="whisper-turbo", repo="openai/whisper-large-v3-turbo", name="Whisper large-v3-turbo (listening)",
        family="asr", languages=["bn", "hi", "en"], license="mit", commercial=True, size_mb=1620,
        description="Speech-to-text. Claude uses it to listen to a render and find badly spoken words. "
                    "It does not speak.",
        allow_patterns=["model.safetensors", "*.json", "merges.txt", "README.md"],
    ),
    CatalogEntry(
        id="demucs-htdemucs", repo="facebookresearch/demucs", name="Demucs (remove background music)",
        family="separator", languages=["bn", "hi", "en"], license="mit", commercial=True, size_mb=81,
        description="Separates a voice from background music in the voice creator. It does not speak.",
        config={"url": "https://dl.fbaipublicfiles.com/demucs/hybrid_transformer/955717e8-8726e21a.th",
                "file": "955717e8-8726e21a.th",
                "sha256": "8726e21a993978c7ba086d3872e7608d7d5bfca646ca4aca459ffda844faa8b4"},
    ),
    CatalogEntry(
        id="wespeaker-resnet34", repo="Wespeaker/wespeaker-voxceleb-resnet34-LM",
        name="WeSpeaker (tell speakers apart)", family="speaker", languages=["bn", "hi", "en"],
        license="cc-by-4.0", commercial=True, size_mb=27,
        description="Groups voice creator clips by who is speaking. It does not speak.",
        allow_patterns=["voxceleb_resnet34_LM.onnx", "config.yaml", "README.md"],
        config={"onnx": "voxceleb_resnet34_LM.onnx"},
    ),
    CatalogEntry(
        id="maya2", repo="maya-research/maya2-native", name="Maya 2 Native", family="maya", languages=["bn", "hi", "en"],
        license="apache-2.0", commercial=True, size_mb=5000, heavy=True, supported=False,
        description="11 Indian languages plus English with cloning. About 2.5B parameters: may not fit in 8 GB. Adapter planned.",
    ),
    CatalogEntry(
        id="xtts-v2", repo="coqui/XTTS-v2", name="XTTS-v2", family="xtts", languages=["hi", "en"],
        license="coqui-public-model-license", commercial=False, size_mb=1870, heavy=True, supported=False,
        description="Hindi and English cloning. No Bangla. Adapter planned.",
    ),
]
CATALOG_BY_ID = {c.id: c for c in CATALOG}
# Helper models: they listen or analyze audio, and never read text aloud.
HELPER_FAMILIES = {"asr", "separator", "speaker"}
CATALOG_BY_REPO = {c.repo.lower(): c for c in CATALOG}


class InstalledModel(BaseModel):
    id: str
    repo: str
    name: str
    family: str
    languages: list[str]
    license: str = "unknown"
    commercial: bool | None = None
    path: str
    config: dict = Field(default_factory=dict)
    status: Literal["downloading", "ready", "error"] = "downloading"
    progress: float = 0.0
    total_mb: float = 0.0
    error: str | None = None
    source: Literal["catalog", "custom"] = "custom"

    def info(self) -> ModelInfo:
        return ModelInfo(id=self.id, family=self.family, path=MODELS_DIR / self.path,
                         languages=self.languages, config=self.config)


class RepoInspection(BaseModel):
    repo: str
    family: str | None
    supported: bool
    reason: str | None = None
    languages: list[str] = Field(default_factory=list)
    license: str = "unknown"
    gated: bool = False
    size_mb: float = 0.0
    allow_patterns: list[str] | None = None
    config: dict = Field(default_factory=dict)
    needs_confirm: list[str] = Field(default_factory=list)
    catalog_id: str | None = None


def _fetch_file(url: str, dest: Path, sha256: str) -> None:
    """Download one file outside Hugging Face (a catalog entry's fixed URL) and check its hash."""
    import hashlib
    import urllib.request

    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".incomplete")
    digest = hashlib.sha256()
    with urllib.request.urlopen(url, timeout=60) as resp, part.open("wb") as f:
        while chunk := resp.read(1 << 20):
            digest.update(chunk)
            f.write(chunk)
    if digest.hexdigest() != sha256:
        part.unlink(missing_ok=True)
        raise ValueError(f"{dest.name} does not match its published checksum.")
    part.replace(dest)


def slug(repo: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "__", repo.strip())


def _has_speech_tokens(repo: str) -> bool:
    """MioTTS-style models add MioCodec speech tokens <|s_0|> ... <|s_12799|> to the tokenizer."""
    from huggingface_hub import hf_hub_download

    try:
        tokens = json.loads(Path(hf_hub_download(repo, "added_tokens.json")).read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001 - any failure means "not a Mio model"
        return False
    return "<|s_0|>" in tokens and "<|s_12799|>" in tokens


def _detect_languages(repo: str, tags: list[str], card_langs) -> list[str]:
    found: list[str] = []
    candidates = list(tags or [])
    if isinstance(card_langs, str):
        candidates.append(card_langs)
    elif card_langs:
        candidates += list(card_langs)
    candidates += re.split(r"[-_/]", repo.lower())
    for c in candidates:
        lang = LANG_ALIASES.get(str(c).lower())
        if lang and lang not in found:
            found.append(lang)
    return found


def _best_checkpoint(files: list[str]) -> str | None:
    weights = [f for f in files if f.endswith((".safetensors", ".pt", ".pth", ".ckpt"))
               and "vocoder" not in f.lower() and "vocos" not in f.lower()]
    if not weights:
        return None

    def score(name: str):
        step = re.findall(r"(\d+)", Path(name).stem)
        return (name.endswith(".safetensors"), "last" in name, int(step[-1]) if step else 0)

    return max(weights, key=score)


class Registry:
    def __init__(self):
        self._lock = threading.RLock()
        self._models: dict[str, InstalledModel] = {}
        self._load()

    # -- persistence --------------------------------------------------------
    def _load(self) -> None:
        if REGISTRY_FILE.exists():
            data = json.loads(REGISTRY_FILE.read_text(encoding="utf-8"))
            for item in data:
                m = InstalledModel.model_validate(item)
                if m.status == "downloading":
                    m.status, m.error = "error", "Download was interrupted. Install again to resume."
                self._models[m.id] = m

    def _save(self) -> None:
        with self._lock:
            tmp = REGISTRY_FILE.with_suffix(".tmp")
            tmp.write_text(json.dumps([m.model_dump() for m in self._models.values()], indent=2), encoding="utf-8")
            tmp.replace(REGISTRY_FILE)

    # -- queries ------------------------------------------------------------
    def list(self) -> list[InstalledModel]:
        with self._lock:
            return [m.model_copy() for m in self._models.values()]

    def get(self, model_id: str) -> InstalledModel | None:
        with self._lock:
            m = self._models.get(model_id)
            return m.model_copy() if m else None

    def ready_for(self, lang: str) -> list[InstalledModel]:
        """Ready speech models for a language. Speech-to-text models never read text aloud."""
        return [m for m in self.list() if m.status == "ready" and lang in m.languages and m.family not in HELPER_FAMILIES]

    def engine_for(self, lang: str, override: str | None = None) -> InstalledModel | None:
        """Model used for a language: explicit override, then the setting, then any ready model."""
        for candidate in (override, load_settings().default_engine.get(lang)):
            if candidate:
                m = self.get(candidate)
                if m and m.status == "ready" and lang in m.languages and m.family not in HELPER_FAMILIES:
                    return m
        ready = self.ready_for(lang)
        ready.sort(key=lambda m: (m.family != "f5", m.family != "parler"))
        return ready[0] if ready else None

    # -- inspection ---------------------------------------------------------
    def inspect(self, repo: str) -> RepoInspection:
        from huggingface_hub import HfApi, hf_hub_download
        from huggingface_hub.utils import GatedRepoError, HfHubHTTPError, RepositoryNotFoundError

        repo = repo.strip().removeprefix("https://huggingface.co/").strip("/")
        if repo.lower() in CATALOG_BY_REPO:
            c = CATALOG_BY_REPO[repo.lower()]
            return RepoInspection(
                repo=c.repo, family=c.family, supported=c.supported, languages=c.languages, license=c.license,
                gated=c.gated, size_mb=c.size_mb, allow_patterns=c.allow_patterns, config=c.config, catalog_id=c.id,
                reason=None if c.supported else "No adapter for this model yet.",
                needs_confirm=["Checkpoint is a pickle file. It is loaded with weights_only=True, "
                               "but it still comes from the internet."] if c.config.get("ckpt", "").endswith(PICKLE_EXT) else [],
            )
        api = HfApi()
        try:
            info = api.model_info(repo, files_metadata=True)
        except RepositoryNotFoundError as exc:
            raise ModelError(f"Model '{repo}' was not found on Hugging Face.") from exc
        except HfHubHTTPError as exc:
            raise ModelError(f"Hugging Face error: {exc}") from exc
        files = {s.rfilename: (s.size or 0) for s in (info.siblings or [])}
        tags = list(info.tags or [])
        card = info.card_data
        license_ = (card.get("license") if card else None) or next(
            (t.split(":", 1)[1] for t in tags if t.startswith("license:")), "unknown")
        result = RepoInspection(
            repo=repo, family=None, supported=False, license=str(license_), gated=bool(info.gated),
            languages=_detect_languages(repo, tags, card.get("language") if card else None),
        )
        has_safetensors = any(f.endswith(".safetensors") for f in files)

        # F5 family: a vocab.txt next to DiT weights.
        vocab = next((f for f in files if f.endswith("vocab.txt")), None)
        ckpt = _best_checkpoint(list(files))
        if ("f5-tts" in tags or "f5" in repo.lower()) and vocab and ckpt:
            yaml_files = [f for f in files if f.endswith((".yaml", ".yml"))]
            v1 = "v1" in (ckpt + " ".join(yaml_files) + repo).lower()
            result.family, result.supported = "f5", True
            result.config = {"ckpt": ckpt, "vocab": vocab, "v1": v1}
            result.allow_patterns = [ckpt, vocab, "README.md", *yaml_files]
            if ckpt.endswith(PICKLE_EXT):
                result.needs_confirm.append("Checkpoint is a pickle (.pt) file. It is loaded with "
                                            "weights_only=True, but it still comes from the internet.")
        elif "config.json" in files:
            try:
                cfg_path = hf_hub_download(repo, "config.json")
                cfg = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
            except GatedRepoError:
                result.reason = "Gated model: log in to Hugging Face and accept its terms, then inspect again."
                return result
            archs = cfg.get("architectures") or []
            arch = archs[0] if archs else cfg.get("model_type", "unknown")
            if "added_tokens.json" in files and _has_speech_tokens(repo):
                result.family, result.supported = "mio", True
                result.config = {}
            elif cfg.get("auto_map"):
                result.reason = f"'{arch}' needs custom code from the repository. Not supported, for safety."
            elif arch == "ParlerTTSForConditionalGeneration":
                result.family, result.supported = "parler", True
                result.config = {"sample_rate": cfg.get("sampling_rate", 44100)}
            elif arch in ("VitsModel", "BarkModel"):
                result.family, result.supported = "hf_pipeline", True
                result.config = {"architecture": arch, "sample_rate": cfg.get("sampling_rate", 16000)}
            else:
                result.reason = f"No adapter for architecture '{arch}' yet."
            if result.family == "mio":
                result.allow_patterns = ["*.safetensors", "*.json", "merges.txt", "chat_template.jinja", "README.md"]
            elif result.supported:
                weights = ["*.safetensors"] if has_safetensors else ["*.bin"]
                result.allow_patterns = ["*.json", "*.model", "*.txt", "README.md", *weights]
                if not has_safetensors:
                    result.needs_confirm.append("Weights are pickle (.bin) files. Loading pickle files from "
                                                "the internet can run code.")
        else:
            result.reason = "Could not find an F5 checkpoint with vocab.txt or a transformers config.json."
        if result.allow_patterns:
            result.size_mb = round(sum(size for f, size in files.items()
                                       if any(fnmatch.fnmatch(f, p) for p in result.allow_patterns)) / 1e6, 1)
        return result

    def search(self, query: str, lang: str | None = None, limit: int = 30) -> list[dict]:
        """Search text-to-speech models. Hugging Face is very slow when a text search and a
        language tag filter are combined, so a text search filters by language locally."""
        from huggingface_hub import HfApi

        api = HfApi()
        query = query.strip()
        if query:
            queries = [dict(pipeline_tag="text-to-speech", search=query, limit=100),
                       dict(search=query, limit=100)]  # F5 checkpoints often lack a pipeline tag
        elif lang:
            queries = [dict(filter=["text-to-speech", lang], limit=limit), dict(filter=["f5-tts", lang], limit=limit)]
        else:
            queries = [dict(pipeline_tag="text-to-speech", limit=limit)]
        # Some query combinations take over a minute on the Hub, so run them in parallel
        # and keep whatever answers within a few seconds.
        from concurrent.futures import ThreadPoolExecutor, wait

        pool = ThreadPoolExecutor(max_workers=len(queries))
        futures = [pool.submit(lambda q=q: list(api.list_models(sort="downloads", **q))) for q in queries]
        done, _ = wait(futures, timeout=12)
        pool.shutdown(wait=False, cancel_futures=True)
        results = [m for f in futures if f in done and not f.exception() for m in f.result()]
        if not done:
            raise ModelError("Hugging Face did not answer in time. Try again or use other search words.")
        seen, out = set(), []
        for q in [None]:
            for m in results:
                if m.id in seen:
                    continue
                seen.add(m.id)
                tags = list(m.tags or [])
                if m.pipeline_tag != "text-to-speech" and "f5-tts" not in tags and "tts" not in m.id.lower():
                    continue
                langs = _detect_languages(m.id, tags, None)
                if lang and lang not in langs:
                    continue
                out.append({
                    "repo": m.id, "downloads": m.downloads or 0, "likes": m.likes or 0, "languages": langs,
                    "catalog_id": CATALOG_BY_REPO[m.id.lower()].id if m.id.lower() in CATALOG_BY_REPO else None,
                })
        out.sort(key=lambda r: r["downloads"], reverse=True)
        return out[:limit]

    # -- install / remove ---------------------------------------------------
    def install(self, repo_or_id: str, languages: list[str] | None = None, confirm: bool = False,
                name: str | None = None) -> InstalledModel:
        entry = CATALOG_BY_ID.get(repo_or_id) or CATALOG_BY_REPO.get(repo_or_id.strip().lower())
        insp = self.inspect(entry.repo if entry else repo_or_id)
        if not insp.supported:
            raise ModelError(insp.reason or "This model is not supported.")
        if insp.needs_confirm and not confirm:
            raise ConfirmRequired(insp.needs_confirm)
        langs = [lang for lang in (languages or insp.languages) if lang in OUR_LANGS]
        if not langs:
            raise ModelError("Could not tell which language this model speaks. Choose bn, hi or en.")
        model_id = entry.id if entry else slug(insp.repo)
        with self._lock:
            existing = self._models.get(model_id)
            if existing and existing.status == "downloading":
                return existing.model_copy()
            record = InstalledModel(
                id=model_id, repo=insp.repo, name=name or (entry.name if entry else insp.repo.split("/")[-1]),
                family=insp.family or "", languages=langs, license=insp.license,
                commercial=entry.commercial if entry else None, path=slug(insp.repo), config=dict(insp.config),
                total_mb=insp.size_mb, source="catalog" if entry else "custom",
            )
            self._models[model_id] = record
            self._save()
        threading.Thread(target=self._download, args=(model_id, insp), daemon=True).start()
        return record.model_copy()

    def _download(self, model_id: str, insp: RepoInspection) -> None:
        from huggingface_hub import snapshot_download
        from huggingface_hub.utils import GatedRepoError, HfHubHTTPError

        target = MODELS_DIR / slug(insp.repo)
        done = threading.Event()

        def monitor():
            total = max(insp.size_mb, 1.0) * 1e6
            while not done.wait(1.0):
                size = sum(f.stat().st_size for f in target.rglob("*") if f.is_file()) if target.exists() else 0
                cache = target / ".cache"
                if cache.exists():
                    size += sum(f.stat().st_size for f in cache.rglob("*.incomplete"))
                with self._lock:
                    m = self._models.get(model_id)
                    if m:
                        m.progress = min(0.99, size / total)

        threading.Thread(target=monitor, daemon=True).start()
        try:
            if insp.config.get("url"):
                _fetch_file(insp.config["url"], target / insp.config["file"], insp.config["sha256"])
            else:
                snapshot_download(insp.repo, local_dir=str(target), allow_patterns=insp.allow_patterns,
                                  revision=insp.config.get("revision"))
            config = self._finalize_config(insp, target)
            with self._lock:
                m = self._models[model_id]
                m.status, m.progress, m.error, m.config = "ready", 1.0, None, config
                self._save()
            self._assign_defaults(model_id)
        except GatedRepoError:
            self._fail(model_id, f"Gated model. Log in to Hugging Face (Models page) and accept the terms at "
                                 f"https://huggingface.co/{insp.repo}, then install again.")
        except (HfHubHTTPError, OSError, ValueError) as exc:
            self._fail(model_id, f"Download failed: {exc}")
        finally:
            done.set()

    def _finalize_config(self, insp: RepoInspection, target: Path) -> dict:
        config = dict(insp.config)
        if insp.family == "f5" and str(config.get("ckpt", "")).endswith(PICKLE_EXT):
            from .engines.f5 import slim_checkpoint

            config["ckpt"] = slim_checkpoint(target, config["ckpt"], bool(config.get("use_ema", True)))
        if config.get("variant") == "bangla":
            chatterbox.merge_bangla(target)
        if insp.family == "qwentts":
            qwentts.build_runtime()
        if insp.family == "mio":
            from huggingface_hub import snapshot_download

            from .engines.mio import CODEC_DIR, CODEC_REPO

            snapshot_download(CODEC_REPO, local_dir=str(MODELS_DIR / CODEC_DIR),
                              allow_patterns=["config.yaml", "model.safetensors", "README.md"])
        if insp.family == "hf_pipeline" and (target / "config.json").exists():
            cfg = json.loads((target / "config.json").read_text(encoding="utf-8"))
            config["sample_rate"] = cfg.get("sampling_rate", config.get("sample_rate", 16000))
        return config

    def _fail(self, model_id: str, message: str) -> None:
        with self._lock:
            m = self._models.get(model_id)
            if m:
                m.status, m.error = "error", message
                self._save()

    def _assign_defaults(self, model_id: str) -> None:
        m = self.get(model_id)
        if not m or m.family in HELPER_FAMILIES:
            return
        settings = load_settings()
        entry = CATALOG_BY_ID.get(model_id)
        rank = {"f5": 0, "parler": 1}  # voice cloning first, fixed voices last
        changed = False
        for lang in m.languages:
            current = self.get(settings.default_engine.get(lang, "")) if settings.default_engine.get(lang) else None
            better = current is not None and rank.get(m.family, 9) < rank.get(current.family, 9)
            if current is None or current.status != "ready" or better or (entry and lang in entry.default_for):
                settings.default_engine[lang] = model_id
                changed = True
        if changed:
            save_settings(settings)

    def remove(self, model_id: str) -> None:
        with self._lock:
            m = self._models.pop(model_id, None)
            if m is None:
                raise ModelError("Model is not installed.")
            self._save()
        if m.status != "downloading":
            shutil.rmtree(MODELS_DIR / m.path, ignore_errors=True)
        settings = load_settings()
        for lang, mid in list(settings.default_engine.items()):
            if mid == model_id:
                replacement = self.engine_for(lang)
                if replacement:
                    settings.default_engine[lang] = replacement.id
                else:
                    settings.default_engine.pop(lang)
        save_settings(settings)


def hf_status() -> dict:
    from huggingface_hub import whoami
    from huggingface_hub.utils import LocalTokenNotFoundError

    try:
        return {"logged_in": True, "user": whoami().get("name")}
    except LocalTokenNotFoundError:
        return {"logged_in": False, "user": None}
    except Exception as exc:  # network errors, revoked token
        return {"logged_in": False, "user": None, "error": str(exc)}


def hf_login(token: str) -> dict:
    from huggingface_hub import login

    login(token=token.strip(), add_to_git_credential=False)
    return hf_status()


def wait_ready(registry: Registry, model_id: str, timeout: float = 3600) -> InstalledModel:
    """Block until a download finishes. Used by scripts."""
    start = time.time()
    while time.time() - start < timeout:
        m = registry.get(model_id)
        if m and m.status != "downloading":
            return m
        time.sleep(1)
    raise ModelError("Timed out waiting for download.")
