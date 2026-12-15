# Voice Studio

A local text-to-speech studio for **Bangla, Hindi and English**. It runs on your own Mac, so your text and voice never leave it.

- **Your voice:** record a few 5–12 second samples and the app speaks new text in your voice (zero-shot cloning, no training wait).
- **Moods in the text:** write `[whisper]`, `(angry)`, `(রাগ)` or `(गुस्सा)` in a story and each sentence gets that mood.
- **Any free model:** install recommended models, or search Hugging Face and add a compatible one.

## Start

You need [uv](https://docs.astral.sh/uv/), Node.js 20 or later, and ffmpeg (`brew install ffmpeg`).

```bash
./dev.sh            # development: UI on http://localhost:5173
./dev.sh --build    # build the UI once and serve everything on http://127.0.0.1:8000
```

The first start installs PyTorch and the other Python packages, which takes a few minutes.

## First steps

1. **Models page:** install one engine per language.
   - Bangla and Hindi: **IndicF5** (best quality). It is free but gated. Paste a Hugging Face read token on the Models page, then accept the terms at <https://huggingface.co/ai4bharat/IndicF5>.
   - Bangla, Hindi and English without a login: **SPRING F5 (Indic multilingual)**. One model reads all 3 languages, so one set of samples works for every language, and mixed text such as "আজকের meeting টা important ছিল" works. It downloads 5.4 GB once, converts it to a 1.3 GB weights file, and deletes the large download.
   - Hindi without a login, smaller: **F5-Hindi (SPRING Lab)**.
   - English: **F5-TTS v1**.
   - **MMS** models are tiny fallbacks with one fixed voice.
2. **Voices page:** create a voice, then record a **Neutral** sample in each language you write in. Then add more moods, such as **Whisper** and **Angry**.
3. **Studio page:** write the story, choose your voice, then select **Render story**.

## Tags

| Write | Effect |
|---|---|
| `[whisper] Once upon a time…` | Sets the mood from here until the next tag. |
| `[normal]` or `[/whisper]` | Goes back to the default mood. |
| `now i am mad at you (angry)` | Changes only the sentence before the tag. `-(angry / furious)` also works. |
| `[pause=1.5]` | Adds 1.5 seconds of silence (`[pause 500ms]` also works). |
| `[en] namaste [auto]` | Forces a language. Otherwise the script of each sentence decides. |

Moods: neutral, narration, whisper, happy, sad, angry, fear, surprise, shout, excited, calm. Each mood also has Bangla and Hindi words, for example `রাগ`, `ফিসফিস করে`, `गुस्सा` and `फुसफुसाकर`. The full list is on the Settings page.

Round brackets become a tag only when their content is a mood word. Text like "(see page 2)" is read aloud.

## How moods work

A cloning engine copies the style of the sample it is given. When you record an angry sample, angry sentences use it and come out angry in your voice. When a mood has no sample, the app uses your neutral sample and adds an approximate effect (speed, pitch, loudness, and a breathy filter for whisper). You can turn that effect off in Settings. Each sentence in the Studio shows which sample and method it used.

A cloning model can only read its own languages, so record samples in the language of each model. For example, F5-Hindi cannot read an English transcript.

## Speed on this Mac

On an M1 with 8 GB of memory, cloning takes about 3 seconds per second of speech at "Fast" quality, and about twice that at "Best". Rendered sentences are cached. When you edit one sentence, only that sentence renders again. Only one model stays in memory at a time.

## Adding models from Hugging Face

Supported kinds:

- **F5-TTS checkpoints** with a `vocab.txt` (voice cloning; the model size is read from the weights).
- **Parler-TTS** models. These need one extra package: `cd backend && uv pip install git+https://github.com/huggingface/parler-tts.git`.
- **VITS** models such as Meta MMS.

Models that need custom code from their repository are refused. Pickle checkpoints (`.pt`) need your confirmation and are loaded with `weights_only=True`.

## Licenses

Check the license of every model before you share audio. Several recommended models allow **personal use only**: IndicF5's training data, F5-TTS, MMS and XTTS-v2. The Models page marks them.

Only clone voices you own, or voices whose speaker has given you permission.

## Ready-made voices

The Voices page includes seven male voices built from short clips of openly licensed speech datasets. Each voice page shows its source.

| Voice | Language of its sample | Source and license |
|---|---|---|
| Arif, Tanvir, Rashed | Bangla (Bangladesh) | OpenSLR 37, CC BY-SA 4.0. Credit the dataset if you share audio. |
| Sourav | Bangla (Kolkata) | OpenSLR 37, CC BY-SA 4.0 |
| Anirban | Bangla | IndicTTS Bengali (IIT Madras), CC BY 4.0 |
| Rajesh | Hindi | IndicTTS Hindi (IIT Madras). Check the dataset card. |
| Daniel | English, with neutral, happy, sad and whisper samples | Expresso (Meta), CC BY-NC 4.0: non-commercial use only |

Only Daniel has real mood samples. The other voices use the sound-effect fallback for moods. A voice with a sample in one language speaks other languages best with **SPRING F5**, because that model reads Bangla, Hindi and English transcripts.

## Project layout

```
backend/app/
  script_parser.py   text and tags into sentences (language, mood, pauses)
  emotions.py        mood words in 3 languages, effect presets, descriptions
  engines/           f5.py (cloning), parler.py (described voices), hf_pipeline.py (MMS/VITS)
  render.py          routing, mood strategy, cache, joining
  voices.py          voice profiles and samples
  models_registry.py catalog, Hugging Face search, detection, download
frontend/src/        React UI: Studio, Voices, Models, Settings
data/                models, voices, cache, outputs (not in git)
```

## Tests

```bash
cd backend
uv run --extra engines --group dev pytest           # parser, voices, engine helpers
uv run --extra engines python scripts/smoke.py      # each installed model speaks a test sentence
uv run --extra engines --group dev python scripts/e2e.py   # full API run: voice, samples, story, cache
```
