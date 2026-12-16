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
   - Fast Bangla, Hindi and English without a login: **Indic-Mio**. It is about 12 times faster than SPRING F5 and reads moods from the model itself (happy, sad, angry, fear and surprise; whisper in English only). Your voice sample sets the voice's sound only: every voice gets the same rhythm and timing. It downloads 1.2 GB, plus a 0.5 GB audio decoder, and the first load fetches a 360 MB speech model once.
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

A cloning engine copies the style of the sample it is given. When you record an angry sample, angry sentences use it and come out angry in your voice. When a mood has no sample, the app uses your neutral sample and adds an approximate effect (speed, pitch, loudness, and a breathy filter for whisper). Adjust each effect under **Mood effects** on the Settings page, and use **Try** to hear it. You can also turn the effect off. Each sentence in the Studio shows which sample and method it used.

**Indic-Mio** works differently: it takes only the sound of the voice from your sample, and the model itself acts out the mood. Moods it was not trained on (whisper in Bangla and Hindi, for example) use the effect instead. It sometimes speaks a sentence badly. Edit the sentence a little (a comma, a word) to get a new take. Claude's `listen` tool finds such sentences.

A cloning model can only read its own languages, so record samples in the language of each model. For example, F5-Hindi cannot read an English transcript.

## Fixing words and shaping the sound

- **Hear a word:** click a word in the Studio editor. A panel opens over it with **Play**.
- **Fix how a word is said:** in the same panel, write it the way it sounds under **Say it as**, for example "AI" as "এ আই", then **Save fix**. Every story uses the fix, and the sentence list shows "Spoken as". All fixes are listed under **Pronunciation** on the Settings page.
- **Numbers:** digits in Bangla and Hindi sentences are read as words, so ১৯৭১ becomes উনিশশো একাত্তর and ৳৫০০ becomes পাঁচশো টাকা. The sentence list shows this as "Spoken as". To read a number another way, write it as words.
- **Voice sound:** each voice has a **Sound** panel on the Voices page, with pitch, bass, middle, treble and loudness, plus presets such as Deeper and Warm narrator. **Preview** plays the voice with the new sound before you save.
- **Clean and smooth voices:** on the Settings page. It removes low rumble and the noise between words, and softens harsh highs and "s" sounds. It is on for Indic-Mio by default. You can turn it on for every engine, or off. Changing it renders the affected sentences again.
- **Volume:** on the Settings page. The default is 4 dB softer than full level. Changing it renders nothing again.
- **Recent renders:** the Studio's right panel lists every finished render, including those Claude made, with a player, Download and **Use this text**.

## Use with Claude

Claude can write a story, check it, render it, listen to the result and fix words that came out wrong. It uses the same app as the browser, through a local MCP server ([backend/mcp_server.py](backend/mcp_server.py)). The server only talks to the running app, so the browser and Claude share one queue and one model in memory. If the app is not running, the server starts it with `./dev.sh --build`.

**Claude Code:** the project includes [.mcp.json](.mcp.json). Start Claude Code in this folder and approve the `voice-studio` server when asked.

**Claude desktop app:** add this to `~/Library/Application Support/Claude/claude_desktop_config.json`, then restart the app:

```json
{
  "mcpServers": {
    "voice-studio": {
      "command": "/Users/zahid/.local/bin/uv",
      "args": ["run", "--directory", "/Users/zahid/Desktop/zahid/audio/backend", "--extra", "engines", "python", "mcp_server.py"]
    }
  }
}
```

What Claude can do:

| Tool | What it does |
|---|---|
| `check_script` | Shows how a script splits into sentences, with language, mood, engine, warnings and errors. Nothing is rendered. |
| `render_story`, `wait_for_job` | Renders the story and returns the audio file path and each sentence's start and end time. |
| `listen` | Speech-to-text on a render: what was heard, a score, and the words that differ. `install_listening` downloads Whisper large-v3-turbo (1.6 GB, MIT) once. |
| `set_pronunciation`, `say` | Fixes a word for every story, and plays a short test phrase. |
| `open_in_studio`, `read_studio` | Puts a story into the Studio editor for you to review. Reads it back with your edits. |
| `set_voice_sound`, `set_mood_effect` | Changes a voice's sound or a mood effect. |
| `list_voices`, `list_moods`, `list_renders`, `studio_status` | Reads the current state. |

Example request: "Write a 2-minute Bangla bedtime story with a whispered part, render it with Arif using SPRING F5, listen to it, and fix any words that came out wrong."

When Claude puts a story into the editor, the Studio shows "Claude updated the story" with **Undo**. If you were typing at that moment, it asks whether to load Claude's version or keep yours.

## Speed on this Mac

On an M1 with 8 GB of memory, F5 cloning takes about 12 to 14 seconds per second of speech (SPRING F5, measured in the app). Indic-Mio takes about 1 second per second of speech. Rendered sentences are cached. When you edit one sentence, only that sentence renders again. Only one model stays in memory at a time.

## Adding models from Hugging Face

Supported kinds:

- **F5-TTS checkpoints** with a `vocab.txt` (voice cloning; the model size is read from the weights).
- **Parler-TTS** models. These need one extra package: `cd backend && uv pip install git+https://github.com/huggingface/parler-tts.git`.
- **VITS** models such as Meta MMS.
- **MioTTS / Indic-Mio** models (a Qwen3 model that writes `<|s_0|>` speech tokens). The MioCodec decoder downloads with the model.

Models that need custom code from their repository are refused. Pickle checkpoints (`.pt`) need your confirmation and are loaded with `weights_only=True`.

## Licenses

Check the license of every model before you share audio. Several recommended models allow **personal use only**: IndicF5's training data, F5-TTS, MMS and XTTS-v2. The Models page marks them. Indic-Mio (Apache-2.0) and its MioCodec decoder (MIT) allow commercial use.

Only clone voices you own, or voices whose speaker has given you permission.

## Ready-made voices

The Voices page includes twelve voices built from short clips of openly licensed speech datasets. Each voice page shows its source.

| Voice | Language of its sample | Source and license |
|---|---|---|
| Nusrat, Mithila, Farzana (female); Imran, Sabbir (male) | Bangla (Bangladesh), with neutral, happy, sad, angry, fear and surprise samples | SUBESCO, the SUST Bangla Emotional Speech Corpus, CC BY 4.0. Credit the corpus (Sultana et al., 2021, [doi:10.5281/zenodo.4526477](https://doi.org/10.5281/zenodo.4526477)) if you share audio. |
| Arif, Tanvir, Rashed | Bangla (Bangladesh) | OpenSLR 37, CC BY-SA 4.0. Credit the dataset if you share audio. |
| Sourav | Bangla (Kolkata) | OpenSLR 37, CC BY-SA 4.0 |
| Anirban | Bangla | IndicTTS Bengali (IIT Madras), CC BY 4.0 |
| Rajesh | Hindi | IndicTTS Hindi (IIT Madras). Check the dataset card. |
| Daniel | English, with neutral, happy, sad and whisper samples | Expresso (Meta), CC BY-NC 4.0: non-commercial use only |

The SUBESCO voices and Daniel have real mood samples. Their moods come from the actor's own voice. The other voices, and moods a voice has no sample for (such as whisper for the SUBESCO voices), use the sound-effect fallback. A voice with a sample in one language speaks other languages best with **SPRING F5**, because that model reads Bangla, Hindi and English transcripts.

Voice cloning needs a cloning model. If the Bangla engine on the Settings page is **MMS Bangla**, every Bangla sentence is read in MMS's own fixed voice, whichever voice you pick.

## Project layout

```
backend/app/
  script_parser.py   text and tags into sentences (language, mood, pauses)
  emotions.py        mood words in 3 languages, effect presets, descriptions
  engines/           f5.py (cloning), mio.py (Indic-Mio), parler.py (described voices), hf_pipeline.py (MMS/VITS)
  render.py          routing, mood strategy, cache, joining
  voices.py          voice profiles, samples and sound settings
  lexicon.py         pronunciation fixes
  listen.py          speech-to-text checks (Whisper)
  renders.py         saved renders; studio_draft.py: the shared Studio text
  models_registry.py catalog, Hugging Face search, detection, download
backend/mcp_server.py MCP server that lets Claude use the app
backend/vendor/miocodec/ MioCodec decoder source (MIT), copied because its package needs CUDA builds of torch
frontend/src/        React UI: Studio, Voices, Models, Settings
data/                models, voices, cache, outputs (not in git)
```

## Tests

The tests use a throwaway data folder, so they never touch your voices or settings.

```bash
cd backend
uv run --extra engines --group dev pytest           # parser, voices, pronunciation, sound, MCP tools
uv run --extra engines python scripts/smoke.py      # each installed model speaks a test sentence
uv run --extra engines --group dev python scripts/e2e.py   # full API run: voice, samples, story, cache
```
