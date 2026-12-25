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
2. **Voices page:** create a voice, then record a **Neutral** sample in each language you write in. Then add more moods, such as **Whisper** and **Angry**. You can read the suggested sentence or say anything: **Write it for me** fills in the transcript. To start from an existing recording, use the **Voice creator** page instead.
3. **Studio page:** write the story, choose your voice, then select **Render story**.

## Making a voice from any audio

The **Voice creator** page turns a long recording into voice samples. Drop in an audio or video file (MP3, WAV, M4A, MP4, MOV and anything else ffmpeg reads, up to 300 MB and 30 minutes), or record a long take of up to 10 minutes. The app then:

1. Removes background music, if you ask it to (**Demucs**).
2. Finds the stretches of speech and cuts them into 3.5 to 12 second clips at natural pauses.
3. Scores each clip from 0 to 100 and says why points were lost: too short or too long, background noise, music behind the voice, clipping, long pauses, a cut in the middle of speech, quiet audio, or unclear words.
4. Writes a transcript of the 30 best clips with Whisper and detects the language.
5. Groups the clips by speaker, if you ask it to (**WeSpeaker**), so an interview or a podcast gives one group per person.

A 2-minute recording takes about 2 minutes with both options on.

For each clip you can play it, fix its transcript, select **Try voice** to hear the current engine say a test sentence in that voice, and save it as a mood sample of a new or existing voice. To use a stretch the app did not pick, drag across the waveform: the selection becomes its own clip.

**Why transcripts matter.** The F5 engines (SPRING F5, IndicF5, F5-TTS) learn the voice from the sample's audio together with its exact text, so a wrong transcript makes them mispronounce or skip words. Indic-Mio uses only the audio. Whisper writes the transcript for you, but it spells Bangla by sound, so read it before saving.

**Picking clips.** Calm, clear speech makes the best neutral sample. Indic-Mio copies a voice less closely from loud or emotional clips than from calm ones; SPRING F5 copies both well. Background music is removed well, but a clip with music behind it still scores lower.

**Editing voices.** On the Voices page, **Edit** on a sample lets you trim it, remove steady noise, rewrite the transcript, or move it to another mood or language. The first edit keeps the untouched file, so **Reset to original** always works. **Edit details** renames a voice. **Export** saves a voice as a `.voice.zip` file, and **Import a voice** adds one as a new voice.

Only make voices from your own recordings, or from speakers who have given you permission. The app asks you to confirm this for every new or imported voice.

The music remover and the speaker grouping are optional downloads on the Models page, listed under **Helpers**: Demucs htdemucs (81 MB, MIT) and WeSpeaker ResNet34 (27 MB, CC BY 4.0, by the WeSpeaker project).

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

**Kokoro** and **Pocket TTS (ready-made voices)** have storytellers of their own and no moods. Moods use the effect. **Pocket TTS (clones voices)** copies the tone and pace of your sample, like F5, but does not need its transcript.

**Chatterbox** copies the mood of your sample, and the mood tag also sets how intensely it speaks: low for whisper and sad, high for angry, shout and excited. When a mood has no sample, the app's effect is added as well. **BanglaBox** is the Bangla version of Chatterbox and works the same way.

**Pokka** copies the tone and pace of the first 5 seconds of your sample. It has no moods of its own: record a sample per mood, or the effect is used. **Qwen3-TTS** (English) works the same way. It matches the voice best with an English sample that has a transcript; from other samples it takes only the voice print.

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

On an M1 with 8 GB of memory, F5 cloning takes about 12 to 14 seconds per second of speech (SPRING F5, measured in the app). Indic-Mio takes about 1 second per second of speech. Indic Parler-TTS takes about 3 seconds per second of speech. Chatterbox and BanglaBox take about 2 seconds per second of speech. Qwen3-TTS takes about 0.8 seconds. Pokka takes about 0.15 seconds, but its voice sounds less like the sample than BanglaBox's or SPRING F5's. Kokoro and Pocket TTS run on the processor and take about 0.2 seconds per second of speech. Rendered sentences are cached. When you edit one sentence, only that sentence renders again. Only one model stays in memory at a time.

## Adding models from Hugging Face

Supported kinds:

- **F5-TTS checkpoints** with a `vocab.txt` (voice cloning; the model size is read from the weights).
- **Parler-TTS** models, such as Indic Parler-TTS. The model code is included (`backend/vendor/parler_tts`); do not install the `parler-tts` package, because it pins an old transformers version that breaks the other engines.
- **VITS** models such as Meta MMS.
- **MioTTS / Indic-Mio** models (a Qwen3 model that writes `<|s_0|>` speech tokens). The MioCodec decoder downloads with the model.

**Kokoro-82M** (English, Hindi), **Pocket TTS** (English), **Chatterbox Multilingual V3** (English, Hindi), **BanglaBox** (Bangla), **Pokka** (Bangla, Hindi, English) and **Qwen3-TTS 0.6B GGUF** (English) are in the recommended list on the Models page; other checkpoints of these kinds are not supported. Only BanglaBox and Pokka read Bangla. BanglaBox downloads 3.5 GB, then merges its adapter into the base model and keeps 2.1 GB. Pokka needs Python 3.12. Qwen3-TTS runs in [qwentts.cpp](https://github.com/ServeurpersoCom/qwentts.cpp): the install fetches one fixed version of its source and compiles it into `data/models/qwentts_runtime`, which needs git, cmake and Xcode's command line tools. Other GGUF models are not supported. A voice with only Bangla samples still works with Chatterbox. Its model code is included (`backend/vendor/chatterbox`); do not install the `chatterbox-tts` package, because it pins old versions of torch and transformers. Pocket TTS comes in two downloads: the one with ready-made voices is open, and the one that clones voices needs a Hugging Face login and acceptance of its terms on [its page](https://huggingface.co/kyutai/pocket-tts).

Models that need custom code from their repository are refused. Pickle checkpoints (`.pt`) need your confirmation and are loaded with `weights_only=True`.

## Voice library

The **Voice library** page lists voices from speech datasets whose licence allows commercial use without share-alike terms (CC BY 4.0 today). Indic-Mio reads every library voice, in Bangla, Hindi and English.

1. Pick a source and press **Fetch voices**. The app first checks that the dataset's Hugging Face card still shows the licence in its catalog; if it changed, nothing is read. It then reads only what it needs (SUBESCO: one 1.6 GB stream, about 50 MB kept; Hi-Fi TTS: under 50 MB) and builds a 6 to 14 second sample per speaker and mood.
2. Press a mood key to hear a sample, or **Try** to hear the speaker read a test sentence in any language. Cards say when a speaker sounds like one of your voices.
3. **Add to my voices** copies the samples into a new voice with its source, licence and credit line, always read by Indic-Mio.

Sources: SUBESCO (Bangla, 20 actors, 6 moods), Rasa (Bangla and Hindi, moods; request access on its Hugging Face page first), Hi-Fi TTS and LibriTTS-R (English). IndicVoices-R and FLEURS-R are listed as not offered, with the reason. The fetched samples sit in `data/voice_library/` (limit 500 MB); removing a source never touches voices you added.

**Commercial use only** (Settings, on by default) stops a render that would use a non-commercial model or a voice whose licence does not allow commercial use. Voices without a licence count as not confirmed: set your own voices to "My own voice" with **Edit details**. Share-alike voices render with a warning. **Copy credits** under Recent renders copies the voice and model credit lines for where you publish.

## Licenses

Check the license of every model before you share audio. Several recommended models allow **personal use only**: IndicF5's training data, F5-TTS, MMS and XTTS-v2. The Models page marks them. Indic-Mio (Apache-2.0) and its MioCodec decoder (MIT) allow commercial use. So do Chatterbox and BanglaBox (MIT), Pokka (Apache-2.0; its voice encoder is Kyutai's Mimi, CC BY 4.0: credit Kyutai), Qwen3-TTS (Apache-2.0; its runtime is MIT), Kokoro (Apache-2.0) and Pocket TTS (CC BY 4.0: credit Kyutai). Pocket TTS voices made from non-commercial recordings (Cosette, Jean) are left out. Kokoro's text reader uses espeak-ng, which is GPL-3.0: that does not affect the audio, but it matters if you distribute the app. Chatterbox and BanglaBox audio carries Resemble AI's inaudible watermark, which marks it as generated. The voice creator's helpers allow commercial use too: Demucs (MIT) and WeSpeaker ResNet34 (CC BY 4.0: credit WeSpeaker, Wang et al., 2023, if you share work that relies on it).

Only clone voices you own, or voices whose speaker has given you permission.

## Ready-made voices

The Voices page includes twenty voices built from short clips of openly licensed speech datasets. Each voice page shows its licence and source. For your own voices, add them with **Edit details**, so you know later where a voice came from and whether you may share audio made with it.

| Voice | Language of its sample | Source and license |
|---|---|---|
| Nusrat, Mithila, Farzana (female); Imran, Sabbir, Rafiq, Habib, Kamal, Jamil, Shakil, Fahim, Rakib, Nayeem (male) | Bangla (Bangladesh), with neutral, happy, sad, angry, fear and surprise samples | SUBESCO, the SUST Bangla Emotional Speech Corpus, CC BY 4.0. Credit the corpus (Sultana et al., 2021, [doi:10.5281/zenodo.4526477](https://doi.org/10.5281/zenodo.4526477)) if you share audio. |
| Arif, Tanvir, Rashed | Bangla (Bangladesh) | OpenSLR 37, CC BY-SA 4.0. Credit the dataset if you share audio. |
| Sourav | Bangla (Kolkata) | OpenSLR 37, CC BY-SA 4.0 |
| Anirban | Bangla | IndicTTS Bengali (IIT Madras). IITM's own licence; commercial use not confirmed. |
| Rajesh | Hindi | IndicTTS Hindi (IIT Madras). IITM's own licence; commercial use not confirmed. |
| Daniel | English, with neutral, happy, sad and whisper samples | Expresso (Meta), CC BY-NC 4.0: non-commercial use only |

The SUBESCO voices and Daniel have real mood samples. Their moods come from the actor's own voice. The other voices, and moods a voice has no sample for (such as whisper for the SUBESCO voices), use the sound-effect fallback. A voice with a sample in one language speaks other languages best with **SPRING F5**, because that model reads Bangla, Hindi and English transcripts.

Voice cloning needs a cloning model. If the Bangla engine on the Settings page is **MMS Bangla**, every Bangla sentence is read in MMS's own fixed voice, whichever voice you pick.

## Project layout

```
backend/app/
  script_parser.py   text and tags into sentences (language, mood, pauses)
  emotions.py        mood words in 3 languages, effect presets, descriptions
  engines/           f5.py (cloning), mio.py (Indic-Mio), parler.py (described voices), hf_pipeline.py (MMS/VITS),
                     kokoro.py and pocket.py (small, fast models), chatterbox.py (expressive cloning, BanglaBox),
                     pokka.py (small, very fast cloning), qwentts.py (Qwen3-TTS from GGUF files)
  render.py          routing, mood strategy, cache, joining
  voices.py          voice profiles, samples and sound settings
  lexicon.py         pronunciation fixes
  listen.py          speech-to-text checks and transcripts (Whisper)
  voice_lab.py       voice creator: uploads, clip finding and scoring, analysis jobs
  lab_models.py      helper models: music remover (Demucs) and speaker grouping (WeSpeaker)
  voice_library/     voice library: curated sources (catalog.json), fetching, sample building
  licences.py        licence status of voices; credits.py: credit lines for renders
  renders.py         saved renders; studio_draft.py: the shared Studio text
  models_registry.py catalog, Hugging Face search, detection, download
backend/mcp_server.py MCP server that lets Claude use the app
backend/vendor/miocodec/ MioCodec decoder source (MIT), copied because its package needs CUDA builds of torch
backend/vendor/chatterbox/ Chatterbox inference code (MIT), copied because its package pins old libraries
backend/vendor/demucs/   htdemucs inference code (MIT), copied to avoid its training dependencies
backend/vendor/parler_tts/ Parler-TTS inference code (Apache-2.0), adapted to transformers 5
frontend/src/        React UI: Studio, Voices, Voice creator, Voice library, Models, Settings
data/                models, voices, cache, outputs (not in git)
```

## Tests

The tests use a throwaway data folder, so they never touch your voices or settings.

```bash
cd backend
uv run --extra engines --group dev pytest           # parser, voices, pronunciation, sound, MCP tools, voice creator, voice library
uv run --extra engines python scripts/smoke.py      # each installed model speaks a test sentence
uv run --extra engines --group dev python scripts/e2e.py   # full API run: voice, samples, story, cache
```
