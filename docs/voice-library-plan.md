# Plan: Voice library for Indic-Mio (find, hear and add free voices for commercial use)

Status: phases 1 to 3 built on 17 December 2026 (written the same day). Phases 4 and 5 are not planned any more.

What changed from the plan while building:

- **Share-alike is out.** The user chose to leave CC BY-SA sources out of the library. OpenSLR 37 is dropped.
  The four voices already made from it (Arif, Tanvir, Rashed, Sourav) stay, with a share-alike badge and a
  warning when they are rendered.
- **Rasa has Hindi.** The paper covers Assamese, Bangla and Tamil, but the Hugging Face release also has a
  Hindi folder. The catalog lists `rasa-bn` and `rasa-hi`. Both need access to be requested on Hugging Face.
- **No empty transcripts.** Every source in the catalog has transcripts, so `voices.py` still requires one.
- **No remote zip adapter.** Hi-Fi TTS and LibriTTS-R are read from parquet mirrors on Hugging Face
  (`MikhailT/hifi-tts`, `mythicinfinity/libritts_r`), both CC BY 4.0 on their cards.
- **Voice print** uses WeSpeaker (already installed for the voice creator) rather than MioCodec. It matched
  all 13 existing SUBESCO voices to their actors (similarity 0.86 to 1.0).
- **Commercial mode** marks restricted and unconfirmed voices in the Studio voice picker rather than hiding them.
  Renders that would use them stop with a message.
- **Existing SUBESCO voices** got a `library` link (so the library shows them as added), but no engine pin:
  Bangla already uses Indic-Mio by default, and pinning would change how they read Hindi and English.
- Defaults taken for the open decisions: the library is its own page; the sample cache is limited to 500 MB.

Code: `backend/app/voice_library/` (catalog.json, catalog.py, fetch.py, build.py, library.py),
`backend/app/licences.py`, `backend/app/credits.py`, `frontend/src/pages/Library.tsx`.
Tests: `backend/tests/test_voice_library.py`.

## Goal

Today, adding a ready-made voice is a manual job: find a dataset, check its licence, download it, cut clips,
score them with Whisper and create the voice with a script. This plan turns that into a feature of the app:

1. Open **Voice library**, filter by language, gender and mood.
2. Hear each speaker's original recordings, and hear the speaker cloned by your current engine.
3. Click **Add to my voices**. The app fetches only the clips it needs, builds the mood samples, and
   creates the voice with its licence and credit filled in.

Every voice in the library must be usable commercially. The app enforces this; it is not a filter the
user can switch off.

**Scope: Indic-Mio only.** Library voices are made for, previewed with and rendered by Indic-Mio. Indic-Mio
suits this well:

- **Licence:** Indic-Mio is Apache-2.0 and its MioCodec decoder is MIT. With a commercial voice, the whole
  chain is commercial.
- **Audio only:** it clones from audio alone. It takes one voice print, the MioCodec "global embedding", from
  each sample, and needs no transcript (`engines/mio.py`). The library never has to write or check transcripts.
- **Languages:** it reads Bangla, Hindi and English. Only speakers in those three languages are listed.
- **What a voice changes:** in our tests the voice changes the sound (pitch, timbre, mood colour) but not the
  pacing. The same script gave the same sentence lengths with Fahim and Habib. Previews should set that
  expectation.

## Rules

- **Licence allowlist.** A source is listed only if its licence is one of: CC0-1.0, public domain,
  CC-BY-4.0, Apache-2.0 or MIT. Share-alike (SA), non-commercial (NC), no-derivatives (ND), custom and
  unknown licences are refused (`licences.allowed_in_library`).
- **Licence checked twice.** Each source in the curated catalog records its licence and the page that
  states it. On every fetch from Hugging Face, the app also reads the licence from the live dataset card.
  If the two differ, the fetch stops and the app shows both values.
- **Curated sources only.** The app fetches only from sources in its catalog, and only from hosts that
  allow programmatic downloads: huggingface.co, openslr.org and zenodo.org. There is no free-form URL field.
- **No bypassing.** On 401, 403, a CAPTCHA or a terms page, the fetch stops. The app then explains how to
  download the file in a browser and add it with **Use a downloaded file**.
- **Gated datasets.** The app never accepts dataset terms for the user. It shows the dataset page link and a
  **Check again** button. It uses the user's existing Hugging Face login (the `huggingface_hub` token cache)
  and never asks for, shows or stores a token itself.
- **Downloads are untrusted data.** Audio is decoded only through soundfile or ffmpeg, and tables only through
  pyarrow. Nothing is unpickled. Archive members are read into memory by name and never extracted to paths.
  Every fetch has size limits.
- **Consent stays.** Adding a voice still needs a checkbox: "This voice's licence allows commercial use, and I
  will credit the source when I publish audio made with it."
- **Credits travel with the voice.** Each library voice stores its licence, its credit line, the source URL and
  the date the licence was checked.
- **Indic-Mio renders library voices.** A library voice is tagged `engine: indic-mio`. Any sentence that uses
  it is rendered by Indic-Mio, whatever engine is set for that language. Other engines are not offered for it.
  This also keeps out the non-commercial engines (IndicF5, F5-TTS English, MMS).
- **The library is hidden until Indic-Mio is installed.** It shows **Install Indic-Mio on the Models page**
  instead.

## Candidate sources

Licences were checked on 17 December 2026. Recheck each one when its adapter is built.

| Source | Languages | Speakers | Moods | Licence | Access | Notes |
|---|---|---|---|---|---|---|
| SUBESCO | Bangla | 10 male, 10 female (all 10 male and 3 female already used) | neutral, happy, sad, angry, fear, surprise, disgust | CC BY 4.0 | Open, one 1.6 GB tar.gz on Hugging Face, streamed | Acted studio speech. The fetch and build code already exists in a scratch script. |
| [Rasa](https://huggingface.co/datasets/ai4bharat/Rasa) (AI4Bharat) | Bangla. [The paper](https://arxiv.org/abs/2407.14056) also covers Assamese and Tamil, which Indic-Mio does not read. | 1 male, 1 female for Bangla | neutral plus happy, sad, angry, fear, disgust, surprise | CC BY 4.0 | Gated, approved automatically | Studio speech recorded for TTS. Best next source for Bangla moods. The Hugging Face release also has a Hindi folder (checked 17 Dec 2026). |
| [IndicVoices-R](https://huggingface.co/datasets/ai4bharat/indicvoices_r) (AI4Bharat) | 22 Indian languages, including Bangla and Hindi | Thousands, anonymised | None | CC BY 4.0 on the Hugging Face card and in [the paper](https://arxiv.org/abs/2409.05356) | Gated, contact details needed | The [AIKosh listing](https://aikosh.indiaai.gov.in/home/datasets/details/indicvoices_r.html) says CC BY-ND 4.0. Confirm before building. |
| [FLEURS](https://huggingface.co/datasets/google/fleurs) and FLEURS-R (Google) | Bangla, Hindi, English and about 100 more | Several per language | None | CC BY 4.0 ([confirmed by Google](https://huggingface.co/datasets/google/fleurs/discussions/2)) | Open | Read sentences. Use FLEURS-R, the restored version. |
| [LibriTTS-R](https://openslr.org/141/) | English | 2,456 | None | CC BY 4.0 | Open | Audiobook speech, restored. |
| [Hi-Fi TTS](https://www.openslr.org/109/) (NVIDIA) | English | 10 | None | CC BY 4.0 | Open | 44.1 kHz. The authors had written consent from each speaker for TTS use. |
| OpenSLR 37 | Bangla (Bangladesh and India) | Several | None | CC BY-SA 4.0 | Open | Already used for Arif, Tanvir, Rashed and Sourav. Not in the library: share-alike is excluded. |
| Common Voice (Mozilla) | Bangla, Hindi, English | Many | None | CC0 | Needs a [Mozilla Data Collective](https://github.com/common-voice/cv-dataset) account and terms | The user downloads it; the app reads the local file. Quality varies. |

Not allowed, or not yet confirmed:

- **Expresso** (Daniel's source): CC BY-NC 4.0. Non-commercial.
- **IndicTTS (IIT Madras)**: the official download uses IITM's own [licence agreement](https://www.iitm.ac.in/donlab/indictts/database).
  Hugging Face mirrors say CC BY 4.0. Commercial use is not confirmed, so it stays out until IITM confirms it in writing.
- **ESD** and **RAVDESS**: non-commercial.
- **BanglaSER**: CC BY 4.0, but its host refuses automated downloads. Allowed only through **Use a downloaded file**.

## Fix the existing voices first

Found while checking licences:

- **Daniel** (Expresso, CC BY-NC 4.0) is non-commercial. It needs a visible badge, and it must be blocked in
  commercial mode.
- **Anirban** is recorded as CC BY 4.0, copied from the SPRINGLab mirror's card. **Rajesh** has "see dataset card".
  Both come from IndicTTS, whose official licence is IITM's own agreement. Mark both "commercial use not
  confirmed" until IITM confirms.
- The user's own voices (test1 zahid, test2, rajesh, modhi) have no licence. "modhi" was made from a recording
  of a real public figure; it must never count as commercial. Deleting it is recommended.

## User flow

1. **Voice library** page. On the left, sources with their state: *Ready*, *Needs access* (link plus
   **Check again**) or *Download it yourself* (instructions plus **Use a downloaded file**).
2. On the right, a speaker grid with filters: language, gender, accent, has mood X, minimum quality.
   Each card shows:
   - a label such as "SUBESCO, female speaker 4", gender, language and accent, and pitch (deep, medium or higher)
   - a play button for each mood (the original recording)
   - quality: the noise level and clipping, plus an optional Whisper clarity check (see the builder)
   - **Sounds like**: the closest voice you already have, with how close it is. This uses Indic-Mio's own voice
     print, so it predicts whether the new voice will sound different from the ones you have.
   - a licence badge: **Commercial OK**, or **Commercial OK, share-alike**
   - **Try**: Indic-Mio says a fixed test sentence in this voice, in the speaker's language. A second button
     tries one of the other two languages.
   - **Add to my voices**, or **In your voices** once added
3. **Add** opens a short form: a suggested name (editable), the moods to include, licence and credit
   (filled in and read-only) and the checkbox. A job builds the samples and creates the voice, with progress
   shown like the other jobs.

## Design

### Backend

New package `backend/app/voice_library/`:

- `catalog.json`: the curated sources. For each source:
  - id, name, home page and licence page
  - licence (SPDX id), commercial, share-alike
  - credit template
  - access: open, gated or manual
  - adapter type and its parameters
  - maps from the dataset's labels to our language, gender and mood names
  - how to read the speaker id from a file name or column
- `licences.py`: the allowlist and `check_live(source)`. On Hugging Face it reads the `license` field of the
  dataset card through `HfApi.dataset_info`. On OpenSLR and Zenodo it uses the catalog value, which is checked
  by hand when the entry is added.
- Adapters, all sharing one interface: `list_items()` returns metadata only, and `read_audio(item)` returns
  the bytes of one clip.
  - `hf_parquet.py` (Rasa, FLEURS-R, IndicVoices-R): `HfFileSystem` with pyarrow. Read the metadata columns
    first, then only the row groups that hold the chosen rows' audio. A whole shard is never downloaded.
  - `remote_zip.py` (OpenSLR, Zenodo): HTTP range requests read the zip's central directory, then single members.
  - `stream_tar.py` (SUBESCO): one streaming pass that keeps only the wanted members. The list of members is
    cached after the first pass.
  - `local_file.py` (Common Voice, BanglaSER): a file the user downloaded, read with the same member-by-name rules.
- `index.py`: builds `data/voice_library/<source>/speakers.json`. For each speaker it lists gender, language,
  accent and, per mood, the clips with their duration and text.
- `builder.py`: the scratch `subesco_build.py` logic, made general and lighter because Indic-Mio needs no
  transcript:
  - For each mood, pick the most typical takes and skip clipped ones.
  - Join them with 0.35 s pauses to 6–10 s, then normalise to −20 dB.
  - Measure pitch, noise floor and clipping. These need no model.
  - Compute the MioCodec voice print for each mood clip. This loads only the codec, not Indic-Mio's language
    model. Store it in `candidate.json` for **Sounds like** and duplicate checks.
  - Optional **Check clarity**: a Whisper score that catches mislabelled or mumbled takes. For example, it
    caught Rakib's angry take at 0.53. It is off by default, since Whisper needs about 1.6 GB and Indic-Mio
    does not use the text.
  - Write `data/voice_library/<source>/clips/<speaker>/<mood>.wav` and `candidate.json`.
  - Samples are saved with the dataset's own sentence as the transcript when the dataset has one, or an empty
    transcript when it does not. Indic-Mio ignores it either way.
- **Jobs:** new kinds `index`, `build_voice` and `add_voice`. They run on the existing single worker, so only
  one model is loaded at a time (8 GB RAM).
- **Try:** reuses the voice creator's try path (`RenderOptions.reference`) with the candidate's neutral clip,
  always with the engine set to `indic-mio`. A preview takes a few seconds, and Indic-Mio stays loaded while
  you try several speakers.
- **Add:** `VoiceStore.create(name, consent=True, source=credit, license=spdx)`, then `add_sample_audio` for
  each mood. Two new fields on the voice:
  - `library_ref = {source, speaker, licence_checked_at}` marks the speaker as added and stops duplicates.
  - `engine = "indic-mio"`. In `render.py`, a voice with `engine` set overrides the language's default engine.
    The Studio line then shows "read by Indic-Mio".
- **Mio-only samples.** Library voices may have empty transcripts. `voices.py` must accept them for voices
  tagged `indic-mio`. It must still require a transcript for every other voice, because F5 needs it.
- **Commercial mode** (a setting, on by default):
  - Voices that are not commercial (Daniel, unconfirmed IndicTTS voices, voices with no licence) are hidden
    from the Studio voice picker.
  - A render that would use one stops, with a message naming the voice.
  - The MCP `render_story` tool follows the same rule.
- **Credits:** each render stores the voices and engines it used. `GET /api/renders/{id}/credits` returns the
  credit lines, and Recent renders gets a **Copy credits** button.
- **Disk:** a cache limit for each source (default 500 MB) and a **Clear cache** button. Added voices are kept;
  candidates are not.

API:

```
GET  /api/library/sources
POST /api/library/sources/{source}/index
GET  /api/library/sources/{source}/speakers?lang=&gender=&mood=&min_score=
GET  /api/library/{source}/{speaker}/{mood}/audio          original recording (cached)
POST /api/library/{source}/{speaker}/build                 build candidate clips (job)
POST /api/library/{source}/{speaker}/try                   test sentence in this voice (job)
POST /api/library/{source}/{speaker}/add                   {name, moods, consent} (job)
POST /api/library/sources/{source}/local-file              use a downloaded archive
GET  /api/renders/{id}/credits
```

### Frontend

- A new page, **Voice library** (`#library`), added to `PAGES` in `App.tsx`. New components:
  - `SourceList` with the access states
  - `SpeakerGrid` with filters
  - `SpeakerCard` with a play button per mood, pitch, score and the licence badge
  - `AddVoiceDialog`
- **Voices page:** licence badges on every voice (Commercial OK, Share-alike, Non-commercial, Not confirmed),
  and **Find more voices** linking to the library.
- **Studio:** a notice when commercial mode hides something, and **Copy credits** on renders.
- **Settings:** the **Commercial use only** switch, with one line on what it does.

## Phases

1. **Licence hygiene and the Indic-Mio voice tag (small).**
   - Add `commercial` and `share_alike` flags to voices.
   - Add the `engine` override.
   - Allow empty transcripts for Indic-Mio voices only.
   - Fix Daniel, Anirban and Rajesh.
   - Add commercial mode, render credits and the badges.
   - Tag the 13 SUBESCO voices with `indic-mio`. Bangla already uses Indic-Mio by default.
2. **Catalog, SUBESCO adapter and library page (medium).** Move the scratch fetch and build code into the app,
   and add the MioCodec voice print. The first end-to-end use is the 7 unused SUBESCO female speakers.
3. **Hugging Face parquet adapter (medium).** Rasa (Bangla, male and female, with emotions) and FLEURS-R
   (Bangla, Hindi, English). Add IndicVoices-R (Bangla, Hindi) after its licence conflict is resolved.
4. **Remote zip adapter (small).** OpenSLR 37 (Bangla), Hi-Fi TTS and LibriTTS-R (English).
5. **Downloaded-file adapter (small).** Common Voice and BanglaSER.

Hindi with moods has no confirmed commercial source yet. Look for one in phase 3: Rasa's Hugging Face release
and IndicVoices-R style labels.

Each phase ends with tests, `npx tsc -b`, `npm run build` and a check in the browser.

## Decisions to make before building

- **Share-alike (CC BY-SA) voices.** Commercial use is allowed. But audio made with them may need to be published
  under CC BY-SA as well. Options:
  - Include them with a badge (recommended).
  - Leave them out.

  This affects OpenSLR 37 and the four voices made from it.
- Whether the library is its own page (recommended) or a tab on the Voices page.
- The cache size limit.

## Tests

- The allowlist refuses NC, ND, custom and unknown licences. A live licence that differs from the catalog stops
  the fetch.
- Each adapter is tested against small fixture files (parquet, zip and tar.gz) created in the test itself, with
  no network.
- Archive safety: path tricks, oversized members and corrupt audio are refused.
- The builder reaches 6–10 s per mood, skips clipped takes and records scores.
- Adding the same speaker twice is refused. `library_ref` and the licence date are stored.
- Commercial mode blocks a non-commercial voice, in the API and in the MCP tool.
- A voice tagged `indic-mio` is rendered by Indic-Mio even when the language's default is Indic Parler-TTS or
  F5. The render cache key includes the engine.
- Empty transcripts are accepted only for `indic-mio` voices. Other voices still require one.
- **Try** always uses Indic-Mio, whatever the Settings say.
- The MioCodec voice print of a built clip matches the one Indic-Mio computes at render time.

## Risks

- **Licences change.** Each fetch checks the licence again, and each voice stores the licence and the date it
  was checked.
- **Licences cover copyright only.** Dataset speakers agreed to their recordings being published, which is not
  always the same as agreeing to voice cloning. Prefer datasets recorded for TTS: Rasa, IndicVoices-R, and Hi-Fi
  TTS, which has written speaker consent. Never present a library voice as a real, named person.
- **Hosts can block or gate downloads.** The app then falls back to **Use a downloaded file**.
- **Memory and disk.** Use one worker, range reads and a cache limit.
- **Quality varies.** Scores and pitch on every card, plus **Try** before adding.
