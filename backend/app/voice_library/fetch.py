"""Read voice takes from a dataset on Hugging Face without downloading all of it.

Everything read here is untrusted data. Archive members are read into memory by name and decoded as
audio; nothing is extracted to a path taken from the archive, and nothing is unpickled. Parquet files
are read column by column, so only the speaker and text columns of every row and the audio of the
chosen rows cross the network. A byte budget per source stops a fetch that would read too much.
"""

from __future__ import annotations

import io
import re
import statistics
import tarfile
from collections import defaultdict
from pathlib import Path, PurePosixPath
from typing import BinaryIO, Callable, Protocol

import numpy as np
import soundfile as sf
from pydantic import BaseModel, Field

from .. import audio_utils
from .build import MAX_S, SR, TARGET_S, SpeakerTakes, Take
from .catalog import Source

MB = 1024 * 1024
MAX_MEMBER_BYTES = 20 * MB          # a single take is a few hundred KB; anything bigger is skipped
CLIPPED_PEAK = 0.995

Progress = Callable[[int, int], None]
Cancelled = Callable[[], bool]


class FetchError(RuntimeError):
    pass


class FetchCancelled(FetchError):
    pass


# -- network access ---------------------------------------------------------------------------------
class Budget:
    def __init__(self, limit_bytes: int):
        self.limit = limit_bytes
        self.used = 0

    def add(self, n: int) -> None:
        self.used += n
        if self.used > self.limit:
            raise FetchError(f"Stopped after reading {self.limit // MB} MB, the limit set for this source.")


class Metered(io.RawIOBase):
    """A read-only file that counts the bytes read through it against a budget."""

    def __init__(self, f: BinaryIO, budget: Budget):
        self._f = f
        self._budget = budget

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return bool(getattr(self._f, "seekable", lambda: False)())

    def readinto(self, b) -> int:
        data = self._f.read(len(b))
        n = len(data)
        b[:n] = data
        self._budget.add(n)
        return n

    def seek(self, offset: int, whence: int = 0) -> int:
        return self._f.seek(offset, whence)

    def tell(self) -> int:
        return self._f.tell()

    def close(self) -> None:
        try:
            self._f.close()
        finally:
            super().close()


class Remote(Protocol):
    def glob(self, pattern: str) -> list[str]: ...
    def size(self, path: str) -> int: ...
    def open(self, path: str, streaming: bool = False) -> BinaryIO: ...


class HfRemote:
    """Files of one Hugging Face dataset repo, read with HTTP range requests."""

    def __init__(self, repo: str):
        from huggingface_hub import HfFileSystem

        self.fs = HfFileSystem()
        self.root = f"datasets/{repo}"

    def glob(self, pattern: str) -> list[str]:
        prefix = self.root + "/"
        return sorted(p[len(prefix):] for p in self.fs.glob(prefix + pattern) if p.startswith(prefix))

    def size(self, path: str) -> int:
        return int(self.fs.info(f"{self.root}/{path}")["size"])

    def open(self, path: str, streaming: bool = False) -> BinaryIO:
        # block_size 0 gives one streaming request (for reading an archive from start to end);
        # a small block keeps random parquet reads from fetching much more than asked.
        return self.fs.open(f"{self.root}/{path}", "rb", block_size=0 if streaming else 256 * 1024)


class HubClient:
    """Live checks against the Hugging Face Hub: the dataset card's licence, and access to gated data."""

    def licences(self, repo: str) -> list[str]:
        from huggingface_hub import HfApi

        info = HfApi().dataset_info(repo)
        card = info.card_data.to_dict() if info.card_data else {}
        value = card.get("license")
        if value is None:
            return []
        return [str(v) for v in (value if isinstance(value, list) else [value])]

    def check_access(self, repo: str) -> None:
        from huggingface_hub import auth_check
        from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError

        try:
            auth_check(repo, repo_type="dataset")
        except GatedRepoError as exc:
            raise FetchError(
                f"{repo} needs access. Open https://huggingface.co/datasets/{repo} while signed in, "
                "accept its terms if you agree with them, then fetch again."
            ) from exc
        except RepositoryNotFoundError as exc:
            raise FetchError(f"{repo} was not found on Hugging Face, or it needs a sign-in.") from exc


def check_licence(source: Source, hub: HubClient) -> list[str]:
    """Refuse a source whose Hugging Face card no longer shows the licence in the catalog."""
    found = [x.strip().lower() for x in hub.licences(source.repo)]
    if found != [source.licence.lower()]:
        shown = ", ".join(found) or "no licence"
        raise FetchError(
            f"The Hugging Face card of {source.repo} now shows {shown}, but the catalog says "
            f"{source.licence_name}. Nothing was fetched. Check the licence page before using this source."
        )
    return found


# -- SUBESCO: one tar.gz archive, read from start to end ------------------------------------------
class SubescoParams(BaseModel):
    file: str
    budget_mb: int = Field(gt=0, le=4000)
    name_re: str
    sentences: dict[str, str]
    plan: dict[str, tuple[str, list[int]]]          # mood -> (code in file names, sentence numbers)


def fetch_subesco(source: Source, remote: Remote, work: Path, progress: Progress, cancelled: Cancelled,
                  budget: Budget) -> list[SpeakerTakes]:
    """Keep the takes the plan needs. Each kept take is written to work/ under a name built here."""
    p = SubescoParams.model_validate(source.params)
    name_re = re.compile(p.name_re)
    code_mood = {code: mood for mood, (code, _) in p.plan.items()}
    wanted = {mood: set(nums) for mood, (_, nums) in p.plan.items()}
    total = remote.size(p.file)
    takes: dict[tuple[str, str, int], list[tuple[int, float, Path]]] = defaultdict(list)
    genders: dict[str, str] = {}
    work.mkdir(parents=True, exist_ok=True)

    with Metered(remote.open(p.file, streaming=True), budget) as f:
        with tarfile.open(fileobj=f, mode="r|gz") as tar:
            for n, member in enumerate(tar):
                if n % 40 == 0:
                    progress(budget.used, total)
                    if cancelled():
                        raise FetchCancelled("Fetch was cancelled.")
                if not member.isfile() or member.size > MAX_MEMBER_BYTES:
                    continue
                m = name_re.match(PurePosixPath(member.name).name)
                if not m:
                    continue
                sex, actor, sentence, code, take = m.groups()
                mood = code_mood.get(code)
                if mood is None or int(sentence) not in wanted[mood]:
                    continue
                handle = tar.extractfile(member)
                if handle is None:
                    continue
                try:
                    audio, sr = sf.read(io.BytesIO(handle.read()), dtype="float32", always_2d=False)
                except Exception:  # noqa: BLE001 - a broken take is skipped, not fatal
                    continue
                if audio.ndim > 1:
                    audio = audio.mean(axis=1)
                if audio.size == 0 or float(np.max(np.abs(audio))) > CLIPPED_PEAK:
                    continue
                key = f"{sex.lower()}{actor}"
                path = work / f"{key}_{mood}_{int(sentence)}_{int(take)}.wav"
                sf.write(path, audio, sr, subtype="PCM_16")
                takes[(key, mood, int(sentence))].append((int(take), len(audio) / sr, path))
                genders[key] = "female" if sex == "F" else "male"
    progress(total, total)

    speakers: list[SpeakerTakes] = []
    for key in sorted(genders):
        gender = genders[key]
        sp = SpeakerTakes(key=key, label=f"{source.name} {gender} {key[1:]}",
                          dataset_speaker=f"{key[0].upper()}_{key[1:]}", lang=source.languages[0], gender=gender)
        for mood, (_, nums) in p.plan.items():
            chosen = []
            for num in nums:
                options = takes.get((key, mood, num))
                if not options:
                    continue
                middle = statistics.median(d for _, d, _ in options)
                _, _, path = min(options, key=lambda o: (abs(o[1] - middle), o[0]))   # the most typical take
                audio, sr = audio_utils.read_wav(path)
                chosen.append(Take(audio, sr, p.sentences.get(str(num), "")))
            if chosen:
                sp.moods[mood] = chosen
        if sp.moods:
            speakers.append(sp)
    return speakers


# -- Parquet files with an audio column (Hugging Face datasets) -------------------------------------
MOOD_ALIASES = {
    "neutral": "neutral", "default": "neutral", "book": "neutral", "conversation": "neutral", "read": "neutral",
    "happy": "happy", "happiness": "happy", "joy": "happy",
    "sad": "sad", "sadness": "sad",
    "angry": "angry", "anger": "angry",
    "fear": "fear", "fearful": "fear", "afraid": "fear",
    "surprise": "surprise", "surprised": "surprise",
}
GENDERS = {"f": "female", "female": "female", "woman": "female", "m": "male", "male": "male", "man": "male"}
CHARS_PER_S = 14.0          # rough reading speed, when a dataset gives no durations
SHORTEST_ROW_S, LONGEST_ROW_S = 1.5, 11.0


class ParquetParams(BaseModel):
    files: list[str]
    speaker_column: str
    text_column: str
    audio_column: str = "audio"
    gender_column: str | None = None
    mood_column: str | None = None
    duration_column: str | None = None
    budget_mb: int = Field(gt=0, le=4000)
    max_speakers: int = Field(10, ge=1, le=60)
    mood_map: dict[str, str] = Field(default_factory=dict)


class _Row(BaseModel):
    file: int
    group: int
    index: int
    speaker: str
    mood: str
    seconds: float
    text: str
    gender: str | None


def _slug(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")[:40] or "speaker"


def _pick_rows(rows: list[_Row]) -> list[_Row]:
    """Rows for one sample: from the row group that holds the most of them, closest to 4 s first."""
    by_group: dict[tuple[int, int], list[_Row]] = defaultdict(list)
    for r in rows:
        by_group[(r.file, r.group)].append(r)
    picked: list[_Row] = []
    total = 0.0
    for _, group in sorted(by_group.items(), key=lambda kv: -sum(r.seconds for r in kv[1])):
        for r in sorted(group, key=lambda r: abs(r.seconds - 4.0)):
            if total + r.seconds > MAX_S:
                continue
            picked.append(r)
            total += r.seconds
            if total >= TARGET_S + 1.0:     # a little extra, since silence is trimmed later
                return picked
    return picked


def fetch_parquet(source: Source, remote: Remote, work: Path, progress: Progress, cancelled: Cancelled,
                  budget: Budget) -> list[SpeakerTakes]:
    p = ParquetParams.model_validate(source.params)
    import pyarrow.parquet as pq

    paths = sorted({x for pattern in p.files for x in remote.glob(pattern)})
    if not paths:
        raise FetchError(f"No data files were found in {source.repo}.")
    meta_cols = list(dict.fromkeys(c for c in (p.speaker_column, p.text_column, p.gender_column, p.mood_column,
                                                p.duration_column) if c))
    mood_map = {**MOOD_ALIASES, **{k.lower(): v for k, v in p.mood_map.items()}}
    wanted_moods = set(source.moods)

    files = []
    audio_bytes: dict[tuple[int, int], int] = {}
    rows: list[_Row] = []
    groups_total = 0
    try:
        for fi, path in enumerate(paths):
            pf = pq.ParquetFile(Metered(remote.open(path), budget))
            files.append(pf)
            names = set(pf.schema_arrow.names)
            missing = [c for c in [*meta_cols, p.audio_column] if c not in names]
            if missing:
                raise FetchError(f"{path} has no column {missing[0]!r}. The dataset may have changed.")
            md = pf.metadata
            for g in range(md.num_row_groups):
                rg = md.row_group(g)
                audio_bytes[(fi, g)] = sum(
                    rg.column(c).total_compressed_size for c in range(rg.num_columns)
                    if rg.column(c).path_in_schema.split(".")[0] == p.audio_column)
            groups_total += md.num_row_groups

        done = 0
        for fi, pf in enumerate(files):
            for g in range(pf.metadata.num_row_groups):
                if cancelled():
                    raise FetchCancelled("Fetch was cancelled.")
                table = pf.read_row_group(g, columns=meta_cols).to_pylist()
                for i, row in enumerate(table):
                    text = str(row.get(p.text_column) or "").strip()
                    speaker = row.get(p.speaker_column)
                    if not text or speaker is None:
                        continue
                    mood = "neutral"
                    if p.mood_column:
                        mood = mood_map.get(str(row.get(p.mood_column) or "").strip().lower(), "")
                    if mood not in wanted_moods:
                        continue
                    seconds = row.get(p.duration_column) if p.duration_column else None
                    seconds = float(seconds) if seconds else len(text) / CHARS_PER_S
                    if not SHORTEST_ROW_S <= seconds <= LONGEST_ROW_S:
                        continue
                    gender = None
                    if p.gender_column:
                        gender = GENDERS.get(str(row.get(p.gender_column) or "").strip().lower())
                    rows.append(_Row(file=fi, group=g, index=i, speaker=str(speaker), mood=mood,
                                     seconds=seconds, text=text, gender=gender))
                done += 1
                progress(done, groups_total * 3)

        # Choose speakers: most moods and speech first, while the audio to read fits the budget.
        by_speaker: dict[str, list[_Row]] = defaultdict(list)
        for r in rows:
            by_speaker[r.speaker].append(r)
        plans: list[tuple[str, dict[str, list[_Row]]]] = []
        for speaker, srows in by_speaker.items():
            per_mood: dict[str, list[_Row]] = {}
            for mood in source.moods:
                picked = _pick_rows([r for r in srows if r.mood == mood])
                if sum(r.seconds for r in picked) >= TARGET_S:
                    per_mood[mood] = picked
            if "neutral" in per_mood:
                plans.append((speaker, per_mood))
        plans.sort(key=lambda sp: (-len(sp[1]), -len(by_speaker[sp[0]]), sp[0]))

        chosen: list[tuple[str, dict[str, list[_Row]]]] = []
        need: set[tuple[int, int]] = set()
        room = budget.limit - budget.used
        for speaker, per_mood in plans:
            if len(chosen) >= p.max_speakers:
                break
            groups = {(r.file, r.group) for rs in per_mood.values() for r in rs}
            cost = sum(audio_bytes[x] for x in groups - need)
            if cost <= room:
                chosen.append((speaker, per_mood))
                need |= groups
                room -= cost
        if not chosen:
            raise FetchError("No speaker in this source has enough clean speech within the download limit.")

        # Read the audio column of the needed row groups only.
        wanted_rows: dict[tuple[int, int], set[int]] = defaultdict(set)
        for _, per_mood in chosen:
            for rs in per_mood.values():
                for r in rs:
                    wanted_rows[(r.file, r.group)].add(r.index)
        audio: dict[tuple[int, int, int], Take] = {}
        for k, (fi, g) in enumerate(sorted(wanted_rows)):
            if cancelled():
                raise FetchCancelled("Fetch was cancelled.")
            column = files[fi].read_row_group(g, columns=[p.audio_column]).column(0)
            for i in sorted(wanted_rows[(fi, g)]):
                cell = column[i].as_py()
                data = cell.get("bytes") if isinstance(cell, dict) else cell
                if not isinstance(data, (bytes, bytearray)) or len(data) > MAX_MEMBER_BYTES:
                    continue
                try:
                    wave = audio_utils.decode_bytes(bytes(data), SR)
                except audio_utils.AudioError:
                    continue
                if wave.size and float(np.max(np.abs(wave))) <= CLIPPED_PEAK:
                    audio[(fi, g, i)] = Take(wave, SR, "")
            progress(groups_total + int(groups_total * 2 * (k + 1) / len(wanted_rows)), groups_total * 3)
    finally:
        for pf in files:
            try:
                pf.close()
            except Exception:  # noqa: BLE001
                pass

    one_speaker_per_gender = p.speaker_column == p.gender_column
    speakers: list[SpeakerTakes] = []
    used: set[str] = set()
    for speaker, per_mood in chosen:
        key = _slug(speaker)
        while key in used:
            key += "-x"
        used.add(key)
        gender = next((r.gender for rs in per_mood.values() for r in rs if r.gender), None)
        label = f"{source.name} {gender}" if one_speaker_per_gender and gender else f"{source.name} speaker {speaker}"
        sp = SpeakerTakes(key=key, label=label, dataset_speaker=speaker, lang=source.languages[0], gender=gender)
        for mood, rs in per_mood.items():
            takes = [Take(audio[(r.file, r.group, r.index)].audio, SR, r.text)
                     for r in rs if (r.file, r.group, r.index) in audio]
            if takes:
                sp.moods[mood] = takes
        if sp.moods:
            speakers.append(sp)
    return speakers


ADAPTERS = {"subesco_tar": fetch_subesco, "hf_parquet": fetch_parquet}
