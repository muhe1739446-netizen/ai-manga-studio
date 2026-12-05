import hashlib
import json
import math
import re
import unicodedata
import wave
from array import array
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

from .episode import (
    FPS, HEIGHT, SAMPLE_RATE, SAMPLES_PER_FRAME, WIDTH, Episode, FrameRange,
    _parse_episode, episode_id, object_field, parse_range, read_episode, shot_id,
)
from .paths import EPISODES, DataLayout, atomic_write, data_path, new_directory


MAX_DRAFT_BYTES = 2 * 1024 * 1024
MAX_BIBLE_BYTES = 512 * 1024
MAX_MANIFEST_BYTES = 16 * 1024 * 1024
MAX_SHOTS = 60
MAX_CAPTION_CHARS = 96
SILENT_TEXT = "\u200b"
MOCK_AUDIO = "mock_audio"
SOURCE_FORMAT = "ai-manga-studio/phase2c-draft-v1"


def _unique_object(pairs: list[tuple[str, object]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"JSON 包含重复键 {key!r}。")
        result[key] = value
    return result


def _finite_float(value: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError("JSON 数字必须有限。")
    return result


def _read_json(path: Path, limit: int, *, max_depth: int = 24, max_nodes: int = 40_000) -> tuple[dict, bytes]:
    with data_path(path, kind="file").open("rb") as file:
        raw = file.read(limit + 1)
    if len(raw) > limit:
        raise ValueError(f"{path.name} 超过 {limit} 字节。")
    try:
        document = json.loads(raw.decode("utf-8-sig"), object_pairs_hook=_unique_object,
                              parse_constant=_finite_float, parse_float=_finite_float)
    except (ValueError, RecursionError) as error:
        raise ValueError(f"{path.name} JSON 无效：{error}") from error
    if not isinstance(document, dict):
        raise ValueError(f"{path.name} 顶层必须是 JSON 对象。")

    stack = [(document, 0)]
    seen = 0
    while stack:
        node, depth = stack.pop()
        seen += 1
        if depth > max_depth or seen > max_nodes:
            raise ValueError(f"{path.name} JSON 结构过大。")
        if isinstance(node, dict):
            for key, value in node.items():
                key.encode("utf-8")
                stack.append((value, depth + 1))
        elif isinstance(node, list):
            stack.extend((value, depth + 1) for value in node)
        elif isinstance(node, str):
            node.encode("utf-8")
    return document, raw


def _line(spec: dict, field: str, limit: int, *, allow_empty: bool = False) -> str:
    value = spec.get(field)
    if (not isinstance(value, str) or len(value) > limit
            or (not value.strip() and not (allow_empty and value == ""))
            or any(unicodedata.category(char) in {"Cc", "Cf", "Cs", "Zl", "Zp"} for char in value)):
        raise ValueError(f"{field} 必须是 {limit} 字以内的单行文字。")
    return value


def _int(value: object, field: str, low: int, high: int) -> int:
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{field} 必须是 {low} 至 {high} 的整数。")
    return value


def _draft_shot_id(value: object) -> str:
    if type(value) is int:
        return f"shot-{_int(value, 'shot_id', 1, 999):03d}"
    return shot_id(value)


def _character(draft: dict, bible: dict) -> dict:
    protagonist = object_field(bible, "protagonist")
    name_key = "name" if "name" in protagonist else "name_zh"
    if "character_id" in protagonist:
        identity = episode_id(protagonist["character_id"])
    else:
        latin_name = _line(protagonist, "name_en", 90).casefold()
        identity = episode_id(re.sub(r"[^a-z0-9]+", "-", latin_name).strip("-"))
    if "character_id" in draft and episode_id(draft["character_id"]) != identity:
        raise ValueError("草案角色 ID 与父级 character_bible.json 不一致。")
    character = {
        "id": identity,
        "name": _line(protagonist, name_key, 90),
        "locked_appearance_en": _line(bible, "locked_appearance_en", 8000),
    }
    if "outfit" in protagonist:
        character["outfit"] = _line(protagonist, "outfit", 3000)
    if "locked_appearance_tokens_en" in bible:
        tokens = bible["locked_appearance_tokens_en"]
        if not isinstance(tokens, list) or not 1 <= len(tokens) <= 100:
            raise ValueError("locked_appearance_tokens_en 必须是非空文本数组。")
        character["locked_appearance_tokens_en"] = [
            _line({"token": token}, "token", 1000) for token in tokens
        ]
    return character


def _range_fields(frames: FrameRange) -> dict:
    return {"start_frame": frames.start, "end_frame": frames.end}


def _voice(spec: dict, frames: FrameRange) -> tuple[str, str, FrameRange, FrameRange, bool]:
    spoken = _line(spec, "spoken_text", MAX_CAPTION_CHARS, allow_empty=True)
    caption = _line(spec, "subtitle_text", MAX_CAPTION_CHARS, allow_empty=True)
    speech = spec.get("speech")
    start_field, end_field = "subtitle_start_frame", "subtitle_end_frame"
    if (start_field in spec) != (end_field in spec):
        raise ValueError("字幕起止帧必须成对出现。")
    if "speech" not in spec:
        raise ValueError("speech 必须存在，静默镜使用 null。")

    if not spoken:
        if caption or speech is not None or spec.get(start_field) is not None or spec.get(end_field) is not None:
            raise ValueError("空对白的镜头必须使用空字幕和空区间。")
        return SILENT_TEXT, SILENT_TEXT, frames, frames, True

    if not caption or not isinstance(speech, dict):
        raise ValueError("有对白的镜头须同时提供字幕和 speech 区间。")
    voice_frames = parse_range(speech)
    caption_frames = FrameRange(spec[start_field], spec[end_field]) if start_field in spec else voice_frames
    if not frames.contains(voice_frames) or not frames.contains(caption_frames):
        raise ValueError("对白与字幕区间必须位于镜头内。")
    if "duration_frames" in speech:
        _int(speech["duration_frames"], "speech.duration_frames", voice_frames.length, voice_frames.length)
    if "lead_frames" in speech:
        lead = voice_frames.start - frames.start
        _int(speech["lead_frames"], "speech.lead_frames", lead, lead)
    if "tail_frames" in speech:
        _int(speech["tail_frames"], "speech.tail_frames", 0, frames.end - voice_frames.end)
    if "chars" in speech:
        _int(speech["chars"], "speech.chars", 1, MAX_CAPTION_CHARS)
    if "rate_chars_per_second" in speech:
        rate = speech["rate_chars_per_second"]
        if type(rate) not in (float, int) or rate <= 0:
            raise ValueError("speech.rate_chars_per_second 必须是正数。")
    if "mode" in speech:
        _line(speech, "mode", 40)
    return spoken, caption, voice_frames, caption_frames, False


def _map_shot(spec: dict, character_id: str, expected_start: int) -> dict:
    identity = _draft_shot_id(spec.get("shot_id"))
    frames = parse_range(spec)
    if frames.start != expected_start:
        raise ValueError(f"{identity} 必须从帧 {expected_start} 开始连续硬切。")
    _int(frames.length, f"{identity} 帧长（3–8 秒）", 3 * FPS, 8 * FPS)
    _int(spec.get("duration_frames"), f"{identity} duration_frames", frames.length, frames.length)
    if "muse_source_seconds" in spec:
        _int(spec["muse_source_seconds"], "muse_source_seconds", (frames.length + FPS - 1) // FPS, 60)
    spoken, caption, voice_frames, caption_frames, silent = _voice(spec, frames)
    shot = {
        "id": identity, **_range_fields(frames), "target_frames": frames.length,
        "character_ids": [character_id], "is_silent": silent,
        "image_prompt": _line(spec, "chatgpt_first_frame_prompt", 16_000),
        "video_prompt": _line(spec, "muse_video_prompt", 16_000),
        "dialogue": {**_range_fields(voice_frames), "character_id": character_id, "spoken_text": spoken},
        "subtitle": {**_range_fields(caption_frames), "text": caption},
        "active_version": "v1",
        "versions": {"v1": {"audio_path": f"{MOCK_AUDIO}/voice-{identity}.wav",
                             "review_status": "pending", "review_note": ""}},
    }
    for field, limit in (("scene", 512), ("visual", 2000), ("continuity", 2000)):
        shot[field] = _line(spec, field, limit)
    for field, limit in (("shot_size", 120), ("camera_move", 512), ("lighting", 512), ("graphics_post", 2000)):
        if field in spec:
            shot[field] = _line(spec, field, limit)
    if "director_refs" in spec:
        refs = spec["director_refs"]
        if not isinstance(refs, list) or not 1 <= len(refs) <= 64:
            raise ValueError("director_refs 必须是非空文本数组。")
        shot["director_refs"] = [_line({"ref": ref}, "ref", 120) for ref in refs]
    return shot


def _map_episode(source: dict, identity: str) -> dict:
    draft = object_field(source, "draft")
    bible = object_field(source, "character_bible")
    original_id = episode_id(draft.get("episode_id"))
    _int(draft.get("fps"), "fps", FPS, FPS)
    for field, expected in (("width", WIDTH), ("height", HEIGHT), ("schema_version", 1)):
        if field in draft:
            _int(draft[field], field, expected, expected)
    if "aspect_ratio" in draft and draft["aspect_ratio"] != "16:9":
        raise ValueError("草案 aspect_ratio 必须为 16:9。")
    character = _character(draft, bible)
    entries = draft.get("shots")
    if not isinstance(entries, list) or not 1 <= len(entries) <= MAX_SHOTS:
        raise ValueError(f"草案必须含 1 至 {MAX_SHOTS} 个镜头。")
    shots, known, cursor = [], {}, 0
    for spec in entries:
        if not isinstance(spec, dict):
            raise ValueError("每个镜头必须是 JSON 对象。")
        shot = _map_shot(spec, character["id"], cursor)
        shot_identity = shot["id"]
        if shot_identity in known:
            raise ValueError(f"重复镜头 ID：{shot_identity}。")
        known[shot_identity] = shot
        shots.append(shot)
        cursor = shot["end_frame"]
    _int(draft.get("duration_frames"), "duration_frames", cursor, cursor)

    metadata = {"title": _line(draft, "title", 160)}
    for field, limit in (("track", 60), ("style", 512), ("golden_hook", 2000),
                         ("midpoint_reversal", 2000), ("cliffhanger", 2000)):
        if field in draft:
            metadata[field] = _line(draft, field, limit)
    if "track" in bible and "track" in metadata and bible["track"] != metadata["track"]:
        raise ValueError("草案 track 与父级 character_bible.json 不一致。")
    for field in ("golden_hook_shot", "midpoint_reversal_shot", "cliffhanger_shot"):
        if field in draft:
            if _draft_shot_id(draft[field]) not in known:
                raise ValueError(f"{field} 必须指向分集中的镜头。")
            metadata[field] = draft[field]
    if "golden_hook_frame" in draft:
        hook = known.get(_draft_shot_id(draft["golden_hook_shot"])) if "golden_hook_shot" in draft else None
        start, end = (hook["start_frame"], hook["end_frame"]) if hook else (0, cursor)
        metadata["golden_hook_frame"] = _int(draft["golden_hook_frame"], "golden_hook_frame", start, end - 1)

    return {
        "schema_version": 2, "episode_id": identity, "source_episode_id": original_id, **metadata,
        "canvas": {"width": WIDTH, "height": HEIGHT, "fps": FPS},
        "duration_frames": cursor, "characters": [character], "shots": shots,
        "bgm": {**_range_fields(FrameRange(0, cursor)), "audio_path": f"{MOCK_AUDIO}/bgm.wav", "gain": 0.20},
        "source": source,
    }


@lru_cache(maxsize=32)
def _pulse(samples: int) -> bytes:
    # A spaced chime is only a pacing reference for the dialogue window.
    tone_samples = min(samples, SAMPLE_RATE // 12)
    tone = array("h", (
        round(2400 * math.sin(2 * math.pi * 660 * index / SAMPLE_RATE)
              * math.sin(math.pi * index / max(1, tone_samples - 1)) ** 2)
        for index in range(tone_samples)
    ))
    return tone.tobytes() + bytes(2 * (samples - tone_samples))


def write_mock_wav(path: Path, frames: int, *, silent: bool) -> None:
    samples = frames * SAMPLES_PER_FRAME
    block_samples = SAMPLE_RATE // 4
    count, tail = divmod(samples, block_samples)
    block = bytes(2 * block_samples) if silent else _pulse(block_samples)
    with data_path(path).open("xb") as file, wave.open(file, "wb") as audio:
        audio.setparams((1, 2, SAMPLE_RATE, samples, "NONE", "not compressed"))
        for _ in range(count):
            audio.writeframesraw(block)
        if tail:
            audio.writeframesraw(bytes(2 * tail) if silent else _pulse(tail))
    data_path(path, kind="file")


def _manifest_bytes(document: dict) -> bytes:
    raw = (json.dumps(document, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")
    if len(raw) > MAX_MANIFEST_BYTES:
        raise ValueError("生成的 episode.json 过大。")
    return raw


def import_draft(layout: DataLayout, draft_json: Path, episode_identity: str) -> Path:
    """Map a seasonal draft and its fixed ancestor bible into a fresh schema-2 episode."""
    identity = episode_id(episode_identity)
    draft_path = data_path(Path(draft_json), kind="file")
    if draft_path.name.casefold() != "episode_draft.json" or draft_path.parent.parent.name.casefold() != "episodes":
        raise ValueError("草案路径须符合 <赛季或赛道>/episodes/<源分集>/episode_draft.json。")
    bible_path = data_path(draft_path.parents[2] / "character_bible.json", kind="file")
    draft, draft_bytes = _read_json(draft_path, MAX_DRAFT_BYTES)
    if episode_id(draft.get("episode_id")) != draft_path.parent.name:
        raise ValueError("草案 episode_id 必须与源分集目录同名。")
    bible, bible_bytes = _read_json(bible_path, MAX_BIBLE_BYTES)
    source = {
        "format": SOURCE_FORMAT,
        "draft_path": draft_path.as_posix(), "draft_sha256": hashlib.sha256(draft_bytes).hexdigest(),
        "character_bible_path": bible_path.as_posix(),
        "character_bible_sha256": hashlib.sha256(bible_bytes).hexdigest(),
        "draft": draft, "character_bible": bible,
    }
    document = _map_episode(source, identity)
    manifest = layout.at(EPISODES, identity, "episode.json")
    raw = _manifest_bytes(document)
    _, parsed = _parse_episode(manifest, raw)

    layout.at(EPISODES).mkdir(parents=True, exist_ok=True)
    with new_directory(data_path(manifest.parent)):
        data_path(manifest.parent / MOCK_AUDIO).mkdir()
        for spec, shot in zip(document["shots"], parsed.shots, strict=True):
            write_mock_wav(shot.dialogue.path, shot.dialogue.frames.length, silent=spec["is_silent"])
        write_mock_wav(parsed.bgm.path, parsed.bgm.frames.length, silent=True)
        atomic_write(manifest, raw)
        read_episode(manifest)
    return manifest


def load_imported_draft(layout: DataLayout, episode_identity: str) -> tuple[dict, Episode]:
    """Read the saved source snapshot without reopening any provenance or version path."""
    identity = episode_id(episode_identity)
    path = layout.at(EPISODES, identity, "episode.json", kind="file")
    saved, raw = _read_json(path, MAX_MANIFEST_BYTES, max_depth=32, max_nodes=100_000)
    source = object_field(saved, "source")
    if source.get("format") != SOURCE_FORMAT:
        raise ValueError("render-animatic 需要 import-draft 生成的分集。")
    for key in ("draft_sha256", "character_bible_sha256"):
        if not isinstance(source.get(key), str) or not re.fullmatch(r"[0-9a-f]{64}", source[key]):
            raise ValueError(f"{key} 缺失或格式不正确。")
    expected = _map_episode(source, identity)
    shots = saved.get("shots")
    episode_fields = ("schema_version", "episode_id", "duration_frames", "canvas", "characters")
    shot_fields = ("id", "start_frame", "end_frame", "target_frames", "is_silent", "dialogue", "subtitle")
    if (any(saved.get(field) != expected[field] for field in episode_fields)
            or not isinstance(shots, list) or len(shots) != len(expected["shots"])
            or any(not isinstance(actual, dict) or any(actual.get(field) != spec[field] for field in shot_fields)
                   for actual, spec in zip(shots, expected["shots"], strict=True))):
        raise ValueError("分集帧位、角色或字幕与导入快照不一致。请用新 ID 导入修订后的草案。")

    _, parsed = _parse_episode(path, _manifest_bytes(expected))
    return expected, replace(parsed, manifest_sha256=hashlib.sha256(raw).hexdigest())
