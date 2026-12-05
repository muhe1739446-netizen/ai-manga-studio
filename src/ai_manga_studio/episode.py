import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath

from .paths import atomic_write, data_lock, data_path, json_text, require_inside


FPS = 30
WIDTH, HEIGHT = 1920, 1080
MICROSECONDS = 1_000_000
MILLISECONDS = 1_000
SAMPLE_RATE = 48_000
SAMPLES_PER_FRAME = SAMPLE_RATE // FPS
REVIEW_STATES = ("pending", "approved", "rework")
REVIEW_NOTE_LIMIT = 1000
IMAGE_MIME_TYPES = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png", ".webp": "image/webp"}


def frame_boundary(frame: int, units_per_second: int) -> int:
    return (frame * units_per_second + FPS // 2) // FPS


@dataclass(frozen=True)
class FrameRange:
    start: int
    end: int

    def __post_init__(self):
        if type(self.start) is not int or type(self.end) is not int or not 0 <= self.start < self.end:
            raise ValueError("帧区间必须是有效的非负整数 [start_frame, end_frame)。")

    @property
    def length(self) -> int:
        return self.end - self.start

    def timerange_us(self) -> dict:
        start_us = frame_boundary(self.start, MICROSECONDS)
        end_us = frame_boundary(self.end, MICROSECONDS)
        return {"start": start_us, "duration": end_us - start_us}

    def contains(self, segment: "FrameRange") -> bool:
        return self.start <= segment.start and segment.end <= self.end


@dataclass(frozen=True)
class Dialogue:
    character_id: str
    path: Path
    frames: FrameRange
    spoken_text: str


@dataclass(frozen=True)
class Subtitle:
    frames: FrameRange
    text: str


@dataclass(frozen=True)
class ShotVersion:
    video_path: Path | None
    first_frame_path: Path | None
    audio_path: Path
    review_status: str
    review_note: str


@dataclass(frozen=True)
class Shot:
    id: str
    path: Path | None
    frames: FrameRange
    dialogue: Dialogue
    subtitle: Subtitle
    active_version: str
    versions: dict[str, ShotVersion]

    @property
    def version(self) -> ShotVersion:
        return self.versions[self.active_version]


@dataclass(frozen=True)
class Music:
    path: Path
    frames: FrameRange
    gain: float


@dataclass(frozen=True)
class Episode:
    id: str
    manifest_sha256: str
    shots: tuple[Shot, ...]
    bgm: Music
    schema_version: int

    @property
    def duration_frames(self) -> int:
        return self.shots[-1].frames.end

    @property
    def duration_us(self) -> int:
        return frame_boundary(self.duration_frames, MICROSECONDS)


def episode_id(value: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,59}", value):
        raise ValueError("分集 ID 必须由小写英文字母、数字和连字符组成。")
    return value


def shot_id(value: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,59}", value):
        raise ValueError("镜头 ID 必须由小写英文字母、数字和连字符组成。")
    return value


def version_id(value: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"v[1-9][0-9]{0,2}", value):
        raise ValueError("镜头版本须为 v1 至 v999。")
    return value


def object_field(parent: dict, key: str) -> dict:
    if not isinstance(parent.get(key), dict):
        raise ValueError(f"{key} 必须是 JSON 对象。")
    return parent[key]


def text_field(parent: dict, key: str) -> str:
    value = parent.get(key)
    if not isinstance(value, str) or not value.strip() or any(char in value for char in '\r\n\0'):
        raise ValueError(f"{key} 必须是非空单行文字。")
    value.encode("utf-8")
    return value


def parse_range(value: dict) -> FrameRange:
    return FrameRange(value.get("start_frame"), value.get("end_frame"))


def media_path(directory: Path, value: str, *extensions: str) -> Path:
    relative = PureWindowsPath(value)
    if relative.anchor or relative.suffix.lower() not in extensions:
        allowed = "、".join(extensions)
        raise ValueError(f"素材必须是分集内的 {allowed} 相对路径：{value}")
    path = directory.joinpath(*relative.parts)
    require_inside(PureWindowsPath(path), PureWindowsPath(directory))
    return data_path(path)


def review_fields(status: str, note: str) -> tuple[str, str]:
    if status not in REVIEW_STATES:
        raise ValueError("审片状态须为 pending、approved 或 rework。")
    if not isinstance(note, str) or len(note) > REVIEW_NOTE_LIMIT or "\0" in note:
        raise ValueError(f"审片备注须为 {REVIEW_NOTE_LIMIT} 字以内的文字。")
    note.encode("utf-8")
    if status == "rework" and not note.strip():
        raise ValueError("标红返工时请填写修改意见。")
    return status, note.strip()


def _legacy_version(spec: dict) -> dict:
    return {
        "video_path": spec.get("video_path"),
        "first_frame_path": spec.get("first_frame_path"),
        "audio_path": object_field(spec, "dialogue").get("audio_path"),
    }


def _read_versions(directory: Path, spec: dict, *, legacy: bool) -> tuple[str, dict[str, ShotVersion]]:
    active = version_id(spec.get("active_version", "v1"))
    entries = object_field(spec, "versions") if "versions" in spec else {"v1": _legacy_version(spec)}
    if active not in entries:
        raise ValueError(f"镜头缺少当前版本 {active}。")
    versions = {}
    for key, entry in entries.items():
        version_id(key)
        if not isinstance(entry, dict):
            raise ValueError(f"镜头版本 {key} 必须是 JSON 对象。")
        video = media_path(directory, text_field(entry, "video_path"), ".mp4") if entry.get("video_path") else None
        first_frame = (media_path(directory, text_field(entry, "first_frame_path"), *IMAGE_MIME_TYPES)
                       if entry.get("first_frame_path") else None)
        if legacy and not (video or first_frame):
            raise ValueError(f"镜头版本 {key} 需要声明视频或首帧路径。")
        current = spec if active == key else {}
        status, note = review_fields(entry.get("review_status", current.get("review_status", "pending")),
                                     entry.get("review_note", current.get("review_note", "")))
        audio = media_path(directory, text_field(entry, "audio_path"), ".wav")
        versions[key] = ShotVersion(video, first_frame, audio, status, note)
    return active, versions


def _parse_episode(path: Path, raw: bytes) -> tuple[dict, Episode]:
    document = json.loads(raw)
    if not isinstance(document, dict) or type(document.get("schema_version")) is not int or document["schema_version"] not in (1, 2):
        raise ValueError("episode.json 的 schema_version 须为 1 或 2。")
    legacy = document["schema_version"] == 1
    identity = episode_id(document.get("episode_id"))
    if identity != path.parent.name:
        raise ValueError("episode_id 必须与分集目录同名。")
    canvas = object_field(document, "canvas")
    expected = {"width": WIDTH, "height": HEIGHT, "fps": FPS}
    if canvas != expected or any(type(value) is not int for value in canvas.values()):
        raise ValueError("画布固定为 1920×1080 @ 30 fps。")
    characters = document.get("characters")
    if not isinstance(characters, list) or not characters or (legacy and len(characters) != 1):
        raise ValueError("分集须有角色，格式 1 仅支持一个角色。")
    character_ids = set()
    for character in characters:
        if not isinstance(character, dict):
            raise ValueError("每个角色必须是 JSON 对象。")
        identifier = text_field(character, "id")
        text_field(character, "name")
        if identifier in character_ids:
            raise ValueError("角色 ID 必须唯一。")
        character_ids.add(identifier)

    shots = []
    shot_specs = document.get("shots")
    if not isinstance(shot_specs, list) or not shot_specs or (legacy and len(shot_specs) != 5):
        raise ValueError("分集须有镜头，格式 1 需要恰好五个镜头。")
    for spec in shot_specs:
        if not isinstance(spec, dict):
            raise ValueError("每个镜头必须是 JSON 对象。")
        frames = parse_range(spec)
        if "target_frames" in spec and (type(spec["target_frames"]) is not int or spec["target_frames"] != frames.length):
            raise ValueError("target_frames 必须等于镜头帧长。")
        if frames.start != (shots[-1].frames.end if shots else 0):
            raise ValueError("视频镜头必须从帧 0 连续硬切。")
        voice = object_field(spec, "dialogue")
        caption = object_field(spec, "subtitle")
        voice_frames, caption_frames = parse_range(voice), parse_range(caption)
        if not frames.contains(voice_frames) or not frames.contains(caption_frames):
            raise ValueError("对白和字幕必须完整位于所属镜头内。")
        character = text_field(voice, "character_id")
        if character not in character_ids:
            raise ValueError("对白必须引用分集角色。")
        active, versions = _read_versions(path.parent, spec, legacy=legacy)
        selected = versions[active]
        if legacy and selected.video_path is None:
            raise ValueError("格式 1 需要视频素材。")
        shots.append(Shot(
            text_field(spec, "id") if legacy else shot_id(spec.get("id")), selected.video_path, frames,
            Dialogue(character, selected.audio_path, voice_frames, text_field(voice, "spoken_text")),
            Subtitle(caption_frames, text_field(caption, "text")), active, versions,
        ))
    if len({shot.id for shot in shots}) != len(shots):
        raise ValueError("镜头 ID 必须唯一。")
    total = shots[-1].frames.end
    if "duration_frames" in document and (
        type(document["duration_frames"]) is not int or document["duration_frames"] != total
    ):
        raise ValueError("duration_frames 必须等于最后一个镜头的结束帧。")
    if legacy:
        assets = [asset for shot in shots for asset in (shot.path, shot.dialogue.path)]
        if len(set(assets)) != len(assets):
            raise ValueError("格式 1 的视频和对白文件路径必须分别唯一。")
        if not 25 * FPS <= total <= 30 * FPS:
            raise ValueError("格式 1 的分集总长必须在 25 到 30 秒内。")
    music = object_field(document, "bgm")
    music_frames = parse_range(music)
    gain = music.get("gain")
    if music_frames != FrameRange(0, total):
        raise ValueError("BGM 必须覆盖全片。")
    if type(gain) not in (float, int) or not 0 < gain < 1:
        raise ValueError("BGM gain 必须大于 0 且小于 1。")
    bgm_path = media_path(path.parent, text_field(music, "audio_path"), ".wav")
    if any(bgm_path == version.audio_path for shot in shots for version in shot.versions.values()):
        raise ValueError("BGM 必须使用独立音频文件。")
    episode = Episode(identity, hashlib.sha256(raw).hexdigest(), tuple(shots),
                      Music(bgm_path, music_frames, gain), document["schema_version"])
    return document, episode


def load_episode(path: Path) -> tuple[dict, Episode]:
    return _parse_episode(path, data_path(path, kind="file").read_bytes())


def read_episode(path: Path) -> Episode:
    return load_episode(path)[1]


class EpisodeConflict(ValueError):
    pass


def check_revision(expected: str, current: str) -> None:
    if expected != current:
        raise EpisodeConflict("分集已更新，请刷新审片台或重新执行命令。")


def write_episode(path: Path, document: dict, revision: str) -> Episode:
    with data_lock(path.with_name(".episode.lock")):
        return write_episode_locked(path, document, revision)


def write_episode_locked(path: Path, document: dict, revision: str) -> Episode:
    """Publish a validated revision while the caller holds the episode lock."""
    raw = json_text(document).encode("utf-8")
    _, episode = _parse_episode(path, raw)
    current = data_path(path, kind="file")
    check_revision(revision, hashlib.sha256(current.read_bytes()).hexdigest())
    atomic_write(current, raw)
    return episode


def promote_episode(document: dict, episode: Episode) -> None:
    document["schema_version"] = 2
    document["duration_frames"] = episode.duration_frames
    for spec, shot in zip(document["shots"], episode.shots, strict=True):
        if "versions" not in spec:
            spec["versions"] = {"v1": {key: value for key, value in _legacy_version(spec).items() if value is not None}}
        spec.pop("video_path", None)
        spec.pop("first_frame_path", None)
        spec["dialogue"].pop("audio_path", None)
        spec["active_version"] = shot.active_version
        set_shot_review(spec, shot.version.review_status, shot.version.review_note)


def activate_version(spec: dict, version: str) -> None:
    spec["active_version"] = version
    entry = spec["versions"][version]
    set_shot_review(spec, entry.get("review_status", "pending"), entry.get("review_note", ""))


def set_shot_review(spec: dict, status: str, note: str) -> None:
    status, note = review_fields(status, note)
    review = {"review_status": status, "review_note": note}
    spec.update(review)
    spec["versions"][spec["active_version"]].update(review)


def _write_range(spec: dict, frames: FrameRange) -> None:
    spec.update(start_frame=frames.start, end_frame=frames.end)


def retime_episode(document: dict, episode: Episode, lengths: dict[str, int], *,
                   pre_roll: int | None = None, post_roll: int | None = None) -> None:
    cursor = 0
    for spec, shot in zip(document["shots"], episode.shots, strict=True):
        if shot.id in lengths:
            before = shot.dialogue.frames.start - shot.frames.start if pre_roll is None else pre_roll
            after = shot.frames.end - shot.dialogue.frames.end if post_roll is None else post_roll
            voice = FrameRange(cursor + before, cursor + before + lengths[shot.id])
            caption = voice
            end = voice.end + after
        else:
            shift = cursor - shot.frames.start
            voice = FrameRange(shot.dialogue.frames.start + shift, shot.dialogue.frames.end + shift)
            caption = FrameRange(shot.subtitle.frames.start + shift, shot.subtitle.frames.end + shift)
            end = shot.frames.end + shift
        _write_range(spec, FrameRange(cursor, end))
        if "target_frames" in spec:
            spec["target_frames"] = end - cursor
        _write_range(spec["dialogue"], voice)
        _write_range(spec["subtitle"], caption)
        cursor = end
    _write_range(document["bgm"], FrameRange(0, cursor))
    document["duration_frames"] = cursor


def srt_time(frame: int) -> str:
    seconds, ms = divmod(frame_boundary(frame, MILLISECONDS), 1000)
    minutes, sec = divmod(seconds, 60)
    hours, minute = divmod(minutes, 60)
    return f"{hours:02}:{minute:02}:{sec:02},{ms:03}"


def render_srt(episode: Episode) -> str:
    cues = []
    for number, shot in enumerate(episode.shots, 1):
        subtitle = shot.subtitle
        start, end = srt_time(subtitle.frames.start), srt_time(subtitle.frames.end)
        cues.append(f"{number}\n{start} --> {end}\n{subtitle.text}\n")
    return "\n".join(cues)
