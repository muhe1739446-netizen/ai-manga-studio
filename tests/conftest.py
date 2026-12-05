import wave
from pathlib import Path
from uuid import uuid4

import pytest
from PIL import Image

from src.ai_manga_studio import browser_runner
from src.ai_manga_studio.characters import REFERENCE_ROLES
from src.ai_manga_studio.fixtures import initialize_episode
from src.ai_manga_studio.media import MediaTools
from src.ai_manga_studio.paths import CHARACTERS, EPISODES, SCRATCH, DataLayout, IsolationError, json_text


def pytest_configure(config):
    layout = DataLayout()
    scratch = layout.at(SCRATCH)
    argument = config.option.basetemp
    candidate = Path(argument) if argument else scratch / f"pytest-{uuid4().hex[:12]}"
    try:
        if candidate == scratch or not candidate.is_absolute() or not candidate.is_relative_to(scratch):
            raise IsolationError("--basetemp 必须指定漫剧专用临时目录下的子目录。")
        layout.at(SCRATCH, *candidate.relative_to(scratch).parts)
        scratch.mkdir(parents=True, exist_ok=True)
    except (OSError, ValueError) as error:
        raise pytest.UsageError(str(error)) from error
    config.option.basetemp = str(candidate)


@pytest.fixture
def layout(tmp_path):
    project = DataLayout(tmp_path / "data")
    project.initialize()
    return project


@pytest.fixture
def sample_episode(layout):
    episode = initialize_episode(layout)
    for file in [episode.bgm.path, *[path for shot in episode.shots for path in (shot.path, shot.dialogue.path)]]:
        file.parent.mkdir(exist_ok=True)
        file.touch()
    return episode


@pytest.fixture
def synthetic_wav():
    def create(path, samples, *, rate=48_000):
        with wave.open(str(path), "wb") as wav:
            wav.setparams((1, 2, rate, 0, "NONE", "not compressed"))
            wav.writeframes(b"\x38\x04" * samples)
        return path

    return create


@pytest.fixture
def isolated_browser_lock(layout, monkeypatch):
    monkeypatch.setattr(browser_runner, "_GLOBAL_LAYOUT", layout)


@pytest.fixture
def character_draft(layout):
    path = layout.at(CHARACTERS, "lan", "character.json")
    path.parent.mkdir()
    references = {}
    for role, suffix, size in zip(REFERENCE_ROLES, ("png", "jpg", "webp", "jpeg", "png"),
                                 ((640, 512), (512, 640), (640, 640), (512, 800), (800, 512)), strict=True):
        filename = f"{role}.{suffix}"
        with Image.new("RGB", size, "navy") as image:
            image.save(path.parent / filename)
        references[role] = filename
    document = {"schema_version": 1, "character_id": "lan", "name": "小岚", "outfit": "蓝色外套", "references": references}
    path.write_text(json_text(document), encoding="utf-8")
    return path


@pytest.fixture
def production_episode(layout, synthetic_wav):
    manifest = layout.at(EPISODES, "phase2a-test", "episode.json")
    manifest.parent.mkdir()
    tools = MediaTools.detect(manifest.parent)
    source = manifest.parent / "source.mp4"
    tools.encode("-f", "lavfi", "-i", "color=blue:s=160x90:r=15:d=0.3", "-c:v", "libx264", "-threads:v", "1",
                 str(source), cwd=manifest.parent)
    tools.encode("-f", "lavfi", "-i", "color=red:s=160x90", "-frames:v", "1", "-update", "1",
                 str(manifest.parent / "still.jpg"), cwd=manifest.parent)
    for name, samples in (("v1.wav", 6400), ("v2.wav", 12_801), ("bgm.wav", 3200)):
        synthetic_wav(manifest.parent / name, samples)
    shots = []
    for number, start, line in ((1, 0, "先看这里。"), (2, 10, "灯亮了。")):
        bounds = {"start_frame": start + 2, "end_frame": start + 6}
        shots.append({
            "id": f"shot-{number}", "start_frame": start, "end_frame": start + 10,
            "active_version": "v1", "versions": {
                "v1": {"video_path": "source.mp4", "first_frame_path": "still.jpg", "audio_path": "v1.wav"},
                "v2": {"first_frame_path": "still.jpg", "audio_path": "v2.wav"},
                "v3": {"video_path": "waiting.mp4", "audio_path": "waiting.wav"},
            },
            "dialogue": {**bounds, "character_id": "lan", "spoken_text": line},
            "subtitle": {**bounds, "text": line},
        })
    document = {
        "schema_version": 2, "episode_id": "phase2a-test", "duration_frames": 20,
        "canvas": {"width": 1920, "height": 1080, "fps": 30},
        "characters": [{"id": "lan", "name": "小岚"}], "shots": shots,
        "bgm": {"start_frame": 0, "end_frame": 20, "audio_path": "bgm.wav", "gain": 0.20},
    }
    manifest.write_text(json_text(document), encoding="utf-8")
    return manifest, tools
