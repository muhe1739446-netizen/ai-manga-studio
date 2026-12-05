import json

import pytest

from src.ai_manga_studio import draft_bundle
from src.ai_manga_studio.draft_bundle import CONTENT, MARKER, META, clean, draft_name, install, verify_bundle, write_bundle
from src.ai_manga_studio.jianying import build_content, verify_content
from src.ai_manga_studio.paths import EXPORTS, IsolationError


RUN = "102938abcdef"


@pytest.fixture
def preview(layout, sample_episode):
    path = layout.at(EXPORTS, draft_name(RUN))
    write_bundle(sample_episode, path, lambda cover: cover.write_bytes(b"\xff\xd8\xff\xd9"))
    return path


@pytest.fixture
def draft_root(tmp_path):
    root = tmp_path / "JianyingPro Drafts"
    existing = root / "既有草稿"
    existing.mkdir(parents=True)
    (existing / META).write_bytes(b"existing draft meta")
    (existing / CONTENT).write_bytes(b"existing draft content")
    (root / "root_meta_info.json").write_bytes(b"existing index")
    return root


def test_install_fresh_identity_and_cleanup_only_own_draft(sample_episode, preview, draft_root):
    protected = [*draft_root.glob("*/*.json"), draft_root / "root_meta_info.json"]
    snapshot = {path: (path.read_bytes(), path.stat().st_mtime_ns) for path in protected}
    new = install(sample_episode, preview, draft_root, RUN)
    assert new.name == draft_name(RUN) and (new / MARKER).is_file()
    assert verify_bundle(sample_episode, new) == 27_200_000
    assert json.loads((new / META).read_bytes())["draft_id"] != json.loads((preview / META).read_bytes())["draft_id"]
    with pytest.raises(FileExistsError):
        install(sample_episode, preview, draft_root, RUN)
    # Mimic a client save that rewrites its content in the test copy.
    (new / CONTENT).write_bytes(b"client-written content")
    assert clean(draft_root, RUN) and not clean(draft_root, RUN)
    assert not new.exists()
    assert snapshot == {path: (path.read_bytes(), path.stat().st_mtime_ns) for path in protected}


def test_install_cannot_write_inside_existing_draft(sample_episode, preview, draft_root):
    with pytest.raises(IsolationError, match="已有草稿"):
        install(sample_episode, preview, draft_root / "既有草稿", RUN)


def test_cleanup_refuses_directory_without_valid_marker(draft_root):
    path = draft_root / draft_name(RUN)
    path.mkdir()
    (path / CONTENT).write_bytes(b"other content")
    with pytest.raises(IsolationError, match="缺少"):
        clean(draft_root, RUN)
    (path / MARKER).write_text(json.dumps({"owner": "ai-manga-studio/phase1", "directory": draft_root.as_posix()}))
    with pytest.raises(IsolationError, match="不匹配"):
        clean(draft_root, RUN)
    (path / MARKER).write_text("[]")
    with pytest.raises(IsolationError, match="不匹配"):
        clean(draft_root, RUN)
    assert (path / CONTENT).read_bytes() == b"other content"


def test_install_rolls_back_new_folder_when_copy_fails(sample_episode, preview, draft_root, monkeypatch):
    def failed_copy(*args, **kwargs):
        raise OSError("failed cover copy")

    monkeypatch.setattr(draft_bundle.shutil, "copyfile", failed_copy)
    with pytest.raises(OSError, match="failed cover copy"):
        install(sample_episode, preview, draft_root, RUN)
    assert not (draft_root / draft_name(RUN)).exists()
    assert (draft_root / "root_meta_info.json").read_bytes() == b"existing index"


@pytest.mark.parametrize("invalid", ["duplicate", "orphan", "dangling", "time", "merged_audio", "subtitle"])
def test_draft_validator_rejects_bad_timeline(sample_episode, invalid):
    draft = build_content(sample_episode, "timeline-id", 0)
    first_video = draft["tracks"][0]["segments"][0]
    match invalid:
        case "duplicate": draft["tracks"][1]["id"] = draft["tracks"][2]["id"]
        case "orphan": draft["materials"]["speeds"].append({"id": "orphan", "type": "speed"})
        case "dangling": first_video["extra_material_refs"] = ["missing"]
        case "time": first_video["target_timerange"]["duration"] -= 1
        case "merged_audio": draft["tracks"].pop(2)
        case "subtitle": draft["materials"]["texts"][0]["content"] = '{"text":"changed"}'
    with pytest.raises(ValueError):
        verify_content(draft, sample_episode)
