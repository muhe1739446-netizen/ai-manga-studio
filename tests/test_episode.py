import json

import pytest

from src.ai_manga_studio.episode import MICROSECONDS, MILLISECONDS, FrameRange, frame_boundary, read_episode, render_srt
from src.ai_manga_studio.fixtures import FIXTURE_EPISODE, fixed_document, initialize_episode
from src.ai_manga_studio.paths import EPISODES, json_text


def test_frames_convert_each_boundary_without_drift():
    assert [frame_boundary(i, MICROSECONDS) for i in range(4)] == [0, 33333, 66667, 100000]
    assert [frame_boundary(i, MILLISECONDS) for i in range(4)] == [0, 33, 67, 100]
    for frame in range(900):
        us = frame_boundary(frame, MICROSECONDS)
        interval = FrameRange(frame, frame + 1).timerange_us()
        assert (us + 500) // 1000 == frame_boundary(frame, MILLISECONDS)
        assert interval["start"] + interval["duration"] == frame_boundary(frame + 1, MICROSECONDS)


def test_fixed_spec_and_chinese_srt(sample_episode):
    assert sample_episode.duration_frames == 816
    assert [shot.frames.start for shot in sample_episode.shots] == [0, 144, 303, 465, 615]
    assert len({shot.dialogue.frames.length for shot in sample_episode.shots}) == 5
    cues = render_srt(sample_episode).strip().split("\n\n")
    assert len(cues) == 5
    assert cues[0].splitlines() == ["1", "00:00:00,400 --> 00:00:03,533", "车站亮灯了。"]
    assert cues[1].splitlines()[1] == "00:00:05,400 --> 00:00:08,967"


@pytest.mark.parametrize("invalid", ["cut_gap", "bool_frame", "wrong_character", "subtitle_overlap", "remote_path",
                                   "parent_path", "bad_fps", "short_bgm", "duplicate_media"])
def test_reject_invalid_manifest(layout, invalid):
    initialize_episode(layout)
    path = layout.at(EPISODES, FIXTURE_EPISODE, "episode.json")
    document = fixed_document()
    shots = document["shots"]
    match invalid:
        case "cut_gap": shots[1]["start_frame"] += 1
        case "bool_frame": shots[0]["start_frame"] = False
        case "wrong_character": shots[0]["dialogue"]["character_id"] = "other"
        case "subtitle_overlap": shots[0]["subtitle"]["end_frame"] += 100
        case "remote_path": shots[0]["video_path"] = r"<AGENT_RUNTIME_DIR>\blocked.mp4"
        case "parent_path": shots[0]["video_path"] = "../other.mp4"
        case "bad_fps": document["canvas"]["fps"] = 29
        case "short_bgm": document["bgm"]["end_frame"] -= 1
        case "duplicate_media": shots[1]["video_path"] = shots[0]["video_path"]
    path.write_text(json_text(document), encoding="utf-8")
    with pytest.raises(ValueError):
        read_episode(path)


def test_initialize_keeps_existing_manifest(layout):
    initialize_episode(layout)
    path = layout.at(EPISODES, FIXTURE_EPISODE, "episode.json")
    document = json.loads(path.read_bytes())
    document["shots"][0]["subtitle"]["text"] = "已修改。"
    path.write_text(json_text(document), encoding="utf-8")
    assert initialize_episode(layout).shots[0].subtitle.text == "已修改。"
