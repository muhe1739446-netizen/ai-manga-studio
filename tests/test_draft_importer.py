import copy
import hashlib
import json
import os
import stat
import wave
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image, ImageChops

import phase2c
from src.ai_manga_studio import draft_importer
from src.ai_manga_studio.animatic import render_animatic, verify_animatic
from src.ai_manga_studio.draft_bundle import verify_bundle
from src.ai_manga_studio.draft_importer import (
    MAX_DRAFT_BYTES, SILENT_TEXT, import_draft, load_imported_draft,
)
from src.ai_manga_studio.episode import FPS, SAMPLE_RATE, SAMPLES_PER_FRAME, read_episode
from src.ai_manga_studio.media import MediaTools, local_input
from src.ai_manga_studio.paths import EPISODES, EXPORTS, IsolationError, data_path, json_text


def _write_json(path, document):
    data_path(path).write_text(json_text(document), encoding="utf-8", newline="\n")


def _read_json(path):
    return json.loads(data_path(path, kind="file").read_text(encoding="utf-8"))


@pytest.fixture
def source(layout):
    season = data_path(layout.root / "测试赛道")
    draft_path = data_path(season / "episodes/ep-001/episode_draft.json")
    data_path(draft_path.parent).mkdir(parents=True)
    bible_path = data_path(season / "character_bible.json")
    lock = "ivory hair clip, warm amber eyes, slate-navy maintenance jacket"
    bible = {
        "protagonist": {"name_zh": "岑昼", "name_en": "Cen Zhou"},
        "locked_appearance_en": lock, "locked_appearance_tokens_en": ["ivory hair clip", "warm amber eyes"],
        "reference_cards": {"front": "画面只保留一个主体。"},
    }
    draft = {
        "episode_id": "ep-001", "fps": 30, "aspect_ratio": "16:9", "title": "等潮",
        "duration_frames": 180, "golden_hook": "水沿线升起。", "midpoint_reversal": "闸灯变亮。",
        "cliffhanger": "白色线索横过门缝。", "shots": [
            {
                "shot_id": 1, "start_frame": 0, "end_frame": 90, "duration_frames": 90,
                "scene": "雨中港口", "visual": "贴舷时第一滴水沿渔线升起。", "continuity": "渔线向右。",
                "muse_source_seconds": 5, "chatgpt_first_frame_prompt": f"Macro of the line. {lock}.",
                "muse_video_prompt": f"Water rises against the frame. {lock}.",
                "spoken_text": "怎么往上走？", "subtitle_text": "水往上走？",
                "speech": {"start_frame": 4, "end_frame": 54, "duration_frames": 50, "lead_frames": 4,
                           "tail_frames": 9, "chars": 5, "rate_chars_per_second": 4.25, "mode": "dialogue"},
            },
            {
                "shot_id": 2, "start_frame": 90, "end_frame": 180, "duration_frames": 90,
                "scene": "电梯门口", "visual": "抬头见门缝的白线挪动。", "continuity": "白线亮在左侧。",
                "chatgpt_first_frame_prompt": f"Low side angle. {lock}.", "muse_video_prompt": f"Slow pan. {lock}.",
                "spoken_text": "", "subtitle_text": "", "speech": None, "graphics_post": "门牌在后期处理。",
            },
        ],
    }
    _write_json(bible_path, bible)
    _write_json(draft_path, draft)
    return draft_path, bible_path, draft, bible


def _modern(source, *, track="b"):
    draft_path, bible_path, draft, bible = source
    style = "Original dark Chinese cultivation anime with ink-wash mineral backgrounds and matte cel contours"
    draft.update(schema_version=1, width=1920, height=1080, character_id="cen-zhou", golden_hook_shot=1,
                 golden_hook_frame=20, midpoint_reversal_shot=1, cliffhanger_shot=2, track=track, style=style)
    bible.update(schema_version=1, track=track)
    bible["protagonist"].update(character_id="cen-zhou", name="岑昼", outfit="左袖红边的灰蓝夹克")
    draft["shots"][0].update(subtitle_start_frame=11, subtitle_end_frame=48, shot_size="特写",
                              camera_move="匀速推进", lighting="冷色窗光", director_refs=["CAM-01", "LGT-02"])
    draft["shots"][1].update(subtitle_start_frame=None, subtitle_end_frame=None, shot_size="全景",
                              camera_move="固定机位", lighting="门缝回光", director_refs=["CAM-02"])
    _write_json(draft_path, draft)
    _write_json(bible_path, bible)


def _wav_bytes(path, length):
    with data_path(path, kind="file").open("rb") as file, wave.open(file, "rb") as audio:
        assert (audio.getnchannels(), audio.getsampwidth(), audio.getframerate()) == (1, 2, SAMPLE_RATE)
        assert audio.getnframes() == length * SAMPLES_PER_FRAME
        return audio.readframes(audio.getnframes())


@pytest.mark.parametrize("source_format", ["season-one", "season-two", "season-three"])
def test_import_retains_drafts_and_maps_schema2_without_retiming(layout, source, source_format):
    path, bible_path, draft, bible = source
    if source_format != "season-one":
        _modern(source, track="b" if source_format == "season-two" else "d")
    manifest = import_draft(layout, path, "imported")
    doc = _read_json(manifest)
    episode = read_episode(manifest)
    assert episode.schema_version == 2 and episode.id == "imported"
    assert doc["source_episode_id"] == "ep-001"
    assert episode.duration_frames == 180
    assert doc["source"]["draft"] == draft
    assert doc["source"]["character_bible"] == bible
    assert doc["source"]["draft_sha256"] == hashlib.sha256(data_path(path, kind="file").read_bytes()).hexdigest()
    assert doc["source"]["character_bible_sha256"] == hashlib.sha256(data_path(bible_path, kind="file").read_bytes()).hexdigest()
    assert doc["characters"][0]["id"] == "cen-zhou"
    assert doc["characters"][0]["name"] == "岑昼"
    assert doc["characters"][0]["locked_appearance_en"] == bible["locked_appearance_en"]
    assert [shot.id for shot in episode.shots] == ["shot-001", "shot-002"]
    for mapped, original in zip(doc["shots"], draft["shots"], strict=True):
        assert mapped["image_prompt"] == original["chatgpt_first_frame_prompt"]
        assert mapped["video_prompt"] == original["muse_video_prompt"]
        assert mapped["visual"] == original["visual"] and mapped["continuity"] == original["continuity"]
    voice, silent = episode.shots
    assert (voice.dialogue.frames.start, voice.dialogue.frames.end) == (4, 54)
    if source_format == "season-one":
        assert voice.subtitle.frames == voice.dialogue.frames
    else:
        assert (voice.subtitle.frames.start, voice.subtitle.frames.end) == (11, 48)
        assert doc["shots"][0]["director_refs"] == ["CAM-01", "LGT-02"]
    assert doc["shots"][1]["is_silent"] is True
    assert silent.dialogue.spoken_text == silent.subtitle.text == SILENT_TEXT
    assert doc["source"]["draft"]["shots"][1]["spoken_text"] == ""
    assert any(_wav_bytes(voice.dialogue.path, 50))
    assert not any(_wav_bytes(silent.dialogue.path, 90))
    assert not any(_wav_bytes(episode.bgm.path, 180))


def test_cli_import_needs_no_render_dependencies(layout, source, monkeypatch, capsys):
    monkeypatch.setattr(phase2c, "DataLayout", lambda: layout)

    def fail_if_detected(*args, **kwargs):
        pytest.fail("import-draft started FFmpeg detection")

    monkeypatch.setattr(MediaTools, "detect", fail_if_detected)
    assert phase2c.main(["import-draft", str(source[0]), "cli-import"]) == 0
    assert "cli-import" in capsys.readouterr().out
    assert read_episode(layout.at(EPISODES, "cli-import", "episode.json")).duration_frames == 180


def test_does_not_honor_embedded_paths_or_reopen_provenance(layout, source):
    draft_path, bible_path, draft, bible = source
    hostile_path = r"<AGENT_RUNTIME_DIR>\unopened.wav"
    draft.update(character_bible_path=hostile_path, bgm={"audio_path": hostile_path}, future={"unused": [1, "新字段"]})
    draft["shots"][0]["versions"] = {"v1": {"audio_path": hostile_path, "video_path": hostile_path}}
    bible["reference_cards"]["opaque_path"] = hostile_path
    _write_json(draft_path, draft)
    _write_json(bible_path, bible)
    manifest = import_draft(layout, draft_path, "offline")
    doc = _read_json(manifest)
    assert doc["source"]["draft"] == draft
    assert doc["source"]["character_bible"] == bible
    assert doc["shots"][0]["versions"]["v1"]["audio_path"].startswith("mock_audio/")
    doc["shots"][0]["versions"]["v1"]["video_path"] = hostile_path
    _write_json(manifest, doc)
    data_path(draft_path, kind="file").unlink()
    data_path(bible_path, kind="file").unlink()
    rebuilt, episode = load_imported_draft(layout, "offline")
    assert rebuilt["source"]["draft"] == draft
    assert episode.shots[0].path is None


def test_refuses_duplicate_import_without_touching_completed_episode(layout, source):
    entry = import_draft(layout, source[0], "no-replace")
    before = data_path(entry, kind="file").read_bytes()
    with pytest.raises(FileExistsError):
        import_draft(layout, source[0], "no-replace")
    assert data_path(entry, kind="file").read_bytes() == before


def test_rolls_back_only_new_episode_when_wav_creation_fails(layout, source, monkeypatch):
    before = import_draft(layout, source[0], "unrelated")
    write = draft_importer.write_mock_wav

    def fail_on_second(path, frames, *, silent):
        if path.name == "voice-shot-002.wav":
            raise OSError("synthetic failure")
        write(path, frames, silent=silent)

    monkeypatch.setattr(draft_importer, "write_mock_wav", fail_on_second)
    with pytest.raises(OSError, match="synthetic failure"):
        import_draft(layout, source[0], "interrupted")
    assert not layout.at(EPISODES, "interrupted").exists()
    assert read_episode(before).duration_frames == 180


@pytest.mark.parametrize(("scope", "field", "value"), [
    ("draft", "fps", "30"),
    ("draft", "width", 1920.0),
    ("draft", "height", True),
    ("draft", "schema_version", 2),
    ("draft", "duration_frames", 179),
    ("draft", "title", ["等潮"]),
    ("draft", "character_id", "unknown"),
    ("draft", "episode_id", "ep-002"),
    ("draft", "golden_hook_frame", 180),
    ("draft", "golden_hook_shot", 99),
    ("draft", "shots", []),
    ("first", "shot_id", True),
    ("first", "shot_id", "x,eval=foo"),
    ("first", "end_frame", 89),
    ("first", "end_frame", 241),
    ("first", "muse_source_seconds", 1),
    ("first", "duration_frames", "90"),
    ("first", "spoken_text", ["不合法"]),
    ("first", "subtitle_text", "合法\n00:00:00,001 --> 00:00:00,010"),
    ("first", "subtitle_text", "合法\u2028下一行"),
    ("first", "subtitle_text", "合法\x00"),
    ("first", "subtitle_text", "合法\u202E反向"),
    ("first", "speech", []),
    ("first", "director_refs", ["CAM-1", False]),
    ("first", "subtitle_start_frame", 4),
    ("second", "shot_id", "shot-001"),
    ("second", "start_frame", 91),
    ("second", "start_frame", 89),
    ("second", "subtitle_text", "静默不能显示外加对白"),
    ("second", "speech", {"start_frame": 90, "end_frame": 100}),
    ("speech", "start_frame", -1),
    ("speech", "end_frame", 91),
    ("speech", "end_frame", True),
    ("speech", "rate_chars_per_second", "4.25"),
    ("bible", "locked_appearance_en", None),
])
def test_type_bounds_and_timeline_errors_leave_no_episode(layout, source, scope, field, value):
    path, bible_path, draft, bible = source
    scopes = {"draft": draft, "first": draft["shots"][0], "second": draft["shots"][1],
              "speech": draft["shots"][0]["speech"], "bible": bible}
    scopes[scope][field] = copy.deepcopy(value)
    _write_json(path, draft)
    _write_json(bible_path, bible)
    with pytest.raises(ValueError):
        import_draft(layout, path, "invalid-draft")
    assert not layout.at(EPISODES, "invalid-draft").exists()


def test_separate_subtitle_cannot_extend_past_shot(layout, source):
    _modern(source)
    path, _, draft, _ = source
    draft["shots"][0]["subtitle_end_frame"] = 91
    _write_json(path, draft)
    with pytest.raises(ValueError, match="区间必须位于镜头内"):
        import_draft(layout, path, "invalid-subtitle")
    assert not layout.at(EPISODES, "invalid-subtitle").exists()


@pytest.mark.parametrize(("invalid", "message"), [
    (b'{"x":{"repeat":1,"repeat":2}}', "重复键"),
    (b'{"extra":NaN}', "必须有限"),
    (b'{"extra":Infinity}', "必须有限"),
    (b'{"extra":-Infinity}', "必须有限"),
    (b'{"extra":1e100000}', "必须有限"),
    (b'{"extra":"\\ud800"}', "surrogates not allowed"),
    (b'{"nested":' + b"[" * 40 + b"1" + b"]" * 40 + b"}", "JSON 结构过大"),
    (b'{"expanded":[' + b"0," * 110_000 + b"0]}", "JSON 结构过大"),
    (b" " * (MAX_DRAFT_BYTES + 1), "超过"),
], ids=["duplicate-key", "nan", "inf", "negative-inf", "exp-inf", "surrogate", "depth", "nodes", "bytes"])
def test_bounded_json_rejects_duplicate_keys_nonfinite_and_large_documents(layout, source, invalid, message):
    path = data_path(source[0], kind="file")
    path.write_bytes(invalid)
    with pytest.raises(ValueError, match=message):
        import_draft(layout, path, "bad-json")
    assert not layout.at(EPISODES, "bad-json").exists()


@pytest.mark.parametrize("bad", [
    r"<AGENT_RUNTIME_DIR>\episodes\ep-001\episode_draft.json",
    r"\\server\share\episode_draft.json",
    r"\\?\I:\episode_draft.json",
    r"episodes\ep-001\episode_draft.json",
    r"I:episode_draft.json",
])
def test_import_rejects_protected_network_device_and_relative_paths(layout, bad):
    with pytest.raises(IsolationError):
        import_draft(layout, Path(bad), "forbidden")
    assert not layout.at(EPISODES, "forbidden").exists()


@pytest.mark.parametrize("suffix", ["traversal", "ads"])
def test_import_rejects_traversal_and_ads_even_inside_data_root(layout, source, suffix):
    path = source[0]
    bad = path.parent / ".." / path.parent.name / path.name if suffix == "traversal" else path.with_name(path.name + ":ads")
    with pytest.raises(IsolationError):
        import_draft(layout, bad, "traversal")
    assert not layout.at(EPISODES, "traversal").exists()


@pytest.mark.parametrize("position", [0, 1])
def test_rejects_actual_hardlinked_draft_or_bible(layout, source, position):
    selected = data_path(source[position], kind="file")
    link = data_path(selected.with_name("extra-link.json"))
    os.link(selected, link)
    try:
        with pytest.raises(IsolationError, match="硬链接"):
            import_draft(layout, source[0], "hardlink")
        assert not layout.at(EPISODES, "hardlink").exists()
    finally:
        link.unlink()


@pytest.mark.parametrize(("mode", "attributes"), [(stat.S_IFLNK, 0), (stat.S_IFDIR, stat.FILE_ATTRIBUTE_REPARSE_POINT)])
@pytest.mark.parametrize("node", ["source", "output"])
def test_rejects_reparse_ancestor_before_entering(layout, source, monkeypatch, mode, attributes, node):
    redirect = source[0].parent.parent if node == "source" else layout.at(EPISODES)
    lstat = Path.lstat

    def fake_lstat(path):
        if path == redirect:
            return SimpleNamespace(st_mode=mode, st_file_attributes=attributes)
        if redirect in path.parents:
            pytest.fail("import attempted to traverse a link or junction")
        return lstat(path)

    with monkeypatch.context() as guarded:
        guarded.setattr(Path, "lstat", fake_lstat)
        with pytest.raises(IsolationError, match="重解析点"):
            import_draft(layout, source[0], "reparse")
    assert not layout.at(EPISODES, "reparse").exists()


def test_mock_render_preserves_frames_captions_and_editable_tracks(layout, source):
    _modern(source)
    source_path, _, doc, _ = source
    malicious = r"水往上！%{eif\:42\:d},' ; [x] <b> & 字"
    doc["shots"][0]["subtitle_text"] = malicious
    doc["shots"][1].update(end_frame=181, duration_frames=91)
    doc["duration_frames"] = 181
    _write_json(source_path, doc)
    manifest = import_draft(layout, source_path, "measured")
    original_bytes = data_path(manifest, kind="file").read_bytes()
    tools = MediaTools.detect(layout.root)
    output, report = render_animatic(layout, "measured", tools=tools)
    assert data_path(manifest, kind="file").read_bytes() == original_bytes
    assert output.parent == layout.at(EXPORTS, "measured")
    assert report["decoded_frame_delta"] == 0 and report["decoded_video_frames"] == 181
    assert report["video_duration_seconds_rational"] == report["audio_duration_seconds_rational"] == "181/30"
    assert report["draft_duration_us"] == report["mp4_duration_us"] == 6_033_333
    assert report["mp4_vs_draft_delta_us"] == 0
    assert report["draft_quantization_error_us_rational"] == "-1/3"
    assert report["draft_quantization_error_frames_rational"] == "-1/100000"
    assert report["literal_zero_frame_duration_error"] is False
    assert _read_json(output / "validation.json") == report

    files = _read_json(output / "manifest.json")
    snapshot = read_episode(data_path(output / files["timeline_snapshot"], kind="file"))
    assert snapshot.manifest_sha256 == files["snapshot_sha256"]
    assert snapshot.duration_frames == 181
    assert [shot.frames.length for shot in snapshot.shots] == [90, 91]
    bundle = data_path(output / files["draft"], kind="dir")
    assert verify_bundle(snapshot, bundle) == 6_033_333
    draft = _read_json(bundle / "draft_content.json")
    assert [track["type"] for track in draft["tracks"]] == ["video", "audio", "audio", "text"]
    assert [len(track["segments"]) for track in draft["tracks"]] == [2, 2, 1, 2]
    assert [json.loads(material["content"])["text"] for material in draft["materials"]["texts"]] == [malicious, SILENT_TEXT]
    assert not any(_wav_bytes(snapshot.shots[1].dialogue.path, 91))
    assert not any(_wav_bytes(snapshot.bgm.path, 181))
    assert all(data_path(Path(material["path"]), kind="file").is_relative_to(output)
               for kind in ("videos", "audios") for material in draft["materials"][kind])
    srt = data_path(output / files["srt"], kind="file").read_text(encoding="utf-8")
    assert srt.count(" --> ") == 1 and "00:00:00,367 --> 00:00:01,600" in srt
    assert r"%{eif\:42\:d}" in srt and "&lt;b&gt; &amp; 字" in srt and SILENT_TEXT not in srt
    probe = _read_json(output / files["ffprobe"])
    assert int(probe["streams"][0]["nb_read_frames"]) == 181
    assert Fraction(probe["streams"][1]["time_base"]) * int(probe["streams"][1]["duration_ts"]) == Fraction(181, 30)

    mp4 = data_path(output / files["mp4"], kind="file")
    with pytest.raises(ValueError, match="预演时长不符"):
        verify_animatic(tools, mp4, 181, 6_033_334)
    with pytest.raises(ValueError, match="帧数或时间戳有误"):
        verify_animatic(tools, mp4, 182, 6_066_667)

    frames = (0, 10, 11, 47, 48, 90, 180)
    select = "+".join(f"eq(n,{frame})" for frame in frames)
    pattern = data_path(layout.root / "observed-%02d.png")
    tools.encode(*local_input(mp4), "-vf", f"select='{select}'", "-fps_mode", "passthrough",
                 str(pattern), cwd=layout.root)
    rendered = []
    for number in range(1, len(frames) + 1):
        with Image.open(data_path(layout.root / f"observed-{number:02d}.png", kind="file")) as bitmap:
            rendered.append(bitmap.convert("RGB"))

    def changed(a, b, region):
        return ImageChops.difference(rendered[a].crop(region), rendered[b].crop(region)).getbbox() is not None

    def caption_visible(frame):
        return rendered[frame].crop((80, 920, 1840, 1068)).convert("L").getextrema()[1] > 180

    assert [caption_visible(index) for index in range(len(frames))] == [False, False, True, True, False, False, False]
    assert changed(0, 3, (56, 148, 1304, 852))
    assert changed(0, 5, (56, 148, 1304, 852))
    assert changed(5, 6, (1570, 38, 1840, 90))


def test_all_silent_integer_second_render_has_literal_zero_error(layout, source):
    path, _, draft, _ = source
    draft["shots"] = [dict(draft["shots"][1], shot_id=1, start_frame=0, end_frame=3 * FPS)]
    draft["duration_frames"] = 3 * FPS
    _write_json(path, draft)
    import_draft(layout, path, "silent")
    output, report = render_animatic(layout, "silent")
    assert report["decoded_video_frames"] == 90
    assert report["video_duration_seconds_rational"] == report["audio_duration_seconds_rational"] == "3"
    assert report["draft_duration_us"] == report["mp4_duration_us"] == 3_000_000
    assert report["literal_zero_frame_duration_error"] is True
    assert report["srt_cues"] == 0
    assert data_path(output / "final_16x9.srt", kind="file").read_bytes() == b""
