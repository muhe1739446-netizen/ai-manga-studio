import json
import math
import wave
from array import array

import pytest

from src.ai_manga_studio.draft_bundle import clean, draft_name
from src.ai_manga_studio.episode import SAMPLES_PER_FRAME, read_episode, render_srt
from src.ai_manga_studio.fixtures import FIXTURE_EPISODE
from src.ai_manga_studio.media import FINAL_MP4, FINAL_SRT, MediaTools
from src.ai_manga_studio.paths import EPISODES
from src.ai_manga_studio.pipeline import REPORT, build_test, install_verified_test


def _sample_frames(tools, mp4, frames, crop, size, path):
    select = "+".join(f"eq(n,{frame})" for frame in frames)
    tools.encode("-protocol_whitelist", "file", "-f", "mov", "-i", str(mp4),
                 "-vf", f"select='{select}',crop={crop},scale={size}", "-fps_mode", "passthrough",
                 "-c:v", "rawvideo", "-threads:v", "1", "-pix_fmt", "gray", "-f", "rawvideo", str(path), cwd=path.parent)
    return path.read_bytes()


def _wav_samples(path, *, channels=1):
    with wave.open(str(path), "rb") as wav:
        assert (wav.getsampwidth(), wav.getframerate(), wav.getnchannels()) == (2, 48_000, channels)
        return array("h", wav.readframes(wav.getnframes()))[::channels]


def _rms(samples):
    return math.sqrt(sum(value * value for value in samples) / len(samples))


def test_cpu_end_to_end(layout, tmp_path):
    export, report = build_test(layout)
    assert json.loads((export / REPORT).read_bytes()) == report
    assert report["resolution"] == [1920, 1080]
    assert report["fps"] == "30/1" and report["decoded_video_frames"] == 816
    assert report["mp4_duration_seconds"] == "27.200000"
    assert report["draft_duration_us"] == 27_200_000 and report["absolute_error_frames"] == 0
    assert report["track_types"] == ["video", "audio", "audio", "text"]
    manifest = layout.at(EPISODES, FIXTURE_EPISODE, "episode.json")
    episode = read_episode(manifest)
    assert (export / FINAL_SRT).read_text(encoding="utf-8") == render_srt(episode)

    tools, mp4 = MediaTools.detect(export), export / FINAL_MP4
    cuts = [shot.frames.start for shot in episode.shots[1:]]
    edge_frames = [frame for cut in cuts for frame in (cut - 1, cut)]
    colors = _sample_frames(tools, mp4, edge_frames, "16:16:84:84", "1:1", tmp_path / "cuts.raw")
    assert len(colors) == len(edge_frames) and all(colors[i] != colors[i + 1] for i in range(0, len(colors), 2))

    # This caption ends at 8966.666… ms, rounded up to 8967 in the SRT.
    caption = episode.shots[1].subtitle.frames
    edges = [caption.start - 1, caption.start, caption.end - 1, caption.end]
    frames = _sample_frames(tools, mp4, edges, "960:160:480:856", "240:40", tmp_path / "caption_edges.raw")
    assert len(frames) == len(edges) * 9600
    light_pixels = [sum(value >= 195 for value in frames[i:i + 9600]) for i in range(0, len(frames), 9600)]
    assert light_pixels[0] < 3 and light_pixels[1] > 30 and light_pixels[2] > 30 and light_pixels[3] < 3

    mix = tmp_path / "mix.wav"
    tools.encode("-protocol_whitelist", "file", "-f", "mov", "-i", str(mp4), "-map", "0:a:0",
                 "-c:a", "pcm_s16le", str(mix), cwd=tmp_path)
    bgm, final_audio = _wav_samples(episode.bgm.path), _wav_samples(mix, channels=2)
    bed_window = slice(4800, 14_400)
    assert _rms(final_audio[bed_window]) / _rms(bgm[bed_window]) == pytest.approx(episode.bgm.gain, abs=0.03)
    for shot in episode.shots:
        voice = _wav_samples(shot.dialogue.path)
        assert len(voice) == shot.dialogue.frames.length * SAMPLES_PER_FRAME
        assert max(abs(sample) for sample in voice) > 2_000
        start = shot.dialogue.frames.start * SAMPLES_PER_FRAME
        assert _rms(final_audio[start:start + len(voice)]) > _rms(bgm[start:start + len(voice)]) * episode.bgm.gain

    root = tmp_path / "JianyingPro Drafts"
    root.mkdir()
    test_draft = install_verified_test(layout, report["run_id"], root)
    assert test_draft.name == draft_name(report["run_id"])
    assert clean(root, report["run_id"])
    manifest.write_bytes(manifest.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="核验记录"):
        install_verified_test(layout, report["run_id"], root)
