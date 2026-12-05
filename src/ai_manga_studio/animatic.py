import json
import shutil
import wave
from fractions import Fraction
from html import escape
from pathlib import Path
from uuid import uuid4

from .draft_bundle import write_bundle
from .draft_importer import load_imported_draft, write_mock_wav
from .episode import (
    FPS, HEIGHT, MICROSECONDS, SAMPLE_RATE, SAMPLES_PER_FRAME, WIDTH,
    Episode, FrameRange, frame_boundary, read_episode, srt_time,
)
from .jianying import TARGET_VERSION, TRACK_TYPES
from .media import FINAL_MP4, FINAL_SRT, VIDEO_ENCODING, MediaTools, _run, local_input, render_cover, verify_clip
from .paths import EXPORTS, SCRATCH, DataLayout, checked_local_path, data_path, json_text, new_directory
from .storyboard import (
    ART_HEIGHT, ART_WIDTH, ART_X, ART_Y, CAPTION_WIDTH, CAPTION_Y, PROGRESS_Y,
    camera_motion, font_directory, make_art, make_caption, make_hud, shot_size,
)


DRAFT_DIRECTORY = "jianying_draft"
SNAPSHOT = "timeline_snapshot"
MEDIA = "timeline_media"
BOARDS = "storyboards"
VALIDATION = "validation.json"
PROBE = "ffprobe.json"
MANIFEST = "manifest.json"


def _write_text(path: Path, text: str) -> None:
    with data_path(path).open("x", encoding="utf-8", newline="\n") as file:
        file.write(text)


def _timecode(frame: int) -> str:
    seconds, residual = divmod(frame, FPS)
    minutes, sec = divmod(seconds, 60)
    hours, minute = divmod(minutes, 60)
    return rf"{hours:02}\:{minute:02}\:{sec:02}\:{residual:02}"


def _clip(tools: MediaTools, spec: dict, frames: FrameRange, ordinal: int, title: str,
          boards: Path, target: Path, output: Path) -> None:
    art = data_path(boards / f"{spec['id']}-art.png")
    hud = data_path(boards / f"{spec['id']}-hud.png")
    accent = make_art(spec, art)
    make_hud(title, spec, accent, hud)
    zoom, x, y = camera_motion(spec, frames.length, ordinal)
    accent_hex = "0x" + "".join(f"{channel:02x}" for channel in accent)
    filters = (
        f"[0:v]format=yuv420p,zoompan=z='{zoom}':x='{x}':y='{y}':"
        f"d={frames.length}:s={ART_WIDTH}x{ART_HEIGHT}:fps={FPS},"
        f"pad={WIDTH}:{HEIGHT}:{ART_X}:{ART_Y}:color=0x101a24[art];"
        "[art][1:v]overlay,"
        f"drawtext=fontfile=.timecode.ttf:timecode='{_timecode(frames.start)}':"
        f"rate={FPS}:x=1570:y=38:fontsize=42:fontcolor=0xf2f6f8,"
        f"drawtext=fontfile=.timecode.ttf:text='|':"
        f"x='{ART_X}+({ART_WIDTH}-tw)*n/{frames.length - 1}':"
        f"y={PROGRESS_Y - 12}:fontsize=25:fontcolor={accent_hex},setsar=1[video]"
    )
    tools.encode("-xerror", *local_input(art), *local_input(hud), "-filter_complex", filters,
                 "-map", "[video]", "-an", "-frames:v", str(frames.length), *VIDEO_ENCODING,
                 "-r", str(FPS), "-fps_mode", "cfr", str(data_path(target)), cwd=output)
    verify_clip(tools, data_path(target, kind="file"), frames.length)


def _srt(captions: list[tuple[FrameRange, str, Path]]) -> str:
    return "\n".join(
        f"{index}\n{srt_time(frames.start)} --> {srt_time(frames.end)}\n{escape(text, quote=False)}\n"
        for index, (frames, text, _) in enumerate(captions, 1)
    )


def _silence(audio: wave.Wave_write, samples: int) -> None:
    blocks, tail = divmod(samples, SAMPLE_RATE)
    block = bytes(2 * SAMPLE_RATE)
    for _ in range(blocks):
        audio.writeframesraw(block)
    if tail:
        audio.writeframesraw(bytes(2 * tail))


def _mix_placeholder(episode: Episode, target: Path) -> None:
    cursor = 0
    with data_path(target).open("xb") as file, wave.open(file, "wb") as mixed:
        mixed.setparams((1, 2, SAMPLE_RATE, episode.duration_frames * SAMPLES_PER_FRAME,
                         "NONE", "not compressed"))
        for shot in episode.shots:
            voice = shot.dialogue
            with data_path(voice.path, kind="file").open("rb") as source, wave.open(source, "rb") as audio:
                samples = voice.frames.length * SAMPLES_PER_FRAME
                if (audio.getnchannels(), audio.getsampwidth(), audio.getframerate(), audio.getnframes()) != (
                    1, 2, SAMPLE_RATE, samples,
                ):
                    raise ValueError(f"{shot.id} 的节奏占位 WAV 时长或格式有误。")
                pcm = audio.readframes(samples)
                if len(pcm) != samples * 2:
                    raise ValueError(f"{shot.id} 的节奏占位 WAV 数据不完整。")
            _silence(mixed, (voice.frames.start - cursor) * SAMPLES_PER_FRAME)
            mixed.writeframesraw(pcm)
            cursor = voice.frames.end
        _silence(mixed, (episode.duration_frames - cursor) * SAMPLES_PER_FRAME)


def _relative_input(path: Path, cwd: Path) -> tuple[str, ...]:
    args = local_input(path)
    return (*args[:-1], path.relative_to(cwd).as_posix())


def _assemble(tools: MediaTools, output: Path, episode: Episode, playlist: Path,
              captions: list[tuple[FrameRange, str, Path]]) -> Path:
    lines = ["ffconcat version 1.0"]
    for shot in episode.shots:
        source = data_path(shot.path, kind="file")
        lines.append(f"file {source.relative_to(playlist.parent).as_posix()}")
    _write_text(playlist, "\n".join(lines) + "\n")
    mixed = data_path(output / ".pacing.wav")
    _mix_placeholder(episode, mixed)
    args = ["-xerror", "-protocol_whitelist", "file", "-safe", "1", "-f", "concat", "-i",
            str(data_path(playlist, kind="file")), *local_input(mixed)]
    # Only validated paths and integer frame positions reach FFmpeg. Captions enter as pixels.
    graph = ["[0:v]settb=1/30000,setpts=N*1000[v0]"]
    for index, (frames, _, path) in enumerate(captions):
        args.extend(("-threads", "1", *_relative_input(path, output)))
        graph.append(
            f"[v{index}][{index + 2}:v]overlay=x={(WIDTH - CAPTION_WIDTH) // 2}:y={CAPTION_Y}:"
            f"enable='between(round(t*{FPS}),{frames.start},{frames.end - 1})'[v{index + 1}]"
        )
    target = data_path(output / FINAL_MP4)
    tools.encode(*args, "-filter_complex", ";".join(graph), "-map", f"[v{len(captions)}]", "-map", "1:a:0",
                 *VIDEO_ENCODING, "-r", str(FPS), "-fps_mode", "cfr", "-c:a", "aac", "-b:a", "160k",
                 "-ar", str(SAMPLE_RATE), "-ac", "2", "-movflags", "+faststart", str(target), cwd=output)
    data_path(mixed, kind="file").unlink()
    data_path(playlist, kind="file").unlink()
    return target


def verify_animatic(tools: MediaTools, video_path: Path, frames: int, draft_duration_us: int) -> tuple[dict, dict]:
    video_path = data_path(video_path, kind="file")
    probe = json.loads(_run(tools.ffprobe, (
        "-v", "error", "-count_frames", *local_input(video_path), "-show_streams", "-show_format", "-of", "json",
    ), cwd=video_path.parent))
    streams = probe["streams"]
    if len(streams) != 2:
        raise ValueError("预演成片必须包含一条视频流和一条混合音频流。")
    video, audio = streams
    seconds = Fraction(frames, FPS)
    video_seconds = Fraction(video["time_base"]) * int(video["duration_ts"])
    audio_seconds = Fraction(audio["time_base"]) * int(audio["duration_ts"])
    decoded = int(video["nb_read_frames"])
    if ((video["codec_type"], video["codec_name"], video["width"], video["height"]) != ("video", "h264", WIDTH, HEIGHT)
            or Fraction(video["r_frame_rate"]) != FPS or Fraction(video["avg_frame_rate"]) != FPS
            or decoded != frames or int(video["nb_frames"]) != frames
            or int(video["start_pts"]) != 0 or video_seconds != seconds):
        raise ValueError(f"预演视频规格、帧数或时间戳有误，预期 {frames} 帧，实测 {decoded} 帧。")
    if ((audio["codec_type"], audio["codec_name"], audio["sample_rate"], audio["channels"])
            != ("audio", "aac", str(SAMPLE_RATE), 2) or int(audio["start_pts"]) != 0 or audio_seconds != seconds):
        raise ValueError(f"预演混合音频需为 AAC 立体声 48 kHz 且时长严格等于 {seconds} 秒。")

    expected_us = frame_boundary(frames, MICROSECONDS)
    container_decimal = probe["format"]["duration"]
    container_us = Fraction(container_decimal) * MICROSECONDS
    if type(draft_duration_us) is not int or draft_duration_us != expected_us or container_us != expected_us:
        raise ValueError(
            f"预演时长不符，剪映 {draft_duration_us} µs，MP4 {container_us} µs，预期 {expected_us} µs。"
        )
    rounding = draft_duration_us - seconds * MICROSECONDS
    result = {
        "resolution": [WIDTH, HEIGHT], "fps": video["avg_frame_rate"],
        "expected_frames": frames, "decoded_video_frames": decoded, "decoded_frame_delta": decoded - frames,
        "expected_duration_seconds_rational": str(seconds),
        "video_duration_seconds_rational": str(video_seconds), "audio_duration_seconds_rational": str(audio_seconds),
        "mp4_duration_seconds": container_decimal, "mp4_duration_us": int(container_us),
        "draft_duration_us": draft_duration_us, "mp4_vs_draft_delta_us": int(container_us - draft_duration_us),
        "draft_quantization_error_us_rational": str(rounding),
        "draft_quantization_error_frames_rational": str(rounding * FPS / MICROSECONDS),
        "literal_zero_frame_duration_error": rounding == 0,
    }
    return result, probe


def render_animatic(layout: DataLayout, identity: str, *, tools: MediaTools | None = None) -> tuple[Path, dict]:
    document, original = load_imported_draft(layout, identity)
    if tools is None:
        scratch = layout.at(SCRATCH)
        scratch.mkdir(parents=True, exist_ok=True)
        tools = MediaTools.detect(data_path(scratch, kind="dir"))

    run_id = uuid4().hex[:12]
    output = layout.at(EXPORTS, identity, run_id)
    data_path(output.parent).mkdir(parents=True, exist_ok=True)
    with new_directory(data_path(output)):
        boards = data_path(output / BOARDS)
        boards.mkdir()
        snapshot = data_path(output / SNAPSHOT / identity / "episode.json")
        media = data_path(snapshot.parent / MEDIA)
        media.mkdir(parents=True)
        font = data_path(output / ".timecode.ttf")
        shutil.copyfile(checked_local_path(font_directory() / "consola.ttf", kind="file"), font)

        captions, shot_checks = [], []
        for index, (spec, shot) in enumerate(zip(document["shots"], original.shots, strict=True), 1):
            target = data_path(media / f"board-{shot.id}.mp4")
            _clip(tools, spec, shot.frames, index, document["title"], boards, target, output)
            version = spec["versions"]["v1"]
            version["video_path"] = target.relative_to(snapshot.parent).as_posix()
            voice = data_path(media / f"voice-{shot.id}.wav")
            write_mock_wav(voice, shot.dialogue.frames.length, silent=spec["is_silent"])
            version["audio_path"] = voice.relative_to(snapshot.parent).as_posix()
            if not spec["is_silent"]:
                caption = data_path(boards / f"{shot.id}-caption.png")
                make_caption(shot.subtitle.text, caption)
                captions.append((shot.subtitle.frames, shot.subtitle.text, caption))
            shot_checks.append({
                "id": shot.id, "start_frame": shot.frames.start, "end_frame": shot.frames.end,
                "video_frames": shot.frames.length, "voice_samples": shot.dialogue.frames.length * SAMPLES_PER_FRAME,
                "is_silent": spec["is_silent"], "shot_size": shot_size(spec),
            })
        data_path(font, kind="file").unlink()
        bgm = data_path(media / "bgm.wav")
        write_mock_wav(bgm, original.duration_frames, silent=True)
        document["bgm"]["audio_path"] = bgm.relative_to(snapshot.parent).as_posix()
        _write_text(snapshot, json_text(document))
        timeline = read_episode(snapshot)
        _write_text(output / FINAL_SRT, _srt(captions))
        mp4 = _assemble(tools, output, timeline, data_path(snapshot.parent / ".clips.ffconcat"), captions)

        draft = data_path(output / DRAFT_DIRECTORY)
        duration = write_bundle(timeline, draft, lambda path: render_cover(tools, mp4, data_path(path)))
        measured, probe = verify_animatic(tools, mp4, timeline.duration_frames, duration)
        source = document["source"]
        provenance = {key: source[key] for key in (
            "draft_path", "draft_sha256", "character_bible_path", "character_bible_sha256",
        )}
        report = {
            "episode_id": identity, "run_id": run_id, "episode_sha256": original.manifest_sha256,
            "snapshot_sha256": timeline.manifest_sha256, **provenance,
            "mode": "mock", "audio_mode": "pacing_tones_and_silence",
            "jianying_target_version": TARGET_VERSION, "track_types": list(TRACK_TYPES),
            "track_segment_counts": [len(timeline.shots), len(timeline.shots), 1, len(timeline.shots)],
            "srt_cues": len(captions), "shots": shot_checks, **measured,
        }
        _write_text(output / VALIDATION, json_text(report))
        _write_text(output / PROBE, json_text(probe))
        _write_text(output / MANIFEST, json_text({
            "episode_id": identity, "run_id": run_id, "mode": "mock",
            "episode_sha256": original.manifest_sha256, "snapshot_sha256": timeline.manifest_sha256,
            "source": provenance,
            "mp4": FINAL_MP4, "srt": FINAL_SRT, "draft": DRAFT_DIRECTORY,
            "timeline_snapshot": snapshot.relative_to(output).as_posix(), "storyboards": BOARDS,
            "validation": VALIDATION, "ffprobe": PROBE,
        }))
    return output, report
