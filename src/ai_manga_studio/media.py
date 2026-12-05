import json
import os
import re
import subprocess
from dataclasses import dataclass, replace
from fractions import Fraction
from pathlib import Path

from .episode import FPS, HEIGHT, IMAGE_MIME_TYPES, SAMPLE_RATE, SAMPLES_PER_FRAME, WIDTH, Episode, render_srt
from .paths import IsolationError, checked_i_path, checked_local_path, data_path


FINAL_MP4 = "final_16x9.mp4"
FINAL_SRT = "final_16x9.srt"
VIDEO_FORMATS = {".mp4": "mov", ".m4v": "mov", ".mov": "mov", ".mkv": "matroska", ".webm": "matroska", ".avi": "avi"}
IMAGE_FORMATS = tuple(IMAGE_MIME_TYPES)
VIDEO_ENCODING = ("-c:v", "libx264", "-preset", "ultrafast", "-crf", "19", "-pix_fmt", "yuv420p",
                  "-threads:v", "4", "-video_track_timescale", "30000", "-movie_timescale", "30000")
VIDEO_FILTERS = (f"scale={WIDTH}:{HEIGHT}:force_original_aspect_ratio=decrease:force_divisible_by=2:reset_sar=1,"
                 f"pad={WIDTH}:{HEIGHT}:(ow-iw)/2:(oh-ih)/2,setsar=1,fps={FPS}")


def _find_executable(name: str) -> Path:
    for directory in os.get_exec_path():
        try:
            return checked_local_path(Path(directory) / f"{name}.exe", kind="file")
        except (IsolationError, OSError):
            continue
    raise RuntimeError(f"PATH 中找不到可安全执行的 {name} 9.1。")


def _run(executable: str, args: tuple[str, ...], *, cwd: Path) -> str:
    cwd = checked_i_path(cwd, kind="dir")
    command = str(checked_local_path(Path(executable), kind="file"))
    environment = {**os.environ, "TEMP": str(cwd), "TMP": str(cwd), "TMPDIR": str(cwd)}
    result = subprocess.run([command, *args], executable=command, cwd=cwd, env=environment,
                            capture_output=True, encoding="utf-8", errors="replace")
    if result.returncode:
        raise RuntimeError(f"{Path(executable).name} 执行失败：{result.stderr.strip()}")
    return result.stdout


def local_input(path: Path) -> tuple[str, ...]:
    path = data_path(path, kind="file")
    suffix = path.suffix.lower()
    if suffix in IMAGE_FORMATS:
        options = ("-f", "image2", "-pattern_type", "none")
    else:
        demuxer = "wav" if suffix == ".wav" else VIDEO_FORMATS[suffix]
        options = ("-f", demuxer)
    return ("-protocol_whitelist", "file", *options, "-i", str(path))


@dataclass(frozen=True)
class MediaTools:
    ffmpeg: str
    ffprobe: str

    @classmethod
    def detect(cls, cwd: Path) -> "MediaTools":
        executables = []
        for name in ("ffmpeg", "ffprobe"):
            path = str(_find_executable(name))
            version = _run(path, ("-version",), cwd=cwd).splitlines()[0]
            if not re.match(rf"{name} version 9\.1(?:[.\s-]|$)", version):
                raise RuntimeError(f"需要 {name} 9.1，当前为 {version}。")
            executables.append(path)
        return cls(*executables)

    def encode(self, *args: str, cwd: Path) -> None:
        _run(self.ffmpeg, ("-hide_banner", "-loglevel", "error", "-nostdin", "-n",
                           "-filter_threads", "2", "-filter_complex_threads", "2", *args), cwd=cwd)

    def inspect(self, *args: str, cwd: Path) -> str:
        return _run(self.ffmpeg, ("-hide_banner", "-loglevel", "error", "-nostdin", "-filter_threads", "2",
                                 *args), cwd=cwd)

    def probe(self, path: Path, *, count_frames: bool = False) -> dict:
        args = ("-count_frames",) if count_frames else ()
        return json.loads(_run(self.ffprobe, (
            "-v", "error", *args, *local_input(path),
            "-show_entries", "format=duration:stream=codec_type,codec_name,width,height,avg_frame_rate,"
            "r_frame_rate,nb_frames,nb_read_frames,duration_ts,time_base,sample_rate,channels:"
            "stream_disposition=attached_pic",
            "-of", "json",
        ), cwd=path.parent))


def _verify_video(stream: dict, frames: int, count_key: str) -> bool:
    return (
        stream.get("codec_type") == "video"
        and (stream.get("width"), stream.get("height")) == (WIDTH, HEIGHT)
        and Fraction(stream.get("avg_frame_rate", "0/1")) == FPS
        and Fraction(stream.get("r_frame_rate", "0/1")) == FPS
        and int(stream.get(count_key, 0)) == frames
        and _stream_seconds(stream) == Fraction(frames, FPS)
    )


def _stream_seconds(stream: dict) -> Fraction:
    return int(stream.get("duration_ts", 0)) * Fraction(stream.get("time_base", "0/1"))


def verify_clip(tools: MediaTools, path: Path, frames: int) -> None:
    streams = tools.probe(path)["streams"]
    if len(streams) != 1 or not _verify_video(streams[0], frames, "nb_frames"):
        raise ValueError(f"视频规格或帧长与 episode.json 不符：{path}")


def normalize_downloaded_clip(tools: MediaTools, source: Path, target: Path, frames: int) -> None:
    """Trim decoded footage at 30 fps. A short source fails frame verification."""
    if type(frames) is not int or frames <= 0 or source.suffix.lower() not in VIDEO_FORMATS:
        raise ValueError("图生视频需要受支持的视频格式和正整数目标帧数。")
    tools.encode("-xerror", "-err_detect", "explode", "-threads", "2", *local_input(source), "-map", "0:V:0",
                 "-vf", f"setpts=PTS-STARTPTS,{VIDEO_FILTERS}", "-an", "-frames:v", str(frames),
                 *VIDEO_ENCODING, str(data_path(target)), cwd=target.parent)
    streams = tools.probe(target, count_frames=True).get("streams", [])
    if (len(streams) != 1 or streams[0].get("codec_name") != "h264"
            or not _verify_video(streams[0], frames, "nb_read_frames")):
        raise ValueError(f"图生视频无法提供 {frames} 帧 1920×1080 @ 30 fps 画面。")


def wav_samples(tools: MediaTools, path: Path) -> int:
    streams = tools.probe(path)["streams"]
    if len(streams) != 1:
        raise ValueError(f"WAV 必须恰好包含一条音频流：{path}")
    stream = streams[0]
    if (stream.get("codec_name"), stream.get("sample_rate"), stream.get("channels")) != ("pcm_s16le", "48000", 1):
        raise ValueError(f"WAV 必须为 48 kHz 单声道 PCM s16le：{path}")
    samples = _stream_seconds(stream) * SAMPLE_RATE
    if samples <= 0 or samples.denominator != 1:
        raise ValueError(f"WAV 缺少有效的样本时长：{path}")
    return int(samples)


def verify_wav(tools: MediaTools, path: Path, frames: int) -> None:
    if wav_samples(tools, path) != frames * SAMPLES_PER_FRAME:
        raise ValueError(f"WAV 样本时长与 episode.json 不符：{path}")


def verify_inputs(tools: MediaTools, episode: Episode) -> None:
    for shot in episode.shots:
        if shot.path is None:
            raise ValueError(f"镜头 {shot.id} 缺少渲染视频。")
        verify_clip(tools, shot.path, shot.frames.length)
        verify_wav(tools, shot.dialogue.path, shot.dialogue.frames.length)
    verify_wav(tools, episode.bgm.path, episode.bgm.frames.length)


def _conform_voice(tools: MediaTools, path: Path, frames: int, target: Path) -> Path:
    samples = wav_samples(tools, path)
    required = frames * SAMPLES_PER_FRAME
    if samples > required:
        raise ValueError(f"配音比时间轴长，请重新同步配音或切换版本以更新帧数：{path}")
    if samples == required:
        return path
    tools.encode(*local_input(path), "-af", f"apad=whole_len={required}", "-c:a", "pcm_s16le",
                 str(data_path(target)), cwd=target.parent)
    return target


def _conform_video(tools: MediaTools, path: Path, frames: int, target: Path) -> Path:
    if path.suffix.lower() == ".mp4":
        streams = tools.probe(path)["streams"]
        if (len(streams) == 1 and streams[0].get("codec_name") == "h264"
                and _verify_video(streams[0], frames, "nb_frames")):
            return path
    filters = f"{VIDEO_FILTERS},tpad=stop_mode=clone:stop=-1"
    tools.encode("-threads", "2", *local_input(path), "-map", "0:V:0", "-vf", filters, "-an",
                 "-frames:v", str(frames), *VIDEO_ENCODING, str(data_path(target)), cwd=target.parent)
    return target


def conform_inputs(tools: MediaTools, episode: Episode, output: Path) -> Episode:
    """Conform the selected media to a render snapshot without editing its versions."""
    directory = data_path(output / "timeline_media")
    directory.mkdir()
    shots = []
    for shot in episode.shots:
        source = shot.path
        if not source or not data_path(source).is_file():
            source = shot.version.first_frame_path
        if not source or not data_path(source).is_file():
            raise ValueError(f"镜头 {shot.id} 的 {shot.active_version} 缺少视频或首帧。")
        video = _conform_video(tools, source, shot.frames.length, directory / f"{shot.id}.mp4")
        voice = _conform_voice(tools, shot.dialogue.path, shot.dialogue.frames.length,
                               directory / f"{shot.id}.wav")
        shots.append(replace(shot, path=video, dialogue=replace(shot.dialogue, path=voice)))

    music = episode.bgm
    required = music.frames.length * SAMPLES_PER_FRAME
    if wav_samples(tools, music.path) != required:
        resized = data_path(directory / "bgm_track.wav")
        tools.encode("-stream_loop", "-1", *local_input(music.path), "-af", f"atrim=end_sample={required}",
                     "-c:a", "pcm_s16le", str(resized), cwd=directory)
        music = replace(music, path=resized)
    return replace(episode, shots=tuple(shots), bgm=music)


def render_mp4(tools: MediaTools, episode: Episode, output: Path) -> Path:
    srt = data_path(output / FINAL_SRT)
    with srt.open("x", encoding="utf-8", newline="\n") as file:
        file.write(render_srt(episode))

    inputs, filters, video_labels, audio_labels = [], [], [], []
    for index, shot in enumerate(episode.shots):
        inputs.extend(("-protocol_whitelist", "file", "-threads", "2", "-f", "mov", "-i", str(shot.path)))
        inputs.extend(("-protocol_whitelist", "file", "-f", "wav", "-i", str(shot.dialogue.path)))
        video_label, audio_label = f"[v{index}]", f"[a{index}]"
        filters.append(f"[{2 * index}:v]trim=end_frame={shot.frames.length},setpts=PTS-STARTPTS{video_label}")
        voice = shot.dialogue.frames
        filters.append(
            f"[{2 * index + 1}:a]atrim=end_sample={voice.length * SAMPLES_PER_FRAME},"
            f"asetpts=PTS-STARTPTS,adelay={voice.start * SAMPLES_PER_FRAME}S{audio_label}"
        )
        video_labels.append(video_label)
        audio_labels.append(audio_label)

    bgm_index = len(episode.shots) * 2
    inputs.extend(("-protocol_whitelist", "file", "-f", "wav", "-i", str(episode.bgm.path)))
    filters.append(f"[{bgm_index}:a]asetpts=PTS-STARTPTS,volume={episode.bgm.gain}[bgm]")
    audio_labels.append("[bgm]")
    filters.append(
        "".join(audio_labels) + f"amix=inputs={len(audio_labels)}:normalize=0:dropout_transition=0,"
        f"atrim=end_sample={episode.duration_frames * SAMPLES_PER_FRAME},pan=stereo|c0=c0|c1=c0[audio]"
    )

    # libass samples timestamps at integer milliseconds. Half a millisecond gives
    # it the same nearest-millisecond boundary as the SRT writer.
    filters.append(
        "".join(video_labels) + f"concat=n={len(video_labels)}:v=1:a=0,settb=1/30000,setpts=N*1000+15,"
        f"subtitles=filename={FINAL_SRT}:charenc=UTF-8:"
        "force_style='FontName=Microsoft YaHei,FontSize=22,Outline=2,Shadow=0,MarginV=24',"
        "setpts=PTS-15[video]"
    )
    target = data_path(output / FINAL_MP4)
    tools.encode(*inputs, "-filter_complex", ";".join(filters), "-map", "[video]", "-map", "[audio]",
                 *VIDEO_ENCODING, "-r", str(FPS), "-fps_mode", "cfr", "-c:a", "aac", "-ar", str(SAMPLE_RATE),
                 "-b:a", "160k", "-movflags", "+faststart", str(target), cwd=output)
    return target


def verify_mp4(tools: MediaTools, episode: Episode, path: Path, draft_duration_us: int) -> dict:
    probe = tools.probe(path, count_frames=True)
    if len(probe["streams"]) != 2:
        raise ValueError("成片必须包含一条视频流和一条混合音频流。")
    video, audio = probe["streams"]
    if not _verify_video(video, episode.duration_frames, "nb_read_frames") or video["codec_name"] != "h264":
        raise ValueError("成片的画布、帧率、解码帧数、时长或 H.264 编码校验失败。")
    if (audio.get("codec_type"), audio.get("codec_name"), audio.get("sample_rate"), audio.get("channels")) != (
        "audio", "aac", "48000", 2,
    ) or _stream_seconds(audio) != Fraction(episode.duration_frames, FPS):
        raise ValueError("成片的 AAC 立体声音轨规格或时长校验失败。")
    measured = probe["format"]["duration"]
    delta_us = abs(Fraction(measured) * 1_000_000 - draft_duration_us)
    delta_frames = delta_us * FPS / 1_000_000
    if delta_frames > 1:
        raise ValueError(f"成片与剪映时长差为 {float(delta_frames):.6f} 帧，超过一帧。")
    return {
        "resolution": [video["width"], video["height"]],
        "fps": video["avg_frame_rate"],
        "decoded_video_frames": int(video["nb_read_frames"]),
        "mp4_duration_seconds": measured,
        "draft_duration_us": draft_duration_us,
        "absolute_error_us": float(delta_us),
        "absolute_error_frames": float(delta_frames),
    }


def render_cover(tools: MediaTools, mp4: Path, output: Path) -> None:
    tools.encode("-protocol_whitelist", "file", "-f", "mov", "-i", str(mp4), "-vf", "scale=512:288",
                 "-frames:v", "1", "-update", "1", "-q:v", "3", str(data_path(output)), cwd=output.parent)
