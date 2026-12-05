import math
import re
from fractions import Fraction
from pathlib import Path
from uuid import uuid4

from .episode import episode_id
from .media import VIDEO_FORMATS, MediaTools, local_input
from .paths import EPISODES, DataLayout, data_path, json_text, new_directory


def _reference(layout: DataLayout, identity: str, filename: str | None) -> Path:
    refs = layout.at(EPISODES, episode_id(identity), "refs", kind="dir")
    if filename is None:
        candidates = [path.name for path in refs.iterdir() if path.suffix.lower() in VIDEO_FORMATS]
        if len(candidates) != 1:
            raise ValueError("refs 中必须恰有一部可分析的视频，或显式指定参考片文件名。")
        filename = candidates[0]
    if Path(filename).name != filename or Path(filename).suffix.lower() not in VIDEO_FORMATS:
        raise ValueError("请输入 refs 目录内的 MP4、MOV、M4V、MKV、WEBM 或 AVI 文件名。")
    return layout.at(EPISODES, identity, "refs", filename, kind="file")


def _video_info(tools: MediaTools, path: Path) -> tuple[dict, Fraction]:
    info = tools.probe(path)
    video = next((stream for stream in info.get("streams", []) if stream.get("codec_type") == "video"
                  and not stream.get("disposition", {}).get("attached_pic")), None)
    if video is None:
        raise ValueError("参考片没有视频流。")
    fps = next((Fraction(video[key]) for key in ("avg_frame_rate", "r_frame_rate")
                if video.get(key) not in (None, "0/0", "0/1")), Fraction(0))
    if video.get("duration_ts") and video.get("time_base"):
        duration = int(video["duration_ts"]) * Fraction(video["time_base"])
    else:
        duration = Fraction(info.get("format", {}).get("duration", "0"))
    if fps <= 0 or duration <= 0 or not (video.get("width") and video.get("height")):
        raise ValueError("参考片缺少有效的分辨率、帧率或时长。")
    return {"width": video["width"], "height": video["height"], "fps": str(fps),
            "duration_seconds": round(float(duration), 6)}, duration


def _candidates(tools: MediaTools, source: Path, select: str) -> list[int]:
    # Set a known time base in both FFmpeg passes so extraction uses decoded PTS.
    filters = ("settb=AVTB,setpts=PTS-STARTPTS,scale=320:-2,"
               f"select='{select}',metadata=mode=add:key=phase2a_frame:value=1,"
               "metadata=mode=print:key=phase2a_frame:file=-")
    output = tools.inspect("-threads", "2", *local_input(source), "-map", "0:V:0", "-vf", filters,
                           "-an", "-fps_mode", "passthrough", "-f", "null", "-", cwd=source.parent)
    return list(dict.fromkeys(int(pts) for pts in re.findall(r"^frame:\d+\s+pts:(\d+)\s", output, re.M)))


def _extract(tools: MediaTools, source: Path, directory: Path, stamps: list[int]) -> None:
    match = "+".join(f"eq(pts,{stamp})" for stamp in stamps)
    filters = (f"settb=AVTB,setpts=PTS-STARTPTS,select='{match}',"
               "scale=320:180:force_original_aspect_ratio=decrease:force_divisible_by=2:reset_sar=1,"
               "pad=320:180:(ow-iw)/2:(oh-ih)/2,setsar=1")
    tools.encode("-threads", "2", *local_input(source), "-map", "0:V:0", "-vf", filters, "-an",
                 "-fps_mode", "passthrough", "-start_number", "1", "-q:v", "3",
                 str(data_path(directory / "frame_%03d.jpg")), cwd=directory)
    for index in range(1, len(stamps) + 1):
        data_path(directory / f"frame_{index:03d}.jpg", kind="file")
    columns = min(4, len(stamps))
    rows = math.ceil(len(stamps) / columns)
    tools.encode("-protocol_whitelist", "file", "-f", "image2", "-framerate", "1", "-start_number", "1",
                 "-i", str(data_path(directory / "frame_%03d.jpg")),
                 "-vf", f"tile={columns}x{rows}:nb_frames={len(stamps)}:margin=12:padding=8:color=0x222222",
                 "-frames:v", "1", "-update", "1", "-q:v", "3",
                 str(data_path(directory / "storyboard.jpg")), cwd=directory)


def _markdown(report: dict) -> str:
    video = report["video"]
    source = report["source"].replace("`", "\\`")
    lines = [
        "# 参考片拉片", "",
        f"{source} · {video['width']}×{video['height']} · {video['fps']} fps · {video['duration_seconds']:.3f} 秒",
        "",
        f"抽帧方式 {'场景变化' if report['method'] == 'scene' else '固定间隔'}，"
        f"候选 {report['candidate_count']}，总览收录 {len(report['frames'])} 张。",
        "", "[故事板总览](storyboard.jpg)", "",
        "| 序号 | 起点（秒） | 终点（秒） | 关键帧 |",
        "| --- | ---: | ---: | --- |",
    ]
    for index, frame in enumerate(report["frames"], 1):
        image = frame["image"]
        lines.append(f"| {index} | {frame['start_seconds']:.3f} | {frame['end_seconds']:.3f} | [{image}]({image}) |")
    return "\n".join(lines) + "\n"


def analyze_ref(layout: DataLayout, tools: MediaTools, identity: str, filename: str | None = None, *,
                mode: str = "scene", interval: float = 2.0, scene_threshold: float = 0.30,
                max_frames: int = 32) -> tuple[Path, dict]:
    if (mode not in ("scene", "interval") or not math.isfinite(interval) or interval < 0.000001
            or not 0 < scene_threshold < 1 or not 1 <= max_frames <= 64):
        raise ValueError("请检查抽帧方式、至少 1 微秒的间隔、0 到 1 之间的场景阈值和 1 至 64 张的总览上限。")
    source = _reference(layout, identity, filename)
    video, duration = _video_info(tools, source)
    stamps = _candidates(tools, source, f"eq(n,0)+gt(scene,{scene_threshold:.12g})") if mode == "scene" else []
    method = "scene" if len(stamps) > 1 else "interval"
    if method == "interval":
        ticks = round(Fraction(str(interval)) * 1_000_000)
        stamps = _candidates(tools, source, f"eq(n,0)+gt(floor(pts/{ticks}),floor(prev_pts/{ticks}))")
    if not stamps:
        raise ValueError("参考片未解码出可用图像。")
    count = min(len(stamps), max_frames)
    indices = [index * (len(stamps) - 1) // (count - 1) for index in range(count)] if count > 1 else [0]
    frames = []
    for number, index in enumerate(indices, 1):
        end = Fraction(stamps[index + 1], 1_000_000) if index + 1 < len(stamps) else duration
        frames.append({"start_seconds": stamps[index] / 1_000_000, "end_seconds": round(float(end), 6),
                       "image": f"frame_{number:03d}.jpg"})
    report = {"source": f"refs/{source.name}", "video": video, "method": method, "requested_mode": mode,
              "scene_threshold": scene_threshold, "interval_seconds": interval, "storyboard": "storyboard.jpg",
              "candidate_count": len(stamps), "frames": frames}
    home = layout.at(EPISODES, identity, "ref_analysis")
    home.mkdir(exist_ok=True)
    output = data_path(home / uuid4().hex[:12])
    with new_directory(output):
        _extract(tools, source, output, [stamps[index] for index in indices])
        for name, content in (("ref_breakdown.json", json_text(report)), ("ref_breakdown.md", _markdown(report))):
            with data_path(output / name).open("x", encoding="utf-8", newline="\n") as file:
                file.write(content)
    return output, report
