import json
from pathlib import Path
from uuid import uuid4

from .episode import FPS, HEIGHT, WIDTH, Episode, FrameRange
from .paths import data_path


TARGET_VERSION = "12.0.0.14951"
TRACK_TYPES = ("video", "audio", "audio", "text")
CANVAS = {"width": WIDTH, "height": HEIGHT, "ratio": "16:9"}


def _id() -> str:
    return str(uuid4()).upper()


def _track(kind: str, name: str) -> dict:
    return {"id": _id(), "type": kind, "name": name, "is_default_name": False,
            "attribute": 0, "flag": 0, "segments": []}


def _clip(y: float = 0.0) -> dict:
    return {"alpha": 1.0, "rotation": 0.0, "scale": {"x": 1.0, "y": 1.0},
            "flip": {"horizontal": False, "vertical": False}, "transform": {"x": 0.0, "y": y}}


def _segment(material: dict, timeline: FrameRange, index: int, *, volume: float, extras: list[str]) -> dict:
    kind = material["type"]
    return {
        "id": _id(), "material_id": material["id"], "extra_material_refs": extras,
        "target_timerange": timeline.timerange_us(),
        "source_timerange": None if kind == "text" else FrameRange(0, timeline.length).timerange_us(),
        "render_timerange": {"start": 0, "duration": 0},
        "visible": True, "reverse": False, "speed": 1.0, "volume": volume, "last_nonzero_volume": volume or 1.0,
        "track_attribute": 0, "track_render_index": 0, "render_index": index,
        "clip": None if kind == "extract_music" else _clip(-0.79 if kind == "text" else 0.0),
        "uniform_scale": {"on": True, "value": 1.0}, "hdr_settings": None,
        "common_keyframes": [], "keyframe_refs": [], "is_tone_modify": False,
        "enable_adjust": True, "enable_lut": True,
    }


def _media_material(path: Path, length: int, *, video: bool) -> dict:
    identity = _id()
    material = {
        "id": identity, "local_material_id": identity, "path": data_path(path, kind="file").as_posix(),
        "duration": FrameRange(0, length).timerange_us()["duration"], "category_name": "local", "category_id": "",
    }
    if video:
        material.update({
            "type": "video", "material_id": identity, "material_name": path.name, "media_path": "",
            "width": WIDTH, "height": HEIGHT, "has_audio": False, "audio_fade": None, "check_flag": 63487,
            "crop_ratio": "free", "crop_scale": 1.0,
            "crop": {"upper_left_x": 0.0, "upper_left_y": 0.0, "upper_right_x": 1.0, "upper_right_y": 0.0,
                     "lower_left_x": 0.0, "lower_left_y": 1.0, "lower_right_x": 1.0, "lower_right_y": 1.0},
        })
    else:
        material.update({"type": "extract_music", "music_id": identity, "name": path.name,
                         "source_platform": 0, "app_id": 0, "check_flag": 3,
                         "copyright_limit_type": "none", "effect_id": "", "formula_id": "", "wave_points": []})
    return material


def _text_material(text: str) -> dict:
    styled = {"text": text, "styles": [{
        "range": [0, len(text.encode("utf-16-le")) // 2], "size": 9.0,
        "bold": False, "italic": False, "underline": False,
        "fill": {"alpha": 1.0, "content": {"render_type": "solid", "solid": {"alpha": 1.0, "color": [1, 1, 1]}}},
        "strokes": [{"width": 0.06, "content": {"render_type": "solid", "solid": {"alpha": 1.0, "color": [0, 0, 0]}}}],
    }]}
    return {"id": _id(), "type": "text", "content": json.dumps(styled, ensure_ascii=False),
            "alignment": 1, "typesetting": 0, "check_flag": 15, "global_alpha": 1.0,
            "letter_spacing": 0.0, "line_spacing": 0.02, "line_feed": 1, "line_max_width": 0.8,
            "force_apply_line_max_width": False}


def build_content(episode: Episode, timeline_id: str, time_us: int) -> dict:
    tracks = [_track(kind, name) for kind, name in zip(TRACK_TYPES, ("画面", "对白配音", "BGM", "字幕"), strict=True)]
    # The empty buckets match the editor's compatibility schema.
    buckets = (
        "ai_translates audio_balances audio_effects audio_fades audio_track_indexes audios beats canvases chromas "
        "color_curves digital_humans drafts effects flowers green_screens handwrites hsl images log_color_wheels "
        "loudnesses manual_deformations masks material_animations material_colors multi_language_refs placeholders "
        "plugin_effects primary_color_wheels realtime_denoises shapes smart_crops smart_relights sound_channel_mappings "
        "speeds stickers tail_leaders text_templates texts time_marks transitions video_effects video_trackings videos "
        "vocal_beautifys vocal_separations"
    )
    materials = {bucket: [] for bucket in buckets.split()}

    def add_media(track: int, path: Path, frames: FrameRange, volume: float) -> None:
        video = track == 0
        material = _media_material(path, frames.length, video=video)
        materials["videos" if video else "audios"].append(material)
        speed = {"id": _id(), "type": "speed", "mode": 0, "speed": 1.0, "curve_speed": None}
        materials["speeds"].append(speed)
        tracks[track]["segments"].append(_segment(material, frames, track, volume=volume, extras=[speed["id"]]))

    for shot in episode.shots:
        add_media(0, shot.path, shot.frames, 0.0)
        add_media(1, shot.dialogue.path, shot.dialogue.frames, 1.0)
        material = _text_material(shot.subtitle.text)
        materials["texts"].append(material)
        tracks[3]["segments"].append(_segment(material, shot.subtitle.frames, 14000, volume=1.0, extras=[]))
    add_media(2, episode.bgm.path, episode.bgm.frames, episode.bgm.gain)

    # Mark the writer's compatibility schema so the desktop app can migrate it on save.
    platform = {"app_id": 3704, "app_source": "lv", "app_version": "5.9.0", "os": "windows"}
    return {
        "id": timeline_id, "name": "主时间线", "version": 360000, "new_version": "110.0.0", "source": "default",
        "platform": platform, "last_modified_platform": platform, "create_time": time_us, "update_time": time_us,
        "duration": episode.duration_us, "fps": float(FPS), "canvas_config": CANVAS.copy(), "color_space": 0,
        "render_index_track_mode_on": False, "free_render_index_mode_on": False,
        "config": {"maintrack_adsorb": True, "video_mute": False, "material_save_mode": 0,
                   "export_range": None, "subtitle_taskinfo": [], "lyrics_taskinfo": [], "system_font_list": [],
                   "subtitle_sync": True, "lyrics_sync": True, "attachment_info": []},
        "tracks": tracks, "materials": materials, "cover": None, "static_cover_image_path": "",
        "keyframes": {key: [] for key in ("adjusts", "audios", "effects", "filters", "handwrites", "stickers", "texts", "videos")},
        "keyframe_graph_list": [], "relationships": [], "group_container": None,
        "retouch_cover": None, "extra_info": None, "mutable_config": None, "time_marks": None,
    }


def verify_content(content: dict, episode: Episode) -> int:
    if content["canvas_config"] != CANVAS or content["fps"] != FPS or content["duration"] != episode.duration_us:
        raise ValueError("剪映画布、帧率或时长与 episode.json 不符。")
    tracks = content["tracks"]
    if tuple(track["type"] for track in tracks) != TRACK_TYPES:
        raise ValueError("剪映草稿必须是视频、对白、BGM、字幕四条独立轨道。")

    objects = [material for group in content["materials"].values() for material in group]
    materials = {material["id"]: material for material in objects}
    identifiers = [content["id"], *[track["id"] for track in tracks], *[material["id"] for material in objects],
                   *[segment["id"] for track in tracks for segment in track["segments"]]]
    if not all(identifiers) or len(set(identifiers)) != len(identifiers):
        raise ValueError("剪映草稿存在重复或空的轨道、片段或素材 ID。")

    expectations = (
        [(shot.frames, shot.path.as_posix(), 0.0) for shot in episode.shots],
        [(shot.dialogue.frames, shot.dialogue.path.as_posix(), 1.0) for shot in episode.shots],
        [(episode.bgm.frames, episode.bgm.path.as_posix(), episode.bgm.gain)],
        [(shot.subtitle.frames, shot.subtitle.text, 1.0) for shot in episode.shots],
    )
    references = []
    last_end = 0
    types = ("video", "extract_music", "extract_music", "text")
    for track, expected, kind in zip(tracks, expectations, types, strict=True):
        segments = track["segments"]
        if len(segments) != len(expected) or track["attribute"] != 0:
            raise ValueError("剪映草稿轨道的片段数或静音属性错误。")
        for segment, (frames, value, gain) in zip(segments, expected, strict=True):
            target = segment["target_timerange"]
            if target != frames.timerange_us() or segment["volume"] != gain:
                raise ValueError("剪影片段的目标时间或音量与 episode.json 不符。")
            last_end = max(last_end, target["start"] + target["duration"])
            primary = segment["material_id"]
            extra = segment["extra_material_refs"]
            references.extend([primary, *extra])
            material = materials.get(primary)
            if material is None or material.get("type") != kind:
                raise ValueError("剪影片段引用的素材不存在或类型不匹配。")
            if kind == "text":
                if json.loads(material["content"])["text"] != value or segment["source_timerange"] is not None or extra:
                    raise ValueError("剪映字幕需要独立的可编辑文本。")
            else:
                source = FrameRange(0, frames.length).timerange_us()
                if (material["path"] != value or material["duration"] != source["duration"]
                        or segment["source_timerange"] != source or len(extra) != 1
                        or materials.get(extra[0], {}).get("type") != "speed"):
                    raise ValueError("剪映的本地源素材、源时长或速度引用不匹配。")
                data_path(Path(value), kind="file")
    if len(references) != len(set(references)) or set(references) != materials.keys():
        raise ValueError("剪映素材和引用 ID 必须一一对应。")
    if last_end != content["duration"]:
        raise ValueError("剪映草稿总长与最后一个片段结束点不符。")
    return last_end
