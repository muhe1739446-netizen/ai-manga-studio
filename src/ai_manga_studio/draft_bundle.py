import json
import re
import shutil
import time
from collections.abc import Callable
from pathlib import Path
from uuid import uuid4

from .episode import Episode
from .jianying import build_content, verify_content
from .paths import IsolationError, checked_i_path, data_path, json_text, new_directory, remove_created_child


TEST_PREFIX = "[漫剧剪辑测试] Phase1-"
MARKER = ".ai-manga-studio-test.json"
COVER = "draft_cover.jpg"
CONTENT = "draft_content.json"
META = "draft_meta_info.json"


def draft_name(run_id: str) -> str:
    if not re.fullmatch(r"[a-f0-9]{12}", run_id):
        raise ValueError("测试草稿需要 12 位十六进制导出编号。")
    return TEST_PREFIX + run_id


def _read(path: Path) -> dict:
    return json.loads(checked_i_path(path, kind="file").read_text(encoding="utf-8"))


def _write(path: Path, value: object) -> None:
    with checked_i_path(path).open("x", encoding="utf-8", newline="\n") as file:
        file.write(json_text(value))


def _marker(target: Path) -> dict:
    return {"owner": "ai-manga-studio/phase1", "directory": target.as_posix()}


def write_bundle(episode: Episode, target: Path, write_cover: Callable[[Path], None], *, installed: bool = False) -> int:
    project_id, timeline_id = (str(uuid4()).upper() for _ in range(2))
    now = time.time_ns() // 1000
    content = build_content(episode, timeline_id, now)
    verify_content(content, episode)
    meta = {
        "draft_id": project_id, "draft_name": target.name, "draft_cover": COVER,
        "draft_fold_path": target.as_posix(), "draft_root_path": target.parent.as_posix(),
        "draft_is_invisible": False, "draft_need_rename_folder": False, "draft_is_infinite_canvas_draft": False,
        "draft_new_version": content["new_version"], "draft_type": "", "draft_cloud_materials": [],
        "draft_materials": [{"type": kind, "value": []} for kind in (0, 1, 2, 3, 6, 7, 8)],
        "draft_materials_copied_info": [], "draft_segment_extra_info": [],
        "tm_draft_create": now, "tm_draft_modified": now, "tm_draft_removed": 0, "tm_duration": content["duration"],
    }
    project = {
        "id": project_id, "version": 0, "main_timeline_id": timeline_id, "create_time": now, "update_time": now,
        "config": {"color_space": -1, "hdr_vivid": False, "mixed_track_mode_on": False,
                   "render_index_track_mode_on": False, "use_float_render": False},
        "timelines": [{"id": timeline_id, "name": content["name"], "is_marked_delete": False,
                       "create_time": now, "update_time": now}],
    }

    with new_directory(target):
        if installed:
            _write(target / MARKER, _marker(target))
        timeline = target / "Timelines" / timeline_id
        timeline.mkdir(parents=True, exist_ok=False)
        write_cover(target / COVER)
        shutil.copyfile(checked_i_path(target / COVER, kind="file"), checked_i_path(timeline / COVER))
        for folder in (target, timeline):
            _write(folder / CONTENT, content)
            _write(folder / "template-2.tmp", content)
        _write(target / "Timelines" / "project.json", project)
        _write(target / "timeline_layout.json", {
            "activeTimeline": timeline_id, "layoutOrientation": 1,
            "dockItems": [{"dockIndex": 0, "ratio": 1, "timelineIds": [timeline_id], "timelineNames": [content["name"]]}],
        })
        _write(target / "draft_agency_config.json", {
            "is_auto_agency_enabled": False, "is_auto_agency_popup": False, "is_single_agency_mode": False,
            "marterials": None, "use_converter": False, "video_resolution": 720,
        })
        _write(target / "draft_virtual_store.json", {
            "draft_materials": [], "draft_virtual_store": [{"type": kind, "value": []} for kind in (0, 1, 2)],
        })
        seconds = now // 1_000_000
        with checked_i_path(target / "draft_settings").open("x", encoding="utf-8", newline="\n") as ini:
            ini.write(f"[General]\ndraft_create_time={seconds}\nenable10bit=false\ndraft_last_edit_time={seconds}\n"
                      "real_edit_seconds=0\nreal_edit_keys=0\n")
        # Publish the discovery file after all other files have been closed.
        staged_meta = target / ".draft_meta_info.tmp"
        _write(staged_meta, meta)
        checked_i_path(staged_meta, kind="file").rename(checked_i_path(target / META))
        return verify_bundle(episode, target)


def verify_bundle(episode: Episode, target: Path) -> int:
    content, meta = _read(target / CONTENT), _read(target / META)
    duration = verify_content(content, episode)
    project = _read(target / "Timelines" / "project.json")
    layout = _read(target / "timeline_layout.json")
    timeline_id = project["main_timeline_id"]
    identities = (project["id"], timeline_id)
    if not all(re.fullmatch(r"[0-9A-F]{8}(?:-[0-9A-F]{4}){3}-[0-9A-F]{12}", value) for value in identities):
        raise ValueError("草稿工程和主时间线必须有有效的 UUID。")
    if (project["id"] != meta["draft_id"] or timeline_id == project["id"] or timeline_id != content["id"]
            or [entry["id"] for entry in project["timelines"]] != [timeline_id]
            or layout["activeTimeline"] != timeline_id or layout["dockItems"][0]["timelineIds"] != [timeline_id]):
        raise ValueError("草稿元信息、工程、布局和主时间线 ID 不一致。")
    if (meta["tm_duration"] != duration or meta["draft_cover"] != COVER or meta["draft_name"] != target.name
            or meta["draft_fold_path"] != target.as_posix() or meta["draft_root_path"] != target.parent.as_posix()):
        raise ValueError("草稿元信息路径或时长与实际草稿不符。")
    for folder in (target, target / "Timelines" / timeline_id):
        if _read(folder / CONTENT) != content or _read(folder / "template-2.tmp") != content:
            raise ValueError("草稿的兼容内容副本和主时间线不一致。")
        with checked_i_path(folder / COVER, kind="file").open("rb") as image:
            if image.read(2) != b"\xff\xd8":
                raise ValueError("草稿封面须为 JPEG。")
    return duration


def _installation_target(root: Path, run_id: str) -> Path:
    name = draft_name(run_id)
    root = checked_i_path(root, kind="dir")
    for folder in (root, *root.parents):
        if any(checked_i_path(folder / key).exists() for key in (META, CONTENT, "draft_info.json")):
            raise IsolationError("剪映草稿根目录不能位于已有草稿内部。")
    return checked_i_path(root / name)


def install(episode: Episode, preview: Path, draft_root: Path, run_id: str) -> Path:
    target = _installation_target(draft_root, run_id)
    if target.exists():
        raise FileExistsError(f"测试目录已存在，未覆盖：{target}")
    preview = data_path(preview, kind="dir")
    verify_bundle(episode, preview)
    cover = data_path(preview / COVER, kind="file")
    write_bundle(episode, target, lambda path: shutil.copyfile(cover, checked_i_path(path)), installed=True)
    return target


def clean(draft_root: Path, run_id: str) -> bool:
    target = _installation_target(draft_root, run_id)
    if not target.exists():
        return False
    try:
        marker = _read(target / MARKER)
    except FileNotFoundError as error:
        raise IsolationError(f"目录缺少本工具安装标记：{target}") from error
    if (not isinstance(marker, dict) or marker.get("owner") != _marker(target)["owner"]
            or not isinstance(marker.get("directory"), str) or Path(marker["directory"]) != target):
        raise IsolationError(f"测试目录安装标记不匹配：{target}")
    remove_created_child(target.parent, target)
    return True
