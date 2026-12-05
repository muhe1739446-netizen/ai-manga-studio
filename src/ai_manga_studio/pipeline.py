import json
from pathlib import Path
from uuid import uuid4

from .draft_bundle import draft_name, install, write_bundle
from .episode import Episode, read_episode
from .fixtures import FIXTURE_EPISODE, generate_fixtures, initialize_episode
from .jianying import TARGET_VERSION, TRACK_TYPES
from .media import MediaTools, conform_inputs, render_cover, render_mp4, verify_inputs, verify_mp4
from .paths import EPISODES, EXPORTS, DataLayout, data_path, json_text, new_directory


REPORT = "validation.json"


def render_episode(layout: DataLayout, tools: MediaTools, episode: Episode) -> tuple[Path, dict]:
    if episode.schema_version == 1:
        verify_inputs(tools, episode)
    run_id = uuid4().hex[:12]
    export = layout.at(EXPORTS, episode.id, run_id)
    export.parent.mkdir(exist_ok=True)
    with new_directory(export):
        if episode.schema_version == 2:
            episode = conform_inputs(tools, episode, export)
            verify_inputs(tools, episode)
        mp4 = render_mp4(tools, episode, export)
        duration = write_bundle(episode, export / draft_name(run_id), lambda path: render_cover(tools, mp4, path))
        measured = verify_mp4(tools, episode, mp4, duration)
        report = {
            "episode_id": episode.id, "run_id": run_id, "episode_sha256": episode.manifest_sha256,
            "episode_frames": episode.duration_frames, "jianying_target_version": TARGET_VERSION,
            "track_types": list(TRACK_TYPES), **measured,
        }
        if episode.schema_version == 2:
            report["shot_versions"] = {shot.id: shot.active_version for shot in episode.shots}
        with data_path(export / REPORT).open("x", encoding="utf-8", newline="\n") as file:
            file.write(json_text(report))
    return export, report


def build_test(layout: DataLayout) -> tuple[Path, dict]:
    layout.initialize()
    episode = initialize_episode(layout)
    tools = MediaTools.detect(layout.root)
    generate_fixtures(tools, layout, episode)
    return render_episode(layout, tools, episode)


def install_verified_test(layout: DataLayout, run_id: str, draft_root: Path) -> Path:
    name = draft_name(run_id)
    export = layout.at(EXPORTS, FIXTURE_EPISODE, run_id, kind="dir")
    report = json.loads(data_path(export / REPORT, kind="file").read_text(encoding="utf-8"))
    episode = read_episode(layout.at(EPISODES, FIXTURE_EPISODE, "episode.json", kind="file"))
    if (report["run_id"] != run_id or report["episode_id"] != FIXTURE_EPISODE
            or report["episode_sha256"] != episode.manifest_sha256 or report["draft_duration_us"] != episode.duration_us
            or not 0 <= report["absolute_error_frames"] <= 1):
        raise ValueError("导出核验记录与当前 episode.json 不一致，请先重新导出。")
    return install(episode, export / name, draft_root, run_id)
