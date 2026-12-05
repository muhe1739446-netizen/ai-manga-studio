import json
import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path

from .browser_runner import BrowserReceipt, BrowserRunner, check_browser_interlock, provider_job_id
from .characters import inspect_image, load_character
from .episode import (IMAGE_MIME_TYPES, EpisodeConflict, Shot, activate_version, episode_id, load_episode,
                      promote_episode, shot_id, version_id, write_episode)
from .media import MediaTools
from .paths import EPISODES, QUEUE, DataLayout, data_lock, data_path, file_sha256
from .providers import (ASSET_KINDS, IMAGE_KIND, VIDEO_KIND, Artifact, ChatGPTImageProvider, MuseVideoProvider,
                        read_capabilities)
from .queue import AMBIGUOUS_SUBMISSION, Task, TaskQueue
from .tts_isolated import dialogue_frames


ASSET_FIELDS = {IMAGE_KIND: "first_frame_path", VIDEO_KIND: "video_path"}
ASSET_DIRECTORIES = {IMAGE_KIND: "frames", VIDEO_KIND: "videos"}
ASSET_SUFFIXES = {IMAGE_KIND: IMAGE_MIME_TYPES.keys(), VIDEO_KIND: {".mp4"}}
TASK_SCHEMA = 1


def _queue_lock(layout: DataLayout):
    directory = layout.at(QUEUE)
    directory.mkdir(parents=True, exist_ok=True)
    return data_lock(directory / ".phase2b.lock", wait=False)


def _manifest(layout: DataLayout, identity: str) -> Path:
    return layout.at(EPISODES, episode_id(identity), "episode.json", kind="file")


def _has_file(path: Path | None) -> bool:
    return path is not None and data_path(path).is_file()


def _next_rework(spec: dict, shot: Shot) -> str:
    versions = spec["versions"]
    source = shot.version
    for name, entry in versions.items():
        if (entry.get("rework_from") == shot.active_version and entry.get("rework_note") == source.review_note
                and shot.versions[name].audio_path == source.audio_path):
            return name
    name = version_id(f"v{max(int(key[1:]) for key in versions) + 1}")
    versions[name] = {"audio_path": versions[shot.active_version]["audio_path"],
                      "rework_from": shot.active_version, "rework_note": source.review_note}
    return name


def _references(layout: DataLayout, spec: dict, shot: Shot, cache: dict) -> tuple[list[dict], str]:
    cast = spec.get("character_ids", [shot.dialogue.character_id])
    if not isinstance(cast, list) or not cast or shot.dialogue.character_id not in cast:
        raise ValueError(f"镜头 {shot.id} 的 character_ids 须包含对白角色。")
    ids = list(dict.fromkeys(shot_id(name) for name in cast))
    cards, descriptions = [], []
    for name in ids:
        if name not in cache:
            cache[name] = load_character(layout, name)
        character = cache[name]
        descriptions.append(f"{character.name}（{character.outfit}）")
        for card in character.references:
            image = card.image
            cards.append({"character_id": name, "role": card.role, "path": str(image.path),
                          "sha256": image.sha256, "format": image.format, "width": image.width, "height": image.height})
    return cards, "、".join(descriptions)


def _prompt(spec: dict, name: str, fallback: str, cast: str, note: str) -> str:
    prompt = spec.get(name, fallback)
    if not isinstance(prompt, str) or not prompt.strip() or "\0" in prompt:
        raise ValueError(f"镜头 {spec['id']} 的 {name} 须为非空文字。")
    lines = [prompt.strip(), f"角色和服装参考：{cast}"]
    if note:
        lines.append(f"返工意见：{note}")
    return "\n".join(lines)


def enqueue_episode(layout: DataLayout, tools: MediaTools, identity: str, *, only_rework: bool = False) -> tuple[Task, ...]:
    with _queue_lock(layout):
        queue = TaskQueue(layout)
        manifest = _manifest(layout, identity)
        document, episode = load_episode(manifest)
        promote_episode(document, episode)
        changed = False
        tasks = []
        characters = {}
        for spec, shot in zip(document["shots"], episode.shots, strict=True):
            shot_id(shot.id)
            selected = shot.version
            if only_rework:
                if selected.review_status != "rework":
                    continue
                version = _next_rework(spec, shot)
                entry = spec["versions"][version]
                if entry.get("review_status", "pending") != "pending":
                    continue
                activate_version(spec, version)
                changed = True
                image_path = None
            else:
                if selected.review_status != "pending" or _has_file(selected.video_path):
                    continue
                version = shot.active_version
                entry = spec["versions"][version]
                image_path = selected.first_frame_path
            if "asset_tasks" in entry:
                tasks.extend(queue.get(key) for key in entry["asset_tasks"].values())
                continue

            frames = shot.frames.length
            audio = selected.audio_path
            if dialogue_frames(tools, audio) != shot.dialogue.frames.length:
                raise ValueError(f"镜头 {shot.id} 的配音帧数未同步，请先运行 sync-tts。")
            references, cast = _references(layout, spec, shot, characters)
            note = entry.get("rework_note", "")
            spec["target_frames"] = frames
            common = {"schema_version": TASK_SCHEMA, "episode_id": identity, "shot_id": shot.id,
                      "version": version, "target_frames": frames,
                      "audio_path": str(audio), "audio_sha256": file_sha256(audio),
                      "dialogue_frames": shot.dialogue.frames.length, "references": references,
                      "review_note": note, "rework_from": entry.get("rework_from")}
            binding = {}
            first_frame = None
            if _has_file(image_path):
                image = inspect_image(image_path, first_frame=True)
                first_frame = {"path": str(image.path), "sha256": image.sha256}
            else:
                image_task = queue.enqueue(IMAGE_KIND, {**common, "prompt": _prompt(
                    spec, "image_prompt", f"生成 16:9 漫剧分镜首帧。画面内容：{shot.subtitle.text}", cast, note)})
                binding[IMAGE_KIND] = image_task.input_hash
                tasks.append(image_task)
            video_task = queue.enqueue(VIDEO_KIND, {**common, "first_frame": first_frame, "image_task": binding.get(IMAGE_KIND),
                                                   "prompt": _prompt(spec, "video_prompt", shot.subtitle.text, cast, note)})
            binding[VIDEO_KIND] = video_task.input_hash
            tasks.append(video_task)
            entry["asset_tasks"] = binding
            changed = True
        if changed:
            # Until this write, orphaned SQLite entries have no authority to launch.
            write_episode(manifest, document, episode.manifest_sha256)
        return tuple(tasks)


def _bound_version(document: dict, task: Task, inputs: dict) -> tuple[dict, dict] | None:
    for spec in document["shots"]:
        if spec["id"] != inputs["shot_id"] or spec.get("active_version", "v1") != inputs["version"]:
            continue
        versions = spec.get("versions", {})
        entry = versions.get(inputs["version"], {})
        if source := inputs["rework_from"]:
            original = versions.get(source, {})
            if original.get("review_status") != "rework" or original.get("review_note") != inputs["review_note"]:
                return None
        if entry.get("asset_tasks", {}).get(task.kind) == task.input_hash:
            return spec, entry
    return None


def _pending(spec: dict, entry: dict) -> bool:
    return entry.get("review_status", spec.get("review_status", "pending")) == "pending"


def _check_timing(spec: dict, inputs: dict) -> None:
    if (spec["end_frame"] - spec["start_frame"] != inputs["target_frames"] or
            spec["dialogue"]["end_frame"] - spec["dialogue"]["start_frame"] != inputs["dialogue_frames"]):
        raise EpisodeConflict("配音或镜头帧长已变更，请核对已入队版本。")


def _checked_asset(record: dict) -> Path:
    path = data_path(Path(record["path"]), kind="file")
    if file_sha256(path) != record["sha256"]:
        raise ValueError(f"已登记输入或产物的 SHA-256 已变更：{path}")
    return path


class _Paused(RuntimeError):
    pass


@dataclass(frozen=True)
class RunResult:
    verified: tuple[Task, ...]
    stopped: Task | None = None
    detail: str | None = None


class AssetPipeline:
    def __init__(self, layout: DataLayout, tools: MediaTools, runner: BrowserRunner, sites: dict | None = None):
        sites = sites or {}
        self.layout = layout
        self.runner = runner
        self.image = ChatGPTImageProvider(runner, sites.get(IMAGE_KIND))
        self.video = MuseVideoProvider(runner, tools, sites.get(VIDEO_KIND))
        self.queue = TaskQueue(layout)

    def run_queue(self, identity: str | None = None, *, only_rework: bool = False) -> RunResult:
        if identity is not None:
            _manifest(self.layout, identity)
        verified = []
        with _queue_lock(self.layout):
            self.queue.pause_expired()
            for task in self.queue.list_tasks(*ASSET_KINDS):
                inputs = json.loads(task.inputs_json)
                if (inputs.get("schema_version") != TASK_SCHEMA or task.status == "verified"
                        or (identity is not None and inputs["episode_id"] != identity)
                        or (only_rework and inputs["rework_from"] is None)):
                    continue
                path = _manifest(self.layout, inputs["episode_id"])
                document, _ = load_episode(path)
                bound = _bound_version(document, task, inputs)
                if bound is None:
                    continue
                spec, entry = bound
                applied = task.artifact_path and entry.get(ASSET_FIELDS[task.kind]) == self._relative(path, task.artifact_path)
                if not _pending(spec, entry) and not applied:
                    continue
                if task.status == "paused":
                    return RunResult(tuple(verified), task, task.pause_reason)
                if task.execution_mode is not None and task.execution_mode != self.runner.mode:
                    return RunResult(tuple(verified), task, "execution_mode_mismatch")
                try:
                    self._run_task(path, task, inputs)
                except _Paused as error:
                    return RunResult(tuple(verified), self.queue.get(task.input_hash), str(error))
                updated = self.queue.get(task.input_hash)
                if updated.status != "verified":
                    return RunResult(tuple(verified), updated)
                verified.append(updated)
        return RunResult(tuple(verified))

    def _pause(self, task: Task, reason: str, *, receipt: BrowserReceipt | None = None, detail: str = "") -> None:
        payload = receipt.payload if receipt is not None else {}
        self.queue.pause(task.input_hash, reason, submission_not_attempted=payload.get("submission_not_attempted", False),
                         space_id=payload.get("space_id", task.space_id))
        raise _Paused(detail or reason)

    def _receipt(self, task: Task, receipt: BrowserReceipt) -> Task:
        key = task.input_hash
        if (job := receipt.payload.get("provider_job_id")) is not None:
            try:
                recorded = self.queue.record_provider_job(key, job)
            except sqlite3.IntegrityError:
                recorded = False
            if not recorded:
                self._pause(task, "provider_receipt_conflict", receipt=receipt)
            task = self.queue.get(key)
        if receipt.status != "ok":
            reason = receipt.status
            if (reason in ("timeout", "error") and task.status == "submitted" and task.provider_job_id is None
                    and not receipt.payload.get("submission_not_attempted")):
                reason = AMBIGUOUS_SUBMISSION
            self._pause(task, reason, receipt=receipt)
        return task

    def _advance(self, task: Task, stage: str) -> Task:
        if not self.queue.advance(task.input_hash, stage):
            current = self.queue.get(task.input_hash)
            raise _Paused(current.pause_reason or f"任务无法推进到 {stage}。")
        return self.queue.get(task.input_hash)

    def _submission_options(self, manifest: Path, spec: dict, entry: dict, task: Task, inputs: dict) -> dict:
        _check_timing(spec, inputs)
        audio = _checked_asset({"path": inputs["audio_path"], "sha256": inputs["audio_sha256"]})
        if audio != manifest.parent / entry["audio_path"]:
            raise EpisodeConflict("配音路径已变更，请核对已入队版本。")
        field = ASSET_FIELDS[task.kind]
        if entry.get(field) and _has_file(manifest.parent / entry[field]):
            raise EpisodeConflict("已入队版本已有画面文件，请先核对该镜。")
        refs = [_checked_asset(card).as_posix() for card in inputs["references"]]
        capabilities = read_capabilities(self.layout, self.runner, self.video.site)
        tier = capabilities.duration_for(inputs["target_frames"])
        options = {"prompt": inputs["prompt"], "references": refs}
        if task.kind == VIDEO_KIND:
            if inputs["image_task"] is not None:
                image = self.queue.get(inputs["image_task"])
                if (image.kind != IMAGE_KIND or image.status != "verified" or image.execution_mode != self.runner.mode
                        or not image.artifact_path or not image.artifact_sha256
                        or entry.get("first_frame_path") != self._relative(manifest, image.artifact_path)):
                    raise ValueError("视频任务需要本模式已核验并写回分集的首帧。")
                frame = {"path": image.artifact_path, "sha256": image.artifact_sha256}
            else:
                frame = inputs["first_frame"]
                if entry.get("first_frame_path") != self._relative(manifest, frame["path"]):
                    raise EpisodeConflict("首帧路径已变更，请核对已入队版本。")
            options.update(first_frame=_checked_asset(frame).as_posix(), duration_seconds=tier,
                           target_frames=inputs["target_frames"],
                           references=refs if capabilities.multi_reference else [])
        return options

    def _run_task(self, path: Path, task: Task, inputs: dict) -> None:
        provider = self.image if task.kind == IMAGE_KIND else self.video
        if task.status == "pending":
            # Review and TTS use the same episode lock when saving. Claim only after
            # we confirm that the selected version is still eligible to submit.
            with data_lock(path.with_name(".episode.lock")):
                doc, _ = load_episode(path)
                bound = _bound_version(doc, task, inputs)
                if bound is None or not _pending(*bound):
                    return
                options = self._submission_options(path, *bound, task, inputs)

                def claim() -> None:
                    if not self.queue.claim_submission(task.input_hash, execution_mode=self.runner.mode):
                        raise _Paused("任务已被领取，当前轮不提交。")

                receipt = provider.perform("submit", task.input_hash, space_id=task.space_id, before_launch=claim, **options)
                task = self._receipt(self.queue.get(task.input_hash), receipt)
        if task.status == "submitted":
            if task.provider_job_id is None:
                self._pause(task, AMBIGUOUS_SUBMISSION)
            task = self._advance(task, "running")
        if task.status == "running":
            receipt = provider.perform("poll", task.input_hash, job_id=task.provider_job_id, space_id=task.space_id)
            self._receipt(task, receipt)
            ready = receipt.payload.get("ready")
            if type(ready) is not bool:
                self._pause(task, "selector_changed")
            if not ready:
                return
            task = self._advance(task, "downloading")
        if task.status == "downloading":
            try:
                target = Path(task.artifact_path) if task.artifact_path else None
                published = target is not None and _has_file(self._destination(path, task, inputs, target.suffix, stored=target))
            except (OSError, ValueError) as error:
                self._pause(task, "artifact_validation_failed", detail=str(error))
            if not published:
                receipt = provider.perform("download", task.input_hash, job_id=task.provider_job_id, space_id=task.space_id,
                                           **({"target_frames": inputs["target_frames"]} if task.kind == VIDEO_KIND else {}))
                self._receipt(task, receipt)
                try:
                    artifact = (self.image.prepare_image(receipt) if task.kind == IMAGE_KIND else
                                self.video.prepare_video(receipt, inputs["target_frames"]))
                    target = self._publish(path, task, inputs, artifact)
                except (OSError, ValueError, RuntimeError) as error:
                    self._pause(task, "artifact_validation_failed", detail=str(error))
            try:
                digest = self.queue.get(task.input_hash).artifact_sha256
                _checked_asset({"path": str(target), "sha256": digest})
                self._apply(path, task, inputs, target)
            except (OSError, ValueError) as error:
                self._pause(task, "episode_writeback_failed", detail=str(error))
            self._advance(task, "verified")

    @staticmethod
    def _relative(manifest: Path, artifact: str | Path) -> str:
        return data_path(Path(artifact)).relative_to(manifest.parent).as_posix()

    @staticmethod
    def _destination(manifest: Path, task: Task, inputs: dict, suffix: str, *, stored: Path | None = None) -> Path:
        if suffix not in ASSET_SUFFIXES[task.kind] or not re.fullmatch(r"[0-9a-f]{64}", task.input_hash):
            raise ValueError("已核验素材的路径或后缀无效。")
        target = data_path(manifest.parent / ASSET_DIRECTORIES[task.kind] / shot_id(inputs["shot_id"])
                           / version_id(inputs["version"]) / f"{task.input_hash}{suffix}")
        if stored is not None and stored != target:
            raise ValueError("登记的产物路径与该镜头版本不符。")
        return target

    def _publish(self, path: Path, task: Task, inputs: dict, artifact: Artifact) -> Path:
        target = self._destination(path, task, inputs, artifact.path.suffix.lower())
        source = _checked_asset({"path": str(artifact.path), "sha256": artifact.sha256})
        target.parent.mkdir(parents=True, exist_ok=True)
        if not self.queue.prepare_artifact(task.input_hash, str(target), artifact.sha256):
            raise ValueError("下载验证结果与队列已登记的产物不一致。")
        try:
            source.rename(data_path(target))
        except FileExistsError:
            _checked_asset({"path": str(target), "sha256": artifact.sha256})
        return target

    def _apply(self, manifest: Path, task: Task, inputs: dict, target: Path) -> None:
        document, episode = load_episode(manifest)
        bound = _bound_version(document, task, inputs)
        if bound is None:
            raise EpisodeConflict("镜头版本已切换，产物已保留，等待核对后回写。")
        spec, entry = bound
        _check_timing(spec, inputs)
        field = ASSET_FIELDS[task.kind]
        value = self._relative(manifest, target)
        if entry.get(field) == value:
            return
        if not _pending(spec, entry) or (entry.get(field) and _has_file(manifest.parent / entry[field])):
            raise EpisodeConflict("镜头已审片或已有画面文件，需核对后回写。")
        entry[field] = value
        write_episode(manifest, document, episode.manifest_sha256)


def resume_task(layout: DataLayout, input_hash: str, *, job_id: str | None = None, confirm_ego_idle: bool = False) -> Task:
    with _queue_lock(layout):
        queue = TaskQueue(layout)
        task = queue.get(input_hash)
        if task.kind not in ASSET_KINDS or task.status != "paused":
            raise ValueError("仅可恢复已暂停的 Phase 2B 任务。")
        if task.execution_mode == "live" or confirm_ego_idle:
            check_browser_interlock(layout, input_hash, confirm_idle=confirm_ego_idle)
        if job_id is not None and not queue.record_provider_job(input_hash, provider_job_id(job_id)):
            raise ValueError("提供的服务端任务 ID 与队列回执不符。")
        if not queue.resume(input_hash):
            raise ValueError("提交状态未知，请人工核对并补录已存在的服务端任务 ID。")
        return queue.get(input_hash)
