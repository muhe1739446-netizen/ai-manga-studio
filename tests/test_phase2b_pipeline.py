import json
import sqlite3
import subprocess
from pathlib import Path

import pytest
from PIL import Image

import phase2b
from src.ai_manga_studio import asset_pipeline, browser_runner
from src.ai_manga_studio.asset_pipeline import AssetPipeline, enqueue_episode, resume_task
from src.ai_manga_studio.browser_runner import BrowserBusy, BrowserReceipt, BrowserRunner
from src.ai_manga_studio.characters import register_character
from src.ai_manga_studio.draft_bundle import CONTENT
from src.ai_manga_studio.episode import load_episode, read_episode, write_episode
from src.ai_manga_studio.media import MediaTools, normalize_downloaded_clip
from src.ai_manga_studio.paths import EPISODES, QUEUE, SCRATCH, file_sha256, json_text
from src.ai_manga_studio.providers import (GATE_SELECTORS, IMAGE_KIND, MOCK_CAPABILITIES, PROBE_SELECTORS, VIDEO_KIND,
                                           ChatGPTImageProvider, MockTransport, mock_reply, probe_muse,
                                           read_capabilities, read_site_config)
from src.ai_manga_studio.queue import AMBIGUOUS_SUBMISSION, SCHEMA, TaskQueue
from src.ai_manga_studio.review_server import ReviewServer


pytestmark = pytest.mark.usefixtures("isolated_browser_lock")
EPISODE = "phase2b-test"


@pytest.fixture
def make_episode(layout, synthetic_wav):
    def make(lengths=(19, 24)):
        path = layout.at(EPISODES, EPISODE, "episode.json")
        path.parent.mkdir()
        start = 0
        shots = []
        for number, length in enumerate(lengths, 1):
            voice = f"voice-{number}.wav"
            voice_frames = number + 3
            synthetic_wav(path.parent / voice, voice_frames * 1600 - 7)
            bounds = {"start_frame": start + 2, "end_frame": start + 2 + voice_frames}
            shots.append({"id": f"shot-{number}", "start_frame": start, "end_frame": start + length,
                          "target_frames": length, "active_version": "v1", "versions": {"v1": {"audio_path": voice}},
                          "dialogue": {**bounds, "character_id": "lan", "spoken_text": f"这是第 {number} 句。"},
                          "subtitle": {**bounds, "text": f"这是第 {number} 句。"}})
            start += length
        synthetic_wav(path.parent / "bgm.wav", 3200)
        document = {"schema_version": 2, "episode_id": EPISODE, "duration_frames": start,
                    "canvas": {"width": 1920, "height": 1080, "fps": 30}, "shots": shots,
                    "characters": [{"id": "lan", "name": "小岚"}],
                    "bgm": {"start_frame": 0, "end_frame": start, "audio_path": "bgm.wav", "gain": 0.20}}
        path.write_text(json_text(document), encoding="utf-8")
        return path, MediaTools.detect(layout.root)
    return make


@pytest.fixture
def queued(layout, make_episode, character_draft):
    path, tools = make_episode((19,))
    register_character(layout, "lan")
    image, video = enqueue_episode(layout, tools, EPISODE)
    return path, tools, image, video


def test_mock_cli_end_to_end_reworks_one_shot_and_exports_zero_frame_error(layout, make_episode, character_draft,
                                                                           monkeypatch, capsys):
    manifest, tools = make_episode()
    monkeypatch.setattr(phase2b, "DataLayout", lambda: layout)
    monkeypatch.setattr(browser_runner, "_process", lambda job: pytest.fail("--mock launched a real browser"))
    assert phase2b.main(["register-character", "lan"]) == 0
    assert phase2b.main(["probe-site", "--site", "muse", "--mock"]) == 0
    cache = json.loads(layout.at(QUEUE, "muse_capabilities.mock.json").read_bytes())
    assert cache["durations_seconds"] == [5, 10] and cache["mode"] == "mock"
    assert not layout.at(QUEUE, "muse_capabilities.json").exists()
    assert all(shot.path is None and shot.version.first_frame_path is None for shot in read_episode(manifest).shots)
    assert phase2b.main(["enqueue-episode", EPISODE]) == 0
    queue = TaskQueue(layout)
    initial = queue.list_tasks(IMAGE_KIND, VIDEO_KIND)
    assert len(initial) == 4
    assert phase2b.main(["enqueue-episode", EPISODE]) == 0
    assert queue.list_tasks(IMAGE_KIND, VIDEO_KIND) == initial
    assert phase2b.main(["run-queue", EPISODE, "--mock"]) == 0
    first = read_episode(manifest)
    for shot in first.shots:
        assert shot.version.first_frame_path.suffix == ".webp"
        assert shot.version.first_frame_path.parent.name == shot.path.parent.name == "v1"
        assert tools.probe(shot.path, count_frames=True)["streams"][0]["nb_read_frames"] == str(shot.frames.length)
    original = queue.list_tasks(IMAGE_KIND, VIDEO_KIND)
    assert all(task.status == "verified" and file_sha256(Path(task.artifact_path)) == task.artifact_sha256 for task in original)
    assert phase2b.main(["run-queue", EPISODE, "--mock"]) == 0
    assert queue.list_tasks(IMAGE_KIND, VIDEO_KIND) == original

    note = "脸部保持朝左。\n灯光加亮。"
    with ReviewServer(layout, EPISODE) as server:
        marked = server.update_shot("shot-1", "review", {"revision": first.manifest_sha256, "status": "rework", "note": note})
        server.update_shot("shot-2", "review", {"revision": marked.manifest_sha256, "status": "approved", "note": ""})
        assert phase2b.main(["enqueue-episode", EPISODE, "--only-rework"]) == 0
        scheduled = queue.list_tasks(IMAGE_KIND, VIDEO_KIND)
        assert scheduled[:4] == original and len(scheduled) == 6
        for task in scheduled[4:]:
            inputs = json.loads(task.inputs_json)
            assert (inputs["shot_id"], inputs["version"], inputs["review_note"]) == ("shot-1", "v2", note)
            assert note in inputs["prompt"]
        assert phase2b.main(["enqueue-episode", EPISODE, "--only-rework"]) == 0
        assert queue.list_tasks(IMAGE_KIND, VIDEO_KIND) == scheduled
        assert phase2b.main(["run-queue", EPISODE, "--mock", "--only-rework"]) == 0
        episode = read_episode(manifest)
        one, two = episode.shots
        assert one.active_version == "v2" and one.versions["v1"].review_note == note
        assert one.versions["v1"].video_path == first.shots[0].path
        assert one.path.parent.name == one.version.first_frame_path.parent.name == "v2"
        assert one.dialogue.path == first.shots[0].dialogue.path
        assert list(two.versions) == ["v1"] and two.version.review_status == "approved" and two.path == first.shots[1].path
        assert server.snapshot(episode)["shots"][0]["versions"]["v2"]["first-frame"]
        result = server.render(episode.manifest_sha256)

    report = result["report"]
    assert report["decoded_video_frames"] == report["episode_frames"] == 43
    assert report["absolute_error_frames"] == 0 and report["draft_duration_us"] == episode.duration_us
    assert report["shot_versions"] == {"shot-1": "v2", "shot-2": "v1"}
    draft = json.loads((Path(result["draft"]) / CONTENT).read_bytes())
    assert [track["type"] for track in draft["tracks"]] == ["video", "audio", "audio", "text"]
    assert Path(result["mp4"]).is_relative_to(layout.root) and Path(result["mp4"]).is_file()
    print(f"Phase 2B mock: {report['decoded_video_frames']} decoded frames, draft {report['draft_duration_us']} us, "
          f"{report['absolute_error_frames']} frame error")
    assert "本轮已核验并回写 2 项资产" in capsys.readouterr().out


@pytest.mark.parametrize("gate", ["needs_login", "captcha_blocked", "two_factor_blocked", "payment_blocked",
                                "quota_blocked", "selector_changed"])
def test_gates_pause_persistently_without_retry(layout, queued, gate):
    _, tools, image, video = queued
    calls = []

    def blocked(job):
        calls.append(job.request["operation"])
        assert TaskQueue(layout).get(image.input_hash).status == "submitted"
        return mock_reply(job, status=gate, submission_not_attempted=True, space_id=7)

    pipeline = AssetPipeline(layout, tools, BrowserRunner(layout, transport=blocked))
    first = pipeline.run_queue(EPISODE)
    assert first.stopped.status == "paused" and first.stopped.pause_reason == gate
    assert first.stopped.space_id == 7 and first.stopped.provider_job_id is None
    assert pipeline.run_queue(EPISODE).stopped == first.stopped
    assert pipeline.queue.get(video.input_hash).status == "pending" and calls == ["submit"]
    resumed = resume_task(layout, image.input_hash)
    assert resumed.status == "pending" and resumed.space_id == 7


def test_ambiguous_submit_requires_manual_receipt_and_resumes_without_submitting(layout, queued, monkeypatch, capsys):
    _, tools, image, _ = queued
    calls = []

    def lost_receipt(job):
        calls.append(job.request["operation"])
        assert job.request["operation"] == "submit"
        assert TaskQueue(layout).get(image.input_hash).status == "submitted"
        raise subprocess.TimeoutExpired(job.argv, job.timeout_seconds)

    paused = AssetPipeline(layout, tools, BrowserRunner(layout, transport=lost_receipt)).run_queue(EPISODE).stopped
    assert paused.status == "paused" and paused.pause_reason == AMBIGUOUS_SUBMISSION
    assert TaskQueue(layout).get(image.input_hash) == paused
    monkeypatch.setattr(phase2b, "DataLayout", lambda: layout)
    assert phase2b.main(["resume-task", image.input_hash]) == 1
    assert "补录已存在" in capsys.readouterr().err
    assert phase2b.main(["resume-task", image.input_hash, "--provider-job-id", "observed-image"]) == 0

    def poll(job):
        calls.append(job.request["operation"])
        assert job.request["provider_job_id"] == "observed-image"
        return mock_reply(job, ready=False)

    resumed = AssetPipeline(layout, tools, BrowserRunner(layout, transport=poll)).run_queue(EPISODE)
    assert resumed.stopped.status == "running" and calls == ["submit", "poll"]


def test_claim_lost_before_receipt_is_never_reclaimed(layout, queued):
    _, tools, image, _ = queued
    queue = TaskQueue(layout)
    assert queue.claim_submission(image.input_hash, execution_mode="mock")
    runner = BrowserRunner(layout, transport=lambda job: pytest.fail("lost submission was retried"))
    halted = AssetPipeline(layout, tools, runner).run_queue(EPISODE).stopped
    assert halted.status == "paused" and halted.pause_reason == AMBIGUOUS_SUBMISSION


def test_live_resume_requires_matching_interlock_confirmation(layout, queued, monkeypatch):
    _, _, image, _ = queued
    executable = layout.at(SCRATCH, "ego-browser.exe")
    executable.touch()

    def lose_process(job):
        raise subprocess.TimeoutExpired(job.argv, job.timeout_seconds)

    monkeypatch.setattr(browser_runner, "_process", lose_process)
    queue = TaskQueue(layout)
    assert queue.claim_submission(image.input_hash, execution_mode="live")
    runner = BrowserRunner(layout, executable=executable)
    receipt = runner.run(IMAGE_KIND, {"operation": "submit", "input_hash": image.input_hash})
    assert receipt.status == "timeout" and queue.pause(image.input_hash, AMBIGUOUS_SUBMISSION)
    with pytest.raises(BrowserBusy, match="confirm-ego-idle"):
        resume_task(layout, image.input_hash, job_id="existing-job")
    assert queue.get(image.input_hash).status == "paused"
    resumed = resume_task(layout, image.input_hash, job_id="existing-job", confirm_ego_idle=True)
    assert resumed.status == "submitted" and resumed.provider_job_id == "existing-job"
    assert not layout.at(QUEUE, ".ego-browser-inflight.json").exists()


def test_queue_migrates_existing_phase_2a_tasks(layout):
    path = layout.at(QUEUE, "tasks.sqlite3")
    with sqlite3.connect(path) as connection:
        connection.execute(SCHEMA)
        connection.execute("INSERT INTO tasks VALUES (?, 'tts', '{}', 'paused', 'saved-job', NULL, 'running', 1)", ("legacy",))
    queue = TaskQueue(layout)
    legacy = queue.get("legacy")
    assert legacy.provider_job_id == "saved-job" and legacy.pause_reason is None and not legacy.artifact_path
    assert queue.resume("legacy") and queue.get("legacy").status == "running"


def test_original_download_is_required_even_for_full_resolution_image(layout):
    directory = layout.at(SCRATCH, "ego_downloads", "a" * 32)
    directory.mkdir(parents=True)
    path = directory / "original.png"
    with Image.new("RGB", (1024, 576), "navy") as image:
        image.save(path)
    provider = ChatGPTImageProvider(BrowserRunner(layout, transport=mock_reply))
    for source in ("screenshot", "thumbnail", "clipboard"):
        with pytest.raises(ValueError, match="官方原件"):
            provider.prepare_image(BrowserReceipt("ok", {"artifact_source": source, "download_name": path.name}, directory))
    with pytest.raises(ValueError, match="官方原件"):
        provider.prepare_image(BrowserReceipt("ok", {"artifact_source": "official_download", "download_name": "../original.png"}, directory))
    original = {"artifact_source": "official_download", "download_name": path.name}
    with pytest.raises(ValueError, match="隔离下载目录"):
        provider.prepare_image(BrowserReceipt("ok", original, layout.at(SCRATCH)))
    assert provider.prepare_image(BrowserReceipt("ok", original, directory)).sha256 == file_sha256(path)


def test_muse_probe_writes_observed_capabilities_and_invalidates_after_login_gate(layout, monkeypatch):
    config = layout.at(QUEUE, "web.json")
    settings = {VIDEO_KIND: {"url": "https://muse.ai/", "expected_account": "fixture-account",
                             "selectors": {name: "#" + name for name in {"account", *GATE_SELECTORS, *PROBE_SELECTORS}}}}
    config.write_text(json_text(settings), encoding="utf-8")
    site = read_site_config(config, VIDEO_KIND, probe_only=True)[VIDEO_KIND]
    executable = layout.at(SCRATCH, "ego-browser.exe")
    executable.touch()
    runner = BrowserRunner(layout, executable=executable)

    def measure(job):
        assert job.request["operation"] == "probe" and "input_hash" not in job.request
        return mock_reply(job, logged_in=True, durations_seconds=[10, 5, 10], resolutions=[[1920, 1080], [1280, 720]],
                          multi_reference=True, native_audio=True)

    monkeypatch.setattr(browser_runner, "_process", measure)
    report = probe_muse(layout, runner, site)
    cache = json.loads(layout.at(QUEUE, "muse_capabilities.json").read_bytes())
    assert report["status"] == "ok" and cache["logged_in"] is True and cache["native_audio"] is True
    assert cache["durations_seconds"] == [5, 10] and cache["resolutions"] == [[1280, 720], [1920, 1080]]
    assert read_capabilities(layout, runner, site).duration_for(151) == 10
    monkeypatch.setattr(browser_runner, "_process", lambda job: mock_reply(job, status="needs_login", logged_in=False, space_id=9))
    report = probe_muse(layout, runner, site)
    assert report["status"] == "needs_login" and report["logged_in"] is False and report["space_id"] == 9
    with pytest.raises(ValueError, match="探测"):
        read_capabilities(layout, runner, site)


@pytest.mark.parametrize(("frames", "tier"), [(1, 5), (149, 5), (150, 5), (151, 10), (300, 10)])
def test_muse_chooses_smallest_fitting_tier(frames, tier):
    assert MOCK_CAPABILITIES.duration_for(frames) == tier


def test_too_long_for_muse_rejects_before_any_image_submission(layout, make_episode, character_draft):
    _, tools = make_episode((301,))
    register_character(layout, "lan")
    image, video = enqueue_episode(layout, tools, EPISODE)
    runner = BrowserRunner(layout, transport=lambda job: pytest.fail("over-length shot submitted to a provider"))
    with pytest.raises(ValueError, match="请拆镜"):
        AssetPipeline(layout, tools, runner).run_queue(EPISODE)
    assert [TaskQueue(layout).get(task.input_hash).status for task in (image, video)] == ["pending", "pending"]


def test_ffmpeg_uses_exact_frame_count_and_refuses_short_sources(layout):
    work = layout.at(SCRATCH)
    tools = MediaTools.detect(work)
    source = layout.at(SCRATCH, "downloaded.mp4")
    tools.encode("-f", "lavfi", "-i", "color=s=320x200:r=24:d=0.5", "-c:v", "libx264", str(source), cwd=work)
    trimmed = layout.at(SCRATCH, "trimmed.mp4")
    normalize_downloaded_clip(tools, source, trimmed, 11)
    stream, = tools.probe(trimmed, count_frames=True)["streams"]
    assert (stream["width"], stream["height"], stream["avg_frame_rate"], stream["nb_read_frames"]) == (1920, 1080, "30/1", "11")
    with pytest.raises(ValueError, match="16 帧"):
        normalize_downloaded_clip(tools, source, layout.at(SCRATCH, "short.mp4"), 16)


def test_writeback_failure_recovers_published_artifact_with_no_second_download(layout, queued, monkeypatch):
    manifest, tools, image, video = queued
    mock = MockTransport(tools)
    requests = []

    def transport(job):
        requests.append((job.request["input_hash"], job.request["operation"]))
        return mock(job)

    pipeline = AssetPipeline(layout, tools, BrowserRunner(layout, transport=transport))
    with monkeypatch.context() as patch:
        def failed_write(*args):
            raise OSError("simulated locked episode.json")

        patch.setattr(asset_pipeline, "write_episode", failed_write)
        paused = pipeline.run_queue(EPISODE).stopped
    assert paused.status == "paused" and paused.pause_reason == "episode_writeback_failed"
    assert file_sha256(Path(paused.artifact_path)) == paused.artifact_sha256
    assert read_episode(manifest).shots[0].version.first_frame_path is None
    assert resume_task(layout, image.input_hash).status == "downloading"
    assert [task.input_hash for task in pipeline.run_queue(EPISODE).verified] == [image.input_hash, video.input_hash]
    assert read_episode(manifest).shots[0].version.first_frame_path == Path(paused.artifact_path)
    assert [operation for key, operation in requests if key == image.input_hash] == ["submit", "poll", "download"]


def test_approved_version_cannot_submit_previously_queued_tasks(layout, queued):
    manifest, tools, image, _ = queued
    document, episode = load_episode(manifest)
    document["shots"][0]["versions"]["v1"]["review_status"] = "approved"
    write_episode(manifest, document, episode.manifest_sha256)
    runner = BrowserRunner(layout, transport=lambda job: pytest.fail("approved shot submitted"))
    assert AssetPipeline(layout, tools, runner).run_queue(EPISODE).verified == ()
    assert TaskQueue(layout).get(image.input_hash).status == "pending"


def test_rework_run_ignores_unrelated_pending_tasks(layout, make_episode, character_draft):
    manifest, tools = make_episode()
    register_character(layout, "lan")
    regular = enqueue_episode(layout, tools, EPISODE)
    with ReviewServer(layout, EPISODE) as server:
        server.update_shot("shot-1", "review", {"revision": read_episode(manifest).manifest_sha256,
                                                "status": "rework", "note": "调整构图"})
    rework = enqueue_episode(layout, tools, EPISODE, only_rework=True)
    assert len(rework) == 2

    def poll_only_rework(job):
        assert job.request["input_hash"] == rework[0].input_hash
        return (mock_reply(job, provider_job_id="rework-shot") if job.request["operation"] == "submit"
                else mock_reply(job, ready=False))

    pipeline = AssetPipeline(layout, tools, BrowserRunner(layout, transport=poll_only_rework))
    assert pipeline.run_queue(EPISODE, only_rework=True).stopped.status == "running"
    assert all(pipeline.queue.get(task.input_hash).status == "pending" for task in regular)
