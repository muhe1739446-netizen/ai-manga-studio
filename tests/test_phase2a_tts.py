import json
import math
import stat
import subprocess
import wave
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.ai_manga_studio import paths, tts_isolated
from src.ai_manga_studio._cosyvoice_worker import synthesize
from src.ai_manga_studio.episode import SAMPLES_PER_FRAME, read_episode
from src.ai_manga_studio.fixtures import FIXTURE_EPISODE, initialize_episode
from src.ai_manga_studio.media import FINAL_MP4, MediaTools
from src.ai_manga_studio.paths import EPISODES, TTS_CACHE, VOICES, IsolationError, json_text
from src.ai_manga_studio.pipeline import render_episode
from src.ai_manga_studio.tts_isolated import sync_tts
from src.ai_manga_studio.windows_activity import classify_activity, protected_activity


def _unexpected(*args, **kwargs):
    pytest.fail("离线用例不得启动推理或真实检测")


def test_mock_sync_measures_wavs_and_renders_both_outputs(layout, production_episode, monkeypatch):
    manifest, tools = production_episode
    old = read_episode(manifest)
    hashes = {old.shots[0].dialogue.path: old.shots[0].dialogue.path.read_bytes(),
              old.bgm.path: old.bgm.path.read_bytes()}
    monkeypatch.setattr(tts_isolated, "protected_activity", _unexpected)
    episode = sync_tts(layout, tools, old.id, mock=True, pre_roll=3, post_roll=5)
    assert episode == read_episode(manifest)
    document = json.loads(manifest.read_bytes())
    assert document["duration_frames"] == episode.duration_frames
    assert document["bgm"]["end_frame"] == episode.duration_frames
    cursor = 0
    for shot, original in zip(episode.shots, old.shots, strict=True):
        with wave.open(str(shot.dialogue.path), "rb") as wav:
            assert (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) == (48_000, 1, 2)
            assert wav.getnframes() % SAMPLES_PER_FRAME
            frames = math.ceil(wav.getnframes() / SAMPLES_PER_FRAME)
        assert shot.frames.start == cursor and shot.dialogue.frames.start == cursor + 3
        assert shot.subtitle.frames == shot.dialogue.frames
        assert shot.dialogue.frames.length == frames and shot.frames.end == cursor + 3 + frames + 5
        assert shot.versions["v2"] == original.versions["v2"]
        cursor = shot.frames.end
    export, report = render_episode(layout, tools, episode)
    assert (export / FINAL_MP4).is_file()
    assert report["decoded_video_frames"] == cursor
    assert report["absolute_error_frames"] <= 1
    assert report["shot_versions"] == {"shot-1": "v1", "shot-2": "v1"}
    assert hashes == {path: path.read_bytes() for path in hashes}


def test_mock_upgrades_legacy_manifest(layout):
    initialize_episode(layout)
    tools = MediaTools.detect(layout.root)
    episode = sync_tts(layout, tools, FIXTURE_EPISODE, mock=True, pre_roll=0, post_roll=0)
    path = layout.at(EPISODES, FIXTURE_EPISODE, "episode.json")
    assert episode.schema_version == 2 and episode.duration_frames < 25 * 30
    assert len(episode.shots) == 5 and episode == read_episode(path)
    assert all(shot.active_version == "v1" for shot in episode.shots)


@pytest.mark.parametrize(("state", "message"), [(True, "检测到CompanionAgent"), (None, "无法确认")])
def test_real_mode_refuses_active_and_unknown_without_child(layout, production_episode, monkeypatch, state, message):
    manifest, tools = production_episode
    raw = manifest.read_bytes()
    monkeypatch.setattr(tts_isolated, "_runtime", _unexpected)
    monkeypatch.setattr(tts_isolated, "protected_activity", lambda cache: state)
    with pytest.raises(IsolationError, match=message):
        sync_tts(layout, tools, "phase2a-test", config=layout.root / "config.json")
    assert manifest.read_bytes() == raw
    assert not list((manifest.parent / "voice_runs").iterdir())


@pytest.fixture
def activity_devices(monkeypatch):
    targets = {"C:": r"\Device\HarddiskVolume1", "I:": r"\Device\HarddiskVolume2", "H:": r"\Device\HarddiskVolume9"}

    def query_dos_device(drive, buffer, _size):
        target = targets.get(drive, "")
        if not target:
            return 0
        buffer.value = target
        return len(target) + 1

    kernel = SimpleNamespace(QueryDosDeviceW=query_dos_device, GetDriveTypeW=_unexpected)
    monkeypatch.setattr(paths.ctypes.windll, "kernel32", kernel)
    monkeypatch.setattr(Path, "lstat", _unexpected)
    monkeypatch.setattr(subprocess, "run", _unexpected)
    return targets


def _row(pid, name, command=None, executable=None):
    return {"ProcessId": pid, "Name": name, "CommandLine": command, "ExecutablePath": executable}


@pytest.mark.parametrize(("rows", "services", "listeners", "expected"), [
    ([], [], [4], False),
    ([_row(13, "CompanionAgent.exe")], [], [], True),
    ([_row(13, "python.exe", "python -m cosyvoice.server --port=40001")], [], [13], True),
    ([_row(13, "python.exe", "python worker.py", executable=r"H:\pipeline\python.exe")], [], [], True),
    ([_row(13, "python.exe")], [], [13], None),
    ([_row(13, "python.exe", "python api.py")], [], [13], None),
    ([_row(13, "proxy.exe")], [], [13], None),
    ([], [], [35555], None),
    ([], [{"Name": "Dfy", "DisplayName": "CompanionAgent", "PathName": None}], [], True),
    ([_row(13, "powershell.exe", "python phase2a.py sync-tts ep --config I:/CosyVoice/config.json")], [], [], False),
    ([_row(13, "python.exe", "python phase2a.py review-server ep")], [], [13], None),
])
def test_offpeak_with_simulated_windows_metadata(activity_devices, rows, services, listeners, expected):
    snapshot = {"processes": [_row(12, "python.exe"), *rows], "services": services, "listeners": listeners}
    assert classify_activity(snapshot, own_pid=12, system_root=r"C:\Windows") is expected


@pytest.mark.parametrize("listeners", [[], [13]], ids=["before-listen", "listening"])
@pytest.mark.parametrize(("name", "command"), [
    ("python.exe", "python api.py"),
    ("python.exe", "python -m uvicorn app:app"),
    ("python.exe", r"python api.py --out C:\tmp\demo.py"),
    ("python.exe", r"python -m uvicorn app:app --out C:\tmp\demo.py"),
    ("python.exe", r'python -c "print(1)" C:\tmp\demo.py'),
    ("python.exe", r"python -X C:\tmp\demo.py api.py"),
    ("python.exe", "python api.py --note \"phase2a.py review-server ep\""),
    ("python.exe", "python phase2a.py review-server ep"),
    ("python.exe", r"python C:api.py"),
    ("python.exe", r"python \\server\share\api.py"),
    ("python.exe", 'python "C:\\tmp\\api.py'),
    ("uvicorn.exe", r"uvicorn app:app --log-config C:\tmp\demo.py"),
    ("gunicorn.exe", r"gunicorn app:app --config C:\tmp\demo.py"),
    ("node.exe", r"node api.js --out C:\tmp\demo.js"),
    ("java.exe", r"java -cp C:\tmp\demo.jar Main"),
    ("dotnet.exe", r"dotnet app.dll --out C:\tmp\demo.dll"),
    ("python.exe", None),
])
def test_unproven_host_entry_refuses_tts_even_before_listening(activity_devices, listeners, name, command):
    snapshot = {"processes": [_row(12, "python.exe"), _row(13, name, command)],
                "services": [], "listeners": listeners}
    state = classify_activity(snapshot, own_pid=12, system_root=r"C:\Windows")
    assert state is None
    with pytest.raises(IsolationError, match="无法确认"):
        tts_isolated._require_idle(lambda: state)


@pytest.mark.parametrize("listeners", [[], [13]], ids=["before-listen", "listening"])
@pytest.mark.parametrize(("name", "command"), [
    ("python.exe", r"python C:\tools\api.py --out relative.py"),
    ("python.exe", r'"I:\runtime tools\python.exe" -I -S -B -X utf8 "I:\app tools\api.py"'),
    ("python.exe", r"python -W ignore -- I:/tools/api.py"),
    ("pythonw.exe", r"pythonw I:\tools\api.pyw"),
    ("node.exe", r"node C:\tools\api.js"),
    ("java.exe", r'java -jar "C:\app tools\api.jar"'),
    ("dotnet.exe", r"dotnet exec C:\tools\api.dll"),
    ("python.exe", r"python I:\studio\phase2a.py review-server ep"),
])
def test_absolute_host_entry_is_idle_without_sensitive_metadata(activity_devices, listeners, name, command):
    snapshot = {"processes": [_row(12, "python.exe"), _row(13, name, command)],
                "services": [], "listeners": listeners}
    state = classify_activity(snapshot, own_pid=12, system_root=r"C:\Windows")
    assert state is False
    tts_isolated._require_idle(lambda: state)


PROJECT_CLI = Path(__file__).parents[1] / "phase2a.py"


@pytest.mark.parametrize(("command", "expected"), [
    (f'python "{PROJECT_CLI}" sync-tts ep --config I:/CosyVoice/config.json', False),
    ("python phase2a.py sync-tts ep", None),
    (r"python I:\other\phase2a.py sync-tts ep --config I:/CosyVoice/config.json", True),
    ('python api.py --note "phase2a.py sync-tts ep"', None),
    (r"python <AGENT_RUNTIME_DIR>\phase2a.py sync-tts ep", True),
    ("python -m cosyvoice.server", True),
])
def test_launcher_exemption_requires_the_actual_entry(activity_devices, command, expected):
    snapshot = {"processes": [_row(12, "python.exe"), _row(13, "python.exe", command, r"I:\runtime\python.exe")],
                "services": [], "listeners": []}
    assert classify_activity(snapshot, own_pid=12, system_root=r"C:\Windows", launcher_pid=13) is expected


@pytest.mark.parametrize(("launcher_pid", "executable", "config", "expected"), [
    (13, r"I:\studio\CosyVoice\venv\Scripts\python.exe", r"I:\studio\config.json", False),
    (14, r"I:\studio\CosyVoice\venv\Scripts\python.exe", r"I:\studio\config.json", True),
    (13, r"H:\studio\CosyVoice\python.exe", r"I:\studio\config.json", True),
    (13, r"<AGENT_RUNTIME_DIR>\CosyVoice\python.exe", r"I:\studio\config.json", True),
    (13, r"I:\studio\CosyVoice\python.exe", r"<AGENT_RUNTIME_DIR>\config.json", True),
    (13, r"S:\studio\python.exe", r"I:\studio\config.json", None),
    (13, None, r"I:\studio\config.json", None),
])
def test_only_verified_launcher_can_ignore_cosyvoice_marker(activity_devices, launcher_pid, executable, config, expected):
    activity_devices["S:"] = activity_devices["H:"]
    command = f'python -B -X utf8 "{PROJECT_CLI}" sync-tts ep --config "{config}"'
    snapshot = {"processes": [_row(12, "python.exe"), _row(13, "python.exe", command, executable)],
                "services": [], "listeners": []}
    state = classify_activity(snapshot, own_pid=12, system_root=r"C:\Windows", launcher_pid=launcher_pid)
    assert state is expected


@pytest.mark.parametrize("listeners", [[], [13]], ids=["before-listen", "listening"])
@pytest.mark.parametrize("mapping", [
    r"\??\<AGENT_RUNTIME_DIR>", r"\Device\Mup\server\share", r"\Device\HarddiskVolume9", "",
], ids=["subst", "network", "protected-volume-alias", "unavailable"])
def test_entry_drive_mapping_must_be_independent(activity_devices, listeners, mapping):
    activity_devices["S:"] = mapping
    snapshot = {"processes": [_row(12, "python.exe"), _row(13, "python.exe", r"python S:\scripts\api.py")],
                "services": [], "listeners": listeners}
    state = classify_activity(snapshot, own_pid=12, system_root=r"C:\Windows")
    assert state is None
    with pytest.raises(IsolationError, match="无法确认"):
        tts_isolated._require_idle(lambda: state)


def test_absolute_readme_review_command_allows_real_sync(activity_devices):
    review = f'python -B -X utf8 "{PROJECT_CLI}" review-server ep-001 --port 8765'
    sync = f'python -B -X utf8 "{PROJECT_CLI}" sync-tts ep-001 --config I:/studio/cosyvoice.json'
    rows = [_row(12, "python.exe"), _row(13, "python.exe", sync, r"I:\studio\CosyVoice\python.exe"),
            _row(14, "python.exe", review, r"I:\runtime\python.exe")]
    snapshot = {"processes": rows, "services": [], "listeners": [14]}
    tts_isolated._require_idle(lambda: classify_activity(snapshot, own_pid=12, system_root=r"C:\Windows", launcher_pid=13))


def test_failed_windows_inventory_is_unknown(layout, monkeypatch):
    def fail(*args, **kwargs):
        assert kwargs["timeout"] == 25
        raise subprocess.TimeoutExpired(args[0], timeout=25)

    monkeypatch.setattr(subprocess, "run", fail)
    assert protected_activity(layout.at(TTS_CACHE)) is None


@pytest.fixture
def fake_real_runtime(layout, production_episode, synthetic_wav):
    manifest, tools = production_episode
    base = layout.root / "fake-runtime"
    src = base / "src"
    driver = src / "cosyvoice" / "cli" / "cosyvoice.py"
    driver.parent.mkdir(parents=True)
    driver.touch()
    packages = base / "Lib" / "site-packages"
    packages.mkdir(parents=True)
    exe = base / "python.exe"
    exe.touch()
    model = layout.root / "base-model"
    model.mkdir()
    weight = model / "llm.pt"
    weight.write_bytes(b"weights")
    (model / "spk2info.pt").write_bytes(b"legacy speaker map")
    config = layout.root / "cosy配置.json"
    config.write_text(json_text({"python_exe": str(exe), "source_dir": str(src), "model_dir": str(model)}),
                      encoding="utf-8")
    prompt = synthetic_wav(layout.at(VOICES, "小岚.wav"), 6020)
    document = json.loads(manifest.read_bytes())
    document["characters"][0]["voice"] = {"prompt_wav": prompt.name, "prompt_text": "这是参考音。"}
    manifest.write_text(json_text(document), encoding="utf-8")
    return SimpleNamespace(manifest=manifest, tools=tools, exe=exe, config=config, weight=weight, prompt=prompt)


def test_offpeak_rechecks_after_staging_before_launch(layout, fake_real_runtime, monkeypatch):
    parts = fake_real_runtime
    states = iter([False, True])
    monkeypatch.setattr(tts_isolated, "protected_activity", lambda cache: next(states))
    monkeypatch.setattr(subprocess, "run", _unexpected)
    with pytest.raises(IsolationError, match="检测到CompanionAgent"):
        sync_tts(layout, parts.tools, "phase2a-test", config=parts.config)
    assert not list(layout.at(TTS_CACHE).glob("job-*"))


def test_real_launcher_with_fake_child_stages_weights_and_redirects_all_caches(
    layout, fake_real_runtime, synthetic_wav, monkeypatch,
):
    parts = fake_real_runtime
    monkeypatch.setenv("HF_HOME", r"<AGENT_RUNTIME_DIR>\never-read")
    monkeypatch.setenv("PYTHONPATH", r"<AGENT_RUNTIME_DIR>\never-read")
    monkeypatch.setattr(tts_isolated, "protected_activity", lambda cache: False)
    real_run = subprocess.run
    invocations = []

    def fake_run(args, **kwargs):
        if kwargs.get("executable") != str(parts.exe):
            return real_run(args, **kwargs)
        invocations.append(args)
        assert args[1:4] == ["-I", "-S", "-B"]
        work = kwargs["cwd"]
        environment = kwargs["env"]
        assert work.is_relative_to(layout.at(TTS_CACHE))
        assert all(Path(environment[name]) == work for name in tts_isolated._CACHE_VARIABLES)
        assert "PYTHONPATH" not in environment and r"<AGENT_RUNTIME_DIR>" not in environment["PATH"]
        assert environment["HF_HUB_OFFLINE"] == "1"
        request = json.loads(Path(args[-1]).read_bytes())
        model = Path(request["model"])
        assert model.is_relative_to(work) and (model / "llm.pt").read_bytes() == b"weights"
        assert not (model / "spk2info.pt").exists()
        (model / "llm.pt").write_bytes(b"simulated worker write")
        for line in request["lines"]:
            assert Path(line["prompt_wav"]) == parts.prompt
            raw = Path(line["output"])
            assert raw.is_relative_to(work)
            synthetic_wav(raw, 801, rate=24_000)
        return SimpleNamespace(returncode=0, stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    episode = sync_tts(layout, parts.tools, "phase2a-test", config=parts.config)
    assert len(invocations) == 1
    assert parts.weight.read_bytes() == b"weights"
    assert not list(layout.at(TTS_CACHE).glob("job-*"))
    assert [shot.dialogue.frames.length for shot in episode.shots] == [2, 2]
    for shot in episode.shots:
        with wave.open(str(shot.dialogue.path), "rb") as audio:
            assert (audio.getframerate(), audio.getnchannels(), audio.getnframes()) == (48_000, 1, 1602)


@pytest.mark.parametrize("bad_voice", [r"<AGENT_RUNTIME_DIR>\speaker.wav", r"..\out.wav", r"I:\voice.wav"])
def test_real_reference_path_is_rejected_before_worker(layout, fake_real_runtime, monkeypatch, bad_voice):
    parts = fake_real_runtime
    doc = json.loads(parts.manifest.read_bytes())
    doc["characters"][0]["voice"]["prompt_wav"] = bad_voice
    monkeypatch.setattr(tts_isolated, "protected_activity", lambda cache: False)
    parts.manifest.write_text(json_text(doc), encoding="utf-8")
    monkeypatch.setattr(subprocess, "run", _unexpected)
    with pytest.raises(IsolationError):
        sync_tts(layout, parts.tools, "phase2a-test", config=parts.config)


def test_protected_base_weights_are_refused_without_opening_them(layout, fake_real_runtime, monkeypatch):
    parts = fake_real_runtime
    config = json.loads(parts.config.read_bytes())
    config["model_dir"] = r"<AGENT_RUNTIME_DIR>\cosyvoice"
    monkeypatch.setattr(tts_isolated, "protected_activity", lambda cache: False)
    parts.config.write_text(json_text(config), encoding="utf-8")
    real_lstat = Path.lstat

    def guarded_lstat(path):
        assert path.drive != "H:"
        return real_lstat(path)

    monkeypatch.setattr(Path, "lstat", guarded_lstat)
    monkeypatch.setattr(subprocess, "run", _unexpected)
    with pytest.raises(IsolationError, match="CompanionAgent路径"):
        sync_tts(layout, parts.tools, "phase2a-test", config=parts.config)


def test_real_runtime_refuses_redirected_import_tree(layout, fake_real_runtime, monkeypatch):
    parts = fake_real_runtime
    redirected = parts.exe.parent / "Lib" / "site-packages" / "nested" / "routed_dependency"
    redirected.mkdir(parents=True)
    real_lstat = Path.lstat

    def lstat(path):
        if path == redirected:
            return SimpleNamespace(st_mode=stat.S_IFDIR, st_file_attributes=stat.FILE_ATTRIBUTE_REPARSE_POINT)
        assert redirected not in path.parents
        return real_lstat(path)

    monkeypatch.setattr(Path, "lstat", lstat)
    monkeypatch.setattr(tts_isolated, "protected_activity", lambda cache: False)
    monkeypatch.setattr(subprocess, "run", _unexpected)
    with pytest.raises(IsolationError, match="拒绝重解析点"):
        sync_tts(layout, parts.tools, "phase2a-test", config=parts.config)


def test_worker_always_uses_empty_zero_shot_speaker_id(layout):
    class Tensor:
        def detach(self):
            return self

        def float(self):
            return self

        def cpu(self):
            return self

        def reshape(self, *args):
            return self

        def numpy(self):
            return self

        def clip(self, *args):
            return self

        def __mul__(self, factor):
            return self

        def astype(self, *args):
            return self

        def tobytes(self):
            return b"\x01\x00" * 3

    def inference(text, prompt, wav, *, zero_shot_spk_id, stream):
        assert (text, prompt, wav, zero_shot_spk_id, stream) == ("对白", "参考文字", "prompt.wav", "", False)
        return [{"tts_speech": Tensor()}]

    model = SimpleNamespace(sample_rate=24_000, inference_zero_shot=inference)
    path = layout.at(TTS_CACHE, "raw.wav")
    synthesize(model, [{"tts_text": "对白", "prompt_text": "参考文字", "prompt_wav": "prompt.wav", "output": str(path)}])
    with wave.open(str(path), "rb") as wav:
        assert (wav.getframerate(), wav.getnframes()) == (24_000, 3)
