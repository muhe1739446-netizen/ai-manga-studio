import json
import math
import os
import re
import shutil
import stat
import subprocess
import wave
from array import array
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath
from uuid import uuid4

from .episode import (SAMPLE_RATE, SAMPLES_PER_FRAME, Episode, episode_id, load_episode, object_field,
                      promote_episode, retime_episode, set_shot_review, shot_id, text_field, write_episode)
from .media import MediaTools, local_input, wav_samples
from .paths import (DATA_ROOT, EPISODES, TTS_CACHE, VOICES, DataLayout, IsolationError, checked_i_path,
                    checked_local_path, data_lock, data_path, json_text, new_directory, remove_created_child,
                    require_inside)
from .windows_activity import PROTECTED, protected_activity


@dataclass(frozen=True)
class ConflictState:
    """Activity and reserved ports supplied by the caller without probing a service."""

    active: bool
    reserved_ports: frozenset[int]


@dataclass(frozen=True)
class ZeroShotRequest:
    endpoint: str
    cache_wav: Path
    tts_text: str
    prompt_text: str
    prompt_wav: Path

    def inference_kwargs(self) -> dict:
        return {"tts_text": self.tts_text, "prompt_text": self.prompt_text,
                "prompt_wav": str(self.prompt_wav), "zero_shot_spk_id": ""}


def check_tts_path(value: str | Path, branch: str, layout: DataLayout = DataLayout()) -> PureWindowsPath:
    if branch not in (VOICES, TTS_CACHE):
        raise IsolationError("TTS 只允许专用音色和缓存目录。")
    path = PureWindowsPath(value)
    base = PureWindowsPath(layout.root / branch)
    require_inside(base, PureWindowsPath(DATA_ROOT))
    require_inside(path, base)
    if path.suffix.lower() != ".wav":
        raise IsolationError("TTS 参考和缓存路径必须是 WAV 文件。")
    return path


@dataclass(frozen=True)
class TtsGuard:
    approved_port: int
    activity_check: Callable[[], ConflictState | None] | None = None
    blocked_ports: frozenset[int] = frozenset()
    layout: DataLayout = DataLayout()

    def check_endpoint(self, endpoint: str) -> str:
        match = re.fullmatch(r"http://(?:127\.0\.0\.1|\[::1\]):([1-9][0-9]{0,4})/?", endpoint)
        if not match:
            raise IsolationError("TTS 服务地址必须是指定端口的本机环回 HTTP 地址。")
        port = int(match[1])
        if port > 65535 or port != self.approved_port or port in self.blocked_ports:
            raise IsolationError("TTS 服务端口不在白名单或已被CompanionAgent保留。")
        state = self.activity_check() if self.activity_check else None
        if state is None or state.active is not False:
            raise IsolationError("CompanionAgent活跃态未知或正在运行，TTS 等待错峰。")
        if port in state.reserved_ports:
            raise IsolationError("TTS 端口与当前CompanionAgent保留端口冲突。")
        return endpoint.rstrip("/")

    def prepare_zero_shot(self, *, endpoint: str, tts_text: str, prompt_text: str, prompt_wav: str | Path,
                          cache_wav: str | Path, zero_shot_spk_id: str = "") -> ZeroShotRequest:
        if zero_shot_spk_id != "":
            raise IsolationError("必须使用空的 zero_shot_spk_id。")
        prompt = Path(check_tts_path(prompt_wav, VOICES, self.layout))
        cache = Path(check_tts_path(cache_wav, TTS_CACHE, self.layout))
        address = self.check_endpoint(endpoint)
        data_path(prompt, kind="file")
        data_path(cache)
        if cache.exists():
            data_path(cache, kind="file")
        return ZeroShotRequest(address, cache, tts_text, prompt_text, prompt)


@dataclass(frozen=True)
class CosyVoiceConfig:
    python_exe: Path
    source_dir: Path
    model_dir: Path

    @classmethod
    def read(cls, path: Path) -> "CosyVoiceConfig":
        config = json.loads(data_path(path, kind="file").read_bytes())
        if not isinstance(config, dict) or config.keys() != {"python_exe", "source_dir", "model_dir"}:
            raise ValueError("配音配置需要 python_exe、source_dir 和 model_dir 三项。")
        return cls(*(Path(text_field(config, key)) for key in ("python_exe", "source_dir", "model_dir")))


def _independent_path(path: Path, *, kind: str | None = None) -> Path:
    if PROTECTED.search(str(path)):
        raise IsolationError("配音配置包含CompanionAgent路径，请使用独立的 I 盘运行环境及基础权重。")
    return checked_i_path(path, kind=kind)


def _check_import_trees(roots: list[Path]) -> None:
    def reraise(error: OSError) -> None:
        raise error

    checked = []
    for root in sorted(roots, key=lambda path: len(path.parts)):
        if any(root.is_relative_to(parent) for parent in checked):
            continue
        root = checked_i_path(root)
        if not root.is_dir():
            continue
        for directory, folders, files in root.walk(on_error=reraise):
            for name in folders + files:
                path = directory / name
                info = path.lstat()
                if stat.S_ISLNK(info.st_mode) or info.st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT:
                    raise IsolationError(f"独立运行环境拒绝重解析点：{path}")
        checked.append(root)


def _runtime(config: CosyVoiceConfig) -> tuple[Path, Path, Path]:
    exe = _independent_path(config.python_exe, kind="file")
    if exe.name.casefold() != "python.exe":
        raise IsolationError("请指定独立运行环境的 python.exe。")
    root = exe.parent
    base = root
    if root.name.casefold() == "scripts":
        root = root.parent
        cfg = _independent_path(root / "pyvenv.cfg", kind="file")
        home = next((value.strip() for line in cfg.read_text(encoding="utf-8").splitlines()
                     for key, _, value in (line.partition("="),) if key.strip() == "home"), None)
        if not home:
            raise IsolationError("独立 Python 虚拟环境缺少 home 配置。")
        base = _independent_path(Path(home), kind="dir")
        _independent_path(base / "python.exe", kind="file")
    for directory in {exe.parent, base}:
        for entry in directory.iterdir():
            if entry.name.casefold().endswith("._pth"):
                raise IsolationError("请使用标准 Python 安装或 venv，运行时目录不能包含 ._pth 路由文件。")
            checked_i_path(entry)
    packages = _independent_path(root / "Lib" / "site-packages", kind="dir")
    return exe, base, packages


_MODEL_EXTENSIONS = {".pt", ".pth", ".onnx", ".bin", ".safetensors", ".yaml", ".yml",
                     ".json", ".txt", ".tiktoken", ".model", ".spm"}


def _stage_model(source: Path, destination: Path) -> None:
    source = _independent_path(source, kind="dir")
    if destination.is_relative_to(source):
        raise IsolationError("基础权重目录不得包含配音缓存目录。")
    target = data_path(destination)
    target.mkdir()
    for entry in source.iterdir():
        name = entry.name.casefold()
        if name.startswith((".", "spk2info")):
            continue
        path = _independent_path(entry)
        child = data_path(target / entry.name)
        if path.is_dir():
            _stage_model(path, child)
        elif path.suffix.lower() in _MODEL_EXTENSIONS:
            if path.suffix.lower() in (".yaml", ".yml", ".json") and PROTECTED.search(path.read_text(encoding="utf-8")):
                raise IsolationError(f"基础模型配置引用了CompanionAgent目录：{path.name}")
            shutil.copyfile(path, child)


_CACHE_VARIABLES = (
    "TMP", "TEMP", "TMPDIR", "TEMPDIR", "USERPROFILE", "APPDATA", "LOCALAPPDATA", "HOME",
    "XDG_CACHE_HOME", "XDG_CONFIG_HOME", "XDG_DATA_HOME", "XDG_STATE_HOME",
    "HF_HOME", "HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "HF_DATASETS_CACHE", "HF_ASSETS_CACHE", "HF_XET_CACHE",
    "TRANSFORMERS_CACHE", "MODELSCOPE_HOME", "MODELSCOPE_CACHE", "TORCH_HOME", "TORCH_EXTENSIONS_DIR",
    "TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR", "TRITON_HOME", "CUDA_CACHE_PATH",
    "MIOPEN_USER_DB_PATH", "MIOPEN_CUSTOM_CACHE_DIR", "NUMBA_CACHE_DIR", "PYTHONPYCACHEPREFIX",
    "MPLCONFIGDIR", "PIP_CACHE_DIR", "GRADIO_TEMP_DIR",
)


def _worker_env(work: Path, exe: Path, base: Path, packages: Path) -> dict[str, str]:
    system = checked_local_path(Path(os.environ["SystemRoot"]) / "System32", kind="dir")
    environment = {variable: str(work) for variable in _CACHE_VARIABLES}
    paths = [exe.parent, base, system]
    for candidate in (packages / "torch" / "lib", base / "DLLs"):
        path = checked_i_path(candidate)
        if path.is_dir():
            paths.insert(0, checked_i_path(path, kind="dir"))
    environment.update({
        "SystemRoot": str(system.parent), "WINDIR": str(system.parent), "COMSPEC": str(system / "cmd.exe"),
        "PATH": os.pathsep.join(map(str, paths)), "HOMEDRIVE": work.drive, "HOMEPATH": str(work)[len(work.drive):],
        "HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
        "HF_HUB_DISABLE_TELEMETRY": "1", "MODELSCOPE_OFFLINE": "1",
    })
    return environment


def _require_idle(activity: Callable[[], bool | None]) -> None:
    state = activity()
    if state is True:
        raise IsolationError("检测到CompanionAgent或 CosyVoice 正在运行，已拒绝真实配音。请等其退出后重试，或使用 --mock。")
    if state is not False:
        raise IsolationError("无法确认CompanionAgent及其 CosyVoice 服务已离线，已拒绝真实配音。请检查本机进程后重试，或使用 --mock。")


def _reference_wav(layout: DataLayout, voice: dict) -> Path:
    value = PureWindowsPath(text_field(voice, "prompt_wav"))
    if value.anchor:
        raise IsolationError("角色参考 WAV 必须是漫剧专用音色目录内的相对路径。")
    path = layout.at(VOICES, *value.parts)
    return data_path(Path(check_tts_path(path, VOICES, layout)), kind="file")


def _run_cosyvoice(layout: DataLayout, tools: MediaTools, config_path: Path, document: dict, episode: Episode,
                   targets: dict[str, Path]) -> None:
    cache = layout.at(TTS_CACHE, kind="dir")

    def activity() -> bool | None:
        return protected_activity(cache)

    _require_idle(activity)
    require_inside(PureWindowsPath(config_path), PureWindowsPath(layout.root))
    config = CosyVoiceConfig.read(config_path)
    exe, base, packages = _runtime(config)
    source = _independent_path(config.source_dir, kind="dir")
    _independent_path(source / "cosyvoice" / "cli" / "cosyvoice.py", kind="file")
    matcha = checked_i_path(source / "third_party" / "Matcha-TTS")
    imports = [source, packages]
    if matcha.is_dir():
        imports.append(_independent_path(matcha, kind="dir"))
    _check_import_trees([*imports, base / "Lib", base / "DLLs"])
    worker = checked_i_path(Path(__file__).with_name("_cosyvoice_worker.py"), kind="file")
    characters = {entry["id"]: entry for entry in document["characters"]}
    work = data_path(cache / f"job-{uuid4().hex[:12]}")
    with data_lock(cache / ".cosyvoice.lock", wait=False):
        work.mkdir()
        try:
            lines = []
            for shot in episode.shots:
                voice = object_field(characters[shot.dialogue.character_id], "voice")
                lines.append({
                    "tts_text": shot.dialogue.spoken_text, "prompt_text": text_field(voice, "prompt_text"),
                    "prompt_wav": str(_reference_wav(layout, voice)),
                    "output": str(data_path(work / f"{shot.id}.wav")),
                })
            model = work / "model"
            _stage_model(config.model_dir, model)
            request = data_path(work / "request.json")
            with request.open("x", encoding="utf-8", newline="\n") as file:
                file.write(json_text({"model": str(model), "imports": list(map(str, imports)), "lines": lines}))
            environment = _worker_env(work, exe, base, packages)
            _require_idle(activity)
            result = subprocess.run([str(exe), "-I", "-S", "-B", "-X", "utf8", str(worker), str(request)],
                                    executable=str(exe), cwd=work, env=environment,
                                    capture_output=True, encoding="utf-8", errors="replace")
            if result.returncode:
                raise RuntimeError(f"独立 CosyVoice 子进程失败（{result.returncode}）：{result.stderr.strip()}")
            for shot, line in zip(episode.shots, lines, strict=True):
                tools.encode(*local_input(Path(line["output"])), "-ar", str(SAMPLE_RATE), "-ac", "1",
                             "-c:a", "pcm_s16le", str(data_path(targets[shot.id])), cwd=work)
        finally:
            remove_created_child(cache, work)


def _mock_wav(path: Path, text: str) -> None:
    samples = SAMPLE_RATE * min(400, 30 + 11 * len(text)) // 100
    data = array("h", (round(4400 * math.sin(2 * math.pi * 440 * index / SAMPLE_RATE)) for index in range(samples)))
    with data_path(path).open("xb") as output, wave.open(output, "wb") as wav:
        wav.setparams((1, 2, SAMPLE_RATE, 0, "NONE", "not compressed"))
        wav.writeframes(data.tobytes())


def dialogue_frames(tools: MediaTools, path: Path) -> int:
    samples = wav_samples(tools, path)
    return (samples + SAMPLES_PER_FRAME - 1) // SAMPLES_PER_FRAME


def sync_tts(layout: DataLayout, tools: MediaTools, identity: str, *, mock: bool = False,
             config: Path | None = None, pre_roll: int = 6, post_roll: int = 9) -> Episode:
    if mock == (config is not None):
        raise ValueError("请选择显式 --mock 或提供真实模式的 --config。")
    if any(type(frames) is not int or frames < 0 for frames in (pre_roll, post_roll)):
        raise ValueError("句前和句后留白必须是非负整数帧。")
    manifest = layout.at(EPISODES, episode_id(identity), "episode.json", kind="file")
    document, episode = load_episode(manifest)
    for shot in episode.shots:
        shot_id(shot.id)
    runs = data_path(manifest.parent / "voice_runs")
    runs.mkdir(exist_ok=True)
    directory = data_path(runs / uuid4().hex[:12])
    with new_directory(directory):
        targets = {shot.id: data_path(directory / f"{shot.id}.wav") for shot in episode.shots}
        if mock:
            for shot in episode.shots:
                _mock_wav(targets[shot.id], shot.dialogue.spoken_text)
        else:
            _run_cosyvoice(layout, tools, config, document, episode, targets)

        lengths = {key: dialogue_frames(tools, path) for key, path in targets.items()}
        promote_episode(document, episode)
        for spec in document["shots"]:
            target = targets[spec["id"]].relative_to(manifest.parent).as_posix()
            spec["versions"][spec["active_version"]]["audio_path"] = target
            set_shot_review(spec, "pending", "")
        retime_episode(document, episode, lengths, pre_roll=pre_roll, post_roll=post_roll)
        updated = write_episode(manifest, document, episode.manifest_sha256)
    return updated
