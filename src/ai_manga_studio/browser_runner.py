import json
import math
import os
import re
import stat
import subprocess
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from pathlib import Path, PureWindowsPath
from uuid import uuid4

from .paths import (DATA_ROOT, QUEUE, SCRATCH, DataLayout, IsolationError, atomic_write, checked_local_path, data_lock,
                    data_path, require_inside)


PROTOCOL = "ai-manga-studio/1"
STATUSES = frozenset({"ok", "needs_login", "captcha_blocked", "two_factor_blocked", "payment_blocked", "quota_blocked",
                      "selector_changed", "timeout", "error"})
TEMPLATES = frozenset({"chatgpt_image", "muse_video"})
DOWNLOAD_NAMES = ("original.png", "original.jpg", "original.jpeg", "original.webp", "original.mp4")
PROBE_OWNER = "probe:muse"
MAX_EXECUTABLE_JUNCTIONS = 8
_GLOBAL_LAYOUT = DataLayout()


class BrowserBusy(RuntimeError):
    pass


def provider_job_id(value: object) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,199}", value):
        raise ValueError("无效的服务端任务 ID。")
    return value


@dataclass(frozen=True)
class Invocation:
    argv: tuple[str, ...]
    script_path: Path
    work: Path
    request: dict
    timeout_seconds: float


Transport = Callable[[Invocation], subprocess.CompletedProcess[str]]


@dataclass(frozen=True)
class BrowserReceipt:
    status: str
    payload: dict = field(default_factory=dict)
    work: Path | None = None


def _receipt(result: subprocess.CompletedProcess[str], work: Path) -> BrowserReceipt:
    replies = []
    for line in result.stdout.split("\n"):
        try:
            item = json.loads(line)
        except ValueError:
            continue
        if isinstance(item, dict) and item.get("protocol") == PROTOCOL:
            replies.append(item)
    if result.returncode or len(replies) != 1:
        return BrowserReceipt("error")
    reply = replies[0]
    status = reply.get("status")
    try:
        if (not isinstance(status, str) or status not in STATUSES or type(reply.get("released")) is not bool
                or type(reply.get("submission_not_attempted", False)) is not bool):
            raise ValueError("无效的浏览器回执。")
        if "provider_job_id" in reply:
            provider_job_id(reply["provider_job_id"])
        if "space_id" in reply and (type(reply["space_id"]) is not int or reply["space_id"] <= 0):
            raise ValueError("无效的浏览器任务空间 ID。")
    except ValueError:
        return BrowserReceipt("error")
    return BrowserReceipt(status if reply["released"] else "error", reply, work)


def _resolve_executable(path: Path) -> Path:
    if path.name.lower() != "ego-browser.exe":
        raise IsolationError("需要 ego-browser.exe 的绝对路径。")
    for hops in range(MAX_EXECUTABLE_JUNCTIONS + 1):
        candidate = PureWindowsPath(path)
        require_inside(candidate, PureWindowsPath(candidate.anchor))
        # Check the new drive before examining any component of this target.
        part = checked_local_path(Path(candidate.anchor), kind="dir")
        components = candidate.parts[1:]
        for index, name in enumerate(components):
            part /= name
            info = part.lstat()
            is_directory = stat.S_ISDIR(info.st_mode)
            is_reparse = stat.S_ISLNK(info.st_mode) or info.st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT
            if is_reparse:
                if part.is_relative_to(DATA_ROOT) or DATA_ROOT.is_relative_to(part):
                    raise IsolationError(f"漫剧数据目录拒绝经过重解析点：{part}")
                if (index == len(components) - 1 or not is_directory
                        or getattr(info, "st_reparse_tag", None) != stat.IO_REPARSE_TAG_MOUNT_POINT):
                    raise IsolationError(f"可执行文件定位仅允许经过目录联接：{part}")
                if hops == MAX_EXECUTABLE_JUNCTIONS:
                    raise IsolationError(f"ego-browser 目录联接超过 {MAX_EXECUTABLE_JUNCTIONS} 跳：{part}")
                target = str(part.readlink())
                if target.startswith(("\\\\?\\", "\\??\\")):
                    target = target[4:]
                if not re.match(r"[A-Za-z]:\\", target):
                    raise IsolationError(f"目录联接目标必须是本地盘符绝对路径：{part}")
                path = Path(target).joinpath(*components[index + 1:])
                break
            if index < len(components) - 1 and not is_directory:
                raise IsolationError(f"要求目录：{part}")
        else:
            return checked_local_path(path, kind="file", reject_hardlinks=True)


def _executable(path: Path | None) -> Path:
    if path is not None:
        return _resolve_executable(path)
    for directory in os.get_exec_path():
        try:
            return _resolve_executable(Path(directory) / "ego-browser.exe")
        except (OSError, IsolationError):
            continue
    raise RuntimeError("PATH 中没有可安全执行的 ego-browser.exe，请指定实体目录中的 --ego-exe。")


def _process(job: Invocation) -> subprocess.CompletedProcess[str]:
    work = data_path(job.work, kind="dir")
    executable = str(checked_local_path(Path(job.argv[0]), kind="file", reject_hardlinks=True))
    environment = {**os.environ, "TEMP": str(work), "TMP": str(work), "TMPDIR": str(work)}
    return subprocess.run([executable, *job.argv[1:]], executable=executable, shell=False, cwd=work, env=environment,
                          stdin=subprocess.DEVNULL, capture_output=True, timeout=job.timeout_seconds,
                          encoding="utf-8", errors="replace")


@contextmanager
def _browser_lock() -> Iterator[Path]:
    directory = _GLOBAL_LAYOUT.at(QUEUE)
    directory.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        try:
            stack.enter_context(data_lock(directory / ".ego-browser.lock", wait=False))
        except OSError as error:
            raise BrowserBusy("无法取得全机 ego-browser 锁，当前轮已停止。") from error
        yield data_path(directory / ".ego-browser-inflight.json")


def check_browser_interlock(layout: DataLayout, owner: str, *, confirm_idle: bool = False) -> None:
    """Clear an uncertain round only after manual confirmation for its owner."""
    with _browser_lock() as marker:
        if marker.exists():
            recorded = json.loads(data_path(marker, kind="file").read_bytes())
            if recorded.get("owner") != owner or recorded.get("data_root") != str(layout.root):
                raise BrowserBusy("未确认的浏览器轮次属于另一任务。")
            if not confirm_idle:
                raise BrowserBusy("请核对上一轮已停止后，再使用 --confirm-ego-idle 恢复任务。")
            data_path(marker, kind="file").unlink()


def _script(template: str, request: dict) -> str:
    templates = Path(__file__).with_name("ego_scripts")
    data = json.dumps(request, ensure_ascii=False, allow_nan=False)
    sources = [checked_local_path(templates / name, kind="file").read_text(encoding="utf-8")
               for name in ("common.mjs", f"{template}.mjs")]
    return "\n".join([f"const job = JSON.parse({json.dumps(data, ensure_ascii=False)});", *sources])


class BrowserRunner:
    def __init__(self, layout: DataLayout, *, executable: Path | None = None, transport: Transport | None = None):
        self.layout = layout
        self.executable = executable
        self.transport = transport

    @property
    def mode(self) -> str:
        return "live" if self.transport is None else "mock"

    def run(self, template: str, request: dict, *, timeout_seconds: float = 90,
            before_launch: Callable[[], None] | None = None) -> BrowserReceipt:
        if template not in TEMPLATES or not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise ValueError("无效的浏览器任务模板或超时。")
        live = self.transport is None
        with _browser_lock() as marker:
            if live and marker.exists():
                owner = json.loads(data_path(marker, kind="file").read_bytes()).get("owner")
                raise BrowserBusy(f"浏览器上一轮状态未确认，请先核对空闲状态（{owner}）。")
            command = str(_executable(self.executable)) if live or self.executable is not None else "ego-browser.exe"
            identity = uuid4().hex
            work = self.layout.at(SCRATCH, "ego_downloads", identity)
            work.mkdir(parents=True, exist_ok=False)
            script = self.layout.at(SCRATCH, "ego_jobs", f"{identity}.mjs")
            script.parent.mkdir(parents=True, exist_ok=True)
            payload = {**request, "round_id": identity,
                       "download_paths": {name: data_path(work / name).as_posix() for name in DOWNLOAD_NAMES}}
            with data_path(script).open("x", encoding="utf-8", newline="\n") as file:
                file.write(_script(template, payload))
            uri = data_path(script, kind="file").as_uri().replace("'", "%27")
            invocation = Invocation((command, "nodejs", "-e", f"await import('{uri}')"), script, work,
                                    payload, timeout_seconds)
            if before_launch is not None:
                before_launch()
            if live:
                # A lost CLI may leave the SDK round active in the browser process.
                # Keep a durable interlock until the script acknowledges cleanup.
                owner = request.get("input_hash", PROBE_OWNER)
                raw = json.dumps({"owner": owner, "data_root": str(self.layout.root), "round": identity}).encode("utf-8")
                atomic_write(marker, raw)
            try:
                completed = (self.transport if self.transport is not None else _process)(invocation)
                reply = _receipt(completed, work)
            except (TimeoutError, subprocess.TimeoutExpired):
                return BrowserReceipt("timeout")
            except OSError:
                return BrowserReceipt("error")
            if live and reply.payload.get("released"):
                data_path(marker, kind="file").unlink()
            return reply
