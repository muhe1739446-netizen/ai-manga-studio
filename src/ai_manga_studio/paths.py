import ctypes
import hashlib
import json
import msvcrt
import os
import re
import shutil
import stat
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath
from uuid import uuid4


DATA_ROOT = Path(r"<MANGA_DATA_DIR>")
CHARACTERS = "characters_角色资产库"
VOICES = "tts_漫剧专用音色"
TTS_CACHE = "tts_漫剧专用缓存"
EPISODES = "episodes_分集工程"
EXPORTS = "exports_成片输出"
QUEUE = "queue_漫剧任务队列"
SCRATCH = "scratch_漫剧专用临时"
DATA_DIRS = (CHARACTERS, VOICES, TTS_CACHE, EPISODES, EXPORTS, QUEUE, SCRATCH)


class IsolationError(ValueError):
    pass


def require_inside(path: PureWindowsPath, root: PureWindowsPath) -> None:
    if not path.is_absolute() or not path.is_relative_to(root):
        raise IsolationError(f"路径必须位于 {root} 内：{path}")
    for part in path.parts[1:]:
        if (
            part in (".", "..")
            or part.endswith((" ", "."))
            or PureWindowsPath(part).is_reserved()
            or any(ord(char) < 32 or char in ':<>"|?*' for char in part)
        ):
            raise IsolationError(f"路径含有不允许的 Windows 文件名：{part!r}")


def _dos_target(drive: str) -> str:
    device = ctypes.create_unicode_buffer(32768)
    if ctypes.windll.kernel32.QueryDosDeviceW(drive, device, len(device)):
        return device.value.casefold()
    return ""


def _require_local_volume(drive: str) -> None:
    if os.name != "nt":
        raise IsolationError("运行时路径需要本机 Windows 磁盘。")
    drive = drive.upper()
    if not re.fullmatch(r"[A-GI-Z]:", drive):
        raise IsolationError(f"拒绝禁区或非本地盘符：{drive}")
    # DOS device names expose drive-letter aliases without opening the H: volume.
    target = _dos_target(drive)
    if (
        not re.fullmatch(r"\\device\\harddiskvolume[0-9]+", target)
        or target == _dos_target("H:")
        or ctypes.windll.kernel32.GetDriveTypeW(f"{drive}\\") != 3
    ):
        raise IsolationError(f"{drive} 必须指向独立的本地磁盘卷，拒绝 SUBST、网络盘和 H 盘别名。")


def checked_local_path(path: Path, *, kind: str | None = None, root: PureWindowsPath | None = None,
                       reject_hardlinks: bool = False) -> Path:
    """Check each ancestor before entering it, including junctions with missing targets."""
    path = Path(path)
    windows_path = PureWindowsPath(path)
    require_inside(windows_path, root if root is not None else PureWindowsPath(windows_path.anchor))
    _require_local_volume(windows_path.drive)
    for part in (*reversed(path.parents), path):
        try:
            info = part.lstat()
        except FileNotFoundError:
            if kind is not None:
                raise
            break
        if stat.S_ISLNK(info.st_mode) or info.st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT:
            raise IsolationError(f"拒绝经过重解析点：{part}")
        if (part != path or kind == "dir") and not stat.S_ISDIR(info.st_mode):
            raise IsolationError(f"要求目录：{part}")
        if kind == "file" and part == path and not stat.S_ISREG(info.st_mode):
            raise IsolationError(f"要求普通文件：{part}")
        if reject_hardlinks and stat.S_ISREG(info.st_mode) and info.st_nlink != 1:
            raise IsolationError(f"拒绝共享硬链接文件：{part}")
    return path


def checked_i_path(path: Path, *, kind: str | None = None) -> Path:
    return checked_local_path(path, kind=kind, root=PureWindowsPath("I:/"), reject_hardlinks=True)


def data_path(path: Path, *, kind: str | None = None) -> Path:
    require_inside(PureWindowsPath(path), PureWindowsPath(DATA_ROOT))
    return checked_i_path(path, kind=kind)


@dataclass(frozen=True)
class DataLayout:
    root: Path = DATA_ROOT

    def at(self, branch: str, *parts: str, kind: str | None = None) -> Path:
        if branch not in DATA_DIRS:
            raise IsolationError(f"未登记的数据目录：{branch}")
        base = self.root / branch
        path = base.joinpath(*parts)
        require_inside(PureWindowsPath(path), PureWindowsPath(base))
        return data_path(path, kind=kind)

    def initialize(self) -> None:
        for branch in DATA_DIRS:
            self.at(branch).mkdir(parents=True, exist_ok=True)
            self.at(branch, kind="dir")


def remove_created_child(parent: Path, child: Path) -> None:
    """The caller must prove ownership before removing a direct child."""
    parent = checked_i_path(parent, kind="dir")
    child = checked_i_path(child, kind="dir")
    if child.parent != parent:
        raise IsolationError("只能清理指定父目录中的直接子目录。")
    for folder, directories, files in os.walk(child, followlinks=False):
        for name in directories + files:
            checked_i_path(Path(folder) / name)
    shutil.rmtree(child)


@contextmanager
def new_directory(path: Path) -> Iterator[Path]:
    """Reserve a fresh directory and remove incomplete output when a step fails."""
    checked_i_path(path.parent, kind="dir")
    checked_i_path(path).mkdir(exist_ok=False)
    try:
        yield path
    except BaseException:
        remove_created_child(path.parent, path)
        raise


@contextmanager
def data_lock(path: Path, *, wait: bool = True) -> Iterator[None]:
    """Serialize writers across Windows processes using a file in the data tree."""
    with data_path(path).open("a+b") as file:
        file.seek(0)
        msvcrt.locking(file.fileno(), msvcrt.LK_LOCK if wait else msvcrt.LK_NBLCK, 1)
        try:
            yield
        finally:
            msvcrt.locking(file.fileno(), msvcrt.LK_UNLCK, 1)


def json_text(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"


def file_sha256(path: Path) -> str:
    with data_path(path, kind="file").open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def atomic_write(path: Path, raw: bytes) -> None:
    """Replace a data file atomically. The caller serializes competing writes."""
    path = data_path(path)
    temporary = data_path(path.with_name(f".{uuid4().hex}.tmp"))
    try:
        with temporary.open("xb") as file:
            file.write(raw)
            file.flush()
            os.fsync(file.fileno())
        data_path(temporary, kind="file").replace(data_path(path))
    finally:
        data_path(temporary).unlink(missing_ok=True)


def publish_once(path: Path, generate: Callable[[Path], None]) -> None:
    """Publish by a same-directory Windows rename, with no replacement of an existing file."""
    path = data_path(path)
    if path.exists():
        data_path(path, kind="file")
        return
    temporary = data_path(path.with_name(f".{uuid4().hex}{path.suffix}"))
    try:
        generate(temporary)
        data_path(temporary, kind="file")
        try:
            temporary.rename(path)
        except FileExistsError:
            data_path(path, kind="file")
    finally:
        temporary.unlink(missing_ok=True)
