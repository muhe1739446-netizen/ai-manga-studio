import shutil
import stat
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.ai_manga_studio import media, paths


TOOLS = ("ffmpeg", "ffprobe")
SAFE_BIN = Path(r"C:\Programs\FFmpeg\bin")
CWD = Path(r"I:\scratch\render")
REPARSE = stat.FILE_ATTRIBUTE_REPARSE_POINT


def _metadata(mode, attributes=0):
    return SimpleNamespace(st_mode=mode, st_file_attributes=attributes, st_nlink=1)


@pytest.fixture
def windows(monkeypatch):
    search_path = []
    targets = {"C:": r"\Device\HarddiskVolume2", "I:": r"\Device\HarddiskVolume7", "H:": r"\Device\HarddiskVolume9"}
    entries = {SAFE_BIN / f"{tool}.exe": _metadata(stat.S_IFREG) for tool in TOOLS}
    visited, drive_roots, started = [], [], []

    def query_dos_device(drive, buffer, size):
        if drive not in targets:
            return 0
        buffer.value = targets[drive]
        return len(buffer.value) + 1

    def drive_type(root):
        drive_roots.append(root)
        return 3

    def lstat(path):
        visited.append(path)
        if path in entries:
            return entries[path]
        if path.suffix == ".exe":
            raise FileNotFoundError(path)
        return _metadata(stat.S_IFDIR)

    def run(argv, *, executable, cwd, **kwargs):
        started.append((argv, executable, cwd))
        return SimpleNamespace(returncode=0, stdout=f"{Path(executable).stem} version 9.1-full_build\n", stderr="")

    def implicit_search(*args, **kwargs):
        pytest.fail("Executable lookup must use only the checked absolute paths")

    kernel = SimpleNamespace(QueryDosDeviceW=query_dos_device, GetDriveTypeW=drive_type)
    monkeypatch.setattr(paths.ctypes.windll, "kernel32", kernel)
    monkeypatch.setattr(Path, "lstat", lstat)
    monkeypatch.setattr(shutil, "which", implicit_search)
    monkeypatch.setattr(media.os, "get_exec_path", lambda: list(map(str, search_path)))
    monkeypatch.setattr(media.subprocess, "run", run)
    return SimpleNamespace(search_path=search_path, targets=targets, entries=entries, visited=visited,
                           drive_roots=drive_roots, started=started)


def _detect_from_safe_bin(windows, *earlier_entries):
    windows.search_path[:] = [*earlier_entries, SAFE_BIN]
    tools = media.MediaTools.detect(CWD)
    commands = [str(SAFE_BIN / f"{tool}.exe") for tool in TOOLS]
    assert (tools.ffmpeg, tools.ffprobe) == tuple(commands)
    assert windows.started == [([command, "-version"], command, CWD) for command in commands]
    return tools


@pytest.mark.parametrize(("mode", "flags", "nested"), [
    (stat.S_IFDIR, REPARSE, False),
    (stat.S_IFDIR, REPARSE, True),
    (stat.S_IFLNK, 0, True),
])
def test_detect_does_not_enter_redirected_path_directory(windows, mode, flags, nested):
    redirect = Path(r"I:\routed")
    bad_bin = redirect / "bin" if nested else redirect
    windows.entries[redirect] = _metadata(mode, flags)
    _detect_from_safe_bin(windows, bad_bin)
    assert redirect in windows.visited
    assert not any(redirect in visited.parents for visited in windows.visited)


@pytest.mark.parametrize("mapping", [
    r"\??\<AGENT_RUNTIME_DIR>",
    r"\Device\Mup\server\share",
    r"\DEVICE\HARDDISKVOLUME9",
    r"\Device\HarddiskVolume9\CompanionAgent",
])
def test_detect_does_not_open_subst_network_or_protected_volume_alias(windows, mapping):
    windows.targets["S:"] = mapping
    _detect_from_safe_bin(windows, Path(r"S:\bin"))
    assert not any(path.drive == "S:" for path in windows.visited)
    assert "S:\\" not in windows.drive_roots and "H:\\" not in windows.drive_roots


@pytest.mark.parametrize(("mode", "flags"), [(stat.S_IFREG, REPARSE), (stat.S_IFLNK, 0), (stat.S_IFDIR, 0)])
def test_detect_skips_disallowed_executable_files(windows, mode, flags):
    earlier_bin = Path(r"I:\earlier\bin")
    bad_files = [earlier_bin / f"{tool}.exe" for tool in TOOLS]
    for path in bad_files:
        windows.entries[path] = _metadata(mode, flags)
    _detect_from_safe_bin(windows, earlier_bin)
    assert all(path in windows.visited for path in bad_files)


def test_detect_refuses_h_unc_and_relative_entries_without_implicit_lookup(windows):
    windows.search_path[:] = [r"<AGENT_RUNTIME_DIR>\bin", r"\\server\share\bin", r"\\?\I:\bin", "I:bin", "", "."]
    windows.entries[CWD / "ffmpeg.exe"] = _metadata(stat.S_IFREG)
    with pytest.raises(RuntimeError, match="ffmpeg"):
        media.MediaTools.detect(CWD)
    assert not windows.visited and not windows.drive_roots and not windows.started


def test_run_revalidates_executable_after_detection(windows):
    tools = _detect_from_safe_bin(windows)
    windows.entries[Path(tools.ffmpeg)] = _metadata(stat.S_IFREG, REPARSE)
    with pytest.raises(paths.IsolationError, match="重解析点"):
        tools.encode("-version", cwd=CWD)
    assert len(windows.started) == 2


@pytest.mark.parametrize("problem", ["other-drive", "redirected-parent", "subst"])
def test_run_rejects_unsafe_working_directory_before_launch(windows, problem):
    tools = _detect_from_safe_bin(windows)
    windows.visited.clear()
    cwd = CWD
    if problem == "other-drive":
        cwd = SAFE_BIN
    elif problem == "redirected-parent":
        windows.entries[cwd.parent] = _metadata(stat.S_IFDIR, REPARSE)
    else:
        windows.targets["I:"] = r"\??\<AGENT_RUNTIME_DIR>"
    with pytest.raises(paths.IsolationError):
        tools.encode("-version", cwd=cwd)
    assert len(windows.started) == 2
    assert cwd not in windows.visited and Path(tools.ffmpeg) not in windows.visited
