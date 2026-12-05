import json
import os
import re
import subprocess
from pathlib import Path, PureWindowsPath

from . import paths


PROTECTED = re.compile(r"CompanionAgent|da[-_ ]?fei[-_ ]?yu|(?:big[-_ ]?)?fat[-_ ]?fish|(?<![a-z])h:[\\/]", re.I)
_CONFLICT = re.compile(rf"{PROTECTED.pattern}|cosy[-_ ]?voice", re.I)
_HOST = re.compile(r"python(?:[0-9.]*|w)|uvicorn|gunicorn|node|java|dotnet", re.I)

_INVENTORY = r"""
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
$p = @(Get-CimInstance Win32_Process -Property ProcessId,Name,ExecutablePath,CommandLine |
    Select-Object ProcessId,Name,ExecutablePath,CommandLine)
$s = @(Get-CimInstance Win32_Service -Property Name,DisplayName,PathName,State,ProcessId |
    Where-Object { $_.State -ne 'Stopped' } | Select-Object Name,DisplayName,PathName,State,ProcessId)
$t = @(Get-NetTCPConnection -State Listen | Select-Object -ExpandProperty OwningProcess -Unique)
@{ processes = $p; services = $s; listeners = $t } | ConvertTo-Json -Depth 4 -Compress
"""


def _match(record: dict, *fields: str) -> bool:
    return any(_CONFLICT.search(record[field] or "") for field in fields)


def _command_args(command: str) -> list[str]:
    """Accept simple Windows arguments; ambiguous quoting stays unknown."""
    if any(char in command for char in '\r\n\0') or '\\"' in command:
        return []
    arguments = []
    remaining = command.strip(" \t")
    while remaining:
        match = re.match(r'(?:"([^"]*)"|([^ \t"]+))(?=[ \t]|$)', remaining)
        if not match:
            return []
        arguments.append(match[1] if match[1] is not None else match[2])
        remaining = remaining[match.end():].lstrip(" \t")
    return arguments


def _script_entry(name: str, command: str) -> tuple[PureWindowsPath | None, list[str]]:
    """Read only the actual entry operand, never paths in later application arguments."""
    arguments = _command_args(command)
    host = PureWindowsPath(name).stem.casefold()
    if not arguments or PureWindowsPath(arguments[0]).stem.casefold() != host:
        return None, []
    index = 1
    if host.startswith("python"):
        extensions = (".py", ".pyw")
        flags = {"-b", "-bb", "-B", "-E", "-I", "-O", "-OO", "-P", "-q", "-R", "-s", "-S", "-u", "-v", "-vv"}
        while index < len(arguments) and arguments[index].startswith("-"):
            option = arguments[index]
            index += 1
            if option == "--":
                break
            if option in ("-W", "-X"):
                if index == len(arguments):
                    return None, []
                index += 1
            elif option not in flags and not option.startswith(("-W", "-X")):
                # Module, inline-code and unknown options do not identify an absolute script.
                return None, []
    elif host == "node":
        extensions = (".js", ".mjs", ".cjs")
        if arguments[index:index + 1] == ["--"]:
            index += 1
    elif host == "java":
        extensions = (".jar",)
        if arguments[index:index + 1] != ["-jar"]:
            return None, []
        index += 1
    elif host == "dotnet":
        extensions = (".dll",)
        if arguments[index:index + 1] == ["exec"]:
            index += 1
    else:
        # Uvicorn and Gunicorn resolve module names using an unknown working directory.
        return None, []
    if index >= len(arguments) or arguments[index].startswith("-"):
        return None, []
    entry = PureWindowsPath(arguments[index])
    if entry.suffix.lower() not in extensions:
        return None, []
    return entry, arguments[index + 1:]


def _absolute_entry(entry: PureWindowsPath | None) -> bool:
    if entry is None or not re.fullmatch(r"[a-gi-z]:", entry.drive, re.I):
        return False
    try:
        paths.require_inside(entry, PureWindowsPath(entry.anchor))
    except paths.IsolationError:
        return False
    # Inspect device mappings only. The script and both volumes stay unopened.
    target = paths._dos_target(entry.drive.upper())
    return bool(re.fullmatch(r"\\device\\harddiskvolume[0-9]+", target)) and target != paths._dos_target("H:")


def classify_activity(snapshot: dict, *, own_pid: int, system_root: str,
                      launcher_pid: int | None = None) -> bool | None:
    """True means a conflict. False requires a readable Windows inventory."""
    processes = {row["ProcessId"]: row for row in snapshot["processes"]}
    if own_pid not in processes:
        return None
    services = snapshot["services"]
    listeners = set(snapshot["listeners"])
    if any(_match(row, "Name", "DisplayName", "PathName") for row in services):
        return True
    service_hosts = {}
    for row in services:
        service_hosts.setdefault(row["ProcessId"], []).append(row["PathName"])

    uncertain = bool(listeners.difference(processes, {0, 4})) or any(not row["PathName"] for row in services)
    system_bin = str(Path(system_root) / "System32").casefold() + "\\"
    project_cli = PureWindowsPath(__file__).parents[2] / "phase2a.py"
    for pid, row in processes.items():
        if pid in (0, 4, own_pid):
            continue
        name, executable, command = (row[key] or "" for key in ("Name", "ExecutablePath", "CommandLine"))
        if any(PROTECTED.search(field) for field in (name, executable, command)):
            return True
        host = _HOST.fullmatch(Path(name).stem)
        entry, arguments = _script_entry(name, command) if host else (None, [])
        local_entry = _absolute_entry(entry)
        if pid == launcher_pid and entry == project_cli and arguments[:1] == ["sync-tts"]:
            if local_entry and _absolute_entry(PureWindowsPath(executable)):
                continue
            uncertain = True
        # Shells may mention the action in their arguments.
        cli = re.search(r"phase2a\.py[\"']?\s+sync-tts(?:\s|$)", command, re.I)
        shell = name.casefold() in {"cmd.exe", "powershell.exe", "pwsh.exe"}
        if (_CONFLICT.search(name) or _CONFLICT.search(executable)
                or (not (shell and cli) and _CONFLICT.search(command))):
            return True
        if host and not local_entry:
            # Loading a model can occupy the GPU before a process starts listening.
            uncertain = True
        if not command and (host or pid in listeners):
            paths = service_hosts.get(pid, [])
            # Built-in Windows services can hide the host command line from a non-admin.
            if not paths or any(not (path or "").strip('"').casefold().startswith(system_bin) for path in paths):
                uncertain = True
    return None if uncertain else False


def protected_activity(cache: Path, *, launcher_pid: int | None = None) -> bool | None:
    """Read process, service and listener ownership metadata without contacting a listener."""
    try:
        system_root = os.environ["SystemRoot"]
        system_bin = Path(system_root) / "System32"
        exe = str(paths.checked_local_path(system_bin / "WindowsPowerShell" / "v1.0" / "powershell.exe", kind="file"))
        modules = system_bin / "WindowsPowerShell" / "v1.0" / "Modules"
        environment = {name: str(cache) for name in ("TEMP", "TMP", "TMPDIR", "USERPROFILE", "APPDATA", "LOCALAPPDATA")}
        environment.update({"SystemRoot": system_root, "WINDIR": system_root, "PATH": str(system_bin),
                            "PSModulePath": str(modules), "PSModuleAnalysisCachePath": str(cache / "module-analysis")})
        result = subprocess.run([exe, "-NoLogo", "-NoProfile", "-NonInteractive", "-Command", _INVENTORY],
                                executable=exe, cwd=cache, env=environment, capture_output=True,
                                encoding="utf-8", timeout=25, check=True)
        return classify_activity(json.loads(result.stdout), own_pid=os.getpid(), system_root=system_root,
                                 launcher_pid=launcher_pid)
    except (OSError, ValueError, TypeError, KeyError, subprocess.SubprocessError):
        return None
