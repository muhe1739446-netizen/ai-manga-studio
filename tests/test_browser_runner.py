import json
import os
import stat
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from urllib.parse import unquote

import pytest

from src.ai_manga_studio import browser_runner, paths
from src.ai_manga_studio.browser_runner import BrowserBusy, BrowserRunner, check_browser_interlock
from src.ai_manga_studio.paths import QUEUE, SCRATCH, DataLayout, IsolationError, checked_local_path, data_lock, data_path
from src.ai_manga_studio.providers import mock_reply


pytestmark = pytest.mark.usefixtures("isolated_browser_lock")
REQUEST = {"operation": "probe"}


def test_stage_utf8_and_pass_only_escaped_file_uri(layout):
    nested = DataLayout(layout.root / "中文 空格 '$(危险)`")
    request = {"operation": "submit", "prompt": "中文😀\n\"'); process.exit(1); //"}

    def transport(job):
        content = job.script_path.read_bytes()
        assert not content.startswith(b"\xef\xbb\xbf")
        prefix = content.decode("utf-8").splitlines()[0]
        assert json.loads(json.loads(prefix.removeprefix("const job = JSON.parse(").removesuffix(");")))["prompt"] == request["prompt"]
        assert job.script_path.parent == nested.at(SCRATCH, "ego_jobs")
        assert job.work.parent == nested.at(SCRATCH, "ego_downloads")
        assert job.argv[:3] == ("ego-browser.exe", "nodejs", "-e")
        entry = job.argv[3]
        assert entry.isascii() and '"' not in entry and "$" not in entry and entry.count("'") == 2
        assert unquote(entry.split("'")[1]) == f"file:///{job.script_path.as_posix()}"
        return mock_reply(job, provider_job_id="existing-job")

    assert BrowserRunner(nested, transport=transport).run("chatgpt_image", request).status == "ok"


def test_machine_wide_lock_across_runners_and_layouts(layout):
    entered, release = Event(), Event()

    def first(job):
        entered.set()
        assert release.wait(5)
        return mock_reply(job)

    def forbidden(*args):
        pytest.fail("a second transport or claim entered the serial browser section")

    second = BrowserRunner(DataLayout(layout.root / "other"), transport=forbidden)
    with ThreadPoolExecutor(max_workers=1) as workers:
        pending = workers.submit(BrowserRunner(layout, transport=first).run, "muse_video", REQUEST)
        try:
            assert entered.wait(5)
            with pytest.raises(BrowserBusy):
                second.run("muse_video", REQUEST, before_launch=forbidden)
        finally:
            release.set()
        assert pending.result(timeout=5).status == "ok"
    assert BrowserRunner(layout, transport=mock_reply).run("muse_video", REQUEST).status == "ok"


def test_mutex_is_shared_with_a_second_process(layout):
    child = """
import sys
from pathlib import Path
from src.ai_manga_studio import browser_runner as browser
from src.ai_manga_studio.paths import DataLayout
browser._GLOBAL_LAYOUT = DataLayout(Path(sys.argv[1]))
try:
    browser.BrowserRunner(browser._GLOBAL_LAYOUT, transport=lambda job: sys.exit(2)).run('muse_video', {})
except browser.BrowserBusy:
    sys.exit(7)
sys.exit(3)
"""
    with data_lock(layout.at(QUEUE, ".ego-browser.lock"), wait=False):
        result = subprocess.run([sys.executable, "-B", "-X", "utf8", "-c", child, str(layout.root)],
                                cwd=Path(__file__).parent.parent, timeout=10, capture_output=True)
    assert result.returncode == 7, result.stderr.decode("utf-8")


@pytest.mark.parametrize("location", ["h-drive", "subst", "junction"])
def test_reject_unsafe_ego_executable_before_entering_it(layout, monkeypatch, location):
    redirected = layout.root / "redirected"
    redirected.mkdir()
    original_lstat = Path.lstat
    original_target = paths._dos_target

    def dos_target(drive):
        return r"\??\I:\alias" if drive == "S:" else original_target(drive)

    def lstat(path):
        assert path.drive not in {"H:", "S:"} and redirected not in path.parents
        if path == redirected:
            return SimpleNamespace(st_mode=stat.S_IFDIR, st_file_attributes=stat.FILE_ATTRIBUTE_REPARSE_POINT,
                                   st_reparse_tag=stat.IO_REPARSE_TAG_MOUNT_POINT)
        return original_lstat(path)

    monkeypatch.setattr(paths, "_dos_target", dos_target)
    monkeypatch.setattr(Path, "lstat", lstat)
    monkeypatch.setattr(Path, "readlink", lambda path: pytest.fail("unsafe target reached readlink"))
    target = {"h-drive": Path("H:/禁区"), "subst": Path("S:/bin"), "junction": redirected}[location]
    runner = BrowserRunner(layout, executable=target / "ego-browser.exe",
                           transport=lambda job: pytest.fail("unsafe executable reached transport"))
    with pytest.raises(IsolationError):
        runner.run("muse_video", REQUEST)


@pytest.fixture
def ego_install(monkeypatch):
    active = Path(r"C:\Users\fixture\.local\share\ego\active_version_dir")
    current = Path(r"C:\Program Files\Citro Labs\ego lite\Application\Current")
    physical = current.with_name("0.6.4.28") / "ego-browser.exe"
    links = {active: "\\\\?\\" + str(current), current: "\\\\?\\" + str(physical.parent)}
    file = SimpleNamespace(st_mode=stat.S_IFREG, st_file_attributes=0, st_nlink=1)
    entries = {physical: file}
    reads = []
    original_lstat = Path.lstat
    original_target = paths._dos_target
    targets = {"H:": r"\device\harddiskvolume9876", "J:": r"\device\harddiskvolume9876",
               "S:": r"\??\C:\substituted", "N:": r"\device\mup\server\share"}

    def dos_target(drive):
        return targets[drive] if drive in targets else original_target(drive)

    def lstat(path):
        assert path.drive not in targets and not path.drive.startswith("\\\\")
        if path.drive != "C:":
            return original_lstat(path)
        assert not any(link in path.parents for link in links), f"queried a child before validating its target: {path}"
        if path in links:
            return SimpleNamespace(st_mode=stat.S_IFDIR, st_file_attributes=stat.FILE_ATTRIBUTE_REPARSE_POINT,
                                   st_reparse_tag=stat.IO_REPARSE_TAG_MOUNT_POINT)
        return entries.get(path, SimpleNamespace(st_mode=stat.S_IFDIR, st_file_attributes=0))

    def readlink(path):
        reads.append(path)
        return Path(links[path])

    monkeypatch.setattr(paths, "_dos_target", dos_target)
    monkeypatch.setattr(Path, "lstat", lstat)
    monkeypatch.setattr(Path, "readlink", readlink)
    monkeypatch.setattr(browser_runner.os, "get_exec_path", lambda: [str(active)])
    return SimpleNamespace(active=active, current=current, physical=physical, links=links, reads=reads, entries=entries)


@pytest.mark.parametrize("explicit", [False, True], ids=["path", "explicit"])
def test_ego_executes_physical_target_of_local_junction_chain(layout, monkeypatch, ego_install, explicit):
    def process(argv, *, executable, **options):
        assert argv[0] == executable == str(ego_install.physical)
        assert options["shell"] is False
        return mock_reply(SimpleNamespace(argv=argv))

    monkeypatch.setattr(browser_runner.subprocess, "run", process)
    candidate = ego_install.active / "ego-browser.exe" if explicit else None
    assert BrowserRunner(layout, executable=candidate).run("muse_video", REQUEST).status == "ok"
    assert ego_install.reads == [ego_install.active, ego_install.current]


@pytest.mark.parametrize("target", [r"H:\protected", r"J:\alias", r"N:\remote", r"\??\S:\alias",
                                     r"\\?\UNC\server\share", r"\\?\Volume{deadbeef}\Application"])
def test_reject_unsafe_target_at_second_junction_before_lstat(ego_install, target):
    ego_install.links[ego_install.current] = target
    with pytest.raises(IsolationError, match="本地|盘符"):
        browser_runner._executable(ego_install.active / "ego-browser.exe")
    assert ego_install.reads == [ego_install.active, ego_install.current]


@pytest.mark.parametrize("cycle", [True, False], ids=["cycle", "long-chain"])
def test_ego_rejects_junction_chains_beyond_the_hop_limit(ego_install, cycle):
    if cycle:
        ego_install.links[ego_install.current] = str(ego_install.active)
    else:
        link = ego_install.current
        for index in range(browser_runner.MAX_EXECUTABLE_JUNCTIONS - 1):
            target = link.with_name(f"hop-{index}")
            ego_install.links[link] = str(target)
            link = target
        ego_install.links[link] = str(ego_install.physical.parent)
    with pytest.raises(IsolationError, match="超过 8 跳"):
        browser_runner._executable(ego_install.active / "ego-browser.exe")
    assert len(ego_install.reads) == browser_runner.MAX_EXECUTABLE_JUNCTIONS


def test_ego_rechecks_physical_target_before_subprocess(layout, monkeypatch, ego_install):
    def replace_executable():
        ego_install.entries[ego_install.physical] = SimpleNamespace(
            st_mode=stat.S_IFLNK, st_file_attributes=stat.FILE_ATTRIBUTE_REPARSE_POINT)

    monkeypatch.setattr(browser_runner.subprocess, "run", lambda *args, **kwargs: pytest.fail("launched a replaced EXE"))
    with pytest.raises(IsolationError, match="重解析点"):
        BrowserRunner(layout).run("muse_video", REQUEST, before_launch=replace_executable)


@pytest.mark.parametrize("folder", ["data_root", "ego_jobs", "ego_downloads"])
def test_reject_data_or_scratch_reparse_ancestor(layout, monkeypatch, folder):
    ancestor = layout.root if folder == "data_root" else layout.at(SCRATCH, folder)
    ancestor.mkdir(exist_ok=True)
    original_lstat = Path.lstat

    def lstat(path):
        assert ancestor not in path.parents
        if path == ancestor:
            return SimpleNamespace(st_mode=stat.S_IFDIR, st_file_attributes=stat.FILE_ATTRIBUTE_REPARSE_POINT,
                                   st_reparse_tag=stat.IO_REPARSE_TAG_MOUNT_POINT)
        return original_lstat(path)

    monkeypatch.setattr(Path, "lstat", lstat)
    monkeypatch.setattr(Path, "readlink", lambda path: pytest.fail("data path must not read junction targets"))
    with pytest.raises(IsolationError, match="重解析点"):
        BrowserRunner(layout, transport=mock_reply).run("muse_video", REQUEST)


def test_native_process_uses_explicit_executable_and_never_uses_a_shell(layout, monkeypatch):
    executable = layout.at(SCRATCH, "ego-browser.exe")
    executable.touch()
    marker = layout.at(QUEUE, ".ego-browser-inflight.json")

    def process(argv, **options):
        assert isinstance(argv, list)
        assert options["executable"] == argv[0] == str(executable)
        assert options["shell"] is False
        assert options["cwd"].parent == layout.at(SCRATCH, "ego_downloads")
        assert options["env"]["TEMP"] == options["env"]["TMP"] == str(options["cwd"])
        assert marker.is_file()
        return mock_reply(SimpleNamespace(argv=argv))

    monkeypatch.setattr(browser_runner.subprocess, "run", process)
    assert BrowserRunner(layout, executable=executable).run("muse_video", REQUEST).status == "ok"
    assert not marker.exists()


@pytest.mark.parametrize("failure", ["timeout", "duplicate", "nonzero", "unclean"])
def test_uncertain_browser_round_holds_durable_interlock(layout, monkeypatch, failure):
    executable = layout.at(SCRATCH, "ego-browser.exe")
    executable.touch()

    def process(job):
        if failure == "timeout":
            raise subprocess.TimeoutExpired(job.argv, job.timeout_seconds)
        reply = mock_reply(job, released=failure != "unclean")
        if failure == "duplicate":
            reply.stdout *= 2
        if failure == "nonzero":
            reply.returncode = 1
        return reply

    monkeypatch.setattr(browser_runner, "_process", process)
    runner = BrowserRunner(layout, executable=executable)
    assert runner.run("muse_video", REQUEST).status == ("timeout" if failure == "timeout" else "error")
    marker = layout.at(QUEUE, ".ego-browser-inflight.json")
    assert json.loads(marker.read_bytes())["owner"] == browser_runner.PROBE_OWNER
    with pytest.raises(BrowserBusy, match="状态未确认"):
        runner.run("chatgpt_image", REQUEST | {"input_hash": "another-job"})
    with pytest.raises(BrowserBusy, match="另一任务"):
        check_browser_interlock(layout, "another-job", confirm_idle=True)
    with pytest.raises(BrowserBusy, match="confirm-ego-idle"):
        check_browser_interlock(layout, browser_runner.PROBE_OWNER)
    check_browser_interlock(layout, browser_runner.PROBE_OWNER, confirm_idle=True)
    assert not marker.exists()


NODE_FIXTURE = """
import { writeFile } from 'node:fs/promises';
import { pathToFileURL } from 'node:url';

const [script, scenario] = process.argv.slice(2);
const actions = [];
const element = (textContent = '', extra = {}) => ({ textContent, getClientRects: () => [1], ...extra });
const option = (value, label) => ({ value, label, parentElement: {} });
const nodes = {
  account: [element('fixture-account')], prompt: [element()], submit: [element()], ready: [element()],
  upload: [element('', { matches: selector => selector.includes('file'), multiple: true })],
  duration: [element('', { tagName: 'SELECT', options: [option('5', '5 s'), option('10', '10 秒')] })],
  resolution: [element('', { tagName: 'SELECT', options: [option('hd', '1920 × 1080')] })],
  native_audio: [element()],
};
if (scenario === 'login') nodes.needs_login = [element()];
globalThis.document = { querySelectorAll: key => nodes[key] ?? [] };
globalThis.getComputedStyle = () => ({ visibility: 'visible' });
const page = {
  goto: async url => {
    globalThis.location = new URL(url);
    nodes.download = [element('', { download: 'result.png', href: location.origin + '/official/result.png',
                                     matches: () => scenario !== 'thumbnail' })];
  },
  url: async () => location.href,
  evaluate: async (read, input) => read(input),
  selectOption: async () => { actions.push('select'); },
  setInputFiles: async () => {
    actions.push('upload');
    if (scenario === 'after_upload') nodes.two_factor_blocked = [element()];
  },
  fill: async () => { actions.push('fill'); },
  click: async () => {
    actions.push('click');
    globalThis.location = new URL('/jobs/id-from-page', location);
    return {};
  },
  waitForFunction: async (read, input) => { if (!read(input)) throw new Error('no job ID'); },
  fetch: async (url, { saveAs }) => {
    actions.push('official_fetch');
    await writeFile(saveAs, 'fixture-original');
    return { ok: true, status: 200, url };
  },
};
globalThis.taskSpace = async () => ({
  spaceId: 7,
  pages: async () => [page],
  handOff: async () => { actions.push('handoff'); },
  finish: async ({ keep }) => {
    if (keep.length) throw new Error('unexpected kept tabs');
    actions.push('finish');
  },
});
await import(pathToFileURL(script).href);
console.log(JSON.stringify({ actions }));
"""


@pytest.fixture(scope="module")
def node_exe():
    for directory in os.get_exec_path():
        try:
            return checked_local_path(Path(directory) / "node.exe", kind="file")
        except (IsolationError, OSError):
            continue
    pytest.skip("需要本机 Node.js 来运行离线 JS 接口夹具")


@pytest.mark.parametrize(("scenario", "kind", "operation", "status", "actions"), [
    ("probe", "muse_video", "probe", "ok", ["finish"]),
    ("login", "chatgpt_image", "submit", "needs_login", ["handoff"]),
    ("after_upload", "chatgpt_image", "submit", "two_factor_blocked", ["upload", "handoff"]),
    ("submit", "chatgpt_image", "submit", "ok", ["upload", "fill", "click", "finish"]),
    ("video_tier", "muse_video", "submit", "ok", ["select", "upload", "fill", "click", "finish"]),
    ("stale_tier", "muse_video", "submit", "selector_changed", ["handoff"]),
    ("download", "chatgpt_image", "download", "ok", ["official_fetch", "finish"]),
    ("thumbnail", "chatgpt_image", "download", "selector_changed", ["handoff"]),
])
def test_templates_with_offline_ego_api_fixture(layout, node_exe, scenario, kind, operation, status, actions):
    selectors = {key: key for key in ("account", "prompt", "submit", "upload", "ready", "generating", "download",
                                     "duration", "resolution", "native_audio", "needs_login", "two_factor_blocked")}
    site = {"url": "https://muse.ai/" if kind == "muse_video" else "https://chatgpt.com/",
            "expected_account": "fixture-account", "job_path": "/jobs/{id}", "selectors": selectors}
    reference = layout.at(SCRATCH, "fixture-reference.png")
    reference.touch()
    request = {"operation": operation, "site": site, "references": [reference.as_posix()], "prompt": "首帧测试"}
    if operation == "download":
        request["provider_job_id"] = "observed-id"
    if kind == "muse_video" and operation == "submit":
        request.update(first_frame=reference.as_posix(), target_frames=151 if scenario == "video_tier" else 149,
                       duration_seconds=10)

    def transport(job):
        fixture = data_path(job.script_path.with_stem(job.script_path.stem + "-fixture"))
        fixture.write_text(NODE_FIXTURE, encoding="utf-8", newline="\n")
        environment = {**os.environ, "TEMP": str(job.work), "TMP": str(job.work), "TMPDIR": str(job.work)}
        environment.pop("NODE_OPTIONS", None)
        result = subprocess.run([str(node_exe), str(fixture), str(job.script_path), scenario], timeout=10,
                                cwd=job.work, env=environment, capture_output=True, encoding="utf-8")
        assert result.returncode == 0, result.stderr
        assert json.loads(result.stdout.splitlines()[-1])["actions"] == actions
        return result

    receipt = BrowserRunner(layout, transport=transport).run(kind, request)
    assert receipt.status == status
    if operation == "submit":
        assert receipt.payload["submission_not_attempted"] == (scenario in {"login", "stale_tier"})
    if scenario in {"submit", "video_tier"}:
        assert receipt.payload["provider_job_id"] == "id-from-page"
    if scenario == "download":
        assert receipt.payload["artifact_source"] == "official_download"
        assert (receipt.work / "original.png").read_text(encoding="utf-8") == "fixture-original"
    if scenario == "probe":
        assert receipt.payload["durations_seconds"] == [5, 10] and receipt.payload["resolutions"] == [[1920, 1080]]
        assert receipt.payload["multi_reference"] is receipt.payload["native_audio"] is True
