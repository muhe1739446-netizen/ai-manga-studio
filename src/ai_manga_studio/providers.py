import json
import math
import re
import subprocess
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
from urllib.parse import urlsplit

from PIL import Image

from .browser_runner import PROTOCOL, BrowserReceipt, BrowserRunner, Invocation, provider_job_id
from .characters import inspect_image
from .episode import FPS
from .media import MediaTools, normalize_downloaded_clip
from .paths import QUEUE, SCRATCH, DataLayout, atomic_write, data_lock, data_path, file_sha256, json_text


IMAGE_KIND = "chatgpt_image"
VIDEO_KIND = "muse_video"
ASSET_KINDS = (IMAGE_KIND, VIDEO_KIND)
IMAGE_NAMES = ("original.png", "original.jpg", "original.jpeg", "original.webp")
VIDEO_NAMES = ("original.mp4",)
SITE_HOSTS = {IMAGE_KIND: {"chatgpt.com"}, VIDEO_KIND: {"muse.ai", "www.muse.ai"}}
GATE_SELECTORS = {"needs_login", "captcha_blocked", "two_factor_blocked", "payment_blocked", "quota_blocked"}
PROBE_SELECTORS = {"duration", "resolution", "upload", "native_audio"}
GENERATION_SELECTORS = {"prompt", "submit", "upload", "ready", "generating", "download"}


def read_site_config(path: Path, *kinds: str, probe_only: bool = False) -> dict[str, dict]:
    settings = json.loads(data_path(path, kind="file").read_bytes())
    if not isinstance(settings, dict):
        raise ValueError("站点配置必须是 JSON 对象。")
    result = {}
    for kind in kinds:
        site = settings.get(kind)
        if not isinstance(site, dict):
            raise ValueError(f"缺少 {kind} 的站点配置。")
        url, account, selectors = (site.get(key) for key in ("url", "expected_account", "selectors"))
        if (not isinstance(url, str) or "\\" in url or any(char.isspace() for char in url)
                or not isinstance(account, str) or not account.strip() or "\0" in account
                or not isinstance(selectors, dict)):
            raise ValueError(f"{kind} 站点 URL、账号确认文字或选择器无效。")
        parsed = urlsplit(url)
        if (parsed.scheme != "https" or parsed.hostname not in SITE_HOSTS[kind]
                or parsed.username is not None or parsed.password is not None or parsed.port not in (None, 443)):
            raise ValueError(f"{kind} 站点 URL 必须使用供应商的 HTTPS 地址。")
        required = {"account", *GATE_SELECTORS}
        required.update(PROBE_SELECTORS if probe_only else GENERATION_SELECTORS)
        if kind == VIDEO_KIND and not probe_only:
            required.add("duration")
        if not required <= selectors.keys() or any(not isinstance(value, str) or not value.strip() or "\0" in value
                                                   for value in selectors.values()):
            raise ValueError(f"{kind} 缺少已经核对的页面选择器。")
        job_path = site.get("job_path")
        if not probe_only and (not isinstance(job_path, str)
                               or not re.fullmatch(r"/[A-Za-z0-9_/-]+/\{id\}(?:/[A-Za-z0-9_/-]+)?", job_path)
                               or job_path.startswith("//")):
            raise ValueError(f"{kind} 的 job_path 必须是包含一个 {{id}} 的同站任务路径。")
        result[kind] = {"url": url, "expected_account": account.strip(), "selectors": selectors, "job_path": job_path}
    return result


@dataclass(frozen=True)
class MuseCapabilities:
    durations_seconds: tuple[int | float, ...]
    resolutions: tuple[tuple[int, int], ...]
    multi_reference: bool
    native_audio: bool

    @classmethod
    def from_payload(cls, payload: dict) -> "MuseCapabilities":
        durations = payload.get("durations_seconds")
        resolutions = payload.get("resolutions")
        multi = payload.get("multi_reference")
        audio = payload.get("native_audio")
        if (not isinstance(durations, list) or not durations or
                any(type(value) not in (int, float) or not 0 < value <= 3600 or not math.isfinite(value) for value in durations)
                or not isinstance(resolutions, list) or not resolutions
                or any(not isinstance(value, list) or len(value) != 2
                       or any(type(size) is not int or size <= 0 for size in value) for value in resolutions)
                or type(multi) is not bool or type(audio) is not bool):
            raise ValueError("Muse 时长、分辨率、多参考图或原生环境音观测值无效。")
        return cls(tuple(sorted(set(durations))), tuple(sorted({tuple(value) for value in resolutions})), multi, audio)

    def duration_for(self, target_frames: int) -> int | float:
        if type(target_frames) is not int or target_frames <= 0:
            raise ValueError("target_frames 必须是正整数。")
        for tier in self.durations_seconds:
            if Fraction(str(tier)) * FPS >= target_frames:
                return tier
        raise ValueError(f"{target_frames} 帧超出 Muse 最大单档 {self.durations_seconds[-1]} 秒，请拆镜。")


MOCK_CAPABILITIES = MuseCapabilities((5, 10), ((1280, 720), (1920, 1080)), True, False)


def _capability_path(layout: DataLayout, mode: str) -> Path:
    return layout.at(QUEUE, "muse_capabilities.mock.json" if mode == "mock" else "muse_capabilities.json")


def _capability_document(path: Path) -> dict:
    if not data_path(path).exists():
        return {}
    document = json.loads(data_path(path, kind="file").read_bytes())
    if not isinstance(document, dict):
        raise ValueError("Muse 能力缓存必须是 JSON 对象。")
    return document


def probe_muse(layout: DataLayout, runner: BrowserRunner, site: dict | None = None) -> dict:
    if runner.mode == "live" and site is None:
        raise ValueError("Muse 只读探测需要已核对的站点配置。")
    path = _capability_path(layout, runner.mode)
    path.parent.mkdir(parents=True, exist_ok=True)
    with data_lock(path.with_suffix(".lock"), wait=False):
        previous = _capability_document(path)
        request = {"operation": "probe", "site": site, "space_id": previous.get("space_id")}
        receipt = runner.run(VIDEO_KIND, request)
        payload = receipt.payload
        status = receipt.status
        document = {"site": "muse", "mode": runner.mode, "status": status,
                    "probed_at": datetime.now(timezone.utc).isoformat(), "logged_in": payload.get("logged_in")}
        if "space_id" in payload:
            document["space_id"] = payload["space_id"]
        if status == "ok":
            try:
                if document["logged_in"] is not True:
                    raise ValueError("缺少已登录的页面观测值。")
                document.update(asdict(MuseCapabilities.from_payload(payload)))
            except ValueError:
                document.update(status="selector_changed")
        if site is not None:
            # Bind observations to the browser account and URL supplied at probe time.
            document.update(url=site["url"], account=site["expected_account"])
        atomic_write(path, json_text(document).encode("utf-8"))
        return document


def read_capabilities(layout: DataLayout, runner: BrowserRunner, site: dict | None) -> MuseCapabilities:
    document = _capability_document(_capability_path(layout, runner.mode))
    if runner.mode == "mock" and not document:
        return MOCK_CAPABILITIES
    if (document.get("mode") != runner.mode or document.get("status") != "ok" or document.get("logged_in") is not True
            or (site is not None and (document.get("url"), document.get("account")) !=
                (site["url"], site["expected_account"]))):
        raise ValueError("请先在相同站点和账号上完成 Muse 只读探测。")
    return MuseCapabilities.from_payload(document)


@dataclass(frozen=True)
class Artifact:
    path: Path
    sha256: str


def _downloaded(layout: DataLayout, receipt: BrowserReceipt, allowed: tuple[str, ...]) -> Path:
    name = receipt.payload.get("download_name")
    if (receipt.status != "ok" or receipt.work is None or receipt.payload.get("artifact_source") != "official_download"
            or name not in allowed):
        raise ValueError("只接受供应商官方原件下载回执。")
    work = receipt.work
    if work.parent != layout.at(SCRATCH, "ego_downloads") or not re.fullmatch(r"[0-9a-f]{32}", work.name):
        raise ValueError("官方原件必须来自本轮隔离下载目录。")
    return data_path(work / name, kind="file")


class BrowserProvider:
    def __init__(self, kind: str, runner: BrowserRunner, site: dict | None):
        self.kind = kind
        self.runner = runner
        self.site = site

    def perform(self, operation: str, input_hash: str, *, job_id: str | None = None, space_id: int | None = None,
                before_launch: Callable[[], None] | None = None, **options) -> BrowserReceipt:
        if self.runner.mode == "live" and self.site is None:
            raise ValueError(f"{self.kind} 需要已核对的站点配置。")
        if operation != "submit" or job_id is not None:
            provider_job_id(job_id)
        payload = {**options, "operation": operation, "site": self.site, "input_hash": input_hash,
                   "provider_job_id": job_id, "space_id": space_id}
        return self.runner.run(self.kind, payload, before_launch=before_launch)


class ImageProvider(ABC):
    @abstractmethod
    def prepare_image(self, receipt: BrowserReceipt, *, first_frame: bool) -> Artifact:
        """Verify an original first frame or a reference card before publication."""


class ChatGPTImageProvider(BrowserProvider, ImageProvider):
    def __init__(self, runner: BrowserRunner, site: dict | None = None):
        super().__init__(IMAGE_KIND, runner, site)

    def prepare_image(self, receipt: BrowserReceipt, *, first_frame: bool = True) -> Artifact:
        image = inspect_image(_downloaded(self.runner.layout, receipt, IMAGE_NAMES), first_frame=first_frame)
        return Artifact(image.path, image.sha256)


class MuseVideoProvider(BrowserProvider):
    def __init__(self, runner: BrowserRunner, tools: MediaTools, site: dict | None = None):
        super().__init__(VIDEO_KIND, runner, site)
        self.tools = tools

    def prepare_video(self, receipt: BrowserReceipt, frames: int) -> Artifact:
        source = _downloaded(self.runner.layout, receipt, VIDEO_NAMES)
        target = data_path(source.with_name("normalized.mp4"))
        normalize_downloaded_clip(self.tools, source, target, frames)
        return Artifact(target, file_sha256(target))


def mock_reply(job: Invocation, *, status: str = "ok", **payload) -> subprocess.CompletedProcess[str]:
    reply = {"protocol": PROTOCOL, "status": status, "released": True, **payload}
    return subprocess.CompletedProcess(job.argv, 0, json.dumps(reply, ensure_ascii=False) + "\n", "")


class MockTransport:
    def __init__(self, tools: MediaTools):
        self.tools = tools

    def __call__(self, job: Invocation) -> subprocess.CompletedProcess[str]:
        request = job.request
        operation = request["operation"]
        if operation == "probe":
            return mock_reply(job, logged_in=True, **asdict(MOCK_CAPABILITIES))
        if operation == "submit":
            return mock_reply(job, provider_job_id=f"mock-{request['input_hash']}")
        if operation == "poll":
            return mock_reply(job, ready=True)
        color = request["input_hash"][:6]
        if "target_frames" in request:
            name = "original.mp4"
            seconds = MOCK_CAPABILITIES.duration_for(request["target_frames"])
            target = data_path(job.work / name)
            self.tools.encode("-f", "lavfi", "-i", f"color=c=0x{color}:s=320x180:r=24:d={seconds}",
                              "-an", "-c:v", "libx264", "-threads:v", "1", str(target), cwd=job.work)
        else:
            name = "original.webp"
            with Image.new("RGB", (1024, 576), f"#{color}") as image:
                image.save(data_path(job.work / name), lossless=True)
        return mock_reply(job, artifact_source="official_download", download_name=name)
