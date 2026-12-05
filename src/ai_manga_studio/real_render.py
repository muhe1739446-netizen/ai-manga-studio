import base64
import binascii
import copy
import hashlib
import http.client
import ipaddress
import json
import os
import re
import socket
import time
import wave
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from decimal import Decimal
from io import BytesIO
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import unquote, urlsplit
from urllib.request import (
    HTTPRedirectHandler, ProxyHandler, Request, build_opener, getproxies_environment, proxy_bypass_environment,
)
from uuid import uuid4

from .budget_guard import (
    DEFAULT_MAX_RETRIES_PER_SHOT, SEASON_ACCOUNT_CAP_USD, AccountLedger, BudgetExceededError,
    BudgetGuard, CheckpointStore, PricingProfile, account_scope_for_base_url, build_dry_run_quote,
    build_shot_input_hashes, compose_shot_image_prompt,
)
from .draft_bundle import draft_name, write_bundle
from .draft_importer import write_mock_wav
from .episode import (
    FPS, HEIGHT, SAMPLE_RATE, SAMPLES_PER_FRAME, WIDTH, Episode, Shot, _parse_episode, activate_version,
    check_revision, episode_id as validate_episode_id, load_episode, media_path, promote_episode, review_fields,
    set_shot_review, shot_id as validate_shot_id, version_id, write_episode_locked,
)
from .jianying import TARGET_VERSION, TRACK_TYPES
from .media import MediaTools, conform_inputs, local_input, render_cover, render_mp4, verify_inputs, verify_mp4, wav_samples
from .paths import (
    EPISODES, EXPORTS, DataLayout, atomic_write, data_lock, data_path, file_sha256, json_text,
    new_directory, publish_once,
)
from .pipeline import REPORT, render_episode


STATE_FILE = "real_render_state.json"
ASSETS = "real_render"
DEFAULT_BASE_URL = "https://api.openai.com/v1"
DEFAULT_IMAGE_MODEL = "gpt-image-2.6-flare"
DEFAULT_TTS_MODEL = "gpt-4o-mini-tts"
DEFAULT_TTS_VOICE = "alloy"
TTS_USD_PER_MILLION_CHARS = {"tts-1": 15, "tts-1-hd": 30}
IMAGE_SIZE = "1536x1024"
IMAGE_QUALITY = "medium"
LOOPBACK_HOSTS = ("127.0.0.1", "localhost", "::1")
OPENAI_IMAGE_HOSTS = {"oaidalleapiprodscus.blob.core.windows.net"}
RESPONSE_LIMIT = 48 * 1024 * 1024
RETRYABLE_HTTP_STATUSES = {429, 500, 502, 503, 504}
Transport = Callable[[Request, float], bytes]


class ProviderError(RuntimeError):
    """An API request or a provider response failed."""

    def __init__(
        self,
        message: str,
        *,
        fallback_allowed: bool = False,
        retryable: bool = False,
        uncharged: bool = False,
        retry_after_seconds: int | None = None,
    ):
        super().__init__(message)
        self.fallback_allowed = fallback_allowed
        self.retryable = retryable
        self.uncharged = uncharged
        self.retry_after_seconds = retry_after_seconds


def _url(value: str, *, proxy: bool = False, allow_local_http: bool = False):
    # Keep configuration values and signed download URLs out of diagnostics.
    try:
        if not value or any(not 33 <= ord(char) <= 126 for char in value) or "\\" in value:
            raise ValueError
        parsed = urlsplit(value)
        if not parsed.hostname or parsed.fragment or parsed.port == 0:
            raise ValueError
        if proxy:
            if parsed.scheme == "http" and parsed.path in ("", "/") and not parsed.query:
                return parsed
            raise ValueError
        if parsed.username is not None or parsed.password is not None:
            raise ValueError
        if parsed.scheme == "https" or (
            allow_local_http and parsed.scheme == "http" and parsed.hostname in LOOPBACK_HOSTS
        ):
            return parsed
    except ValueError:
        pass
    if proxy:
        raise ValueError("代理须为 http:// URL。HTTPS 目标通过 HTTP CONNECT 连接。") from None
    raise ValueError("API 或下载地址须为有效的 HTTPS URL。") from None


@dataclass(frozen=True)
class OpenAISettings:
    base_url: str
    image_model: str
    tts_model: str
    tts_voice: str
    api_key: str = field(repr=False)
    proxy: str | None = field(default=None, repr=False)

    @classmethod
    def from_env(cls, proxy: str | None = None) -> "OpenAISettings":
        return cls(
            os.environ.get("OPENAI_BASE_URL") or DEFAULT_BASE_URL,
            os.environ.get("OPENAI_IMAGE_MODEL") or DEFAULT_IMAGE_MODEL,
            os.environ.get("OPENAI_TTS_MODEL") or DEFAULT_TTS_MODEL,
            os.environ.get("OPENAI_TTS_VOICE") or DEFAULT_TTS_VOICE,
            os.environ.get("OPENAI_API_KEY", "").strip(),
            proxy if proxy is not None else os.environ.get("OPENAI_HTTP_PROXY") or None,
        )

    def proxy_for(self, url: str) -> str | None:
        parsed = urlsplit(url)
        if parsed.scheme == "http" and parsed.hostname in LOOPBACK_HOSTS:
            return None
        if self.proxy is not None:
            return self.proxy
        proxies = getproxies_environment()
        if proxy_bypass_environment(parsed.netloc, proxies):
            return None
        return proxies.get(parsed.scheme) or proxies.get("all")

    def endpoint(self, path: str) -> str:
        if _url(self.base_url, allow_local_http=True).query:
            raise ValueError("OPENAI_BASE_URL 须为不含查询参数的 API 根地址。")
        return self.base_url.rstrip("/") + path


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class _HTTPProxy(ProxyHandler):
    def proxy_open(self, req, proxy, type):
        # proxy_for already applied NO_PROXY where appropriate.
        parsed = _url(proxy, proxy=True)
        if parsed.username is not None:
            user = unquote(parsed.username)
            password = unquote(parsed.password or "")
            encoded = base64.b64encode(f"{user}:{password}".encode()).decode("ascii")
            req.add_header("Proxy-Authorization", f"Basic {encoded}")
        req.set_proxy(parsed.netloc.rsplit("@", 1)[-1], parsed.scheme)
        return None


def _image_addresses(url: str, base_url: str) -> list[tuple]:
    try:
        parsed = _url(url)
        base = _url(base_url, allow_local_http=True)
    except ValueError:
        raise ProviderError("OpenAI 返回的图片下载地址须为有效的 HTTPS URL。") from None
    configured = os.environ.get("OPENAI_ALLOWED_IMAGE_HOSTS", "").split(",")
    allowed = {base.hostname, *(host.strip().lower() for host in configured)}
    if base.hostname == urlsplit(DEFAULT_BASE_URL).hostname:
        allowed.update(OPENAI_IMAGE_HOSTS)
    if parsed.hostname not in allowed:
        raise ProviderError("OpenAI 图片下载主机不在允许列表中。")
    try:
        addresses = socket.getaddrinfo(parsed.hostname, parsed.port or 443, type=socket.SOCK_STREAM)
    except OSError:
        raise ProviderError("OpenAI 图片下载主机解析失败。", fallback_allowed=True) from None
    for _, _, _, _, address in addresses:
        ip = ipaddress.ip_address(address[0])
        if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
            ip = ip.ipv4_mapped
        if not ip.is_global or ip.is_multicast or getattr(ip, "is_site_local", False):
            raise ProviderError("OpenAI 图片下载主机须仅解析到公网地址。")
    if not addresses:
        raise ProviderError("OpenAI 图片下载主机解析失败。", fallback_allowed=True)
    return addresses


def _download_image(request: Request, timeout: float, addresses: list[tuple]) -> bytes:
    def connect(_address, connect_timeout, source_address):
        failure = None
        for family, kind, protocol, _, address in addresses:
            try:
                connection = socket.socket(family, kind, protocol)
                try:
                    connection.settimeout(connect_timeout)
                    connection.connect(address)
                    return connection
                except BaseException:
                    connection.close()
                    raise
            except OSError as error:
                failure = error
        raise OSError("无法连接图片下载主机。") from failure

    parsed = urlsplit(request.full_url)
    connection = http.client.HTTPSConnection(parsed.hostname, parsed.port, timeout=timeout)
    # Connect to the checked address while keeping the hostname for TLS and Host.
    connection._create_connection = connect
    try:
        connection.request("GET", request.selector)
        with connection.getresponse() as response:
            if response.status != 200:
                raise HTTPError(request.full_url, response.status, "", response.headers, None)
            return response.read(RESPONSE_LIMIT + 1)
    finally:
        connection.close()


def _image_options(model: str, *, size: str | None = None, quality: str | None = None) -> dict:
    if model == "dall-e-3":
        return {
            "model": model,
            "size": size or "1792x1024",
            "quality": quality or "standard",
            "n": 1,
            "response_format": "b64_json",
        }
    return {"model": model, "size": size or IMAGE_SIZE, "quality": quality or IMAGE_QUALITY, "n": 1}


class OpenAIClient:
    def __init__(self, settings: OpenAISettings | None = None, *, transport: Transport | None = None):
        self.settings = settings if settings is not None else OpenAISettings.from_env()
        self.transport = transport if transport is not None else self._transport
        self.download_transport = transport

    def _transport(self, request: Request, timeout: float) -> bytes:
        proxy = self.settings.proxy_for(request.full_url)
        handler = _HTTPProxy({request.type: proxy}) if proxy else ProxyHandler({})
        with build_opener(handler, _NoRedirect()).open(request, timeout=timeout) as response:
            return response.read(RESPONSE_LIMIT + 1)

    def _request(
        self,
        url: str,
        payload: dict | None = None,
        *,
        transport: Transport | None = None,
        single_attempt: bool = False,
    ) -> bytes:
        headers = {}
        transport = self.transport if transport is None else transport
        if payload is not None:
            if not self.settings.api_key:
                raise ProviderError("OpenAI API 需要 OPENAI_API_KEY。", uncharged=True)
            if not re.fullmatch(r"[!-~]+", self.settings.api_key):
                raise ProviderError("OPENAI_API_KEY 格式无效。", uncharged=True)
            headers = {"Authorization": f"Bearer {self.settings.api_key}", "Content-Type": "application/json"}
            proxy = self.settings.proxy_for(url)
            if proxy is not None:
                _url(proxy, proxy=True)
        body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8") if payload is not None else None
        max_attempts = 1 if single_attempt else 3
        for attempt in range(max_attempts):
            delay = 2 ** attempt
            request = Request(url, data=body, headers=headers)
            try:
                response = transport(request, 120.0)
            except HTTPError as error:
                status = error.code
                retry_after = error.headers.get("Retry-After", "") if error.headers else ""
                error.close()
                retryable = status in RETRYABLE_HTTP_STATUSES
                uncharged = status in {400, 401, 403, 404, 422, 429}
                retry_after_sec = min(15, int(retry_after)) if re.fullmatch(r"[0-9]{1,4}", retry_after) else None
                if attempt == max_attempts - 1 or not retryable:
                    raise ProviderError(
                        f"OpenAI 请求失败（HTTP {status}）。",
                        fallback_allowed=retryable,
                        retryable=retryable,
                        uncharged=uncharged,
                        retry_after_seconds=retry_after_sec,
                    ) from None
                if retry_after_sec is not None:
                    delay = retry_after_sec
            except (URLError, OSError, http.client.HTTPException):
                if payload is not None:
                    raise ProviderError(
                        "OpenAI 生成请求连接失败或超时，服务端处理结果未知。",
                        fallback_allowed=True,
                        retryable=False,
                        uncharged=False,
                    ) from None
                if attempt == max_attempts - 1:
                    raise ProviderError(
                        "OpenAI 连接失败或超时。",
                        fallback_allowed=True,
                        retryable=True,
                        uncharged=False,
                    ) from None
            else:
                if not isinstance(response, bytes) or not 0 < len(response) <= RESPONSE_LIMIT:
                    raise ProviderError("OpenAI 返回空白或过大的响应。", fallback_allowed=True, retryable=True)
                return response
            time.sleep(delay)

    def generate_image(
        self,
        prompt: str,
        *,
        size: str | None = None,
        quality: str | None = None,
        single_attempt: bool = False,
    ) -> tuple[bytes | None, str | None, dict | None]:
        """仅发起计费的 POST /images/generations，分离出 (b64_bytes, download_url, usage)。"""
        response = self._request(
            self.settings.endpoint("/images/generations"),
            {**_image_options(self.settings.image_model, size=size, quality=quality), "prompt": prompt},
            single_attempt=single_attempt,
        )
        try:
            body = json.loads(response)
            item = body["data"][0]
            usage = body.get("usage") if isinstance(body.get("usage"), dict) else None
            if item.get("b64_json"):
                return base64.b64decode(item["b64_json"], validate=True), None, usage
            url = item["url"]
            if not isinstance(url, str):
                raise ValueError
            return None, url, usage
        except (AttributeError, KeyError, IndexError, TypeError, ValueError, binascii.Error):
            raise ProviderError("OpenAI 返回的图片响应无效。", fallback_allowed=True) from None

    def download_image_url(self, url: str) -> bytes:
        """仅下载已生成图片的签名 URL（重试只重发 GET，绝不重发计费 POST）。"""
        addresses = _image_addresses(url, self.settings.base_url)
        transport = self.download_transport
        if transport is None:
            def transport(request, timeout):
                return _download_image(request, timeout, addresses)
        return self._request(url, transport=transport, single_attempt=False)

    def image(
        self,
        prompt: str,
        *,
        size: str | None = None,
        quality: str | None = None,
        single_attempt: bool = False,
    ) -> bytes:
        raw_bytes, url, _usage = self.generate_image(
            prompt, size=size, quality=quality, single_attempt=single_attempt,
        )
        if raw_bytes is not None:
            return raw_bytes
        return self.download_image_url(str(url))

    def speech(self, text: str, *, voice: str | None = None, single_attempt: bool = False) -> bytes:
        if not 0 < len(text) <= 4096:
            raise ProviderError("配音文本须为 1 至 4096 字符。", uncharged=True)
        return self._request(
            self.settings.endpoint("/audio/speech"),
            {
                "model": self.settings.tts_model,
                "voice": voice or self.settings.tts_voice,
                "input": text,
                "response_format": "wav",
            },
            single_attempt=single_attempt,
        )


def _manifest(layout: DataLayout, identity: str) -> Path:
    return layout.at(EPISODES, validate_episode_id(identity), "episode.json", kind="file")


def read_render_state(directory: Path) -> dict:
    path = data_path(directory / STATE_FILE)
    try:
        state = json.loads(data_path(path, kind="file").read_bytes())
    except FileNotFoundError:
        return {"schema_version": 1, "shots": {}}
    if (not isinstance(state, dict) or type(state.get("schema_version")) is not int
            or state["schema_version"] != 1 or not isinstance(state.get("shots"), dict)
            or any(not isinstance(state.get(key, {}), dict) for key in ("shot_versions", "pending_regenerations"))
            or any(not isinstance(entries, dict) for entries in state.get("shot_versions", {}).values())):
        raise ValueError("real_render_state.json 格式无效。")
    json_text(state).encode("utf-8")
    return state


def _save_state(directory: Path, state: dict) -> None:
    atomic_write(directory / STATE_FILE, json_text(state).encode("utf-8"))


def _mark_checkpoint(entry: dict, status: str) -> dict:
    entry.update(status=status, updated_at=datetime.now(UTC).isoformat(timespec="seconds"))
    entry["fallback"] = bool(entry.get("image_fallback") or entry.get("audio_fallback"))
    return entry


def _store_checkpoint(state: dict, identity: str, entry: dict) -> None:
    previous = state["shots"].get(identity)
    version = previous.get("version") if isinstance(previous, dict) else None
    if isinstance(version, str) and version != entry["version"]:
        versions = state.setdefault("shot_versions", {}).setdefault(identity, {})
        versions[version] = previous
        versions.pop(entry["version"], None)
    state["shots"][identity] = entry


def render_checkpoint(state: dict, identity: str, version: str, revision: str | None = None) -> dict:
    pending = state.get("pending_regenerations", {}).get(identity)
    if (revision is not None and isinstance(pending, dict) and pending.get("target_version") == version
            and pending.get("version") == version and pending.get("published_revision") == revision):
        return pending
    value = state["shots"].get(identity)
    if not isinstance(value, dict) or value.get("version") != version:
        value = state.get("shot_versions", {}).get(identity, {}).get(version)
    return value if isinstance(value, dict) and value.get("version") == version else {}


def _recover_regenerations(directory: Path, state: dict, episode: Episode) -> None:
    pending = state.get("pending_regenerations", {})
    changed = False
    for shot in episode.shots:
        entry = pending.get(shot.id)
        if not isinstance(entry, dict) or not entry.get("published_revision"):
            continue
        version = entry.get("target_version")
        published = shot.versions.get(version) if isinstance(version, str) and entry.get("version") == version else None
        if (published and published.first_frame_path
                and published.first_frame_path.relative_to(directory).as_posix() == entry.get("image_path")
                and published.audio_path.relative_to(directory).as_posix() == entry.get("audio_path")):
            _finish_regeneration(state, shot.id, entry)
            changed = True
    if changed:
        _save_state(directory, state)


def _finish_regeneration(state: dict, identity: str, entry: dict) -> None:
    _store_checkpoint(state, identity, {key: value for key, value in entry.items() if key not in _JOURNAL_FIELDS})
    pending = state["pending_regenerations"]
    del pending[identity]
    if not pending:
        del state["pending_regenerations"]


_JOURNAL_FIELDS = {"source_revision", "target_version", "request_inputs", "regenerate_audio", "published_revision",
                   "force"}


def _digest(*inputs: object) -> str:
    return hashlib.sha256(json.dumps(inputs, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


def _string(spec: dict, key: str, default: str = "") -> str:
    value = spec.get(key)
    return value if isinstance(value, str) and value.strip() else default


def _silent(spec: dict, shot: Shot) -> bool:
    return spec.get("is_silent") is True or not shot.dialogue.spoken_text.strip(" \t\r\n\u200b")


@dataclass(frozen=True)
class _Inputs:
    prompt: str
    text: str
    silent: bool
    note: str
    image_hash: str
    tts_hash: str


def _inputs(
    document: dict,
    spec: dict,
    shot: Shot,
    settings: OpenAISettings,
    mode: str,
    *,
    prompt: str,
    note: str,
    size: str | None = None,
    quality: str | None = None,
    tts_voice: str | None = None,
) -> _Inputs:
    full_prompt = compose_shot_image_prompt(document, spec, shot, prompt_override=prompt, note=note)
    silent = _silent(spec, shot)
    text = "" if silent else shot.dialogue.spoken_text
    image_config = ()
    if mode == "live":
        options = _image_options(settings.image_model, size=size, quality=quality)
        image_config = (settings.base_url, settings.image_model, options["size"], options["quality"])
    actual_voice = tts_voice or settings.tts_voice
    voice_config = (settings.base_url, settings.tts_model, actual_voice) if mode == "live" and not silent else ()
    return _Inputs(full_prompt, text, silent, note,
                   _digest(1, mode, image_config, shot.id, full_prompt, shot.subtitle.text,
                           _string(document, "title"), _string(spec, "visual")),
                   _digest(1, mode, voice_config, text, shot.dialogue.frames.length))


def _selectors(episode: Episode, shots: Iterable[str] | None, force_shots: Iterable[str]) -> tuple[set[str], set[str]]:
    known = {validate_shot_id(shot.id) for shot in episode.shots}
    selected = known if shots is None else {validate_shot_id(shot) for shot in shots}
    forced = {validate_shot_id(shot) for shot in force_shots}
    if unknown := (selected | forced) - known:
        raise ValueError("镜头不存在：" + "、".join(sorted(unknown)))
    return selected | forced, forced


def _cached(directory: Path, entry: dict, shot: Shot, inputs: _Inputs, kind: str, *, allow_fallback: bool = False) -> Path | None:
    key, digest, suffix = ("image", inputs.image_hash, ".png") if kind == "image" else ("tts", inputs.tts_hash, ".wav")
    if entry.get(f"{key}_input_hash") != digest or (entry.get(f"{kind}_fallback") is not False and not allow_fallback):
        return None
    relative = entry.get(f"{kind}_path")
    if not isinstance(relative, str):
        return None
    try:
        path = media_path(directory, relative, suffix)
        if path.parent != directory / ASSETS / shot.id:
            return None
        if file_sha256(path) == entry.get(f"{kind}_sha256"):
            return path
    except (FileNotFoundError, ValueError):
        pass
    return None


def _matches_checkpoint(previous: dict, entry: dict, status: str) -> bool:
    return previous.get("status") == status and all(previous.get(key) == value for key, value in entry.items())


def _version_prompts(spec: dict, shot: Shot) -> tuple[str, str]:
    version = spec.get("versions", {}).get(shot.active_version, {})
    return _string(version, "real_render_image_prompt"), _string(version, "real_render_note")


def _protected(spec: dict, shot: Shot) -> bool:
    entry = spec.get("versions", {}).get(shot.active_version, {})
    return shot.version.review_status != "pending" or shot.version.video_path is not None or "asset_tasks" in entry


def _next_version(shot: Shot) -> str:
    return version_id(f"v{max(int(name[1:]) for name in shot.versions) + 1}")


def _regeneration_plan(episode: Episode, version: str, mode: str, inputs: _Inputs, *, regenerate_audio: bool,
                       force: bool = False) -> dict:
    return {"source_revision": episode.manifest_sha256, "target_version": version, "mode": mode,
            "request_inputs": _digest(inputs.image_hash, inputs.tts_hash), "regenerate_audio": regenerate_audio,
            **({"force": True} if force else {})}


def _pending_checkpoint(state: dict, identity: str, plan: dict) -> dict:
    entry = state.get("pending_regenerations", {}).get(identity)
    if (isinstance(entry, dict) and entry.get("version") == plan["target_version"]
            and entry.get("force", False) == plan.get("force", False)
            and all(entry.get(key) == value for key, value in plan.items())):
        return entry
    return {}


def _start_regeneration(directory: Path, state: dict, identity: str, plan: dict, inputs: _Inputs
                        ) -> tuple[dict, Callable[[dict, str], None]]:
    prior = _pending_checkpoint(state, identity, plan)
    pending = state.setdefault("pending_regenerations", {})

    def save(entry: dict, status: str) -> None:
        checkpoint = {**entry, **plan}
        checkpoint.pop("published_revision", None)
        pending[identity] = _mark_checkpoint(checkpoint, status)
        _save_state(directory, state)

    if not prior:
        save({"version": plan["target_version"], "image_input_hash": inputs.image_hash,
              "tts_input_hash": inputs.tts_hash}, "running")
    return prior, save


def _publish_regenerations(manifest: Path, document: dict, revision: str, state: dict,
                           assets: dict[str, tuple[Path | None, Path]]) -> Episode:
    directory = manifest.parent
    pending = state["pending_regenerations"]
    published_revision = hashlib.sha256(json_text(document).encode("utf-8")).hexdigest()
    for identity in assets:
        pending[identity]["published_revision"] = published_revision
    _save_state(directory, state)
    check_revision(revision, file_sha256(manifest))
    for identity, (image, audio) in assets.items():
        entry = pending[identity]
        check_revision(entry["source_revision"], revision)
        for kind, path in (("image", image), ("audio", audio)):
            if (path is None or path.relative_to(directory).as_posix() != entry[f"{kind}_path"]
                    or file_sha256(data_path(path, kind="file")) != entry[f"{kind}_sha256"]):
                raise ValueError(f"镜头 {identity} 的重生成素材与检查点校验值不符，请重试。")
    updated = write_episode_locked(manifest, document, revision)
    for identity in assets:
        _finish_regeneration(state, identity, pending[identity])
    _save_state(directory, state)
    return updated


def estimate_render_cost(
    layout: DataLayout, episode_id: str, *, mode: str = "live", proxy: str | None = None,
    shots: Iterable[str] | None = None, force_shots: Iterable[str] = (),
) -> dict:
    manifest = _manifest(layout, episode_id)
    document, episode = load_episode(manifest)
    return estimate_loaded_render_cost(manifest.parent, document, episode, mode=mode, proxy=proxy,
                                       shots=shots, force_shots=force_shots)


def estimate_loaded_render_cost(
    directory: Path, document: dict, episode: Episode, *, mode: str = "live", proxy: str | None = None,
    shots: Iterable[str] | None = None, force_shots: Iterable[str] = (), state: dict | None = None,
) -> dict:
    _check_mode(mode)
    selected, forced = _selectors(episode, shots, force_shots)
    settings = OpenAISettings.from_env(proxy)
    if state is None:
        state = read_render_state(directory)
    cached_images = pending_images = cached_tts = pending_tts = pending_tts_chars = skipped = 0
    for spec, shot in zip(document["shots"], episode.shots, strict=True):
        if shot.id not in selected:
            continue
        protected = _protected(spec, shot)
        if protected and shot.id not in forced:
            skipped += 1
            continue
        prompt, note = _version_prompts(spec, shot)
        inputs = _inputs(document, spec, shot, settings, mode, prompt=prompt, note=note)
        if shot.id in forced:
            version = _next_version(shot) if protected else shot.active_version
            plan = _regeneration_plan(episode, version, mode, inputs, regenerate_audio=True, force=True)
            entry = _pending_checkpoint(state, shot.id, plan)
        else:
            entry = render_checkpoint(state, shot.id, shot.active_version, episode.manifest_sha256)
        if _cached(directory, entry, shot, inputs, "image"):
            cached_images += 1
        else:
            pending_images += 1
        if not inputs.silent:
            if _cached(directory, entry, shot, inputs, "audio"):
                cached_tts += 1
            else:
                pending_tts += 1
                pending_tts_chars += len(inputs.text)
    # The current image API prices output tokens and prompt tokens. Without a measured
    # usage estimate, a pending image has no reliable flat rate for this request.
    official = settings.base_url.rstrip("/") == DEFAULT_BASE_URL
    tts_rate = TTS_USD_PER_MILLION_CHARS.get(settings.tts_model) if official else None
    tts_known = not pending_tts or tts_rate is not None
    pricing_known = mode == "mock" or (not pending_images and tts_known)
    usd = (pending_tts_chars * (tts_rate or 0) / 1_000_000 if mode == "live" else 0.0) if pricing_known else None
    return {
        "total_shots": len(selected), "cached_image_shots": cached_images, "pending_image_shots": pending_images,
        "cached_tts_shots": cached_tts, "pending_tts_shots": pending_tts,
        "skipped_shots": skipped, "mode": mode, "pricing_known": pricing_known,
        "estimated_usd": round(usd, 6) if usd is not None else None,
        "estimated_cny": round(usd * 7.2, 6) if usd is not None else None,
        "image_model": settings.image_model, "tts_model": settings.tts_model,
        "api_key_configured": bool(settings.api_key), "proxy_configured": bool(settings.proxy_for(settings.base_url)),
    }


def _check_mode(mode: str) -> None:
    if mode not in ("mock", "live"):
        raise ValueError("渲染模式须为 mock 或 live。")


def _require_pillow() -> None:
    try:
        from PIL import Image, ImageDraw, ImageFont, ImageOps  # noqa: F401
    except ImportError:
        raise RuntimeError("Phase 3 图像渲染需要 Pillow，请在当前 Python 环境安装 Pillow。") from None


def _png(raw: bytes) -> bytes:
    from PIL import Image, ImageOps

    try:
        with Image.open(BytesIO(raw), formats=("PNG", "JPEG", "WEBP")) as image:
            if getattr(image, "n_frames", 1) != 1 or image.width * image.height > 25_000_000:
                raise ValueError
            frame = ImageOps.fit(ImageOps.exif_transpose(image).convert("RGB"), (WIDTH, HEIGHT),
                                 method=Image.Resampling.LANCZOS)
    except (OSError, SyntaxError, ValueError, Image.DecompressionBombError):
        raise ProviderError("OpenAI 图片无法解码为单帧图像。", fallback_allowed=True) from None
    with frame, BytesIO() as buffer:
        frame.save(buffer, format="PNG")
        return buffer.getvalue()


def _placeholder_image(target: Path, document: dict, spec: dict, shot: Shot, inputs: _Inputs, *, fallback: bool) -> None:
    from PIL import Image, ImageDraw

    from .storyboard import _fit, _font, _palette

    scene = _string(spec, "scene", "分镜")
    _, dark, light, accent = _palette(scene, _string(spec, "lighting"), int(inputs.image_hash[:8], 16))
    with Image.new("RGB", (WIDTH, HEIGHT), dark) as frame, BytesIO() as buffer:
        draw = ImageDraw.Draw(frame)
        draw.rectangle((80, 80, 1839, 999), fill=light)
        draw.rectangle((120, 120, 1799, 959), fill=dark, outline=accent, width=3)
        color = "#ffd18a" if fallback else accent
        draw.text((175, 165), f"{'缺图兜底' if fallback else '离线预演'}  /  {shot.id}", font=_font(36), fill=color)
        for y, text, size, rows in (
            (270, _string(document, "title", document["episode_id"]), 68, 1),
            (420, scene, 48, 2),
            (560, _string(spec, "visual", inputs.prompt.splitlines()[0]), 42, 3),
            (785, inputs.note or shot.subtitle.text, 38, 2),
        ):
            font = _font(size)
            for index, line in enumerate(_fit(" ".join(text.split()), font, 1500, rows)):
                draw.text((175, y + index * (size + 10)), line, font=font, fill="#edf4f6")
        frame.save(buffer, format="PNG")
        atomic_write(target, buffer.getvalue())


def _normalize_speech(tools: MediaTools, target: Path, raw: bytes, frames: int) -> None:
    source = target.with_name(f".{uuid4().hex}.wav")
    normalized = target.with_name(f".{uuid4().hex}.wav")
    required = frames * SAMPLES_PER_FRAME
    try:
        with data_path(source).open("xb") as file:
            file.write(raw)
        try:
            tools.encode("-xerror", *local_input(source), "-map", "0:a:0", "-vn", "-ac", "1",
                         "-ar", str(SAMPLE_RATE), "-c:a", "pcm_s16le", str(data_path(normalized)), cwd=source.parent)
            samples = wav_samples(tools, normalized)
        except (RuntimeError, ValueError, KeyError):
            raise ProviderError("OpenAI 配音无法解码为有效 WAV。", fallback_allowed=True) from None
        filters = []
        # Preserve the shot and subtitle timing from the source episode.
        if samples > required:
            ratio = samples / required
            while ratio > 2:
                filters.append("atempo=2")
                ratio /= 2
            filters.append(f"atempo={ratio:.9f}")
        filters.extend((f"apad=whole_len={required}", f"atrim=end_sample={required}"))
        tools.encode(*local_input(normalized), "-af", ",".join(filters), "-c:a", "pcm_s16le",
                     str(data_path(target)), cwd=target.parent)
        if wav_samples(tools, target) != required:
            raise RuntimeError("标准化配音样本数与镜头时长不一致。")
    finally:
        for temporary in (source, normalized):
            data_path(temporary).unlink(missing_ok=True)


def _write_mock_audio(target: Path, frames: int, *, silent: bool) -> None:
    publish_once(target, lambda path: write_mock_wav(path, frames, silent=silent))


def _remember(directory: Path, entry: dict, path: Path, kind: str, digest: str | None, fallback: bool) -> None:
    entry.update({f"{kind}_path": path.relative_to(directory).as_posix(),
                  f"{kind}_sha256": file_sha256(path), f"{kind}_fallback": fallback,
                  ("tts_input_hash" if kind == "audio" else "image_input_hash"): digest})


def _offline_forbidden_transport(_request: Request, _timeout: float) -> bytes:
    raise RuntimeError("离线试跑模式（--dry-run-offline）严禁发起任何外部网络或付费 API 请求。")


def _measure_wav_seconds(raw: bytes) -> Decimal | None:
    """用标准库快速读取原始 WAV 字节的真实播放秒数，用于按分钟计费 TTS 精确结算。"""
    try:
        with wave.open(BytesIO(raw), "rb") as audio:
            rate = audio.getframerate()
            frames = audio.getnframes()
            if rate > 0 and frames > 0:
                return Decimal(frames) / Decimal(rate)
    except (OSError, wave.Error, EOFError):
        return None
    return None


def _resolve_effective_settings(
    document: dict,
    *,
    proxy: str | None = None,
    image_model: str | None = None,
    image_size: str | None = None,
    image_quality: str | None = None,
    tts_model: str | None = None,
    offline: bool = False,
) -> tuple[OpenAISettings, str | None, str | None]:
    """统一解析报价与实弹渲染的模型、分辨率与质量档位（显式参数 > 环境变量 > 分集参数 > 默认值）。"""
    render_params = (
        document.get("source", {}).get("render_parameters", {})
        if isinstance(document.get("source"), dict) else {}
    )
    if not isinstance(render_params, dict):
        render_params = {}
    env_settings = (
        OpenAISettings(
            DEFAULT_BASE_URL,
            os.environ.get("OPENAI_IMAGE_MODEL") or DEFAULT_IMAGE_MODEL,
            os.environ.get("OPENAI_TTS_MODEL") or DEFAULT_TTS_MODEL,
            os.environ.get("OPENAI_TTS_VOICE") or DEFAULT_TTS_VOICE,
            api_key="",
            proxy=None,
        )
        if offline
        else OpenAISettings.from_env(proxy)
    )
    resolved_image_model = (
        image_model
        or os.environ.get("OPENAI_IMAGE_MODEL")
        or (render_params.get("openai_image_model") if isinstance(render_params.get("openai_image_model"), str) else None)
        or env_settings.image_model
    )
    resolved_tts_model = (
        tts_model
        or os.environ.get("OPENAI_TTS_MODEL")
        or (render_params.get("tts_primary_model") if isinstance(render_params.get("tts_primary_model"), str) else None)
        or env_settings.tts_model
    )
    resolved_size = (
        image_size
        or (render_params.get("openai_image_size") if isinstance(render_params.get("openai_image_size"), str) else None)
    )
    resolved_quality = (
        image_quality
        or (render_params.get("openai_image_quality") if isinstance(render_params.get("openai_image_quality"), str) else None)
    )
    effective = OpenAISettings(
        env_settings.base_url,
        str(resolved_image_model),
        str(resolved_tts_model),
        env_settings.tts_voice,
        api_key=env_settings.api_key,
        proxy=env_settings.proxy,
    )
    return effective, (str(resolved_size) if resolved_size else None), (str(resolved_quality) if resolved_quality else None)


def _resolve_pricing(
    settings: OpenAISettings,
    *,
    image_size: str | None = None,
    image_quality: str | None = None,
    max_retries_per_shot: int = DEFAULT_MAX_RETRIES_PER_SHOT,
    retry_buffer_ratio: Decimal | float | str | None = None,
    muse_usd_per_second: Decimal | float | str = Decimal("0.00"),
) -> PricingProfile:
    options = _image_options(settings.image_model, size=image_size, quality=image_quality)
    kwargs: dict[str, object] = {
        "image_model": settings.image_model,
        "image_size": options["size"],
        "image_quality": options["quality"],
        "tts_model": settings.tts_model,
        "max_retries_per_shot": max_retries_per_shot,
        "muse_usd_per_second": muse_usd_per_second,
    }
    if retry_buffer_ratio is not None:
        kwargs["retry_buffer_ratio"] = retry_buffer_ratio
    return PricingProfile(**kwargs)


def _shot_voice_override(document: dict, shot: Shot, settings: OpenAISettings) -> str:
    if os.environ.get("OPENAI_TTS_VOICE"):
        return settings.tts_voice
    for character in document.get("characters", ()):
        if isinstance(character, dict) and character.get("id") == shot.dialogue.character_id:
            preset = character.get("voice_preset")
            if isinstance(preset, dict) and isinstance(preset.get("openai_voice"), str) and preset["openai_voice"].strip():
                return preset["openai_voice"].strip()
    return settings.tts_voice


def dry_run_quote_episode(
    layout: DataLayout,
    episode_id: str,
    *,
    max_budget_usd: Decimal | float | int | str = SEASON_ACCOUNT_CAP_USD,
    account_cap_usd: Decimal | float | int | str = SEASON_ACCOUNT_CAP_USD,
    image_model: str | None = None,
    image_size: str | None = None,
    image_quality: str | None = None,
    tts_model: str | None = None,
    max_retries_per_shot: int = DEFAULT_MAX_RETRIES_PER_SHOT,
    retry_buffer_ratio: Decimal | float | str | None = None,
    muse_usd_per_second: Decimal | float | str = Decimal("0.00"),
    shots: Iterable[str] | None = None,
    force_shots: Iterable[str] = (),
) -> dict[str, object]:
    """纯离线只读生成指定分集的 Dry-Run 精算报价单（不读 API Key、不写盘、不联网）。"""
    manifest = _manifest(layout, episode_id)
    directory = manifest.parent
    document, episode = load_episode(manifest)
    safe_settings, resolved_size, resolved_quality = _resolve_effective_settings(
        document,
        image_model=image_model,
        image_size=image_size,
        image_quality=image_quality,
        tts_model=tts_model,
        offline=True,
    )
    pricing = _resolve_pricing(
        safe_settings,
        image_size=resolved_size,
        image_quality=resolved_quality,
        max_retries_per_shot=max_retries_per_shot,
        retry_buffer_ratio=retry_buffer_ratio,
        muse_usd_per_second=muse_usd_per_second,
    )
    store = CheckpointStore(directory, episode.id) if (directory / "budget_checkpoint.json").is_file() else None
    ledger = AccountLedger(layout)
    account_scope = account_scope_for_base_url(safe_settings.base_url)
    selected, forced = _selectors(episode, shots, force_shots)
    return build_dry_run_quote(
        document,
        episode,
        pricing=pricing,
        max_budget_usd=max_budget_usd,
        account_cap_usd=account_cap_usd,
        checkpoint_store=store,
        account_ledger=ledger,
        account_scope=account_scope,
        base_url=safe_settings.base_url,
        shots=selected,
        force_shots=forced,
        default_tts_voice=safe_settings.tts_voice,
        prefer_character_voice=not bool(os.environ.get("OPENAI_TTS_VOICE")),
        mode="live",
        skip_protected=True,
    )


def _prepare(
    directory: Path, tools: MediaTools, document: dict, spec: dict, shot: Shot, client: OpenAIClient,
    inputs: _Inputs, prior: dict, save: Callable[[dict, str], None], *, mode: str, version: str,
    keep_audio: bool, fallback_missing: bool, fallback_only: bool = False, source_audio: dict | None = None,
    resume_fallback: bool = False, budget_guard: BudgetGuard | None = None,
    checkpoint_store: CheckpointStore | None = None, pricing: PricingProfile | None = None,
    budget_hashes: tuple[str, str] | None = None, shot_voice: str | None = None,
    allow_checkpoint_reuse: bool = True, strict_retry_lock: bool = True,
) -> tuple[Path | None, Path]:
    asset_dir = data_path(directory / ASSETS / shot.id)
    entry = {"mode": mode, "version": version}
    asset_dir.mkdir(parents=True, exist_ok=True)
    image_budget_hash, tts_budget_hash = budget_hashes if budget_hashes is not None else (inputs.image_hash, inputs.tts_hash)
    try:
        image = None
        if not fallback_only or not _has_picture(shot):
            image = _cached(directory, prior, shot, inputs, "image", allow_fallback=resume_fallback)
            reused_from_checkpoint = False
            if image is None and allow_checkpoint_reuse and checkpoint_store is not None:
                hit = checkpoint_store.get_valid_record(shot.id, "image", image_budget_hash)
                if hit is not None:
                    image = hit["resolved_path"]
                    reused_from_checkpoint = True
                    _remember(directory, entry, image, "image", inputs.image_hash, False)
            if image is None:
                image_fallback = fallback_only
                image = data_path(asset_dir / f"image-{uuid4().hex}.png")
                image_cost = Decimal("0")
                if mode == "live" and not fallback_only:
                    try:
                        if budget_guard is not None and pricing is not None:
                            # 仅对计费的 POST /images/generations 预占和按用量结算；
                            # 后续签名 URL 下载单独执行，下载限流/重连只重试 GET，绝不释放或重发 POST。
                            reserve_upper = pricing.image_reservation_upper_bound_usd(inputs.prompt)
                            (raw_bytes, download_url, _usage), image_cost = budget_guard.execute_with_retry(
                                shot.id,
                                "image",
                                reserve_upper,
                                lambda: client.generate_image(
                                    inputs.prompt,
                                    size=pricing.image_size,
                                    quality=pricing.image_quality,
                                    single_attempt=True,
                                ),
                                input_hash=image_budget_hash,
                                is_retryable=lambda err: isinstance(err, ProviderError) and err.retryable,
                                is_uncharged=lambda err: isinstance(err, ProviderError) and err.uncharged,
                                actual_cost_fn=lambda res: pricing.image_actual_cost_from_usage(res[2], prompt=inputs.prompt),
                                strict_retry_lock=strict_retry_lock,
                                sleep_fn=time.sleep,
                            )
                            downloaded = raw_bytes if raw_bytes is not None else client.download_image_url(str(download_url))
                            atomic_write(image, _png(downloaded))
                        else:
                            atomic_write(image, _png(client.image(inputs.prompt)))
                    except ProviderError as error:
                        if checkpoint_store is not None:
                            checkpoint_store.record_failed(shot.id, "image", input_hash=image_budget_hash, error=str(error), mode=mode)
                        if not fallback_missing or not error.fallback_allowed:
                            raise
                        image_fallback = True
                        image_cost = Decimal("0")
                if mode == "mock" or image_fallback:
                    _placeholder_image(image, document, spec, shot, inputs, fallback=image_fallback)
                _remember(directory, entry, image, "image", inputs.image_hash, image_fallback)
                save({**prior, **entry}, "running")
                if checkpoint_store is not None and not image_fallback:
                    checkpoint_store.record_completed(
                        shot.id,
                        "image",
                        input_hash=image_budget_hash,
                        file_path=image,
                        cost_usd=image_cost if mode == "live" else Decimal("0"),
                        mode=mode,
                    )
            elif not reused_from_checkpoint:
                for key in ("image_path", "image_sha256", "image_input_hash", "image_fallback"):
                    entry[key] = prior[key]

        audio = _cached(directory, prior, shot, inputs, "audio", allow_fallback=resume_fallback)
        audio_fallback = audio is not None and prior.get("audio_fallback") is True
        audio_digest = inputs.tts_hash
        if audio is None and allow_checkpoint_reuse and checkpoint_store is not None and not keep_audio:
            hit = checkpoint_store.get_valid_record(shot.id, "audio", tts_budget_hash)
            if hit is not None:
                audio = hit["resolved_path"]
                audio_fallback = False
        if keep_audio and not (audio_fallback and resume_fallback and not data_path(shot.dialogue.path).is_file()):
            source_audio = prior if source_audio is None else source_audio
            audio = shot.dialogue.path
            audio_fallback = False
            if not data_path(audio).is_file():
                if not fallback_missing:
                    raise FileNotFoundError("镜头配音缺失。")
                audio = None
                audio_fallback = True
            elif source_audio.get("audio_path") == audio.relative_to(directory).as_posix():
                audio_fallback = source_audio.get("audio_fallback") is True
                audio_digest = source_audio.get("tts_input_hash")
            else:
                audio_digest = None
        if audio is None:
            audio = data_path(asset_dir / f"voice-{uuid4().hex}.wav")
            tts_cost = Decimal("0")
            if mode == "live" and not (inputs.silent or audio_fallback or fallback_only):
                try:
                    if budget_guard is not None and pricing is not None:
                        tts_reserve_upper = pricing.tts_reservation_upper_bound_usd(
                            len(inputs.text), shot.dialogue.frames.length,
                        )

                        def _tts_actual_cost(raw_audio: bytes) -> Decimal:
                            measured_sec = _measure_wav_seconds(raw_audio)
                            if measured_sec is None:
                                return tts_reserve_upper
                            return pricing.tts_actual_cost_from_seconds(
                                measured_sec, spoken_chars=len(inputs.text),
                            )

                        raw_wav, tts_cost = budget_guard.execute_with_retry(
                            shot.id,
                            "audio",
                            tts_reserve_upper,
                            lambda: client.speech(inputs.text, voice=shot_voice, single_attempt=True),
                            input_hash=tts_budget_hash,
                            is_retryable=lambda err: isinstance(err, ProviderError) and err.retryable,
                            is_uncharged=lambda err: isinstance(err, ProviderError) and err.uncharged,
                            actual_cost_fn=_tts_actual_cost,
                            strict_retry_lock=strict_retry_lock,
                            sleep_fn=time.sleep,
                        )
                        _normalize_speech(tools, audio, raw_wav, shot.dialogue.frames.length)
                    else:
                        _normalize_speech(tools, audio, client.speech(inputs.text), shot.dialogue.frames.length)
                except ProviderError as error:
                    if checkpoint_store is not None:
                        checkpoint_store.record_failed(shot.id, "audio", input_hash=tts_budget_hash, error=str(error), mode=mode)
                    if not fallback_missing or not error.fallback_allowed:
                        raise
                    audio_fallback = True
                    tts_cost = Decimal("0")
            else:
                audio_fallback = audio_fallback or fallback_only
            if mode == "mock" or inputs.silent or audio_fallback:
                _write_mock_audio(audio, shot.dialogue.frames.length, silent=inputs.silent)
            if checkpoint_store is not None and not audio_fallback:
                checkpoint_store.record_completed(
                    shot.id,
                    "audio",
                    input_hash=tts_budget_hash,
                    file_path=audio,
                    cost_usd=tts_cost if (mode == "live" and not inputs.silent) else Decimal("0"),
                    mode=mode,
                )
        _remember(directory, entry, audio, "audio", audio_digest, audio_fallback)
        if keep_audio and not audio_fallback and entry["audio_sha256"] != (source_audio or {}).get("audio_sha256"):
            entry["tts_input_hash"] = None
    except (OSError, RuntimeError, ValueError, KeyboardInterrupt):
        save({**prior, **entry}, "failed")
        raise
    status = "fallback" if entry.get("image_fallback") or audio_fallback else "completed"
    save(entry, status)
    return image, audio


def _apply_assets(directory: Path, spec: dict, image: Path | None, audio: Path, *, version: str,
                  note: str, prompt: str) -> None:
    entry = spec["versions"].setdefault(version, {})
    voice = audio.relative_to(directory).as_posix()
    changed = entry.get("audio_path") != voice
    entry["audio_path"] = voice
    if image is not None:
        first_frame = image.relative_to(directory).as_posix()
        changed = changed or entry.get("first_frame_path") != first_frame or bool(entry.get("video_path"))
        entry.pop("video_path", None)
        entry["first_frame_path"] = first_frame
    if prompt:
        entry["real_render_image_prompt"] = prompt
    if note:
        entry["real_render_note"] = note
    activate_version(spec, version)
    if changed:
        set_shot_review(spec, "pending", note)


def _ensure_bgm(directory: Path, document: dict, episode: Episode, *, allow_missing: bool) -> None:
    if data_path(episode.bgm.path).is_file():
        return
    if not allow_missing:
        raise FileNotFoundError("分集 BGM 缺失。")
    bgm = data_path(directory / ASSETS / f"bgm-{episode.duration_frames}.wav")
    bgm.parent.mkdir(exist_ok=True)
    _write_mock_audio(bgm, episode.duration_frames, silent=True)
    document["bgm"]["audio_path"] = bgm.relative_to(directory).as_posix()


def _has_picture(shot: Shot) -> bool:
    return any(path and data_path(path).is_file() for path in (shot.version.video_path, shot.version.first_frame_path))


def _render_dry_run_offline(
    layout: DataLayout,
    tools: MediaTools,
    episode_id: str,
    *,
    shots: Iterable[str] | None,
    force_shots: Iterable[str],
    skip_compose: bool,
    max_budget_usd: Decimal | float | int | str | None,
    max_retries_per_shot: int,
    image_size: str | None,
    image_quality: str | None,
) -> tuple[Path | None, dict]:
    """绝对零自费且完全隔离的离线试跑：不修改原分集的 episode.json、素材与实弹断点。"""
    manifest = _manifest(layout, episode_id)
    source_dir = manifest.parent
    document, source_episode = load_episode(manifest)
    selected, forced = _selectors(source_episode, shots, force_shots)
    safe_settings, resolved_size, resolved_quality = _resolve_effective_settings(
        document,
        image_size=image_size,
        image_quality=image_quality,
        offline=True,
    )
    pricing = _resolve_pricing(
        safe_settings,
        image_size=resolved_size,
        image_quality=resolved_quality,
        max_retries_per_shot=max_retries_per_shot,
    )
    source_store = CheckpointStore(source_dir, source_episode.id) if (source_dir / "budget_checkpoint.json").is_file() else None
    ledger = AccountLedger(layout)
    account_scope = account_scope_for_base_url(safe_settings.base_url)
    dry_run_quote = build_dry_run_quote(
        document,
        source_episode,
        pricing=pricing,
        max_budget_usd=max_budget_usd if max_budget_usd is not None else SEASON_ACCOUNT_CAP_USD,
        checkpoint_store=source_store,
        account_ledger=ledger,
        account_scope=account_scope,
        base_url=safe_settings.base_url,
        shots=selected,
        force_shots=forced,
        default_tts_voice=safe_settings.tts_voice,
        prefer_character_voice=not bool(os.environ.get("OPENAI_TTS_VOICE")),
        mode="live",
        skip_protected=True,
    )

    run_id = uuid4().hex[:12]
    export = layout.at(EXPORTS, source_episode.id, run_id)
    export.parent.mkdir(parents=True, exist_ok=True)
    client = OpenAIClient(safe_settings, transport=_offline_forbidden_transport)
    staged_doc = copy.deepcopy(document)

    with new_directory(export):
        staging_dir = data_path(export / "offline_staging" / source_episode.id)
        staging_dir.mkdir(parents=True)
        staging_manifest = data_path(staging_dir / "episode.json")
        if source_episode.schema_version == 1:
            promote_episode(staged_doc, source_episode)
        staging_store = CheckpointStore(staging_dir, source_episode.id)
        staging_state = {"schema_version": 1, "shots": {}}

        for spec, shot in zip(staged_doc["shots"], source_episode.shots, strict=True):
            prompt, note = _version_prompts(spec, shot)
            shot_voice = _shot_voice_override(staged_doc, shot, safe_settings)
            inputs = _inputs(
                staged_doc, spec, shot, safe_settings, "mock",
                prompt=prompt, note=note, size=pricing.image_size, quality=pricing.image_quality, tts_voice=shot_voice,
            )
            img_hash, tts_hash, _ = build_shot_input_hashes(
                staged_doc, spec, shot, mode="mock",
                image_model=pricing.image_model, image_size=pricing.image_size, image_quality=pricing.image_quality,
                tts_model=pricing.tts_model, tts_voice=shot_voice, base_url=safe_settings.base_url,
                prompt_override=prompt, note=note,
            )

            def _save_staged(entry: dict, status: str, _sid: str = shot.id) -> None:
                _store_checkpoint(staging_state, _sid, _mark_checkpoint(entry, status))
                _save_state(staging_dir, staging_state)

            image, audio = _prepare(
                staging_dir, tools, staged_doc, spec, shot, client, inputs, {}, _save_staged,
                mode="mock", version=shot.active_version, keep_audio=False, fallback_missing=False,
                checkpoint_store=staging_store, pricing=pricing, budget_hashes=(img_hash, tts_hash),
                shot_voice=shot_voice, allow_checkpoint_reuse=False,
            )
            _apply_assets(staging_dir, spec, image, audio, version=shot.active_version, note=note, prompt=prompt)

        bgm_path = data_path(staging_dir / ASSETS / f"bgm-{source_episode.duration_frames}.wav")
        bgm_path.parent.mkdir(exist_ok=True)
        _write_mock_audio(bgm_path, source_episode.duration_frames, silent=True)
        staged_doc["bgm"]["audio_path"] = bgm_path.relative_to(staging_dir).as_posix()
        staged_raw = json_text(staged_doc).encode("utf-8")
        atomic_write(staging_manifest, staged_raw)
        _, staged_episode = _parse_episode(staging_manifest, staged_raw)

        if skip_compose:
            return export, {
                "episode_id": source_episode.id,
                "run_id": run_id,
                "dry_run_offline": True,
                "staging_dir": str(staging_dir),
                "dry_run_quote": dry_run_quote,
                "checkpoint_summary": staging_store.completed_counts(),
                "shots": staging_state["shots"],
            }

        conformed = conform_inputs(tools, staged_episode, export)
        verify_inputs(tools, conformed)
        mp4 = render_mp4(tools, conformed, export)
        duration = write_bundle(conformed, export / draft_name(run_id), lambda path: render_cover(tools, mp4, path))
        measured = verify_mp4(tools, conformed, mp4, duration)
        validation_report = {
            "episode_id": source_episode.id,
            "run_id": run_id,
            "episode_sha256": source_episode.manifest_sha256,
            "episode_frames": conformed.duration_frames,
            "jianying_target_version": TARGET_VERSION,
            "track_types": list(TRACK_TYPES),
            **measured,
            "shot_versions": {shot.id: shot.active_version for shot in conformed.shots},
        }
        with data_path(export / REPORT).open("x", encoding="utf-8", newline="\n") as file:
            file.write(json_text(validation_report))
        return export, {
            **validation_report,
            "dry_run_offline": True,
            "staging_dir": str(staging_dir),
            "dry_run_quote": dry_run_quote,
            "checkpoint_summary": staging_store.completed_counts(),
        }


def render_real_episode(
    layout: DataLayout, tools: MediaTools, episode_id: str, *, mode: str = "mock", proxy: str | None = None,
    shots: Iterable[str] | None = None, force_shots: Iterable[str] = (), fallback_missing: bool = False,
    skip_compose: bool = False, transport: Transport | None = None,
    max_budget_usd: Decimal | float | int | str | None = None,
    max_retries_per_shot: int | None = None,
    image_size: str | None = None,
    image_quality: str | None = None,
    dry_run_offline: bool = False,
    budget_guard: BudgetGuard | None = None,
    checkpoint_store: CheckpointStore | None = None,
    use_checkpoints: bool = False,
) -> tuple[Path | None, dict]:
    effective_retries = DEFAULT_MAX_RETRIES_PER_SHOT if max_retries_per_shot is None else max_retries_per_shot
    if dry_run_offline:
        _require_pillow()
        return _render_dry_run_offline(
            layout,
            tools,
            episode_id,
            shots=shots,
            force_shots=force_shots,
            skip_compose=skip_compose,
            max_budget_usd=max_budget_usd,
            max_retries_per_shot=effective_retries,
            image_size=image_size,
            image_quality=image_quality,
        )

    _check_mode(mode)
    _require_pillow()
    manifest = _manifest(layout, episode_id)
    directory = manifest.parent

    active_guard: BudgetGuard | None = budget_guard
    active_store: CheckpointStore | None = checkpoint_store
    active_pricing: PricingProfile | None = None
    dry_run_quote: dict[str, object] | None = None
    explicit_budget_mode = (
        use_checkpoints
        or active_store is not None
        or active_guard is not None
        or max_budget_usd is not None
        or max_retries_per_shot is not None
    )

    with data_lock(directory / ".episode.lock"):
        document, episode = load_episode(manifest)
        effective_settings, resolved_size, resolved_quality = _resolve_effective_settings(
            document,
            proxy=proxy,
            image_size=image_size,
            image_quality=image_quality,
            offline=False,
        )
        client = OpenAIClient(effective_settings, transport=transport)
        selected, forced = _selectors(episode, shots, force_shots)
        state = read_render_state(directory)
        _recover_regenerations(directory, state, episode)
        original = json_text(document)

        protected = {shot.id for spec, shot in zip(document["shots"], episode.shots, strict=True)
                     if _protected(spec, shot)}
        preserved = protected - forced
        work = selected if skip_compose or not fallback_missing else {shot.id for shot in episode.shots}

        # 所有实弹入口一律纳入账户级 $286 预算硬天花板与重试硬锁保护
        enable_budget_engine = mode == "live" or explicit_budget_mode
        if enable_budget_engine:
            active_pricing = _resolve_pricing(
                client.settings,
                image_size=resolved_size,
                image_quality=resolved_quality,
                max_retries_per_shot=effective_retries,
            )
            account_ledger = (
                active_guard.account_ledger
                if active_guard is not None and active_guard.account_ledger is not None
                else AccountLedger(layout)
            )
            account_scope = account_scope_for_base_url(client.settings.base_url)
            if active_store is None and (explicit_budget_mode or (directory / "budget_checkpoint.json").is_file()):
                active_store = (
                    active_guard.checkpoint_store
                    if active_guard is not None and active_guard.checkpoint_store is not None
                    else CheckpointStore(directory, episode.id)
                )
            if mode == "live" and active_guard is None:
                active_guard = BudgetGuard(
                    max_budget_usd if max_budget_usd is not None else SEASON_ACCOUNT_CAP_USD,
                    max_retries_per_shot=effective_retries,
                    checkpoint_store=active_store,
                    account_ledger=account_ledger,
                    account_scope=account_scope,
                    episode_id=episode.id,
                )
            elif mode == "live" and active_guard is not None and active_guard.account_ledger is None:
                active_guard.account_ledger = account_ledger
                active_guard.account_scope = account_scope
                if not active_guard.episode_id:
                    active_guard.episode_id = episode.id
            budget_cap = (
                active_guard.max_budget_usd
                if active_guard is not None
                else (max_budget_usd if max_budget_usd is not None else SEASON_ACCOUNT_CAP_USD)
            )
            dry_run_quote = build_dry_run_quote(
                document,
                episode,
                pricing=active_pricing,
                max_budget_usd=budget_cap,
                checkpoint_store=active_store,
                account_ledger=account_ledger,
                account_scope=account_scope,
                base_url=client.settings.base_url,
                shots=selected,
                force_shots=forced,
                default_tts_voice=client.settings.tts_voice,
                prefer_character_voice=not bool(os.environ.get("OPENAI_TTS_VOICE")),
                mode="live",
                skip_protected=True,
            )
            if mode == "live" and active_guard is not None and (work - preserved):
                # 同步扣除已命中 real_render_state 旧缓存的镜头，避免零付费合成或已缓存镜头被前置误拦
                pending_reserve_needed = Decimal("0")
                for spec, shot in zip(document["shots"], episode.shots, strict=True):
                    if shot.id not in selected or shot.id in preserved:
                        continue
                    prompt, note = _version_prompts(spec, shot)
                    force = shot.id in forced
                    version = _next_version(shot) if shot.id in protected else shot.active_version
                    shot_voice = _shot_voice_override(document, shot, client.settings)
                    shot_inputs = _inputs(
                        document, spec, shot, client.settings, "live",
                        prompt=prompt, note=note,
                        size=active_pricing.image_size, quality=active_pricing.image_quality,
                        tts_voice=shot_voice,
                    )
                    if force:
                        plan = _regeneration_plan(episode, version, "live", shot_inputs, regenerate_audio=True, force=True)
                        entry = _pending_checkpoint(state, shot.id, plan)
                    else:
                        entry = render_checkpoint(state, shot.id, version)
                    img_hash, tts_hash, silent = build_shot_input_hashes(
                        document, spec, shot, mode="live",
                        image_model=active_pricing.image_model, image_size=active_pricing.image_size,
                        image_quality=active_pricing.image_quality, tts_model=active_pricing.tts_model,
                        tts_voice=shot_voice, base_url=client.settings.base_url,
                        prompt_override=prompt, note=note,
                    )
                    img_hit = (
                        _cached(directory, entry, shot, shot_inputs, "image") is not None
                        or (not force and active_store is not None and active_store.get_valid_record(shot.id, "image", img_hash) is not None)
                    )
                    if not img_hit:
                        pending_reserve_needed += active_pricing.image_reservation_upper_bound_usd(shot_inputs.prompt)
                    if not silent:
                        tts_hit = (
                            _cached(directory, entry, shot, shot_inputs, "audio") is not None
                            or (not force and active_store is not None and active_store.get_valid_record(shot.id, "audio", tts_hash) is not None)
                        )
                        if not tts_hit:
                            pending_reserve_needed += active_pricing.tts_reservation_upper_bound_usd(
                                len(shot_inputs.text), shot.dialogue.frames.length,
                            )
                if pending_reserve_needed > 0 and pending_reserve_needed > active_guard.remaining_usd:
                    raise BudgetExceededError(
                        f"Dry-Run 精算单次预占上界 ${pending_reserve_needed:.4f} 超出剩余预算上限 ${active_guard.remaining_usd:.4f}，"
                        "前置硬熔断已阻断实弹渲染，本次实际消耗 $0.0000。",
                        requested_usd=pending_reserve_needed,
                        committed_usd=active_guard.committed_usd,
                        reserved_usd=active_guard.active_reserved_usd,
                        effective_budget_usd=active_guard.effective_budget_usd,
                        shot_id="episode-preflight",
                        kind="preflight",
                    )

        if episode.schema_version == 1 and work - preserved:
            promote_episode(document, episode)
        if not skip_compose:
            for shot in episode.shots:
                if (shot.id in preserved or (not fallback_missing and shot.id not in selected)) and not (
                    _has_picture(shot) and data_path(shot.dialogue.path).is_file()
                ):
                    raise FileNotFoundError(f"镜头 {shot.id} 缺少合成素材。")
            _ensure_bgm(directory, document, episode, allow_missing=mode == "mock" or fallback_missing)
        forced_assets = {}
        for spec, shot in zip(document["shots"], episode.shots, strict=True):
            if shot.id in preserved:
                continue
            fallback_only = shot.id not in selected
            if fallback_only:
                if skip_compose:
                    continue
                if _has_picture(shot) and data_path(shot.dialogue.path).is_file():
                    continue
            prompt, note = _version_prompts(spec, shot)
            force = shot.id in forced
            version = _next_version(shot) if shot.id in protected else shot.active_version
            shot_voice = _shot_voice_override(document, shot, client.settings) if enable_budget_engine else None
            inputs = _inputs(
                document, spec, shot, client.settings, mode,
                prompt=prompt, note=note,
                size=active_pricing.image_size if active_pricing is not None else None,
                quality=active_pricing.image_quality if active_pricing is not None else None,
                tts_voice=shot_voice,
            )
            budget_hashes = None
            if enable_budget_engine and active_pricing is not None:
                img_hash, tts_hash, _ = build_shot_input_hashes(
                    document,
                    spec,
                    shot,
                    mode=mode,
                    image_model=active_pricing.image_model,
                    image_size=active_pricing.image_size,
                    image_quality=active_pricing.image_quality,
                    tts_model=active_pricing.tts_model,
                    tts_voice=shot_voice or client.settings.tts_voice,
                    base_url=client.settings.base_url,
                    prompt_override=prompt,
                    note=note,
                )
                budget_hashes = (img_hash, tts_hash)
            if force:
                plan = _regeneration_plan(episode, version, mode, inputs, regenerate_audio=True, force=True)
                prior, save = _start_regeneration(directory, state, shot.id, plan, inputs)
            else:
                prior = render_checkpoint(state, shot.id, version)

                def save(entry: dict, status: str) -> None:
                    if not _matches_checkpoint(render_checkpoint(state, shot.id, version), entry, status):
                        _store_checkpoint(state, shot.id, _mark_checkpoint(entry, status))
                        _save_state(directory, state)

            image, audio = _prepare(
                directory, tools, document, spec, shot, client, inputs, prior, save,
                mode=mode, version=version,
                keep_audio=fallback_only, fallback_missing=fallback_missing,
                fallback_only=fallback_only, resume_fallback=force and fallback_missing,
                budget_guard=active_guard if mode == "live" else None,
                checkpoint_store=active_store,
                pricing=active_pricing,
                budget_hashes=budget_hashes,
                shot_voice=shot_voice,
                allow_checkpoint_reuse=not force,
                strict_retry_lock=explicit_budget_mode,
            )
            _apply_assets(directory, spec, image, audio, version=version, note=note, prompt=prompt)
            if force:
                forced_assets[shot.id] = (image, audio)
        if forced_assets:
            episode = _publish_regenerations(manifest, document, episode.manifest_sha256, state, forced_assets)
        elif json_text(document) != original:
            episode = write_episode_locked(manifest, document, episode.manifest_sha256)
    if skip_compose:
        result = dict(state)
        if explicit_budget_mode:
            if dry_run_quote is not None:
                result["dry_run_quote"] = dry_run_quote
            if active_guard is not None:
                result["budget_status"] = active_guard.status()
            if active_store is not None:
                result["checkpoint_summary"] = active_store.completed_counts()
        return None, result
    export, report = render_episode(layout, tools, episode)
    if explicit_budget_mode:
        enriched = dict(report)
        if dry_run_quote is not None:
            enriched["dry_run_quote"] = dry_run_quote
        if active_guard is not None:
            enriched["budget_status"] = active_guard.status()
        if active_store is not None:
            enriched["checkpoint_summary"] = active_store.completed_counts()
        return export, enriched
    return export, report


def regenerate_single_shot(
    layout: DataLayout, tools: MediaTools, episode_id: str, shot_id: str, *, mode: str = "mock", note: str = "",
    image_prompt: str = "", regenerate_audio: bool = False, fallback_missing: bool = True,
    proxy: str | None = None, revision: str | None = None, transport: Transport | None = None,
    max_budget_usd: Decimal | float | int | str | None = None,
    max_retries_per_shot: int | None = None,
    image_size: str | None = None,
    image_quality: str | None = None,
    budget_guard: BudgetGuard | None = None,
) -> Episode:
    _check_mode(mode)
    _require_pillow()
    _, note = review_fields("pending", note)
    if not isinstance(image_prompt, str) or len(image_prompt) > 16_000 or "\0" in image_prompt:
        raise ValueError("图片提示词须为 16000 字以内的文本。")
    image_prompt.encode("utf-8")
    if type(regenerate_audio) is not bool:
        raise ValueError("regenerate_audio 须为布尔值。")
    identity = validate_shot_id(shot_id)
    manifest = _manifest(layout, episode_id)
    directory = manifest.parent
    effective_retries = DEFAULT_MAX_RETRIES_PER_SHOT if max_retries_per_shot is None else max_retries_per_shot
    explicit_budget_mode = (
        max_budget_usd is not None or budget_guard is not None or max_retries_per_shot is not None
    )
    with data_lock(directory / ".episode.lock"):
        document, episode = load_episode(manifest)
        if revision is not None:
            check_revision(revision, episode.manifest_sha256)
        effective_settings, resolved_size, resolved_quality = _resolve_effective_settings(
            document,
            proxy=proxy,
            image_size=image_size,
            image_quality=image_quality,
            offline=False,
        )
        client = OpenAIClient(effective_settings, transport=transport)
        for spec, shot in zip(document["shots"], episode.shots, strict=True):
            if shot.id == identity:
                break
        else:
            raise FileNotFoundError("镜头不存在。")
        selected = _next_version(shot)
        if episode.schema_version == 1:
            promote_episode(document, episode)
        saved_prompt, _ = _version_prompts(spec, shot)
        prompt = image_prompt.strip() or saved_prompt
        state = read_render_state(directory)
        _recover_regenerations(directory, state, episode)
        source = render_checkpoint(state, identity, shot.active_version)

        active_guard = budget_guard
        active_pricing: PricingProfile | None = None
        shot_voice: str | None = None
        budget_hashes: tuple[str, str] | None = None
        if mode == "live":
            active_pricing = _resolve_pricing(
                client.settings,
                image_size=resolved_size,
                image_quality=resolved_quality,
                max_retries_per_shot=effective_retries,
            )
            account_ledger = (
                active_guard.account_ledger
                if active_guard is not None and active_guard.account_ledger is not None
                else AccountLedger(layout)
            )
            account_scope = account_scope_for_base_url(client.settings.base_url)
            if active_guard is None:
                active_guard = BudgetGuard(
                    max_budget_usd if max_budget_usd is not None else SEASON_ACCOUNT_CAP_USD,
                    max_retries_per_shot=effective_retries,
                    account_ledger=account_ledger,
                    account_scope=account_scope,
                    episode_id=episode.id,
                )
            elif active_guard.account_ledger is None:
                active_guard.account_ledger = account_ledger
                active_guard.account_scope = account_scope
                if not active_guard.episode_id:
                    active_guard.episode_id = episode.id
            shot_voice = _shot_voice_override(document, shot, client.settings)
            img_hash, tts_hash, _ = build_shot_input_hashes(
                document, spec, shot, mode="live",
                image_model=active_pricing.image_model, image_size=active_pricing.image_size,
                image_quality=active_pricing.image_quality, tts_model=active_pricing.tts_model,
                tts_voice=shot_voice, base_url=client.settings.base_url,
                prompt_override=prompt, note=note,
            )
            budget_hashes = (img_hash, tts_hash)

        inputs = _inputs(
            document, spec, shot, client.settings, mode,
            prompt=prompt, note=note,
            size=active_pricing.image_size if active_pricing is not None else None,
            quality=active_pricing.image_quality if active_pricing is not None else None,
            tts_voice=shot_voice,
        )
        plan = _regeneration_plan(episode, selected, mode, inputs, regenerate_audio=regenerate_audio)
        prior, save = _start_regeneration(directory, state, identity, plan, inputs)
        image, audio = _prepare(
            directory, tools, document, spec, shot, client, inputs, prior, save, mode=mode, version=selected,
            keep_audio=not regenerate_audio, fallback_missing=fallback_missing, source_audio=source,
            resume_fallback=fallback_missing,
            budget_guard=active_guard if mode == "live" else None,
            pricing=active_pricing,
            budget_hashes=budget_hashes,
            shot_voice=shot_voice,
            allow_checkpoint_reuse=False,
            strict_retry_lock=explicit_budget_mode,
        )
        _apply_assets(directory, spec, image, audio, version=selected, note=note, prompt=prompt)
        return _publish_regenerations(manifest, document, episode.manifest_sha256, state, {identity: (image, audio)})
