import json
import os
import re
import secrets
import shutil
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from urllib.parse import urlsplit

from .characters import REFERENCE_ROLES, load_character
from .draft_bundle import draft_name
from .episode import (FPS, IMAGE_MIME_TYPES, Episode, EpisodeConflict, activate_version, check_revision, episode_id, load_episode,
                      promote_episode, read_episode, retime_episode, set_shot_review, shot_id, version_id,
                      write_episode)
from .media import FINAL_MP4, MediaTools
from .paths import EPISODES, EXPORTS, DataLayout, data_path, json_text
from .pipeline import REPORT, render_episode
from .real_render import estimate_loaded_render_cost, read_render_state, regenerate_single_shot, render_checkpoint
from .tts_isolated import dialogue_frames


LOOPBACK = "127.0.0.1"
_MEDIA = {
    "video": ("video_path", "video/mp4"),
    "first-frame": ("first_frame_path", "image/jpeg"),
    "voice": ("audio_path", "audio/wav"),
}
_BODY_LIMIT = 16_384
_RUN_ID = re.compile(r"[a-zA-Z0-9_-]{1,64}")
_META = ("title", "track", "style", "golden_hook", "midpoint_reversal", "cliffhanger")
_SHOT_FIELDS = ("scene", "visual", "continuity", "shot_size", "camera_move", "lighting", "image_prompt", "video_prompt")


class HttpError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


def _range(header: str, size: int) -> tuple[int, int]:
    match = re.fullmatch(r"bytes=([0-9]{0,20})-([0-9]{0,20})", header)
    if not match or not (match[1] or match[2]):
        raise ValueError("无效的媒体范围。")
    if not match[1]:
        return max(0, size - int(match[2])), size
    start = int(match[1])
    end = min(size, int(match[2]) + 1) if match[2] else size
    return start, end


class ReviewServer(ThreadingHTTPServer):
    def __init__(self, layout: DataLayout, identity: str, *, host: str = LOOPBACK, port: int = 0):
        if host != LOOPBACK or type(port) is not int or not 0 <= port <= 65535:
            raise ValueError("审片台仅允许 127.0.0.1，端口须为 0 至 65535。")
        self.layout = layout
        self.identity = episode_id(identity)
        self.manifest = layout.at(EPISODES, identity, "episode.json", kind="file")
        for shot in read_episode(self.manifest).shots:
            shot_id(shot.id)
        self.csrf = secrets.token_urlsafe(32)
        self.media_key = secrets.token_urlsafe(32)
        self.nonce = secrets.token_urlsafe(24)
        template = Path(__file__).with_name("review_ui.html").read_text(encoding="utf-8")
        self.page = (template.replace("__REVIEW_NONCE__", self.nonce).replace("__REVIEW_CSRF__", self.csrf)
                     .replace("__REVIEW_EPISODE__", self.identity)).encode("utf-8")
        self.render_lock = Lock()
        super().__init__((LOOPBACK, port), ReviewHandler)
        self.authority = LOOPBACK if self.server_port == 80 else f"{LOOPBACK}:{self.server_port}"
        self.url = f"http://{self.authority}"

    def _character(self, spec: dict, bible: dict, *, single_character: bool) -> dict:
        identity = spec["id"]
        registered = None
        try:
            registered = load_character(self.layout, identity)
        except (FileNotFoundError, ValueError):
            pass
        except ModuleNotFoundError as error:
            if error.name != "PIL":
                raise
        references = [
            {"role": card.role, "url": f"/media/{self.media_key}/character/{identity}/{card.role}",
             "width": card.image.width, "height": card.image.height}
            for card in registered.references
        ] if registered else []
        protagonist = bible.get("protagonist")
        if not isinstance(protagonist, dict):
            protagonist = {}
        if protagonist.get("character_id", identity if single_character else None) != identity:
            bible, protagonist = {}, {}
        costume = bible.get("fixed_costume")
        colors = costume.get("color_reference_hex") if isinstance(costume, dict) else None
        return {
            "id": identity, "name": spec["name"],
            "outfit": spec.get("outfit") or (registered.outfit if registered else ""),
            "locked_appearance_en": spec.get("locked_appearance_en", bible.get("locked_appearance_en", "")),
            "locked_appearance_tokens_en": spec.get("locked_appearance_tokens_en", bible.get("locked_appearance_tokens_en", [])),
            "color_reference_hex": spec.get("color_reference_hex", bible.get("color_reference_hex") or colors or {}),
            "appearance_note_zh": spec.get("appearance_note_zh", protagonist.get("appearance_note_zh", "")),
            "voice_zh": spec.get("voice_zh", protagonist.get("voice_zh", "")),
            "references": references,
        }

    def _exports(self) -> list[dict]:
        directory = self.layout.at(EXPORTS, self.identity)
        if not directory.is_dir():
            return []
        candidates = []
        for run in directory.iterdir():
            if not _RUN_ID.fullmatch(run.name):
                continue
            try:
                mp4 = data_path(run / FINAL_MP4, kind="file")
                candidates.append((mp4.stat().st_mtime_ns, run.name, mp4))
            except (FileNotFoundError, ValueError):
                continue
        exports = []
        for modified, run_id, mp4 in sorted(candidates, reverse=True)[:10]:
            try:
                report = json.loads(data_path(mp4.parent / REPORT, kind="file").read_bytes())
                if not isinstance(report, dict):
                    report = None
                else:
                    json_text(report).encode("utf-8")
            except (FileNotFoundError, ValueError):
                report = None
            draft_names = ["jianying_draft"]
            if re.fullmatch(r"[a-f0-9]{12}", run_id):
                draft_names.insert(0, draft_name(run_id))
            draft_path = None
            for name in draft_names:
                try:
                    draft_path = str(data_path(mp4.parent / name, kind="dir"))
                    break
                except (FileNotFoundError, ValueError):
                    continue
            exports.append({
                "run_id": run_id, "mp4_url": self._export_url(run_id), "mp4_path": str(mp4),
                "draft_path": draft_path, "created_at": datetime.fromtimestamp(modified / 1_000_000_000, UTC).isoformat(),
                "report": report,
            })
        return exports

    def _export_url(self, run_id: str) -> str:
        return f"/media/{self.media_key}/export/{run_id}/mp4"

    def snapshot(self, episode: Episode | None = None) -> dict:
        document, current = load_episode(self.manifest)
        if episode is None or episode.manifest_sha256 != current.manifest_sha256:
            episode = current
        warning = None
        try:
            state = read_render_state(self.manifest.parent)
            estimate = estimate_loaded_render_cost(self.manifest.parent, document, episode, state=state)
        except (OSError, ValueError, RuntimeError):
            state = estimate = None
            warning = "无法读取渲染检查点或计算费用预估。请检查 real_render_state.json 和渲染配置。"
        source = document.get("source")
        bible = source.get("character_bible") if isinstance(source, dict) else None
        if not isinstance(bible, dict):
            bible = {}
        characters = [
            self._character(character, bible, single_character=len(document["characters"]) == 1)
            for character in document["characters"]
        ]
        cards = []
        counts = {"pending": 0, "approved": 0, "rework": 0}
        for spec, shot in zip(document["shots"], episode.shots, strict=True):
            shot_id(shot.id)
            versions = {}
            for name, version in sorted(shot.versions.items(), key=lambda entry: int(entry[0][1:])):
                prefix = f"/media/{self.media_key}/{self.identity}/{shot.id}/{name}"
                links = {}
                for kind, (attribute, _) in _MEDIA.items():
                    path = getattr(version, attribute)
                    links[kind] = f"{prefix}/{kind}" if path and data_path(path).is_file() else None
                versions[name] = {**links, "review_status": version.review_status, "review_note": version.review_note}
            counts[shot.version.review_status] += 1
            checkpoint = render_checkpoint(state, shot.id, shot.active_version, episode.manifest_sha256) if state else {}
            checkpoint = {key: checkpoint.get(key) for key in (
                "status", "mode", "fallback", "image_fallback", "audio_fallback", "updated_at",
            )} if checkpoint else None
            active = spec.get("versions", {}).get(shot.active_version, {})
            details = {field: spec.get(field, "") for field in _SHOT_FIELDS}
            details["image_prompt"] = active.get("real_render_image_prompt", details["image_prompt"])
            cards.append({
                "id": shot.id, "start_frame": shot.frames.start, "end_frame": shot.frames.end,
                "active_version": shot.active_version, "versions": versions,
                "spoken_text": shot.dialogue.spoken_text, "subtitle": shot.subtitle.text,
                **details,
                "character_ids": spec.get("character_ids", [shot.dialogue.character_id]),
                "is_silent": spec.get("is_silent", not shot.dialogue.spoken_text.strip(" \t\r\n\u200b")),
                "checkpoint": checkpoint,
            })
        return {"episode_id": self.identity, "revision": episode.manifest_sha256, "fps": FPS,
                "duration_frames": episode.duration_frames, "counts": counts, "shots": cards,
                "meta": {field: document.get(field, "") for field in _META}, "characters": characters,
                "exports": self._exports(),
                "cost_estimate": estimate, "warning": warning}

    def update_shot(self, identity: str, action: str, body: dict) -> Episode:
        document, episode = load_episode(self.manifest)
        check_revision(body["revision"], episode.manifest_sha256)
        for spec, shot in zip(document["shots"], episode.shots, strict=True):
            if shot.id == identity:
                break
        else:
            raise HttpError(404, "镜头不存在。")
        promote_episode(document, episode)
        if action == "version":
            selected = version_id(body["version"])
            if selected not in shot.versions:
                raise HttpError(404, "镜头版本不存在。")
            if selected == shot.active_version:
                return episode
            voice = shot.versions[selected].audio_path
            if data_path(voice).is_file():
                frames = dialogue_frames(MediaTools.detect(voice.parent), voice)
                if frames != shot.dialogue.frames.length:
                    retime_episode(document, episode, {shot.id: frames})
            activate_version(spec, selected)
        else:
            if body["status"] not in ("approved", "rework"):
                raise ValueError("请选择通过或标红返工。")
            set_shot_review(spec, body["status"], body["note"])
        return write_episode(self.manifest, document, episode.manifest_sha256)

    def render(self, revision: str) -> dict:
        if not self.render_lock.acquire(blocking=False):
            raise HttpError(409, "已有渲染正在进行。")
        try:
            episode = read_episode(self.manifest)
            check_revision(revision, episode.manifest_sha256)
            export, report = render_episode(self.layout, MediaTools.detect(self.layout.root), episode)
            run_id = report["run_id"]
            return {"report": report, "mp4": str(export / FINAL_MP4),
                    "draft": str(export / draft_name(run_id)), "run_id": run_id, "mp4_url": self._export_url(run_id)}
        finally:
            self.render_lock.release()

    def regenerate(self, identity: str, body: dict) -> Episode:
        if not self.render_lock.acquire(blocking=False):
            raise HttpError(409, "已有渲染正在进行。")
        try:
            episode = read_episode(self.manifest)
            check_revision(body["revision"], episode.manifest_sha256)
            if not any(shot.id == identity for shot in episode.shots):
                raise HttpError(404, "镜头不存在。")
            return regenerate_single_shot(
                self.layout, MediaTools.detect(self.layout.root), self.identity, identity,
                mode=body.get("mode", "mock"), note=body.get("note", ""), image_prompt=body.get("image_prompt", ""),
                regenerate_audio=body.get("regenerate_audio", False), revision=body["revision"],
            )
        finally:
            self.render_lock.release()


class ReviewHandler(BaseHTTPRequestHandler):
    server: ReviewServer
    timeout = 30

    def log_message(self, format, *args):
        # Requests can carry the private media key.
        pass

    def _headers(self, status: int, mime: str, length: int, **extras: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(length))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "same-origin")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        nonce = self.server.nonce
        self.send_header("Content-Security-Policy",
                         f"default-src 'none'; script-src 'nonce-{nonce}'; style-src 'nonce-{nonce}'; "
                         "connect-src 'self'; media-src 'self'; img-src 'self'; "
                         "frame-ancestors 'none'; base-uri 'none'; form-action 'self'")
        for key, value in extras.items():
            self.send_header(key, value)
        self.end_headers()

    def _send(self, status: int, mime: str, data: bytes) -> None:
        self._headers(status, mime, len(data))
        if self.command != "HEAD":
            self.wfile.write(data)

    def _json(self, status: int, obj: object) -> None:
        self._send(status, "application/json; charset=utf-8", json_text(obj).encode("utf-8"))

    def _check_origin(self) -> None:
        if (self.client_address[0] != LOOPBACK or
                self.headers.get_all("Host") != [self.server.authority]):
            raise HttpError(403, "仅允许通过本机审片台地址访问。")
        origin = self.headers.get_all("Origin")
        if origin is not None and origin != [self.server.url]:
            raise HttpError(403, "请求来源与本机审片台不同。")
        if self.command == "POST" and origin is None:
            raise HttpError(403, "写入需要本机审片台的 Origin。")
        if self.headers.get("Sec-Fetch-Site", "none") not in ("same-origin", "none"):
            raise HttpError(403, "仅允许同源请求。")
        referer = self.headers.get("Referer")
        if referer is not None:
            ref = urlsplit(referer)
            if f"{ref.scheme}://{ref.netloc}" != self.server.url:
                raise HttpError(403, "仅允许同源请求。")

    def _check_token(self, supplied: str, expected: str) -> None:
        if not supplied.isascii() or not secrets.compare_digest(supplied, expected):
            raise HttpError(403, "审片校验已失效，请刷新页面。")

    def _body(self, *keys: str, optional: tuple[str, ...] = ()) -> dict:
        length = self.headers.get_all("Content-Length", [])
        if (self.headers.get("Transfer-Encoding") is not None or len(length) != 1
                or not re.fullmatch(r"[0-9]{1,6}", length[0]) or not 0 < int(length[0]) <= _BODY_LIMIT):
            raise HttpError(400, "请求体长度无效。")
        if self.headers.get_content_type() != "application/json":
            raise HttpError(415, "请求体须为 JSON。")
        obj = json.loads(self.rfile.read(int(length[0])).decode("utf-8"))
        required = {"revision", *keys}
        if not isinstance(obj, dict) or not required <= obj.keys() <= required.union(optional):
            raise ValueError("审片请求字段无效。")
        if not isinstance(obj["revision"], str) or not re.fullmatch(r"[a-f0-9]{64}", obj["revision"]):
            raise ValueError("分集修订号无效，请刷新审片台。")
        return obj

    def _api(self, parts: list[str]) -> None:
        self._check_token(self.headers.get("X-Review-CSRF", ""), self.server.csrf)
        if not parts or episode_id(parts[0]) != self.server.identity:
            raise HttpError(404, "分集不存在。")
        tail = parts[1:]
        if self.command == "GET" and not tail:
            self._json(200, self.server.snapshot())
        elif self.command == "POST" and tail == ["render"]:
            self._json(200, self.server.render(self._body()["revision"]))
        elif self.command == "POST" and len(tail) == 3 and tail[0] == "shots" and tail[2] in ("version", "review"):
            identity, action = shot_id(tail[1]), tail[2]
            body = self._body("version") if action == "version" else self._body("status", "note")
            self._json(200, self.server.snapshot(self.server.update_shot(identity, action, body)))
        elif self.command == "POST" and len(tail) == 3 and tail[0] == "shots" and tail[2] == "regenerate":
            body = self._body(optional=("mode", "note", "image_prompt", "regenerate_audio"))
            if (body.get("mode", "mock") not in ("mock", "live")
                    or not isinstance(body.get("note", ""), str)
                    or not isinstance(body.get("image_prompt", ""), str)
                    or type(body.get("regenerate_audio", False)) is not bool):
                raise ValueError("镜头重生成请求的字段类型或取值无效。")
            self._json(200, self.server.snapshot(self.server.regenerate(shot_id(tail[1]), body)))
        else:
            raise HttpError(404, "审片接口不存在。")

    def _media(self, parts: list[str]) -> None:
        if self.command not in ("GET", "HEAD") or len(parts) not in (4, 5):
            raise HttpError(404, "媒体不存在。")
        token = parts[0]
        self._check_token(token, self.server.media_key)
        if len(parts) == 4:
            _, category, identity, kind = parts
            if category == "export" and kind == "mp4" and _RUN_ID.fullmatch(identity):
                export = self.server.layout.at(EXPORTS, self.server.identity, identity, FINAL_MP4, kind="file")
                self._stream_media(export, "video/mp4")
                return
            if category == "character" and kind in REFERENCE_ROLES:
                identity = shot_id(identity)
                document, _ = load_episode(self.server.manifest)
                if any(character["id"] == identity for character in document["characters"]):
                    try:
                        character = load_character(self.server.layout, identity)
                    except ModuleNotFoundError as error:
                        if error.name != "PIL":
                            raise
                        raise HttpError(503, "读取角色参考图需要 Pillow。") from None
                    image = next(card.image.path for card in character.references if card.role == kind)
                    self._stream_media(image, IMAGE_MIME_TYPES[image.suffix.lower()])
                    return
            raise HttpError(404, "媒体不存在。")
        _, identity, shot, name, kind = parts
        if episode_id(identity) != self.server.identity or kind not in _MEDIA:
            raise HttpError(404, "媒体不存在。")
        shot, name = shot_id(shot), version_id(name)
        episode = read_episode(self.server.manifest)
        selected = next((entry.versions.get(name) for entry in episode.shots if entry.id == shot), None)
        field, mime = _MEDIA[kind]
        asset = getattr(selected, field, None)
        if asset is None:
            raise HttpError(404, "媒体尚未准备。")
        if kind == "first-frame":
            mime = IMAGE_MIME_TYPES[asset.suffix.lower()]
        self._stream_media(asset, mime)

    def _stream_media(self, asset: Path, mime: str) -> None:
        with data_path(asset, kind="file").open("rb") as stream:
            size = os.fstat(stream.fileno()).st_size
            request_range = self.headers.get("Range")
            start, end, status = 0, size, 200
            headers = {"Accept-Ranges": "bytes"}
            if request_range is not None:
                try:
                    start, end = _range(request_range, size)
                except ValueError:
                    start = end = 0
                if not 0 <= start < end <= size:
                    self._headers(416, mime, 0, **headers, **{"Content-Range": f"bytes */{size}"})
                    return
                status = 206
                headers["Content-Range"] = f"bytes {start}-{end - 1}/{size}"
            self._headers(status, mime, end - start, **headers)
            if self.command != "HEAD":
                if status == 200:
                    shutil.copyfileobj(stream, self.wfile)
                else:
                    stream.seek(start)
                    remaining = end - start
                    while remaining:
                        chunk = stream.read(min(65_536, remaining))
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        remaining -= len(chunk)

    def _handle(self) -> None:
        try:
            self._check_origin()
            target = self.requestline.split()[1]
            if not re.fullmatch(r"/(?:[a-zA-Z0-9_-]+/)*[a-zA-Z0-9_-]*", target):
                raise HttpError(404, "请求路径不在白名单内。")
            if target == "/" and self.command == "GET":
                self._send(200, "text/html; charset=utf-8", self.server.page)
            elif target.startswith("/api/"):
                self._api(target.split("/")[2:])
            elif target.startswith("/media/"):
                self._media(target.split("/")[2:])
            else:
                raise HttpError(404, "页面不存在。")
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            return
        except HttpError as error:
            self._json(error.status, {"error": str(error)})
        except EpisodeConflict as error:
            self._json(409, {"error": str(error)})
        except FileNotFoundError as error:
            self._json(404, {"error": f"找不到分集或素材：{error.filename or error}"})
        except (ValueError, KeyError, TypeError) as error:
            self._json(400, {"error": str(error)})
        except (OSError, RuntimeError) as error:
            self._json(500, {"error": str(error)})

    do_GET = do_POST = do_HEAD = _handle
