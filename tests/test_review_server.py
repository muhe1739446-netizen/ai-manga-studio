import builtins
import http.client
import json
import re
import subprocess
import sys
from pathlib import Path
from threading import Thread

import pytest

from src.ai_manga_studio.characters import REFERENCE_ROLES, register_character
from src.ai_manga_studio.draft_bundle import CONTENT
from src.ai_manga_studio.episode import read_episode
from src.ai_manga_studio.media import FINAL_MP4
from src.ai_manga_studio.paths import EXPORTS, json_text
from src.ai_manga_studio.real_render import STATE_FILE
from src.ai_manga_studio.review_server import ReviewServer


API = "/api/phase2a-test"


class ReviewClient:
    def __init__(self, server):
        self.server = server
        status, headers, page = self.request("GET", "/")
        assert status == 200 and "漫剧审片台".encode("utf-8") in page
        assert "frame-ancestors 'none'" in headers["Content-Security-Policy"]
        self.token = re.search(rb'name="review-csrf" content="([^"]+)"', page)[1].decode("ascii")

    def request(self, method, path, *, headers=None, body=None):
        connection = http.client.HTTPConnection(*self.server.server_address, timeout=25)
        try:
            connection.request(method, path, headers=headers or {}, body=body)
            response = connection.getresponse()
            return response.status, dict(response.getheaders()), response.read()
        finally:
            connection.close()

    def api(self, path="", body=None, *, status=200, headers=None):
        request_headers = {"X-Review-CSRF": self.token, "Origin": self.server.url, **(headers or {})}
        if body is not None:
            request_headers["Content-Type"] = "application/json"
        code, _, data = self.request("GET" if body is None else "POST", API + path,
                                     headers=request_headers, body=json.dumps(body) if body is not None else None)
        assert code == status, data
        return json.loads(data)


@pytest.fixture
def review(layout, production_episode):
    with ReviewServer(layout, "phase2a-test") as server:
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.025})
        thread.start()
        try:
            yield ReviewClient(server)
        finally:
            server.shutdown()
            thread.join()


@pytest.mark.parametrize("host", ["0.0.0.0", "localhost", "::1", "127.0.0.2"])
def test_non_loopback_binding_is_refused_before_episode_access(layout, host):
    with pytest.raises(ValueError, match="仅允许 127.0.0.1"):
        ReviewServer(layout, "wrong-id", host=host)


def test_version_switch_review_notes_and_render(layout, production_episode, review):
    manifest, _ = production_episode
    state = review.api()
    assert review.server.server_address[0] == "127.0.0.1"
    assert state["duration_frames"] == 20 and state["counts"]["pending"] == 2
    assert list(state["shots"][0]["versions"]) == ["v1", "v2", "v3"]
    assert state["shots"][0]["versions"]["v3"]["video"] is None

    revised = review.api("/shots/shot-1/version", {"revision": state["revision"], "version": "v2"})
    assert revised["duration_frames"] == 25
    assert revised["shots"][0]["active_version"] == "v2"
    assert revised["shots"][0]["end_frame"] == revised["shots"][1]["start_frame"] == 15
    assert revised["shots"][0]["versions"]["v2"]["first-frame"]
    episode = read_episode(manifest)
    assert episode.shots[0].dialogue.frames.length == 9
    assert episode.shots[0].dialogue.path.name == "v2.wav"

    review.api("/shots/shot-1/review", {"revision": state["revision"], "status": "approved", "note": ""}, status=409)
    review.api("/shots/shot-1/review",
               {"revision": revised["revision"], "status": "rework", "note": " "}, status=400)
    marked = review.api("/shots/shot-1/review",
                        {"revision": revised["revision"], "status": "rework", "note": "首帧太暗。\n停顿再短一点。"})
    assert marked["counts"]["rework"] == 1
    document = json.loads(manifest.read_bytes())
    shot = document["shots"][0]
    assert (shot["review_status"], shot["review_note"]) == ("rework", "首帧太暗。\n停顿再短一点。")
    assert shot["versions"]["v2"]["review_note"] == shot["review_note"]
    v1 = review.api("/shots/shot-1/version", {"revision": marked["revision"], "version": "v1"})
    assert v1["counts"]["rework"] == 0 and v1["duration_frames"] == 20
    v3 = review.api("/shots/shot-1/version", {"revision": v1["revision"], "version": "v3"})
    assert v3["shots"][0]["active_version"] == "v3" and v3["counts"]["pending"] == 2
    v2 = review.api("/shots/shot-1/version", {"revision": v3["revision"], "version": "v2"})
    assert v2["counts"]["rework"] == 1
    approved = review.api("/shots/shot-2/review", {"revision": v2["revision"], "status": "approved", "note": ""})
    assert approved["counts"] == {"approved": 1, "pending": 0, "rework": 1}

    output = review.api("/render", {"revision": approved["revision"]})
    report = output["report"]
    assert report["decoded_video_frames"] == 25 and report["absolute_error_frames"] <= 1
    assert report["shot_versions"] == {"shot-1": "v2", "shot-2": "v1"}
    assert output["run_id"] == report["run_id"]
    assert review.api()["exports"][0]["mp4_url"] == output["mp4_url"]
    assert Path(output["mp4"]).is_relative_to(layout.root)
    draft = json.loads((Path(output["draft"]) / CONTENT).read_bytes())
    assert [track["type"] for track in draft["tracks"]] == ["video", "audio", "audio", "text"]
    assert [Path(item["path"]).name for item in draft["materials"]["videos"]] == ["shot-1.mp4", "shot-2.mp4"]


def test_media_ranges_and_same_origin(layout, production_episode, review):
    data = review.api()
    video = data["shots"][0]["versions"]["v1"]["video"]
    voice = data["shots"][0]["versions"]["v1"]["voice"]
    image = data["shots"][0]["versions"]["v1"]["first-frame"]
    code, headers, part = review.request("GET", video, headers={"Range": "bytes=0-7"})
    assert code == 206 and len(part) == 8 and headers["Content-Type"] == "video/mp4"
    assert headers["Content-Range"].startswith("bytes 0-7/")
    code, headers, body = review.request("HEAD", voice)
    assert code == 200 and not body and headers["Accept-Ranges"] == "bytes"
    assert headers["Content-Type"] == "audio/wav"
    code, headers, body = review.request("GET", image, headers={"Range": "bytes=-2"})
    assert code == 206 and body == b"\xff\xd9"
    assert review.request("GET", image, headers={"Range": "bytes=99999999-"})[0] == 416
    assert review.request("GET", image, headers={"Origin": "http://127.0.0.1:1"})[0] == 403
    assert review.request("GET", image.replace(review.server.media_key, "bad-key"))[0] == 403
    assert review.request("GET", API)[0] == 403
    assert review.request("GET", "/", headers={"Host": "other.invalid"})[0] == 403
    assert review.request("GET", "/", headers={"Sec-Fetch-Site": "cross-site"})[0] == 403
    post = {"revision": data["revision"], "status": "approved", "note": ""}
    review.api("/shots/shot-1/review", post, status=403, headers={"Origin": "http://127.0.0.1:1"})
    code, _, _ = review.request("POST", API + "/shots/shot-1/review",
                                headers={"Content-Type": "application/json", "X-Review-CSRF": review.token},
                                body=json.dumps(post))
    assert code == 403
    review.api("/shots/shot-1/review", post, status=403, headers={"X-Review-CSRF": "invalid"})
    assert review.api()["revision"] == data["revision"]


@pytest.mark.parametrize("path", [
    "/api/%2e%2e", "/api/phase2a-test/shots/..%5cother/review", "/api/../episode.json",
    "/api/phase2a-test/shots/..\\other/review", "//api/phase2a-test", "/api/different-episode",
])
def test_http_paths_are_whitelisted(review, path):
    assert review.request("GET", path, headers={"X-Review-CSRF": review.token})[0] == 404


def test_manifest_media_escape_is_rejected(review, production_episode):
    manifest, _ = production_episode
    document = json.loads(manifest.read_bytes())
    document["shots"][0]["versions"]["v1"]["video_path"] = "../other.mp4"
    manifest.write_text(json_text(document), encoding="utf-8")
    review.api(status=400)


def test_snapshot_metadata_character_references_and_checkpoints(
    layout, production_episode, review, character_draft,
):
    manifest, _ = production_episode
    character = register_character(layout, "lan")
    document = json.loads(manifest.read_bytes())
    meta = {"title": "微光", "track": "悬疑", "style": "日漫", "golden_hook": "灯亮了",
            "midpoint_reversal": "看向窗外", "cliffhanger": "影子迟了一秒"}
    document.update(meta)
    document["characters"][0].update(locked_appearance_en="navy coat", locked_appearance_tokens_en=["navy coat"])
    document["source"] = {"character_bible": {
        "protagonist": {"character_id": "lan", "appearance_note_zh": "深蓝外套", "voice_zh": "普通话"},
        "fixed_costume": {"color_reference_hex": {"coat": "#000080"}},
    }}
    shot_fields = {"scene": "车站", "visual": "灯光闪烁", "continuity": "车窗关闭", "shot_size": "中景",
                   "camera_move": "向右横移", "lighting": "冷光", "image_prompt": "station in rain",
                   "video_prompt": "slow pan", "is_silent": False, "character_ids": ["lan"]}
    document["shots"][0].update(shot_fields)
    manifest.write_text(json_text(document), encoding="utf-8")
    checkpoint = {"status": "fallback", "mode": "live", "fallback": True, "image_fallback": False,
                  "audio_fallback": True, "updated_at": "2026-12-04T00:00:00+00:00"}
    (manifest.parent / STATE_FILE).write_text(
        json_text({"schema_version": 1, "shots": {
            "shot-1": {"version": "v1", **checkpoint, "audio_sha256": "private-state-field"},
            "shot-2": {"version": "v2", **checkpoint},
        }}),
        encoding="utf-8",
    )
    snapshot = review.api()
    assert snapshot["meta"] == meta
    assert {field: snapshot["shots"][0][field] for field in shot_fields} == shot_fields
    assert snapshot["shots"][0]["checkpoint"] == checkpoint and snapshot["shots"][1]["checkpoint"] is None
    estimate = snapshot["cost_estimate"]
    assert estimate["pending_image_shots"] == estimate["pending_tts_shots"] == 0 and estimate["skipped_shots"] == 2
    card = snapshot["characters"][0]
    assert (card["id"], card["name"], card["outfit"]) == ("lan", "小岚", character.outfit)
    assert card["color_reference_hex"] == {"coat": "#000080"}
    assert card["appearance_note_zh"] == "深蓝外套" and card["voice_zh"] == "普通话"
    assert card["locked_appearance_tokens_en"] == ["navy coat"]
    assert [item["role"] for item in card["references"]] == list(REFERENCE_ROLES)
    front = card["references"][0]
    assert (front["width"], front["height"]) == (640, 512)
    code, headers, data = review.request("GET", front["url"], headers={"Range": "bytes=0-7"})
    assert (code, headers["Content-Type"], data) == (206, "image/png", b"\x89PNG\r\n\x1a\n")
    assert review.request("HEAD", front["url"])[0] == 200
    assert review.request("GET", front["url"].replace("/front", "/unknown"))[0] == 404
    assert review.request("GET", front["url"].replace("/lan/", "/other/"))[0] == 404
    assert review.request("GET", front["url"].replace(review.server.media_key, "bad"))[0] == 403


@pytest.mark.parametrize("corrupt", [b"invalid json", b'{"schema_version":1,"shots":[]}',
                                      b'{"schema_version":1,"shots":{"shot-1":{"status":NaN}}}'])
def test_corrupt_render_state_keeps_get_and_post_snapshots_available(review, production_episode, corrupt):
    manifest, _ = production_episode
    state_path = manifest.parent / STATE_FILE
    state_path.write_bytes(corrupt)
    snapshot = review.api()
    changed = review.api("/shots/shot-1/review", {"revision": snapshot["revision"], "status": "approved", "note": "通过。"})
    assert changed["revision"] != snapshot["revision"] and changed["counts"]["approved"] == 1
    for response in (snapshot, changed):
        assert response["cost_estimate"] is None and STATE_FILE in response["warning"]
        assert all(shot["checkpoint"] is None for shot in response["shots"])
    assert state_path.read_bytes() == corrupt


def test_phase2a_commands_start_without_pillow():
    source = """
import builtins
from pathlib import Path
from types import SimpleNamespace
original_import = builtins.__import__
def without_pillow(name, *args, **kwargs):
    if name.split('.')[0] == 'PIL':
        raise AssertionError('Pillow used without an image operation')
    return original_import(name, *args, **kwargs)
builtins.__import__ = without_pillow
import phase2a
assert 'PIL' not in __import__('sys').modules
try:
    phase2a.main(['--help'])
except SystemExit as error:
    assert error.code == 0
else:
    raise AssertionError('help did not exit')
phase2a.DataLayout = lambda: SimpleNamespace(root=Path('.'), initialize=lambda: None)
phase2a.MediaTools.detect = lambda root: None
phase2a.analyze_ref = lambda *args, **kwargs: (Path('.'), {'frames': []})
phase2a.sync_tts = lambda *args, **kwargs: SimpleNamespace(id='test', shots=[], duration_frames=0)
assert phase2a.main(['analyze-ref', 'test']) == 0
assert phase2a.main(['sync-tts', 'test', '--mock']) == 0
"""
    result = subprocess.run([sys.executable, "-B", "-X", "utf8", "-c", source],
                            capture_output=True, encoding="utf-8", cwd=Path(__file__).resolve().parents[1])
    assert result.returncode == 0, result.stderr


def test_export_history_limit_and_mp4_ranges(layout, review):
    history = layout.at(EXPORTS, "phase2a-test")
    history.mkdir()
    for number in range(12):
        run = history / f"run-{number:02}"
        run.mkdir()
        (run / FINAL_MP4).write_bytes(b"0123456789")
    (history / "bogus.run").mkdir()
    (history / "bogus.run" / FINAL_MP4).write_bytes(b"")
    (history / "unfinished").mkdir()
    (history / "run-11" / "validation.json").write_text('{"verified":true}', encoding="utf-8")
    (history / "run-10" / "validation.json").write_bytes(br'{"note":"\ud800"}')
    (history / "run-09" / "validation.json").write_text("invalid json", encoding="utf-8")
    (history / "run-11" / "jianying_draft").mkdir()
    snapshot = review.api()
    exports = snapshot["exports"]
    assert [item["run_id"] for item in exports] == [f"run-{index:02}" for index in range(11, 1, -1)]
    first, second = exports[:2]
    assert first["report"] == {"verified": True} and second["report"] is None
    assert exports[2]["report"] is None
    changed = review.api("/shots/shot-1/review", {"revision": snapshot["revision"], "status": "approved", "note": "通过。"})
    assert changed["revision"] != snapshot["revision"] and changed["exports"] == exports
    assert Path(first["draft_path"]).name == "jianying_draft" and second["draft_path"] is None
    assert Path(first["mp4_path"]).name == FINAL_MP4 and first["created_at"]
    url = first["mp4_url"]
    code, headers, body = review.request("HEAD", url, headers={"Range": "bytes=2-4"})
    assert (code, headers["Content-Range"], headers["Content-Length"], body) == (206, "bytes 2-4/10", "3", b"")
    assert review.request("GET", url, headers={"Range": "bytes=-3"})[2] == b"789"
    assert review.request("GET", url, headers={"Range": "bytes=11-"})[0] == 416
    assert review.request("GET", url.replace(review.server.media_key, "bad"))[0] == 403
    assert review.request("GET", url.replace("run-11", "r" * 65))[0] == 404


@pytest.mark.parametrize("invalid", [
    {"extra": True}, {"regenerate_audio": 1}, {"note": []}, {"image_prompt": 5}, {"mode": "automatic"},
])
def test_regeneration_rejects_unknown_fields_and_types(review, invalid):
    state = review.api()
    review.api("/shots/shot-1/regenerate", {"revision": state["revision"], **invalid}, status=400)
    assert review.api()["revision"] == state["revision"]


def test_regeneration_preserves_csrf_origin_revision_and_old_versions(review):
    state = review.api()
    path = "/shots/shot-1/regenerate"
    post = {"revision": state["revision"], "mode": "mock", "note": "重画窗框。",
            "image_prompt": "Rain outside", "regenerate_audio": False}
    review.api(path, post, status=403, headers={"Origin": "http://127.0.0.1:1"})
    review.api(path, post, status=403, headers={"X-Review-CSRF": "bad"})
    review.api(path, {**post, "revision": "0" * 64}, status=409)
    response = review.api(path, post)
    assert response["revision"] != state["revision"] and response["shots"][1] == state["shots"][1]
    shot = response["shots"][0]
    assert shot["active_version"] == "v4" and shot["image_prompt"] == "Rain outside"
    assert shot["versions"]["v1"] == state["shots"][0]["versions"]["v1"]
    assert shot["versions"]["v4"]["review_note"] == "重画窗框。"
    assert shot["checkpoint"]["status"] == "completed" and shot["checkpoint"]["mode"] == "mock"
    assert review.request("HEAD", shot["versions"]["v4"]["first-frame"])[1]["Content-Type"] == "image/png"
    review.api(path, post, status=409)


def test_regeneration_without_pillow_returns_json_error(review, production_episode, monkeypatch):
    original_import = builtins.__import__

    def without_pillow(name, *args, **kwargs):
        if name == "PIL":
            raise ModuleNotFoundError("No module named 'PIL'", name="PIL")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", without_pillow)
    manifest, _ = production_episode
    before = manifest.read_bytes()
    revision = review.api()["revision"]
    result = review.api("/shots/shot-1/regenerate", {"revision": revision, "mode": "live"}, status=500)
    assert "安装 Pillow" in result["error"]
    assert review.api()["revision"] == revision
    assert manifest.read_bytes() == before and not (manifest.parent / STATE_FILE).exists()
