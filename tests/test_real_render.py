import base64
import builtins
import json
import socket
import wave
from dataclasses import replace
from email.message import Message
from io import BytesIO
from urllib.error import HTTPError, URLError

import pytest
from PIL import Image

import phase3
from src.ai_manga_studio import real_render
from src.ai_manga_studio.episode import (HEIGHT, SAMPLES_PER_FRAME, WIDTH, EpisodeConflict, _parse_episode,
                                         activate_version, load_episode, promote_episode, set_shot_review)
from src.ai_manga_studio.fixtures import FIXTURE_EPISODE, fixed_document, initialize_episode
from src.ai_manga_studio.media import FINAL_MP4, FINAL_SRT, MediaTools, wav_samples
from src.ai_manga_studio.paths import EPISODES, DataLayout, json_text
from src.ai_manga_studio.pipeline import REPORT
from src.ai_manga_studio.real_render import (
    STATE_FILE, OpenAIClient, OpenAISettings, ProviderError, estimate_render_cost, read_render_state,
    regenerate_single_shot, render_real_episode,
)


NO_MEDIA_TOOLS = MediaTools("unused", "unused")


def _image_response():
    with Image.new("RGB", (120, 80), "navy") as image, BytesIO() as file:
        image.save(file, format="JPEG")
        return json.dumps({"data": [{"b64_json": base64.b64encode(file.getvalue()).decode("ascii")}]}).encode()


def _speech_response(samples=4800):
    with BytesIO() as file:
        with wave.open(file, "wb") as wav:
            wav.setparams((2, 2, 24000, 0, "NONE", "not compressed"))
            wav.writeframes(b"\x21\x04" * 2 * samples)
        return file.getvalue()


@pytest.fixture
def settings(monkeypatch):
    for name in ("OPENAI_BASE_URL", "OPENAI_IMAGE_MODEL", "OPENAI_TTS_MODEL", "OPENAI_TTS_VOICE",
                 "OPENAI_HTTP_PROXY", "OPENAI_ALLOWED_IMAGE_HOSTS", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "fixture-credential")
    return OpenAISettings.from_env()


@pytest.fixture
def manifest(layout):
    episode = initialize_episode(layout)
    manifest = layout.at(EPISODES, FIXTURE_EPISODE, "episode.json", kind="file")
    document = fixed_document()
    promote_episode(document, episode)
    for shot in document["shots"]:
        shot["versions"]["v1"].pop("video_path")
    manifest.write_text(json_text(document), encoding="utf-8")
    return manifest


def test_image_and_tts_request_payloads_and_base64(settings):
    requests = []

    def transport(request, timeout):
        requests.append((request, json.loads(request.data), timeout))
        return _image_response() if request.full_url.endswith("/images/generations") else _speech_response()

    client = OpenAIClient(settings, transport=transport)
    image = real_render._png(client.image("海边的车站"))
    with Image.open(BytesIO(image)) as frame:
        assert (frame.size, frame.format) == ((WIDTH, HEIGHT), "PNG")
    assert client.speech("灯亮了。").startswith(b"RIFF")
    image_request, image_body, timeout = requests[0]
    assert image_request.full_url == "https://api.openai.com/v1/images/generations"
    assert image_request.get_method() == "POST" and timeout > 0
    assert image_request.get_header("Authorization") == "Bearer fixture-credential"
    assert image_body == {"model": "gpt-image-2.6-flare", "prompt": "海边的车站", "size": "1536x1024",
                          "quality": "medium", "n": 1}
    speech_request, speech_body, _ = requests[1]
    assert speech_request.full_url == "https://api.openai.com/v1/audio/speech"
    assert speech_body == {"model": "gpt-4o-mini-tts", "voice": "alloy", "input": "灯亮了。",
                           "response_format": "wav"}


def _dns_record(ip, port=443):
    if ":" in ip:
        return (socket.AF_INET6, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", (ip, port, 0, 0))
    return (socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", (ip, port))


@pytest.mark.parametrize("host", ["cdn.example", "api.openai.com", "oaidalleapiprodscus.blob.core.windows.net"])
def test_url_image_download_does_not_forward_key(settings, monkeypatch, host):
    monkeypatch.setenv("OPENAI_ALLOWED_IMAGE_HOSTS", "cdn.example")
    monkeypatch.setattr(socket, "getaddrinfo", lambda *_args, **_kwargs: [_dns_record("8.8.8.8")])
    url = f"https://{host}/image?signature=opaque"

    def transport(request, timeout):
        if request.get_method() == "POST":
            return json.dumps({"data": [{"url": url}]}).encode()
        assert request.full_url == url
        assert not request.has_header("Authorization") and not request.has_header("Proxy-Authorization")
        return b"image fixture bytes"

    assert OpenAIClient(settings, transport=transport).image("frame") == b"image fixture bytes"


@pytest.mark.parametrize("url, ip", [
    ("http://cdn.example/image", "8.8.8.8"),
    ("https://unexpected.example/image", "8.8.8.8"),
    ("https://cdn.example/image", "192.168.1.4"),
    ("https://cdn.example/image", "127.0.0.1"),
    ("https://cdn.example/image", "169.254.1.1"),
    ("https://cdn.example/image", "::1"),
    ("https://cdn.example/image", "::ffff:10.0.0.1"),
])
def test_image_url_rejects_unsafe_hosts_before_get(settings, monkeypatch, url, ip):
    monkeypatch.setenv("OPENAI_ALLOWED_IMAGE_HOSTS", "cdn.example")
    monkeypatch.setattr(socket, "getaddrinfo", lambda *_args, **_kwargs: [_dns_record("8.8.8.8"), _dns_record(ip)])

    def transport(request, timeout):
        assert request.get_method() == "POST"
        return json.dumps({"data": [{"url": url + "?signature=opaque"}]}).encode()

    with pytest.raises(ProviderError, match="图片下载") as error:
        OpenAIClient(settings, transport=transport).image("frame")
    assert not error.value.fallback_allowed and "signature" not in str(error.value)


def test_image_download_connects_to_checked_address_and_rejects_redirect(settings, monkeypatch):
    record = _dns_record("8.8.8.8")
    dns_calls = []
    connected = []

    def resolve(host, port, **kwargs):
        dns_calls.append((host, port))
        return [record]

    class Socket:
        def settimeout(self, timeout):
            assert timeout > 0

        def connect(self, address):
            connected.append(address)

    class HTTPSConnection:
        def __init__(self, host, port, *, timeout):
            assert host == "cdn.example"
            self.timeout = timeout

        def request(self, method, target):
            assert (method, target) == ("GET", "/frame?signature=opaque")
            self._create_connection(("cdn.example", 443), self.timeout, None)

        def getresponse(self):
            response = BytesIO(b"unexpected body")
            response.status = 302
            response.headers = {"Location": "https://unexpected.example/"}
            return response

        def close(self):
            pass

    monkeypatch.setenv("OPENAI_ALLOWED_IMAGE_HOSTS", "cdn.example")
    monkeypatch.setattr(socket, "getaddrinfo", resolve)
    monkeypatch.setattr(socket, "socket", lambda *args: Socket())
    monkeypatch.setattr(real_render.http.client, "HTTPSConnection", HTTPSConnection)
    monkeypatch.setattr(OpenAIClient, "_transport", lambda *_: b'{"data":[{"url":"https://cdn.example/frame?signature=opaque"}]}')
    with pytest.raises(ProviderError, match="HTTP 302") as error:
        OpenAIClient(replace(settings, proxy="http://proxy.example:8080")).image("frame")
    assert dns_calls == [("cdn.example", 443)] and connected == [record[4]]
    assert not error.value.fallback_allowed and "signature" not in str(error.value)


@pytest.mark.parametrize("host", ["127.0.0.1", "localhost", "[::1]"])
def test_local_http_ignores_all_proxies(settings, monkeypatch, host):
    from contextlib import nullcontext
    from urllib.request import ProxyHandler

    for env in ("HTTP_PROXY", "ALL_PROXY", "OPENAI_HTTP_PROXY"):
        monkeypatch.setenv(env, "http://proxy.example:8080")

    class Opener:
        def open(self, request, timeout):
            assert request.full_url == f"http://{host}:8081/v1/images/generations"
            assert request.get_header("Authorization") == "Bearer fixture-credential"
            assert not request.has_proxy()
            return nullcontext(BytesIO(_image_response()))

    def build_opener(handler, redirect):
        assert type(handler) is ProxyHandler and handler.proxies == {}
        return Opener()

    monkeypatch.setattr(real_render, "build_opener", build_opener)
    monkeypatch.setenv("OPENAI_BASE_URL", f"http://{host}:8081/v1")
    for proxy in (None, "http://explicit-proxy.example:8080"):
        assert OpenAIClient(OpenAISettings.from_env(proxy)).image("frame")


@pytest.mark.parametrize("model, size, quality, response_format", [
    ("gpt-image-1.5", "1536x1024", "medium", None),
    ("gpt-image-1", "1536x1024", "medium", None),
    ("gpt-image-1-mini", "1536x1024", "medium", None),
    ("dall-e-3", "1792x1024", "standard", "b64_json"),
])
def test_compatible_image_model_payload(settings, model, size, quality, response_format):
    def transport(request, timeout):
        payload = json.loads(request.data)
        assert (payload["model"], payload["size"], payload["quality"], payload.get("response_format")) == (
            model, size, quality, response_format,
        )
        return _image_response()

    assert OpenAIClient(replace(settings, image_model=model), transport=transport).image("frame")


def test_proxy_precedence_and_bypass(settings, monkeypatch):
    endpoint = settings.endpoint("/images/generations")
    monkeypatch.setenv("ALL_PROXY", "http://all.example:8080")
    assert OpenAISettings.from_env().proxy_for(endpoint) == "http://all.example:8080"
    monkeypatch.setenv("HTTPS_PROXY", "http://https.example:8080")
    monkeypatch.setenv("HTTP_PROXY", "http://http.example:8080")
    assert OpenAISettings.from_env().proxy_for(endpoint) == "http://https.example:8080"
    assert OpenAISettings.from_env().proxy_for("http://example.com") == "http://http.example:8080"
    monkeypatch.setenv("NO_PROXY", ".openai.com")
    assert OpenAISettings.from_env().proxy_for(endpoint) is None
    monkeypatch.setenv("OPENAI_HTTP_PROXY", "http://openai-proxy.example:8080")
    assert OpenAISettings.from_env().proxy_for(endpoint) == "http://openai-proxy.example:8080"
    explicit = OpenAISettings.from_env("http://explicit.example:8080")
    assert explicit.proxy_for(endpoint) == "http://explicit.example:8080"
    called = []
    client = OpenAIClient(OpenAISettings.from_env("socks5://user:password@host:1234"),
                          transport=lambda *args: called.append(args))
    with pytest.raises(ValueError, match="http://") as error:
        client.image("frame")
    assert not called and "password" not in str(error.value)


@pytest.mark.parametrize("status, attempts", [(400, 1), (401, 1), (403, 1), (404, 1), (408, 1),
                                              (429, 3), (500, 3), (501, 1), (502, 3), (503, 3), (504, 3)])
def test_retries_and_sanitized_api_errors(settings, monkeypatch, status, attempts):
    calls, waits = [], []
    monkeypatch.setattr(real_render.time, "sleep", waits.append)

    def transport(request, timeout):
        calls.append(request)
        headers = Message()
        headers["Retry-After"] = "3"
        raise HTTPError(request.full_url, status, "fixture-credential", headers, BytesIO(b"fixture-credential"))

    with pytest.raises(ProviderError) as error:
        OpenAIClient(settings, transport=transport).image("frame")
    assert "fixture-credential" not in str(error.value)
    assert len(calls) == attempts and len(waits) == attempts - 1
    assert error.value.fallback_allowed == (attempts == 3)
    if attempts == 3:
        assert waits == [3, 3]


@pytest.mark.parametrize("failure", [URLError, OSError, TimeoutError, real_render.http.client.IncompleteRead])
def test_ambiguous_transport_failure_does_not_retry_generation_post(settings, monkeypatch, failure):
    calls, waits = [], []
    monkeypatch.setattr(real_render.time, "sleep", waits.append)

    def transport(request, timeout):
        calls.append(request.get_method())
        raise failure(b"fixture-credential")

    client = OpenAIClient(settings, transport=transport)
    for operation in (client.image, client.speech):
        with pytest.raises(ProviderError, match="服务端处理结果未知") as error:
            operation("test")
        assert "fixture-credential" not in str(error.value)
    assert calls == ["POST", "POST"] and not waits

    with pytest.raises(ProviderError, match="连接失败或超时"):
        client._request(settings.base_url, transport=transport)
    assert calls[2:] == ["GET"] * 3 and waits == [1, 2]


def test_mock_and_fallback_cards_use_windows_fonts_without_writing(settings, monkeypatch):
    path = DataLayout().at(EPISODES, FIXTURE_EPISODE, "episode.json")
    # Parse fixtures without opening their media files.
    document, episode = _parse_episode(path, json_text(fixed_document()).encode("utf-8"))
    spec, shot = document["shots"][0], episode.shots[0]
    inputs = real_render._inputs(document, spec, shot, settings, "mock", prompt="", note="重画车窗。")
    saves = []
    monkeypatch.setattr(real_render, "atomic_write", lambda target, raw: saves.append(raw))
    for fallback in (False, True):
        real_render._placeholder_image(path, document, spec, shot, inputs, fallback=fallback)
    assert saves[0] != saves[1]
    for raw in saves:
        with Image.open(BytesIO(raw)) as png:
            assert (png.size, png.format, png.mode) == ((WIDTH, HEIGHT), "PNG", "RGB")


def test_dry_run_no_ffmpeg_no_state_write(layout, manifest, settings, monkeypatch, capsys):
    def forbidden(*args):
        pytest.fail("dry-run tried to launch a process or reach the API")

    monkeypatch.setattr(phase3, "DataLayout", lambda: layout)
    monkeypatch.setattr(MediaTools, "detect", forbidden)
    monkeypatch.setattr(OpenAIClient, "_transport", forbidden)
    before = manifest.read_bytes()
    assert phase3.main(["render", FIXTURE_EPISODE, "--live", "--dry-run", "--shots", "shot-01,shot-03"]) == 0
    output = capsys.readouterr().out
    estimate = json.loads(output)
    assert "fixture-credential" not in output
    assert estimate["pending_image_shots"] == estimate["pending_tts_shots"] == 2
    assert estimate["mode"] == "live" and estimate["pricing_known"] is False
    assert estimate["estimated_usd"] is None and estimate["estimated_cny"] is None
    assert estimate["api_key_configured"] and not estimate["proxy_configured"]
    assert estimate_render_cost(layout, FIXTURE_EPISODE, mode="mock")["estimated_usd"] == 0
    for options in ([], ["--mock"]):
        assert phase3.main(["render", FIXTURE_EPISODE, "--dry-run", *options]) == 0
        mock = json.loads(capsys.readouterr().out)
        assert mock["mode"] == "mock" and mock["pricing_known"] is True and mock["estimated_usd"] == 0.0
    assert phase3.main(["estimate", FIXTURE_EPISODE]) == 0
    assert json.loads(capsys.readouterr().out)["mode"] == "live"
    assert manifest.read_bytes() == before
    assert not (manifest.parent / STATE_FILE).exists()
    assert not (manifest.parent / ".episode.lock").exists()


def test_missing_pillow_fails_before_render_side_effects(layout, manifest, settings, monkeypatch, capsys):
    original_import = builtins.__import__

    def without_pillow(name, *args, **kwargs):
        if name == "PIL":
            raise ModuleNotFoundError("No module named 'PIL'", name="PIL")
        return original_import(name, *args, **kwargs)

    def forbidden(*args):
        pytest.fail("render called the provider before checking Pillow")

    monkeypatch.setattr(builtins, "__import__", without_pillow)
    monkeypatch.setattr(phase3, "DataLayout", lambda: layout)
    monkeypatch.setattr(MediaTools, "detect", lambda root: NO_MEDIA_TOOLS)
    monkeypatch.setattr(OpenAIClient, "_transport", forbidden)
    before = manifest.read_bytes()
    assert phase3.main(["render", FIXTURE_EPISODE, "--live", "--skip-compose"]) == 1
    error = capsys.readouterr().err
    assert "安装 Pillow" in error and "Traceback" not in error
    with pytest.raises(RuntimeError, match="安装 Pillow"):
        regenerate_single_shot(layout, NO_MEDIA_TOOLS, FIXTURE_EPISODE, "shot-01", mode="live")
    assert phase3.main(["estimate", FIXTURE_EPISODE]) == 0
    assert manifest.read_bytes() == before
    assert not (manifest.parent / STATE_FILE).exists()
    assert not (manifest.parent / ".episode.lock").exists()


def test_live_cache_uses_both_hashes_and_cli_force_is_scoped(layout, manifest, settings, monkeypatch):
    tools = MediaTools.detect(layout.root)
    calls = []

    def transport(request, timeout):
        endpoint = request.full_url.rsplit("/", 1)[-1]
        calls.append(endpoint)
        return _image_response() if endpoint == "generations" else _speech_response(180_000)

    def render(**kwargs):
        return render_real_episode(layout, tools, FIXTURE_EPISODE, mode="live", skip_compose=True,
                                   transport=transport, **kwargs)[1]["shots"]

    state = render(shots=["shot-01", "shot-02"])
    assert calls == ["generations", "speech"] * 2
    first, second = state["shot-01"], state["shot-02"]
    assert first["status"] == "completed" and not first["fallback"]
    assert all(len(first[key]) == 64 for key in ("image_input_hash", "tts_input_hash", "image_sha256", "audio_sha256"))
    _, episode = load_episode(manifest)
    voice = episode.shots[0].dialogue
    assert wav_samples(tools, voice.path) == voice.frames.length * SAMPLES_PER_FRAME
    saved = (manifest.parent / STATE_FILE).read_bytes()
    assert render(shots=["shot-01", "shot-02"]) == state
    assert (manifest.parent / STATE_FILE).read_bytes() == saved
    assert len(calls) == 4
    cached = estimate_render_cost(layout, FIXTURE_EPISODE, shots=["shot-01", "shot-02"])
    assert cached["cached_image_shots"] == cached["cached_tts_shots"] == 2

    (manifest.parent / first["image_path"]).write_bytes(b"invalid checksum")
    state = render(shots=["shot-01"])
    assert calls[4:] == ["generations"]
    assert state["shot-01"]["audio_path"] == first["audio_path"] and state["shot-02"] == second
    monkeypatch.setattr(phase3, "DataLayout", lambda: layout)
    monkeypatch.setattr(OpenAIClient, "_transport", lambda self, request, timeout: transport(request, timeout))
    assert phase3.main(["render", FIXTURE_EPISODE, "--live", "--skip-compose", "--shots", "shot-01",
                        "--force-shots", "shot-02"]) == 0
    assert calls[5:] == ["generations", "speech"]
    forced = read_render_state(manifest.parent)["shots"]
    assert forced["shot-01"] == state["shot-01"]
    assert forced["shot-02"]["image_path"] != second["image_path"]
    assert forced["shot-02"]["audio_path"] != second["audio_path"]


def test_strict_failure_keeps_image_checkpoint_and_fallback_reuses_it(layout, manifest, settings, monkeypatch):
    calls = []
    monkeypatch.setattr(real_render.time, "sleep", lambda _: None)

    def transport(request, timeout):
        calls.append(request.full_url)
        if request.full_url.endswith("/images/generations"):
            return _image_response()
        raise HTTPError(request.full_url, 503, "sensitive response", None, BytesIO(b"sensitive response"))

    kwargs = dict(mode="live", shots=["shot-01"], skip_compose=True, transport=transport)
    original = manifest.read_bytes()
    with pytest.raises(ProviderError, match="HTTP 503"):
        render_real_episode(layout, NO_MEDIA_TOOLS, FIXTURE_EPISODE, **kwargs)
    assert manifest.read_bytes() == original
    failed = read_render_state(manifest.parent)["shots"]["shot-01"]
    assert failed["status"] == "failed" and failed["image_sha256"]
    _, state = render_real_episode(layout, NO_MEDIA_TOOLS, FIXTURE_EPISODE, fallback_missing=True, **kwargs)
    shot = state["shots"]["shot-01"]
    assert shot["status"] == "fallback" and shot["fallback"]
    assert shot["image_path"] == failed["image_path"] and shot["audio_fallback"]
    assert len(calls) == 7
    assert estimate_render_cost(layout, FIXTURE_EPISODE, shots=["shot-01"])["pending_tts_shots"] == 1


@pytest.mark.parametrize("status", [400, 401, 403, 404])
def test_permanent_http_error_never_uses_fallback(layout, manifest, settings, status):
    before = manifest.read_bytes()

    def transport(request, timeout):
        raise HTTPError(request.full_url, status, "private response", None, BytesIO(b"private response"))

    with pytest.raises(ProviderError, match=f"HTTP {status}") as error:
        render_real_episode(layout, NO_MEDIA_TOOLS, FIXTURE_EPISODE, mode="live", shots=["shot-01"],
                            fallback_missing=True, skip_compose=True, transport=transport)
    assert "private response" not in str(error.value)
    assert manifest.read_bytes() == before
    checkpoint = read_render_state(manifest.parent)["shots"]["shot-01"]
    assert checkpoint["status"] == "failed" and not checkpoint["fallback"]


def test_image_fallback_and_silent_shot_use_no_tts(layout, manifest, settings):
    document = json.loads(manifest.read_bytes())
    document["shots"][0]["is_silent"] = True
    manifest.write_text(json_text(document), encoding="utf-8")
    calls = []

    def transport(request, timeout):
        calls.append(request.full_url)
        return b'{"data":[{"b64_json":"invalid"}]}'

    _, state = render_real_episode(layout, NO_MEDIA_TOOLS, FIXTURE_EPISODE, mode="live", shots=["shot-01"],
                                   fallback_missing=True, skip_compose=True, transport=transport)
    shot = state["shots"]["shot-01"]
    assert shot["image_fallback"] and not shot["audio_fallback"] and shot["status"] == "fallback"
    assert len(calls) == 1 and calls[0].endswith("/images/generations")
    with Image.open(manifest.parent / shot["image_path"]) as image:
        assert image.size == (WIDTH, HEIGHT)
    with wave.open(str(manifest.parent / shot["audio_path"])) as audio:
        assert not any(audio.readframes(audio.getnframes()))


def test_regeneration_creates_version_and_keeps_audio_and_other_shots(layout, manifest):
    render_real_episode(layout, NO_MEDIA_TOOLS, FIXTURE_EPISODE, mode="mock", shots=["shot-01"], skip_compose=True)
    before, previous = load_episode(manifest)
    episode = regenerate_single_shot(layout, NO_MEDIA_TOOLS, FIXTURE_EPISODE, "shot-01", note="请留出窗框。",
                                     image_prompt="A wider frame", revision=previous.manifest_sha256)
    after, _ = load_episode(manifest)
    shot = episode.shots[0]
    assert shot.active_version == "v2" and shot.version.review_note == "请留出窗框。"
    assert shot.version.first_frame_path != previous.shots[0].version.first_frame_path
    assert shot.version.audio_path == previous.shots[0].version.audio_path
    assert after["shots"][0]["versions"]["v1"] == before["shots"][0]["versions"]["v1"]
    assert after["shots"][1:] == before["shots"][1:]
    assert estimate_render_cost(layout, FIXTURE_EPISODE, mode="mock", shots=["shot-01"])["cached_image_shots"] == 1
    updated = regenerate_single_shot(layout, NO_MEDIA_TOOLS, FIXTURE_EPISODE, "shot-01", regenerate_audio=True)
    assert updated.shots[0].active_version == "v3"
    assert updated.shots[0].version.audio_path != shot.version.audio_path


def test_render_checkpoints_follow_active_version_on_switch(layout, manifest):
    kwargs = {"shots": ["shot-01"], "skip_compose": True}
    render_real_episode(layout, NO_MEDIA_TOOLS, FIXTURE_EPISODE, **kwargs)
    regenerated = regenerate_single_shot(layout, NO_MEDIA_TOOLS, FIXTURE_EPISODE, "shot-01")
    expected = {name: item.first_frame_path for name, item in regenerated.shots[0].versions.items()}
    assert expected["v1"] != expected["v2"]

    for name in ("v1", "v2", "v1"):
        document, _ = load_episode(manifest)
        activate_version(document["shots"][0], name)
        manifest.write_text(json_text(document), encoding="utf-8")
        assert estimate_render_cost(layout, FIXTURE_EPISODE, mode="mock", shots=["shot-01"])["cached_image_shots"] == 1
        render_real_episode(layout, NO_MEDIA_TOOLS, FIXTURE_EPISODE, **kwargs)
        _, episode = load_episode(manifest)
        assert episode.shots[0].version.first_frame_path == expected[name]
        assert {version: item.first_frame_path for version, item in episode.shots[0].versions.items()} == expected


def test_render_preserves_reviewed_video_and_queued_versions_unless_forced(layout, manifest):
    document, _ = load_episode(manifest)
    set_shot_review(document["shots"][0], "approved", "已过审。")
    set_shot_review(document["shots"][1], "rework", "回退构图。")
    document["shots"][2]["versions"]["v1"]["video_path"] = "existing.mp4"
    document["shots"][3]["versions"]["v1"]["asset_tasks"] = {"first_frame": "a" * 64}
    manifest.write_text(json_text(document), encoding="utf-8")
    before = manifest.read_bytes()
    identities = ["shot-01", "shot-02", "shot-03", "shot-04"]
    render_real_episode(layout, NO_MEDIA_TOOLS, FIXTURE_EPISODE, shots=identities, skip_compose=True)
    assert manifest.read_bytes() == before and not (manifest.parent / STATE_FILE).exists()
    estimate = estimate_render_cost(layout, FIXTURE_EPISODE, shots=identities)
    assert estimate["skipped_shots"] == 4 and estimate["pending_image_shots"] == 0

    render_real_episode(layout, NO_MEDIA_TOOLS, FIXTURE_EPISODE, shots=[], force_shots=identities, skip_compose=True)
    after, _ = load_episode(manifest)
    for previous, current in zip(document["shots"][:4], after["shots"][:4], strict=True):
        assert current["active_version"] == "v2"
        assert current["versions"]["v1"] == previous["versions"]["v1"]
        assert current["versions"]["v2"]["review_status"] == "pending"
        assert current["versions"]["v2"]["first_frame_path"]
        assert "asset_tasks" not in current["versions"]["v2"]


@pytest.mark.parametrize("invalidate", [None, "revision", "image"])
@pytest.mark.parametrize("forced", [False, True])
def test_regeneration_resumes_only_matching_verified_assets(layout, manifest, monkeypatch, invalidate, forced):
    render_real_episode(layout, NO_MEDIA_TOOLS, FIXTURE_EPISODE, shots=["shot-01"], skip_compose=True)
    if forced:
        document, _ = load_episode(manifest)
        document["shots"][0]["versions"]["v1"]["asset_tasks"] = {}
        manifest.write_text(json_text(document), encoding="utf-8")
    before, source = load_episode(manifest)
    publish = real_render.write_episode_locked

    def regenerate():
        if forced:
            render_real_episode(layout, NO_MEDIA_TOOLS, FIXTURE_EPISODE, shots=[], force_shots=["shot-01"],
                                skip_compose=True)
            return load_episode(manifest)[1]
        return regenerate_single_shot(layout, NO_MEDIA_TOOLS, FIXTURE_EPISODE, "shot-01", regenerate_audio=True)

    def interrupted(*args):
        raise KeyboardInterrupt

    monkeypatch.setattr(real_render, "write_episode_locked", interrupted)
    with pytest.raises(KeyboardInterrupt):
        regenerate()
    state = read_render_state(manifest.parent)
    pending = state["pending_regenerations"]["shot-01"]
    assert pending["source_revision"] == source.manifest_sha256 and pending["target_version"] == "v2"
    assert all(len(pending[field]) == 64 for field in ("image_input_hash", "tts_input_hash", "image_sha256", "audio_sha256"))
    assert state["shots"]["shot-01"]["version"] == "v1"
    assert load_episode(manifest)[0] == before
    if invalidate == "revision":
        before["title"] = "新版本"
        manifest.write_text(json_text(before), encoding="utf-8")
        with pytest.raises(EpisodeConflict):
            regenerate_single_shot(layout, NO_MEDIA_TOOLS, FIXTURE_EPISODE, "shot-01", revision=source.manifest_sha256)
    if invalidate == "image":
        (manifest.parent / pending["image_path"]).write_bytes(b"corrupted")

    monkeypatch.setattr(real_render, "write_episode_locked", publish)
    if forced:
        estimate = estimate_render_cost(layout, FIXTURE_EPISODE, mode="mock", shots=[], force_shots=["shot-01"])
        assert estimate["cached_image_shots"] == (invalidate is None)
        assert estimate["cached_tts_shots"] == (invalidate != "revision")
    updated = regenerate()
    assert updated.shots[0].active_version == "v2"
    state = read_render_state(manifest.parent)
    assert "pending_regenerations" not in state
    saved = state["shots"]["shot-01"]
    assert (saved["image_path"] == pending["image_path"]) == (invalidate is None)
    assert (saved["audio_path"] == pending["audio_path"]) == (invalidate != "revision")


@pytest.mark.parametrize("forced", [False, True])
def test_regeneration_rechecks_hash_before_publishing(layout, manifest, monkeypatch, forced):
    before = manifest.read_bytes()
    save = real_render._save_state

    def corrupt_completed_image(directory, state):
        save(directory, state)
        pending = state["pending_regenerations"]["shot-01"]
        if pending["status"] == "completed":
            (directory / pending["image_path"]).write_bytes(b"corrupted")

    monkeypatch.setattr(real_render, "_save_state", corrupt_completed_image)
    with pytest.raises(ValueError, match="校验值"):
        if forced:
            render_real_episode(layout, NO_MEDIA_TOOLS, FIXTURE_EPISODE, shots=[], force_shots=["shot-01"],
                                skip_compose=True)
        else:
            regenerate_single_shot(layout, NO_MEDIA_TOOLS, FIXTURE_EPISODE, "shot-01", regenerate_audio=True)
    assert manifest.read_bytes() == before
    assert "shot-01" in read_render_state(manifest.parent)["pending_regenerations"]


def test_regeneration_recovers_if_interrupted_after_manifest_publish(layout, manifest, monkeypatch):
    save = real_render._save_state

    def fail_final_checkpoint(directory, state):
        if "pending_regenerations" not in state:
            raise KeyboardInterrupt
        save(directory, state)

    monkeypatch.setattr(real_render, "_save_state", fail_final_checkpoint)
    with pytest.raises(KeyboardInterrupt):
        regenerate_single_shot(layout, NO_MEDIA_TOOLS, FIXTURE_EPISODE, "shot-01", regenerate_audio=True)
    document, episode = load_episode(manifest)
    assert episode.shots[0].active_version == "v2"
    pending = read_render_state(manifest.parent)["pending_regenerations"]["shot-01"]
    assert pending["published_revision"] == episode.manifest_sha256
    document["title"] = "审核补充"
    manifest.write_text(json_text(document), encoding="utf-8")

    monkeypatch.setattr(real_render, "_save_state", save)
    # Recover the committed checkpoint without scheduling a new render.
    render_real_episode(layout, NO_MEDIA_TOOLS, FIXTURE_EPISODE, shots=[], skip_compose=True)
    state = read_render_state(manifest.parent)
    assert "pending_regenerations" not in state
    assert state["shots"]["shot-01"]["image_path"] == pending["image_path"]


def test_tts_cost_uses_spoken_characters_and_only_known_official_rates(layout, manifest, settings, monkeypatch):
    def transport(request, timeout):
        if request.full_url.endswith("/images/generations"):
            return _image_response()
        raise HTTPError(request.full_url, 404, "fixture", None, None)

    with pytest.raises(ProviderError, match="404"):
        render_real_episode(layout, NO_MEDIA_TOOLS, FIXTURE_EPISODE, shots=["shot-01"], mode="live",
                            skip_compose=True, transport=transport)
    chars = len(load_episode(manifest)[1].shots[0].dialogue.spoken_text)
    for model, rate in (("tts-1", 15), ("tts-1-hd", 30), ("gpt-4o-mini-tts", None), ("unpriced-provider-tts", None)):
        monkeypatch.setenv("OPENAI_TTS_MODEL", model)
        estimate = estimate_render_cost(layout, FIXTURE_EPISODE, shots=["shot-01"])
        assert estimate["cached_image_shots"] == estimate["pending_tts_shots"] == 1
        usd = chars * rate / 1_000_000 if rate else None
        assert estimate["pricing_known"] == (rate is not None)
        assert estimate["estimated_usd"] == (round(usd, 6) if rate else None)
        assert estimate["estimated_cny"] == (round(usd * 7.2, 6) if rate else None)


def test_five_shot_mock_composes_verified_output(layout, manifest):
    tools = MediaTools.detect(layout.root)
    export, report = render_real_episode(layout, tools, FIXTURE_EPISODE)
    assert report == json.loads((export / REPORT).read_bytes())
    assert report["decoded_video_frames"] == report["episode_frames"] == 816
    assert report["absolute_error_frames"] <= 1
    assert (export / FINAL_SRT).read_text(encoding="utf-8").count(" --> ") == 5
    video = next(stream for stream in tools.probe(export / FINAL_MP4, count_frames=True)["streams"]
                 if stream["codec_type"] == "video")
    assert (video["width"], video["height"], video["avg_frame_rate"], int(video["nb_read_frames"])) == (
        WIDTH, HEIGHT, "30/1", 816,
    )
    _, episode = load_episode(manifest)
    assert wav_samples(tools, episode.bgm.path) == 816 * SAMPLES_PER_FRAME
