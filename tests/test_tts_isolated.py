import os
import stat
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.ai_manga_studio.paths import TTS_CACHE, VOICES, IsolationError
from src.ai_manga_studio.tts_isolated import ConflictState, TtsGuard, check_tts_path


PORT = 38123
ADDRESS = f"http://127.0.0.1:{PORT}"
IDLE = ConflictState(False, frozenset())


@pytest.mark.parametrize("unsafe", [r"<AGENT_RUNTIME_DIR>\reference.wav", r"\\?\<AGENT_RUNTIME_DIR>\reference.wav",
                                    r"\\server\share\reference.wav", "reference.wav", r"I:reference.wav"])
def test_static_whitelist_rejects_other_roots_without_io(layout, unsafe, monkeypatch):
    def unexpected_io(*args, **kwargs):
        pytest.fail("lexical rejection must not check the physical file")

    monkeypatch.setattr(Path, "lstat", unexpected_io)
    with pytest.raises(IsolationError):
        check_tts_path(unsafe, VOICES, layout)


def test_static_whitelist_rejects_traversal_and_other_data_role(layout):
    voice_home = layout.at(VOICES)
    for path in (voice_home / ".." / "reference.wav", layout.at(TTS_CACHE, "reference.wav")):
        with pytest.raises(IsolationError):
            check_tts_path(path, VOICES, layout)


@pytest.mark.parametrize("endpoint", ["http://127.0.0.1:38124", "http://localhost:38123", "http://127.0.0.1:38123/api",
                                     "http://external.invalid:38123", "http://127.0.0.1:38123?x=1"])
def test_static_endpoint_rejection_does_not_poll(endpoint):
    def unexpected_poll():
        pytest.fail("invalid endpoints must not call the activity interface")

    with pytest.raises(IsolationError):
        TtsGuard(PORT, unexpected_poll).check_endpoint(endpoint)
    with pytest.raises(IsolationError):
        TtsGuard(PORT, unexpected_poll, frozenset({PORT})).check_endpoint(ADDRESS)


@pytest.mark.parametrize("state", [None, ConflictState(True, frozenset()), ConflictState(False, frozenset({PORT}))])
def test_unknown_active_or_reserved_activity_blocks_tts(state):
    with pytest.raises(IsolationError):
        TtsGuard(PORT, lambda: state).check_endpoint(ADDRESS)


def test_stateless_tts_request_has_empty_speaker_id_and_checks_every_call(layout):
    prompt = layout.at(VOICES, "reference.wav")
    prompt.touch()
    cache = layout.at(TTS_CACHE, "result.wav")
    states = iter([IDLE, ConflictState(True, frozenset())])
    guard = TtsGuard(PORT, lambda: next(states), layout=layout)
    arguments = {"endpoint": ADDRESS, "tts_text": "尝试对白", "prompt_text": "尝试参考",
                 "prompt_wav": prompt, "cache_wav": cache}
    with pytest.raises(IsolationError, match="zero_shot_spk_id"):
        guard.prepare_zero_shot(**arguments, zero_shot_spk_id="saved-profile")
    request = guard.prepare_zero_shot(**arguments)
    assert request.endpoint == ADDRESS and request.cache_wav == cache
    assert request.inference_kwargs()["zero_shot_spk_id"] == "" and not cache.exists()
    with pytest.raises(IsolationError, match="等待错峰"):
        guard.prepare_zero_shot(**arguments)


def test_runtime_rejects_reparse_parent_before_opening_child(layout, monkeypatch):
    voice_folder = layout.at(VOICES)
    redirected = voice_folder / "redirected"
    redirected.mkdir()
    original = Path.lstat

    def lstat(path, *args, **kwargs):
        if path == redirected:
            return SimpleNamespace(st_mode=stat.S_IFDIR, st_file_attributes=stat.FILE_ATTRIBUTE_REPARSE_POINT)
        if path.parent == redirected:
            pytest.fail("the guard entered a reparse point")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "lstat", lstat)
    with pytest.raises(IsolationError, match="重解析点"):
        TtsGuard(PORT, lambda: IDLE, layout=layout).prepare_zero_shot(
            endpoint=ADDRESS, prompt_wav=redirected / "reference.wav", cache_wav=layout.at(TTS_CACHE, "out.wav"),
            tts_text="line", prompt_text="ref",
        )


def test_runtime_rejects_shared_hardlink(layout):
    source = layout.at(TTS_CACHE, "source.wav")
    source.touch()
    link = layout.at(VOICES, "reference.wav")
    os.link(source, link)
    with pytest.raises(IsolationError, match="硬链接"):
        TtsGuard(PORT, lambda: IDLE, layout=layout).prepare_zero_shot(
            endpoint=ADDRESS, prompt_wav=link, cache_wav=layout.at(TTS_CACHE, "out.wav"),
            tts_text="line", prompt_text="ref",
        )
