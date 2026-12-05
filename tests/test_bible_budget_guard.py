import base64
import copy
import hashlib
import json
import shutil
import wave
from decimal import Decimal
from email.message import Message
from io import BytesIO
from pathlib import Path
from urllib.error import HTTPError

import pytest
from PIL import Image

import phase3
from src.ai_manga_studio import real_render
from src.ai_manga_studio.bible_importer import (
    DEFAULT_BIBLE_ROOT, SILENT_TEXT, import_bible_episode, load_and_validate_bible_episode,
    normalize_episode_ref,
)
from src.ai_manga_studio.budget_guard import (
    CHECKPOINT_FILE, SEASON_ACCOUNT_CAP_USD, BudgetExceededError, BudgetGuard, CheckpointStore,
    PricingProfile, RetryLimitExceededError, build_dry_run_quote,
)
from src.ai_manga_studio.draft_bundle import CONTENT, draft_name, verify_bundle
from src.ai_manga_studio.episode import FPS, HEIGHT, WIDTH, load_episode, read_episode
from src.ai_manga_studio.jianying import TRACK_TYPES, verify_content
from src.ai_manga_studio.media import FINAL_MP4, FINAL_SRT, MediaTools
from src.ai_manga_studio.paths import EPISODES, IsolationError, data_path, json_text
from src.ai_manga_studio.pipeline import REPORT
from src.ai_manga_studio.real_render import (
    OpenAIClient, ProviderError, dry_run_quote_episode, render_real_episode,
)
from src.ai_manga_studio.review_server import ReviewServer


NO_MEDIA_TOOLS = MediaTools("unused", "unused")


def _fake_image_response() -> bytes:
    with Image.new("RGB", (192, 128), "midnightblue") as image, BytesIO() as buf:
        image.save(buf, format="PNG")
        encoded = base64.b64encode(buf.getvalue()).decode("ascii")
        return json.dumps({"data": [{"b64_json": encoded}]}).encode("utf-8")


def _fake_speech_response(samples: int = 4800) -> bytes:
    with BytesIO() as buf:
        with wave.open(buf, "wb") as wav:
            wav.setparams((1, 2, 24_000, 0, "NONE", "not compressed"))
            wav.writeframes(b"\x20\x04" * samples)
        return buf.getvalue()


def _copy_ep1_bible(tmp_path: Path) -> Path:
    """在隔离临时目录复制一份第 1 集圣经样本，用于安全负向用例测试（绝不修改真实圣经目录）。"""
    dst_season = tmp_path / "copied_bible" / "season01"
    ep_dir = dst_season / "episodes" / "ep-001"
    ep_dir.mkdir(parents=True)
    src_season = DEFAULT_BIBLE_ROOT / "season01"
    shutil.copyfile(src_season / "character_bible.json", dst_season / "character_bible.json")
    shutil.copyfile(src_season / "episodes" / "ep-001" / "episode_draft.json", ep_dir / "episode_draft.json")
    return dst_season.parent


@pytest.fixture
def clean_openai_env(monkeypatch):
    for key in (
        "OPENAI_API_KEY", "OPENAI_BASE_URL", "OPENAI_IMAGE_MODEL", "OPENAI_TTS_MODEL",
        "OPENAI_TTS_VOICE", "OPENAI_HTTP_PROXY", "OPENAI_ALLOWED_IMAGE_HOSTS",
        "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY",
    ):
        monkeypatch.delenv(key, raising=False)


# ---------------------------------------------------------------------------
# 1. 剧本圣经只读导入、全十集校验与安全防护测试
# ---------------------------------------------------------------------------

def test_readonly_import_real_bible_ep001_and_validate_all_ten_episodes(layout):
    src_bible = DEFAULT_BIBLE_ROOT / "season01" / "character_bible.json"
    src_draft = DEFAULT_BIBLE_ROOT / "season01" / "episodes" / "ep-001" / "episode_draft.json"
    bible_hash_before = hashlib.sha256(src_bible.read_bytes()).hexdigest()
    draft_hash_before = hashlib.sha256(src_draft.read_bytes()).hexdigest()

    # 校验全部 1~10 集均可只读通过严格 Schema 校验
    for number in range(1, 11):
        doc, summary, _, _ = load_and_validate_bible_episode(number, bible_root=DEFAULT_BIBLE_ROOT)
        assert doc["schema_version"] == 2
        assert doc["episode_id"] == f"ep-{number:03d}"
        assert summary["shot_count"] == 14
        assert summary["character_count"] == 5

    imported = import_bible_episode(layout, 1, bible_root=DEFAULT_BIBLE_ROOT)
    assert imported.episode_id == "ep-001"
    assert imported.source_episode_id == "ep-001"
    assert imported.character_count == 5
    assert imported.shot_count == 14
    assert imported.silent_shot_count == 1
    assert imported.spoken_chars == 275
    assert imported.episode.duration_frames == 2160
    assert imported.episode.schema_version == 2

    # 确认导入结果可被本仓标准 Episode 引擎直接解析
    document, episode = load_episode(imported.manifest_path)
    assert episode.id == "ep-001"
    assert len(episode.shots) == 14
    assert len(document["characters"]) == 5

    # 验证角色外观锚点完整保留（沈潮、顾清漪、秦烈、陈海生、秦万山）
    chars_by_id = {c["id"]: c for c in document["characters"]}
    assert {"shen-chao", "gu-qingyi", "qin-lie", "chen-haisheng", "qin-wanshan"} == set(chars_by_id)
    assert "left_eyebrow_scar" in chars_by_id["shen-chao"]["anatomical_anchors"]
    assert chars_by_id["shen-chao"]["voice_preset"]["openai_voice"] == "onyx"
    assert chars_by_id["shen-chao"]["voice"]["prompt_wav"] == "shen_chao_calm_baritone.wav"
    assert chars_by_id["qin-lie"]["voice_preset"]["openai_voice"] == "echo"

    # 验证第 1 集每镜均具备外观锚点、对白情绪与音效提示，且静默镜第 7 镜正确映射
    for shot_spec in document["shots"]:
        assert shot_spec["character_anchors"]
        assert shot_spec["dialogue_emotion"]["tag"]
        assert shot_spec["dialogue_emotion"]["label_zh"]
        assert shot_spec["sfx_hints"]
        assert shot_spec["ambient_audio_note"]
    shot7 = document["shots"][6]
    assert shot7["id"] == "shot-007"
    assert shot7["is_silent"] is True
    assert shot7["dialogue"]["spoken_text"] == SILENT_TEXT
    assert shot7["dialogue_emotion"]["tag"] == "silent_action"

    # 未开 overwrite 时重复导入同一 ID 必须拒绝覆盖
    with pytest.raises(FileExistsError, match="分集目录已存在"):
        import_bible_episode(layout, "ep-001", bible_root=DEFAULT_BIBLE_ROOT)

    # 绝对只读断言：源 manga-season1-bible 文件内容零改动
    assert hashlib.sha256(src_bible.read_bytes()).hexdigest() == bible_hash_before
    assert hashlib.sha256(src_draft.read_bytes()).hexdigest() == draft_hash_before


@pytest.mark.parametrize("bad_ref", [
    "../ep-001", "..\\ep-001", "ep-001/../../secret", "ep-000", "0", "-1", "1000",
    "C:\\Windows\\System32", "ep-001\n", "ep-001\x00", "ep-abc", "",
])
def test_bible_importer_blocks_path_traversal_and_bad_refs(bad_ref):
    with pytest.raises(ValueError, match="集数|路径穿越|非法"):
        normalize_episode_ref(bad_ref)


def test_bible_importer_rejects_relative_root_and_h_drive(layout):
    with pytest.raises(IsolationError):
        import_bible_episode(layout, 1, bible_root=Path("relative/bible"))
    with pytest.raises(IsolationError):
        import_bible_episode(layout, 1, bible_root=Path(r"<AGENT_RUNTIME_DIR>\bible"))


@pytest.mark.parametrize("target_file, mutator, expected_msg", [
    (
        "draft",
        lambda d: d.__setitem__("injected_shell", "rm -rf /"),
        "未允许的非法字段",
    ),
    (
        "draft",
        lambda d: d["shots"][0].__setitem__("versions", {"v1": {"audio_path": r"<AGENT_RUNTIME_DIR>\x.wav"}}),
        "未允许的非法字段",
    ),
    (
        "draft",
        lambda d: d["shots"][0].__setitem__("audio_path", "../escape.wav"),
        "未允许的非法字段",
    ),
    (
        "draft",
        lambda d: d["shots"][0]["speech"].__setitem__("__proto__", {"admin": True}),
        "未允许的非法字段",
    ),
    (
        "bible",
        lambda b: b.__setitem__("evil_extra", 123),
        "未允许的非法字段",
    ),
    (
        "bible",
        lambda b: b["characters"][0]["voice_preset"].__setitem__("cosyvoice_ref", "../evil.wav"),
        "单段安全 .wav 文件名",
    ),
    (
        "draft",
        lambda d: d["shots"][1].__setitem__("start_frame", 155),
        "连续硬切",
    ),
    (
        "draft",
        lambda d: d["shots"][0].__setitem__("speaker_id", "unknown-npc"),
        "未知角色",
    ),
    (
        "draft",
        lambda d: d["shots"][6].__setitem__("subtitle_text", "静默镜不应有字幕"),
        "静默镜头必须为空字符串",
    ),
])
def test_bible_importer_rejects_injected_fields_and_invalid_schema(layout, tmp_path, target_file, mutator, expected_msg):
    copied_root = _copy_ep1_bible(tmp_path)
    season = copied_root / "season01"
    file_path = season / ("character_bible.json" if target_file == "bible" else "episodes/ep-001/episode_draft.json")
    payload = json.loads(file_path.read_text(encoding="utf-8"))
    mutator(payload)
    file_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    with pytest.raises(ValueError, match=expected_msg):
        import_bible_episode(layout, 1, bible_root=copied_root)


# ---------------------------------------------------------------------------
# 2. Dry-Run 精算报价单与 $286 预算硬熔断测试
# ---------------------------------------------------------------------------

def test_dry_run_quote_for_real_ep001_and_pricing_tiers(layout, clean_openai_env, monkeypatch):
    def forbidden(*_args, **_kwargs):
        pytest.fail("Dry-Run 报价严禁触发任何网络请求")

    monkeypatch.setattr(OpenAIClient, "_transport", forbidden)
    imported = import_bible_episode(layout, 1, bible_root=DEFAULT_BIBLE_ROOT)

    # 默认档位（来自圣经 render_parameters：gpt-image-2.6-flare 1536x1024 medium + gpt-4o-mini-tts）
    quote = dry_run_quote_episode(layout, "ep-001", max_budget_usd=5.0)
    assert quote["episode_id"] == "ep-001"
    assert quote["counts"]["total_shots"] == 14
    assert quote["counts"]["pending_image_shots"] == 14
    assert quote["counts"]["pending_tts_shots"] == 13
    assert quote["counts"]["silent_shots"] == 1
    assert quote["counts"]["pending_tts_chars"] == 275
    assert quote["pricing"]["image_unit_usd"] == pytest.approx(0.063)
    # 14 * $0.063 = $0.882 图像输出费 + 提示词输入 token 费 + TTS 费
    assert quote["breakdown_usd"]["images"] == pytest.approx(0.882, abs=1e-6)
    assert quote["breakdown_usd"]["image_prompt_tokens"] > 0
    assert quote["breakdown_usd"]["tts"] > 0
    assert quote["base_estimated_usd"] <= quote["reservation_upper_bound_usd"] < quote["worst_case_usd"]
    assert quote["worst_case_usd"] == pytest.approx(quote["reservation_upper_bound_usd"] * 3, abs=1e-4)
    assert quote["account_cap_usd"] == 286.0
    assert quote["effective_budget_usd"] == 5.0
    assert quote["within_budget_worst_case"] is True
    assert quote["can_start_live"] is True
    assert "预算充足" in quote["verdict_zh"]
    assert not (imported.manifest_path.parent / CHECKPOINT_FILE).exists()

    # 若设定单集预算 $0.50（低于基准价），报价明确阻断
    tight_quote = dry_run_quote_episode(layout, "ep-001", max_budget_usd=0.50)
    assert tight_quote["within_budget_base"] is False
    assert tight_quote["can_start_live"] is False
    assert "阻断" in tight_quote["verdict_zh"]

    # 未知模型组合严禁静默按 0 美元放行
    with pytest.raises(ValueError, match="未知的生图计价组合"):
        PricingProfile(image_model="unknown-image-model", image_size="1536x1024", image_quality="medium")


def test_budget_guard_hard_circuit_break_and_286_account_cap(layout, clean_openai_env, monkeypatch):
    import_bible_episode(layout, 1, bible_root=DEFAULT_BIBLE_ROOT)
    monkeypatch.setenv("OPENAI_API_KEY", "offline-test-token")
    monkeypatch.setattr(real_render.time, "sleep", lambda _s: None)

    # A. 账户 $286 硬顶验证：即使传入 $500，有效预算仍被锁在 $286.00
    capped = BudgetGuard(max_budget_usd=500.0)
    assert capped.effective_budget_usd == SEASON_ACCOUNT_CAP_USD == Decimal("286.00")

    # B. 前置硬熔断：第 1 集基准约 $0.90，限定 $0.50 时 0 次 API 调用即阻断
    preflight_calls = []

    def preflight_transport(request, timeout):
        preflight_calls.append(request.full_url)
        return _fake_image_response()

    with pytest.raises(BudgetExceededError, match="前置硬熔断"):
        render_real_episode(
            layout,
            NO_MEDIA_TOOLS,
            "ep-001",
            mode="live",
            max_budget_usd=0.50,
            skip_compose=True,
            transport=preflight_transport,
        )
    assert preflight_calls == []

    # C. 运行中预占扣减硬熔断：设定 $1.40（大于单次预占上界 ~$1.3539 放行，但第 2 镜连续 503 重试烧预算），
    # 触发天花板时立刻停机且绝不透支 1 美分！
    tools = MediaTools.detect(layout.root)
    call_log = []
    shot2_503_left = [2]

    def midrun_transport(request, timeout):
        endpoint = request.full_url.rsplit("/", 1)[-1]
        call_log.append(endpoint)
        if endpoint == "generations":
            # 第 2 张图连续抛两次 503（服务端状态保守计费），消耗额外重试预算
            if len([c for c in call_log if c == "generations"]) in (2, 3) and shot2_503_left[0] > 0:
                shot2_503_left[0] -= 1
                raise HTTPError(request.full_url, 503, "server busy", Message(), BytesIO(b"busy"))
            return _fake_image_response()
        return _fake_speech_response()

    manifest = layout.at(EPISODES, "ep-001", "episode.json", kind="file")
    store = CheckpointStore(manifest.parent, "ep-001")
    guard = BudgetGuard(max_budget_usd=1.40, max_retries_per_shot=2, checkpoint_store=store)

    with pytest.raises(BudgetExceededError, match="预算硬熔断"):
        render_real_episode(
            layout,
            tools,
            "ep-001",
            mode="live",
            budget_guard=guard,
            checkpoint_store=store,
            skip_compose=True,
            transport=midrun_transport,
        )
    assert guard.circuit_broken is True
    assert guard.committed_usd <= Decimal("1.40")
    assert guard.active_reserved_usd == Decimal("0")
    # 熔断后再试图预占也必须锁死拒绝
    with pytest.raises(BudgetExceededError, match="熔断保护已触发"):
        guard.reserve("shot-014", "image", Decimal("0.001"))

    # D. 模拟预占后进程强杀崩溃，重启从磁盘恢复时自动将未结清在途预占保守入账防透支
    crash_dir = layout.at(EPISODES, "ep-001")
    crash_store = CheckpointStore(crash_dir, "ep-001", filename="crash_checkpoint.json")
    crash_guard = BudgetGuard(max_budget_usd=1.00, checkpoint_store=crash_store)
    _dangling = crash_guard.reserve("shot-001", "image", Decimal("0.60"))
    # 未 commit/release 即重新加载
    reloaded_store = CheckpointStore(crash_dir, "ep-001", filename="crash_checkpoint.json")
    reloaded_guard = BudgetGuard(max_budget_usd=1.00, checkpoint_store=reloaded_store)
    assert reloaded_guard.committed_usd == Decimal("0.600000")
    assert reloaded_guard.remaining_usd == Decimal("0.400000")
    with pytest.raises(BudgetExceededError):
        reloaded_guard.reserve("shot-002", "image", Decimal("0.50"))


# ---------------------------------------------------------------------------
# 3. 单镜头无限重试必拦截测试（防死循环烧钱）
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("status_code", [429, 503])
def test_single_shot_infinite_retry_is_hard_blocked(layout, clean_openai_env, monkeypatch, status_code):
    import_bible_episode(layout, 1, bible_root=DEFAULT_BIBLE_ROOT)
    monkeypatch.setenv("OPENAI_API_KEY", "offline-test-token")
    monkeypatch.setattr(real_render.time, "sleep", lambda _s: None)

    attempts = []

    def always_fail_transport(request, timeout):
        attempts.append(request.full_url)
        raise HTTPError(request.full_url, status_code, "rate or server error", Message(), BytesIO(b"fail"))

    # 即使给足 $50 预算，单镜头 max_retries_per_shot=2 也必须在第 3 次尝试失败后硬锁拦死
    with pytest.raises(RetryLimitExceededError, match="单镜头硬锁上限"):
        render_real_episode(
            layout,
            NO_MEDIA_TOOLS,
            "ep-001",
            mode="live",
            shots=["shot-001"],
            max_budget_usd=50.0,
            max_retries_per_shot=2,
            skip_compose=True,
            transport=always_fail_transport,
        )
    # 1 次首试 + 2 次重试 = 严格 3 次，绝不死循环
    assert len(attempts) == 3

    # HTTP 429 释放了预占金额（未扣钱），但尝试计数未回退；HTTP 503 保守计费了 3 次（含提示词输入上界）
    store = CheckpointStore(layout.at(EPISODES, "ep-001"), "ep-001")
    if status_code == 429:
        assert store.committed_usd() == Decimal("0")
    else:
        assert store.committed_usd() >= Decimal("0.189000")


# ---------------------------------------------------------------------------
# 4. 模拟第 5 镜头崩溃后断点续跑：前 4 镜调用次数严格为 0，仅补跑剩余镜头
# ---------------------------------------------------------------------------

def test_crash_at_shot5_and_checkpoint_resume_skips_completed_shots(layout, clean_openai_env, monkeypatch):
    imported = import_bible_episode(layout, 1, bible_root=DEFAULT_BIBLE_ROOT)
    monkeypatch.setenv("OPENAI_API_KEY", "offline-test-token")
    monkeypatch.setattr(real_render.time, "sleep", lambda _s: None)
    tools = MediaTools.detect(layout.root)

    # 通过完整 image_prompt / spoken_text 精准定位每笔请求对应的唯一镜头
    shot_prompts = {
        shot["id"]: shot["image_prompt"]
        for shot in imported.document["shots"]
    }
    assert len(set(shot_prompts.values())) == 14
    shot_lines = {
        shot["id"]: shot["dialogue"]["spoken_text"]
        for shot in imported.document["shots"]
        if not shot["is_silent"]
    }
    assert len(set(shot_lines.values())) == 13

    def identify_shot(endpoint: str, payload: dict) -> str:
        if endpoint == "generations":
            prompt = payload["prompt"]
            for sid, full_prompt in shot_prompts.items():
                if full_prompt in prompt:
                    return sid
        else:
            text = payload["input"]
            for sid, line in shot_lines.items():
                if line == text:
                    return sid
        raise AssertionError(f"无法匹配镜头：{endpoint}")

    round1_calls: dict[str, list[str]] = {}

    def crashing_round1_transport(request, timeout):
        endpoint = request.full_url.rsplit("/", 1)[-1]
        payload = json.loads(request.data.decode("utf-8"))
        sid = identify_shot(endpoint, payload)
        round1_calls.setdefault(sid, []).append(endpoint)
        if sid == "shot-005" and endpoint == "generations":
            # 模拟第 5 镜突然崩溃（400 非重试致命错误），中断整集渲染
            raise HTTPError(request.full_url, 400, "simulated crash at shot 5", Message(), BytesIO(b"crash"))
        return _fake_image_response() if endpoint == "generations" else _fake_speech_response()

    with pytest.raises(ProviderError, match="HTTP 400"):
        render_real_episode(
            layout,
            tools,
            "ep-001",
            mode="live",
            max_budget_usd=5.0,
            max_retries_per_shot=2,
            skip_compose=True,
            transport=crashing_round1_transport,
        )

    # 第 1 轮完成了 shot-001 ~ shot-004，在第 5 镜停下
    assert set(round1_calls) == {"shot-001", "shot-002", "shot-003", "shot-004", "shot-005"}
    for completed_id in ("shot-001", "shot-002", "shot-003", "shot-004"):
        assert round1_calls[completed_id] == ["generations", "speech"]
    assert round1_calls["shot-005"] == ["generations"]

    # 崩溃后立刻拉一次 Dry-Run 报价单：前 4 镜已命中缓存，仅剩 10 张图 + 9 条配音（shot-007 静默）
    mid_quote = dry_run_quote_episode(layout, "ep-001", max_budget_usd=5.0)
    assert mid_quote["counts"]["cached_image_shots"] == 4
    assert mid_quote["counts"]["cached_tts_shots"] == 4
    assert mid_quote["counts"]["pending_image_shots"] == 10
    assert mid_quote["counts"]["pending_tts_shots"] == 9
    assert mid_quote["already_spent_usd"] > 0

    # 故意移除 real_render_state.json，验证仅依赖 budget_checkpoint.json 内容哈希 + 落盘文件 SHA-256 即可断点续跑
    (imported.manifest_path.parent / real_render.STATE_FILE).unlink()

    # 第 2 轮断点续跑（故障恢复）：前 4 镜必须 0 次 API 调用，仅补跑 shot-005 ~ shot-014
    round2_calls: dict[str, list[str]] = {}

    def resume_round2_transport(request, timeout):
        endpoint = request.full_url.rsplit("/", 1)[-1]
        payload = json.loads(request.data.decode("utf-8"))
        sid = identify_shot(endpoint, payload)
        round2_calls.setdefault(sid, []).append(endpoint)
        return _fake_image_response() if endpoint == "generations" else _fake_speech_response()

    _, resumed_report = render_real_episode(
        layout,
        tools,
        "ep-001",
        mode="live",
        max_budget_usd=5.0,
        max_retries_per_shot=2,
        skip_compose=True,
        transport=resume_round2_transport,
    )

    # 核心验收断言：已生成的 shot-001 ~ shot-004 调用次数严格为 0！
    for completed_id in ("shot-001", "shot-002", "shot-003", "shot-004"):
        assert round2_calls.get(completed_id, []) == []
    # shot-005 ~ shot-014 全部补齐，其中静默镜 shot-007 仅生图不调 TTS
    assert set(round2_calls) == {f"shot-{i:03d}" for i in range(5, 15)}
    assert round2_calls["shot-007"] == ["generations"]
    for voiced_id in (f"shot-{i:03d}" for i in range(5, 15) if i != 7):
        assert round2_calls[voiced_id] == ["generations", "speech"]
    assert resumed_report["checkpoint_summary"] == {"completed_images": 14, "completed_audios": 14}

    # 第 3 轮全量重跑：全部命中内容哈希断点，总调用次数严格为 0
    round3_calls = []
    render_real_episode(
        layout,
        tools,
        "ep-001",
        mode="live",
        max_budget_usd=5.0,
        skip_compose=True,
        transport=lambda req, _t: round3_calls.append(req.full_url) or _fake_image_response(),
    )
    assert round3_calls == []

    # 篡改第 2 镜磁盘图片后重跑：文件 SHA-256 失效，仅补跑 shot-002 图像（其余 13 镜与语音调用为 0）
    store = CheckpointStore(imported.manifest_path.parent, "ep-001")
    shot2_img = imported.manifest_path.parent / store.data["shots"]["shot-002"]["image"]["file_path"]
    shot2_img.write_bytes(b"corrupted-disk-image")
    tamper_calls: dict[str, list[str]] = {}

    def repair_transport(request, timeout):
        endpoint = request.full_url.rsplit("/", 1)[-1]
        payload = json.loads(request.data.decode("utf-8"))
        sid = identify_shot(endpoint, payload)
        tamper_calls.setdefault(sid, []).append(endpoint)
        return _fake_image_response()

    render_real_episode(
        layout,
        tools,
        "ep-001",
        mode="live",
        max_budget_usd=5.0,
        skip_compose=True,
        transport=repair_transport,
    )
    assert tamper_calls == {"shot-002": ["generations"]}


# ---------------------------------------------------------------------------
# 5. --dry-run-offline 一键全离线跑出第 1 集完整剪映草稿 & 审片台加载验证
# ---------------------------------------------------------------------------

def test_cli_dry_run_offline_exports_ep001_jianying_draft_and_review_server_loads(
    layout, clean_openai_env, monkeypatch, capsys,
):
    def forbidden_network(*_args, **_kwargs):
        pytest.fail("--dry-run-offline 严禁发起任何网络请求")

    monkeypatch.setattr(phase3, "DataLayout", lambda: layout)
    monkeypatch.setattr(OpenAIClient, "_transport", forbidden_network)

    # 先验证 import-bible 与 quote 两个 CLI 子命令
    assert phase3.main([
        "import-bible", "1", "--bible-root", str(DEFAULT_BIBLE_ROOT), "--episode-id", "ep-001-cli",
    ]) == 0
    import_out = json.loads(capsys.readouterr().out)
    assert import_out["episode_id"] == "ep-001-cli"
    assert import_out["shot_count"] == 14

    assert phase3.main([
        "quote", "ep-001-cli", "--max-budget-usd", "5.0",
    ]) == 0
    quote_out = json.loads(capsys.readouterr().out)
    assert quote_out["counts"]["total_shots"] == 14
    assert quote_out["can_start_live"] is True

    # 一键 --from-bible + --dry-run-offline 完整产出第 1 集 MP4 + SRT + 四轨剪映草稿
    rc = phase3.main([
        "render", "ep-001",
        "--from-bible", "1",
        "--bible-root", str(DEFAULT_BIBLE_ROOT),
        "--dry-run-offline",
        "--max-budget-usd", "5.0",
    ])
    assert rc == 0
    cli_result = json.loads(capsys.readouterr().out)
    export_dir = Path(cli_result["export"])
    report = cli_result["report"]

    assert report["dry_run_offline"] is True
    assert report["episode_id"] == "ep-001"
    assert report["episode_frames"] == 2160
    assert report["decoded_video_frames"] == 2160
    assert report["absolute_error_frames"] <= 1
    assert report["track_types"] == list(TRACK_TYPES)
    assert report["checkpoint_summary"] == {"completed_images": 14, "completed_audios": 14}
    assert report["dry_run_quote"]["counts"]["pending_image_shots"] == 14
    assert report["dry_run_quote"]["account_cap_usd"] == 286.0

    # 验证导出文件与剪映四轨草稿结构完整通过 verify_bundle & verify_content
    assert data_path(export_dir / FINAL_MP4, kind="file").stat().st_size > 0
    assert data_path(export_dir / FINAL_SRT, kind="file").read_text(encoding="utf-8").count(" --> ") == 14
    assert data_path(export_dir / REPORT, kind="file").is_file()

    draft_dir = export_dir / draft_name(report["run_id"])
    assert data_path(draft_dir, kind="dir").is_dir()
    draft_content = json.loads((draft_dir / CONTENT).read_text(encoding="utf-8"))
    assert draft_content["canvas_config"] == {"width": WIDTH, "height": HEIGHT, "ratio": "16:9"}
    assert draft_content["fps"] == float(FPS)
    assert draft_content["duration"] == 72_000_000
    assert [len(track["segments"]) for track in draft_content["tracks"]] == [14, 14, 1, 14]

    # 校验导出的四轨草稿与隔离离线工程标准化时间轴素材 100% 匹配
    staged_manifest = Path(report["staging_dir"]) / "episode.json"
    staged_episode = read_episode(staged_manifest)
    timeline_media = export_dir / "timeline_media"
    conformed_shots = []
    for shot in staged_episode.shots:
        conformed_video = timeline_media / f"{shot.id}.mp4"
        conformed_audio = timeline_media / f"{shot.id}.wav"
        conformed_shots.append(
            shot.__class__(
                shot.id,
                conformed_video if conformed_video.is_file() else shot.path,
                shot.frames,
                shot.dialogue.__class__(
                    shot.dialogue.character_id,
                    conformed_audio if conformed_audio.is_file() else shot.dialogue.path,
                    shot.dialogue.frames,
                    shot.dialogue.spoken_text,
                ),
                shot.subtitle,
                shot.active_version,
                shot.versions,
            )
        )
    conformed_episode = staged_episode.__class__(
        staged_episode.id, staged_episode.manifest_sha256, tuple(conformed_shots),
        staged_episode.bgm, staged_episode.schema_version,
    )
    assert verify_content(draft_content, conformed_episode) == 72_000_000
    assert verify_bundle(conformed_episode, draft_dir) == 72_000_000

    # 验证审片台 ReviewServer 可直接无错加载第 1 集工程、5 名角色、14 镜与最新剪映草稿
    server = ReviewServer(layout, "ep-001", port=0)
    try:
        snapshot = server.snapshot()
        assert snapshot["episode_id"] == "ep-001"
        assert snapshot["duration_frames"] == 2160
        assert snapshot["warning"] is None
        assert len(snapshot["characters"]) == 5
        assert all(char["locked_appearance_en"] for char in snapshot["characters"])
        assert len(snapshot["shots"]) == 14
        assert all(card["versions"]["v1"]["voice"] for card in snapshot["shots"])
        assert snapshot["exports"]
        assert snapshot["exports"][0]["run_id"] == report["run_id"]
        assert snapshot["exports"][0]["draft_path"] == str(draft_dir)
    finally:
        server.server_close()


# ---------------------------------------------------------------------------
# 6. 审查阻断项专项回归守卫测试（覆盖全部 9 条 Blocker）
# ---------------------------------------------------------------------------

def test_overwrite_import_verifies_ownership_and_preserves_reviewed_assets(layout):
    # 非圣经导入器创建的工程严禁被 overwrite 覆盖删除
    foreign_dir = layout.at(EPISODES, "foreign-ep")
    foreign_dir.mkdir(parents=True)
    foreign_manifest = foreign_dir / "episode.json"
    foreign_manifest.write_text(json_text({"schema_version": 2, "episode_id": "foreign-ep"}), encoding="utf-8")
    keep_file = foreign_dir / "precious.txt"
    keep_file.write_text("do-not-delete", encoding="utf-8")
    with pytest.raises(ValueError, match="拒绝覆盖非剧本圣经导入器创建"):
        import_bible_episode(layout, 1, bible_root=DEFAULT_BIBLE_ROOT, episode_identity="foreign-ep", overwrite=True)
    assert keep_file.is_file()

    # 已存在圣经工程且无审片/画面时，原子覆盖更新保留其他目录文件（如账本）
    imported = import_bible_episode(layout, 1, bible_root=DEFAULT_BIBLE_ROOT, episode_identity="ep-safe")
    marker = imported.manifest_path.parent / "keep_ledger_marker.json"
    marker.write_text("{}", encoding="utf-8")
    reimported = import_bible_episode(layout, 2, bible_root=DEFAULT_BIBLE_ROOT, episode_identity="ep-safe", overwrite=True)
    assert reimported.source_episode_id == "ep-002"
    assert marker.is_file()

    # 一旦写入审片记录或已生成画面，拒绝覆盖
    doc, _ = load_episode(reimported.manifest_path)
    doc["shots"][0]["review_status"] = "approved"
    doc["shots"][0]["versions"]["v1"]["review_status"] = "approved"
    reimported.manifest_path.write_text(json_text(doc), encoding="utf-8")
    with pytest.raises(ValueError, match="拒绝覆盖"):
        import_bible_episode(layout, 1, bible_root=DEFAULT_BIBLE_ROOT, episode_identity="ep-safe", overwrite=True)


def test_download_429_retries_get_only_and_never_drops_charged_image_post(layout, clean_openai_env, monkeypatch):
    import socket
    from src.ai_manga_studio.budget_guard import AccountLedger

    import_bible_episode(layout, 1, bible_root=DEFAULT_BIBLE_ROOT)
    monkeypatch.setenv("OPENAI_API_KEY", "offline-test-token")
    monkeypatch.setenv("OPENAI_ALLOWED_IMAGE_HOSTS", "cdn.example")
    monkeypatch.setattr(real_render.time, "sleep", lambda _s: None)
    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda *_args, **_kwargs: [(socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", ("8.8.8.8", 443))],
    )

    tools = MediaTools.detect(layout.root)
    post_count = 0
    get_count = 0
    with Image.new("RGB", (192, 128), "teal") as img, BytesIO() as buf:
        img.save(buf, format="PNG")
        png_bytes = buf.getvalue()

    def transport(request, timeout):
        nonlocal post_count, get_count
        if request.get_method() == "POST":
            if request.full_url.endswith("/images/generations"):
                post_count += 1
                return json.dumps({
                    "data": [{"url": "https://cdn.example/frame.png"}],
                    "usage": {"input_tokens": 500, "output_tokens": 1575},
                }).encode("utf-8")
            return _fake_speech_response()
        get_count += 1
        if get_count <= 2:
            raise HTTPError(request.full_url, 429, "cdn rate limited", Message(), BytesIO(b"limit"))
        return png_bytes

    _, report = render_real_episode(
        layout,
        tools,
        "ep-001",
        mode="live",
        shots=["shot-001"],
        max_budget_usd=5.0,
        skip_compose=True,
        transport=transport,
    )
    # 核心断言：生图 POST 严格仅发 1 次，GET 重试 3 次下载成功，且账本按 usage 精确结算非 0
    assert post_count == 1
    assert get_count == 3
    # 500 * $10/1M + 1575 * $40/1M = $0.005 + $0.063 = $0.068 图像费 + TTS 实测时长费
    assert report["budget_status"]["committed_usd"] >= 0.068
    acc_committed, acc_reserved = AccountLedger(layout).snapshot("api.openai.com")
    assert acc_committed >= Decimal("0.068") and acc_reserved == Decimal("0")


def test_account_286_cap_persists_across_episodes(layout):
    from src.ai_manga_studio.budget_guard import AccountLedger

    ledger = AccountLedger(layout)
    guard_ep1 = BudgetGuard(max_budget_usd=250.0, account_ledger=ledger, episode_id="ep-001")
    r1 = guard_ep1.reserve("shot-001", "image", Decimal("200.00"))
    guard_ep1.commit(r1)

    guard_ep2 = BudgetGuard(max_budget_usd=250.0, account_ledger=ledger, episode_id="ep-002")
    # 跨分集再申请 $100（合计 $300 > $286）必须被账户硬顶熔断拦下并锁死该实例
    with pytest.raises(BudgetExceededError, match="账户硬熔断"):
        guard_ep2.reserve("shot-001", "image", Decimal("100.00"))
    assert guard_ep2.circuit_broken is True
    # 账户剩余 $86，在新的合规会话内最多仅可再花 $86，再多 $0.01 仍被拦死
    guard_ep2_fit = BudgetGuard(max_budget_usd=86.0, account_ledger=ledger, episode_id="ep-002")
    r2 = guard_ep2_fit.reserve("shot-001", "image", Decimal("86.00"))
    guard_ep2_fit.commit(r2)
    committed, reserved = ledger.snapshot()
    assert committed == Decimal("286.000000") and reserved == Decimal("0")
    with pytest.raises(BudgetExceededError):
        guard_ep2_fit.reserve("shot-002", "image", Decimal("0.01"))


def test_live_cli_retry_zero_without_budget_and_regenerate_respect_guard(layout, clean_openai_env, monkeypatch):
    import_bible_episode(layout, 1, bible_root=DEFAULT_BIBLE_ROOT)
    monkeypatch.setenv("OPENAI_API_KEY", "offline-test-token")
    monkeypatch.setattr(real_render.time, "sleep", lambda _s: None)
    monkeypatch.setattr(phase3, "DataLayout", lambda: layout)

    calls = []

    def fail_503(self_or_req, request=None, timeout=None):
        req = request if request is not None else self_or_req
        calls.append(req.full_url)
        raise HTTPError(req.full_url, 503, "busy", Message(), BytesIO(b"busy"))

    monkeypatch.setattr(OpenAIClient, "_transport", fail_503)
    # 省略 --max-budget-usd 但传 --max-retries-per-shot 0 时，严格仅发 1 次请求即拦死
    rc = phase3.main(["render", "ep-001", "--live", "--max-retries-per-shot", "0", "--shots", "shot-001", "--skip-compose"])
    assert rc == 1
    assert len(calls) == 1

    # 审片台实弹返工入口 regenerate_single_shot 同样受预算硬熔断保护
    regen_calls = []
    with pytest.raises(BudgetExceededError, match="预算硬熔断"):
        real_render.regenerate_single_shot(
            layout,
            NO_MEDIA_TOOLS,
            "ep-001",
            "shot-001",
            mode="live",
            max_budget_usd=0.01,
            transport=lambda req, _t: regen_calls.append(req.full_url) or _fake_image_response(),
        )
    assert regen_calls == []


def test_dry_run_offline_never_overwrites_live_assets_or_checkpoints(layout, clean_openai_env, monkeypatch):
    imported = import_bible_episode(layout, 1, bible_root=DEFAULT_BIBLE_ROOT)
    monkeypatch.setenv("OPENAI_API_KEY", "offline-test-token")
    tools = MediaTools.detect(layout.root)

    # 先实弹生成第 1 镜（pending 状态）
    render_real_episode(
        layout,
        tools,
        "ep-001",
        mode="live",
        shots=["shot-001"],
        max_budget_usd=5.0,
        skip_compose=True,
        transport=lambda req, _t: _fake_image_response() if req.full_url.endswith("/images/generations") else _fake_speech_response(),
    )
    ep_dir = imported.manifest_path.parent
    manifest_before = imported.manifest_path.read_bytes()
    state_before = (ep_dir / real_render.STATE_FILE).read_bytes()
    ckpt_before = (ep_dir / CHECKPOINT_FILE).read_bytes()

    # 再执行 --dry-run-offline（不传 API Key 也完全隔离）
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    export_dir, report = render_real_episode(
        layout, tools, "ep-001", dry_run_offline=True, skip_compose=True,
    )
    assert export_dir is not None and report["dry_run_offline"] is True
    # 原分集工程、real_render_state.json 与 budget_checkpoint.json 字节级零改动！
    assert imported.manifest_path.read_bytes() == manifest_before
    assert (ep_dir / real_render.STATE_FILE).read_bytes() == state_before
    assert (ep_dir / CHECKPOINT_FILE).read_bytes() == ckpt_before

    # 再次实弹跑 shot-001：仍然 100% 命中原实弹缓存，0 次 API 调用
    monkeypatch.setenv("OPENAI_API_KEY", "offline-test-token")
    re_calls = []
    render_real_episode(
        layout,
        tools,
        "ep-001",
        mode="live",
        shots=["shot-001"],
        max_budget_usd=5.0,
        skip_compose=True,
        transport=lambda req, _t: re_calls.append(req.full_url) or _fake_image_response(),
    )
    assert re_calls == []


def test_cache_invalidates_when_quality_or_continuity_changes_and_quote_matches_render(layout, clean_openai_env, monkeypatch):
    imported = import_bible_episode(layout, 1, bible_root=DEFAULT_BIBLE_ROOT)
    monkeypatch.setenv("OPENAI_API_KEY", "offline-test-token")
    tools = MediaTools.detect(layout.root)

    # 1. 分集 render_parameters 指定 tts-1 时，quote 与实弹发出的 TTS model 必须一致
    doc, _ = load_episode(imported.manifest_path)
    doc["source"]["render_parameters"]["tts_primary_model"] = "tts-1"
    imported.manifest_path.write_text(json_text(doc), encoding="utf-8")
    quote = dry_run_quote_episode(layout, "ep-001", shots=["shot-001"])
    assert quote["pricing"]["tts_model"] == "tts-1"

    seen_payloads = []

    def tracking_transport(request, timeout):
        body = json.loads(request.data.decode("utf-8"))
        seen_payloads.append((request.full_url.rsplit("/", 1)[-1], body))
        return _fake_image_response() if request.full_url.endswith("/images/generations") else _fake_speech_response()

    render_real_episode(
        layout, tools, "ep-001", mode="live", shots=["shot-001"],
        max_budget_usd=5.0, image_quality="medium", skip_compose=True, transport=tracking_transport,
    )
    assert seen_payloads[0][1]["quality"] == "medium"
    assert seen_payloads[1][1]["model"] == "tts-1"

    # 2. 切换质量档位到 high：绝不能误复用旧 medium 缓存
    seen_payloads.clear()
    render_real_episode(
        layout, tools, "ep-001", mode="live", shots=["shot-001"],
        max_budget_usd=5.0, image_quality="high", skip_compose=True, transport=tracking_transport,
    )
    assert len(seen_payloads) == 1 and seen_payloads[0][0] == "generations" and seen_payloads[0][1]["quality"] == "high"

    # 3. 修改 continuity 描述：断点哈希同步变化，必须重新生图
    doc, _ = load_episode(imported.manifest_path)
    doc["shots"][0]["continuity"] = "修订后的连贯性描述：镜头左移"
    imported.manifest_path.write_text(json_text(doc), encoding="utf-8")
    seen_payloads.clear()
    render_real_episode(
        layout, tools, "ep-001", mode="live", shots=["shot-001"],
        max_budget_usd=5.0, image_quality="high", skip_compose=True, transport=tracking_transport,
    )
    assert len(seen_payloads) == 1 and seen_payloads[0][0] == "generations"

    # 4. 已通过审片的受保护镜头在报价中跳过计费，极低预算也允许零付费执行
    doc, _ = load_episode(imported.manifest_path)
    doc["shots"][0]["review_status"] = "approved"
    doc["shots"][0]["versions"]["v1"]["review_status"] = "approved"
    # 5. 同时验证旧分集 character_ids 为 null 时报价不会抛出 TypeError
    doc["shots"][1]["character_ids"] = None
    imported.manifest_path.write_text(json_text(doc), encoding="utf-8")
    approved_quote = dry_run_quote_episode(layout, "ep-001", shots=["shot-001"], max_budget_usd=0.001)
    assert approved_quote["counts"]["skipped_shots"] == 1
    assert approved_quote["base_estimated_usd"] == 0.0
    assert approved_quote["can_start_live"] is True
    null_char_quote = dry_run_quote_episode(layout, "ep-001", shots=["shot-002"], max_budget_usd=5.0)
    assert null_char_quote["counts"]["pending_image_shots"] == 1

    zero_cost_calls = []
    render_real_episode(
        layout, tools, "ep-001", mode="live", shots=["shot-001"],
        max_budget_usd=0.001, skip_compose=True,
        transport=lambda req, _t: zero_cost_calls.append(req.full_url) or _fake_image_response(),
    )
    assert zero_cost_calls == []
