import hashlib
import json
import math
import threading
from collections.abc import Callable, Iterable
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from pathlib import Path
from typing import TypeVar
from urllib.parse import urlsplit
from uuid import uuid4

from .episode import FPS, Episode, Shot, media_path
from .paths import QUEUE, DataLayout, atomic_write, data_lock, data_path, file_sha256, json_text


T = TypeVar("T")

CHECKPOINT_FILE = "budget_checkpoint.json"
ACCOUNT_LEDGER_FILE = "account_budget_ledger.json"
DEFAULT_ACCOUNT_SCOPE = "api.openai.com"
SEASON_ACCOUNT_CAP_USD = Decimal("286.00")
DEFAULT_USD_TO_CNY = Decimal("7.20")
DEFAULT_RETRY_BUFFER_RATIO = Decimal("1.15")
DEFAULT_MAX_RETRIES_PER_SHOT = 2
DEFAULT_MAX_TOTAL_CALLS_PER_RUN = 500
_QUANT_USD = Decimal("0.000001")
_QUANT_CNY = Decimal("0.0001")
_SPEECH_CHARS_PER_MINUTE = Decimal("240")
_TTS_CONSERVATIVE_CHARS_PER_MINUTE = Decimal("100")
_TTS_UPPER_BOUND_MULTIPLIER = Decimal("1.50")

# 与 manga-season1-bible/docs/season_cost.md 及 OpenAI 图像/语音档位保持一致的精确计价表
IMAGE_PRICING_USD: dict[tuple[str, str, str], Decimal] = {
    ("gpt-image-2.6-flare", "1024x1024", "low"): Decimal("0.011"),
    ("gpt-image-2.6-flare", "1024x1024", "medium"): Decimal("0.042"),
    ("gpt-image-2.6-flare", "1024x1024", "high"): Decimal("0.167"),
    ("gpt-image-2.6-flare", "1536x1024", "low"): Decimal("0.016"),
    ("gpt-image-2.6-flare", "1536x1024", "medium"): Decimal("0.063"),
    ("gpt-image-2.6-flare", "1536x1024", "high"): Decimal("0.250"),
    ("gpt-image-2.6-flare", "1024x1536", "low"): Decimal("0.016"),
    ("gpt-image-2.6-flare", "1024x1536", "medium"): Decimal("0.063"),
    ("gpt-image-2.6-flare", "1024x1536", "high"): Decimal("0.250"),
    ("gpt-image-1.5", "1024x1024", "low"): Decimal("0.011"),
    ("gpt-image-1.5", "1024x1024", "medium"): Decimal("0.042"),
    ("gpt-image-1.5", "1024x1024", "high"): Decimal("0.167"),
    ("gpt-image-1.5", "1536x1024", "low"): Decimal("0.016"),
    ("gpt-image-1.5", "1536x1024", "medium"): Decimal("0.063"),
    ("gpt-image-1.5", "1536x1024", "high"): Decimal("0.250"),
    ("gpt-image-1.5", "1024x1536", "low"): Decimal("0.016"),
    ("gpt-image-1.5", "1024x1536", "medium"): Decimal("0.063"),
    ("gpt-image-1.5", "1024x1536", "high"): Decimal("0.250"),
    ("gpt-image-1", "1024x1024", "low"): Decimal("0.011"),
    ("gpt-image-1", "1024x1024", "medium"): Decimal("0.042"),
    ("gpt-image-1", "1024x1024", "high"): Decimal("0.167"),
    ("gpt-image-1", "1536x1024", "low"): Decimal("0.016"),
    ("gpt-image-1", "1536x1024", "medium"): Decimal("0.063"),
    ("gpt-image-1", "1536x1024", "high"): Decimal("0.250"),
    ("gpt-image-1", "1024x1536", "low"): Decimal("0.016"),
    ("gpt-image-1", "1024x1536", "medium"): Decimal("0.063"),
    ("gpt-image-1", "1024x1536", "high"): Decimal("0.250"),
    ("gpt-image-1-mini", "1024x1024", "low"): Decimal("0.005"),
    ("gpt-image-1-mini", "1024x1024", "medium"): Decimal("0.011"),
    ("gpt-image-1-mini", "1024x1024", "high"): Decimal("0.036"),
    ("gpt-image-1-mini", "1536x1024", "low"): Decimal("0.006"),
    ("gpt-image-1-mini", "1536x1024", "medium"): Decimal("0.015"),
    ("gpt-image-1-mini", "1536x1024", "high"): Decimal("0.052"),
    ("gpt-image-1-mini", "1024x1536", "low"): Decimal("0.006"),
    ("gpt-image-1-mini", "1024x1536", "medium"): Decimal("0.015"),
    ("gpt-image-1-mini", "1024x1536", "high"): Decimal("0.052"),
    ("dall-e-3", "1024x1024", "standard"): Decimal("0.040"),
    ("dall-e-3", "1024x1024", "hd"): Decimal("0.080"),
    ("dall-e-3", "1792x1024", "standard"): Decimal("0.080"),
    ("dall-e-3", "1792x1024", "hd"): Decimal("0.120"),
    ("dall-e-3", "1024x1792", "standard"): Decimal("0.080"),
    ("dall-e-3", "1024x1792", "hd"): Decimal("0.120"),
}

# GPT Image 系列提示词输入 token 保守单价（美元 / 百万输入 token）及图像输出 token 参考单价
IMAGE_INPUT_USD_PER_MILLION_TOKENS: dict[str, Decimal] = {
    "gpt-image-2.6-flare": Decimal("10.00"),
    "gpt-image-1.5": Decimal("10.00"),
    "gpt-image-1": Decimal("10.00"),
    "gpt-image-1-mini": Decimal("2.50"),
    "dall-e-3": Decimal("0.00"),
}

IMAGE_OUTPUT_USD_PER_MILLION_TOKENS: dict[str, Decimal] = {
    "gpt-image-2.6-flare": Decimal("40.00"),
    "gpt-image-1.5": Decimal("40.00"),
    "gpt-image-1": Decimal("40.00"),
    "gpt-image-1-mini": Decimal("8.00"),
    "dall-e-3": Decimal("0.00"),
}

TTS_PRICING_USD: dict[str, tuple[Decimal, str]] = {
    "tts-1": (Decimal("15.00"), "million_chars"),
    "tts-1-hd": (Decimal("30.00"), "million_chars"),
    "gpt-4o-mini-tts": (Decimal("0.015"), "minute"),
    "CosyVoice2-0.5B": (Decimal("0.00"), "minute"),
    "local": (Decimal("0.00"), "minute"),
}


class BudgetGuardError(RuntimeError):
    """预算护栏与防死循环保护触发的阻断异常基类。"""


class BudgetExceededError(BudgetGuardError):
    """达到预算硬天花板时立刻触发的熔断异常（严禁继续发起付费调用）。"""

    def __init__(
        self,
        message: str,
        *,
        requested_usd: Decimal,
        committed_usd: Decimal,
        reserved_usd: Decimal,
        effective_budget_usd: Decimal,
        shot_id: str = "",
        kind: str = "",
    ):
        super().__init__(message)
        self.requested_usd = requested_usd
        self.committed_usd = committed_usd
        self.reserved_usd = reserved_usd
        self.effective_budget_usd = effective_budget_usd
        self.remaining_usd = max(Decimal("0"), effective_budget_usd - committed_usd - reserved_usd)
        self.shot_id = shot_id
        self.kind = kind


class RetryLimitExceededError(BudgetGuardError):
    """单镜头重试次数或全局调用次数达到硬锁上限时立刻拦截。"""

    def __init__(self, message: str, *, shot_id: str, kind: str, attempts: int, max_attempts: int):
        super().__init__(message)
        self.shot_id = shot_id
        self.kind = kind
        self.attempts = attempts
        self.max_attempts = max_attempts


def _to_decimal(value: Decimal | int | float | str, field: str, *, allow_zero: bool = True) -> Decimal:
    if isinstance(value, bool):
        raise ValueError(f"{field} 不能是布尔值。")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{field} 必须是有限数值。")
    try:
        dec = value if isinstance(value, Decimal) else Decimal(str(value))
    except InvalidOperation as error:
        raise ValueError(f"{field} 必须是合法数值。") from error
    if not dec.is_finite():
        raise ValueError(f"{field} 必须是有限数值。")
    if allow_zero and dec < 0:
        raise ValueError(f"{field} 不能小于 0。")
    if not allow_zero and dec <= 0:
        raise ValueError(f"{field} 必须大于 0。")
    return dec


def _q_usd(value: Decimal) -> Decimal:
    return value.quantize(_QUANT_USD, rounding=ROUND_HALF_UP)


def _q_cny(value: Decimal) -> Decimal:
    return value.quantize(_QUANT_CNY, rounding=ROUND_HALF_UP)


def _utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def account_scope_for_base_url(base_url: str) -> str:
    """将 API 根地址归一化为无密钥的计费账户作用域标识。"""
    parsed = urlsplit(base_url.strip())
    if not parsed.hostname:
        return DEFAULT_ACCOUNT_SCOPE
    host = parsed.hostname.lower()
    if parsed.port and parsed.port not in (80, 443):
        return f"{host}:{parsed.port}"
    return host


def _string(mapping: dict, key: str, default: str = "") -> str:
    value = mapping.get(key)
    return value if isinstance(value, str) and value.strip() else default


def normalize_character_ids(spec: dict, shot: Shot) -> list[str]:
    """安全归一化镜头出场角色 ID 列表，兼容旧分集 character_ids 缺失或为 null。"""
    raw = spec.get("character_ids")
    if isinstance(raw, list):
        return [item for item in raw if isinstance(item, str) and item.strip()]
    return [shot.dialogue.character_id]


def is_shot_protected(spec: dict, shot: Shot) -> bool:
    """与 real_render._protected 保持完全一致的保护镜头判定。"""
    versions = spec.get("versions")
    entry = versions.get(shot.active_version, {}) if isinstance(versions, dict) else {}
    if not isinstance(entry, dict):
        entry = {}
    return shot.version.review_status != "pending" or shot.version.video_path is not None or "asset_tasks" in entry


def compose_shot_image_prompt(
    document: dict,
    spec: dict,
    shot: Shot,
    *,
    prompt_override: str = "",
    note: str = "",
) -> str:
    """构造与实际发送给图像 API 完全一致的完整提示词。"""
    prompt = prompt_override or _string(spec, "image_prompt")
    identities = normalize_character_ids(spec, shot)
    appearance: list[str] = []
    for character in document.get("characters", ()):
        if not isinstance(character, dict) or character.get("id") not in identities:
            continue
        lock = _string(character, "locked_appearance_en")
        tokens = character.get("locked_appearance_tokens_en")
        if isinstance(tokens, list):
            lock = ", ".join(filter(None, (lock, *(token for token in tokens if isinstance(token, str)))))
        if lock:
            appearance.append(f"{character.get('name', character['id'])}: {lock}")
    parts = [prompt or _string(spec, "visual", shot.subtitle.text)]
    for key in ("scene", "continuity", "shot_size", "lighting"):
        if value := _string(spec, key):
            parts.append(value)
    if appearance:
        parts.append("Character appearance: " + "; ".join(appearance))
    if note:
        parts.append("Review direction: " + note)
    parts.append("Compose for a 16:9 center crop.")
    return "\n".join(parts)


def compute_asset_input_hash(
    *,
    kind: str,
    mode: str,
    shot_id: str,
    prompt_or_text: str,
    model: str,
    params: dict[str, object] | None = None,
) -> str:
    """对完整请求 prompt/对白 + 模型 + 分辨率/质量/音色/本地处理参数计算唯一确定性 SHA-256。"""
    if kind not in ("image", "audio", "video"):
        raise ValueError(f"不支持的资产类型：{kind!r}。")
    payload = {
        "schema_version": 2,
        "kind": kind,
        "mode": mode,
        "shot_id": shot_id,
        "model": model,
        "prompt_or_text": prompt_or_text,
        "params": params or {},
    }
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True)
class PricingProfile:
    image_model: str = "gpt-image-2.6-flare"
    image_size: str = "1536x1024"
    image_quality: str = "medium"
    tts_model: str = "gpt-4o-mini-tts"
    muse_usd_per_second: Decimal = Decimal("0.00")
    usd_to_cny: Decimal = DEFAULT_USD_TO_CNY
    retry_buffer_ratio: Decimal = DEFAULT_RETRY_BUFFER_RATIO
    max_retries_per_shot: int = DEFAULT_MAX_RETRIES_PER_SHOT

    def __post_init__(self):
        object.__setattr__(self, "muse_usd_per_second", _to_decimal(self.muse_usd_per_second, "muse_usd_per_second"))
        object.__setattr__(self, "usd_to_cny", _to_decimal(self.usd_to_cny, "usd_to_cny", allow_zero=False))
        buffer_ratio = _to_decimal(self.retry_buffer_ratio, "retry_buffer_ratio", allow_zero=False)
        if buffer_ratio < Decimal("1"):
            raise ValueError("retry_buffer_ratio 必须大于或等于 1.0。")
        object.__setattr__(self, "retry_buffer_ratio", buffer_ratio)
        if type(self.max_retries_per_shot) is not int or not 0 <= self.max_retries_per_shot <= 10:
            raise ValueError("max_retries_per_shot 必须是 0 至 10 之间的整数。")
        # 构造时即验证模型与档位可确定计价上界，未知模型拒绝受硬预算保护的实弹请求
        self.image_unit_usd()
        self.tts_unit_usd(1, FPS)

    @property
    def max_attempts_per_shot(self) -> int:
        return 1 + self.max_retries_per_shot

    def image_unit_usd(self) -> Decimal:
        key = (self.image_model, self.image_size, self.image_quality)
        if key not in IMAGE_PRICING_USD:
            raise ValueError(
                f"未知的生图计价组合：model={self.image_model}, size={self.image_size}, quality={self.image_quality}。"
                "为防预算失控，未登记单价组合禁止受硬预算保护的实弹计费。"
            )
        return IMAGE_PRICING_USD[key]

    def image_prompt_token_upper_bound_usd(self, prompt: str) -> Decimal:
        """按保守字节/字符数估算 GPT Image 提示词输入 token 费用上界（每字节至多 1 token）。"""
        rate = IMAGE_INPUT_USD_PER_MILLION_TOKENS.get(self.image_model, Decimal("0.00"))
        if rate == 0 or not prompt:
            return Decimal("0")
        # UTF-8 字节数（中文 3 字节/字、ASCII 1 字节/字符）作为输入 token 保守上界
        token_upper = Decimal(max(len(prompt.encode("utf-8")), 1))
        return _q_usd(rate * token_upper / Decimal("1000000"))

    def image_reservation_upper_bound_usd(self, prompt: str = "") -> Decimal:
        """生图调用前预占的保守上界 = 图像输出档位单价 + 提示词输入 token 保守上界。"""
        return _q_usd(self.image_unit_usd() + self.image_prompt_token_upper_bound_usd(prompt))

    def image_actual_cost_from_usage(self, usage: dict | None, *, prompt: str = "") -> Decimal:
        """按服务端返回的 usage 字段精确结算；若响应无 usage，则按保守上界结算绝不低估。"""
        base_unit = self.image_unit_usd()
        if not isinstance(usage, dict):
            return self.image_reservation_upper_bound_usd(prompt)
        in_rate = IMAGE_INPUT_USD_PER_MILLION_TOKENS.get(self.image_model, Decimal("0.00"))
        out_rate = IMAGE_OUTPUT_USD_PER_MILLION_TOKENS.get(self.image_model, Decimal("0.00"))
        input_tokens = usage.get("input_tokens")
        output_tokens = usage.get("output_tokens")
        if type(input_tokens) is int and input_tokens >= 0:
            input_cost = in_rate * Decimal(input_tokens) / Decimal("1000000")
            if type(output_tokens) is int and output_tokens > 0 and out_rate > 0:
                output_cost = out_rate * Decimal(output_tokens) / Decimal("1000000")
                return _q_usd(input_cost + output_cost)
            return _q_usd(base_unit + input_cost)
        return self.image_reservation_upper_bound_usd(prompt)

    def tts_unit_usd(self, spoken_chars: int, speech_frames: int = 0) -> Decimal:
        if type(spoken_chars) is not int or spoken_chars < 0:
            raise ValueError("spoken_chars 必须是非负整数。")
        if type(speech_frames) is not int or speech_frames < 0:
            raise ValueError("speech_frames 必须是非负整数。")
        if spoken_chars == 0:
            return Decimal("0")
        if self.tts_model not in TTS_PRICING_USD:
            raise ValueError(f"未知的 TTS 计价模型：{self.tts_model}。为防预算失控，禁止未登记模型实弹计费。")
        rate, unit = TTS_PRICING_USD[self.tts_model]
        if rate == 0:
            return Decimal("0")
        if unit == "million_chars":
            return _q_usd(rate * Decimal(spoken_chars) / Decimal("1000000"))
        minutes_by_frames = Decimal(speech_frames) / Decimal(FPS * 60)
        minutes_by_chars = Decimal(spoken_chars) / _SPEECH_CHARS_PER_MINUTE
        return _q_usd(rate * max(minutes_by_frames, minutes_by_chars))

    def tts_reservation_upper_bound_usd(self, spoken_chars: int, speech_frames: int = 0) -> Decimal:
        """TTS 调用前预占的保守上界：按字符计费取精确值，按分钟计费按慢速朗读+1.5x 安全余量上界预占。"""
        base = self.tts_unit_usd(spoken_chars, speech_frames)
        if base == 0:
            return Decimal("0")
        rate, unit = TTS_PRICING_USD[self.tts_model]
        if unit == "million_chars":
            return base
        minutes_by_frames = Decimal(speech_frames) / Decimal(FPS * 60)
        minutes_conservative_chars = Decimal(spoken_chars) / _TTS_CONSERVATIVE_CHARS_PER_MINUTE
        upper_minutes = max(minutes_by_frames, minutes_conservative_chars) * _TTS_UPPER_BOUND_MULTIPLIER
        return _q_usd(rate * upper_minutes)

    def tts_actual_cost_from_seconds(self, actual_seconds: Decimal | float, *, spoken_chars: int) -> Decimal:
        """按解码实测的真实配音时长（或固定字符数）精确结算。"""
        if spoken_chars == 0:
            return Decimal("0")
        rate, unit = TTS_PRICING_USD[self.tts_model]
        if rate == 0:
            return Decimal("0")
        if unit == "million_chars":
            return _q_usd(rate * Decimal(spoken_chars) / Decimal("1000000"))
        seconds = _to_decimal(actual_seconds, "actual_seconds")
        return _q_usd(rate * seconds / Decimal("60"))

    def video_unit_usd(self, muse_seconds: int) -> Decimal:
        if type(muse_seconds) is not int or muse_seconds < 0:
            raise ValueError("muse_seconds 必须是非负整数。")
        return _q_usd(self.muse_usd_per_second * Decimal(muse_seconds))


def _default_checkpoint_document(episode_id: str) -> dict:
    return {
        "schema_version": 1,
        "episode_id": episode_id,
        "budget": {
            "committed_usd": "0.000000",
            "active_reserved_usd": "0.000000",
            "circuit_broken": False,
            "circuit_break_reason": "",
            "attempts": {},
            "ledger": [],
        },
        "shots": {},
    }


class AccountLedger:
    """跨分集、跨进程共享的计费账户硬上限账本（基于 data_lock 互斥校验、预占和结算）。"""

    def __init__(self, layout: DataLayout, *, filename: str = ACCOUNT_LEDGER_FILE):
        self.layout = layout
        queue_dir = layout.at(QUEUE)
        queue_dir.mkdir(parents=True, exist_ok=True)
        self.path = layout.at(QUEUE, filename)
        self.lock_path = self.path.with_suffix(".lock")

    def _read_unlocked(self) -> dict:
        if not self.path.exists():
            return {"schema_version": 1, "accounts": {}}
        try:
            loaded = json.loads(data_path(self.path, kind="file").read_bytes().decode("utf-8"))
        except (OSError, UnicodeDecodeError, ValueError) as error:
            raise ValueError(f"{self.path.name} 账户账本损坏：{error}") from error
        if not isinstance(loaded, dict) or loaded.get("schema_version") != 1 or not isinstance(loaded.get("accounts"), dict):
            raise ValueError(f"{self.path.name} 账户账本格式无效。")
        return loaded

    def _write_unlocked(self, document: dict) -> None:
        atomic_write(self.path, json_text(document).encode("utf-8"))

    def _account_bucket(self, document: dict, scope: str) -> dict:
        bucket = document["accounts"].setdefault(scope, {
            "committed_usd": "0.000000",
            "active_reservations": {},
            "episodes": {},
            "ledger": [],
        })
        bucket.setdefault("committed_usd", "0.000000")
        bucket.setdefault("active_reservations", {})
        bucket.setdefault("episodes", {})
        bucket.setdefault("ledger", [])
        return bucket

    def _active_reserved(self, bucket: dict) -> Decimal:
        total = Decimal("0")
        for entry in bucket.get("active_reservations", {}).values():
            if isinstance(entry, dict) and "amount_usd" in entry:
                total += _to_decimal(entry["amount_usd"], "amount_usd")
        return _q_usd(total)

    def snapshot(self, account_scope: str = DEFAULT_ACCOUNT_SCOPE) -> tuple[Decimal, Decimal]:
        """只读获取账户当前 (已结算美元, 在途预占美元)，不存在时不创建文件。"""
        if not self.path.exists():
            return Decimal("0"), Decimal("0")
        with data_lock(self.lock_path):
            document = self._read_unlocked()
            bucket = document["accounts"].get(account_scope)
            if not isinstance(bucket, dict):
                return Decimal("0"), Decimal("0")
            committed = _q_usd(_to_decimal(bucket.get("committed_usd", "0"), "committed_usd"))
            reserved = self._active_reserved(bucket)
            return committed, reserved

    def reserve(
        self,
        account_scope: str,
        *,
        episode_id: str,
        reservation_id: str,
        shot_id: str,
        kind: str,
        amount_usd: Decimal,
        account_cap_usd: Decimal,
    ) -> None:
        amount = _q_usd(_to_decimal(amount_usd, "amount_usd"))
        cap = _q_usd(_to_decimal(account_cap_usd, "account_cap_usd", allow_zero=False))
        with data_lock(self.lock_path):
            document = self._read_unlocked()
            bucket = self._account_bucket(document, account_scope)
            committed = _q_usd(_to_decimal(bucket["committed_usd"], "committed_usd"))
            reserved = self._active_reserved(bucket)
            projected = _q_usd(committed + reserved + amount)
            if projected > cap:
                remaining = max(Decimal("0"), cap - committed - reserved)
                bucket["ledger"].append({
                    "at": _utc_now(),
                    "event": "account_circuit_break",
                    "episode_id": episode_id,
                    "shot_id": shot_id,
                    "kind": kind,
                    "requested_usd": str(amount),
                    "account_committed_usd": str(committed),
                    "account_reserved_usd": str(reserved),
                    "account_cap_usd": str(cap),
                })
                bucket["ledger"] = bucket["ledger"][-1000:]
                self._write_unlocked(document)
                raise BudgetExceededError(
                    f"账户硬熔断：账户 {account_scope} 跨分集累计支出将达 ${projected:.4f}，"
                    f"超出账户硬天花板 ${cap:.4f}（当前账户剩余 ${remaining:.4f}），已立刻停机绝不透支。",
                    requested_usd=amount,
                    committed_usd=committed,
                    reserved_usd=reserved,
                    effective_budget_usd=cap,
                    shot_id=shot_id,
                    kind=kind,
                )
            bucket["active_reservations"][reservation_id] = {
                "episode_id": episode_id,
                "shot_id": shot_id,
                "kind": kind,
                "amount_usd": str(amount),
                "at": _utc_now(),
            }
            bucket["ledger"].append({
                "at": _utc_now(),
                "event": "reserved",
                "reservation_id": reservation_id,
                "episode_id": episode_id,
                "shot_id": shot_id,
                "kind": kind,
                "amount_usd": str(amount),
            })
            bucket["ledger"] = bucket["ledger"][-1000:]
            self._write_unlocked(document)

    def commit(
        self,
        account_scope: str,
        *,
        episode_id: str,
        reservation_id: str,
        actual_usd: Decimal,
        status: str = "committed",
        note: str = "",
    ) -> Decimal:
        charged = _q_usd(_to_decimal(actual_usd, "actual_usd"))
        with data_lock(self.lock_path):
            document = self._read_unlocked()
            bucket = self._account_bucket(document, account_scope)
            active = bucket["active_reservations"].pop(reservation_id, None)
            if active is None:
                raise ValueError(f"账户账本中找不到待结算预占：{reservation_id}。")
            committed = _q_usd(_to_decimal(bucket["committed_usd"], "committed_usd") + charged)
            bucket["committed_usd"] = str(committed)
            if episode_id:
                ep_bucket = bucket["episodes"].setdefault(episode_id, {"committed_usd": "0.000000"})
                ep_total = _q_usd(_to_decimal(ep_bucket.get("committed_usd", "0"), "episode_committed_usd") + charged)
                ep_bucket["committed_usd"] = str(ep_total)
                ep_bucket["updated_at"] = _utc_now()
            bucket["ledger"].append({
                "at": _utc_now(),
                "event": status,
                "reservation_id": reservation_id,
                "episode_id": episode_id,
                "shot_id": active.get("shot_id", ""),
                "kind": active.get("kind", ""),
                "reserved_usd": active.get("amount_usd", "0"),
                "actual_usd": str(charged),
                "note": note[:200],
            })
            bucket["ledger"] = bucket["ledger"][-1000:]
            self._write_unlocked(document)
            return charged

    def release(
        self,
        account_scope: str,
        *,
        episode_id: str,
        reservation_id: str,
        reason: str = "",
    ) -> None:
        with data_lock(self.lock_path):
            document = self._read_unlocked()
            bucket = self._account_bucket(document, account_scope)
            active = bucket["active_reservations"].pop(reservation_id, None)
            if active is None:
                raise ValueError(f"账户账本中找不到待释放预占：{reservation_id}。")
            bucket["ledger"].append({
                "at": _utc_now(),
                "event": "released",
                "reservation_id": reservation_id,
                "episode_id": episode_id,
                "shot_id": active.get("shot_id", ""),
                "kind": active.get("kind", ""),
                "amount_usd": active.get("amount_usd", "0"),
                "reason": reason[:200],
            })
            bucket["ledger"] = bucket["ledger"][-1000:]
            self._write_unlocked(document)


class CheckpointStore:
    """基于输入内容 SHA-256 + 磁盘文件校验的内容寻址断点续跑存储。"""

    def __init__(self, directory: Path, episode_id: str, *, filename: str = CHECKPOINT_FILE):
        self.directory = data_path(directory, kind="dir")
        self.episode_id = episode_id
        self.path = data_path(self.directory / filename)
        self._lock = threading.RLock()
        self.data = self._load()

    def _load(self) -> dict:
        if not self.path.exists():
            return _default_checkpoint_document(self.episode_id)
        try:
            loaded = json.loads(data_path(self.path, kind="file").read_bytes().decode("utf-8"))
        except (OSError, UnicodeDecodeError, ValueError) as error:
            raise ValueError(f"{self.path.name} 读取失败：{error}") from error
        if (
            not isinstance(loaded, dict)
            or loaded.get("schema_version") != 1
            or not isinstance(loaded.get("shots"), dict)
            or not isinstance(loaded.get("budget"), dict)
        ):
            raise ValueError(f"{self.path.name} 格式无效。")
        budget = loaded["budget"]
        budget.setdefault("committed_usd", "0.000000")
        budget.setdefault("active_reserved_usd", "0.000000")
        budget.setdefault("circuit_broken", False)
        budget.setdefault("circuit_break_reason", "")
        budget.setdefault("attempts", {})
        budget.setdefault("ledger", [])
        return loaded

    def save(self) -> None:
        with self._lock:
            atomic_write(self.path, json_text(self.data).encode("utf-8"))

    def get_valid_record(self, shot_id: str, kind: str, expected_input_hash: str) -> dict | None:
        """仅当状态为 completed、输入哈希精确一致且磁盘文件 SHA-256 校验通过时返回命中记录。"""
        suffixes = (".png", ".jpg", ".jpeg", ".webp") if kind == "image" else ((".wav",) if kind == "audio" else (".mp4",))
        with self._lock:
            entry = self.data.get("shots", {}).get(shot_id, {}).get(kind)
            if not isinstance(entry, dict) or entry.get("status") != "completed":
                return None
            if entry.get("input_hash") != expected_input_hash:
                return None
            rel = entry.get("file_path")
            expected_sha = entry.get("file_sha256")
            if not isinstance(rel, str) or not isinstance(expected_sha, str) or len(expected_sha) != 64:
                return None
            try:
                resolved = media_path(self.directory, rel, *suffixes)
                if not resolved.is_file():
                    return None
                if resolved.stat().st_size <= 0:
                    return None
                if file_sha256(resolved) != expected_sha:
                    return None
            except (OSError, ValueError):
                return None
            return {**entry, "resolved_path": resolved}

    def record_completed(
        self,
        shot_id: str,
        kind: str,
        *,
        input_hash: str,
        file_path: Path,
        cost_usd: Decimal | float | str = Decimal("0"),
        mode: str = "live",
        metadata: dict[str, object] | None = None,
    ) -> dict:
        checked = data_path(file_path, kind="file")
        size = checked.stat().st_size
        if size <= 0:
            raise ValueError(f"断点落盘文件为空，拒绝标记完成：{checked}")
        rel = checked.relative_to(self.directory).as_posix()
        digest = file_sha256(checked)
        cost = _q_usd(_to_decimal(cost_usd, "cost_usd"))
        record = {
            "status": "completed",
            "mode": mode,
            "input_hash": input_hash,
            "file_path": rel,
            "file_sha256": digest,
            "file_size": size,
            "cost_usd": str(cost),
            "completed_at": _utc_now(),
        }
        if metadata:
            record["metadata"] = metadata
        with self._lock:
            self.data.setdefault("shots", {}).setdefault(shot_id, {})[kind] = record
            self.save()
        return dict(record)

    def record_failed(
        self,
        shot_id: str,
        kind: str,
        *,
        input_hash: str,
        error: str,
        mode: str = "live",
    ) -> dict:
        record = {
            "status": "failed",
            "mode": mode,
            "input_hash": input_hash,
            "error": error[:500],
            "updated_at": _utc_now(),
        }
        with self._lock:
            shot_bucket = self.data.setdefault("shots", {}).setdefault(shot_id, {})
            existing = shot_bucket.get(kind)
            if isinstance(existing, dict) and existing.get("status") == "completed" and existing.get("input_hash") == input_hash:
                return dict(existing)
            shot_bucket[kind] = record
            self.save()
        return dict(record)

    def committed_usd(self) -> Decimal:
        with self._lock:
            return _to_decimal(self.data["budget"].get("committed_usd", "0"), "committed_usd")

    def completed_counts(self) -> dict[str, int]:
        images = audios = 0
        with self._lock:
            for kinds in self.data.get("shots", {}).values():
                if not isinstance(kinds, dict):
                    continue
                if isinstance(kinds.get("image"), dict) and kinds["image"].get("status") == "completed":
                    images += 1
                if isinstance(kinds.get("audio"), dict) and kinds["audio"].get("status") == "completed":
                    audios += 1
        return {"completed_images": images, "completed_audios": audios}


@dataclass(frozen=True)
class BudgetReservation:
    reservation_id: str
    shot_id: str
    kind: str
    amount_usd: Decimal
    attempt: int
    input_hash: str
    created_at: str


class BudgetGuard:
    """预占扣减（reserve-before-call）双天花板（单集 + 跨分集账户 $286）硬熔断护栏 + 单镜头重试硬锁。"""

    def __init__(
        self,
        max_budget_usd: Decimal | int | float | str,
        *,
        account_cap_usd: Decimal | int | float | str = SEASON_ACCOUNT_CAP_USD,
        max_retries_per_shot: int = DEFAULT_MAX_RETRIES_PER_SHOT,
        max_total_calls: int = DEFAULT_MAX_TOTAL_CALLS_PER_RUN,
        checkpoint_store: CheckpointStore | None = None,
        account_ledger: AccountLedger | None = None,
        account_scope: str = DEFAULT_ACCOUNT_SCOPE,
        episode_id: str = "",
        restore_spent_from_store: bool = True,
    ):
        self.max_budget_usd = _q_usd(_to_decimal(max_budget_usd, "max_budget_usd", allow_zero=False))
        self.account_cap_usd = _q_usd(_to_decimal(account_cap_usd, "account_cap_usd", allow_zero=False))
        self.effective_budget_usd = min(self.max_budget_usd, self.account_cap_usd)
        if type(max_retries_per_shot) is not int or not 0 <= max_retries_per_shot <= 10:
            raise ValueError("max_retries_per_shot 必须是 0 至 10 之间的整数。")
        if type(max_total_calls) is not int or max_total_calls <= 0:
            raise ValueError("max_total_calls 必须是正整数。")
        self.max_retries_per_shot = max_retries_per_shot
        self.max_attempts_per_shot = 1 + max_retries_per_shot
        self.max_total_calls = max_total_calls
        self.checkpoint_store = checkpoint_store
        self.account_ledger = account_ledger
        self.account_scope = account_scope
        self.episode_id = episode_id or (checkpoint_store.episode_id if checkpoint_store is not None else "")

        self._lock = threading.RLock()
        self._active_reservations: dict[str, BudgetReservation] = {}
        self._attempts: dict[tuple[str, str], int] = {}
        self._total_calls = 0
        self._committed_usd = Decimal("0")
        self._circuit_broken = False
        self._circuit_break_reason = ""
        self._ledger: list[dict[str, object]] = []

        if checkpoint_store is not None and restore_spent_from_store:
            saved_budget = checkpoint_store.data.get("budget", {})
            committed = _to_decimal(saved_budget.get("committed_usd", "0"), "committed_usd")
            dangling_reserved = _to_decimal(saved_budget.get("active_reserved_usd", "0"), "active_reserved_usd")
            if isinstance(saved_budget.get("ledger"), list):
                self._ledger = list(saved_budget["ledger"])
            if dangling_reserved > 0:
                committed += dangling_reserved
                self._append_ledger(
                    "recovered_dangling_reserve",
                    amount_usd=str(_q_usd(dangling_reserved)),
                    note="上次中断存在未结清预占，已保守并入已消耗预算防透支。",
                )
            self._committed_usd = _q_usd(committed)
            if dangling_reserved > 0:
                self._sync_store()
            if self._committed_usd >= self.effective_budget_usd:
                self._circuit_broken = True
                self._circuit_break_reason = (
                    f"历史累计花销 ${self._committed_usd:.4f} 已达到本次预算上限 ${self.effective_budget_usd:.4f}。"
                )

    @property
    def committed_usd(self) -> Decimal:
        with self._lock:
            return self._committed_usd

    @property
    def active_reserved_usd(self) -> Decimal:
        with self._lock:
            return sum((item.amount_usd for item in self._active_reservations.values()), Decimal("0"))

    @property
    def account_spent_usd(self) -> Decimal:
        if self.account_ledger is None:
            return self.committed_usd
        committed, reserved = self.account_ledger.snapshot(self.account_scope)
        return _q_usd(committed + reserved)

    @property
    def remaining_usd(self) -> Decimal:
        with self._lock:
            episode_rem = max(Decimal("0"), self.effective_budget_usd - self._committed_usd - self.active_reserved_usd)
            if self.account_ledger is None:
                return episode_rem
            acc_committed, acc_reserved = self.account_ledger.snapshot(self.account_scope)
            acc_rem = max(Decimal("0"), self.account_cap_usd - acc_committed - acc_reserved)
            return min(episode_rem, acc_rem)

    @property
    def circuit_broken(self) -> bool:
        with self._lock:
            return self._circuit_broken

    def attempts_for(self, shot_id: str, kind: str) -> int:
        with self._lock:
            return self._attempts.get((shot_id, kind), 0)

    def _sync_store(self) -> None:
        if self.checkpoint_store is None:
            return
        budget = self.checkpoint_store.data.setdefault("budget", {})
        budget["max_budget_usd"] = str(self.max_budget_usd)
        budget["account_cap_usd"] = str(self.account_cap_usd)
        budget["effective_budget_usd"] = str(self.effective_budget_usd)
        budget["committed_usd"] = str(_q_usd(self._committed_usd))
        budget["active_reserved_usd"] = str(_q_usd(self.active_reserved_usd))
        budget["circuit_broken"] = self._circuit_broken
        budget["circuit_break_reason"] = self._circuit_break_reason
        budget["attempts"] = {f"{shot}:{kind}": count for (shot, kind), count in sorted(self._attempts.items())}
        budget["ledger"] = self._ledger[-500:]
        self.checkpoint_store.save()

    def _append_ledger(self, event: str, **fields: object) -> None:
        self._ledger.append({"at": _utc_now(), "event": event, **fields})

    def reserve(
        self,
        shot_id: str,
        kind: str,
        estimated_usd: Decimal | int | float | str,
        *,
        input_hash: str = "",
    ) -> BudgetReservation:
        """在发起付费调用前同时校验并预占单集预算与跨分集账户 $286 硬上限，超限立刻熔断。"""
        amount = _q_usd(_to_decimal(estimated_usd, "estimated_usd"))
        with self._lock:
            if self._circuit_broken:
                raise BudgetExceededError(
                    f"预算熔断保护已触发，拒绝镜头 {shot_id} ({kind}) 的新请求：{self._circuit_break_reason}",
                    requested_usd=amount,
                    committed_usd=self._committed_usd,
                    reserved_usd=self.active_reserved_usd,
                    effective_budget_usd=self.effective_budget_usd,
                    shot_id=shot_id,
                    kind=kind,
                )

            if self._total_calls >= self.max_total_calls:
                reason = f"单次运行总调用次数已达安全上限 {self.max_total_calls} 次，已拦截防死循环。"
                self._append_ledger("total_call_limit_blocked", shot_id=shot_id, kind=kind, total_calls=self._total_calls)
                self._sync_store()
                raise RetryLimitExceededError(
                    reason,
                    shot_id=shot_id,
                    kind=kind,
                    attempts=self._total_calls,
                    max_attempts=self.max_total_calls,
                )

            used_attempts = self._attempts.get((shot_id, kind), 0)
            if used_attempts >= self.max_attempts_per_shot:
                reason = (
                    f"镜头 {shot_id} ({kind}) 已尝试 {used_attempts} 次，达到单镜头硬锁上限 "
                    f"{self.max_attempts_per_shot} 次（1 次首试 + 最多 {self.max_retries_per_shot} 次重试），"
                    "已拦截防死循环烧钱。"
                )
                self._append_ledger(
                    "retry_limit_blocked",
                    shot_id=shot_id,
                    kind=kind,
                    attempts=used_attempts,
                    max_attempts=self.max_attempts_per_shot,
                )
                self._sync_store()
                raise RetryLimitExceededError(
                    reason,
                    shot_id=shot_id,
                    kind=kind,
                    attempts=used_attempts,
                    max_attempts=self.max_attempts_per_shot,
                )

            projected = _q_usd(self._committed_usd + self.active_reserved_usd + amount)
            if projected > self.effective_budget_usd:
                remaining = max(Decimal("0"), self.effective_budget_usd - self._committed_usd - self.active_reserved_usd)
                reason = (
                    f"预算硬熔断：镜头 {shot_id} ({kind}) 预占 ${amount:.4f} 将使累计支出达到 ${projected:.4f}，"
                    f"超出有效预算天花板 ${self.effective_budget_usd:.4f}（当前剩余 ${remaining:.4f}），已立刻停机绝不透支。"
                )
                self._circuit_broken = True
                self._circuit_break_reason = reason
                self._append_ledger(
                    "circuit_break",
                    shot_id=shot_id,
                    kind=kind,
                    requested_usd=str(amount),
                    committed_usd=str(self._committed_usd),
                    reserved_usd=str(self.active_reserved_usd),
                    effective_budget_usd=str(self.effective_budget_usd),
                )
                self._sync_store()
                raise BudgetExceededError(
                    reason,
                    requested_usd=amount,
                    committed_usd=self._committed_usd,
                    reserved_usd=self.active_reserved_usd,
                    effective_budget_usd=self.effective_budget_usd,
                    shot_id=shot_id,
                    kind=kind,
                )

            reservation_id = uuid4().hex[:12]
            if self.account_ledger is not None:
                try:
                    self.account_ledger.reserve(
                        self.account_scope,
                        episode_id=self.episode_id,
                        reservation_id=reservation_id,
                        shot_id=shot_id,
                        kind=kind,
                        amount_usd=amount,
                        account_cap_usd=self.account_cap_usd,
                    )
                except BudgetExceededError as error:
                    self._circuit_broken = True
                    self._circuit_break_reason = str(error)
                    self._append_ledger("account_circuit_break", shot_id=shot_id, kind=kind, reason=str(error))
                    self._sync_store()
                    raise

            attempt = used_attempts + 1
            self._attempts[(shot_id, kind)] = attempt
            self._total_calls += 1
            reservation = BudgetReservation(
                reservation_id=reservation_id,
                shot_id=shot_id,
                kind=kind,
                amount_usd=amount,
                attempt=attempt,
                input_hash=input_hash,
                created_at=_utc_now(),
            )
            self._active_reservations[reservation.reservation_id] = reservation
            self._append_ledger(
                "reserved",
                reservation_id=reservation.reservation_id,
                shot_id=shot_id,
                kind=kind,
                attempt=attempt,
                amount_usd=str(amount),
                input_hash=input_hash[:16],
            )
            self._sync_store()
            return reservation

    def commit(
        self,
        reservation: BudgetReservation,
        *,
        actual_usd: Decimal | int | float | str | None = None,
        status: str = "committed",
        note: str = "",
    ) -> Decimal:
        """确认扣减预占金额至分集与账户总账（支持按实测用量精准结算回冲差额）。"""
        with self._lock:
            active = self._active_reservations.pop(reservation.reservation_id, None)
            if active is None:
                raise ValueError(f"预占记录不存在或已结清：{reservation.reservation_id}。")
            charged = active.amount_usd if actual_usd is None else _q_usd(_to_decimal(actual_usd, "actual_usd"))
            if self.account_ledger is not None:
                self.account_ledger.commit(
                    self.account_scope,
                    episode_id=self.episode_id,
                    reservation_id=active.reservation_id,
                    actual_usd=charged,
                    status=status,
                    note=note,
                )
            self._committed_usd = _q_usd(self._committed_usd + charged)
            self._append_ledger(
                status,
                reservation_id=active.reservation_id,
                shot_id=active.shot_id,
                kind=active.kind,
                attempt=active.attempt,
                reserved_usd=str(active.amount_usd),
                actual_usd=str(charged),
                note=note[:200],
            )
            if self._committed_usd > self.effective_budget_usd:
                self._circuit_broken = True
                self._circuit_break_reason = (
                    f"实扣后累计花销 ${self._committed_usd:.4f} 超过预算上限 ${self.effective_budget_usd:.4f}，已熔断后续请求。"
                )
            self._sync_store()
            return charged

    def release(self, reservation: BudgetReservation, *, reason: str = "") -> None:
        """确认未计费时释放预占金额，但保留尝试次数计数以防无限重试死循环。"""
        with self._lock:
            active = self._active_reservations.pop(reservation.reservation_id, None)
            if active is None:
                raise ValueError(f"预占记录不存在或已结清：{reservation.reservation_id}。")
            if self.account_ledger is not None:
                self.account_ledger.release(
                    self.account_scope,
                    episode_id=self.episode_id,
                    reservation_id=active.reservation_id,
                    reason=reason,
                )
            self._append_ledger(
                "released",
                reservation_id=active.reservation_id,
                shot_id=active.shot_id,
                kind=active.kind,
                attempt=active.attempt,
                amount_usd=str(active.amount_usd),
                reason=reason[:200],
            )
            self._sync_store()

    @contextmanager
    def spend(
        self,
        shot_id: str,
        kind: str,
        estimated_usd: Decimal | int | float | str,
        *,
        input_hash: str = "",
        release_on_error: Callable[[BaseException], bool] | None = None,
    ):
        """上下文管理：预占 -> 执行 -> 成功实扣；异常时仅在明确未计费时释放，否则保守扣减。"""
        reservation = self.reserve(shot_id, kind, estimated_usd, input_hash=input_hash)
        settled = False
        try:
            yield reservation
        except BaseException as error:
            if not settled:
                if release_on_error is not None and release_on_error(error):
                    self.release(reservation, reason=f"{type(error).__name__}: {error}")
                else:
                    self.commit(
                        reservation,
                        actual_usd=reservation.amount_usd,
                        status="committed_uncertain",
                        note=f"调用异常保守计费：{type(error).__name__}: {error}",
                    )
                settled = True
            raise
        else:
            if not settled:
                self.commit(reservation, actual_usd=reservation.amount_usd)
                settled = True

    def execute_with_retry(
        self,
        shot_id: str,
        kind: str,
        estimated_usd: Decimal | int | float | str,
        operation: Callable[[], T],
        *,
        input_hash: str = "",
        is_retryable: Callable[[Exception], bool] | None = None,
        is_uncharged: Callable[[Exception], bool] | None = None,
        actual_cost_fn: Callable[[T], Decimal | None] | None = None,
        strict_retry_lock: bool = True,
        sleep_fn: Callable[[float], None] | None = None,
    ) -> tuple[T, Decimal]:
        """受预算硬熔断与单镜头最大重试次数双重锁定的安全重试执行器，返回 (结果, 实结算美元)。"""
        while True:
            reservation = self.reserve(shot_id, kind, estimated_usd, input_hash=input_hash)
            try:
                result = operation()
            except Exception as error:
                uncharged = bool(is_uncharged(error)) if is_uncharged is not None else False
                if uncharged:
                    self.release(reservation, reason=f"{type(error).__name__}: {error}")
                else:
                    self.commit(
                        reservation,
                        actual_usd=reservation.amount_usd,
                        status="committed_uncertain",
                        note=f"重试异常保守计费：{type(error).__name__}: {error}",
                    )
                retryable = bool(is_retryable(error)) if is_retryable is not None else True
                if not retryable:
                    raise
                if self.attempts_for(shot_id, kind) >= self.max_attempts_per_shot:
                    if strict_retry_lock:
                        self.reserve(shot_id, kind, estimated_usd, input_hash=input_hash)
                    raise
                if sleep_fn is not None:
                    delay = getattr(error, "retry_after_seconds", None)
                    sleep_fn(float(delay) if isinstance(delay, (int, float)) and delay >= 0 else float(min(4, 2 ** max(0, reservation.attempt - 1))))
                continue
            measured = actual_cost_fn(result) if actual_cost_fn is not None else None
            charged = self.commit(reservation, actual_usd=measured if measured is not None else reservation.amount_usd)
            return result, charged

    def status(self) -> dict[str, object]:
        with self._lock:
            reserved = self.active_reserved_usd
            episode_remaining = max(Decimal("0"), self.effective_budget_usd - self._committed_usd - reserved)
            acc_committed, acc_reserved = (
                self.account_ledger.snapshot(self.account_scope)
                if self.account_ledger is not None
                else (self._committed_usd, reserved)
            )
            acc_remaining = max(Decimal("0"), self.account_cap_usd - acc_committed - acc_reserved)
            return {
                "max_budget_usd": float(self.max_budget_usd),
                "account_cap_usd": float(self.account_cap_usd),
                "effective_budget_usd": float(self.effective_budget_usd),
                "committed_usd": float(self._committed_usd),
                "active_reserved_usd": float(reserved),
                "remaining_usd": float(min(episode_remaining, acc_remaining)),
                "account_scope": self.account_scope,
                "account_committed_usd": float(acc_committed),
                "account_active_reserved_usd": float(acc_reserved),
                "account_remaining_usd": float(acc_remaining),
                "max_retries_per_shot": self.max_retries_per_shot,
                "max_attempts_per_shot": self.max_attempts_per_shot,
                "total_calls": self._total_calls,
                "circuit_broken": self._circuit_broken,
                "circuit_break_reason": self._circuit_break_reason,
                "attempts": {f"{shot}:{kind}": count for (shot, kind), count in sorted(self._attempts.items())},
            }


def _shot_silent(spec: dict, shot: Shot) -> bool:
    return spec.get("is_silent") is True or not shot.dialogue.spoken_text.strip(" \t\r\n\u200b")


def _shot_muse_seconds(spec: dict, shot: Shot) -> int:
    declared = spec.get("muse_source_seconds")
    if type(declared) is int and declared > 0:
        return declared
    return 5 if shot.frames.length <= 5 * FPS else 10


def _shot_voice_for(document: dict, shot: Shot, default_voice: str) -> str:
    for character in document.get("characters", ()):
        if isinstance(character, dict) and character.get("id") == shot.dialogue.character_id:
            preset = character.get("voice_preset")
            if isinstance(preset, dict) and isinstance(preset.get("openai_voice"), str) and preset["openai_voice"].strip():
                return preset["openai_voice"].strip()
    return default_voice


def build_shot_input_hashes(
    document: dict,
    spec: dict,
    shot: Shot,
    *,
    mode: str,
    image_model: str,
    image_size: str,
    image_quality: str,
    tts_model: str,
    tts_voice: str,
    base_url: str = "https://api.openai.com/v1",
    prompt_override: str = "",
    note: str = "",
) -> tuple[str, str, bool]:
    """用实际发出的完整提示词及全部请求/本地处理参数构建唯一内容哈希 (image_hash, tts_hash, is_silent)。"""
    silent = _shot_silent(spec, shot)
    full_prompt = compose_shot_image_prompt(
        document,
        spec,
        shot,
        prompt_override=prompt_override,
        note=note,
    )
    image_hash = compute_asset_input_hash(
        kind="image",
        mode=mode,
        shot_id=shot.id,
        prompt_or_text=full_prompt,
        model=image_model,
        params={
            "base_url": base_url.rstrip("/") if mode == "live" else "",
            "size": image_size,
            "quality": image_quality,
            "title": _string(document, "title"),
            "visual": _string(spec, "visual"),
            "subtitle": shot.subtitle.text,
            "character_ids": normalize_character_ids(spec, shot),
        },
    )
    spoken = "" if silent else shot.dialogue.spoken_text
    tts_hash = compute_asset_input_hash(
        kind="audio",
        mode=mode,
        shot_id=shot.id,
        prompt_or_text=spoken,
        model=tts_model,
        params={
            "base_url": base_url.rstrip("/") if mode == "live" and not silent else "",
            "voice": "" if silent else tts_voice,
            "dialogue_frames": shot.dialogue.frames.length,
            "silent": silent,
        },
    )
    return image_hash, tts_hash, silent


def build_dry_run_quote(
    document: dict,
    episode: Episode,
    *,
    pricing: PricingProfile | None = None,
    max_budget_usd: Decimal | int | float | str = SEASON_ACCOUNT_CAP_USD,
    account_cap_usd: Decimal | int | float | str = SEASON_ACCOUNT_CAP_USD,
    checkpoint_store: CheckpointStore | None = None,
    account_ledger: AccountLedger | None = None,
    account_scope: str = DEFAULT_ACCOUNT_SCOPE,
    base_url: str = "https://api.openai.com/v1",
    shots: Iterable[str] | None = None,
    force_shots: Iterable[str] = (),
    default_tts_voice: str = "alloy",
    prefer_character_voice: bool = True,
    mode: str = "live",
    skip_protected: bool = True,
) -> dict[str, object]:
    """在发起任何付费请求前生成与渲染执行计划一致的 Dry-Run 精算报价单。"""
    profile = pricing if pricing is not None else PricingProfile()
    budget_limit = _q_usd(_to_decimal(max_budget_usd, "max_budget_usd", allow_zero=False))
    cap_limit = _q_usd(_to_decimal(account_cap_usd, "account_cap_usd", allow_zero=False))
    effective_budget = min(budget_limit, cap_limit)
    already_spent = checkpoint_store.committed_usd() if checkpoint_store is not None else Decimal("0")
    episode_remaining = max(Decimal("0"), effective_budget - already_spent)
    if account_ledger is not None:
        acc_committed, acc_reserved = account_ledger.snapshot(account_scope)
        account_spent = _q_usd(acc_committed + acc_reserved)
        account_remaining = max(Decimal("0"), cap_limit - account_spent)
        remaining_budget = min(episode_remaining, account_remaining)
    else:
        account_spent = already_spent
        account_remaining = max(Decimal("0"), cap_limit - account_spent)
        remaining_budget = episode_remaining

    known_ids = {shot.id for shot in episode.shots}
    selected = known_ids if shots is None else set(shots)
    forced = set(force_shots)
    if unknown := (selected | forced) - known_ids:
        raise ValueError("报价镜头不存在：" + "、".join(sorted(unknown)))
    active_ids = selected | forced

    image_unit = profile.image_unit_usd()
    total_shots = 0
    skipped_shots = 0
    cached_images = pending_images = 0
    cached_tts = pending_tts = silent_shots = 0
    pending_tts_chars = 0
    pending_tts_frames = 0
    pending_muse_seconds = 0
    base_image_usd = Decimal("0")
    base_prompt_tokens_usd = Decimal("0")
    base_tts_usd = Decimal("0")
    upper_tts_usd = Decimal("0")
    base_video_usd = Decimal("0")
    shot_rows: list[dict[str, object]] = []

    for spec, shot in zip(document["shots"], episode.shots, strict=True):
        if shot.id not in active_ids:
            continue
        total_shots += 1
        is_forced = shot.id in forced
        if skip_protected and is_shot_protected(spec, shot) and not is_forced:
            skipped_shots += 1
            shot_rows.append({
                "shot_id": shot.id,
                "skipped_protected": True,
                "is_silent": _shot_silent(spec, shot),
                "image_cached": True,
                "tts_cached": True,
                "tts_chars": 0,
                "tts_voice": "",
                "muse_source_seconds": _shot_muse_seconds(spec, shot),
                "image_usd": 0.0,
                "image_prompt_tokens_usd": 0.0,
                "tts_usd": 0.0,
                "video_usd": 0.0,
                "base_usd": 0.0,
                "reservation_upper_bound_usd": 0.0,
                "worst_case_usd": 0.0,
            })
            continue

        voice_name = _shot_voice_for(document, shot, default_tts_voice) if prefer_character_voice else default_tts_voice
        version_meta = spec.get("versions", {}).get(shot.active_version, {})
        prompt_override = (
            version_meta.get("real_render_image_prompt", "")
            if isinstance(version_meta, dict) and isinstance(version_meta.get("real_render_image_prompt"), str)
            else ""
        )
        review_note = (
            version_meta.get("real_render_note", "")
            if isinstance(version_meta, dict) and isinstance(version_meta.get("real_render_note"), str)
            else ""
        )
        full_prompt = compose_shot_image_prompt(
            document,
            spec,
            shot,
            prompt_override=prompt_override,
            note=review_note,
        )
        image_hash, tts_hash, silent = build_shot_input_hashes(
            document,
            spec,
            shot,
            mode=mode,
            image_model=profile.image_model,
            image_size=profile.image_size,
            image_quality=profile.image_quality,
            tts_model=profile.tts_model,
            tts_voice=voice_name,
            base_url=base_url,
            prompt_override=prompt_override,
            note=review_note,
        )

        image_cached = (
            not is_forced
            and checkpoint_store is not None
            and checkpoint_store.get_valid_record(shot.id, "image", image_hash) is not None
        )
        tts_cached = (
            not silent
            and not is_forced
            and checkpoint_store is not None
            and checkpoint_store.get_valid_record(shot.id, "audio", tts_hash) is not None
        )

        if image_cached:
            cached_images += 1
            shot_image_usd = Decimal("0")
            shot_prompt_tokens_usd = Decimal("0")
        else:
            pending_images += 1
            shot_image_usd = image_unit
            shot_prompt_tokens_usd = profile.image_prompt_token_upper_bound_usd(full_prompt)
            base_image_usd += shot_image_usd
            base_prompt_tokens_usd += shot_prompt_tokens_usd

        spoken_chars = 0 if silent else len(shot.dialogue.spoken_text)
        speech_frames = 0 if silent else shot.dialogue.frames.length
        if silent:
            silent_shots += 1
            shot_tts_usd = Decimal("0")
            shot_tts_upper_usd = Decimal("0")
        elif tts_cached:
            cached_tts += 1
            shot_tts_usd = Decimal("0")
            shot_tts_upper_usd = Decimal("0")
        else:
            pending_tts += 1
            pending_tts_chars += spoken_chars
            pending_tts_frames += speech_frames
            shot_tts_usd = profile.tts_unit_usd(spoken_chars, speech_frames)
            shot_tts_upper_usd = profile.tts_reservation_upper_bound_usd(spoken_chars, speech_frames)
            base_tts_usd += shot_tts_usd
            upper_tts_usd += shot_tts_upper_usd

        muse_sec = _shot_muse_seconds(spec, shot)
        shot_video_usd = profile.video_unit_usd(muse_sec) if profile.muse_usd_per_second > 0 else Decimal("0")
        if profile.muse_usd_per_second > 0:
            pending_muse_seconds += muse_sec
            base_video_usd += shot_video_usd

        shot_base = _q_usd(shot_image_usd + shot_prompt_tokens_usd + shot_tts_usd + shot_video_usd)
        shot_upper = _q_usd(shot_image_usd + shot_prompt_tokens_usd + shot_tts_upper_usd + shot_video_usd)
        shot_worst = _q_usd(shot_upper * Decimal(profile.max_attempts_per_shot))
        shot_rows.append({
            "shot_id": shot.id,
            "skipped_protected": False,
            "is_silent": silent,
            "image_cached": image_cached,
            "tts_cached": tts_cached,
            "tts_chars": spoken_chars,
            "tts_voice": "" if silent else voice_name,
            "muse_source_seconds": muse_sec,
            "image_usd": float(shot_image_usd),
            "image_prompt_tokens_usd": float(shot_prompt_tokens_usd),
            "tts_usd": float(shot_tts_usd),
            "video_usd": float(shot_video_usd),
            "base_usd": float(shot_base),
            "reservation_upper_bound_usd": float(shot_upper),
            "worst_case_usd": float(shot_worst),
        })

    base_total = _q_usd(base_image_usd + base_prompt_tokens_usd + base_tts_usd + base_video_usd)
    reservation_upper_total = _q_usd(base_image_usd + base_prompt_tokens_usd + upper_tts_usd + base_video_usd)
    expected_total = _q_usd(base_total * profile.retry_buffer_ratio)
    worst_case_total = _q_usd(reservation_upper_total * Decimal(profile.max_attempts_per_shot))

    within_base = reservation_upper_total <= remaining_budget
    within_expected = expected_total <= remaining_budget and within_base
    within_worst = worst_case_total <= remaining_budget

    if not within_base:
        verdict = (
            f"阻断：单次保守预占上界 ${reservation_upper_total:.4f}（基准 ${base_total:.4f}）"
            f"已超出剩余预算上限 ${remaining_budget:.4f}，禁止启动实弹渲染。"
        )
    elif not within_expected:
        verdict = (
            f"高风险预警：单次保守预占上界 ${reservation_upper_total:.4f} 在限额内，但含 {profile.retry_buffer_ratio}× 重试余量预估 "
            f"${expected_total:.4f} 超出剩余预算 ${remaining_budget:.4f}，实弹执行中可能触发熔断。"
        )
    elif not within_worst:
        verdict = (
            f"放行（带硬熔断保护）：预期费用 ${expected_total:.4f} 在预算 ${remaining_budget:.4f} 内；"
            f"极端满重试最坏上界为 ${worst_case_total:.4f}，已启用预占扣减硬天花板保底。"
        )
    else:
        verdict = (
            f"预算充足：即使全镜打满 {profile.max_retries_per_shot} 次重试，最坏上界 ${worst_case_total:.4f} "
            f"仍低于剩余预算 ${remaining_budget:.4f}。"
        )

    def _pct_of_cap(amount: Decimal) -> float:
        return round(float(amount * Decimal("100") / cap_limit), 4)

    return {
        "episode_id": episode.id,
        "title": str(document.get("title", episode.id)),
        "mode": mode,
        "pricing": {
            "image_model": profile.image_model,
            "image_size": profile.image_size,
            "image_quality": profile.image_quality,
            "image_unit_usd": float(image_unit),
            "tts_model": profile.tts_model,
            "muse_usd_per_second": float(profile.muse_usd_per_second),
            "usd_to_cny": float(profile.usd_to_cny),
            "retry_buffer_ratio": float(profile.retry_buffer_ratio),
            "max_retries_per_shot": profile.max_retries_per_shot,
            "max_attempts_per_shot": profile.max_attempts_per_shot,
        },
        "counts": {
            "total_shots": total_shots,
            "skipped_shots": skipped_shots,
            "cached_image_shots": cached_images,
            "pending_image_shots": pending_images,
            "cached_tts_shots": cached_tts,
            "pending_tts_shots": pending_tts,
            "silent_shots": silent_shots,
            "pending_tts_chars": pending_tts_chars,
            "pending_tts_seconds": round(pending_tts_frames / FPS, 3),
            "pending_muse_seconds": pending_muse_seconds,
        },
        "breakdown_usd": {
            "images": float(_q_usd(base_image_usd)),
            "image_prompt_tokens": float(_q_usd(base_prompt_tokens_usd)),
            "tts": float(_q_usd(base_tts_usd)),
            "tts_upper_bound": float(_q_usd(upper_tts_usd)),
            "video": float(_q_usd(base_video_usd)),
        },
        "base_estimated_usd": float(base_total),
        "base_estimated_cny": float(_q_cny(base_total * profile.usd_to_cny)),
        "reservation_upper_bound_usd": float(reservation_upper_total),
        "reservation_upper_bound_cny": float(_q_cny(reservation_upper_total * profile.usd_to_cny)),
        "expected_estimated_usd": float(expected_total),
        "expected_estimated_cny": float(_q_cny(expected_total * profile.usd_to_cny)),
        "worst_case_usd": float(worst_case_total),
        "worst_case_cny": float(_q_cny(worst_case_total * profile.usd_to_cny)),
        "already_spent_usd": float(_q_usd(already_spent)),
        "account_spent_usd": float(_q_usd(account_spent)),
        "account_remaining_usd": float(_q_usd(account_remaining)),
        "max_budget_usd": float(budget_limit),
        "account_cap_usd": float(cap_limit),
        "effective_budget_usd": float(effective_budget),
        "remaining_budget_usd": float(_q_usd(remaining_budget)),
        "share_of_286_base_percent": _pct_of_cap(base_total),
        "share_of_286_expected_percent": _pct_of_cap(expected_total),
        "share_of_286_worst_case_percent": _pct_of_cap(worst_case_total),
        "within_budget_base": within_base,
        "within_budget_expected": within_expected,
        "within_budget_worst_case": within_worst,
        "can_start_live": within_base,
        "verdict_zh": verdict,
        "shots": shot_rows,
    }
