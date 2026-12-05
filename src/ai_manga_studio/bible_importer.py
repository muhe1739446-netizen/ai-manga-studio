import hashlib
import json
import math
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath

from .draft_importer import write_mock_wav
from .episode import (
    FPS, HEIGHT, WIDTH, Episode, FrameRange, _parse_episode, episode_id, parse_range, read_episode,
)
from .paths import (
    EPISODES, DataLayout, IsolationError, atomic_write, checked_i_path, data_lock, data_path,
    new_directory, require_inside,
)


DEFAULT_BIBLE_ROOT = Path(r"<WORKSPACE_ROOT>\01_Active\manga-season1-bible")
BIBLE_SOURCE_FORMAT = "ai-manga-studio/bible-import-v1"
MAX_BIBLE_BYTES = 512 * 1024
MAX_DRAFT_BYTES = 2 * 1024 * 1024
MAX_MANIFEST_BYTES = 16 * 1024 * 1024
MAX_SHOTS = 60
MAX_CAPTION_CHARS = 96
SILENT_TEXT = "\u200b"
MOCK_AUDIO = "mock_audio"
FORBIDDEN_CATEGORIES = {"Cc", "Cf", "Cs", "Zl", "Zp"}
EPISODE_REF_PATTERN = re.compile(r"ep-([0-9]{3})")
SAFE_WAV_NAME_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,120}\.wav")
BEAT_TYPES = frozenset({
    "plot_reversal", "emotional_reversal", "stakes_escalation", "counter_strike", "twist_reveal",
})
SHOT_TAGS = frozenset({"hook", "setup", "reversal", "escalation", "climax", "cliffhanger"})
SPEECH_MODES = frozenset({"dialogue", "inner_monologue", "voiceover", "offscreen"})

_BIBLE_ALLOWED_KEYS = frozenset({
    "schema_version", "season_id", "series_title", "series_title_en", "track", "genre_tags",
    "protagonist", "locked_appearance_en", "locked_appearance_tokens_en", "fixed_costume",
    "visual_style_spec", "worldbuilding", "characters", "continuity",
})
_PROTAGONIST_ALLOWED_KEYS = frozenset({
    "character_id", "name", "name_zh", "name_en", "age", "outfit", "appearance_note_zh",
    "occupation_zh", "objective_zh", "arc_zh", "voice_zh", "gesture_zh",
})
_CHARACTER_ALLOWED_KEYS = frozenset({
    "character_id", "role", "name", "name_zh", "name_en", "age", "archetype_zh", "outfit",
    "appearance_note_zh", "voice_zh", "voice_preset", "anatomical_anchors", "color_reference_hex",
    "locked_appearance_en", "locked_appearance_tokens_en", "turnaround_sheet_prompt_zh",
    "turnaround_sheet_prompt_en", "reference_cards_en", "expression_lock_prompts",
})
_VOICE_PRESET_ALLOWED_KEYS = frozenset({
    "openai_voice", "cosyvoice_ref", "cosyvoice_prompt_text_zh", "speaking_style_zh",
})
_DRAFT_ALLOWED_KEYS = frozenset({
    "schema_version", "episode_id", "episode_number", "title", "track", "style", "character_id",
    "fps", "width", "height", "aspect_ratio", "duration_frames", "golden_hook", "golden_hook_shot",
    "golden_hook_frame", "midpoint_reversal", "midpoint_reversal_shot", "cliffhanger",
    "cliffhanger_shot", "prev_episode_bridge", "next_episode_tease", "key_props",
    "reversal_beats", "shots",
})
_SHOT_ALLOWED_KEYS = frozenset({
    "shot_id", "start_frame", "end_frame", "duration_frames", "muse_source_seconds", "cast_ids",
    "speaker_id", "beat_tag", "scene", "visual", "continuity", "chatgpt_first_frame_prompt",
    "muse_video_prompt", "spoken_text", "subtitle_text", "speech", "subtitle_start_frame",
    "subtitle_end_frame", "shot_size", "camera_move", "lighting", "graphics_post",
    "director_refs", "dialogue_emotion", "emotion", "sfx_hints", "audio_cues",
})
_SPEECH_ALLOWED_KEYS = frozenset({
    "start_frame", "end_frame", "chars", "rate_chars_per_second", "duration_frames",
    "lead_frames", "tail_frames", "mode", "emotion",
})
_BEAT_ALLOWED_KEYS = frozenset({"beat_id", "shot_id", "frame", "type", "summary"})

_EXPRESSION_KEYWORDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("cornered_panic", ("惊恐", "失色", "冷汗", "僵死", "颤抖", "惊慌", "panic", "trembling", "sweat")),
    ("humiliated_rage", ("暴怒", "破防", "青筋", "铁青", "咬牙切齿", "割喉", "撞过去", "rage", "furious")),
    ("mocking_sneer", ("嚣张", "狂笑", "嗤笑", "轻蔑", "嘲讽", "恶少", "本少爷", "烂轮胎", "sneer", "mock")),
    ("greedy_frenzy", ("贪婪", "狂热", "赌狂", "砸钱", "frenzy", "greedy")),
    ("battle_roar", ("怒目", "镇场", "怒睁", "喝止", "洪钟", "直指", "roar", "commanding")),
    ("haunted_solemn", ("沉痛", "追忆", "沧桑", "旧恨", "solemn", "grief")),
    ("wry_poker_face", ("似笑非笑", "老辣", "做见证", "烟斗", "眯紧", "wry", "shrewd")),
    ("shock_revelation", ("震惊", "瞳孔", "惊骇", "骇人", "倒转", "红光", "信标", "异光", "shock", "widened")),
    ("high_tension_strain", ("蓄力", "青筋暴起", "硬抽", "满弓", "死弯", "咬紧牙关", "strain", "heaving")),
    ("cold_counter_smirk", ("冷笑", "反杀", "赌五十万", "死锁", "冷电", "滚出", "half-smirk", "counter")),
    ("calm_focus", ("沉静", "冷静", "专注", "指纹", "留给我", "稳住", "focus", "calm")),
    ("analytical_glint", ("审视", "推镜", "光谱", "紫外", "鉴定", "analytical", "glint")),
    ("icy_disdain", ("冷嘲", "毒舌", "不屑", "disdain")),
    ("urgent_warning", ("示警", "急促", "危险", "warning", "urgent")),
    ("guarded_trust", ("默契", "信任", "回眸", "trust")),
    ("viper_glare", ("杀机", "阴鸷", "毒蛇", "murderous", "glare")),
    ("empire_collapse", ("失态", "死灰", "崩盘", "collapse", "desperate")),
    ("hypocritical_smile", ("伪善", "温笑", "长辈", "benevolent")),
)

_BEAT_DEFAULT_EMOTION: dict[str, tuple[str, str]] = {
    "hook": ("tense_hook", "悬念惊觉"),
    "setup": ("calm_focus", "冷静铺垫"),
    "escalation": ("rising_tension", "冲突升级"),
    "reversal": ("dramatic_reversal", "锋利反转"),
    "climax": ("intense_climax", "高燃爆发"),
    "cliffhanger": ("shock_cliffhanger", "骤震尾钩"),
}

_SFX_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("海浪风暴与暴雨拍打船舷声", ("黑潮", "狂浪", "暴雨", "雨水", "风暴", "浪花", "waves", "rain", "spray", "ocean")),
    ("重型海钓竿满弓绷紧与泄力轮嘶鸣", ("钓竿", "满弓", "主线", "纺车轮", "泄力", "线杯", "reel", "rod", "drag knob")),
    ("青铜潮汐罗盘逆转与幽青共振蜂鸣", ("罗盘", "逆转", "疯鸣", "compass", "runes")),
    ("声呐深度警报高频滴鸣", ("声呐", "警报", "回波", "红点", "蜂鸣", "sonar", "alert")),
    ("闪电劈空与低沉雷鸣", ("闪电", "雷", "lightning")),
    ("重物破水炸浪与金属砸击甲板轰响", ("破水", "砸上甲板", "砸过船舷", "箱", "crate", "slams", "breach", "briefcase")),
    ("液压双保险铜栓机械弹开与气压嘶鸣", ("指纹铜栓", "机括", "液压", "密封锁", "嘶鸣", "冷雾", "latch", "mist", "hiss")),
    ("豪华快艇引擎低吼与螺旋桨搅浪声", ("快艇", "鲨皇号", "油门", "调转船头", "yacht", "wake", "roaring")),
    ("老木船撞浪横插与桅灯金属吱呀声", ("木船", "横卡", "舵轮", "风灯", "skiff", "lantern")),
    ("紫铜烟斗轻磕与海风呼啸声", ("烟斗", "pipe")),
    ("紫外鉴宝手电开关与鬼市喧嚣环境声", ("鬼市", "紫外", "鉴宝", "uv", "market")),
    ("求救信标红光脉冲滴答声", ("信标", "频闪", "beacon", "pulses")),
)


@dataclass(frozen=True)
class ImportedBibleEpisode:
    episode_id: str
    source_episode_id: str
    manifest_path: Path
    episode: Episode
    document: dict
    character_count: int
    shot_count: int
    silent_shot_count: int
    spoken_chars: int
    draft_sha256: str
    bible_sha256: str


def _unique_object(pairs: list[tuple[str, object]]) -> dict:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"JSON 包含重复键 {key!r}。")
        result[key] = value
    return result


def _finite_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("JSON 数字必须是有限数值。")
    return number


def _has_forbidden_chars(value: str) -> bool:
    return any(unicodedata.category(char) in FORBIDDEN_CATEGORIES for char in value)


def _read_readonly_json(path: Path, limit: int, *, max_depth: int = 24, max_nodes: int = 40_000) -> tuple[dict, bytes]:
    checked = checked_i_path(path, kind="file")
    with checked.open("rb") as stream:
        raw = stream.read(limit + 1)
    if len(raw) > limit:
        raise ValueError(f"{checked.name} 超过大小上限 {limit} 字节。")
    try:
        document = json.loads(
            raw.decode("utf-8-sig"),
            object_pairs_hook=_unique_object,
            parse_constant=_finite_float,
            parse_float=_finite_float,
        )
    except (UnicodeDecodeError, ValueError, RecursionError) as error:
        raise ValueError(f"{checked.name} JSON 解析失败：{error}") from error
    if not isinstance(document, dict):
        raise ValueError(f"{checked.name} 顶层必须是 JSON 对象。")

    stack: list[tuple[object, int, str]] = [(document, 0, "$")]
    seen = 0
    while stack:
        node, depth, location = stack.pop()
        seen += 1
        if depth > max_depth or seen > max_nodes:
            raise ValueError(f"{checked.name} JSON 嵌套层级或节点数超出安全上限。")
        if isinstance(node, dict):
            for key, value in node.items():
                if not isinstance(key, str) or _has_forbidden_chars(key):
                    raise ValueError(f"{checked.name} 的键名 {location} 包含不允许的控制或换行字符。")
                key.encode("utf-8")
                stack.append((value, depth + 1, f"{location}.{key[:64]}"))
        elif isinstance(node, list):
            for index, value in enumerate(node):
                stack.append((value, depth + 1, f"{location}[{index}]"))
        elif isinstance(node, str):
            if _has_forbidden_chars(node):
                raise ValueError(f"{checked.name} 的字段 {location} 包含控制字符、零宽字符或换行。")
            node.encode("utf-8")
    return document, raw


def _reject_unknown_keys(data: dict, allowed: frozenset[str], location: str) -> None:
    unexpected = sorted(key for key in data if key not in allowed)
    if unexpected:
        raise ValueError(f"{location} 发现未允许的非法字段：{', '.join(unexpected)}。")


def _require_dict(parent: dict, key: str, location: str) -> dict:
    value = parent.get(key)
    if not isinstance(value, dict):
        raise ValueError(f"{location}.{key} 必须是 JSON 对象。")
    return value


def _require_line(parent: dict, key: str, limit: int, location: str, *, allow_empty: bool = False) -> str:
    value = parent.get(key)
    if (
        not isinstance(value, str)
        or len(value) > limit
        or (not value.strip() and not (allow_empty and value == ""))
        or _has_forbidden_chars(value)
    ):
        kind = "单行文字" if allow_empty else "非空单行文字"
        raise ValueError(f"{location}.{key} 必须是 {limit} 字以内的{kind}。")
    return value


def _require_int(value: object, location: str, low: int, high: int) -> int:
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{location} 必须是 {low} 至 {high} 之间的整数。")
    return value


def _require_id(value: object, location: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,59}", value):
        raise ValueError(f"{location} 必须由小写英文字母、数字和连字符组成。")
    return value


def _require_string_list(value: object, location: str, *, low: int, high: int, item_limit: int) -> list[str]:
    if not isinstance(value, list) or not low <= len(value) <= high:
        raise ValueError(f"{location} 必须是包含 {low} 至 {high} 项的字符串数组。")
    result: list[str] = []
    for index, item in enumerate(value):
        result.append(_require_line({"item": item}, "item", item_limit, f"{location}[{index}]"))
    return result


def _validate_string_map(value: object, location: str, *, max_items: int = 32, value_limit: int = 1000) -> dict[str, str]:
    if not isinstance(value, dict) or len(value) > max_items:
        raise ValueError(f"{location} 必须是最多 {max_items} 项的键值对象。")
    result: dict[str, str] = {}
    for key, item in value.items():
        if not isinstance(key, str) or not key.strip() or len(key) > 80 or _has_forbidden_chars(key):
            raise ValueError(f"{location} 包含非法键名 {key!r}。")
        result[key] = _require_line({"value": item}, "value", value_limit, f"{location}.{key}")
    return result


def normalize_episode_ref(episode_ref: int | str) -> str:
    """将集数编号（如 1 / '1' / 'ep-001'）严格规范化为 ep-XXX，阻断路径穿越。"""
    if type(episode_ref) is int:
        if not 1 <= episode_ref <= 999:
            raise ValueError("集数编号必须是 1 至 999 之间的整数。")
        return f"ep-{episode_ref:03d}"
    if not isinstance(episode_ref, str):
        raise ValueError("集数参数必须是整数或标准分集编号（如 ep-001）。")
    cleaned = episode_ref.strip()
    if (
        not cleaned
        or cleaned != episode_ref
        or any(token in cleaned for token in ("/", "\\", "..", ":", "\0"))
        or _has_forbidden_chars(cleaned)
    ):
        raise ValueError(f"非法的集数编号（疑似路径穿越或非法字符）：{episode_ref!r}。")
    if re.fullmatch(r"[0-9]{1,3}", cleaned):
        number = int(cleaned)
        if not 1 <= number <= 999:
            raise ValueError("集数编号必须是 1 至 999 之间的整数。")
        return f"ep-{number:03d}"
    match = EPISODE_REF_PATTERN.fullmatch(cleaned)
    if not match or int(match.group(1)) == 0:
        raise ValueError(f"集数编号须为 1–999 或 ep-001 格式，收到：{episode_ref!r}。")
    return cleaned


def resolve_bible_paths(bible_root: Path, episode_ref: int | str) -> tuple[Path, Path, Path, str]:
    """只读定位角色圣经与指定分集草案，严格校验位于 I 盘且无路径穿越。"""
    source_ep_id = normalize_episode_ref(episode_ref)
    root_path = Path(bible_root)
    if not root_path.is_absolute():
        raise IsolationError(f"剧本圣经目录必须是绝对路径：{bible_root}")
    checked_root = checked_i_path(root_path, kind="dir")

    direct_bible = checked_root / "character_bible.json"
    if direct_bible.exists():
        season_dir = checked_root
    else:
        season_dir = checked_root / "season01"
        require_inside(PureWindowsPath(season_dir), PureWindowsPath(checked_root))
        season_dir = checked_i_path(season_dir, kind="dir")

    bible_path = season_dir / "character_bible.json"
    draft_path = season_dir / "episodes" / source_ep_id / "episode_draft.json"
    require_inside(PureWindowsPath(bible_path), PureWindowsPath(season_dir))
    require_inside(PureWindowsPath(draft_path), PureWindowsPath(season_dir))
    bible_path = checked_i_path(bible_path, kind="file")
    draft_path = checked_i_path(draft_path, kind="file")
    return season_dir, bible_path, draft_path, source_ep_id


def _validate_voice_preset(preset: dict, location: str) -> tuple[dict[str, str], dict[str, str] | None]:
    _reject_unknown_keys(preset, _VOICE_PRESET_ALLOWED_KEYS, location)
    cleaned: dict[str, str] = {}
    if "openai_voice" in preset:
        voice = _require_line(preset, "openai_voice", 60, location)
        if not re.fullmatch(r"[a-zA-Z0-9_-]{1,60}", voice):
            raise ValueError(f"{location}.openai_voice 仅允许字母、数字、下划线和连字符。")
        cleaned["openai_voice"] = voice
    if "speaking_style_zh" in preset:
        cleaned["speaking_style_zh"] = _require_line(preset, "speaking_style_zh", 500, location)

    cosy_voice: dict[str, str] | None = None
    if "cosyvoice_ref" in preset or "cosyvoice_prompt_text_zh" in preset:
        ref = _require_line(preset, "cosyvoice_ref", 160, location)
        if not SAFE_WAV_NAME_PATTERN.fullmatch(ref):
            raise ValueError(f"{location}.cosyvoice_ref 必须是单段安全 .wav 文件名，禁止包含路径分隔符或 ..。")
        prompt_text = _require_line(preset, "cosyvoice_prompt_text_zh", 500, location)
        if cleaned.get("speaking_style_zh") and prompt_text.strip() == cleaned["speaking_style_zh"].strip():
            raise ValueError(f"{location}.cosyvoice_prompt_text_zh 不能与 speaking_style_zh 相同。")
        cleaned["cosyvoice_ref"] = ref
        cleaned["cosyvoice_prompt_text_zh"] = prompt_text
        cosy_voice = {"prompt_wav": ref, "prompt_text": prompt_text}
    return cleaned, cosy_voice


def _validate_expression_prompts(value: object, location: str) -> dict[str, dict[str, str]]:
    if not isinstance(value, dict) or len(value) > 32:
        raise ValueError(f"{location} 必须是最多 32 项的表情词典对象。")
    result: dict[str, dict[str, str]] = {}
    for key, entry in value.items():
        if not isinstance(key, str) or not re.fullmatch(r"[a-z0-9_]{1,60}", key):
            raise ValueError(f"{location} 含有非法表情键名 {key!r}。")
        if not isinstance(entry, dict):
            raise ValueError(f"{location}.{key} 必须是包含 zh/en 的对象。")
        _reject_unknown_keys(entry, frozenset({"zh", "en"}), f"{location}.{key}")
        result[key] = {
            "zh": _require_line(entry, "zh", 500, f"{location}.{key}"),
            "en": _require_line(entry, "en", 1000, f"{location}.{key}"),
        }
    return result


def _validate_and_map_bible(bible: dict, bible_path: Path) -> tuple[dict, list[dict], dict[str, dict]]:
    location = bible_path.name
    _reject_unknown_keys(bible, _BIBLE_ALLOWED_KEYS, location)
    _require_int(bible.get("schema_version"), f"{location}.schema_version", 1, 1)
    track = _require_line(bible, "track", 60, location)
    top_lock = _require_line(bible, "locked_appearance_en", 8000, location)
    if "locked_appearance_tokens_en" in bible:
        _require_string_list(
            bible["locked_appearance_tokens_en"], f"{location}.locked_appearance_tokens_en",
            low=1, high=100, item_limit=1000,
        )

    protagonist = _require_dict(bible, "protagonist", location)
    _reject_unknown_keys(protagonist, _PROTAGONIST_ALLOWED_KEYS, f"{location}.protagonist")
    protagonist_id = _require_id(protagonist.get("character_id"), f"{location}.protagonist.character_id")
    protagonist_name_key = "name" if "name" in protagonist else "name_zh"
    _require_line(protagonist, protagonist_name_key, 90, f"{location}.protagonist")
    protagonist_outfit = (
        _require_line(protagonist, "outfit", 3000, f"{location}.protagonist")
        if "outfit" in protagonist else ""
    )
    protagonist_appearance_note = (
        _require_line(protagonist, "appearance_note_zh", 1000, f"{location}.protagonist")
        if "appearance_note_zh" in protagonist else ""
    )
    protagonist_voice_zh = (
        _require_line(protagonist, "voice_zh", 1000, f"{location}.protagonist")
        if "voice_zh" in protagonist else ""
    )

    raw_characters = bible.get("characters")
    if not isinstance(raw_characters, list) or not 1 <= len(raw_characters) <= 100:
        raise ValueError(f"{location}.characters 必须是包含 1 至 100 名角色的数组。")

    mapped_characters: list[dict] = []
    by_id: dict[str, dict] = {}
    for index, raw in enumerate(raw_characters):
        char_loc = f"{location}.characters[{index}]"
        if not isinstance(raw, dict):
            raise ValueError(f"{char_loc} 必须是 JSON 对象。")
        _reject_unknown_keys(raw, _CHARACTER_ALLOWED_KEYS, char_loc)
        cid = _require_id(raw.get("character_id"), f"{char_loc}.character_id")
        if cid in by_id:
            raise ValueError(f"{char_loc}.character_id 重复：{cid}。")
        name_key = "name" if "name" in raw else "name_zh"
        name = _require_line(raw, name_key, 90, char_loc)
        locked_en = _require_line(raw, "locked_appearance_en", 8000, char_loc)
        if cid == protagonist_id and locked_en != top_lock:
            raise ValueError(f"{char_loc}.locked_appearance_en 与角色圣经顶层外观锁词不一致。")

        entry: dict[str, object] = {
            "id": cid,
            "name": name,
            "locked_appearance_en": locked_en,
        }
        if "name_en" in raw:
            entry["name_en"] = _require_line(raw, "name_en", 90, char_loc)
        if "role" in raw:
            entry["role"] = _require_line(raw, "role", 60, char_loc)
        if "locked_appearance_tokens_en" in raw:
            entry["locked_appearance_tokens_en"] = _require_string_list(
                raw["locked_appearance_tokens_en"], f"{char_loc}.locked_appearance_tokens_en",
                low=1, high=100, item_limit=1000,
            )
        if "outfit" in raw:
            entry["outfit"] = _require_line(raw, "outfit", 3000, char_loc)
        elif cid == protagonist_id and protagonist_outfit:
            entry["outfit"] = protagonist_outfit
        if "anatomical_anchors" in raw:
            entry["anatomical_anchors"] = _validate_string_map(
                raw["anatomical_anchors"], f"{char_loc}.anatomical_anchors",
            )
        if "color_reference_hex" in raw:
            colors = _validate_string_map(raw["color_reference_hex"], f"{char_loc}.color_reference_hex")
            for color_name, color_hex in colors.items():
                if not re.fullmatch(r"#[0-9A-Fa-f]{6}", color_hex):
                    raise ValueError(f"{char_loc}.color_reference_hex.{color_name} 必须是 6 位十六进制色值。")
            entry["color_reference_hex"] = colors
        if "appearance_note_zh" in raw:
            entry["appearance_note_zh"] = _require_line(raw, "appearance_note_zh", 1000, char_loc)
        elif cid == protagonist_id and protagonist_appearance_note:
            entry["appearance_note_zh"] = protagonist_appearance_note
        elif "archetype_zh" in raw:
            entry["appearance_note_zh"] = _require_line(raw, "archetype_zh", 500, char_loc)
        if "voice_preset" in raw:
            preset_obj = _require_dict(raw, "voice_preset", char_loc)
            preset, cosy_voice = _validate_voice_preset(preset_obj, f"{char_loc}.voice_preset")
            entry["voice_preset"] = preset
            if cosy_voice is not None:
                entry["voice"] = cosy_voice
            if "speaking_style_zh" in preset:
                entry["voice_zh"] = preset["speaking_style_zh"]
        if cid == protagonist_id and protagonist_voice_zh and "voice_zh" not in entry:
            entry["voice_zh"] = protagonist_voice_zh
        if "voice_zh" in raw:
            entry["voice_zh"] = _require_line(raw, "voice_zh", 1000, char_loc)
        if "expression_lock_prompts" in raw:
            entry["expression_lock_prompts"] = _validate_expression_prompts(
                raw["expression_lock_prompts"], f"{char_loc}.expression_lock_prompts",
            )

        mapped_characters.append(entry)
        by_id[cid] = entry

    if protagonist_id not in by_id:
        raise ValueError(f"{location}.characters 缺少主角 {protagonist_id}。")

    render_parameters: dict[str, object] = {}
    if "visual_style_spec" in bible:
        style_spec = _require_dict(bible, "visual_style_spec", location)
        raw_params = style_spec.get("render_parameters")
        if isinstance(raw_params, dict):
            for key in ("openai_image_model", "openai_image_size", "openai_image_quality", "tts_primary_model"):
                if key in raw_params and isinstance(raw_params[key], str):
                    render_parameters[key] = _require_line(raw_params, key, 120, f"{location}.visual_style_spec.render_parameters")

    bible_meta = {
        "season_id": _require_line(bible, "season_id", 60, location) if "season_id" in bible else "season-01",
        "series_title": _require_line(bible, "series_title", 160, location) if "series_title" in bible else "",
        "track": track,
        "protagonist_id": protagonist_id,
        "render_parameters": render_parameters,
    }
    return bible_meta, mapped_characters, by_id


def _infer_dialogue_emotion(
    spec: dict,
    *,
    silent: bool,
    speaker_char: dict,
    beat_tag: str,
) -> dict[str, object]:
    speech = spec.get("speech") if isinstance(spec.get("speech"), dict) else {}
    explicit = spec.get("dialogue_emotion")
    if explicit is None:
        explicit = spec.get("emotion")
    if explicit is None and isinstance(speech, dict):
        explicit = speech.get("emotion")

    voice_preset = speaker_char.get("voice_preset") if isinstance(speaker_char.get("voice_preset"), dict) else {}
    expressions = (
        speaker_char.get("expression_lock_prompts")
        if isinstance(speaker_char.get("expression_lock_prompts"), dict)
        else {}
    )
    voice_style = str(voice_preset.get("speaking_style_zh") or speaker_char.get("voice_zh") or "")
    openai_voice = str(voice_preset.get("openai_voice") or "")

    if isinstance(explicit, dict):
        tag = _require_line(explicit, "tag", 60, "dialogue_emotion")
        label = _require_line(explicit, "label_zh", 120, "dialogue_emotion") if "label_zh" in explicit else tag
        expr_key = _require_line(explicit, "expression_key", 60, "dialogue_emotion") if "expression_key" in explicit else ""
        expr_en = _require_line(explicit, "expression_prompt_en", 1000, "dialogue_emotion") if "expression_prompt_en" in explicit else ""
        return {
            "tag": tag,
            "label_zh": label,
            "expression_key": expr_key,
            "expression_prompt_en": expr_en,
            "voice_style_zh": voice_style,
            "openai_voice": openai_voice,
            "source": "explicit",
        }
    if isinstance(explicit, str):
        tag = _require_line({"emotion": explicit}, "emotion", 120, "emotion")
        matched = expressions.get(tag) if isinstance(expressions, dict) else None
        return {
            "tag": tag,
            "label_zh": matched["zh"].split("：", 1)[0] if isinstance(matched, dict) else tag,
            "expression_key": tag if isinstance(matched, dict) else "",
            "expression_prompt_en": matched["en"] if isinstance(matched, dict) else "",
            "voice_style_zh": voice_style,
            "openai_voice": openai_voice,
            "source": "explicit",
        }

    haystack = " ".join(
        str(part)
        for part in (
            spec.get("visual", ""),
            spec.get("spoken_text", ""),
            spec.get("continuity", ""),
            spec.get("chatgpt_first_frame_prompt", ""),
            " ".join(spec.get("director_refs", ())) if isinstance(spec.get("director_refs"), list) else "",
        )
    ).casefold()

    matched_key = ""
    for expr_key, keywords in _EXPRESSION_KEYWORDS:
        if expr_key in expressions and any(keyword.casefold() in haystack for keyword in keywords):
            matched_key = expr_key
            break
    if not matched_key and expressions:
        if silent and "high_tension_strain" in expressions:
            matched_key = "high_tension_strain"
        elif beat_tag in ("hook", "cliffhanger") and "shock_revelation" in expressions:
            matched_key = "shock_revelation"
        elif beat_tag == "reversal" and "cold_counter_smirk" in expressions:
            matched_key = "cold_counter_smirk"
        else:
            matched_key = next(iter(expressions))

    if silent:
        expr_entry = expressions.get(matched_key, {}) if matched_key else {}
        return {
            "tag": "silent_action",
            "label_zh": "静默动作蓄力",
            "expression_key": matched_key,
            "expression_prompt_en": expr_entry.get("en", ""),
            "voice_style_zh": "静默无对白，纯环境音与动作张力",
            "openai_voice": "",
            "source": "derived",
        }

    if matched_key and matched_key in expressions:
        expr_entry = expressions[matched_key]
        label_zh = expr_entry["zh"].split("：", 1)[0]
        return {
            "tag": matched_key,
            "label_zh": label_zh,
            "expression_key": matched_key,
            "expression_prompt_en": expr_entry["en"],
            "voice_style_zh": voice_style,
            "openai_voice": openai_voice,
            "source": "derived",
        }

    default_tag, default_label = _BEAT_DEFAULT_EMOTION.get(beat_tag, ("neutral_dialogue", "常规对白"))
    return {
        "tag": default_tag,
        "label_zh": default_label,
        "expression_key": "",
        "expression_prompt_en": "",
        "voice_style_zh": voice_style,
        "openai_voice": openai_voice,
        "source": "derived",
    }


def _extract_sfx_hints(spec: dict, location: str) -> tuple[list[str], str]:
    hints: list[str] = []
    for key in ("sfx_hints", "audio_cues"):
        if key in spec:
            for item in _require_string_list(spec[key], f"{location}.{key}", low=1, high=24, item_limit=200):
                if item not in hints:
                    hints.append(item)

    haystack = " ".join(
        str(part)
        for part in (
            spec.get("scene", ""),
            spec.get("visual", ""),
            spec.get("lighting", ""),
            spec.get("muse_video_prompt", ""),
            " ".join(spec.get("director_refs", ())) if isinstance(spec.get("director_refs"), list) else "",
        )
    ).casefold()
    for label, keywords in _SFX_RULES:
        if any(keyword.casefold() in haystack for keyword in keywords) and label not in hints:
            hints.append(label)
    if not hints:
        hints.append("场景环境底噪与动作拟音")

    video_prompt = str(spec.get("muse_video_prompt", ""))
    ambient_match = re.search(r"(Diegetic ambient[^.]+(?:\.|$))", video_prompt, flags=re.IGNORECASE)
    ambient_note = ambient_match.group(1).strip() if ambient_match else "仅保留写实场景环境音与动作拟音，无生成背景音乐。"
    return hints, ambient_note


def _validate_and_map_shot(
    spec: dict,
    *,
    expected_index: int,
    expected_start: int,
    protagonist_id: str,
    characters_by_id: dict[str, dict],
    draft_name: str,
) -> tuple[dict, int]:
    location = f"{draft_name}.shots[{expected_index - 1}]"
    _reject_unknown_keys(spec, _SHOT_ALLOWED_KEYS, location)
    _require_int(spec.get("shot_id"), f"{location}.shot_id", expected_index, expected_index)
    identity = f"shot-{expected_index:03d}"

    frames = parse_range(spec)
    if frames.start != expected_start:
        raise ValueError(f"{location}.start_frame 必须从帧 {expected_start} 开始连续硬切。")
    _require_int(frames.length, f"{location} 帧长（3–8 秒）", 3 * FPS, 8 * FPS)
    _require_int(spec.get("duration_frames"), f"{location}.duration_frames", frames.length, frames.length)

    muse_seconds = _require_int(
        spec.get("muse_source_seconds"),
        f"{location}.muse_source_seconds",
        (frames.length + FPS - 1) // FPS,
        60,
    )
    if muse_seconds not in (5, 10):
        raise ValueError(f"{location}.muse_source_seconds 须为 5 或 10 秒档位。")

    raw_cast = spec.get("cast_ids")
    if not isinstance(raw_cast, list) or not 0 <= len(raw_cast) <= 3:
        raise ValueError(f"{location}.cast_ids 必须是包含 0 至 3 名角色的数组。")
    cast_ids: list[str] = []
    for idx, cid in enumerate(raw_cast):
        valid_cid = _require_id(cid, f"{location}.cast_ids[{idx}]")
        if valid_cid not in characters_by_id:
            raise ValueError(f"{location}.cast_ids[{idx}] 引用了角色圣经中不存在的角色：{valid_cid}。")
        if valid_cid in cast_ids:
            raise ValueError(f"{location}.cast_ids 存在重复角色：{valid_cid}。")
        cast_ids.append(valid_cid)

    beat_tag = _require_line(spec, "beat_tag", 40, location)
    if beat_tag not in SHOT_TAGS:
        raise ValueError(f"{location}.beat_tag 必须是 {'、'.join(sorted(SHOT_TAGS))} 之一。")

    spoken_text = _require_line(spec, "spoken_text", MAX_CAPTION_CHARS, location, allow_empty=True)
    subtitle_text = _require_line(spec, "subtitle_text", MAX_CAPTION_CHARS, location, allow_empty=True)
    if "speech" not in spec:
        raise ValueError(f"{location}.speech 字段缺失，静默镜头必须显式为 null。")
    if "speaker_id" not in spec:
        raise ValueError(f"{location}.speaker_id 字段缺失，静默镜头必须显式为 null 或空字符串。")

    silent = spoken_text == ""
    raw_speaker = spec.get("speaker_id")
    if silent:
        if subtitle_text != "":
            raise ValueError(f"{location}.subtitle_text 静默镜头必须为空字符串。")
        if spec["speech"] is not None or spec.get("subtitle_start_frame") is not None or spec.get("subtitle_end_frame") is not None:
            raise ValueError(f"{location} 静默镜头的 speech 和字幕起止帧必须为 null。")
        if raw_speaker not in (None, ""):
            raise ValueError(f"{location}.speaker_id 静默镜头必须为 null 或空字符串。")
        dialogue_speaker = cast_ids[0] if cast_ids else protagonist_id
        dialogue = {
            "start_frame": frames.start,
            "end_frame": frames.end,
            "character_id": dialogue_speaker,
            "spoken_text": SILENT_TEXT,
        }
        subtitle = {
            "start_frame": frames.start,
            "end_frame": frames.end,
            "text": SILENT_TEXT,
        }
        spoken_chars = 0
    else:
        if not subtitle_text:
            raise ValueError(f"{location}.subtitle_text 有对白镜头必须提供非空字幕。")
        dialogue_speaker = _require_id(raw_speaker, f"{location}.speaker_id")
        if dialogue_speaker not in characters_by_id:
            raise ValueError(f"{location}.speaker_id 引用了未知角色：{dialogue_speaker}。")
        speech = _require_dict(spec, "speech", location)
        _reject_unknown_keys(speech, _SPEECH_ALLOWED_KEYS, f"{location}.speech")
        voice_frames = parse_range(speech)
        if not frames.contains(voice_frames):
            raise ValueError(f"{location}.speech 帧区间必须完整位于镜头帧区间内。")
        _require_int(speech.get("duration_frames"), f"{location}.speech.duration_frames", voice_frames.length, voice_frames.length)
        expected_lead = voice_frames.start - frames.start
        _require_int(speech.get("lead_frames"), f"{location}.speech.lead_frames", expected_lead, expected_lead)
        _require_int(speech.get("tail_frames"), f"{location}.speech.tail_frames", 0, frames.end - voice_frames.end)
        _require_int(speech.get("chars"), f"{location}.speech.chars", 1, MAX_CAPTION_CHARS)
        rate = speech.get("rate_chars_per_second")
        if type(rate) not in (int, float) or not math.isfinite(rate) or rate <= 0:
            raise ValueError(f"{location}.speech.rate_chars_per_second 必须是有限正数。")
        speech_mode = _require_line(speech, "mode", 40, f"{location}.speech")
        if speech_mode not in SPEECH_MODES:
            raise ValueError(f"{location}.speech.mode 必须是 {'、'.join(sorted(SPEECH_MODES))} 之一。")

        if ("subtitle_start_frame" in spec) != ("subtitle_end_frame" in spec):
            raise ValueError(f"{location} 的 subtitle_start_frame 与 subtitle_end_frame 必须成对出现。")
        caption_frames = (
            FrameRange(spec["subtitle_start_frame"], spec["subtitle_end_frame"])
            if "subtitle_start_frame" in spec else voice_frames
        )
        if not frames.contains(caption_frames):
            raise ValueError(f"{location} 的字幕帧区间必须完整位于镜头帧区间内。")
        dialogue = {
            "start_frame": voice_frames.start,
            "end_frame": voice_frames.end,
            "character_id": dialogue_speaker,
            "spoken_text": spoken_text,
        }
        subtitle = {
            "start_frame": caption_frames.start,
            "end_frame": caption_frames.end,
            "text": subtitle_text,
        }
        spoken_chars = len(spoken_text)

    image_prompt = _require_line(spec, "chatgpt_first_frame_prompt", 16_000, location)
    video_prompt = _require_line(spec, "muse_video_prompt", 16_000, location)
    scene = _require_line(spec, "scene", 512, location)
    visual = _require_line(spec, "visual", 2000, location)
    continuity = _require_line(spec, "continuity", 2000, location)
    shot_size = _require_line(spec, "shot_size", 120, location)
    camera_move = _require_line(spec, "camera_move", 512, location)
    lighting = _require_line(spec, "lighting", 512, location)
    director_refs = _require_string_list(spec.get("director_refs"), f"{location}.director_refs", low=1, high=64, item_limit=120)

    character_anchors: dict[str, dict[str, object]] = {}
    anchor_ids = cast_ids if cast_ids else [dialogue_speaker]
    for cid in anchor_ids:
        char = characters_by_id[cid]
        character_anchors[cid] = {
            "name": char["name"],
            "locked_appearance_en": char["locked_appearance_en"],
            "anatomical_anchors": dict(char.get("anatomical_anchors", {})),
            "color_reference_hex": dict(char.get("color_reference_hex", {})),
        }

    dialogue_emotion = _infer_dialogue_emotion(
        spec,
        silent=silent,
        speaker_char=characters_by_id[dialogue_speaker],
        beat_tag=beat_tag,
    )
    sfx_hints, ambient_audio_note = _extract_sfx_hints(spec, location)

    mapped: dict[str, object] = {
        "id": identity,
        "start_frame": frames.start,
        "end_frame": frames.end,
        "target_frames": frames.length,
        "muse_source_seconds": muse_seconds,
        "beat_tag": beat_tag,
        "character_ids": cast_ids,
        "character_anchors": character_anchors,
        "is_silent": silent,
        "dialogue": dialogue,
        "dialogue_emotion": dialogue_emotion,
        "subtitle": subtitle,
        "sfx_hints": sfx_hints,
        "ambient_audio_note": ambient_audio_note,
        "image_prompt": image_prompt,
        "video_prompt": video_prompt,
        "active_version": "v1",
        "versions": {
            "v1": {
                "audio_path": f"{MOCK_AUDIO}/voice-{identity}.wav",
                "review_status": "pending",
                "review_note": "",
            },
        },
        "scene": scene,
        "visual": visual,
        "continuity": continuity,
        "shot_size": shot_size,
        "camera_move": camera_move,
        "lighting": lighting,
        "director_refs": director_refs,
    }
    if "graphics_post" in spec:
        mapped["graphics_post"] = _require_line(spec, "graphics_post", 2000, location)
    return mapped, spoken_chars


def _validate_reversal_beats(
    draft: dict,
    *,
    shot_ranges: dict[int, FrameRange],
    hook_frame: int | None,
    duration_frames: int,
    draft_name: str,
) -> list[dict]:
    raw_beats = draft.get("reversal_beats")
    if raw_beats is None:
        return []
    if not isinstance(raw_beats, list) or not raw_beats:
        raise ValueError(f"{draft_name}.reversal_beats 必须是非空数组。")
    seen_ids: set[str] = set()
    validated: list[dict] = []
    previous_frame = hook_frame if hook_frame is not None else -1
    for index, raw in enumerate(raw_beats):
        loc = f"{draft_name}.reversal_beats[{index}]"
        if not isinstance(raw, dict):
            raise ValueError(f"{loc} 必须是 JSON 对象。")
        _reject_unknown_keys(raw, _BEAT_ALLOWED_KEYS, loc)
        beat_id = _require_line(raw, "beat_id", 120, loc)
        if beat_id in seen_ids:
            raise ValueError(f"{loc}.beat_id 重复：{beat_id}。")
        seen_ids.add(beat_id)
        shot_num = _require_int(raw.get("shot_id"), f"{loc}.shot_id", 1, len(shot_ranges))
        frame = _require_int(raw.get("frame"), f"{loc}.frame", 0, duration_frames - 1)
        beat_range = shot_ranges[shot_num]
        if not beat_range.start <= frame < beat_range.end:
            raise ValueError(f"{loc}.frame ({frame}) 不在镜头 {shot_num} 帧区间内。")
        if frame <= previous_frame:
            raise ValueError(f"{loc}.frame 必须在钩子帧与前一反转节点之后严格递增。")
        previous_frame = frame
        beat_type = _require_line(raw, "type", 60, loc)
        if beat_type not in BEAT_TYPES:
            raise ValueError(f"{loc}.type 必须是 {'、'.join(sorted(BEAT_TYPES))} 之一。")
        summary = _require_line(raw, "summary", 2000, loc)
        validated.append({
            "beat_id": beat_id,
            "shot_id": f"shot-{shot_num:03d}",
            "frame": frame,
            "type": beat_type,
            "summary": summary,
        })
    return validated


def load_and_validate_bible_episode(
    episode_ref: int | str,
    *,
    bible_root: Path = DEFAULT_BIBLE_ROOT,
    episode_identity: str | None = None,
) -> tuple[dict, dict, str, str]:
    """只读读取并严格校验剧本圣经指定集数，生成合规的 Schema 2 分集清单（不写入磁盘）。"""
    season_dir, bible_path, draft_path, source_ep_id = resolve_bible_paths(bible_root, episode_ref)
    target_id = episode_id(source_ep_id if episode_identity is None else episode_identity)

    bible, bible_bytes = _read_readonly_json(bible_path, MAX_BIBLE_BYTES)
    draft, draft_bytes = _read_readonly_json(draft_path, MAX_DRAFT_BYTES)

    bible_meta, mapped_characters, characters_by_id = _validate_and_map_bible(bible, bible_path)
    draft_name = draft_path.name
    _reject_unknown_keys(draft, _DRAFT_ALLOWED_KEYS, draft_name)
    _require_int(draft.get("schema_version"), f"{draft_name}.schema_version", 1, 1)

    draft_ep_id = _require_id(draft.get("episode_id"), f"{draft_name}.episode_id")
    if draft_ep_id != source_ep_id:
        raise ValueError(f"{draft_name}.episode_id ({draft_ep_id}) 必须与分集目录名 ({source_ep_id}) 一致。")
    if "episode_number" in draft:
        ep_num = _require_int(draft.get("episode_number"), f"{draft_name}.episode_number", 1, 999)
        if f"ep-{ep_num:03d}" != draft_ep_id:
            raise ValueError(f"{draft_name}.episode_number ({ep_num}) 与 episode_id ({draft_ep_id}) 不一致。")

    _require_int(draft.get("fps"), f"{draft_name}.fps", FPS, FPS)
    _require_int(draft.get("width"), f"{draft_name}.width", WIDTH, WIDTH)
    _require_int(draft.get("height"), f"{draft_name}.height", HEIGHT, HEIGHT)
    if draft.get("aspect_ratio") != "16:9":
        raise ValueError(f"{draft_name}.aspect_ratio 必须为 16:9。")

    track = _require_line(draft, "track", 60, draft_name)
    if track != bible_meta["track"]:
        raise ValueError(f"{draft_name}.track ({track}) 与角色圣经 track ({bible_meta['track']}) 不一致。")
    draft_protagonist = _require_id(draft.get("character_id"), f"{draft_name}.character_id")
    if draft_protagonist != bible_meta["protagonist_id"]:
        raise ValueError(f"{draft_name}.character_id ({draft_protagonist}) 与角色圣经主角 ({bible_meta['protagonist_id']}) 不一致。")

    raw_shots = draft.get("shots")
    if not isinstance(raw_shots, list) or not 1 <= len(raw_shots) <= MAX_SHOTS:
        raise ValueError(f"{draft_name}.shots 必须是包含 1 至 {MAX_SHOTS} 个镜头的数组。")

    shots: list[dict] = []
    shot_ranges: dict[int, FrameRange] = {}
    cursor = 0
    total_spoken_chars = 0
    silent_count = 0
    for index, raw_shot in enumerate(raw_shots, start=1):
        if not isinstance(raw_shot, dict):
            raise ValueError(f"{draft_name}.shots[{index - 1}] 必须是 JSON 对象。")
        mapped_shot, spoken_chars = _validate_and_map_shot(
            raw_shot,
            expected_index=index,
            expected_start=cursor,
            protagonist_id=bible_meta["protagonist_id"],
            characters_by_id=characters_by_id,
            draft_name=draft_name,
        )
        shots.append(mapped_shot)
        shot_ranges[index] = FrameRange(mapped_shot["start_frame"], mapped_shot["end_frame"])
        cursor = mapped_shot["end_frame"]
        total_spoken_chars += spoken_chars
        if mapped_shot["is_silent"]:
            silent_count += 1

    _require_int(draft.get("duration_frames"), f"{draft_name}.duration_frames", cursor, cursor)

    metadata: dict[str, object] = {
        "title": _require_line(draft, "title", 160, draft_name),
        "track": track,
        "style": _require_line(draft, "style", 512, draft_name),
    }
    for key, limit in (
        ("golden_hook", 2000), ("midpoint_reversal", 2000), ("cliffhanger", 2000),
        ("prev_episode_bridge", 1000), ("next_episode_tease", 1000),
    ):
        if key in draft:
            metadata[key] = _require_line(draft, key, limit, draft_name)

    for key in ("golden_hook_shot", "midpoint_reversal_shot", "cliffhanger_shot"):
        if key in draft:
            metadata[key] = _require_int(draft.get(key), f"{draft_name}.{key}", 1, len(shots))

    hook_frame: int | None = None
    if "golden_hook_frame" in draft:
        hook_shot_num = metadata.get("golden_hook_shot", 1)
        hook_range = shot_ranges[int(hook_shot_num)]
        hook_frame = _require_int(
            draft.get("golden_hook_frame"),
            f"{draft_name}.golden_hook_frame",
            hook_range.start,
            hook_range.end - 1,
        )
        metadata["golden_hook_frame"] = hook_frame

    if "key_props" in draft:
        raw_props = draft["key_props"]
        if not isinstance(raw_props, list) or len(raw_props) > 32:
            raise ValueError(f"{draft_name}.key_props 必须是道具 ID 数组。")
        seen_props: set[str] = set()
        props: list[str] = []
        for idx, prop in enumerate(raw_props):
            pid = _require_id(prop, f"{draft_name}.key_props[{idx}]")
            if pid in seen_props:
                raise ValueError(f"{draft_name}.key_props 存在重复道具：{pid}。")
            seen_props.add(pid)
            props.append(pid)
        metadata["key_props"] = props

    beats = _validate_reversal_beats(
        draft,
        shot_ranges=shot_ranges,
        hook_frame=hook_frame,
        duration_frames=cursor,
        draft_name=draft_name,
    )
    if beats:
        metadata["reversal_beats"] = beats

    draft_sha256 = hashlib.sha256(draft_bytes.replace(b"\r\n", b"\n")).hexdigest()
    bible_sha256 = hashlib.sha256(bible_bytes.replace(b"\r\n", b"\n")).hexdigest()

    document: dict[str, object] = {
        "schema_version": 2,
        "episode_id": target_id,
        "source_episode_id": source_ep_id,
        **metadata,
        "canvas": {"width": WIDTH, "height": HEIGHT, "fps": FPS},
        "duration_frames": cursor,
        "characters": mapped_characters,
        "shots": shots,
        "bgm": {
            "start_frame": 0,
            "end_frame": cursor,
            "audio_path": f"{MOCK_AUDIO}/bgm.wav",
            "gain": 0.20,
        },
        "source": {
            "format": BIBLE_SOURCE_FORMAT,
            "season_id": bible_meta["season_id"],
            "series_title": bible_meta["series_title"],
            "source_episode_id": source_ep_id,
            "draft_relpath": draft_path.relative_to(season_dir).as_posix(),
            "draft_sha256": draft_sha256,
            "character_bible_relpath": bible_path.relative_to(season_dir).as_posix(),
            "character_bible_sha256": bible_sha256,
            "render_parameters": bible_meta["render_parameters"],
        },
    }

    summary = {
        "episode_id": target_id,
        "source_episode_id": source_ep_id,
        "title": metadata["title"],
        "character_count": len(mapped_characters),
        "shot_count": len(shots),
        "silent_shot_count": silent_count,
        "spoken_chars": total_spoken_chars,
        "duration_frames": cursor,
        "duration_seconds": round(cursor / FPS, 3),
        "draft_sha256": draft_sha256,
        "bible_sha256": bible_sha256,
    }
    return document, summary, draft_sha256, bible_sha256


def _encode_manifest(document: dict) -> bytes:
    raw = (json.dumps(document, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")
    if len(raw) > MAX_MANIFEST_BYTES:
        raise ValueError("生成的 episode.json 超出体积上限。")
    return raw


def _ensure_safe_overwrite_target(manifest: Path) -> None:
    """仅允许覆盖由剧本圣经导入器创建、且尚未产生审片或实弹资产的分集工程。"""
    existing_manifest = data_path(manifest, kind="file")
    try:
        existing_doc = json.loads(existing_manifest.read_bytes().decode("utf-8"))
    except (OSError, UnicodeDecodeError, ValueError) as error:
        raise ValueError(f"无法核验既有分集归属，拒绝覆盖：{error}") from error
    if not isinstance(existing_doc, dict):
        raise ValueError("既有 episode.json 格式异常，拒绝覆盖。")
    source = existing_doc.get("source")
    if not isinstance(source, dict) or source.get("format") != BIBLE_SOURCE_FORMAT:
        raise ValueError("拒绝覆盖非剧本圣经导入器创建的分集工程，请更换目标 episode_id。")
    for shot in existing_doc.get("shots", ()):
        if not isinstance(shot, dict):
            continue
        if shot.get("review_status") not in (None, "pending"):
            raise ValueError("既有分集已包含审片记录，拒绝覆盖导入以防数据丢失。")
        versions = shot.get("versions")
        if isinstance(versions, dict):
            if any(name != "v1" for name in versions):
                raise ValueError("既有分集已包含多版本生产记录，拒绝覆盖导入。")
            v1 = versions.get("v1")
            if isinstance(v1, dict) and (
                v1.get("first_frame_path") or v1.get("video_path") or v1.get("review_status") not in (None, "pending")
            ):
                raise ValueError("既有分集已包含已生成画面或审片记录，拒绝覆盖导入。")


def _publish_mock_wav(path: Path, frames: int, *, silent: bool) -> None:
    """将占位 WAV 先写入同目录临时文件再原子替换目标文件，不破坏原有文件。"""
    checked_target = data_path(path)
    tmp_path = data_path(checked_target.with_name(f".{checked_target.stem}.staging.wav"))
    tmp_path.unlink(missing_ok=True)
    try:
        write_mock_wav(tmp_path, frames, silent=silent)
        data_path(tmp_path, kind="file").replace(checked_target)
    finally:
        tmp_path.unlink(missing_ok=True)


def import_bible_episode(
    layout: DataLayout,
    episode_ref: int | str,
    *,
    bible_root: Path = DEFAULT_BIBLE_ROOT,
    episode_identity: str | None = None,
    overwrite: bool = False,
) -> ImportedBibleEpisode:
    """将 manga-season1-bible 指定集数一键只读导入为本仓标准 Schema 2 Episode 工程。"""
    document, summary, draft_sha256, bible_sha256 = load_and_validate_bible_episode(
        episode_ref,
        bible_root=bible_root,
        episode_identity=episode_identity,
    )
    target_id = str(document["episode_id"])
    manifest = layout.at(EPISODES, target_id, "episode.json")
    raw = _encode_manifest(document)
    _, parsed = _parse_episode(manifest, raw)

    episodes_root = layout.at(EPISODES)
    episodes_root.mkdir(parents=True, exist_ok=True)
    target_dir = data_path(manifest.parent)
    if target_dir.exists():
        if not overwrite:
            raise FileExistsError(f"分集目录已存在，未覆盖：{target_dir}（如需重导请传入 overwrite=True）。")
        # 在渲染共用锁下核验目录归属，仅原子更新导入器拥有的 mock_audio 与 episode.json，绝不整目录删除
        with data_lock(target_dir / ".episode.lock"):
            _ensure_safe_overwrite_target(manifest)
            mock_dir = data_path(target_dir / MOCK_AUDIO)
            mock_dir.mkdir(exist_ok=True)
            expected_wavs = {shot.dialogue.path.name for shot in parsed.shots} | {parsed.bgm.path.name}
            for spec, shot in zip(document["shots"], parsed.shots, strict=True):
                _publish_mock_wav(shot.dialogue.path, shot.dialogue.frames.length, silent=bool(spec["is_silent"]))
            _publish_mock_wav(parsed.bgm.path, parsed.bgm.frames.length, silent=True)
            atomic_write(manifest, raw)
            for leftover in list(mock_dir.iterdir()):
                if leftover.is_file() and leftover.suffix.lower() == ".wav" and leftover.name not in expected_wavs:
                    data_path(leftover, kind="file").unlink(missing_ok=True)
            verified_episode = read_episode(manifest)
    else:
        with new_directory(target_dir):
            data_path(target_dir / MOCK_AUDIO).mkdir()
            for spec, shot in zip(document["shots"], parsed.shots, strict=True):
                write_mock_wav(shot.dialogue.path, shot.dialogue.frames.length, silent=bool(spec["is_silent"]))
            write_mock_wav(parsed.bgm.path, parsed.bgm.frames.length, silent=True)
            atomic_write(manifest, raw)
            verified_episode = read_episode(manifest)

    return ImportedBibleEpisode(
        episode_id=target_id,
        source_episode_id=str(summary["source_episode_id"]),
        manifest_path=manifest,
        episode=verified_episode,
        document=document,
        character_count=int(summary["character_count"]),
        shot_count=int(summary["shot_count"]),
        silent_shot_count=int(summary["silent_shot_count"]),
        spoken_chars=int(summary["spoken_chars"]),
        draft_sha256=draft_sha256,
        bible_sha256=bible_sha256,
    )
