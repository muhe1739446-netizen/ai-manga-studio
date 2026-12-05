import hashlib
import math
import os
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from .episode import HEIGHT, WIDTH
from .paths import checked_local_path, data_path


ART_X, ART_Y, ART_WIDTH, ART_HEIGHT = 56, 148, 1248, 704
CAPTION_WIDTH, CAPTION_HEIGHT, CAPTION_Y = 1760, 148, 920
PROGRESS_Y = 888
INK = "#101a24"
PAPER = "#edf4f6"
MUTED = "#a2b7c8"
EDGE = "#335065"


def font_directory() -> Path:
    return checked_local_path(Path(os.environ.get("SystemRoot", r"C:\Windows")) / "Fonts", kind="dir")


@lru_cache(maxsize=16)
def _font(size: int, *, bold: bool = False) -> ImageFont.FreeTypeFont:
    path = checked_local_path(font_directory() / ("msyhbd.ttc" if bold else "msyh.ttc"), kind="file")
    return ImageFont.truetype(str(path), size=size)


def _wrap(text: str, font: ImageFont.FreeTypeFont, width: int) -> list[str]:
    lines, line = [], ""
    for glyph in text:
        if line and font.getlength(line + glyph) > width:
            lines.append(line.rstrip())
            line = ""
        line += glyph
    if line:
        lines.append(line.rstrip())
    return lines


def _fit(text: str, font: ImageFont.FreeTypeFont, width: int, rows: int = 1) -> list[str]:
    lines = _wrap(text, font, width)
    if len(lines) > rows:
        lines = lines[:rows]
        last = lines[-1]
        while font.getlength(last + "…") > width:
            last = last[:-1]
        lines[-1] = last + "…"
    return lines


def _blend(first: tuple[int, int, int], second: tuple[int, int, int], ratio: float) -> tuple[int, ...]:
    return tuple(round(a + (b - a) * ratio) for a, b in zip(first, second, strict=True))


def _palette(scene: str, lighting: str, variation: int) -> tuple[str, tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
    if any(word in scene for word in ("海", "潮", "船", "浪", "堤", "港", "水", "舷", "艇", "钓")):
        theme, dark, light, accent = "water", (7, 25, 42), (58, 120, 133), (161, 239, 209)
    elif any(word in scene for word in ("机", "闸", "轮", "槽", "匣", "炉", "枢", "泵")):
        theme, dark, light, accent = "mechanism", (28, 23, 40), (96, 75, 112), (244, 190, 129)
    elif any(word in scene for word in ("街", "门", "台", "厅", "室", "站", "廊", "廨", "轨", "楼")):
        theme, dark, light, accent = "interior", (17, 20, 41), (69, 81, 122), (170, 217, 237)
    else:
        theme, dark, light, accent = "landscape", (17, 34, 40), (77, 108, 116), (202, 224, 169)
    tint = (172, 105, 62) if any(word in lighting for word in ("暖", "钨", "琥珀", "橙")) else (57, 119, 146)
    return theme, dark, _blend(light, tint, (variation % 4) * 0.13), accent


def shot_size(spec: dict) -> str:
    if "shot_size" in spec:
        return spec["shot_size"]
    visual = spec["visual"]
    if any(word in visual for word in ("特写", "微距", "贴住", "贴着", "贴地", "贴舷", "极近")):
        return "特写"
    if any(word in visual for word in ("拉开", "远景", "全景", "俯瞰", "俯拍")):
        return "全景"
    if any(word in visual for word in ("长焦", "近景", "肩后", "手指")):
        return "近景"
    return "中景"


def _water(draw: ImageDraw.ImageDraw, x: int, y: int, size: int, light: tuple, accent: tuple) -> None:
    for plane in range(5):
        level = y - 104 + plane * 68
        points = [(px, level + round((11 + 5 * plane) * math.sin(px / (69 + 21 * plane) + plane + x / 150)))
                  for px in range(-16, ART_WIDTH + 32, 24)]
        draw.polygon([*points, (ART_WIDTH, ART_HEIGHT), (0, ART_HEIGHT)],
                     fill=_blend(light, (8, 29, 48), (plane + 2) / 8))
        draw.line(points, fill=_blend(light, accent, 0.24 - plane * 0.03), width=2)
    draw.line(((x - size, y + size // 2), (x + size // 4, y - size), (x + size, y - size // 3)),
              fill=accent, width=5)
    draw.ellipse((x + size // 4 - 9, y - size - 9, x + size // 4 + 9, y - size + 9), fill=accent)


def _mechanism(draw: ImageDraw.ImageDraw, x: int, y: int, size: int, light: tuple, accent: tuple) -> None:
    for radius in (size, round(size * 0.67), round(size * 0.36)):
        bounds = (x - radius, y - radius, x + radius, y + radius)
        draw.ellipse(bounds, fill=_blend(light, (10, 23, 34), 0.5), outline=light, width=5)
    for index in range(14):
        angle = index * math.tau / 14
        dx, dy = math.cos(angle), math.sin(angle)
        draw.line(((x + dx * size * 0.74, y + dy * size * 0.74),
                   (x + dx * size * 1.06, y + dy * size * 1.06)), fill=light, width=5)
    draw.arc((x - size, y - size, x + size, y + size), start=215, end=337, fill=accent, width=8)
    draw.line(((x - size // 3, y), (x + size // 4, y)), fill=accent, width=5)


def _interior(draw: ImageDraw.ImageDraw, x: int, y: int, size: int, light: tuple, accent: tuple) -> None:
    for dx in range(-900, 1001, 220):
        draw.line(((x + dx, ART_HEIGHT), (x + dx // 8, y)), fill=light, width=3)
        draw.line(((x + dx, 0), (x + dx // 8, y)), fill=_blend(light, (7, 18, 31), 0.28), width=2)
    for offset in (0.39, 0.68, 1.0, 1.35, 1.75):
        span = round(offset * size)
        draw.rectangle((x - span, y - span, x + span, y + span), outline=light, width=4)
    draw.line(((x - size // 2, y + size // 3), (x + size // 7, y + size // 3),
               (x + size // 7, y - size // 2)), fill=accent, width=5)


def _landscape(draw: ImageDraw.ImageDraw, x: int, y: int, size: int, light: tuple, accent: tuple) -> None:
    for layer in range(4):
        level = y + layer * 80
        points = [(0, level + 42), (x - 340, level - 68), (x - 70, level + 8),
                  (x + 190, level - 101), (ART_WIDTH, level + 26)]
        draw.polygon([*points, (ART_WIDTH, ART_HEIGHT), (0, ART_HEIGHT)],
                     fill=_blend(light, (17, 34, 40), (layer + 1) / 5))
        draw.line(points, fill=light, width=2)
    draw.ellipse((x - size // 2, y - size, x + size // 2, y), outline=accent, width=5)
    draw.line(((x, y), (x, y + size // 3), (x + size, y + size // 2)), fill=accent, width=4)


def make_art(spec: dict, path: Path) -> tuple[int, int, int]:
    digest = hashlib.sha256(f"{spec['id']}\n{spec['scene']}\n{spec['visual']}".encode("utf-8")).digest()
    theme, dark, light, accent = _palette(spec["scene"], spec.get("lighting", ""), digest[1])
    image = Image.new("RGB", (ART_WIDTH, ART_HEIGHT))
    draw = ImageDraw.Draw(image)
    for row in range(ART_HEIGHT):
        ratio = math.sin(row * math.pi / (ART_HEIGHT + 160)) * 0.55
        draw.line((0, row, ART_WIDTH, row), fill=_blend(dark, light, ratio))
    size_label = shot_size(spec)
    size = (202 if "特写" in size_label else 158 if "近" in size_label else 102 if "全" in size_label else 133)
    size += 9 * (digest[2] % 5)
    x = (380 if digest[3] % 2 else 804) + digest[5] % 117
    y = 255 + digest[4] % 152
    subject = {"water": _water, "mechanism": _mechanism, "interior": _interior, "landscape": _landscape}[theme]
    subject(draw, x, y, size, light, accent)

    for offset_x, offset_y in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
        corner_x, corner_y = x + offset_x * size, y + offset_y * size
        draw.line((corner_x - offset_x * 20, corner_y, corner_x, corner_y,
                   corner_x, corner_y - offset_y * 20), fill=accent, width=3)
    image.save(data_path(path))
    return accent


def _note(draw: ImageDraw.ImageDraw, title: str, text: str, y: int, *, rows: int) -> None:
    draw.text((1374, y), title, font=_font(23, bold=True), fill=MUTED)
    font = _font(29)
    for row, line in enumerate(_fit(text, font, 450, rows)):
        draw.text((1374, y + 37 + row * 39), line, font=font, fill=PAPER)


def make_hud(title: str, spec: dict, accent: tuple[int, int, int], path: Path) -> None:
    image = Image.new("RGBA", (WIDTH, HEIGHT), INK)
    draw = ImageDraw.Draw(image)
    draw.rectangle((ART_X - 2, ART_Y - 2, ART_X + ART_WIDTH + 1, ART_Y + ART_HEIGHT + 1), fill=EDGE)
    draw.rectangle((ART_X, ART_Y, ART_X + ART_WIDTH - 1, ART_Y + ART_HEIGHT - 1), fill=(0, 0, 0, 0))
    draw.rectangle((ART_X, 38, ART_X + 7, 111), fill=accent)
    draw.text((78, 29), f"镜头  {spec['id']}", font=_font(47, bold=True), fill=PAPER)
    size_label = "景别  " + shot_size(spec)
    draw.text((82, 86), _fit(size_label, _font(23), 440)[0], font=_font(23), fill=MUTED)
    draw.text((568, 43), _fit(title, _font(40, bold=True), 820)[0], font=_font(40, bold=True), fill=PAPER)
    draw.text((571, 99), "动态分镜  /  离线预演", font=_font(20), fill=MUTED)
    draw.text((1571, 91), "全片时间码  /  30 FPS", font=_font(22), fill=MUTED)
    draw.line((56, 128, 1864, 128), fill=EDGE, width=2)
    draw.rounded_rectangle((1338, 148, 1864, 852), radius=14, fill="#162532", outline=EDGE, width=2)
    _note(draw, "场景", spec["scene"], 176, rows=2)
    _note(draw, "动作", spec["visual"], 296, rows=5)
    _note(draw, "运镜", spec.get("camera_move", "分镜预演"), 550, rows=2)
    _note(draw, "光线", spec.get("lighting", "分镜预演"), 682, rows=2)
    draw.line((ART_X, PROGRESS_Y, ART_X + ART_WIDTH, PROGRESS_Y), fill=EDGE, width=2)
    draw.text((1375, 872), "对白节奏占位" if not spec["is_silent"] else "静默镜头",
              font=_font(23), fill=MUTED)
    image.save(data_path(path))


def make_caption(text: str, path: Path) -> None:
    image = Image.new("RGBA", (CAPTION_WIDTH, CAPTION_HEIGHT))
    draw = ImageDraw.Draw(image)
    for size in (46, 42, 38, 34, 30):
        font = _font(size, bold=True)
        lines = _wrap(text, font, CAPTION_WIDTH - 148)
        if len(lines) <= 2:
            break
    if len(lines) > 2:
        raise ValueError("字幕无法完整排入预演字幕区。")
    height = len(lines) * 56 + 14
    top = (CAPTION_HEIGHT - height) // 2
    box_width = round(max(font.getlength(line) for line in lines)) + 76
    center = CAPTION_WIDTH // 2
    draw.rounded_rectangle((center - box_width // 2, top, center + box_width // 2, top + height),
                           radius=16, fill=(8, 16, 24, 220))
    for row, line in enumerate(lines):
        draw.text((center, top + 8 + row * 56), line, font=font, anchor="mt", fill=PAPER,
                  stroke_width=2, stroke_fill="#101a24")
    image.save(data_path(path))


def camera_motion(spec: dict, frames: int, ordinal: int) -> tuple[str, str, str]:
    camera = spec.get("camera_move", "").lower()
    progress = f"(on/{frames - 1})"
    if any(word in camera for word in ("固定", "锁定", "静止", "locked", "static")):
        return "1", "0", "0"
    if any(word in camera for word in ("拉远", "拉开", "后退", "pull", "zoom out")):
        return f"1.10-0.10*{progress}", "(iw-iw/zoom)*0.5", "(ih-ih/zoom)*0.5"
    if any(word in camera for word in ("推", "前移", "push", "zoom in")):
        return f"1+0.10*{progress}", "(iw-iw/zoom)*0.5", "(ih-ih/zoom)*0.5"
    travel = f"0.18+0.64*{progress}" if ordinal % 2 else f"0.82-0.64*{progress}"
    if any(word in camera for word in ("俯", "仰", "上摇", "下摇", "抬升", "tilt")):
        return "1.08", "(iw-iw/zoom)*0.50", f"(ih-ih/zoom)*({travel})"
    return "1.08", f"(iw-iw/zoom)*({travel})", "(ih-ih/zoom)*0.50"
