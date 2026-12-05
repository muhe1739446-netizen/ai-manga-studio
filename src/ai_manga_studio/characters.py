import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from .episode import HEIGHT, IMAGE_MIME_TYPES, WIDTH, media_path, shot_id, text_field
from .paths import CHARACTERS, DataLayout, atomic_write, data_lock, data_path, json_text


REFERENCE_ROLES = ("front", "side", "back", "face_detail", "outfit_detail")
IMAGE_FORMATS = {".png": "PNG", ".jpg": "JPEG", ".jpeg": "JPEG", ".webp": "WEBP"}


@dataclass(frozen=True)
class ImageSummary:
    path: Path
    format: str
    width: int
    height: int
    sha256: str


@dataclass(frozen=True)
class ReferenceCard:
    role: str
    image: ImageSummary


@dataclass(frozen=True)
class CharacterSummary:
    character_id: str
    name: str
    outfit: str
    references: tuple[ReferenceCard, ...]


def inspect_image(path: Path, *, first_frame: bool = False) -> ImageSummary:
    path = data_path(path, kind="file")
    from PIL import Image

    expected = IMAGE_FORMATS.get(path.suffix.lower())
    if expected is None:
        raise ValueError(f"图像扩展名必须是 PNG、JPEG 或 WebP：{path}")
    with path.open("rb") as file:
        try:
            with Image.open(file, formats=("PNG", "JPEG", "WEBP")) as image:
                if image.format != expected or getattr(image, "n_frames", 1) != 1:
                    raise ValueError(f"图像必须是与扩展名一致的单帧 {expected}：{path}")
                width, height = image.size
                if min(width, height) < 512:
                    raise ValueError(f"图像宽高都必须至少为 512 像素：{path}")
                if Image.MAX_IMAGE_PIXELS is not None and width * height > Image.MAX_IMAGE_PIXELS:
                    raise ValueError(f"图像像素数过大：{path}")
                image.verify()
            file.seek(0)
            with Image.open(file, formats=(expected,)) as image:
                image.load()
                if image.getexif().get(274) in (5, 6, 7, 8):
                    width, height = height, width
        except (OSError, SyntaxError, Image.DecompressionBombError) as error:
            raise ValueError(f"无法完整解码图像：{path}") from error
        if first_frame and (width < 1024 or abs(width * HEIGHT - height * WIDTH) * 100 > height * WIDTH):
            raise ValueError(f"首帧须宽 ≥ 1024 像素，宽高比须在 16:9 的 ±1% 内：{path}")
        file.seek(0)
        return ImageSummary(path, expected, width, height, hashlib.file_digest(file, "sha256").hexdigest())


def _character(path: Path, identity: str, *, registering: bool) -> tuple[dict, CharacterSummary]:
    document = json.loads(data_path(path, kind="file").read_bytes())
    if (not isinstance(document, dict) or type(document.get("schema_version")) is not int
            or document["schema_version"] != 1 or document.get("character_id") != identity):
        raise ValueError("character.json 须使用 schema_version 1，character_id 须与角色目录同名。")
    name, outfit = text_field(document, "name"), text_field(document, "outfit")
    references = document.get("references")
    if not isinstance(references, dict) or references.keys() != set(REFERENCE_ROLES):
        raise ValueError("参考卡须包含 front、side、back、face_detail 和 outfit_detail。")
    cards = []
    for role in REFERENCE_ROLES:
        spec = references[role]
        if isinstance(spec, str) and registering:
            spec = {"path": spec}
        if not isinstance(spec, dict) or ("sha256" not in spec and not registering):
            raise ValueError(f"参考卡 {role} 须先登记 SHA-256。")
        image = inspect_image(media_path(path.parent, text_field(spec, "path"), *IMAGE_MIME_TYPES))
        if "sha256" in spec and spec["sha256"] != image.sha256:
            raise ValueError(f"参考卡 {role} 的 SHA-256 与登记值不符。")
        references[role] = {"path": image.path.relative_to(path.parent).as_posix(), "sha256": image.sha256,
                            "format": image.format, "width": image.width, "height": image.height}
        cards.append(ReferenceCard(role, image))
    if len({card.image.path for card in cards}) != len(cards):
        raise ValueError("角色参考卡须使用各自的文件路径。")
    return document, CharacterSummary(identity, name, outfit, tuple(cards))


def load_character(layout: DataLayout, identity: str) -> CharacterSummary:
    path = layout.at(CHARACTERS, shot_id(identity), "character.json", kind="file")
    return _character(path, identity, registering=False)[1]


def register_character(layout: DataLayout, identity: str) -> CharacterSummary:
    path = layout.at(CHARACTERS, shot_id(identity), "character.json", kind="file")
    with data_lock(path.with_name(".character.lock")):
        document, summary = _character(path, identity, registering=True)
        atomic_write(path, json_text(document).encode("utf-8"))
    return summary
