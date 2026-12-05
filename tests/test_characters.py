import json
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest
from PIL import Image

from src.ai_manga_studio.characters import REFERENCE_ROLES, inspect_image, load_character, register_character
from src.ai_manga_studio.paths import SCRATCH, IsolationError, file_sha256, json_text


def test_character_registration_pins_five_cards(layout, character_draft):
    with pytest.raises(ValueError, match="先登记"):
        load_character(layout, "lan")
    character = register_character(layout, "lan")
    assert character == load_character(layout, "lan") == register_character(layout, "lan")
    assert isinstance(character.references, tuple)
    assert [card.role for card in character.references] == list(REFERENCE_ROLES)
    detail = character.references[3].image
    assert (detail.width, detail.height, detail.format) == (512, 800, "JPEG")
    assert file_sha256(detail.path) == detail.sha256
    document = json.loads(character_draft.read_bytes())
    assert document["references"]["face_detail"]["sha256"] == detail.sha256
    with pytest.raises(FrozenInstanceError):
        detail.sha256 = "different"


def test_changed_reference_bytes_are_not_silently_registered(layout, character_draft):
    original = register_character(layout, "lan")
    persisted = character_draft.read_bytes()
    with Image.new("RGB", (640, 512), "red") as image:
        image.save(original.references[0].image.path)
    for read in (load_character, register_character):
        with pytest.raises(ValueError, match="SHA-256"):
            read(layout, "lan")
    assert character_draft.read_bytes() == persisted


@pytest.mark.parametrize("outside", [r"<AGENT_RUNTIME_DIR>\face.png", "../face.png", r"I:\face.png", "face.png:content"])
def test_cards_cannot_escape_character_directory(layout, character_draft, outside):
    document = json.loads(character_draft.read_bytes())
    document["references"]["front"] = outside
    character_draft.write_text(json_text(document), encoding="utf-8")
    with pytest.raises((ValueError, IsolationError)):
        register_character(layout, "lan")


@pytest.mark.parametrize(("name", "format", "size", "message"), [
    ("fake.png", "JPEG", (1024, 576), "扩展名"),
    ("too-small.webp", "WEBP", (512, 511), "512"),
    ("thumb.jpg", "JPEG", (960, 540), "1024"),
    ("warped.png", "PNG", (1024, 640), "16:9"),
])
def test_against_mislabeled_low_resolution_or_warped_images(layout, name, format, size, message):
    image_path = layout.at(SCRATCH, name)
    with Image.new("RGB", size, "navy") as image:
        image.save(image_path, format=format)
    with pytest.raises(ValueError, match=message):
        inspect_image(image_path, first_frame=True)


@pytest.mark.parametrize("suffix", [".png", ".jpg", ".webp"])
def test_damaged_images_must_decode_entirely(layout, suffix):
    image_path = layout.at(SCRATCH, "damaged" + suffix)
    with Image.new("RGB", (1024, 576), "green") as image:
        image.save(image_path)
    raw = image_path.read_bytes()
    image_path.write_bytes(raw[:len(raw) // 2])
    with pytest.raises(ValueError, match="解码"):
        inspect_image(image_path)


def test_reject_remote_source_without_lstat(monkeypatch):
    monkeypatch.setattr(Path, "lstat", lambda *args: pytest.fail("must reject before checking the forbidden file"))
    with pytest.raises(IsolationError):
        inspect_image(Path(r"<AGENT_RUNTIME_DIR>\frame.png"), first_frame=True)
