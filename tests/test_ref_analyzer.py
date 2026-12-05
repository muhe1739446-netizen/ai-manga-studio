import json

import pytest

from src.ai_manga_studio.media import MediaTools
from src.ai_manga_studio.paths import EPISODES
from src.ai_manga_studio.ref_analyzer import analyze_ref


@pytest.fixture
def reference(layout):
    refs = layout.at(EPISODES, "ref-test", "refs")
    refs.mkdir(parents=True)
    tools = MediaTools.detect(refs)
    path = refs / "参考片.mp4"
    tools.encode("-f", "lavfi", "-i", "color=black:s=160x90:r=10:d=1",
                 "-f", "lavfi", "-i", "color=white:s=160x90:r=10:d=1",
                 "-f", "lavfi", "-i", "color=black:s=160x90:r=10:d=1",
                 "-filter_complex", "[0:v][1:v][2:v]concat=n=3:v=1:a=0", "-c:v", "libx264", "-threads:v", "1",
                 str(path), cwd=refs)
    return tools, path


@pytest.mark.parametrize(("mode", "interval", "expected"), [
    ("scene", 0.5, [0.0, 1.0, 2.0]),
    ("interval", 0.5, [0.0, 0.5, 1.0, 1.5, 2.0, 2.5]),
])
def test_extract_decoded_cuts_and_storyboard(layout, reference, mode, interval, expected):
    tools, path = reference
    output, report = analyze_ref(layout, tools, "ref-test", mode=mode, interval=interval)
    assert output.is_relative_to(path.parent.parent)
    assert json.loads((output / "ref_breakdown.json").read_bytes()) == report
    assert report["method"] == mode
    assert report["video"] == {"width": 160, "height": 90, "fps": "10", "duration_seconds": 3.0}
    assert [frame["start_seconds"] for frame in report["frames"]] == expected
    assert [frame["end_seconds"] for frame in report["frames"]] == expected[1:] + [3.0]
    assert all((output / frame["image"]).read_bytes().startswith(b"\xff\xd8") for frame in report["frames"])
    board = tools.probe(output / "storyboard.jpg")["streams"][0]
    assert board["width"] == 320 * min(4, len(expected)) + 24 + 8 * (min(4, len(expected)) - 1)
    assert board["height"] == (204 if len(expected) <= 4 else 392)
    md = (output / "ref_breakdown.md").read_text(encoding="utf-8")
    assert "(storyboard.jpg)" in md and "参考片.mp4" in md and "3.000" in md


def test_reference_traversal_and_storyboard_limit(layout, reference):
    tools, path = reference
    with pytest.raises(ValueError, match="文件名"):
        analyze_ref(layout, tools, "ref-test", "../参考片.mp4")
    _, report = analyze_ref(layout, tools, "ref-test", path.name, mode="interval", interval=0.5, max_frames=2)
    assert report["candidate_count"] == 6
    assert [frame["start_seconds"] for frame in report["frames"]] == [0.0, 2.5]


def test_scene_mode_uses_intervals_when_no_cuts(layout, reference):
    tools, path = reference
    still = path.with_name("静态片.mp4")
    tools.encode("-f", "lavfi", "-i", "color=black:s=160x90:r=10:d=3", "-c:v", "libx264",
                 "-threads:v", "1", str(still), cwd=still.parent)
    _, report = analyze_ref(layout, tools, "ref-test", still.name, mode="scene", interval=1.5)
    assert report["method"] == "interval"
    assert [frame["start_seconds"] for frame in report["frames"]] == [0.0, 1.5]
