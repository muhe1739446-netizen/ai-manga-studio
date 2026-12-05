import re
from pathlib import Path

from .episode import FPS, HEIGHT, SAMPLE_RATE, SAMPLES_PER_FRAME, WIDTH, Episode, read_episode
from .media import VIDEO_ENCODING, MediaTools, verify_clip, verify_wav
from .paths import EPISODES, DataLayout, json_text, publish_once


FIXTURE_EPISODE = "phase1-five-shot"
FIXTURE_MEDIA = "fixtures_固定测试素材"
PALETTE = ("172A46", "24455D", "24534C", "463058", "6E3B36")


def fixed_document() -> dict:
    character = {"id": "lan", "name": "小岚"}
    timings_and_lines = (
        (144, 12, 94, "The station lights are on.", "车站亮灯了。"),
        (159, 18, 107, "I can see the platform.", "我看见站台了。"),
        (162, 15, 112, "The last train is still here.", "末班车还没走。"),
        (150, 21, 78, "Here is the ticket.", "车票在这儿。"),
        (201, 24, 120, "It is time to go home.", "该回家了。"),
    )
    cursor = 0
    shots = []
    for number, (length, offset, voice_length, spoken, caption) in enumerate(timings_and_lines, 1):
        voice_start = cursor + offset
        voice_bounds = {"start_frame": voice_start, "end_frame": voice_start + voice_length}
        shots.append({
            "id": f"shot-{number:02}",
            "start_frame": cursor,
            "end_frame": cursor + length,
            "video_path": f"{FIXTURE_MEDIA}/shot_{number:02}.mp4",
            "dialogue": {
                **voice_bounds,
                "character_id": character["id"],
                "audio_path": f"{FIXTURE_MEDIA}/dialogue_{number:02}.wav",
                "spoken_text": spoken,
            },
            "subtitle": {**voice_bounds, "text": caption},
        })
        cursor += length
    return {
        "schema_version": 1,
        "episode_id": FIXTURE_EPISODE,
        "canvas": {"width": WIDTH, "height": HEIGHT, "fps": FPS},
        "characters": [character],
        "shots": shots,
        "bgm": {"start_frame": 0, "end_frame": cursor, "audio_path": f"{FIXTURE_MEDIA}/bgm.wav", "gain": 0.20},
    }


def initialize_episode(layout: DataLayout) -> Episode:
    manifest = layout.at(EPISODES, FIXTURE_EPISODE, "episode.json")
    manifest.parent.mkdir(exist_ok=True)

    def write_manifest(path: Path) -> None:
        with path.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(json_text(fixed_document()))

    publish_once(manifest, write_manifest)
    return read_episode(manifest)


def _video(tools: MediaTools, destination: Path, number: int, frames: int, color: str) -> None:
    style = (
        "drawgrid=w=120:h=120:t=1:c=white@0.13,"
        "drawbox=x=148:y=158:w=1624:h=764:color=white@0.4:t=3,"
        f"drawtext=font=Arial:text='SHOT {number:02} / 05':fontsize=120:fontcolor=white:"
        "x=(w-tw)/2:y=(h-th)/2"
    )
    tools.encode("-f", "lavfi", "-i", f"color=c=0x{color}:s={WIDTH}x{HEIGHT}:r={FPS}", "-vf", style,
                 "-frames:v", str(frames), "-an", *VIDEO_ENCODING, str(destination), cwd=destination.parent)
    verify_clip(tools, destination, frames)


def _audio(tools: MediaTools, destination: Path, source: str, filters: str, frames: int) -> None:
    samples = frames * SAMPLES_PER_FRAME
    tools.encode("-f", "lavfi", "-i", source, "-af", f"aresample={SAMPLE_RATE},{filters},atrim=end_sample={samples}",
                 "-ac", "1", "-c:a", "pcm_s16le", str(destination), cwd=destination.parent)
    verify_wav(tools, destination, frames)


def _dialogue(tools: MediaTools, destination: Path, text: str, frames: int) -> None:
    if not re.fullmatch(r"[A-Za-z0-9 ,.?!-]+", text):
        raise ValueError("FFmpeg flite 固定样本只接受英文对白。")
    _audio(tools, destination, f"flite=voice=slt:text='{text}'", "volume=1.25,apad", frames)


def _music(tools: MediaTools, destination: Path, frames: int) -> None:
    source = "aevalsrc=0.16*sin(2*PI*130.81*t)+0.09*sin(2*PI*196*t)+0.07*sin(2*PI*261.63*t)*cos(2*PI*0.4*t)"
    fade_samples = SAMPLE_RATE // 2
    fade_out = frames * SAMPLES_PER_FRAME - fade_samples
    _audio(tools, destination, f"{source}:s={SAMPLE_RATE}",
           f"afade=t=in:ns={fade_samples},afade=t=out:ss={fade_out}:ns={fade_samples}", frames)


def generate_fixtures(tools: MediaTools, layout: DataLayout, episode: Episode) -> None:
    home = layout.at(EPISODES, FIXTURE_EPISODE, FIXTURE_MEDIA)
    assets = [path for shot in episode.shots for path in (shot.path, shot.dialogue.path)] + [episode.bgm.path]
    if any(path.parent != home for path in assets):
        raise ValueError("测试生成器只写入固定分集的素材目录。")
    home.mkdir(exist_ok=True)
    for number, (shot, color) in enumerate(zip(episode.shots, PALETTE, strict=True), 1):
        publish_once(shot.path, lambda path: _video(tools, path, number, shot.frames.length, color))
        voice = shot.dialogue
        publish_once(voice.path, lambda path: _dialogue(tools, path, voice.spoken_text, voice.frames.length))
    publish_once(episode.bgm.path, lambda path: _music(tools, path, episode.bgm.frames.length))
