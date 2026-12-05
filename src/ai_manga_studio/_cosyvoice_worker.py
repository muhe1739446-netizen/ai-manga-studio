"""Internal worker. The launcher supplies a private cache directory and staged weights."""

import json
import os
import sys
import wave
from pathlib import Path


def synthesize(model, lines: list[dict]) -> None:
    for line in lines:
        path = Path(line["output"])
        chunks = model.inference_zero_shot(line["tts_text"], line["prompt_text"], line["prompt_wav"],
                                           zero_shot_spk_id="", stream=False)
        with path.open("xb") as file, wave.open(file, "wb") as wav:
            wav.setparams((1, 2, model.sample_rate, 0, "NONE", "not compressed"))
            for chunk in chunks:
                samples = chunk["tts_speech"].detach().float().cpu().reshape(-1).numpy()
                wav.writeframesraw((samples.clip(-1, 1) * 32767).astype("<i2").tobytes())
            if not wav.getnframes():
                raise ValueError("CosyVoice 没有输出语音样本。")


def main() -> None:
    if not (sys.flags.isolated and sys.flags.no_site and sys.dont_write_bytecode and len(sys.argv) == 2):
        raise RuntimeError("请通过 sync-tts --config 启动独立配音进程。")
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from ai_manga_studio.paths import DATA_ROOT, TTS_CACHE, VOICES, data_path, require_inside
    from ai_manga_studio.tts_isolated import _independent_path, _require_idle
    from ai_manga_studio.windows_activity import protected_activity

    work = data_path(Path.cwd(), kind="dir")
    require_inside(work, DATA_ROOT / TTS_CACHE)
    request_path = data_path(Path(sys.argv[1]), kind="file")
    require_inside(request_path, work)
    if work != Path(os.environ["TEMP"]) or work != Path(os.environ["TMP"]):
        raise RuntimeError("独立配音进程的 TEMP 和 TMP 必须指向专用缓存。")
    job = json.loads(request_path.read_bytes())
    model_dir = data_path(Path(job["model"]), kind="dir")
    require_inside(model_dir, work)
    for line in job["lines"]:
        prompt = data_path(Path(line["prompt_wav"]), kind="file")
        output = data_path(Path(line["output"]))
        require_inside(prompt, DATA_ROOT / VOICES)
        require_inside(output, work)
    _require_idle(lambda: protected_activity(work, launcher_pid=os.getppid()))
    sys.path.extend(str(_independent_path(Path(path), kind="dir")) for path in job["imports"])

    from cosyvoice.cli.cosyvoice import AutoModel

    synthesize(AutoModel(model_dir=str(model_dir)), job["lines"])


if __name__ == "__main__":
    main()
