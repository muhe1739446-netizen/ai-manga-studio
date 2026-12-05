import argparse
import sys
from pathlib import Path

from src.ai_manga_studio.media import MediaTools
from src.ai_manga_studio.paths import DataLayout
from src.ai_manga_studio.ref_analyzer import analyze_ref
from src.ai_manga_studio.review_server import LOOPBACK, ReviewServer
from src.ai_manga_studio.tts_isolated import sync_tts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="漫剧 Phase 2A 拉片、配音和本机审片工具")
    commands = parser.add_subparsers(dest="command", required=True)

    reference = commands.add_parser("analyze-ref", help="分析 refs 中的参考视频并输出故事板")
    reference.add_argument("episode_id", metavar="EPISODE_ID")
    reference.add_argument("filename", nargs="?", metavar="FILENAME", help="refs 中的文件名")
    reference.add_argument("--mode", choices=("scene", "interval"), default="scene")
    reference.add_argument("--interval", type=float, default=2.0, help="固定抽帧间隔，单位为秒")
    reference.add_argument("--scene-threshold", type=float, default=0.30, help="场景变化阈值，范围为 0 到 1")
    reference.add_argument("--max-frames", type=int, default=32, help="总览最大关键帧数，范围为 1 至 64")

    tts = commands.add_parser("sync-tts", help="先配音，实测 WAV 后将帧数回写到分集")
    tts.add_argument("episode_id", metavar="EPISODE_ID")
    mode = tts.add_mutually_exclusive_group(required=True)
    mode.add_argument("--mock", action="store_true", help="生成离线合成音频")
    mode.add_argument("--config", type=Path, help="I 盘数据目录内的独立 CosyVoice 配置文件")
    tts.add_argument("--pre-roll", type=int, default=6, help="每句前的留白帧数")
    tts.add_argument("--post-roll", type=int, default=9, help="每句后的留白帧数")

    review = commands.add_parser("review-server", help="启动本机分集审片台")
    review.add_argument("episode_id", metavar="EPISODE_ID")
    review.add_argument("--host", choices=(LOOPBACK,), default=LOOPBACK)
    review.add_argument("--port", type=int, default=0, help="本机端口，0 表示由系统分配")
    args = parser.parse_args(argv)

    try:
        layout = DataLayout()
        layout.initialize()
        if args.command == "review-server":
            with ReviewServer(layout, args.episode_id, host=args.host, port=args.port) as server:
                print(f"审片台 {server.url} · 分集 {args.episode_id} · Ctrl+C 停止", flush=True)
                server.serve_forever()
            return 0
        tools = MediaTools.detect(layout.root)
        if args.command == "analyze-ref":
            output, report = analyze_ref(layout, tools, args.episode_id, args.filename, mode=args.mode,
                                         interval=args.interval, scene_threshold=args.scene_threshold,
                                         max_frames=args.max_frames)
            print(f"已抽取 {len(report['frames'])} 张关键帧\n拉片目录 {output}")
        else:
            episode = sync_tts(layout, tools, args.episode_id, mock=args.mock, config=args.config,
                               pre_roll=args.pre_roll, post_roll=args.post_roll)
            print(f"分集 {episode.id} 已回写 {len(episode.shots)} 镜、{episode.duration_frames} 帧")
        return 0
    except KeyboardInterrupt:
        return 130
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        print(f"操作失败：{error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
