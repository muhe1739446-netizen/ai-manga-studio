import argparse
import sys
from pathlib import Path

from src.ai_manga_studio.draft_importer import import_draft
from src.ai_manga_studio.paths import DataLayout


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="漫剧 Phase 2C 草案导入和离线动态分镜")
    commands = parser.add_subparsers(dest="command", required=True)
    importer = commands.add_parser("import-draft", help="将赛季草案和角色设定映射到新的分集工程")
    importer.add_argument("draft_json", type=Path, metavar="DRAFT_JSON")
    importer.add_argument("episode_id", metavar="EPISODE_ID")
    render = commands.add_parser("render-animatic", help="生成离线动态分镜、字幕和四轨剪映草稿")
    render.add_argument("episode_id", metavar="EPISODE_ID")
    render.add_argument("--mock", action="store_true", required=True, help="使用 CPU 图形分镜与节奏占位 WAV")
    args = parser.parse_args(argv)

    try:
        layout = DataLayout()
        if args.command == "import-draft":
            manifest = import_draft(layout, args.draft_json, args.episode_id)
            print(f"分集已导入 {manifest}")
        else:
            from src.ai_manga_studio.animatic import render_animatic

            output, report = render_animatic(layout, args.episode_id)
            print(f"预演已核验 {report['decoded_video_frames']} 帧\n导出目录 {output}")
        return 0
    except KeyboardInterrupt:
        return 130
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        print(f"操作失败：{error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
