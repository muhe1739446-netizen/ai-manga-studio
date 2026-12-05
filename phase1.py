import argparse
import sys
from pathlib import Path

from src.ai_manga_studio.draft_bundle import clean, draft_name
from src.ai_manga_studio.episode import episode_id, read_episode
from src.ai_manga_studio.media import MediaTools
from src.ai_manga_studio.paths import EPISODES, DataLayout
from src.ai_manga_studio.pipeline import build_test, install_verified_test, render_episode


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="漫剧 Phase 1 离线分集工具")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--build-test", action="store_true", help="生成固定素材、SRT、MP4 与剪映测试草稿")
    action.add_argument("--render-episode", metavar="EPISODE_ID", help="从现有分集和 I 盘素材生成双输出")
    action.add_argument("--install-test-draft", metavar="RUN_ID", help="安装指定已核验导出的测试草稿")
    action.add_argument("--clean-test-draft", metavar="RUN_ID", help="仅清理指定编号且带本工具安装标记的草稿")
    parser.add_argument("--draft-root", type=Path, help="安装或清理所用的剪映草稿根目录")
    args = parser.parse_args(argv)
    draft_action = args.install_test_draft is not None or args.clean_test_draft is not None
    if draft_action != (args.draft_root is not None):
        parser.error("安装或清理时必须给出 --draft-root，导出时省略该参数。")

    layout = DataLayout()
    try:
        if args.install_test_draft is not None:
            destination = install_verified_test(layout, args.install_test_draft, args.draft_root)
            print(f"已安装 {destination}")
            return 0
        if args.clean_test_draft is not None:
            removed = clean(args.draft_root, args.clean_test_draft)
            print(f"{'已清理' if removed else '目录已不存在'} {draft_name(args.clean_test_draft)}")
            return 0
        if args.build_test:
            export, report = build_test(layout)
        else:
            identity = episode_id(args.render_episode)
            layout.initialize()
            episode = read_episode(layout.at(EPISODES, identity, "episode.json", kind="file"))
            export, report = render_episode(layout, MediaTools.detect(layout.root), episode)
        print(f"导出编号 {report['run_id']}\n导出目录 {export}")
        print(f"MP4 {report['mp4_duration_seconds']} 秒，{report['decoded_video_frames']} 帧，"
              f"剪映 {report['draft_duration_us']} 微秒，绝对误差 {report['absolute_error_frames']:.6f} 帧")
        return 0
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        print(f"操作失败：{error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
