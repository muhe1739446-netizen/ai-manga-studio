import argparse
import sqlite3
import sys
from dataclasses import asdict
from pathlib import Path

from src.ai_manga_studio.asset_pipeline import AssetPipeline, enqueue_episode, resume_task
from src.ai_manga_studio.browser_runner import PROBE_OWNER, BrowserRunner, check_browser_interlock
from src.ai_manga_studio.characters import register_character
from src.ai_manga_studio.media import MediaTools
from src.ai_manga_studio.paths import DataLayout, json_text
from src.ai_manga_studio.providers import ASSET_KINDS, VIDEO_KIND, MockTransport, probe_muse, read_site_config


def _mode_options(command: argparse.ArgumentParser) -> None:
    mode = command.add_mutually_exclusive_group(required=True)
    mode.add_argument("--mock", action="store_true", help="使用离线 transport 和本机 CPU 素材")
    mode.add_argument("--site-config", type=Path, help="数据根目录内已人工核对的站点配置")
    command.add_argument("--ego-exe", type=Path, help="实体目录中的 ego-browser.exe 绝对路径")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="漫剧 Phase 2B 角色参考、浏览器队列与分集资产生产")
    commands = parser.add_subparsers(dest="command", required=True)
    character = commands.add_parser("register-character", help="验证五张角色参考卡并登记摘要")
    character.add_argument("character_id", metavar="CHARACTER_ID")

    probe = commands.add_parser("probe-site", help="只读检查 Muse 登录与生成选项")
    probe.add_argument("--site", choices=("muse",), required=True)
    probe.add_argument("--confirm-ego-idle", action="store_true", help="人工确认上一轮探测和浏览器脚本已停止")
    _mode_options(probe)

    enqueue = commands.add_parser("enqueue-episode", help="将分集的缺失资产或标红镜头入队")
    enqueue.add_argument("episode_id", metavar="EPISODE_ID")
    enqueue.add_argument("--only-rework", action="store_true", help="仅为当前标红版本建立返工版本")

    run = commands.add_parser("run-queue", help="串行处理 Phase 2B 队列")
    run.add_argument("episode_id", nargs="?", metavar="EPISODE_ID")
    run.add_argument("--only-rework", action="store_true", help="仅处理已入队的返工版本")
    _mode_options(run)

    resume = commands.add_parser("resume-task", help="人工核对后恢复暂停任务")
    resume.add_argument("input_hash", metavar="INPUT_HASH")
    resume.add_argument("--provider-job-id", help="人工确认已存在的服务端任务 ID")
    resume.add_argument("--confirm-ego-idle", action="store_true", help="人工确认异常退出的浏览器轮次已停止")
    args = parser.parse_args(argv)

    try:
        layout = DataLayout()
        layout.initialize()
        if args.command == "register-character":
            summary = register_character(layout, args.character_id)
            print(json_text(_character_output(summary)), end="")
            return 0
        if args.command == "resume-task":
            task = resume_task(layout, args.input_hash, job_id=args.provider_job_id, confirm_ego_idle=args.confirm_ego_idle)
            print(f"任务 {task.input_hash} 已恢复到 {task.status}")
            return 0
        if args.command == "enqueue-episode":
            tasks = enqueue_episode(layout, MediaTools.detect(layout.root), args.episode_id, only_rework=args.only_rework)
            print(f"分集 {args.episode_id} 的队列任务 {len(tasks)} 项")
            for task in tasks:
                print(f"{task.kind} {task.input_hash} {task.status}")
            return 0

        if args.mock and (args.ego_exe or getattr(args, "confirm_ego_idle", False)):
            raise ValueError("--mock 仅使用注入的离线 transport。")
        tools = MediaTools.detect(layout.root) if args.mock or args.command == "run-queue" else None
        runner = BrowserRunner(layout, executable=args.ego_exe, transport=MockTransport(tools) if args.mock else None)
        if args.command == "probe-site":
            sites = read_site_config(args.site_config, VIDEO_KIND, probe_only=True) if args.site_config else {}
            if args.confirm_ego_idle:
                check_browser_interlock(layout, PROBE_OWNER, confirm_idle=True)
            report = probe_muse(layout, runner, sites.get(VIDEO_KIND))
            print(json_text(report), end="")
            return 0 if report["status"] == "ok" else 2

        sites = read_site_config(args.site_config, *ASSET_KINDS) if args.site_config else {}
        outcome = AssetPipeline(layout, tools, runner, sites).run_queue(args.episode_id, only_rework=args.only_rework)
        print(f"本轮已核验并回写 {len(outcome.verified)} 项资产")
        if outcome.stopped is not None:
            task = outcome.stopped
            print(f"队列停在 {task.input_hash} {task.status} {task.pause_reason or outcome.detail or ''}".rstrip())
            if outcome.detail and outcome.detail != task.pause_reason:
                print(outcome.detail)
            return 2 if task.status == "paused" or outcome.detail else 0
        return 0
    except KeyboardInterrupt:
        return 130
    except (OSError, ValueError, RuntimeError, KeyError, sqlite3.Error) as error:
        print(f"操作失败：{error}", file=sys.stderr)
        return 1


def _character_output(summary) -> dict:
    document = asdict(summary)
    for card in document["references"]:
        card["image"]["path"] = str(card["image"]["path"])
    return document


if __name__ == "__main__":
    raise SystemExit(main())
