import argparse
import sys
from pathlib import Path

from src.ai_manga_studio.bible_importer import DEFAULT_BIBLE_ROOT, import_bible_episode
from src.ai_manga_studio.budget_guard import DEFAULT_MAX_RETRIES_PER_SHOT, SEASON_ACCOUNT_CAP_USD
from src.ai_manga_studio.media import MediaTools
from src.ai_manga_studio.paths import DataLayout, json_text
from src.ai_manga_studio.real_render import dry_run_quote_episode, estimate_render_cost, render_real_episode


def _shot_list(value: str) -> list[str]:
    shots = [shot.strip() for shot in value.split(",")]
    if not all(shots):
        raise argparse.ArgumentTypeError("镜头列表须为逗号分隔的镜头 ID。")
    return shots


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="漫剧 Phase 3 剧本圣经导入、预算护栏、首帧配音及成片渲染")
    commands = parser.add_subparsers(dest="command", required=True)

    importer = commands.add_parser("import-bible", help="一键只读导入 manga-season1-bible 指定集数为标准分集工程")
    importer.add_argument("episode_ref", help="源集数编号（如 1 或 ep-001）")
    importer.add_argument("--episode-id", help="目标分集 ID（默认与源集同名，如 ep-001）")
    importer.add_argument("--bible-root", type=Path, default=DEFAULT_BIBLE_ROOT, help="剧本圣经根目录路径")
    importer.add_argument("--overwrite", action="store_true", help="若目标分集已存在则覆盖重新导入")

    quote = commands.add_parser("quote", help="离线 Dry-Run 精算分集实弹报价单并校验预算上限")
    quote.add_argument("episode_id")
    quote.add_argument("--max-budget-usd", type=float, default=float(SEASON_ACCOUNT_CAP_USD), help="单集/本次预算上限（美元）")
    quote.add_argument("--image-model", help="图像生成模型（默认使用分集参数或 gpt-image-2.6-flare）")
    quote.add_argument("--image-size", help="图像分辨率（如 1536x1024）")
    quote.add_argument("--image-quality", help="图像质量档位（low / medium / high）")
    quote.add_argument("--tts-model", help="TTS 语音模型（如 gpt-4o-mini-tts / tts-1 / CosyVoice2-0.5B）")
    quote.add_argument("--max-retries-per-shot", type=int, default=DEFAULT_MAX_RETRIES_PER_SHOT, help="单镜头最大重试次数硬锁")
    quote.add_argument("--retry-buffer", type=float, help="常规重做余量系数（默认 1.15）")
    quote.add_argument("--muse-usd-per-second", type=float, default=0.0, help="可选 Muse 图生视频每秒费率（美元）")
    quote.add_argument("--shots", type=_shot_list)
    quote.add_argument("--force-shots", type=_shot_list, default=())

    render = commands.add_parser("render", help="生成镜头素材并合成分集（支持预算硬熔断、断点续跑与离线试跑）")
    render.add_argument("episode_id")
    modes = render.add_mutually_exclusive_group()
    modes.add_argument("--mock", dest="mode", action="store_const", const="mock", help="离线生成占位素材")
    modes.add_argument("--live", dest="mode", action="store_const", const="live", help="调用配置的 OpenAI API")
    modes.add_argument(
        "--dry-run-offline",
        dest="dry_run_offline",
        action="store_true",
        help="绝对零自费：离线用本地占位素材完整跑出剪映草稿并输出实弹精算报价单",
    )
    render.add_argument("--dry-run", action="store_true", help="仅计算缓存命中与预计费用")
    render.add_argument("--from-bible", metavar="EPISODE_REF", help="渲染前先只读导入剧本圣经指定集数（如 1 或 ep-001）")
    render.add_argument("--bible-root", type=Path, default=DEFAULT_BIBLE_ROOT, help="剧本圣经根目录路径")
    render.add_argument("--overwrite-import", action="store_true", help="配合 --from-bible 时允许覆盖已导入分集")
    render.add_argument("--max-budget-usd", type=float, help="实弹模式预算硬上限（美元），触顶立刻熔断绝不透支")
    render.add_argument("--max-retries-per-shot", type=int, default=None, help="单镜头最大重试次数硬锁（默认 2）")
    render.add_argument("--image-size", help="图像分辨率（如 1536x1024）")
    render.add_argument("--image-quality", help="图像质量档位（low / medium / high）")
    render.add_argument("--proxy", metavar="URL")
    render.add_argument("--shots", type=_shot_list)
    render.add_argument("--force-shots", type=_shot_list, default=())
    render.add_argument("--fallback-missing", action="store_true")
    render.add_argument("--skip-compose", action="store_true")

    estimate = commands.add_parser("estimate", help="估算分集待生成素材的 API 费用")
    estimate.add_argument("episode_id")
    estimate.add_argument("--proxy", metavar="URL")
    args = parser.parse_args(argv)

    layout = DataLayout()
    try:
        if args.command == "import-bible":
            imported = import_bible_episode(
                layout,
                args.episode_ref,
                bible_root=args.bible_root,
                episode_identity=args.episode_id,
                overwrite=args.overwrite,
            )
            result = {
                "episode_id": imported.episode_id,
                "source_episode_id": imported.source_episode_id,
                "manifest_path": str(imported.manifest_path),
                "character_count": imported.character_count,
                "shot_count": imported.shot_count,
                "silent_shot_count": imported.silent_shot_count,
                "spoken_chars": imported.spoken_chars,
                "duration_frames": imported.episode.duration_frames,
                "draft_sha256": imported.draft_sha256,
                "bible_sha256": imported.bible_sha256,
            }
        elif args.command == "quote":
            result = dry_run_quote_episode(
                layout,
                args.episode_id,
                max_budget_usd=args.max_budget_usd,
                image_model=args.image_model,
                image_size=args.image_size,
                image_quality=args.image_quality,
                tts_model=args.tts_model,
                max_retries_per_shot=args.max_retries_per_shot,
                retry_buffer_ratio=args.retry_buffer,
                muse_usd_per_second=args.muse_usd_per_second,
                shots=args.shots,
                force_shots=args.force_shots,
            )
        elif args.command == "estimate" or args.dry_run:
            result = estimate_render_cost(
                layout, args.episode_id, mode="live" if args.command == "estimate" else args.mode or "mock",
                proxy=args.proxy,
                shots=getattr(args, "shots", None), force_shots=getattr(args, "force_shots", ()),
            )
        else:
            if args.from_bible:
                import_bible_episode(
                    layout,
                    args.from_bible,
                    bible_root=args.bible_root,
                    episode_identity=args.episode_id,
                    overwrite=args.overwrite_import,
                )
            output, report = render_real_episode(
                layout,
                MediaTools.detect(layout.root),
                args.episode_id,
                mode=args.mode or "mock",
                proxy=args.proxy,
                shots=args.shots,
                force_shots=args.force_shots,
                fallback_missing=args.fallback_missing,
                skip_compose=args.skip_compose,
                max_budget_usd=args.max_budget_usd,
                max_retries_per_shot=args.max_retries_per_shot,
                image_size=args.image_size,
                image_quality=args.image_quality,
                dry_run_offline=bool(args.dry_run_offline),
            )
            result = {"export": str(output), "report": report} if output else report
        print(json_text(result), end="")
        return 0
    except KeyboardInterrupt:
        return 130
    except (OSError, ValueError, RuntimeError) as error:
        print(f"操作失败：{error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
