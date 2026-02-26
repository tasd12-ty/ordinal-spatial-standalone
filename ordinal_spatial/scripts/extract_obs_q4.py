#!/usr/bin/env python3
"""
提取 Layer-OBS 的 Q4 可观测上界约束。

支持两种输入:
1) 单个 metadata 文件
2) metadata 目录（批量处理）

输出:
- 单文件模式: 一个 report JSON
- 目录模式: 一个列表 JSON，每个元素是一个 scene report
"""

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import List

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract Layer-OBS Q4 constraints",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 单文件
  python -m ordinal_spatial.scripts.extract_obs_q4 \\
      --metadata data/metadata/n03_000.json \\
      --output ./results/obs/n03_000_obs_q4.json \\
      --mode multi_view

  # 批量
  python -m ordinal_spatial.scripts.extract_obs_q4 \\
      --metadata-dir data/metadata \\
      --output ./results/obs/all_obs_q4.json \\
      --mode single_view
        """,
    )

    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--metadata", type=str, help="单个 metadata JSON 路径")
    src.add_argument("--metadata-dir", type=str, help="metadata 目录路径")

    parser.add_argument("--output", "-o", type=str, required=True, help="输出 JSON 路径")

    parser.add_argument(
        "--mode",
        type=str,
        default="multi_view",
        choices=["single_view", "multi_view"],
        help="观测模式 (default: multi_view)",
    )
    parser.add_argument(
        "--layout-level",
        type=str,
        default="center",
        choices=["center"],
        help="布局层级（第一阶段仅支持 center）",
    )
    parser.add_argument("--single-view-id", type=str, default="view_0", help="单视角模式下使用的 view_id")
    parser.add_argument("--epsilon", type=float, default=0.05, help="判定安全边界")
    parser.add_argument("--depth-unc", type=float, default=0.0, help="深度不确定度比例（默认 0）")
    parser.add_argument("--pixel-jitter", type=float, default=0.0, help="像素抖动（默认 0）")
    parser.add_argument("--drop-unknown", action="store_true", help="输出时丢弃 unknown 约束")

    return parser.parse_args()


def _load_json(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _collect_files(meta_dir: Path) -> List[Path]:
    return sorted([p for p in meta_dir.glob("*.json") if p.is_file()])


def main() -> int:
    args = _parse_args()

    from ordinal_spatial.observability import LayerOBSConfig, LayerOBSQ4Extractor

    cfg = LayerOBSConfig(
        mode=args.mode,
        layout_level=args.layout_level,
        epsilon=args.epsilon,
        depth_uncertainty_ratio=args.depth_unc,
        pixel_jitter=args.pixel_jitter,
        drop_unknown=args.drop_unknown,
        single_view_id=args.single_view_id,
    )
    extractor = LayerOBSQ4Extractor(cfg)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if args.metadata:
        meta_path = Path(args.metadata)
        if not meta_path.exists():
            logger.error(f"Metadata file not found: {meta_path}")
            return 1
        report = extractor.extract(_load_json(meta_path))
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(report.to_dict(), f, indent=2, ensure_ascii=False)
        logger.info(f"Saved report -> {out_path}")
        logger.info(f"Stats: {report.stats}")
        return 0

    meta_dir = Path(args.metadata_dir)
    if not meta_dir.exists():
        logger.error(f"Metadata directory not found: {meta_dir}")
        return 1

    files = _collect_files(meta_dir)
    logger.info(f"Found {len(files)} metadata files in {meta_dir}")

    all_reports = []
    for idx, path in enumerate(files, start=1):
        try:
            report = extractor.extract(_load_json(path))
            all_reports.append(report.to_dict())
            if idx % 20 == 0 or idx == len(files):
                logger.info(f"[{idx}/{len(files)}] {path.name} -> {report.stats}")
        except Exception as e:  # noqa: BLE001
            logger.warning(f"[{idx}/{len(files)}] {path.name} failed: {e}")

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(all_reports, f, indent=2, ensure_ascii=False)

    logger.info(f"Saved {len(all_reports)} reports -> {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
