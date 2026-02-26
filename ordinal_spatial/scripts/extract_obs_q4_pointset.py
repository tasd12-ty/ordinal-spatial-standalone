#!/usr/bin/env python3
"""
提取 Layer-OBS 的点集级 Q4 可观测上界约束。

本脚本与 `extract_obs_q4.py` 解耦，专用于多点表示：
- 每个物体生成多个点（sparse / dense）
- 输出点级四元关系 `d(p_i,p_j) ? d(p_k,p_l)`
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
        description="Extract Layer-OBS pointset Q4 constraints",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 单文件
  python -m ordinal_spatial.scripts.extract_obs_q4_pointset \\
      --metadata data/metadata/n04_000.json \\
      --output ./results/obs/n04_000_obs_q4_pointset.json \\
      --mode single_view --point-template sparse

  # 批量
  python -m ordinal_spatial.scripts.extract_obs_q4_pointset \\
      --metadata-dir data/metadata \\
      --output ./results/obs/all_obs_q4_pointset.json \\
      --mode multi_view --point-template dense
        """,
    )

    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--metadata", type=str, help="单个 metadata JSON 路径")
    src.add_argument("--metadata-dir", type=str, help="metadata 目录路径")

    parser.add_argument("--output", "-o", type=str, required=True, help="输出 JSON 路径")
    parser.add_argument(
        "--mode",
        type=str,
        default="single_view",
        choices=["single_view", "multi_view"],
        help="观测模式 (default: single_view)",
    )
    parser.add_argument(
        "--point-template",
        type=str,
        default="sparse",
        choices=["sparse", "dense"],
        help="点集模板 (default: sparse)",
    )
    parser.add_argument("--single-view-id", type=str, default="view_0", help="单视角模式使用的 view_id")
    parser.add_argument("--epsilon", type=float, default=0.05, help="判定安全边界")
    parser.add_argument("--max-points", type=int, default=120, help="点总数上限")
    parser.add_argument(
        "--max-constraints-output",
        type=int,
        default=0,
        help="最多保留多少条约束到输出（0 表示不截断）",
    )
    parser.add_argument("--drop-unknown", action="store_true", help="输出时丢弃 unknown")
    parser.add_argument(
        "--cross-object-point-pairs",
        action="store_true",
        help="仅保留跨物体点对",
    )
    parser.add_argument(
        "--disjoint-object-quads",
        action="store_true",
        help="仅保留两组点对物体集合不相交的 Q4",
    )
    parser.add_argument(
        "--no-center",
        action="store_true",
        help="点集不包含中心点",
    )
    parser.add_argument(
        "--no-normalize-2d",
        action="store_true",
        help="不对像素距离做图像对角线归一化",
    )
    parser.set_defaults(align_to_metadata_centers=True)
    parser.add_argument(
        "--align-to-metadata-centers",
        dest="align_to_metadata_centers",
        action="store_true",
        help="将投影点对齐到 metadata 中心像素（默认开启，诊断更稳健）",
    )
    parser.add_argument(
        "--no-align-to-metadata-centers",
        dest="align_to_metadata_centers",
        action="store_false",
        help="关闭投影点到 metadata 中心像素的对齐",
    )
    parser.set_defaults(use_metadata_landmarks=True, metadata_landmarks_visibility_only=True)
    parser.add_argument(
        "--use-metadata-landmarks",
        dest="use_metadata_landmarks",
        action="store_true",
        help="优先使用 metadata 导出的真实 landmarks（默认开启）",
    )
    parser.add_argument(
        "--no-use-metadata-landmarks",
        dest="use_metadata_landmarks",
        action="store_false",
        help="关闭 metadata landmarks，回退为模板点投影",
    )
    parser.add_argument(
        "--metadata-landmarks-visibility-only",
        dest="metadata_landmarks_visibility_only",
        action="store_true",
        help="metadata landmarks 仅使用 visible=True 的点（默认开启）",
    )
    parser.add_argument(
        "--metadata-landmarks-include-occluded",
        dest="metadata_landmarks_visibility_only",
        action="store_false",
        help="metadata landmarks 包含被遮挡点",
    )

    return parser.parse_args()


def _load_json(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _collect_files(meta_dir: Path) -> List[Path]:
    return sorted([p for p in meta_dir.glob("*.json") if p.is_file()])


def main() -> int:
    args = _parse_args()

    from ordinal_spatial.observability import PointSetOBSConfig, PointSetOBSQ4Extractor

    cfg = PointSetOBSConfig(
        mode=args.mode,
        single_view_id=args.single_view_id,
        point_template=args.point_template,
        include_center=not args.no_center,
        epsilon=args.epsilon,
        normalize_2d=not args.no_normalize_2d,
        cross_object_point_pairs=args.cross_object_point_pairs,
        disjoint_object_quads=args.disjoint_object_quads,
        max_points_total=args.max_points,
        max_constraints_output=args.max_constraints_output,
        drop_unknown=args.drop_unknown,
        align_to_metadata_centers=args.align_to_metadata_centers,
        use_metadata_landmarks=args.use_metadata_landmarks,
        metadata_landmarks_visibility_only=args.metadata_landmarks_visibility_only,
    )
    extractor = PointSetOBSQ4Extractor(cfg)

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
