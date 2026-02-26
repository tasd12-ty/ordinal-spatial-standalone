#!/usr/bin/env python3
"""
统一导出两种 OBS 相对约束版本：

1) center 版本：
   - 物体抽象为中心点（对象级）
   - 提取 Q4: d(A,B) ? d(C,D)

2) pointset 扩增版本：
   - 每个物体扩增为多点（可包含顶点模板）
   - 提取点级 Q4: d(p_i,p_j) ? d(p_k,p_l)

说明
----
- 本脚本会在一个输出目录下生成两个子目录：`center/` 与 `pointset/`
- 并生成 `manifest.json` 汇总每个场景的处理状态与统计
- 为避免点级组合爆炸，可用 `--max-objects-pointset` 限制仅对小场景导出扩增版本
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract center + pointset OBS relative constraints",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 单场景
  python -m ordinal_spatial.scripts.extract_obs_dual_versions \
      --metadata results/metadata/n04_000.json \
      --output-dir results/obs_dual_n04_000 \
      --mode single_view \
      --point-template dense

  # 批量（所有场景都导出 center + pointset）
  python -m ordinal_spatial.scripts.extract_obs_dual_versions \
      --metadata-dir results/metadata \
      --output-dir results/obs_dual_all \
      --mode single_view \
      --point-template dense \
      --point-max-constraints-output 2000
        """,
    )

    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--metadata", type=str, help="单个 metadata JSON 路径")
    src.add_argument("--metadata-dir", type=str, help="metadata 目录路径")

    parser.add_argument("--output-dir", "-o", type=str, required=True, help="输出目录")
    parser.add_argument(
        "--mode",
        type=str,
        default="single_view",
        choices=["single_view", "multi_view"],
        help="观测模式（默认: single_view）",
    )
    parser.add_argument("--single-view-id", type=str, default="view_0", help="单视角模式使用的视角 ID")
    parser.add_argument("--max-scenes", type=int, default=0, help="最多处理多少个场景（0 表示不限制）")

    # center 版本配置
    parser.add_argument("--center-epsilon", type=float, default=0.05, help="center 版本判定阈值 epsilon")
    parser.add_argument("--center-drop-unknown", action="store_true", help="center 版本丢弃 unknown")

    # pointset 版本配置
    parser.add_argument(
        "--point-template",
        type=str,
        default="dense",
        choices=["sparse", "dense"],
        help="扩增点模板（dense 含顶点/轮廓点）",
    )
    parser.add_argument("--point-epsilon", type=float, default=0.05, help="pointset 版本判定阈值 epsilon")
    parser.add_argument("--point-max-points", type=int, default=120, help="pointset 点总数上限")
    parser.add_argument(
        "--point-max-constraints-output",
        type=int,
        default=2000,
        help="pointset 最多保留多少条约束到输出（0 表示不截断）",
    )
    parser.add_argument("--point-drop-unknown", action="store_true", help="pointset 版本丢弃 unknown")
    parser.set_defaults(
        point_cross_object_point_pairs=True,
        point_disjoint_object_quads=True,
    )
    parser.add_argument(
        "--point-cross-object-point-pairs",
        dest="point_cross_object_point_pairs",
        action="store_true",
        help="pointset 仅保留跨物体点对（默认开启）",
    )
    parser.add_argument(
        "--point-allow-intra-object-pairs",
        dest="point_cross_object_point_pairs",
        action="store_false",
        help="pointset 允许同物体点对（可能显著增加约束数量）",
    )
    parser.add_argument(
        "--point-disjoint-object-quads",
        dest="point_disjoint_object_quads",
        action="store_true",
        help="pointset 仅保留两组点对所涉物体集合不相交的 Q4（默认开启）",
    )
    parser.add_argument(
        "--point-allow-overlap-object-quads",
        dest="point_disjoint_object_quads",
        action="store_false",
        help="pointset 允许两组点对在物体集合上重叠（可能显著增加约束数量）",
    )
    parser.add_argument(
        "--max-objects-pointset",
        type=int,
        default=0,
        help="仅对物体数 <= 该值的场景导出 pointset（0 表示所有场景都导出）",
    )

    parser.set_defaults(point_align_to_metadata_centers=True)
    parser.add_argument(
        "--point-align-to-metadata-centers",
        dest="point_align_to_metadata_centers",
        action="store_true",
        help="pointset 投影点对齐 metadata 中心（默认开启）",
    )
    parser.add_argument(
        "--no-point-align-to-metadata-centers",
        dest="point_align_to_metadata_centers",
        action="store_false",
        help="pointset 关闭投影点到 metadata 中心对齐",
    )
    parser.set_defaults(
        point_use_metadata_landmarks=True,
        point_metadata_landmarks_visibility_only=True,
    )
    parser.add_argument(
        "--point-use-metadata-landmarks",
        dest="point_use_metadata_landmarks",
        action="store_true",
        help="pointset 优先使用 metadata landmarks（默认开启）",
    )
    parser.add_argument(
        "--point-no-use-metadata-landmarks",
        dest="point_use_metadata_landmarks",
        action="store_false",
        help="pointset 不使用 metadata landmarks，回退模板点",
    )
    parser.add_argument(
        "--point-metadata-landmarks-visibility-only",
        dest="point_metadata_landmarks_visibility_only",
        action="store_true",
        help="pointset 使用 metadata landmarks 时仅保留 visible=True（默认开启）",
    )
    parser.add_argument(
        "--point-metadata-landmarks-include-occluded",
        dest="point_metadata_landmarks_visibility_only",
        action="store_false",
        help="pointset 使用 metadata landmarks 时包含遮挡点",
    )
    return parser.parse_args()


def _load_json(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _collect_files(meta_dir: Path) -> List[Path]:
    return sorted([p for p in meta_dir.glob("*.json") if p.is_file()])


def _save_json(path: Path, data: Dict[str, Any]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def _scene_id(meta: Dict[str, Any], fallback: str) -> str:
    sid = meta.get("scene_id")
    if isinstance(sid, str) and sid:
        return sid
    return fallback


def main() -> int:
    args = _parse_args()
    from ordinal_spatial.observability import (
        LayerOBSConfig,
        LayerOBSQ4Extractor,
        PointSetOBSConfig,
        PointSetOBSQ4Extractor,
    )

    out_root = Path(args.output_dir)
    out_center = out_root / "center"
    out_pointset = out_root / "pointset"
    out_root.mkdir(parents=True, exist_ok=True)

    if args.metadata:
        files = [Path(args.metadata)]
    else:
        meta_dir = Path(args.metadata_dir)
        if not meta_dir.exists():
            logger.error(f"metadata dir not found: {meta_dir}")
            return 1
        files = _collect_files(meta_dir)

    files = [p for p in files if p.exists()]
    if args.max_scenes > 0:
        files = files[: int(args.max_scenes)]
    logger.info(f"processing scenes: {len(files)}")

    center_cfg = LayerOBSConfig(
        mode=args.mode,
        layout_level="center",
        single_view_id=args.single_view_id,
        epsilon=float(args.center_epsilon),
        drop_unknown=bool(args.center_drop_unknown),
    )
    center_extractor = LayerOBSQ4Extractor(center_cfg)

    point_cfg = PointSetOBSConfig(
        mode=args.mode,
        single_view_id=args.single_view_id,
        point_template=args.point_template,
        include_center=True,
        epsilon=float(args.point_epsilon),
        max_points_total=int(args.point_max_points),
        max_constraints_output=int(args.point_max_constraints_output),
        drop_unknown=bool(args.point_drop_unknown),
        cross_object_point_pairs=bool(args.point_cross_object_point_pairs),
        disjoint_object_quads=bool(args.point_disjoint_object_quads),
        align_to_metadata_centers=bool(args.point_align_to_metadata_centers),
        use_metadata_landmarks=bool(args.point_use_metadata_landmarks),
        metadata_landmarks_visibility_only=bool(args.point_metadata_landmarks_visibility_only),
    )
    point_extractor = PointSetOBSQ4Extractor(point_cfg)

    manifest: Dict[str, Any] = {
        "task": "dual_obs_extraction",
        "mode": args.mode,
        "single_view_id": args.single_view_id,
        "center_config": {
            "epsilon": args.center_epsilon,
            "drop_unknown": args.center_drop_unknown,
        },
        "pointset_config": {
            "point_template": args.point_template,
            "epsilon": args.point_epsilon,
            "max_points_total": args.point_max_points,
            "max_constraints_output": args.point_max_constraints_output,
            "drop_unknown": args.point_drop_unknown,
            "cross_object_point_pairs": args.point_cross_object_point_pairs,
            "disjoint_object_quads": args.point_disjoint_object_quads,
            "align_to_metadata_centers": args.point_align_to_metadata_centers,
            "use_metadata_landmarks": args.point_use_metadata_landmarks,
            "metadata_landmarks_visibility_only": args.point_metadata_landmarks_visibility_only,
            "max_objects_pointset": args.max_objects_pointset,
        },
        "scenes": [],
    }

    n_center_ok = 0
    n_point_ok = 0
    n_point_skip = 0
    n_fail = 0

    for idx, path in enumerate(files, start=1):
        try:
            meta = _load_json(path)
            sid = _scene_id(meta, fallback=path.stem)
            n_objects = int(meta.get("n_objects", len(meta.get("objects", []))))

            # center 版本
            center_report = center_extractor.extract(meta).to_dict()
            center_file = out_center / f"{sid}_obs_q4_center.json"
            _save_json(center_file, center_report)
            n_center_ok += 1

            # pointset 扩增版本
            point_rec: Dict[str, Any]
            max_obj_pointset = int(args.max_objects_pointset)
            if max_obj_pointset > 0 and n_objects > max_obj_pointset:
                point_rec = {
                    "status": "skipped",
                    "reason": f"n_objects={n_objects} > max_objects_pointset={max_obj_pointset}",
                }
                n_point_skip += 1
            else:
                point_report = point_extractor.extract(meta).to_dict()
                point_file = out_pointset / f"{sid}_obs_q4_pointset_{args.point_template}.json"
                _save_json(point_file, point_report)
                point_rec = {
                    "status": "ok",
                    "file": str(point_file),
                    "stats": point_report.get("stats", {}),
                }
                n_point_ok += 1

            manifest["scenes"].append(
                {
                    "scene_id": sid,
                    "metadata": str(path),
                    "n_objects": n_objects,
                    "center": {
                        "status": "ok",
                        "file": str(center_file),
                        "stats": center_report.get("stats", {}),
                    },
                    "pointset": point_rec,
                }
            )
            if idx % 10 == 0 or idx == len(files):
                logger.info(f"[{idx}/{len(files)}] {sid}: center=ok, pointset={point_rec['status']}")

        except Exception as e:  # noqa: BLE001
            n_fail += 1
            manifest["scenes"].append(
                {
                    "scene_id": path.stem,
                    "metadata": str(path),
                    "status": "failed",
                    "error": str(e),
                }
            )
            logger.warning(f"[{idx}/{len(files)}] failed {path.name}: {e}")

    manifest["summary"] = {
        "n_total": len(files),
        "n_center_ok": n_center_ok,
        "n_point_ok": n_point_ok,
        "n_point_skipped": n_point_skip,
        "n_failed": n_fail,
    }
    _save_json(out_root / "manifest.json", manifest)
    logger.info(f"done -> {out_root}")
    logger.info(f"summary: {manifest['summary']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
