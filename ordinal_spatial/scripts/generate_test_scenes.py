#!/usr/bin/env python3
"""
生成用于 LLM 测试的精确控制场景集。

每种物体数量（3-10）各生成指定数量的场景，
每个场景包含完整的 QRR/TRR 约束集。

使用示例：
  uv run python -m ordinal_spatial.scripts.generate_test_scenes \
    --output-dir ./data/test_scenes \
    --min-objects 3 --max-objects 10 \
    --scenes-per-count 10

Generate controlled test scenes for LLM evaluation.
"""

import argparse
import json
import logging
import math
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from ordinal_spatial.dsl.predicates import MetricType
from ordinal_spatial.dsl.schema import ShapeType
from ordinal_spatial.generation.constraint_extractor import (
  ConstraintExtractor,
  ExtractionConfig,
)

logging.basicConfig(
  level=logging.INFO,
  format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

# CLEVR 兼容属性 / CLEVR-compatible properties
SHAPES = ["cube", "sphere", "cylinder"]
COLORS = [
  "gray", "red", "blue", "green",
  "brown", "purple", "cyan", "yellow",
]
MATERIALS = ["rubber", "metal"]
SIZES = {"large": 0.7, "small": 0.35}


def place_objects_clevr_style(
  n_objects: int,
  rng: np.random.Generator,
  placement_range: float = 3.0,
  min_dist: float = 0.25,
  margin: float = 0.40,
  max_retries: int = 200,
) -> List[Dict]:
  """
  使用 CLEVR 风格的放置算法生成物体。

  在 XY 平面上随机放置，Z 轴由物体尺寸决定。
  避免碰撞，属性不重复尽量多样化。

  Place objects using CLEVR-style algorithm on XY plane.
  """
  # 根据物体数量调整放置范围
  if n_objects <= 6:
    placement_range = 3.0
  elif n_objects <= 8:
    placement_range = 3.5
  else:
    placement_range = 4.0

  objects = []
  occupied = []

  for i in range(n_objects):
    shape = SHAPES[rng.integers(len(SHAPES))]
    color = COLORS[rng.integers(len(COLORS))]
    material = MATERIALS[rng.integers(len(MATERIALS))]
    size_name = rng.choice(list(SIZES.keys()))
    size_val = SIZES[size_name]

    # 尝试放置（避免碰撞）
    placed = False
    for _ in range(max_retries):
      x = rng.uniform(-placement_range, placement_range)
      y = rng.uniform(-placement_range, placement_range)

      # 检查边界
      if abs(x) > placement_range - margin:
        continue
      if abs(y) > placement_range - margin:
        continue

      # 检查碰撞
      ok = True
      for ox, oy, os in occupied:
        dist = math.sqrt((x - ox) ** 2 + (y - oy) ** 2)
        if dist < min_dist + size_val + os:
          ok = False
          break

      if ok:
        z = size_val  # 物体底部在地面
        occupied.append((x, y, size_val))
        objects.append({
          "id": f"obj_{i}",
          "shape": shape,
          "color": color,
          "material": material,
          "size": size_name,
          "position_3d": [round(x, 4), round(y, 4), round(z, 4)],
          "position_2d": [0, 0],  # 无相机，占位
          "depth": 0.0,
          "rotation": round(float(rng.uniform(0, 360)), 2),
        })
        placed = True
        break

    if not placed:
      # 放宽约束重试
      x = rng.uniform(-placement_range, placement_range)
      y = rng.uniform(-placement_range, placement_range)
      z = size_val
      objects.append({
        "id": f"obj_{i}",
        "shape": shape,
        "color": color,
        "material": material,
        "size": size_name,
        "position_3d": [round(x, 4), round(y, 4), round(z, 4)],
        "position_2d": [0, 0],
        "depth": 0.0,
        "rotation": round(float(rng.uniform(0, 360)), 2),
      })
      occupied.append((x, y, size_val))

  return objects


def generate_scene(
  scene_id: str,
  n_objects: int,
  tau: float,
  rng: np.random.Generator,
  extractor: ConstraintExtractor,
) -> Dict:
  """
  生成单个场景并提取约束。

  Generate one scene with full constraint extraction.
  """
  objects = place_objects_clevr_style(n_objects, rng)

  # 添加默认相机信息以启用 TRR 提取
  # Add default camera to enable TRR extraction
  scene_dict = {
    "scene_id": scene_id,
    "objects": objects,
    "n_objects": n_objects,
    "tau": tau,
    "views": [{
      "camera": {
        "camera_id": "view_0",
        "position": [8.485, 8.485, 6.0],
        "look_at": [0, 0, 0],
        "fov": 50,
        "azimuth": 45.0,
        "elevation": 30.0,
        "distance": 12.0,
      }
    }],
  }

  # 提取约束
  osd = extractor.extract(scene_dict)

  # 统计
  n_qrr = len(osd.world.qrr)
  n_trr = sum(len(v.trr) for v in osd.views) if osd.views else 0

  # 序列化
  result = {
    "scene_id": scene_id,
    "n_objects": n_objects,
    "tau": tau,
    "objects": objects,
    "constraints": {
      "qrr": [c.model_dump() for c in osd.world.qrr],
      "trr": (
        [c.model_dump() for c in osd.views[0].trr]
        if osd.views else []
      ),
    },
    "stats": {
      "n_qrr": n_qrr,
      "n_trr": n_trr,
    },
  }

  return result


def generate_all_scenes(
  min_objects: int,
  max_objects: int,
  scenes_per_count: int,
  tau: float,
  seed: int,
) -> Dict:
  """
  生成所有场景。

  Generate all scenes: scenes_per_count for each object count.
  """
  rng = np.random.default_rng(seed)

  extractor = ConstraintExtractor(ExtractionConfig(
    tau=tau,
    disjoint_pairs_only=True,
    include_qrr=True,
    include_trr=True,
    metrics=[MetricType.DIST_3D],
  ))

  all_scenes = []
  summary = {}

  for n_obj in range(min_objects, max_objects + 1):
    logger.info(
      f"Generating {scenes_per_count} scenes "
      f"with {n_obj} objects..."
    )
    group = []

    for idx in range(scenes_per_count):
      scene_id = f"n{n_obj:02d}_{idx:03d}"
      scene = generate_scene(scene_id, n_obj, tau, rng, extractor)
      group.append(scene)

    all_scenes.extend(group)

    # 每组统计
    qrr_counts = [s["stats"]["n_qrr"] for s in group]
    trr_counts = [s["stats"]["n_trr"] for s in group]

    from math import comb
    expected_qrr = comb(n_obj, 4) * 3 if n_obj >= 4 else 0
    expected_trr = n_obj * (n_obj - 1) * (n_obj - 2) if n_obj >= 3 else 0

    summary[f"{n_obj}_objects"] = {
      "n_scenes": scenes_per_count,
      "n_objects": n_obj,
      "expected_qrr": expected_qrr,
      "expected_trr": expected_trr,
      "actual_qrr_mean": round(np.mean(qrr_counts), 1),
      "actual_trr_mean": round(np.mean(trr_counts), 1),
    }

    logger.info(
      f"  {n_obj} objects: "
      f"QRR={int(np.mean(qrr_counts))} (expect {expected_qrr}), "
      f"TRR={int(np.mean(trr_counts))} (expect {expected_trr})"
    )

  return {"scenes": all_scenes, "summary": summary}


def main():
  parser = argparse.ArgumentParser(
    description="Generate controlled test scenes for LLM evaluation"
  )
  parser.add_argument(
    "--output-dir", "-o",
    default="./data/test_scenes",
    help="Output directory",
  )
  parser.add_argument(
    "--min-objects", type=int, default=3,
    help="Minimum objects per scene (default: 3)",
  )
  parser.add_argument(
    "--max-objects", type=int, default=10,
    help="Maximum objects per scene (default: 10)",
  )
  parser.add_argument(
    "--scenes-per-count", "-n", type=int, default=10,
    help="Scenes per object count (default: 10)",
  )
  parser.add_argument(
    "--tau", type=float, default=0.10,
    help="Tolerance parameter (default: 0.10)",
  )
  parser.add_argument(
    "--seed", type=int, default=42,
    help="Random seed (default: 42)",
  )

  args = parser.parse_args()

  out_dir = Path(args.output_dir)
  out_dir.mkdir(parents=True, exist_ok=True)

  logger.info("=" * 60)
  logger.info("Test Scene Generation")
  logger.info(f"  Objects: {args.min_objects}-{args.max_objects}")
  logger.info(f"  Scenes per count: {args.scenes_per_count}")
  total = (args.max_objects - args.min_objects + 1) * args.scenes_per_count
  logger.info(f"  Total scenes: {total}")
  logger.info(f"  Tau: {args.tau}")
  logger.info(f"  Seed: {args.seed}")
  logger.info(f"  Output: {out_dir}")
  logger.info("=" * 60)

  result = generate_all_scenes(
    min_objects=args.min_objects,
    max_objects=args.max_objects,
    scenes_per_count=args.scenes_per_count,
    tau=args.tau,
    seed=args.seed,
  )

  # 保存所有场景（单文件）
  all_file = out_dir / "all_scenes.json"
  with open(all_file, "w") as f:
    json.dump(result["scenes"], f, indent=2, ensure_ascii=False)
  logger.info(f"Saved {len(result['scenes'])} scenes -> {all_file}")

  # 按物体数量分组保存
  by_count_dir = out_dir / "by_count"
  by_count_dir.mkdir(exist_ok=True)

  for n_obj in range(args.min_objects, args.max_objects + 1):
    group = [
      s for s in result["scenes"]
      if s["n_objects"] == n_obj
    ]
    group_file = by_count_dir / f"{n_obj}_objects.json"
    with open(group_file, "w") as f:
      json.dump(group, f, indent=2, ensure_ascii=False)

  # 保存单个场景文件（方便逐个测试）
  scenes_dir = out_dir / "scenes"
  scenes_dir.mkdir(exist_ok=True)
  for scene in result["scenes"]:
    scene_file = scenes_dir / f"{scene['scene_id']}.json"
    with open(scene_file, "w") as f:
      json.dump(scene, f, indent=2, ensure_ascii=False)

  # 保存摘要
  summary_file = out_dir / "summary.json"
  summary_data = {
    "config": {
      "min_objects": args.min_objects,
      "max_objects": args.max_objects,
      "scenes_per_count": args.scenes_per_count,
      "tau": args.tau,
      "seed": args.seed,
    },
    "total_scenes": len(result["scenes"]),
    "groups": result["summary"],
  }
  with open(summary_file, "w") as f:
    json.dump(summary_data, f, indent=2, ensure_ascii=False)
  logger.info(f"Summary -> {summary_file}")

  # 打印汇总
  logger.info("")
  logger.info("=" * 60)
  logger.info("Generation Summary")
  logger.info("=" * 60)
  logger.info(f"{'Objects':>8} {'Scenes':>7} {'QRR/scene':>10} {'TRR/scene':>10}")
  logger.info("-" * 40)
  for key, info in result["summary"].items():
    logger.info(
      f"{info['n_objects']:>8} "
      f"{info['n_scenes']:>7} "
      f"{info['actual_qrr_mean']:>10.0f} "
      f"{info['actual_trr_mean']:>10.0f}"
    )

  total_qrr = sum(s["stats"]["n_qrr"] for s in result["scenes"])
  total_trr = sum(s["stats"]["n_trr"] for s in result["scenes"])
  logger.info("-" * 40)
  logger.info(f"{'Total':>8} {len(result['scenes']):>7} {total_qrr:>10} {total_trr:>10}")
  logger.info("")
  logger.info(f"Output directory: {out_dir}")
  logger.info(f"  all_scenes.json    - All {len(result['scenes'])} scenes")
  logger.info(f"  by_count/          - Grouped by object count")
  logger.info(f"  scenes/            - Individual scene files")
  logger.info(f"  summary.json       - Statistics")


if __name__ == "__main__":
  main()
