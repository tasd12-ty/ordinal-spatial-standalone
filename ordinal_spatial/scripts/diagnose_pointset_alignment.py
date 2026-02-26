#!/usr/bin/env python3
"""
诊断 pointset 点位与图像前景/边缘的一致性。

输入:
- pointset report 目录（每个场景一个 JSON）
- 图像根目录（single_view 或 multi_view）

输出:
- 控制台摘要
- 可选 JSON 报告
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Diagnose pointset alignment quality")
    p.add_argument("--pointset-dir", required=True, type=str, help="pointset JSON 目录")
    p.add_argument("--images-root", required=True, type=str, help="图像根目录（包含 single_view/multi_view）")
    p.add_argument("--view-id", default="view_0", type=str, help="评估使用的视角 ID")
    p.add_argument("--fg-threshold", default=18.0, type=float, help="前景阈值")
    p.add_argument("--output", default="", type=str, help="可选输出 JSON")
    return p.parse_args()


def _resolve_image(scene_id: str, images_root: Path, view_id: str) -> Path:
    sv = images_root / "single_view" / f"{scene_id}.png"
    if sv.exists():
        return sv
    mv = images_root / "multi_view" / scene_id / f"{view_id}.png"
    return mv


def _image_masks(image_path: Path, fg_threshold: float) -> Tuple[np.ndarray, np.ndarray]:
    arr = np.asarray(Image.open(image_path).convert("RGB")).astype(np.float32)
    h, w, _ = arr.shape
    border = np.concatenate([arr[0], arr[h - 1], arr[:, 0], arr[:, w - 1]], axis=0)
    bg = np.median(border, axis=0)
    diff = np.linalg.norm(arr - bg.reshape(1, 1, 3), axis=2)
    fg = diff > float(fg_threshold)
    edge = np.zeros_like(fg)
    edge[1:-1, 1:-1] = fg[1:-1, 1:-1] & (
        ~(fg[:-2, 1:-1] & fg[2:, 1:-1] & fg[1:-1, :-2] & fg[1:-1, 2:])
    )
    return fg, edge


def _pack(vals: List[float], prefix: str) -> Dict[str, float]:
    if not vals:
        return {
            f"{prefix}_n": 0,
            f"{prefix}_mean": 0.0,
            f"{prefix}_median": 0.0,
            f"{prefix}_p95": 0.0,
            f"{prefix}_max": 0.0,
            f"{prefix}_hit2": 0.0,
            f"{prefix}_hit4": 0.0,
        }
    arr = np.array(vals, dtype=float)
    return {
        f"{prefix}_n": int(len(arr)),
        f"{prefix}_mean": float(arr.mean()),
        f"{prefix}_median": float(np.median(arr)),
        f"{prefix}_p95": float(np.percentile(arr, 95)),
        f"{prefix}_max": float(arr.max()),
        f"{prefix}_hit2": float((arr <= 2.0).mean()),
        f"{prefix}_hit4": float((arr <= 4.0).mean()),
    }


def main() -> int:
    args = _parse_args()
    pointset_dir = Path(args.pointset_dir)
    images_root = Path(args.images_root)
    files = sorted(pointset_dir.glob("*.json"))

    fg_all: List[float] = []
    fg_non_center: List[float] = []
    edge_all: List[float] = []
    edge_non_center: List[float] = []

    for fp in files:
        rep = json.loads(fp.read_text())
        sid = str(rep.get("scene_id", fp.stem))
        img_path = _resolve_image(sid, images_root, args.view_id)
        if not img_path.exists():
            continue
        fg_mask, edge_mask = _image_masks(img_path, fg_threshold=float(args.fg_threshold))
        fgy, fgx = np.where(fg_mask)
        edy, edx = np.where(edge_mask)
        if fgx.size <= 0:
            continue
        fg_pts = np.stack([fgx, fgy], axis=1).astype(np.float32)
        edge_pts = np.stack([edx, edy], axis=1).astype(np.float32) if edx.size > 0 else np.empty((0, 2), dtype=np.float32)

        for p in rep.get("point_index", []):
            uv = p.get("views", {}).get(args.view_id)
            if (not isinstance(uv, list)) or len(uv) < 2:
                continue
            u, v = float(uv[0]), float(uv[1])
            dfg = np.sqrt((fg_pts[:, 0] - u) ** 2 + (fg_pts[:, 1] - v) ** 2).min()
            fg_all.append(float(dfg))
            if str(p.get("tag", "")) != "center":
                fg_non_center.append(float(dfg))

            if edge_pts.shape[0] > 0:
                ded = np.sqrt((edge_pts[:, 0] - u) ** 2 + (edge_pts[:, 1] - v) ** 2).min()
                edge_all.append(float(ded))
                if str(p.get("tag", "")) != "center":
                    edge_non_center.append(float(ded))

    report = {
        "pointset_dir": str(pointset_dir),
        "images_root": str(images_root),
        "view_id": args.view_id,
        "all_points": {
            **_pack(fg_all, "fg"),
            **_pack(edge_all, "edge"),
        },
        "non_center_points": {
            **_pack(fg_non_center, "fg"),
            **_pack(edge_non_center, "edge"),
        },
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))

    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
