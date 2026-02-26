#!/usr/bin/env python3
"""
可视化 dual OBS 结果（center + pointset）。

输入:
- dual manifest（extract_obs_dual_versions.py 输出）
- metadata / images 根目录

输出:
- 每个场景两张总览图：
  1) center 版本（中心点 + ID + 可选 top-Q4 连线）
  2) pointset 版本（点集 + 近似框 + ID + 可选 top-Q4 连线）
- 一个可视化 manifest 与汇总统计
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image, ImageDraw


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Visualize center + pointset OBS outputs",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python -m ordinal_spatial.scripts.visualize_obs_dual_versions \
      --dual-manifest results/obs_dual_all/manifest.json \
      --images-root results/images \
      --output-dir results/obs_dual_all_vis \
      --view-id view_0
        """,
    )
    parser.add_argument("--dual-manifest", required=True, type=str, help="dual 提取结果 manifest 路径")
    parser.add_argument("--images-root", default="results/images", type=str, help="图像根目录")
    parser.add_argument("--output-dir", required=True, type=str, help="可视化输出目录")
    parser.add_argument("--view-id", default="view_0", type=str, help="使用的视角 ID")
    parser.add_argument("--max-scenes", default=0, type=int, help="最多可视化多少场景（0=全部）")
    parser.add_argument("--center-max-lines", default=0, type=int, help="center 图最多绘制多少条 Q4 连线（0=不绘制）")
    parser.add_argument("--pointset-max-lines", default=0, type=int, help="pointset 图最多绘制多少条 Q4 连线（0=不绘制）")
    parser.add_argument("--draw-point-labels", action="store_true", help="pointset 是否绘制点标签（默认关闭）")
    return parser.parse_args()


def _load_json(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _save_json(path: Path, data: Dict[str, Any]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def _hex_color(seed: str) -> Tuple[int, int, int]:
    x = abs(hash(seed))
    return (
        60 + (x % 160),
        60 + ((x // 17) % 160),
        60 + ((x // 29) % 160),
    )


def _point_short_label(point_id: str) -> str:
    try:
        oid, rest = point_id.split("::", 1)
        idx, tag = rest.split(":", 1)
        obj_num = oid.split("_")[-1]
        tag_short = (
            tag.replace("plus", "p")
            .replace("minus", "m")
            .replace("center", "c")
            .replace("rim_", "r")
        )
        return f"o{obj_num}:{idx}:{tag_short}"
    except Exception:  # noqa: BLE001
        return point_id


def _resolve_image_path(scene_id: str, view_id: str, images_root: Path) -> Optional[Path]:
    sv = images_root / "single_view" / f"{scene_id}.png"
    if sv.exists():
        return sv
    mv = images_root / "multi_view" / scene_id / f"{view_id}.png"
    if mv.exists():
        return mv
    return None


def _decidable_margin(c: Dict[str, Any]) -> float:
    comp = c.get("comparator", "unknown")
    if comp == "<":
        return float(-c.get("delta_max", 0.0))
    if comp == ">":
        return float(c.get("delta_min", 0.0))
    return 0.0


def _top_constraints(q4: List[Dict[str, Any]], k: int) -> List[Dict[str, Any]]:
    if k <= 0:
        return []
    items = list(q4)
    items.sort(
        key=lambda x: (
            0 if x.get("comparator") in {"<", ">"} else 1,
            -_decidable_margin(x),
        )
    )
    return items[:k]


def _draw_center_overview(
    image: Image.Image,
    center_report: Dict[str, Any],
    view_id: str,
    max_lines: int,
) -> Image.Image:
    canvas = image.copy().convert("RGB")
    dr = ImageDraw.Draw(canvas)

    obj_uv: Dict[str, Tuple[float, float]] = {}
    for rec in center_report.get("object_index", []):
        oid = str(rec.get("id", "obj"))
        views = rec.get("views", {})
        uv = views.get(view_id)
        if not isinstance(uv, list) or len(uv) < 2:
            continue
        x, y = float(uv[0]), float(uv[1])
        obj_uv[oid] = (x, y)
        col = _hex_color(oid)
        r = 4.0
        dr.ellipse([x - r, y - r, x + r, y + r], fill=(255, 0, 0), outline=(255, 255, 255), width=1)
        dr.text((x + 5, y - 10), oid, fill=col)

    for c in _top_constraints(center_report.get("q4", []), max_lines):
        p1 = c.get("pair1", [])
        p2 = c.get("pair2", [])
        if len(p1) != 2 or len(p2) != 2:
            continue
        if any(pid not in obj_uv for pid in [p1[0], p1[1], p2[0], p2[1]]):
            continue
        a, b = obj_uv[p1[0]], obj_uv[p1[1]]
        c1, d = obj_uv[p2[0]], obj_uv[p2[1]]
        dr.line([a[0], a[1], b[0], b[1]], fill=(255, 215, 0), width=2)
        dr.line([c1[0], c1[1], d[0], d[1]], fill=(0, 220, 255), width=2)

    title = f"center | q4_total={center_report.get('stats', {}).get('n_q4_total', 0)}"
    dr.rectangle([6, 6, min(canvas.width - 6, 6 + 10 * len(title)), 24], fill=(0, 0, 0))
    dr.text((10, 9), title, fill=(255, 255, 255))
    return canvas


def _build_point_maps(report: Dict[str, Any]) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Dict[str, List[float]]]]:
    by_id: Dict[str, Dict[str, Any]] = {}
    by_view: Dict[str, Dict[str, List[float]]] = {}
    for p in report.get("point_index", []):
        pid = p.get("id")
        if not pid:
            continue
        by_id[pid] = p
        views = p.get("views", {})
        if isinstance(views, dict):
            for vid, uvz in views.items():
                if not isinstance(uvz, list) or len(uvz) < 2:
                    continue
                by_view.setdefault(str(vid), {})[pid] = [
                    float(uvz[0]),
                    float(uvz[1]),
                    float(uvz[2] if len(uvz) > 2 else 0.0),
                ]
    return by_id, by_view


def _collect_object_boxes(
    by_id: Dict[str, Dict[str, Any]],
    view_points: Dict[str, List[float]],
    pad: float = 4.0,
) -> Dict[str, Tuple[float, float, float, float]]:
    obj_uvs: Dict[str, List[Tuple[float, float]]] = {}
    for pid, uvz in view_points.items():
        oid = str(by_id.get(pid, {}).get("object_id", ""))
        if not oid:
            continue
        obj_uvs.setdefault(oid, []).append((float(uvz[0]), float(uvz[1])))

    out: Dict[str, Tuple[float, float, float, float]] = {}
    for oid, pts in obj_uvs.items():
        us = [p[0] for p in pts]
        vs = [p[1] for p in pts]
        out[oid] = (min(us) - pad, min(vs) - pad, max(us) + pad, max(vs) + pad)
    return out


def _draw_pointset_overview(
    image: Image.Image,
    pointset_report: Dict[str, Any],
    view_id: str,
    draw_point_labels: bool,
    max_lines: int,
) -> Image.Image:
    canvas = image.copy().convert("RGB")
    dr = ImageDraw.Draw(canvas)
    by_id, by_view = _build_point_maps(pointset_report)
    view_points = by_view.get(view_id, {})

    boxes = _collect_object_boxes(by_id, view_points)
    for oid, (x1, y1, x2, y2) in boxes.items():
        col = _hex_color(oid)
        dr.rectangle([x1, y1, x2, y2], outline=col, width=2)
        dr.text((x1 + 2, max(0.0, y1 - 14)), oid, fill=col)

    for pid, uvz in view_points.items():
        x, y = float(uvz[0]), float(uvz[1])
        oid = str(by_id.get(pid, {}).get("object_id", "obj"))
        col = _hex_color(oid)
        r = 2.2
        dr.ellipse([x - r, y - r, x + r, y + r], fill=col, outline=(255, 255, 255), width=1)
        if draw_point_labels:
            dr.text((x + 3, y + 1), _point_short_label(pid), fill=col)

    for c in _top_constraints(pointset_report.get("q4", []), max_lines):
        p1 = c.get("pair1", [])
        p2 = c.get("pair2", [])
        if len(p1) != 2 or len(p2) != 2:
            continue
        if any(pid not in view_points for pid in [p1[0], p1[1], p2[0], p2[1]]):
            continue
        a, b = view_points[p1[0]], view_points[p1[1]]
        c1, d = view_points[p2[0]], view_points[p2[1]]
        dr.line([a[0], a[1], b[0], b[1]], fill=(255, 215, 0), width=2)
        dr.line([c1[0], c1[1], d[0], d[1]], fill=(0, 220, 255), width=2)

    st = pointset_report.get("stats", {})
    title = f"pointset | q4_total={st.get('n_q4_total', 0)} output={st.get('n_q4_output', st.get('n_q4_total', 0))}"
    dr.rectangle([6, 6, min(canvas.width - 6, 6 + 10 * len(title)), 24], fill=(0, 0, 0))
    dr.text((10, 9), title, fill=(255, 255, 255))
    return canvas


def main() -> int:
    args = _parse_args()
    dual_manifest = _load_json(Path(args.dual_manifest))
    images_root = Path(args.images_root)
    out_root = Path(args.output_dir)
    out_center = out_root / "center"
    out_pointset = out_root / "pointset"
    out_center.mkdir(parents=True, exist_ok=True)
    out_pointset.mkdir(parents=True, exist_ok=True)

    scenes = dual_manifest.get("scenes", [])
    if args.max_scenes > 0:
        scenes = scenes[: int(args.max_scenes)]

    vis_manifest: Dict[str, Any] = {
        "source_manifest": str(Path(args.dual_manifest)),
        "view_id": args.view_id,
        "n_scenes": len(scenes),
        "scenes": [],
    }

    n_center_ok = 0
    n_pointset_ok = 0
    center_q4_total = 0
    point_q4_total = 0
    point_q4_output = 0

    for rec in scenes:
        sid = str(rec.get("scene_id", "scene"))
        img_path = _resolve_image_path(sid, args.view_id, images_root)
        if img_path is None or (not img_path.exists()):
            vis_manifest["scenes"].append(
                {
                    "scene_id": sid,
                    "status": "missing_image",
                    "image_path": str(img_path) if img_path else "",
                }
            )
            continue

        img = Image.open(img_path).convert("RGB")
        out_rec: Dict[str, Any] = {
            "scene_id": sid,
            "image_path": str(img_path),
            "center": {"status": "missing"},
            "pointset": {"status": "missing"},
        }

        center_meta = rec.get("center", {})
        if center_meta.get("status") == "ok":
            cp = Path(center_meta["file"])
            if cp.exists():
                center_report = _load_json(cp)
                cimg = _draw_center_overview(
                    image=img,
                    center_report=center_report,
                    view_id=args.view_id,
                    max_lines=int(args.center_max_lines),
                )
                cf = out_center / f"{sid}_{args.view_id}_center.png"
                cimg.save(cf)
                out_rec["center"] = {
                    "status": "ok",
                    "file": str(cf),
                    "stats": center_report.get("stats", {}),
                }
                n_center_ok += 1
                center_q4_total += int(center_report.get("stats", {}).get("n_q4_total", 0))

        point_meta = rec.get("pointset", {})
        if point_meta.get("status") == "ok":
            pp = Path(point_meta["file"])
            if pp.exists():
                point_report = _load_json(pp)
                pimg = _draw_pointset_overview(
                    image=img,
                    pointset_report=point_report,
                    view_id=args.view_id,
                    draw_point_labels=bool(args.draw_point_labels),
                    max_lines=int(args.pointset_max_lines),
                )
                pf = out_pointset / f"{sid}_{args.view_id}_pointset.png"
                pimg.save(pf)
                pst = point_report.get("stats", {})
                out_rec["pointset"] = {
                    "status": "ok",
                    "file": str(pf),
                    "stats": pst,
                }
                n_pointset_ok += 1
                point_q4_total += int(pst.get("n_q4_total", 0))
                point_q4_output += int(pst.get("n_q4_output", pst.get("n_q4_total", 0)))
            else:
                out_rec["pointset"] = {"status": "missing_report", "file": str(pp)}
        elif point_meta.get("status") == "skipped":
            out_rec["pointset"] = {"status": "skipped", "reason": point_meta.get("reason", "")}

        vis_manifest["scenes"].append(out_rec)

    vis_manifest["summary"] = {
        "n_scenes": len(scenes),
        "n_center_visualized": n_center_ok,
        "n_pointset_visualized": n_pointset_ok,
        "center_q4_total_sum": center_q4_total,
        "pointset_q4_total_sum": point_q4_total,
        "pointset_q4_output_sum": point_q4_output,
    }
    _save_json(out_root / "manifest.json", vis_manifest)
    print(f"[OK] visualized scenes={len(scenes)} -> {out_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
