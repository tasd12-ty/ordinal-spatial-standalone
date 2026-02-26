#!/usr/bin/env python3
"""
可视化 Layer-OBS 点集级 Q4 结果。

输入:
- metadata JSON（用于 scene_id / view_id / 图像定位）
- pointset Q4 report JSON（由 extract_obs_q4_pointset.py 生成）

输出:
1) 每个视角一张点位总览图:
   - 物体框（由该物体点集投影范围近似）
   - 物体 ID
   - 点位与点标签
2) 每个视角若干张 Q4 对比图:
   - 高亮 pair1 / pair2 两条距离连线
   - 显示 comparator 与 delta 区间
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image, ImageDraw
import numpy as np


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Visualize pointset Q4 observability report",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python -m ordinal_spatial.scripts.visualize_obs_q4_pointset \
    --metadata data/metadata/n04_000.json \
    --report results/obs_n04_000_pointset_single.json \
    --output-dir results/vis_n04_000_pointset_single \
    --max-constraints 12
        """,
    )
    parser.add_argument("--metadata", required=True, type=str, help="metadata JSON 路径")
    parser.add_argument("--report", required=True, type=str, help="pointset report JSON 路径")
    parser.add_argument("--output-dir", required=True, type=str, help="可视化输出目录")
    parser.add_argument("--images-root", default="data/images", type=str, help="图像根目录")
    parser.add_argument("--view-id", default="", type=str, help="仅可视化指定视角（可选）")
    parser.add_argument("--max-constraints", default=12, type=int, help="每视角最多导出多少条 Q4")
    parser.add_argument("--include-unknown", action="store_true", help="是否包含 unknown 约束")
    parser.add_argument("--draw-point-labels", action="store_true", help="是否绘制全部点标签（默认关闭）")
    parser.add_argument(
        "--image-refine",
        action="store_true",
        help="开启基于图像前景的自动校正（默认关闭，建议先做几何诊断）",
    )
    parser.add_argument(
        "--no-image-refine",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--fg-threshold",
        default=18.0,
        type=float,
        help="前景分割阈值（与背景颜色的 L2 距离）",
    )
    parser.add_argument(
        "--min-component-area",
        default=80,
        type=int,
        help="前景连通域最小面积",
    )
    return parser.parse_args()


def _load_json(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _scene_views(metadata: Dict[str, Any]) -> List[str]:
    return [str(v.get("view_id", "view")) for v in metadata.get("views", [])]


def _resolve_image_path(
    scene_id: str,
    view_id: str,
    mode: str,
    images_root: Path,
    metadata: Dict[str, Any],
) -> Optional[Path]:
    """按约定路径定位渲染图像，并提供 metadata 的后备路径。"""
    if mode == "single_view":
        p = images_root / "single_view" / f"{scene_id}.png"
        if p.exists():
            return p
    else:
        p = images_root / "multi_view" / scene_id / f"{view_id}.png"
        if p.exists():
            return p

    # 后备: 使用 metadata 中 image_path
    for v in metadata.get("views", []):
        if str(v.get("view_id")) != view_id:
            continue
        rel = v.get("image_path")
        if isinstance(rel, str) and rel:
            # 尝试场景目录下
            p1 = images_root / "multi_view" / scene_id / rel
            if p1.exists():
                return p1
            # 尝试 single_view 命名
            p2 = images_root / "single_view" / f"{scene_id}.png"
            if p2.exists():
                return p2
            # 直接作为相对路径
            p3 = Path(rel)
            if p3.exists():
                return p3
    return None


def _hex_color(seed: str) -> Tuple[int, int, int]:
    """按字符串生成稳定颜色。"""
    x = abs(hash(seed))
    return (
        60 + (x % 160),
        60 + ((x // 17) % 160),
        60 + ((x // 29) % 160),
    )


def _point_short_label(point_id: str) -> str:
    """
    点标签缩写:
    obj_0::01:x_plus -> o0:01:xp
    """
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


def _build_point_maps(report: Dict[str, Any]) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Dict[str, List[float]]]]:
    """
    构建点索引:
    - by_id: point_id -> point record
    - by_view: view_id -> (point_id -> [u,v,z])
    """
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
                by_view.setdefault(str(vid), {})[pid] = [float(uvz[0]), float(uvz[1]), float(uvz[2] if len(uvz) > 2 else 0.0)]
    return by_id, by_view


def _collect_object_boxes(
    by_id: Dict[str, Dict[str, Any]],
    view_points: Dict[str, List[float]],
    pad: float = 6.0,
) -> Dict[str, Tuple[float, float, float, float]]:
    """根据该视角可见点计算每个物体的近似 2D 框。"""
    obj_uvs: Dict[str, List[Tuple[float, float]]] = {}
    for pid, uvz in view_points.items():
        rec = by_id.get(pid, {})
        oid = rec.get("object_id")
        if not oid:
            continue
        obj_uvs.setdefault(str(oid), []).append((float(uvz[0]), float(uvz[1])))

    out: Dict[str, Tuple[float, float, float, float]] = {}
    for oid, pts in obj_uvs.items():
        us = [p[0] for p in pts]
        vs = [p[1] for p in pts]
        out[oid] = (min(us) - pad, min(vs) - pad, max(us) + pad, max(vs) + pad)
    return out


def _collect_object_boxes_from_image(
    image: Image.Image,
    by_id: Dict[str, Dict[str, Any]],
    view_points: Dict[str, List[float]],
    fg_threshold: float,
    min_component_area: int,
) -> Dict[str, Tuple[float, float, float, float]]:
    """
    基于图像局部前景生成每物体 2D 框。

    方法:
    - 以每个物体中心点为先验
    - 在局部窗口做前景分割 + 连通域
    - 选取离先验中心最近的连通域作为该物体框
    """
    try:
        from scipy import ndimage as ndi  # type: ignore
    except Exception:  # noqa: BLE001
        return {}

    arr = np.asarray(image.convert("RGB")).astype(np.float32)
    h, w = arr.shape[:2]
    border = np.concatenate([arr[0], arr[h - 1], arr[:, 0], arr[:, w - 1]], axis=0)
    bg = np.median(border, axis=0)
    diff = np.linalg.norm(arr - bg.reshape(1, 1, 3), axis=2)

    obj_centers = _object_centers_from_points(by_id, view_points)
    fallback_boxes = _collect_object_boxes(by_id, view_points, pad=4.0)
    boxes: Dict[str, Tuple[float, float, float, float]] = {}

    for oid, (ox, oy) in obj_centers.items():
        r = 72
        x1 = max(0, int(round(ox - r)))
        x2 = min(w, int(round(ox + r + 1)))
        y1 = max(0, int(round(oy - r)))
        y2 = min(h, int(round(oy + r + 1)))
        if (x2 - x1) < 6 or (y2 - y1) < 6:
            continue

        patch = diff[y1:y2, x1:x2]
        mask = patch > float(fg_threshold)
        mask = ndi.binary_opening(mask, structure=np.ones((3, 3), dtype=bool))
        mask = ndi.binary_closing(mask, structure=np.ones((5, 5), dtype=bool))
        labeled, n = ndi.label(mask)
        if int(n) <= 0:
            continue

        best = None
        best_d = float("inf")
        for k in range(1, int(n) + 1):
            ys, xs = np.where(labeled == k)
            area = int(xs.size)
            if area < int(min_component_area):
                continue
            cx = float(xs.mean() + x1)
            cy = float(ys.mean() + y1)
            d = float(np.hypot(cx - ox, cy - oy))
            if d < best_d:
                gx1, gx2 = float(xs.min() + x1), float(xs.max() + x1)
                gy1, gy2 = float(ys.min() + y1), float(ys.max() + y1)
                best = (gx1, gy1, gx2, gy2)
                best_d = d
        if best is not None:
            pad = 3.0
            cand = (best[0] - pad, best[1] - pad, best[2] + pad, best[3] + pad)
            # 可信度门控：连通域过大/过远时回退到点模板框
            fb = fallback_boxes.get(oid)
            if fb is not None:
                cw = max(1.0, cand[2] - cand[0])
                ch = max(1.0, cand[3] - cand[1])
                fw = max(1.0, fb[2] - fb[0])
                fh = max(1.0, fb[3] - fb[1])
                cond_large = (cw > 2.2 * fw) or (ch > 2.2 * fh) or ((cw * ch) > 3.5 * (fw * fh))
                cond_far = best_d > 42.0
                if cond_large or cond_far:
                    boxes[oid] = fb
                else:
                    boxes[oid] = cand
            else:
                boxes[oid] = cand
        else:
            if oid in fallback_boxes:
                boxes[oid] = fallback_boxes[oid]
    return boxes


def _object_centers_from_points(
    by_id: Dict[str, Dict[str, Any]],
    view_points: Dict[str, List[float]],
) -> Dict[str, Tuple[float, float]]:
    """从点集获取每个物体在该视角下的中心估计。"""
    centers: Dict[str, Tuple[float, float]] = {}
    sums: Dict[str, np.ndarray] = {}
    cnts: Dict[str, int] = {}

    for pid, uvz in view_points.items():
        rec = by_id.get(pid, {})
        oid = rec.get("object_id")
        if not oid:
            continue
        tag = str(rec.get("tag", ""))
        u, v = float(uvz[0]), float(uvz[1])
        if tag == "center":
            centers[str(oid)] = (u, v)
        sums.setdefault(str(oid), np.array([0.0, 0.0], dtype=float))
        sums[str(oid)] += np.array([u, v], dtype=float)
        cnts[str(oid)] = cnts.get(str(oid), 0) + 1

    # 若无 center 点，退化为均值
    for oid, s in sums.items():
        if oid not in centers and cnts.get(oid, 0) > 0:
            m = s / float(cnts[oid])
            centers[oid] = (float(m[0]), float(m[1]))
    return centers


def _metadata_object_centers(
    metadata: Dict[str, Any],
    view_id: str,
) -> Dict[str, Tuple[float, float]]:
    """读取 metadata 中该视角的物体中心像素。"""
    view_rec: Optional[Dict[str, Any]] = None
    for v in metadata.get("views", []):
        if str(v.get("view_id", "")) == str(view_id):
            view_rec = v
            break
    if view_rec is None:
        return {}

    out: Dict[str, Tuple[float, float]] = {}
    for obj in view_rec.get("objects", []):
        oid = obj.get("id")
        pc = obj.get("pixel_coords", obj.get("position_2d"))
        if (not oid) or (not isinstance(pc, list)) or len(pc) < 2:
            continue
        out[str(oid)] = (float(pc[0]), float(pc[1]))
    return out


def _center_error_stats(
    by_id: Dict[str, Dict[str, Any]],
    view_points: Dict[str, List[float]],
    metadata_centers: Dict[str, Tuple[float, float]],
) -> Tuple[Dict[str, float], Dict[str, Any]]:
    """
    计算“投影中心 vs metadata 中心”的像素误差统计。

    返回:
    - per_object: 每物体误差（像素）
    - stats: 汇总统计
    """
    pred = _object_centers_from_points(by_id, view_points)
    per_object: Dict[str, float] = {}
    for oid, (mx, my) in metadata_centers.items():
        p = pred.get(oid)
        if p is None:
            continue
        err = float(math.hypot(float(p[0]) - mx, float(p[1]) - my))
        per_object[oid] = err

    vals = sorted(per_object.values())
    if not vals:
        return per_object, {
            "n": 0,
            "mean": 0.0,
            "median": 0.0,
            "p95": 0.0,
            "max": 0.0,
            "all_zero": True,
            "all_below_1px": True,
        }

    n = len(vals)
    p95_idx = max(0, min(n - 1, int(math.ceil(0.95 * n) - 1)))
    return per_object, {
        "n": n,
        "mean": float(sum(vals) / n),
        "median": float(vals[n // 2] if (n % 2 == 1) else 0.5 * (vals[n // 2 - 1] + vals[n // 2])),
        "p95": float(vals[p95_idx]),
        "max": float(vals[-1]),
        "all_zero": bool(vals[-1] <= 1e-6),
        "all_below_1px": bool(vals[-1] <= 1.0),
    }


def _metadata_center_fg_distance_stats(
    image: Image.Image,
    metadata_centers: Dict[str, Tuple[float, float]],
    fg_threshold: float,
) -> Tuple[Dict[str, float], Dict[str, Any]]:
    """
    体检：metadata 中心与图像前景的一致性。

    指标定义:
    - 对每个 metadata 中心，计算其到最近前景像素的距离（像素）
    - 若该值很大，通常意味着 metadata 与图像实例错配
    """
    arr = np.asarray(image.convert("RGB")).astype(np.float32)
    h, w = arr.shape[:2]
    if h < 2 or w < 2 or (not metadata_centers):
        return {}, {
            "n": 0,
            "mean": 0.0,
            "median": 0.0,
            "p95": 0.0,
            "max": 0.0,
            "all_below_2px": True,
            "all_below_8px": True,
        }

    border = np.concatenate([arr[0], arr[h - 1], arr[:, 0], arr[:, w - 1]], axis=0)
    bg = np.median(border, axis=0)
    diff = np.linalg.norm(arr - bg.reshape(1, 1, 3), axis=2)
    ys, xs = np.where(diff > float(fg_threshold))
    if xs.size == 0:
        return {}, {
            "n": 0,
            "mean": float("inf"),
            "median": float("inf"),
            "p95": float("inf"),
            "max": float("inf"),
            "all_below_2px": False,
            "all_below_8px": False,
        }

    fg = np.stack([xs, ys], axis=1).astype(np.float32)
    per_object: Dict[str, float] = {}
    for oid, (mx, my) in metadata_centers.items():
        d = np.sqrt((fg[:, 0] - float(mx)) ** 2 + (fg[:, 1] - float(my)) ** 2)
        per_object[oid] = float(d.min())

    vals = sorted(per_object.values())
    n = len(vals)
    p95_idx = max(0, min(n - 1, int(math.ceil(0.95 * n) - 1)))
    return per_object, {
        "n": n,
        "mean": float(sum(vals) / n),
        "median": float(vals[n // 2] if (n % 2 == 1) else 0.5 * (vals[n // 2 - 1] + vals[n // 2])),
        "p95": float(vals[p95_idx]),
        "max": float(vals[-1]),
        "all_below_2px": bool(vals[-1] <= 2.0),
        "all_below_8px": bool(vals[-1] <= 8.0),
    }


def _refine_view_points_with_image(
    image: Image.Image,
    by_id: Dict[str, Dict[str, Any]],
    view_points: Dict[str, List[float]],
    fg_threshold: float,
    min_component_area: int,
) -> Dict[str, List[float]]:
    """
    基于图像局部前景对点位做物体级平移校正。

    思路:
    1) 从点集估计每个物体中心（投影先验）
    2) 在每个物体中心附近局部窗口内，提取与背景差异大的像素
    3) 用“背景差异 * 距离先验”加权求局部质心
    4) 将同一物体的全部点统一平移
    """
    arr = np.asarray(image.convert("RGB")).astype(np.float32)
    h, w = arr.shape[:2]
    if h < 8 or w < 8:
        return view_points

    border = np.concatenate(
        [
            arr[0, :, :],
            arr[h - 1, :, :],
            arr[:, 0, :],
            arr[:, w - 1, :],
        ],
        axis=0,
    )
    bg = np.median(border, axis=0)
    diff = np.linalg.norm(arr - bg.reshape(1, 1, 3), axis=2)

    obj_centers = _object_centers_from_points(by_id, view_points)
    if not obj_centers:
        return view_points

    shifts: Dict[str, Tuple[float, float]] = {}
    for oid in sorted(obj_centers.keys()):
        ox, oy = obj_centers[oid]

        # 局部窗口半径: 固定像素，适配 480x320 默认分辨率
        r = 64.0
        x1 = max(0, int(round(ox - r)))
        x2 = min(w, int(round(ox + r + 1)))
        y1 = max(0, int(round(oy - r)))
        y2 = min(h, int(round(oy + r + 1)))
        if (x2 - x1) < 6 or (y2 - y1) < 6:
            shifts[oid] = (0.0, 0.0)
            continue

        patch = diff[y1:y2, x1:x2]
        yy, xx = np.mgrid[y1:y2, x1:x2]

        # 前景候选像素
        mask = patch > float(fg_threshold)
        if int(mask.sum()) < int(min_component_area):
            # 回退: 取局部差异最高的前 K 个像素
            flat = patch.reshape(-1)
            if flat.size == 0:
                shifts[oid] = (0.0, 0.0)
                continue
            k = int(min(max(64, min_component_area), flat.size))
            thr = float(np.partition(flat, -k)[-k])
            mask = patch >= thr
        if int(mask.sum()) < 16:
            shifts[oid] = (0.0, 0.0)
            continue

        # 距离先验: 离预测中心越近权重越大，抑制邻近物体干扰
        sigma2 = (0.45 * r) ** 2
        spatial = np.exp(-((xx - ox) ** 2 + (yy - oy) ** 2) / (2.0 * sigma2))
        weights = patch * spatial * mask.astype(np.float32)
        sw = float(weights.sum())
        if sw <= 1e-9:
            shifts[oid] = (0.0, 0.0)
            continue

        cx = float((weights * xx).sum() / sw)
        cy = float((weights * yy).sum() / sw)
        du = cx - float(ox)
        dv = cy - float(oy)

        # 限制最大位移，避免异常跳变
        max_shift = 48.0
        mag = float(np.hypot(du, dv))
        if mag > max_shift and mag > 1e-9:
            scale = max_shift / mag
            du *= scale
            dv *= scale
        shifts[oid] = (float(du), float(dv))

    # 应用平移
    out: Dict[str, List[float]] = {}
    for pid, uvz in view_points.items():
        rec = by_id.get(pid, {})
        oid = str(rec.get("object_id", ""))
        du, dv = shifts.get(oid, (0.0, 0.0))
        out[pid] = [float(uvz[0] + du), float(uvz[1] + dv), float(uvz[2] if len(uvz) > 2 else 0.0)]
    return out


def _draw_points_overview(
    image: Image.Image,
    by_id: Dict[str, Dict[str, Any]],
    view_points: Dict[str, List[float]],
    draw_point_labels: bool,
    object_boxes: Optional[Dict[str, Tuple[float, float, float, float]]] = None,
    metadata_centers: Optional[Dict[str, Tuple[float, float]]] = None,
    center_error_per_object: Optional[Dict[str, float]] = None,
    center_error_summary: Optional[Dict[str, Any]] = None,
) -> Image.Image:
    """绘制物体框 + 点位。"""
    canvas = image.copy().convert("RGB")
    dr = ImageDraw.Draw(canvas)

    # 物体框
    boxes = object_boxes if object_boxes else _collect_object_boxes(by_id, view_points)
    for oid, (x1, y1, x2, y2) in boxes.items():
        col = _hex_color(oid)
        dr.rectangle([x1, y1, x2, y2], outline=col, width=2)
        label = oid
        if center_error_per_object and oid in center_error_per_object:
            label = f"{oid} e={center_error_per_object[oid]:.1f}px"
        dr.text((x1 + 2, max(0.0, y1 - 14)), label, fill=col)

    # 点位
    for pid, uvz in view_points.items():
        x, y = float(uvz[0]), float(uvz[1])
        rec = by_id.get(pid, {})
        oid = str(rec.get("object_id", "obj"))
        col = _hex_color(oid)
        r = 2.5
        dr.ellipse([x - r, y - r, x + r, y + r], fill=col, outline=(255, 255, 255), width=1)
        if draw_point_labels:
            dr.text((x + 4, y + 2), _point_short_label(pid), fill=col)

    # 绘制 metadata 中心与偏差向量（便于直接判断是否归零）
    if metadata_centers:
        pred_centers = _object_centers_from_points(by_id, view_points)
        for oid, (mx, my) in metadata_centers.items():
            cross_col = (255, 72, 72)
            s = 4.0
            dr.line([mx - s, my, mx + s, my], fill=cross_col, width=1)
            dr.line([mx, my - s, mx, my + s], fill=cross_col, width=1)
            if oid in pred_centers:
                px, py = pred_centers[oid]
                err = float(math.hypot(px - mx, py - my))
                if err > 0.5:
                    dr.line([px, py, mx, my], fill=(255, 180, 0), width=1)

    # 顶部叠加统计摘要
    if center_error_summary is not None:
        n = int(center_error_summary.get("n", 0))
        mean = float(center_error_summary.get("mean", 0.0))
        p95 = float(center_error_summary.get("p95", 0.0))
        maxe = float(center_error_summary.get("max", 0.0))
        all_zero = bool(center_error_summary.get("all_zero", False))
        text = f"center_err(px) n={n} mean={mean:.2f} p95={p95:.2f} max={maxe:.2f} zero={all_zero}"
        tx1, ty1 = 6.0, 6.0
        tx2, ty2 = min(float(canvas.width - 6), tx1 + 9.0 * len(text)), 24.0
        dr.rectangle([tx1, ty1, tx2, ty2], fill=(0, 0, 0))
        dr.text((10.0, 10.0), text, fill=(255, 255, 255))

    return canvas


def _decidable_margin(c: Dict[str, Any]) -> float:
    comp = c.get("comparator", "unknown")
    if comp == "<":
        return float(-c.get("delta_max", 0.0))
    if comp == ">":
        return float(c.get("delta_min", 0.0))
    return 0.0


def _select_constraints_for_view(
    constraints: List[Dict[str, Any]],
    view_points: Dict[str, List[float]],
    max_n: int,
    include_unknown: bool,
) -> List[Dict[str, Any]]:
    """选择该视角可见且可用于展示的约束。"""
    visible: List[Dict[str, Any]] = []
    for c in constraints:
        pids = list(c.get("pair1", [])) + list(c.get("pair2", []))
        if len(pids) != 4:
            continue
        if any(pid not in view_points for pid in pids):
            continue
        comp = c.get("comparator", "unknown")
        if (not include_unknown) and comp == "unknown":
            continue
        visible.append(c)

    # 优先可判定，其次 margin 大
    visible.sort(
        key=lambda x: (
            0 if x.get("comparator") in {"<", ">"} else 1,
            -_decidable_margin(x),
        )
    )
    return visible[:max_n]


def _draw_constraint(
    base_image: Image.Image,
    c: Dict[str, Any],
    view_points: Dict[str, List[float]],
    idx: int,
) -> Image.Image:
    """在底图上绘制单条 Q4 约束。"""
    img = base_image.copy().convert("RGB")
    dr = ImageDraw.Draw(img)

    p1a, p1b = c["pair1"]
    p2a, p2b = c["pair2"]
    a = view_points[p1a]
    b = view_points[p1b]
    c1 = view_points[p2a]
    d = view_points[p2b]

    col1 = (255, 215, 0)    # pair1: gold
    col2 = (0, 220, 255)    # pair2: cyan

    dr.line([a[0], a[1], b[0], b[1]], fill=col1, width=3)
    dr.line([c1[0], c1[1], d[0], d[1]], fill=col2, width=3)

    rr = 4
    for p, cc in [((a[0], a[1]), col1), ((b[0], b[1]), col1), ((c1[0], c1[1]), col2), ((d[0], d[1]), col2)]:
        dr.ellipse([p[0] - rr, p[1] - rr, p[0] + rr, p[1] + rr], fill=cc, outline=(255, 255, 255), width=1)

    comp = c.get("comparator", "unknown")
    dmin = float(c.get("delta_min", 0.0))
    dmax = float(c.get("delta_max", 0.0))
    title = f"Q4#{idx:03d}  d(p1,p2) {comp} d(p3,p4)  delta=[{dmin:.4f}, {dmax:.4f}]"
    dr.rectangle([6, 6, min(img.width - 6, 6 + 11 * len(title)), 28], fill=(0, 0, 0))
    dr.text((10, 10), title, fill=(255, 255, 255))

    # 底部说明
    line1 = f"pair1: {_point_short_label(p1a)} -- {_point_short_label(p1b)}"
    line2 = f"pair2: {_point_short_label(p2a)} -- {_point_short_label(p2b)}"
    y0 = img.height - 40
    dr.rectangle([6, y0 - 4, min(img.width - 6, 6 + 11 * max(len(line1), len(line2))), img.height - 6], fill=(0, 0, 0))
    dr.text((10, y0), line1, fill=col1)
    dr.text((10, y0 + 16), line2, fill=col2)
    return img


def main() -> int:
    args = _parse_args()

    metadata_path = Path(args.metadata)
    report_path = Path(args.report)
    out_dir = Path(args.output_dir)
    images_root = Path(args.images_root)
    out_dir.mkdir(parents=True, exist_ok=True)

    metadata = _load_json(metadata_path)
    report = _load_json(report_path)

    scene_id = str(report.get("scene_id", metadata.get("scene_id", "unknown")))
    mode = str(report.get("mode", "single_view"))
    by_id, by_view = _build_point_maps(report)
    all_constraints = report.get("q4", [])
    use_image_refine = bool(args.image_refine and (not args.no_image_refine))

    view_ids = _scene_views(metadata)
    if args.view_id:
        view_ids = [args.view_id]
    elif mode == "single_view":
        # 单视角报告默认仅导出其实际存在的视角
        view_ids = sorted(by_view.keys()) if by_view else [view_ids[0]] if view_ids else []

    manifest: Dict[str, Any] = {
        "scene_id": scene_id,
        "mode": mode,
        "assumptions": report.get("assumptions", {}),
        "views": [],
    }

    for vid in view_ids:
        img_path = _resolve_image_path(scene_id, vid, mode, images_root, metadata)
        if img_path is None or (not img_path.exists()):
            manifest["views"].append(
                {"view_id": vid, "status": "missing_image", "image_path": str(img_path) if img_path else ""}
            )
            continue

        if vid not in by_view:
            manifest["views"].append(
                {"view_id": vid, "status": "no_visible_points", "image_path": str(img_path)}
            )
            continue

        image = Image.open(img_path).convert("RGB")
        raw_view_points = by_view[vid]
        view_points = raw_view_points
        if use_image_refine:
            view_points = _refine_view_points_with_image(
                image=image,
                by_id=by_id,
                view_points=raw_view_points,
                fg_threshold=float(args.fg_threshold),
                min_component_area=int(args.min_component_area),
            )

        object_boxes = None
        if use_image_refine:
            object_boxes = _collect_object_boxes_from_image(
                image=image,
                by_id=by_id,
                view_points=view_points,
                fg_threshold=float(args.fg_threshold),
                min_component_area=int(args.min_component_area),
            )
            if not object_boxes:
                object_boxes = None

        metadata_centers = _metadata_object_centers(metadata, vid)
        center_error_per_object_raw, center_error_stats_raw = _center_error_stats(
            by_id=by_id,
            view_points=raw_view_points,
            metadata_centers=metadata_centers,
        )
        center_error_per_object_used, center_error_stats_used = _center_error_stats(
            by_id=by_id,
            view_points=view_points,
            metadata_centers=metadata_centers,
        )
        metadata_fg_dist_per_object, metadata_fg_dist_stats = _metadata_center_fg_distance_stats(
            image=image,
            metadata_centers=metadata_centers,
            fg_threshold=float(args.fg_threshold),
        )

        # 1) 总览图
        overview = _draw_points_overview(
            image=image,
            by_id=by_id,
            view_points=view_points,
            draw_point_labels=args.draw_point_labels,
            object_boxes=object_boxes,
            metadata_centers=metadata_centers,
            center_error_per_object=center_error_per_object_used,
            center_error_summary=center_error_stats_used,
        )
        overview_name = f"{scene_id}_{vid}_overview.png"
        overview_path = out_dir / overview_name
        overview.save(overview_path)

        # 2) Q4 约束图
        selected = _select_constraints_for_view(
            constraints=all_constraints,
            view_points=view_points,
            max_n=max(0, int(args.max_constraints)),
            include_unknown=args.include_unknown,
        )
        constraint_files: List[str] = []
        for i, c in enumerate(selected, start=1):
            img = _draw_constraint(overview, c, view_points, i)
            comp = c.get("comparator", "unknown")
            fname = f"{scene_id}_{vid}_q4_{i:03d}_{comp}.png"
            fpath = out_dir / fname
            img.save(fpath)
            constraint_files.append(fname)

        manifest["views"].append(
            {
                "view_id": vid,
                "status": "ok",
                "image_path": str(img_path),
                "overview": overview_name,
                "n_points_visible": len(view_points),
                "n_constraints_drawn": len(constraint_files),
                "image_refine": use_image_refine,
                "center_error_px": {
                    "raw": center_error_stats_raw,
                    "used": center_error_stats_used,
                    "per_object_raw": center_error_per_object_raw,
                    "per_object_used": center_error_per_object_used,
                },
                "metadata_center_fg_dist_px": {
                    "summary": metadata_fg_dist_stats,
                    "per_object": metadata_fg_dist_per_object,
                },
                "constraint_files": constraint_files,
            }
        )

    with open(out_dir / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    print(f"[OK] scene={scene_id}, mode={mode}, output={out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
