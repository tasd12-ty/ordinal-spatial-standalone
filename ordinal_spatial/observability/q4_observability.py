"""
Layer-OBS: Q4 可观测上界判定（自包含实现）。

实现目标
--------
1. 不跨目录依赖其他工程模块（仅依赖标准库 + numpy）。
2. 第一阶段仅做 `center` 布局层：
   把每个物体抽象为一个点，比较点间距离的四元关系。
3. 单视角模式不使用深度图或深度网络，直接基于 2D 点距离比较。

核心输出
--------
对每条 Q4 关系 `d(A,B) ? d(C,D)` 输出：
- `<` / `>` / `unknown`
- Delta 区间 [delta_min, delta_max]
- 支撑证据（对象对距离区间、视角信息）
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import json
import math

import numpy as np


@dataclass
class LayerOBSConfig:
    """
    Layer-OBS 配置。

    参数:
        mode:
            - single_view: 单视角，仅使用 2D 像素点距离
            - multi_view: 多视角，优先用三角化估计 3D 点距离
        layout_level:
            第一阶段固定为 center（物体中心点抽象）
        single_view_id:
            单视角模式下优先选取的视角 ID
        epsilon:
            Q4 比较判定阈值（Delta 的安全边界）
        image_width/image_height/default_fov_deg:
            多视角三角化时的相机近似参数
        pixel_jitter:
            像素抖动不确定度（单位: 像素）
        depth_uncertainty_ratio:
            多视角三角化后距离区间的相对放大系数
        disjoint_pairs_only:
            仅输出不共享物体的四元比较
        drop_unknown:
            是否在最终输出中丢弃 unknown
        normalize_2d:
            单视角时是否将像素距离除以图像对角线
    """

    mode: str = "multi_view"
    layout_level: str = "center"
    single_view_id: str = "view_0"

    epsilon: float = 0.05
    image_width: int = 480
    image_height: int = 320
    default_fov_deg: float = 50.0

    pixel_jitter: float = 0.0
    depth_uncertainty_ratio: float = 0.0

    disjoint_pairs_only: bool = True
    drop_unknown: bool = False
    normalize_2d: bool = True

    def validate(self):
        """参数合法性检查。"""
        if self.mode not in {"single_view", "multi_view"}:
            raise ValueError(f"Invalid mode: {self.mode}")
        if self.layout_level != "center":
            raise ValueError("Only center layout_level is implemented in phase-1")
        if self.epsilon < 0:
            raise ValueError("epsilon must be non-negative")
        if self.image_width <= 0 or self.image_height <= 0:
            raise ValueError("image dimensions must be positive")
        if not (0 < self.default_fov_deg < 179):
            raise ValueError("default_fov_deg must be in (0, 179)")
        if self.pixel_jitter < 0:
            raise ValueError("pixel_jitter must be non-negative")
        if self.depth_uncertainty_ratio < 0:
            raise ValueError("depth_uncertainty_ratio must be non-negative")


@dataclass
class PairDistanceInterval:
    """对象对距离区间证据。"""

    pair: Tuple[str, str]
    lower: float
    upper: float
    support_views: List[str] = field(default_factory=list)
    note: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "pair": list(self.pair),
            "lower": self.lower,
            "upper": self.upper,
            "support_views": list(self.support_views),
            "note": self.note,
        }


@dataclass
class Q4ObservabilityConstraint:
    """单条 Q4 约束判定结果。"""

    pair1: Tuple[str, str]
    pair2: Tuple[str, str]
    comparator: str
    delta_min: float
    delta_max: float
    dist1: PairDistanceInterval
    dist2: PairDistanceInterval
    support_views: List[str] = field(default_factory=list)
    reason: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "pair1": list(self.pair1),
            "pair2": list(self.pair2),
            "comparator": self.comparator,
            "status": "decidable" if self.comparator in {"<", ">"} else "unknown",
            "delta_min": self.delta_min,
            "delta_max": self.delta_max,
            "dist1": self.dist1.to_dict(),
            "dist2": self.dist2.to_dict(),
            "support_views": list(self.support_views),
            "reason": self.reason,
        }


@dataclass
class ObservabilityReport:
    """Layer-OBS 场景级报告。"""

    scene_id: str
    mode: str
    object_index: List[Dict[str, Any]]
    assumptions: Dict[str, Any]
    constraints: List[Q4ObservabilityConstraint]
    stats: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "scene_id": self.scene_id,
            "mode": self.mode,
            "object_index": self.object_index,
            "assumptions": self.assumptions,
            "stats": self.stats,
            "q4": [c.to_dict() for c in self.constraints],
        }

    def save(self, path: str):
        """保存为 JSON。"""
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)


class LayerOBSQ4Extractor:
    """
    Layer-OBS Q4 提取器（中心点版本）。

    单视角:
    - 仅使用 `pixel_coords[:2]` 的 2D 距离比较
    - 不使用深度图信息

    多视角:
    - 优先通过相机位姿 + 2D 点做三角化估计 3D 点
    - 失败时回退到多视角 2D 距离区间包络
    """

    def __init__(self, config: Optional[LayerOBSConfig] = None):
        self.config = config or LayerOBSConfig()
        self.config.validate()

    def extract(self, scene_meta: Dict[str, Any]) -> ObservabilityReport:
        """执行场景级 Q4 可观测判定。"""
        scene_id = scene_meta.get("scene_id", "unknown")
        obj_map = self._build_object_map(scene_meta.get("objects", []))
        views = self._select_views(scene_meta.get("views", []))

        object_index = self._build_object_index(obj_map, views)
        pair_intervals = self._compute_all_pair_intervals(obj_map, views)
        constraints = self._build_q4_constraints(pair_intervals)

        if self.config.drop_unknown:
            constraints = [c for c in constraints if c.comparator != "unknown"]

        n_decidable = sum(1 for c in constraints if c.comparator in {"<", ">"})
        n_unknown = len(constraints) - n_decidable
        stats = {
            "n_objects": len(obj_map),
            "n_pairs": len(pair_intervals),
            "n_q4_total": len(constraints),
            "n_q4_decidable": n_decidable,
            "n_q4_unknown": n_unknown,
            "decidable_ratio": (n_decidable / len(constraints)) if constraints else 0.0,
        }

        assumptions = {
            "layer": "OBS",
            "layout_level": "center",
            "mode": self.config.mode,
            "single_view_distance_model": "2d_point_distance_only",
            "multi_view_distance_model": "triangulated_center_or_2d_envelope",
            "epsilon": self.config.epsilon,
            "normalize_2d": self.config.normalize_2d,
        }

        return ObservabilityReport(
            scene_id=scene_id,
            mode=self.config.mode,
            object_index=object_index,
            assumptions=assumptions,
            constraints=constraints,
            stats=stats,
        )

    def _build_object_map(self, objects: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
        """构建物体字典。"""
        obj_map: Dict[str, Dict[str, Any]] = {}
        for obj in objects:
            obj_id = obj.get("id")
            if not obj_id:
                continue
            obj_map[obj_id] = {
                "id": obj_id,
                "shape": obj.get("shape", "unknown"),
                "color": obj.get("color", "unknown"),
                "size": str(obj.get("size", "medium")).lower(),
                "coords_3d": obj.get("3d_coords", obj.get("position_3d", [0.0, 0.0, 0.0])),
            }
        return obj_map

    def _select_views(self, views: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """选择参与计算的视角列表。"""
        if not views:
            return []
        if self.config.mode == "multi_view":
            return views
        for v in views:
            if v.get("view_id") == self.config.single_view_id:
                return [v]
        return [views[0]]

    def _build_object_index(
        self,
        obj_map: Dict[str, Dict[str, Any]],
        views: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """输出 obj_id 到各视角像素点的映射。"""
        out: List[Dict[str, Any]] = []
        view_lookup = {}
        for view in views:
            vid = view.get("view_id", "view")
            view_lookup[vid] = {o.get("id"): o.get("pixel_coords") for o in view.get("objects", [])}

        for obj_id in sorted(obj_map.keys()):
            base = obj_map[obj_id]
            item = {
                "id": obj_id,
                "shape": base["shape"],
                "color": base["color"],
                "size": base["size"],
                "views": {},
            }
            for vid, mp in view_lookup.items():
                item["views"][vid] = mp.get(obj_id)
            out.append(item)
        return out

    def _compute_all_pair_intervals(
        self,
        obj_map: Dict[str, Dict[str, Any]],
        views: List[Dict[str, Any]],
    ) -> Dict[Tuple[str, str], PairDistanceInterval]:
        """计算全部对象对的距离区间。"""
        result: Dict[Tuple[str, str], PairDistanceInterval] = {}
        for a, b in combinations(sorted(obj_map.keys()), 2):
            result[(a, b)] = self._compute_pair_interval(a, b, views)
        return result

    def _compute_pair_interval(
        self,
        a: str,
        b: str,
        views: List[Dict[str, Any]],
    ) -> PairDistanceInterval:
        """
        单个对象对区间。

        single_view:
            2D 点距离 + 像素抖动区间
        multi_view:
            优先三角化距离区间，失败回退多视角 2D 区间包络
        """
        if self.config.mode == "single_view":
            return self._pair_interval_single_view(a, b, views)

        tri = self._pair_interval_triangulation(a, b, views)
        if tri is not None:
            return tri
        return self._pair_interval_multi_view_2d_envelope(a, b, views)

    def _pair_interval_single_view(
        self,
        a: str,
        b: str,
        views: List[Dict[str, Any]],
    ) -> PairDistanceInterval:
        """单视角 2D 点距离估计。"""
        if not views:
            return PairDistanceInterval(pair=(a, b), lower=0.0, upper=float("inf"), note="no_view")
        view = views[0]
        uv = self._pixel_of(view, a)
        vv = self._pixel_of(view, b)
        if uv is None or vv is None:
            return PairDistanceInterval(
                pair=(a, b),
                lower=0.0,
                upper=float("inf"),
                support_views=[view.get("view_id", "view")],
                note="missing_pixel_coords",
            )

        d = self._distance_2d(uv, vv)
        if self.config.normalize_2d:
            d = d / self._image_diagonal()

        # 两个点各有 jitter，差值保守上界近似用 2*jitter
        jitter = self.config.pixel_jitter
        unc = (2.0 * jitter / self._image_diagonal()) if self.config.normalize_2d else (2.0 * jitter)
        low = max(0.0, d - unc)
        high = d + unc
        return PairDistanceInterval(
            pair=(a, b),
            lower=low,
            upper=max(low, high),
            support_views=[view.get("view_id", "view")],
            note="single_view_2d_distance",
        )

    def _pair_interval_triangulation(
        self,
        a: str,
        b: str,
        views: List[Dict[str, Any]],
    ) -> Optional[PairDistanceInterval]:
        """多视角三角化估计对象对距离区间。"""
        ta = self._triangulate_object(a, views)
        tb = self._triangulate_object(b, views)
        if ta is None or tb is None:
            return None

        pa, ua, sa = ta
        pb, ub, sb = tb
        d = float(np.linalg.norm(pa - pb))

        # 不确定度由三角化残差决定，并可按配置放大
        unc = max(0.0, ua + ub)
        unc *= (1.0 + self.config.depth_uncertainty_ratio)
        low = max(0.0, d - unc)
        high = d + unc
        return PairDistanceInterval(
            pair=(a, b),
            lower=low,
            upper=max(low, high),
            support_views=sorted(set(sa) | set(sb)),
            note="multi_view_triangulation",
        )

    def _pair_interval_multi_view_2d_envelope(
        self,
        a: str,
        b: str,
        views: List[Dict[str, Any]],
    ) -> PairDistanceInterval:
        """多视角失败回退: 用各视角 2D 距离做区间包络。"""
        vals: List[Tuple[str, float]] = []
        for view in views:
            uv = self._pixel_of(view, a)
            vv = self._pixel_of(view, b)
            if uv is None or vv is None:
                continue
            d = self._distance_2d(uv, vv)
            if self.config.normalize_2d:
                d = d / self._image_diagonal()
            vals.append((view.get("view_id", "view"), d))

        if not vals:
            return PairDistanceInterval(pair=(a, b), lower=0.0, upper=float("inf"), note="no_valid_view_pair")

        ds = [x[1] for x in vals]
        low = min(ds)
        high = max(ds)
        return PairDistanceInterval(
            pair=(a, b),
            lower=low,
            upper=high,
            support_views=[x[0] for x in vals],
            note="multi_view_2d_envelope_fallback",
        )

    def _build_q4_constraints(
        self,
        pair_intervals: Dict[Tuple[str, str], PairDistanceInterval],
    ) -> List[Q4ObservabilityConstraint]:
        """由对象对区间构建 Q4 关系。"""
        pairs = sorted(pair_intervals.keys())
        out: List[Q4ObservabilityConstraint] = []
        for p1, p2 in combinations(pairs, 2):
            if self.config.disjoint_pairs_only and (set(p1) & set(p2)):
                continue
            d1 = pair_intervals[p1]
            d2 = pair_intervals[p2]

            delta_min = d1.lower - d2.upper
            delta_max = d1.upper - d2.lower

            if delta_max < -self.config.epsilon:
                comp = "<"
                reason = "delta_interval_strictly_negative"
            elif delta_min > self.config.epsilon:
                comp = ">"
                reason = "delta_interval_strictly_positive"
            else:
                comp = "unknown"
                reason = "delta_interval_crosses_zero"

            out.append(
                Q4ObservabilityConstraint(
                    pair1=p1,
                    pair2=p2,
                    comparator=comp,
                    delta_min=delta_min,
                    delta_max=delta_max,
                    dist1=d1,
                    dist2=d2,
                    support_views=sorted(set(d1.support_views) | set(d2.support_views)),
                    reason=reason,
                )
            )
        return out

    # ---------- Triangulation helpers ----------
    def _triangulate_object(
        self,
        obj_id: str,
        views: List[Dict[str, Any]],
    ) -> Optional[Tuple[np.ndarray, float, List[str]]]:
        """
        用多视角光线最小二乘三角化物体中心。

        返回:
            (point_3d, uncertainty, support_view_ids)
        """
        rays: List[Tuple[np.ndarray, np.ndarray, str]] = []
        for view in views:
            uv = self._pixel_of(view, obj_id)
            if uv is None:
                continue
            c, d = self._camera_ray_world(view, uv)
            if c is None or d is None:
                continue
            rays.append((c, d, view.get("view_id", "view")))

        if len(rays) < 2:
            return None

        A = np.zeros((3, 3), dtype=float)
        b = np.zeros(3, dtype=float)
        for c, d, _ in rays:
            P = np.eye(3) - np.outer(d, d)
            A += P
            b += P @ c

        if np.linalg.matrix_rank(A) < 3:
            return None

        x = np.linalg.solve(A, b)

        # 残差作为三角化不确定度
        residuals = []
        for c, d, _ in rays:
            v = x - c
            proj = np.dot(v, d) * d
            perp = v - proj
            residuals.append(float(np.linalg.norm(perp)))
        unc = float(np.mean(residuals)) if residuals else 0.0

        return x, unc, [r[2] for r in rays]

    def _camera_ray_world(
        self,
        view: Dict[str, Any],
        uv: np.ndarray,
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """
        从视角 + 像素点构造世界坐标光线。

        假设:
        - camera look_at 缺省为原点
        - up 方向为 +Z
        """
        cam = view.get("camera", {})
        c = np.array(cam.get("position", [0.0, 0.0, 10.0]), dtype=float)
        look_at = np.array(cam.get("look_at", [0.0, 0.0, 0.0]), dtype=float)
        up = np.array([0.0, 0.0, 1.0], dtype=float)

        forward = look_at - c
        n = np.linalg.norm(forward)
        if n < 1e-12:
            return None, None
        forward /= n
        right = np.cross(forward, up)
        rn = np.linalg.norm(right)
        if rn < 1e-12:
            return None, None
        right /= rn
        true_up = np.cross(right, forward)
        un = np.linalg.norm(true_up)
        if un < 1e-12:
            return None, None
        true_up /= un

        fx, fy, cx, cy = self._intrinsics_from_fov(
            self.config.image_width,
            self.config.image_height,
            float(cam.get("fov", self.config.default_fov_deg)),
        )
        u, v = float(uv[0]), float(uv[1])
        x = (u - cx) / fx
        y = (cy - v) / fy

        # 相机坐标系: z 向前
        d_cam = np.array([x, y, 1.0], dtype=float)
        d_cam /= max(1e-12, np.linalg.norm(d_cam))

        # 列向量基: [right, up, forward]
        R = np.stack([right, true_up, forward], axis=1)
        d_world = R @ d_cam
        d_world /= max(1e-12, np.linalg.norm(d_world))
        return c, d_world

    # ---------- Small utilities ----------
    def _pixel_of(self, view: Dict[str, Any], obj_id: str) -> Optional[np.ndarray]:
        """获取某物体在某视角下的 2D 像素坐标。"""
        for obj in view.get("objects", []):
            if obj.get("id") != obj_id:
                continue
            pc = obj.get("pixel_coords", obj.get("position_2d"))
            if not isinstance(pc, list) or len(pc) < 2:
                return None
            return np.array([float(pc[0]), float(pc[1])], dtype=float)
        return None

    @staticmethod
    def _distance_2d(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.linalg.norm(a - b))

    def _image_diagonal(self) -> float:
        return float(math.hypot(self.config.image_width, self.config.image_height))

    @staticmethod
    def _intrinsics_from_fov(
        width: int,
        height: int,
        fov_deg: float,
    ) -> Tuple[float, float, float, float]:
        """
        用简化 pinhole 近似构造内参。
        """
        f = (height / 2.0) / math.tan(math.radians(fov_deg) / 2.0)
        return f, f, width / 2.0, height / 2.0


def extract_layer_obs_q4(
    scene_meta: Dict[str, Any],
    config: Optional[LayerOBSConfig] = None,
) -> ObservabilityReport:
    """便捷接口。"""
    return LayerOBSQ4Extractor(config).extract(scene_meta)


def load_scene_meta(path: str) -> Dict[str, Any]:
    """加载 metadata JSON。"""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def run_on_file(
    metadata_path: str,
    output_path: Optional[str] = None,
    config: Optional[LayerOBSConfig] = None,
) -> ObservabilityReport:
    """对单文件执行提取并可选保存。"""
    scene = load_scene_meta(metadata_path)
    report = extract_layer_obs_q4(scene, config=config)
    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        report.save(output_path)
    return report

